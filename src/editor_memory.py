"""单机编辑器的持久记忆。事务只包住读写，不跨模型或视频计算。"""
import json
import sqlite3
from contextlib import contextmanager
from threading import RLock

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
    video_id TEXT PRIMARY KEY, preview TEXT, exported TEXT, version TEXT);
CREATE TABLE IF NOT EXISTS messages(
    id INTEGER PRIMARY KEY, video_id TEXT REFERENCES sessions(video_id),
    turn TEXT, role TEXT, content TEXT, ok INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS conversation ON messages(video_id,id);
CREATE TABLE IF NOT EXISTS tool_calls(
    id INTEGER PRIMARY KEY, turn TEXT, payload TEXT);
CREATE INDEX IF NOT EXISTS trace ON tool_calls(turn,id);
CREATE TABLE IF NOT EXISTS video_analyses(
    video_id TEXT PRIMARY KEY, version TEXT, result TEXT, runs INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS preferences(
    profile TEXT PRIMARY KEY, settings TEXT);
CREATE TABLE IF NOT EXISTS pending_questions(
    video_id TEXT PRIMARY KEY REFERENCES sessions(video_id), version TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS execution_routes(
    turn TEXT PRIMARY KEY, engine TEXT, fallback TEXT);
"""


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class EditorMemory:
    def __init__(self, path):
        self.path = path
        self.locks = [RLock() for _ in range(32)]
        self.ready = False

    def lock(self, video_id):
        return self.locks[hash(video_id) % len(self.locks)]

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if not self.ready:
                db.executescript(SCHEMA)
                self.ready = True
            with db:
                yield db
        finally:
            db.close()

    def analysis(self, uid, version, compute):
        with self.connect() as db:
            row = db.execute("SELECT result FROM video_analyses WHERE video_id=? AND version=?", (uid,version)).fetchone()
        if row:
            return json.loads(row[0]), True
        data = compute()
        with self.connect() as db:
            db.execute("""INSERT INTO video_analyses VALUES(?,?,?,1)
                ON CONFLICT(video_id) DO UPDATE SET version=excluded.version,
                result=excluded.result, runs=runs+1""", (uid,version,encode(data)))
        return data, False

    def load(self, uid, version, history=False):
        with self.connect() as db:
            state = db.execute("SELECT preview,exported FROM sessions WHERE video_id=? AND version=?", (uid,version)).fetchone()
            prefs = db.execute("SELECT settings FROM preferences WHERE profile='local'").fetchone()
            question = db.execute("SELECT payload FROM pending_questions WHERE video_id=? AND version=?", (uid,version)).fetchone()
            result = dict(preview=json.loads(state[0]) if state else None,
                          pending=json.loads(question[0]) if question else None,
                          export=json.loads(state[1]) if state else None,
                          preferences=json.loads(prefs[0]) if prefs else dict(before_seconds=2, after_seconds=2))
            if not history:
                row = db.execute("SELECT result FROM video_analyses WHERE video_id=? AND version=?", (uid,version)).fetchone()
                result["analysis"] = json.loads(row[0]) if row else None
                rows = db.execute("""SELECT role,content FROM messages WHERE video_id=? AND ok=1
                                   ORDER BY id DESC LIMIT 4""", (uid,)).fetchall()
                result["recent"] = [dict(role=r, content=c) for r,c in reversed(rows)]
                return result
            records = []
            for turn,role,content,ok in db.execute("SELECT turn,role,content,ok FROM messages WHERE video_id=? ORDER BY id",(uid,)):
                if role == "user":
                    records.append(dict(id=turn,text=content,ok=bool(ok),calls=[]))
                else:
                    records[-1]["message"] = content
                    route = db.execute("SELECT engine,fallback FROM execution_routes WHERE turn=?", (turn,)).fetchone()
                    if route:
                        records[-1].update(engine=route[0], fallback=route[1])
                    records[-1]["calls"] = [json.loads(row[0]) for row in db.execute(
                        "SELECT payload FROM tool_calls WHERE turn=? ORDER BY id",(turn,))]
            return {**result, "records":records}

    def save(self, uid, version, record):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO sessions(video_id) VALUES(?)",(uid,))
            db.execute("INSERT INTO execution_routes VALUES(?,?,?)",
                       (record["id"],record["engine"],record.get("fallback")))
            for role,key in (("user","text"), ("assistant","message")):
                db.execute("INSERT INTO messages(video_id,turn,role,content,ok) VALUES(?,?,?,?,?)",
                           (uid,record["id"],role,record[key],record["ok"]))
            db.executemany("INSERT INTO tool_calls(turn,payload) VALUES(?,?)",
                           [(record["id"],encode(call)) for call in record["calls"]])
            # 失败轮次保留排错证据，不能覆盖最后一次成功的编辑。
            if record.get("pending"):
                db.execute("INSERT OR REPLACE INTO pending_questions VALUES(?,?,?)",
                           (uid,version,encode(record["pending"])))
            elif record["ok"]:
                db.execute("DELETE FROM pending_questions WHERE video_id=?", (uid,))
            if record["ok"] and "preview" in record:
                db.execute("UPDATE sessions SET preview=?,exported=?,version=? WHERE video_id=?",
                           (encode(record["preview"]),encode(record.get("export")),version,uid))
            if record["ok"] and "preferences" in record:
                db.execute("INSERT OR REPLACE INTO preferences VALUES('local',?)",(encode(record["preferences"]),))
