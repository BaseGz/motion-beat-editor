import json
import sqlite3
from contextlib import closing
import unittest
from uuid import uuid4
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from src.web_app import create_app, EventAnalysis


class MemoryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.client = TestClient(create_app(self.root))
        self.video = self.new_video()

    def new_video(self):
        uid = str(uuid4())
        folder = self.root / uid
        folder.mkdir()
        (folder / "preview.mp4").touch()
        (folder / "video.json").write_text(json.dumps(dict(video_id=uid, duration_seconds=40, frame_times=list(range(40)))))
        return uid

    def send(self, text, *calls):
        with patch("src.commands.ask_model", side_effect=list(calls)):
            r = self.client.post("/commands", json={"video_id": self.video, "text": text})
            self.assertEqual(r.status_code, 200, r.text)
            return r.json()

    def state(self):
        return self.client.get(f"/videos/{self.video}/session").json()

    def test_conversation(self):
        data = EventAnalysis(video_id=self.video, tracking="shaft", tracking_status="recovered",
            track_start_frame=0, interrupted_at_seconds=None, recovery_hint_seconds=None, handoff_time_seconds=None,
            occlusions=[dict(start_seconds=7., end_seconds=8.)], available_repetitions=5,
            candidates=[dict(visible_rep=i, frame_index=i*6, peak_seconds=i*6, requires_confirmation=i>1) for i in range(1,6)])
        with patch("src.web_app.auto_analysis", return_value=data) as compute:
            self.send("分析视频", ("analyze_video", {}))
            preview = ("preview_clip", {"rep": -1})
            for text, rep, before in [("截最后一次，前三秒后一秒",5,3), ("换成第二次",2,3),
                                      ("前面再增加一秒",2,4), ("换成第三次",3,4)]:
                p = self.send(text, preview)["preview"]
                self.assertEqual((p["visible_rep"],p["before_seconds"],p["after_seconds"]),(rep,before,1))
                self.assertTrue(p["requires_confirmation"])
            self.assertIn("只确认了 5 次", self.send("找第六次", preview)["message"])
            self.assertIn("第 3", self.send("我现在选择的是哪一次")["message"])
            self.assertEqual(self.send("只看一下",preview)["preview"],p)
            self.client = TestClient(create_app(self.root))
            self.assertEqual(self.state()["preview"],p)
            self.assertEqual(len(self.state()["records"]),8)
            self.assertFalse(self.send("换成第二次", ValueError("模型不可用"))["ok"])
            self.assertEqual(self.state()["preview"],p)
            with patch("src.web_app.export_clip",side_effect=lambda src,dst,*a:dst.write_bytes(b"test")) as write:
                self.assertTrue(self.send("导出视频",preview,("export_clip",{}))["ok"])
                write.assert_called_once()
            compute.assert_called_once()
            self.video = self.new_video()
            self.assertIsNone(self.state()["preview"])
            self.assertFalse(self.state()["records"])
            self.send("分析视频", ("analyze_video", {}))
            self.assertEqual(compute.call_count,2)
        with closing(sqlite3.connect(self.root / "editor.db")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM messages").fetchone()[0],22)
            self.assertGreater(db.execute("SELECT count(*) FROM tool_calls").fetchone()[0],8)

    def test_explicit_preferences(self):
        self.assertTrue(self.send("以后默认前3秒后1秒")["ok"])
        self.video = self.new_video()
        self.assertEqual(self.state()["preferences"]["before_seconds"],3)
        self.send("恢复默认偏好")
        self.assertEqual(self.state()["preferences"]["before_seconds"],2)

    def test_retry_export_after_db_failure(self):
        data = dict(video_id=self.video,text="导出当前片段",current=dict(
            selected_time_seconds=8,before_seconds=3,after_seconds=1))
        steps = [("preview_clip",{"rep":0}),("export_clip",{})]
        with patch("src.commands.ask_model",side_effect=steps*2), patch(
                "src.web_app.export_clip",side_effect=lambda src,dst,*a:dst.write_bytes(b"clip")) as write:
            with patch("src.editor_memory.EditorMemory.save",side_effect=sqlite3.OperationalError()):
                first = self.client.post("/commands",json=data).json()
                self.assertIn("warning",first)
            second = self.client.post("/commands",json=data).json()
            self.assertEqual(first["export"]["download_url"],second["export"]["download_url"])
            self.assertTrue(second["export"]["reused"])
            write.assert_called_once()
            self.assertEqual(self.state()["records"][0]["engine"], second["engine"])
            with patch("src.commands.ask_model",side_effect=AssertionError("不应重复请求")) as model:
                third = self.client.post("/commands",json=data).json()
                self.assertEqual(third["export"]["download_url"], first["export"]["download_url"])
                self.assertEqual(third["engine"], "local")
                model.assert_not_called()
            write.assert_called_once()

    def test_db_read_failure_blocks_execution(self):
        with patch("src.editor_memory.EditorMemory.load",side_effect=sqlite3.OperationalError()), patch(
                "src.commands.ask_model") as model:
            response = self.client.post("/commands",json=dict(video_id=self.video,text="导出视频"))
            self.assertEqual(response.status_code,503)
            model.assert_not_called()

    def test_pending_survives_restart_and_is_scoped(self):
        original = self.video
        self.send("帮我截一段，前三秒后一秒")
        self.client = TestClient(create_app(self.root))
        self.assertEqual(self.state()["pending"]["window"],"前3秒后1秒")
        self.video = self.new_video()
        self.assertIsNone(self.state()["pending"])
        self.video = original
        self.assertFalse(self.send("第二次",ValueError("服务不可用"))["ok"])
        self.assertEqual(self.state()["pending"]["kind"],"rep")
        self.send("取消")
        self.assertIsNone(self.state()["pending"])
