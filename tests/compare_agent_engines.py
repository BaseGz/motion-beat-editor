"""离线配对实验。项目根目录执行 python -m tests.compare_agent_engines。"""
import csv
import json
import os
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import httpx
from src.commands import run_command

# 合成候选，时刻取自现场卧推 3；绝不读取真实视频、会话或 .env。
DATA = {"candidates": [
    dict(visible_rep=i, peak_seconds=t, requires_confirmation=i > 1)
    for i, t in enumerate([6.763467, 10.4284, 18.29135, 22.056233, 29.819233], 1)
]}
ANALYZE = ("analyze_video", {})
PREVIEW = ("preview_clip", {"rep": 3, "before_seconds": 3, "after_seconds": 1})
EXPORT = ("export_clip", {})
CASES = {
    "cached": ("截第三次，前三秒后一秒", [PREVIEW]),
    "fresh": ("截第三次，前三秒后一秒", [ANALYZE, PREVIEW]),
    "export": ("导出第三次，前三秒后一秒", [ANALYZE, PREVIEW, EXPORT]),
    "blocked": ("截第三次，前三秒后一秒", [ANALYZE, EXPORT]),
}
ROUTES = ["native", "langgraph"]


def measure(case, route):
    text, script = CASES[case]
    requests, writes, reads = [], [], []

    def reply(url, **options):
        # 请求内容在每轮之后会变化，必须在发送时就做快照。
        requests.append(json.dumps(options["json"], sort_keys=True))
        name, args = script[len(requests) - 1]
        call = {"id": str(len(requests)), "function": {"name": name, "arguments": json.dumps(args)}}
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"tool_calls": [call]}}]})

    def analyze():
        reads.append(1)
        return DATA

    def export(clip):
        writes.append(clip.copy())
        return {"download_url": "/fake.mp4"}

    def bounds(p):
        return dict(start_seconds=round(p["selected_time_seconds"] - p["before_seconds"], 6),
                    end_seconds=round(p["selected_time_seconds"] + p["after_seconds"], 6))

    env = dict(EDITOR_AGENT_ENGINE="native" if route == "native" else "auto",
               VISION_TRACKING_MODEL="replay", VISION_TRACKING_API_KEY="fake",
               VISION_TRACKING_BASE_URL="https://replay.invalid")
    with patch.dict(os.environ, env), patch("src.commands.httpx.post", reply):
        start = perf_counter_ns()
        result = run_command(text, None, analyze, bounds, export, cached=DATA if case == "cached" else None)
        elapsed = (perf_counter_ns() - start) / 1e6
    actual = result.pop("engine", "local")
    clip = result.get("preview")
    passed = (actual == route and not result.get("fallback") and len(requests) == len(script)
              and len(reads) == int(case != "cached") and len(writes) == int(case == "export")
              and ("export" in result) == (case == "export"))
    if case == "blocked":
        passed = passed and not result["ok"] and not clip and bool(result["calls"][-1].get("error"))
    else:
        passed = (passed and result["ok"] and clip and clip["visible_rep"] == 3
                  and clip["requires_confirmation"] and clip["start_seconds"] == 15.29135
                  and clip["end_seconds"] == 19.29135)
    if not passed:
        raise RuntimeError((case, route, actual, result))
    return elapsed, requests, result


def main():
    if len(sys.argv) > 1:
        print(measure("cached", sys.argv[1])[0])
        return
    print(sys.version.split()[0], {k: version(k) for k in ("langchain", "langchain-core", "langgraph")})
    rows = []
    for i in range(6):
        for route in ROUTES[::1 if i % 2 == 0 else -1]:
            output = subprocess.check_output([sys.executable, "-B", "-m", "tests.compare_agent_engines", route])
            rows.append(("first", i, route, float(output), 1))
    for case in CASES:
        for i in range(-5, 100):
            pair = {}
            for route in ROUTES[::1 if i % 2 == 0 else -1]:
                ms, payloads, result = measure(case, route)
                pair[route] = (payloads, result)
                if i >= 0:
                    rows.append((case, i, route, ms, len(payloads)))
            if pair["native"] != pair["langgraph"]:
                raise RuntimeError(f"{case} 第 {i} 对请求或结果不一致")
    path = Path(".cache/agent-comparison.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","pair","engine","ms","model_requests"])
        writer.writerows(rows)
    for case in ["first", *CASES]:
        times = {r: [ms for c, _, name, ms, _ in rows if c == case and name == r] for r in ROUTES}
        delta = [b-a for a,b in zip(*times.values())]
        for label, sample in [*times.items(), ("paired_delta", delta)]:
            print(case, label, len(sample), "median_ms", round(statistics.median(sample), 4),
                  "p95_ms", round(sorted(sample)[94], 4) if len(sample) == 100 else "-")
    print(path)


if __name__ == "__main__":
    main()
