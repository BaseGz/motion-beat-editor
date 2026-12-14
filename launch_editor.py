"""Windows 双击入口，启动本地编辑器并打开网页。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8765"
LOCAL_HTTP = build_opener(ProxyHandler({}))
EDITOR_SETTINGS = {"VISION_TRACKING_API_KEY", "VISION_TRACKING_BASE_URL", "VISION_TRACKING_MODEL", "EDITOR_AGENT_ENGINE"}


def editor_is_ready():
    try:
        with LOCAL_HTTP.open(f"{URL}/openapi.json", timeout=.5) as response:
            spec = json.load(response)
        return spec.get("info", {}).get("title") == "Motion Beat Editor" and "/events/query" in spec.get("paths", {})
    except (URLError, OSError, ValueError):
        return False


def child_environment():
    env = os.environ.copy()
    config = ROOT / ".env"
    if config.is_file():
        # 仅将模型配置与调度模式传入本地服务。
        for line in config.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            name, value = name.strip(), value.strip()
            if sep and name in EDITOR_SETTINGS:
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                if value:
                    env[name] = value

    path = env.get("PATH", "")
    if not all(shutil.which(name, path=path) for name in ("ffmpeg", "ffprobe")):
        local = env.get("LOCALAPPDATA")
        if local:
            winget = Path(local) / "Microsoft" / "WinGet"
            folders = [winget / "Links", *sorted((winget / "Packages").glob("Gyan.FFmpeg_*/*/bin"))]
            for folder in folders:
                if (folder / "ffmpeg.exe").is_file() and (folder / "ffprobe.exe").is_file():
                    env["PATH"] = str(folder) + os.pathsep + path
                    break
    return env


def main():
    parser = argparse.ArgumentParser(description="Start the local Motion Beat Editor.")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if editor_is_ready():
        print("Editor is already running.")
    else:
        log = ROOT / ".cache" / "editor-launch.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("ab") as output:
            server = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "src.web_app:app", "--host", "127.0.0.1", "--port", "8765"],
                cwd=ROOT, env=child_environment(), stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        deadline = time.monotonic() + 15
        while not editor_is_ready():
            if server.poll() is not None or time.monotonic() >= deadline:
                print(f"Could not start the editor on port 8765. Check {log}")
                return 1
            time.sleep(.25)
        print("Editor started.")
    if not args.no_browser and not webbrowser.open(URL):
        print(f"Open {URL} in your browser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
