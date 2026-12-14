import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.commands import run_command
from src.web_app import create_app


class CommandTest(unittest.TestCase):
    def test_saved_preview_matches_response(self):
        video_id = str(uuid4())
        with TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp))) as client:
            folder = Path(tmp) / video_id
            folder.mkdir()
            info = {"duration_seconds": 8, "frame_times": list(range(8))}
            (folder / "video.json").write_text(json.dumps(info))
            current = dict(selected_time_seconds=7, before_seconds=3, after_seconds=2)
            with patch("src.commands.ask_model", return_value=("preview_clip", {"rep": 0})):
                for _ in range(2):
                    record = client.post("/commands", json=dict(video_id=video_id, text="只看一下", current=current)).json()
                    self.assertEqual(record["preview"]["end_seconds"], 8)
                    saved = folder / f"command-{record['id']}.json"
                    self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), record)
            self.assertEqual(len(list(folder.glob("command-*.json"))), 2)
            self.assertFalse(list(folder.glob("*.mp4")))

    def run_text(self, text, calls, current=None):
        analyze = Mock(return_value={"candidates": [
            {"visible_rep": i, "peak_seconds": i * 3., "requires_confirmation": i > 1}
            for i in range(1, 6)
        ]})
        export = Mock(return_value={"download_url": "/clip"})
        with patch("src.commands.ask_model", side_effect=calls):
            result = run_command(text, current, analyze, lambda p: {"start_seconds": p["selected_time_seconds"] - p["before_seconds"]}, export)
        self.export = export
        return result

    def test_last(self):
        result = self.run_text("截最后一次，前 3 秒后 1 秒", [
            ("analyze_video", {}), ("preview_clip", {"rep": -1, "before_seconds": "3", "after_seconds": "1"})])
        self.assertEqual(result["preview"]["start_seconds"], 12)
        self.assertEqual(result["preview"]["after_seconds"], 1)
        self.assertTrue(result["preview"]["requires_confirmation"])
        self.assertEqual(len(result["calls"]), 2)
        self.export.assert_not_called()

    def test_only_preview(self):
        current = dict(selected_time_seconds=7, before_seconds=3, after_seconds=1, requires_confirmation=False)
        result = self.run_text("只看一下", [("preview_clip", {"rep": 0})], current)
        self.assertEqual(result["preview"]["start_seconds"], 4)
        self.export.assert_not_called()

    def test_first_preview_without_selection(self):
        result = self.run_text("只看一下", [("analyze_video", {}), ("preview_clip", {"rep": 0})])
        self.assertEqual(result["preview"]["visible_rep"], 5)
        self.export.assert_not_called()

    def test_no_sixth(self):
        result = self.run_text("找第 6 次", [("analyze_video", {}), ("preview_clip", {"rep": -1})])
        self.assertIn("目前只确认了 5 次", result["message"])
        self.assertNotIn("preview", result)
        self.export.assert_not_called()

    def test_export_requires_permission(self):
        for text in ("只看一下", "不要导出", "截最后一次"):
            self.run_text(text, [("export_clip", {})])
            self.export.assert_not_called()

    def test_export_preview(self):
        result = self.run_text("导出第一段", [("analyze_video", {}), ("preview_clip", {"rep": 1}), ("export_clip", {})])
        self.export.assert_called_once()
        self.assertEqual(result["export"]["download_url"], "/clip")
