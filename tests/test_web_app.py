import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.probe_bench_alignment import PlateTrackingLost
from src.web_app import create_app


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class WebEditorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        original = root / "test.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=20:duration=2",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", str(original),
        ], check=True)
        cls.client = TestClient(create_app(root / "library"))
        cls.addClassCleanup(cls.client.close)
        with original.open("rb") as fixture:
            response = cls.client.post("/videos", files={"file": ("test.mp4", fixture, "video/mp4")})
        response.raise_for_status()
        cls.info = response.json()

    def test_preview_supports_byte_ranges_for_seeking(self):
        reply = self.client.get(self.info["preview_url"], headers={"Range": "bytes=0-31"})
        self.assertEqual(reply.status_code, 206)
        self.assertEqual(len(reply.content), 32)

    def test_auto_seed_returns_first_frame_box_without_manual_coordinates(self):
        with patch("src.web_app.find_initial_plate", return_value=(0, (70, 90, 20, 20))) as detect:
            reply = self.client.post("/tracking/auto-seed", json={"video_id": self.info["video_id"]})
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json(), {"box": [70, 90, 20, 20], "start_frame": 0})
        self.assertEqual(detect.call_args.args[0].name, "preview.mp4")

    def test_auto_seed_returns_the_actual_frame_after_an_obscured_opening(self):
        with patch("src.web_app.find_initial_plate", return_value=(10, (70, 90, 20, 20))):
            reply = self.client.post("/tracking/auto-seed", json={"video_id": self.info["video_id"]})
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json(), {"box": [70, 90, 20, 20], "start_frame": 10})

    def test_auto_seed_reports_when_no_candidate_is_reliable(self):
        with patch("src.web_app.find_initial_plate", return_value=None):
            reply = self.client.post("/tracking/auto-seed", json={"video_id": self.info["video_id"]})
        self.assertEqual(reply.status_code, 422, reply.text)
        self.assertIn("手动", reply.json()["detail"])

    def test_auto_seed_opt_in_returns_the_selected_tracking_mode(self):
        with patch("src.web_app.find_initial_plate", return_value=(10, (70, 90, 20, 20), "shaft")) as detect:
            reply = self.client.post("/tracking/auto-seed", json={"video_id": self.info["video_id"], "automatic": True})
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json(), {"box": [70, 90, 20, 20], "start_frame": 10, "tracking": "shaft"})
        self.assertTrue(detect.call_args.kwargs["automatic"])

    def test_model_assistance_runs_when_opted_in_even_with_local_seed(self):
        candidate = {"box": [70, 90, 20, 20], "start_frame": 0, "tracking": "feature"}
        payload = {"video_id": self.info["video_id"], "automatic": True}
        with (
            patch("src.web_app.find_initial_plate", return_value=None) as local,
            patch("src.web_app.configured_selector", return_value=object()) as configure,
            patch("src.web_app.assisted_seed", return_value=candidate),
        ):
            self.assertEqual(self.client.post("/tracking/auto-seed", json=payload).status_code, 422)
            configure.assert_not_called()
            payload["model_assist"] = True
            reply = self.client.post("/tracking/auto-seed", json=payload)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.json(), {**candidate, "model_assisted": True})
            configure.reset_mock()
            local.return_value = (0, (70, 90, 20, 20), "plate")
            self.assertEqual(self.client.post("/tracking/auto-seed", json=payload).json()["tracking"], "feature")
            configure.assert_called_once()

    def test_model_timeout_reports_manual_or_local_fallback(self):
        with (
            patch("src.web_app.find_initial_plate", return_value=(10, (70, 90, 20, 20), "plate")),
            patch("src.web_app.configured_selector", return_value=object()),
            patch("src.web_app.assisted_seed", side_effect=TimeoutError),
        ):
            reply = self.client.post("/tracking/auto-seed", json={
                "video_id": self.info["video_id"], "automatic": True, "model_assist": True,
            })
        self.assertEqual(reply.status_code, 422, reply.text)
        self.assertIn("手动", reply.json()["detail"])

    def test_export_respects_a_manually_selected_time_and_clamps_the_end(self):
        reply = self.client.post("/clips", json={
            "video_id": self.info["video_id"], "selected_time_seconds": 1.8,
            "before_seconds": 0.4, "after_seconds": 1,
        })
        self.assertEqual(reply.status_code, 201, reply.text)
        result = reply.json()
        self.assertAlmostEqual(result["start_seconds"], 1.4)
        self.assertAlmostEqual(result["end_seconds"], 2.0)
        stream = self.client.get(result["download_url"])
        self.assertEqual(stream.status_code, 200)
        self.assertIn(b"ftyp", stream.content[:32])

    def test_missing_repetition_returns_an_explicit_error(self):
        rows = np.array([150] * 14 + [102] * 12 + [150] * 14)
        with patch("src.web_app.bar_rows", return_value=rows):
            reply = self.client.post("/events/query", json={
                "video_id": self.info["video_id"], "rep": 2, "tracking": "bar", "box": [0, 0, 80, 100],
            })
        self.assertEqual(reply.status_code, 404, reply.text)
        self.assertIn("1 次", reply.json()["detail"])

    def test_tracking_from_a_later_frame_keeps_original_timestamps(self):
        rows = np.array([100] * 8 + [52] * 12 + [100] * 10)
        path = np.column_stack((np.full(len(rows), 80), rows))
        with patch("src.web_app.plate_points", return_value=path) as track:
            reply = self.client.post("/events/query", json={
                "video_id": self.info["video_id"], "rep": 1, "tracking": "plate",
                "box": [70, 90, 20, 20], "start_frame": 10,
            })
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(track.call_args.kwargs["start_frame"], 10)
        result = reply.json()
        self.assertEqual(result["track_start_frame"], 10)
        self.assertEqual(result["frame_index"], 18)
        self.assertAlmostEqual(result["auto_time_seconds"], 0.9)

    def test_tracking_loss_preserves_completed_repetitions_and_exposes_failure_time(self):
        rows = np.array([100] * 8 + [52] * 12 + [100] * 4)
        path = np.column_stack((np.full(len(rows), 80), rows))
        for rep, status in [(1, 200), (2, 422)]:
            with self.subTest(rep=rep), patch("src.web_app.plate_points", side_effect=PlateTrackingLost(30, path)):
                reply = self.client.post("/events/query", json={
                    "video_id": self.info["video_id"], "rep": rep, "tracking": "plate",
                    "box": [70, 90, 20, 20], "start_frame": 5,
                })
                self.assertEqual(reply.status_code, status, reply.text)
                if rep == 1:
                    self.assertEqual(reply.json()["frame_index"], 13)
                    self.assertAlmostEqual(reply.json()["interrupted_at_seconds"], 1.45)
                else:
                    self.assertAlmostEqual(reply.json()["detail"]["failure_time_seconds"], 1.45)

    def test_analysis_reports_all_visible_peaks_in_one_tracking_call(self):
        rows = np.array([100] * 4 + [52] * 10 + [100] * 4 + [-1] * 4 + [100] * 4 + [52] * 10 + [100] * 4)
        with (
            patch("src.web_app.find_initial_plate", return_value=(0, (70, 90, 20, 20), "shaft")),
            patch("src.web_app.plate_points", return_value=np.column_stack((rows, rows))) as track,
            patch("src.web_app.configured_selector") as cloud,
        ):
            reply = self.client.post("/events/analyze", json={"video_id": self.info["video_id"]})
        self.assertEqual(reply.status_code, 200, reply.text)
        track.assert_called_once()
        cloud.assert_not_called()
        result = reply.json()
        self.assertEqual(result["tracking_status"], "recovered")
        self.assertEqual(result["occlusions"], [{"start_seconds": .9, "end_seconds": 1.1}])
        self.assertEqual(result["candidates"], [
            {"visible_rep": 1, "frame_index": 4, "peak_seconds": .2, "requires_confirmation": False},
            {"visible_rep": 2, "frame_index": 26, "peak_seconds": 1.3, "requires_confirmation": True},
        ])

    def test_analysis_keeps_partial_results_and_marks_late_start(self):
        rows = np.array([100] * 4 + [52] * 10 + [100] * 4)
        with (
            patch("src.web_app.find_initial_plate", return_value=(5, (70, 90, 20, 20), "shaft")),
            patch("src.web_app.plate_points", side_effect=PlateTrackingLost(24, np.column_stack((rows, rows)))),
        ):
            reply = self.client.post("/events/analyze", json={"video_id": self.info["video_id"]})
        self.assertEqual(reply.status_code, 200, reply.text)
        result = reply.json()
        self.assertEqual(result["tracking_status"], "interrupted")
        self.assertEqual(result["track_start_frame"], 5)
        self.assertEqual(result["interrupted_at_seconds"], 1.15)
        self.assertEqual(result["candidates"][0]["frame_index"], 9)
        self.assertTrue(result["candidates"][0]["requires_confirmation"])

    def test_recovered_path_keeps_occlusion_uncertain_and_maps_visible_reps(self):
        rows = np.array([100] * 4 + [52] * 10 + [100] * 4 + [-1] * 4 + [100] * 4 + [52] * 10 + [100] * 4)
        path = np.column_stack((np.where(rows >= 0, 80, -1), rows))
        with patch("src.web_app.plate_points", return_value=path):
            reply = self.client.post("/events/query", json={
                "video_id": self.info["video_id"], "rep": 2, "tracking": "plate", "box": [70, 90, 20, 20],
            })
        self.assertEqual(reply.status_code, 200, reply.text)
        result = reply.json()
        self.assertEqual(result["frame_index"], 26)
        self.assertEqual(result["track_points"][18:22], [None] * 4)
        self.assertEqual(result["occlusions"], [{"start_seconds": 0.9, "end_seconds": 1.1}])
        self.assertTrue(result["requires_confirmation"])

    def test_model_relay_uses_new_point_and_counts_on_calibrated_height(self):
        rows = np.array([100] * 4 + [52] * 10 + [100] * 8 + [52] * 10 + [100] * 8)
        path = np.column_stack((np.where(np.arange(40) < 22, 80, 130), rows))
        path[22:, 1] += 40
        with (
            patch("src.web_app.plate_points", side_effect=PlateTrackingLost(23, path[:22])),
            patch("src.web_app.configured_selector", return_value=object()),
            patch("src.web_app.try_bar_relay", return_value=(path, rows, 22)) as relay,
        ):
            result = self.client.post("/events/query", json={
                "video_id": self.info["video_id"], "rep": 2, "tracking": "plate",
                "box": [70, 90, 20, 20], "allow_model_relay": True,
            })
        self.assertEqual(result.status_code, 200, result.text)
        relay.assert_called_once()
        self.assertEqual(result.json()["frame_index"], 22)
        self.assertEqual(result.json()["handoff_time_seconds"], 1.1)
        self.assertIsNone(result.json()["interrupted_at_seconds"])
