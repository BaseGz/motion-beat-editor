import hashlib
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from src.web_app import create_app


class ShaftRecoveryTest(unittest.TestCase):
    def test_repeated_hand_occlusion_recovers_the_same_bar_and_counts_five(self):
        movie = Path(__file__).resolve().parents[1] / "data/bench_press/现场卧推_3.mp4"
        if not movie.exists() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("需要本地遮挡素材和 FFmpeg")
        if hashlib.sha256(movie.read_bytes()).hexdigest() != (
            "aeb7820009604ef869faf2c36aca30f47abea8ac2eef7ab26aaa6c6451528508"
        ):
            self.skipTest("本地素材已重新编号")
        with TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp))) as api:
            with movie.open("rb") as stream:
                upload = api.post("/videos", files={"file": ("occluded.mp4", stream, "video/mp4")})
            self.assertEqual(upload.status_code, 201, upload.text)
            info = upload.json()
            video_id = info["video_id"]
            response = api.post("/events/analyze", json={"video_id": video_id})
            self.assertEqual(response.status_code, 200, response.text)
            analysis = response.json()
            self.assertEqual(analysis["tracking_status"], "recovered")
            self.assertEqual(analysis["available_repetitions"], 5)
            self.assertEqual(len(analysis["occlusions"]), 4)
            self.assertEqual([c["requires_confirmation"] for c in analysis["candidates"]],
                             [False, True, True, True, True])
            for candidate, expected in zip(analysis["candidates"], [6.763, 10.428, 18.291, 22.056, 29.819]):
                self.assertAlmostEqual(candidate["peak_seconds"], expected, delta=.2)
            seed = api.post("/tracking/auto-seed", json={"video_id": video_id, "automatic": True})
            self.assertEqual(seed.status_code, 200, seed.text)
            manual = {"box": [498, 208, 44, 44], "tracking": "shaft", "start_frame": 0}
            for target in (manual, seed.json()):
                with self.subTest(target=target):
                    reply = api.post("/events/query", json={"video_id": video_id, "rep": 5, **target})
                    self.assertEqual(reply.status_code, 200, reply.text)
                    result = reply.json()
                    if target == seed.json():
                        self.assertEqual(analysis["occlusions"], result["occlusions"])
                    self.assertEqual(result["available_repetitions"], 5)
                    self.assertIsNone(result["interrupted_at_seconds"])
                    self.assertAlmostEqual(result["auto_time_seconds"], 29.82, delta=.2)
                    points = result["track_points"]
                    self.assertEqual(len(points), len(info["frame_times"]))
                    self.assertIsNone(points[440])
                    self.assertTrue(490 <= points[457][0] <= 535)
                    self.assertTrue(200 <= points[457][1] <= 260)
