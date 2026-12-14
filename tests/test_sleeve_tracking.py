import hashlib
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.sleeve_tracking import sleeve_pair, track_sleeve
from src.web_app import create_app


def bar_frame(y, angle, offset=0):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    dx, dy = np.rint(250 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])).astype(int)
    other = (180 + int(dx), y + int(dy) + offset)
    cv2.line(frame, (180, y), other, (160, 160, 160), 4)
    for center, size in [((180, y), (78, 12)), (other, (42, 7))]:
        corners = cv2.boxPoints((center, size, float(angle)))
        cv2.fillConvexPoly(frame, np.rint(corners).astype(np.int32), (42, 86, 145))
    return frame


class SleeveTrackingTest(unittest.TestCase):
    def test_zoom_keeps_the_foreground_bar_and_counts_three_reps(self):
        movie = Path(__file__).resolve().parents[1] / "data/bench_press/现场卧推_2.mp4"
        if not movie.exists() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("需要本地变焦素材和 FFmpeg")
        if hashlib.sha256(movie.read_bytes()).hexdigest() != (
            "6bc7b1a0f2c2e878cbd30190bcc5e78e9d72b566c5cee55af0c779fd640ba8f8"
        ):
            self.skipTest("本地素材已重新编号")
        with TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp))) as api:
            with movie.open("rb") as stream:
                info = api.post("/videos", files={"file": ("test.mp4", stream, "video/mp4")}).json()
            data = dict(video_id=info["video_id"], automatic=True)
            response = api.post("/events/analyze", json={"video_id": info["video_id"]})
            self.assertEqual(response.status_code, 200, response.text)
            analysis = response.json()
            self.assertEqual(analysis["tracking_status"], "complete")
            self.assertEqual(analysis["occlusions"], [])
            self.assertEqual(analysis["available_repetitions"], 3)
            self.assertEqual(len(analysis["candidates"]), 3)
            seed = api.post("/tracking/auto-seed", json=data).json()
            self.assertEqual(seed["tracking"], "sleeve")
            self.assertEqual(seed["start_frame"], 0)
            query = dict(video_id=data["video_id"], **seed)
            for rep, (low, high) in enumerate([(.25, .95), (3.55, 4.15), (7.4, 8.1)], 1):
                reply = api.post("/events/query", json=dict(query, rep=rep))
                self.assertEqual(reply.status_code, 200, reply.text)
                result = reply.json()
                self.assertEqual(result["available_repetitions"], 3)
                self.assertEqual(analysis["candidates"][rep - 1]["peak_seconds"], result["auto_time_seconds"])
                self.assertTrue(low <= result["auto_time_seconds"] <= high, result["auto_time_seconds"])
            points = result["track_points"]
            self.assertEqual(len(points), len(info["frame_times"]))
            self.assertNotIn(None, points)
            for i, x, y in [(0, 1120, 280), (45, 980, 196), (114, 937, 227), (201, 949, 402)]:
                self.assertAlmostEqual(points[i][0], x, delta=58)
                self.assertAlmostEqual(points[i][1], y, delta=23)
            self.assertEqual(api.post("/events/query", json=dict(query, rep=4)).status_code, 404)
            select = Mock(side_effect=[{"candidate_id": "A"}, {
                "candidate_id": "A", "connected_to_bar": True, "moves_with_bar": True, "bar_equipment": "empty",
            }])
            with patch("src.web_app.configured_selector", return_value=select):
                assisted = api.post("/tracking/auto-seed", json=dict(data, model_assist=True))
            self.assertEqual(assisted.status_code, 200, assisted.text)
            self.assertTrue(assisted.json()["model_assisted"])
            self.assertEqual(assisted.json()["box"], seed["box"])
            self.assertEqual([len(call.args[0]) for call in select.call_args_list], [4, 5])

    def test_rejects_unaligned_or_stationary_objects(self):
        self.assertIsNone(sleeve_pair(bar_frame(155, 0, offset=95)))
        with patch("src.sleeve_tracking.cv2.VideoCapture") as capture:
            capture.return_value.read.return_value = (True, bar_frame(160, -5))
            self.assertIsNone(track_sleeve("static", np.arange(40) / 30))

    def test_rotating_pair_keeps_near_end_and_counts_one_rep(self):
        heights = np.interp(np.arange(100), [0, 16, 41, 53, 78, 99], [155, 155, 240, 240, 155, 155])
        frames = ((True, bar_frame(round(y), -.25 * i)) for i, y in enumerate(heights))
        with patch("src.sleeve_tracking.cv2.VideoCapture") as capture:
            capture.return_value.read.side_effect = frames
            track = track_sleeve("rotating", np.arange(100) / 30)
        self.assertIsNotNone(track)
        self.assertEqual(len(track.peaks), 1)
        self.assertTrue(75 <= track.peaks[0] <= 82)
        np.testing.assert_allclose(track.points[:, 0], 180, atol=4)
        np.testing.assert_allclose(track.points[:, 1], heights, atol=4)

    def test_moving_camera_keeps_the_foreground_bar(self):
        movie = Path(__file__).resolve().parents[1] / "data/bench_press/现场卧推_1.mp4"
        if not movie.exists() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("需要本地绕拍素材和 FFmpeg")
        if hashlib.sha256(movie.read_bytes()).hexdigest() != (
            "91af3b5c017a85ceb0d79f59e9df6e2ee0cc88fbf6a297fa390a931228cbaee4"
        ):
            self.skipTest("本地素材已重新编号")
        with TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp))) as api:
            with movie.open("rb") as stream:
                info = api.post("/videos", files={"file": ("test.mp4", stream, "video/mp4")}).json()
            data = dict(video_id=info["video_id"], automatic=True)
            with patch("src.web_app.configured_selector") as service:
                seed = api.post("/tracking/auto-seed", json=data).json()
                service.assert_not_called()
            self.assertEqual(seed["start_frame"], 0)
            query = dict(video_id=data["video_id"], **seed)
            for rep, (low, high) in enumerate([(6.9, 8.1), (10.7, 11.5), (14.3, 15.0)], 1):
                reply = api.post("/events/query", json=dict(query, rep=rep))
                self.assertEqual(reply.status_code, 200, reply.text)
                result = reply.json()
                self.assertEqual(result["available_repetitions"], 3)
                self.assertTrue(low <= result["auto_time_seconds"] <= high)
            points = result["track_points"]
            self.assertEqual(len(points), len(info["frame_times"]))
            self.assertNotIn(None, points)
            for i, x, y in [(0, 308, 368), (359, 464, 282), (510, 394, 484)]:
                self.assertAlmostEqual(points[i][0], x, delta=50)
                self.assertAlmostEqual(points[i][1], y, delta=30)
            self.assertEqual(api.post("/events/query", json=dict(query, rep=4)).status_code, 404)
            moved = dict(query, rep=1, box=[10, 10, 40, 40])
            self.assertEqual(api.post("/events/query", json=moved).status_code, 422)
            select = Mock(side_effect=[{"candidate_id": "A"}, {
                "candidate_id": "A", "connected_to_bar": True, "moves_with_bar": True,
            }])
            with patch("src.web_app.configured_selector", return_value=select):
                assisted = api.post("/tracking/auto-seed", json=dict(data, model_assist=True)).json()
            self.assertEqual(select.call_count, 2)
            self.assertTrue(assisted["model_assisted"])
            self.assertEqual(assisted["box"], seed["box"])
            reject = Mock(side_effect=[{"candidate_id": "A"}, {
                "candidate_id": "A", "connected_to_bar": True, "moves_with_bar": False,
            }])
            with patch("src.web_app.configured_selector", return_value=reject):
                denied = api.post("/tracking/auto-seed", json=dict(data, model_assist=True))
            self.assertEqual(denied.status_code, 422)
            self.assertIn("未确认", denied.json()["detail"])
