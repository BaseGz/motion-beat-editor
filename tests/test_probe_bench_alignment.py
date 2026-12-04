import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from src import probe_bench_alignment


class BenchProbeTest(unittest.TestCase):
    def test_bar_mode_rejects_a_track_clipped_by_the_box_edges(self):
        frames = np.zeros((60, 50, probe_bench_alignment.PROBE_WIDTH), dtype=np.uint8)
        frames[:30, :9, :] = 200
        frames[30:, -9:, :] = 200
        with patch.object(probe_bench_alignment.subprocess, "check_output", return_value=frames.tobytes()):
            with self.assertRaisesRegex(ValueError, "touches the edge"):
                probe_bench_alignment.bar_rows("example.mp4", (0, 80, 112, 50), frame_count=60)

    def test_does_not_count_a_leading_high_hold_without_a_low_phase(self):
        rows = np.array([125] * 8 + [108] * 30 + [130] * 8 + [150] * 20
                        + [124] * 4 + [102] * 25 + [150] * 20 + [102] * 25)
        times = np.arange(len(rows)) / 60

        self.assertEqual(probe_bench_alignment.find_peaks(times, rows), [70, 115])

    def test_does_not_count_a_shallow_dip_and_return_at_the_top(self):
        rows = np.array([150] * 20 + [102] * 25 + [123] * 8 + [102] * 25 + [150] * 20)
        times = np.arange(len(rows)) / 60

        self.assertEqual(probe_bench_alignment.find_peaks(times, rows), [20])

    def test_clip_range_is_limited_to_source_video(self):
        self.assertEqual(probe_bench_alignment.clip_bounds(0.75, 10, 2, 2), (0, 2.75))
        self.assertEqual(probe_bench_alignment.clip_bounds(9.5, 10, 2, 2), (7.5, 10))

    def test_tracking_follows_a_plate_through_height_changes(self):
        texture = np.random.default_rng(10).integers(30, 220, (9, 7), dtype=np.uint8)
        top_left_points = [(16, 24), (17, 20), (19, 15), (20, 11), (17, 17)]
        frames = np.full((len(top_left_points), 52, 52), 12, dtype=np.uint8)
        frames[:, 35:37] = 255
        for frame, (left, top) in zip(frames, top_left_points):
            frame[top:top + 9, left:left + 7] = texture

        rows = probe_bench_alignment.track_plate(iter(frames), (16, 24, 7, 9))

        np.testing.assert_array_equal(rows, [28, 24, 19, 15, 21])
        points = probe_bench_alignment.track_plate(iter(frames), (16, 24, 7, 9), return_points=True)
        np.testing.assert_array_equal(points, [[19, 28], [20, 24], [22, 19], [23, 15], [20, 21]])

    def test_tracking_reports_when_the_plate_leaves_the_search_area(self):
        frame = np.zeros((40, 40), dtype=np.uint8)
        frame[15:22, 15:22] = np.arange(49, dtype=np.uint8).reshape(7, 7)

        with self.assertRaisesRegex(ValueError, "Tracking lost at frame 2") as raised:
            probe_bench_alignment.track_plate(iter([frame, np.zeros_like(frame)]), (15, 15, 7, 7))
        self.assertEqual(raised.exception.frame_number, 2)

    def test_short_occlusion_recovers_same_plate_without_inventing_points(self):
        texture = np.random.default_rng(11).integers(30, 220, (17, 17), dtype=np.uint8)
        frames = np.zeros((11, 86, 78), dtype=np.uint8)
        frames[:2, 20:37, 24:41] = texture
        frames[5:, 38:55, 25:42] = texture
        points = probe_bench_alignment.track_plate(
            iter(frames), (24, 20, 17, 17), return_points=True, times=np.arange(len(frames)) / 10,
        )
        np.testing.assert_array_equal(points[:2], [[32, 28]] * 2)
        np.testing.assert_array_equal(points[2:5], [[-1, -1]] * 3)
        np.testing.assert_array_equal(points[5:], [[33, 46]] * 6)

    def test_late_reappearance_is_offered_for_manual_confirmation(self):
        texture = np.random.default_rng(12).integers(30, 220, (17, 17), dtype=np.uint8)
        frames = np.zeros((48, 86, 78), dtype=np.uint8)
        frames[:2, 20:37, 24:41] = texture
        frames[40:, 38:55, 25:42] = texture
        with self.assertRaises(probe_bench_alignment.PlateTrackingLost) as raised:
            probe_bench_alignment.track_plate(
                iter(frames), (24, 20, 17, 17), return_points=True, times=np.arange(len(frames)) / 10,
            )
        self.assertEqual(raised.exception.frame_number, 3)
        self.assertEqual(raised.exception.hint_frame_number, 41)

    def test_three_second_occlusion_recovers_and_skips_hidden_frames(self):
        texture = np.random.default_rng(13).integers(30, 220, (17, 17), dtype=np.uint8)
        frames = np.zeros((40, 86, 78), dtype=np.uint8)
        frames[:2, 20:37, 24:41] = texture
        frames[32:, 38:55, 25:42] = texture
        points = probe_bench_alignment.track_plate(
            iter(frames), (24, 20, 17, 17), return_points=True, times=np.arange(len(frames)) / 10,
        )
        np.testing.assert_array_equal(points[2:32], [[-1, -1]] * 30)
        np.testing.assert_array_equal(points[32:], [[33, 46]] * 8)

        # 长遮挡后只看清三帧时，仍需用户确认这个候选。
        with self.assertRaises(probe_bench_alignment.PlateTrackingLost) as raised:
            probe_bench_alignment.track_plate(
                iter(frames[:35]), (24, 20, 17, 17), return_points=True, times=np.arange(35) / 10,
            )
        self.assertEqual(raised.exception.hint_frame_number, 33)

    def test_reports_the_third_peak_as_json(self):
        samples = np.tile([150] * 20 + [120, 104] + [102] * 22, 3)
        times = np.arange(len(samples)) / 60
        output = io.StringIO()
        arguments = ["probe", "example.mp4", "--roi", "0", "0", "20", "100"]
        with (
            patch("sys.argv", arguments),
            patch.object(probe_bench_alignment, "frame_times", return_value=times),
            patch.object(probe_bench_alignment, "bar_rows", return_value=samples),
            redirect_stdout(output),
        ):
            probe_bench_alignment.main()

        result = json.loads(output.getvalue())
        self.assertEqual(result["reference_frame_index"], 109)
        self.assertEqual(len(result["candidates_seconds"]), 3)
        self.assertAlmostEqual(result["video_peak_seconds"] + result["audio_start_seconds"], 67)
