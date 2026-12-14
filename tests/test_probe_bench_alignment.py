import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import cv2
import numpy as np

from src import probe_bench_alignment


class BenchProbeTest(unittest.TestCase):
    def test_opening_ascent_needs_comparable_travel_to_a_complete_rep(self):
        for first_row, expected in [(180, [9, 60]), (160, [60])]:
            with self.subTest(first_row=first_row):
                rows = np.r_[np.linspace(first_row, 100, 10), np.repeat([100, 200, 100], [30, 20, 30])]
                times = np.arange(len(rows)) / 30
                self.assertEqual(
                    probe_bench_alignment.find_peaks(times, rows, allow_opening_ascent=True),
                    expected,
                )

    def test_shallow_heel_raise_is_not_counted_before_a_full_squat(self):
        positions = np.repeat([690, 535, 691, 975, 575], [65, 105, 12, 16, 15])
        times = np.arange(len(positions)) / 30

        self.assertEqual(probe_bench_alignment.find_peaks(times, positions), [198])

    def test_plate_geometry_accepts_stream_side_data(self):
        metadata = b'{"streams":[{"width":1920,"height":1080,"side_data_list":[{}]}]}'
        with patch.object(probe_bench_alignment.subprocess, "check_output", return_value=metadata):
            with self.assertRaisesRegex(ValueError, "exceeds the source frame"):
                probe_bench_alignment.plate_points("recording.mp4", (1910, 10, 20, 20), 2)

    def test_feature_tracking_follows_a_cluster_as_its_scale_changes(self):
        texture = np.random.default_rng(57).integers(30, 230, (25, 25), dtype=np.uint8)
        frames = []
        for i in range(8):
            frame = np.zeros((120, 120), dtype=np.uint8)
            size = 25 + i
            frame[30 + 2*i:30 + 2*i + size, 35:35 + size] = cv2.resize(texture, (size, size))
            frames.append(frame)
        path = probe_bench_alignment.track_local_features(iter(frames), (35, 30, 25, 25))
        np.testing.assert_allclose(path[:, 1], 42 + np.arange(8) * 2.5, atol=2)

    def test_shaft_reacquires_a_moving_target_after_a_brief_gap(self):
        texture = np.random.default_rng(42).integers(25, 240, (15, 15), dtype=np.uint8)
        frames = np.zeros((9, 175, 100), dtype=np.uint8)
        for index, top in enumerate([15, 23, 32, None, None, 62, 73, 84, 95]):
            if top is not None:
                frames[index, top:top + 15, 44:59] = texture
        points = probe_bench_alignment.track_plate(
            iter(frames), (44, 15, 15, 15), times=np.arange(9) / 25,
            return_points=True, adapt_template=True,
        )
        np.testing.assert_array_equal(points[:, 1], [22, 30, 39, -1, -1, 69, 80, 91, 102])

    def test_shaft_recovers_after_changing_height_while_occluded(self):
        texture = np.random.default_rng(39).integers(20, 240, (17, 17), dtype=np.uint8)
        frames = np.zeros((28, 240, 160), dtype=np.uint8)
        frames[:3, 35:52, 50:67] = texture
        frames[10:12, 35:52, 50:67] = texture  # 只短暂相似，不能接回。
        frames[19:, 88:105, 52:69] = texture
        points = probe_bench_alignment.track_plate(
            iter(frames), (50, 35, 17, 17), return_points=True,
            times=np.arange(len(frames)) / 25, adapt_template=True,
        )
        np.testing.assert_array_equal(points[3:19], np.tile([-1, -1], (16, 1)))
        np.testing.assert_array_equal(points[19:], np.tile([60, 96], (9, 1)))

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

    def test_selected_rod_end_stays_on_the_same_target_as_its_appearance_changes(self):
        texture = np.random.default_rng(30).integers(30, 220, (20, 20), dtype=np.uint8)
        texture = cv2.GaussianBlur(texture, (0, 0), 1.0)
        frames = []
        for index in range(30):
            angle = cv2.getRotationMatrix2D((9.5, 9.5), index * 1.7, 1)
            end = cv2.warpAffine(texture, angle, (20, 20), borderMode=cv2.BORDER_REPLICATE)
            frame = np.full((76, 76), 15, dtype=np.uint8)
            frame[35-index:55-index, 24:44] = end
            frames.append(frame)
        times = np.arange(len(frames)) / 25
        with self.assertRaises(probe_bench_alignment.PlateTrackingLost):
            probe_bench_alignment.track_plate(iter(frames), (24, 35, 20, 20), times=times)
        points = probe_bench_alignment.track_plate(
            iter(frames), (24, 35, 20, 20), times=times, return_points=True, adapt_template=True,
        )
        np.testing.assert_allclose(points[:, 0], 33, atol=2)
        np.testing.assert_allclose(points[:, 1], 44 - np.arange(len(frames)), atol=2)

    def test_fast_plate_uses_one_expansion_then_predicts_with_frame_timestamps(self):
        texture = np.random.default_rng(14).integers(30, 220, (11, 11), dtype=np.uint8)
        positions = [72, 62, 47, 38, 23]
        frames = np.zeros((len(positions), 96, 80), dtype=np.uint8)
        for frame, top in zip(frames, positions):
            frame[top:top + 11, 36:47] = texture

        with patch.object(probe_bench_alignment, "match_plate", wraps=probe_bench_alignment.match_plate) as match:
            rows = probe_bench_alignment.track_plate(
                iter(frames), (36, 72, 11, 11), times=np.array([0, .04, .10, .136, .196]),
            )

        np.testing.assert_array_equal(rows, np.array(positions) + 5)
        self.assertEqual([call.args[-1] for call in match.call_args_list],
                         [(9, 9), (18, 18), (9, 9), (9, 9), (9, 9)])

    def test_a_weak_match_in_the_wider_window_does_not_hide_tracking_loss(self):
        frame = np.zeros((64, 64), dtype=np.uint8)
        frame[20:31, 20:31] = np.arange(121, dtype=np.uint8).reshape(11, 11)
        candidates = [(20, 20, .63, False), (34, 37, .71, False)]
        with patch.object(probe_bench_alignment, "match_plate", side_effect=candidates):
            with self.assertRaises(probe_bench_alignment.PlateTrackingLost):
                probe_bench_alignment.track_plate(iter([frame, frame]), (20, 20, 11, 11))

    def test_fast_motion_expands_towards_the_predicted_path(self):
        texture = np.random.default_rng(16).integers(30, 220, (15, 15), dtype=np.uint8)
        positions = [20, 34, 59, 94, 134, 172]
        frames = np.zeros((len(positions), 220, 100), dtype=np.uint8)
        for frame, top in zip(frames, positions):
            frame[top:top + 15, 40:55] = texture
            frame[10:25, 70:85] = texture  # 靠近轨迹的静止干扰
        rows = probe_bench_alignment.track_plate(
            iter(frames), (40, 20, 15, 15), times=np.arange(len(frames)) / 24, adapt_template=True,
        )
        np.testing.assert_array_equal(rows, np.array(positions) + 7)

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

    def test_short_center_occlusion_can_follow_visible_parts_of_the_same_plate(self):
        rng = np.random.default_rng(17)
        texture = rng.integers(120, 160, (48, 48), dtype=np.uint8)
        texture[14:34, 14:34] = rng.integers(30, 235, (20, 20), dtype=np.uint8)
        positions = [65, 60, 54, 48, 42, 36, 30, 24, 18, 12, 10]
        frames = np.full((len(positions), 125, 120), 65, dtype=np.uint8)
        for index, top in enumerate(positions):
            frames[index, top:top + 48, 42:90] = texture
            if 2 <= index <= 6:
                frames[index, top + 14:top + 34, 56:76] = 0

        times = np.arange(len(frames)) / 30
        points = probe_bench_alignment.track_plate(
            iter(frames), (42, 65, 48, 48), return_points=True, times=times,
        )
        np.testing.assert_array_equal(points[:, 0], [65] * len(positions))
        np.testing.assert_array_equal(points[:, 1], np.array(positions) + 23)

        # 片子在局部遮挡时结束，缺少完整纹理再次确认，暂存点不能作为已确认轨迹。
        with self.assertRaises(probe_bench_alignment.PlateTrackingLost) as raised:
            probe_bench_alignment.track_plate(
                iter(frames[:6]), (42, 65, 48, 48), return_points=True, times=times[:6],
            )
        self.assertEqual(raised.exception.frame_number, 3)
        np.testing.assert_array_equal(raised.exception.points, [[65, 88], [65, 83]])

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
