import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.tracking_assist import assisted_seed, confirms_bar_motion, equipment_hint, motion_evidence
from src.tracking_relay import merge_bar_paths
from src.probe_bench_alignment import find_visible_peaks


class TrackingAssistTest(unittest.TestCase):
    def test_model_must_confirm_connection_and_motion_for_same_candidate(self):
        accepted = {"candidate_id": "A", "connected_to_bar": True, "moves_with_bar": True}
        self.assertTrue(confirms_bar_motion(accepted, "A"))
        for change in ({"candidate_id": "B"}, {"connected_to_bar": False},
                       {"moves_with_bar": False}, {"connected_to_bar": "true"}):
            with self.subTest(change=change):
                self.assertFalse(confirms_bar_motion({**accepted, **change}, "A"))

    def test_evidence_includes_start_and_four_time_ordered_motion_frames(self):
        frames = np.zeros((12, 60, 80), dtype=np.uint8)
        path = np.column_stack((np.full(12, 40), np.arange(20, 32)))
        images = motion_evidence(frames, np.arange(12) / 30, path, path, (35, 15, 11, 11), "A")
        self.assertEqual(len(images), 5)
        self.assertTrue(all(image.startswith("data:image/jpeg;base64,") for image in images))

    def test_only_complete_motion_candidates_are_sent_with_equipment_hint(self):
        frames = [np.zeros((60, 80), dtype=np.uint8) for _ in range(24)]
        times = np.arange(24) / 30
        path = np.column_stack((np.full(24, 25), np.arange(20, 44)))
        rims = np.array([[[55, 25, 7], [25, 25, 8]]])
        select = Mock(side_effect=[
            {"candidate_id": "B"},
            {"candidate_id": "B", "connected_to_bar": True, "moves_with_bar": True, "bar_equipment": "plates"},
        ])
        with (
            patch("src.tracking_assist.stream_seed_frames", return_value=((i, frame) for i, frame in enumerate(frames))),
            patch("src.tracking_assist.cv2.HoughCircles", side_effect=[rims, None]),
            patch("src.tracking_assist.bar_axis_candidates", return_value=()),
            patch("src.tracking_assist.cv2.goodFeaturesToTrack", return_value=None),
            patch("src.tracking_assist.trial_candidate", side_effect=[None, (path, path, 12)]),
            patch("src.tracking_assist.equipment_evidence", return_value="plates") as classify,
        ):
            result = assisted_seed("test.mp4", 160, 120, times, select)
        self.assertEqual(result["box"], [40, 40, 20, 20])
        self.assertEqual(result["equipment_hint"], "plates")
        self.assertEqual(select.call_args_list[0].kwargs["candidate_ids"], ("B",))
        self.assertEqual(select.call_args_list[0].kwargs["equipment"], "unknown")
        self.assertEqual(select.call_args_list[1].kwargs["verify"], "B")
        classify.assert_called_once()

    def test_local_equipment_hint_requires_two_separate_points_in_the_same_frame(self):
        self.assertEqual(equipment_hint({0: [(80, "plates"), (160, "plates")]}, 400), "plates")
        self.assertEqual(equipment_hint({0: [(80, "empty"), (160, "empty")]}, 400), "empty")
        self.assertEqual(equipment_hint({0: [(80, "plates"), (100, "plates")]}, 400), "unknown")
        self.assertEqual(equipment_hint({0: [(80, "plates")], 25: [(160, "plates")]}, 400), "unknown")

    def test_handoff_calibrates_height_without_counting_a_new_rep(self):
        rows = np.r_[np.full(12, 100), np.linspace(100, 50, 15), np.full(14, 50), np.full(12, 100)]
        times = np.arange(len(rows)) / 30
        primary = np.column_stack((np.full(23, 70), rows[:23]))
        alternate = np.column_stack((np.full(len(rows) - 9, 200), rows[9:] + 60))
        points, heights, switched = merge_bar_paths(times, primary, primary, alternate, alternate, 9, 23)
        self.assertEqual(switched, 23)
        self.assertEqual(points[23, 0], 200)
        np.testing.assert_allclose(heights, rows)
        self.assertEqual(len(find_visible_peaks(times, points, corrected_rows=heights)[0]), 1)

    def test_handoff_without_common_motion_preserves_gap(self):
        times = np.arange(40) / 30
        primary = np.column_stack((np.full(18, 70), np.full(18, 100)))
        alternate = np.column_stack((np.full(22, 200), np.full(22, 40)))
        points, heights, switched = merge_bar_paths(times, primary, primary, alternate, alternate, 18, 18)
        self.assertEqual(switched, 19)
        np.testing.assert_array_equal(points[18], [-1, -1])
        self.assertEqual(find_visible_peaks(times, points, corrected_rows=heights), ([], [(18, 19)]))
