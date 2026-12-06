import unittest

import cv2
import numpy as np

from src.camera_motion import CameraMotion, points_in_reference
from src.probe_bench_alignment import find_visible_peaks


class CameraMotionTest(unittest.TestCase):
    def test_camera_movement_does_not_count_as_a_repetition(self):
        rng = np.random.default_rng(5)
        background = cv2.GaussianBlur(rng.integers(0, 255, (180, 256), dtype=np.uint8), (5, 5), 0)
        down = np.rint(np.linspace(0, 32, 13)).astype(int)
        offsets = np.r_[np.zeros(15, int), down, np.full(15, 32), down[::-1], np.zeros(15, int)]
        times = np.arange(len(offsets)) / 30
        observed = np.column_stack((np.full(len(offsets), 100), 65 + offsets))
        self.assertEqual(len(find_visible_peaks(times, observed)[0]), 1)

        motion = CameraMotion()
        maps = [
            motion.update(cv2.warpAffine(background, np.float32([[1, 0, 0], [0, 1, shift]]),
                                         (256, 180), borderMode=cv2.BORDER_REFLECT))
            for shift in offsets
        ]
        corrected = points_in_reference(observed, maps)
        np.testing.assert_allclose(corrected[:, 1], 65, atol=1.0)
        with self.assertRaisesRegex(ValueError, "motion .* too small"):
            find_visible_peaks(times, corrected)

        plate = observed.copy()
        plate[:, 1] += offsets
        relative_plate = points_in_reference(plate, maps)
        peaks, _ = find_visible_peaks(times, relative_plate)
        self.assertEqual(len(peaks), 1)
        self.assertGreater(peaks[0], np.argmax(offsets))

    def test_reprojection_preserves_tracking_gaps(self):
        path = np.array([[10, 22], [-2, -2], [10, 20]])
        shift = np.array([[1, 0, 0], [0, 1, 30], [0, 0, 1]])
        corrected = points_in_reference(path, [np.eye(3), shift, shift])
        np.testing.assert_array_equal(corrected, [[10, 22], [-2, -2], [10, -10]])
