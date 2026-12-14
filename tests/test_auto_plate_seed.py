import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.auto_plate_seed import verified_plate_box


class AutoPlateSeedTest(unittest.TestCase):
    def test_shaft_rank_prefers_visible_coverage_over_short_trial(self):
        from src.auto_plate_seed import shaft_trial_rank

        complete = np.column_stack((np.arange(80), np.arange(80)))
        gap = complete.copy()
        gap[35:45] = -1
        self.assertGreater(shaft_trial_rank(complete), shaft_trial_rank(gap))
        self.assertGreater(shaft_trial_rank(gap), shaft_trial_rank(complete[:45]))

    def test_round_rod_end_moves_while_matching_background_end_stays_still(self):
        from src.auto_plate_seed import verified_shaft_box
        rows = np.r_[np.full(12, 65), np.linspace(65, 122, 20),
                     np.linspace(122, 65, 20), np.full(16, 65)].astype(int)
        frames = np.full((len(rows), 180, 320), 45, np.uint8)
        for image, y in zip(frames, rows):
            for x, cy in [(80, y), (220, 60)]:
                cv2.line(image, (x - 32, cy + 5), (x, cy), 150, 3)
                cv2.circle(image, (x, cy), 6, 220, -1)
                cv2.circle(image, (x, cy), 3, 65, 1)
        box = verified_shaft_box(frames, np.arange(len(rows)) / 25,
                                 [np.eye(3)] * len(rows), 640, 360)
        self.assertIsNotNone(box)
        self.assertLess(abs(box[0] + box[2] / 2 - 160), 6)
        self.assertLess(abs(box[1] + box[3] / 2 - 130), 6)

    def test_sweep_verification_skips_short_background_motion_and_checks_another_bar(self):
        frames = np.zeros((60, 360, 640), dtype=np.uint8)
        frames[:, 30:40] = 100
        background_box = (100, 70, 30, 36)
        plate_box = (480, 110, 30, 36)
        short_motion = np.r_[np.full(30, 120), np.full(30, 90)]
        bar_motion = np.r_[np.full(30, 250), np.full(30, 120)]

        with (
            patch("src.auto_plate_seed.bar_axis_candidates", return_value=iter([
                ((40, 80, 0), frames[0]), ((30, 120, .2), frames[0]),
            ])),
            patch("src.auto_plate_seed.plate_candidates", side_effect=[[background_box], [plate_box]]),
            patch("src.auto_plate_seed.track_plate", side_effect=[short_motion, bar_motion, bar_motion]),
        ):
            result = verified_plate_box(frames, np.arange(len(frames)) / 25,
                                        1920, 1080, swept=True, original_frames=frames)

        self.assertEqual(result, (1440, 330, 90, 108))

    def test_selects_the_plate_at_the_visible_end_of_a_steep_bar(self):
        rows = np.r_[np.full(16, 140), np.linspace(140, 74, 12), np.full(16, 74),
                     np.linspace(74, 140, 12), np.full(20, 140)].astype(int)
        frames = np.full((len(rows), 380, 244), 25, dtype=np.uint8)
        for frame, row in zip(frames, rows):
            cv2.ellipse(frame, (25, row), (14, 42), 14, 0, 360, 125, -1)
            cv2.ellipse(frame, (25, row), (14, 42), 14, 0, 360, 185, 2)
            cv2.circle(frame, (25, row), 7, 225, -1)
            cv2.line(frame, (25, row), (240, row + 106), 210, 5)
            cv2.ellipse(frame, (80, row + 104), (17, 42), -18, 0, 360, 175, -1)

        box = verified_plate_box(frames, np.arange(len(frames)) / 25, 488, 760)

        self.assertIsNotNone(box)
        x, y, width, height = box
        self.assertLess(abs(x + width / 2 - 50), 24)
        self.assertLess(abs(y + height / 2 - 280), 24)
