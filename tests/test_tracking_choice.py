import unittest

from src.tracking_choice import choose_verified_tracking, resolve_tracking_choice


class TrackingChoiceTest(unittest.TestCase):
    def setUp(self):
        self.candidates = {
            "A": {"tracking": "shaft", "box": [120, 80, 24, 24], "start_frame": 0},
            "B": {"tracking": "plate", "box": [240, 96, 60, 72], "start_frame": 12},
        }

    def test_known_id_uses_the_original_candidate(self):
        choice = {"candidate_id": "B", "box": [0, 0, 0, 0]}
        self.assertEqual(resolve_tracking_choice(self.candidates, choice), self.candidates["B"])

    def test_invalid_id_is_rejected(self):
        for choice in ({"candidate_id": "C"}, {"candidate_id": []}, {}):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                resolve_tracking_choice(self.candidates, choice)

    def test_null_id_means_no_reliable_choice(self):
        self.assertIsNone(resolve_tracking_choice(self.candidates, {"candidate_id": None}))

    def test_unavailable_choice_does_not_start_tracking(self):
        def unexpected_call(_):
            self.fail("没有合适候选时，不应启动试跟")

        for candidate_id in ("C", None):
            with self.subTest(candidate_id=candidate_id):
                self.assertIsNone(choose_verified_tracking(
                    self.candidates, {"candidate_id": candidate_id}, unexpected_call,
                ))

    def test_candidate_is_returned_only_after_tracking_passes(self):
        for passed in (True, False):
            with self.subTest(passed=passed):
                result = choose_verified_tracking(self.candidates, {"candidate_id": "B"}, lambda _: passed)
                self.assertEqual(result, self.candidates["B"] if passed else None)
