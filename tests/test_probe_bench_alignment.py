import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from src import probe_bench_alignment


class BenchProbeTest(unittest.TestCase):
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
