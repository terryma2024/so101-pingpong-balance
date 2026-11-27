import unittest

import numpy as np

from sim.validate_follower import frame_schedule


class FrameScheduleTest(unittest.TestCase):
    def test_latest_host_receipt_only(self):
        stamps = np.array([20., 20.04, 20.09, 20.15])
        indices = frame_schedule(stamps, start=0, ticks=5)
        np.testing.assert_array_equal(indices, [0, 0, 1, 2, 2])
        shifted = frame_schedule(stamps, start=1, ticks=3)
        np.testing.assert_array_equal(shifted, [1, 1, 2])

    def test_reject_truncated_and_nonmonotonic_trace(self):
        for stamps in ([1., 1.01], [1., 1., 2.], [1., np.nan, 2.]):
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                frame_schedule(np.array(stamps), start=0, ticks=3)
