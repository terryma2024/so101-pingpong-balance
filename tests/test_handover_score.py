import unittest

import numpy as np

from hardware.handover_score import CenterDwell, center_intervals


class HandoverScoreTests(unittest.TestCase):
    def test_twenty_mm_is_inside_and_requires_a_prior_strict_exit(self):
        times = np.arange(6) * .1
        radii = [0., 15., 20., 20.01, 20., 19.]
        np.testing.assert_allclose(center_intervals(times, radii, 0., 0.), [[.4,.5]])

    def test_two_strict_conditions_in_one_verified_free_interval(self):
        from hardware.handover_score import retention_result

        for center_s, end, expected in [(10., 66., False), (10.1, 65., False), (10.1, 65.1, True)]:
            with self.subTest(center=center_s, end=end):
                result = retention_result(center_s, settled_s=1., release_s=5., last_on_tray_s=end)
                self.assertEqual(result["passed_from_release"], expected)
                self.assertEqual(result["passed_from_settled"], center_s > 10. and end-1. > 60.)
        result = retention_result(10.1, settled_s=1., release_s=5., last_on_tray_s=67., next_contact_s=12.)
        self.assertFalse(result["passed_from_settled"])
        self.assertFalse(result["passed_from_release"])
        self.assertAlmostEqual(result["retained_from_release_s"], 7.)

    def test_hold_starts_after_exit_release_and_reentry_and_splits_at_frame_gap(self):
        times = np.r_[np.arange(0, 4, .1), np.arange(4.8, 67, .1)]
        radii = np.where((times > .6) & (times < 2.0), 24., 4.)
        spans = center_intervals(times, radii, .5, 1.7)
        self.assertEqual(len(spans), 2)
        np.testing.assert_allclose(spans, [[2.0, 3.9], [4.8, 66.9]], atol=.11)

    def test_stationary_ball_and_pre_push_excursion_do_not_qualify(self):
        times = np.arange(0., 75., .05)
        radii = np.where(times < 1., 22., 1.)
        self.assertEqual(center_intervals(times, radii, 4., 5.), [])

    def test_live_counter_restarts_after_lost_frame_or_unobserved_gap(self):
        dwell = CenterDwell()
        for t,r in [(1.,22.),(1.05,6.),(1.10,6.),(1.10,6.)]:
            dwell.update(t,r)
        self.assertAlmostEqual(dwell.seconds,.05)
        self.assertEqual(dwell.first_exit,1.)
        dwell.update(1.15,np.nan)
        dwell.update(1.20,5.)
        self.assertEqual(dwell.seconds,0.)
        self.assertAlmostEqual(dwell.longest_seconds,.05)
        dwell.update(1.6,5.)
        self.assertEqual(dwell.seconds,0.)
        self.assertAlmostEqual(dwell.longest_seconds,.05)
        dwell.update(1.65,5.)
        self.assertAlmostEqual(dwell.seconds,.05)

    def test_later_hand_contact_ends_scored_interval(self):
        times = np.arange(0,80.,.05)
        radii = np.where((times>=5.) & (times<6.),24.,3.)
        spans = center_intervals(times,radii,4.,5.,next_contact_s=15.)
        np.testing.assert_allclose(spans,[[6.,14.95]])
