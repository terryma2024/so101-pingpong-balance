import unittest

import numpy as np

from sim.env import BalanceEnv
from sim.retention_contact import Contact, held_fan, release


class RetentionContactTest(unittest.TestCase):
    def test_observing_beyond_guard_and_restoring_contact(self):
        env = BalanceEnv(tray="fan", wrist_model="my_follower")
        self.addCleanup(env.close)
        model, basis = held_fan(env, [1, -37, 15, 25, 3.65], [0., -1.25])
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
        friction, dimensions = model.geom_friction.copy(), model.geom_condim.copy()
        resting = release(model, basis, [5, 0], [0, 0], 1., 3., Contact(.08, .00035, .0008))
        self.assertIsNone(resting["last_support_s"])
        self.assertLess(resting["max_excursion_mm"], .5)
        np.testing.assert_array_equal(model.geom_friction, friction)
        np.testing.assert_array_equal(model.geom_condim, dimensions)
        native = release(model, basis, [5, 0], [0, 0], 1., 3., None)
        self.assertLess(native["first_true_40mm_s"], native["last_support_s"])
        self.assertLess(native["last_support_s"], 2.)
