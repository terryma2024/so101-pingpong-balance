import unittest

import numpy as np

from sim import fan_tray
from sim.retention_surface import GRID, HALF, fan_spec


class CrossLobeSurfaceTest(unittest.TestCase):
    def test_rim_follows_the_linear_height_field_boundary_between_grid_nodes(self):
        def curved(p):
            return 0.16 * p @ p

        spec = fan_spec(outer_surface=curved)
        inner = []
        for mesh in spec.meshes:
            if mesh.name.endswith("_facet_0_0"):
                inner.append(np.asarray(mesh.uservert).reshape(-1, 3)[3])
        inner = np.asarray(inner)
        grid = np.linspace(-HALF, HALF, GRID)
        for axis in (0, 1):
            for side in (-HALF, HALF):
                edge = inner[np.isclose(inner[:, axis], side)]
                other = edge[:, 1 - axis]
                for coordinate in grid:
                    self.assertLess(np.min(abs(other - coordinate)), 1e-8)
                expected = np.interp(other, grid, 0.16 * (grid**2 + side**2))
                np.testing.assert_allclose(
                    edge[:, 2], fan_tray.THICKNESS / 2 + expected, atol=1e-8
                )
