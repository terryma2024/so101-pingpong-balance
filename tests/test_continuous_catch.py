import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/2026-11-28-tilt"
with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
    from continuous_wrist_catch import ContinuousCatch, RollingState, settings


class ContinuousWristCatchTest(unittest.TestCase):
    def test_state_estimate_uses_distinct_exposures_and_compensates_delay(self):
        enc = np.array([2089, 2344])
        state = RollingState([9.0, 0.0], enc)
        for i in range(20):
            now = i / 30
            frame = (i // 2) * 2 / 30 - 0.06
            xy = np.array([9 - 10 * frame, 4 * frame])
            p, v, _ = state.update(now, frame, xy, enc)
            if i > 8:
                np.testing.assert_allclose(p, [9 - 10 * now, 4 * now], atol=1e-7)
                np.testing.assert_allclose(v, [-10.0, 4.0], atol=1e-7)

    def test_quiet_window_holds_through_one_noisy_frame_at_boundary(self):
        cfg, motors = settings()
        with np.load(EXPERIMENT / "nov30-continuous-latch-hil.npz") as z:
            # The deployed first latch restarted a stationary simulated ball on this frame.
            restart = np.flatnonzero(z["phase"] == "restart")[0]
            self.assertLess(np.linalg.norm(z["true_mm"][restart]), 6.0)
            self.assertGreater(np.linalg.norm(z["seen_mm"][restart]), 6.0)
            policy = ContinuousCatch(
                [9.0, 0.0], z["start"], z["hold"], motors, capture=True, **cfg["selected"]
            )
            for i in range(restart + 1):
                target = policy.command(
                    z["t"][i], z["frame_s"][i] - 0.04, z["seen_mm"][i],
                    z["encoder"][i], z["goal"][i],
                )
            self.assertEqual(policy.phase, "capture")
            np.testing.assert_array_equal(target, z["goal"][restart])

    def test_real_encoder_and_camera_records_reproduce_all_written_goals(self):
        config = json.loads((EXPERIMENT / "nov30-continuous-catch.json").read_text())[
            "selected"
        ]
        motors = [
            json.loads((EXPERIMENT / "nov30-rebound-screen.json").read_text())[
                "empty_fit_parameters"
            ],
            json.loads((EXPERIMENT / "servo-brake-transfer.json").read_text())["pitch"][
                "parameter"
            ],
        ]
        for archive, recover, capture, compensate in (
            ("nov30-continuous-hil", False, False, False),
            ("nov30-continuous-restart-hil", True, False, False),
            ("nov30-continuous-median-hil", True, True, False),
            ("nov30-continuous-compensated-hil", True, True, True),
            ("nov30-continuous-right8-hil", True, True, True),
            ("nov30-continuous-right8p5-hil", True, True, True),
        ):
            with (
                self.subTest(archive=archive),
                np.load(EXPERIMENT / (archive + ".npz")) as z,
            ):
                policy = ContinuousCatch(
                    z["true_mm"][0],
                    z["start"],
                    z["hold"],
                    motors,
                    **dict(config, recover=recover, capture=capture, compensate_capture=compensate),
                )
                for i in range(len(z["t"]) - 1):
                    g = z["goal"][i]
                    target = policy.command(
                        z["t"][i],
                        z["frame_s"][i] - 0.04,
                        z["seen_mm"][i],
                        z["encoder"][i],
                        g,
                    )
                    np.testing.assert_array_equal(
                        g + np.clip(target - g, -2, 2), z["written"][i]
                    )
                    self.assertEqual(policy.phase, z["phase"][i])
