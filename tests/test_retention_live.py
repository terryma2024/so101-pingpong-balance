import importlib.util
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/2026-11-28-tilt"
if importlib.util.find_spec("lerobot"):
    with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
        import retention_live as live


class WristBus:
    def __init__(self):
        self.goal = np.array([2093, 2319])
        self.enc = np.array([2090, 2344])

    def read(self, register, axis, **kwargs):
        pair = self.enc if register == "Present_Position" else self.goal
        return pair[live.AXES.index(axis)]

    def write(self, register, axis, value, **kwargs):
        assert register == "Goal_Position"
        self.goal[live.AXES.index(axis)] = value

    def sync_read(self, register, **kwargs):
        return {a: int(register == "Torque_Enable") for a in live.AXES}


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class RetentionLiveTest(unittest.TestCase):
    def test_live_commands_reproduce_the_complete_real_wrist_hil_trace(self):
        bus = WristBus()
        policy = live.LiveBrake(bus.enc, bus.goal, io.StringIO())
        wrist = SimpleNamespace(first_guard=None, first_missing=None, samples=[])
        side = SimpleNamespace(first_missing=None)
        with np.load(EXPERIMENT / "nov30-retention-hil.npz") as trace:
            rows = trace["brake"]
        with patch.object(live.time, "monotonic", side_effect=lambda: now):
            for row in rows:
                now, frame = row["elapsed_s"], row["frame_s"]
                side.last = side.last_seen = now
                wrist.last = frame
                if not wrist.samples or frame > wrist.samples[-1][0]:
                    wrist.samples = [s for s in wrist.samples if s[0] >= frame-.24]
                    wrist.samples.append((frame, np.array([row["seen_right_mm"], row["seen_tip_mm"]])))
                bus.enc[:] = [row["roll"], row["pitch"]]
                policy.step(bus, dict.fromkeys(live.AXES, 70), 0., wrist, side, now)
                np.testing.assert_array_equal(bus.goal, [row["roll_requested"], row["pitch_requested"]])
        self.assertEqual(policy.changes, 30)
        self.assertIsNone(policy.stopped)

    def test_guard_or_lost_view_stops_future_commands_after_reacquisition(self):
        for attr, camera in [("first_guard", "wrist"), ("first_missing", "wrist"), ("first_missing", "side")]:
            with self.subTest(attr=attr, camera=camera):
                bus = WristBus()
                policy = live.LiveBrake(bus.enc, bus.goal, io.StringIO())
                wrist = SimpleNamespace(last=.2, first_guard=None, first_missing=None,
                                        samples=[(t, np.array([40*t, 0.])) for t in (0., .1, .2)])
                side = SimpleNamespace(last=.2, last_seen=.2, first_missing=None)
                stream = wrist if camera == "wrist" else side
                setattr(stream, attr, .2)
                policy.step(bus, {}, 0., wrist, side, .2)
                setattr(stream, attr, None)
                policy.step(bus, {}, 0., wrist, side, .21)
                self.assertEqual(policy.first_stop_host_s, .2)
                self.assertEqual(policy.changes, 0)
                np.testing.assert_array_equal(bus.goal, [2093, 2319])
