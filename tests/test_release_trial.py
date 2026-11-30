import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

if importlib.util.find_spec("lerobot"):
    from hardware import release_trial


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class ReleaseTrialTest(unittest.TestCase):
    def test_retention_keeps_premark_and_later_frames_after_crossing_guard(self):
        import cv2
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        folder = Path(__file__).resolve().parents[1] / "experiments/2026-11-28-tilt"
        with patch.object(sys, "path", [str(folder), *sys.path]):
            from retention_baseline import CameraLog
        stream = release_trial.Stream("wrist", "")
        ok, jpg = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertTrue(ok)
        center = np.array([1., -1.])
        observer = SimpleNamespace(observe=lambda image, det: (det, None))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            log = CameraLog(stream, out, 10., observer, center)
            try:
                for stamp, point in [(9., [45., 0.]), (10., [30., 0.]), (11., [24., 32.]),
                                     (39., [3., 1.]), (40., [1., 0.]), (41., [np.nan, np.nan])]:
                    stream.rows.append((stamp, jpg, center + point))
                    log.drain()
                self.assertEqual(log.first_guard, 1.)
                self.assertEqual(log.last_seen, 30.)
                log.drain()
            finally:
                log.stack.close()
            first = np.loadtxt(out / "wrist-0000.csv", delimiter=",", skiprows=1)
            second = np.loadtxt(out / "wrist-0001.csv", delimiter=",", skiprows=1)
            np.testing.assert_array_equal(first[:, 0], [9., 10., 11., 39.])
            np.testing.assert_array_equal(second[:, 0], [40., 41.])
            self.assertEqual((out / "wrist-0001.mjpg").stat().st_size, 2 * jpg.nbytes)

    def test_unmarked_placement_keeps_both_videos_without_release_time(self):
        import cv2

        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        times = [10., 10.1, 10.2]
        streams = {}
        for name in ("side", "wrist"):
            stream = release_trial.Stream(name, "")
            det = np.array([0., 0., 1., 1.]) if name == "wrist" else None
            stream.rows.extend((t, jpg, det) for t in times)
            stream.latest = (times[-1], frame, det)
            streams[name] = stream

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            release_trial.save_capture(out, streams, release_trial.Trial(stationary=True),
                                       out / "reference.npz", marker_source="unmarked")
            with np.load(out / "capture.npz") as capture:
                self.assertEqual(capture["trial_mode"].item(), "placement")
                self.assertEqual(capture["marker_source"].item(), "unmarked")
                self.assertNotIn("manual_done_host_s", capture)
                self.assertNotIn("marker_host_s", capture)
                self.assertEqual(capture["det"].shape, (3, 4))
                for name in streams:
                    np.testing.assert_array_equal(capture[name + "_host_s"], times)
                    video = cv2.VideoCapture(str(out / (name + ".mp4")))
                    try:
                        for _ in times:
                            self.assertTrue(video.read()[0])
                        self.assertFalse(video.read()[0])
                    finally:
                        video.release()

    def test_stationary_release_accepts_first_marker_without_optical_center(self):
        trial = release_trial.Trial(stationary=True)
        self.assertTrue(trial.mark(10.))
        self.assertIsNone(trial.center)
        self.assertFalse(trial.mark(11.))
        self.assertEqual(trial.marked, 10.)

    def test_trim_invalidates_previous_center_and_blocks_mark_until_reconfirmed(self):
        trial = release_trial.Trial()
        trial.confirm(10., np.array([1., 2.]))
        trial.trimmed(12.)
        self.assertIsNone(trial.center)
        self.assertFalse(trial.mark(13.))
        trial.confirm(15., np.array([3., 4.]))
        self.assertTrue(trial.mark(16.))
        self.assertFalse(trial.mark(17.))

    def test_center_requires_recent_settled_visible_frames_since_trim(self):
        times = np.arange(24) / 10
        detections = np.tile([0., 0., 1., 1.], (24, 1))
        h = np.eye(3)
        rows = list(zip(times, [None]*24, detections))
        release_trial.center_samples(rows, 2.31, 0., h)
        with self.assertRaises(ValueError):
            release_trial.center_samples(rows, 2.31, 2., h)
        detections[-1, 0] = .8
        with self.assertRaises(ValueError):
            release_trial.center_samples(rows, 2.31, 0., h)
        detections[-1, 3] = 0.
        with self.assertRaises(ValueError):
            release_trial.center_samples(rows, 2.31, 0., h)
