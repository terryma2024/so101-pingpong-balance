"""Measure center dwell in a real five-axis push trial using fresh wrist frames."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim.fan_tray import RETURN_RADIUS_MM


class CenterDwell:
    """Count fresh in-center observations following a measured excursion."""

    def __init__(self):
        self.longest_seconds = 0.
        self.first_exit = None
        self.start = None
        self.last = None

    @property
    def seconds(self):
        return 0. if self.start is None else self.last-self.start

    def update(self, stamp, radius_mm):
        if not np.isfinite(stamp) or (self.last is not None and stamp < self.last):
            raise ValueError("expected monotonic finite frame times")
        if stamp == self.last:
            return None
        visible = np.isfinite(radius_mm)
        if visible and radius_mm > RETURN_RADIUS_MM and self.first_exit is None:
            self.first_exit = stamp
        inside = visible and radius_mm <= RETURN_RADIUS_MM and self.first_exit is not None
        gap = self.last is not None and stamp-self.last > .25
        closed = None
        if self.start is not None and (gap or not inside):
            closed = [self.start,self.last]
            self.start = None
        if inside and self.start is None:
            self.start = stamp
        self.last = stamp
        self.longest_seconds = max(self.longest_seconds, self.seconds)
        return closed


def center_intervals(times, radii, push_s, release_s, *, next_contact_s=None):
    if not np.isfinite([release_s,push_s]).all() or release_s < push_s:
        raise ValueError("expected finite push and release times in chronological order")
    if next_contact_s is not None and (not np.isfinite(next_contact_s) or next_contact_s <= release_s):
        raise ValueError("next hand contact must follow release")
    dwell = CenterDwell()
    spans = []
    for t, radius in zip(times, radii, strict=True):
        if t < release_s:
            continue
        if next_contact_s is not None and t >= next_contact_s:
            break
        closed = dwell.update(t,radius)
        if closed is not None:
            spans.append(closed)
    if dwell.start is not None:
        spans.append([dwell.start,dwell.last])
    return spans


def retention_result(longest_center_s, *, settled_s, release_s, last_on_tray_s, next_contact_s=None):
    """Score two strict thresholds on the same continuous, video-verified placement."""
    if not np.isfinite([settled_s, release_s, last_on_tray_s, longest_center_s]).all():
        raise ValueError("retention times must be finite")
    if not settled_s <= release_s <= last_on_tray_s or longest_center_s < 0:
        raise ValueError("expected settled, released, and last-on-tray times in order")
    end = last_on_tray_s
    if next_contact_s is not None:
        if not np.isfinite(next_contact_s) or next_contact_s <= release_s:
            raise ValueError("next contact must follow release")
        end = min(end, next_contact_s)
    retained = end - settled_s
    free = end - release_s
    return dict(settled_s=settled_s, last_verified_on_tray_s=last_on_tray_s,
                retained_from_settled_s=retained, retained_from_release_s=free,
                passed_from_settled=bool(longest_center_s > 10. and retained > 60.),
                passed_from_release=bool(longest_center_s > 10. and free > 60.))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("side_times", type=Path)
    p.add_argument("--push-s", type=float, required=True, help="push onset from synchronized side video")
    p.add_argument("--release-s", type=float, required=True, help="last ball contact seen on side video")
    p.add_argument("--next-contact-s", type=float, help="exclude frames from the next external contact onward")
    p.add_argument("--settled-s", type=float, help="first verified settled center frame on the continuous side recording")
    p.add_argument("--last-on-tray-s", type=float, help="last frame verifying continuous retention on the fan")
    a = p.parse_args()
    if (a.settled_s is None) != (a.last_on_tray_s is None):
        p.error("give both side-video retention endpoints")
    with np.load(a.log) as z:
        if str(z['control_input']) != 'centroid_five_axis_ppo' or not np.isfinite(z['last_command_s']):
            p.error("expected a live five-axis PPO log")
        valid = ~z['mode'] & (z['t'] <= z['last_command_s'])
        times, idx = np.unique(z['frame_s'][valid], return_index=True)
        radius = np.linalg.norm(z['est'][valid][idx, :2], axis=1) * 80.
        seen = z['det'][valid][idx, 3] > 0
        if 'command_sent' in z:
            seen &= z['command_sent'][valid][idx]
        radius[~seen] = np.nan
        side = np.load(a.side_times) - z['start_host_s']
        scored = np.ones(len(times), dtype=bool)
        if a.settled_s is not None:
            if not side[0] <= a.settled_s <= a.push_s <= a.release_s <= a.last_on_tray_s <= side[-1]:
                p.error("the side recording must cover the ordered retention, push and release timestamps")
            scored &= times <= a.last_on_tray_s
        spans = center_intervals(times[scored], radius[scored], a.push_s, a.release_s, next_contact_s=a.next_contact_s)
        end = times[-1]
        result = dict(return_radius_mm=RETURN_RADIUS_MM, log=str(a.log), controller=str(z['controller_sha256']),
                      push_s=a.push_s, release_s=a.release_s, next_contact_s=a.next_contact_s, last_active_frame_s=end,
                      stop=str(z['why']), longest_center_s=max((b-a for a,b in spans), default=0.),
                      spans_over_10_s=[[a,b] for a,b in spans if b-a>10.],
                      spans_over_60_s=[[a,b] for a,b in spans if b-a>60.],
                      side_covers_push_to_end=bool(side[0] <= a.push_s <= a.release_s <= end <= side[-1]),
                      side_max_frame_gap_s=float(np.max(np.diff(side))))
        if a.settled_s is not None:
            result.update(retention_result(result["longest_center_s"], settled_s=a.settled_s, release_s=a.release_s,
                                           last_on_tray_s=a.last_on_tray_s, next_contact_s=a.next_contact_s))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
