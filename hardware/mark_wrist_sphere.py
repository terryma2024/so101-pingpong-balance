"""Capture the full-resolution wrist ball at the same marked, settled physical origin."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hardware.camera import open_camera
from perception.detector import TrackedOrange
from perception.wrist_sphere import project_features, sphere_pixels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zero_log", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--metric", type=Path, default=Path(__file__).with_name("my_follower_sphere.json"),
                   help="sphere metric for this mounting, prior to marking the current origin")
    p.add_argument("--camera", default="/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0")
    a = p.parse_args()
    with np.load(a.zero_log) as z:
        moment = z['marker_times_s'][0]
        valid = (z['t'] > moment-1.) & (z['t'] <= moment)
        origin_cm = np.nanmedian(z['centered_centroid_uw_cm'][valid],axis=0)
        h,offset = z['centroid_homography'], z['centroid_w_offset_cm']
    cfg = json.loads(a.metric.read_text())
    metric = np.array(cfg['mm_per_feature'])
    detector = TrackedOrange()
    cap = open_camera(a.camera)
    samples, coords = [], []
    try:
        for index in range(55):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError("腕相机未返回画面")
            rgb = cv2.cvtColor(cv2.resize(image,(128,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            det = detector(rgb)
            if index < 8:
                continue
            circle = sphere_pixels(image,det)
            if np.isfinite(circle).all():
                samples.append(project_features(circle))
                xy = h @ np.r_[det[:2],1.]
                coords.append(xy[:2]/xy[2] + [0.,offset])
    finally:
        cap.release()
    if len(samples) < 40:
        raise RuntimeError("请在球清晰可见且停稳时记录中心")
    origin = np.median(samples,axis=0)
    jitter = np.linalg.norm((np.asarray(samples)-origin) @ metric,axis=1)
    discrepancy = np.linalg.norm(np.median(coords,axis=0)-origin_cm)*10.
    if np.max(jitter)>5. or not np.isfinite(discrepancy) or discrepancy>5.:
        raise RuntimeError(f"球轮廓中心需重新复核，波动 {jitter.max():.1f} mm，距原标点 {discrepancy:.1f} mm")
    cfg.update(origin=origin.tolist(), zero_log=str(a.zero_log.resolve()), samples=len(samples),
               jitter_max_mm=jitter.max(), marker_difference_mm=discrepancy)
    a.output.write_text(json.dumps(cfg,indent=2)+'\n')
    print(a.output, len(samples), 'frames, jitter mm',round(jitter.max(),2),'marker difference mm',round(discrepancy,2))

if __name__ == '__main__':
    main()
