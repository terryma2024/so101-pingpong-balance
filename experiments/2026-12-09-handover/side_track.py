"""Track an orange ball relative to the printed fan in a fixed side recording.

The side displacement is in camera pixels. The wrist homography remains the
metric sensor; this independent view also shows human contact and falls.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def orange(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (8, 160, 128), (25, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if not 270 <= area <= 1600:
            continue
        (x,y), radius = cv2.minEnclosingCircle(c)
        if not 11 < radius < 30 or not 128 < x < 440 or not 100 < y < 375:
            continue
        fill = area / (np.pi * radius**2)
        if fill > .65 and (best is None or fill > best[0]):
            best = (fill, x, y, radius)
    return np.full(3, np.nan) if best is None else np.array(best[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--reference-s", type=float, default=2)
    a = p.parse_args()
    with np.load(a.log) as z:
        times = np.load(a.folder/'side_host_s.npy') - z['start_host_s']
    cap = cv2.VideoCapture(str(a.folder/'side.mp4'))
    index = np.argmin(abs(times - a.reference_s))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, ref = cap.read()
    if not ok:
        raise RuntimeError("reference frame missing")
    center = orange(ref)
    if not np.isfinite(center).all():
        raise ValueError("choose a reference frame with a clear stationary ball")
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    # Use only printed face features, excluding the reference ball and arm.
    mask = np.zeros(gray.shape, np.uint8)
    x,y,r = center
    cv2.ellipse(mask, (round(x), round(y+r*1.12)), (round(4.*r),round(1.28*r)),
                0, 0, 360, 255, -1)
    cv2.circle(mask,(round(x), round(y)), round(1.4*r), 0, -1)
    points = cv2.goodFeaturesToTrack(gray, 120, .017, 2.5, mask=mask)
    if points is None or len(points) < 8:
        raise RuntimeError("too few visible printed fan features")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    rows = []
    for t in times:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("video ends before the side timestamps")
        ball = orange(frame)
        now = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dest, valid, err = cv2.calcOpticalFlowPyrLK(gray,now,points,None,winSize=(15,15),maxLevel=2)
        uv = np.zeros(2) + np.nan
        use = valid.ravel().astype(bool) & (err.ravel()<20)
        if np.isfinite(ball).all():
            use &= np.linalg.norm(dest[:,0,:] - ball[:2],axis=1) > ball[2] * 1.12
        count = 0
        if use.sum() >= 6:
            matrix, inliers = cv2.estimateAffinePartial2D(dest[use],points[use],method=cv2.RANSAC,
                                                         ransacReprojThreshold=1.5)
            count = int(inliers.sum()) if inliers is not None else 0
            if matrix is not None and count >= 6:
                uv = matrix @ np.r_[ball[:2], 1.] - center[:2]
        rows.append((t,*ball,*uv,count))
    cap.release()
    rows = np.array(rows)
    np.savez(a.folder/'side-track.npz',t=rows[:,0],circle_px=rows[:,1:4],relative_px=rows[:,4:6],
             inliers=rows[:,6],reference_s=times[index],reference_circle_px=center)
    print('side frames',len(times),'with ball and tray features',np.isfinite(rows[:,4]).sum(),
          'reference circle',np.round(center,1))


if __name__ == '__main__':
    main()
