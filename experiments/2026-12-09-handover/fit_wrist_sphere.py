"""Fit or check the wrist sphere projection against stationary labeled placements."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from perception.detector import detect
from perception.wrist_sphere import project_features, sphere_pixels


def placements(folder):
    observations, targets, names = [], [], []
    for sample in sorted(folder.glob('*/sample.json')):
        labels = json.loads(sample.read_text())['summary']['target_cm']
        if labels is None:
            continue
        circles = []
        for path in sorted(sample.parent.glob('*.png'))[::3]:
            frame = cv2.imread(str(path))
            rgb = cv2.cvtColor(cv2.resize(frame,(128,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            circle = sphere_pixels(frame,detect(rgb))
            if np.isfinite(circle).all():
                circles.append(circle)
        if len(circles)<5:
            raise ValueError(f"insufficient clear ball frames at {sample.parent}")
        names.append(sample.parent.name)
        observations.append(project_features(np.median(circles,axis=0)))
        targets.append(np.asarray(labels)*10.)
    center = next(i for i,n in enumerate(names) if n in ('center','center_repeat','out_0'))
    return np.asarray(observations)-observations[center], np.asarray(targets)-targets[center]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--validate",nargs="*",type=Path,default=[])
    a = p.parse_args()
    X,y = placements(a.training)
    matrix = np.linalg.lstsq(X,y,rcond=None)[0]
    a.output.write_text(json.dumps(dict(source=str(a.training),mm_per_feature=matrix.tolist()),indent=2)+'\n')
    for folder in [a.training,*a.validate]:
        X,y=placements(folder)
        print(folder,'placement errors mm',np.round(np.linalg.norm(X@matrix-y,axis=1),2))

if __name__ == '__main__':
    main()
