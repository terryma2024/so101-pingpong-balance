"""Ray intersection with the plane of the centre of a 40 mm sphere above the fan."""

import numpy as np

CENTER = np.array([320, 240])
BALL = 20.0


def sphere_on_plane(pixels, focal, rot, translation):
    normal = rot[:, 2]
    ray = np.column_stack([(pixels[:, :2] - CENTER) / focal, np.ones(len(pixels))])
    offset = normal @ translation + BALL
    z = offset / (ray @ normal)
    for _ in range(4):
        direction = ray.copy()
        direction[:, :2] *= (1 - (BALL / z) ** 2)[:, None]
        z = offset / (direction @ normal)
    xyz = direction * z[:, None]
    local = (xyz - translation) @ rot
    denom = z**2 - BALL**2
    radius = (
        focal
        * BALL
        / np.sqrt(denom)
        * (1 + (xyz[:, :2] ** 2).sum(axis=1) / denom) ** 0.25
    )
    return local[:, :2], radius


def wrist_metric(xy, mapping):
    coords = (
        np.column_stack([xy, np.ones(len(xy))]) @ np.array(mapping["wrist_to_side"]).T
    )
    uv = coords[:, :2] / coords[:, 2:]
    return sphere_on_plane(
        uv,
        mapping["focal_px"],
        np.array(mapping["rotation"]),
        np.array(mapping["translation"]),
    )[0]
