"""Conservative broadphase for the prescribed arm poses used in retention training."""

from copy import copy

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp


@wp.kernel
def _check_motion(
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    ref_pos: wp.array2d[wp.vec3],
    ref_mat: wp.array2d[wp.mat33],
    geom_ids: wp.array[int],
    radius: wp.array[float],
    clearance: wp.array2d[float],
    candidates: int,
    outside: wp.array[int],
):
    world, index = wp.tid()
    source = world // candidates
    geom = geom_ids[index]
    delta = xmat[world, geom] - ref_mat[source, index]
    # The Frobenius norm upper bounds the spectral norm of the rotation change.
    displacement = wp.length(xpos[world, geom] - ref_pos[source, index]) + radius[
        index
    ] * wp.sqrt(wp.ddot(delta, delta))
    if displacement >= clearance[source, index]:
        wp.atomic_max(outside, 0, 1)


def _box_points(model, data, geom):
    center, half = model.geom_aabb[geom].reshape(2, 3)
    signs = np.array([[(i >> j & 1) * 2 - 1 for j in range(3)] for i in range(8)])
    return (center + signs * half) @ data.geom_xmat[geom].reshape(
        3, 3
    ).T + data.geom_xpos[geom]


def _vertices(model, data, geom, boxes):
    if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
        return boxes[geom]
    mesh = model.geom_dataid[geom]
    adr = model.mesh_vertadr[mesh]
    points = model.mesh_vert[adr : adr + model.mesh_vertnum[mesh]]
    return points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def _clearances(source, pairs):
    """Certify separation with projections, using nearest points only to choose an axis."""
    m, d = source.m, source.d
    boxes = [_box_points(m, d, g) for g in range(m.ngeom)]
    low = np.array([b.min(axis=0) for b in boxes])
    high = np.array([b.max(axis=0) for b in boxes])
    a, b = pairs.T
    gap = np.maximum(low[a] - high[b], low[b] - high[a]).max(axis=1)
    cloud = {}
    for j, (i, k) in enumerate(pairs):
        if i == source.floor_geom or k == source.floor_geom:
            floor = source.floor_geom
            if (
                m.geom_bodyid[floor] != 0
                or m.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
            ):
                gap[j] = 0
                continue
            other = k if i == floor else i
            # Plane is attached to the fixed world. Bounds are signed heights.
            axis = d.geom_xmat[floor].reshape(3, 3)[:, 2]
            gap[j] = np.min((boxes[other] - d.geom_xpos[floor]) @ axis)
            if gap[j] < 0.025:
                if other not in cloud:
                    cloud[other] = _vertices(m, d, other, boxes)
                gap[j] = np.min((cloud[other] - d.geom_xpos[floor]) @ axis)
            continue
        if gap[j] > 0.025:
            continue
        line = np.zeros(6)
        distance = mujoco.mj_geomDistance(m, d, i, k, 0.10, line)
        direction = line[3:] - line[:3]
        length = np.linalg.norm(direction)
        if distance <= 0 or length < 1e-8:
            continue
        for g in (i, k):
            if g not in cloud:
                cloud[g] = _vertices(m, d, g, boxes)
        axis = direction / length
        gap[j] = max(gap[j], (cloud[k] @ axis).min() - (cloud[i] @ axis).max())
    return (
        gap - (m.geom_margin + m.geom_gap)[a] - (m.geom_margin + m.geom_gap)[b] - 0.0001
    )


class RetentionBroadphase:
    def __init__(self, model, sources, candidates):
        self.model = model
        self.candidates = candidates
        s = sources[0]
        pairs = model.nxn_geom_pair_filtered.numpy()
        ids = model.nxn_pairid_filtered.numpy()
        # Explicit pairs and sensor pairs retain all MJWarp semantics.
        eligible = (
            ~np.any(pairs == s.ball_geom, axis=1) & (ids[:, 0] < 0) & (ids[:, 1] < 0)
        )
        eligible_pairs = pairs[eligible]
        gaps = np.stack([_clearances(w, eligible_pairs) for w in sources])
        certified = (gaps > 0.004).all(axis=0)
        keep = np.ones(len(pairs), bool)
        keep[np.flatnonzero(eligible)[certified]] = False
        self.fast = copy(model)
        self.fast.nxn_geom_pair_filtered = wp.array(pairs[keep], dtype=wp.vec2i)
        self.fast.nxn_pairid_filtered = wp.array(ids[keep], dtype=wp.vec2i)
        geom_type = np.sort(s.m.geom_type[pairs[keep]], axis=1)
        i, j = geom_type.T
        types = i * (2 * len(mjw.GeomType) - i - 1) // 2 + j
        self.fast.geom_pair_type_count = tuple(
            np.bincount(types, minlength=len(model.geom_pair_type_count))
        )
        certified_pairs = eligible_pairs[certified]
        geoms = np.setdiff1d(np.unique(certified_pairs), [s.floor_geom])
        bounds = np.full((len(sources), s.m.ngeom), np.inf)
        for col, (a, b) in enumerate(certified_pairs):
            # Half the gap per moving geom, the full gap for geom vs fixed floor.
            limit = gaps[:, certified][:, col] * (
                1.0 if s.floor_geom in (a, b) else 0.5
            )
            for geom in (a, b):
                bounds[:, geom] = np.minimum(bounds[:, geom], limit)
        self.geom_ids = wp.array(geoms, dtype=int)
        self.radius = wp.array(s.m.geom_rbound[geoms], dtype=float)
        self.bounds = wp.array(bounds[:, geoms], dtype=float)
        self.ref_pos = wp.array(
            np.stack([w.d.geom_xpos[geoms] for w in sources]), dtype=wp.vec3
        )
        self.ref_mat = wp.array(
            np.stack([w.d.geom_xmat[geoms] for w in sources]).reshape(
                len(sources), len(geoms), 3, 3
            ),
            dtype=wp.mat33,
        )
        self.outside = wp.zeros(1, dtype=int)
        self.height_windows = None
        relief = s.m.geom("tray_relief").id
        remaining = pairs[keep]
        geoms = np.setdiff1d(np.unique(remaining), [s.ball_geom, relief])
        self.spheres = None
        if (
            len(geoms)
            and np.all(np.any(remaining == s.ball_geom, axis=1))
            and not np.any(ids[keep] != -1)
            and not np.any(s.m.geom_margin)
            and not np.any(s.m.geom_gap)
            and all(
                g == s.floor_geom or s.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                for g in geoms
            )
            and s.m.geom_type[s.floor_geom] == mujoco.mjtGeom.mjGEOM_PLANE
            and all(
                s.m.mesh_polynum[s.m.geom_dataid[g]] > 0
                for g in geoms
                if g != s.floor_geom
            )
            and (not np.any(remaining == relief) or s.m.nhfield == 1)
        ):
            from sim.retention_face_contacts import SphereColliders

            self.spheres = SphereColliders(self.fast, s, geoms, self.outside)
            if np.any(remaining == relief):
                from sim.retention_height_window import SphereHeightWindows

                self.height_windows = SphereHeightWindows(
                    self.fast, sources, candidates, self.outside
                )

    def collide(self, data):
        wp.launch(
            _check_motion,
            dim=(data.nworld, len(self.geom_ids)),
            inputs=[
                data.geom_xpos,
                data.geom_xmat,
                self.ref_pos,
                self.ref_mat,
                self.geom_ids,
                self.radius,
                self.bounds,
                self.candidates,
                self.outside,
            ],
        )
        # A failed certificate invalidates the entire speculative rollout. Its
        # caller reruns these same lanes from reset with full collision.
        if self.spheres is None:
            mjw.collision(self.fast, data)
        else:
            self.spheres.collide(data)
            if self.height_windows is not None:
                self.height_windows.end(data)
