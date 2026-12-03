"""Resolve sphere contacts on the measured height grid inside a conservative cap."""

import numpy as np
import warp as wp
from mujoco_warp._src.math import closest_segment_point

from sim.retention_face_contacts import Contacts, Material, bind, emit


@wp.struct
class HeightWindows:
    geom: int
    ball: int
    radius: float
    candidates: int
    rows: int
    cols: int
    half: wp.vec4
    originals: wp.array[float]
    slopes: wp.array[float]
    contacts: wp.array2d[wp.vec4]
    fallback: wp.array[int]


@wp.func
def _window(h: HeightWindows, source: int, center: wp.vec3):
    extent = h.half
    dx = 2.0 * extent[0] / float(h.cols - 1)
    dy = 2.0 * extent[1] / float(h.rows - 1)
    qx = (center[0] + extent[0]) / dx
    qy = (center[1] + extent[1]) / dy
    ix = wp.clamp(int(wp.floor(qx)), 0, h.cols - 2)
    iy = wp.clamp(int(wp.floor(qy)), 0, h.rows - 2)
    u = wp.clamp(qx - float(ix), 0.0, 1.0)
    v = wp.clamp(qy - float(iy), 0.0, 1.0)
    adr = source * h.rows * h.cols + iy * h.cols + ix
    a = h.originals[adr]
    b = h.originals[adr + 1]
    c = h.originals[adr + h.cols]
    d = h.originals[adr + h.cols + 1]
    # MJWarp traverses triangles (c,a,d), (a,d,b) across each grid square.
    height = (
        (a + (d - c) * u + (c - a) * v) if v >= u else (a + (b - a) * u + (d - b) * v)
    )
    above = center[2] - height * extent[2]
    slope = h.slopes[source]
    # Clamping the horizontal center onto the field is non-expansive.
    # Any point at horizontal distance r has height <= height(center)+slope*r.
    # Intersect this bound with the sphere to bound its possible contact disk.
    radius = h.radius + 1.0e-5
    cap = radius
    if above > radius * slope:
        k = 1.0 + slope * slope
        cap = wp.min(
            radius,
            (above * slope + wp.sqrt(wp.max(0.0, k * radius * radius - above * above)))
            / k
            + 2.0e-5,
        )
    x0 = wp.clamp(int(wp.floor(qx - cap / dx)), 0, h.cols - 2)
    x1 = wp.clamp(int(wp.ceil(qx + cap / dx)), x0 + 1, h.cols - 1)
    y0 = wp.clamp(int(wp.floor(qy - cap / dy)), 0, h.rows - 2)
    y1 = wp.clamp(int(wp.ceil(qy + cap / dy)), y0 + 1, h.rows - 1)
    return wp.vec4i(x0, x1, y0, y1)


@wp.func
def _closest(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # CCW triangle, viewed from above.
    normal = wp.normalize(wp.cross(b - a, c - a))
    if (
        wp.dot(wp.cross(b - a, p - a), normal) >= 0.0
        and wp.dot(wp.cross(c - b, p - b), normal) >= 0.0
        and wp.dot(wp.cross(a - c, p - c), normal) >= 0.0
    ):
        return p - normal * wp.dot(normal, p - a)
    q = closest_segment_point(a, b, p)
    r = closest_segment_point(b, c, p)
    if wp.length_sq(r - p) < wp.length_sq(q - p):
        q = r
    r = closest_segment_point(c, a, p)
    if wp.length_sq(r - p) < wp.length_sq(q - p):
        q = r
    return q


@wp.func
def _write_prisms(
    h: HeightWindows,
    w: int,
    count: int,
    origin: wp.vec3,
    mat: Material,
    out: Contacts,
    nacon: wp.array[int],
):
    if count <= 0:
        return
    # Use MJWarp's four-contact ordering and its distance/area thresholds.
    chosen = wp.vec4i(-1, -1, -1, -1)
    points = wp.mat33()
    normal = wp.vec3()
    for j in range(wp.min(count, 4)):
        best = wp.float32(-1.0e20)
        index = wp.int32(-1)
        for i in range(count):
            if i == chosen[0] or i == chosen[1] or i == chosen[2]:
                continue
            c = h.contacts[w, i]
            n = wp.vec3(c[0], c[1], c[2])
            point = origin - n * (h.radius + 0.5 * c[3])
            score = -c[3]
            if j == 1:
                score = wp.length(point - points[0])
            elif j == 2:
                score = wp.abs(
                    wp.dot(point - points[0], wp.cross(normal, points[0] - points[1]))
                )
            elif j == 3:
                score = wp.abs(
                    wp.dot(point - points[0], wp.cross(normal, points[0] - points[2]))
                ) + wp.abs(
                    wp.dot(points[1] - point, wp.cross(normal, points[1] - points[2]))
                )
            if score > best:
                index = i
                best = score
        if index < 0 or (j > 0 and best > 0.0 and best < 0.001):
            break
        chosen[j] = index
        c = h.contacts[w, index]
        n = wp.vec3(c[0], c[1], c[2])
        point = origin - n * (h.radius + 0.5 * c[3])
        if j < 3:
            points[j] = point
        if j == 0:
            normal = n
        emit(mat, out, nacon, wp.vec2i(h.geom, h.ball), w, c[3], point, n)


@wp.kernel
def _sphere_prisms(
    h: HeightWindows,
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    material: Material,
    out: Contacts,
    nacon: wp.array[int],
):
    w = wp.tid()
    rotation = xmat[w, h.geom]
    p = wp.transpose(rotation) * (xpos[w, h.ball] - xpos[w, h.geom])
    dx = h.half[0] * 2.0 / float(h.cols - 1)
    dy = h.half[1] * 2.0 / float(h.rows - 1)
    if (
        p[2] > h.half[2] + h.radius + 1e-5
        or p[2] < -h.half[3] - h.radius - 1e-5
        or wp.abs(p[0]) > h.half[0] + h.radius + 1e-5
        or wp.abs(p[1]) > h.half[1] + h.radius + 1e-5
    ):
        return
    window = _window(h, w // h.candidates, p)
    adr = (w // h.candidates) * h.cols * h.rows
    count = wp.int32(0)
    for y in range(window[2], window[3]):
        for x in range(window[0], window[1]):
            idx = adr + y * h.cols + x
            x0 = float(x) * dx - h.half[0]
            y0 = float(y) * dy - h.half[1]
            a = wp.vec3(x0, y0, h.originals[idx] * h.half[2])
            b = wp.vec3(x0 + dx, y0, h.originals[idx + 1] * h.half[2])
            c = wp.vec3(x0, y0 + dy, h.originals[idx + h.cols] * h.half[2])
            d = wp.vec3(x0 + dx, y0 + dy, h.originals[idx + h.cols + 1] * h.half[2])
            # Outside this regime a vertical side or the underside can be closest.
            if (
                p[2] + h.radius < -h.half[3]
                or wp.abs(p[0] - (x0 + 0.5 * dx)) > h.radius + 0.5 * dx
                or wp.abs(p[1] - (y0 + 0.5 * dy)) > h.radius + 0.5 * dy
            ):
                continue
            if p[2] <= wp.max(wp.max(a[2], b[2]), wp.max(c[2], d[2])):
                wp.atomic_max(h.fallback, 0, 1)
                return
            for tri in range(2):
                q = _closest(p, a, d, c) if tri == 0 else _closest(p, a, b, d)
                v = p - q
                length = wp.length(v)
                depth = length - h.radius
                if depth < 0.0:
                    if count >= h.contacts.shape[1]:
                        wp.atomic_max(h.fallback, 0, 1)
                        return
                    n = rotation * (v / length)
                    h.contacts[w, count] = wp.vec4(n[0], n[1], n[2], depth)
                    count += 1
    _write_prisms(h, w, count, xpos[w, h.ball], material, out, nacon)


class SphereHeightWindows:
    def __init__(self, model, sources, candidates, fallback):
        source = sources[0]
        m = source.m
        size = len(sources) * candidates
        self.size = size
        h = HeightWindows()
        h.geom = m.geom("tray_relief").id
        h.ball = source.ball_geom
        h.candidates = candidates
        h.rows = int(m.hfield_nrow[0])
        h.cols = int(m.hfield_ncol[0])
        h.half = wp.vec4(*m.hfield_size[0])
        h.radius = source.ball_radius
        heights = np.stack([s.m.hfield_data.copy() for s in sources]).reshape(
            len(sources), h.rows, h.cols
        )
        dx, dy = 2 * m.hfield_size[0, :2] / [h.cols - 1, h.rows - 1]
        gx = np.max(abs(np.diff(heights, axis=2)), axis=(1, 2)) / dx
        gy = np.max(abs(np.diff(heights, axis=1)), axis=(1, 2)) / dy
        h.slopes = wp.array(np.hypot(gx, gy) * m.hfield_size[0, 2] + 1e-5, dtype=float)
        h.originals = wp.array(heights.ravel(), dtype=float)
        h.contacts = wp.zeros((size, 16), dtype=wp.vec4)
        h.fallback = fallback
        self.material = bind(Material, model)
        self.h = h

    def end(self, data):
        wp.launch(
            _sphere_prisms,
            self.size,
            inputs=[
                self.h,
                data.geom_xpos,
                data.geom_xmat,
                self.material,
                bind(Contacts, data.contact),
                data.nacon,
            ],
        )
