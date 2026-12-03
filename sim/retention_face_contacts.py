"""Sphere contacts against the original convex mesh hulls and the floor."""

from functools import lru_cache

import numpy as np
import warp as wp
from mujoco_warp._src.collision_core import contact_material_params, write_contact
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.types import vec5


@wp.struct
class Material:
    geom_condim: wp.array[int]
    geom_priority: wp.array[int]
    geom_solmix: wp.array2d[float]
    geom_solref: wp.array2d[wp.vec2]
    geom_solimp: wp.array2d[vec5]
    geom_friction: wp.array2d[wp.vec3]
    geom_adhesion: wp.array2d[float]
    pair_dim: wp.array[int]
    pair_solref: wp.array2d[wp.vec2]
    pair_solreffriction: wp.array2d[wp.vec2]
    pair_solimp: wp.array2d[vec5]
    pair_adhesion: wp.array2d[float]
    pair_friction: wp.array2d[vec5]


@wp.struct
class Contacts:
    dist: wp.array[float]
    pos: wp.array[wp.vec3]
    frame: wp.array[wp.mat33]
    includemargin: wp.array[float]
    friction: wp.array[vec5]
    solref: wp.array[wp.vec2]
    solreffriction: wp.array[wp.vec2]
    solimp: wp.array[vec5]
    dim: wp.array[int]
    geom: wp.array[wp.vec2i]
    efc_address: wp.array2d[int]
    worldid: wp.array[int]
    type: wp.array[int]
    geomcollisionid: wp.array[int]
    adhesion: wp.array[float]


@wp.func
def emit(
    mat: Material,
    out: Contacts,
    nacon: wp.array[int],
    pair: wp.vec2i,
    w: int,
    dist: float,
    pos: wp.vec3,
    normal: wp.vec3,
):
    dim, friction, ref, ref_friction, imp, adhesion = contact_material_params(
        mat.geom_condim,
        mat.geom_priority,
        mat.geom_solmix,
        mat.geom_solref,
        mat.geom_solimp,
        mat.geom_friction,
        mat.geom_adhesion,
        mat.pair_dim,
        mat.pair_solref,
        mat.pair_solreffriction,
        mat.pair_solimp,
        mat.pair_adhesion,
        mat.pair_friction,
        pair,
        -1,
        w,
    )
    write_contact(
        out.dist.shape[0],
        0,
        dist,
        pos,
        make_frame(normal),
        0.0,
        0.0,
        dim,
        friction,
        ref,
        ref_friction,
        imp,
        adhesion,
        pair,
        wp.vec2i(-1, -1),
        w,
        out.dist,
        out.pos,
        out.frame,
        out.includemargin,
        out.friction,
        out.solref,
        out.solreffriction,
        out.solimp,
        out.dim,
        out.geom,
        out.efc_address,
        out.worldid,
        out.type,
        out.geomcollisionid,
        out.adhesion,
        nacon,
    )


def bind(cls, obj):
    result = cls()
    for name in cls.vars:
        setattr(result, name, getattr(obj, name))
    return result


@wp.kernel
def _sphere_hulls(
    geoms: wp.array[int],
    meshes: wp.array[wp.uint64],
    boxes: wp.array2d[wp.vec3],
    spans: wp.array[int],
    planes: wp.array[wp.vec4],
    radius: float,
    ball: int,
    floor: int,
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    material: Material,
    out: Contacts,
    nacon: wp.array[int],
    outside: wp.array[int],
):
    w, i = wp.tid()
    g = geoms[i]
    r = xmat[w, g]
    center = xpos[w, ball]
    local = wp.transpose(r) * (center - xpos[w, g])
    if g == floor:
        depth = local[2] - radius
        if depth < 0.0:
            n = r * wp.vec3(0.0, 0.0, 1.0)
            emit(
                material,
                out,
                nacon,
                wp.vec2i(g, ball),
                w,
                depth,
                center - n * (radius + 0.5 * depth),
                n,
            )
        return
    delta = wp.abs(local - boxes[i, 0]) - boxes[i, 1]
    radius_bound = radius + 1e-5
    box_distance = wp.length(
        wp.vec3(wp.max(delta[0], 0.0), wp.max(delta[1], 0.0), wp.max(delta[2], 0.0))
    )
    if box_distance > radius_bound:
        return
    exterior = box_distance > 1e-5
    for j in range(spans[i], spans[i + 1]):
        plane = planes[j]
        h = wp.dot(local, wp.vec3(plane[0], plane[1], plane[2])) - plane[3]
        if h > radius_bound:
            return
        if h > 1e-5:
            exterior = True
    mesh = meshes[i]
    # For an exterior center only the sphere's radius can produce contact.
    # Embedded centers require the nearest point on the entire closed hull.
    limit = radius_bound if exterior else 2.0 * wp.length(boxes[i, 1]) + 2.0 * radius
    query = wp.mesh_query_point_no_sign(mesh, local, limit)
    if not query.result:
        if not exterior:
            wp.atomic_max(outside, 0, 1)
        return
    nearest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    direction = local - nearest
    length = wp.length(direction)
    normal = wp.mesh_eval_face_normal(mesh, query.face)
    side = wp.float32(1.0)
    if not exterior and wp.dot(direction, normal) <= 0.0:
        # An outward displacement at a shared vertex can lie behind one
        # incident face. Use the closed hull to distinguish that from an
        # interior center and to obtain signed penetration.
        signed = wp.mesh_query_point(
            mesh, local, 2.0 * wp.length(boxes[i, 1]) + 2.0 * radius
        )
        if not signed.result:
            wp.atomic_max(outside, 0, 1)
            return
        side = signed.sign
    depth = side * length - radius
    if depth < 0.0:
        n = r * normal if length < 1e-9 else r * (direction * (side / length))
        emit(
            material,
            out,
            nacon,
            wp.vec2i(ball, g),
            w,
            depth,
            center - n * (radius + 0.5 * depth),
            -n,
        )


@lru_cache(maxsize=256)
def _hull(device, vertices, polygon_sizes, polygon_indices, normals):
    # Key on the immutable hull geometry. Each release still has its own
    # poses, friction and height field. Hulls are cached across trainer batches.
    points = np.frombuffer(vertices, np.float32).reshape(-1, 3)
    sizes = np.frombuffer(polygon_sizes, np.int32)
    indices = np.frombuffer(polygon_indices, np.int32)
    normals = np.frombuffer(normals, np.float32).reshape(-1, 3)
    ends = np.cumsum(sizes)
    starts = ends - sizes
    counts = sizes - 2
    faces = np.repeat(np.arange(len(sizes)), counts)
    edge = np.arange(len(faces)) - np.repeat(np.cumsum(counts) - counts, counts) + 1
    triangles = np.column_stack(
        (
            indices[starts[faces]],
            indices[starts[faces] + edge],
            indices[starts[faces] + edge + 1],
        )
    )
    a, b, c = points[triangles].transpose(1, 0, 2)
    orientation = np.einsum("ij,ij->i", np.cross(b - a, c - a), normals[faces])
    flip = orientation < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    triangles = triangles[orientation != 0].ravel()
    if len(sizes) <= 24:
        axes = normals
    else:
        axes = np.array(
            [
                (x, y, z)
                for x in (-1, 0, 1)
                for y in (-1, 0, 1)
                for z in (-1, 0, 1)
                if (x, y, z) != (0, 0, 0)
            ],
            dtype=float,
        )
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    planes = np.column_stack((axes, (points @ axes.T).max(axis=0)))
    return planes, wp.Mesh(
        wp.array(points, dtype=wp.vec3, device=device),
        wp.array(triangles, dtype=int, device=device),
    )


class SphereColliders:
    def __init__(self, model, source, geoms, outside):
        m = source.m
        self.ball = source.ball_geom
        self.floor = source.floor_geom
        self.radius = source.ball_radius
        self.outside = outside
        self.hulls = []
        handles = []
        planes = []
        spans = [0]
        for g in geoms:
            if g == self.floor:
                handles.append(0)
                spans.append(spans[-1])
                continue
            data = m.geom_dataid[g]
            v = m.mesh_vertadr[data]
            f = m.mesh_polyadr[data]
            count = m.mesh_polynum[data]
            sizes = m.mesh_polyvertnum[f : f + count]
            start = m.mesh_polyvertadr[f]
            bounds, mesh = _hull(
                wp.get_device().alias,
                m.mesh_vert[v : v + m.mesh_vertnum[data]].tobytes(),
                sizes.tobytes(),
                m.mesh_polyvert[start : start + sizes.sum()].tobytes(),
                m.mesh_polynormal[f : f + count].astype(np.float32).tobytes(),
            )
            planes.append(bounds)
            spans.append(spans[-1] + len(bounds))
            self.hulls.append(mesh)
            handles.append(mesh.id)
        self.geoms = wp.array(geoms, dtype=int)
        self.spans = wp.array(spans, dtype=int)
        self.planes = wp.array(
            np.vstack(planes) if planes else np.empty((0, 4)), dtype=wp.vec4
        )
        self.handles = wp.array(handles, dtype=wp.uint64)
        self.boxes = wp.array(m.geom_aabb[geoms].reshape(-1, 2, 3), dtype=wp.vec3)
        self.material = bind(Material, model)

    def collide(self, d):
        d.nacon.zero_()
        d.ncollision.zero_()
        wp.launch(
            _sphere_hulls,
            (d.nworld, len(self.geoms)),
            inputs=[
                self.geoms,
                self.handles,
                self.boxes,
                self.spans,
                self.planes,
                self.radius,
                self.ball,
                self.floor,
                d.geom_xpos,
                d.geom_xmat,
                self.material,
                bind(Contacts, d.contact),
                d.nacon,
                self.outside,
            ],
        )
