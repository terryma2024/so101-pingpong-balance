"""A continuous height field in the playable centre, joined to the original four-lobed rim."""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from sim import fan_tray

HALF = 0.060
RELIEF = 0.004
GRID = 25


def rim_height(xy, rise, width=None):
    """Height of the optional annulus or narrow edge band, in metres."""
    xy = np.asarray(xy)
    radial = np.linalg.norm(xy)
    extent = np.max(np.abs(xy))
    if extent <= HALF:
        return 0.0
    if width is None:
        return rise * (extent - HALF) / (fan_tray.OUTER_RADIUS - HALF)
    outer = fan_tray.edge_radius(np.arctan2(xy[1], xy[0]))
    band = min(width, 0.85 * (outer - HALF * radial / extent))
    return rise * np.clip((radial - outer + band) / band, 0.0, 1.0)


def right_lobe_height(point, fraction, profile):
    """Smooth depression anchored to the core, physical rim and both sector boundaries."""
    depth, cx, cy, sx, sy = profile
    x, y = point
    theta = np.arctan2(y, x)
    taper = np.sin(np.pi * fraction) ** 2 * np.cos(2 * theta) ** 2
    return -depth * taper * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def fan_spec(
    rim_rise_m=0.0,
    rim_width_m=None,
    right_profile=None,
    *,
    right_surface=None,
    outer_surface=None,
):
    """Build the fan, optionally sampling outer_surface at lobe vertices in metres.

    With a custom surface, the inner lobe edges share the heightfield boundary knots.
    """
    if not np.isfinite(rim_rise_m) or abs(rim_rise_m) >= RELIEF:
        raise ValueError("outer fan rise exceeds the height-field range")
    if rim_width_m is not None and not (
        0 < rim_width_m <= fan_tray.OUTER_RADIUS - HALF
    ):
        raise ValueError("invalid edge band width")
    if right_profile is not None:
        prof = np.asarray(right_profile, dtype=float)
        if (
            prof.shape != (5,)
            or not np.isfinite(prof).all()
            or not 0 <= prof[0] < RELIEF
            or min(prof[3:]) <= 0
        ):
            raise ValueError("invalid right lobe relief")
        if rim_rise_m or rim_width_m is not None:
            raise ValueError("overlapping right lobe and outer band models")
    if right_surface is not None and (
        right_profile is not None or rim_rise_m or rim_width_m is not None
    ):
        raise ValueError("overlapping right lobe surface models")
    if outer_surface is not None and (
        right_profile is not None
        or right_surface is not None
        or rim_rise_m
        or rim_width_m is not None
    ):
        raise ValueError("overlapping outer fan surface models")
    tree = fan_tray.build()
    frame = tree.find(".//frame")
    asset = tree.find("asset")
    ET.SubElement(
        asset,
        "hfield",
        name="core",
        nrow=str(GRID),
        ncol=str(GRID),
        size=fan_tray.numbers([HALF, HALF, 2 * RELIEF, fan_tray.THICKNESS]),
    )
    common = {
        "group": "3",
        "mass": "0",
        "contype": "1",
        "conaffinity": "1",
        "condim": "6",
        "solref": "0.004 1",
    }
    ET.SubElement(
        frame,
        "geom",
        name="relief",
        type="hfield",
        hfield="core",
        pos=fan_tray.numbers([0, 0, fan_tray.THICKNESS / 2 - RELIEF]),
        **common,
    )
    rays = np.arange(fan_tray.SAMPLES) * (2 * np.pi / fan_tray.SAMPLES)
    if outer_surface is not None:
        # Every vertex on the height-field boundary must also belong to the outer mesh.
        axis = np.linspace(-HALF, HALF, GRID)
        points = np.asarray(
            [(a, b) for u in axis for v in (-HALF, HALF) for a, b in ((u, v), (v, u))]
        )
        rays = np.unique(
            np.round(
                np.mod(np.r_[rays, np.arctan2(points[:, 1], points[:, 0])], 2 * np.pi),
                12,
            )
        )
    dirs = np.stack((np.cos(rays), np.sin(rays)), axis=1)
    outer = dirs * np.array([fan_tray.edge_radius(a) for a in rays])[:, None]
    inner = dirs * (HALF / np.max(abs(dirs), axis=1))[:, None]
    if rim_width_m is not None:
        widths = np.minimum(rim_width_m, 0.85 * np.linalg.norm(outer - inner, axis=1))
        band = outer - dirs * widths[:, None]
    if outer_surface is not None:
        fractions = np.linspace(0, 1, 7)
        vertices = (
            inner[:, None, :] + fractions[None, :, None] * (outer - inner)[:, None, :]
        )
        elevations = np.array([[outer_surface(v) for v in ray] for ray in vertices])
        # Angular outline samples between two height-field vertices lie on their linear edge.
        for i, point in enumerate(inner):
            j = int(np.argmin(abs(point)))
            f = np.interp(point[j], axis, np.arange(GRID))
            k = min(int(np.floor(f)), GRID - 2)
            left, right = point.copy(), point.copy()
            left[j], right[j] = axis[k : k + 2]
            elevations[i, 0] = (1 - (f - k)) * outer_surface(left) + (
                f - k
            ) * outer_surface(right)
        if not np.isfinite(elevations).all() or np.max(abs(elevations)) >= RELIEF:
            raise ValueError("outer surface height exceeds the model range")
    for i in range(len(rays)):
        j = (i + 1) % len(rays)
        name = f"rim_{i}"
        if (
            outer_surface is not None
            or (right_profile is not None or right_surface is not None)
            and (dirs[i, 0] + dirs[j, 0]) > abs(dirs[i, 1] + dirs[j, 1])
        ):
            for k in range(6):
                lo, hi = k / 6, (k + 1) / 6
                corners = [(i, lo), (i, hi), (j, hi), (j, lo)]
                polygon = [inner[a] + t * (outer[a] - inner[a]) for a, t in corners]
                z = (
                    [
                        elevations[i, k],
                        elevations[i, k + 1],
                        elevations[j, k + 1],
                        elevations[j, k],
                    ]
                    if outer_surface is not None
                    else [
                        right_surface(point)
                        if right_surface is not None
                        else right_lobe_height(point, t, right_profile)
                        for point, (_, t) in zip(polygon, corners, strict=True)
                    ]
                )
                if not np.isfinite(z).all() or np.max(np.abs(z)) >= RELIEF:
                    raise ValueError("right surface height exceeds the model range")
                for h, ids in enumerate(((0, 1, 2), (0, 2, 3))):
                    part = f"{name}_facet_{k}_{h}"
                    fan_tray.add_prism(
                        asset,
                        part,
                        [polygon[a] for a in ids],
                        elevations=[z[a] for a in ids],
                    )
                    ET.SubElement(
                        frame, "geom", name=part, type="mesh", mesh=part, **common
                    )
            continue
        rings = (
            [(name, inner, outer)]
            if rim_width_m is None
            else [(name, inner, band), (name + "_edge", band, outer)]
        )
        for part, start, end in rings:
            polygon = [start[i], end[i], end[j], start[j]]
            heights = (
                [rim_height(point, rim_rise_m, rim_width_m) for point in polygon]
                if rim_rise_m
                else None
            )
            fan_tray.add_prism(asset, part, polygon, elevations=heights)
            ET.SubElement(frame, "geom", name=part, type="mesh", mesh=part, **common)
    return mujoco.MjSpec.from_string(
        ET.tostring(tree, encoding="unicode"),
        assets={
            "fan_print.png": fan_tray.MODEL.with_name("fan_print.png").read_bytes()
        },
    )


def surface_height(
    x,
    y,
    amplitude,
    angle,
    saddle,
    center_offset=0.0,
    interior_tilt=None,
    local_relief=None,
):
    """Height above nominal top (m). Rim height and slope both match the adjoining annulus."""
    a, b = np.asarray(x) / HALF, np.asarray(y) / HALF
    u = a * np.cos(angle) + b * np.sin(angle)
    v = -a * np.sin(angle) + b * np.cos(angle)
    taper = (np.maximum(0.0, 1 - a * a) * np.maximum(0.0, 1 - b * b)) ** 2
    height = amplitude * taper * (u * u - saddle * v * v) * 5
    if interior_tilt is not None:
        tx, ty = interior_tilt
        height += 3 * taper * (tx * a + ty * b)
    if local_relief is not None:
        # Nine local height corrections. All are anchored at the surveyed centre
        # and meet the annulus with zero height and slope.
        coords = np.array([-0.5, 0.0, 0.5])
        cx, cy = np.meshgrid(coords, coords)
        width = 2 * (0.35**2)
        weights = np.exp(
            -((a[..., None, None] - cx) ** 2 + (b[..., None, None] - cy) ** 2) / width
        )
        origin = np.exp(-(cx**2 + cy**2) / width)
        height += taper * np.sum(
            (weights - origin) * np.asarray(local_relief).reshape(3, 3), axis=(-2, -1)
        )
    return height + center_offset * taper if center_offset else height


def set_shape(
    model,
    flat_ids,
    curved_ids,
    amplitude,
    angle,
    saddle,
    measured=None,
    measured_scale=1.0,
    flip=1,
    chord_fraction=0.0,
    center_offset=0.0,
    interior_tilt=None,
    local_relief=None,
):
    if not np.isfinite(center_offset):
        raise ValueError("nonfinite fan centre height")
    if interior_tilt is not None:
        interior_tilt = np.asarray(interior_tilt, dtype=float)
        if interior_tilt.shape != (2,) or not np.isfinite(interior_tilt).all():
            raise ValueError("expected two finite interior tilt coefficients")
    if local_relief is not None:
        local_relief = np.asarray(local_relief, dtype=float)
        if local_relief.shape != (9,) or not np.isfinite(local_relief).all():
            raise ValueError("expected nine finite local height coefficients")
    flat = (
        amplitude == 0
        and measured is None
        and center_offset == 0
        and not np.any(interior_tilt)
        and not np.any(local_relief)
    )
    for ids, enabled in ((flat_ids, flat), (curved_ids, not flat)):
        model.geom_contype[ids] = int(enabled)
        model.geom_conaffinity[ids] = int(enabled)
    if not flat:
        x, y = np.meshgrid(
            np.linspace(-HALF, HALF, GRID), np.linspace(-HALF, HALF, GRID)
        )
        h = surface_height(
            x, y, amplitude, angle, saddle, center_offset, interior_tilt, local_relief
        )
        if measured:
            h += (
                measured_scale
                * measured_profile(measured, x * flip, y, chord_fraction)[1]
            )
        if np.max(abs(h)) >= RELIEF:
            raise ValueError("warp exceeds height-field range")
        model.hfield_data[:] = (0.5 + h / (2 * RELIEF)).ravel()


# Heights above the levelled table in mm, taken in three distinct placements.
# Four outer readings are ordered handle, tip, left, right. Inner readings follow
# the specified transect from negative to positive, passing the marked centre.
TRANSECTS = {
    "tip-low": ((295, 290, 296, 290), 1, (296, 291, 291)),
    "right-low": ((296, 292, 296, 292), 0, (296, 295, 292)),
    "left-low": ((294, 289, 292, 294), 0, (291, 292, 293)),
}


def measured_profile(name, x, y, chord_fraction=0.0):
    outer, axis, inner = TRANSECTS[name]
    handle, tip, left, right = outer
    slopes = np.array([right - left, tip - handle]) / 160
    intercept = np.mean(outer)
    offsets = inner - (intercept + slopes[axis] * np.array([-40.0, 0, 40]))
    along, across = (y, x) if axis == 1 else (x, y)
    knots = np.array([-HALF, -0.04, 0.0, 0.04, HALF])
    heights = np.r_[0.0, offsets, 0.0] / 1000
    # Piecewise cubic with monotone interior tangents. Join the flat annulus with zero slope.
    secants = np.diff(heights) / np.diff(knots)
    tangents = np.zeros(5)
    for i in (1, 2, 3):
        if secants[i - 1] * secants[i] > 0:
            tangents[i] = 2 / (1 / secants[i - 1] + 1 / secants[i])
    j = np.clip(np.searchsorted(knots, along) - 1, 0, 3)
    span = knots[j + 1] - knots[j]
    t = np.clip((along - knots[j]) / span, 0, 1)
    h = (
        (1 + 2 * t) * (1 - t) ** 2 * heights[j]
        + t * (1 - t) ** 2 * span * tangents[j]
        + t * t * (3 - 2 * t) * heights[j + 1]
        + (t - 1) * t * t * span * tangents[j + 1]
    )
    if chord_fraction:
        if not 0 <= chord_fraction <= 1:
            raise ValueError("chord_fraction must lie in [0, 1]")
        # The ruler constrains the knots; curvature between them is unmeasured.
        # Keep the outer collars and the annulus join identical for the comparison.
        chord = np.interp(along, knots, heights)
        h = h + np.where(np.abs(along) <= 0.04, chord_fraction * (chord - h), 0.0)
    return np.rad2deg(np.arctan(slopes)), h * np.maximum(
        0.0, 1 - (np.asarray(across) / HALF) ** 2
    ) ** 2
