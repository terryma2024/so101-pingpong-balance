"""Build the measured four-lobed fan as a reusable MuJoCo body (metres, kg).

Run python -m sim.fan_tray to regenerate assets/so101/fan_tray.xml.
"""
from math import cos, pi, sin
from pathlib import Path
import xml.etree.ElementTree as ET

MODEL = Path(__file__).resolve().parents[1] / "assets" / "so101" / "fan_tray.xml"
THICKNESS = 0.00171
HANDLE_LENGTH, HANDLE_WIDTH, HANDLE_THICKNESS = 0.04642, 0.02456, 0.00594
FACE_MASS = 0.03094
HANDLE_MASS = 0.00354
BALL_MASS = 0.00275
OUTER_RADIUS = 0.100
INNER_RADIUS = 0.090
RETURN_RADIUS_MM = 20.0
BALL_STOP_RADIUS_MM = 80.0  # Planar distance from the marked fan centre during balance trials.
OVERLAP = 0.028  # estimated from photograph
EXPOSED = HANDLE_LENGTH - OVERLAP
SAMPLES = 96


def edge_radius(angle):
    # A squared notch gives inward curvature between adjacent broad lobes.
    notch = (1 - cos(4 * angle)) / 2
    return OUTER_RADIUS - (OUTER_RADIUS - INNER_RADIUS) * notch**2


def numbers(seq):
    return " ".join(f"{v:.9g}" for v in seq)


def add_prism(asset, name, polygon, thickness=THICKNESS, textured=False, elevations=None):
    """Closed prism with CCW footprint. MuJoCo takes a convex hull only for contact."""
    count = len(polygon)
    heights = [0.] * count if elevations is None else elevations
    vertices = [(x, y, z + h) for z in (-thickness / 2, thickness / 2)
                for (x, y), h in zip(polygon, heights, strict=True)]
    faces = []
    # A face fan about the centre is valid for the star-shaped visual outline.
    # In a convex strip, the mean of its vertices lies inside the strip as well.
    cx = sum(x for x, _ in polygon) / count
    cy = sum(y for _, y in polygon) / count
    cz = sum(heights) / count
    vertices.extend([(cx, cy, cz - thickness / 2), (cx, cy, cz + thickness / 2)])
    for i in range(count):
        j = (i + 1) % count
        faces.extend([(2*count, j, i), (2*count+1, count+i, count+j),
                      (i, j, count+j), (i, count+j, count+i)])
    mesh = ET.SubElement(asset, "mesh", name=name, vertex=numbers(v for p in vertices for v in p),
                         face=numbers(v for f in faces for v in f))
    if textured:
        uv = [(.5+x/(2*OUTER_RADIUS), .5-y/(2*OUTER_RADIUS)) for x, y, _ in vertices]
        mesh.set("texcoord", numbers(v for p in uv for v in p))


def build():
    model = ET.Element("mujoco", model="fan_tray")
    asset = ET.SubElement(model, "asset")
    ET.SubElement(asset, "texture", name="fan_print", type="2d", file="fan_print.png")
    ET.SubElement(asset, "material", name="fan_face_mat", texture="fan_print", specular="0.05")
    world = ET.SubElement(model, "worldbody")
    body = ET.SubElement(world, "body", name="paddle")
    # Grip the midpoint of the exposed handle at the reference jaw location.
    centre_z = -0.068 - EXPOSED/2 - OUTER_RADIUS
    centre_y = 0.005 - (THICKNESS + HANDLE_THICKNESS)/2
    frame = ET.SubElement(body, "frame", pos=numbers([0, centre_y, centre_z]),
                          quat="0.7071067812 -0.7071067812 0 0")
    ET.SubElement(frame, "site", name="fan_center", size="0.001", rgba="0 0 0 0")
    angles = [2*pi*i/SAMPLES for i in range(SAMPLES)]
    outline = [(edge_radius(a)*cos(a), edge_radius(a)*sin(a)) for a in angles]
    add_prism(asset, "fan_outline", outline, textured=True)
    ET.SubElement(frame, "geom", name="fan_visual", type="mesh", mesh="fan_outline",
                  material="fan_face_mat", contype="0", conaffinity="0", mass="0", group="2")

    # Full-width convex strips meet edge to edge. Merging consecutive strips
    # with decreasing width slopes keeps most of the playing area in one geom.
    angles = [-pi/2 + 2*pi*i/SAMPLES for i in range(SAMPLES//2+1)]
    side = [(max(0., edge_radius(a)*cos(a)), edge_radius(a)*sin(a)) for a in angles]
    side[0], side[-1] = (0., -OUTER_RADIUS), (0., OUTER_RADIUS)
    area = sum((x1+x2)*(y2-y1) for (x1,y1),(x2,y2) in zip(side, side[1:]))
    tip_length = 0.008  # pointed end visible in the photo
    face_density = FACE_MASS / (area * THICKNESS)
    begin = 0
    last_slope = float("inf")
    ends = []
    for i, ((x1,y1),(x2,y2)) in enumerate(zip(side, side[1:])):
        slope = (x2-x1)/(y2-y1)
        if slope > last_slope + 1e-10:
            ends.append(i)
        last_slope = slope
    ends.append(len(side)-1)
    for end in ends:
        band = side[begin:end+1]
        polygon = band + [(-x, y) for x, y in reversed(band) if x > 0]
        name = f"fan_strip_{begin}"
        add_prism(asset, name, polygon)
        ET.SubElement(frame, "geom", name=name, type="mesh", mesh=name, group="3",
                      density=numbers([face_density]), rgba="0.92 0.90 0.84 1",
                      friction="1 0.005 0.0001", condim="4", solref="0.004 1")
        begin = end
    handle_y = -OUTER_RADIUS - EXPOSED + HANDLE_LENGTH/2
    hw, hl = HANDLE_WIDTH/2, HANDLE_LENGTH/2
    handle = [(0, -hl), (hw, -hl+tip_length), (hw, hl), (-hw, hl), (-hw, -hl+tip_length)]
    add_prism(asset, "fan_handle_mesh", handle, thickness=HANDLE_THICKNESS)
    ET.SubElement(frame, "geom", name="fan_handle", type="mesh", mesh="fan_handle_mesh",
                  pos=numbers([0, handle_y, (THICKNESS+HANDLE_THICKNESS)/2]),
                  mass=numbers([HANDLE_MASS]), rgba="0.57 0.38 0.19 1")
    ET.indent(model, space="  ")
    return model


if __name__ == "__main__":
    MODEL.write_text(ET.tostring(build(), encoding="unicode") + "\n")
