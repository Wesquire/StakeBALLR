#!/usr/bin/env python3
"""
Procedural Cartoon Giraffe Generator

Generates a stylized cartoon giraffe using geometric primitives.
Design principles match the prompt:
  - Exaggerated big eyes
  - Short stubby legs
  - Bright yellow with orange spots
  - Friendly smile
  - Pixar-like 3D cartoon style

Exports as GLB for web viewing with Three.js.
"""

import os
import numpy as np
import trimesh
from trimesh.creation import cylinder, capsule, icosphere, uv_sphere


# Color palette (RGBA 0-255)
YELLOW_BODY = [255, 210, 50, 255]
ORANGE_SPOT = [255, 140, 30, 255]
DARK_BROWN = [90, 55, 30, 255]
WHITE_EYE = [255, 255, 255, 255]
BLACK_PUPIL = [20, 20, 20, 255]
PINK_INNER = [255, 170, 170, 255]
TAN_BELLY = [255, 230, 150, 255]
HORN_COLOR = [200, 170, 100, 255]


def color_mesh(mesh, rgba):
    """Apply a solid color to all vertices of a mesh."""
    colors = np.tile(np.array(rgba, dtype=np.uint8), (len(mesh.vertices), 1))
    mesh.visual.vertex_colors = colors
    return mesh


def make_body():
    """Chunky cartoon body - rounded and plump."""
    body = icosphere(subdivisions=3, radius=1.0)
    body.vertices[:, 0] *= 1.3   # wider
    body.vertices[:, 1] *= 0.85  # slightly shorter
    body.vertices[:, 2] *= 0.9   # slightly less deep
    body = color_mesh(body, YELLOW_BODY)
    body.apply_translation([0, 1.2, 0])
    return body


def make_belly():
    """Lighter belly patch."""
    belly = icosphere(subdivisions=3, radius=0.75)
    belly.vertices[:, 0] *= 0.9
    belly.vertices[:, 1] *= 0.7
    belly.vertices[:, 2] *= 0.5
    belly = color_mesh(belly, TAN_BELLY)
    belly.apply_translation([0, 1.0, 0.45])
    return belly


def make_neck():
    """Long cartoon neck - slightly curved."""
    segments = 12
    points = []
    radii = []
    for i in range(segments + 1):
        t = i / segments
        x = 0.15 * np.sin(t * 0.5)
        y = 1.8 + t * 2.2
        z = -0.1 + t * 0.3
        points.append([x, y, z])
        radii.append(0.38 - t * 0.08)

    meshes = []
    for i in range(len(points) - 1):
        seg_height = np.linalg.norm(np.array(points[i + 1]) - np.array(points[i]))
        seg = cylinder(radius=radii[i], height=seg_height, sections=16)

        direction = np.array(points[i + 1]) - np.array(points[i])
        direction = direction / np.linalg.norm(direction)
        mid = (np.array(points[i]) + np.array(points[i + 1])) / 2

        up = np.array([0, 1, 0])
        if abs(np.dot(direction, up)) < 0.999:
            axis = np.cross(up, direction)
            axis = axis / np.linalg.norm(axis)
            angle = np.arccos(np.clip(np.dot(up, direction), -1, 1))
            rot = trimesh.transformations.rotation_matrix(angle, axis)
            seg.apply_transform(rot)

        seg.apply_translation(mid)
        seg = color_mesh(seg, YELLOW_BODY)
        meshes.append(seg)

    return meshes


def make_head():
    """Big round cartoon head with wide cheeks."""
    head = icosphere(subdivisions=3, radius=0.65)
    head.vertices[:, 0] *= 1.1  # wider
    head.vertices[:, 2] *= 1.05
    head = color_mesh(head, YELLOW_BODY)
    head.apply_translation([0, 4.3, 0.25])
    return head


def make_snout():
    """Rounded snout/muzzle."""
    snout = icosphere(subdivisions=3, radius=0.38)
    snout.vertices[:, 0] *= 1.0
    snout.vertices[:, 1] *= 0.7
    snout.vertices[:, 2] *= 1.0
    snout = color_mesh(snout, TAN_BELLY)
    snout.apply_translation([0, 4.0, 0.75])
    return snout


def make_nostrils():
    """Two small dark nostrils."""
    meshes = []
    for side in [-1, 1]:
        nostril = icosphere(subdivisions=2, radius=0.06)
        nostril = color_mesh(nostril, DARK_BROWN)
        nostril.apply_translation([side * 0.12, 3.95, 1.05])
        meshes.append(nostril)
    return meshes


def make_eyes():
    """Big expressive cartoon eyes - the key feature!"""
    meshes = []
    for side in [-1, 1]:
        # White of eye (large!)
        eye_white = icosphere(subdivisions=3, radius=0.22)
        eye_white.vertices[:, 2] *= 0.6
        eye_white = color_mesh(eye_white, WHITE_EYE)
        eye_white.apply_translation([side * 0.35, 4.4, 0.7])
        meshes.append(eye_white)

        # Iris (dark)
        iris = icosphere(subdivisions=2, radius=0.13)
        iris.vertices[:, 2] *= 0.5
        iris = color_mesh(iris, DARK_BROWN)
        iris.apply_translation([side * 0.33, 4.4, 0.85])
        meshes.append(iris)

        # Pupil (black, with slight offset for character)
        pupil = icosphere(subdivisions=2, radius=0.07)
        pupil.vertices[:, 2] *= 0.5
        pupil = color_mesh(pupil, BLACK_PUPIL)
        pupil.apply_translation([side * 0.31, 4.42, 0.9])
        meshes.append(pupil)

        # Eye shine (specular highlight)
        shine = icosphere(subdivisions=1, radius=0.04)
        shine.vertices[:, 2] *= 0.4
        shine = color_mesh(shine, WHITE_EYE)
        shine.apply_translation([side * 0.28, 4.47, 0.92])
        meshes.append(shine)

    return meshes


def make_ears():
    """Floppy leaf-shaped ears."""
    meshes = []
    for side in [-1, 1]:
        ear = icosphere(subdivisions=2, radius=0.2)
        ear.vertices[:, 0] *= 0.4
        ear.vertices[:, 1] *= 1.2
        ear.vertices[:, 2] *= 0.3
        ear = color_mesh(ear, YELLOW_BODY)
        ear.apply_translation([side * 0.6, 4.65, 0.0])

        # Rotate ears outward
        angle = side * 0.4
        rot = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        ear.apply_transform(rot)
        meshes.append(ear)

        # Inner ear (pink)
        inner = icosphere(subdivisions=2, radius=0.12)
        inner.vertices[:, 0] *= 0.3
        inner.vertices[:, 1] *= 0.9
        inner.vertices[:, 2] *= 0.2
        inner = color_mesh(inner, PINK_INNER)
        inner.apply_translation([side * 0.6, 4.65, 0.08])
        inner.apply_transform(rot)
        meshes.append(inner)

    return meshes


def make_horns():
    """Two small ossicone horns with round tips."""
    meshes = []
    for side in [-1, 1]:
        # Horn shaft
        horn = cylinder(radius=0.06, height=0.35, sections=8)
        horn = color_mesh(horn, HORN_COLOR)
        horn.apply_translation([side * 0.2, 4.85, 0.1])
        meshes.append(horn)

        # Horn tip ball
        tip = icosphere(subdivisions=2, radius=0.09)
        tip = color_mesh(tip, ORANGE_SPOT)
        tip.apply_translation([side * 0.2, 5.05, 0.1])
        meshes.append(tip)

    return meshes


def make_legs():
    """Short stubby cartoon legs."""
    meshes = []
    positions = [
        (-0.55, 0, -0.3),   # front-left
        (0.55, 0, -0.3),    # front-right
        (-0.5, 0, 0.3),     # back-left (slightly narrower)
        (0.5, 0, 0.3),      # back-right
    ]
    for x, _, z in positions:
        # Stubby leg
        leg = cylinder(radius=0.18, height=0.7, sections=12)
        leg = color_mesh(leg, YELLOW_BODY)
        leg.apply_translation([x, 0.35, z])
        meshes.append(leg)

        # Hoof
        hoof = cylinder(radius=0.2, height=0.12, sections=12)
        hoof = color_mesh(hoof, DARK_BROWN)
        hoof.apply_translation([x, 0.02, z])
        meshes.append(hoof)

    return meshes


def make_tail():
    """Short cartoon tail with tuft."""
    # Tail body
    tail = cylinder(radius=0.05, height=0.5, sections=8)
    tail = color_mesh(tail, YELLOW_BODY)

    rot = trimesh.transformations.rotation_matrix(-0.6, [1, 0, 0])
    tail.apply_transform(rot)
    tail.apply_translation([0, 1.4, -0.85])

    # Tail tuft
    tuft = icosphere(subdivisions=2, radius=0.1)
    tuft.vertices[:, 1] *= 1.5
    tuft = color_mesh(tuft, DARK_BROWN)
    tuft.apply_translation([0, 1.2, -1.1])

    return [tail, tuft]


def make_spots():
    """Orange spots scattered on body and neck."""
    meshes = []
    np.random.seed(42)

    # Body spots
    body_spots = [
        (0.4, 1.5, 0.7, 0.15),
        (-0.5, 1.3, 0.5, 0.12),
        (0.6, 1.0, -0.4, 0.13),
        (-0.3, 1.6, -0.5, 0.11),
        (0.2, 0.9, 0.6, 0.10),
        (-0.6, 1.4, -0.2, 0.14),
        (0.5, 1.7, 0.2, 0.11),
    ]

    for x, y, z, r in body_spots:
        spot = icosphere(subdivisions=2, radius=r)
        spot.vertices[:, 2] *= 0.3  # flatten against body
        spot = color_mesh(spot, ORANGE_SPOT)
        spot.apply_translation([x, y, z])
        meshes.append(spot)

    # Neck spots
    neck_spots = [
        (0.25, 2.5, 0.2, 0.10),
        (-0.2, 3.0, 0.15, 0.09),
        (0.15, 3.5, 0.1, 0.08),
        (-0.25, 2.8, -0.1, 0.09),
        (0.2, 3.3, -0.15, 0.08),
    ]

    for x, y, z, r in neck_spots:
        spot = icosphere(subdivisions=2, radius=r)
        spot.vertices[:, 2] *= 0.3
        spot = color_mesh(spot, ORANGE_SPOT)
        spot.apply_translation([x, y, z])
        meshes.append(spot)

    return meshes


def make_smile():
    """A friendly curved smile on the snout."""
    points = []
    num_segments = 12
    for i in range(num_segments + 1):
        t = i / num_segments
        angle = -0.5 + t * 1.0  # arc from -0.5 to 0.5 radians
        x = 0.25 * np.sin(angle)
        y = 3.9 - 0.08 * np.cos(angle)
        z = 1.08
        points.append([x, y, z])

    meshes = []
    for i in range(len(points) - 1):
        seg = cylinder(radius=0.02, height=0.06, sections=6)
        mid = (np.array(points[i]) + np.array(points[i + 1])) / 2
        seg = color_mesh(seg, DARK_BROWN)
        seg.apply_translation(mid)
        meshes.append(seg)

    return meshes


def generate_giraffe(output_path: str = "output/giraffe_cartoon.glb"):
    """Assemble all parts into a complete cartoon giraffe and export."""
    print("[Giraffe] Assembling cartoon giraffe...")

    all_meshes = []

    print("[Giraffe]   Body...")
    all_meshes.append(make_body())
    all_meshes.append(make_belly())

    print("[Giraffe]   Neck...")
    all_meshes.extend(make_neck())

    print("[Giraffe]   Head...")
    all_meshes.append(make_head())
    all_meshes.append(make_snout())
    all_meshes.extend(make_nostrils())

    print("[Giraffe]   Eyes (big & expressive!)...")
    all_meshes.extend(make_eyes())

    print("[Giraffe]   Ears...")
    all_meshes.extend(make_ears())

    print("[Giraffe]   Horns...")
    all_meshes.extend(make_horns())

    print("[Giraffe]   Legs (short & stubby!)...")
    all_meshes.extend(make_legs())

    print("[Giraffe]   Tail...")
    all_meshes.extend(make_tail())

    print("[Giraffe]   Orange spots...")
    all_meshes.extend(make_spots())

    print("[Giraffe]   Smile...")
    all_meshes.extend(make_smile())

    # Flatten any nested lists
    flat_meshes = []
    for m in all_meshes:
        if isinstance(m, list):
            flat_meshes.extend(m)
        else:
            flat_meshes.append(m)

    # Combine all meshes
    print(f"[Giraffe] Combining {len(flat_meshes)} parts...")
    combined = trimesh.util.concatenate(flat_meshes)

    total_verts = len(combined.vertices)
    total_faces = len(combined.faces)
    print(f"[Giraffe] Total: {total_verts} vertices, {total_faces} faces")

    # Center at origin and scale
    combined.vertices -= combined.centroid
    scale = 2.0 / max(combined.extents)
    combined.vertices *= scale

    # Export
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Export GLB
    combined.export(output_path, file_type="glb")
    glb_size = os.path.getsize(output_path) / 1024
    print(f"[Giraffe] Exported GLB: {output_path} ({glb_size:.1f} KB)")

    # Also export OBJ for compatibility
    obj_path = output_path.replace(".glb", ".obj")
    combined.export(obj_path, file_type="obj")
    print(f"[Giraffe] Exported OBJ: {obj_path}")

    # Export PLY with vertex colors
    ply_path = output_path.replace(".glb", ".ply")
    combined.export(ply_path, file_type="ply")
    print(f"[Giraffe] Exported PLY: {ply_path}")

    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Procedural Cartoon Giraffe")
    parser.add_argument("--output", "-o", default="output/giraffe_cartoon.glb")
    args = parser.parse_args()
    generate_giraffe(args.output)
