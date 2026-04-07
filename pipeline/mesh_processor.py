"""
Mesh Post-Processor

Converts raw Shap-E output (PLY/OBJ) to optimized GLB format
suitable for web rendering with Three.js.

Pipeline: PLY -> trimesh -> cleanup -> optimize -> GLB
"""

import os
import argparse
import numpy as np

try:
    import trimesh
except ImportError:
    raise ImportError("trimesh is required: pip install trimesh")


def process_mesh(
    input_path: str,
    output_path: str = None,
    target_faces: int = 50000,
    smooth_iterations: int = 2,
    center: bool = True,
    normalize: bool = True,
):
    """
    Process and optimize a 3D mesh for web viewing.

    Args:
        input_path: Path to input mesh (PLY, OBJ, STL, etc.)
        output_path: Path for output GLB file
        target_faces: Target face count for simplification
        smooth_iterations: Laplacian smoothing iterations
        center: Center the mesh at origin
        normalize: Normalize to unit bounding box
    """
    if output_path is None:
        base = os.path.splitext(input_path)[0]
        output_path = base + ".glb"

    print(f"[MeshProcessor] Loading: {input_path}")
    mesh = trimesh.load(input_path)

    if isinstance(mesh, trimesh.Scene):
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
        else:
            raise ValueError("No valid meshes found in scene")

    print(f"[MeshProcessor] Original: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")

    # Fix normals
    mesh.fix_normals()

    # Remove degenerate faces
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.remove_unreferenced_vertices()

    # Simplify if needed
    if len(mesh.faces) > target_faces:
        print(f"[MeshProcessor] Simplifying to ~{target_faces} faces...")
        mesh = mesh.simplify_quadric_decimation(target_faces)
        print(f"[MeshProcessor] After simplification: {len(mesh.faces)} faces")

    # Smooth
    if smooth_iterations > 0:
        print(f"[MeshProcessor] Applying {smooth_iterations} smoothing iterations...")
        trimesh.smoothing.filter_laplacian(mesh, iterations=smooth_iterations)

    # Center at origin
    if center:
        mesh.vertices -= mesh.centroid

    # Normalize to unit bounding box
    if normalize:
        scale = 1.0 / max(mesh.extents)
        mesh.vertices *= scale

    print(f"[MeshProcessor] Final: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
    print(f"[MeshProcessor] Bounds: {mesh.bounds}")

    # Export as GLB
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    mesh.export(output_path, file_type="glb")
    file_size = os.path.getsize(output_path) / 1024
    print(f"[MeshProcessor] Exported GLB: {output_path} ({file_size:.1f} KB)")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Mesh Post-Processor")
    parser.add_argument("input", help="Input mesh file (PLY, OBJ, etc.)")
    parser.add_argument("--output", "-o", help="Output GLB file path")
    parser.add_argument("--target-faces", type=int, default=50000)
    parser.add_argument("--smooth", type=int, default=2)
    parser.add_argument("--no-center", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    process_mesh(
        input_path=args.input,
        output_path=args.output,
        target_faces=args.target_faces,
        smooth_iterations=args.smooth,
        center=not args.no_center,
        normalize=not args.no_normalize,
    )


if __name__ == "__main__":
    main()
