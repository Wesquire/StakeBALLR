#!/usr/bin/env python3
"""
Master Pipeline: Generate a cartoon giraffe 3D model.

This script orchestrates the full generation pipeline:
  1. Generate 3D mesh from text prompt via Shap-E
  2. Post-process mesh (cleanup, optimize, convert to GLB)
  3. Output web-ready GLB file for Three.js viewer

Usage:
  python scripts/generate_giraffe.py
  python scripts/generate_giraffe.py --steps 128 --guidance 20.0
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.generate_shap_e import generate_3d_from_text
from pipeline.mesh_processor import process_mesh

PROMPT = (
    "A cute cartoon giraffe with exaggerated big eyes, "
    "short stubby legs, bright yellow with orange spots, "
    "friendly smile, 3D cartoon style, Pixar-like"
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate Cartoon Giraffe 3D Model")
    parser.add_argument("--prompt", type=str, default=PROMPT)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--guidance", type=float, default=15.0)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    print("=" * 60)
    print("StakeBALLR 3D Generation Pipeline")
    print("=" * 60)
    print(f"Prompt: {args.prompt}")
    print(f"Steps: {args.steps} | Guidance: {args.guidance}")
    print(f"Output: {args.output_dir}")
    print("=" * 60)

    # Step 1: Generate raw mesh from text
    print("\n>>> STEP 1: Shap-E Text-to-3D Generation")
    raw_files = generate_3d_from_text(
        prompt=args.prompt,
        output_dir=args.output_dir,
        batch_size=1,
        guidance_scale=args.guidance,
        num_steps=args.steps,
    )

    # Step 2: Post-process to GLB
    ply_files = [f for f in raw_files if f.endswith(".ply")]
    if ply_files:
        print("\n>>> STEP 2: Mesh Post-Processing")
        glb_path = os.path.join(args.output_dir, "giraffe_cartoon.glb")
        process_mesh(
            input_path=ply_files[0],
            output_path=glb_path,
            target_faces=50000,
            smooth_iterations=2,
        )
        print(f"\n{'=' * 60}")
        print(f"SUCCESS! Cartoon giraffe generated.")
        print(f"GLB file: {glb_path}")
        print(f"Open viewer/index.html to view the 3D model.")
        print(f"{'=' * 60}")
    else:
        print("[ERROR] No PLY files generated. Check Shap-E output.")


if __name__ == "__main__":
    main()
