"""
TRELLIS.2 Pipeline (Reference Implementation)

TRELLIS.2 is Microsoft's state-of-the-art 3D generation model (4B params).
This script provides the pipeline for when TRELLIS.2 is available locally.

Requirements:
  - NVIDIA GPU with 24GB+ VRAM (H100 recommended)
  - pip install git+https://github.com/microsoft/TRELLIS.2.git

Architecture Overview:
  1. Text/Image -> Multi-view diffusion generates consistent views
  2. Views -> O-Voxel sparse structure (field-free representation)
  3. O-Voxel -> Transformer decoder generates 3D latents
  4. Latents -> Mesh with PBR materials (albedo, roughness, metallic)

Performance (H100):
  - 512³ resolution: ~3 seconds
  - 1024³ resolution: ~17 seconds
  - 1536³ resolution: ~60 seconds
"""

import os
import argparse


def generate_with_trellis(
    prompt: str,
    output_dir: str = "output",
    resolution: int = 512,
    seed: int = 42,
):
    """
    Generate a 3D model using TRELLIS.2.

    This requires the TRELLIS.2 package and a compatible GPU.
    Install: pip install git+https://github.com/microsoft/TRELLIS.2.git
    """
    try:
        from trellis.pipelines import TrellisTextTo3DPipeline
    except ImportError:
        print("[TRELLIS] TRELLIS.2 not installed.")
        print("[TRELLIS] Install: pip install git+https://github.com/microsoft/TRELLIS.2.git")
        print("[TRELLIS] Requires: NVIDIA GPU with 24GB+ VRAM")
        return None

    os.makedirs(output_dir, exist_ok=True)

    print(f"[TRELLIS] Loading TRELLIS.2 pipeline...")
    pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")

    print(f"[TRELLIS] Generating from prompt: '{prompt}'")
    print(f"[TRELLIS] Resolution: {resolution}³, Seed: {seed}")

    result = pipeline(
        prompt=prompt,
        seed=seed,
        resolution=resolution,
    )

    # Export GLB with PBR materials
    glb_path = os.path.join(output_dir, "trellis_output.glb")
    result.export_glb(glb_path)
    print(f"[TRELLIS] Exported GLB: {glb_path}")

    return glb_path


def main():
    parser = argparse.ArgumentParser(description="TRELLIS.2 Text-to-3D Pipeline")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="output")
    parser.add_argument("--resolution", type=int, default=512, choices=[512, 1024, 1536])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_with_trellis(args.prompt, args.output_dir, args.resolution, args.seed)


if __name__ == "__main__":
    main()
