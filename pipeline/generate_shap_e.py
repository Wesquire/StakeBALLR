"""
Shap-E Text-to-3D Generation Pipeline

Uses OpenAI's Shap-E model to generate 3D objects from text prompts.
Shap-E works by:
  1. Encoding 3D assets into implicit function parameters (NeRF + SDF)
  2. Training a conditional diffusion model on those parameters
  3. At inference, generating parameters directly from text/image prompts

This produces a full 3D implicit representation in one forward pass.
"""

import os
import sys
import argparse
import torch
import numpy as np
from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model, load_config
from shap_e.util.notebooks import (
    create_pan_cameras,
    decode_latent_images,
    decode_latent_mesh,
)


def generate_3d_from_text(
    prompt: str,
    output_dir: str = "output",
    batch_size: int = 1,
    guidance_scale: float = 15.0,
    num_steps: int = 64,
    model_resolution: int = 256,
):
    """
    Generate a 3D model from a text prompt using Shap-E.

    Args:
        prompt: Text description of the 3D object to generate
        output_dir: Directory to save output files
        batch_size: Number of samples to generate
        guidance_scale: Classifier-free guidance scale (higher = more prompt adherence)
        num_steps: Number of diffusion steps (more = higher quality, slower)
        model_resolution: Resolution for mesh extraction
    """
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pipeline] Using device: {device}")
    print(f"[Pipeline] Prompt: '{prompt}'")
    print(f"[Pipeline] Steps: {num_steps}, Guidance: {guidance_scale}")

    # Load the text-conditional generation model and transmitter
    print("[Pipeline] Loading Shap-E models...")
    xm = load_model("transmitter", device=device)
    model = load_model("text300M", device=device)
    diffusion = diffusion_from_config(load_config("diffusion"))

    # Generate latent representations via guided diffusion
    print(f"[Pipeline] Sampling {batch_size} latent(s) with {num_steps} steps...")
    latents = sample_latents(
        batch_size=batch_size,
        model=model,
        diffusion=diffusion,
        guidance_scale=guidance_scale,
        model_kwargs=dict(texts=[prompt] * batch_size),
        progress=True,
        clip_denoised=True,
        use_fp16=False,
        use_karras=True,
        karras_steps=num_steps,
        sigma_min=1e-3,
        sigma_max=160,
        s_churn=0,
    )

    # Decode each latent into a mesh and save
    output_files = []
    for i, latent in enumerate(latents):
        print(f"[Pipeline] Decoding latent {i+1}/{len(latents)} to mesh...")

        # Decode to a textured mesh (PLY format)
        t = decode_latent_mesh(xm, latent).tri_mesh()

        ply_path = os.path.join(output_dir, f"mesh_{i:03d}.ply")
        with open(ply_path, "wb") as f:
            t.write_ply(f)
        print(f"[Pipeline] Saved PLY: {ply_path}")
        output_files.append(ply_path)

        # Also save OBJ for broader compatibility
        obj_path = os.path.join(output_dir, f"mesh_{i:03d}.obj")
        with open(obj_path, "w") as f:
            t.write_obj(f)
        print(f"[Pipeline] Saved OBJ: {obj_path}")
        output_files.append(obj_path)

    # Generate preview renders
    print("[Pipeline] Generating preview renders...")
    cameras = create_pan_cameras(model_resolution, device)
    for i, latent in enumerate(latents):
        images = decode_latent_images(xm, latent, cameras, rendering_mode="nerf")
        for j, img in enumerate(images):
            img_path = os.path.join(output_dir, f"render_{i:03d}_{j:03d}.png")
            img.save(img_path)
        print(f"[Pipeline] Saved {len(images)} preview renders for sample {i}")

    print(f"[Pipeline] Generation complete! Files saved to: {output_dir}")
    return output_files


def main():
    parser = argparse.ArgumentParser(description="Shap-E Text-to-3D Generation")
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt describing the 3D object",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for generated files",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=15.0,
        help="Classifier-free guidance scale",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=64,
        help="Number of diffusion steps",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=256,
        help="Mesh extraction resolution",
    )
    args = parser.parse_args()

    generate_3d_from_text(
        prompt=args.prompt,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        guidance_scale=args.guidance_scale,
        num_steps=args.steps,
        model_resolution=args.resolution,
    )


if __name__ == "__main__":
    main()
