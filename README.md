# StakeBALLR - 3D Model Generation Pipeline

Proof-of-concept pipeline for AI-powered 3D model generation, supporting multiple open-source backends.

## Quick Start

```bash
# Generate the cartoon giraffe
python3 pipeline/procedural_giraffe.py

# View the 3D model in browser
python3 -m http.server 8000
# Open http://localhost:8000/viewer/
```

## Pipeline Architecture

```
Text Prompt ──> [Shap-E / TRELLIS.2] ──> Raw Mesh (PLY/OBJ)
                                              │
                                              v
                                     [Mesh Processor]
                                     - Cleanup & optimize
                                     - Normalize & center
                                     - Export GLB
                                              │
                                              v
                                    [Three.js Viewer]
                                    - WebGL rendering
                                    - Orbit controls
                                    - PBR materials
```

## Supported Backends

| Backend | Type | GPU Required | Quality |
|---------|------|-------------|---------|
| **TRELLIS.2** | Text/Image → 3D | 24GB+ VRAM | Excellent |
| **Shap-E** | Text/Image → 3D | Optional (CPU ok) | Good |
| **TripoSR** | Image → 3D | 8GB+ VRAM | Very Good |
| **Procedural** | Code → 3D | None | Stylized |

## File Structure

```
├── pipeline/
│   ├── generate_shap_e.py      # Shap-E text-to-3D
│   ├── trellis_pipeline.py     # TRELLIS.2 reference pipeline
│   ├── mesh_processor.py       # PLY/OBJ → optimized GLB
│   └── procedural_giraffe.py   # Procedural cartoon giraffe
├── viewer/
│   └── index.html              # Three.js GLB viewer
├── output/
│   ├── giraffe_cartoon.glb     # Generated 3D model (GLB)
│   ├── giraffe_cartoon.obj     # OBJ format
│   └── giraffe_cartoon.ply     # PLY with vertex colors
├── scripts/
│   └── generate_giraffe.py     # Master pipeline script
└── requirements.txt
```

## Generation Prompt

> "A cute cartoon giraffe with exaggerated big eyes, short stubby legs, bright yellow with orange spots, friendly smile, 3D cartoon style, Pixar-like"
