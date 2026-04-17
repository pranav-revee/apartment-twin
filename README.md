# apartment-twin

> Turn a 2-minute phone scan into a photorealistic 3D record of your apartment.
> Built for renter move-in/move-out condition documentation.

[ANIMATED GIF PLACEHOLDER — replace with flythrough recording from SuperSplat]

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pranav-revee/apartment-twin/blob/main/notebook/apartment_twin.ipynb)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Live Demo

[Click to explore the apartment in 3D →](YOUR_SUPERSPLAT_LINK)

*(No app install required — runs in any browser)*

## The Problem

26% of renters lose part of their security deposit, often over damage disputes that hinge on ambiguous photographic evidence. Flat photos taken at move-in don't capture spatial context — a single scratch photo can't prove it was pre-existing without showing *where* on the wall it sits relative to the door frame, the outlet, the window. 3D Gaussian Splatting solves this by creating a navigable, photorealistic 3D record that preserves the full spatial context of every surface, corner, and fixture. This project makes that technology accessible to anyone with a phone: scan your apartment, train for free on Colab, and share an interactive link with your landlord.

## Pipeline

```
📱 Phone Scan    →    📸 Polycam Export    →    🧠 gsplat Training    →    🌐 SuperSplat Viewer
  (2 min)            (COLMAP format)           (A100, ~18 min)           (browser, 60 FPS)
```

1. **Phone Scan** — Walk through each room with Polycam recording video; LiDAR provides depth anchoring on supported iPhones.
2. **Polycam Export** — Polycam reconstructs camera poses and exports the dataset in COLMAP format (images + `cameras.txt`, `images.txt`, `points3D.txt`).
3. **gsplat Training** — A Colab notebook trains a 3D Gaussian Splat using gsplat's MCMC strategy on a free A100, producing a `.ply` point cloud.
4. **SuperSplat Viewer** — Upload the PLY to SuperSplat's browser editor, compress to `.spz`, and share a public link — no app install needed.

## Results

| Metric | Value |
|---|---|
| Training time (A100) | ~18 min (30k iterations) |
| GPU memory | ~5.6 GB peak |
| Output size (PLY) | ~135 MB |
| Output size (SPZ compressed) | ~13 MB |
| Gaussians | ~620k |
| Browser rendering | 60+ FPS |
| Capture time | ~2 min |

## Quickstart

**1. Clone this repo**

```bash
git clone https://github.com/YOUR_USERNAME/apartment-twin.git
cd apartment-twin
```

**2. Open the Colab notebook**

Click the badge above or open [`notebook/apartment_twin.ipynb`](notebook/apartment_twin.ipynb) directly in Google Colab.

**3. Point to your data and run**

Update `DATA_DIR` to your Polycam COLMAP export (on Google Drive) and `RESULT_DIR` to where you want the trained PLY saved, then **Runtime → Run all**.

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Polycam over COLMAP CLI** | Polycam provides LiDAR-anchored camera poses on iPhone Pro models, far more robust than running COLMAP from scratch on indoor scenes with repetitive textures and uniform walls. |
| **gsplat over INRIA's original** | gsplat is actively maintained, pip-installable, ~2× faster training, and ships with MCMC strategy built in — no patching required. |
| **MCMC over default densification** | MCMC converges faster on bounded indoor scenes and avoids the over-densification artifacts (floater clouds near walls) common with the default adaptive density control in rooms. |
| **Bilateral grid for appearance** | Indoor apartments have mixed lighting — warm lamps, cool daylight through windows, fluorescent overheads. The bilateral grid models per-image appearance variation without baking color shifts into the geometry. |
| **Half-resolution training (`data_factor=2`)** | Full 4032×3024 iPhone photos are overkill for documentation viewing. Half-res trains ~4× faster with negligible quality loss at web viewing scales. |

## Known Limitations

- **Mirrors and windows** — Reflective and transparent surfaces produce ghost geometry behind the glass. *Fix:* crop artifacts in SuperSplat's brush tool post-training.
- **Textureless white walls** — COLMAP (and Polycam's photogrammetry mode) struggles to find feature matches on blank surfaces. *Fix:* use Polycam's LiDAR mode on iPhone 12 Pro+ for depth-anchored reconstruction.
- **Metric scale** — Physically accurate measurements are only possible with LiDAR-anchored captures (Polycam Pro). Photogrammetry-only exports use arbitrary relative units.

## Project Structure

```
apartment-twin/
├── notebook/apartment_twin.ipynb   ← primary deliverable (Colab)
├── src/
│   ├── validate_data.py            ← pre-training data checker
│   ├── train.py                    ← gsplat training wrapper
│   ├── export.py                   ← PLY export + SuperSplat instructions
│   └── utils.py                    ← GPU info, timing, helpers
├── configs/indoor_mcmc.yaml        ← indoor-tuned hyperparameters
├── scripts/setup_colab.sh          ← one-shot Colab installer
└── README.md
```

## Tech Stack

| Component | Tool | Why |
|---|---|---|
| 3D Capture | [Polycam](https://poly.cam/) | LiDAR + photogrammetry, exports COLMAP format |
| Training | [gsplat](https://github.com/nerfstudio-project/gsplat) v1.x | Fast, pip-installable 3DGS with MCMC |
| Compute | Google Colab (A100) | Free tier sufficient, no local GPU needed |
| Viewer | [SuperSplat](https://playcanvas.com/supersplat/editor) | Browser-based, shareable links, built-in editor |
| Framework | PyTorch + CUDA | gsplat's backend |

## Citation

```bibtex
@article{ye2025gsplat,
    title={gsplat: An Open-Source Library for Gaussian Splatting},
    author={Ye, Vickie and Turkulainen, Matias and the gsplat contributors},
    journal={arXiv preprint arXiv:2409.06765},
    year={2025}
}
```

## License

Apache 2.0
