# Apartment Twin

A renter's move-in record is usually a camera roll. This project turns a short phone walkthrough into a 3D Gaussian splat you can move through, so the unit itself is the document.

The pipeline is small on purpose: check the capture, train the splat, export it.

## Why a twin, not a photo set

Photos miss the corner you did not think to shoot. A splat made from a continuous walk keeps the kitchen, the scuff by the door, and the view from the hallway in one model. That is the record you want on the day you move out.

## Pipeline

```mermaid
flowchart LR
  P["Phone walkthrough"] --> V["src/validate_data.py"]
  V --> T["src/train.py"]
  C["configs/indoor_mcmc.yaml"] --> T
  T --> E["src/export.py"]
  E --> M["Navigable twin"]
```

| File | Job |
|---|---|
| `src/validate_data.py` | Reject a capture that will not reconstruct |
| `configs/indoor_mcmc.yaml` | Indoor training settings |
| `src/train.py` | Fit the 3D Gaussian splat |
| `src/export.py` | Write the model you can open |
| `notebook/apartment_twin.ipynb` | The same path, cell by cell |
| `scripts/setup_colab.sh` | Colab bootstrap |

```mermaid
sequenceDiagram
  participant Phone
  participant Check as Validate
  participant Train
  participant Export
  Phone->>Check: Frames from a 2-minute walk
  Check->>Train: Capture is usable
  Train->>Train: MCMC fit from indoor_mcmc.yaml
  Train->>Export: Gaussians
  Export->>Phone: A model you can orbit
```

## Run it

Local training needs a GPU. Colab is the path `scripts/setup_colab.sh` is for.

```bash
python src/validate_data.py --help
python src/train.py --help
python src/export.py --help
```

Or open `notebook/apartment_twin.ipynb` after the Colab setup script.

## What this signals

A computer-vision system with a user: the capture is a phone, the output is a document a landlord and a renter can both look at, and the method is current (3D Gaussian Splatting) rather than a mesh from 2016.
