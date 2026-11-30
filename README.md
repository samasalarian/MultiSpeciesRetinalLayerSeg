# Multi-species retinal layer segmentation

Trained models that segment retinal layers in OCT B-scans of mouse and chick.

- **Mouse:** predicts 9 layers and 10 boundaries.
- **Chick:** an 11-boundary U-Net. It predicts the ILM (the upper surface of the retina) and the lower edge of ten layers, with per-column visibility. All ten layers are filled, including RNFL.

Layer and boundary definitions, names and colours: [`mouse/LAYERS.md`](mouse/LAYERS.md) and [`chick/LAYERS.md`](chick/LAYERS.md).

## Install

The chick weights (`chick/*.pth`) are stored with [Git LFS](https://git-lfs.com). Install Git LFS before cloning, or run `git lfs pull` afterwards.

One environment serves all models (Python 3.12):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Input

Put mouse images in `input/mouse/` and chick images in `input/chick/`.

- **Mouse:** an 8-bit greyscale or RGB retinal crop of exactly 300 rows × 1000 columns, vitreous at the top. Don't resize.
- **Chick:** a single-page greyscale TIFF, 1000 pixels wide, vitreous at the top.
  - **Pre-cropped scans are preferred:** 240–320 rows containing the whole retina with some vitreous above it.
  - Full-height frames need `--auto-crop`, which keeps 300 rows around the outer retina. **Steep or tilted retinas can leave this automatic crop**; such scans are usually flagged for review, and a reviewed crop gives a better result.

Images that fail a check are reported and skipped; the others are still processed.

## Run

```bash
python predict.py --species mouse
python predict.py --species chick
python predict.py --species chick --auto-crop   # full-height chick frames
```

Further options (optic nerve head exclusion for mouse): `python predict.py --help`.

## Output

Results appear in `output/mouse/<image>/` and `output/chick/<image>/`:

- `tif/layers_overlay.tif`: the input image with each predicted layer filled in its colour.
- `tif/boundaries_overlay.tif`: the input image with each predicted boundary drawn as a 1-pixel line.
- `data/`: boundary rows per column (`boundaries.csv`, `boundaries.npy`) and run details (`info.json`).
  - Chick also writes visibility (`visibility.npy`) and the ILM reliability per column (`ilm_reliability.csv`).
  - Mouse also writes the label mask `tif/mask.tif`.

Both overlays are 8-bit RGB TIFFs at the input size, with no legend or margin.

## Chick ILM safety check

The chick model always produces an output. Columns with an unreliable ILM are excluded only from RNFL coloring and are recorded for expert review.

A column is flagged when the image is not clearly brighter just below the predicted ILM than just above it (the vitreous-to-retina step), or when the ILM touches the top of the image. Boundaries are never moved.

| Status | Meaning |
|---|---|
| `ok` | at most 2% of visible ILM columns flagged |
| `review` | more than 2% flagged. A warning is shown; check the flagged columns before using RNFL. |

The status, flagged columns, percentage, reasons and thresholds are recorded in `data/info.json` and `data/ilm_reliability.csv`.

## Accuracy

Cross-validation boundary mean absolute error (MAE):

| Model | Boundary MAE |
|---|---|
| Mouse | 0.90 ± 0.08 px |
| Chick 11-boundary U-Net | 1.683 px (all 11 boundaries) |

The released checkpoints were trained on the full development datasets; the MAE values above come from cross-validation, not from the released checkpoints.
All development data were normal retinas.
