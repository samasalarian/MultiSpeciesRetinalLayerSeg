#!/usr/bin/env python3
"""Segment the ILM and ten retinal layer boundaries in a chick OCT B-scan (11-boundary U-Net).

    python predict.py --input scan.tif --output-dir results/scan

The chick model always produces an output. The ILM safety rule never moves a
boundary and never rejects a scan: columns with an unreliable ILM are excluded only
from RNFL colouring and recorded for expert review (status ok or review).
Exit codes: 0 output written, 2 unreadable or unsupported input file, 1 ordering check failed.
See the repository root README.md and LAYERS.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chick_seg import __version__
from chick_seg.pipeline import InputError, choose_device, load_config, load_model, ordering_report, read_and_validate, run
from chick_seg.render import boundaries_overlay, layers_overlay

OUTPUTS = ("boundaries.csv", "boundaries.npy", "visibility.npy", "ilm_reliability.csv", "info.json",
           "layers_overlay.tif", "boundaries_overlay.tif")


def write_boundaries_csv(path: Path, boundaries: list[str], rows: np.ndarray, vis: np.ndarray, visible: np.ndarray) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", *[f"{b}_{field}" for b in boundaries for field in ("row", "visibility", "visible")]])
        for x in range(rows.shape[1]):
            line: list[object] = [x]
            for c in range(len(boundaries)):
                line += ["" if not visible[c, x] else f"{rows[c, x]:.1f}", f"{vis[c, x]:.6f}", int(visible[c, x])]
            writer.writerow(line)


def write_reliability_csv(path: Path, ilm_rows: np.ndarray, safety: dict) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "ILM_row", "ILM_visible", "ILM_reliable", "reason", "intensity_step", "RNFL_filled"])
        for x in range(ilm_rows.shape[0]):
            visible = bool(np.isfinite(ilm_rows[x]))
            step = safety["step"][x]
            writer.writerow([x, f"{ilm_rows[x]:.1f}" if visible else "", int(visible), int(bool(safety["reliable"][x])),
                             safety["reason"][x], "" if not np.isfinite(step) else f"{step:.4f}",
                             int(visible and not safety["rnfl_suppressed"][x])])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True, help="single-page grayscale TIFF B-scan")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--auto-crop", action="store_true",
                    help="input is a full-height frame: crop 300 rows around the outer retina by intensity first")
    ap.add_argument("--device", default="auto", help="auto (default), cpu, cuda or mps")
    ap.add_argument("--layer-alpha", type=float, default=0.5, help="layer fill opacity in layers_overlay.tif (0-1]")
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    ap.add_argument("--model", help=argparse.SUPPRESS)  # retired option, kept only to give a clear message
    args = ap.parse_args()
    if args.model is not None and args.model != "unet":
        ap.error(f"--model {args.model} is no longer available: the chick release contains only the 11-boundary U-Net. "
                 "Remove --model.")
    if not 0 < args.layer_alpha <= 1:
        ap.error("--layer-alpha must be in (0, 1]")

    cfg = load_config()
    existing = [name for name in OUTPUTS if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        print(f"error: {args.output_dir} already has {existing}; use --overwrite or another --output-dir", file=sys.stderr)
        return 2
    try:
        gray, input_info = read_and_validate(args.input, cfg, args.auto_crop)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    device = choose_device(args.device)
    model, digest = load_model(cfg, device)
    try:
        result = run(model, gray, cfg, device, args.auto_crop)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    boundaries = cfg["boundaries"]
    rows, vis, visible, safety = result["rows"], result["visibility"], result["visible"], result["safety"]
    order = ordering_report(rows, visible)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "boundaries.npy", rows)
    np.save(args.output_dir / "visibility.npy", vis)
    write_boundaries_csv(args.output_dir / "boundaries.csv", boundaries, rows, vis, visible)
    write_reliability_csv(args.output_dir / "ilm_reliability.csv", rows[0], safety)
    Image.fromarray(boundaries_overlay(gray, rows)).save(args.output_dir / "boundaries_overlay.tif")
    Image.fromarray(layers_overlay(gray, rows, args.layer_alpha, safety["rnfl_suppressed"])).save(args.output_dir / "layers_overlay.tif")

    reasons = {r: int((safety["reason"] == r).sum()) for r in ("reliable", "edge", "no_step", "hidden")}
    status = safety["status"]
    th = safety["thresholds"]
    messages = {
        "ok": "ILM reliable in at least {pct:.0%} of visible columns; RNFL is not coloured in any flagged column (see ilm_reliability.csv).",
        "review": "REVIEW: {flagged} of {visible} visible ILM columns ({share:.1f}%) are unreliable. RNFL is not coloured in those "
                  "columns; all other output is complete. Check the flagged columns (ilm_reliability.csv) before using RNFL.",
    }
    height = gray.shape[0]
    info = {
        "package_version": __version__,
        "model": cfg["model"],
        "model_description": cfg["description"],
        "checkpoint": cfg["checkpoint"],
        "checkpoint_sha256": digest,
        "checkpoint_key": cfg["checkpoint_key"],
        "input": {"file": args.input.name, "height": int(gray.shape[0]), "width": int(gray.shape[1]),
                  "dtype": input_info["dtype"], "mode": input_info["mode"], "channels": input_info["channels"],
                  "auto_crop": args.auto_crop},
        "preprocessing": result["preprocessing"],
        "boundaries": boundaries,
        "boundary_definition": "ILM = upper surface of the retina (top of RNFL); others = lower edge of each named layer (see LAYERS.md)",
        "coordinates": "row index in the input image, 0 = top row, increasing downward; one value per input column; NaN = not visible",
        "visibility_thresholds": cfg["visibility_thresholds"],
        "visible_columns": {b: int(visible[i].sum()) for i, b in enumerate(boundaries)},
        "visible_rows_outside_image": int(((rows[visible] < 0) | (rows[visible] > height - 1)).sum()),
        "ordering_check": order,
        "ilm_safety": {
            "status": status,
            "message": messages[status].format(pct=1 - th["review_fraction"], flagged=safety["unreliable_columns"],
                                                visible=safety["visible_columns"], share=100 * safety["unreliable_fraction"]),
            "visible_ilm_columns": safety["visible_columns"],
            "flagged_ilm_columns": safety["unreliable_columns"],
            "flagged_percent_of_visible": round(100 * safety["unreliable_fraction"], 2),
            "column_reasons": reasons,
            "reason_definitions": {
                "edge": f"ILM within {th['edge_rows']} rows of the top of the model input (vitreous not observable; retina may be cut by the crop)",
                "no_step": f"normalised intensity 2-6 px below the ILM minus 2-6 px above it is below {th['min_step']:.4f}",
                "hidden": "ILM predicted not visible (no RNFL fill)",
            },
            "thresholds": th,
            "rnfl_filled_columns": int(((~safety["rnfl_suppressed"]) & np.isfinite(rows[0]) & np.isfinite(rows[1])).sum()),
            "boundaries_moved": False,
        },
        "outputs": {
            "boundaries.npy": f"float32 [{len(boundaries)}, {gray.shape[1]}] boundary rows (NaN where not visible)",
            "visibility.npy": f"float32 [{len(boundaries)}, {gray.shape[1]}] visibility probability",
            "boundaries.csv": "one line per column: <B>_row (blank if not visible), <B>_visibility, <B>_visible",
            "ilm_reliability.csv": "one line per column: ILM row, visible, reliable, reason, intensity step, RNFL filled",
            "layers_overlay.tif": f"RGB uint8 {gray.shape[0]}x{gray.shape[1]}, layer fills (alpha {args.layer_alpha}); RNFL omitted only in columns where the ILM is flagged",
            "boundaries_overlay.tif": f"RGB uint8 {gray.shape[0]}x{gray.shape[1]}, 1-px boundary lines (all predicted boundaries, including flagged ILM columns)",
        },
        "runtime": {"device": str(device), "torch": torch.__version__, "python": platform.python_version()},
        "note": "Performance estimates are the cross-validation results in the root README; this output carries no accuracy.",
    }
    (args.output_dir / "info.json").write_text(json.dumps(info, indent=2))
    if not order["passed"]:
        print(f"{args.input.name}: ORDERING CHECK FAILED -> {args.output_dir}")
        return 1
    print(f"{args.input.name}: ILM safety {status.upper()} ({safety['unreliable_columns']}/{safety['visible_columns']} "
          f"visible ILM columns flagged) -> {args.output_dir}")
    if status != "ok":
        print(info["ilm_safety"]["message"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
