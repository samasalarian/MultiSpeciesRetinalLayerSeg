"""Layer reconstruction and review overlays for the eleven-boundary chick task.

(Copy of the project module oct_outer_retina/layer_render.py; only the boundary-name
import is replaced by the same constant.)

Boundary k (k = 0..10) in ``ELEVEN_BOUNDARY_NAMES`` order is a row per column:
ILM, then the lower edge of RNFL, GCL, IPL, INL, OPL, ONL, ELM, EZ, IZ and RPE.
Layer i (i = 1..10) occupies the rows strictly below boundary i-1 down to and
including boundary i, so RNFL lies between the ILM and the RNFL lower edge.

A layer is filled only in columns where both of its boundaries are visible
(finite). Rows above the ILM (vitreous) and below the RPE lower edge are never
labelled, and nothing is interpolated across hidden columns.
"""

from __future__ import annotations

import numpy as np

ELEVEN_BOUNDARY_NAMES = ("ILM", "RNFL", "GCL", "IPL", "INL", "OPL", "ONL", "ELM", "EZ", "IZ", "RPE")

LAYER_NAMES_ELEVEN = ELEVEN_BOUNDARY_NAMES[1:]  # RNFL ... RPE, label values 1..10
BOUNDARY_RGB_ELEVEN = (
    (255, 255, 255),  # ILM
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (255, 128, 0), (128, 255, 0), (128, 0, 255), (255, 0, 192),
)
LAYER_RGB_ELEVEN = BOUNDARY_RGB_ELEVEN[1:]


def _check(rows: np.ndarray) -> None:
    if rows.ndim != 2 or rows.shape[0] != len(ELEVEN_BOUNDARY_NAMES):
        raise ValueError(f"expected [11, width] boundary rows, got {rows.shape}")


def layer_label_map(rows: np.ndarray, height: int, rnfl_suppressed: np.ndarray | None = None) -> np.ndarray:
    """uint8 [height, width]: 0 = unlabelled (vitreous, below RPE, hidden), 1-10 = RNFL..RPE.

    ``rnfl_suppressed`` (bool per column, optional) leaves RNFL unfilled in those
    columns, e.g. where the ILM was flagged unreliable. Boundaries are not moved
    and every other layer is unaffected.
    """
    _check(rows)
    width = rows.shape[1]
    labels = np.zeros((height, width), np.uint8)
    for layer in range(1, len(ELEVEN_BOUNDARY_NAMES)):
        upper, lower = rows[layer - 1], rows[layer]
        both = np.isfinite(upper) & np.isfinite(lower)
        if layer == 1 and rnfl_suppressed is not None:
            both &= ~np.asarray(rnfl_suppressed, bool)
        for x in np.flatnonzero(both):
            y0 = max(int(round(float(upper[x]))) + 1, 0)
            y1 = min(int(round(float(lower[x]))), height - 1)
            if y0 <= y1:
                labels[y0:y1 + 1, x] = layer
    return labels


def _base_rgb(gray: np.ndarray) -> np.ndarray:
    if gray.dtype == np.uint8:
        base = gray
    else:
        values = gray.astype(np.float64)
        span = values.max() - values.min()
        base = np.zeros(gray.shape, np.uint8) if span == 0 else np.round((values - values.min()) / span * 255).astype(np.uint8)
    return np.repeat(base[:, :, None], 3, axis=2)


def layers_overlay(gray: np.ndarray, rows: np.ndarray, alpha: float = 0.5, rnfl_suppressed: np.ndarray | None = None) -> np.ndarray:
    """RGB uint8 at the input size: each layer blended in its colour; unlabelled pixels unchanged."""
    labels = layer_label_map(rows, gray.shape[0], rnfl_suppressed)
    base = _base_rgb(gray).astype(np.float32)
    out = base.copy()
    for value, colour in enumerate(LAYER_RGB_ELEVEN, start=1):
        mask = labels == value
        out[mask] = (1 - alpha) * base[mask] + alpha * np.asarray(colour, np.float32)
    return np.round(out).astype(np.uint8)


def boundaries_overlay(gray: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """RGB uint8 at the input size: 1-px boundary lines in visible columns, joined between neighbours."""
    _check(rows)
    out = _base_rgb(gray).copy()
    height = out.shape[0]
    for channel, colour in enumerate(BOUNDARY_RGB_ELEVEN):
        previous = None
        for x in range(rows.shape[1]):
            if not np.isfinite(rows[channel, x]):
                previous = None
                continue
            y = int(round(float(rows[channel, x])))
            y0, y1 = (y, y) if previous is None else (min(previous, y), max(previous, y))
            y0, y1 = max(y0, 0), min(y1, height - 1)
            if y0 <= y1:
                out[y0:y1 + 1, x] = colour
            previous = y
    return out


def ordering_report(rows: np.ndarray, min_gap: float = 1.0) -> dict[str, int | bool]:
    """Count non-finite visible values and adjacent visible pairs closer than ``min_gap`` (crossings)."""
    _check(rows)
    pairs = violations = 0
    for k in range(rows.shape[0] - 1):
        both = np.isfinite(rows[k]) & np.isfinite(rows[k + 1])
        pairs += int(both.sum())
        violations += int((rows[k + 1][both] - rows[k][both] < min_gap).sum())
    return {"adjacent_visible_pairs": pairs, "order_violations_or_crossings": violations, "passed": violations == 0}
