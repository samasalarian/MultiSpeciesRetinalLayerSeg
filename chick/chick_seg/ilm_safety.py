"""Conservative ILM reliability rule for eleven-boundary inference.

The rule never moves a boundary. It only labels each predicted ILM column as
reliable or not, so that downstream rendering can leave RNFL unfilled where the
top of the RNFL is not trustworthy, and so that scans with many such columns are
flagged for expert review.

Per visible ILM column, on the model's own normalised input (robust 1-99.5th
percentile scaling to [0, 1]; real image rows only, never padding):

* ``edge``: the ILM lies within ``edge_rows`` rows of the top of the image, so the
  vitreous above it is not observable (and the retina may be cut by the crop);
* ``no_step``: the mean intensity 2-6 px below the ILM minus the mean 2-6 px above
  it is below ``min_step``. A true ILM is a dark-vitreous -> bright-RNFL step; an
  ILM predicted inside the vitreous (or inside tissue) has no such step.

Columns where the ILM is not visible are reported as ``hidden`` (RNFL is already
unfilled there). Scan status: ``review`` if the unreliable fraction of visible ILM
columns exceeds ``review_fraction`` (or no ILM column is visible), else ``ok``. The
rule never rejects a scan: RNFL is suppressed only in the individual unreliable
columns, and all outputs are always produced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

ABOVE = (2, 6)  # rows above the ILM: y-6 .. y-2
BELOW = (2, 6)  # rows below the ILM: y+2 .. y+6


@dataclass(frozen=True)
class IlmSafetyThresholds:
    min_step: float
    edge_rows: int = 6
    review_fraction: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)


def ilm_step(normalized: np.ndarray, ilm_rows: np.ndarray) -> np.ndarray:
    """Below-minus-above mean intensity at each column (NaN if hidden or a band leaves the image)."""
    height, width = normalized.shape
    step = np.full(width, np.nan, np.float32)
    for x in np.flatnonzero(np.isfinite(ilm_rows)):
        y = int(round(float(ilm_rows[x])))
        a0, a1 = y - ABOVE[1], y - ABOVE[0] + 1
        b0, b1 = y + BELOW[0], y + BELOW[1] + 1
        if a0 < 0 or b1 > height:
            continue
        step[x] = float(normalized[b0:b1, x].mean() - normalized[a0:a1, x].mean())
    return step


def ilm_reliability(normalized: np.ndarray, ilm_rows: np.ndarray, thresholds: IlmSafetyThresholds) -> dict:
    """Return per-column reliability for the predicted ILM without changing it."""
    if normalized.ndim != 2 or ilm_rows.shape != (normalized.shape[1],):
        raise ValueError("expected a 2-D normalised image and one ILM row per column")
    visible = np.isfinite(ilm_rows)
    step = ilm_step(normalized, ilm_rows)
    reason = np.full(ilm_rows.shape, "hidden", dtype=object)
    reason[visible] = "reliable"
    edge = visible & (np.where(visible, ilm_rows, np.inf) < thresholds.edge_rows)
    no_step = visible & ~edge & ~(step >= thresholds.min_step)  # NaN step also fails
    reason[edge] = "edge"
    reason[no_step] = "no_step"
    unreliable = edge | no_step
    n_visible = int(visible.sum())
    fraction = float(unreliable.sum() / n_visible) if n_visible else 0.0
    status = "review" if n_visible == 0 or fraction > thresholds.review_fraction else "ok"
    return {"reliable": visible & ~unreliable, "unreliable": unreliable, "reason": reason, "step": step,
            "visible_columns": n_visible, "unreliable_columns": int(unreliable.sum()),
            "unreliable_fraction": fraction, "status": status}
