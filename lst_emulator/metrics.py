"""Metrics and test pixels of the paper."""
from __future__ import annotations

from typing import Dict

import numpy as np


def test_columns(W: int) -> np.ndarray:
    """The eastern 15 % of the columns of a tile (the test strip). The
    western 70 % were used for training and the next 15 % for validation."""
    c = np.arange(W) / W
    return c >= 0.85


def test_mask(valid: np.ndarray, edge: int) -> np.ndarray:
    """Valid pixels of the test strip without a band of `edge` pixels at the
    tile border."""
    m = valid & test_columns(valid.shape[1])[None, :]
    if edge:
        m[:edge], m[-edge:], m[:, :edge], m[:, -edge:] = False, False, False, False
    return m


class Stats:
    """RMSE over all pixels and R2 within each frame (the spatial pattern),
    averaged over frames. Frames with fewer than 100 pixels are skipped, and
    frames with a spatial standard deviation below 0.5 K (LST) or 2 W m-2
    (L_in) do not count for R2."""

    def __init__(self):
        self.se = {"ts": 0.0, "lin": 0.0}
        self.n = 0
        self.r2 = {"ts": [], "lin": []}

    def add(self, pred: Dict[str, np.ndarray], true: Dict[str, np.ndarray],
            m: np.ndarray) -> None:
        if m.sum() < 100:
            return
        for key in ("ts", "lin"):
            p, y = pred[key][m], true[key][m]
            self.se[key] += float(((p - y) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            if y.std() >= (0.5 if key == "ts" else 2.0):
                self.r2[key].append(max(-1.0, 1.0 - float(((p - y) ** 2).sum()) / ss_tot))
        self.n += int(m.sum())

    def result(self) -> Dict[str, float]:
        if not self.n:
            return {}
        out = {}
        for key in ("ts", "lin"):
            out[f"rmse_{key}"] = (self.se[key] / self.n) ** 0.5
            out[f"r2_{key}"] = (float(np.mean(self.r2[key])) if self.r2[key]
                                else float("nan"))
        return out
