"""Running a model on one kept hour."""
from __future__ import annotations

import numpy as np
import torch

from .model import pad16


@torch.no_grad()
def predict_frame(model, x: np.ndarray, lsky: np.ndarray, ta: float,
                  device: torch.device, amp: bool):
    """LST [deg C] and L_in [W m-2] of one 1 km frame, float32 (H, W)."""
    xt = torch.from_numpy(x)[None].to(device).float()
    lt = torch.from_numpy(lsky)[None].to(device)
    tt = torch.tensor([ta], dtype=torch.float32, device=device)
    xp, H, W = pad16(xt)
    lp = pad16(lt[:, None])[0][:, 0]
    with torch.autocast(device.type, enabled=amp):
        pt, pl = model(xp, tt, lp)
    return (pt[0, :H, :W].float().cpu().numpy(),
            pl[0, :H, :W].float().cpu().numpy())


def pick_device(name: str | None = None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
