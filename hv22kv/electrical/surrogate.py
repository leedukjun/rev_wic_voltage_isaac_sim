"""Surrogate model for electric field distortion/enhancement factor due to the robot body.

When the metallic UR10e wrist (tool0) or metallic hook approaches a 22 kV conductor,
the local electric field is amplified by a factor beta >= 1 relative to the background field (without robot).
- Default mode: semi-empirical sphere-rod formula (conducting sphere/rod distortion)
  calibratable from Elmer FEM / COMSOL sweep data.
- MLP mode: loads PyTorch/NumPy weights trained on the FEM dataset.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from hv22kv.constants import CONDUCTOR_RADIUS_M, TOOL_RADIUS_M


class FieldEnhancementSurrogate:
    """Predict E_max (kV/m RMS) accounting for field distortion from metallic robot parts."""

    def __init__(self, weights_npz: Optional[str] = None, wrist_radius_m: float = 0.045) -> None:
        self.wrist_radius_m = wrist_radius_m
        self.weights = None
        if weights_npz is not None:
            d = np.load(weights_npz)
            self.weights = (d["w1"], d["b1"], d["w2"], d["b2"], d["x_mean"], d["x_std"])

    def enhancement_factor(self, gap_m: float, object_radius_m: float) -> float:
        """Schwaiger / sphere-rod electric field enhancement factor (1.0 .. 12.0).

        - Far from conductor (gap >> r): floating conducting sphere in uniform field has beta -> 3.0.
        - Very close to conductor: double-image effect increases beta as (r + gap) / r.
        """
        g = max(float(gap_m), 0.002)
        r = max(float(object_radius_m), 0.003)
        # Smooth transition from 1.5 (far, rounded wrist) -> 3.0 (uniform field) -> sharp increase for g < 2r
        p_ratio = (g + r) / (r + CONDUCTOR_RADIUS_M)
        beta_far = 1.0 + 2.0 * math.exp(-g / 0.80)
        beta_near = 1.0 + 1.4 / max(p_ratio - 0.5, 0.25)
        return float(np.clip(max(beta_far, beta_near), 1.0, 12.0))

    def predict_wrist_e_max(self, e_bg_kv_m: float, min_phase_gap_m: float) -> float:
        """Peak electric field (kV/m RMS) on the metallic UR10e wrist surface (tool0)."""
        if self.weights is not None:
            w1, b1, w2, b2, xm, xs = self.weights
            x = np.array([e_bg_kv_m, min_phase_gap_m, self.wrist_radius_m], dtype=np.float64)
            xn = (x - xm) / np.maximum(xs, 1e-6)
            h = np.tanh(xn @ w1 + b1)
            beta = float(np.clip(1.0 + np.exp((h @ w2 + b2)[0]), 1.0, 15.0))
            return e_bg_kv_m * beta
        beta = self.enhancement_factor(min_phase_gap_m, self.wrist_radius_m)
        return float(e_bg_kv_m * beta)

    def predict_tip_e_max(self, e_bg_kv_m: float, min_phase_gap_m: float) -> float:
        """Peak electric field (kV/m RMS) at the metallic hook tip of the hot-stick."""
        beta = self.enhancement_factor(min_phase_gap_m, TOOL_RADIUS_M)
        return float(e_bg_kv_m * beta)


def train_torch_surrogate(
    x_samples: np.ndarray,
    beta_targets: np.ndarray,
    out_npz: str,
    epochs: int = 800,
    lr: float = 1e-2,
    device: str = "cpu",
) -> float:
    """Train a small MLP (3 -> 32 -> 1) in PyTorch on FEM sweep data and save to .npz."""
    import torch
    import torch.nn as nn

    xm = x_samples.mean(axis=0)
    xs = np.maximum(x_samples.std(axis=0), 1e-6)
    xn = torch.tensor((x_samples - xm) / xs, dtype=torch.float32, device=device)
    y = torch.tensor(np.log(np.maximum(beta_targets - 1.0, 1e-3))[:, None], dtype=torch.float32, device=device)

    net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(xn), y)
        loss.backward()
        opt.step()

    w1 = net[0].weight.detach().cpu().numpy().T
    b1 = net[0].bias.detach().cpu().numpy()
    w2 = net[2].weight.detach().cpu().numpy().T
    b2 = net[2].bias.detach().cpu().numpy()
    np.savez(out_npz, w1=w1, b1=b1, w2=w2, b2=b2, x_mean=xm, x_std=xs)
    return float(loss.item())
