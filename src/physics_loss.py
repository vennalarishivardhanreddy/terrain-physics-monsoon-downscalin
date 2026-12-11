"""Physics-informed loss for rainfall downscaling.

    L = L_data + lambda_q * L_quantile + lambda_phys * (lambda_mass * L_mass + lambda_flux * L_flux)

L_data      Tail-weighted MSE in log1p space. Weights ``1 + alpha * y_obs`` stop
            the network from trading extremes for a good mean.
L_quantile  Extreme-quantile matching: |Q_tau(pred) - Q_tau(obs)| / Q_tau(obs)
            over valid pixels in the batch (tau = 0.99 by default). Directly
            penalises the drizzle bias / extreme under-prediction typical of
            MSE-trained downscalers.
L_mass      Water-mass conservation: the block mean of the fine prediction over
            each coarse cell must equal the coarse precipitation
            (relative L1, mask-aware).
L_flux      Moisture-flux budget: column water balance gives
            P <= -div(IVT) + E - dW/dt. Coarse-cell predicted rain above that
            bound (+ tolerance) is penalised with a hinge — a one-sided,
            noise-tolerant constraint because reanalysis budgets do not close
            exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_block_mean(x: torch.Tensor, mask: torch.Tensor, f: int):
    """Mean of x over f x f blocks counting only valid pixels. Returns (mean, valid_frac)."""
    m = mask.float()
    s = F.avg_pool2d(x * m, f)
    n = F.avg_pool2d(m, f)
    return s / n.clamp_min(1e-6), n


def masked_quantile(x: torch.Tensor, mask: torch.Tensor, q: float) -> torch.Tensor:
    v = x[mask]
    if v.numel() == 0:
        return x.new_zeros(())
    return torch.quantile(v, q)


class PhysicsInformedLoss(nn.Module):
    def __init__(self, upscale_factor: int, tail_weight_alpha: float = 0.05,
                 quantile: float = 0.99, lambda_q: float = 0.1, lambda_phys: float = 0.5,
                 lambda_mass: float = 1.0, lambda_flux: float = 0.2, flux_tolerance: float = 5.0):
        super().__init__()
        self.f = upscale_factor
        self.alpha, self.q = tail_weight_alpha, quantile
        self.lq, self.lp = lambda_q, lambda_phys
        self.lm, self.lf, self.tol = lambda_mass, lambda_flux, flux_tolerance

    @classmethod
    def from_config(cls, cfg: dict) -> "PhysicsInformedLoss":
        return cls(cfg["domain"]["upscale_factor"], **cfg["loss"])

    def forward(self, pred_log: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict]:
        mask = batch["mask"]
        y_log, y_mm = batch["y_log"], batch["y_mm"]
        pred_mm = torch.expm1(pred_log)

        # data term — tail-weighted MSE in log space
        w = (1 + self.alpha * y_mm) * mask
        l_data = (w * (pred_log - y_log) ** 2).sum() / w.sum().clamp_min(1)

        # extreme-quantile term
        qo = masked_quantile(y_mm, mask, self.q)
        qp = masked_quantile(pred_mm, mask, self.q)
        l_q = (qp - qo).abs() / (qo + 1.0)

        # mass conservation on coarse cells
        pc, frac = masked_block_mean(pred_mm, mask, self.f)
        ref = batch["coarse_precip"]
        valid = frac > 0.5
        l_mass = ((pc - ref).abs() / (ref + 1.0))[valid].mean() if valid.any() else pred_log.new_zeros(())

        # moisture-flux budget upper bound
        excess = F.relu(pc - batch["budget"] - self.tol)
        l_flux = (excess / (batch["budget"] + self.tol))[valid].mean() if valid.any() else pred_log.new_zeros(())

        l_phys = self.lm * l_mass + self.lf * l_flux
        total = l_data + self.lq * l_q + self.lp * l_phys
        parts = {"total": total.item(), "data": l_data.item(), "quantile": l_q.item(),
                 "mass": l_mass.item(), "flux": l_flux.item()}
        return total, parts
