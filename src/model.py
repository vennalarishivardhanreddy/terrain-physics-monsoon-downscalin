"""Terrain-Aware U-Net with DEM skip-connection fusion.

Two encoders run in parallel on the fine (0.25°) grid:

* **Meteorological encoder** — coarse predictors (1°) are bilinearly
  up-sampled to the fine grid and encoded by a standard U-Net encoder.
* **Terrain encoder** — static SRTM features (elevation, slope, aspect) plus
  the dynamic orographic-uplift channel ``V850 · ∇h``.

At every resolution level the terrain features are fused into the skip
connection that feeds the decoder. With ``fusion: gated`` (default) the
terrain branch produces both a feature map and a sigmoid gate conditioned on
the meteorology, so terrain influence can be switched on where the flow is
up-slope and off in the lee:

    skip_l = met_l + sigmoid(G_l([met_l, ter_l])) * T_l(ter_l)

The head outputs ``log1p(rain)`` through a softplus, so predictions are
non-negative by construction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(c: int) -> int:
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(_groups(cout), cout), nn.SiLU(),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(cout, cout, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(_groups(cout), cout), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class TerrainFusion(nn.Module):
    def __init__(self, c_met: int, c_ter: int, mode: str = "gated"):
        super().__init__()
        self.mode = mode
        if mode == "gated":
            self.proj = nn.Conv2d(c_ter, c_met, 1)
            self.gate = nn.Conv2d(c_met + c_ter, c_met, 1)
        elif mode == "concat":
            self.proj = nn.Conv2d(c_met + c_ter, c_met, 1)
        else:
            raise ValueError(f"Unknown fusion mode {mode}")

    def forward(self, met, ter):
        if self.mode == "gated":
            g = torch.sigmoid(self.gate(torch.cat([met, ter], 1)))
            return met + g * self.proj(ter)
        return self.proj(torch.cat([met, ter], 1))


class TerrainAwareUNet(nn.Module):
    def __init__(self, n_coarse: int, n_terrain: int, base_channels: int = 32,
                 depth: int = 3, dropout: float = 0.1, fusion: str = "gated"):
        super().__init__()
        self.depth = depth
        ch = [base_channels * 2 ** i for i in range(depth + 1)]
        tch = [max(8, c // 2) for c in ch]

        self.met_enc = nn.ModuleList(
            [DoubleConv(n_coarse, ch[0])] + [DoubleConv(ch[i - 1], ch[i], dropout) for i in range(1, depth + 1)]
        )
        self.ter_enc = nn.ModuleList(
            [DoubleConv(n_terrain, tch[0])] + [DoubleConv(tch[i - 1], tch[i]) for i in range(1, depth + 1)]
        )
        self.fuse = nn.ModuleList([TerrainFusion(ch[i], tch[i], fusion) for i in range(depth + 1)])

        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(depth, 0, -1)])
        self.dec = nn.ModuleList([DoubleConv(2 * ch[i - 1], ch[i - 1], dropout) for i in range(depth, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, coarse: torch.Tensor, terrain: torch.Tensor) -> torch.Tensor:
        """coarse: (B, Cc, Hc, Wc); terrain: (B, Ct, H, W) -> log1p rain (B, 1, H, W)."""
        H, W = terrain.shape[-2:]
        x = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False)

        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
            terrain = F.pad(terrain, (0, pw, 0, ph), mode="replicate")

        skips, t = [], terrain
        for i in range(self.depth + 1):
            if i > 0:
                x, t = F.max_pool2d(x, 2), F.max_pool2d(t, 2)
            x, t = self.met_enc[i](x), self.ter_enc[i](t)
            x = self.fuse[i](x, t)
            skips.append(x)

        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x)
            x = dec(torch.cat([x, skips[self.depth - 1 - j]], 1))

        out = F.softplus(self.head(x))
        return out[..., :H, :W]


def build_model(cfg: dict, n_coarse: int, n_terrain: int) -> TerrainAwareUNet:
    m = cfg["model"]
    return TerrainAwareUNet(n_coarse, n_terrain, m["base_channels"], m["depth"],
                            m.get("dropout", 0.0), m.get("fusion", "gated"))


if __name__ == "__main__":
    net = TerrainAwareUNet(5, 5)
    y = net(torch.randn(2, 5, 8, 9), torch.randn(2, 5, 32, 36))
    print(y.shape, f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")
