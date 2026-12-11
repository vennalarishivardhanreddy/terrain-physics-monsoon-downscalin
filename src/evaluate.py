"""Evaluation: RMSE, 99th-percentile bias and CSI for heavy rain (> 64.5 mm/day).

Compares the trained model against a bilinear-interpolation baseline of the
coarse precipitation, on the held-out test years, and writes
``outputs/predictions.nc`` for the notebook.

    python -m src.evaluate --checkpoint outputs/<run>/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr
from torch.utils.data import DataLoader

from .dataset import MonsoonDownscalingDataset, load_config, make_splits
from .model import build_model


# ---------------------------------------------------------------------------
# Metrics (numpy, NaN = outside observation mask)
# ---------------------------------------------------------------------------
def rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    m = np.isfinite(obs) & np.isfinite(pred)
    return float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2)))


def percentile_bias(pred: np.ndarray, obs: np.ndarray, p: float = 99) -> float:
    """Relative bias (%) of the p-th percentile of all valid grid-point values."""
    m = np.isfinite(obs) & np.isfinite(pred)
    po, pp = np.percentile(obs[m], p), np.percentile(pred[m], p)
    return float(100 * (pp - po) / po)


def gridpoint_percentile_bias(pred: np.ndarray, obs: np.ndarray, p: float = 99) -> np.ndarray:
    """Map (H, W) of p-th percentile bias in mm/day, computed through time per grid cell."""
    return np.nanpercentile(pred, p, axis=0) - np.nanpercentile(obs, p, axis=0)


def contingency(pred: np.ndarray, obs: np.ndarray, thr: float) -> dict:
    m = np.isfinite(obs) & np.isfinite(pred)
    p, o = pred[m] > thr, obs[m] > thr
    hits, fa, miss = int((p & o).sum()), int((p & ~o).sum()), int((~p & o).sum())
    return {"hits": hits, "false_alarms": fa, "misses": miss}


def csi(pred: np.ndarray, obs: np.ndarray, thr: float = 64.5) -> float:
    c = contingency(pred, obs, thr)
    d = c["hits"] + c["false_alarms"] + c["misses"]
    return float(c["hits"] / d) if d else float("nan")


def all_metrics(pred, obs, thr=64.5, p=99) -> dict:
    c = contingency(pred, obs, thr)
    pod = c["hits"] / max(c["hits"] + c["misses"], 1)
    far = c["false_alarms"] / max(c["hits"] + c["false_alarms"], 1)
    return {"rmse": rmse(pred, obs), f"p{p}_bias_pct": percentile_bias(pred, obs, p),
            f"csi_{thr}": csi(pred, obs, thr), "pod": pod, "far": far, **c}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, ds, device, batch_size=32) -> np.ndarray:
    model.eval()
    out = []
    for b in DataLoader(ds, batch_size=batch_size):
        out.append(torch.expm1(model(b["coarse"].to(device), b["terrain"].to(device))).cpu())
    return torch.cat(out)[:, 0].numpy()


def bilinear_baseline(arr, idx, shape) -> np.ndarray:
    c = torch.from_numpy(np.nan_to_num(arr.coarse_precip[idx]))[:, None]
    return F.interpolate(c, size=shape, mode="bilinear", align_corners=False)[:, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()

    cfg = load_config(a.config)
    ev = cfg["evaluation"]
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    arr, _, splits = make_splits(cfg)
    ds = MonsoonDownscalingDataset(arr, splits[a.split].idx, ckpt["stats"])  # training-time normalisation

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, ds.n_coarse, ds.n_terrain).to(device)
    model.load_state_dict(ckpt["model"])

    obs = arr.target[ds.idx]
    mask = np.isfinite(obs)
    pred = np.where(mask, predict(model, ds, device), np.nan)
    base = np.where(mask, bilinear_baseline(arr, ds.idx, obs.shape[1:]), np.nan)

    thr, p = ev["heavy_rain_threshold"], ev["extreme_percentile"]
    results = {"model": all_metrics(pred, obs, thr, p), "bilinear": all_metrics(base, obs, thr, p)}

    out_dir = Path(a.checkpoint).parent
    (out_dir / f"metrics_{a.split}.json").write_text(json.dumps(results, indent=2))
    dims = ("time", "lat", "lon")
    xr.Dataset(
        {"obs": (dims, obs), "model": (dims, pred), "bilinear": (dims, base),
         "elevation": (("lat", "lon"), arr.terrain[0])},
        coords={"time": arr.time[ds.idx], "lat": arr.lat, "lon": arr.lon},
        attrs={"units": "mm/day", "split": a.split},
    ).to_netcdf(out_dir / f"predictions_{a.split}.nc")

    print(f"{'':10s}{'RMSE':>8s}{'P99 bias %':>12s}{'CSI>' + str(thr):>10s}{'POD':>7s}{'FAR':>7s}")
    for k, m in results.items():
        print(f"{k:10s}{m['rmse']:8.2f}{m[f'p{p}_bias_pct']:12.1f}{m[f'csi_{thr}']:10.3f}{m['pod']:7.2f}{m['far']:7.2f}")
    print(f"Saved metrics and predictions to {out_dir}/")


if __name__ == "__main__":
    main()
