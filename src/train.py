"""Train the Terrain-Aware U-Net with the physics-informed loss.

    python -m src.train                       # uses configs/config.yaml
    python -m src.train --epochs 5            # quick run
    python -m src.train --lambda-phys 0       # ablation: no physics constraints
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import load_config, make_splits
from .model import build_model
from .physics_loss import PhysicsInformedLoss


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, opt=None):
    train = opt is not None
    model.train(train)
    agg, n = {}, 0
    with torch.set_grad_enabled(train):
        for b in loader:
            b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
            pred = model(b["coarse"], b["terrain"])
            loss, parts = loss_fn(pred, b)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            bs = b["coarse"].shape[0]
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v * bs
            n += bs
    return {k: v / n for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lambda-phys", type=float)
    ap.add_argument("--run-name")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.epochs is not None:
        cfg["training"]["epochs"] = a.epochs
    if a.lambda_phys is not None:
        cfg["loss"]["lambda_phys"] = a.lambda_phys
    tc = cfg["training"]
    seed_all(cfg["experiment"]["seed"])

    dev = tc.get("device", "auto")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev)

    arr, stats, ds = make_splits(cfg)
    dl_tr = DataLoader(ds["train"], tc["batch_size"], shuffle=True, num_workers=tc["num_workers"], drop_last=True)
    dl_va = DataLoader(ds["val"], tc["batch_size"], num_workers=tc["num_workers"])

    model = build_model(cfg, ds["train"].n_coarse, ds["train"].n_terrain).to(device)
    loss_fn = PhysicsInformedLoss.from_config(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    run = a.run_name or f"{cfg['experiment']['name']}_lphys{cfg['loss']['lambda_phys']}"
    out = Path(cfg["experiment"]["output_dir"]) / run
    out.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Run {run} | {device} | {n_params / 1e6:.2f}M params | "
          f"train {len(ds['train'])} / val {len(ds['val'])} days")

    best, wait, history = float("inf"), 0, []
    for ep in range(1, tc["epochs"] + 1):
        t0 = time.time()
        tr = run_epoch(model, dl_tr, loss_fn, device, opt)
        va = run_epoch(model, dl_va, loss_fn, device)
        sched.step()
        history.append({"epoch": ep, "train": tr, "val": va})
        print(f"ep {ep:3d} | train {tr['total']:.4f} | val {va['total']:.4f} "
              f"(data {va['data']:.3f} q {va['quantile']:.3f} mass {va['mass']:.3f} flux {va['flux']:.3f}) "
              f"| {time.time() - t0:.1f}s")
        if va["total"] < best:
            best, wait = va["total"], 0
            torch.save({"model": model.state_dict(), "stats": stats, "config": cfg, "epoch": ep}, out / "best.pt")
        else:
            wait += 1
            if wait >= tc["patience"]:
                print(f"Early stopping at epoch {ep}")
                break

    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"Best val loss {best:.4f} — checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
