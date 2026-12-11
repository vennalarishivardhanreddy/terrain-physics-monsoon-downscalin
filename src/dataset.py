"""Data loading for terrain-aware monsoon downscaling.

Pipeline
--------
1. Open IMD daily gridded rainfall (0.25°) and ERA5 daily predictors with
   xarray, harmonise coordinate names, crop to the domain and JJAS months.
2. Align SRTM elevation to the fine grid: pre-aggregate the 90 m DEM to ~1 km,
   derive slope / aspect there (so sub-grid ruggedness survives), then
   block-average onto the 0.25° target grid.
3. Coarsen ERA5 predictors to the coarse grid (``upscale_factor`` x fine_res)
   so every coarse cell is exactly an ``f x f`` block of fine cells. This makes
   the mass-conservation constraint in ``physics_loss.py`` well defined.
4. Compute a dynamic terrain channel — orographic uplift ``w = V850 · ∇h`` —
   on the fine grid.
5. Normalise using training-period statistics only, and serve daily samples.

Run ``python -m src.dataset --make-synthetic`` to write a self-consistent
synthetic dataset (Aravalli-like ridge, SW monsoon flow) in the same NetCDF
layout as the real data, so the full pipeline can be tested without downloads.
"""
from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import yaml
from torch.utils.data import Dataset

EARTH_M_PER_DEG = 111_195.0
STATIC_TERRAIN = ["elevation", "slope", "sin_aspect", "cos_aspect"]


# ---------------------------------------------------------------------------
# Config & grid helpers
# ---------------------------------------------------------------------------
def load_config(path: str | Path = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def fine_grid(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    d = cfg["domain"]
    r = d["fine_res"]
    lat = np.round(np.arange(d["lat_min"], d["lat_max"] + r / 2, r), 4)
    lon = np.round(np.arange(d["lon_min"], d["lon_max"] + r / 2, r), 4)
    f = d["upscale_factor"]
    if len(lat) % f or len(lon) % f:
        raise ValueError(
            f"Fine grid {len(lat)}x{len(lon)} is not divisible by upscale_factor={f}; "
            "adjust the domain bounds."
        )
    return lat, lon


def _standardise(obj):
    """Rename lat/lon/time variants and sort latitude ascending."""
    rename = {}
    for name in list(obj.dims) + list(obj.coords):
        low = name.lower()
        if low in ("latitude", "lat", "y") and name != "lat":
            rename[name] = "lat"
        elif low in ("longitude", "lon", "x") and name != "lon":
            rename[name] = "lon"
        elif low in ("valid_time", "date") and "time" not in obj.dims:
            rename[name] = "time"
    obj = obj.rename(rename)
    if "lat" in obj.dims and obj.lat.size > 1 and obj.lat[0] > obj.lat[-1]:
        obj = obj.sortby("lat")
    return obj


def _open(path_pattern: str) -> xr.Dataset:
    files = sorted(glob.glob(path_pattern))
    if not files:
        raise FileNotFoundError(f"No files match {path_pattern}")
    if len(files) == 1:
        return _standardise(xr.open_dataset(files[0]))
    return _standardise(xr.open_mfdataset(files, combine="by_coords"))


def _select_season(ds: xr.Dataset, months: list[int]) -> xr.Dataset:
    ds["time"] = ds.indexes["time"].normalize()
    return ds.sel(time=ds.time.dt.month.isin(months))


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------
def load_dem(path: str, var: str | None = None) -> xr.DataArray:
    """Load SRTM (GeoTIFF via rioxarray, or NetCDF) as DataArray(lat, lon) in m."""
    if path.endswith((".tif", ".tiff")):
        import rioxarray  # noqa: F401  (registers the engine)

        dem = xr.open_dataarray(path, engine="rasterio").squeeze("band", drop=True)
    else:
        ds = xr.open_dataset(path)
        dem = ds[var] if var else ds[list(ds.data_vars)[0]]
    dem = _standardise(dem).astype("float32")
    return dem.where(dem > -500)  # SRTM voids / ocean fill values


def terrain_features(dem: xr.DataArray, lat: np.ndarray, lon: np.ndarray,
                     work_res: float = 0.01) -> xr.Dataset:
    """Elevation, slope (deg), sin/cos aspect aggregated onto (lat, lon)."""
    r = lat[1] - lat[0]
    dem = dem.sel(lat=slice(lat[0] - r, lat[-1] + r), lon=slice(lon[0] - r, lon[-1] + r))

    # 1) pre-aggregate high-res DEM to ~work_res to keep memory bounded
    native = float(abs(dem.lat[1] - dem.lat[0]))
    k = max(1, int(round(work_res / native)))
    if k > 1:
        dem = dem.coarsen(lat=k, lon=k, boundary="trim").mean()
    dem = dem.fillna(0.0)

    # 2) slope / aspect at working resolution
    dlat = float(dem.lat[1] - dem.lat[0]) * EARTH_M_PER_DEG
    dlon = float(dem.lon[1] - dem.lon[0]) * EARTH_M_PER_DEG * np.cos(np.deg2rad(dem.lat.values))[:, None]
    dz_dy, dz_dx = np.gradient(dem.values, axis=(0, 1))
    dz_dy, dz_dx = dz_dy / dlat, dz_dx / dlon
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    aspect = np.arctan2(-dz_dx, -dz_dy)  # direction of downslope, radians from N
    hi = xr.Dataset(
        {
            "elevation": dem,
            "slope": (dem.dims, slope),
            "sin_aspect": (dem.dims, np.sin(aspect)),
            "cos_aspect": (dem.dims, np.cos(aspect)),
        },
        coords=dem.coords,
    )

    # 3) block-average onto the target grid (cell-centred bins)
    lat_edges = np.append(lat - r / 2, lat[-1] + r / 2)
    lon_edges = np.append(lon - r / 2, lon[-1] + r / 2)
    out = (
        hi.groupby_bins("lat", lat_edges, labels=lat).mean()
        .groupby_bins("lon", lon_edges, labels=lon).mean()
        .rename({"lat_bins": "lat", "lon_bins": "lon"})
    )
    out = out.assign_coords(lat=lat, lon=lon).transpose("lat", "lon")
    return out.fillna(0.0)


def orographic_uplift(u: np.ndarray, v: np.ndarray, elev: np.ndarray,
                      lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """w = u dh/dx + v dh/dy  (m/s), on the fine grid; u, v: (T, H, W)."""
    dy = (lat[1] - lat[0]) * EARTH_M_PER_DEG
    dx = (lon[1] - lon[0]) * EARTH_M_PER_DEG * np.cos(np.deg2rad(lat))[:, None]
    dh_dy, dh_dx = np.gradient(elev, axis=(0, 1))
    return u * (dh_dx / dx)[None] + v * (dh_dy / dy)[None]


# ---------------------------------------------------------------------------
# Main assembly
# ---------------------------------------------------------------------------
@dataclass
class DownscalingArrays:
    coarse: np.ndarray        # (T, C, Hc, Wc) raw coarse predictors
    terrain: np.ndarray       # (4, H, W) static terrain
    uplift: np.ndarray        # (T, H, W) dynamic orographic uplift
    target: np.ndarray        # (T, H, W) observed rain, mm/day (NaN outside obs mask)
    coarse_precip: np.ndarray  # (T, Hc, Wc) mm/day, for mass conservation
    budget: np.ndarray        # (T, Hc, Wc) moisture-budget precip bound, mm/day
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    predictor_vars: list


def _paths(cfg: dict) -> dict:
    d = cfg["data"]
    if d.get("synthetic"):
        root = Path(d["synthetic_dir"])
        return {"target": str(root / "target.nc"), "pred": str(root / "predictors.nc"),
                "dem": str(root / "dem.nc"), "dem_var": "elevation"}
    return {"target": d["target_path"], "pred": d["predictor_path"],
            "dem": d["dem_path"], "dem_var": d.get("dem_var")}


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    """NaN-aware f x f block mean over the last two axes."""
    *lead, h, w = a.shape
    b = a.reshape(*lead, h // f, f, w // f, f)
    with np.errstate(invalid="ignore"):
        return np.nanmean(b, axis=(-3, -1))


def build_arrays(cfg: dict) -> DownscalingArrays:
    p = _paths(cfg)
    dcfg, dom = cfg["data"], cfg["domain"]
    lat, lon = fine_grid(cfg)
    f = dom["upscale_factor"]

    tgt = _select_season(_open(p["target"]), dom["months"])
    prd = _select_season(_open(p["pred"]), dom["months"])
    times = np.intersect1d(tgt.time.values, prd.time.values)
    if len(times) == 0:
        raise ValueError("Target and predictor files share no dates.")
    tgt, prd = tgt.sel(time=times), prd.sel(time=times)

    # target on the exact fine grid (IMD is already 0.25°; nearest avoids smoothing)
    y = tgt[dcfg["target_var"]].sel(lat=lat, lon=lon, method="nearest").values.astype("float32")
    y[y < 0] = np.nan  # IMD uses -999 fill

    # predictors -> fine grid (bilinear) -> block-mean to coarse grid
    fine = prd.interp(lat=lat, lon=lon, kwargs={"fill_value": "extrapolate"})
    pv = list(dcfg["predictor_vars"])
    coarse = np.stack([block_mean(fine[v].values.astype("float32"), f) for v in pv], axis=1)

    # terrain
    dem = load_dem(p["dem"], p["dem_var"])
    terr = terrain_features(dem, lat, lon)
    terrain = np.stack([terr[v].values for v in STATIC_TERRAIN]).astype("float32")
    uplift = orographic_uplift(fine["u850"].values, fine["v850"].values,
                               terr["elevation"].values, lat, lon).astype("float32")

    # mass-conservation reference
    if dcfg.get("coarse_precip_source", "obs") == "obs":
        coarse_precip = block_mean(y, f)
    else:
        coarse_precip = coarse[:, pv.index("tp")]

    # moisture budget: P <= -div(IVT) + E - dW/dt   (all mm/day, coarse grid)
    fv = dcfg["flux_vars"]
    mfc = -block_mean(fine[fv["vimd"]].values, f)
    evap = block_mean(fine[fv["evap"]].values, f) if fv.get("evap") else 0.0
    w = block_mean(fine[fv["tcwv"]].values, f)
    dw_dt = np.gradient(w, axis=0)  # mm/day, centred difference in time
    budget = np.maximum(mfc + evap - dw_dt, 0.0).astype("float32")

    return DownscalingArrays(coarse, terrain, uplift, y, coarse_precip.astype("float32"),
                             budget, times, lat, lon, pv)


# ---------------------------------------------------------------------------
# Normalisation & torch Dataset
# ---------------------------------------------------------------------------
def year_index(times: np.ndarray, years: list[int]) -> np.ndarray:
    yrs = times.astype("datetime64[Y]").astype(int) + 1970
    return np.where((yrs >= years[0]) & (yrs <= years[1]))[0]


def compute_stats(arr: DownscalingArrays, train_idx: np.ndarray) -> dict:
    c = arr.coarse[train_idx].copy()
    if "tp" in arr.predictor_vars:
        i = arr.predictor_vars.index("tp")
        c[:, i] = np.log1p(np.clip(c[:, i], 0, None))
    up = arr.uplift[train_idx]
    return {
        "coarse_mean": np.nanmean(c, axis=(0, 2, 3)).tolist(),
        "coarse_std": (np.nanstd(c, axis=(0, 2, 3)) + 1e-6).tolist(),
        "terrain_mean": arr.terrain.mean(axis=(1, 2)).tolist(),
        "terrain_std": (arr.terrain.std(axis=(1, 2)) + 1e-6).tolist(),
        "uplift_std": float(np.nanstd(up) + 1e-6),
    }


class MonsoonDownscalingDataset(Dataset):
    """Daily samples. Rain targets are returned in log1p(mm/day) and mm/day."""

    def __init__(self, arr: DownscalingArrays, idx: np.ndarray, stats: dict):
        self.a, self.idx, self.s = arr, idx, stats
        self.tp_i = arr.predictor_vars.index("tp") if "tp" in arr.predictor_vars else None
        tm, ts = np.array(stats["terrain_mean"]), np.array(stats["terrain_std"])
        self.terrain = ((arr.terrain - tm[:, None, None]) / ts[:, None, None]).astype("float32")
        self.cm = np.array(stats["coarse_mean"], dtype="float32")[:, None, None]
        self.cs = np.array(stats["coarse_std"], dtype="float32")[:, None, None]

    @property
    def n_coarse(self) -> int:
        return self.a.coarse.shape[1]

    @property
    def n_terrain(self) -> int:
        return self.terrain.shape[0] + 1  # + uplift

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> dict:
        t = self.idx[k]
        c = self.a.coarse[t].copy()
        if self.tp_i is not None:
            c[self.tp_i] = np.log1p(np.clip(c[self.tp_i], 0, None))
        c = np.nan_to_num((c - self.cm) / self.cs)
        up = np.nan_to_num(self.a.uplift[t] / self.s["uplift_std"])[None]
        y = self.a.target[t]
        mask = np.isfinite(y)
        y0 = np.where(mask, y, 0.0).astype("float32")
        return {
            "coarse": torch.from_numpy(c.astype("float32")),
            "terrain": torch.from_numpy(np.concatenate([self.terrain, up.astype("float32")])),
            "y_log": torch.from_numpy(np.log1p(y0))[None],
            "y_mm": torch.from_numpy(y0)[None],
            "mask": torch.from_numpy(mask)[None],
            "coarse_precip": torch.from_numpy(np.nan_to_num(self.a.coarse_precip[t]))[None],
            "budget": torch.from_numpy(np.nan_to_num(self.a.budget[t]))[None],
            "t": int(t),
        }


def make_splits(cfg: dict):
    arr = build_arrays(cfg)
    d = cfg["data"]
    tr, va, te = (year_index(arr.time, d[k]) for k in ("train_years", "val_years", "test_years"))
    if len(tr) == 0:
        raise ValueError("No training days — check train_years against your data.")
    stats = compute_stats(arr, tr)
    return arr, stats, {k: MonsoonDownscalingDataset(arr, i, stats)
                        for k, i in (("train", tr), ("val", va), ("test", te))}


# ---------------------------------------------------------------------------
# Synthetic data (same file layout as real data)
# ---------------------------------------------------------------------------
def _smooth_noise(rng, shape, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(rng.standard_normal(shape), sigma=sigma)


def make_synthetic(cfg: dict, out_dir: str | Path) -> None:
    """Aravalli-like ridge + SW monsoon flow; rain enhanced by uplift, east-wet/west-arid."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(cfg["experiment"]["seed"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dom, d = cfg["domain"], cfg["data"]
    r = dom["fine_res"]

    # --- DEM at 0.02°, with margin -----------------------------------------
    dlat = np.arange(dom["lat_min"] - 1, dom["lat_max"] + 1, 0.02)
    dlon = np.arange(dom["lon_min"] - 1, dom["lon_max"] + 1, 0.02)
    LA, LO = np.meshgrid(dlat, dlon, indexing="ij")
    # ridge axis from (24.3, 72.6) to (28.5, 76.8)
    p0, p1 = np.array([24.3, 72.6]), np.array([28.5, 76.8])
    ax = (p1 - p0) / np.linalg.norm(p1 - p0)
    rel = np.stack([LA - p0[0], LO - p0[1]], -1)
    along = rel @ ax
    across = rel @ np.array([-ax[1], ax[0]])
    on = (along > 0) & (along < np.linalg.norm(p1 - p0))
    ridge = 650 * np.exp(-(across / 0.35) ** 2) * np.where(on, 1, np.exp(-np.minimum(along, along - 6) ** 2))
    peak = 1100 * np.exp(-(((LA - 24.6) / 0.15) ** 2 + ((LO - 72.7) / 0.15) ** 2))  # Mt Abu-like
    base = 150 + 120 * (LO - LO.min()) / np.ptp(LO)
    rough = 60 * gaussian_filter(rng.standard_normal(LA.shape), 3)
    dem = np.clip(base + ridge + peak + rough, 0, None).astype("float32")
    xr.Dataset({"elevation": (("lat", "lon"), dem)}, coords={"lat": dlat, "lon": dlon}) \
        .to_netcdf(out / "dem.nc")

    # --- daily fields on 0.25° ----------------------------------------------
    lat, lon = fine_grid(cfg)
    y0, y1 = d["train_years"][0], d["test_years"][1]
    times = np.concatenate([
        np.arange(np.datetime64(f"{y}-06-01"), np.datetime64(f"{y}-10-01"), np.timedelta64(1, "D"))
        for y in range(y0, y1 + 1)
    ])
    T, H, W = len(times), len(lat), len(lon)

    elev = terrain_features(xr.DataArray(dem, coords={"lat": dlat, "lon": dlon}, dims=("lat", "lon")),
                            lat, lon)["elevation"].values
    doy = (times - times.astype("datetime64[Y]")).astype(int)
    season = np.sin(np.pi * (doy - 151) / 122).clip(0.15, None)  # peaks Jul–Aug

    u = 6 + 3 * rng.standard_normal(T)[:, None, None] + 2 * _smooth_noise(rng, (T, H, W), (2, 6, 6)) * 4
    v = 4 + 2 * rng.standard_normal(T)[:, None, None] + 2 * _smooth_noise(rng, (T, H, W), (2, 6, 6)) * 4
    east = ((lon - lon.min()) / np.ptp(lon))[None, None, :]
    q = (9 + 6 * east + 2 * season[:, None, None] + _smooth_noise(rng, (T, H, W), (1, 4, 4)) * 8)
    tcwv = 25 + 2.2 * q + rng.normal(0, 1.5, (T, H, W))

    # large-scale rain-producing systems (monsoon lows), heavy-tailed
    systems = np.exp(1.6 * _smooth_noise(rng, (T, H, W), (0.8, 5, 5)) * 6)
    active = (rng.random(T) < 0.55)[:, None, None]
    w = orographic_uplift(u, v, elev, lat, lon)
    oro = np.exp(np.clip(w, -0.02, 0.06) * 25)
    scale = 1.2 * season[:, None, None] * (0.35 + 1.3 * east) * (q / 12) * systems * oro
    rain = np.where(active, rng.gamma(0.7, 1.0, (T, H, W)) * scale * 10, 0.0)
    rain[rng.random((T, H, W)) < 0.15] = 0.0
    rain = rain.astype("float32")

    evap = (1.5 + 1.5 * season[:, None, None] * np.ones((T, H, W))).astype("float32")
    dw_dt = np.gradient(tcwv, axis=0)
    vimd = (-(rain - evap + dw_dt) + rng.normal(0, 3, (T, H, W))).astype("float32")
    tp = np.clip(rain * rng.lognormal(-0.15, 0.35, (T, H, W)) + rng.gamma(0.4, 1.0, (T, H, W)), 0, None)

    obs = rain.copy()
    obs[:, :, lon < 70.25] = np.nan  # outside IMD land coverage (west border)
    # coarse-scale ERA5 rain is smooth
    tp = np.stack([gaussian_filter(t, 1.5) for t in tp]).astype("float32")

    c = {"time": times, "lat": lat, "lon": lon}
    dims = ("time", "lat", "lon")
    xr.Dataset({d["target_var"]: (dims, obs)}, coords=c).to_netcdf(out / "target.nc")
    xr.Dataset({
        "tp": (dims, tp), "u850": (dims, u.astype("float32")), "v850": (dims, v.astype("float32")),
        "q850": (dims, q.astype("float32")), "tcwv": (dims, tcwv.astype("float32")),
        "vimd": (dims, vimd), "e": (dims, evap),
    }, coords=c).to_netcdf(out / "predictors.nc")
    print(f"Synthetic data written to {out}/ — {T} days, {H}x{W} fine grid")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--make-synthetic", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.make_synthetic:
        make_synthetic(cfg, cfg["data"]["synthetic_dir"])
    arr, stats, ds = make_splits(cfg)
    print({k: len(v) for k, v in ds.items()}, "| coarse", arr.coarse.shape[1:], "| fine", arr.target.shape[1:])
