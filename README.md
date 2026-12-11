# Terrain-Physics Monsoon Downscaling

**A terrain-aware, physics-constrained U-Net for downscaling Indian summer monsoon rainfall extremes over data-sparse semi-arid regions.**

Coarse (1°) reanalysis or climate-model output cannot resolve where monsoon rain actually falls in a place like Rajasthan, where sparse rain gauges, a sharp east–west aridity gradient and the Aravalli range all shape the local signal. This project learns the mapping from 1° atmospheric predictors to 0.25° daily rainfall. It is built to get the **extremes** right, not just the mean:

- **Terrain awareness**: SRTM elevation, slope, aspect and a dynamic orographic-uplift channel (`V850 · ∇h`) are fed through their own encoder and fused into every U-Net skip connection.
- **Physics constraints**: the loss enforces water-mass conservation across scales and a column moisture-budget bound, so the network cannot "invent" rain that the atmosphere could not supply.
- **Extreme-focused training**: a tail-weighted data loss plus a 99th-percentile matching term counter the drizzle bias of ordinary MSE downscaling.

---

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        A["ERA5 predictors · 1°<br/>tp, u850, v850, q850, tcwv"]
        B["SRTM DEM · 90 m<br/>→ elevation, slope, aspect @ 0.25°"]
        C["Orographic uplift<br/>w = V850 · ∇h"]
    end
    A -->|bilinear ↑ to 0.25°| M[Meteorological encoder]
    B --> T[Terrain encoder]
    C --> T
    M --> F{{"Gated fusion per level<br/>skip = met + σ(G[met, ter]) ⊙ P(ter)"}}
    T --> F
    F --> D[U-Net decoder]
    D --> O["softplus → log1p rain<br/>0.25° daily mm/day"]
    O --> L["Physics-informed loss"]
```

**Loss**

$$\mathcal{L} = \underbrace{\mathcal{L}_{\text{data}}}_{\text{tail-weighted MSE}} + \lambda_q \underbrace{\mathcal{L}_{q99}}_{\text{extreme quantile}} + \lambda_{\text{phys}}\Big(\lambda_m \underbrace{\mathcal{L}_{\text{mass}}}_{\overline{P}_{\text{fine}}^{\,\text{block}} = P_{\text{coarse}}} + \lambda_f \underbrace{\mathcal{L}_{\text{flux}}}_{P \le -\nabla\cdot \mathbf{IVT} + E - \partial_t W}\Big)$$

| Term | What it does |
|---|---|
| `L_data` | MSE in `log1p` space with weights `1 + α·y_obs`, so heavy-rain pixels count more |
| `L_q99` | Relative gap between predicted and observed batch 99th percentiles |
| `L_mass` | Block-mean of the 0.25° prediction over each 1° cell must equal the coarse rainfall (mask-aware) |
| `L_flux` | Hinge penalty on coarse-cell rain that exceeds the moisture-flux convergence + evaporation − storage change budget (with tolerance, since reanalysis budgets don't close exactly) |

---

## Metrics

Evaluated on held-out test years against a bilinear-interpolation baseline:

| Metric | Why |
|---|---|
| **RMSE** (mm/day) | Overall accuracy |
| **99th-percentile bias** (%) | Does the model reproduce extreme intensities? |
| **CSI > 64.5 mm/day** | Skill at IMD's *heavy rainfall* threshold (also reports POD and FAR) |

| Model (test 2019–2023, JJAS) | RMSE | P99 bias | CSI > 64.5 |
|---|---|---|---|
| Bilinear baseline | — | — | — |
| Terrain-Aware U-Net, λ_phys = 0 | — | — | — |
| Terrain-Aware U-Net, physics loss | — | — | — |

*To be filled in once the model is trained on real IMD and ERA5 data. `src/evaluate.py` writes these numbers to `outputs/<run>/metrics_test.json`.*

---

## Repository layout

```
terrain-physics-monsoon-downscaling/
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml            # hyperparameters, domain bounds, physics lambda
├── src/
│   ├── dataset.py             # xarray NetCDF loader + SRTM terrain alignment (+ synthetic data)
│   ├── model.py               # Terrain-Aware U-Net with DEM skip-connection fusion
│   ├── physics_loss.py        # extreme-quantile + moisture-flux mass-conservation loss
│   ├── train.py               # training loop with early stopping
│   └── evaluate.py            # RMSE, 99th-percentile bias, CSI (>64.5 mm/day)
└── notebooks/
    └── 01_eda_and_visuals.ipynb  # spatial bias maps & quantile comparison plots
```

---

## Setup

```bash
git clone https://github.com/rishiecogrowthinnovators/terrain-physics-monsoon-downscalin.git
cd terrain-physics-monsoon-downscalin
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Quick start on synthetic data (no downloads)

`config.yaml` ships with `data.synthetic: true`. This mode generates an Aravalli-like ridge, south-westerly monsoon flow and orographically enhanced, heavy-tailed rainfall in the same NetCDF layout as the real data, so the whole pipeline can be tested in a few minutes on a CPU.

```bash
python -m src.dataset --make-synthetic        # writes data/synthetic/*.nc
python -m src.train --epochs 20 --run-name synth_physics
python -m src.evaluate --checkpoint outputs/synth_physics/best.pt
jupyter lab notebooks/01_eda_and_visuals.ipynb
```

Synthetic results only show that the code runs. They are not scientific results.

### Real data

| Data | Source | Notes |
|---|---|---|
| Daily gridded rainfall, 0.25° | IMD Pune (Pai et al., 2014), e.g. via the `imdlib` package | Variable `RAINFALL`, mm/day |
| ERA5 single & pressure levels | Copernicus Climate Data Store | Daily means of `tp, u850, v850, q850, tcwv, vimd, e` |
| SRTM DEM, 90 m | NASA / CGIAR-CSI or OpenTopography | GeoTIFF clipped to the domain |

1. Put the files in `data/raw/` (paths and variable names are set in `config.yaml`).
2. **Convert ERA5 water-budget fields to mm/day first.** For example, `tp` in m/day → ×1000; make `vimd` and `e` mm/day, with `e` positive upward.
3. Set `data.synthetic: false`, then run `train` and `evaluate` as above.

Ablation: `python -m src.train --lambda-phys 0 --run-name no_physics`.

---

## Default domain

Rajasthan and the Aravalli range: 22.75–30.5° N, 69.75–78.5° E. That is 32 × 36 fine cells (0.25°) and 8 × 9 coarse cells (1°) for the JJAS season. Change `domain` in the config to move the domain. Bounds must give a fine grid divisible by `upscale_factor`. Grid points outside IMD land coverage are masked out of every loss and metric.

## License

See [LICENSE](LICENSE).
