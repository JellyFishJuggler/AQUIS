# AQUIS

## 1. What AQUIS is

AQUIS is an Uttar Pradesh groundwater telemetry forecasting project built on 6-hourly water-level and hydrometeorological feeds. The raw archive contains 1,353 stations, narrowed to 600 modelled stations across 29 districts after applying the full-2026 data-quality rule.

## 2. The ML contribution

- **Leakage-safe validation:** target-time purge across split boundaries, non-overlap 30-day stride evaluation, and effective sample size ($N_{\text{eff}}$) adjusted for autocorrelation (ACF).
- **Pooled multi-horizon forecasting:** 30-day change prediction (`anchor + delta`) with calibrated quantile intervals (`q05`/`q50`/`q95`).
- **Automated quality & regression gating:** spike/regime-shift filtering paired with a 13-check gate (`python -m ml.checks.gate_check`).

## 3. Honest metrics

| Model | Stride RMSE | Notes |
|---|---|---|
| XGBoost | 2.339 m | vs persistence 2.382 m (+1.8%) |
| Persistence | 2.382 m | hard baseline (lag-1 ACF 0.858) |

Quantile coverage on stride: 0.908 (median half-width 1.025 m).

## 4. Tried and rejected

- SARIMA: under-covers PICP90; blending provided no gain.
- GPR: extrapolates catastrophically; R² −401 on 2026.

## 5. Repository layout

```text
AQUIS/
├── ml/       # ML training pipeline, feature engineering, models, checks, data, and outputs
├── backend/  # Flask API, serving engines, Streamlit dashboard, and Ollama assistant (refresh daemon removed in tone-down)
├── mobile/   # Mobile application client
└── docs/     # System specification, API contracts, and archived analysis reports
```

## 6. How to run

From the repository root:

```bash
# Flask API (http://localhost:5000)
python -m backend.api

# Streamlit dashboard (http://localhost:8501)
streamlit run backend/streamlit_app.py

# Verification checks
python -m unittest discover ml/tests
python -m ml.checks.gate_check
```

> Screenshot: see docs/screenshots/ (TODO: capture after running)

## 7. UI Design

Design frames from Figma (not live app captures):

![Design frame 1](design/frames1.png)
![Design frame 2](design/frames2.png)
![Design frame 3](design/frames3.png)
![Design frame 4](design/frames4.png)
![Design frame 5](design/frames5.png)
![Design frame 6](design/frames6.png)
![Design frame 7](design/frames7.png)

Full mockup documentation: [AQUIS_Technical_Documentation.pdf](design/AQUIS_Technical_Documentation.pdf)

## 8. Note on scope

This is a minor-project reference implementation, not a deployed service. See [docs/ml.md](docs/ml.md) for the full specification.
