# AQUIS

## 1. What AQUIS is

AQUIS is an Uttar Pradesh groundwater telemetry forecasting project built on 6-hourly water-level and hydrometeorological feeds. The raw archive contains 1,353 stations, narrowed to 600 modelled stations across 29 districts after applying the full-2026 data-quality rule.

## 2. The ML contribution

- **Leakage-safe validation:** target-time purge across split boundaries, non-overlap 30-day stride evaluation, and effective sample size (`eff-N`) adjusted for autocorrelation (ACF).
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
├── backend/  # Flask API, serving engines, Streamlit dashboard, and Ollama assistant
├── mobile/   # Expo React Native mobile client
├── design/   # Figma UI mockup frames and technical documentation PDF
└── docs/     # System specification, API contracts, and archived analysis reports
```

## 6. How to run

From the repository root (with dependencies installed from `requirements.txt`):

```bash
# Flask API (http://localhost:5000)
python -m backend.api

# Streamlit dashboard (http://localhost:8501)
streamlit run backend/streamlit_app.py

# Verification checks
python -m unittest discover -s ml/tests -t .
python -m ml.checks.gate_check
```

> **Assistant note:** `/assistant/chat` uses a local Ollama instance (default `qwen2.5:3b`; override with `AQUIS_OLLAMA_MODEL`).

## 7. UI Design

Design frames from Figma *(not live app captures — click any frame to expand)*:

<table style="vertical-align: top;">
  <tr style="vertical-align: top;">
    <td align="center" valign="top" width="25%"><a href="design/frames1.png"><img src="design/frames1.png" alt="Station Forecast & KPIs" width="220"/></a></td>
    <td align="center" valign="top" width="25%"><a href="design/frames2.png"><img src="design/frames2.png" alt="Forecast Trends & District Ranking" width="220"/></a></td>
    <td align="center" valign="top" width="25%"><a href="design/frames3.png"><img src="design/frames3.png" alt="Water Level Status" width="220"/></a></td>
    <td align="center" valign="top" width="25%"><a href="design/frames4.png"><img src="design/frames4.png" alt="Uttar Pradesh Map View" width="220"/></a></td>
  </tr>
  <tr style="vertical-align: top;">
    <td align="center" valign="top" width="25%"><a href="design/frames5.png"><img src="design/frames5.png" alt="Hydrology & Driver Trends" width="220"/></a></td>
    <td align="center" valign="top" width="25%"><a href="design/frames6.png"><img src="design/frames6.png" alt="Fact-Grounded Assistant Chat" width="220"/></a></td>
    <td align="center" valign="top" width="25%"><a href="design/frames7.png"><img src="design/frames7.png" alt="Station Detail View" width="220"/></a></td>
  </tr>
</table>

## 8. Note on scope

This is a minor-project reference implementation, not a deployed service. See [docs/ml.md](docs/ml.md) for the full specification.