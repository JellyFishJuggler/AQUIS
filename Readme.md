# AQUIS — Aquifer Query and User Information System

A role-based groundwater monitoring platform built on NWDP telemetry and CGWB assessment data, with pooled XGBoost **and quantile-GRU (deep-learning)** forecasting engines replacing each other in production, quantile uncertainty calibration, a station-locked AI assistant, and interactive dashboards.

**Authors:** Dr. Himani, Srijan Anand Gupta, Utkarsh Srivastava, Ritik Dhingra — BPIT, Rohini, New Delhi

---

## What We Built

AQUIS is a full-stack groundwater monitoring system that turns raw telemetry into actionable forecasts. The platform ingests 6-hourly water-level readings from 1,353 stations across 34 districts in Uttar Pradesh, trains pooled forecasting models on the 600 best-covered stations, and serves 30-day forecasts with calibrated uncertainty bands through a React Native mobile app and Streamlit showcase.

### Key Capabilities

- **Pooled ML Forecasting** — A single XGBoost regressor trained across 600 stations predicts 30-day groundwater level changes as a delta from the current reading, beating a persistence baseline by 1.8% on honest, non-overlapping evaluation windows.
- **Trajectory v2 Engine** — A direct multi-horizon model producing 120 genuine 6-hourly steps (not interpolated) with per-horizon q05/q50/q95 quantile bands calibrated to 90% coverage at every horizon.
- **Evidence-Based Confidence** — Each trajectory point carries a HIGH / DIRECTIONAL / LOW label computed from interval quality, performance against persistence, directional agreement, data freshness, and driver availability.
- **Fleet-Wide Monitoring** — Automated scans across 502+ active stations surface decline/recovery trends, zone classifications (safe / caution / critical), and district-level summaries.
- **Station-Locked AI Assistant** — A local LLM (Ollama, llama3.2:3b) answers questions grounded in pre-computed station facts and forecast data — no hallucinated numbers.
- **Real-Time Refresh Daemon** — A 6-hourly cycle (01/07/13/19 IST) fetches fresh NWIC telemetry, recomputes features, runs inference, and publishes forecast files.
- **Mobile App** — A React Native (Expo) app with map view, station search/browse, forecast visualization, live telemetry analysis, driver analysis, and the AI assistant — consuming the ML Flask API (`ml/api.py`).

---

## Architecture

```
mobile/            React Native (Expo Router) mobile app (src/ feature layout)
ml/                Python ML module: Flask API, forecasting pipelines & Streamlit showcase
back-end/          Node.js + Express API server & PostgreSQL ingestion
docs/              Reference papers & ML notes
paper/             LaTeX/PDF research paper & report
design/            UI design frames & technical documentation PDF
```

**Data flow:**
NWDP Telemetry API + Assessment Excel files → `ml/` pipelines & models → Flask API (`ml/api.py`) → Mobile App (`mobile/`)

The **ML module (`ml/`)** is the forecasting/analytics engine. It consumes a cleaned 6-hourly telemetry archive, trains pooled models over 600 Uttar Pradesh groundwater stations, calibrates q05/q50/q95 quantile forecasts into 90% prediction intervals, scans the whole fleet for 30-day moves, and exposes a **Streamlit showcase** (`ml/streamlit_app.py`, port 8501).

The forecast surface is served by the **trajectory v2** engine (`ml/serving/engines.py`, dispatched by `ml/serving/core.py`): a genuine **120-step, 6-hourly, 30-day** forecast per station (no interpolation — one real model output per 6 h step), with per-horizon q05/q95 and an **evidence-based confidence label** (HIGH / DIRECTIONAL / LOW). Drivers ahead of the anchor are legitimate forecasts — **Open-Meteo** weather (days 1–16) with climatology beyond, and **CWC 3-day river forecasts** where the district is covered.

A **near-real-time refresh pipeline** (`ml/refresh/`) keeps forecast surfaces current: it runs fetch → align → inference → publish via `ml/refresh/cli.py`, writes per-station forecasts + metadata, and scores realised readings.

> A headless **Flask HTTP API** (`ml/api.py`) runs alongside the Streamlit dashboard —
> root `/` lists endpoints, `/health`, `/stations`, `/forecast/<slug>`, `/assistant/chat`.
> The Node gateway (`back-end/services/mlGateway.js`) can also proxy it via `ML_SERVICE_URL` (`http://localhost:5000`).

---

## Scope & Data Coverage

**Uttar Pradesh groundwater monitoring is mostly *manual*, not real-time.** This is the single most important constraint on what AQUIS can forecast.

- UP has ~**75 districts**, and groundwater there is monitored through two separate networks on the National Water Data Portal (NWDP/NWIC):
  - **Manual** — measured a few times a year by field staff (CGWB ~1,000 UP wells, 4×/yr; UPGW publishes its own *"Ground Water Level (Manual - Quarterly)"* dataset, 1991–2020).
  - **Telemetry** — automated 6-hourly Digital Water Level Recorders, a *narrow, recently-deployed slice* of the network.
- **AQUIS only ingests the telemetry feed** (`GWL Telemetry 6-Hourly, UPGW`). That feed wires just **1,353 stations across 34 of UP's ~75 districts**. Districts without telemetry gauges never appear in the archive.
- Therefore, in this repo: **1,353 stations / 34 districts = "everything the telemetry archive has"**, and **600 stations / 29 districts = "the ones still alive in 2026"** (selected by `ml/pipelines/data.py`, ≥8 of 9 Jan–Sep 2026 months with a reading). Neither number is a scope preference — the data decides.
- **Project vs ML scope:** the backend ingests NWDP telemetry countrywide (~7.4M records) + CGWB assessment Excels; the **forecasting** scope is **UP-GWL telemetry only**. A station without a live 2026 telemetry stream is simply not forecast-able by this pipeline.
- More detail lives in **`ml/README.md`** and **`ml/docs/ML_MODULE_GUIDE.md`**.

---

## Setup

### Prerequisites

- Node.js 18+
- PostgreSQL 14+ (optional, for `back-end/`)
- Python 3.11+
- Expo CLI (`npx expo`) for the mobile app
- Ollama (for AI assistant)

### 1. Backend (optional)

```bash
cd back-end
cp .env.example .env        # Edit with your database credentials
npm install
npm run migrate             # Apply schema
npm run import-assessments  # Import assessment Excel files
npm run import-telemetry    # Import NWDP telemetry data
npm start                   # Start API at http://localhost:3000
```

### 2. ML Service

```bash
cd ml
pip install -r ../requirements.txt   # Or use the venv
python api.py                        # Flask API at http://localhost:5000
```

See `ml/README.md` and `ml/docs/ML_MODULE_GUIDE.md` for the full pipeline reference.

### 3. Streamlit Showcase (optional)

```bash
cd ml
python -m streamlit run streamlit_app.py   # http://localhost:8501
```

> The optional **AI assistant** needs **Ollama**: install `ollama`, then `ollama pull llama3.2:3b` and ensure `ollama serve` is running. The instant-facts panel works even when Ollama is down.

### 4. Mobile App

```bash
cd mobile
npm install
npx expo start -c           # Set EXPO_PUBLIC_API_URL in mobile/.env to point at ml/api.py
```

---

## ML module (`ml/`) in detail

### Layout

```
ml/
├─ streamlit_app.py              # Streamlit showcase (routed: Map + Sources & limits)
├─ app_pages/                    # Page modules (map_view, data_quality, plus unrouted views)
├─ config.py                     # Sources, resource IDs, radii, coverage rules, paths
├─ pipelines/                    # Batch pipelines: data, model, traj, traj_dl, openmeteo_weather
├─ checks/                       # Regression gate (gate_check.py)
├─ core/                         # Shared libs: assistant, hydrology, static_loaders, thresholds
├─ serving/                      # Serving core, engines, influence
├─ refresh/                      # Refresh pipeline: cli, refresh_core, refresh_data, refresh_engines, refresh_service
├─ experiments/                  # Rolling benchmark (benchmark_2026.py), validation, baselines
├─ research/                     # Research modules (gnn)
├─ api.py                        # Flask HTTP API (JSON; /health, /stations, /forecast/<slug>, /assistant/chat)
├─ data/
│  ├─ processed/common.parquet   # Cleaned 6-hourly GWL archive 2021→2026 (source of truth)
│  ├─ aligned/                   # table.parquet (daily) + table_6h.parquet (6h grid)
│  ├─ cfs/                       # openmeteo_weather_daily.parquet + river_forecast_cwc.parquet
│  ├─ meta/                      # Associations, manifest, probe, station flags, climatology
│  ├─ features_6h/               # Causal 6h feature frames
│  └─ soil/                      # ISRIC SoilGrids + ISRO LULC
├─ models/                       # joblib (pooled) + traj_*.json (trajectory v2) + *.pt (DL)
├─ outputs/                      # Correlation, benchmark, metrics, fleet, diagnostics
├─ tests/                        # stdlib unittest suite
└─ docs/ML_MODULE_GUIDE.md       # End-to-end ML module guide
```

> Root compatibility shims (`pipeline_data.py`, `pipeline_model.py`, `pipeline_traj.py`, `pipeline_traj_dl.py`, `gate_check.py`, `benchmark_2026.py`, `openmeteo_weather.py`) forward to their respective `pipelines/`, `checks/`, and `experiments/` modules.

### Pipeline entry points (run from `ml/`)
```bash
python -m pipelines.data --list               # List data stages (probe, select, fetch, align, refresh...)
python -m pipelines.model --help              # Pooled model training & evaluation stages
python -m pipelines.traj --help               # Trajectory v2 dataset, training & backtest stages
python -m pipelines.traj_dl --help            # Quantile-GRU trajectory pipeline
python -m pipelines.openmeteo_weather         # Open-Meteo daily weather fetch
python -m experiments.benchmark_2026          # Rolling 2026 benchmark
python -m checks.gate_check                   # Regression gate
```

### Data & Models
- **Archive:** `data/processed/common.parquet` — cleaned 6-hourly telemetry source of truth: **~5.3M records / 1,353 UP stations, 2021-01-01 → 2026-09-05**.
- **Cleaning:** telemetry sentinels and `|GWL|>100 m` spikes dropped; per-station 0.5–99.5% quantile trim; stations with a >15 m annual-median regime shift excluded; features are causal (lags only).
- **Pooled Model (`pipelines/model.py`):** 6-hourly track, 30-day delta target (`GWL(t+120) − GWL(t)`), native `reg:quantileerror` q05/q50/q95 empirically calibrated on non-overlapping windows.
- **Trajectory v2 (`pipelines/traj.py` & `serving/engines.py`):** direct multi-horizon shared model on the 6 h grid (`h ∈ 1..120`), with Open-Meteo (days 1–16) and CWC 3-day river forecasts.
- **Honest 2026 backtest (full fleet, 73,881 non-overlap windows):** 30-day RMSE **trajectory 2.106 m < production direct-30d 2.132 m < persistence 2.151 m**.

### Head-to-head (30-day, 2026 held-out, 6h grid)
| Model | Level RMSE (m) | Notes |
|---|---|---|
| **XGBoost (pooled)** | **2.242** | beats persistence +2.1% raw |
| persistence | 2.290 | |
| Ridge | 2.456 | |
| climatology | 3.572 | |

### Testing

```bash
cd ml
venv/bin/python -m unittest discover -s tests    # stdlib unittest suite
venv/bin/python -m checks.gate_check             # baseline & trajectory regression gate
```

### Dashboard (`streamlit_app.py`, Streamlit)
Routed pages in `ml/streamlit_app.py`: **Map** (`app_pages/map_view.py`) and **Sources & limits** (`app_pages/data_quality.py`). Additional analysis pages remain on disk in `ml/app_pages/`.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| DATABASE_URL | — | PostgreSQL connection string (`back-end/`) |
| PORT | 3000 | Backend port (`back-end/`) |
| NODE_ENV | development | Environment |
| ML_SERVICE_URL | http://localhost:5000 | Python ML service URL (Flask `api.py`) |
| ML_TIMEOUT_MS | 60000 | ML request timeout |
| EXPO_PUBLIC_API_URL | — | ML Flask API URL consumed by `mobile/` |
| EXPO_PUBLIC_USE_MOCKS | — | Set `"true"` in `mobile/` to enable mock responses |
| AQUIS_OLLAMA_MODEL | llama3.2:3b | Assistant model override |
| LULC_STATISTICS_API_KEY | — | ISRO Bhuvan LULC API key |

---

## API Reference (ML Flask `:5000` — `ml/api.py`)

Root `/` lists all available endpoints. Endpoints actively consumed by `mobile/`:
- `GET /stations` — station list with district, `last_ts`, `slug`, `latitude`, `longitude`
- `GET /stations/<slug>` — per-station facts, recent changes, drivers, district context
- `GET /stations/<slug>/series` — 6-hourly GWL + driver time series
- `GET /fleet/alerts` — fleet-wide zone alerts
- `GET /forecast/<slug>` — trajectory v2 30-day forecast
- `POST /assistant/chat` — Ollama-backed station-locked assistant

Additional routes on `ml/api.py`: `/health`, `/stations/<slug>/alerts`, `/districts`, `/districts/<name>`, `/fleet/recovery`, `/fleet/forecasts`, `/fleet/scan`, `/models`, `/influence/*` (and `/api/influence/*`).

---

## Testing

```bash
cd back-end
npm test
```

```bash
cd mobile
npx tsc --noEmit
```

---

## Key Data Facts

- NWDP telemetry: ~7.4M records across India (backend scope); ML archive = **5.3M records / 1,353 UP stations, 6-hourly, 2021-01-01 → 2026-09-05**; **600 stations / 29 districts** qualify as pooled-model anchors.
- Assessment years: 2016–17 through 2025–26, 154-column CentralReport Excel.
- CGWB classification: Safe (<70%) / Semi-Critical (70–90%) / Critical (90–100%) / Over-Exploited (>100%).
- Forecast uncertainty: **calibrated 90% interval** (q05/q95, k=1.0), median half-width ≈1.03 m.
- Fleet (Sep 2026 scan): **502 stations scored** — median Δ +0.32 m, 0 declining, 259 recovering.
- Assistant: Ollama llama3.2:3b, station-pinned, grounded in pre-computed facts.

---

## Tech Stack

| Layer | Stack |
|-------|-------|
| Mobile App | React Native (Expo ~52), Expo Router, TypeScript strict, WebView (Leaflet/OSM), react-native-svg |
| ML Engine | Python, Flask, XGBoost, PyTorch (GRU), scikit-learn, joblib, scipy |
| LLM Assistant | Ollama, llama3.2:3b |
| ML Dashboard | Streamlit, Plotly, Altair |
| Backend (optional) | Node.js, Express.js, PostgreSQL |
| Data Sources | NWIC Telemetry API (2021→2026), CGWB Assessment Excels, Open-Meteo, CWC |

---

## Documentation

| File | Contents |
|------|----------|
| `ml/README.md` | ML module pipelines, benchmarks, and operational status |
| `ml/docs/ML_MODULE_GUIDE.md` | End-to-end ML module guide and directory map |
| `docs/ml.md` | ML documentation |
| `paper/ML_RESEARCH_REPORT.md` | ML research report |
| `paper/` | Research paper PDFs |
| `design/` | UI design frames & technical documentation PDF |

---

## License

Internal research project — Bhagwan Parshuram Institute of Technology (BPIT), Rohini, New Delhi.
