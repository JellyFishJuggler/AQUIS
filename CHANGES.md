# Repository Cleanup & Split Log (`cleanup/split-ml-backend`)

Archive tag at pre-cleanup state: `archive/full-repo-2026-12`

---

## Part 1 — Setup and Research Debris Cleanup

### 1. Deleted
- **Root & AI context debris (2 files):**
  - `CLEANUP_REPORT.md`
  - `ml/outputs/gnn_influence/claude_paper_context.json`
- **Resume markers (15 files):**
  - `ml/data/selected/*.done` (15 `.done` marker files)
- **Research scratch directories (70 tracked files):**
  - `ml/data/scratch_assoc/` (36 files)
  - `ml/data/scratch_exp/` (34 files)
- **Diagnostics artifacts (264 artifacts across 5 directories, after preserving `.md` reports):**
  - `ml/outputs/diagnostics_phase1/`
  - `ml/outputs/diagnostics_phase2/`
  - `ml/outputs/diagnostics_phase2c/`
  - `ml/outputs/diagnostics_phase2d/`
  - `ml/outputs/diagnostics_phase3a/`
- **Unrouted Streamlit pages & unused page helpers (10 files in `ml/app_pages/`):**
  - Unrouted pages: `evaluation.py`, `feature_explorer.py`, `forecast_explorer.py`, `monitoring.py`, `overview.py`, `quality.py`, `station.py`, `water_balance.py`
  - Unused helpers (only imported by unrouted pages): `_charts.py`, `_hydro_metrics.py`
- **Compatibility shims (7 files, zero callers outside deleted scratch):**
  - `ml/pipeline_data.py`, `ml/pipeline_model.py`, `ml/pipeline_traj.py`, `ml/pipeline_traj_dl.py`, `ml/openmeteo_weather.py`, `ml/gate_check.py`, `ml/benchmark_2026.py`

### 2. Moved
| Source | Target |
|---|---|
| `ml/outputs/diagnostics_phase1/phase1_report.md` | `docs/analysis/phase1_diagnostics_report.md` |
| `ml/outputs/diagnostics_phase2/phase2_report.md` | `docs/analysis/phase2_cleaning_report.md` |
| `ml/outputs/diagnostics_phase2c/phase2c_detector_repair_report.md` | `docs/analysis/phase2c_detector_repair_report.md` |
| `ml/outputs/diagnostics_phase2d/phase2d_visual_precision_report.md` | `docs/analysis/phase2d_visual_precision_report.md` |
| `ml/outputs/diagnostics_phase3a/phase3a_gate_report.md` | `docs/analysis/phase3a_gate_report.md` |

### 3. Preserved / Skipped Deletions
- `ml/app_pages/map_view.py` and `ml/app_pages/data_quality.py`: actively routed by `ml/streamlit_app.py`.
- `ml/app_pages/_data.py` and `ml/app_pages/_up_boundary.py`: imported by `map_view.py` and `data_quality.py`.
- `mobile/` and `paper/`: untouched per project rules.
