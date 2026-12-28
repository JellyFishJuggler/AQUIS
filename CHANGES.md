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

---

## Part 2 — Split `ml/` into `ml/` and `backend/`

### 1. Moved
| Source | Target |
|---|---|
| `ml/api.py` | `backend/api.py` |
| `ml/streamlit_app.py` | `backend/streamlit_app.py` |
| `ml/static/` | `backend/static/` |
| `ml/serving/` | `backend/serving/` |
| `ml/refresh/` | `backend/refresh/` |
| `ml/core/assistant.py` | `backend/assistant.py` |
| `ml/app_pages/` (`map_view.py`, `data_quality.py`, `_data.py`, `_up_boundary.py`) | `backend/app_pages/` |

### 2. Created
- `backend/__init__.py` (package marker; no root `__init__.py` or `pyproject.toml` added).

### 3. Edited (Import & Path Migration)
- `backend/api.py`: updated imports to `backend.assistant`, `backend.serving.*`, `ml.core.thresholds`; set `_REPO = parents[1]`, `_ROOT = _REPO / "ml"`.
- `backend/assistant.py`: updated imports to `backend.serving.core`; set `REPO = parents[1]`, `_BASE = REPO / "ml"`.
- `backend/streamlit_app.py`: updated `BACKEND_ROOT`, `REPO_ROOT`, `APP_PAGES` and `sys.path`.
- `backend/serving/core.py`: updated `BASE` to `parents[2] / "ml"` and lazy imports to `backend.serving.engines`.
- `backend/serving/engines.py`: updated `F` to `ml.pipelines.model`, `ROOT` to `parents[2] / "ml"`, lazy imports to `backend.serving.core` and `backend.refresh.refresh_data`.
- `backend/serving/influence.py`: updated `ROOT` to `parents[2] / "ml"`.
- `backend/refresh/refresh_core.py`: updated `ROOT` to `parents[2] / "ml"`.
- `backend/refresh/refresh_data.py`: updated imports to `ml.core.hydrology`, `ml.pipelines.data`, `backend.refresh.refresh_core`; `ROOT` to `parents[2] / "ml"`.
- `backend/refresh/refresh_engines.py`: updated imports to `backend.serving.*`, `backend.refresh.*`, `ml.pipelines.model`, `ml.pipelines.traj`; `ROOT` to `parents[2] / "ml"`.
- `backend/refresh/refresh_service.py`: updated imports to `backend.refresh.*`, `backend.serving.engines`; `ROOT` to `parents[2] / "ml"`.
- `backend/refresh/run_forecast.pyw`: updated `REPO`, `ROOT`, `sys.path`, and `backend.refresh.cli`.
- `backend/app_pages/_data.py`: updated `REPO_ROOT = parents[2]`, `ML_ROOT = REPO_ROOT / "ml"`, and `sys.path`.
- `backend/app_pages/_up_boundary.py`: updated `META` to `parents[2] / "ml" / "data" / "meta"`.
- `backend/app_pages/map_view.py`: updated `backend.serving.influence` imports.
- `ml/pipelines/model.py`: updated top-level imports to `ml.core.*`.
- `ml/pipelines/data.py`: updated `import config` to `from ml import config`.
- `ml/experiments/benchmark_2026.py`: updated `from ml.core.thresholds import ...`.

### 4. Untouched
- `ml/research/` (per Part 2 rules).
- `ml/pipelines/model.py` (`diagnostics_main`, `fleet_backends`, `fleet_main`) and `ml/experiments/benchmark_2026.py` (`run`) lazy `serving.*` imports (left untouched to avoid `ml/` importing from `backend/`).
- `ml/tests/` (deferred to Part 7 verification).

### 5. Verification & Failures
- `python -m py_compile ...` on all 17 edited Python files: **PASS** (exit 0).
- `python -c "import backend.api"` and `python -c "import ml.pipelines.model"`: **FAIL** — `ModuleNotFoundError: No module named 'pandas'` (no Python virtualenv with third-party packages is installed on this host; per rules, no packages were installed).

### 6. Unresolved Decisions
- `NEEDS HUMAN DECISION: Keep or delete ml/research/ in a separate future cleanup.`
- `NEEDS HUMAN DECISION: ml/pipelines/model.py (diagnostics_main, fleet_backends, fleet_main) and ml/experiments/benchmark_2026.py (run) contain lazy function-level imports of serving.core / serving.engines. Decide whether to move those entrypoints into backend/ or allow lazy imports from backend.serving.`

---

## Part 3 — `.gitignore` and Large File Cleanup

### 1. Edited
- `.gitignore`: appended 14 ignore patterns for `ml/data/` (`selected/*.done`, `scratch_*`, `cfs/`, `soil/`, `aligned/*.parquet`, `processed/*.parquet`, `meta/assoc_*.csv`, `meta/district_rain_climatology.parquet`, `meta/driver_climatology*.parquet`) and `ml/outputs/` (`diagnostics_*`, `*.html`, `predictions_*.parquet`, `traj_backtest_rows*.parquet`, `**/*.parquet`).

### 2. Tracking & History
- Tracked files before Part 3: `316` (`git ls-files | wc -l`).
- Tracked files after Part 3: `316` (no files untracked, no additional data files deleted, no Git history or objects modified).
- Note: working tree has pre-existing unstaged deletions under `docs/*.pdf` and `paper/*` not caused by this phase; they were left unstaged and excluded from the Part 3 commit.

---

## Part 4 — Replace Gemini with Local Ollama

### 1. Model Selection
- `llama3.2:3b` is not installed locally.
- Selected `qwen2.5-coder:1.5b` (986 MB), the smallest installed chat-capable Ollama model (`mannix/kokoro:82m` is TTS, not chat-capable).
- Default model: `qwen2.5-coder:1.5b`, overridable via `AQUIS_OLLAMA_MODEL` (in `<repo>/.env` or environment).

### 2. Edited
- `backend/assistant.py`: removed `requests` and all Gemini REST config/transport (`GEMINI_API_BASE`, `DEFAULT_GEMINI_MODEL`, `gemini_key`, `gemini_model`, `gemini_status`, `_post`, `_parts`, `_extract_text`). Implemented `ollama_model()`, `ollama_host()`, `ollama_status()`, and `StationAssistant` using `ollama.Client(...).chat(...)` for both tool-grounded RAG and `_invoke_llm` single-shot fallback; `"llm": "ollama"`.
- `backend/api.py`: switched `/health` probe from `gemini_status()` to `ollama_status()` (`"ollama"` key) and updated `/assistant/chat` docstrings/error hint.
- `docs/ml.md`: replaced the Gemini live-update callout with the local Ollama callout (`qwen2.5-coder:1.5b`, override via `AQUIS_OLLAMA_MODEL`).
- `Readme.md`: replaced `GEMINI_API_KEY` / `GEMINI_MODEL` rows in the environment-variable table with `AQUIS_OLLAMA_MODEL`.

### 3. Verification & Failures
- `python -m py_compile backend/assistant.py backend/api.py`: **PASS** (exit 0).
- Live runtime test of `backend.assistant` / `ollama.Client().chat(...)`: **SKIPPED** (`pandas` and `ollama` Python packages are not installed in the host Python environment).

---

## Part 5 — Documentation Fixes

### 1. Edited
- `docs/ml.md`: updated **Live today**, §1 diagram, §12 Streamlit routing table (listed only `backend/app_pages/map_view.py` and `backend/app_pages/data_quality.py`, matching `backend/streamlit_app.py`), and §13 (`backend/assistant.py`).
- `ml/README.md`: replaced obsolete Gemini/`GEMINI_API_KEY`/`GEMINI_MODEL` assistant configuration with local Ollama (`AQUIS_OLLAMA_MODEL=qwen2.5-coder:1.5b`) and `backend/assistant.py`.
- `backend/static/assistant.html`: updated UI labels, default model (`qwen2.5-coder:1.5b`), and `/health` probe field (`h.ollama` / `available`) from Gemini to Ollama.
- `backend/static/forecast.html`: updated link label to `Assistant (Ollama)`.

### 2. Checks
- `Suggested GitHub PR Description`: 0 occurrences found in repository.
- `file docs/ml.md` / `hexdump -C` / mojibake grep (`â†'`, `â€"`, `â€“`): valid UTF-8, **no mojibake existed**.
- `mobile/src/services/api/mocks/assistant.ts`: left untouched per rule not to modify `mobile/`.
- `Readme.md`: remaining Gemini references will be replaced in Part 6 rewrite.

---

## Part 6 — Root README Rewrite

### 1. Edited
- `Readme.md`: rewritten as a concise one-page portfolio introduction with the 7 required sections in order, honest stride RMSE metrics, rejected baselines, repository layout, updated run commands, scope note, and screenshot TODO placeholder.
- `docs/ml.md`: updated stale `cd ml && venv/bin/streamlit run streamlit_app.py`, `cd ml && venv/bin/python -m api`, `checks.gate_check`, and `unittest` commands to repo-root `backend/` and `ml/` paths.

### 2. Screenshot / Runtime Check
- `python -m streamlit --version`: `No module named streamlit` (application cannot be run on this host without dependencies; screenshot not captured/fabricated).

---

## Part 7 — Final Verification Summary

### 1. Summary of All Unresolved Decisions
1. `NEEDS HUMAN DECISION: Keep or delete ml/research/ in a separate future cleanup.`
2. `NEEDS HUMAN DECISION: ml/pipelines/model.py (diagnostics_main, fleet_backends, fleet_main) and ml/experiments/benchmark_2026.py (run) contain lazy function-level imports of serving.core / serving.engines. Decide whether to move those entrypoints into backend/ or allow lazy imports from backend.serving.`
3. `NEEDS HUMAN DECISION: qwen2.5-coder:1.5b (986 MB) was selected as the smallest installed chat-capable Ollama model because llama3.2:3b is not installed; confirm whether to keep qwen2.5-coder:1.5b or switch default to dolphin-phi:2.7b (1.6 GB) / qwen2.5:3b (1.9 GB).`
4. `NEEDS HUMAN DECISION: Re-run Part 7 Python import, Flask route, Streamlit, gate_check, and unittest verification in an environment with project dependencies (pandas, joblib, flask, streamlit, ollama, etc.) installed.`

### 2. Part 7 Verification Commands & Results
- `python -c "import backend.api"` → **FAIL**: `ModuleNotFoundError: No module named 'pandas'`
- `python -c "import ml.pipelines.model"` → **FAIL**: `ModuleNotFoundError: No module named 'joblib'`
- `python -c "from ml.core.hydrology import rain_memory_block"` (note: `build_hydro_features` does not exist in `ml/core/hydrology.py`; actual exported functions include `api_alpha`, `api_series`, `rain_memory_block`, `theil_sen_trailing`, `gwl_observed`, `gwl_imputed_flag`, `gwl_trend_block`) → **FAIL**: `ModuleNotFoundError: No module named 'pandas'`
- `python -c "from backend.api import app; print('routes:', [str(r) for r in app.url_map.iter_rules()])"` → **FAIL**: `ModuleNotFoundError: No module named 'pandas'`
- `python -c "import backend.streamlit_app"` → **FAIL**: `ModuleNotFoundError: No module named 'streamlit'`
- `python -m ml.checks.gate_check` → **FAIL**: `ModuleNotFoundError: No module named 'pandas'`
- `python -m unittest discover ml/tests` → **FAIL**: `Ran 26 tests in 0.001s — FAILED (errors=21, skipped=5)` (`ModuleNotFoundError: No module named 'pandas'` across test modules)
- `git ls-files | wc -l` → `316`
- `du -sh .git` → `446M`
- Deleted-reference grep (`scratch_assoc\|scratch_exp\|diagnostics_phase\|claude_paper_context\|gemini-3.5-flash-lite\|GEMINI_API_KEY`): 8 remaining historical/untouched references (`docs/analysis/phase2_cleaning_report.md:5`, `docs/analysis/phase3a_gate_report.md:64`, `ml/checks/gate_check.py:31` comment, `ml/docs/ML_MODULE_GUIDE.md:323,540,611`, `ml/experiments/diagnosis/2026-10-08_association_ablation/summary.json:153`, `mobile/src/services/api/mocks/assistant.ts:125`). Zero references to `claude_paper_context` or `gemini-3.5-flash-lite`.

---

## Tone-down (2026-12-28)

Removed non-story branches from `main` to reduce complexity. Tests after each
tier: 231/184 → 209/162 → 209/162 → 156/90 → 139/78 → 135/74 → 130/73
(pass/skipped).

- `f1a765b` chore: remove dead /influence/* endpoints and GNN artifacts — GNN research track did not ship; endpoints were gated off and unused by mobile.
- `f9690c4` chore: remove gated-off soil/LULC static loaders — soil features were gated off (`ENABLE_SOIL_FEATURES=False`), LULC never merged; extraction loader kept.
- `afba02e` chore: remove refresh daemon scaffolding; keep serving feature builder — daemon (schedule/lock/journal/retrain) deleted; `build_step_features` extracted to `backend/serving/features.py` for serving parity.
- `880781a` chore: remove DL trajectory track (evaluated, not promoted); serve XGB trajectory — GRU evaluated, not promoted (`dl_beats_xgb_all_horizons=false`); `/forecast/<slug>` now serves XGBoost trajectory (verified identical response shape).
- `ca8dafb` chore: remove OpenMeteo forecast feed fetcher (climatology fallback serves) — fetcher + cache removed; serving falls back to climatology.
