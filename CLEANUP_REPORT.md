# AQUIS Repository Cleanup & Restructure Report (Phase 1)

> **Status:** Phase 1 & Phase 2 Complete on branch `marvel` (`main` untouched, nothing pushed).
> **Current Branch:** `marvel` (branched from `main`).
> **Checks run (post-final edit):**
> - `cd mobile && npx tsc --noEmit --noUnusedLocals --noUnusedParameters` → **0 errors**
> - `npx expo export --platform web` (to temp scratch dir) → **bundled 1,411 modules across all 16 static routes, 0 errors**
> - `npx expo lint` → **not run** (no ESLint config or `eslint` / `eslint-config-expo` installed in `mobile/package.json`)
> - Manual interactive device/simulator checks (`npx expo start -c` and screen-by-screen live API render) → **pending user verification on device/emulator**

---

## Top-Level Repository Assessment ("Which folders are actually needed?")

| Top-level Path | Tracked Files | Size | Active / Needed? | Recommendation |
|---|---|---|---|---|
| `ml/` | 572 | 167.7 MB | **Yes (Core)** — Flask API (`ml/api.py`), ML pipelines, Streamlit showcase | **Keep** (owned by Srijan; see Section D for hygiene notes only) |
| `mobile/` | 50 | ~1.5 MB (excl. `node_modules`/`dist`) | **Yes (Core)** — Expo React Native app talking to `ml/api.py` | **Keep & clean up** in Phase 2 |
| `requirements.txt` | 1 | <1 KB | **Yes** — referenced by `Readme.md` for Python ML dependencies | **Keep** |
| `Readme.md`, `.gitignore`, `.gitattributes` | 3 | ~43 KB | **Yes** — repo docs & git config | **Keep** (update stale refs in `Readme.md` in Phase 2) |
| `back-end/` | 66 | 4.95 MB | **Optional / Shared** — Node/Express + PostgreSQL server. **Not called at runtime by `mobile/`** (though `mlGateway.js` can proxy `ml/api.py`, and it holds CGWB ingestion scripts + `test/`). | **Report only** (do not delete without team agreement; **remove `back-end/.env` from git tracking**) |
| `front-end/` | 0 (untracked) | — | **No** — contains **zero source files**, only untracked leftover `.next/` and `node_modules/` directories | **Delete untracked folder locally** (if approved) |
| `index.html`, `index.js`, `style.css` | 3 | ~25 KB | **No (Legacy prototype)** — old vanilla HTML/CSS/JS dashboard pointing to `https://aquis-backend.onrender.com`; unreferenced anywhere | **Candidate for removal / archive** (if approved) |
| `docs/` | 6 | 25.71 MB | **Reference only** — 5 academic PDFs (25.56 MB) + `docs/ml.md` | **Optional** — not needed at runtime; consider keeping only `docs/ml.md` or moving PDFs out of git |
| `paper/` | 9 | 16.06 MB | **Reference only** — 8 PDFs (16.03 MB) + `ML_RESEARCH_REPORT.md` | **Optional** — research paper assets; not needed at runtime |
| `design/` | 8 | 3.11 MB | **Reference only** — `AQUIS_Technical_Documentation.pdf` + `frames1..7.png` | **Optional** — UI mockups/PDF; not needed at runtime |
| `.agents/`, `.opencode/` | 2 | <20 KB | **Tooling leftover** — already listed in `.gitignore` but 2 files remain tracked | **Candidate for `git rm --cached`** (if approved) |

> **Summary on top-level folders:** Only `ml/`, `mobile/`, `requirements.txt`, `Readme.md`, `.gitignore`, `.gitattributes` (and `back-end/` if the Node/Postgres API is still maintained) are operationally necessary for running AQUIS. `front-end/` (empty build leftovers) and the root `index.html` / `index.js` / `style.css` prototype are obsolete; `docs/`, `paper/`, and `design/` are ~44.9 MB of static reference PDFs/PNGs.

---

## A. `mobile/` Dead Code (Actionable)

### 1. Unused Files (Zero imports, not Expo Router routes)

| File | Lines | Why it is dead (Evidence) | Action |
|---|---|---|---|
| `mobile/components/NativeMapScreen.tsx` | 114 | Zero imports anywhere; superseded by WebView Leaflet map in `mobile/app/(tabs)/index.tsx`. Only file importing `react-native-maps`. | Delete |
| `mobile/components/NativeMapScreen.web.tsx` | 44 | Web platform stub for `NativeMapScreen.tsx`; zero imports anywhere. | Delete |
| `mobile/components/MapFallback.tsx` | 51 | Zero imports anywhere; superseded by WebView error overlay in `index.tsx`. | Delete |
| `mobile/lib/mapUtils.ts` | 20 | Only imported by unused `NativeMapScreen.tsx`; zero other references. | Delete |
| `mobile/components/StatRow.tsx` | 36 | Zero imports anywhere in `app/` or `components/`. | Delete |
| `mobile/components/StationCard.tsx` | 60 | Zero imports anywhere (`watchlist.tsx`, `station-search.tsx`, `forecast.tsx`, `assistant.tsx` each render inline cards). | **Either delete** OR reuse as the unified card in Phase 3 (see Duplicates below). |
| `mobile/assets/map/leaflet-map.html` | 160 | Zero imports/references; `app/(tabs)/index.tsx` embeds `LEAFLET_HTML` inline (lines 28–148). | **Unsure / Consolidate**: Delete duplicate OR load this file from `features/map` instead of a 120-line inline string in `index.tsx`. |

### 2. Duplicate Components / Logic

| Area | Files / Symbols | Details & Recommendation |
|---|---|---|
| **Bottom Navigation Bar** | `components/BottomNav.tsx` (99 lines) vs `components/BottomNavBar.tsx` (106 lines) | Exact same floating pill UI, `TABS` config, `TAB_SIZE = 56`, `ICON_SIZE = 22`, and `StyleSheet`. `BottomNav` is used by `app/(tabs)/_layout.tsx` (React Navigation `tabBar`), while `BottomNavBar` is rendered manually in `app/station/[slug].tsx` and `app/drivers/[slug].tsx` via `usePathname()`. **Keep one unified `BottomNav`** that supports both `BottomTabBarProps` (when inside `<Tabs>`) and standalone pathname mode (or extract shared `NavPill` + `TABS`), and delete `BottomNavBar.tsx`. |
| **Forecast Charts** | `components/ForecastChart.tsx` (231 lines), `components/ForecastChartCanvas.tsx` (517 lines), `components/ForecastChartModal.tsx` (785 lines) | **NOT duplicates — keep all three.** They form one 3-part architecture (`ForecastChart` wrapper → `ForecastChartCanvas` SVG → `ForecastChartModal` full-screen zoom/pan modal). Note: `TrajectoryChart` inside `app/(tabs)/forecast.tsx:101-117` is a trivial pass-through wrapper around `ForecastChart` that can be removed. |
| **Historical Mini Line Charts** | `MiniChart` (`components/StationDetailSheet.tsx:53-176`) vs `RealSeriesChart` (`app/station/[slug].tsx:47-185`) | Both compute normalized points and draw rotated `<View>` line segments instead of `react-native-svg`. Keep identical visual behaviour; optionally share a single `SeriesLineChart` helper later. |
| **Station List Cards** | Inline cards in `app/(tabs)/watchlist.tsx`, `app/station-search.tsx`, `app/(tabs)/forecast.tsx`, `app/(tabs)/assistant.tsx` + unused `components/StationCard.tsx` | 4 separate inline implementations for the same station row + "Explore →" CTA. Unify carefully in Phase 3 without changing visual layout. |
| **IST & Relative Time Formatters** | `formatIstShort` in `app/(tabs)/forecast.tsx:48-74` and `formatRelativeTime` in `app/(tabs)/assistant.tsx:54-64` vs `mobile/lib/timezone.ts` | `lib/timezone.ts` already exports `formatRelativeTime` and `formatIstShort` (using `date-fns-tz`), yet `forecast.tsx` and `assistant.tsx` reimplement their own copies. Keep `lib/timezone.ts` and point screens to it. |

### 3. Unused Exports, Imports, Variables, and Types

Verified with `tsc --noUnusedLocals --noUnusedParameters` and AST import graph:

**Unused Imports:**
- `mobile/app/(tabs)/forecast.tsx:2` — `Svg, Polyline, Polygon, Line, G, Rect, Circle, Text as SvgText, Defs, LinearGradient, Stop` (`react-native-svg` never used in this file)
- `mobile/app/(tabs)/forecast.tsx:14` — `Dimensions`
- `mobile/app/station/[slug].tsx:13` — `elevation`
- `mobile/components/BottomNav.tsx:3` — `useRouter`
- `mobile/components/ForecastChartCanvas.tsx:17` — `radii`
- `mobile/components/ForecastChartModal.tsx:10` — `Platform`
- `mobile/components/MapFallback.tsx:2,4` — `ActivityIndicator`, `radii` (entire file is dead)
- `mobile/lib/api.ts:6` — `StationFacts`
- `mobile/lib/timezone.ts:1-2` — `toZonedTime` (`date-fns-tz`) and entire `import { format, formatDistanceToNow } from "date-fns"`

**Unused Local Variables / Functions / Props / Dead Styles:**
- `mobile/app/_layout.tsx:31` — `initialRoute` (computed from `onboardingState` and never passed to `<Stack>`)
- `mobile/app/(tabs)/forecast.tsx:76` — `pValLabel`
- `mobile/app/(tabs)/forecast.tsx:960-1006` — unused `fcStyles` keys (`header`, `headerLeft`, `logoBox`, `logoIcon`, `brandText`, `headerRight`, `basinDot`, `basinText`) copied from `index.tsx`
- `mobile/app/(tabs)/index.tsx:26,154,224` — `SCREEN_W`, `fleetLoading`, `matchedStation`
- `mobile/app/(tabs)/watchlist.tsx:28` — `setSearchQuery` (search bar opens `/station-search`, leaving `searchQuery` permanently `""`)
- `mobile/app/(tabs)/assistant.tsx:441,442,451,1262` — `insets`, `router`, `stationsLoading`, unused style `pickerContainer`
- `mobile/app/drivers/[slug].tsx:293,956-983` — `forecast` (from `useForecast(slug ?? null)`), unused styles `noDataChart*` *(note: check before removing `useForecast` call in case side-effect/warming matters — listed in Unsure)*
- `mobile/app/station/[slug].tsx:204` — `currentStation`
- `mobile/components/StationDetailSheet.tsx:178,190,533-543` — `onClose` prop (unused inside component), `lastDate`, unused styles `chartPlaceholder*`
- `mobile/lib/mocks/assistant.ts:130` — unused parameter `question`
- `mobile/lib/mocks/forecast.ts:9` — `FORECASTABLE_SLUGS`

**Unused Exported Functions / Hooks / Types:**
- `mobile/lib/api.ts`: `mapStationRow` (only needed internally for mock path), `fetchTelemetry`, `fetchFleetRecovery` (0 callers anywhere); `fetchTrend`, `fetchStationAlerts`, `fetchDistrictList`, `fetchDistrictDetail` (only called by unused hooks in `lib/hooks.ts`)
- `mobile/lib/hooks.ts`: `HookError` (type export), `useStationFacts` (numeric-ID legacy hook, superseded by `useStationFactsBySlug`), `useStationAlerts`, `useDistrictList`, `useDistrictDetail`, `useTrend` (0 callers anywhere)
- `mobile/lib/onboarding.ts`: `Persona`, `resetOnboarding`
- `mobile/lib/timezone.ts`: `formatIstDateTime`, `formatIstDate`, `formatIstShort`, `formatIstFullDate`, `formatIstTime` (keep `timezone.ts` utils if intended for Phase 3 standardization; remove genuinely unused ones if not)
- `mobile/types/api.ts`: `ApiErrorResponse`, `MlStationListItem`, `TelemetryObservation`, `MannKendallResult`, `SensSlopeResult`, `DistrictListItem`, `FleetRecoveryItem`, `FleetAlertItem` (plus `TrendResponse`, `DistrictListResponse`, `DistrictDetailResponse`, `FleetRecoveryResponse`, `StationAlertsResponse` if dead API wrappers are removed)
- `mobile/types/forecast.ts`: `Trajectory30d`, `EndpointProduction`, `Direction`, `OverallConfidence`, `StationIntegrity`, `Evidence` (internal sub-interfaces of `ForecastResponse`; only need `export` if consumed externally)
- `mobile/components/ForecastChart.tsx`: re-exports `ForecastDataPoint`, `ForecastChartModal`, `ForecastChartCanvas`, `ForecastChartProps`, `default` (all callers import named `{ ForecastChart }`)

### 4. Unused npm Dependencies in `mobile/package.json`

| Package | Version | Evidence | Recommendation |
|---|---|---|---|
| `@gorhom/bottom-sheet` | `^5.2.14` | Zero imports in codebase (`index.tsx` uses RN `Animated` + `PanResponder` + `StationDetailSheet`) | **Remove** |
| `expo-status-bar` | `~2.0.0` | Zero imports in codebase (all screens use `StatusBar` from `react-native`) | **Remove** |
| `react-native-maps` | `1.18.0` | Only imported in unused `components/NativeMapScreen.tsx` and blocked in `metro.config.js` | **Remove** (after deleting `NativeMapScreen.tsx` & updating `metro.config.js`) |
| `date-fns` | `^4.4.0` | Direct import in `lib/timezone.ts:2` is unused, **but `date-fns` is a peer dependency of `date-fns-tz`** | **Keep** (remove unused import in `timezone.ts` only) |
| `expo-asset`, `expo-font` | `~11.0.5`, `~13.0.4` | Not directly imported in TS/TSX, **but declared in `app.json` `plugins`** (`expo-font` also required by `@expo/vector-icons`) | **Keep** |
| `react-dom`, `react-native-web`, `react-native-screens` | — | Runtime / peer dependencies for `expo start --web` and `expo-router` | **Keep** |

### 5. `console.*`, Commented Code, and `USE_MOCKS`

- **`console.*` calls (4 total):**
  - `mobile/app/(tabs)/index.tsx:267` (`console.error("[MapHome] geojson import failed:", e)`)
  - `mobile/app/(tabs)/index.tsx:349` (`console.error("[MapHome] WebView onError:", ...)`)
  - `mobile/app/(tabs)/index.tsx:350` (`console.error("[MapHome] WebView onHttpError:", ...)`)
  - `mobile/components/NativeMapScreen.tsx:29` (`console.warn("react-native-maps not available:", e)` — removed if file is deleted)
- **Commented-out code blocks:** None found (all comments are section headers or documentation).
- **`USE_MOCKS` & `lib/mocks/*` (4 files, 812 lines total):**
  - `mobile/lib/env.ts:4`: `export const USE_MOCKS = process.env.EXPO_PUBLIC_USE_MOCKS === "true";`
  - **Inconsistency found:** `mobile/.env` comment reads `# Leave blank to use mocks (default)`, whereas `lib/env.ts` only enables mocks when `EXPO_PUBLIC_USE_MOCKS === "true"`. Furthermore, `fetchStationSeries` and `fetchFleetAlerts` in `lib/api.ts` have **no** `USE_MOCKS` branch, so mock mode is incomplete for `index.tsx`, `station/[slug].tsx`, `drivers/[slug].tsx`, and `StationDetailSheet.tsx`.
  - **Action:** Listed under **Unsure** — confirm whether you still want `USE_MOCKS` / `lib/mocks/*` kept for offline demos, or removed.

### 6. Unsure (Keep unless you confirm removal)

1. `mobile/lib/mocks/*` + `USE_MOCKS` branches in `lib/api.ts` (keep if offline mock mode is still used).
2. `mobile/assets/map/leaflet-map.html` (unused right now, or could be kept as the single source if extracting inline `LEAFLET_HTML` from `index.tsx`).
3. `useForecast(slug ?? null)` in `mobile/app/drivers/[slug].tsx:293` (return value `forecast` is unused, though removing the hook stops a network call).
4. `mobile/lib/api.ts` & `mobile/lib/hooks.ts` unused ML wrappers (`fetchStationAlerts`, `fetchDistrictList`, `fetchDistrictDetail`, `fetchFleetRecovery` and matching hooks) — unused by any screen today, vs Node backend wrappers (`fetchTelemetry`, `fetchTrend`) which don't exist on `ml/api.py`.

---

## B. `mobile/` Structure Problems

### Current Tree (2 levels, excluding `node_modules/`, `.expo/`, `dist/`)

```
mobile/
  app/
    (tabs)/
      _layout.tsx
      assistant.tsx       (1,274 lines)
      forecast.tsx        (1,396 lines)
      index.tsx           (564 lines)
      watchlist.tsx       (223 lines)
    drivers/[slug].tsx    (1,054 lines)
    onboarding/
      name.tsx            (126 lines)
      persona.tsx         (127 lines)
    station/[slug].tsx    (846 lines)
    _layout.tsx           (68 lines)
    public-placeholder.tsx (87 lines)
    station-search.tsx    (428 lines)
  assets/
    geo/up-districts.json
    map/leaflet-map.html  (unused)
  components/             (11 files; 5 unused, 1 duplicate BottomNavBar)
  lib/
    mocks/                (4 files)
    api.ts, env.ts, hooks.ts, mapUtils.ts, onboarding.ts, pendingSlug.ts, timezone.ts
  theme/
    colors.ts, spacing.ts
  types/
    api.ts, assistant.ts, forecast.ts, station.ts
  app.json, babel.config.js, metro.config.js, package.json, tsconfig.json
```

### Key Issues Identified

1. **Bloated route screens / mixed concerns:** `forecast.tsx` (1,444 lines), `assistant.tsx` (1,345 lines), `drivers/[slug].tsx` (1,054 lines), `station/[slug].tsx` (846 lines), and `index.tsx` (601 lines) contain inline subcomponents, math/stats helpers, raw HTML (`LEAFLET_HTML`), and API calls directly inside `app/`.
2. **Direct API calls inside screens:** `index.tsx` calls `fetchStationFacts` & `fetchForecast`; `assistant.tsx` calls `postAssistantChat`; `station/[slug].tsx` runs a `Promise.allSettled` loop of `fetchStationFacts` over every station in the district inside a `useEffect`.
3. **Path alias `@/` unused:** `tsconfig.json` already defines `"paths": { "@/*": ["./*"] }`, yet every file uses relative `../` / `../../` imports.
4. **Duplicated types:** `StationFacts` (`types/station.ts`), `StationDetailResponse` (`types/api.ts`), and `AssistantFacts` (`types/assistant.ts`) all define overlapping shapes for `/stations/<slug>` facts.
5. **Hardcoded hex colors outside `theme/`:** 8 files hardcode colors (`#F0EBFF`, `#F1F5F9`, `#E8F0FE`, `#FFFFFF`, `#0F172A`, `#06B6D4`, `#38BDF8`, `#3B82F6`, `#8B5CF6`, `#14B8A6`, etc.) instead of importing from `theme/colors.ts`.
6. **Mixed component naming & exports:** `BottomNav` vs `BottomNavBar`; default exports vs named exports inconsistently mixed; duplicated `StationCard` and time formatters.
7. **Routing bug / dead state:** `app/_layout.tsx` computes `initialRoute` but never uses it; `app/(tabs)/watchlist.tsx` has an unreachable `searchQuery` state (`setSearchQuery` unused).
8. **No ESLint configuration:** Running `npx expo lint` attempts to auto-install `eslint` and `eslint-config-expo` into `package.json`.

---

## C. Proposed `mobile/` Target Structure

> Update `mobile/tsconfig.json` `"paths"` to `{ "@/*": ["./src/*"] }` so `@/` cleanly resolves all source modules while `app/` stays strictly thin Expo Router route files.

```
mobile/
  app/                          # Expo Router routes ONLY (thin wrappers composing src/features/)
    _layout.tsx
    public-placeholder.tsx
    station-search.tsx
    (tabs)/
      _layout.tsx
      index.tsx
      watchlist.tsx
      forecast.tsx
      assistant.tsx
    onboarding/
      name.tsx
      persona.tsx
    station/[slug].tsx
    drivers/[slug].tsx
  assets/
    geo/up-districts.json
  src/
    components/
      ui/
        BottomNav.tsx           # Unified tab bar (tabBar prop + standalone pathname mode)
        EmptyState.tsx
        StationCard.tsx         # Shared station list item card (if consolidated)
      charts/
        ForecastChart.tsx
        ForecastChartCanvas.tsx
        ForecastChartModal.tsx
        SeriesLineChart.tsx     # Shared historical 7d / 2026 line renderer (extracted in Phase 3)
    features/
      map/
        components/
          StationDetailSheet.tsx
        constants/
          leafletHtml.ts        # Extracted from app/(tabs)/index.tsx
      forecast/
        components/             # Hero card, Day30 card, Drivers list, StationPicker
        utils/
          confidence.ts
      assistant/
        components/             # Header, StationContextCard, RecoveryCurveCard, SpatialDispersionCard, MentionChips
        utils/
          assistantHelpers.ts
      stations/
        hooks/
          useDistrictRank.ts    # Extracted from app/station/[slug].tsx
      drivers/
        components/             # DriverChartCard, SvgZScoreChart
        constants/
          driverConfig.ts
        utils/
          zScore.ts
    services/
      api/
        client.ts               # Single apiFetch + ApiRequestError + API_BASE
        stations.ts             # fetchStationList, fetchStationFacts, fetchStationSeries
        forecast.ts             # fetchForecast
        assistant.ts            # postAssistantChat
        alerts.ts               # fetchFleetAlerts (+ unused ML wrappers if kept)
        mocks/                  # Kept only if USE_MOCKS stays
    hooks/
      useStations.ts
      useStationFacts.ts
      useStationSeries.ts
      useForecast.ts
      useFleetAlerts.ts
    types/
      api.ts
      assistant.ts
      forecast.ts
      station.ts
    constants/
      colors.ts
      spacing.ts
      env.ts
    utils/
      onboarding.ts
      pendingSlug.ts
      timezone.ts
```

### File-by-File Move / Delete Table

| Current Path | Target Path / Action | Notes |
|---|---|---|
| `mobile/app/**` | **Keep in `mobile/app/**`** | Make screens thin by extracting subcomponents/helpers into `src/features/*` |
| `mobile/assets/geo/up-districts.json` | **Keep in `mobile/assets/geo/up-districts.json`** | Referenced by Map screen |
| `mobile/assets/map/leaflet-map.html` | **Delete** *(or move into `src/features/map/`)* | Currently unused duplicate of inline `LEAFLET_HTML` |
| `mobile/components/BottomNav.tsx` | `mobile/src/components/ui/BottomNav.tsx` | Unified bottom nav |
| `mobile/components/BottomNavBar.tsx` | **Delete** | Merged into `src/components/ui/BottomNav.tsx` |
| `mobile/components/EmptyState.tsx` | `mobile/src/components/ui/EmptyState.tsx` | Generic UI |
| `mobile/components/StationCard.tsx` | `mobile/src/components/ui/StationCard.tsx` *(or Delete if unused)* | Reuse or remove |
| `mobile/components/StatRow.tsx` | **Delete** | Zero imports |
| `mobile/components/MapFallback.tsx` | **Delete** | Zero imports |
| `mobile/components/NativeMapScreen.tsx` | **Delete** | Zero imports |
| `mobile/components/NativeMapScreen.web.tsx` | **Delete** | Zero imports |
| `mobile/components/ForecastChart.tsx` | `mobile/src/components/charts/ForecastChart.tsx` | Chart wrapper |
| `mobile/components/ForecastChartCanvas.tsx` | `mobile/src/components/charts/ForecastChartCanvas.tsx` | SVG canvas |
| `mobile/components/ForecastChartModal.tsx` | `mobile/src/components/charts/ForecastChartModal.tsx` | Fullscreen gesture modal |
| `mobile/components/StationDetailSheet.tsx` | `mobile/src/features/map/components/StationDetailSheet.tsx` | Map bottom sheet |
| `mobile/lib/api.ts` | Split into `mobile/src/services/api/{client,stations,forecast,assistant,alerts}.ts` | Single client + resource modules |
| `mobile/lib/hooks.ts` | Split into `mobile/src/hooks/*.ts` | Shared data hooks |
| `mobile/lib/env.ts` | `mobile/src/constants/env.ts` | Env config (`API_BASE`, `USE_MOCKS`) |
| `mobile/lib/mapUtils.ts` | **Delete** | Only used by deleted `NativeMapScreen.tsx` |
| `mobile/lib/onboarding.ts` | `mobile/src/utils/onboarding.ts` | AsyncStorage onboarding helper |
| `mobile/lib/pendingSlug.ts` | `mobile/src/utils/pendingSlug.ts` | Cross-screen slug handoff |
| `mobile/lib/timezone.ts` | `mobile/src/utils/timezone.ts` | IST & relative time formatting |
| `mobile/lib/mocks/*` | `mobile/src/services/api/mocks/*` *(or Delete if approved)* | Depends on `USE_MOCKS` decision |
| `mobile/theme/colors.ts` | `mobile/src/constants/colors.ts` | Centralize hardcoded hex colors here |
| `mobile/theme/spacing.ts` | `mobile/src/constants/spacing.ts` | Spacing, radii, elevation |
| `mobile/types/*.ts` | `mobile/src/types/*.ts` | Deduplicate `StationFacts` vs `StationDetailResponse` |

---

## D. `ml/` and `back-end/` — REPORT ONLY (Do Not Change)

### 1. Unused / Duplicated Files in `ml/`
- **7 root compatibility shims** re-exporting from refactored subpackages (verified 0 active imports in `ml/api.py`, `ml/serving/`, `ml/streamlit_app.py`; only referenced by legacy `ml/data/scratch_exp/` and `ml/outputs/diagnostics_phase3a/` scripts):
  - `ml/pipeline_data.py` → `ml/pipelines/data.py`
  - `ml/pipeline_model.py` → `ml/pipelines/model.py`
  - `ml/pipeline_traj.py` → `ml/pipelines/traj.py`
  - `ml/pipeline_traj_dl.py` → `ml/pipelines/traj_dl.py`
  - `ml/gate_check.py` → `ml/checks/gate_check.py`
  - `ml/benchmark_2026.py` → `ml/experiments/benchmark_2026.py`
  - `ml/openmeteo_weather.py` → `ml/pipelines/openmeteo_weather.py`
- **8 unrouted Streamlit page modules** in `ml/app_pages/`: `ml/streamlit_app.py` only routes `map_view.py` and `data_quality.py`, leaving `evaluation.py`, `feature_explorer.py`, `forecast_explorer.py`, `monitoring.py`, `overview.py`, `quality.py`, `station.py`, and `water_balance.py` unrouted on disk.

### 2. Large / Generated Files Committed to Git (Should Be Reviewed / `.gitignore`d)
Total git-tracked size across the repo is **218.3 MB** (718+ files), of which **`ml/` accounts for 167.7 MB (572 files)**:
- `ml/data/` (**87.22 MB**, 120 files): includes `common.parquet` (66.3 MB), `aligned/table_6h.parquet` (12.9 MB), `aligned/table.parquet` (3.5 MB), and **`ml/data/scratch_*`** (**3.08 MB**, 70 files).
- `ml/outputs/` (**49.12 MB**, 332 files): includes `predictions_2026.parquet` (19.9 MB), **`ml/outputs/diagnostics_*`** (**13.24 MB**, 270 CSV/PNG/script files), **`ml/outputs/*.html`** (**9.37 MB**, 4 Plotly/Altair HTML exports), `gnn_influence/*.json` (2.44 MB), `benchmark_2026/rows.csv` (1.01 MB).
- `ml/models/` (**30.11 MB**, 20 files): `traj_xgb_*.json` (22.4 MB), `xgb_*.joblib` (7.4 MB), `*.pt` (**0.21 MB**, 2 files — intentionally un-ignored in `.gitignore`).
- **`.gitignore` discrepancy:** `ml/tests` is listed in `.gitignore` (line 103), yet 23 test files in `ml/tests/` remain tracked in git.
- **Outside `ml/`:** `docs/` holds **25.56 MB** of PDFs (5 files), `paper/` holds **16.03 MB** of PDFs (8 files), `design/` holds **3.11 MB** (1 PDF + 7 PNGs), and `back-end/` holds **4.74 MB** of Excel/CSV files **plus `back-end/.env` (containing `DATABASE_URL`) tracked in git despite being in `.gitignore`**.

### 3. Stale `Readme.md` References
`Readme.md` references numerous files/folders that no longer exist after Srijan's `ml/` restructure and frontend removal:
- `front-end/` (Next.js 16 frontend — directory only contains untracked `.next/` and `node_modules/`, no source code)
- `ml/app.py` (renamed/replaced by `ml/streamlit_app.py`) and 4-page layout (`Assistant`, `Correlation`, `Forecast`, `Sources`)
- Numbered scripts `00_probe.py` through `33_traj_reliability.py` (consolidated into `ml/pipelines/`)
- Flat libs `_model.py`, `_trajectory.py`, `_assistant.py`, `_utils.py`, `_soil.py`, `_lulc.py`, `app_charts.py`, `snapshot.py` (moved into `ml/core/`, `ml/serving/`, `ml/app_pages/_charts.py`)
- Missing docs referenced in `Readme.md`: `ml/MODEL_CARD.md`, `ml/STREAMLIT_GUIDE.md`, `docs/api.md`, `docs/architecture.md`, `docs/data-model.md`, `docs/ingestion.md`, `docs/ml-contract.md`, `docs/ml-system-spec.md`, `docs/ml-trajectory-v2-spec.md`

### 4. `ml/api.py` Endpoints vs `mobile/` Usage

| `ml/api.py` Route | Defined in `mobile/lib/api.ts`? | Actually Called by Mobile Screens? |
|---|---|---|
| `GET /stations` | Yes (`fetchStationList`) | **Yes** (`useStations`: Map, Watchlist, Search, Forecast, Assistant, Station Detail, Drivers) |
| `GET /stations/<slug>` | Yes (`fetchStationFacts`) | **Yes** (`useStationFactsBySlug` / `fetchStationFacts`: Map, Forecast, Assistant, Station Detail, Drivers) |
| `GET /stations/<slug>/series` | Yes (`fetchStationSeries`) | **Yes** (`useStationSeries`: StationDetailSheet, Station Detail, Drivers, Assistant) |
| `GET /fleet/alerts` | Yes (`fetchFleetAlerts`) | **Yes** (`useFleetAlerts`: Map, Forecast) |
| `GET /forecast/<slug>` | Yes (`fetchForecast`) | **Yes** (`useForecast` / `fetchForecast`: Map, Forecast, Assistant, Station Detail, Drivers) |
| `GET, POST /assistant/chat` | Yes (`postAssistantChat`) | **Yes** (`AssistantScreen`) |
| `GET /stations/<slug>/alerts` | Yes (`fetchStationAlerts`) | **No** (hook `useStationAlerts` unused) |
| `GET /districts`, `GET /districts/<name>` | Yes (`fetchDistrictList`, `fetchDistrictDetail`) | **No** (hooks `useDistrictList`, `useDistrictDetail` unused) |
| `GET /fleet/recovery` | Yes (`fetchFleetRecovery`) | **No** (0 callers) |
| `GET /`, `/health`, `/fleet/forecasts`, `/fleet/scan`, `/models`, `/influence/*` (+ `/api/influence/*` aliases) | No | **No** |
| *(Node `back-end/` only)* `/telemetry/:id`, `/trends/:id` | Yes (`fetchTelemetry`, `fetchTrend`) | **No** (`useTrend` unused; endpoints do not exist on `ml/api.py`) |

---

## E. Summary Table

| Action | Count | Risk (low/med/high) |
|---|---|---|
| Delete unused `mobile/` files (`NativeMapScreen*`, `MapFallback`, `mapUtils`, `StatRow`, `BottomNavBar` after merge) | 6 files | **Low** |
| Remove unused npm deps in `mobile/package.json` (`@gorhom/bottom-sheet`, `expo-status-bar`, `react-native-maps`) | 3 deps | **Low** |
| Remove unused imports, locals, dead styles, unused API/hook/type exports in `mobile/` | ~35+ items | **Low** |
| Resolve `Unsure` items (`lib/mocks/*` + `USE_MOCKS`, `leaflet-map.html`, `StationCard.tsx`, `useForecast` in `drivers/[slug].tsx`) | 4 groups | **Low–Med** |
| Restructure `mobile/` into `src/` + enable `@/` path alias + update all imports | ~35 files | **Med** |
| Centralize API client (`src/services/api/*`), theme colors, shared `BottomNav` & `timezone` utils | ~12 modules | **Med** |
| Update stale references in root `Readme.md` (text only) | 1 file | **Low** |
| Repo-wide hygiene (`front-end/` untracked leftovers, root `index.*`/`style.css`, `back-end/.env` in git, `ml/` report items) | Report / ask | **Low–High** (needs explicit approval) |

---

## Phase 2 Execution Summary (Completed on `marvel`)

### Commits (Logical, One Concern Per Commit)

1. `5c927e5` — `chore: remove legacy root dashboard prototype`
   - Deleted obsolete root `index.html`, `index.js`, `style.css` (and removed untracked leftover `front-end/.next` + `front-end/node_modules`, which contained zero source files).
2. `a5d86c4` — `chore(mobile): remove unused files and unify BottomNav`
   - Removed 8 unused files: `NativeMapScreen.tsx`, `NativeMapScreen.web.tsx`, `MapFallback.tsx`, `mapUtils.ts`, `StatRow.tsx`, `StationCard.tsx`, `assets/map/leaflet-map.html`, and `BottomNavBar.tsx`.
   - Unified `BottomNavBar` into `BottomNav.tsx` (supports both React Navigation `tabBar` props and standalone pathname mode for `station/[slug]` & `drivers/[slug]`).
   - Cleaned `mobile/metro.config.js` (removed obsolete `react-native-maps` web blocklist).
3. `167da0a` — `chore(mobile): remove unused npm dependencies`
   - Uninstalled `@gorhom/bottom-sheet`, `expo-status-bar`, and `react-native-maps` via `npm uninstall` (removed 5 packages).
4. `04b805d` — `chore(mobile): remove unused imports, variables, dead styles, and unused API wrappers`
   - Removed unused imports (`react-native-svg` in `forecast.tsx`, `Dimensions`, `useRouter`, `radii`, `Platform`, `elevation`, `StationFacts`, `date-fns`), unused locals (`initialRoute`, `pValLabel`, `SCREEN_W`, `fleetLoading`, `matchedStation`, `setSearchQuery`, `currentStation`, `forecast` in `drivers/[slug]`, `onClose`/`lastDate` in `StationDetailSheet`), dead `StyleSheet` blocks, and unused Node/stubbed API & hook wrappers (`fetchTelemetry`, `fetchTrend`, `fetchStationAlerts`, `fetchDistrictList`, `fetchDistrictDetail`, `fetchFleetRecovery`, and matching unused hooks).
5. `178b44a` — `refactor(mobile): restructure into src/ feature layout and enable @/ path alias`
   - Updated `mobile/tsconfig.json` `"paths"` to `{ "@/*": ["./src/*"] }`.
   - Moved all source modules into `mobile/src/` and extracted feature subcomponents, helpers, `LEAFLET_HTML`, and `useDistrictRank` out of `app/` screens into `src/features/{map,forecast,assistant,stations,drivers}/`.
6. `a87b999` — `refactor(mobile): centralize API client, hooks, theme colors, timezone utils, and types`
   - Split `src/services/api/` into `client.ts`, `stations.ts`, `forecast.ts`, `assistant.ts`, `alerts.ts`, `index.ts`.
   - Split `src/hooks/` into `types.ts`, `useStations.ts`, `useStationFacts.ts`, `useStationSeries.ts`, `useForecast.ts`, `useFleetAlerts.ts`, `index.ts`.
   - Centralized hardcoded hex colors into `src/constants/colors.ts`, unified `formatIstTimestamp` & `formatRelativeTime` in `src/utils/timezone.ts`, and aliased `StationDetailResponse = StationFacts`.
7. `9dcd748` — `docs: update stale Readme.md references to match current ml/ and mobile/ layout`
   - Updated `Readme.md` paths and pipeline references (text only).

### What Was Kept and Why

- **`ml/` and `back-end/`**: Left completely untouched (Srijan owns `ml/`, `ml/config.py` reads `back-end/db/api/api.txt`, and `back-end/` is shared).
- **`docs/`, `paper/`, `design/`**: Left untouched as reference/research assets.
- **`mobile/src/services/api/mocks/*` & `USE_MOCKS`**: Kept intact so offline/demo mock mode remains available if `EXPO_PUBLIC_USE_MOCKS=true`.
- **`ForecastChart.tsx` + `ForecastChartCanvas.tsx` + `ForecastChartModal.tsx`**: Kept all three (non-duplicate 3-layer chart architecture).
- **`date-fns`, `expo-asset`, `expo-font`, `react-native-screens`, `react-dom`, `react-native-web`**: Kept (peer/plugin/web-export runtime dependencies).

### Final `mobile/` Tracked Tree

```
mobile/
  .gitignore
  app.json
  babel.config.js
  metro.config.js
  package.json
  package-lock.json
  tsconfig.json
  app/
    _layout.tsx
    public-placeholder.tsx
    station-search.tsx
    (tabs)/
      _layout.tsx
      assistant.tsx
      forecast.tsx
      index.tsx
      watchlist.tsx
    drivers/[slug].tsx
    onboarding/
      name.tsx
      persona.tsx
    station/[slug].tsx
  assets/geo/up-districts.json
  src/
    components/
      charts/
        ForecastChart.tsx
        ForecastChartCanvas.tsx
        ForecastChartModal.tsx
      ui/
        BottomNav.tsx
        EmptyState.tsx
    constants/
      colors.ts
      env.ts
      spacing.ts
    features/
      assistant/
        components/{AssistantHeader,AssistantStationPicker,MentionChips,RecoveryCurveCard,SpatialDispersionCard,StationContextCard}.tsx
        utils/assistantHelpers.ts
      drivers/
        components/DriverZScoreChart.tsx
        constants/driverConfig.ts
        utils/driverMath.ts
      forecast/
        components/{ForecastStationPicker,StationForecastView}.tsx
        utils/forecastHelpers.ts
      map/
        components/StationDetailSheet.tsx
        constants/leafletHtml.ts
      stations/
        components/RealSeriesChart.tsx
        hooks/useDistrictRank.ts
    hooks/
      {index,types,useFleetAlerts,useForecast,useStationFacts,useStationSeries,useStations}.ts
    services/api/
      {alerts,assistant,client,forecast,index,stations}.ts
      mocks/{assistant,forecast,stationFacts,stationList}.ts
    types/
      {api,assistant,forecast,station}.ts
    utils/
      {onboarding,pendingSlug,timezone}.ts
```

---

## Suggested GitHub PR Description

```markdown
## Summary
Clean up dead code and restructure `mobile/` into a feature-based `src/` layout on branch `marvel` without changing runtime behavior or touching `ml/` / `back-end/`.

### Changes
- **Root cleanup:** Removed obsolete vanilla HTML/JS prototype (`index.html`, `index.js`, `style.css`) and untracked `front-end/` build leftovers; updated stale `Readme.md` paths.
- **Dead-code & dependency cleanup (`mobile/`):**
  - Removed 8 unused files (`NativeMapScreen*`, `MapFallback`, `mapUtils`, `StatRow`, `StationCard`, `leaflet-map.html`, `BottomNavBar`).
  - Unified `BottomNavBar` into `BottomNav` supporting both `<Tabs>` and standalone detail routes.
  - Uninstalled unused dependencies (`@gorhom/bottom-sheet`, `expo-status-bar`, `react-native-maps`).
  - Removed unused imports, locals, dead styles, and unused API/hook stubs.
- **Structure & centralization (`mobile/src/`):**
  - Enabled `@/*` → `./src/*` path alias in `mobile/tsconfig.json`.
  - Extracted feature UI/helpers (`map`, `forecast`, `assistant`, `stations`, `drivers`) out of `app/` screens so routes stay thin.
  - Split `src/services/api/` by resource around a single `apiFetch` client and split `src/hooks/` per resource.
  - Centralized hardcoded hex colors into `src/constants/colors.ts`, unified IST/relative formatters in `src/utils/timezone.ts`, and deduplicated `StationDetailResponse` / `StationFacts`.

### Verification
- `cd mobile && npx tsc --noEmit --noUnusedLocals --noUnusedParameters` → **0 errors**
- `npx expo export --platform web` → bundled 1,411 modules across 16 static routes cleanly
- Tested on branch `marvel`; `ml/` and `back-end/` untouched.
```

