import type {
  FleetForecastItem,
  StationDetailResponse,
  StationSeriesResponse,
} from "@/types/api";
import type { ForecastResponse } from "@/types/forecast";
import { STALE_AGE_DAYS, classifyDepthMbgl, type SeverityInfo } from "./severity";

export type SeriesPointRaw = StationSeriesResponse["points"][number];

export interface CleanSeriesPoint {
  time: string;
  timestampMs: number;
  gwl: number;
  depthMbgl: number;
}

export interface ChartWindowData {
  points: CleanSeriesPoint[];
  windowDays: number;
  minDepth: number;
  maxDepth: number;
  startDepth: number;
  endDepth: number;
  deltaDepth: number;
}

export interface ResolvedStationState {
  hasLiveTelemetry: boolean;
  telemetrySource: "series" | "facts" | "fleet" | "none";
  effectiveLastDate: string | null;
  effectiveRawGwl: number | null;
  ageDays: number | null;
  severity: SeverityInfo;
  forecastAvailable: boolean;
  staleForecastPresent: boolean;
  forecastReason: string | null;
  day30Depth: number | null;
  change30d: number | null;
  bandLow: number | null;
  bandHigh: number | null;
  directionLabel: "rising" | "declining" | "stable" | null;
  medianDepth: number | null;
  nObs: number;
  chartWindow: ChartWindowData | null;
}

export function parseApiTimestampMs(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const trimmed = iso.trim();
  if (!trimmed) return null;
  // Treat naive timestamps consistently as UTC if no offset/Z is specified
  const withT = trimmed.includes("T") ? trimmed : trimmed.replace(" ", "T");
  const hasTz = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(withT);
  const normalized = /^\d{4}-\d{2}-\d{2}$/.test(withT)
    ? `${withT}T00:00:00Z`
    : hasTz
    ? withT
    : `${withT}Z`;
  const ms = new Date(normalized).getTime();
  return Number.isNaN(ms) ? null : ms;
}

export function daysBetweenIso(
  olderIso: string | null | undefined,
  newerIso: string | null | undefined
): number | null {
  const olderMs = parseApiTimestampMs(olderIso);
  if (olderMs == null) return null;
  const newerMs = parseApiTimestampMs(newerIso) ?? Date.now();
  return Math.max(0, Math.round((newerMs - olderMs) / 86_400_000));
}

/**
 * Filter non-null finite GWL points from `/stations/<slug>/series` and guard against
 * single-point sensor glitches without dropping genuine seasonal/datum shifts.
 */
export function sanitizeRecentSeries(
  rawPoints: SeriesPointRaw[] | null | undefined
): CleanSeriesPoint[] {
  if (!rawPoints || rawPoints.length === 0) return [];

  const parsed: CleanSeriesPoint[] = [];
  for (const pt of rawPoints) {
    if (pt.gwl == null || !Number.isFinite(pt.gwl) || Math.abs(pt.gwl) > 250) {
      continue;
    }
    const ms = parseApiTimestampMs(pt.time);
    if (ms == null) continue;
    parsed.push({
      time: pt.time,
      timestampMs: ms,
      gwl: pt.gwl,
      depthMbgl: Math.abs(pt.gwl),
    });
  }

  parsed.sort((a, b) => a.timestampMs - b.timestampMs);
  if (parsed.length < 4) return parsed;

  const sortedVals = [...parsed].map((p) => p.gwl).sort((a, b) => a - b);
  const mid = Math.floor(sortedVals.length / 2);
  const median =
    sortedVals.length % 2 === 0
      ? (sortedVals[mid - 1] + sortedVals[mid]) / 2
      : sortedVals[mid];

  return parsed.filter((pt, idx) => {
    const devMed = Math.abs(pt.gwl - median);
    if (devMed <= 20) return true;
    const prev = idx > 0 ? parsed[idx - 1].gwl : pt.gwl;
    const next = idx < parsed.length - 1 ? parsed[idx + 1].gwl : pt.gwl;
    const isolatedJump = Math.abs(pt.gwl - prev) > 12 && Math.abs(pt.gwl - next) > 12;
    return !isolatedJump;
  });
}

/**
 * Slice the last 7 days of real observations relative to the station's own latest valid
 * reading. If sparse (<4 readings in 7d), auto-expand to 14/30/45 days without inventing data.
 */
export function extractChartWindow(points: CleanSeriesPoint[]): ChartWindowData | null {
  if (!points || points.length === 0) return null;

  const latestMs = points[points.length - 1].timestampMs;
  const candidateWindows = [7, 14, 30, 45];
  let chosen = points;
  let chosenDays = 7;

  for (const days of candidateWindows) {
    const cutoff = latestMs - days * 86_400_000;
    const subset = points.filter((p) => p.timestampMs >= cutoff);
    chosen = subset;
    chosenDays = days;
    if (subset.length >= 4 || subset.length === points.length) {
      break;
    }
  }

  if (chosen.length === 0) return null;
  const depths = chosen.map((p) => p.depthMbgl);
  const minDepth = Math.min(...depths);
  const maxDepth = Math.max(...depths);
  const startDepth = chosen[0].depthMbgl;
  const endDepth = chosen[chosen.length - 1].depthMbgl;

  return {
    points: chosen,
    windowDays: chosenDays,
    minDepth,
    maxDepth,
    startDepth,
    endDepth,
    deltaDepth: endDepth - startDepth,
  };
}

/**
 * Unifies all ML API discrepancies across `/fleet/forecasts`, `/stations/<slug>`,
 * `/forecast/<slug>`, and `/stations/<slug>/series`:
 * - Handles stations with live telemetry that lack an ML forecast (`422 no_feature_frame`)
 * - Handles stations that resumed reporting after the Nov-1 fleet scan snapshot
 * - Handles stations where `_clean_series` picked an old 2025 datum over recent 2026 readings
 * - Blocks stale past-anchored forecasts when government telemetry has actually stopped
 */
export function resolveStationSheetState(params: {
  fleetItem?: FleetForecastItem;
  stationDetail: StationDetailResponse | null;
  forecast: ForecastResponse | null;
  recentSeries: SeriesPointRaw[] | null;
  datasetLast?: string | null;
}): ResolvedStationState {
  const { fleetItem, stationDetail, forecast, recentSeries, datasetLast } = params;

  const cleanSeries = sanitizeRecentSeries(recentSeries);
  const latestSeriesPt = cleanSeries.length > 0 ? cleanSeries[cleanSeries.length - 1] : null;
  const chartWindow = extractChartWindow(cleanSeries);

  let telemetrySource: ResolvedStationState["telemetrySource"] = "none";
  let effectiveLastDate: string | null = null;
  let effectiveRawGwl: number | null = null;

  if (latestSeriesPt) {
    telemetrySource = "series";
    effectiveLastDate = latestSeriesPt.time;
    effectiveRawGwl = latestSeriesPt.gwl;
  } else if (stationDetail?.last_date && stationDetail.last != null && Number.isFinite(stationDetail.last)) {
    telemetrySource = "facts";
    effectiveLastDate = stationDetail.last_date;
    effectiveRawGwl = stationDetail.last;
  } else if (fleetItem?.anchor_time && fleetItem.anchor != null && Number.isFinite(fleetItem.anchor)) {
    telemetrySource = "fleet";
    effectiveLastDate = fleetItem.anchor_time;
    effectiveRawGwl = fleetItem.anchor;
  }

  const computedAge = daysBetweenIso(effectiveLastDate, datasetLast);
  const ageDays =
    telemetrySource === "series"
      ? computedAge
      : computedAge ?? fleetItem?.anchor_age_days ?? null;

  // Live telemetry check: authoritative when recent 45d series fetch succeeded
  const seriesChecked = recentSeries !== null;
  const hasLiveTelemetry = seriesChecked
    ? cleanSeries.length > 0 && (ageDays == null || ageDays <= STALE_AGE_DAYS)
    : effectiveLastDate != null &&
      effectiveRawGwl != null &&
      (ageDays == null || ageDays <= STALE_AGE_DAYS) &&
      !(fleetItem && fleetItem.category === "unreliable");

  const severity = hasLiveTelemetry
    ? classifyDepthMbgl(effectiveRawGwl)
    : classifyDepthMbgl(null);

  const anyForecastPayloadPresent = Boolean(
    forecast?.trajectory_30d ||
      stationDetail?.forecast ||
      (fleetItem && fleetItem.q50_level != null)
  );

  // Only expose a 30-day forecast when telemetry is genuinely live and forecast aligns with it
  let forecastAvailable = false;
  let forecastReason: string | null = null;
  let day30Depth: number | null = null;
  let change30d: number | null = null;
  let bandLow: number | null = null;
  let bandHigh: number | null = null;
  let directionLabel: ResolvedStationState["directionLabel"] = null;

  if (!hasLiveTelemetry) {
    forecastAvailable = false;
    forecastReason = anyForecastPayloadPresent
      ? "Historical model run paused — live gov telemetry stopped updating"
      : "Forecast paused until fresh government telemetry resumes";
  } else {
    // 1. Prefer live `/forecast/<slug>` trajectory when fresh and aligned
    const trajAgeVsLatest =
      forecast?.anchor_time && effectiveLastDate
        ? daysBetweenIso(forecast.anchor_time, effectiveLastDate)
        : null;
    const trajAnchorDiff =
      forecast?.anchor_gwl != null && effectiveRawGwl != null
        ? Math.abs(forecast.anchor_gwl - effectiveRawGwl)
        : 0;

    if (
      forecast?.trajectory_30d &&
      Number.isFinite(forecast.trajectory_30d.level) &&
      (trajAgeVsLatest == null || trajAgeVsLatest <= STALE_AGE_DAYS) &&
      trajAnchorDiff <= 15
    ) {
      forecastAvailable = true;
      day30Depth = Math.abs(forecast.trajectory_30d.level);
      change30d = forecast.trajectory_30d.change;
      bandLow = Number.isFinite(forecast.trajectory_30d.q05)
        ? Math.abs(forecast.trajectory_30d.q05)
        : null;
      bandHigh = Number.isFinite(forecast.trajectory_30d.q95)
        ? Math.abs(forecast.trajectory_30d.q95)
        : null;
      const rawDir = forecast.direction?.label?.toLowerCase();
      directionLabel =
        rawDir === "rising"
          ? "rising"
          : rawDir === "declining"
          ? "declining"
          : "stable";
    } else if (
      stationDetail?.forecast &&
      stationDetail.forecast.plausible !== false &&
      Number.isFinite(stationDetail.forecast.day30_pred) &&
      (stationDetail.last_date == null ||
        effectiveLastDate == null ||
        (daysBetweenIso(stationDetail.last_date, effectiveLastDate) ?? 0) <= STALE_AGE_DAYS) &&
      (effectiveRawGwl == null ||
        Math.abs(stationDetail.forecast.anchor - effectiveRawGwl) <= 15)
    ) {
      forecastAvailable = true;
      day30Depth = Math.abs(stationDetail.forecast.day30_pred);
      change30d = stationDetail.forecast.change_30d_pred;
      bandLow =
        stationDetail.forecast.q05_level != null &&
        Number.isFinite(stationDetail.forecast.q05_level)
          ? Math.abs(stationDetail.forecast.q05_level)
          : null;
      bandHigh =
        stationDetail.forecast.q95_level != null &&
        Number.isFinite(stationDetail.forecast.q95_level)
          ? Math.abs(stationDetail.forecast.q95_level)
          : null;
      directionLabel =
        change30d >= 0.15 ? "rising" : change30d <= -0.15 ? "declining" : "stable";
    } else if (
      fleetItem &&
      fleetItem.plausible &&
      fleetItem.category !== "unreliable" &&
      fleetItem.q50_level != null &&
      Number.isFinite(fleetItem.q50_level) &&
      (daysBetweenIso(fleetItem.anchor_time, effectiveLastDate) ?? 0) <= STALE_AGE_DAYS &&
      (effectiveRawGwl == null ||
        fleetItem.anchor == null ||
        Math.abs(fleetItem.anchor - effectiveRawGwl) <= 15)
    ) {
      forecastAvailable = true;
      day30Depth = Math.abs(fleetItem.q50_level);
      change30d = fleetItem.change_30d_m ?? 0;
      bandLow =
        fleetItem.q05_level != null && Number.isFinite(fleetItem.q05_level)
          ? Math.abs(fleetItem.q05_level)
          : null;
      bandHigh =
        fleetItem.q95_level != null && Number.isFinite(fleetItem.q95_level)
          ? Math.abs(fleetItem.q95_level)
          : null;
      directionLabel =
        (change30d ?? 0) >= 0.15
          ? "rising"
          : (change30d ?? 0) <= -0.15
          ? "declining"
          : "stable";
    } else {
      forecastAvailable = false;
      forecastReason =
        "Telemetry is live, but ML feature sequence or datum shift prevents a 30-day forecast";
    }
  }

  // Ensure lower <= upper visually when depths are unsigned magnitudes
  if (bandLow != null && bandHigh != null && bandLow > bandHigh) {
    const tmp = bandLow;
    bandLow = bandHigh;
    bandHigh = tmp;
  }

  const rawMedian = stationDetail?.district_context?.median;
  const medianDepth =
    rawMedian != null && Number.isFinite(rawMedian) ? Math.abs(rawMedian) : null;

  return {
    hasLiveTelemetry,
    telemetrySource,
    effectiveLastDate,
    effectiveRawGwl,
    ageDays,
    severity,
    forecastAvailable,
    staleForecastPresent: !hasLiveTelemetry && anyForecastPayloadPresent,
    forecastReason,
    day30Depth,
    change30d,
    bandLow,
    bandHigh,
    directionLabel,
    medianDepth,
    nObs: stationDetail?.n_obs ?? cleanSeries.length,
    chartWindow,
  };
}
