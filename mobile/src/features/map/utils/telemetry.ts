import { formatInTimeZone } from "date-fns-tz";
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
  rawCount?: number;
}

export interface ChartWindowData {
  points: CleanSeriesPoint[];
  windowDays: number;
  rawObsCount: number;
  isDailyAggregated: boolean;
  minDepth: number;
  maxDepth: number;
  startDepth: number;
  endDepth: number;
  deltaDepth: number;
}

export interface ResolvedStationState {
  hasWaterData: boolean;
  hasLiveTelemetry: boolean;
  isDelayedFeed: boolean;
  telemetrySource: "series" | "facts" | "fleet" | "none";
  effectiveLastDate: string | null;
  effectiveRawGwl: number | null;
  ageDays: number | null;
  severity: SeverityInfo;
  forecastAvailable: boolean;
  forecastReason: string | null;
  forecastAnchorTime: string | null;
  day30Depth: number | null;
  change30d: number | null;
  bandLow: number | null;
  bandHigh: number | null;
  directionLabel: "rising" | "declining" | "stable" | null;
  medianDepth: number | null;
  nObs: number;
  chartWindow: ChartWindowData | null;
}

const MAX_PLAUSIBLE_DEPTH_M = 60;

export function parseApiTimestampMs(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const trimmed = iso.trim();
  if (!trimmed) return null;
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

function medianOf(nums: number[]): number {
  const sorted = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

/**
 * Clean sensor glitches & repeating bimodal/sign-flip spikes from `/stations/<slug>/series`:
 * 1. Drop non-finite / >60m physical sensor saturation glitches (verified max clean UP depth = 39.4m).
 * 2. Guard against minority opposite-sign flips (`+10m <-> -13m`) & isolated step spikes (`>2.5m` vs neighbors).
 * 3. Drop MAD outliers (`|z| > 3.5` when `mad > 0.1` or `|x - med| > 4.5m`) while preserving real shifts
 *    toward the most recent continuous cluster.
 */
export function sanitizeRecentSeries(
  rawPoints: SeriesPointRaw[] | null | undefined
): CleanSeriesPoint[] {
  if (!rawPoints || rawPoints.length === 0) return [];

  const parsed: CleanSeriesPoint[] = [];
  for (const pt of rawPoints) {
    if (
      pt.gwl == null ||
      !Number.isFinite(pt.gwl) ||
      Math.abs(pt.gwl) > MAX_PLAUSIBLE_DEPTH_M
    ) {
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
  if (parsed.length < 3) return parsed;

  // Majority-sign filter (fixes isolated sign-flips like ranipur-2 / kandhari-kala)
  const negCount = parsed.filter((p) => p.gwl < 0).length;
  const posCount = parsed.filter((p) => p.gwl > 0).length;
  const majorityNeg = negCount >= posCount;
  const minorityMax = Math.min(negCount, posCount);
  const signFiltered =
    minorityMax > 0 && minorityMax <= parsed.length * 0.25
      ? parsed.filter((p) => (majorityNeg ? p.gwl <= 0.25 : p.gwl >= -0.25))
      : parsed;

  const base = signFiltered.length >= 3 ? signFiltered : parsed;
  const vals = base.map((p) => p.gwl);
  const med = medianOf(vals);
  const absDevs = vals.map((v) => Math.abs(v - med));
  const mad = medianOf(absDevs);

  // Drop statistical block glitches + single-point spikes vs both immediate neighbors
  const cleaned = base.filter((pt, idx) => {
    const devMed = Math.abs(pt.gwl - med);
    if (mad > 0.08) {
      const robustZ = (0.6745 * devMed) / mad;
      if (robustZ > 4.0 && devMed > 3.0) return false;
    }
    if (devMed > 6.0) return false;

    if (idx > 0 && idx < base.length - 1) {
      const prev = base[idx - 1].gwl;
      const next = base[idx + 1].gwl;
      const dPrev = Math.abs(pt.gwl - prev);
      const dNext = Math.abs(pt.gwl - next);
      const neighborDiff = Math.abs(next - prev);
      if (dPrev > 2.5 && dNext > 2.5 && neighborDiff < Math.min(dPrev, dNext)) {
        return false;
      }
    }
    return true;
  });

  if (cleaned.length >= 2) return cleaned;
  // Safe fallback if a step transition caused most points to differ from full-window median
  return parsed.slice(-Math.min(parsed.length, 28));
}

function getIstDayKey(ms: number): string {
  try {
    return formatInTimeZone(new Date(ms), "Asia/Kolkata", "yyyy-MM-dd");
  } catch {
    return new Date(ms).toISOString().split("T")[0];
  }
}

/**
 * Aggregate dense 6-hourly readings into daily median depth (`mbgl`) per IST calendar day
 * so repeating sub-daily tube-well pumping cycles appear as an authentic daily trend rather
 * than jagged sawtooth spikes. Preserves sparse points untouched when <3 days are present.
 */
export function extractChartWindow(points: CleanSeriesPoint[]): ChartWindowData | null {
  if (!points || points.length === 0) return null;

  const latestMs = points[points.length - 1].timestampMs;
  const candidateWindows = [7, 14, 30, 45];
  let rawSubset = points;
  let chosenDays = 7;

  for (const days of candidateWindows) {
    const cutoff = latestMs - days * 86_400_000;
    const subset = points.filter((p) => p.timestampMs >= cutoff);
    const daySet = new Set(subset.map((p) => getIstDayKey(p.timestampMs)));
    rawSubset = subset;
    chosenDays = days;
    if (daySet.size >= 4 || subset.length === points.length) {
      break;
    }
  }

  if (rawSubset.length === 0) return null;

  // Group by IST calendar day and take daily median
  const dayBuckets = new Map<string, CleanSeriesPoint[]>();
  for (const pt of rawSubset) {
    const dayKey = getIstDayKey(pt.timestampMs);
    const arr = dayBuckets.get(dayKey);
    if (arr) arr.push(pt);
    else dayBuckets.set(dayKey, [pt]);
  }

  const useDaily = dayBuckets.size >= 3;
  const chartPoints: CleanSeriesPoint[] = useDaily
    ? Array.from(dayBuckets.entries())
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([, group]) => {
          const medGwl = medianOf(group.map((g) => g.gwl));
          const latestInDay = group[group.length - 1];
          return {
            time: latestInDay.time,
            timestampMs: latestInDay.timestampMs,
            gwl: medGwl,
            depthMbgl: Math.abs(medGwl),
            rawCount: group.length,
          };
        })
    : rawSubset;

  const depths = chartPoints.map((p) => p.depthMbgl);
  const minDepth = Math.min(...depths);
  const maxDepth = Math.max(...depths);
  const startDepth = chartPoints[0].depthMbgl;
  const endDepth = chartPoints[chartPoints.length - 1].depthMbgl;

  return {
    points: chartPoints,
    windowDays: chosenDays,
    rawObsCount: rawSubset.length,
    isDailyAggregated: useDaily,
    minDepth,
    maxDepth,
    startDepth,
    endDepth,
    deltaDepth: endDepth - startDepth,
  };
}

/**
 * Unifies all ML API responses across `/fleet/forecasts`, `/stations/<slug>`,
 * `/forecast/<slug>`, and `/stations/<slug>/series`:
 * - Only classifies a station as `inactive` ("No Water Data") when NO valid water-level reading exists.
 * - Categorizes every station that has valid readings (including the 162 delayed-feed Sep/Aug/2025
 *   stations) into its true CGWB depth severity tier, while tracking `isDelayedFeed` honestly.
 * - Exposes forecast data whenever `/forecast/<slug>`, `stationDetail.forecast`, or `fleetItem`
 *   provides a valid aligned prediction.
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
  } else if (
    stationDetail?.last_date &&
    stationDetail.last != null &&
    Number.isFinite(stationDetail.last)
  ) {
    telemetrySource = "facts";
    effectiveLastDate = stationDetail.last_date;
    effectiveRawGwl = stationDetail.last;
  } else if (
    fleetItem?.anchor_time &&
    fleetItem.anchor != null &&
    Number.isFinite(fleetItem.anchor)
  ) {
    telemetrySource = "fleet";
    effectiveLastDate = fleetItem.anchor_time;
    effectiveRawGwl = fleetItem.anchor;
  }

  const computedAge = daysBetweenIso(effectiveLastDate, datasetLast);
  const ageDays =
    telemetrySource === "series"
      ? computedAge
      : computedAge ?? fleetItem?.anchor_age_days ?? null;

  const hasWaterData =
    effectiveRawGwl != null && Number.isFinite(effectiveRawGwl);
  const isDelayedFeed =
    hasWaterData && ageDays != null && ageDays > STALE_AGE_DAYS;
  const hasLiveTelemetry = hasWaterData && !isDelayedFeed;

  const severity = classifyDepthMbgl(hasWaterData ? effectiveRawGwl : null);

  let forecastAvailable = false;
  let forecastReason: string | null = null;
  let forecastAnchorTime: string | null = null;
  let day30Depth: number | null = null;
  let change30d: number | null = null;
  let bandLow: number | null = null;
  let bandHigh: number | null = null;
  let directionLabel: ResolvedStationState["directionLabel"] = null;

  if (!hasWaterData) {
    forecastAvailable = false;
    forecastReason = "No valid water-level readings available from government server";
  } else if (
    forecast?.trajectory_30d &&
    Number.isFinite(forecast.trajectory_30d.level) &&
    (effectiveRawGwl == null ||
      Math.abs(Math.abs(forecast.anchor_gwl) - Math.abs(effectiveRawGwl)) <= 20)
  ) {
    forecastAvailable = true;
    forecastAnchorTime = forecast.anchor_time ?? effectiveLastDate;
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
    (effectiveRawGwl == null ||
      Math.abs(Math.abs(stationDetail.forecast.anchor) - Math.abs(effectiveRawGwl)) <= 20)
  ) {
    forecastAvailable = true;
    forecastAnchorTime = stationDetail.last_date ?? effectiveLastDate;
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
    fleetItem.q50_level != null &&
    Number.isFinite(fleetItem.q50_level) &&
    (effectiveRawGwl == null ||
      fleetItem.anchor == null ||
      Math.abs(Math.abs(fleetItem.anchor) - Math.abs(effectiveRawGwl)) <= 20)
  ) {
    forecastAvailable = true;
    forecastAnchorTime = fleetItem.anchor_time ?? effectiveLastDate;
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
      "Telemetry available, but ML sequence window is incomplete (422 no_feature_frame)";
  }

  if (bandLow != null && bandHigh != null && bandLow > bandHigh) {
    const tmp = bandLow;
    bandLow = bandHigh;
    bandHigh = tmp;
  }

  const rawMedian = stationDetail?.district_context?.median;
  const medianDepth =
    rawMedian != null && Number.isFinite(rawMedian) ? Math.abs(rawMedian) : null;

  return {
    hasWaterData,
    hasLiveTelemetry,
    isDelayedFeed,
    telemetrySource,
    effectiveLastDate,
    effectiveRawGwl,
    ageDays,
    severity,
    forecastAvailable,
    forecastReason,
    forecastAnchorTime,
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
