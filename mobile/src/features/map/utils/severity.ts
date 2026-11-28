import { colors } from "@/constants/colors";
import type { FleetForecastItem } from "@/types/api";

export type SeverityTier =
  | "very_good"
  | "good"
  | "moderate"
  | "low"
  | "very_low"
  | "inactive";

export interface SeverityInfo {
  tier: SeverityTier;
  label: string;
  shortLabel: string;
  rangeLabel: string;
  description: string;
  color: string;
  bgColor: string;
  borderColor: string;
  textColor: string;
  isInactive: boolean;
}

/** Stations whose last gov telemetry reading is older than 45 days are treated as inactive/stale. */
export const STALE_AGE_DAYS = 45;

export const SEVERITY_META: Record<SeverityTier, SeverityInfo> = {
  very_good: {
    tier: "very_good",
    label: "Very Good",
    shortLabel: "Very Good",
    rangeLabel: "0–2 mbgl",
    description: "Shallow water table (CGWB optimal zone)",
    color: colors.severityVeryGood,
    bgColor: colors.severityVeryGoodBg,
    borderColor: colors.severityVeryGoodBorder,
    textColor: colors.severityVeryGoodText,
    isInactive: false,
  },
  good: {
    tier: "good",
    label: "Good",
    shortLabel: "Good",
    rangeLabel: "2–5 mbgl",
    description: "Healthy groundwater depth",
    color: colors.severityGood,
    bgColor: colors.severityGoodBg,
    borderColor: colors.severityGoodBorder,
    textColor: colors.severityGoodText,
    isInactive: false,
  },
  moderate: {
    tier: "moderate",
    label: "Moderate",
    shortLabel: "Moderate",
    rangeLabel: "5–10 mbgl",
    description: "Moderate depth — watch seasonal extraction",
    color: colors.severityModerate,
    bgColor: colors.severityModerateBg,
    borderColor: colors.severityModerateBorder,
    textColor: colors.severityModerateText,
    isInactive: false,
  },
  low: {
    tier: "low",
    label: "Low",
    shortLabel: "Low",
    rangeLabel: "10–20 mbgl",
    description: "Deep water table — stressed aquifer zone",
    color: colors.severityLow,
    bgColor: colors.severityLowBg,
    borderColor: colors.severityLowBorder,
    textColor: colors.severityLowText,
    isInactive: false,
  },
  very_low: {
    tier: "very_low",
    label: "Very Low",
    shortLabel: "Very Low",
    rangeLabel: ">20 mbgl",
    description: "Critical depletion depth (>20m below ground)",
    color: colors.severityVeryLow,
    bgColor: colors.severityVeryLowBg,
    borderColor: colors.severityVeryLowBorder,
    textColor: colors.severityVeryLowText,
    isInactive: false,
  },
  inactive: {
    tier: "inactive",
    label: "No Live Data",
    shortLabel: "Offline",
    rangeLabel: "Outdated",
    description: "Government telemetry not updated recently",
    color: colors.severityInactive,
    bgColor: colors.severityInactiveBg,
    borderColor: colors.severityInactiveBorder,
    textColor: colors.severityInactiveText,
    isInactive: true,
  },
};

export const SEVERITY_FILTER_ORDER: SeverityTier[] = [
  "very_good",
  "good",
  "moderate",
  "low",
  "very_low",
  "inactive",
];

/**
 * Classify a station's Indian CGWB groundwater depth severity from a depth reading.
 * Magnitude (Math.abs) is used because telemetry mixes negative (-mbgl) and positive (mbgl) conventions.
 */
export function classifyDepthMbgl(rawLevel: number | null | undefined): SeverityInfo {
  if (rawLevel == null || !Number.isFinite(rawLevel)) {
    return SEVERITY_META.inactive;
  }
  const depth = Math.abs(rawLevel);
  if (depth < 2) return SEVERITY_META.very_good;
  if (depth < 5) return SEVERITY_META.good;
  if (depth < 10) return SEVERITY_META.moderate;
  if (depth < 20) return SEVERITY_META.low;
  return SEVERITY_META.very_low;
}

/**
 * Determine if a station's fleet forecast record is stale/unreliable/missing live data.
 */
export function isFleetItemInactive(item: FleetForecastItem | undefined): boolean {
  if (!item) return true;
  if (!item.anchor_valid || item.anchor == null || !Number.isFinite(item.anchor)) return true;
  if (item.category === "unreliable") return true;
  if (item.anchor_age_days != null && item.anchor_age_days > STALE_AGE_DAYS) return true;
  return false;
}

/**
 * Classify a station for map rendering from its fleet forecast entry.
 */
export function classifyFleetStation(item: FleetForecastItem | undefined): SeverityInfo {
  if (isFleetItemInactive(item)) {
    return SEVERITY_META.inactive;
  }
  return classifyDepthMbgl(item!.anchor);
}

/**
 * Check if a station detail response (`GET /stations/<slug>`) represents an outdated / dead gov station.
 */
export function isDetailStationInactive(
  lastDate: string | null | undefined,
  forecastPlausible: boolean | null | undefined,
  hasForecast: boolean,
  referenceIso?: string | null,
  fleetItem?: FleetForecastItem
): { inactive: boolean; ageDays: number | null } {
  if (fleetItem && isFleetItemInactive(fleetItem)) {
    return { inactive: true, ageDays: fleetItem.anchor_age_days };
  }

  let ageDays: number | null = fleetItem?.anchor_age_days ?? null;
  if (ageDays == null && lastDate) {
    const refMs = referenceIso ? new Date(referenceIso.replace(" ", "T")).getTime() : Date.now();
    const lastMs = new Date(lastDate.replace(" ", "T")).getTime();
    if (!Number.isNaN(refMs) && !Number.isNaN(lastMs)) {
      ageDays = Math.max(0, Math.round((refMs - lastMs) / 86_400_000));
    }
  }

  const staleByDate = ageDays != null && ageDays > STALE_AGE_DAYS;
  const badForecast = !hasForecast || forecastPlausible === false;
  return {
    inactive: staleByDate || badForecast,
    ageDays,
  };
}
