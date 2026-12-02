import type { StationFacts } from "./station";

// Real ML service response: GET /stations
export interface MlStationListItem {
  district: string;
  last_ts: string; // "2026-09-09 18:00:00" (space-separated)
  slug: string;
  station: string;
  latitude: number | null;
  longitude: number | null;
}

export interface MlStationListResponse {
  count: number;
  stations: MlStationListItem[];
}

// GET /stations/<slug> — unified with StationFacts contract
export type StationDetailResponse = StationFacts;

// GET /stations/<slug>/series — 6h GWL + driver time series
export interface StationSeriesResponse {
  slug: string;
  station: string;
  district: string;
  granularity: "6h";
  drivers: string[];
  driver_labels: Record<string, string>;
  from: string | null;
  to: string | null;
  downsampled: boolean;
  count: number;
  points: Array<{
    time: string;
    gwl: number | null;
    rain: number | null;
    temp: number | null;
    river_level: number | null;
    humidity: number | null;
    solar: number | null;
    wind_speed: number | null;
    pressure: number | null;
    canal_level: number | null;
  }>;
}

// GET /fleet/alerts — fleet-wide alert list
export interface FleetAlertItem {
  station: string;
  slug: string;
  district: string;
  zone: string;
  change_30d_m: number | null;
  band_half_m: number | null;
  reason: string;
}

export interface FleetAlertsResponse {
  count: number;
  generated_at: string;
  counts: {
    alert: number;
    danger: number;
    safe: number;
    unknown: number;
  };
  alerts: FleetAlertItem[];
}

// GET /fleet/forecasts — fleet-wide latest anchor, freshness & 30d forecast
export interface FleetForecastItem {
  slug: string | null;
  station: string;
  district: string;
  anchor: number | null;
  anchor_time: string | null;
  anchor_age_days: number | null;
  anchor_valid: boolean;
  q50_level: number | null;
  q05_level: number | null;
  q95_level: number | null;
  change_30d_m: number | null;
  band_half_m: number | null;
  plausible: boolean;
  category: string;
}

export interface FleetForecastsResponse {
  generated_at: string;
  count: number;
  forecasts: FleetForecastItem[];
}

// GET /health — ML service & dataset freshness metadata
export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  stations: number;
  dataset_last: string | null;
  forecast_backend: string;
  forecast_degraded: boolean;
  ollama?: {
    server: boolean;
    model: string;
    error: string | null;
  };
}
