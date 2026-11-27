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
  change_30d_m: number;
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
