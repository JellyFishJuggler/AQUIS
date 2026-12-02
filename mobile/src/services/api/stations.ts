import { USE_MOCKS } from "@/constants/env";
import type { StationRow, StationListItem } from "@/types/station";
import type {
  MlStationListResponse,
  StationDetailResponse,
  StationSeriesResponse,
} from "@/types/api";
import { apiFetch } from "./client";
import { mockStationRows } from "./mocks/stationList";
import { getMockStationFacts } from "./mocks/stationFacts";

function mapStationRow(row: StationRow): StationListItem {
  return {
    id: row.id,
    station: row.station_name,
    district: row.district,
    slug: null,
    lat: row.latitude,
    lon: row.longitude,
    last_ts: row.last_observed_at?.replace(" ", "T"),
    external_station_id: row.external_station_id,
  };
}

export async function fetchStationList(): Promise<StationListItem[]> {
  if (USE_MOCKS) return mockStationRows.map(mapStationRow);
  const res = await apiFetch<MlStationListResponse>("/stations?limit=2000");
  return res.stations.map((s) => ({
    id: 0,
    station: s.station,
    district: s.district,
    slug: s.slug,
    lat: s.latitude ?? 0,
    lon: s.longitude ?? 0,
    last_ts: s.last_ts?.replace(" ", "T"),
    external_station_id: s.slug,
  }));
}

export async function fetchStationFacts(
  idOrSlug: number | string
): Promise<StationDetailResponse> {
  if (USE_MOCKS) {
    return getMockStationFacts(Number(idOrSlug)) as unknown as StationDetailResponse;
  }
  return apiFetch<StationDetailResponse>(`/stations/${idOrSlug}`);
}

export async function fetchStationSeries(
  slug: string,
  opts?: { drivers?: string[]; from?: string; to?: string; limit?: number }
): Promise<StationSeriesResponse> {
  const params = new URLSearchParams();
  if (opts?.drivers?.length) params.set("drivers", opts.drivers.join(","));
  if (opts?.from) params.set("from", opts.from);
  if (opts?.to) params.set("to", opts.to);
  if (opts?.limit) params.set("limit", String(opts.limit));
  const qs = params.toString();
  return apiFetch<StationSeriesResponse>(
    `/stations/${slug}/series${qs ? `?${qs}` : ""}`
  );
}
