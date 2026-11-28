import { USE_MOCKS } from "@/constants/env";
import type { ForecastResponse } from "@/types/forecast";
import type { FleetForecastsResponse } from "@/types/api";
import { apiFetch } from "./client";
import { getMockForecast } from "./mocks/forecast";

export async function fetchForecast(slug: string): Promise<ForecastResponse> {
  if (USE_MOCKS) {
    return getMockForecast(slug);
  }
  return apiFetch<ForecastResponse>(`/forecast/${slug}`);
}

export async function fetchFleetForecasts(limit = 2000): Promise<FleetForecastsResponse> {
  return apiFetch<FleetForecastsResponse>(`/fleet/forecasts?limit=${limit}`);
}
