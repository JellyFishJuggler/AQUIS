import { USE_MOCKS } from "@/constants/env";
import type { ForecastResponse } from "@/types/forecast";
import { apiFetch } from "./client";
import { getMockForecast } from "./mocks/forecast";

export async function fetchForecast(slug: string): Promise<ForecastResponse> {
  if (USE_MOCKS) {
    return getMockForecast(slug);
  }
  return apiFetch<ForecastResponse>(`/forecast/${slug}`);
}
