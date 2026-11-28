import type { HealthResponse } from "@/types/api";
import { apiFetch } from "./client";

export async function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/health");
}
