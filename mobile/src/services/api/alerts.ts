import type { FleetAlertsResponse } from "@/types/api";
import { apiFetch } from "./client";

export async function fetchFleetAlerts(limit?: number): Promise<FleetAlertsResponse> {
  const qs = limit ? `?limit=${limit}` : "";
  return apiFetch<FleetAlertsResponse>(`/fleet/alerts${qs}`);
}
