import { useEffect, useState } from "react";
import { fetchFleetAlerts } from "@/services/api/alerts";
import type { FleetAlertsResponse } from "@/types/api";
import { toHookError, type HookError } from "./types";

export function useFleetAlerts(limit?: number) {
  const [data, setData] = useState<FleetAlertsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<HookError | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchFleetAlerts(limit)
      .then((res) => {
        setData(res);
      })
      .catch((e: unknown) => {
        setError(toHookError(e));
      })
      .finally(() => setLoading(false));
  }, [limit]);

  return { data, loading, error };
}
