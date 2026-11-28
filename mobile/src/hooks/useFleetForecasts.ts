import { useEffect, useState } from "react";
import { fetchFleetForecasts } from "@/services/api/forecast";
import type { FleetForecastsResponse } from "@/types/api";
import { toHookError, type HookError } from "./types";

export function useFleetForecasts(limit = 2000) {
  const [data, setData] = useState<FleetForecastsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<HookError | null>(null);
  const [fetchKey, setFetchKey] = useState(0);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchFleetForecasts(limit)
      .then(setData)
      .catch((e: unknown) => setError(toHookError(e)))
      .finally(() => setLoading(false));
  }, [limit, fetchKey]);

  const refetch = () => setFetchKey((k) => k + 1);

  return { data, loading, error, refetch };
}
