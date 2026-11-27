import { useEffect, useState } from "react";
import { fetchForecast } from "@/services/api/forecast";
import type { ForecastResponse } from "@/types/forecast";
import { toHookError, type HookError } from "./types";

export function useForecast(slug: string | null) {
  const [data, setData] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<HookError | null>(null);
  const [fetchKey, setFetchKey] = useState(0);

  useEffect(() => {
    if (!slug) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    fetchForecast(slug)
      .then(setData)
      .catch((e: unknown) => setError(toHookError(e)))
      .finally(() => setLoading(false));
  }, [slug, fetchKey]);

  const refetch = () => setFetchKey((k) => k + 1);

  return { data, loading, error, refetch };
}
