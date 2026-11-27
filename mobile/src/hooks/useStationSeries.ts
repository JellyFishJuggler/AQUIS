import { useEffect, useState } from "react";
import { fetchStationSeries } from "@/services/api/stations";
import type { StationSeriesResponse } from "@/types/api";
import { toHookError, type HookError } from "./types";

export function useStationSeries(
  slug: string | null,
  opts?: { drivers?: string[]; from?: string; to?: string; limit?: number }
) {
  const [data, setData] = useState<StationSeriesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<HookError | null>(null);

  useEffect(() => {
    if (!slug) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    fetchStationSeries(slug, opts)
      .then(setData)
      .catch((e: unknown) => setError(toHookError(e)))
      .finally(() => setLoading(false));
  }, [slug]);

  return { data, loading, error };
}
