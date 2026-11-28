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

  const driversKey = opts?.drivers?.join(",") ?? "";
  const from = opts?.from;
  const to = opts?.to;
  const limit = opts?.limit;

  useEffect(() => {
    if (!slug) {
      setData(null);
      setLoading(false);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);

    fetchStationSeries(slug, {
      drivers: driversKey ? driversKey.split(",") : undefined,
      from,
      to,
      limit,
    })
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(toHookError(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [slug, driversKey, from, to, limit]);

  return { data, loading, error };
}
