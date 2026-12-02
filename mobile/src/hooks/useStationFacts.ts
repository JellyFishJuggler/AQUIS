import { useEffect, useState } from "react";
import { fetchStationFacts } from "@/services/api/stations";
import type { StationDetailResponse } from "@/types/api";
import { toHookError, type HookError } from "./types";

export function useStationFactsBySlug(slug: string | null) {
  const [data, setData] = useState<StationDetailResponse | null>(null);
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
    fetchStationFacts(slug)
      .then(setData)
      .catch((e: unknown) => setError(toHookError(e)))
      .finally(() => setLoading(false));
  }, [slug, fetchKey]);

  const refetch = () => setFetchKey((k) => k + 1);

  return { data, loading, error, refetch };
}
