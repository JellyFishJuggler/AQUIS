import { useEffect, useState } from "react";
import { fetchStationList } from "@/services/api/stations";
import type { StationListItem } from "@/types/station";
import { toHookError, type HookError } from "./types";

export function useStations() {
  const [data, setData] = useState<StationListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<HookError | null>(null);
  const [fetchKey, setFetchKey] = useState(0);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchStationList()
      .then((rows) => {
        setData(rows);
      })
      .catch((e: unknown) => {
        setError(toHookError(e));
      })
      .finally(() => setLoading(false));
  }, [fetchKey]);

  const refetch = () => setFetchKey((k) => k + 1);

  return { data, loading, error, refetch };
}
