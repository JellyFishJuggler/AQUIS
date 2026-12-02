import { useEffect, useState } from "react";
import { fetchHealth } from "@/services/api/health";
import type { HealthResponse } from "@/types/api";
import { toHookError, type HookError } from "./types";

export function useApiHealth() {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<HookError | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchHealth()
      .then(setData)
      .catch((e: unknown) => setError(toHookError(e)))
      .finally(() => setLoading(false));
  }, []);

  return { data, loading, error };
}
