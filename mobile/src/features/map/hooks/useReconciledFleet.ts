import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import AsyncStorage from "@react-native-async-storage/async-storage";
import { fetchStationFacts, fetchStationSeries } from "@/services/api";
import type { FleetForecastItem } from "@/types/api";
import type { StationListItem } from "@/types/station";
import {
  STALE_AGE_DAYS,
  classifyDepthMbgl,
  isFleetItemDelayed,
  type SeverityInfo,
} from "../utils/severity";
import {
  daysBetweenIso,
  parseApiTimestampMs,
  sanitizeRecentSeries,
  type ResolvedStationState,
} from "../utils/telemetry";

const STORAGE_KEY = "@aquis/reconciled_map_v2";
const WORKER_CONCURRENCY = 10;
const BATCH_FLUSH_SIZE = 48;

export interface ReconciledMapEntry {
  hasWaterData: boolean;
  isDelayedFeed: boolean;
  latestGwl: number | null;
  latestTime: string | null;
  severity: SeverityInfo;
}

interface StoredCachePayload {
  datasetLast: string;
  updatedAt: number;
  entries: Record<string, ReconciledMapEntry>;
}

interface UseReconciledFleetArgs {
  stations: StationListItem[];
  fleetForecasts: FleetForecastItem[];
  datasetLast: string | null | undefined;
  pauseScan: boolean;
}

export function useReconciledFleet({
  stations,
  fleetForecasts,
  datasetLast,
  pauseScan,
}: UseReconciledFleetArgs) {
  const [reconciledMap, setReconciledMap] = useState<Record<string, ReconciledMapEntry>>({});
  const [syncing, setSyncing] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);

  const pauseRef = useRef(pauseScan);
  pauseRef.current = pauseScan;

  const latestMapRef = useRef<Record<string, ReconciledMapEntry>>({});
  latestMapRef.current = reconciledMap;

  const fleetMap = useMemo(() => {
    const m = new Map<string, FleetForecastItem>();
    for (const f of fleetForecasts) {
      if (f.slug) m.set(f.slug, f);
    }
    return m;
  }, [fleetForecasts]);

  const markStationVerified = useCallback(
    (slug: string, resolved: ResolvedStationState) => {
      const entry: ReconciledMapEntry = {
        hasWaterData: resolved.hasWaterData,
        isDelayedFeed: resolved.isDelayedFeed,
        latestGwl: resolved.effectiveRawGwl,
        latestTime: resolved.effectiveLastDate,
        severity: resolved.severity,
      };
      setReconciledMap((prev) => {
        const existing = prev[slug];
        if (
          existing &&
          existing.hasWaterData === entry.hasWaterData &&
          existing.isDelayedFeed === entry.isDelayedFeed &&
          existing.severity.tier === entry.severity.tier &&
          existing.latestTime === entry.latestTime
        ) {
          return prev;
        }
        const next = { ...prev, [slug]: entry };
        if (datasetLast) {
          const payload: StoredCachePayload = {
            datasetLast,
            updatedAt: Date.now(),
            entries: next,
          };
          AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(payload)).catch(() => {});
        }
        return next;
      });
    },
    [datasetLast]
  );

  useEffect(() => {
    if (!datasetLast || stations.length === 0 || fleetForecasts.length === 0) return;

    let cancelled = false;

    async function runReconciliation() {
      const dsKey = datasetLast!;
      let initialEntries: Record<string, ReconciledMapEntry> = {};

      try {
        const raw = await AsyncStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed: StoredCachePayload = JSON.parse(raw);
          if (parsed?.datasetLast === dsKey && parsed.entries) {
            initialEntries = parsed.entries;
          }
        }
      } catch {
        // Ignore corrupt storage cache
      }

      if (cancelled) return;
      if (Object.keys(initialEntries).length > 0) {
        setReconciledMap((prev) => ({ ...initialEntries, ...prev }));
      }

      // Queue 1: stations missing/delayed/unreliable in Nov-1 fleet scan
      // Queue 2: active fleet stations whose anchor_time is >7d older than datasetLast
      const phase1: string[] = [];
      const phase2: string[] = [];

      for (const s of stations) {
        if (!s.slug || s.lat === 0 || s.lon === 0) continue;
        if (initialEntries[s.slug]) continue;

        const fi = fleetMap.get(s.slug);
        if (isFleetItemDelayed(fi, dsKey)) {
          phase1.push(s.slug);
        } else {
          const anchorAge = daysBetweenIso(fi?.anchor_time, dsKey);
          if (anchorAge == null || anchorAge > 7) {
            phase2.push(s.slug);
          }
        }
      }

      const queue = [...phase1, ...phase2];
      if (queue.length === 0) {
        setSyncing(false);
        setProgress(null);
        return;
      }

      const refMs = parseApiTimestampMs(dsKey) ?? Date.now();
      const to = new Date(refMs).toISOString().split("T")[0];
      const from = new Date(refMs - STALE_AGE_DAYS * 86_400_000).toISOString().split("T")[0];

      const total = queue.length;
      let done = 0;
      const pendingBatch: Record<string, ReconciledMapEntry> = {};
      let pendingCount = 0;
      let cursor = 0;

      setSyncing(true);
      setProgress({ done: 0, total });

      const flushBatch = (forcePersist = false) => {
        if (cancelled) return;
        if (pendingCount > 0) {
          const batchCopy = { ...pendingBatch };
          for (const k of Object.keys(pendingBatch)) delete pendingBatch[k];
          pendingCount = 0;
          setReconciledMap((prev) => {
            const next = { ...prev, ...batchCopy };
            if (forcePersist) {
              const payload: StoredCachePayload = {
                datasetLast: dsKey,
                updatedAt: Date.now(),
                entries: next,
              };
              AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(payload)).catch(() => {});
            }
            return next;
          });
        } else if (forcePersist) {
          const payload: StoredCachePayload = {
            datasetLast: dsKey,
            updatedAt: Date.now(),
            entries: latestMapRef.current,
          };
          AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(payload)).catch(() => {});
        }
        setProgress({ done, total });
      };

      const waitIfPaused = async () => {
        while (pauseRef.current && !cancelled) {
          await new Promise((r) => setTimeout(r, 120));
        }
      };

      const worker = async () => {
        while (!cancelled) {
          await waitIfPaused();
          if (cancelled) break;
          const idx = cursor++;
          if (idx >= queue.length) break;
          const slug = queue[idx];

          try {
            const res = await fetchStationSeries(slug, {
              drivers: ["rain"],
              from,
              to,
              limit: 300,
            });
            const clean = sanitizeRecentSeries(res.points);
            const latest = clean.length > 0 ? clean[clean.length - 1] : null;

            if (latest) {
              const age = daysBetweenIso(latest.time, dsKey);
              const delayed = age != null && age > STALE_AGE_DAYS;
              pendingBatch[slug] = {
                hasWaterData: true,
                isDelayedFeed: delayed,
                latestGwl: latest.gwl,
                latestTime: latest.time,
                severity: classifyDepthMbgl(latest.gwl),
              };
            } else {
              // No readings inside last 45d — verify historical water-level reading via fleet anchor or /stations/<slug>
              const fi = fleetMap.get(slug);
              let fallbackGwl =
                fi?.anchor != null && Number.isFinite(fi.anchor) && Math.abs(fi.anchor) <= 60
                  ? fi.anchor
                  : null;
              let fallbackTime = fi?.anchor_time ?? null;

              if (fallbackGwl == null) {
                try {
                  const facts = await fetchStationFacts(slug);
                  if (facts?.last != null && Number.isFinite(facts.last)) {
                    fallbackGwl = facts.last;
                    fallbackTime = facts.last_date ?? fallbackTime;
                  }
                } catch {
                  // Keep fallbackGwl if facts request fails
                }
              }

              const hasData = fallbackGwl != null && Number.isFinite(fallbackGwl);
              pendingBatch[slug] = {
                hasWaterData: hasData,
                isDelayedFeed: hasData,
                latestGwl: fallbackGwl,
                latestTime: fallbackTime,
                severity: classifyDepthMbgl(hasData ? fallbackGwl : null),
              };
            }
          } catch {
            // Leave fallback classification on transient network error
          }

          done += 1;
          pendingCount += 1;
          if (pendingCount >= BATCH_FLUSH_SIZE) {
            flushBatch(false);
          }
        }
      };

      const workers = Array.from(
        { length: Math.min(WORKER_CONCURRENCY, queue.length) },
        () => worker()
      );
      await Promise.all(workers);

      if (!cancelled) {
        flushBatch(true);
        setSyncing(false);
        setProgress(null);
      }
    }

    runReconciliation();

    return () => {
      cancelled = true;
    };
  }, [datasetLast, stations, fleetForecasts, fleetMap]);

  return {
    reconciledMap,
    syncing,
    progress,
    markStationVerified,
  };
}
