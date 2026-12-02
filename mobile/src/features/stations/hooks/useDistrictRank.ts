import { useEffect, useState } from "react";
import { fetchStationFacts } from "@/services/api";
import type { StationDetailResponse } from "@/types/api";
import type { StationListItem } from "@/types/station";

export function useDistrictRank(
  slug: string | undefined,
  facts: StationDetailResponse | null,
  stations: StationListItem[]
) {
  const [districtRank, setDistrictRank] = useState<{
    rank: number;
    total: number;
    medianDepth: number | null;
  } | null>(null);

  useEffect(() => {
    if (!facts?.district || !slug || stations.length === 0) return;
    const district = facts.district;
    const districtStations = stations.filter(
      (s) => s.district === district && s.slug !== slug && s.slug != null
    );
    let cancelled = false;

    const fetchAll = async () => {
      try {
        const results = await Promise.allSettled(
          districtStations.map((s) => fetchStationFacts(s.slug!))
        );
        if (cancelled) return;
        const allLevels: number[] = [];
        if (facts.last != null && Number.isFinite(facts.last)) {
          allLevels.push(facts.last);
        }
        for (const r of results) {
          if (
            r.status === "fulfilled" &&
            r.value?.last != null &&
            Number.isFinite(r.value.last)
          ) {
            allLevels.push(r.value.last);
          }
        }
        if (allLevels.length === 0) return;

        // Rank: shallowest (largest signed / smallest abs depth) is #1
        allLevels.sort((a, b) => b - a);
        const rank =
          facts.last != null && Number.isFinite(facts.last)
            ? allLevels.indexOf(facts.last) + 1
            : 1;

        const absSorted = allLevels.map((v) => Math.abs(v)).sort((a, b) => a - b);
        const mid = Math.floor(absSorted.length / 2);
        const medianDepth =
          absSorted.length % 2 === 1
            ? absSorted[mid]
            : (absSorted[mid - 1] + absSorted[mid]) / 2;

        setDistrictRank({ rank, total: allLevels.length, medianDepth });
      } catch {
        // Silent fail
      }
    };
    fetchAll();
    return () => {
      cancelled = true;
    };
  }, [facts, stations, slug]);

  return districtRank;
}
