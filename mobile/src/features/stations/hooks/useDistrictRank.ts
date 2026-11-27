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
        const allLevels: number[] = [facts.last];
        for (const r of results) {
          if (r.status === "fulfilled" && r.value?.last != null) {
            allLevels.push(r.value.last);
          }
        }
        allLevels.sort((a, b) => b - a);
        const rank = allLevels.indexOf(facts.last) + 1;
        setDistrictRank({ rank, total: allLevels.length });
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
