import React, { useState, useMemo, useEffect } from "react";
import { useLocalSearchParams } from "expo-router";
import {
  useStations,
  useFleetAlerts,
  useStationFactsBySlug,
  useForecast,
} from "@/hooks";
import { ForecastStationPicker } from "@/features/forecast/components/ForecastStationPicker";
import { StationForecastView } from "@/features/forecast/components/StationForecastView";
import {
  filterAndRankStations,
  haversineKm,
  matchBuiltInAreas,
} from "@/utils/stationSearch";

export default function ForecastTabScreen() {
  const { slug } = useLocalSearchParams<{ slug?: string }>();
  const { data: stations } = useStations();
  const { data: fleetAlerts } = useFleetAlerts();

  const [selectedSlug, setSelectedSlug] = useState<string | null>(slug ?? null);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<"all" | "safe" | "caution">("all");

  useEffect(() => {
    if (slug && slug !== selectedSlug) {
      setSelectedSlug(slug);
    }
  }, [slug]);

  const { data: facts, loading: factsLoading } = useStationFactsBySlug(selectedSlug);
  const { data: forecast, loading: fcLoading, error: forecastError } = useForecast(selectedSlug);

  const stationZoneMap = useMemo(() => {
    const m = new Map<string, string>();
    if (fleetAlerts?.alerts) {
      for (const a of fleetAlerts.alerts) {
        if (a.slug) m.set(a.slug, a.zone);
      }
    }
    return m;
  }, [fleetAlerts]);

  const stationCounts = useMemo(() => {
    let safe = 0;
    let caution = 0;
    for (const s of stations) {
      const z = s.slug ? stationZoneMap.get(s.slug) : null;
      if (z === "alert" || z === "danger" || z === "unknown") caution++;
      else safe++;
    }
    return { safe, caution };
  }, [stations, stationZoneMap]);

  const filteredStations = useMemo(() => {
    const withSlug = stations.filter((s) => s.slug);
    const direct = filterAndRankStations(withSlug, searchQuery);
    if (direct.length > 0 || !searchQuery.trim()) return direct;
    const areas = matchBuiltInAreas(searchQuery);
    if (areas.length > 0) {
      const area = areas[0];
      return withSlug
        .filter((s) => s.lat !== 0 && s.lon !== 0)
        .map((s) => ({ s, dist: haversineKm(area.lat, area.lon, s.lat, s.lon) }))
        .sort((a, b) => a.dist - b.dist)
        .slice(0, 20)
        .map((x) => x.s);
    }
    return [];
  }, [stations, searchQuery]);

  const displayStations = useMemo(() => {
    if (activeFilter === "all") return filteredStations;
    return filteredStations.filter((s) => {
      const z = s.slug ? stationZoneMap.get(s.slug) : null;
      if (activeFilter === "caution") {
        return z === "alert" || z === "danger" || z === "unknown";
      }
      return z !== "alert" && z !== "danger" && z !== "unknown";
    });
  }, [filteredStations, activeFilter, stationZoneMap]);

  if (selectedSlug) {
    const station = stations.find((s) => s.slug === selectedSlug);
    const zone = stationZoneMap.get(selectedSlug) ?? "unknown";
    return (
      <StationForecastView
        selectedSlug={selectedSlug}
        station={station}
        facts={facts}
        factsLoading={factsLoading}
        forecast={forecast}
        fcLoading={fcLoading}
        forecastError={forecastError}
        stationCounts={stationCounts}
        zone={zone}
        onBack={() => setSelectedSlug(null)}
      />
    );
  }

  return (
    <ForecastStationPicker
      stations={displayStations}
      searchQuery={searchQuery}
      onSearchChange={setSearchQuery}
      activeFilter={activeFilter}
      onFilterChange={setActiveFilter}
      stationCounts={stationCounts}
      onSelectStation={setSelectedSlug}
    />
  );
}
