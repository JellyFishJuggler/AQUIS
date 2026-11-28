import React, { useState, useMemo, useEffect } from "react";
import { useLocalSearchParams } from "expo-router";
import {
  useApiHealth,
  useStations,
  useFleetForecasts,
  useStationFactsBySlug,
  useForecast,
  useStationSeries,
} from "@/hooks";
import { ForecastStationPicker } from "@/features/forecast/components/ForecastStationPicker";
import { StationForecastView } from "@/features/forecast/components/StationForecastView";
import { useReconciledFleet } from "@/features/map/hooks/useReconciledFleet";
import {
  filterAndRankStations,
  haversineKm,
  matchBuiltInAreas,
} from "@/utils/stationSearch";
import type { FleetForecastItem } from "@/types/api";

export default function ForecastTabScreen() {
  const { slug } = useLocalSearchParams<{ slug?: string }>();
  const { data: stations } = useStations();
  const { data: healthData } = useApiHealth();
  const { data: fleetData } = useFleetForecasts(2000);

  const datasetLast = healthData?.dataset_last ?? fleetData?.generated_at ?? null;
  const { reconciledMap } = useReconciledFleet({
    stations,
    fleetForecasts: fleetData?.forecasts ?? [],
    datasetLast,
    pauseScan: false,
  });

  const [selectedSlug, setSelectedSlug] = useState<string | null>(slug ?? null);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedDistrict, setSelectedDistrict] = useState<string | null>(null);

  useEffect(() => {
    if (slug && slug !== selectedSlug) {
      setSelectedSlug(slug);
    }
  }, [slug]);

  const { data: facts, loading: factsLoading } = useStationFactsBySlug(selectedSlug);
  const { data: forecast, loading: fcLoading, error: forecastError } = useForecast(selectedSlug);
  const { data: seriesData, loading: seriesLoading } = useStationSeries(selectedSlug, {
    limit: 500,
  });

  const fleetMap = useMemo(() => {
    const m = new Map<string, FleetForecastItem>();
    for (const item of fleetData?.forecasts ?? []) {
      if (item.slug) m.set(item.slug, item);
    }
    return m;
  }, [fleetData]);

  const districts = useMemo(() => {
    const set = new Set(stations.map((s) => s.district).filter(Boolean));
    return Array.from(set).sort();
  }, [stations]);

  const filteredStations = useMemo(() => {
    let withSlug = stations.filter((s) => s.slug);
    if (selectedDistrict) {
      withSlug = withSlug.filter((s) => s.district === selectedDistrict);
    }
    const direct = filterAndRankStations(withSlug, searchQuery);
    if (direct.length > 0 || !searchQuery.trim()) {
      return [...direct].sort((a, b) => a.station.localeCompare(b.station));
    }
    const areas = matchBuiltInAreas(searchQuery);
    if (areas.length > 0) {
      const area = areas[0];
      return withSlug
        .filter((s) => s.lat !== 0 && s.lon !== 0)
        .map((s) => ({ s, dist: haversineKm(area.lat, area.lon, s.lat, s.lon) }))
        .sort((a, b) => a.dist - b.dist)
        .slice(0, 20)
        .map((x) => x.s)
        .sort((a, b) => a.station.localeCompare(b.station));
    }
    return [];
  }, [stations, searchQuery, selectedDistrict]);

  if (selectedSlug) {
    const station = stations.find((s) => s.slug === selectedSlug);
    return (
      <StationForecastView
        selectedSlug={selectedSlug}
        station={station}
        facts={facts}
        factsLoading={factsLoading}
        forecast={forecast}
        fcLoading={fcLoading}
        forecastError={forecastError}
        recentSeries={seriesLoading ? null : seriesData?.points ?? []}
        seriesLoading={seriesLoading}
        datasetLast={datasetLast}
        onBack={() => setSelectedSlug(null)}
      />
    );
  }

  return (
    <ForecastStationPicker
      stations={filteredStations}
      districts={districts}
      selectedDistrict={selectedDistrict}
      onDistrictPress={(d) =>
        setSelectedDistrict(selectedDistrict === d ? null : d)
      }
      searchQuery={searchQuery}
      onSearchChange={setSearchQuery}
      fleetMap={fleetMap}
      reconciledMap={reconciledMap}
      onSelectStation={setSelectedSlug}
    />
  );
}
