import React, { useState, useMemo, useCallback, useRef, useEffect } from "react";
import {
  View,
  Text,
  StyleSheet,
  StatusBar,
  Dimensions,
  Animated,
  PanResponder,
  ActivityIndicator,
  Keyboard,
} from "react-native";
import { WebView } from "react-native-webview";
import { useRouter } from "expo-router";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { useStations, useFleetForecasts, useApiHealth } from "@/hooks";
import { fetchStationFacts, fetchForecast, fetchStationSeries } from "@/services/api";
import { getStoredUserName } from "@/utils/onboarding";
import {
  filterAndRankStations,
  geocodeAreaNominatim,
  haversineKm,
  matchBuiltInAreas,
  matchDistricts,
  type AreaSearchResult,
  type DistrictMatchResult,
} from "@/utils/stationSearch";
import { colors, typography } from "@/constants/colors";
import { spacing, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import StationDetailSheet from "@/features/map/components/StationDetailSheet";
import { MapHeader } from "@/features/map/components/MapHeader";
import {
  MapSearchAndFilters,
  type MapSeverityFilter,
  type StationSearchSuggestion,
} from "@/features/map/components/MapSearchAndFilters";
import { SeverityLegendModal } from "@/features/map/components/SeverityLegendModal";
import { LEAFLET_HTML } from "@/features/map/constants/leafletHtml";
import { useReconciledFleet } from "@/features/map/hooks/useReconciledFleet";
import {
  STALE_AGE_DAYS,
  classifyFleetStation,
  isFleetItemDelayed,
  type SeverityTier,
} from "@/features/map/utils/severity";
import {
  parseApiTimestampMs,
  resolveStationSheetState,
  sanitizeRecentSeries,
  type SeriesPointRaw,
} from "@/features/map/utils/telemetry";
import type { FleetForecastItem, StationDetailResponse } from "@/types/api";
import type { ForecastResponse } from "@/types/forecast";

const { height: SCREEN_H } = Dimensions.get("window");

const EMPTY_COUNTS: Record<SeverityTier, number> = {
  very_good: 0,
  good: 0,
  moderate: 0,
  low: 0,
  very_low: 0,
  inactive: 0,
};

interface ActiveLocationFilter {
  label: string;
  mode: "district" | "area";
  district?: string;
  lat?: number;
  lon?: number;
  slugs: Set<string>;
}

function computeWindowDates(endIso: string | null | undefined): {
  from: string;
  to: string;
} {
  const refMs = parseApiTimestampMs(endIso) ?? Date.now();
  const toDate = new Date(refMs).toISOString().split("T")[0];
  const fromDate = new Date(refMs - STALE_AGE_DAYS * 86_400_000).toISOString().split("T")[0];
  return { from: fromDate, to: toDate };
}

export default function MapHomeScreen() {
  const insets = useSafeAreaInsets();
  const router = useRouter();
  const webviewRef = useRef<WebView>(null);

  const { data: stations, loading: stationsLoading, error: stationsError } = useStations();
  const { data: fleetForecastsData, loading: fleetLoading } = useFleetForecasts(2000);
  const { data: healthData } = useApiHealth();

  const [userName, setUserName] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [remoteAreas, setRemoteAreas] = useState<AreaSearchResult[]>([]);
  const [geocodingLoading, setGeocodingLoading] = useState(false);
  const [locationFilter, setLocationFilter] = useState<ActiveLocationFilter | null>(null);
  const [activeFilter, setActiveFilter] = useState<MapSeverityFilter>("all");
  const [legendOpen, setLegendOpen] = useState(false);

  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [stationDetail, setStationDetail] = useState<StationDetailResponse | null>(null);
  const [stationForecast, setStationForecast] = useState<ForecastResponse | null>(null);
  const [recentSeries, setRecentSeries] = useState<SeriesPointRaw[] | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [mapWebViewReady, setMapWebViewReady] = useState(false);

  useEffect(() => {
    getStoredUserName().then(setUserName);
  }, []);

  const userInitials = useMemo(() => {
    if (!userName?.trim()) return "";
    const parts = userName.trim().split(/\s+/);
    if (parts.length >= 2) {
      return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
    }
    return parts[0].slice(0, 2).toUpperCase();
  }, [userName]);

  const sheetY = useRef(new Animated.Value(SCREEN_H)).current;
  const sheetVisible = useRef(false);
  const activeTapId = useRef(0);

  const showSheet = useCallback(() => {
    sheetVisible.current = true;
    Animated.spring(sheetY, {
      toValue: 0,
      useNativeDriver: true,
      damping: 20,
      stiffness: 200,
    }).start();
  }, [sheetY]);

  const hideSheet = useCallback(() => {
    activeTapId.current += 1;
    Animated.spring(sheetY, {
      toValue: SCREEN_H,
      useNativeDriver: true,
      damping: 20,
      stiffness: 200,
    }).start(() => {
      sheetVisible.current = false;
      setSelectedSlug(null);
      setStationDetail(null);
      setStationForecast(null);
      setRecentSeries(null);
    });
  }, [sheetY]);

  const datasetLast = healthData?.dataset_last ?? fleetForecastsData?.generated_at ?? null;

  // Close the station detail overlay when the keyboard opens (e.g. user taps search)
  useEffect(() => {
    const sub = Keyboard.addListener("keyboardDidShow", () => {
      if (sheetVisible.current) {
        hideSheet();
      }
    });
    return () => sub.remove();
  }, [hideSheet]);

  const {
    reconciledMap,
    progress: reconcileProgress,
    markStationVerified,
  } = useReconciledFleet({
    stations,
    fleetForecasts: fleetForecastsData?.forecasts ?? [],
    datasetLast,
    pauseScan: loadingDetail,
  });

  const fleetMap = useMemo(() => {
    const map = new Map<string, FleetForecastItem>();
    if (fleetForecastsData?.forecasts) {
      for (const item of fleetForecastsData.forecasts) {
        if (item.slug) map.set(item.slug, item);
      }
    }
    return map;
  }, [fleetForecastsData]);

  const enrichedStations = useMemo(() => {
    return stations
      .filter((s) => s.lat !== 0 && s.lon !== 0)
      .map((s) => {
        const fleetItem = s.slug ? fleetMap.get(s.slug) : undefined;
        const verified = s.slug ? reconciledMap[s.slug] : undefined;
        const severity = verified
          ? verified.severity
          : classifyFleetStation(fleetItem, datasetLast);
        const isDelayed = verified
          ? verified.isDelayedFeed
          : isFleetItemDelayed(fleetItem, datasetLast);
        const rawGwl = verified?.latestGwl ?? fleetItem?.anchor ?? null;
        const depthMbgl =
          rawGwl != null && Number.isFinite(rawGwl) ? Math.abs(rawGwl) : null;
        return { station: s, fleetItem, severity, isDelayed, depthMbgl };
      });
  }, [stations, fleetMap, reconciledMap, datasetLast]);

  const enrichedBySlug = useMemo(() => {
    const m = new Map<string, (typeof enrichedStations)[number]>();
    for (const item of enrichedStations) {
      if (item.station.slug) m.set(item.station.slug, item);
    }
    return m;
  }, [enrichedStations]);

  const { severityCounts, activeFeedCount, delayedCount, noDataCount } = useMemo(() => {
    const counts: Record<SeverityTier, number> = { ...EMPTY_COUNTS };
    let liveFeed = 0;
    let delayed = 0;
    let noData = 0;
    for (const item of enrichedStations) {
      counts[item.severity.tier] += 1;
      if (item.severity.tier === "inactive") {
        noData += 1;
      } else if (item.isDelayed) {
        delayed += 1;
      } else {
        liveFeed += 1;
      }
    }
    return {
      severityCounts: counts,
      activeFeedCount: liveFeed,
      delayedCount: delayed,
      noDataCount: noData,
    };
  }, [enrichedStations]);

  // Suggestions from stations, districts, and local UP areas
  const districtSuggestions = useMemo(
    () => matchDistricts(stations, searchQuery),
    [stations, searchQuery]
  );

  const builtInAreaSuggestions = useMemo(
    () => matchBuiltInAreas(searchQuery),
    [searchQuery]
  );

  const stationSuggestions = useMemo<StationSearchSuggestion[]>(() => {
    if (!searchQuery.trim()) return [];
    // Get direct station matches
    const ranked = filterAndRankStations(
      enrichedStations.map((e) => e.station),
      searchQuery
    ).slice(0, 20);

    // Also include stations from matched districts that aren't already in ranked
    const distMatches = matchDistricts(stations, searchQuery);
    const rankedSlugs = new Set(ranked.map((s) => s.slug).filter(Boolean));
    const extraFromDistrict: typeof ranked = [];
    if (distMatches.length > 0) {
      for (const dm of distMatches) {
        for (const e of enrichedStations) {
          if (
            e.station.district === dm.district &&
            e.station.slug &&
            !rankedSlugs.has(e.station.slug)
          ) {
            extraFromDistrict.push(e.station);
            rankedSlugs.add(e.station.slug);
          }
        }
      }
    }

    const combined = [...ranked, ...extraFromDistrict].slice(0, 25);
    return combined.map((st) => {
      const enr = st.slug ? enrichedBySlug.get(st.slug) : undefined;
      return {
        station: st,
        severity: enr?.severity ?? classifyFleetStation(undefined, datasetLast),
        depthMbgl: enr?.depthMbgl ?? null,
      };
    });
  }, [enrichedStations, enrichedBySlug, searchQuery, datasetLast, stations]);

  // Online Nominatim area geocoding fallback for any town, colony, or tehsil
  useEffect(() => {
    const trimmed = searchQuery.trim();
    if (trimmed.length < 3 || !dropdownOpen) {
      setRemoteAreas([]);
      setGeocodingLoading(false);
      return;
    }

    const controller = new AbortController();
    setGeocodingLoading(true);
    const timer = setTimeout(() => {
      geocodeAreaNominatim(trimmed, controller.signal)
        .then((res) => {
          if (!controller.signal.aborted) {
            setRemoteAreas(res);
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setRemoteAreas([]);
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setGeocodingLoading(false);
          }
        });
    }, 380);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [searchQuery, dropdownOpen]);

  const combinedAreas = useMemo(() => {
    const seen = new Set(builtInAreaSuggestions.map((a) => a.label.toLowerCase()));
    const extra = remoteAreas.filter((r) => !seen.has(r.label.toLowerCase()));
    return [...builtInAreaSuggestions, ...extra].slice(0, 5);
  }, [builtInAreaSuggestions, remoteAreas]);

  const filteredStations = useMemo(() => {
    let list = enrichedStations;
    if (activeFilter !== "all") {
      list = list.filter((item) => item.severity.tier === activeFilter);
    }
    if (locationFilter) {
      list = list.filter(
        ({ station: s }) => s.slug && locationFilter.slugs.has(s.slug)
      );
    } else if (searchQuery.trim() && !dropdownOpen) {
      // If user typed a query and closed dropdown without choosing a specific city/district,
      // filter map stations by smart matcher
      const matchedSlugs = new Set(
        filterAndRankStations(
          list.map((e) => e.station),
          searchQuery
        )
          .map((s) => s.slug)
          .filter((sl): sl is string => Boolean(sl))
      );
      if (matchedSlugs.size > 0) {
        list = list.filter((e) => e.station.slug && matchedSlugs.has(e.station.slug));
      }
    }
    return list;
  }, [enrichedStations, activeFilter, locationFilter, searchQuery, dropdownOpen]);

  const handleStationTap = useCallback(
    async (slug: string) => {
      const tapId = ++activeTapId.current;
      setDropdownOpen(false);
      setSelectedSlug(slug);
      setStationDetail(null);
      setStationForecast(null);
      setRecentSeries(null);
      setLoadingDetail(true);
      showSheet();

      const { from, to } = computeWindowDates(datasetLast);
      try {
        const [detailRes, fcRes, seriesRes] = await Promise.allSettled([
          fetchStationFacts(slug),
          fetchForecast(slug),
          fetchStationSeries(slug, { drivers: ["rain"], from, to, limit: 300 }),
        ]);

        if (activeTapId.current !== tapId) return;

        const detailVal = detailRes.status === "fulfilled" ? detailRes.value : null;
        const fcVal = fcRes.status === "fulfilled" ? fcRes.value : null;
        let seriesVal =
          seriesRes.status === "fulfilled" ? seriesRes.value.points ?? [] : [];

        if (sanitizeRecentSeries(seriesVal).length === 0) {
          const fleetItem = fleetMap.get(slug);
          const fallbackEnd = detailVal?.last_date ?? fleetItem?.anchor_time ?? null;
          if (fallbackEnd) {
            const histWin = computeWindowDates(fallbackEnd);
            try {
              const histRes = await fetchStationSeries(slug, {
                drivers: ["rain"],
                from: histWin.from,
                to: histWin.to,
                limit: 300,
              });
              if (activeTapId.current !== tapId) return;
              if (histRes.points?.length) {
                seriesVal = histRes.points;
              }
            } catch {
              // Keep empty series if historical fallback fails
            }
          }
        }

        setStationDetail(detailVal);
        setStationForecast(fcVal);
        setRecentSeries(seriesVal);

        const fleetItem = fleetMap.get(slug);
        const resolved = resolveStationSheetState({
          fleetItem,
          stationDetail: detailVal,
          forecast: fcVal,
          recentSeries: seriesVal,
          datasetLast,
        });
        markStationVerified(slug, resolved);
      } catch {
        if (activeTapId.current === tapId) {
          setRecentSeries([]);
        }
      } finally {
        if (activeTapId.current === tapId) {
          setLoadingDetail(false);
        }
      }
    },
    [showSheet, datasetLast, fleetMap, markStationVerified]
  );

  const handleSelectDistrict = useCallback(
    (d: DistrictMatchResult) => {
      const slugs = new Set(
        enrichedStations
          .filter((e) => e.station.district === d.district && e.station.slug)
          .map((e) => e.station.slug!)
      );
      setLocationFilter({
        label: `${d.district} District`,
        mode: "district",
        district: d.district,
        slugs,
      });
      setSearchQuery(d.district);
      setDropdownOpen(false);
      webviewRef.current?.injectJavaScript("window.clearAreaPin(); true;");
      webviewRef.current?.injectJavaScript(
        `window.fitBoundsCoords(${JSON.stringify(d.coords)}); true;`
      );
    },
    [enrichedStations]
  );

  const handleSelectArea = useCallback(
    (area: AreaSearchResult) => {
      // Find monitoring stations within 55 km of searched area/city, or nearest 8 stations
      const withDist = enrichedStations
        .filter((e) => e.station.slug)
        .map((e) => ({
          item: e,
          distKm: haversineKm(area.lat, area.lon, e.station.lat, e.station.lon),
        }))
        .sort((a, b) => a.distKm - b.distKm);

      const nearby = withDist.filter((x) => x.distKm <= 55);
      const chosen = nearby.length > 0 ? nearby.slice(0, 35) : withDist.slice(0, 8);
      const slugs = new Set(chosen.map((c) => c.item.station.slug!));
      const coords = chosen.slice(0, 12).map((c) => [c.item.station.lat, c.item.station.lon]);

      setLocationFilter({
        label: nearby.length > 0 ? `Near ${area.label}` : `Closest to ${area.label}`,
        mode: "area",
        lat: area.lat,
        lon: area.lon,
        slugs,
      });
      setSearchQuery(area.label);
      setDropdownOpen(false);
      webviewRef.current?.injectJavaScript(
        `window.setAreaPin(${area.lat}, ${area.lon}, ${JSON.stringify(coords)}); true;`
      );
    },
    [enrichedStations]
  );

  const handleSelectStation = useCallback(
    (suggestion: StationSearchSuggestion) => {
      const { station } = suggestion;
      if (!station.slug) return;
      setLocationFilter(null);
      setSearchQuery(station.station);
      setDropdownOpen(false);
      webviewRef.current?.injectJavaScript("window.clearAreaPin(); true;");
      if (station.lat && station.lon) {
        webviewRef.current?.injectJavaScript(
          `window.focusStation(${station.lat}, ${station.lon}, 14); true;`
        );
      }
      handleStationTap(station.slug);
    },
    [handleStationTap]
  );

  const handleClearAreaFocus = useCallback(() => {
    setLocationFilter(null);
    setSearchQuery("");
    setDropdownOpen(false);
    webviewRef.current?.injectJavaScript("window.resetView(); true;");
  }, []);

  const handleSubmitSearch = useCallback(() => {
    setDropdownOpen(false);
    if (districtSuggestions.length > 0 && stationSuggestions.length > 1) {
      // If user typed a full district/city name matching a district, zoom to district
      const qNorm = searchQuery.trim().toLowerCase();
      const exactDist = districtSuggestions.find(
        (d) =>
          d.district.toLowerCase() === qNorm ||
          d.matchedAlias?.toLowerCase() === qNorm
      );
      if (exactDist) {
        handleSelectDistrict(exactDist);
        return;
      }
    }
    if (stationSuggestions.length === 1) {
      handleSelectStation(stationSuggestions[0]);
      return;
    }
    if (districtSuggestions.length > 0) {
      handleSelectDistrict(districtSuggestions[0]);
      return;
    }
    if (combinedAreas.length > 0) {
      handleSelectArea(combinedAreas[0]);
      return;
    }
    if (stationSuggestions.length > 0) {
      handleSelectStation(stationSuggestions[0]);
    }
  }, [
    districtSuggestions,
    combinedAreas,
    stationSuggestions,
    searchQuery,
    handleSelectDistrict,
    handleSelectArea,
    handleSelectStation,
  ]);

  const mapFallbackMessage = useMemo(() => {
    if (stationsError) {
      return `Station fetch failed (${stationsError.status}): ${stationsError.body?.error || "check connection"}`;
    }
    if (stationsLoading) return "Loading stations from API...";
    if (stations.length === 0) return "No stations returned from API.";
    return "Initializing map...";
  }, [stationsError, stationsLoading, stations.length]);

  const geojsonRef = useRef<any>(null);
  const geojsonSentRef = useRef(false);
  if (!geojsonRef.current) {
    try {
      geojsonRef.current = require("../../assets/geo/up-districts.json");
    } catch (e) {
      console.error("[MapHome] geojson import failed:", e);
    }
  }

  const injectMapData = useCallback(() => {
    if (!webviewRef.current) return;
    const stationPayload = filteredStations.map(({ station: s, severity }) => ({
      slug: s.slug,
      station: s.station,
      district: s.district,
      lat: s.lat,
      lon: s.lon,
      color: severity.color,
      isInactive: severity.isInactive,
    }));
    const js = `window.setStations(${JSON.stringify(stationPayload)}); true;`;
    webviewRef.current.injectJavaScript(js);

    if (geojsonRef.current && !geojsonSentRef.current) {
      geojsonSentRef.current = true;
      const geoJs = `window.setGeojson(${JSON.stringify(geojsonRef.current)}); true;`;
      webviewRef.current.injectJavaScript(geoJs);
    }
  }, [filteredStations]);

  useEffect(() => {
    if (mapWebViewReady) {
      injectMapData();
    }
  }, [mapWebViewReady, injectMapData]);

  const handleResetView = useCallback(() => {
    setLocationFilter(null);
    setSearchQuery("");
    setDropdownOpen(false);
    webviewRef.current?.injectJavaScript("window.resetView(); true;");
  }, []);

  const handleWebViewMessage = useCallback(
    (event: any) => {
      try {
        const raw = event.nativeEvent.data;
        const data = JSON.parse(raw);
        if (data.type === "mapReady") {
          setMapWebViewReady(true);
        } else if (data.type === "markerClick" && data.slug) {
          handleStationTap(data.slug);
        }
      } catch {
        // Ignore malformed bridge messages
      }
    },
    [handleStationTap]
  );

  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => false,
      onMoveShouldSetPanResponder: (_, g) => Math.abs(g.dy) > 8,
      onPanResponderMove: (_, g) => {
        if (sheetVisible.current && g.dy > 0) {
          sheetY.setValue(g.dy);
        }
      },
      onPanResponderRelease: (_, g) => {
        if (g.dy > 110) {
          hideSheet();
        } else {
          Animated.spring(sheetY, {
            toValue: 0,
            useNativeDriver: true,
            damping: 20,
            stiffness: 200,
          }).start();
        }
      },
    })
  ).current;

  const selectedStationMeta = useMemo(
    () => (selectedSlug ? stations.find((s) => s.slug === selectedSlug) : undefined),
    [selectedSlug, stations]
  );
  const selectedFleetItem = selectedSlug ? fleetMap.get(selectedSlug) : undefined;

  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor="transparent" translucent />

      <View style={styles.mapContainer}>
        <WebView
          ref={webviewRef}
          source={{ html: LEAFLET_HTML, baseUrl: "" }}
          style={styles.map}
          originWhitelist={["*"]}
          javaScriptEnabled={true}
          domStorageEnabled={true}
          onError={(e) => console.error("[MapHome] WebView onError:", e.nativeEvent)}
          onHttpError={(e) => console.error("[MapHome] WebView onHttpError:", e.nativeEvent.statusCode)}
          onMessage={handleWebViewMessage}
          startInLoadingState={true}
          renderLoading={() => (
            <View style={styles.mapFallback}>
              <ActivityIndicator size="large" color={colors.primary} />
              <Text style={styles.mapFallbackText}>{mapFallbackMessage}</Text>
            </View>
          )}
        />
      </View>

      <View
        style={[styles.topOverlay, { top: insets.top + spacing.xs }]}
        pointerEvents="box-none"
      >
        <MapHeader
          activeFeedCount={activeFeedCount}
          delayedCount={delayedCount}
          noDataCount={noDataCount}
          totalStations={enrichedStations.length}
          datasetLast={datasetLast}
          loading={stationsLoading || fleetLoading}
          hasError={!!stationsError}
          syncProgress={reconcileProgress}
          userInitials={userInitials}
          legendOpen={legendOpen}
          onToggleLegend={() => setLegendOpen((v) => !v)}
          onPressProfile={() => setLegendOpen(true)}
        />

        <MapSearchAndFilters
          searchQuery={searchQuery}
          onSearchChange={(q) => {
            setSearchQuery(q);
            setDropdownOpen(q.trim().length > 0);
            if (!q.trim()) {
              setLocationFilter(null);
              webviewRef.current?.injectJavaScript("window.clearAreaPin(); true;");
            }
          }}
          onClearSearch={handleClearAreaFocus}
          onSubmitSearch={handleSubmitSearch}
          dropdownVisible={dropdownOpen}
          geocodingLoading={geocodingLoading}
          districtSuggestions={districtSuggestions}
          areaSuggestions={combinedAreas}
          stationSuggestions={stationSuggestions}
          activeAreaLabel={locationFilter?.label ?? null}
          activeAreaCount={locationFilter ? filteredStations.length : undefined}
          onClearAreaFocus={handleClearAreaFocus}
          onSelectDistrict={handleSelectDistrict}
          onSelectArea={handleSelectArea}
          onSelectStation={handleSelectStation}
          activeFilter={activeFilter}
          onFilterChange={setActiveFilter}
          counts={severityCounts}
          totalCount={enrichedStations.length}
          onResetView={handleResetView}
        />
      </View>

      <SeverityLegendModal
        visible={legendOpen}
        onClose={() => setLegendOpen(false)}
        counts={severityCounts}
        health={healthData}
        userName={userName}
      />

      {selectedSlug && (
        <Animated.View
          style={[
            styles.sheetContainer,
            { transform: [{ translateY: sheetY }] },
          ]}
          {...panResponder.panHandlers}
        >
          <StationDetailSheet
            slug={selectedSlug}
            stationMeta={selectedStationMeta}
            fleetItem={selectedFleetItem}
            station={stationDetail}
            forecast={stationForecast}
            recentSeries={recentSeries}
            loading={loadingDetail}
            datasetLast={datasetLast}
            onClose={hideSheet}
            onMoreInfo={() => {
              const targetSlug = selectedSlug;
              hideSheet();
              if (targetSlug) router.push(`/station/${targetSlug}`);
            }}
          />
        </Animated.View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  screen: {
    flex: 1,
    backgroundColor: colors.background,
  },
  mapContainer: {
    ...StyleSheet.absoluteFillObject,
  },
  map: {
    flex: 1,
  },
  mapFallback: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: colors.mapLoadingBg,
    justifyContent: "center",
    alignItems: "center",
    gap: spacing.md,
  },
  mapFallbackText: {
    ...typography.body,
    color: colors.textMuted,
  },
  topOverlay: {
    position: "absolute",
    left: 0,
    right: 0,
    zIndex: 20,
    gap: spacing.md,
  },
  sheetContainer: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    paddingBottom: BOTTOM_NAV_CLEARANCE,
    zIndex: 30,
  },
});
