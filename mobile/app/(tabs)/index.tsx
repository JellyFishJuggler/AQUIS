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
} from "react-native";
import { WebView } from "react-native-webview";
import { useRouter } from "expo-router";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { useStations, useFleetForecasts, useApiHealth } from "@/hooks";
import { fetchStationFacts, fetchForecast, fetchStationSeries } from "@/services/api";
import { getStoredUserName } from "@/utils/onboarding";
import { colors, typography } from "@/constants/colors";
import { spacing, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import StationDetailSheet from "@/features/map/components/StationDetailSheet";
import { MapHeader } from "@/features/map/components/MapHeader";
import {
  MapSearchAndFilters,
  type MapSeverityFilter,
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
        return { station: s, fleetItem, severity, isDelayed };
      });
  }, [stations, fleetMap, reconciledMap, datasetLast]);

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

  const filteredStations = useMemo(() => {
    let list = enrichedStations;
    if (activeFilter !== "all") {
      list = list.filter((item) => item.severity.tier === activeFilter);
    }
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase().trim();
      list = list.filter(
        ({ station: s }) =>
          s.station.toLowerCase().includes(q) ||
          s.district.toLowerCase().includes(q) ||
          (s.slug ?? "").toLowerCase().includes(q)
      );
    }
    return list;
  }, [enrichedStations, activeFilter, searchQuery]);

  const handleStationTap = useCallback(
    async (slug: string) => {
      const tapId = ++activeTapId.current;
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

        // Delayed-feed stations (>45d since datasetLast): fetch their own latest 45d series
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
              // Keep empty series if historical series request fails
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
          onSearchChange={setSearchQuery}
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
