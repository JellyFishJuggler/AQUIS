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
import { useStations, useFleetForecasts, useApiHealth } from "@/hooks";
import { fetchStationFacts, fetchForecast } from "@/services/api";
import { getStoredUserName } from "@/utils/onboarding";
import { colors, typography } from "@/constants/colors";
import { spacing, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import StationDetailSheet from "@/features/map/components/StationDetailSheet";
import { MapHeader } from "@/features/map/components/MapHeader";
import {
  MapSearchAndFilters,
  type MapSeverityFilter,
} from "@/features/map/components/MapSearchAndFilters";
import { SeverityLegendModal } from "@/features/map/components/SeverityLegendModal";
import { LEAFLET_HTML } from "@/features/map/constants/leafletHtml";
import {
  classifyFleetStation,
  type SeverityTier,
} from "@/features/map/utils/severity";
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

export default function MapHomeScreen() {
  const router = useRouter();
  const { data: stations, loading: stationsLoading, error: stationsError } = useStations();
  const { data: fleetForecastsData, loading: fleetLoading } = useFleetForecasts(2000);
  const { data: healthData } = useApiHealth();

  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [stationDetail, setStationDetail] = useState<StationDetailResponse | null>(null);
  const [stationForecast, setStationForecast] = useState<ForecastResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [mapWebViewReady, setMapWebViewReady] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<MapSeverityFilter>("all");
  const [legendOpen, setLegendOpen] = useState(false);
  const [userName, setUserName] = useState<string | null>(null);

  const webviewRef = useRef<WebView>(null);
  const sheetY = useRef(new Animated.Value(SCREEN_H)).current;
  const sheetVisible = useRef(false);

  useEffect(() => {
    getStoredUserName().then((n) => {
      if (n && n.trim()) setUserName(n.trim());
    });
  }, []);

  const userInitials = useMemo(() => {
    if (!userName) return null;
    return userName
      .split(/\s+/)
      .map((w) => w[0])
      .join("")
      .toUpperCase()
      .slice(0, 2);
  }, [userName]);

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
    });
  }, [sheetY]);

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
        const severity = classifyFleetStation(fleetItem);
        return { station: s, fleetItem, severity };
      });
  }, [stations, fleetMap]);

  const severityCounts = useMemo(() => {
    const counts: Record<SeverityTier, number> = { ...EMPTY_COUNTS };
    for (const item of enrichedStations) {
      counts[item.severity.tier] += 1;
    }
    return counts;
  }, [enrichedStations]);

  const liveCount = enrichedStations.length - severityCounts.inactive;
  const inactiveCount = severityCounts.inactive;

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
      setSelectedSlug(slug);
      setStationDetail(null);
      setStationForecast(null);
      setLoadingDetail(true);
      showSheet();
      try {
        const [detail, fc] = await Promise.allSettled([
          fetchStationFacts(slug),
          fetchForecast(slug),
        ]);
        if (detail.status === "fulfilled") setStationDetail(detail.value);
        if (fc.status === "fulfilled") setStationForecast(fc.value);
      } catch {
        // Handled cleanly in StationDetailSheet
      } finally {
        setLoadingDetail(false);
      }
    },
    [showSheet]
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

      <MapHeader
        liveCount={liveCount}
        inactiveCount={inactiveCount}
        totalStations={enrichedStations.length}
        datasetLast={healthData?.dataset_last ?? fleetForecastsData?.generated_at ?? null}
        loading={stationsLoading || fleetLoading}
        hasError={!!stationsError}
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
          {loadingDetail && !stationDetail && !selectedFleetItem ? (
            <View style={styles.sheetLoading}>
              <View style={styles.handle} />
              <ActivityIndicator size="large" color={colors.primary} />
              <Text style={styles.sheetLoadingText}>Loading station telemetry...</Text>
            </View>
          ) : (
            <StationDetailSheet
              slug={selectedSlug}
              stationMeta={selectedStationMeta}
              fleetItem={selectedFleetItem}
              station={stationDetail}
              forecast={stationForecast}
              datasetLast={healthData?.dataset_last ?? fleetForecastsData?.generated_at ?? null}
              onClose={hideSheet}
              onMoreInfo={() => {
                const targetSlug = selectedSlug;
                hideSheet();
                if (targetSlug) router.push(`/station/${targetSlug}`);
              }}
            />
          )}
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
  sheetContainer: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    paddingBottom: BOTTOM_NAV_CLEARANCE,
    zIndex: 30,
  },
  handle: {
    width: 44,
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.borderStrong,
    alignSelf: "center",
    marginTop: spacing.sm,
    marginBottom: spacing.md,
  },
  sheetLoading: {
    backgroundColor: colors.glassSurfaceStrong,
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    borderWidth: 1,
    borderBottomWidth: 0,
    borderColor: colors.glassBorder,
    padding: spacing.xl,
    alignItems: "center",
    gap: spacing.md,
    ...elevation.high,
  },
  sheetLoadingText: {
    ...typography.body,
    color: colors.textSecondary,
    fontWeight: "600",
  },
});
