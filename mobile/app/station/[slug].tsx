import React, { useMemo, useState } from "react";
import {
  View,
  Text,
  ScrollView,
  TouchableOpacity,
  StyleSheet,
  StatusBar,
  ActivityIndicator,
} from "react-native";
import { useLocalSearchParams, useRouter } from "expo-router";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import {
  useApiHealth,
  useFleetForecasts,
  useForecast,
  useStationFactsBySlug,
  useStationSeries,
  useStations,
} from "@/hooks";
import BottomNav from "@/components/ui/BottomNav";
import { EmptyState } from "@/components/ui/EmptyState";
import { RealSeriesChart } from "@/features/stations/components/RealSeriesChart";
import { useDistrictRank } from "@/features/stations/hooks/useDistrictRank";
import { STALE_AGE_DAYS } from "@/features/map/utils/severity";
import {
  parseApiTimestampMs,
  resolveStationSheetState,
} from "@/features/map/utils/telemetry";
import { useSafeAreaInsets } from "react-native-safe-area-context";

function TabButton({
  label,
  active,
  onPress,
}: {
  label: string;
  active: boolean;
  onPress: () => void;
}) {
  return (
    <TouchableOpacity
      style={[styles.tabBtn, active && styles.tabBtnActive]}
      onPress={onPress}
      activeOpacity={0.7}
    >
      <Text style={[styles.tabBtnText, active && styles.tabBtnTextActive]}>
        {label}
      </Text>
    </TouchableOpacity>
  );
}

export default function StationDetailScreen() {
  const insets = useSafeAreaInsets();
  const { slug } = useLocalSearchParams<{ slug: string }>();
  const router = useRouter();
  const [activeTab, setActiveTab] = useState<"live" | "forecast">("live");
  const { data: stations } = useStations();
  const { data: healthData } = useApiHealth();
  const { data: fleetData } = useFleetForecasts(2000);
  const { data: facts, loading, error, refetch } = useStationFactsBySlug(
    slug ?? null
  );
  const { data: forecast } = useForecast(slug ?? null);
  const districtRank = useDistrictRank(slug, facts, stations);

  const datasetLast = healthData?.dataset_last ?? fleetData?.generated_at ?? null;
  const seriesWindow = useMemo(() => {
    const refMs = parseApiTimestampMs(datasetLast) ?? Date.now();
    return {
      from: new Date(refMs - STALE_AGE_DAYS * 86_400_000).toISOString().split("T")[0],
      to: new Date(refMs).toISOString().split("T")[0],
    };
  }, [datasetLast]);

  const { data: recentSeriesData, loading: recentSeriesLoading } = useStationSeries(
    slug ?? null,
    {
      drivers: ["rain"],
      from: seriesWindow.from,
      to: seriesWindow.to,
      limit: 300,
    }
  );

  const fleetItem = useMemo(
    () => (slug ? fleetData?.forecasts?.find((f) => f.slug === slug) : undefined),
    [fleetData, slug]
  );

  const resolved = useMemo(
    () =>
      resolveStationSheetState({
        fleetItem,
        stationDetail: facts,
        forecast,
        recentSeries: recentSeriesLoading ? null : recentSeriesData?.points ?? [],
        datasetLast,
      }),
    [fleetItem, facts, forecast, recentSeriesData, recentSeriesLoading, datasetLast]
  );

  if (loading || (recentSeriesLoading && !recentSeriesData)) {
    return (
      <View style={styles.screen}>
        <StatusBar
          barStyle="dark-content"
          backgroundColor={colors.background}
        />
        <EmptyState title="Loading station..." loading />
      </View>
    );
  }

  if (error && !facts) {
    return (
      <View style={styles.screen}>
        <StatusBar
          barStyle="dark-content"
          backgroundColor={colors.background}
        />
        <View style={{ paddingTop: insets.top + spacing.xs, paddingBottom: spacing.xs }}>
          <View style={styles.topBar}>
          <TouchableOpacity
            onPress={() => router.back()}
            style={styles.backBtn}
          >
            <Text style={styles.backArrow}>←</Text>
          </TouchableOpacity>
          </View>
        </View>
        <EmptyState
          title={error.status === 404 ? "Station not found" : "Station unavailable"}
          message={error.body?.detail ?? error.body?.error ?? "Unknown error"}
          onRetry={refetch}
        />
      </View>
    );
  }

  const signedLevel = resolved.effectiveRawGwl ?? facts?.last ?? 0;
  const level = Math.abs(signedLevel);
  const anchorGwl =
    resolved.forecastAvailable && forecast?.anchor_gwl != null
      ? Math.abs(forecast.anchor_gwl)
      : level;
  const anchorTime = resolved.effectiveLastDate ?? forecast?.anchor_time ?? "";
  const change30d = resolved.forecastAvailable ? (resolved.change30d ?? 0) : 0;
  const direction = resolved.directionLabel ?? "stable";
  const isRising = direction === "rising";
  const isDeclining = direction === "declining";
  const scarcity = !resolved.hasWaterData
    ? "No Data"
    : resolved.isDelayedFeed
    ? "Delayed Sync"
    : facts?.precautions?.[0]?.level === "watch"
    ? "Watch"
    : "Safe";

  const districtCtx = facts?.district_context;
  const districtMedianSigned = districtCtx?.median ?? facts?.district_median ?? 0;
  const districtMedian = Math.abs(districtMedianSigned);
  const diffFromMedian = level - districtMedian;
  const isDeeperThanMedian = diffFromMedian > 0;
  const minSigned = districtCtx?.min_level ?? 0;
  const maxSigned = districtCtx?.max_level ?? 1;
  const signedSpan = maxSigned - minSigned || 1;
  const isAboveMedianSigned = signedLevel > districtMedianSigned;

  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <ScrollView
        style={styles.scroll}
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
      >
        <View style={{ paddingTop: insets.top + spacing.xs, paddingBottom: spacing.xs }}>
          <View style={styles.topBar}>
          <TouchableOpacity
            onPress={() => router.back()}
            style={styles.backBtn}
          >
            <Text style={styles.backArrow}>←</Text>
          </TouchableOpacity>
          <Text style={styles.topTitle}>
            {!resolved.hasWaterData
              ? "Station Offline"
              : resolved.isDelayedFeed
              ? "Station Archive & Telemetry"
              : "Live Telemetry Analysis"}
          </Text>
        </View>
        </View>

        <View style={styles.headerSection}>
          <View style={styles.headerEyebrow}>
            <Text
              style={[
                styles.headerEyebrowText,
                !resolved.hasWaterData && { color: colors.severityInactiveText },
                resolved.isDelayedFeed && { color: colors.warningDeep },
              ]}
            >
              {!resolved.hasWaterData
                ? "NO WATER-LEVEL DATA"
                : resolved.isDelayedFeed
                ? `DELAYED SYNC · ${resolved.severity.label.toUpperCase()} (${resolved.severity.rangeLabel})`
                : `LIVE TELEMETRY · ${resolved.severity.label.toUpperCase()} (${resolved.severity.rangeLabel})`}
            </Text>
          </View>
          <Text style={styles.stationName} numberOfLines={1} ellipsizeMode="tail">
            {facts?.station ?? "Station"}
          </Text>
          <Text style={styles.stationDistrict} numberOfLines={1} ellipsizeMode="tail">
            {facts?.district ?? ""}
          </Text>
        </View>

        <View style={styles.tabsRow}>
          <TabButton
            label={resolved.hasLiveTelemetry ? "Live Telemetry" : "Archive Telemetry"}
            active={activeTab === "live"}
            onPress={() => setActiveTab("live")}
          />
          <TabButton
            label={resolved.forecastAvailable ? "30D Forecast" : "Forecast (N/A)"}
            active={false}
            onPress={() => router.push(`/(tabs)/forecast?slug=${slug}`)}
          />
        </View>

        <>
          <View style={styles.projectedCard}>
            <Text style={styles.projectedLabel}>
              {resolved.hasLiveTelemetry
                ? "CURRENT GROUNDWATER DEPTH"
                : "LAST RECORDED GROUNDWATER DEPTH"}
            </Text>
            <View style={styles.projectedRow}>
              <Text style={styles.projectedValue}>
                {level.toFixed(2)}
              </Text>
              <Text style={styles.projectedUnit}>mbgl</Text>
              {resolved.forecastAvailable ? (
                <View
                  style={[
                    styles.changeBadge,
                    {
                      backgroundColor: isRising
                        ? colors.positiveBg
                        : colors.negativeBg,
                    },
                  ]}
                >
                  <Text
                    style={[
                      styles.changeBadgeText,
                      {
                        color: isRising ? colors.positive : colors.negative,
                      },
                    ]}
                  >
                    {isRising ? "↑" : "↓"} {Math.abs(change30d).toFixed(2)}m
                  </Text>
                </View>
              ) : (
                <View
                  style={[
                    styles.changeBadge,
                    { backgroundColor: colors.severityInactiveBg },
                  ]}
                >
                  <Text
                    style={[
                      styles.changeBadgeText,
                      { color: colors.severityInactiveText },
                    ]}
                  >
                    {resolved.hasLiveTelemetry
                      ? "No 30D Forecast"
                      : "Telemetry Outdated"}
                  </Text>
                </View>
              )}
            </View>

            <View style={styles.anchorRow}>
              <Text style={styles.anchorIcon}>🎯</Text>
              <Text style={styles.anchorLabel}>
                {resolved.hasLiveTelemetry ? "Latest Obs:" : "Last Gov Update:"}
              </Text>
              <Text style={styles.anchorValue}>
                {anchorGwl.toFixed(2)} mbgl
              </Text>
              <Text style={styles.anchorTime}>{anchorTime}</Text>
            </View>

            <View style={styles.metricsRow}>
              <View style={styles.metricItem}>
                <Text style={styles.metricLabel}>Forecast:</Text>
                <Text
                  style={[
                    styles.metricValue,
                    {
                      color: !resolved.forecastAvailable
                        ? colors.textMuted
                        : isRising
                        ? colors.positive
                        : isDeclining
                        ? colors.negative
                        : colors.textSecondary,
                    },
                  ]}
                >
                  {!resolved.forecastAvailable
                    ? resolved.hasLiveTelemetry
                      ? "Unavailable"
                      : "Paused (Offline)"
                    : isRising
                    ? "↑ Rising"
                    : isDeclining
                    ? "↓ Declining"
                    : "→ Stable"}
                </Text>
              </View>
              <View style={styles.metricItem}>
                <Text style={styles.metricLabel}>Status:</Text>
                <Text
                  style={[
                    styles.metricValue,
                    {
                      color: !resolved.hasLiveTelemetry
                        ? colors.severityInactiveText
                        : scarcity === "Safe"
                        ? colors.positive
                        : colors.warning,
                    },
                  ]}
                >
                  {scarcity}
                </Text>
              </View>
            </View>
          </View>

          <RealSeriesChart slug={slug ?? null} />

          <TouchableOpacity
            style={styles.driverBtn}
            activeOpacity={0.7}
            onPress={() => slug && router.push(`/drivers/${slug}`)}
          >
            <Text style={styles.driverBtnText}>
              GET MORE INFORMATION PER DRIVER
            </Text>
          </TouchableOpacity>

          {districtCtx && (
            <View style={styles.benchmarkCard}>
              <View style={styles.benchmarkHeader}>
                <Text style={styles.benchmarkIcon}>📊</Text>
                <Text style={styles.benchmarkTitle}>
                  District Hydrological{"\n"}Benchmark
                </Text>
                {districtRank ? (
                  <View style={styles.rankBadge}>
                    <Text style={styles.rankText}>
                      Rank #{districtRank.rank}/{districtRank.total}
                    </Text>
                  </View>
                ) : (
                  <View style={styles.rankBadge}>
                    <ActivityIndicator size={10} color={colors.primary} />
                  </View>
                )}
              </View>

              <Text style={styles.benchmarkCompare}>
                <Text
                  style={{
                    color: isDeeperThanMedian ? colors.warningDeep : colors.positive,
                    fontWeight: "700",
                  }}
                >
                  {Math.abs(diffFromMedian).toFixed(2)} m{" "}
                  {isDeeperThanMedian ? "deeper" : "shallower"}
                </Text>{" "}
                than {facts?.district ?? "district"} median ({districtMedian.toFixed(1)} m) across{" "}
                {districtCtx.n_stations} stations.
              </Text>

              <View style={styles.depthBar}>
                <Text style={styles.depthLabel}>
                  Min: {districtCtx.min_level?.toFixed(1) ?? "—"}m
                </Text>
                <Text style={styles.depthMedian}>
                  Median: {districtCtx.median?.toFixed(1) ?? "—"}m
                </Text>
                <Text style={styles.depthLabel}>
                  Max: {districtCtx.max_level?.toFixed(1) ?? "—"}m
                </Text>
              </View>

              <View style={styles.gaugeContainer}>
                <View style={styles.gaugeTrack}>
                  <View
                    style={[
                      styles.gaugeMedianMarker,
                      { left: "50%" },
                    ]}
                  />
                  <View
                    style={[
                      styles.gaugeFill,
                      {
                        left: isAboveMedianSigned
                          ? "50%"
                          : `${Math.min(
                              95,
                              Math.max(
                                5,
                                ((signedLevel - minSigned) / signedSpan) * 100
                              )
                            )}%`,
                        width: `${Math.min(
                          50,
                          Math.abs(((signedLevel - districtMedianSigned) / signedSpan) * 100)
                        )}%`,
                      },
                    ]}
                  />
                  <View
                    style={[
                      styles.gaugeStationDot,
                      {
                        left: `${Math.min(
                          95,
                          Math.max(
                            5,
                            ((signedLevel - minSigned) / signedSpan) * 100
                          )
                        )}%`,
                      },
                    ]}
                  />
                </View>
              </View>

              <View style={styles.clusterRow}>
                <Text style={styles.clusterLabel}>
                  Regional Cluster{"\n"}Depth
                </Text>
                <Text style={styles.clusterValue}>
                  Station: {level.toFixed(2)} mbgl (
                  {isDeeperThanMedian ? "Deeper than Median" : "Shallower than Median"})
                </Text>
              </View>
            </View>
          )}
        </>
      </ScrollView>
      <BottomNav />
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  scroll: { flex: 1 },
  scrollContent: {
    padding: spacing.lg,
    paddingBottom: BOTTOM_NAV_CLEARANCE,
    gap: spacing.md,
  },

  topBar: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderRadius: 20,
    backgroundColor: colors.glassSurfaceStrong,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.medium,
  },
  backBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: colors.glassTintBlue,
    justifyContent: "center",
    alignItems: "center",
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
  },
  backArrow: {
    fontSize: 16,
    color: colors.textPrimary,
    fontWeight: "600",
  },
  topTitle: {
    ...typography.titleMd,
    color: colors.textPrimary,
    flex: 1,
  },

  headerSection: {
    gap: spacing.xxs,
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 20,
    padding: spacing.md,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
  },
  headerEyebrow: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
  },
  headerEyebrowText: {
    ...typography.statLabel,
    color: colors.primary,
    letterSpacing: 0.06,
  },
  stationName: {
    ...typography.headlineLgMobile,
    color: colors.textPrimary,
    fontSize: 22,
  },
  stationDistrict: {
    ...typography.body,
    color: colors.textMuted,
    marginTop: -spacing.xs,
  },

  tabsRow: {
    flexDirection: "row",
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    padding: spacing.xs,
    gap: spacing.xs,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
  },
  tabBtn: {
    flex: 1,
    paddingVertical: spacing.sm + 2,
    borderRadius: 16,
    alignItems: "center",
  },
  tabBtnActive: { backgroundColor: colors.primary },
  tabBtnText: { ...typography.labelMd, color: colors.textMuted },
  tabBtnTextActive: { color: colors.onPrimary, fontWeight: "700" },

  projectedCard: {
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.medium,
  },
  projectedLabel: {
    ...typography.statLabel,
    color: colors.textSecondary,
    letterSpacing: 0.06,
    marginBottom: spacing.xs,
  },
  projectedRow: {
    flexDirection: "row",
    alignItems: "baseline",
    gap: spacing.sm,
    marginBottom: spacing.md,
  },
  projectedValue: {
    ...typography.metricDisplay,
    color: colors.textPrimary,
    fontSize: 36,
  },
  projectedUnit: { ...typography.body, color: colors.textMuted },
  changeBadge: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs,
  },
  changeBadgeText: { ...typography.labelSm, fontWeight: "700" },

  anchorRow: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
    padding: spacing.md,
    gap: spacing.sm,
    marginBottom: spacing.md,
  },
  anchorIcon: { fontSize: 16 },
  anchorLabel: { ...typography.bodySm, color: colors.textSecondary },
  anchorValue: {
    ...typography.bodySm,
    color: colors.textPrimary,
    fontWeight: "700",
    flex: 1,
  },
  anchorTime: { ...typography.bodySm, color: colors.textMuted, fontSize: 10 },

  metricsRow: { flexDirection: "row", gap: spacing.lg },
  metricItem: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    flex: 1,
  },
  metricLabel: { ...typography.bodySm, color: colors.textSecondary },
  metricValue: {
    ...typography.bodySm,
    color: colors.textPrimary,
    fontWeight: "600",
  },

  driverBtn: {
    backgroundColor: colors.primary,
    borderRadius: 20,
    paddingVertical: spacing.lg,
    alignItems: "center",
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.medium,
  },
  driverBtnText: {
    ...typography.statLabel,
    color: colors.onPrimary,
    letterSpacing: 0.06,
  },

  benchmarkCard: {
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    gap: spacing.md,
    ...elevation.medium,
  },
  benchmarkHeader: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  benchmarkIcon: { fontSize: 16 },
  benchmarkTitle: {
    ...typography.titleMd,
    color: colors.textPrimary,
    flex: 1,
  },
  rankBadge: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.sm,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs,
  },
  rankText: {
    ...typography.labelSm,
    color: colors.primary,
    fontWeight: "700",
    fontSize: 10,
  },
  benchmarkCompare: {
    ...typography.body,
    color: colors.textSecondary,
    lineHeight: 22,
  },

  depthBar: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  depthLabel: { ...typography.bodySm, color: colors.textMuted, fontSize: 10 },
  depthMedian: {
    ...typography.bodySm,
    color: colors.textPrimary,
    fontWeight: "700",
  },

  gaugeContainer: { paddingVertical: spacing.sm },
  gaugeTrack: {
    height: 8,
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: 4,
    position: "relative",
    overflow: "visible",
  },
  gaugeFill: {
    position: "absolute",
    top: 0,
    height: 8,
    backgroundColor: colors.primary,
    borderRadius: 4,
    opacity: 0.3,
  },
  gaugeStationDot: {
    position: "absolute",
    top: -4,
    width: 16,
    height: 16,
    borderRadius: 8,
    backgroundColor: colors.primary,
    borderWidth: 3,
    borderColor: colors.surface,
    marginLeft: -8,
  },
  gaugeMedianMarker: {
    position: "absolute",
    top: -2,
    width: 2,
    height: 12,
    backgroundColor: colors.textSecondary,
    marginLeft: -1,
    zIndex: 2,
  },

  clusterRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  clusterLabel: { ...typography.bodySm, color: colors.textMuted, flex: 1 },
  clusterValue: {
    ...typography.bodySm,
    color: colors.primary,
    fontWeight: "700",
    textAlign: "right",
  },
});
