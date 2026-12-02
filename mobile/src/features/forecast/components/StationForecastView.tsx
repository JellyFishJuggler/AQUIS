import React, { useMemo } from "react";
import {
  View,
  Text,
  ScrollView,
  TouchableOpacity,
  StyleSheet,
  StatusBar,
  ActivityIndicator,
} from "react-native";
import { useRouter } from "expo-router";
import { Ionicons } from "@expo/vector-icons";
import { setPendingSlug } from "@/utils/pendingSlug";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { ForecastChart } from "@/components/charts/ForecastChart";
import { colors } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import type { StationDetailResponse } from "@/types/api";
import type { ForecastResponse } from "@/types/forecast";
import type { StationListItem } from "@/types/station";
import type { HookError } from "@/hooks";
import {
  CONFIDENCE_COLORS,
  DIRECTION_COLORS,
  strengthLabel,
  confLevelLabel,
} from "../utils/forecastHelpers";
import { formatIstTimestamp } from "@/utils/timezone";
import { classifyDepthMbgl } from "@/features/map/utils/severity";
import {
  resolveStationSheetState,
  type SeriesPointRaw,
} from "@/features/map/utils/telemetry";

interface StationForecastViewProps {
  selectedSlug: string;
  station: StationListItem | undefined;
  facts: StationDetailResponse | null;
  factsLoading: boolean;
  forecast: ForecastResponse | null;
  fcLoading: boolean;
  forecastError: HookError | null;
  recentSeries?: SeriesPointRaw[] | null;
  seriesLoading?: boolean;
  datasetLast?: string | null;
  onBack: () => void;
}

export function StationForecastView({
  selectedSlug,
  station,
  facts,
  factsLoading,
  forecast,
  fcLoading,
  forecastError,
  recentSeries = null,
  seriesLoading = false,
  datasetLast = null,
  onBack,
}: StationForecastViewProps) {
  const insets = useSafeAreaInsets();
  const router = useRouter();

  const isLoading = factsLoading || fcLoading || seriesLoading;
  const hasError = !facts && !factsLoading;
  const hasForecastData = forecast != null && !forecastError;
  const hasForecastError = !fcLoading && forecastError != null;

  const resolved = useMemo(
    () =>
      resolveStationSheetState({
        stationDetail: facts,
        forecast,
        recentSeries,
        datasetLast,
      }),
    [facts, forecast, recentSeries, datasetLast]
  );

  const forecastAny = forecast as any;
  const anchorGwl = resolved.effectiveRawGwl ?? forecastAny?.anchor_gwl ?? facts?.last ?? 0;
  const rawDay30Pred =
    resolved.day30Depth ??
    forecast?.trajectory_30d?.level ??
    facts?.forecast?.day30_pred ??
    null;
  const currentSigned =
    resolved.effectiveRawGwl != null && Number.isFinite(resolved.effectiveRawGwl)
      ? -Math.abs(resolved.effectiveRawGwl)
      : facts?.last != null && Number.isFinite(facts.last)
      ? -Math.abs(facts.last)
      : null;
  const day30Pred =
    rawDay30Pred != null && Number.isFinite(rawDay30Pred)
      ? -Math.abs(rawDay30Pred)
      : null;
  const change30d =
    day30Pred != null && currentSigned != null
      ? day30Pred - currentSigned
      : (resolved.change30d ?? facts?.forecast?.change_30d_pred ?? 0);
  const direction = facts?.forecast?.direction ?? "stable";
  const isRising = change30d >= 0;
  const trajectory = forecastAny?.trajectory ?? [];
  const confLevel = confLevelLabel(forecastAny);
  const confColor = CONFIDENCE_COLORS[confLevel] ?? colors.textMuted;
  const dirColor = DIRECTION_COLORS[direction] ?? colors.textSecondary;
  const changeLabel =
    change30d >= 0 ? `+${change30d.toFixed(2)}` : change30d.toFixed(2);
  const drivers = (facts?.drivers ?? [])
    .slice()
    .sort((a: any, b: any) => Math.abs(b.corr) - Math.abs(a.corr))
    .slice(0, 5);
  const severity = classifyDepthMbgl(rawDay30Pred ?? facts?.last);

  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <ScrollView
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
      >
        <View style={{ paddingTop: insets.top + spacing.xs, paddingBottom: spacing.md }}>
          <View style={styles.topBar}>
            <TouchableOpacity onPress={onBack} style={styles.backBtn}>
              <Text style={styles.backArrow}>←</Text>
            </TouchableOpacity>
            <Text style={styles.topTitle}>30-Day Forecast</Text>
            {selectedSlug ? (
              <TouchableOpacity
                style={styles.assistantCircleBtn}
                activeOpacity={0.75}
                accessibilityLabel="Open ML Assistant for this station"
                onPress={() => {
                  setPendingSlug(selectedSlug);
                  router.push("/(tabs)/assistant");
                }}
              >
                <Ionicons name="sparkles" size={17} color={colors.onPrimary} />
              </TouchableOpacity>
            ) : null}
          </View>
        </View>

        <View style={styles.headerSection}>
          <View style={styles.sectionHeader}>
            <Text style={styles.sectionTag}>STATION FORECAST</Text>
            <Text style={styles.sectionId}>
              {selectedSlug?.split("-").pop()?.toUpperCase() ?? "—"}
            </Text>
            <Text style={styles.sectionSync}>
              Last Sync: {formatIstTimestamp(facts?.last_date ?? "")}
            </Text>
          </View>
          <Text style={styles.stationName}>
            {facts?.station ?? station?.station ?? "Station"}
          </Text>
          <Text style={styles.stationDistrict}>
            {facts?.district ?? station?.district ?? ""}
          </Text>
        </View>

        <View style={styles.tabsRow}>
          <TouchableOpacity
            style={styles.tabBtn}
            onPress={() => router.push(`/station/${selectedSlug}`)}
            activeOpacity={0.7}
          >
            <Text style={styles.tabBtnText}>Live Telemetry</Text>
          </TouchableOpacity>
          <View style={[styles.tabBtn, styles.tabBtnActive]}>
            <Text style={[styles.tabBtnText, styles.tabBtnTextActive]}>30D Forecast</Text>
          </View>
        </View>

        {isLoading ? (
          <View style={styles.loadingBox}>
            <ActivityIndicator size="large" color={colors.primary} />
            <Text style={styles.loadingText}>Loading forecast data...</Text>
          </View>
        ) : hasError ? (
          <View style={styles.errorBox}>
            <Text style={styles.errorTitle}>Station data unavailable</Text>
            <Text style={styles.errorText}>
              This station's detail data is not available.
            </Text>
            <TouchableOpacity style={styles.retryBtn} onPress={onBack}>
              <Text style={styles.retryText}>← Back to station list</Text>
            </TouchableOpacity>
          </View>
        ) : facts ? (
          <>
            <View style={styles.heroCard}>
              <View style={styles.heroTop}>
                <View>
                  <Text style={styles.heroLabel}>PREDICTED 30-DAY WATER LEVEL</Text>
                  <View style={styles.heroValueRow}>
                    <Text style={styles.heroValue}>
                      {day30Pred != null ? day30Pred.toFixed(2) : "N/A"}
                    </Text>
                    {day30Pred != null && (
                      <Text style={styles.heroUnit}> mbgl</Text>
                    )}
                    {day30Pred != null && (
                      <View
                        style={[
                          styles.heroChange,
                          {
                            backgroundColor: isRising
                              ? colors.positiveBg
                              : colors.negativeBg,
                          },
                        ]}
                      >
                        <Text
                          style={[
                            styles.heroChangeText,
                            {
                              color: isRising
                                ? colors.positiveText
                                : colors.negativeText,
                            },
                          ]}
                        >
                          {isRising ? "↑ " : "↓ "}
                          {changeLabel}m
                        </Text>
                      </View>
                    )}
                  </View>
                </View>
                <View style={[styles.confBadge, { backgroundColor: confColor + "20" }]}>
                  <View style={[styles.confDot, { backgroundColor: confColor }]} />
                  <Text style={[styles.confText, { color: confColor }]}>
                    • {confLevel} CONFIDENCE
                  </Text>
                </View>
              </View>

              <View style={styles.detailRow}>
                <View style={styles.detailCol}>
                  <Text style={styles.detailLabel}>Direction</Text>
                  <Text style={[styles.detailValue, { color: dirColor }]}>
                    {isRising
                      ? "↗ Expected rise"
                      : direction === "expected decline" || direction === "declining"
                      ? "↘ Expected decline"
                      : "→ Stable"}
                  </Text>
                </View>
                <View style={styles.detailCol}>
                  <Text style={styles.detailLabel}>Depth Severity</Text>
                  <Text style={[styles.detailValue, { color: severity.textColor }]}>
                    {severity.label} ({severity.rangeLabel})
                  </Text>
                </View>
              </View>
            </View>

            <View style={styles.chartCard}>
              {hasForecastData ? (
                <ForecastChart
                  trajectory={trajectory}
                  anchor={anchorGwl}
                  stationName={station?.station}
                />
              ) : (
                <View style={styles.chartEmpty}>
                  <Text style={styles.chartEmptyTitle}>Forecast not available right now</Text>
                  <Text style={styles.chartEmptyText}>
                    {hasForecastError
                      ? "Recent telemetry updates from the government monitoring server are not available for this station yet."
                      : "Recent telemetry updates from the government monitoring server are not available for this station yet."}
                  </Text>
                </View>
              )}
            </View>

            {drivers.length > 0 && (
              <View style={styles.driversCard}>
                <View style={styles.driversHeader}>
                  <Text style={styles.driversTitle}>Affecting Factors</Text>
                  <Text style={styles.driversSort}>Label ↓</Text>
                </View>
                {drivers.map((d: any, i: number) => {
                  const absCorr = Math.abs(d.corr);
                  const corrColor =
                    d.corr > 0
                      ? colors.positive
                      : d.corr < 0
                      ? colors.negative
                      : colors.textSecondary;
                  const barPct = Math.min(absCorr * 100, 100);
                  return (
                    <View key={i} style={styles.driverRow}>
                      <View style={styles.driverTop}>
                        <Text style={styles.driverName}>
                          {String(d.driver ?? "").replace(/_/g, " ")}
                        </Text>
                        <Text style={[styles.driverCorr, { color: corrColor }]}>
                          {d.corr > 0 ? "+" : ""}
                          {d.corr.toFixed(2)} r
                        </Text>
                      </View>
                      <View style={styles.driverBarBg}>
                        <View
                          style={[
                            styles.driverBarFill,
                            { width: `${barPct}%` as any, backgroundColor: corrColor },
                          ]}
                        />
                      </View>
                      <Text style={styles.driverMeta}>
                        p = {d.p < 0.001 ? "< 0.001" : d.p.toFixed(3)} ({strengthLabel(d.corr)}{" "}
                        {d.corr > 0 ? "pos" : "neg"})
                      </Text>
                    </View>
                  );
                })}

                <TouchableOpacity
                  style={styles.moreBtn}
                  activeOpacity={0.7}
                  onPress={() => router.push(`/drivers/${selectedSlug}`)}
                >
                  <Text style={styles.moreBtnText}>Get more information per driver</Text>
                  <Text style={styles.moreBtnArrow}>→</Text>
                </TouchableOpacity>
              </View>
            )}
          </>
        ) : null}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  scrollContent: { paddingBottom: BOTTOM_NAV_CLEARANCE },
  topBar: {
    flexDirection: "row",
    alignItems: "center",
    marginHorizontal: spacing.md,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderRadius: 20,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
    gap: spacing.sm,
    ...elevation.medium,
  },
  backBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: colors.primaryLight,
    justifyContent: "center",
    alignItems: "center",
    borderWidth: 1,
    borderColor: colors.border,
  },
  backArrow: { fontSize: 18, color: colors.textPrimary },
  topTitle: {
    fontSize: 18,
    fontWeight: "600",
    color: colors.textPrimary,
    flex: 1,
  },
  assistantCircleBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
    ...elevation.low,
  },
  tabsRow: {
    flexDirection: "row",
    marginHorizontal: spacing.lg,
    marginBottom: spacing.md,
    backgroundColor: colors.surface,
    borderRadius: 20,
    padding: spacing.xs,
    gap: spacing.xs,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  tabBtn: {
    flex: 1,
    paddingVertical: spacing.sm + 2,
    paddingHorizontal: spacing.md,
    borderRadius: 16,
    alignItems: "center",
  },
  tabBtnActive: {
    backgroundColor: colors.primary,
  },
  tabBtnText: { fontSize: 13, fontWeight: "500", color: colors.textMuted },
  tabBtnTextActive: { color: colors.onPrimary, fontWeight: "700" },
  chipsRow: {
    flexDirection: "row",
    paddingHorizontal: spacing.lg,
    gap: spacing.xs,
    marginTop: spacing.sm,
    marginBottom: spacing.md,
  },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surface,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    marginRight: spacing.sm,
    gap: spacing.xs,
    borderWidth: 1,
    borderColor: colors.border,
  },
  chipDot: { width: 8, height: 8, borderRadius: 4 },
  chipText: { fontSize: 12, fontWeight: "600", color: colors.textPrimary },
  chipCount: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 2,
    marginLeft: spacing.xs,
  },
  chipCountText: { fontSize: 10, fontWeight: "bold", color: colors.textSecondary },
  loadingBox: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
    paddingVertical: 60,
    gap: spacing.md,
  },
  loadingText: { fontSize: 14, color: colors.textMuted },
  errorBox: {
    alignItems: "center",
    paddingVertical: 40,
    paddingHorizontal: spacing.xl,
    gap: spacing.md,
  },
  errorTitle: { fontSize: 18, fontWeight: "600", color: colors.textPrimary, textAlign: "center" },
  errorText: { fontSize: 14, color: colors.textMuted, textAlign: "center", lineHeight: 20 },
  retryBtn: {
    backgroundColor: colors.primary,
    borderRadius: radii.md,
    paddingHorizontal: spacing.xl,
    paddingVertical: spacing.md,
    marginTop: spacing.sm,
  },
  retryText: { fontSize: 14, fontWeight: "600", color: colors.onPrimary },
  headerSection: {
    marginHorizontal: spacing.lg,
    marginBottom: spacing.md,
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: 20,
    padding: spacing.md,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  sectionHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.xs,
  },
  sectionTag: {
    fontSize: 11,
    fontWeight: "bold",
    color: colors.primary,
    letterSpacing: 0.06,
  },
  sectionId: {
    fontSize: 10,
    fontWeight: "700",
    color: colors.textMuted,
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.sm,
    paddingHorizontal: spacing.sm,
    paddingVertical: 2,
  },
  sectionSync: { fontSize: 11, color: colors.textMuted },
  stationName: { fontSize: 22, fontWeight: "bold", color: colors.textPrimary },
  stationDistrict: { fontSize: 14, color: colors.textSecondary, marginTop: 2 },
  heroCard: {
    marginHorizontal: spacing.lg,
    backgroundColor: colors.surface,
    borderRadius: 20,
    padding: spacing.lg,
    marginBottom: spacing.md,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.medium,
  },
  heroTop: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
    marginBottom: spacing.sm,
  },
  heroLabel: {
    fontSize: 10,
    fontWeight: "bold",
    color: colors.textSecondary,
    letterSpacing: 0.05,
    marginBottom: spacing.xs,
  },
  heroValueRow: {
    flexDirection: "row",
    alignItems: "center",
    flexWrap: "wrap",
    gap: spacing.sm,
  },
  heroValue: { fontSize: 32, fontWeight: "bold", color: colors.textPrimary },
  heroUnit: { fontSize: 14, color: colors.textMuted },
  confBadge: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xs,
    borderRadius: radii.full,
    gap: spacing.xxs,
  },
  confDot: { width: 6, height: 6, borderRadius: 3 },
  confText: { fontSize: 10, fontWeight: "bold", letterSpacing: 0.04 },
  heroChange: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs + 1,
  },
  heroChangeText: { fontSize: 13, fontWeight: "bold" },
  anchorRow: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: colors.border,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    marginBottom: spacing.sm,
    flexWrap: "wrap",
  },
  anchorLabel: { fontSize: 12, color: colors.textSecondary, fontWeight: "500" },
  anchorValue: { fontSize: 12, color: colors.textPrimary, fontWeight: "bold" },
  anchorTime: { fontSize: 11, color: colors.textMuted },
  detailRow: { flexDirection: "row", gap: spacing.lg, marginBottom: spacing.xs },
  detailCol: { flex: 1 },
  detailLabel: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.textSecondary,
    letterSpacing: 0.04,
    marginBottom: 2,
  },
  detailValue: { fontSize: 13, fontWeight: "600", color: colors.textPrimary },
  chartCard: {
    marginHorizontal: spacing.lg,
    backgroundColor: colors.surface,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
    marginBottom: spacing.md,
    ...elevation.medium,
  },
  chartHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
    marginBottom: spacing.md,
  },
  chartTitle: { fontSize: 18, fontWeight: "bold", color: colors.textPrimary },
  chartSubtitle: { fontSize: 12, color: colors.textMuted },
  legendRow: { flexDirection: "row", gap: spacing.md },
  legendItem: { flexDirection: "row", alignItems: "center", gap: spacing.xs },
  legendLine: { width: 16, height: 3, borderRadius: 1.5 },
  legendText: { fontSize: 10, color: colors.textMuted },
  day30Card: {
    marginHorizontal: spacing.lg,
    backgroundColor: colors.surface,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
    marginBottom: spacing.md,
    ...elevation.low,
  },
  day30Top: { flexDirection: "row", alignItems: "center", gap: spacing.sm, marginBottom: spacing.xs },
  day30Dot: { width: 10, height: 10, borderRadius: 5 },
  day30Title: { fontSize: 16, fontWeight: "bold", color: colors.textPrimary },
  day30Envelope: { fontSize: 12, color: colors.textSecondary },
  driversCard: {
    marginHorizontal: spacing.lg,
    backgroundColor: colors.surface,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
    marginBottom: spacing.md,
    ...elevation.medium,
  },
  driversHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.md,
  },
  driversTitle: { fontSize: 18, fontWeight: "bold", color: colors.textPrimary },
  driversSort: { fontSize: 12, color: colors.textMuted, fontWeight: "500" },
  driverRow: { marginBottom: spacing.md },
  driverTop: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.xxs,
  },
  driverName: { fontSize: 14, fontWeight: "600", color: colors.textPrimary },
  driverCorr: { fontSize: 13, fontWeight: "bold" },
  driverBarBg: {
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.border,
    marginBottom: 4,
  },
  driverBarFill: { height: 4, borderRadius: 2 },
  driverMeta: { fontSize: 11, color: colors.textMuted },
  moreBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: colors.primary,
    borderRadius: 20,
    paddingVertical: spacing.lg,
    paddingHorizontal: spacing.xl,
    gap: spacing.sm,
    marginTop: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  moreBtnText: { fontSize: 14, fontWeight: "bold", color: colors.onPrimary },
  moreBtnArrow: { fontSize: 16, color: colors.onPrimary, fontWeight: "bold" },
  chartEmpty: {
    paddingVertical: 32,
    paddingHorizontal: spacing.lg,
    alignItems: "center",
    gap: spacing.sm,
  },
  chartEmptyTitle: {
    fontSize: 15,
    fontWeight: "600",
    color: colors.textSecondary,
    textAlign: "center",
  },
  chartEmptyText: {
    fontSize: 12,
    color: colors.textMuted,
    textAlign: "center",
    lineHeight: 18,
  },
});
