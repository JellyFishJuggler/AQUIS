import React from "react";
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

interface StationForecastViewProps {
  selectedSlug: string;
  station: StationListItem | undefined;
  facts: StationDetailResponse | null;
  factsLoading: boolean;
  forecast: ForecastResponse | null;
  fcLoading: boolean;
  forecastError: HookError | null;
  stationCounts: { safe: number; caution: number };
  zone: string;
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
  stationCounts,
  zone,
  onBack,
}: StationForecastViewProps) {
  const insets = useSafeAreaInsets();
  const router = useRouter();

  const isLoading = factsLoading || fcLoading;
  const hasError = !facts && !factsLoading;
  const hasForecastData = forecast != null && !forecastError;
  const hasForecastError = !fcLoading && forecastError != null;

  const level = facts?.last ?? 0;
  const forecastAny = forecast as any;
  const anchorGwl = forecastAny?.anchor_gwl ?? level;
  const anchorTime = forecastAny?.anchor_time ?? facts?.last_date ?? "";
  const day30Pred =
    forecast?.trajectory_30d?.level ?? facts?.forecast?.day30_pred ?? null;
  const change30d = facts?.forecast?.change_30d_pred ?? 0;
  const direction = facts?.forecast?.direction ?? "stable";
  const isRising = direction === "expected rise" || direction === "rising";
  const bandHalf = facts?.forecast?.band_half ?? 0;
  const q05 = facts?.forecast?.q05_level ?? level - bandHalf;
  const q95 = facts?.forecast?.q95_level ?? level + bandHalf;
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
  const category =
    zone === "safe" ? "stable" : zone === "unknown" ? "unreliable" : zone;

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
          <Text style={styles.stationName} numberOfLines={1} ellipsizeMode="tail">
            {facts?.station ?? station?.station ?? "Station"}
          </Text>
          <Text style={styles.stationDistrict} numberOfLines={1} ellipsizeMode="tail">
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

        <View style={styles.chipsRow}>
          <View style={[styles.chip, { backgroundColor: colors.positiveBg }]}>
            <View style={[styles.chipDot, { backgroundColor: colors.positive }]} />
            <Text style={[styles.chipText, { color: colors.positiveText }]}>
              Safe / Nominal
            </Text>
            <View style={[styles.chipCount, { backgroundColor: colors.positiveBorder }]}>
              <Text style={[styles.chipCountText, { color: colors.positiveText }]}>
                {stationCounts.safe}
              </Text>
            </View>
          </View>
          <View style={[styles.chip, { backgroundColor: colors.negativeBg }]}>
            <View style={[styles.chipDot, { backgroundColor: colors.negative }]} />
            <Text style={[styles.chipText, { color: colors.negativeText }]}>
              Caution / Depleting
            </Text>
            <View style={[styles.chipCount, { backgroundColor: colors.negativeBorder }]}>
              <Text style={[styles.chipCountText, { color: colors.negativeText }]}>
                {stationCounts.caution}
              </Text>
            </View>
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
                  <Text style={styles.heroLabel}>PROJECTED AQUIFER LEVEL</Text>
                  <View style={styles.heroValueRow}>
                    <Text style={styles.heroValue}>{level.toFixed(2)}</Text>
                    <Text style={styles.heroUnit}> mbgl</Text>
                  </View>
                </View>
                <View style={[styles.confBadge, { backgroundColor: confColor + "20" }]}>
                  <View style={[styles.confDot, { backgroundColor: confColor }]} />
                  <Text style={[styles.confText, { color: confColor }]}>
                    • {confLevel} CONFIDENCE
                  </Text>
                </View>
              </View>

              {day30Pred != null && (
                <View
                  style={[
                    styles.heroChange,
                    { backgroundColor: isRising ? colors.positiveBg : colors.negativeBg },
                  ]}
                >
                  <Text
                    style={[
                      styles.heroChangeText,
                      { color: isRising ? colors.positiveText : colors.negativeText },
                    ]}
                  >
                    {changeLabel}m {isRising ? "↑" : "↓"}
                  </Text>
                </View>
              )}

              <View style={styles.anchorRow}>
                <Text style={styles.anchorLabel}>Anchor GWL:</Text>
                <Text style={styles.anchorValue}> {anchorGwl.toFixed(2)} mbgl</Text>
                <Text style={styles.anchorTime}> {formatIstTimestamp(anchorTime)}</Text>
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
                  <Text style={styles.detailLabel}>Water Scarcity</Text>
                  <Text style={styles.detailValue}>{category}</Text>
                </View>
              </View>
            </View>

            <View style={styles.chartCard}>
              <View style={styles.chartHeader}>
                <View>
                  <Text style={styles.chartTitle}>Forecast</Text>
                  <Text style={styles.chartSubtitle}>30D forecast</Text>
                </View>
                {hasForecastData && (
                  <View style={styles.legendRow}>
                    <View style={styles.legendItem}>
                      <View
                        style={[styles.legendLine, { backgroundColor: colors.primaryLight }]}
                      />
                      <Text style={styles.legendText}>uncertainty</Text>
                    </View>
                    <View style={styles.legendItem}>
                      <View style={[styles.legendLine, { backgroundColor: colors.primary }]} />
                      <Text style={styles.legendText}>forecast</Text>
                    </View>
                  </View>
                )}
              </View>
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
                      ? "The prediction model hasn't generated trajectory data for this station yet."
                      : "Trajectory data not yet generated for this station."}
                  </Text>
                </View>
              )}
            </View>

            {day30Pred != null && (
              <View style={styles.day30Card}>
                <View style={styles.day30Top}>
                  <View style={[styles.day30Dot, { backgroundColor: confColor }]} />
                  <Text style={styles.day30Title}>Day 30: {day30Pred.toFixed(2)}m</Text>
                </View>
                <Text style={styles.day30Envelope}>
                  90% Envelope: q05: {q05.toFixed(2)}m | q95: {q95.toFixed(2)}m
                </Text>
              </View>
            )}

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
                        <Text style={styles.driverName}>{d.driver}</Text>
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
    backgroundColor: colors.glassSurfaceStrong,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    gap: spacing.sm,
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
  backArrow: { fontSize: 18, color: colors.textPrimary },
  topTitle: {
    fontSize: 18,
    fontWeight: "600",
    color: colors.textPrimary,
    flex: 1,
  },
  tabsRow: {
    flexDirection: "row",
    marginHorizontal: spacing.lg,
    marginBottom: spacing.md,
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
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 20,
    padding: spacing.md,
    borderWidth: 1,
    borderColor: colors.glassBorder,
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
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    padding: spacing.lg,
    marginBottom: spacing.md,
    borderWidth: 1,
    borderColor: colors.glassBorder,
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
  heroValueRow: { flexDirection: "row", alignItems: "baseline" },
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
    alignSelf: "flex-start",
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
    marginBottom: spacing.sm,
  },
  heroChangeText: { fontSize: 13, fontWeight: "bold" },
  anchorRow: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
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
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.glassBorder,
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
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.glassBorder,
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
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.glassBorder,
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
    borderColor: colors.glassBorder,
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
