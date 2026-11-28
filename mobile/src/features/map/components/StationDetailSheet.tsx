import React, { useMemo } from "react";
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Dimensions,
  ScrollView,
  ActivityIndicator,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import type { FleetForecastItem, StationDetailResponse } from "@/types/api";
import type { ForecastResponse } from "@/types/forecast";
import type { StationListItem } from "@/types/station";
import { formatIstDate, formatRelativeTime } from "@/utils/timezone";
import {
  parseApiTimestampMs,
  resolveStationSheetState,
  type SeriesPointRaw,
} from "../utils/telemetry";
import { StationMiniChart } from "./StationMiniChart";

const { height: SCREEN_H } = Dimensions.get("window");

interface Props {
  slug: string;
  stationMeta?: StationListItem;
  fleetItem?: FleetForecastItem;
  station: StationDetailResponse | null;
  forecast: ForecastResponse | null;
  recentSeries: SeriesPointRaw[] | null;
  loading?: boolean;
  datasetLast?: string | null;
  onClose: () => void;
  onMoreInfo: () => void;
}

function safeFormatIstDate(iso: string | null): string {
  if (!iso) return "Unknown date";
  const ms = parseApiTimestampMs(iso);
  if (ms == null) return iso;
  return formatIstDate(new Date(ms).toISOString());
}

export default function StationDetailSheet({
  slug,
  stationMeta,
  fleetItem,
  station,
  forecast,
  recentSeries,
  loading = false,
  datasetLast,
  onClose,
  onMoreInfo,
}: Props) {
  const stationName =
    station?.station ?? fleetItem?.station ?? stationMeta?.station ?? "Station";
  const districtName =
    station?.district ?? fleetItem?.district ?? stationMeta?.district ?? "District";

  const resolved = useMemo(
    () =>
      resolveStationSheetState({
        fleetItem,
        stationDetail: station,
        forecast,
        recentSeries,
        datasetLast,
      }),
    [fleetItem, station, forecast, recentSeries, datasetLast]
  );

  // Wait cleanly while fetching telemetry + series so active stations never flash "Offline"
  if (loading && recentSeries === null) {
    return (
      <View style={styles.sheetLoading}>
        <View style={styles.handle} />
        <View style={styles.headerRow}>
          <View style={styles.headerLeft}>
            <ActivityIndicator size="small" color={colors.primary} />
            <View>
              <Text style={styles.sheetTitle}>{stationName}</Text>
              <Text style={styles.syncSubtitle}>Verifying live gov telemetry & series...</Text>
            </View>
          </View>
          <TouchableOpacity
            style={styles.closeBtn}
            onPress={onClose}
            activeOpacity={0.75}
            accessibilityLabel="Close station sheet"
          >
            <Ionicons name="close" size={18} color={colors.textSecondary} />
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  // ── Offline / Outdated Government Station View ──────────────────────────────
  if (!resolved.hasLiveTelemetry || resolved.effectiveRawGwl == null) {
    const formattedLastDate = safeFormatIstDate(resolved.effectiveLastDate);
    const ms = parseApiTimestampMs(resolved.effectiveLastDate);
    const ageLabel =
      resolved.ageDays != null
        ? `${resolved.ageDays} days old`
        : ms != null
        ? formatRelativeTime(new Date(ms))
        : null;

    return (
      <View style={[styles.sheet, styles.sheetInactive]}>
        <View style={styles.handle} />
        <View style={styles.headerRow}>
          <View style={styles.headerLeft}>
            <View style={styles.inactiveIconBox}>
              <Ionicons
                name="cloud-offline-outline"
                size={18}
                color={colors.severityInactiveText}
              />
            </View>
            <Text style={styles.sheetTitle}>Station Telemetry Offline</Text>
          </View>
          <TouchableOpacity
            style={styles.closeBtn}
            onPress={onClose}
            activeOpacity={0.75}
            accessibilityLabel="Close station sheet"
          >
            <Ionicons name="close" size={18} color={colors.textSecondary} />
          </TouchableOpacity>
        </View>

        <View style={styles.inactiveBadgeRow}>
          <View style={styles.inactiveBadge}>
            <View style={styles.inactiveDashDot} />
            <Text style={styles.inactiveBadgeText}>GOV TELEMETRY NOT UPDATED</Text>
          </View>
        </View>

        <Text style={styles.stationNameTitle} numberOfLines={2}>
          {stationName}
        </Text>
        <Text style={styles.stationIdLine} numberOfLines={1}>
          {districtName.toUpperCase()} • {slug.toUpperCase()}
        </Text>

        <View style={styles.noticeCard}>
          <Ionicons
            name="information-circle"
            size={20}
            color={colors.warningDeep}
            style={{ marginTop: 1 }}
          />
          <View style={{ flex: 1, gap: 4 }}>
            <Text style={styles.noticeTitle}>No recent government server updates</Text>
            <Text style={styles.noticeBody}>
              This monitoring station has not received recent valid readings from the government
              (NWIC) telemetry feed. Live severity scoring and 30-day forecasting are paused until
              fresh readings resume.
            </Text>
          </View>
        </View>

        <View style={styles.archiveMetaCard}>
          <View style={styles.archiveMetaItem}>
            <Text style={styles.archiveMetaLabel}>LAST RECORDED LEVEL</Text>
            <Text style={styles.archiveMetaVal}>
              {resolved.effectiveRawGwl != null
                ? `${Math.abs(resolved.effectiveRawGwl).toFixed(2)} mbgl`
                : "Unavailable"}
            </Text>
          </View>
          <View style={styles.archiveDivider} />
          <View style={styles.archiveMetaItem}>
            <Text style={styles.archiveMetaLabel}>LAST GOV UPDATE</Text>
            <Text style={styles.archiveMetaVal}>
              {formattedLastDate}
              {ageLabel ? ` (${ageLabel})` : ""}
            </Text>
          </View>
        </View>

        <View style={styles.inactiveActions}>
          <TouchableOpacity style={styles.dismissBtn} onPress={onClose} activeOpacity={0.75}>
            <Text style={styles.dismissBtnText}>Dismiss</Text>
          </TouchableOpacity>
          {resolved.nObs > 0 && (
            <TouchableOpacity style={styles.archiveBtn} onPress={onMoreInfo} activeOpacity={0.8}>
              <Text style={styles.archiveBtnText}>Historical Archive →</Text>
            </TouchableOpacity>
          )}
        </View>
      </View>
    );
  }

  // ── Live Station View (With or Without ML Forecast) ─────────────────────────
  const level = Math.abs(resolved.effectiveRawGwl);
  const { severity } = resolved;

  const medianSubtitle =
    resolved.medianDepth == null
      ? severity.rangeLabel
      : Math.abs(level - resolved.medianDepth) < 0.3
      ? "Near district median"
      : level < resolved.medianDepth
      ? "Shallower than median"
      : "Deeper than median";

  const syncText = resolved.effectiveLastDate
    ? `Last reading: ${safeFormatIstDate(resolved.effectiveLastDate)}`
    : "Live telemetry";

  const isRising = resolved.directionLabel === "rising";
  const isDeclining = resolved.directionLabel === "declining";
  const changeVal = resolved.change30d ?? 0;
  const changeLabel = changeVal >= 0 ? `+${changeVal.toFixed(2)}` : changeVal.toFixed(2);

  return (
    <View style={styles.sheet}>
      <View style={styles.handle} />
      <ScrollView
        showsVerticalScrollIndicator={false}
        bounces={false}
        contentContainerStyle={styles.scrollContent}
      >
        <View style={styles.headerRow}>
          <View style={styles.headerLeft}>
            <View style={[styles.waveIconBox, { backgroundColor: severity.color + "18" }]}>
              <Ionicons name="water" size={18} color={severity.color} />
            </View>
            <View style={{ flex: 1 }}>
              <Text style={styles.sheetTitle}>Groundwater Status</Text>
              <Text style={styles.syncSubtitle} numberOfLines={1}>
                {syncText}
              </Text>
            </View>
          </View>
          <TouchableOpacity
            style={styles.closeBtn}
            onPress={onClose}
            activeOpacity={0.75}
            accessibilityLabel="Close station sheet"
          >
            <Ionicons name="close" size={18} color={colors.textSecondary} />
          </TouchableOpacity>
        </View>

        <View style={styles.titleMetaRow}>
          <View style={{ flex: 1 }}>
            <Text style={styles.stationNameTitle} numberOfLines={1} ellipsizeMode="tail">
              {stationName}
            </Text>
            <Text style={styles.stationIdLine} numberOfLines={1} ellipsizeMode="tail">
              {districtName.toUpperCase()} • {slug.toUpperCase()}
            </Text>
          </View>
          <View
            style={[
              styles.severityBadge,
              {
                backgroundColor: severity.bgColor,
                borderColor: severity.borderColor,
              },
            ]}
          >
            <View style={[styles.severityDot, { backgroundColor: severity.color }]} />
            <Text style={[styles.severityText, { color: severity.textColor }]}>
              {severity.label.toUpperCase()} ({severity.rangeLabel})
            </Text>
          </View>
        </View>

        <View style={styles.twoCards}>
          <View style={styles.kpiCard}>
            <View style={styles.kpiCardHeader}>
              <Text style={styles.kpiLabel}>DEPTH BELOW GROUND</Text>
              <View style={[styles.statusCircle, { backgroundColor: severity.color }]}>
                <Ionicons name="checkmark" size={10} color={colors.onPrimary} />
              </View>
            </View>
            <Text style={styles.kpiValueContainer}>
              <Text style={styles.kpiValue}>{level.toFixed(2)}</Text>
              <Text style={styles.kpiUnit}> mbgl</Text>
            </Text>
            <Text style={[styles.kpiSub, { color: severity.textColor }]} numberOfLines={1}>
              {medianSubtitle}
            </Text>
          </View>

          <View style={[styles.kpiCard, styles.kpiCardForecast]}>
            <View style={styles.kpiCardHeader}>
              <Text style={[styles.kpiLabel, { color: colors.primaryDeep }]}>30-DAY OUTLOOK</Text>
              <Ionicons
                name={
                  !resolved.forecastAvailable
                    ? "help-circle-outline"
                    : isRising
                    ? "trending-up"
                    : isDeclining
                    ? "trending-down"
                    : "remove-outline"
                }
                size={15}
                color={
                  !resolved.forecastAvailable
                    ? colors.textMuted
                    : isRising
                    ? colors.positive
                    : isDeclining
                    ? colors.negative
                    : colors.primary
                }
              />
            </View>
            {resolved.forecastAvailable && resolved.day30Depth != null ? (
              <>
                <Text style={styles.kpiValueContainer}>
                  <Text style={[styles.kpiValue, { color: colors.primary }]}>
                    {resolved.day30Depth.toFixed(2)}
                  </Text>
                  <Text style={[styles.kpiUnit, { color: colors.primary }]}> mbgl</Text>
                </Text>
                <Text style={styles.forecastSub} numberOfLines={1}>
                  <Text
                    style={[
                      styles.forecastSubValue,
                      {
                        color: isRising
                          ? colors.positiveDeep
                          : isDeclining
                          ? colors.negativeDeep
                          : colors.textSecondary,
                      },
                    ]}
                  >
                    {changeLabel}m
                  </Text>
                  <Text style={styles.forecastSubText}>
                    {" "}
                    {isRising ? "recovery" : isDeclining ? "decline" : "steady"}
                  </Text>
                </Text>
              </>
            ) : (
              <View style={{ marginTop: 4, gap: 2 }}>
                <Text style={styles.unavailableValue}>Unavailable</Text>
                <Text style={styles.forecastUnavailableHint} numberOfLines={2}>
                  Telemetry active; model sequence incomplete
                </Text>
              </View>
            )}
          </View>
        </View>

        {resolved.forecastAvailable &&
          resolved.bandLow != null &&
          resolved.bandHigh != null && (
            <View style={styles.calibrationRow}>
              <View style={styles.calibrationLeft}>
                <Ionicons name="analytics-outline" size={15} color={colors.primary} />
                <Text style={styles.calibrationLabel}>90% Band:</Text>
                <Text style={styles.calibrationValues}>
                  {resolved.bandLow.toFixed(2)}–{resolved.bandHigh.toFixed(2)} mbgl
                </Text>
              </View>
              <View style={styles.mlBadge}>
                <Text style={styles.mlBadgeText}>TRAJ V2</Text>
              </View>
            </View>
          )}

        <StationMiniChart chartWindow={resolved.chartWindow} accentColor={severity.color} />

        <TouchableOpacity style={styles.ctaButton} activeOpacity={0.8} onPress={onMoreInfo}>
          <Text style={styles.ctaText}>Open Full Station Analysis</Text>
          <Ionicons name="arrow-forward" size={18} color={colors.onPrimary} />
        </TouchableOpacity>
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  sheet: {
    backgroundColor: colors.glassSurfaceStrong,
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    paddingHorizontal: spacing.xl,
    paddingTop: spacing.sm,
    paddingBottom: spacing.lg,
    maxHeight: SCREEN_H * 0.75,
    borderWidth: 1,
    borderBottomWidth: 0,
    borderColor: colors.glassBorder,
    ...elevation.high,
  },
  sheetLoading: {
    backgroundColor: colors.glassSurfaceStrong,
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    paddingHorizontal: spacing.xl,
    paddingTop: spacing.sm,
    paddingBottom: spacing.xl,
    borderWidth: 1,
    borderBottomWidth: 0,
    borderColor: colors.glassBorder,
    ...elevation.high,
  },
  sheetInactive: {
    backgroundColor: "rgba(248, 250, 252, 0.95)",
    borderColor: colors.severityInactiveBorder,
  },
  scrollContent: {
    paddingBottom: spacing.md,
  },
  handle: {
    width: 44,
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.borderStrong,
    alignSelf: "center",
    marginBottom: spacing.md,
  },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.sm,
  },
  headerLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm + 2,
    flex: 1,
  },
  waveIconBox: {
    width: 34,
    height: 34,
    borderRadius: 11,
    alignItems: "center",
    justifyContent: "center",
  },
  inactiveIconBox: {
    width: 34,
    height: 34,
    borderRadius: 11,
    backgroundColor: colors.severityInactiveBg,
    borderWidth: 1,
    borderColor: colors.severityInactiveBorder,
    alignItems: "center",
    justifyContent: "center",
  },
  sheetTitle: {
    fontSize: 15,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  syncSubtitle: {
    fontSize: 11,
    color: colors.textMuted,
    fontWeight: "500",
    marginTop: 1,
  },
  closeBtn: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: "rgba(15, 23, 42, 0.06)",
    alignItems: "center",
    justifyContent: "center",
  },
  titleMetaRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: spacing.sm,
    marginBottom: spacing.md,
  },
  stationNameTitle: {
    fontSize: 19,
    fontWeight: "700",
    color: colors.textPrimary,
    marginBottom: 2,
  },
  stationIdLine: {
    fontSize: 11,
    fontWeight: "600",
    color: colors.textMuted,
    letterSpacing: 0.4,
    marginBottom: spacing.xs,
  },
  severityBadge: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: radii.full,
    borderWidth: 1,
    gap: 5,
    alignSelf: "flex-start",
  },
  severityDot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
  },
  severityText: {
    fontSize: 9.5,
    fontWeight: "700",
    letterSpacing: 0.3,
  },
  inactiveBadgeRow: {
    flexDirection: "row",
    marginBottom: spacing.xs + 2,
  },
  inactiveBadge: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: radii.full,
    backgroundColor: colors.severityInactiveBg,
    borderWidth: 1,
    borderColor: colors.severityInactiveBorder,
  },
  inactiveDashDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    borderWidth: 1.5,
    borderStyle: "dashed",
    borderColor: colors.severityInactive,
  },
  inactiveBadgeText: {
    fontSize: 10,
    fontWeight: "700",
    color: colors.severityInactiveText,
    letterSpacing: 0.5,
  },
  noticeCard: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.sm + 2,
    backgroundColor: colors.warningBg,
    borderWidth: 1,
    borderColor: "rgba(245, 158, 11, 0.35)",
    borderRadius: 16,
    padding: spacing.md,
    marginTop: spacing.sm,
    marginBottom: spacing.md,
  },
  noticeTitle: {
    fontSize: 13.5,
    fontWeight: "700",
    color: colors.warningText,
  },
  noticeBody: {
    fontSize: 12.5,
    lineHeight: 18,
    color: colors.warningText,
    opacity: 0.9,
  },
  archiveMetaCard: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "rgba(255, 255, 255, 0.8)",
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: 16,
    padding: spacing.md,
    marginBottom: spacing.md,
  },
  archiveMetaItem: {
    flex: 1,
    gap: 3,
  },
  archiveDivider: {
    width: 1,
    height: 32,
    backgroundColor: colors.border,
    marginHorizontal: spacing.md,
  },
  archiveMetaLabel: {
    fontSize: 9.5,
    fontWeight: "700",
    color: colors.textMuted,
    letterSpacing: 0.5,
  },
  archiveMetaVal: {
    fontSize: 13,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  inactiveActions: {
    flexDirection: "row",
    gap: spacing.sm + 2,
  },
  dismissBtn: {
    flex: 1,
    height: 46,
    borderRadius: 14,
    backgroundColor: "rgba(15, 23, 42, 0.06)",
    alignItems: "center",
    justifyContent: "center",
  },
  dismissBtnText: {
    fontSize: 14,
    fontWeight: "700",
    color: colors.textSecondary,
  },
  archiveBtn: {
    flex: 1.4,
    height: 46,
    borderRadius: 14,
    backgroundColor: colors.primary,
    alignItems: "center",
    justifyContent: "center",
  },
  archiveBtnText: {
    fontSize: 14,
    fontWeight: "700",
    color: colors.onPrimary,
  },
  twoCards: {
    flexDirection: "row",
    gap: spacing.md,
    marginBottom: spacing.md,
  },
  kpiCard: {
    flex: 1,
    backgroundColor: "rgba(255, 255, 255, 0.72)",
    borderRadius: 18,
    padding: spacing.md,
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.9)",
  },
  kpiCardForecast: {
    backgroundColor: colors.glassTintBlue,
    borderColor: "rgba(25, 118, 210, 0.18)",
  },
  kpiCardHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 6,
  },
  kpiLabel: {
    ...typography.statLabel,
    fontSize: 9.5,
    color: colors.textMuted,
    letterSpacing: 0.4,
    flexShrink: 1,
  },
  statusCircle: {
    width: 17,
    height: 17,
    borderRadius: 8.5,
    alignItems: "center",
    justifyContent: "center",
  },
  kpiValueContainer: {
    marginBottom: 4,
  },
  kpiValue: {
    fontSize: 22,
    fontWeight: "800",
    color: colors.textPrimary,
    fontVariant: ["tabular-nums"],
  },
  kpiUnit: {
    fontSize: 12,
    fontWeight: "600",
    color: colors.textMuted,
  },
  kpiSub: {
    fontSize: 11.5,
    fontWeight: "600",
  },
  forecastSub: {
    fontSize: 11.5,
  },
  forecastSubValue: {
    fontWeight: "700",
  },
  forecastSubText: {
    color: colors.primaryDeep,
  },
  unavailableValue: {
    fontSize: 16,
    fontWeight: "700",
    color: colors.textSecondary,
  },
  forecastUnavailableHint: {
    fontSize: 11,
    lineHeight: 15,
    color: colors.textMuted,
  },
  calibrationRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: colors.glassTintBlue,
    borderWidth: 1,
    borderColor: "rgba(25, 118, 210, 0.16)",
    borderRadius: 14,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 1,
    marginBottom: spacing.md,
  },
  calibrationLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    flex: 1,
  },
  calibrationLabel: {
    fontSize: 12,
    fontWeight: "600",
    color: colors.primaryDeep,
  },
  calibrationValues: {
    fontSize: 12,
    fontWeight: "700",
    color: colors.textPrimary,
    fontVariant: ["tabular-nums"],
  },
  mlBadge: {
    backgroundColor: colors.primary,
    paddingHorizontal: 7,
    paddingVertical: 2.5,
    borderRadius: radii.full,
  },
  mlBadgeText: {
    fontSize: 9.5,
    fontWeight: "700",
    color: colors.onPrimary,
    letterSpacing: 0.5,
  },
  ctaButton: {
    backgroundColor: colors.primary,
    borderRadius: 16,
    height: 48,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    ...elevation.medium,
  },
  ctaText: {
    fontWeight: "700",
    fontSize: 15,
    color: colors.onPrimary,
  },
});
