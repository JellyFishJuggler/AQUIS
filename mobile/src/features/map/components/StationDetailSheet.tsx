import React, { useMemo, useState } from "react";
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Dimensions,
  ScrollView,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import { useStationSeries } from "@/hooks";
import type { FleetForecastItem, StationDetailResponse } from "@/types/api";
import type { ForecastResponse } from "@/types/forecast";
import type { StationListItem } from "@/types/station";
import { formatIstDate, formatRelativeTime } from "@/utils/timezone";
import {
  classifyDepthMbgl,
  isDetailStationInactive,
} from "../utils/severity";

const { height: SCREEN_H } = Dimensions.get("window");

interface Props {
  slug: string;
  stationMeta?: StationListItem;
  fleetItem?: FleetForecastItem;
  station: StationDetailResponse | null;
  forecast: ForecastResponse | null;
  datasetLast?: string | null;
  onClose: () => void;
  onMoreInfo: () => void;
}

// MiniChart using real telemetry series points from GET /stations/<slug>/series
// Renders last 7 days of actual GWL observations relative to latest observation
function MiniChart({ slug, referenceDate }: { slug: string | null; referenceDate?: string | null }) {
  const ref = referenceDate ? new Date(referenceDate.replace(" ", "T")) : new Date();
  const safeRef = Number.isNaN(ref.getTime()) ? new Date() : ref;
  const from = new Date(safeRef.getTime() - 7 * 24 * 60 * 60 * 1000).toISOString().split("T")[0];
  const to = safeRef.toISOString().split("T")[0];
  const { data: seriesData, loading } = useStationSeries(slug, { from, to, limit: 50 });
  const [containerWidth, setContainerWidth] = useState(0);
  const CHART_H = 74;

  const points = useMemo(() => {
    if (!seriesData?.points || seriesData.points.length === 0) return [];
    const valid = seriesData.points
      .filter((p) => p.gwl != null)
      .sort((a, b) => a.time.localeCompare(b.time));
    if (valid.length === 0) return [];
    const gwls = valid.map((p) => p.gwl!);
    const min = Math.min(...gwls);
    const max = Math.max(...gwls);
    const range = max - min || 1;
    return valid.map((p, i) => ({
      value: (p.gwl! - min) / range,
      time: p.time,
      x: (i / Math.max(valid.length - 1, 1)) * 100,
      y: (1 - (p.gwl! - min) / range) * CHART_H,
    }));
  }, [seriesData]);

  const segments = useMemo(() => {
    if (points.length < 2 || containerWidth === 0) return [];
    return points.slice(1).map((pt, i) => {
      const prev = points[i];
      const x1 = (prev.x / 100) * containerWidth;
      const y1 = prev.y;
      const x2 = (pt.x / 100) * containerWidth;
      const y2 = pt.y;
      const dx = x2 - x1;
      const dy = y2 - y1;
      const length = Math.sqrt(dx * dx + dy * dy);
      const angle = Math.atan2(dy, dx) * (180 / Math.PI);
      return {
        left: x1,
        top: y1,
        length,
        angle,
        isLast: i === points.length - 2,
      };
    });
  }, [points, containerWidth]);

  const dayLabels = useMemo(() => {
    if (points.length <= 1) return [""];
    const days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const labels: string[] = [];
    const step = Math.max(1, Math.floor(points.length / 6));
    for (let i = 0; i < points.length; i += step) {
      const d = new Date(points[i].time);
      labels.push(days[d.getDay()]);
    }
    while (labels.length < 7) labels.push("");
    return labels.slice(0, 7);
  }, [points]);

  if (loading || points.length === 0) {
    return null;
  }

  return (
    <View style={styles.chartSection}>
      <Text style={styles.chartTitle}>
        RECENT 7-DAY OBSERVATION TREND ({points.length} readings)
      </Text>
      <View style={styles.chartContainer}>
        <View
          style={styles.chartArea}
          onLayout={(e) => setContainerWidth(e.nativeEvent.layout.width)}
        >
          <View style={styles.dottedLine} />
          {segments.map((seg, idx) => (
            <View
              key={idx}
              style={{
                position: "absolute",
                left: seg.left,
                top: seg.top,
                width: seg.length,
                height: 2.5,
                backgroundColor: colors.primary,
                borderRadius: 1.25,
                transformOrigin: "0 50%",
                transform: [{ rotate: `${seg.angle}deg` }],
              }}
            >
              {seg.isLast && (
                <View style={styles.highlightDotOuter}>
                  <View style={styles.highlightDotInner} />
                </View>
              )}
            </View>
          ))}
        </View>

        <View style={styles.chartLabels}>
          {dayLabels.map((d, i) => (
            <Text
              key={i}
              style={[
                styles.chartDayLabel,
                i === dayLabels.length - 1 && styles.chartDayLabelActive,
              ]}
            >
              {d}
            </Text>
          ))}
        </View>
      </View>
    </View>
  );
}

export default function StationDetailSheet({
  slug,
  stationMeta,
  fleetItem,
  station,
  forecast,
  datasetLast,
  onClose,
  onMoreInfo,
}: Props) {
  const stationName = station?.station ?? fleetItem?.station ?? stationMeta?.station ?? "Station";
  const districtName = station?.district ?? fleetItem?.district ?? stationMeta?.district ?? "District";
  const lastDate = station?.last_date ?? fleetItem?.anchor_time ?? null;
  const rawLevel = station?.last ?? fleetItem?.anchor ?? null;

  const { inactive, ageDays } = useMemo(
    () =>
      isDetailStationInactive(
        lastDate,
        station?.forecast?.plausible ?? fleetItem?.plausible,
        !!(station?.forecast || forecast || (fleetItem && fleetItem.anchor_valid)),
        datasetLast,
        fleetItem
      ),
    [lastDate, station, forecast, fleetItem, datasetLast]
  );

  const severity = useMemo(
    () => (inactive ? null : classifyDepthMbgl(rawLevel)),
    [inactive, rawLevel]
  );

  // ── Inactive / Dead / Outdated Government Station View ─────────────────────
  if (inactive || !station) {
    const formattedLastDate = lastDate
      ? formatIstDate(lastDate.replace(" ", "T"))
      : "Unknown date";
    const ageLabel =
      ageDays != null
        ? `${Math.round(ageDays)} days old`
        : lastDate
        ? formatRelativeTime(lastDate.replace(" ", "T"))
        : null;

    return (
      <View style={[styles.sheet, styles.sheetInactive]}>
        <View style={styles.handle} />
        <View style={styles.headerRow}>
          <View style={styles.headerLeft}>
            <View style={styles.inactiveIconBox}>
              <Ionicons name="cloud-offline-outline" size={18} color={colors.severityInactiveText} />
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
          <Ionicons name="information-circle" size={20} color={colors.warningDeep} style={{ marginTop: 1 }} />
          <View style={{ flex: 1, gap: 4 }}>
            <Text style={styles.noticeTitle}>No recent government server updates</Text>
            <Text style={styles.noticeBody}>
              This monitoring station has not received recent valid readings from the government (NWIC) telemetry feed. Live severity scoring and 30-day forecasting are paused until fresh data resumes.
            </Text>
          </View>
        </View>

        <View style={styles.archiveMetaCard}>
          <View style={styles.archiveMetaItem}>
            <Text style={styles.archiveMetaLabel}>LAST RECORDED LEVEL</Text>
            <Text style={styles.archiveMetaVal}>
              {rawLevel != null && Number.isFinite(rawLevel)
                ? `${Math.abs(rawLevel).toFixed(2)} mbgl`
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
          <TouchableOpacity
            style={styles.dismissBtn}
            onPress={onClose}
            activeOpacity={0.75}
          >
            <Text style={styles.dismissBtnText}>Dismiss</Text>
          </TouchableOpacity>
          {station && station.n_obs > 0 && (
            <TouchableOpacity
              style={styles.archiveBtn}
              onPress={onMoreInfo}
              activeOpacity={0.8}
            >
              <Text style={styles.archiveBtnText}>Historical Archive →</Text>
            </TouchableOpacity>
          )}
        </View>
      </View>
    );
  }

  // ── Active / Live Station View ─────────────────────────────────────────────
  const level = Math.abs(station.last);
  const median = station.district_context?.median;
  const change30d = station.forecast?.change_30d_pred ?? fleetItem?.change_30d_m ?? 0;
  const rawDay30 = forecast?.trajectory_30d?.level ?? station.forecast?.day30_pred ?? fleetItem?.q50_level ?? null;
  const day30Pred = rawDay30 != null && Number.isFinite(rawDay30) ? Math.abs(rawDay30) : null;
  const bandHalf = station.forecast?.band_half ?? fleetItem?.band_half_m ?? 0;
  const q05 = station.forecast?.q05_level;
  const q95 = station.forecast?.q95_level;
  const direction = station.forecast?.direction ?? "stable";
  const isRising = direction === "expected rise" || direction === "rising";
  const changeLabel = change30d >= 0 ? `+${change30d.toFixed(2)}` : change30d.toFixed(2);

  const bandLow =
    q05 != null && Number.isFinite(q05)
      ? Math.abs(q05).toFixed(2)
      : Math.max(0, level - (bandHalf ?? 0)).toFixed(2);
  const bandHigh =
    q95 != null && Number.isFinite(q95)
      ? Math.abs(q95).toFixed(2)
      : (level + (bandHalf ?? 0)).toFixed(2);

  const medianSubtitle =
    median == null || !Number.isFinite(median)
      ? severity?.rangeLabel ?? "CGWB active node"
      : Math.abs(level - Math.abs(median)) < 0.3
      ? "Near district median"
      : level < Math.abs(median)
      ? "Shallower than median"
      : "Deeper than median";

  const syncText = lastDate
    ? `Last reading: ${formatIstDate(lastDate.replace(" ", "T"))}`
    : "Live telemetry";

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
            <View style={[styles.waveIconBox, { backgroundColor: (severity?.color ?? colors.primary) + "18" }]}>
              <Ionicons name="water" size={18} color={severity?.color ?? colors.primary} />
            </View>
            <View>
              <Text style={styles.sheetTitle}>Groundwater Status</Text>
              <Text style={styles.syncSubtitle}>{syncText}</Text>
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
          {severity && (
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
          )}
        </View>

        <View style={styles.twoCards}>
          <View style={styles.kpiCard}>
            <View style={styles.kpiCardHeader}>
              <Text style={styles.kpiLabel}>DEPTH BELOW GROUND</Text>
              <View style={[styles.statusCircle, { backgroundColor: severity?.color ?? colors.positive }]}>
                <Ionicons name="checkmark" size={10} color={colors.onPrimary} />
              </View>
            </View>
            <Text style={styles.kpiValueContainer}>
              <Text style={styles.kpiValue}>{level.toFixed(2)}</Text>
              <Text style={styles.kpiUnit}> mbgl</Text>
            </Text>
            <Text style={[styles.kpiSub, { color: severity?.textColor ?? colors.positiveText }]}>
              {medianSubtitle}
            </Text>
          </View>

          <View style={[styles.kpiCard, styles.kpiCardForecast]}>
            <View style={styles.kpiCardHeader}>
              <Text style={[styles.kpiLabel, { color: colors.primaryDeep }]}>30-DAY OUTLOOK</Text>
              <Ionicons
                name={isRising ? "trending-up" : "trending-down"}
                size={15}
                color={isRising ? colors.positive : colors.negative}
              />
            </View>
            {day30Pred != null ? (
              <>
                <Text style={styles.kpiValueContainer}>
                  <Text style={[styles.kpiValue, { color: colors.primary }]}>
                    {day30Pred.toFixed(2)}
                  </Text>
                  <Text style={[styles.kpiUnit, { color: colors.primary }]}> mbgl</Text>
                </Text>
                <Text style={styles.forecastSub}>
                  <Text
                    style={[
                      styles.forecastSubValue,
                      { color: isRising ? colors.positiveDeep : colors.negativeDeep },
                    ]}
                  >
                    {changeLabel}m
                  </Text>
                  <Text style={styles.forecastSubText}>
                    {" "}
                    {isRising ? "expected recovery" : "expected decline"}
                  </Text>
                </Text>
              </>
            ) : (
              <Text style={[styles.forecastSubText, { marginTop: 8, fontSize: 12 }]}>
                Forecast pending for this cycle
              </Text>
            )}
          </View>
        </View>

        {forecast && (
          <View style={styles.calibrationRow}>
            <View style={styles.calibrationLeft}>
              <Ionicons name="analytics-outline" size={15} color={colors.primary} />
              <Text style={styles.calibrationLabel}>90% Band:</Text>
              <Text style={styles.calibrationValues}>
                {bandLow}–{bandHigh} mbgl
              </Text>
            </View>
            <View style={styles.mlBadge}>
              <Text style={styles.mlBadgeText}>TRAJ V2</Text>
            </View>
          </View>
        )}

        <MiniChart slug={station.slug} referenceDate={lastDate} />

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
    maxHeight: SCREEN_H * 0.72,
    borderWidth: 1,
    borderBottomWidth: 0,
    borderColor: colors.glassBorder,
    ...elevation.high,
  },
  sheetInactive: {
    backgroundColor: "rgba(248, 250, 252, 0.94)",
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
    justifyContent: "center",
    alignItems: "center",
  },
  inactiveIconBox: {
    width: 34,
    height: 34,
    borderRadius: 11,
    backgroundColor: colors.severityInactiveBg,
    borderWidth: 1,
    borderColor: colors.severityInactiveBorder,
    justifyContent: "center",
    alignItems: "center",
  },
  sheetTitle: {
    ...typography.titleMd,
    fontWeight: "800",
    color: colors.textPrimary,
  },
  syncSubtitle: {
    fontSize: 11,
    color: colors.textMuted,
    fontWeight: "500",
  },
  closeBtn: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: colors.divider,
    justifyContent: "center",
    alignItems: "center",
  },
  titleMetaRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: spacing.sm,
    marginBottom: spacing.md,
  },
  stationNameTitle: {
    fontSize: 17,
    fontWeight: "800",
    color: colors.textPrimary,
  },
  stationIdLine: {
    fontSize: 10.5,
    fontWeight: "700",
    color: colors.textMuted,
    letterSpacing: 0.4,
    marginTop: 2,
    marginBottom: spacing.xs,
  },
  severityBadge: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 5,
    borderRadius: radii.full,
    borderWidth: 1,
  },
  severityDot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
  },
  severityText: {
    fontSize: 10,
    fontWeight: "800",
    letterSpacing: 0.3,
  },
  twoCards: {
    flexDirection: "row",
    gap: spacing.md,
    marginBottom: spacing.md,
  },
  kpiCard: {
    flex: 1,
    backgroundColor: "rgba(255, 255, 255, 0.78)",
    borderRadius: 18,
    padding: spacing.md + 2,
    borderWidth: 1,
    borderColor: colors.border,
  },
  kpiCardForecast: {
    backgroundColor: colors.glassTintBlue,
    borderColor: colors.primaryLight,
  },
  kpiCardHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.xs,
  },
  kpiLabel: {
    fontSize: 9.5,
    fontWeight: "800",
    color: colors.textSecondary,
    letterSpacing: 0.4,
  },
  statusCircle: {
    width: 16,
    height: 16,
    borderRadius: 8,
    justifyContent: "center",
    alignItems: "center",
  },
  kpiValueContainer: {
    flexDirection: "row",
    alignItems: "baseline",
    marginBottom: 3,
    marginTop: 2,
  },
  kpiValue: {
    fontSize: 25,
    fontWeight: "800",
    color: colors.textPrimary,
  },
  kpiUnit: {
    fontSize: 13,
    color: colors.textMuted,
    fontWeight: "600",
  },
  kpiSub: {
    fontSize: 11,
    fontWeight: "700",
  },
  forecastSub: {
    fontSize: 11,
  },
  forecastSubValue: {
    fontWeight: "800",
  },
  forecastSubText: {
    color: colors.textSecondary,
  },
  calibrationRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 12,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    marginBottom: spacing.md,
    borderWidth: 1,
    borderColor: colors.border,
  },
  calibrationLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs + 2,
    flex: 1,
  },
  calibrationLabel: {
    fontSize: 11,
    color: colors.textSecondary,
    fontWeight: "600",
  },
  calibrationValues: {
    fontSize: 11.5,
    color: colors.textPrimary,
    fontWeight: "800",
  },
  mlBadge: {
    backgroundColor: colors.surface,
    borderRadius: 6,
    borderWidth: 1,
    borderColor: colors.border,
    paddingHorizontal: spacing.sm,
    paddingVertical: 2,
  },
  mlBadgeText: {
    color: colors.primary,
    fontWeight: "800",
    fontSize: 9.5,
  },
  chartSection: {
    marginBottom: spacing.md,
  },
  chartTitle: {
    fontSize: 10,
    fontWeight: "800",
    color: colors.textSecondary,
    letterSpacing: 0.4,
    marginBottom: spacing.sm,
  },
  chartContainer: {
    gap: spacing.xs,
  },
  chartArea: {
    height: 74,
    position: "relative",
  },
  dottedLine: {
    position: "absolute",
    top: 5,
    left: 0,
    right: 0,
    height: 1,
    borderStyle: "dashed",
    borderWidth: 1,
    borderColor: "rgba(0,0,0,0.08)",
  },
  highlightDotOuter: {
    position: "absolute",
    top: -8,
    right: -8,
    width: 16,
    height: 16,
    borderRadius: 8,
    backgroundColor: "rgba(2, 132, 199, 0.2)",
    justifyContent: "center",
    alignItems: "center",
    borderWidth: 1,
    borderColor: "rgba(2, 132, 199, 0.4)",
    zIndex: 10,
  },
  highlightDotInner: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: colors.primary,
  },
  chartLabels: {
    flexDirection: "row",
    justifyContent: "space-between",
    marginTop: spacing.xs,
  },
  chartDayLabel: {
    fontSize: 10.5,
    color: colors.textMuted,
    fontWeight: "500",
  },
  chartDayLabelActive: {
    color: colors.primary,
    fontWeight: "700",
  },
  ctaButton: {
    flexDirection: "row",
    backgroundColor: colors.primary,
    borderRadius: 16,
    paddingVertical: spacing.md + 2,
    paddingHorizontal: spacing.xl,
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    ...elevation.medium,
  },
  ctaText: {
    fontSize: 15,
    color: colors.onPrimary,
    fontWeight: "700",
  },
  // Inactive station styles
  inactiveBadgeRow: {
    flexDirection: "row",
    marginBottom: spacing.xs,
  },
  inactiveBadge: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    backgroundColor: colors.severityInactiveBg,
    borderWidth: 1,
    borderColor: colors.severityInactiveBorder,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 4,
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
    fontWeight: "800",
    color: colors.severityInactiveText,
    letterSpacing: 0.4,
  },
  noticeCard: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.sm + 2,
    backgroundColor: colors.warningBg,
    borderWidth: 1,
    borderColor: colors.warningBorder,
    borderRadius: 16,
    padding: spacing.md,
    marginTop: spacing.xs,
    marginBottom: spacing.md,
  },
  noticeTitle: {
    fontSize: 13,
    fontWeight: "700",
    color: colors.warningText,
  },
  noticeBody: {
    fontSize: 12,
    lineHeight: 17,
    color: colors.warningText,
  },
  archiveMetaCard: {
    flexDirection: "row",
    backgroundColor: colors.surface,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    marginBottom: spacing.md,
  },
  archiveMetaItem: {
    flex: 1,
    gap: 2,
  },
  archiveDivider: {
    width: 1,
    backgroundColor: colors.border,
    marginHorizontal: spacing.md,
  },
  archiveMetaLabel: {
    fontSize: 9.5,
    fontWeight: "800",
    color: colors.textMuted,
    letterSpacing: 0.4,
  },
  archiveMetaVal: {
    fontSize: 13,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  inactiveActions: {
    flexDirection: "row",
    gap: spacing.sm,
  },
  dismissBtn: {
    flex: 1,
    backgroundColor: colors.divider,
    borderRadius: 14,
    paddingVertical: spacing.md,
    alignItems: "center",
    borderWidth: 1,
    borderColor: colors.border,
  },
  dismissBtnText: {
    fontSize: 14,
    fontWeight: "700",
    color: colors.textSecondary,
  },
  archiveBtn: {
    flex: 1.4,
    backgroundColor: colors.primary,
    borderRadius: 14,
    paddingVertical: spacing.md,
    alignItems: "center",
  },
  archiveBtnText: {
    fontSize: 14,
    fontWeight: "700",
    color: colors.onPrimary,
  },
});
