import React from "react";
import { View, Text, TouchableOpacity, StyleSheet, ActivityIndicator } from "react-native";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import { classifyDepthMbgl } from "@/features/map/utils/severity";
import { formatIstTimestamp } from "@/utils/timezone";
import type { AssistantResponse } from "@/types/assistant";
import type { ResolvedStationState } from "@/features/map/utils/telemetry";

export function StationContextCard({
  facts,
  forecast,
  resolved,
  loading = false,
  stationCode,
  onClear,
  onOpenDetail,
}: {
  facts: NonNullable<AssistantResponse["facts"]> | null;
  forecast: any;
  resolved: ResolvedStationState;
  loading?: boolean;
  stationCode: string;
  onClear: () => void;
  onOpenDetail?: () => void;
}) {
  if (loading && !facts) {
    return (
      <View style={styles.loadingCard}>
        <ActivityIndicator size="small" color={colors.primary} />
        <Text style={styles.loadingText}>
          Fetching live telemetry & 30-day forecast...
        </Text>
      </View>
    );
  }

  if (!facts) return null;

  const rawLast = resolved.effectiveRawGwl ?? facts.last;
  const hasDepth = rawLast != null && Number.isFinite(rawLast);
  const depth = hasDepth ? -Math.abs(rawLast) : null;
  const severity = classifyDepthMbgl(rawLast);

  const rawDay30 =
    resolved.day30Depth ??
    forecast?.trajectory_30d?.level ??
    (Number.isFinite(facts.forecast?.day30_pred) ? facts.forecast?.day30_pred : null);
  const day30Depth =
    rawDay30 != null && Number.isFinite(rawDay30) ? -Math.abs(rawDay30) : null;

  const diff =
    day30Depth != null && depth != null ? day30Depth - depth : null;
  const isRising = diff != null ? diff > 0.01 : resolved.directionLabel === "rising";
  const isDeclining =
    diff != null ? diff < -0.01 : resolved.directionLabel === "declining";

  const outlookText = loading
    ? "Updating..."
    : isRising
    ? "Expected Rising"
    : isDeclining
    ? "Expected Decline"
    : "Stable";

  return (
    <View style={styles.contextCard}>
      <View style={styles.contextEyebrow}>
        <View style={styles.contextEyebrowLeft}>
          <View
            style={[
              styles.severityPill,
              {
                backgroundColor: severity.bgColor,
                borderColor: severity.borderColor,
              },
            ]}
          >
            <View style={[styles.statusDot, { backgroundColor: severity.color }]} />
            <Text style={[styles.severityText, { color: severity.textColor }]}>
              {severity.label}
            </Text>
          </View>
          {stationCode ? (
            <View style={styles.codeBadge}>
              <Text style={styles.codeBadgeText}>{stationCode}</Text>
            </View>
          ) : null}
        </View>
        <View style={styles.contextEyebrowRight}>
          {onOpenDetail && (
            <TouchableOpacity
              onPress={onOpenDetail}
              style={styles.detailBtn}
              activeOpacity={0.7}
            >
              <Text style={styles.detailBtnText}>Details →</Text>
            </TouchableOpacity>
          )}
          <TouchableOpacity
            onPress={onClear}
            style={styles.clearBtn}
            activeOpacity={0.7}
            accessibilityLabel="Switch station"
          >
            <Text style={styles.clearBtnText}>✕</Text>
          </TouchableOpacity>
        </View>
      </View>

      <View style={styles.contextNameRow}>
        <View style={{ flex: 1 }}>
          <Text style={styles.contextStationName}>
            {facts.station ?? "Station"}
          </Text>
          <Text style={styles.contextSubtitle} numberOfLines={1}>
            {facts.district ?? ""}
            {resolved.effectiveLastDate || facts.last_date
              ? ` • Sync ${formatIstTimestamp(resolved.effectiveLastDate ?? facts.last_date)}`
              : ""}
          </Text>
        </View>
      </View>

      <View style={styles.contextStatsRow}>
        <View style={styles.contextStat}>
          <Text style={styles.contextStatLabel}>Observed</Text>
          <Text style={styles.contextStatValue}>
            {loading && depth == null
              ? "..."
              : depth != null
              ? `${depth.toFixed(2)} mbgl`
              : "No data"}
          </Text>
        </View>
        <View style={styles.contextStatDivider} />
        <View style={styles.contextStat}>
          <Text style={styles.contextStatLabel}>30D Forecast</Text>
          <Text
            style={[
              styles.contextStatValue,
              {
                color: isRising
                  ? colors.positiveDeep
                  : isDeclining
                  ? colors.negativeDeep
                  : colors.textPrimary,
              },
            ]}
          >
            {loading && day30Depth == null
              ? "..."
              : day30Depth != null
              ? `${day30Depth.toFixed(2)} mbgl`
              : "N/A"}
          </Text>
        </View>
        <View style={styles.contextStatDivider} />
        <View style={styles.contextStat}>
          <Text style={styles.contextStatLabel}>Outlook</Text>
          <Text
            style={[
              styles.contextStatValue,
              {
                fontSize: 12,
                color: isRising
                  ? colors.positiveDeep
                  : isDeclining
                  ? colors.negativeDeep
                  : colors.textSecondary,
              },
            ]}
          >
            {outlookText}
          </Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  loadingCard: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    backgroundColor: colors.surface,
    marginHorizontal: spacing.md,
    marginTop: spacing.xs,
    borderRadius: 20,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  loadingText: {
    ...typography.caption,
    color: colors.textMuted,
  },
  contextCard: {
    backgroundColor: colors.surface,
    marginHorizontal: spacing.md,
    marginTop: spacing.xs,
    borderRadius: 20,
    padding: spacing.md,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.medium,
  },
  contextEyebrow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.xs,
    gap: spacing.xs,
  },
  contextEyebrowLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    flexShrink: 1,
  },
  severityPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    paddingHorizontal: spacing.sm,
    paddingVertical: 3,
    borderRadius: radii.full,
    borderWidth: 1,
  },
  statusDot: { width: 7, height: 7, borderRadius: 3.5 },
  severityText: {
    fontSize: 10,
    fontWeight: "700",
  },
  codeBadge: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 3,
    borderWidth: 1,
    borderColor: colors.border,
  },
  codeBadgeText: {
    fontSize: 10,
    fontWeight: "700",
    color: colors.primaryDeep,
  },
  contextEyebrowRight: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
  },
  detailBtn: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 4,
    borderWidth: 1,
    borderColor: colors.border,
  },
  detailBtnText: {
    fontSize: 10,
    fontWeight: "700",
    color: colors.primaryDeep,
  },
  clearBtn: {
    width: 26,
    height: 26,
    borderRadius: 13,
    backgroundColor: colors.surfaceContainerLow,
    borderWidth: 1,
    borderColor: colors.border,
    justifyContent: "center",
    alignItems: "center",
  },
  clearBtnText: {
    fontSize: 11,
    color: colors.textMuted,
    fontWeight: "700",
  },
  contextNameRow: {
    flexDirection: "row",
    alignItems: "center",
    marginBottom: spacing.sm,
  },
  contextStationName: {
    fontSize: 18,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  contextSubtitle: {
    ...typography.caption,
    color: colors.textMuted,
    marginTop: 1,
  },
  contextStatsRow: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: 14,
    paddingVertical: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
  },
  contextStat: { flex: 1, alignItems: "center", gap: 2 },
  contextStatLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 10,
  },
  contextStatValue: {
    fontSize: 13,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  contextStatDivider: {
    width: 1,
    height: 26,
    backgroundColor: colors.border,
  },
});
