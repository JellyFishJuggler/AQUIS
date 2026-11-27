import React from "react";
import { View, Text, TouchableOpacity, StyleSheet } from "react-native";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import type { AssistantResponse } from "@/types/assistant";

export function StationContextCard({
  facts,
  forecast,
  stationCode,
  onClear,
}: {
  facts: NonNullable<AssistantResponse["facts"]>;
  forecast: any;
  stationCode: string;
  onClear: () => void;
}) {
  const last = facts.last;
  const day30Pred = facts.forecast?.day30_pred ?? forecast?.trajectory_30d?.level ?? null;
  const bandHalf = facts.forecast?.band_half ?? forecast?.endpoint_production?.band_half ?? null;
  const direction = facts.forecast?.direction ?? "stable";

  return (
    <View style={styles.contextCard}>
      <View style={styles.contextEyebrow}>
        <View style={styles.contextEyebrowLeft}>
          <View
            style={[
              styles.statusDot,
              {
                backgroundColor:
                  direction === "expected rise" || direction === "rising"
                    ? colors.positive
                    : direction === "expected decline" || direction === "declining"
                    ? colors.negative
                    : colors.warning,
              },
            ]}
          />
          <Text style={styles.contextEyebrowLabel}>PIEZOMETER ACTIVE CONTEXT</Text>
        </View>
        <View style={styles.contextEyebrowRight}>
          <View style={styles.codeBadge}>
            <Text style={styles.codeBadgeText}>{stationCode}</Text>
          </View>
          <TouchableOpacity onPress={onClear} style={styles.clearBtn} activeOpacity={0.7}>
            <Text style={styles.clearBtnText}>✕</Text>
          </TouchableOpacity>
        </View>
      </View>

      <View style={styles.contextNameRow}>
        <Text style={styles.contextStationName} numberOfLines={1} ellipsizeMode="tail">
          {facts.station}
        </Text>
        <Text style={styles.contextSubtitle}>DWLR Station</Text>
      </View>

      <View style={styles.contextStatsRow}>
        <View style={styles.contextStat}>
          <Text style={styles.contextStatLabel}>Observed</Text>
          <Text style={styles.contextStatValue}>{last.toFixed(2)} mbgl</Text>
        </View>
        <View style={styles.contextStatDivider} />
        <View style={styles.contextStat}>
          <Text style={styles.contextStatLabel}>30D Pred</Text>
          <Text
            style={[
              styles.contextStatValue,
              {
                color:
                  day30Pred != null && day30Pred > last
                    ? colors.positive
                    : day30Pred != null && day30Pred < last
                    ? colors.negative
                    : colors.textPrimary,
              },
            ]}
          >
            {day30Pred != null ? `${day30Pred.toFixed(2)}m` : "N/A"}
          </Text>
        </View>
        <View style={styles.contextStatDivider} />
        <View style={styles.contextStat}>
          <Text style={styles.contextStatLabel}>90% Band</Text>
          <Text style={styles.contextStatValue}>
            {bandHalf != null ? `±${bandHalf.toFixed(2)}m` : "N/A"}
          </Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  contextCard: {
    backgroundColor: colors.surface,
    marginHorizontal: spacing.lg,
    marginTop: spacing.sm,
    borderRadius: radii.lg,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  contextEyebrow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.sm,
  },
  contextEyebrowLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  statusDot: { width: 8, height: 8, borderRadius: 4 },
  contextEyebrowLabel: {
    ...typography.labelSm,
    color: colors.textSecondary,
    letterSpacing: 0.06,
  },
  contextEyebrowRight: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  codeBadge: {
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs,
  },
  codeBadgeText: {
    ...typography.labelSm,
    color: colors.textSecondary,
  },
  clearBtn: {
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: colors.divider,
    justifyContent: "center",
    alignItems: "center",
  },
  clearBtnText: {
    fontSize: 12,
    color: colors.textMuted,
    fontWeight: "600",
  },
  contextNameRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "baseline",
    marginBottom: spacing.md,
  },
  contextStationName: {
    fontSize: 20,
    fontWeight: "bold",
    color: colors.textPrimary,
    flex: 1,
  },
  contextSubtitle: {
    ...typography.caption,
    color: colors.textMuted,
    marginLeft: spacing.sm,
  },
  contextStatsRow: {
    flexDirection: "row",
    alignItems: "center",
  },
  contextStat: { flex: 1, alignItems: "center", gap: spacing.xxs },
  contextStatLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 10,
  },
  contextStatValue: {
    fontSize: 16,
    fontWeight: "bold",
    color: colors.textPrimary,
  },
  contextStatDivider: {
    width: 1,
    height: 32,
    backgroundColor: colors.border,
  },
});
