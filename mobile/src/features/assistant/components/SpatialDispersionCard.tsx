import React from "react";
import { View, Text, StyleSheet } from "react-native";
import { colors, typography } from "@/constants/colors";
import { spacing, radii } from "@/constants/spacing";
import type { AssistantResponse } from "@/types/assistant";

export function SpatialDispersionCard({
  facts,
}: {
  facts: NonNullable<AssistantResponse["facts"]>;
}) {
  const stationHead = facts.last;
  const districtMedian = facts.district_context?.median ?? facts.district_median;
  const topDriver = facts.drivers?.[0];
  const correlation = topDriver?.corr ?? null;
  const nStations = facts.district_context?.n_stations ?? facts.district_n_stations;

  return (
    <View style={styles.vizCard}>
      <View style={styles.vizCardHeader}>
        <Text style={styles.vizCardTitle}>SPATIAL DISPERSION MATRIX</Text>
        <Text style={styles.vizCardMeta}>{nStations} DWLR Stations</Text>
      </View>

      <View style={styles.matrixRow}>
        <View style={styles.matrixCol}>
          <Text style={styles.matrixLabel}>Station Head</Text>
          <Text style={styles.matrixValue}>{stationHead.toFixed(2)} mbgl</Text>
        </View>
        <View style={styles.matrixCol}>
          <Text style={styles.matrixLabel}>District Median</Text>
          <Text style={styles.matrixValue}>
            {districtMedian?.toFixed(2) ?? "N/A"} mbgl
          </Text>
        </View>
      </View>

      <View style={styles.matrixMetaRow}>
        <View style={styles.matrixMetaItem}>
          <Text style={styles.matrixMetaLabel}>Precip Lag:</Text>
          <Text style={styles.matrixMetaValue}>N/A</Text>
        </View>
        <View style={styles.matrixMetaItem}>
          <Text style={styles.matrixMetaLabel}>Correlation:</Text>
          <Text style={styles.matrixMetaValue}>
            {correlation != null
              ? `${correlation >= 0 ? "+" : ""}${correlation.toFixed(3)}`
              : "N/A"}
          </Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  vizCard: {
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.md,
    padding: spacing.md,
    marginTop: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
  },
  vizCardHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.sm,
  },
  vizCardTitle: {
    ...typography.labelSm,
    color: colors.textSecondary,
    letterSpacing: 0.04,
    flex: 1,
  },
  vizCardMeta: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 11,
  },
  matrixRow: {
    flexDirection: "row",
    gap: spacing.lg,
    marginBottom: spacing.md,
  },
  matrixCol: { flex: 1 },
  matrixLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 11,
    marginBottom: spacing.xxs,
  },
  matrixValue: {
    fontSize: 18,
    fontWeight: "bold",
    color: colors.textPrimary,
  },
  matrixMetaRow: {
    flexDirection: "row",
    gap: spacing.xl,
  },
  matrixMetaItem: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
  },
  matrixMetaLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 11,
  },
  matrixMetaValue: {
    ...typography.caption,
    fontWeight: "600",
    color: colors.textPrimary,
    fontSize: 11,
  },
});
