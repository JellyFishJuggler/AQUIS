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
  const hasLast = facts.last != null && Number.isFinite(facts.last);
  const stationDepth = hasLast ? Math.abs(facts.last) : null;
  const rawMedian = facts.district_context?.median ?? facts.district_median;
  const districtMedian =
    rawMedian != null && Number.isFinite(rawMedian) ? Math.abs(rawMedian) : null;

  const topDriver = facts.drivers?.[0];
  const correlation = topDriver?.corr ?? null;
  const nStations =
    facts.district_context?.n_stations ?? facts.district_n_stations;

  const diff =
    stationDepth != null && districtMedian != null
      ? stationDepth - districtMedian
      : null;

  return (
    <View style={styles.vizCard}>
      <View style={styles.vizCardHeader}>
        <Text style={styles.vizCardTitle}>DISTRICT BENCHMARK</Text>
        {nStations != null && (
          <Text style={styles.vizCardMeta}>{nStations} DWLR Stations</Text>
        )}
      </View>

      <View style={styles.matrixRow}>
        <View style={styles.matrixCol}>
          <Text style={styles.matrixLabel}>Station Depth</Text>
          <Text style={styles.matrixValue}>
            {stationDepth != null ? `${stationDepth.toFixed(2)} mbgl` : "N/A"}
          </Text>
        </View>
        <View style={styles.matrixCol}>
          <Text style={styles.matrixLabel}>District Median</Text>
          <Text style={styles.matrixValue}>
            {districtMedian != null ? `${districtMedian.toFixed(2)} mbgl` : "N/A"}
          </Text>
        </View>
      </View>

      <View style={styles.pillRow}>
        {diff != null && (
          <View
            style={[
              styles.pill,
              {
                backgroundColor:
                  diff <= 0 ? colors.positiveBg : colors.warningBg,
              },
            ]}
          >
            <Text
              style={[
                styles.pillText,
                {
                  color: diff <= 0 ? colors.positiveText : colors.warningText,
                },
              ]}
            >
              {Math.abs(diff).toFixed(2)}m {diff <= 0 ? "shallower" : "deeper"}{" "}
              than median
            </Text>
          </View>
        )}
        {topDriver && correlation != null && (
          <View style={styles.pill}>
            <Text style={styles.pillText}>
              Top driver: {topDriver.driver} (r={correlation >= 0 ? "+" : ""}
              {correlation.toFixed(2)})
            </Text>
          </View>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  vizCard: {
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 16,
    padding: spacing.md,
    marginTop: spacing.xs,
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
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
    letterSpacing: 0.4,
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
    marginBottom: spacing.sm,
  },
  matrixCol: { flex: 1 },
  matrixLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 11,
    marginBottom: 2,
  },
  matrixValue: {
    fontSize: 16,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  pillRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: spacing.xs,
  },
  pill: {
    backgroundColor: colors.glassTintBlue,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 3,
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
  },
  pillText: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.primaryDeep,
  },
});
