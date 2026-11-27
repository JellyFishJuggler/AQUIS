import React, { useMemo } from "react";
import { View, Text, StyleSheet } from "react-native";
import { colors, typography } from "@/constants/colors";
import { spacing, radii } from "@/constants/spacing";
import type { AssistantResponse } from "@/types/assistant";

export function RecoveryCurveCard({
  facts,
  series,
  forecast,
}: {
  facts: NonNullable<AssistantResponse["facts"]>;
  series: any;
  forecast: any;
}) {
  const historical = useMemo(() => {
    if (!series?.points) return [];
    const now = new Date();
    const cutoff = new Date(now.getTime() - 180 * 24 * 3600 * 1000);
    return series.points
      .filter(
        (p: { gwl: number | null; time: string }) =>
          p.gwl != null && new Date(p.time) >= cutoff
      )
      .filter((_p: { gwl: number | null; time: string }, i: number) => i % 6 === 0)
      .map((p: { gwl: number | null; time: string }) => ({
        time: p.time,
        value: p.gwl as number,
      }));
  }, [series]);

  const forecastPts = useMemo(() => {
    if (!forecast?.trajectory) return [];
    return forecast.trajectory
      .filter((_p: any, i: number) => i % 4 === 0)
      .map((p: { time: string; q50?: number; gwl?: number }) => ({
        time: p.time,
        value: (p.q50 ?? p.gwl) as number,
      }));
  }, [forecast]);

  const currentValue = facts.last;
  const delta = facts.forecast?.change_30d_pred ?? 0;

  if (historical.length === 0 && forecastPts.length === 0) return null;

  const allValues = [
    ...historical.map((pt: { time: string; value: number }) => pt.value),
    ...forecastPts.map((pt: { time: string; value: number }) => pt.value),
    currentValue,
  ];
  const vMin = Math.min(...allValues);
  const vMax = Math.max(...allValues);
  const pad = (vMax - vMin) * 0.15 || 1;
  const yMin = vMin - pad;
  const yMax = vMax + pad;
  const yRange = yMax - yMin;

  const totalPts = historical.length + forecastPts.length;
  const chartH = 100;

  return (
    <View style={styles.vizCard}>
      <View style={styles.vizCardHeader}>
        <Text style={styles.vizCardTitle}>AQUIFER RECOVERY CURVE (180D TRAJECTORY)</Text>
        <View
          style={[
            styles.deltaBadge,
            { backgroundColor: delta >= 0 ? colors.positiveBg : colors.negativeBg },
          ]}
        >
          <Text
            style={[
              styles.deltaBadgeText,
              { color: delta >= 0 ? colors.positiveText : colors.negativeText },
            ]}
          >
            {delta >= 0 ? "+" : ""}
            {delta.toFixed(2)}m delta
          </Text>
        </View>
      </View>

      <View style={[styles.chartArea, { height: chartH }]}>
        {historical.map((pt: { time: string; value: number }, i: number) => {
          const x = (i / Math.max(totalPts - 1, 1)) * 94 + 3;
          const y = ((pt.value - yMin) / yRange) * (chartH - 16) + 8;
          return <View key={`h-${i}`} style={[styles.chartDot, { left: `${x}%`, top: y }]} />;
        })}
        {forecastPts.map((pt: { time: string; value: number }, i: number) => {
          const x = ((historical.length + i) / Math.max(totalPts - 1, 1)) * 94 + 3;
          const y = ((pt.value - yMin) / yRange) * (chartH - 16) + 8;
          return (
            <View key={`f-${i}`} style={[styles.chartDotForecast, { left: `${x}%`, top: y }]} />
          );
        })}
      </View>

      <View style={styles.chartLabelsRow}>
        <Text style={styles.chartLabel}>-180d</Text>
        <Text style={styles.chartLabel}>Observed ({currentValue.toFixed(2)}m)</Text>
        <Text style={styles.chartLabel}>+30d Forecast</Text>
      </View>

      <View style={styles.pillRow}>
        {facts.forecast?.station_stride_rmse != null && (
          <View style={styles.pill}>
            <Text style={styles.pillText}>
              RMSE: {facts.forecast.station_stride_rmse.toFixed(2)}m
            </Text>
          </View>
        )}
        <View style={styles.pill}>
          <Text style={styles.pillText}>Stride Accuracy: N/A</Text>
        </View>
        <View style={styles.pill}>
          <Text style={styles.pillText}>Latency: N/A</Text>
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
  deltaBadge: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs,
    marginLeft: spacing.sm,
  },
  deltaBadgeText: {
    ...typography.labelSm,
    fontWeight: "700",
    fontSize: 11,
  },
  chartArea: {
    position: "relative",
    marginBottom: spacing.sm,
  },
  chartDot: {
    position: "absolute",
    width: 4,
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.primary,
    marginLeft: -2,
    marginTop: -2,
  },
  chartDotForecast: {
    position: "absolute",
    width: 4,
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.primaryMuted,
    marginLeft: -2,
    marginTop: -2,
  },
  chartLabelsRow: {
    flexDirection: "row",
    justifyContent: "space-between",
  },
  chartLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 10,
  },
  pillRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: spacing.sm,
    marginTop: spacing.sm,
  },
  pill: {
    backgroundColor: colors.surfaceContainer,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs,
  },
  pillText: {
    ...typography.labelSm,
    color: colors.textSecondary,
    fontSize: 10,
  },
});
