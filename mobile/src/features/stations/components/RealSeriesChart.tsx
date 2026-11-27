import React, { useMemo, useState } from "react";
import { View, Text, StyleSheet, ActivityIndicator } from "react-native";
import { colors, typography } from "@/constants/colors";
import { spacing, radii } from "@/constants/spacing";
import { useStationSeries } from "@/hooks";

export function RealSeriesChart({ slug }: { slug: string | null }) {
  const now = new Date();
  const from = "2026-01-01";
  const to = now.toISOString().split("T")[0];
  const { data: seriesData, loading } = useStationSeries(slug, {
    from,
    to,
    limit: 500,
  });
  const [containerWidth, setContainerWidth] = useState(0);
  const CHART_H = 160;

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
      value: p.gwl!,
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
      return { left: x1, top: y1, length, angle };
    });
  }, [points, containerWidth]);

  const yLabels = useMemo(() => {
    if (points.length === 0) return [];
    const gwls = points.map((p) => p.value);
    const min = Math.min(...gwls);
    const max = Math.max(...gwls);
    const range = max - min || 1;
    return [max, max - range * 0.33, max - range * 0.66, min].map((v) =>
      v.toFixed(2)
    );
  }, [points]);

  const timeLabels = useMemo(() => {
    if (points.length <= 1) return [];
    return ["Jan", "Apr", "Jul", "Sep"];
  }, [points]);

  if (loading) {
    return (
      <View style={styles.chartPlaceholder}>
        <ActivityIndicator size="small" color={colors.primary} />
        <Text style={styles.chartPlaceholderText}>Loading telemetry...</Text>
      </View>
    );
  }

  if (points.length === 0) {
    return (
      <View style={styles.chartPlaceholder}>
        <Text style={styles.chartPlaceholderTitle}>
          No telemetry data available
        </Text>
      </View>
    );
  }

  return (
    <View style={styles.chartCard}>
      <View style={styles.chartHeader}>
        <Text style={styles.chartTitle}>From 2026 – Present</Text>
        <View style={styles.chartLegend}>
          <View
            style={[styles.legendLine, { backgroundColor: colors.primary }]}
          />
          <Text style={styles.legendLabel}>gwl</Text>
          <Text style={styles.filterIcon}>⬇</Text>
        </View>
      </View>
      <Text style={styles.chartSubtitle}>
        {points.length} readings (6h interval)
      </Text>
      <View style={styles.chartRow}>
        <View style={styles.chartYLabelsCol}>
          {yLabels.map((label, i) => (
            <Text key={i} style={styles.chartYLabel}>
              {label}
            </Text>
          ))}
        </View>
        <View
          onLayout={(e) => setContainerWidth(e.nativeEvent.layout.width)}
          style={styles.chartArea}
        >
          {segments.map((seg, i) => (
            <View
              key={i}
              style={{
                position: "absolute",
                left: seg.left,
                top: seg.top,
                width: seg.length,
                height: 2,
                backgroundColor: colors.primary,
                borderRadius: 1,
                transform: [{ rotate: `${seg.angle}deg` }],
                transformOrigin: "left center",
              }}
            />
          ))}
        </View>
      </View>
      <View style={styles.chartXLabels}>
        {timeLabels.map((label, i) => (
          <Text key={i} style={styles.chartXLabel}>
            {label}
          </Text>
        ))}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  chartCard: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.border,
  },
  chartHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  chartTitle: { ...typography.titleMd, color: colors.textPrimary },
  chartLegend: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
  },
  legendLine: { width: 16, height: 2, borderRadius: 1 },
  legendLabel: { ...typography.bodySm, color: colors.textSecondary },
  filterIcon: { fontSize: 16, color: colors.textMuted },
  chartSubtitle: {
    ...typography.bodySm,
    color: colors.textMuted,
    marginBottom: spacing.md,
  },
  chartYLabel: {
    ...typography.codeMono,
    color: colors.textMuted,
    fontSize: 9,
    textAlign: "right",
    height: 160 / 4,
  },
  chartRow: {
    flexDirection: "row",
    alignItems: "stretch",
  },
  chartYLabelsCol: {
    width: 48,
    justifyContent: "space-between",
    paddingTop: 4,
    paddingBottom: 4,
  },
  chartArea: {
    flex: 1,
    height: 160,
    position: "relative",
  },
  chartXLabels: {
    flexDirection: "row",
    justifyContent: "space-between",
    marginLeft: 48,
    marginTop: spacing.xs,
  },
  chartXLabel: { ...typography.codeMono, color: colors.textMuted, fontSize: 9 },
  chartPlaceholder: {
    height: 160,
    justifyContent: "center",
    alignItems: "center",
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.md,
    gap: spacing.xs,
  },
  chartPlaceholderTitle: {
    ...typography.body,
    color: colors.textSecondary,
    fontWeight: "600",
  },
  chartPlaceholderText: {
    ...typography.bodySm,
    color: colors.textMuted,
    textAlign: "center",
    paddingHorizontal: spacing.lg,
  },
});
