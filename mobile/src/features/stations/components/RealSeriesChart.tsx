import React, { useMemo, useState } from "react";
import { View, Text, StyleSheet, ActivityIndicator } from "react-native";
import Svg, {
  Polyline,
  Polygon,
  Line,
  Circle,
  Defs,
  LinearGradient,
  Stop,
  G,
  Text as SvgText,
  Rect,
  ClipPath,
} from "react-native-svg";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import { useStationSeries } from "@/hooks";

function formatMonthDay(iso: string): string {
  try {
    const d = new Date(iso.includes("T") ? iso : iso.replace(" ", "T") + "Z");
    if (isNaN(d.getTime())) return iso.slice(5, 10);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    return `${months[d.getMonth()]} ${d.getDate()}`;
  } catch {
    return iso.slice(5, 10);
  }
}

export function RealSeriesChart({ slug }: { slug: string | null }) {
  const { data: seriesData, loading } = useStationSeries(slug, {
    limit: 500,
  });
  const [containerWidth, setContainerWidth] = useState(0);
  const CHART_H = 180;

  const PAD = { top: 24, bottom: 32, left: 52, right: 18 };

  const points = useMemo(() => {
    if (!seriesData?.points || seriesData.points.length === 0) return [];
    const valid = seriesData.points
      .filter((p) => p.gwl != null && Number.isFinite(p.gwl) && Math.abs(p.gwl!) <= 60)
      .sort((a, b) => a.time.localeCompare(b.time));
    if (valid.length === 0) return [];
    return valid.map((p) => ({
      value: Math.abs(p.gwl!),
      rawGwl: p.gwl!,
      time: p.time,
    }));
  }, [seriesData]);

  const { yMin, yMax, plotW, plotH, coords, linePoints, areaPoints, yTicks, xTicks } =
    useMemo(() => {
      if (points.length === 0 || containerWidth <= 0) {
        return {
          yMin: 0, yMax: 10, ySpan: 10, plotW: 0, plotH: 0,
          coords: [], linePoints: "", areaPoints: "",
          yTicks: [], xTicks: [],
        };
      }

      const depths = points.map((p) => p.value);
      const rawMin = Math.min(...depths);
      const rawMax = Math.max(...depths);
      const rawSpan = rawMax - rawMin;
      const pad = rawSpan < 0.1 ? 0.5 : rawSpan * 0.15;
      const yMinV = Math.max(0, rawMin - pad);
      const yMaxV = rawMax + pad;
      const ySpanV = Math.max(yMaxV - yMinV, 0.1);

      const pW = Math.max(10, containerWidth - PAD.left - PAD.right);
      const pH = CHART_H - PAD.top - PAD.bottom;

      // Build coordinates
      const cds = points.map((p, i) => {
        const x = PAD.left + (i / Math.max(points.length - 1, 1)) * pW;
        // Depth: larger depth = lower on chart (inverted for "below ground" display)
        const y = PAD.top + ((p.value - yMinV) / ySpanV) * pH;
        return { x, y, pt: p };
      });

      const lPts = cds.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
      const first = cds[0];
      const last = cds[cds.length - 1];
      const aPts = cds.length >= 2
        ? `${first.x.toFixed(1)},${(PAD.top + pH).toFixed(1)} ${lPts} ${last.x.toFixed(1)},${(PAD.top + pH).toFixed(1)}`
        : "";

      // Y-axis ticks (5 clean ticks)
      const tickCount = 5;
      const yTs: { y: number; label: string }[] = [];
      const decimals = ySpanV < 2 ? 2 : 1;
      for (let i = 0; i < tickCount; i++) {
        const ratio = i / (tickCount - 1);
        const val = yMinV + ratio * ySpanV;
        const yPos = PAD.top + ratio * pH;
        yTs.push({ y: yPos, label: (-val).toFixed(decimals) });
      }

      // X-axis ticks - evenly spaced by time (so dense clusters don't repeat months)
      const labelCount = Math.min(5, Math.max(2, Math.floor(pW / 68)));
      const xTs: { x: number; label: string }[] = [];
      const firstMs = new Date(points[0].time.includes("T") ? points[0].time : points[0].time.replace(" ", "T")).getTime();
      const lastMs = new Date(points[points.length - 1].time.includes("T") ? points[points.length - 1].time : points[points.length - 1].time.replace(" ", "T")).getTime();
      const hasValidTimeSpan = Number.isFinite(firstMs) && Number.isFinite(lastMs) && lastMs > firstMs;
      for (let i = 0; i < labelCount; i++) {
        const ratio = i / (labelCount - 1);
        const x = PAD.left + ratio * pW;
        if (hasValidTimeSpan) {
          const tsIso = new Date(firstMs + ratio * (lastMs - firstMs)).toISOString();
          xTs.push({ x, label: formatMonthDay(tsIso) });
        } else {
          const idx = Math.round(ratio * (points.length - 1));
          xTs.push({ x, label: formatMonthDay(points[idx].time) });
        }
      }

      return {
        yMin: yMinV, yMax: yMaxV, ySpan: ySpanV,
        plotW: pW, plotH: pH,
        coords: cds, linePoints: lPts, areaPoints: aPts,
        yTicks: yTs, xTicks: xTs,
      };
    }, [points, containerWidth]);

  const trend = useMemo(() => {
    if (points.length < 2) return { delta: 0, text: "—", color: colors.textMuted };
    const first = -points[0].value;
    const last = -points[points.length - 1].value;
    const d = last - first;
    if (Math.abs(d) < 0.01) return { delta: d, text: "Steady", color: colors.textMuted };
    if (d < 0) return { delta: d, text: `${d.toFixed(2)}m`, color: colors.negative };
    return { delta: d, text: `+${d.toFixed(2)}m`, color: colors.positive };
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
        <Text style={styles.chartPlaceholderTitle}>No telemetry data available</Text>
      </View>
    );
  }

  return (
    <View style={styles.chartCard}>
      {/* Header */}
      <View style={styles.chartHeader}>
        <View>
          <Text style={styles.chartTitle}>Groundwater Depth Trend</Text>
          <Text style={styles.chartSubtitle}>
            {points.length} readings · {formatMonthDay(points[0].time)} – {formatMonthDay(points[points.length - 1].time)}
          </Text>
        </View>
        <View style={[styles.trendBadge, { backgroundColor: trend.color + "18" }]}>
          <Text style={[styles.trendBadgeText, { color: trend.color }]}>{trend.text}</Text>
        </View>
      </View>

      {/* Legend */}
      <View style={styles.legendRow}>
        <View style={[styles.legendLine, { backgroundColor: colors.chartCyan }]} />
        <Text style={styles.legendLabel}>Depth (mbgl)</Text>
        <View style={[styles.legendAreaSwatch, { backgroundColor: colors.chartCyan + "30" }]} />
        <Text style={styles.legendLabel}>Area fill</Text>
      </View>

      {/* SVG Chart */}
      <View
        onLayout={(e) => setContainerWidth(e.nativeEvent.layout.width)}
        style={styles.svgContainer}
      >
        {containerWidth > 0 && coords.length >= 2 && (
          <Svg width={containerWidth} height={CHART_H}>
            <Defs>
              <LinearGradient id="realAreaGrad" x1="0" y1="0" x2="0" y2="1">
                <Stop offset="0%" stopColor={colors.chartCyan} stopOpacity="0.25" />
                <Stop offset="100%" stopColor={colors.chartCyan} stopOpacity="0.02" />
              </LinearGradient>
              <LinearGradient id="realLineGrad" x1="0" y1="0" x2="1" y2="0">
                <Stop offset="0%" stopColor={colors.chartCyan} stopOpacity="0.85" />
                <Stop offset="100%" stopColor={colors.chartCyanBright} stopOpacity="1" />
              </LinearGradient>
              <ClipPath id="realClip">
                <Rect x={PAD.left} y={PAD.top} width={plotW} height={plotH} />
              </ClipPath>
            </Defs>

            {/* Y-axis unit label */}
            <SvgText
              x={PAD.left - 8}
              y={PAD.top - 10}
              fontSize={8.5}
              fontWeight="bold"
              fill={colors.textMuted}
              textAnchor="end"
            >
              mbgl
            </SvgText>

            {/* Y-axis gridlines and labels */}
            {yTicks.map((t, i) => (
              <G key={`y-${i}`}>
                <Line
                  x1={PAD.left}
                  y1={t.y}
                  x2={PAD.left + plotW}
                  y2={t.y}
                  stroke={colors.chartGrid}
                  strokeWidth={0.8}
                  strokeDasharray="3 3"
                  opacity={0.6}
                />
                <SvgText
                  x={PAD.left - 8}
                  y={t.y + 3.5}
                  fontSize={9.5}
                  fontWeight="600"
                  fill={colors.textMuted}
                  textAnchor="end"
                >
                  {t.label}
                </SvgText>
              </G>
            ))}

            {/* X-axis labels */}
            {xTicks.map((t, i) => (
              <G key={`x-${i}`}>
                <Line
                  x1={t.x}
                  y1={PAD.top}
                  x2={t.x}
                  y2={PAD.top + plotH}
                  stroke={colors.chartGrid}
                  strokeWidth={0.5}
                  strokeDasharray="2 4"
                  opacity={0.35}
                />
                <SvgText
                  x={t.x}
                  y={PAD.top + plotH + 16}
                  fontSize={9}
                  fontWeight="500"
                  fill={colors.textMuted}
                  textAnchor="middle"
                >
                  {t.label}
                </SvgText>
              </G>
            ))}

            {/* Clipped plot area */}
            <G clipPath="url(#realClip)">
              {/* Area fill */}
              {areaPoints.length > 0 && (
                <Polygon
                  points={areaPoints}
                  fill="url(#realAreaGrad)"
                />
              )}

              {/* Main line */}
              <Polyline
                points={linePoints}
                fill="none"
                stroke="url(#realLineGrad)"
                strokeWidth={2.4}
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Dot markers (sparse) */}
              {coords
                .filter((_, idx) => {
                  const step = coords.length > 20 ? Math.ceil(coords.length / 10) : 1;
                  return idx % step === 0 || idx === coords.length - 1;
                })
                .map((c, i) => (
                  <Circle
                    key={i}
                    cx={c.x}
                    cy={c.y}
                    r={2.5}
                    fill={colors.chartCyan}
                    stroke={colors.surface}
                    strokeWidth={1.2}
                  />
                ))}
            </G>

            {/* Start and end value badges */}
            {coords.length > 0 && (
              <G>
                {/* Latest value badge */}
                <Rect
                  x={Math.min(containerWidth - 70, coords[coords.length - 1].x - 28)}
                  y={Math.max(PAD.top - 6, coords[coords.length - 1].y - 20)}
                  width={56}
                  height={16}
                  rx={4}
                  fill={colors.primary}
                  opacity={0.92}
                />
                <SvgText
                  x={Math.min(containerWidth - 70, coords[coords.length - 1].x - 28) + 28}
                  y={Math.max(PAD.top - 6, coords[coords.length - 1].y - 20) + 11.5}
                  fontSize={9}
                  fontWeight="bold"
                  fill={colors.onPrimary}
                  textAnchor="middle"
                >
                  {(-coords[coords.length - 1].pt.value).toFixed(2)}m
                </SvgText>
              </G>
            )}
          </Svg>
        )}
      </View>

      {/* Stats row */}
      <View style={styles.statsRow}>
        <View style={styles.statItem}>
          <Text style={styles.statLabel}>Shallowest</Text>
          <Text style={styles.statValue}>{(-yMin).toFixed(2)}m</Text>
        </View>
        <View style={styles.statDivider} />
        <View style={styles.statItem}>
          <Text style={styles.statLabel}>Deepest</Text>
          <Text style={styles.statValue}>{(-yMax).toFixed(2)}m</Text>
        </View>
        <View style={styles.statDivider} />
        <View style={styles.statItem}>
          <Text style={styles.statLabel}>Latest</Text>
          <Text style={[styles.statValue, { color: colors.primary }]}>
            {(-points[points.length - 1].value).toFixed(2)}m
          </Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  chartCard: {
    backgroundColor: colors.surface,
    borderRadius: 20,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.medium,
  },
  chartHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
    marginBottom: spacing.sm,
  },
  chartTitle: {
    fontSize: 16,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  chartSubtitle: {
    fontSize: 11,
    color: colors.textMuted,
    marginTop: 2,
  },
  trendBadge: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xxs + 1,
  },
  trendBadgeText: {
    fontSize: 11,
    fontWeight: "700",
  },
  legendRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    marginBottom: spacing.sm,
  },
  legendLine: {
    width: 14,
    height: 3,
    borderRadius: 1.5,
  },
  legendAreaSwatch: {
    width: 12,
    height: 10,
    borderRadius: 2,
    marginLeft: spacing.sm,
  },
  legendLabel: {
    fontSize: 10,
    color: colors.textMuted,
    fontWeight: "500",
  },
  svgContainer: {
    height: 180,
    width: "100%",
    marginBottom: spacing.sm,
  },
  statsRow: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.md,
    padding: spacing.sm,
  },
  statItem: {
    flex: 1,
    alignItems: "center",
    gap: 2,
  },
  statDivider: {
    width: 1,
    height: 24,
    backgroundColor: colors.border,
  },
  statLabel: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.textMuted,
    letterSpacing: 0.03,
  },
  statValue: {
    fontSize: 13,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  chartPlaceholder: {
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.lg,
    padding: spacing.xl,
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    minHeight: 120,
  },
  chartPlaceholderText: {
    ...typography.bodySm,
    color: colors.textMuted,
  },
  chartPlaceholderTitle: {
    ...typography.titleMd,
    color: colors.textSecondary,
    textAlign: "center",
  },
});
