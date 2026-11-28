import React, { useMemo, useState } from "react";
import { View, Text, StyleSheet } from "react-native";
import Svg, {
  Circle,
  Defs,
  Line,
  LinearGradient,
  Polygon,
  Polyline,
  Stop,
} from "react-native-svg";
import { colors, typography } from "@/constants/colors";
import { spacing, radii } from "@/constants/spacing";
import { formatIstShort } from "@/utils/timezone";
import type { ChartWindowData } from "../utils/telemetry";

interface Props {
  chartWindow: ChartWindowData | null;
  accentColor?: string;
}

const CHART_H = 92;
const PAD_LEFT = 4;
const PAD_RIGHT = 6;
const PAD_TOP = 10;
const PAD_BOTTOM = 10;

function safeShortDate(iso: string): string {
  try {
    const withT = iso.includes("T") ? iso : iso.replace(" ", "T");
    const hasTz = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(withT);
    return formatIstShort(hasTz ? withT : `${withT}Z`);
  } catch {
    return iso.slice(0, 10);
  }
}

export function StationMiniChart({ chartWindow, accentColor = colors.primary }: Props) {
  const [svgWidth, setSvgWidth] = useState(0);

  const geometry = useMemo(() => {
    if (!chartWindow || chartWindow.points.length === 0 || svgWidth <= 0) {
      return null;
    }

    const pts = chartWindow.points;
    const plotW = Math.max(20, svgWidth - PAD_LEFT - PAD_RIGHT);
    const plotH = CHART_H - PAD_TOP - PAD_BOTTOM;

    const tMin = pts[0].timestampMs;
    const tMax = pts[pts.length - 1].timestampMs;
    const tSpan = Math.max(tMax - tMin, 1);

    const rawSpan = chartWindow.maxDepth - chartWindow.minDepth;
    // Pad Y domain slightly so flat lines center cleanly instead of sticking to an edge
    const pad = rawSpan < 0.02 ? 0.25 : rawSpan * 0.14;
    const yMin = Math.max(0, chartWindow.minDepth - pad);
    const yMax = chartWindow.maxDepth + pad;
    const ySpan = Math.max(yMax - yMin, 0.1);

    // Depth below ground: shallower water (smaller mbgl) sits higher; deeper depletion sits lower
    const coords = pts.map((p, idx) => {
      const x =
        pts.length === 1
          ? PAD_LEFT + plotW * 0.5
          : tMax === tMin
          ? PAD_LEFT + (idx / (pts.length - 1)) * plotW
          : PAD_LEFT + ((p.timestampMs - tMin) / tSpan) * plotW;
      const norm = (p.depthMbgl - yMin) / ySpan;
      const y = PAD_TOP + norm * plotH;
      return { x, y, pt: p };
    });

    const linePoints = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
    const first = coords[0];
    const last = coords[coords.length - 1];
    const areaPoints =
      coords.length >= 2
        ? `${first.x.toFixed(1)},${(CHART_H - PAD_BOTTOM).toFixed(1)} ${linePoints} ${last.x.toFixed(1)},${(CHART_H - PAD_BOTTOM).toFixed(1)}`
        : "";

    const midIdx = Math.floor(pts.length / 2);
    const xLabels =
      pts.length === 1
        ? [safeShortDate(pts[0].time)]
        : pts.length === 2
        ? [safeShortDate(pts[0].time), safeShortDate(pts[1].time)]
        : [
            safeShortDate(pts[0].time),
            safeShortDate(pts[midIdx].time),
            safeShortDate(pts[pts.length - 1].time),
          ];

    // Sparse marker dots (avoid clutter when >18 points)
    const dotStep = pts.length > 18 ? Math.ceil(pts.length / 10) : 1;
    const dots = coords.filter((_, idx) => idx % dotStep === 0 || idx === coords.length - 1);

    return { coords, linePoints, areaPoints, last, dots, xLabels, rawSpan };
  }, [chartWindow, svgWidth]);

  if (!chartWindow || chartWindow.points.length === 0) {
    return (
      <View style={styles.emptyCard}>
        <Text style={styles.emptyTitle}>Recent observation trend</Text>
        <Text style={styles.emptySub}>No recent 6h depth points returned for this window.</Text>
      </View>
    );
  }

  const {
    windowDays,
    rawObsCount,
    isDailyAggregated,
    minDepth,
    maxDepth,
    deltaDepth,
    points,
  } = chartWindow;
  const absDelta = Math.abs(deltaDepth);
  const deltaText =
    absDelta < 0.01
      ? "Steady"
      : deltaDepth > 0
      ? `+${deltaDepth.toFixed(2)}m deeper`
      : `-${absDelta.toFixed(2)}m shallower`;

  const deltaIsBetter = deltaDepth < -0.01;
  const deltaIsWorse = deltaDepth > 0.05;

  return (
    <View style={styles.wrapper}>
      <View style={styles.headerRow}>
        <Text style={styles.title}>
          {isDailyAggregated
            ? `${windowDays}-DAY DAILY DEPTH (${points.length}d · ${rawObsCount} obs)`
            : `RECENT ${windowDays}-DAY DEPTH (${points.length} obs)`}
        </Text>
        <View
          style={[
            styles.deltaBadge,
            deltaIsBetter && styles.deltaBadgeGood,
            deltaIsWorse && styles.deltaBadgeWarn,
          ]}
        >
          <Text
            style={[
              styles.deltaText,
              deltaIsBetter && styles.deltaTextGood,
              deltaIsWorse && styles.deltaTextWarn,
            ]}
          >
            {deltaText}
          </Text>
        </View>
      </View>

      <View style={styles.chartCard}>
        <View style={styles.chartBody}>
          <View style={styles.yAxis}>
            <Text style={styles.yTick}>{minDepth.toFixed(2)}m</Text>
            <Text style={styles.yAxisHint}>mbgl</Text>
            <Text style={styles.yTick}>{maxDepth.toFixed(2)}m</Text>
          </View>

          <View
            style={styles.svgContainer}
            onLayout={(e) => setSvgWidth(e.nativeEvent.layout.width)}
          >
            {geometry && svgWidth > 0 && (
              <Svg width={svgWidth} height={CHART_H}>
                <Defs>
                  <LinearGradient id="miniDepthGrad" x1="0" y1="0" x2="0" y2="1">
                    <Stop offset="0%" stopColor={accentColor} stopOpacity="0.28" />
                    <Stop offset="100%" stopColor={accentColor} stopOpacity="0.02" />
                  </LinearGradient>
                </Defs>

                <Line
                  x1={0}
                  y1={PAD_TOP}
                  x2={svgWidth}
                  y2={PAD_TOP}
                  stroke="rgba(148, 163, 184, 0.25)"
                  strokeDasharray="3,3"
                  strokeWidth={1}
                />
                <Line
                  x1={0}
                  y1={CHART_H / 2}
                  x2={svgWidth}
                  y2={CHART_H / 2}
                  stroke="rgba(148, 163, 184, 0.25)"
                  strokeDasharray="3,3"
                  strokeWidth={1}
                />
                <Line
                  x1={0}
                  y1={CHART_H - PAD_BOTTOM}
                  x2={svgWidth}
                  y2={CHART_H - PAD_BOTTOM}
                  stroke="rgba(148, 163, 184, 0.25)"
                  strokeDasharray="3,3"
                  strokeWidth={1}
                />

                {geometry.areaPoints ? (
                  <Polygon points={geometry.areaPoints} fill="url(#miniDepthGrad)" />
                ) : null}

                {points.length >= 2 && (
                  <Polyline
                    points={geometry.linePoints}
                    fill="none"
                    stroke={accentColor}
                    strokeWidth={2.5}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                )}

                {geometry.dots.slice(0, -1).map((d, i) => (
                  <Circle
                    key={i}
                    cx={d.x}
                    cy={d.y}
                    r={2.2}
                    fill={accentColor}
                    opacity={0.55}
                  />
                ))}

                <Circle
                  cx={geometry.last.x}
                  cy={geometry.last.y}
                  r={7}
                  fill={accentColor}
                  opacity={0.2}
                />
                <Circle
                  cx={geometry.last.x}
                  cy={geometry.last.y}
                  r={4}
                  fill={accentColor}
                  stroke="#FFFFFF"
                  strokeWidth={1.5}
                />
              </Svg>
            )}
          </View>
        </View>

        <View style={styles.xAxisRow}>
          {geometry?.xLabels.map((lbl, idx) => (
            <Text
              key={`${lbl}-${idx}`}
              style={[
                styles.xTick,
                idx === (geometry?.xLabels.length ?? 1) - 1 && styles.xTickLatest,
              ]}
            >
              {lbl}
            </Text>
          ))}
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    marginBottom: spacing.md + 2,
  },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.xs + 2,
    gap: spacing.sm,
  },
  title: {
    ...typography.statLabel,
    fontSize: 10.5,
    color: colors.textMuted,
    letterSpacing: 0.7,
    fontWeight: "700",
  },
  deltaBadge: {
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: radii.full,
    backgroundColor: "rgba(148, 163, 184, 0.14)",
  },
  deltaBadgeGood: {
    backgroundColor: colors.positiveBg,
  },
  deltaBadgeWarn: {
    backgroundColor: colors.negativeBg,
  },
  deltaText: {
    fontSize: 10.5,
    fontWeight: "700",
    color: colors.textSecondary,
    fontVariant: ["tabular-nums"],
  },
  deltaTextGood: {
    color: colors.positiveText,
  },
  deltaTextWarn: {
    color: colors.negativeText,
  },
  chartCard: {
    backgroundColor: "rgba(255, 255, 255, 0.65)",
    borderRadius: 16,
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.85)",
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: spacing.sm,
  },
  chartBody: {
    flexDirection: "row",
    alignItems: "stretch",
  },
  yAxis: {
    width: 44,
    height: CHART_H,
    justifyContent: "space-between",
    paddingVertical: 4,
    paddingRight: 6,
  },
  yTick: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.textMuted,
    textAlign: "right",
    fontVariant: ["tabular-nums"],
  },
  yAxisHint: {
    fontSize: 8.5,
    color: colors.chartDarkMuted,
    textAlign: "right",
    textTransform: "uppercase",
    letterSpacing: 0.4,
  },
  svgContainer: {
    flex: 1,
    height: CHART_H,
  },
  xAxisRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    paddingLeft: 44,
    marginTop: 4,
  },
  xTick: {
    fontSize: 10.5,
    fontWeight: "500",
    color: colors.textMuted,
  },
  xTickLatest: {
    fontWeight: "700",
    color: colors.primary,
  },
  emptyCard: {
    backgroundColor: "rgba(248, 250, 252, 0.72)",
    borderRadius: 14,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    marginBottom: spacing.md,
  },
  emptyTitle: {
    fontSize: 11,
    fontWeight: "700",
    color: colors.textSecondary,
    textTransform: "uppercase",
    letterSpacing: 0.6,
    marginBottom: 2,
  },
  emptySub: {
    fontSize: 12,
    color: colors.textMuted,
  },
});
