import React, { useMemo } from "react";
import { View, Text, StyleSheet } from "react-native";
import Svg, {
  Path,
  Line,
  G,
  Rect,
  Circle,
  Text as SvgText,
  Defs,
  LinearGradient,
  Stop,
  ClipPath,
} from "react-native-svg";
import { colors } from "@/constants/colors";

function buildSmoothPath(pts: { x: number; y: number }[]): string {
  if (pts.length === 0) return "";
  if (pts.length === 1) return `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  return d;
}

function buildEnvelopePath(
  upperPts: { x: number; y: number }[],
  lowerPts: { x: number; y: number }[]
): string {
  if (upperPts.length === 0 || lowerPts.length === 0) return "";
  const top = buildSmoothPath(upperPts);
  const revLower = [...lowerPts].reverse();
  const bottomCurve = buildSmoothPath(revLower).replace(/^M [^ ]+ [^ ]+/, "");
  return `${top} L ${revLower[0].x.toFixed(1)} ${revLower[0].y.toFixed(1)}${bottomCurve} Z`;
}

export interface ForecastDataPoint {
  day: number;
  q05: number;
  q50: number;
  q95: number;
  date?: string;
  time?: string;
  confidence_level?: string;
}

export interface ChartDomain {
  dayMin: number;
  dayMax: number;
  yMin: number;
  yMax: number;
}

export interface ForecastChartCanvasProps {
  data: ForecastDataPoint[];
  anchor: number | null;
  width: number;
  height: number;
  interactive?: boolean;
  domain?: ChartDomain;
  crosshairDay?: number | null;
  showConfidenceZones?: boolean;
}

export function ForecastChartCanvas({
  data,
  anchor,
  width,
  height,
  interactive = false,
  domain: propDomain,
  crosshairDay = null,
}: ForecastChartCanvasProps) {
  // 1. Filter out NaN, non-finite, sentinel values (|q| > 1000)
  const validData = useMemo(() => {
    if (!data || !Array.isArray(data)) return [];
    return data
      .filter((p) => {
        if (!p) return false;
        const { day, q05, q50, q95 } = p;
        return (
          Number.isFinite(day) &&
          Number.isFinite(q05) &&
          Number.isFinite(q50) &&
          Number.isFinite(q95) &&
          Math.abs(q50) <= 1000 &&
          Math.abs(q05) <= 1000 &&
          Math.abs(q95) <= 1000
        );
      })
      .sort((a, b) => a.day - b.day);
  }, [data]);

  const padding = useMemo(() => {
    return {
      top: interactive ? 26 : 22,
      bottom: interactive ? 30 : 26,
      left: 54, // room for Y-axis labels including negative depths (e.g. "-15.2m")
      right: interactive ? 24 : 18,
    };
  }, [interactive]);

  const plotW = Math.max(10, width - padding.left - padding.right);
  const plotH = Math.max(10, height - padding.top - padding.bottom);

  // 2. Compute default domain if not provided (focus on q50 deviation so curve is never flat)
  const activeDomain = useMemo<ChartDomain>(() => {
    if (propDomain) return propDomain;

    const dayMin = 0;
    const dayMax = 30;

    if (validData.length === 0) {
      return { dayMin, dayMax, yMin: -20, yMax: -10 };
    }

    const rawFirst = validData[0].q50;
    const alignedAnchor =
      anchor != null && Number.isFinite(anchor)
        ? rawFirst < 0 && anchor > 0
          ? -Math.abs(anchor)
          : rawFirst >= 0 && anchor < 0
          ? Math.abs(anchor)
          : anchor
        : null;

    const q50Vals = validData.map((p) => p.q50);
    if (alignedAnchor != null) q50Vals.push(alignedAnchor);
    const q50Min = Math.min(...q50Vals);
    const q50Max = Math.max(...q50Vals);
    const q50Span = q50Max - q50Min;

    const envVals = validData.flatMap((p) => [p.q05, p.q50, p.q95]);
    if (alignedAnchor != null) envVals.push(alignedAnchor);
    const envMin = Math.min(...envVals);
    const envMax = Math.max(...envVals);
    const envSpan = envMax - envMin;

    // If envelope is within 3x of q50 movement, show full envelope; otherwise zoom to q50 deviation
    const useEnv = q50Span === 0 ? envSpan <= 1.5 : envSpan <= Math.max(0.5, q50Span * 3.5);
    const baseMin = useEnv ? envMin : q50Min;
    const baseMax = useEnv ? envMax : q50Max;
    const baseSpan = baseMax - baseMin;
    const pad = Math.max(0.015, baseSpan * 0.2);

    return { dayMin, dayMax, yMin: baseMin - pad, yMax: baseMax + pad };
  }, [propDomain, validData, anchor]);

  // Coordinate mapping functions (linear in time)
  const spanDays = Math.max(0.1, activeDomain.dayMax - activeDomain.dayMin);
  const spanY = Math.max(0.1, activeDomain.yMax - activeDomain.yMin);

  const toX = (day: number) => {
    return padding.left + ((day - activeDomain.dayMin) / spanDays) * plotW;
  };

  const toY = (val: number) => {
    return padding.top + ((activeDomain.yMax - val) / spanY) * plotH;
  };

  // 3. Dynamic Y-Axis Ticks (4 clean ticks, positive mbgl)
  const yTicks = useMemo(() => {
    const count = 4;
    const ticks: { y: number; label: string }[] = [];
    const decimals = spanY < 3 ? 2 : 1;
    for (let i = 0; i < count; i++) {
      const ratio = i / (count - 1);
      const val = activeDomain.yMax - ratio * spanY;
      const y = padding.top + ratio * plotH;
      ticks.push({
        y,
        label: Math.abs(val).toFixed(decimals),
      });
    }
    return ticks;
  }, [activeDomain.yMax, spanY, plotH, padding.top]);

  // 4. Adapting X-Axis Ticks based on zoom level
  const xTicks = useMemo(() => {
    const ticks: { day: number; x: number; label: string }[] = [];

    if (spanDays >= 20) {
      // Full view: T-0, D7, D14, D21, D30
      const milestones = [0, 7, 14, 21, 30];
      for (const d of milestones) {
        if (d >= activeDomain.dayMin && d <= activeDomain.dayMax) {
          ticks.push({
            day: d,
            x: toX(d),
            label: d === 0 ? "T-0" : `D${d}`,
          });
        }
      }
    } else if (spanDays >= 10) {
      // Mid zoom: every 3-4 days
      const step = 4;
      const startDay = Math.ceil(activeDomain.dayMin / step) * step;
      for (let d = startDay; d <= activeDomain.dayMax; d += step) {
        ticks.push({
          day: d,
          x: toX(d),
          label: d === 0 ? "Today" : `+${d}d`,
        });
      }
    } else if (spanDays >= 5) {
      // High zoom: every 2 days
      const step = 2;
      const startDay = Math.ceil(activeDomain.dayMin / step) * step;
      for (let d = startDay; d <= activeDomain.dayMax; d += step) {
        ticks.push({
          day: d,
          x: toX(d),
          label: `Day ${d}`,
        });
      }
    } else {
      // Very high zoom: every day
      const startDay = Math.ceil(activeDomain.dayMin);
      const endDay = Math.floor(activeDomain.dayMax);
      for (let d = startDay; d <= endDay; d++) {
        ticks.push({
          day: d,
          x: toX(d),
          label: `Day ${d}`,
        });
      }
    }

    return ticks;
  }, [spanDays, activeDomain.dayMin, activeDomain.dayMax, plotW, padding.left]);

  // 5. Smooth Bezier paths for 90% confidence envelope and median (q50)
  const { q50Path, envelopePath } = useMemo(() => {
    if (validData.length < 2 || plotW <= 0) {
      return { q50Path: "", envelopePath: "" };
    }
    const sorted = [...validData].sort((a, b) => a.day - b.day);
    // Keep anchor sign consistent with trajectory (negative mbgl if trajectory is negative)
    const rawFirst = sorted[0].q50;
    let anchorVal = rawFirst;
    if (anchor != null && Number.isFinite(anchor)) {
      anchorVal = rawFirst < 0 && anchor > 0 ? -Math.abs(anchor) : anchor;
    }
    const withStart =
      sorted[0].day > 0.2
        ? [{ day: 0, q05: anchorVal, q50: anchorVal, q95: anchorVal }, ...sorted]
        : sorted;

    const q50Pts = withStart.map((p) => ({ x: toX(p.day), y: toY(p.q50) }));
    const upperPts = withStart.map((p) => ({ x: toX(p.day), y: toY(p.q95) }));
    const lowerPts = withStart.map((p) => ({ x: toX(p.day), y: toY(p.q05) }));

    return {
      q50Path: buildSmoothPath(q50Pts),
      envelopePath: buildEnvelopePath(upperPts, lowerPts),
    };
  }, [validData, anchor, plotW, plotH, activeDomain]);

  if (validData.length < 2) {
    return (
      <View style={[styles.emptyContainer, { width, height }]}>
        <Text style={styles.emptyText}>Forecast unavailable</Text>
      </View>
    );
  }

  // Crosshair point lookup
  const crosshairPt =
    crosshairDay !== null
      ? validData.find((p) => p.day === crosshairDay) ?? null
      : null;

  return (
    <View style={{ width, height, position: "relative" }}>
      <Svg width={width} height={height}>
        <Defs>
          {/* Clip path: guarantees no line or envelope draws outside plot area */}
          <ClipPath id="plotClip">
            <Rect
              x={padding.left}
              y={padding.top}
              width={plotW}
              height={plotH}
            />
          </ClipPath>

          <LinearGradient id="envelopeGrad" x1="0" y1="0" x2="0" y2="1">
            <Stop offset="0%" stopColor={colors.chartCyan} stopOpacity="0.22" />
            <Stop offset="100%" stopColor={colors.primary} stopOpacity="0.08" />
          </LinearGradient>

          <LinearGradient id="lineGlow" x1="0" y1="0" x2="1" y2="0">
            <Stop offset="0%" stopColor={colors.chartCyan} stopOpacity="0.9" />
            <Stop offset="100%" stopColor={colors.chartCyanBright} stopOpacity="1" />
          </LinearGradient>
        </Defs>

        {/* Y-Axis Unit Tag */}
        <SvgText
          x={padding.left - 8}
          y={padding.top - 8}
          fontSize={8.5}
          fontWeight="bold"
          fill={colors.textMuted}
          textAnchor="end"
        >
          mbgl
        </SvgText>

        {/* Horizontal Gridlines & Y-Axis Labels */}
        {yTicks.map((tick, i) => (
          <G key={`ytick-${i}`}>
            <Line
              x1={padding.left}
              y1={tick.y}
              x2={width - padding.right}
              y2={tick.y}
              stroke={colors.border}
              strokeWidth={0.8}
              opacity={0.7}
            />
            <SvgText
              x={padding.left - 8}
              y={tick.y + 3.5}
              fontSize={9.5}
              fontWeight="600"
              fill={colors.textMuted}
              textAnchor="end"
            >
              {tick.label}
            </SvgText>
          </G>
        ))}

        {/* Vertical Milestone Guides & Adapting X-Axis Labels */}
        {xTicks.map((xt, i) => {
          const isT0 = xt.day === 0;
          return (
            <G key={`xtick-${i}`}>
              <Line
                x1={xt.x}
                y1={padding.top}
                x2={xt.x}
                y2={padding.top + plotH}
                stroke={isT0 ? "#B45309" : colors.border}
                strokeWidth={isT0 ? 1.4 : 0.8}
                strokeDasharray={isT0 ? "4 4" : undefined}
                opacity={isT0 ? 0.75 : 0.7}
              />
              <SvgText
                x={xt.x}
                y={padding.top + plotH + 18}
                fontSize={9.5}
                fontWeight={isT0 ? "700" : "500"}
                fill={isT0 ? "#B45309" : colors.textMuted}
                textAnchor="middle"
              >
                {xt.label}
              </SvgText>
            </G>
          );
        })}

        {/* Plot Border Frame */}
        <Rect
          x={padding.left}
          y={padding.top}
          width={plotW}
          height={plotH}
          fill="none"
          stroke={colors.border}
          strokeWidth={0.8}
        />

        {/* ─── CLIPPED PLOT CONTENT ─────────────────────────────────── */}
        <G clipPath="url(#plotClip)">
          {/* Shaded 90% Uncertainty Envelope (q05 - q95) */}
          {envelopePath ? (
            <Path d={envelopePath} fill="url(#envelopeGrad)" />
          ) : null}

          {/* Continuous Median (q50) Forecast Curve */}
          {q50Path ? (
            <Path
              d={q50Path}
              fill="none"
              stroke={colors.primaryDeep}
              strokeWidth={2.5}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ) : null}

          {/* Crosshair Snapped Visuals (interactive modal only) */}
          {crosshairPt && (
            <G>
              <Line
                x1={toX(crosshairPt.day)}
                y1={padding.top}
                x2={toX(crosshairPt.day)}
                y2={padding.top + plotH}
                stroke={colors.primary}
                strokeWidth={1.5}
                strokeDasharray="3 3"
              />
              <Circle
                cx={toX(crosshairPt.day)}
                cy={toY(crosshairPt.q95)}
                r={3.5}
                fill={colors.primary}
                stroke={colors.onPrimary}
                strokeWidth={1}
              />
              <Circle
                cx={toX(crosshairPt.day)}
                cy={toY(crosshairPt.q05)}
                r={3.5}
                fill={colors.primary}
                stroke={colors.onPrimary}
                strokeWidth={1}
              />
              <Circle
                cx={toX(crosshairPt.day)}
                cy={toY(crosshairPt.q50)}
                r={5.5}
                fill={colors.primaryDeep}
                stroke={colors.onPrimary}
                strokeWidth={2}
              />
            </G>
          )}
        </G>
      </Svg>
    </View>
  );
}

const styles = StyleSheet.create({
  emptyContainer: {
    justifyContent: "center",
    alignItems: "center",
  },
  emptyText: {
    fontSize: 12,
    color: colors.textMuted,
    fontWeight: "500",
  },
});
