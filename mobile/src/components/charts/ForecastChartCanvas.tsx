import React, { useMemo } from "react";
import { View, Text, StyleSheet } from "react-native";
import Svg, {
  Polyline,
  Polygon,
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
  showConfidenceZones = true,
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

  // 2. Compute default domain if not provided
  const activeDomain = useMemo<ChartDomain>(() => {
    if (propDomain) return propDomain;

    const dayMin = 0;
    const dayMax = 30;

    const allVals = validData.flatMap((p) => [p.q05, p.q50, p.q95]);
    if (anchor != null && Number.isFinite(anchor)) {
      allVals.push(anchor);
    }

    if (allVals.length === 0) {
      return { dayMin, dayMax, yMin: -20, yMax: -10 };
    }

    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const rawSpan = rawMax - rawMin;
    const pad = Math.max(0.35, rawSpan * 0.15);
    const yMin = rawMin - pad;
    const yMax = rawMax + pad;

    return { dayMin, dayMax, yMin, yMax };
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

  // 3. Dynamic Y-Axis Ticks (4 to 5 clean ticks, formatted to 1 decimal)
  const yTicks = useMemo(() => {
    const count = 5;
    const ticks: { y: number; label: string }[] = [];
    const decimals = spanY < 3 ? 2 : 1;
    for (let i = 0; i < count; i++) {
      const ratio = i / (count - 1);
      const val = activeDomain.yMax - ratio * spanY;
      const y = padding.top + ratio * plotH;
      ticks.push({
        y,
        label: `${val.toFixed(decimals)}m`,
      });
    }
    return ticks;
  }, [activeDomain.yMax, spanY, plotH, padding.top]);

  // 4. Adapting X-Axis Ticks based on zoom level
  const xTicks = useMemo(() => {
    const ticks: { day: number; x: number; label: string }[] = [];

    if (spanDays >= 20) {
      // Full view: Today, +7d, +14d, +21d, +30d
      const milestones = [0, 7, 14, 21, 30];
      for (const d of milestones) {
        if (d >= activeDomain.dayMin && d <= activeDomain.dayMax) {
          ticks.push({
            day: d,
            x: toX(d),
            label: d === 0 ? "Today" : `+${d}d`,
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

  // 5. SVG Points for 90% confidence envelope polygon
  const envelopePoints = useMemo(() => {
    if (validData.length < 2 || plotW <= 0) return "";
    const topEdge = validData.map((p) => `${toX(p.day).toFixed(1)},${toY(p.q95).toFixed(1)}`);
    const bottomEdge = [...validData]
      .reverse()
      .map((p) => `${toX(p.day).toFixed(1)},${toY(p.q05).toFixed(1)}`);
    return `${topEdge.join(" ")} ${bottomEdge.join(" ")}`;
  }, [validData, plotW, plotH, activeDomain]);

  // 6. SVG Points for median forecast curve (q50)
  const q50Points = useMemo(() => {
    if (validData.length < 2 || plotW <= 0) return "";
    return validData
      .map((p) => `${toX(p.day).toFixed(1)},${toY(p.q50).toFixed(1)}`)
      .join(" ");
  }, [validData, plotW, plotH, activeDomain]);

  if (validData.length < 2) {
    return (
      <View style={[styles.emptyContainer, { width, height }]}>
        <Text style={styles.emptyText}>Forecast unavailable</Text>
      </View>
    );
  }

  const anchorValid = anchor != null && Number.isFinite(anchor);
  const anchorY = anchorValid ? toY(anchor) : null;
  const lastPt = validData[validData.length - 1];
  const lastX = toX(lastPt.day);
  const lastY = toY(lastPt.q50);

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
              stroke={colors.chartGrid || colors.borderStrong}
              strokeWidth={0.8}
              strokeDasharray="3 3"
              opacity={0.6}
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
        {xTicks.map((xt, i) => (
          <G key={`xtick-${i}`}>
            <Line
              x1={xt.x}
              y1={padding.top}
              x2={xt.x}
              y2={padding.top + plotH}
              stroke={colors.chartGrid || colors.borderStrong}
              strokeWidth={0.6}
              strokeDasharray="2 4"
              opacity={0.4}
            />
            <SvgText
              x={xt.x}
              y={padding.top + plotH + 18}
              fontSize={9.5}
              fontWeight="500"
              fill={colors.textMuted}
              textAnchor="middle"
            >
              {xt.label}
            </SvgText>
          </G>
        ))}

        {/* ─── CLIPPED PLOT CONTENT ─────────────────────────────────── */}
        <G clipPath="url(#plotClip)">
          {/* Three Confidence-Zone Background Bands */}
          {showConfidenceZones && (
            <G>
              {/* D1-D4: High confidence (Greenish tint) */}
              <Rect
                x={toX(0)}
                y={padding.top}
                width={Math.max(0, toX(4) - toX(0))}
                height={plotH}
                fill={colors.positive}
                fillOpacity={0.06}
              />
              {/* D5-D6: Directional confidence (Amber tint) */}
              <Rect
                x={toX(4)}
                y={padding.top}
                width={Math.max(0, toX(6) - toX(4))}
                height={plotH}
                fill={colors.warning}
                fillOpacity={0.06}
              />
              {/* D7-D30: Wide uncertainty (Subtle slate tint) */}
              <Rect
                x={toX(6)}
                y={padding.top}
                width={Math.max(0, toX(30) - toX(6))}
                height={plotH}
                fill={colors.textMuted}
                fillOpacity={0.03}
              />
              {/* Vertical boundary dividers at D4 and D6 */}
              <Line
                x1={toX(4)}
                y1={padding.top}
                x2={toX(4)}
                y2={padding.top + plotH}
                stroke={colors.positive}
                strokeWidth={0.8}
                strokeDasharray="2 2"
                opacity={0.35}
              />
              <Line
                x1={toX(6)}
                y1={padding.top}
                x2={toX(6)}
                y2={padding.top + plotH}
                stroke={colors.warning}
                strokeWidth={0.8}
                strokeDasharray="2 2"
                opacity={0.35}
              />
            </G>
          )}

          {/* Shaded 90% Uncertainty Envelope (q05 - q95) */}
          {envelopePoints.length > 0 && (
            <Polygon
              points={envelopePoints}
              fill="url(#envelopeGrad)"
              stroke={colors.chartEnvelopeStroke}
              strokeWidth={0.8}
            />
          )}

          {/* T-0 Anchor Reference Line */}
          {anchorY !== null && (
            <Line
              x1={padding.left}
              y1={anchorY}
              x2={width - padding.right}
              y2={anchorY}
              stroke={colors.warning}
              strokeWidth={1.2}
              strokeDasharray="4 4"
              opacity={0.85}
            />
          )}

          {/* Continuous Median (q50) Forecast Curve */}
          {q50Points.length > 0 && (
            <Polyline
              points={q50Points}
              fill="none"
              stroke="url(#lineGlow)"
              strokeWidth={2.8}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Milestone Dots along the Curve */}
          {xTicks.map((xt) => {
            const pt = validData.find((p) => p.day === xt.day);
            if (!pt) return null;
            return (
              <Circle
                key={`dot-${xt.day}`}
                cx={toX(pt.day)}
                cy={toY(pt.q50)}
                r={3.5}
                fill={colors.chartCyan}
                stroke={colors.surface}
                strokeWidth={1.5}
              />
            );
          })}

          {/* Crosshair Snapped Visuals */}
          {crosshairPt && (
            <G>
              {/* Vertical snap line */}
              <Line
                x1={toX(crosshairPt.day)}
                y1={padding.top}
                x2={toX(crosshairPt.day)}
                y2={padding.top + plotH}
                stroke={colors.chartCyanBright}
                strokeWidth={1.5}
                strokeDasharray="3 3"
              />
              {/* Indicator dots at q05, q50, q95 */}
              <Circle
                cx={toX(crosshairPt.day)}
                cy={toY(crosshairPt.q95)}
                r={3.5}
                fill={colors.chartCyan}
                stroke={colors.onPrimary}
                strokeWidth={1}
              />
              <Circle
                cx={toX(crosshairPt.day)}
                cy={toY(crosshairPt.q05)}
                r={3.5}
                fill={colors.chartCyan}
                stroke={colors.onPrimary}
                strokeWidth={1}
              />
              <Circle
                cx={toX(crosshairPt.day)}
                cy={toY(crosshairPt.q50)}
                r={6}
                fill={colors.chartCyanBright}
                stroke={colors.onPrimary}
                strokeWidth={2}
              />
            </G>
          )}
        </G>

        {/* ─── CALLOUT BADGES (Outside clipPath for crisp rendering) ── */}

        {/* T-0 Anchor Badge (Left aligned, shown when anchor is within visible window) */}
        {anchor !== null &&
          anchorY !== null &&
          anchorY >= padding.top - 12 &&
          anchorY <= padding.top + plotH + 12 &&
          activeDomain.dayMin <= 1 && (
            <G>
              <Rect
                x={padding.left + 6}
                y={Math.max(4, anchorY - 18)}
                width={88}
                height={15}
                rx={3.5}
                fill={colors.chartDarkSurface}
                stroke={colors.warning}
                strokeWidth={0.8}
                opacity={0.95}
              />
              <SvgText
                x={padding.left + 50}
                y={Math.max(4, anchorY - 18) + 11}
                fontSize={8.5}
                fontWeight="bold"
                fill={colors.chartAnchorText}
                textAnchor="middle"
              >
                T-0: {anchor.toFixed(2)}m
              </SvgText>
            </G>
          )}

        {/* D+30 Projected Horizon Badge (Right aligned, shown when day 30 is in view) */}
        {activeDomain.dayMax >= 29.5 &&
          lastY >= padding.top - 15 &&
          lastY <= padding.top + plotH + 15 && (
            <G>
              <Circle
                cx={lastX}
                cy={lastY}
                r={5}
                fill={colors.chartCyanBright}
                stroke={colors.onPrimary}
                strokeWidth={1.5}
              />
              <Rect
                x={Math.min(width - 72, lastX - 58)}
                y={Math.max(padding.top - 8, lastY - 22)}
                width={66}
                height={17}
                rx={4}
                fill={colors.primary}
              />
              <SvgText
                x={Math.min(width - 72, lastX - 58) + 33}
                y={Math.max(padding.top - 8, lastY - 22) + 12}
                fontSize={9}
                fontWeight="bold"
                fill={colors.onPrimary}
                textAnchor="middle"
              >
                {lastPt.q50.toFixed(2)}m
              </SvgText>
            </G>
          )}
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
