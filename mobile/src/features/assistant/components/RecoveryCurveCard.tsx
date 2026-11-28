import React, { useMemo, useState } from "react";
import { View, Text, StyleSheet, Dimensions } from "react-native";
import Svg, {
  Polyline,
  Polygon,
  Line,
  Circle,
  Defs,
  LinearGradient,
  Stop,
  Text as SvgText,
} from "react-native-svg";
import { colors, typography } from "@/constants/colors";
import { spacing, radii } from "@/constants/spacing";
import { formatIstShort } from "@/utils/timezone";
import type { AssistantResponse } from "@/types/assistant";
import type { ResolvedStationState } from "@/features/map/utils/telemetry";

interface Pt {
  time: string;
  value: number;
  kind: "hist" | "fc";
}

export function RecoveryCurveCard({
  facts,
  series,
  forecast,
  resolved,
}: {
  facts: NonNullable<AssistantResponse["facts"]>;
  series: any;
  forecast: any;
  resolved?: ResolvedStationState;
}) {
  const [chartW, setChartW] = useState(() =>
    Math.max(220, Dimensions.get("window").width - 108)
  );

  const { historical, forecastPts } = useMemo(() => {
    const rawPts = Array.isArray(series?.points) ? series.points : [];
    const validHist = rawPts
      .filter(
        (p: any) =>
          p?.gwl != null &&
          Number.isFinite(p.gwl) &&
          Math.abs(p.gwl) <= 60 &&
          p?.time
      )
      .sort((a: any, b: any) => String(a.time).localeCompare(String(b.time)));

    let histSlice: Pt[] = [];
    if (validHist.length > 0) {
      const latestMs = new Date(validHist[validHist.length - 1].time).getTime();
      const cutoffMs = Number.isFinite(latestMs)
        ? latestMs - 180 * 86_400_000
        : 0;
      const recent = validHist.filter((p: any) => {
        const ms = new Date(p.time).getTime();
        return !Number.isFinite(ms) || ms >= cutoffMs;
      });
      const step = Math.max(1, Math.floor(recent.length / 40));
      histSlice = recent
        .filter((_: any, i: number) => i % step === 0 || i === recent.length - 1)
        .map((p: any) => ({
          time: String(p.time),
          value: -Math.abs(Number(p.gwl)),
          kind: "hist" as const,
        }));
    }

    const rawFc = Array.isArray(forecast?.trajectory) ? forecast.trajectory : [];
    const fcStep = Math.max(1, Math.floor(rawFc.length / 20));
    const fcSlice: Pt[] = rawFc
      .filter(
        (p: any, i: number) =>
          (i % fcStep === 0 || i === rawFc.length - 1) &&
          (p?.q50 != null || p?.gwl != null)
      )
      .map((p: any) => ({
        time: String(p.time),
        value: -Math.abs(Number(p.q50 ?? p.gwl)),
        kind: "fc" as const,
      }))
      .filter((p: Pt) => Number.isFinite(p.value));

    return { historical: histSlice, forecastPts: fcSlice };
  }, [series, forecast]);

  const allPts = useMemo(
    () => [...historical, ...forecastPts],
    [historical, forecastPts]
  );

  if (allPts.length < 2) return null;

  const rawCurrent = resolved?.effectiveRawGwl ?? facts.last;
  const hasCurrent = rawCurrent != null && Number.isFinite(rawCurrent);
  const currentDepth = hasCurrent ? -Math.abs(rawCurrent) : null;
  const day30 =
    resolved?.day30Depth ??
    forecast?.trajectory_30d?.level ??
    (Number.isFinite(facts.forecast?.day30_pred) ? facts.forecast?.day30_pred : null);
  const day30Signed =
    day30 != null && Number.isFinite(day30) ? -Math.abs(day30) : null;
  const delta =
    day30Signed != null && currentDepth != null
      ? day30Signed - currentDepth
      : (resolved?.change30d ?? facts.forecast?.change_30d_pred ?? null);

  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 24;
  const chartH = 144;
  const plotW = Math.max(chartW - padL - padR, 0);
  const plotH = chartH - padT - padB;

  const vals = allPts.map((p) => p.value);
  const vMin = Math.min(...vals);
  const vMax = Math.max(...vals);
  const span = vMax - vMin;
  const pad = Math.max(0.05, span * 0.15);
  const yMin = vMin - pad;
  const yMax = vMax + pad;
  const ySpan = yMax - yMin || 1;

  const toX = (idx: number) =>
    padL + (idx / Math.max(allPts.length - 1, 1)) * plotW;
  const toY = (val: number) =>
    padT + ((yMax - val) / ySpan) * plotH;

  const histCoords = historical.map((p, i) => ({
    x: toX(i),
    y: toY(p.value),
  }));
  const fcCoords = forecastPts.map((p, i) => ({
    x: toX(historical.length + i),
    y: toY(p.value),
  }));

  const histPoly = histCoords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const fcBridge =
    histCoords.length > 0 && fcCoords.length > 0
      ? [histCoords[histCoords.length - 1], ...fcCoords]
      : fcCoords;
  const fcPoly = fcBridge.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");

  const allCoords = [...histCoords, ...fcCoords];
  const areaPoly =
    allCoords.length >= 2
      ? `${allCoords[0].x.toFixed(1)},${(padT + plotH).toFixed(1)} ` +
        allCoords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ") +
        ` ${allCoords[allCoords.length - 1].x.toFixed(1)},${(padT + plotH).toFixed(1)}`
      : "";

  const yTicks = [0, 0.5, 1].map((t) => {
    const val = yMax - t * ySpan;
    return { y: padT + t * plotH, label: val.toFixed(1) };
  });

  const xTickIndices = [0, Math.floor((allPts.length - 1) / 2), allPts.length - 1];

  return (
    <View style={styles.vizCard}>
      <View style={styles.vizCardHeader}>
        <Text style={styles.vizCardTitle}>DEPTH TRAJECTORY (mbgl)</Text>
        {delta != null && Number.isFinite(delta) && (
          <View
            style={[
              styles.deltaBadge,
              {
                backgroundColor:
                  delta >= 0 ? colors.positiveBg : colors.negativeBg,
              },
            ]}
          >
            <Text
              style={[
                styles.deltaBadgeText,
                {
                  color: delta >= 0 ? colors.positiveText : colors.negativeText,
                },
              ]}
            >
              {delta >= 0 ? "+" : ""}
              {delta.toFixed(2)}m 30D
            </Text>
          </View>
        )}
      </View>

      <View
        style={styles.svgWrap}
        onLayout={(e) => setChartW(e.nativeEvent.layout.width)}
      >
        {chartW > 0 && (
          <Svg width={chartW} height={chartH}>
            <Defs>
              <LinearGradient id="assistantAreaGrad" x1="0" y1="0" x2="0" y2="1">
                <Stop offset="0" stopColor={colors.primary} stopOpacity="0.22" />
                <Stop offset="1" stopColor={colors.primary} stopOpacity="0.02" />
              </LinearGradient>
            </Defs>

            {yTicks.map((tick, idx) => (
              <React.Fragment key={idx}>
                <Line
                  x1={padL}
                  y1={tick.y}
                  x2={chartW - padR}
                  y2={tick.y}
                  stroke={colors.border}
                  strokeWidth={0.8}
                  strokeDasharray="3,3"
                />
                <SvgText
                  x={padL - 5}
                  y={tick.y + 3}
                  fontSize={9}
                  fill={colors.textMuted}
                  textAnchor="end"
                >
                  {tick.label}
                </SvgText>
              </React.Fragment>
            ))}

            {areaPoly ? (
              <Polygon points={areaPoly} fill="url(#assistantAreaGrad)" />
            ) : null}

            {histPoly ? (
              <Polyline
                points={histPoly}
                fill="none"
                stroke={colors.primary}
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            ) : null}

            {fcPoly ? (
              <Polyline
                points={fcPoly}
                fill="none"
                stroke={colors.chartCyan}
                strokeWidth={2}
                strokeDasharray="4,3"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            ) : null}

            {histCoords.length > 0 && (
              <Circle
                cx={histCoords[histCoords.length - 1].x}
                cy={histCoords[histCoords.length - 1].y}
                r={3.5}
                fill={colors.primary}
                stroke={colors.surface}
                strokeWidth={1.5}
              />
            )}

            {xTickIndices.map((ptIdx, idx) => {
              const pt = allPts[ptIdx];
              if (!pt) return null;
              const x = toX(ptIdx);
              const anchor =
                idx === 0 ? "start" : idx === 2 ? "end" : "middle";
              return (
                <SvgText
                  key={idx}
                  x={x}
                  y={chartH - 4}
                  fontSize={9}
                  fill={colors.textMuted}
                  textAnchor={anchor}
                >
                  {formatIstShort(pt.time)}
                </SvgText>
              );
            })}
          </Svg>
        )}
      </View>

      <View style={styles.legendRow}>
        {historical.length > 0 && (
          <View style={styles.legendItem}>
            <View style={[styles.legendLine, { backgroundColor: colors.primary }]} />
            <Text style={styles.legendText}>Observed</Text>
          </View>
        )}
        {forecastPts.length > 0 && (
          <View style={styles.legendItem}>
            <View
              style={[styles.legendLine, { backgroundColor: colors.chartCyan }]}
            />
            <Text style={styles.legendText}>30D Forecast</Text>
          </View>
        )}
      </View>

      <View style={styles.pillRow}>
        {currentDepth != null && (
          <View style={styles.pill}>
            <Text style={styles.pillText}>
              Now: {currentDepth.toFixed(2)} mbgl
            </Text>
          </View>
        )}
        {day30Signed != null && (
          <View style={styles.pill}>
            <Text style={styles.pillText}>
              Day 30: {day30Signed.toFixed(2)} mbgl
            </Text>
          </View>
        )}
        {facts.forecast?.station_stride_rmse != null && (
          <View style={styles.pill}>
            <Text style={styles.pillText}>
              RMSE: {facts.forecast.station_stride_rmse.toFixed(2)}m
            </Text>
          </View>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  vizCard: {
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: 16,
    padding: spacing.md,
    marginTop: spacing.xs,
    borderWidth: 1,
    borderColor: colors.border,
  },
  vizCardHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.xs,
  },
  vizCardTitle: {
    ...typography.labelSm,
    color: colors.textSecondary,
    letterSpacing: 0.4,
    flex: 1,
  },
  deltaBadge: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 2,
    marginLeft: spacing.sm,
  },
  deltaBadgeText: {
    fontWeight: "700",
    fontSize: 10,
  },
  svgWrap: {
    width: "100%",
    minHeight: 128,
  },
  legendRow: {
    flexDirection: "row",
    gap: spacing.md,
    marginTop: spacing.xs,
  },
  legendItem: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
  },
  legendLine: {
    width: 12,
    height: 2.5,
    borderRadius: 1.5,
  },
  legendText: {
    fontSize: 10,
    color: colors.textMuted,
  },
  pillRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: spacing.xs,
    marginTop: spacing.sm,
  },
  pill: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 3,
    borderWidth: 1,
    borderColor: colors.border,
  },
  pillText: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.primaryDeep,
  },
});
