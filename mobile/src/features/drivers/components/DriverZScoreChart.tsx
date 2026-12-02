import React from "react";
import Svg, { Polyline, Line, G, Rect, Text as SvgText } from "react-native-svg";
import { colors } from "@/constants/colors";
import type { PairedPoint } from "../constants/driverConfig";
import { zScoreNormalize } from "../utils/driverMath";

const CHART_PADDING = { top: 16, right: 12, bottom: 20, left: 12 };

export function DriverZScoreChart({
  pairedData,
  driverColor,
  chartWidth,
  chartHeight,
}: {
  pairedData: PairedPoint[];
  driverColor: string;
  chartWidth: number;
  chartHeight: number;
}) {
  const padding = CHART_PADDING;
  const plotW = chartWidth - padding.left - padding.right;
  const plotH = chartHeight - padding.top - padding.bottom;

  const gwlZ = zScoreNormalize(pairedData.map((p) => p.gwl));
  const drvZ = zScoreNormalize(pairedData.map((p) => p.driver));

  const allZ = [...gwlZ, ...drvZ];
  const zMin = Math.min(...allZ);
  const zMax = Math.max(...allZ);
  const zRange = zMax - zMin || 1;
  const zPad = zRange * 0.05;
  const yMin = zMin - zPad;
  const yMax = zMax + zPad;
  const yRange = yMax - yMin;

  const n = pairedData.length;

  const gwlPoints = gwlZ.map((z, i) => {
    const x = padding.left + (i / Math.max(n - 1, 1)) * plotW;
    const y = padding.top + ((yMax - z) / yRange) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const drvPoints = drvZ.map((z, i) => {
    const x = padding.left + (i / Math.max(n - 1, 1)) * plotW;
    const y = padding.top + ((yMax - z) / yRange) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const gridLines = [0, 1, 2, 3, 4].map((i) => {
    const y = padding.top + (i / 4) * plotH;
    const zVal = yMax - (i / 4) * yRange;
    return { y, label: zVal.toFixed(1) };
  });

  return (
    <Svg width={chartWidth} height={chartHeight}>
      {gridLines.map((gl, i) => (
        <G key={i}>
          <Line
            x1={padding.left}
            y1={gl.y}
            x2={chartWidth - padding.right}
            y2={gl.y}
            stroke={colors.border}
            strokeWidth={0.5}
            opacity={0.4}
          />
          <SvgText
            x={padding.left - 2}
            y={gl.y + 3}
            fontSize={8}
            fill={colors.textMuted}
            textAnchor="end"
          >
            {gl.label}
          </SvgText>
        </G>
      ))}

      <Polyline
        points={gwlPoints.join(" ")}
        fill="none"
        stroke={colors.primary}
        strokeWidth={1.5}
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      <Polyline
        points={drvPoints.join(" ")}
        fill="none"
        stroke={driverColor}
        strokeWidth={1.5}
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {n <= 60 &&
        gwlZ.map((z, i) => {
          const x = padding.left + (i / Math.max(n - 1, 1)) * plotW;
          const y = padding.top + ((yMax - z) / yRange) * plotH;
          return (
            <G key={`gd-${i}`}>
              <Rect x={x - 2} y={y - 2} width={4} height={4} rx={2} fill={colors.primary} />
            </G>
          );
        })}

      {n <= 60 &&
        drvZ.map((z, i) => {
          const x = padding.left + (i / Math.max(n - 1, 1)) * plotW;
          const y = padding.top + ((yMax - z) / yRange) * plotH;
          return (
            <G key={`dd-${i}`}>
              <Rect x={x - 2} y={y - 2} width={4} height={4} rx={2} fill={driverColor} />
            </G>
          );
        })}
    </Svg>
  );
}
