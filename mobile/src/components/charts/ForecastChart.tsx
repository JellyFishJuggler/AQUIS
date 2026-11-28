import React, { useState, useMemo } from "react";
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  Dimensions,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import {
  ForecastChartCanvas,
  ForecastDataPoint,
} from "./ForecastChartCanvas";
import { ForecastChartModal } from "./ForecastChartModal";

export { ForecastDataPoint } from "./ForecastChartCanvas";
export { ForecastChartModal } from "./ForecastChartModal";
export { ForecastChartCanvas } from "./ForecastChartCanvas";

export interface ForecastChartProps {
  data?: ForecastDataPoint[];
  anchor: number | null;
  stationName?: string;
  trajectory?: any[]; // for backwards compatibility
  height?: number;
}

export function ForecastChart({
  data,
  anchor,
  stationName = "Station Forecast",
  trajectory,
  height = 200,
}: ForecastChartProps) {
  const [modalVisible, setModalVisible] = useState(false);
  const [chartWidth, setChartWidth] = useState(() =>
    Math.max(280, Dimensions.get("window").width - 48)
  );

  // Normalize data contract: data: { day: number; q05: number; q50: number; q95: number }[]
  const normalizedData = useMemo<ForecastDataPoint[]>(() => {
    if (data && Array.isArray(data) && data.length > 0) {
      return data
        .filter(
          (p) =>
            p &&
            Number.isFinite(p.day) &&
            Number.isFinite(p.q05) &&
            Number.isFinite(p.q50) &&
            Number.isFinite(p.q95) &&
            Math.abs(p.q50) <= 1000
        )
        .sort((a, b) => a.day - b.day);
    }

    if (trajectory && Array.isArray(trajectory) && trajectory.length > 0) {
      const validTraj = trajectory.filter(
        (p) =>
          p &&
          p.q05 != null &&
          p.q50 != null &&
          p.q95 != null &&
          !isNaN(p.q05) &&
          !isNaN(p.q50) &&
          !isNaN(p.q95) &&
          Math.abs(Number(p.q50)) <= 1000
      );
      const total = Math.max(validTraj.length, 1);
      return validTraj.map((p, i) => ({
        day: p.day != null ? Number(p.day) : ((i + 1) / total) * 30,
        q05: Number(p.q05),
        q50: Number(p.q50),
        q95: Number(p.q95),
        time: p.time,
        confidence_level: p.confidence_level,
      }));
    }

    return [];
  }, [data, trajectory]);

  // Compute tier boundaries
  const { highEnd, directionalEnd } = useMemo(() => {
    if (normalizedData.length === 0) {
      return { highEnd: 4, directionalEnd: 6 };
    }

    let hEnd = 0;
    let dEnd = 0;
    let lastConf = (normalizedData[0]?.confidence_level ?? "HIGH").toUpperCase();

    for (const p of normalizedData) {
      const conf = (p.confidence_level ?? "DIRECTIONAL").toUpperCase();
      if (lastConf === "HIGH" && conf !== "HIGH" && hEnd === 0) {
        hEnd = p.day;
      }
      if (lastConf !== "LOW" && conf === "LOW" && dEnd === 0) {
        dEnd = p.day;
      }
      lastConf = conf;
    }

    if (hEnd === 0) hEnd = Math.min(4, Math.floor(normalizedData.length / 4));
    if (dEnd === 0) dEnd = Math.min(6, Math.floor(normalizedData.length / 2));

    return { highEnd: hEnd, directionalEnd: dEnd };
  }, [normalizedData]);

  if (normalizedData.length < 2) {
    return (
      <View style={[styles.emptyWrap, { height }]}>
        <Text style={styles.emptyText}>Forecast not available right now</Text>
      </View>
    );
  }

  return (
    <View style={styles.wrap}>
      {/* ─── CARD HEADER ROW: Title & Expand Button ─────── */}
      <View style={styles.headerRow}>
        <Text style={styles.titleText}>30-Day Trajectory</Text>
        <TouchableOpacity
          style={styles.expandBtn}
          onPress={() => setModalVisible(true)}
          hitSlop={{ top: 10, bottom: 10, left: 10, right: 10 }}
          activeOpacity={0.7}
          accessibilityLabel="Expand chart full screen"
        >
          <Text style={styles.expandBtnText}>Expand</Text>
          <Ionicons name="expand-outline" size={14} color={colors.textPrimary} />
        </TouchableOpacity>
      </View>

      {/* ─── HORIZON CONFIDENCE PILLS ───────────────────── */}
      <View style={styles.tierRow}>
        <View style={styles.tierBadgeActive}>
          <Text style={styles.tierTextActive}>D1-{highEnd} High</Text>
        </View>
        <View style={styles.tierBadge}>
          <Text style={styles.tierText}>
            D{highEnd + 1}-{directionalEnd} Directional
          </Text>
        </View>
        <View style={styles.tierBadge}>
          <Text style={styles.tierText}>D{directionalEnd + 1}-30 Wide</Text>
        </View>
      </View>

      {/* ─── INLINE CHART CANVAS ───────────────────────────────────── */}
      <View
        style={styles.chartContainer}
        onLayout={(e) => {
          const w = e.nativeEvent.layout.width;
          if (w > 0 && Math.abs(w - chartWidth) > 1) {
            setChartWidth(w);
          }
        }}
      >
        {chartWidth > 0 && (
          <ForecastChartCanvas
            data={normalizedData}
            anchor={anchor}
            width={chartWidth}
            height={height}
            interactive={false}
            showConfidenceZones={true}
          />
        )}
      </View>

      {/* ─── FULL-SCREEN MODAL ─────────────────────────────────────── */}
      <ForecastChartModal
        visible={modalVisible}
        onClose={() => setModalVisible(false)}
        data={normalizedData}
        anchor={anchor}
        stationName={stationName}
      />
    </View>
  );
}

// Default export as well for flexibility
export default ForecastChart;

const styles = StyleSheet.create({
  wrap: {
    marginTop: 0,
  },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: spacing.sm,
  },
  titleText: {
    fontSize: 17,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  tierRow: {
    flexDirection: "row",
    gap: spacing.xs,
    flexWrap: "wrap",
    marginBottom: spacing.md,
  },
  tierBadgeActive: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
    backgroundColor: colors.primaryLight,
    borderWidth: 1,
    borderColor: colors.primaryMuted,
  },
  tierTextActive: {
    fontSize: 11,
    fontWeight: "700",
    color: colors.primaryDeep,
  },
  tierBadge: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  tierText: {
    fontSize: 11,
    fontWeight: "600",
    color: colors.textSecondary,
  },
  expandBtn: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 1,
    borderRadius: radii.full,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  expandBtnText: {
    fontSize: 12,
    fontWeight: "600",
    color: colors.textPrimary,
  },
  chartContainer: {
    height: 200,
    width: "100%",
    position: "relative",
    marginBottom: spacing.sm,
  },
  emptyWrap: {
    justifyContent: "center",
    alignItems: "center",
  },
  emptyText: {
    fontSize: 12,
    color: colors.textMuted,
    fontWeight: "500",
  },
});
