import React from "react";
import { View, Text, TouchableOpacity, StyleSheet } from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import { formatIstShort } from "@/utils/timezone";

interface MapHeaderProps {
  activeFeedCount: number;
  delayedCount: number;
  noDataCount: number;
  totalStations: number;
  datasetLast: string | null;
  loading: boolean;
  hasError: boolean;
  syncProgress?: { done: number; total: number } | null;
  userInitials: string | null;
  legendOpen: boolean;
  onToggleLegend: () => void;
  onPressProfile: () => void;
}

export function MapHeader({
  activeFeedCount,
  delayedCount,
  noDataCount,
  totalStations,
  datasetLast,
  loading,
  hasError,
  syncProgress,
  userInitials,
  legendOpen,
  onToggleLegend,
  onPressProfile,
}: MapHeaderProps) {
  const statusColor = hasError
    ? colors.negative
    : loading
    ? colors.warning
    : colors.positive;

  let subtitle = "Syncing live telemetry...";
  if (hasError) {
    subtitle = "Telemetry service offline";
  } else if (!loading && totalStations > 0) {
    const baseCounts =
      noDataCount > 0
        ? `${activeFeedCount} Live · ${delayedCount} Delayed · ${noDataCount} Offline`
        : `${activeFeedCount} Live · ${delayedCount} Delayed`;
    const syncText = syncProgress
      ? ` · Verifying ${syncProgress.done}/${syncProgress.total}`
      : datasetLast
      ? ` · Sync ${formatIstShort(datasetLast.replace(" ", "T"))}`
      : "";
    subtitle = `${baseCounts}${syncText}`;
  }

  return (
    <View style={styles.wrapper}>
      <View style={styles.glassBar}>
        <View style={styles.left}>
          <View style={styles.logoBox}>
            <Ionicons name="water" size={18} color={colors.onPrimary} />
          </View>
          <View style={styles.titleBlock}>
            <View style={styles.brandRow}>
              <Text style={styles.brandText}>AQUIS</Text>
              <View
                style={[
                  styles.livePill,
                  {
                    borderColor: statusColor + "40",
                    backgroundColor: statusColor + "14",
                  },
                ]}
              >
                <View style={[styles.statusDot, { backgroundColor: statusColor }]} />
                <Text style={[styles.livePillText, { color: statusColor }]}>
                  {hasError ? "OFFLINE" : loading ? "SYNCING" : "LIVE"}
                </Text>
              </View>
            </View>
            <Text style={styles.subtitle} numberOfLines={1}>
              {subtitle}
            </Text>
          </View>
        </View>

        <View style={styles.right}>
          <TouchableOpacity
            style={[styles.iconBtn, legendOpen && styles.iconBtnActive]}
            onPress={onToggleLegend}
            activeOpacity={0.75}
            accessibilityLabel="Toggle groundwater severity legend"
          >
            <Ionicons
              name={legendOpen ? "layers" : "layers-outline"}
              size={18}
              color={legendOpen ? colors.onPrimary : colors.primaryDeep}
            />
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.avatarBtn}
            onPress={onPressProfile}
            activeOpacity={0.8}
            accessibilityLabel="Open fleet and telemetry summary"
          >
            {userInitials ? (
              <Text style={styles.avatarText}>{userInitials}</Text>
            ) : (
              <Ionicons name="person" size={16} color={colors.onPrimary} />
            )}
          </TouchableOpacity>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    paddingHorizontal: spacing.md,
  },
  glassBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.high,
  },
  left: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm + 2,
    flex: 1,
  },
  logoBox: {
    width: 36,
    height: 36,
    borderRadius: 12,
    backgroundColor: colors.primary,
    alignItems: "center",
    justifyContent: "center",
  },
  titleBlock: {
    flex: 1,
    gap: 1,
  },
  brandRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs + 2,
  },
  brandText: {
    fontSize: 16,
    fontWeight: "800",
    color: colors.textPrimary,
    letterSpacing: 0.6,
  },
  livePill: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: radii.full,
    borderWidth: 1,
    gap: 4,
  },
  statusDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  livePillText: {
    fontSize: 9,
    fontWeight: "700",
    letterSpacing: 0.5,
  },
  subtitle: {
    ...typography.caption,
    fontSize: 11,
    color: colors.textSecondary,
    fontWeight: "500",
  },
  right: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs + 2,
    marginLeft: spacing.sm,
  },
  iconBtn: {
    width: 34,
    height: 34,
    borderRadius: 12,
    backgroundColor: colors.glassTintBlue,
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
    alignItems: "center",
    justifyContent: "center",
  },
  iconBtnActive: {
    backgroundColor: colors.primary,
    borderColor: colors.primary,
  },
  avatarBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: colors.primary,
    alignItems: "center",
    justifyContent: "center",
  },
  avatarText: {
    fontSize: 12,
    fontWeight: "700",
    color: colors.onPrimary,
  },
});
