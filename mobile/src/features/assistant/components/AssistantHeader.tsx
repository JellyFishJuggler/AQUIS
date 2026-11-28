import React from "react";
import { View, Text, StyleSheet } from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { colors } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";

export function AssistantHeader({ district }: { district?: string }) {
  const insets = useSafeAreaInsets();
  return (
    <View style={[styles.wrapper, { paddingTop: insets.top + spacing.xs }]}>
      <View style={styles.header}>
        <View style={styles.headerLeft}>
          <View style={styles.logoBox}>
            <Ionicons name="water" size={17} color={colors.onPrimary} />
          </View>
          <Text style={styles.brandText}>AQUIS</Text>
        </View>
        <View style={styles.headerCenter}>
          <View style={styles.liveDot} />
          <Text style={styles.contextLabel} numberOfLines={1}>
            {district?.toUpperCase() ?? "AQUIS"} • ASSISTANT
          </Text>
        </View>
        <View style={styles.headerRight}>
          <View style={styles.profileIcon}>
            <Ionicons name="sparkles" size={15} color={colors.onPrimary} />
          </View>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    paddingHorizontal: spacing.md,
    paddingBottom: spacing.xs,
  },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderRadius: 20,
    backgroundColor: colors.glassSurfaceStrong,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.medium,
  },
  headerLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  logoBox: {
    width: 32,
    height: 32,
    borderRadius: radii.md + 2,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
  },
  brandText: {
    fontSize: 16,
    fontWeight: "800",
    color: colors.textPrimary,
    letterSpacing: 0.6,
  },
  headerCenter: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    flexShrink: 1,
    paddingHorizontal: spacing.xs,
  },
  liveDot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: colors.positive,
  },
  contextLabel: {
    fontSize: 11,
    fontWeight: "600",
    color: colors.textSecondary,
    letterSpacing: 0.4,
  },
  headerRight: { flexDirection: "row", alignItems: "center" },
  profileIcon: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
  },
});
