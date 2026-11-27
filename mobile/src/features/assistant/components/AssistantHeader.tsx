import React from "react";
import { View, Text, StyleSheet } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { colors } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";

export function AssistantHeader({ district }: { district?: string }) {
  const insets = useSafeAreaInsets();
  return (
    <View style={[styles.header, { paddingTop: insets.top + spacing.sm }]}>
      <View style={styles.headerLeft}>
        <View style={styles.logoBox}>
          <Text style={styles.logoIcon}>💧</Text>
        </View>
        <Text style={styles.brandText}>AQUIS</Text>
      </View>
      <View style={styles.headerCenter}>
        <View style={styles.liveDot} />
        <Text style={styles.contextLabel}>
          {district?.toUpperCase() ?? "AQUIS"} • ASSISTANT
        </Text>
      </View>
      <View style={styles.headerRight}>
        <View style={styles.profileIcon}>
          <Text style={styles.profileIconText}>👤</Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingTop: 52,
    paddingHorizontal: spacing.lg,
    paddingBottom: spacing.sm,
    backgroundColor: "rgba(255,255,255,0.92)",
    ...elevation.low,
  },
  headerLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  logoBox: {
    width: 32,
    height: 32,
    borderRadius: radii.md,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
  },
  logoIcon: { fontSize: 16 },
  brandText: {
    fontSize: 18,
    fontWeight: "bold",
    color: colors.primary,
    letterSpacing: 0.5,
  },
  headerCenter: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
  },
  liveDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: colors.positive,
  },
  contextLabel: {
    fontSize: 11,
    fontWeight: "600",
    color: colors.textPrimary,
    letterSpacing: 0.04,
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
  profileIconText: { fontSize: 14 },
});
