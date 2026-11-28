import React from "react";
import { View, Text, TouchableOpacity, StyleSheet } from "react-native";
import { useRouter, usePathname } from "expo-router";
import { Ionicons } from "@expo/vector-icons";
import { colors } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import type { BottomTabBarProps } from "@react-navigation/bottom-tabs";

const TABS = [
  { key: "index", label: "Map", icon: "map-outline" as const, activeIcon: "map" as const, route: "/(tabs)" },
  { key: "watchlist", label: "Watchlist", icon: "list-outline" as const, activeIcon: "list" as const, route: "/(tabs)/watchlist" },
  { key: "forecast", label: "Forecast", icon: "stats-chart-outline" as const, activeIcon: "stats-chart" as const, route: "/(tabs)/forecast" },
  { key: "assistant", label: "Assistant", icon: "chatbubble-outline" as const, activeIcon: "chatbubble" as const, route: "/(tabs)/assistant" },
] as const;

const TAB_SIZE = 56;
const ICON_SIZE = 22;

type BottomNavProps = Partial<BottomTabBarProps> & {
  activeTab?: string;
};

export default function BottomNav({ state, navigation, activeTab }: BottomNavProps) {
  const router = useRouter();
  const pathname = usePathname();

  const currentKey = state
    ? (state.routes[state.index]?.name ?? "index")
    : (activeTab ??
      (pathname.includes("/station/")
        ? "watchlist"
        : pathname.includes("/drivers/")
        ? "watchlist"
        : pathname.includes("/forecast")
        ? "forecast"
        : pathname.includes("/assistant")
        ? "assistant"
        : pathname.includes("/watchlist")
        ? "watchlist"
        : "index"));

  return (
    <View style={styles.wrapper} pointerEvents="box-none">
      <View style={styles.pill}>
        {TABS.map((tab) => {
          const isActive = currentKey === tab.key;
          return (
            <TouchableOpacity
              key={tab.key}
              style={styles.tabItem}
              activeOpacity={0.7}
              onPress={() => {
                if (isActive) return;
                if (navigation) {
                  navigation.navigate(tab.key);
                } else {
                  router.replace(tab.route as never);
                }
              }}
            >
              <View style={[styles.iconCircle, isActive && styles.iconCircleActive]}>
                <Ionicons
                  name={isActive ? tab.activeIcon : tab.icon}
                  size={ICON_SIZE}
                  color={isActive ? colors.onPrimary : colors.textMuted}
                />
              </View>
              <Text style={[styles.tabLabel, isActive && styles.tabLabelActive]}>
                {tab.label}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    alignItems: "center",
    paddingBottom: 20,
    paddingHorizontal: spacing.lg,
    zIndex: 999,
  },
  pill: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "rgba(255, 255, 255, 0.86)",
    borderRadius: radii.full,
    paddingVertical: spacing.xs + 1,
    paddingHorizontal: spacing.xs + 2,
    borderWidth: 1.2,
    borderColor: "rgba(255, 255, 255, 0.96)",
    ...elevation.high,
  },
  tabItem: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: spacing.xxs,
    gap: 2,
  },
  iconCircle: {
    width: TAB_SIZE,
    height: TAB_SIZE,
    borderRadius: TAB_SIZE / 2,
    justifyContent: "center",
    alignItems: "center",
  },
  iconCircleActive: {
    backgroundColor: colors.primary,
  },
  tabLabel: {
    fontSize: 9,
    fontWeight: "500",
    color: colors.textMuted,
    marginTop: 1,
  },
  tabLabelActive: {
    color: colors.primary,
    fontWeight: "700",
  },
});
