import React from "react";
import {
  View,
  Text,
  TextInput,
  ScrollView,
  TouchableOpacity,
  StyleSheet,
  StatusBar,
  FlatList,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import type { StationListItem } from "@/types/station";

interface ForecastStationPickerProps {
  stations: StationListItem[];
  searchQuery: string;
  onSearchChange: (q: string) => void;
  activeFilter: "all" | "safe" | "caution";
  onFilterChange: (f: "all" | "safe" | "caution") => void;
  stationCounts: { safe: number; caution: number };
  onSelectStation: (slug: string) => void;
}

export function ForecastStationPicker({
  stations,
  searchQuery,
  onSearchChange,
  activeFilter,
  onFilterChange,
  stationCounts,
  onSelectStation,
}: ForecastStationPickerProps) {
  const insets = useSafeAreaInsets();

  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />

      <View style={{ paddingTop: insets.top + spacing.xs }}>
        <View style={styles.topBar}>
          <View style={styles.headerSection}>
            <Text style={styles.topTitle}>30-Day Forecast</Text>
            <Text style={styles.headerSubtitle}>Select a station to view forecast</Text>
          </View>
        </View>
      </View>

      <View style={styles.searchRow}>
        <View style={styles.searchBar}>
          <Text style={styles.searchIcon}>🔍</Text>
          <TextInput
            style={styles.searchInput}
            placeholder="Search stations, districts..."
            placeholderTextColor={colors.textMuted}
            value={searchQuery}
            onChangeText={onSearchChange}
          />
        </View>
      </View>

      <View style={styles.chipsContainer}>
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.chipsScroll}
        >
          <TouchableOpacity
            style={[styles.chip, activeFilter === "all" && styles.chipActive]}
            onPress={() => onFilterChange("all")}
          >
            <Text style={[styles.chipText, activeFilter === "all" && styles.chipTextActive]}>
              All ({stationCounts.safe + stationCounts.caution})
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.chip, activeFilter === "safe" && styles.chipActiveSafe]}
            onPress={() => onFilterChange("safe")}
          >
            <View style={[styles.chipDot, { backgroundColor: colors.positive }]} />
            <Text style={styles.chipText}>Safe</Text>
            <View style={[styles.chipCount, { backgroundColor: colors.chipBg }]}>
              <Text style={styles.chipCountText}>{stationCounts.safe}</Text>
            </View>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.chip, activeFilter === "caution" && styles.chipActiveCaution]}
            onPress={() => onFilterChange("caution")}
          >
            <View style={[styles.chipDot, { backgroundColor: colors.negative }]} />
            <Text style={styles.chipText}>Caution</Text>
            <View style={[styles.chipCount, { backgroundColor: colors.chipBg }]}>
              <Text style={styles.chipCountText}>{stationCounts.caution}</Text>
            </View>
          </TouchableOpacity>
        </ScrollView>
      </View>

      <FlatList
        data={stations}
        keyExtractor={(item) => item.slug ?? `${item.district}-${item.station}`}
        renderItem={({ item: s }) => (
          <TouchableOpacity
            style={styles.stationCard}
            activeOpacity={0.7}
            onPress={() => s.slug && onSelectStation(s.slug)}
          >
            <View style={styles.stationCardLeft}>
              <Text style={styles.stationCardName} numberOfLines={1} ellipsizeMode="tail">
                {s.station}
              </Text>
              <Text style={styles.stationCardDistrict} numberOfLines={1} ellipsizeMode="tail">
                {s.district}
              </Text>
            </View>
            <TouchableOpacity
              style={styles.exploreBtn}
              onPress={() => s.slug && onSelectStation(s.slug)}
            >
              <Text style={styles.exploreBtnText}>Explore →</Text>
            </TouchableOpacity>
          </TouchableOpacity>
        )}
        contentContainerStyle={styles.listContent}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  topBar: {
    flexDirection: "row",
    alignItems: "center",
    marginHorizontal: spacing.md,
    marginBottom: spacing.md,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    borderRadius: 20,
    backgroundColor: colors.glassSurfaceStrong,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    gap: spacing.sm,
    ...elevation.medium,
  },
  topTitle: {
    fontSize: 18,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  headerSection: { flex: 1 },
  headerSubtitle: {
    fontSize: 12,
    color: colors.textSecondary,
    marginTop: 2,
  },
  searchRow: { paddingHorizontal: spacing.md, marginBottom: spacing.sm },
  searchBar: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 16,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 1,
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
  },
  searchIcon: { fontSize: 14 },
  searchInput: {
    flex: 1,
    ...typography.body,
    color: colors.textPrimary,
    paddingVertical: spacing.sm,
  },
  chipsContainer: { paddingTop: spacing.sm },
  chipsScroll: {
    paddingHorizontal: spacing.lg,
    gap: spacing.xs,
  },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surface,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    marginRight: spacing.sm,
    gap: spacing.xs,
    borderWidth: 1,
    borderColor: colors.border,
  },
  chipActive: {
    backgroundColor: colors.primary,
    borderColor: colors.primary,
  },
  chipActiveSafe: { borderColor: colors.positive },
  chipActiveCaution: { borderColor: colors.negative },
  chipDot: { width: 8, height: 8, borderRadius: 4 },
  chipText: {
    fontSize: 12,
    fontWeight: "600",
    color: colors.textPrimary,
  },
  chipTextActive: { color: colors.onPrimary },
  chipCount: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm,
    paddingVertical: 2,
    marginLeft: spacing.xs,
  },
  chipCountText: {
    fontSize: 10,
    fontWeight: "bold",
    color: colors.textSecondary,
  },
  listContent: {
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.sm,
    paddingBottom: BOTTOM_NAV_CLEARANCE,
  },
  stationCard: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    padding: spacing.lg,
    marginHorizontal: spacing.lg,
    marginBottom: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
  },
  stationCardLeft: { flex: 1, gap: 2 },
  stationCardName: {
    ...typography.titleMd,
    color: colors.textPrimary,
  },
  stationCardDistrict: {
    ...typography.caption,
    color: colors.textSecondary,
  },
  exploreBtn: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
  },
  exploreBtnText: { ...typography.labelSm, color: colors.primaryDeep, fontWeight: "600" },
});
