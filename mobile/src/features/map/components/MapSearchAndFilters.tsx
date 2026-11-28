import React from "react";
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ScrollView,
  StyleSheet,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import {
  SEVERITY_FILTER_ORDER,
  SEVERITY_META,
  type SeverityTier,
} from "../utils/severity";

export type MapSeverityFilter = "all" | SeverityTier;

interface MapSearchAndFiltersProps {
  searchQuery: string;
  onSearchChange: (q: string) => void;
  activeFilter: MapSeverityFilter;
  onFilterChange: (f: MapSeverityFilter) => void;
  counts: Record<SeverityTier, number>;
  totalCount: number;
  onResetView: () => void;
}

export function MapSearchAndFilters({
  searchQuery,
  onSearchChange,
  activeFilter,
  onFilterChange,
  counts,
  totalCount,
  onResetView,
}: MapSearchAndFiltersProps) {
  const insets = useSafeAreaInsets();

  return (
    <View style={[styles.container, { top: insets.top + 66 }]}>
      <View style={styles.searchBar}>
        <Ionicons name="search" size={16} color={colors.textMuted} />
        <TextInput
          style={styles.searchInput}
          placeholder="Search station, district, or slug..."
          placeholderTextColor={colors.textMuted}
          value={searchQuery}
          onChangeText={onSearchChange}
          returnKeyType="search"
          autoCorrect={false}
        />
        {searchQuery.length > 0 && (
          <TouchableOpacity
            onPress={() => onSearchChange("")}
            style={styles.clearBtn}
            activeOpacity={0.7}
          >
            <Ionicons name="close-circle" size={17} color={colors.textMuted} />
          </TouchableOpacity>
        )}
        <TouchableOpacity
          style={styles.locateBtn}
          onPress={onResetView}
          activeOpacity={0.75}
          accessibilityLabel="Reset map view"
        >
          <Ionicons name="locate" size={17} color={colors.onPrimary} />
        </TouchableOpacity>
      </View>

      <ScrollView
        horizontal
        showsHorizontalScrollIndicator={false}
        contentContainerStyle={styles.chipsRow}
      >
        <TouchableOpacity
          style={[styles.chip, activeFilter === "all" && styles.chipAllActive]}
          onPress={() => onFilterChange("all")}
          activeOpacity={0.8}
        >
          <Text
            style={[
              styles.chipText,
              activeFilter === "all" && styles.chipTextActive,
            ]}
          >
            All ({totalCount})
          </Text>
        </TouchableOpacity>

        {SEVERITY_FILTER_ORDER.map((tier) => {
          const meta = SEVERITY_META[tier];
          const isActive = activeFilter === tier;
          const count = counts[tier] ?? 0;

          return (
            <TouchableOpacity
              key={tier}
              style={[
                styles.chip,
                isActive && {
                  backgroundColor: meta.color,
                  borderColor: meta.color,
                },
              ]}
              onPress={() => onFilterChange(isActive ? "all" : tier)}
              activeOpacity={0.8}
            >
              <View
                style={[
                  styles.dot,
                  meta.isInactive && styles.dotDashed,
                  {
                    backgroundColor: isActive
                      ? colors.onPrimary
                      : meta.isInactive
                      ? "transparent"
                      : meta.color,
                    borderColor: isActive ? colors.onPrimary : meta.color,
                  },
                ]}
              />
              <Text
                style={[
                  styles.chipText,
                  isActive && styles.chipTextActive,
                ]}
              >
                {meta.shortLabel} ({count})
              </Text>
            </TouchableOpacity>
          );
        })}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    position: "absolute",
    left: 0,
    right: 0,
    zIndex: 18,
    gap: spacing.xs + 2,
  },
  searchBar: {
    marginHorizontal: spacing.md,
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 16,
    paddingLeft: spacing.md,
    paddingRight: spacing.xs + 2,
    paddingVertical: spacing.xs + 2,
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.medium,
  },
  searchInput: {
    flex: 1,
    ...typography.body,
    color: colors.textPrimary,
    paddingVertical: spacing.xs,
  },
  clearBtn: {
    padding: 2,
  },
  locateBtn: {
    width: 34,
    height: 34,
    borderRadius: 11,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
  },
  chipsRow: {
    paddingHorizontal: spacing.md,
    gap: spacing.xs + 2,
    paddingVertical: 2,
  },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: 6,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
  },
  chipAllActive: {
    backgroundColor: colors.primary,
    borderColor: colors.primary,
  },
  dot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  dotDashed: {
    borderWidth: 1.5,
    borderStyle: "dashed",
  },
  chipText: {
    fontSize: 11.5,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  chipTextActive: {
    color: colors.onPrimary,
  },
});
