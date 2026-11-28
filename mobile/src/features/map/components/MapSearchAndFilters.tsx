import React from "react";
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ScrollView,
  StyleSheet,
  ActivityIndicator,
  Keyboard,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import type { AreaSearchResult, DistrictMatchResult } from "@/utils/stationSearch";
import type { StationListItem } from "@/types/station";
import {
  SEVERITY_FILTER_ORDER,
  SEVERITY_META,
  type SeverityInfo,
  type SeverityTier,
} from "../utils/severity";

export type MapSeverityFilter = "all" | SeverityTier;

export interface StationSearchSuggestion {
  station: StationListItem;
  severity: SeverityInfo;
  depthMbgl: number | null;
}

interface MapSearchAndFiltersProps {
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onClearSearch: () => void;
  onSubmitSearch: () => void;
  dropdownVisible: boolean;
  geocodingLoading?: boolean;
  districtSuggestions: DistrictMatchResult[];
  areaSuggestions: AreaSearchResult[];
  stationSuggestions: StationSearchSuggestion[];
  activeAreaLabel?: string | null;
  activeAreaCount?: number;
  onClearAreaFocus: () => void;
  onSelectDistrict: (d: DistrictMatchResult) => void;
  onSelectArea: (a: AreaSearchResult) => void;
  onSelectStation: (s: StationSearchSuggestion) => void;
  activeFilter: MapSeverityFilter;
  onFilterChange: (f: MapSeverityFilter) => void;
  counts: Record<SeverityTier, number>;
  totalCount: number;
  onResetView: () => void;
}

export function MapSearchAndFilters({
  searchQuery,
  onSearchChange,
  onClearSearch,
  onSubmitSearch,
  dropdownVisible,
  geocodingLoading = false,
  districtSuggestions,
  areaSuggestions,
  stationSuggestions,
  activeAreaLabel,
  activeAreaCount,
  onClearAreaFocus,
  onSelectDistrict,
  onSelectArea,
  onSelectStation,
  activeFilter,
  onFilterChange,
  counts,
  totalCount,
  onResetView,
}: MapSearchAndFiltersProps) {
  const hasSuggestions =
    districtSuggestions.length > 0 ||
    areaSuggestions.length > 0 ||
    stationSuggestions.length > 0;

  return (
    <View style={styles.container}>
      <View style={styles.searchBar}>
        <Ionicons name="search" size={16} color={colors.textMuted} />
        <TextInput
          style={styles.searchInput}
          placeholder="Search city, area, district, or station..."
          placeholderTextColor={colors.textMuted}
          value={searchQuery}
          onChangeText={onSearchChange}
          onSubmitEditing={() => {
            Keyboard.dismiss();
            onSubmitSearch();
          }}
          returnKeyType="search"
          autoCorrect={false}
        />
        {geocodingLoading && (
          <ActivityIndicator size="small" color={colors.primary} style={{ marginRight: 2 }} />
        )}
        {(searchQuery.length > 0 || activeAreaLabel) && (
          <TouchableOpacity
            onPress={() => {
              Keyboard.dismiss();
              onClearSearch();
            }}
            style={styles.clearBtn}
            activeOpacity={0.7}
            accessibilityLabel="Clear search"
          >
            <Ionicons name="close-circle" size={18} color={colors.textMuted} />
          </TouchableOpacity>
        )}
        <TouchableOpacity
          style={styles.locateBtn}
          onPress={() => {
            Keyboard.dismiss();
            onResetView();
          }}
          activeOpacity={0.75}
          accessibilityLabel="Reset map view"
        >
          <Ionicons name="locate" size={17} color={colors.onPrimary} />
        </TouchableOpacity>
      </View>

      {dropdownVisible && searchQuery.trim().length > 0 && (
        <View style={styles.dropdownCard}>
          <ScrollView
            keyboardShouldPersistTaps="handled"
            style={styles.dropdownScroll}
            showsVerticalScrollIndicator={false}
          >
            {districtSuggestions.map((d) => (
              <TouchableOpacity
                key={`dist-${d.district}`}
                style={styles.suggestionRow}
                activeOpacity={0.75}
                onPress={() => {
                  Keyboard.dismiss();
                  onSelectDistrict(d);
                }}
              >
                <View style={styles.iconPillBlue}>
                  <Ionicons name="map-outline" size={14} color={colors.primary} />
                </View>
                <View style={styles.suggestionTextWrap}>
                  <Text style={styles.suggestionTitle} numberOfLines={1}>
                    {d.district}
                    {d.matchedAlias ? ` (${d.matchedAlias})` : ""}
                  </Text>
                  <Text style={styles.suggestionSub} numberOfLines={1}>
                    District · {d.count} monitoring stations
                  </Text>
                </View>
                <Ionicons name="arrow-forward" size={14} color={colors.textMuted} />
              </TouchableOpacity>
            ))}

            {areaSuggestions.map((area) => (
              <TouchableOpacity
                key={area.id}
                style={styles.suggestionRow}
                activeOpacity={0.75}
                onPress={() => {
                  Keyboard.dismiss();
                  onSelectArea(area);
                }}
              >
                <View style={styles.iconPillAmber}>
                  <Ionicons name="location-outline" size={14} color={colors.warningDeep} />
                </View>
                <View style={styles.suggestionTextWrap}>
                  <Text style={styles.suggestionTitle} numberOfLines={1}>
                    {area.label}
                  </Text>
                  <Text style={styles.suggestionSub} numberOfLines={1}>
                    {area.sublabel} · Jump & find nearby stations
                  </Text>
                </View>
                <Ionicons name="navigate-outline" size={14} color={colors.primary} />
              </TouchableOpacity>
            ))}

            {stationSuggestions.map((item) => (
              <TouchableOpacity
                key={item.station.slug ?? item.station.station}
                style={styles.suggestionRow}
                activeOpacity={0.75}
                onPress={() => {
                  Keyboard.dismiss();
                  onSelectStation(item);
                }}
              >
                <View
                  style={[
                    styles.stationDotWrap,
                    { borderColor: item.severity.color },
                  ]}
                >
                  <View
                    style={[
                      styles.stationDotInner,
                      { backgroundColor: item.severity.color },
                    ]}
                  />
                </View>
                <View style={styles.suggestionTextWrap}>
                  <Text style={styles.suggestionTitle} numberOfLines={1}>
                    {item.station.station}
                  </Text>
                  <Text style={styles.suggestionSub} numberOfLines={1}>
                    {item.station.district}
                    {item.depthMbgl != null
                      ? ` · ${item.depthMbgl.toFixed(2)} mbgl (${item.severity.shortLabel})`
                      : ""}
                  </Text>
                </View>
                <Ionicons name="chevron-forward" size={14} color={colors.textMuted} />
              </TouchableOpacity>
            ))}

            {!hasSuggestions && !geocodingLoading && (
              <View style={styles.emptySuggestion}>
                <Text style={styles.emptySuggestionText}>
                  No matching station, district, or area found for "{searchQuery.trim()}"
                </Text>
              </View>
            )}
          </ScrollView>
        </View>
      )}

      {activeAreaLabel && (
        <View style={styles.activeFocusRow}>
          <View style={styles.activeFocusPill}>
            <Ionicons name="location" size={13} color={colors.primary} />
            <Text style={styles.activeFocusText} numberOfLines={1}>
              {activeAreaLabel}
              {activeAreaCount != null ? ` · ${activeAreaCount} stations` : ""}
            </Text>
            <TouchableOpacity
              onPress={onClearAreaFocus}
              hitSlop={{ top: 6, bottom: 6, left: 6, right: 6 }}
            >
              <Ionicons name="close-circle" size={15} color={colors.primaryDeep} />
            </TouchableOpacity>
          </View>
        </View>
      )}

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

        {SEVERITY_FILTER_ORDER.filter(
          (tier) => tier !== "inactive" || (counts[tier] ?? 0) > 0
        ).map((tier) => {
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
    gap: spacing.sm,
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
  dropdownCard: {
    marginHorizontal: spacing.md,
    backgroundColor: "rgba(255, 255, 255, 0.95)",
    borderRadius: 18,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    maxHeight: 260,
    overflow: "hidden",
    ...elevation.high,
  },
  dropdownScroll: {
    paddingVertical: spacing.xs,
  },
  suggestionRow: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 1,
    gap: spacing.sm + 2,
    borderBottomWidth: 1,
    borderBottomColor: "rgba(226, 232, 240, 0.5)",
  },
  iconPillBlue: {
    width: 28,
    height: 28,
    borderRadius: 9,
    backgroundColor: colors.glassTintBlue,
    alignItems: "center",
    justifyContent: "center",
  },
  iconPillAmber: {
    width: 28,
    height: 28,
    borderRadius: 9,
    backgroundColor: colors.warningBg,
    alignItems: "center",
    justifyContent: "center",
  },
  stationDotWrap: {
    width: 28,
    height: 28,
    borderRadius: 14,
    backgroundColor: colors.surface,
    borderWidth: 1.5,
    alignItems: "center",
    justifyContent: "center",
  },
  stationDotInner: {
    width: 10,
    height: 10,
    borderRadius: 5,
  },
  suggestionTextWrap: {
    flex: 1,
    gap: 1,
  },
  suggestionTitle: {
    fontSize: 13.5,
    fontWeight: "600",
    color: colors.textPrimary,
  },
  suggestionSub: {
    fontSize: 11,
    color: colors.textMuted,
  },
  emptySuggestion: {
    padding: spacing.md,
    alignItems: "center",
  },
  emptySuggestionText: {
    fontSize: 12.5,
    color: colors.textMuted,
    textAlign: "center",
  },
  activeFocusRow: {
    paddingHorizontal: spacing.md,
    flexDirection: "row",
  },
  activeFocusPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    backgroundColor: colors.glassTintBlue,
    borderWidth: 1,
    borderColor: "rgba(2, 132, 199, 0.25)",
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: 5,
    maxWidth: "100%",
  },
  activeFocusText: {
    fontSize: 11.5,
    fontWeight: "700",
    color: colors.primaryDeep,
    flexShrink: 1,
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
