import React from "react";
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  FlatList,
  ScrollView,
  StyleSheet,
  StatusBar,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import type { StationListItem } from "@/types/station";
import { AssistantHeader } from "./AssistantHeader";

interface AssistantStationPickerProps {
  stations: StationListItem[];
  districts: string[];
  searchQuery: string;
  onSearchChange: (q: string) => void;
  selectedDistrict: string | null;
  onDistrictPress: (d: string) => void;
  onSelectStation: (slug: string) => void;
  onBack?: () => void;
}

export function AssistantStationPicker({
  stations,
  districts,
  searchQuery,
  onSearchChange,
  selectedDistrict,
  onDistrictPress,
  onSelectStation,
  onBack,
}: AssistantStationPickerProps) {
  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <AssistantHeader title="ML Assistant" onBack={onBack} />
      <FlatList
        data={stations}
        keyExtractor={(item) => item.slug ?? `station-${item.id}`}
        keyboardShouldPersistTaps="handled"
        ListHeaderComponent={
          <>
            <View style={styles.introCard}>
              <Text style={styles.introTitle}>Select a Monitoring Station</Text>
              <Text style={styles.introSubtitle}>
                Ask AQUIS AI about groundwater trends, 30-day forecasts,
                district comparisons, and environmental drivers.
              </Text>
            </View>
            <View style={styles.searchRow}>
              <View style={styles.searchBar}>
                <Ionicons name="search" size={16} color={colors.textMuted} />
                <TextInput
                  style={styles.searchInput}
                  placeholder="Search station name, district, or code..."
                  placeholderTextColor={colors.textMuted}
                  value={searchQuery}
                  onChangeText={onSearchChange}
                />
                {searchQuery.length > 0 && (
                  <TouchableOpacity
                    onPress={() => onSearchChange("")}
                    hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
                  >
                    <Ionicons
                      name="close-circle"
                      size={18}
                      color={colors.textMuted}
                    />
                  </TouchableOpacity>
                )}
              </View>
            </View>
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              contentContainerStyle={styles.chipRow}
            >
              {districts.map((d) => (
                <TouchableOpacity
                  key={d}
                  style={[
                    styles.districtChip,
                    selectedDistrict === d && styles.districtChipActive,
                  ]}
                  onPress={() => onDistrictPress(d)}
                >
                  <Text
                    style={[
                      styles.districtChipText,
                      selectedDistrict === d && styles.districtChipTextActive,
                    ]}
                  >
                    {d}
                  </Text>
                </TouchableOpacity>
              ))}
            </ScrollView>
          </>
        }
        ListEmptyComponent={
          <View style={styles.emptyBox}>
            <Text style={styles.emptyTitle}>No matching stations</Text>
            <Text style={styles.emptySubtitle}>
              Try a different station name or clear the district filter.
            </Text>
            {(searchQuery.length > 0 || selectedDistrict) && (
              <TouchableOpacity
                style={styles.clearFilterBtn}
                onPress={() => {
                  onSearchChange("");
                  if (selectedDistrict) onDistrictPress(selectedDistrict);
                }}
              >
                <Text style={styles.clearFilterText}>Reset Filters</Text>
              </TouchableOpacity>
            )}
          </View>
        }
        renderItem={({ item }: { item: StationListItem }) => (
          <TouchableOpacity
            style={styles.stationCard}
            activeOpacity={0.7}
            onPress={() => item.slug && onSelectStation(item.slug)}
          >
            <View style={styles.stationInfo}>
              <Text style={styles.stationName} numberOfLines={1} ellipsizeMode="tail">
                {item.station}
              </Text>
              <Text style={styles.stationDistrict} numberOfLines={1} ellipsizeMode="tail">
                {item.district}
              </Text>
            </View>
            <View style={styles.exploreBtn}>
              <Text style={styles.exploreBtnText}>Ask AI →</Text>
            </View>
          </TouchableOpacity>
        )}
        contentContainerStyle={styles.listContent}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  listContent: { paddingBottom: BOTTOM_NAV_CLEARANCE },
  introCard: {
    marginHorizontal: spacing.lg,
    marginTop: spacing.xs,
    marginBottom: spacing.md,
    backgroundColor: colors.glassSurfaceSubtle,
    borderRadius: 20,
    padding: spacing.md,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
    gap: spacing.xxs,
  },
  introTitle: {
    ...typography.titleMd,
    color: colors.textPrimary,
  },
  introSubtitle: {
    ...typography.bodySm,
    color: colors.textSecondary,
    lineHeight: 18,
  },
  searchRow: { paddingHorizontal: spacing.lg, marginBottom: spacing.md },
  searchBar: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 18,
    paddingHorizontal: spacing.md,
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
  },
  searchInput: {
    flex: 1,
    ...typography.body,
    color: colors.textPrimary,
    paddingVertical: spacing.sm + 2,
  },
  chipRow: { paddingHorizontal: spacing.lg, paddingBottom: spacing.md, gap: spacing.sm },
  districtChip: {
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
    borderRadius: radii.full,
    backgroundColor: colors.glassSurfaceStrong,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    ...elevation.low,
  },
  districtChipActive: { backgroundColor: colors.primary, borderColor: colors.primary },
  districtChipText: { ...typography.labelSm, color: colors.textSecondary },
  districtChipTextActive: { color: colors.onPrimary },
  stationCard: {
    marginHorizontal: spacing.lg,
    marginBottom: spacing.sm,
    backgroundColor: colors.glassSurfaceStrong,
    borderRadius: 20,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    ...elevation.low,
  },
  stationInfo: { flex: 1, gap: 2 },
  stationName: { ...typography.titleMd, color: colors.textPrimary },
  stationDistrict: { ...typography.caption, color: colors.textSecondary },
  exploreBtn: {
    backgroundColor: colors.glassTintBlue,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
    borderWidth: 1,
    borderColor: colors.glassBorderSubtle,
  },
  exploreBtnText: { ...typography.labelSm, color: colors.primaryDeep, fontWeight: "700" },
  emptyBox: {
    alignItems: "center",
    paddingVertical: 48,
    paddingHorizontal: spacing.xl,
    gap: spacing.sm,
  },
  emptyTitle: { ...typography.titleMd, color: colors.textPrimary },
  emptySubtitle: {
    ...typography.bodySm,
    color: colors.textMuted,
    textAlign: "center",
  },
  clearFilterBtn: {
    marginTop: spacing.sm,
    backgroundColor: colors.primary,
    borderRadius: radii.full,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.sm,
  },
  clearFilterText: { ...typography.labelSm, color: colors.onPrimary, fontWeight: "700" },
});
