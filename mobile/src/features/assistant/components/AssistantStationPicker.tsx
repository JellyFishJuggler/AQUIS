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
import { colors, typography } from "@/constants/colors";
import { spacing, radii, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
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
}

export function AssistantStationPicker({
  stations,
  districts,
  searchQuery,
  onSearchChange,
  selectedDistrict,
  onDistrictPress,
  onSelectStation,
}: AssistantStationPickerProps) {
  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <AssistantHeader />
      <FlatList
        data={stations}
        keyExtractor={(item) => item.slug ?? `station-${item.id}`}
        ListHeaderComponent={
          <>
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
            <TouchableOpacity
              style={styles.exploreBtn}
              onPress={() => item.slug && onSelectStation(item.slug)}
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
  listContent: { paddingBottom: BOTTOM_NAV_CLEARANCE },
  searchRow: { paddingHorizontal: spacing.lg, marginBottom: spacing.md },
  searchBar: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surface,
    borderRadius: radii.md,
    paddingHorizontal: spacing.md,
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
  },
  searchIcon: { fontSize: 14 },
  searchInput: {
    flex: 1,
    ...typography.body,
    color: colors.textPrimary,
    paddingVertical: spacing.sm,
  },
  chipRow: { paddingHorizontal: spacing.lg, paddingBottom: spacing.md, gap: spacing.sm },
  districtChip: {
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
    borderRadius: radii.full,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  districtChipActive: { backgroundColor: colors.primary, borderColor: colors.primary },
  districtChipText: { ...typography.labelSm, color: colors.textSecondary },
  districtChipTextActive: { color: colors.onPrimary },
  stationCard: {
    marginHorizontal: spacing.lg,
    marginBottom: spacing.sm,
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.border,
    flexDirection: "row",
    alignItems: "center",
  },
  stationInfo: { flex: 1, gap: 2 },
  stationName: { ...typography.titleMd, color: colors.textPrimary },
  stationDistrict: { ...typography.caption, color: colors.textSecondary },
  exploreBtn: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
  },
  exploreBtnText: { ...typography.labelSm, color: colors.primaryDeep, fontWeight: "600" },
});
