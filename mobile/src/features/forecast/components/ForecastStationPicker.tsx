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
import { Ionicons } from "@expo/vector-icons";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import { classifyDepthMbgl } from "@/features/map/utils/severity";
import type { ReconciledMapEntry } from "@/features/map/hooks/useReconciledFleet";
import type { StationListItem } from "@/types/station";
import type { FleetForecastItem } from "@/types/api";

interface ForecastStationPickerProps {
  stations: StationListItem[];
  districts: string[];
  selectedDistrict: string | null;
  onDistrictPress: (d: string) => void;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  fleetMap: Map<string, FleetForecastItem>;
  reconciledMap: Record<string, ReconciledMapEntry>;
  onSelectStation: (slug: string) => void;
}

export function ForecastStationPicker({
  stations,
  districts,
  selectedDistrict,
  onDistrictPress,
  searchQuery,
  onSearchChange,
  fleetMap,
  reconciledMap,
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
            <Text style={styles.headerSubtitle}>
              {stations.length} stations • Select one for 30-day aquifer outlook
            </Text>
          </View>
        </View>
      </View>

      <View style={styles.searchRow}>
        <View style={styles.searchBar}>
          <Ionicons name="search" size={16} color={colors.textMuted} />
          <TextInput
            style={styles.searchInput}
            placeholder="Search stations, districts, or codes..."
            placeholderTextColor={colors.textMuted}
            value={searchQuery}
            onChangeText={onSearchChange}
          />
          {searchQuery.length > 0 && (
            <TouchableOpacity
              onPress={() => onSearchChange("")}
              hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
            >
              <Ionicons name="close-circle" size={18} color={colors.textMuted} />
            </TouchableOpacity>
          )}
        </View>
      </View>

      <View style={styles.chipsContainer}>
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.chipsScroll}
        >
          {districts.map((d) => (
            <TouchableOpacity
              key={d}
              style={[
                styles.chip,
                selectedDistrict === d && styles.chipActive,
              ]}
              onPress={() => onDistrictPress(d)}
            >
              <Text
                style={[
                  styles.chipText,
                  selectedDistrict === d && styles.chipTextActive,
                ]}
              >
                {d}
              </Text>
            </TouchableOpacity>
          ))}
        </ScrollView>
      </View>

      <FlatList
        data={stations}
        keyExtractor={(item) => item.slug ?? `${item.district}-${item.station}`}
        keyboardShouldPersistTaps="handled"
        renderItem={({ item: s }) => {
          const reconciled = s.slug ? reconciledMap[s.slug] : undefined;
          const fleet = s.slug ? fleetMap.get(s.slug) : undefined;
          const severity =
            reconciled?.severity ?? classifyDepthMbgl(fleet?.anchor ?? null);
          const day30Pred = fleet?.q50_level ?? null;
          const predDepth =
            day30Pred != null && Number.isFinite(day30Pred)
              ? Math.abs(day30Pred)
              : null;
          const change30d = fleet?.change_30d_m ?? null;
          const isRising = change30d != null && change30d >= 0;

          return (
            <TouchableOpacity
              style={styles.stationCard}
              activeOpacity={0.7}
              onPress={() => s.slug && onSelectStation(s.slug)}
            >
              <View style={styles.cardTopRow}>
                <View style={styles.stationCardLeft}>
                  <Text style={styles.stationCardName}>{s.station}</Text>
                  <Text style={styles.stationCardDistrict}>
                    {s.district}
                    {s.slug ? ` • ${s.slug.split("-").pop()?.toUpperCase()}` : ""}
                  </Text>
                </View>
                <View
                  style={[
                    styles.severityBadge,
                    {
                      backgroundColor: severity.bgColor,
                      borderColor: severity.borderColor,
                    },
                  ]}
                >
                  <View
                    style={[styles.severityDot, { backgroundColor: severity.color }]}
                  />
                  <Text
                    style={[styles.severityText, { color: severity.textColor }]}
                  >
                    {severity.shortLabel}
                  </Text>
                </View>
              </View>

              <View style={styles.cardBottomRow}>
                <View style={styles.metricsGroup}>
                  <View style={styles.metricPill}>
                    <Text style={styles.metricLabel}>30D Pred</Text>
                    <Text style={styles.metricValue}>
                      {predDepth != null ? `${predDepth.toFixed(2)} mbgl` : "N/A"}
                    </Text>
                  </View>
                  {change30d != null && Number.isFinite(change30d) && (
                    <View
                      style={[
                        styles.trendPill,
                        {
                          backgroundColor: isRising
                            ? colors.positiveBg
                            : colors.negativeBg,
                        },
                      ]}
                    >
                      <Text
                        style={[
                          styles.trendText,
                          {
                            color: isRising
                              ? colors.positiveText
                              : colors.negativeText,
                          },
                        ]}
                      >
                        {change30d >= 0 ? "+" : ""}
                        {change30d.toFixed(2)}m
                      </Text>
                    </View>
                  )}
                </View>

                <View style={styles.exploreBtn}>
                  <Text style={styles.exploreBtnText}>Forecast →</Text>
                </View>
              </View>
            </TouchableOpacity>
          );
        }}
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
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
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
    backgroundColor: colors.surface,
    borderRadius: 16,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 1,
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  searchInput: {
    flex: 1,
    ...typography.body,
    color: colors.textPrimary,
    paddingVertical: spacing.sm,
  },
  chipsContainer: { paddingTop: spacing.xs, paddingBottom: spacing.xs },
  chipsScroll: {
    paddingHorizontal: spacing.md,
    gap: spacing.sm,
  },
  chip: {
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
    borderRadius: radii.full,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  chipActive: {
    backgroundColor: colors.primary,
    borderColor: colors.primary,
  },
  chipText: {
    ...typography.labelSm,
    color: colors.textSecondary,
  },
  chipTextActive: { color: colors.onPrimary },
  listContent: {
    paddingTop: spacing.sm,
    paddingBottom: BOTTOM_NAV_CLEARANCE,
  },
  stationCard: {
    backgroundColor: colors.surface,
    borderRadius: 18,
    padding: spacing.md + 2,
    marginHorizontal: spacing.md,
    marginBottom: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
    gap: spacing.sm,
    ...elevation.low,
  },
  cardTopRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: spacing.sm,
  },
  stationCardLeft: { flex: 1, gap: 2 },
  stationCardName: {
    ...typography.titleMd,
    color: colors.textPrimary,
  },
  stationCardDistrict: {
    ...typography.caption,
    color: colors.textMuted,
  },
  severityBadge: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 3,
    borderWidth: 1,
  },
  severityDot: { width: 7, height: 7, borderRadius: 3.5 },
  severityText: { fontSize: 10, fontWeight: "700" },
  cardBottomRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: spacing.sm,
  },
  metricsGroup: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    flexWrap: "wrap",
    flex: 1,
  },
  metricPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 4,
  },
  metricLabel: { fontSize: 10, color: colors.textMuted, fontWeight: "600" },
  metricValue: { fontSize: 11, color: colors.textPrimary, fontWeight: "700" },
  trendPill: {
    borderRadius: radii.full,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 4,
  },
  trendText: { fontSize: 10, fontWeight: "700" },
  exploreBtn: {
    backgroundColor: colors.primaryLight,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
  },
  exploreBtnText: { ...typography.labelSm, color: colors.primaryDeep, fontWeight: "700" },
});
