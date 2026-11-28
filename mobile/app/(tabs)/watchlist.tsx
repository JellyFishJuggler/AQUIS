import React, { useState, useMemo, useEffect } from "react";
import {
  View,
  Text,
  FlatList,
  TouchableOpacity,
  StyleSheet,
  StatusBar,
  RefreshControl,
  ActivityIndicator,
} from "react-native";
import { useRouter } from "expo-router";
import { Ionicons } from "@expo/vector-icons";
import { useStations, useFleetForecasts } from "@/hooks";
import { getStoredUserName } from "@/utils/onboarding";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import { EmptyState } from "@/components/ui/EmptyState";
import { classifyDepthMbgl } from "@/features/map/utils/severity";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import type { StationListItem } from "@/types/station";
import type { FleetForecastItem } from "@/types/api";

export default function WatchlistScreen() {
  const insets = useSafeAreaInsets();
  const router = useRouter();
  const { data: stations, loading, error, refetch } = useStations();
  const { data: fleetData } = useFleetForecasts(2000);
  const [refreshing, setRefreshing] = useState(false);
  const [sortMode, setSortMode] = useState<"latest" | "name" | "district">("latest");
  const [selectedDistrict, setSelectedDistrict] = useState<string | null>(null);
  const [userName, setUserName] = useState("Explorer");

  useEffect(() => {
    getStoredUserName().then((n) => {
      if (n) setUserName(n);
    });
  }, []);

  const fleetMap = useMemo(() => {
    const m = new Map<string, FleetForecastItem>();
    for (const item of fleetData?.forecasts ?? []) {
      if (item.slug) m.set(item.slug, item);
    }
    return m;
  }, [fleetData]);

  const onRefresh = React.useCallback(() => {
    setRefreshing(true);
    refetch();
    setTimeout(() => setRefreshing(false), 800);
  }, [refetch]);

  const districts = useMemo(() => {
    const set = new Set(stations.map((s) => s.district).filter(Boolean));
    return Array.from(set).sort();
  }, [stations]);

  const filtered = useMemo(() => {
    let list = [...stations];
    if (selectedDistrict) {
      list = list.filter((s) => s.district === selectedDistrict);
    }
    if (sortMode === "name") list.sort((a, b) => a.station.localeCompare(b.station));
    else if (sortMode === "district")
      list.sort(
        (a, b) =>
          a.district.localeCompare(b.district) || a.station.localeCompare(b.station)
      );
    else list.sort((a, b) => (b.last_ts ?? "").localeCompare(a.last_ts ?? ""));
    return list;
  }, [stations, sortMode, selectedDistrict]);

  const stationCount = filtered.length;
  const initials =
    userName
      .split(" ")
      .filter(Boolean)
      .map((w) => w[0])
      .join("")
      .toUpperCase()
      .slice(0, 2) || "A";

  if (loading && stationCount === 0) {
    return (
      <View style={styles.screen}>
        <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
        <View style={styles.loadingContainer}>
          <ActivityIndicator size="large" color={colors.primary} />
          <Text style={styles.loadingText}>Loading stations...</Text>
        </View>
      </View>
    );
  }

  if (error && stationCount === 0) {
    return (
      <View style={styles.screen}>
        <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
        <View style={styles.errorContainer}>
          <Text style={styles.errorTitle}>Unable to reach ML service</Text>
          <Text style={styles.errorText}>
            {error.body?.detail ?? error.body?.error ?? "Network error"}. Check that
            the tunnel is running and try again.
          </Text>
          <TouchableOpacity
            style={styles.retryButton}
            onPress={() => refetch()}
            activeOpacity={0.7}
          >
            <Text style={styles.retryText}>Retry</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  const renderStationItem = ({ item }: { item: StationListItem }) => {
    const fleet = item.slug ? fleetMap.get(item.slug) : undefined;
    const rawLevel = fleet?.anchor ?? null;
    const severity = classifyDepthMbgl(rawLevel);
    const depth = rawLevel != null && Number.isFinite(rawLevel) ? Math.abs(rawLevel) : null;
    const change30d = fleet?.change_30d_m ?? null;
    const isRising = change30d != null && change30d >= 0;

    return (
      <TouchableOpacity
        style={styles.stationCard}
        activeOpacity={0.7}
        onPress={() => item.slug && router.push(`/station/${item.slug}`)}
      >
        <View style={styles.stationHeader}>
          <View style={styles.stationInfo}>
            <Text style={styles.stationName}>{item.station}</Text>
            <Text style={styles.stationDistrict}>
              {item.district}
              {item.slug ? ` • ${item.slug.split("-").pop()?.toUpperCase()}` : ""}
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
            <View style={[styles.severityDot, { backgroundColor: severity.color }]} />
            <Text style={[styles.severityText, { color: severity.textColor }]}>
              {severity.shortLabel}
            </Text>
          </View>
        </View>

        <View style={styles.stationFooter}>
          <View style={styles.metricsGroup}>
            <View style={styles.metricPill}>
              <Text style={styles.metricLabel}>Depth</Text>
              <Text style={styles.metricValue}>
                {depth != null ? `${depth.toFixed(2)} mbgl` : "No data"}
              </Text>
            </View>
            {change30d != null && Number.isFinite(change30d) && (
              <View
                style={[
                  styles.trendPill,
                  {
                    backgroundColor: isRising ? colors.positiveBg : colors.negativeBg,
                  },
                ]}
              >
                <Text
                  style={[
                    styles.trendText,
                    { color: isRising ? colors.positiveText : colors.negativeText },
                  ]}
                >
                  {change30d >= 0 ? "+" : ""}
                  {change30d.toFixed(2)}m 30D
                </Text>
              </View>
            )}
          </View>

          <View style={styles.exploreBtn}>
            <Text style={styles.exploreBtnText}>Telemetry →</Text>
          </View>
        </View>
      </TouchableOpacity>
    );
  };

  const listHeader = (
    <View style={{ paddingTop: insets.top + spacing.xs }}>
      <View style={styles.header}>
        <View style={styles.headerLeft}>
          <Text style={styles.greeting}>Hello, {userName}</Text>
          <Text style={styles.headerTitle}>{stationCount} DWLR Stations</Text>
        </View>
        <View style={styles.avatar}>
          <Text style={styles.avatarText}>{initials}</Text>
        </View>
      </View>

      <View style={styles.searchRow}>
        <TouchableOpacity
          style={styles.searchBar}
          activeOpacity={0.7}
          onPress={() => router.push("/station-search")}
        >
          <Ionicons name="search" size={16} color={colors.textMuted} />
          <Text style={styles.searchPlaceholder}>
            Search stations, districts, or codes...
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={styles.sortBtn}
          onPress={() =>
            setSortMode(
              sortMode === "latest"
                ? "name"
                : sortMode === "name"
                ? "district"
                : "latest"
            )
          }
        >
          <Text style={styles.sortBtnText}>
            {sortMode === "latest" ? "↕" : sortMode === "name" ? "A-Z" : "Dist"}
          </Text>
        </TouchableOpacity>
      </View>

      <FlatList
        horizontal
        data={districts}
        keyExtractor={(d) => d}
        showsHorizontalScrollIndicator={false}
        contentContainerStyle={styles.chipRow}
        renderItem={({ item: d }) => (
          <TouchableOpacity
            style={[
              styles.districtChip,
              selectedDistrict === d && styles.districtChipActive,
            ]}
            onPress={() =>
              setSelectedDistrict(selectedDistrict === d ? null : d)
            }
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
        )}
      />
    </View>
  );

  return (
    <View style={styles.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <FlatList
        data={filtered}
        keyExtractor={(item) => item.slug ?? `station-${item.id}`}
        renderItem={renderStationItem}
        ListHeaderComponent={listHeader}
        ListEmptyComponent={
          !loading && !error ? (
            <EmptyState
              title="No stations match"
              message="Try a different search or district filter."
            />
          ) : null
        }
        refreshControl={
          <RefreshControl
            refreshing={refreshing}
            onRefresh={onRefresh}
            tintColor={colors.primary}
          />
        }
        contentContainerStyle={styles.listContent}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  loadingContainer: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
    gap: spacing.md,
  },
  loadingText: { ...typography.bodyMd, color: colors.textMuted },
  errorContainer: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
    padding: spacing.xxl,
    gap: spacing.md,
  },
  errorTitle: {
    ...typography.subheading,
    color: colors.textPrimary,
    textAlign: "center",
  },
  errorText: {
    ...typography.bodyMd,
    color: colors.textMuted,
    textAlign: "center",
    lineHeight: 20,
  },
  retryButton: {
    backgroundColor: colors.primary,
    borderRadius: radii.md,
    paddingHorizontal: spacing.xl,
    paddingVertical: spacing.md,
    marginTop: spacing.sm,
  },
  retryText: { ...typography.labelMd, color: colors.onPrimary, fontWeight: "600" },
  listContent: { paddingBottom: BOTTOM_NAV_CLEARANCE },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginHorizontal: spacing.md,
    marginBottom: spacing.md,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    borderRadius: 20,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.medium,
  },
  headerLeft: { gap: 2 },
  greeting: { ...typography.bodySm, color: colors.textSecondary, fontWeight: "500" },
  headerTitle: { ...typography.headlineMd, color: colors.textPrimary, fontSize: 20 },
  avatar: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
  },
  avatarText: { ...typography.labelSm, color: colors.onPrimary, fontWeight: "700" },
  searchRow: {
    flexDirection: "row",
    paddingHorizontal: spacing.md,
    gap: spacing.sm,
    marginBottom: spacing.md,
  },
  searchBar: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surface,
    borderRadius: 16,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  searchPlaceholder: { ...typography.body, color: colors.textMuted, flex: 1 },
  sortBtn: {
    minWidth: 44,
    height: 44,
    paddingHorizontal: spacing.sm,
    borderRadius: 16,
    backgroundColor: colors.surface,
    justifyContent: "center",
    alignItems: "center",
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  sortBtnText: { ...typography.labelSm, color: colors.textSecondary, fontWeight: "700" },
  chipRow: { paddingHorizontal: spacing.md, paddingBottom: spacing.md, gap: spacing.sm },
  districtChip: {
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
    borderRadius: radii.full,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  districtChipActive: { backgroundColor: colors.primary, borderColor: colors.primary },
  districtChipText: { ...typography.labelSm, color: colors.textSecondary },
  districtChipTextActive: { color: colors.onPrimary },
  stationCard: {
    marginHorizontal: spacing.md,
    marginBottom: spacing.sm,
    backgroundColor: colors.surface,
    borderRadius: 18,
    padding: spacing.md + 2,
    borderWidth: 1,
    borderColor: colors.border,
    gap: spacing.sm,
    ...elevation.low,
  },
  stationHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
    gap: spacing.sm,
  },
  stationInfo: { flex: 1, gap: 2 },
  stationName: { ...typography.titleMd, color: colors.textPrimary },
  stationDistrict: { ...typography.caption, color: colors.textMuted },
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
  severityText: {
    fontSize: 10,
    fontWeight: "700",
  },
  stationFooter: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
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
  exploreBtnText: {
    ...typography.labelSm,
    color: colors.primaryDeep,
    fontWeight: "700",
  },
});
