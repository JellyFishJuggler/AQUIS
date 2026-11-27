import React, { useMemo } from "react";
import { View, Text, ScrollView, TouchableOpacity, StyleSheet } from "react-native";
import { useRouter } from "expo-router";
import { colors, typography } from "@/constants/colors";
import { spacing, radii } from "@/constants/spacing";
import { useStations } from "@/hooks";
import type { AssistantResponse } from "@/types/assistant";

export function MentionChips({
  mentions,
  facts,
}: {
  mentions: string[];
  facts?: AssistantResponse["facts"];
}) {
  const router = useRouter();
  const { data: stations } = useStations();

  const stationNames = useMemo(() => {
    if (
      facts &&
      "station_names" in facts &&
      Array.isArray(facts.station_names)
    ) {
      return facts.station_names;
    }
    return [];
  }, [facts]);

  const resolved = useMemo(() => {
    return mentions.map((name) => {
      const isStation = stationNames.some(
        (sn) =>
          sn.toLowerCase().includes(name.toLowerCase()) ||
          name.toLowerCase().includes(sn.toLowerCase())
      );
      if (!isStation) return { name, slug: null, found: false };
      const match = stations.find(
        (st) =>
          st.station.toLowerCase().includes(name.toLowerCase()) ||
          name.toLowerCase().includes(st.station.toLowerCase())
      );
      if (!match?.slug) return { name, slug: null, found: false };
      return { name, slug: match.slug, found: true };
    });
  }, [mentions, stationNames, stations]);

  const stationMentions = resolved.filter(
    (r) => r.found || stationNames.length > 0
  );
  if (stationMentions.length === 0) return null;

  return (
    <View style={styles.mentionsContainer}>
      <Text style={styles.mentionsLabel}>Mentioned stations</Text>
      <ScrollView
        horizontal
        showsHorizontalScrollIndicator={false}
        contentContainerStyle={styles.mentionsScroll}
      >
        {stationMentions.map((r) => (
          <TouchableOpacity
            key={r.name}
            style={[styles.mentionChip, !r.found && styles.mentionChipDisabled]}
            onPress={() =>
              r.found && r.slug && router.push(`/station/${r.slug}`)
            }
            disabled={!r.found}
            activeOpacity={r.found ? 0.7 : 1}
          >
            <Text
              style={[
                styles.mentionChipText,
                !r.found && styles.mentionChipTextDisabled,
              ]}
            >
              {r.name}
              {r.found ? " ›" : " (not in dataset)"}
            </Text>
          </TouchableOpacity>
        ))}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  mentionsContainer: {
    marginTop: spacing.sm,
    gap: spacing.xs,
  },
  mentionsLabel: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 10,
    textTransform: "uppercase",
    fontWeight: "700",
  },
  mentionsScroll: { gap: spacing.xs },
  mentionChip: {
    backgroundColor: colors.primary + "18",
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderWidth: 1,
    borderColor: colors.primary + "30",
  },
  mentionChipDisabled: {
    backgroundColor: colors.divider,
    borderColor: colors.border,
  },
  mentionChipText: {
    ...typography.caption,
    color: colors.primary,
    fontWeight: "600",
    fontSize: 12,
  },
  mentionChipTextDisabled: { color: colors.textMuted },
});
