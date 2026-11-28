import React, { useState, useRef, useMemo, useCallback } from "react";
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  FlatList,
  StyleSheet,
  StatusBar,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
  ActivityIndicator,
} from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import { useRouter } from "expo-router";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import { postAssistantChat } from "@/services/api";
import { consumePendingSlug } from "@/utils/pendingSlug";
import {
  useApiHealth,
  useFleetForecasts,
  useStations,
  useStationFactsBySlug,
  useForecast,
  useStationSeries,
} from "@/hooks";
import { resolveStationSheetState } from "@/features/map/utils/telemetry";
import { useReconciledFleet } from "@/features/map/hooks/useReconciledFleet";
import type { FleetForecastItem } from "@/types/api";
import {
  SUGGESTED_QUESTIONS,
  extractStationCode,
  shouldShowRecoveryCurve,
  shouldShowSpatialMatrix,
  type ChatMessage,
} from "@/features/assistant/utils/assistantHelpers";
import { formatRelativeTime } from "@/utils/timezone";
import { AssistantHeader } from "@/features/assistant/components/AssistantHeader";
import { AssistantStationPicker } from "@/features/assistant/components/AssistantStationPicker";
import { StationContextCard } from "@/features/assistant/components/StationContextCard";
import { RecoveryCurveCard } from "@/features/assistant/components/RecoveryCurveCard";
import { SpatialDispersionCard } from "@/features/assistant/components/SpatialDispersionCard";
import { MentionChips } from "@/features/assistant/components/MentionChips";
import { FormattedAssistantText } from "@/features/assistant/components/FormattedAssistantText";

export default function AssistantScreen() {
  const router = useRouter();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedDistrict, setSelectedDistrict] = useState<string | null>(null);
  const flatListRef = useRef<FlatList<ChatMessage>>(null);

  const { data: allStations } = useStations();
  const { data: healthData } = useApiHealth();
  const { data: fleetData } = useFleetForecasts(2000);

  const datasetLast = healthData?.dataset_last ?? fleetData?.generated_at ?? null;
  const { reconciledMap } = useReconciledFleet({
    stations: allStations,
    fleetForecasts: fleetData?.forecasts ?? [],
    datasetLast,
    pauseScan: false,
  });

  const fleetMap = useMemo(() => {
    const m = new Map<string, FleetForecastItem>();
    for (const item of fleetData?.forecasts ?? []) {
      if (item.slug) m.set(item.slug, item);
    }
    return m;
  }, [fleetData]);

  useFocusEffect(
    useCallback(() => {
      const pending = consumePendingSlug();
      if (pending) {
        setSelectedSlug(pending);
        setMessages([]);
      }
    }, [])
  );

  const districts = useMemo(() => {
    const set = new Set(allStations.map((s) => s.district).filter(Boolean));
    return Array.from(set).sort();
  }, [allStations]);

  const filteredStations = useMemo(() => {
    let list = allStations.filter((s) => s.slug);
    if (selectedDistrict) {
      list = list.filter((s) => s.district === selectedDistrict);
    }
    if (searchQuery) {
      const q = searchQuery.toLowerCase();
      list = list.filter(
        (s) =>
          s.station.toLowerCase().includes(q) ||
          s.district.toLowerCase().includes(q) ||
          (s.slug ?? "").toLowerCase().includes(q)
      );
    }
    return list.sort((a, b) => a.station.localeCompare(b.station));
  }, [allStations, searchQuery, selectedDistrict]);

  const {
    data: facts,
    loading: factsLoading,
    error: factsError,
    refetch: refetchFacts,
  } = useStationFactsBySlug(selectedSlug);
  const { data: forecast, loading: fcLoading } = useForecast(selectedSlug);
  const { data: series, loading: seriesLoading } = useStationSeries(selectedSlug, {
    limit: 500,
  });

  const resolved = useMemo(
    () =>
      resolveStationSheetState({
        stationDetail: facts,
        forecast,
        recentSeries: seriesLoading ? null : series?.points ?? [],
        datasetLast,
      }),
    [facts, forecast, series, seriesLoading, datasetLast]
  );

  const stationCode = useMemo(
    () => (selectedSlug ? extractStationCode(selectedSlug) : ""),
    [selectedSlug]
  );

  const sendMessage = async (text?: string) => {
    const question = (text ?? input).trim();
    if (!question || loading || !selectedSlug) return;

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      text: question,
      timestamp: new Date(),
    };
    setMessages((prev) => [...prev, userMsg]);
    if (!text) setInput("");
    setLoading(true);

    try {
      const res = await postAssistantChat({
        question,
        station: selectedSlug,
      });

      const answerText = (res?.answer ?? "").trim()
        || "No analysis was returned for this query. Please try rephrasing.";

      const assistantMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        text: answerText,
        facts: res?.facts,
        stationName: res?.station,
        mentions: res?.mentions,
        showRecoveryCurve: shouldShowRecoveryCurve(question, answerText),
        showSpatialMatrix: shouldShowSpatialMatrix(question, answerText),
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch {
      const errorMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        text: "Unable to reach the ML Assistant right now. Please check your connection or retry.",
        isError: true,
        retryQuestion: question,
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  };

  if (!selectedSlug) {
    return (
      <AssistantStationPicker
        stations={filteredStations}
        districts={districts}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        selectedDistrict={selectedDistrict}
        onDistrictPress={(d) =>
          setSelectedDistrict(selectedDistrict === d ? null : d)
        }
        onSelectStation={(slug) => {
          setSelectedSlug(slug);
          setMessages([]);
        }}
        fleetMap={fleetMap}
        reconciledMap={reconciledMap}
        onBack={() => router.back()}
      />
    );
  }

  return (
    <View style={s.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <AssistantHeader
        district={facts?.district}
        title={facts?.station ?? "ML Assistant"}
        onBack={() => {
          setSelectedSlug(null);
          setMessages([]);
        }}
      />

      <KeyboardAvoidingView
        style={{ flex: 1 }}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
        keyboardVerticalOffset={0}
      >
        {factsError && !facts && !factsLoading ? (
          <View style={s.contextErrorCard}>
            <Text style={s.contextErrorText}>
              Could not load station summary. You can still ask questions or retry.
            </Text>
            <TouchableOpacity onPress={refetchFacts} style={s.retrySmallBtn}>
              <Text style={s.retrySmallText}>Retry</Text>
            </TouchableOpacity>
          </View>
        ) : (
          <>
            <StationContextCard
              facts={facts as any}
              forecast={forecast}
              resolved={resolved}
              loading={factsLoading || fcLoading || seriesLoading}
              stationCode={stationCode}
              onClear={() => {
                setSelectedSlug(null);
                setMessages([]);
              }}
              onOpenDetail={() => router.push(`/station/${selectedSlug}`)}
            />
            {!factsLoading &&
              !fcLoading &&
              (!resolved.hasWaterData || !resolved.forecastAvailable) && (
                <View style={s.contextErrorCard}>
                  <Text style={s.contextErrorText}>
                    {!resolved.hasWaterData
                      ? "Recent telemetry updates from the government monitoring server are not available for this station yet."
                      : "30-day forecast data is not available from the government monitoring server for this station yet. You can still ask about available station history."}
                  </Text>
                </View>
              )}
          </>
        )}

        <View style={s.chatContainer}>
          {messages.length === 0 ? (
            <ScrollView
              contentContainerStyle={s.emptyContainer}
              showsVerticalScrollIndicator={false}
            >
              <Text style={s.emptyTitle}>Ask about groundwater</Text>
              <Text style={s.emptyMessage}>
                Get instant insights about {facts?.station ?? "this station"} —
                water depth trends, 30-day forecast outlook, and district comparisons.
              </Text>
              <View style={s.suggestedChips}>
                {SUGGESTED_QUESTIONS.map((q, i) => (
                  <TouchableOpacity
                    key={i}
                    style={s.chip}
                    onPress={() => sendMessage(q)}
                    activeOpacity={0.7}
                  >
                    <Text style={s.chipText}>{q}</Text>
                  </TouchableOpacity>
                ))}
              </View>
            </ScrollView>
          ) : (
            <FlatList
              ref={flatListRef}
              data={messages}
              keyExtractor={(item) => item.id}
              contentContainerStyle={s.messageList}
              onContentSizeChange={() =>
                flatListRef.current?.scrollToEnd({ animated: true })
              }
              renderItem={({ item }) => (
                <View>
                  {item.role === "user" && (
                    <View style={s.userBubble}>
                      <Text style={s.userBubbleText}>{item.text}</Text>
                    </View>
                  )}

                  {item.role === "assistant" && (
                    <View
                      style={[
                        s.assistantBubble,
                        item.isError && s.assistantBubbleError,
                      ]}
                    >
                      <View style={s.assistantHeader}>
                        <View style={s.assistantAvatar}>
                          <Text style={s.assistantAvatarText}>A</Text>
                        </View>
                        <View style={{ flex: 1 }}>
                          <Text style={s.assistantName}>AQUIS Engine</Text>
                          <Text style={s.assistantTime}>
                            • {formatRelativeTime(item.timestamp)}
                          </Text>
                        </View>
                      </View>

                      <FormattedAssistantText text={item.text} />

                      {item.isError && item.retryQuestion && (
                        <TouchableOpacity
                          style={s.retryBtn}
                          onPress={() => sendMessage(item.retryQuestion)}
                          activeOpacity={0.7}
                        >
                          <Text style={s.retryBtnText}>↻ Retry query</Text>
                        </TouchableOpacity>
                      )}

                      {!item.isError && item.showRecoveryCurve && facts && resolved.forecastAvailable && (
                        <RecoveryCurveCard
                          facts={facts as any}
                          series={series}
                          forecast={forecast}
                          resolved={resolved}
                        />
                      )}

                      {!item.isError && item.showSpatialMatrix && facts && (
                        <SpatialDispersionCard facts={facts as any} />
                      )}

                      {!item.isError &&
                        item.mentions &&
                        item.mentions.length > 0 && (
                          <MentionChips
                            mentions={item.mentions}
                            facts={item.facts}
                          />
                        )}
                    </View>
                  )}
                </View>
              )}
            />
          )}

          {loading && (
            <View style={s.typingIndicator}>
              <ActivityIndicator size="small" color={colors.primary} />
              <Text style={s.typingText}>Analyzing aquifer data...</Text>
            </View>
          )}

          {messages.length > 0 && !loading && (
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              style={s.followUpScroll}
              contentContainerStyle={s.followUpContent}
            >
              {SUGGESTED_QUESTIONS.map((q, i) => (
                <TouchableOpacity
                  key={i}
                  style={s.followUpChip}
                  onPress={() => sendMessage(q)}
                  activeOpacity={0.7}
                >
                  <Text style={s.followUpChipText}>{q}</Text>
                </TouchableOpacity>
              ))}
            </ScrollView>
          )}
        </View>

        <View style={s.inputBar}>
          <TextInput
            style={s.input}
            placeholder="Ask about aquifer depth, drivers, or forecast..."
            placeholderTextColor={colors.textMuted}
            value={input}
            onChangeText={setInput}
            onSubmitEditing={() => sendMessage()}
            returnKeyType="send"
          />
          <TouchableOpacity
            style={[
              s.sendButton,
              (!input.trim() || loading) && s.sendButtonDisabled,
            ]}
            onPress={() => sendMessage()}
            disabled={!input.trim() || loading}
            activeOpacity={0.7}
          >
            <Text style={s.sendButtonText}>↑</Text>
          </TouchableOpacity>
        </View>
      </KeyboardAvoidingView>
    </View>
  );
}

const s = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  chatContainer: { flex: 1 },
  contextLoading: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    marginHorizontal: spacing.md,
    marginTop: spacing.xs,
    padding: spacing.md,
    borderRadius: 16,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  contextLoadingText: {
    ...typography.caption,
    color: colors.textMuted,
  },
  contextErrorCard: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: spacing.sm,
    marginHorizontal: spacing.md,
    marginTop: spacing.xs,
    padding: spacing.md,
    borderRadius: 16,
    backgroundColor: colors.warningBg,
    borderWidth: 1,
    borderColor: colors.warningBorder,
  },
  contextErrorText: {
    ...typography.caption,
    color: colors.warningText,
    flex: 1,
  },
  retrySmallBtn: {
    backgroundColor: colors.primary,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs,
  },
  retrySmallText: {
    ...typography.labelSm,
    color: colors.onPrimary,
    fontWeight: "700",
  },
  emptyContainer: {
    flexGrow: 1,
    justifyContent: "center",
    alignItems: "center",
    paddingHorizontal: spacing.xl,
    paddingVertical: spacing.xl,
    gap: spacing.md,
  },
  emptyTitle: {
    ...typography.heading,
    color: colors.textPrimary,
    textAlign: "center",
  },
  emptyMessage: {
    ...typography.body,
    color: colors.textSecondary,
    textAlign: "center",
    lineHeight: 20,
  },
  suggestedChips: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: spacing.sm,
    justifyContent: "center",
    marginTop: spacing.sm,
  },
  chip: {
    backgroundColor: colors.surface,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  chipText: {
    ...typography.caption,
    color: colors.primaryDeep,
    fontWeight: "600",
  },
  messageList: {
    paddingHorizontal: spacing.md,
    paddingTop: spacing.sm,
    paddingBottom: spacing.md,
    gap: spacing.md,
  },
  userBubble: {
    alignSelf: "flex-end",
    maxWidth: "84%",
    backgroundColor: colors.primary,
    borderRadius: 20,
    borderBottomRightRadius: 6,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    ...elevation.low,
  },
  userBubbleText: {
    ...typography.body,
    color: colors.onPrimary,
    fontWeight: "500",
  },
  assistantBubble: {
    alignSelf: "flex-start",
    width: "94%",
    backgroundColor: colors.surface,
    borderRadius: 20,
    borderBottomLeftRadius: 6,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
    gap: spacing.sm,
    ...elevation.medium,
  },
  assistantBubbleError: {
    borderColor: colors.negativeBorder,
    backgroundColor: colors.negativeBg,
  },
  assistantHeader: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    marginBottom: 2,
  },
  assistantAvatar: {
    width: 28,
    height: 28,
    borderRadius: 14,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
  },
  assistantAvatarText: {
    ...typography.caption,
    fontWeight: "700",
    color: colors.textOnPrimary,
    fontSize: 12,
  },
  assistantName: {
    ...typography.labelMd,
    color: colors.textPrimary,
    fontWeight: "700",
  },
  assistantTime: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 11,
  },
  retryBtn: {
    alignSelf: "flex-start",
    backgroundColor: colors.primary,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
    marginTop: spacing.xs,
  },
  retryBtnText: {
    ...typography.labelSm,
    color: colors.onPrimary,
    fontWeight: "700",
  },
  typingIndicator: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.xs,
  },
  typingText: {
    ...typography.caption,
    color: colors.textMuted,
    fontStyle: "italic",
  },
  followUpScroll: { maxHeight: 44, marginBottom: spacing.xs },
  followUpContent: {
    paddingHorizontal: spacing.md,
    gap: spacing.sm,
    alignItems: "center",
  },
  followUpChip: {
    backgroundColor: colors.surface,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.xs + 2,
    borderWidth: 1,
    borderColor: colors.border,
  },
  followUpChipText: {
    ...typography.caption,
    color: colors.primaryDeep,
    fontWeight: "600",
  },
  inputBar: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: spacing.md,
    paddingTop: spacing.sm,
    paddingBottom: spacing.sm + BOTTOM_NAV_CLEARANCE,
    gap: spacing.sm,
    backgroundColor: colors.surface,
    borderTopWidth: 1,
    borderTopColor: colors.border,
  },
  input: {
    flex: 1,
    backgroundColor: colors.surface,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.border,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.sm + 2,
    ...typography.body,
    color: colors.textPrimary,
  },
  sendButton: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
    ...elevation.low,
  },
  sendButtonDisabled: {
    backgroundColor: colors.primaryMuted,
    opacity: 0.5,
  },
  sendButtonText: {
    fontSize: 20,
    fontWeight: "700",
    color: colors.textOnPrimary,
  },
});
