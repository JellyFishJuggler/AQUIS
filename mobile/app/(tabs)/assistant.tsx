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
import { colors, typography } from "@/constants/colors";
import { spacing, radii, BOTTOM_NAV_CLEARANCE } from "@/constants/spacing";
import { postAssistantChat } from "@/services/api";
import { consumePendingSlug } from "@/utils/pendingSlug";
import {
  useStations,
  useStationFactsBySlug,
  useForecast,
  useStationSeries,
} from "@/hooks";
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

export default function AssistantScreen() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedDistrict, setSelectedDistrict] = useState<string | null>(null);
  const flatListRef = useRef<FlatList<ChatMessage>>(null);

  const { data: allStations } = useStations();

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
    return list;
  }, [allStations, searchQuery, selectedDistrict]);

  const { data: facts } = useStationFactsBySlug(selectedSlug);
  const { data: forecast } = useForecast(selectedSlug);
  const { data: series } = useStationSeries(selectedSlug, { limit: 2000 });

  const stationCode = useMemo(
    () => (selectedSlug ? extractStationCode(selectedSlug) : ""),
    [selectedSlug]
  );

  const sendMessage = async (text?: string) => {
    const question = (text || input).trim();
    if (!question || loading || !selectedSlug) return;

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      text: question,
      timestamp: new Date(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const res = await postAssistantChat({
        question,
        station: selectedSlug,
      });

      const assistantMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        text: res.answer,
        facts: res.facts,
        stationName: res.station,
        mentions: res.mentions,
        showRecoveryCurve: shouldShowRecoveryCurve(question, res.answer),
        showSpatialMatrix: shouldShowSpatialMatrix(question, res.answer),
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch {
      const errorMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        text: "Assistant unavailable — ML service is starting up.",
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
      />
    );
  }

  return (
    <View style={s.screen}>
      <StatusBar barStyle="dark-content" backgroundColor={colors.background} />
      <AssistantHeader district={facts?.district} />

      <KeyboardAvoidingView
        style={{ flex: 1 }}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
        keyboardVerticalOffset={0}
      >
        {facts && (
          <StationContextCard
            facts={facts as any}
            forecast={forecast}
            stationCode={stationCode}
            onClear={() => {
              setSelectedSlug(null);
              setMessages([]);
            }}
          />
        )}

        <View style={s.chatContainer}>
          {messages.length === 0 && (
            <View style={s.emptyContainer}>
              <Text style={s.emptyTitle}>Ask about groundwater</Text>
              <Text style={s.emptyMessage}>
                Get instant insights about {facts?.station ?? "this station"} —
                level trends, forecast outlook, district comparison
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
            </View>
          )}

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
                  <View style={s.assistantBubble}>
                    <View style={s.assistantHeader}>
                      <View style={s.assistantAvatar}>
                        <Text style={s.assistantAvatarText}>A</Text>
                      </View>
                      <View>
                        <Text style={s.assistantName}>AQUIS Engine</Text>
                        <Text style={s.assistantTime}>
                          • {formatRelativeTime(item.timestamp)}
                        </Text>
                      </View>
                    </View>

                    <Text style={s.assistantText}>{item.text}</Text>

                    {item.showRecoveryCurve && facts && (
                      <RecoveryCurveCard
                        facts={facts as any}
                        series={series}
                        forecast={forecast}
                      />
                    )}

                    {item.showSpatialMatrix && facts && (
                      <SpatialDispersionCard facts={facts as any} />
                    )}

                    {item.mentions && item.mentions.length > 0 && (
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

          {loading && (
            <View style={s.typingIndicator}>
              <ActivityIndicator size="small" color={colors.primary} />
              <Text style={s.typingText}>Thinking...</Text>
            </View>
          )}

          {messages.length > 0 &&
            messages.length % 2 === 0 &&
            !loading && (
              <ScrollView
                horizontal
                showsHorizontalScrollIndicator={false}
                style={s.followUpScroll}
                contentContainerStyle={s.followUpContent}
              >
                {SUGGESTED_QUESTIONS.slice(0, 3).map((q, i) => (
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
            placeholder="Ask about aquifer head, recharge drivers, or forecast..."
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
  emptyContainer: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
    paddingHorizontal: spacing.xxxl,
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
  },
  suggestedChips: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: spacing.sm,
    justifyContent: "center",
    marginTop: spacing.md,
  },
  chip: {
    backgroundColor: colors.chipBg,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
  },
  chipText: {
    ...typography.caption,
    color: colors.chipText,
    fontWeight: "500",
  },
  messageList: {
    paddingHorizontal: spacing.lg,
    paddingBottom: BOTTOM_NAV_CLEARANCE,
    gap: spacing.md,
  },
  userBubble: {
    alignSelf: "flex-end",
    maxWidth: "85%",
    backgroundColor: colors.userBubbleBg,
    borderRadius: radii.lg,
    borderBottomRightRadius: spacing.xs,
    padding: spacing.lg,
  },
  userBubbleText: {
    ...typography.body,
    color: colors.textPrimary,
  },
  assistantBubble: {
    alignSelf: "flex-start",
    maxWidth: "90%",
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderBottomLeftRadius: spacing.xs,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
    gap: spacing.sm,
  },
  assistantHeader: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    marginBottom: spacing.xs,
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
    fontWeight: "600",
  },
  assistantTime: {
    ...typography.caption,
    color: colors.textMuted,
    fontSize: 11,
  },
  assistantText: {
    ...typography.body,
    color: colors.textPrimary,
    lineHeight: 22,
  },
  typingIndicator: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    paddingBottom: spacing.sm,
  },
  typingText: {
    ...typography.caption,
    color: colors.textMuted,
    fontStyle: "italic",
  },
  followUpScroll: { maxHeight: 44, marginBottom: spacing.sm },
  followUpContent: {
    paddingHorizontal: spacing.lg,
    gap: spacing.sm,
  },
  followUpChip: {
    backgroundColor: colors.chipBg,
    borderRadius: radii.full,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderWidth: 1,
    borderColor: colors.chipText + "30",
  },
  followUpChipText: {
    ...typography.caption,
    color: colors.chipText,
    fontWeight: "500",
  },
  inputBar: {
    flexDirection: "row",
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    paddingBottom: spacing.md + BOTTOM_NAV_CLEARANCE,
    gap: spacing.sm,
    backgroundColor: colors.surface,
    borderTopWidth: 1,
    borderTopColor: colors.border,
  },
  input: {
    flex: 1,
    backgroundColor: colors.background,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    ...typography.body,
    color: colors.textPrimary,
  },
  sendButton: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: colors.primary,
    justifyContent: "center",
    alignItems: "center",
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
