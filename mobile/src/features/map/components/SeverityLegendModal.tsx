import React from "react";
import {
  Modal,
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  ScrollView,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { colors, typography } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import {
  SEVERITY_FILTER_ORDER,
  SEVERITY_META,
  type SeverityTier,
} from "../utils/severity";
import type { HealthResponse } from "@/types/api";
import { formatIstDateTime } from "@/utils/timezone";

interface SeverityLegendModalProps {
  visible: boolean;
  onClose: () => void;
  counts: Record<SeverityTier, number>;
  health: HealthResponse | null;
  userName: string | null;
}

export function SeverityLegendModal({
  visible,
  onClose,
  counts,
  health,
  userName,
}: SeverityLegendModalProps) {
  return (
    <Modal
      visible={visible}
      transparent
      animationType="fade"
      onRequestClose={onClose}
    >
      <TouchableOpacity
        style={styles.backdrop}
        activeOpacity={1}
        onPress={onClose}
      >
        <TouchableOpacity
          activeOpacity={1}
          style={styles.glassCard}
          onPress={() => {}}
        >
          <View style={styles.header}>
            <View>
              <Text style={styles.eyebrow}>CGWB INDIA DEPTH STANDARD</Text>
              <Text style={styles.title}>Groundwater Severity Scale</Text>
            </View>
            <TouchableOpacity
              style={styles.closeBtn}
              onPress={onClose}
              activeOpacity={0.7}
            >
              <Ionicons name="close" size={18} color={colors.textPrimary} />
            </TouchableOpacity>
          </View>

          <ScrollView showsVerticalScrollIndicator={false} style={styles.list}>
            {SEVERITY_FILTER_ORDER.map((tier) => {
              const meta = SEVERITY_META[tier];
              const count = counts[tier] ?? 0;
              return (
                <View key={tier} style={styles.row}>
                  <View
                    style={[
                      styles.markerPreview,
                      meta.isInactive
                        ? styles.markerInactive
                        : { borderColor: meta.color, backgroundColor: colors.surface },
                    ]}
                  >
                    <View
                      style={[
                        styles.markerCore,
                        { backgroundColor: meta.color },
                      ]}
                    />
                  </View>
                  <View style={styles.rowText}>
                    <View style={styles.rowTop}>
                      <Text style={styles.rowLabel}>{meta.label}</Text>
                      <View
                        style={[
                          styles.rangePill,
                          { backgroundColor: meta.bgColor, borderColor: meta.borderColor },
                        ]}
                      >
                        <Text style={[styles.rangeText, { color: meta.textColor }]}>
                          {meta.rangeLabel}
                        </Text>
                      </View>
                    </View>
                    <Text style={styles.rowDesc}>{meta.description}</Text>
                  </View>
                  <Text style={styles.countText}>{count}</Text>
                </View>
              );
            })}

            <View style={styles.metaBox}>
              <Text style={styles.metaTitle}>Telemetry & Session Status</Text>
              {userName && (
                <Text style={styles.metaLine}>Signed in as: {userName}</Text>
              )}
              <Text style={styles.metaLine}>
                ML Service: {health ? `${health.service} v${health.version} (${health.forecast_backend.toUpperCase()})` : "Connecting..."}
              </Text>
              <Text style={styles.metaLine}>
                Latest Archive Sync:{" "}
                {health?.dataset_last
                  ? `${formatIstDateTime(health.dataset_last.replace(" ", "T"))} IST`
                  : "—"}
              </Text>
              <Text style={styles.metaLine}>
                AI Assistant:{" "}
                {health?.ollama?.server
                  ? `Active (${health.ollama.model})`
                  : "Offline"}
              </Text>
            </View>
          </ScrollView>
        </TouchableOpacity>
      </TouchableOpacity>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: "rgba(15, 23, 42, 0.32)",
    justifyContent: "center",
    paddingHorizontal: spacing.lg,
  },
  glassCard: {
    backgroundColor: "rgba(255, 255, 255, 0.94)",
    borderRadius: 24,
    padding: spacing.xl,
    borderWidth: 1,
    borderColor: colors.glassBorder,
    maxHeight: "80%",
    ...elevation.high,
  },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
    marginBottom: spacing.md,
  },
  eyebrow: {
    fontSize: 10,
    fontWeight: "800",
    color: colors.primary,
    letterSpacing: 0.7,
    marginBottom: 2,
  },
  title: {
    ...typography.headlineSm,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  closeBtn: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: colors.divider,
    justifyContent: "center",
    alignItems: "center",
  },
  list: {
    marginTop: spacing.xs,
  },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderBottomWidth: 1,
    borderBottomColor: colors.divider,
  },
  markerPreview: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 2.5,
    justifyContent: "center",
    alignItems: "center",
  },
  markerInactive: {
    borderStyle: "dashed",
    borderColor: colors.severityInactive,
    backgroundColor: colors.severityInactiveBg,
  },
  markerCore: {
    width: 9,
    height: 9,
    borderRadius: 4.5,
  },
  rowText: {
    flex: 1,
    gap: 2,
  },
  rowTop: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  rowLabel: {
    fontSize: 13.5,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  rangePill: {
    borderRadius: radii.full,
    paddingHorizontal: 7,
    paddingVertical: 1.5,
    borderWidth: 1,
  },
  rangeText: {
    fontSize: 10,
    fontWeight: "700",
  },
  rowDesc: {
    fontSize: 11,
    color: colors.textSecondary,
  },
  countText: {
    fontSize: 13,
    fontWeight: "800",
    color: colors.textPrimary,
    minWidth: 32,
    textAlign: "right",
  },
  metaBox: {
    marginTop: spacing.md,
    backgroundColor: colors.surfaceContainerLow,
    borderRadius: 14,
    padding: spacing.md,
    gap: 4,
    borderWidth: 1,
    borderColor: colors.border,
  },
  metaTitle: {
    fontSize: 11,
    fontWeight: "800",
    color: colors.primaryDeep,
    marginBottom: 2,
    textTransform: "uppercase",
    letterSpacing: 0.4,
  },
  metaLine: {
    fontSize: 11.5,
    color: colors.textSecondary,
  },
});
