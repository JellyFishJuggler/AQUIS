import React, { useState, useMemo, useEffect, useCallback } from "react";
import {
  Modal,
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  BackHandler,
  useWindowDimensions,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import * as ScreenOrientation from "expo-screen-orientation";
import { Gesture, GestureDetector } from "react-native-gesture-handler";
import {
  useSharedValue,
  runOnJS,
  withDecay,
  withTiming,
  Easing,
} from "react-native-reanimated";
import { Ionicons } from "@expo/vector-icons";
import { colors } from "@/constants/colors";
import { spacing, radii, elevation } from "@/constants/spacing";
import {
  ForecastChartCanvas,
  ForecastDataPoint,
  ChartDomain,
} from "./ForecastChartCanvas";

export interface ForecastChartModalProps {
  visible: boolean;
  onClose: () => void;
  data: ForecastDataPoint[];
  anchor: number | null;
  stationName?: string;
}

export function ForecastChartModal({
  visible,
  onClose,
  data,
  anchor,
  stationName = "Station Forecast",
}: ForecastChartModalProps) {
  const insets = useSafeAreaInsets();
  const { width: winWidth, height: winHeight } = useWindowDimensions();

  // 1. Screen Orientation handling: allow landscape while modal is open, return to portrait on close/unmount
  useEffect(() => {
    if (visible) {
      ScreenOrientation.unlockAsync().catch(() => {});
    } else {
      ScreenOrientation.lockAsync(
        ScreenOrientation.OrientationLock.PORTRAIT_UP
      ).catch(() => {});
    }
    return () => {
      ScreenOrientation.lockAsync(
        ScreenOrientation.OrientationLock.PORTRAIT_UP
      ).catch(() => {});
    };
  }, [visible]);

  // 2. Android Hardware Back Button handling
  useEffect(() => {
    if (!visible) return;
    const sub = BackHandler.addEventListener("hardwareBackPress", () => {
      onClose();
      return true;
    });
    return () => sub.remove();
  }, [visible, onClose]);

  // 3. Clean & validate data points
  const validData = useMemo(() => {
    if (!data || !Array.isArray(data)) return [];
    return data
      .filter((p) => {
        if (!p) return false;
        const { day, q05, q50, q95 } = p;
        return (
          Number.isFinite(day) &&
          Number.isFinite(q05) &&
          Number.isFinite(q50) &&
          Number.isFinite(q95) &&
          Math.abs(q50) <= 1000 &&
          Math.abs(q05) <= 1000 &&
          Math.abs(q95) <= 1000
        );
      })
      .sort((a, b) => a.day - b.day);
  }, [data]);

  // Initial Full 30-Day Domain Calculation
  const defaultDomain = useMemo<ChartDomain>(() => {
    if (validData.length === 0) {
      return { dayMin: 0, dayMax: 30, yMin: -20, yMax: -10 };
    }
    const rawFirst = validData[0].q50;
    const alignedAnchor =
      anchor != null && Number.isFinite(anchor)
        ? rawFirst < 0 && anchor > 0
          ? -Math.abs(anchor)
          : rawFirst >= 0 && anchor < 0
          ? Math.abs(anchor)
          : anchor
        : null;

    const q50Vals = validData.map((p) => p.q50);
    if (alignedAnchor != null) q50Vals.push(alignedAnchor);
    const q50Min = Math.min(...q50Vals);
    const q50Max = Math.max(...q50Vals);
    const q50Span = q50Max - q50Min;

    const envVals = validData.flatMap((p) => [p.q05, p.q50, p.q95]);
    if (alignedAnchor != null) envVals.push(alignedAnchor);
    const envMin = Math.min(...envVals);
    const envMax = Math.max(...envVals);
    const envSpan = envMax - envMin;

    const useEnv = q50Span === 0 ? envSpan <= 1.5 : envSpan <= Math.max(0.5, q50Span * 3.5);
    const baseMin = useEnv ? envMin : q50Min;
    const baseMax = useEnv ? envMax : q50Max;
    const baseSpan = baseMax - baseMin;
    const pad = Math.max(0.015, baseSpan * 0.2);

    return {
      dayMin: 0,
      dayMax: 30,
      yMin: baseMin - pad,
      yMax: baseMax + pad,
    };
  }, [validData, anchor]);

  // 4. Zoom & Pan State
  const [zoomLevel, setZoomLevel] = useState(1);
  const [dayOffset, setDayOffset] = useState(0);
  const [crosshairDay, setCrosshairDay] = useState<number | null>(null);

  // Reset zoom & pan when modal opens
  useEffect(() => {
    if (visible) {
      setZoomLevel(1);
      setDayOffset(0);
      setCrosshairDay(null);
    }
  }, [visible]);

  // Dimensions of plot container
  const padding = useMemo(() => ({
    top: 28,
    bottom: 30,
    left: 56,
    right: 24,
  }), []);

  const chartWidth = Math.max(300, winWidth - insets.left - insets.right);
  const chartHeight = Math.max(
    200,
    winHeight - insets.top - insets.bottom - (winWidth > winHeight ? 100 : 130)
  );

  const plotW = Math.max(10, chartWidth - padding.left - padding.right);
  const plotH = Math.max(10, chartHeight - padding.top - padding.bottom);

  // 5. Y-Axis Auto-Rescaling based on visible window
  const activeDomain = useMemo<ChartDomain>(() => {
    const visibleSpan = 30 / zoomLevel;
    const dayMin = Math.max(0, Math.min(30 - visibleSpan, dayOffset));
    const dayMax = dayMin + visibleSpan;

    // Filter points in this visible window
    const slice = validData.filter(
      (p) => p.day >= Math.floor(dayMin) && p.day <= Math.ceil(dayMax)
    );
    const targetSlice = slice.length > 0 ? slice : validData;
    const allVals = targetSlice.flatMap((p) => [p.q05, p.q50, p.q95]);

    // Include anchor if within the visible day window
    if (anchor != null && Number.isFinite(anchor)) {
      if (dayMin <= 1) {
        allVals.push(anchor);
      }
    }

    if (allVals.length === 0) {
      return { ...defaultDomain, dayMin, dayMax };
    }

    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const span = rawMax - rawMin;
    // Guaranteed headroom
    const pad = Math.max(0.35, span * 0.15);
    const yMin = rawMin - pad;
    const yMax = rawMax + pad;

    return {
      dayMin,
      dayMax,
      yMin,
      yMax,
    };
  }, [zoomLevel, dayOffset, validData, anchor, defaultDomain]);

  // Coordinate helper for Tooltip positioning
  const toX = useCallback(
    (day: number) => {
      const spanDays = Math.max(0.1, activeDomain.dayMax - activeDomain.dayMin);
      return padding.left + ((day - activeDomain.dayMin) / spanDays) * plotW;
    },
    [activeDomain.dayMin, activeDomain.dayMax, padding.left, plotW]
  );

  const toY = useCallback(
    (val: number) => {
      const spanY = Math.max(0.1, activeDomain.yMax - activeDomain.yMin);
      return padding.top + ((activeDomain.yMax - val) / spanY) * plotH;
    },
    [activeDomain.yMax, activeDomain.yMin, padding.top, plotH]
  );

  // Worklet Shared Values
  const zoomShared = useSharedValue(1);
  const offsetShared = useSharedValue(0);
  const savedZoomShared = useSharedValue(1);
  const savedOffsetShared = useSharedValue(0);
  const pinchFocalRatio = useSharedValue(0.5);
  const lastUpdateTime = useSharedValue(0);

  // Synchronize JS state with shared values
  useEffect(() => {
    zoomShared.value = zoomLevel;
    offsetShared.value = dayOffset;
  }, [zoomLevel, dayOffset, zoomShared, offsetShared]);

  // JS callback to update zoom and offset from gestures
  const applyGestureTransform = useCallback(
    (newOffset: number, newZoom: number) => {
      setZoomLevel(newZoom);
      setDayOffset(newOffset);
    },
    []
  );

  // 6. GESTURES: Pinch to Zoom (Time Axis only)
  const pinchGesture = Gesture.Pinch()
    .onStart((e) => {
      savedZoomShared.value = zoomShared.value;
      savedOffsetShared.value = offsetShared.value;
      const relX = (e.focalX - padding.left) / plotW;
      pinchFocalRatio.value = Math.max(0, Math.min(1, relX));
    })
    .onUpdate((e) => {
      const targetZoom = Math.max(
        1,
        Math.min(8, savedZoomShared.value * e.scale)
      );
      const oldSpan = 30 / savedZoomShared.value;
      const newSpan = 30 / targetZoom;
      const focalDay =
        savedOffsetShared.value + pinchFocalRatio.value * oldSpan;
      let newOffset = focalDay - pinchFocalRatio.value * newSpan;
      newOffset = Math.max(0, Math.min(30 - newSpan, newOffset));

      zoomShared.value = targetZoom;
      offsetShared.value = newOffset;

      const now = Date.now();
      if (now - lastUpdateTime.value > 16) {
        lastUpdateTime.value = now;
        runOnJS(applyGestureTransform)(newOffset, targetZoom);
      }
    })
    .onEnd(() => {
      runOnJS(applyGestureTransform)(offsetShared.value, zoomShared.value);
    });

  // 7. GESTURES: Pan to Scroll Time Window (Horizontal drag with inertia)
  const panGesture = Gesture.Pan()
    .minPointers(1)
    .maxPointers(1)
    .onStart(() => {
      savedOffsetShared.value = offsetShared.value;
    })
    .onUpdate((e) => {
      if (zoomShared.value <= 1.01) return;
      const span = 30 / zoomShared.value;
      const dayDelta = -(e.translationX / plotW) * span;
      let newOffset = savedOffsetShared.value + dayDelta;
      newOffset = Math.max(0, Math.min(30 - span, newOffset));
      offsetShared.value = newOffset;

      const now = Date.now();
      if (now - lastUpdateTime.value > 16) {
        lastUpdateTime.value = now;
        runOnJS(applyGestureTransform)(newOffset, zoomShared.value);
      }
    })
    .onEnd((e) => {
      if (zoomShared.value <= 1.01) return;
      const span = 30 / zoomShared.value;
      const velocityDaysPerSec = -(e.velocityX / plotW) * span;

      if (Math.abs(velocityDaysPerSec) > 0.8) {
        offsetShared.value = withDecay(
          {
            velocity: velocityDaysPerSec,
            clamp: [0, 30 - span],
            deceleration: 0.994,
          },
          (finished) => {
            if (finished) {
              runOnJS(applyGestureTransform)(
                offsetShared.value,
                zoomShared.value
              );
            }
          }
        );
      } else {
        runOnJS(applyGestureTransform)(offsetShared.value, zoomShared.value);
      }
    });

  // 8. GESTURES: Double-Tap to Reset
  const doubleTapGesture = Gesture.Tap()
    .numberOfTaps(2)
    .onEnd(() => {
      zoomShared.value = withTiming(1, { duration: 240, easing: Easing.out(Easing.quad) });
      offsetShared.value = withTiming(0, { duration: 240, easing: Easing.out(Easing.quad) });
      runOnJS(applyGestureTransform)(0, 1);
    });

  // 9. GESTURES: Long-Press / Press-and-Hold for Crosshair & Tooltip
  const handleCrosshairMove = useCallback(
    (touchX: number) => {
      const relX = (touchX - padding.left) / plotW;
      const span = activeDomain.dayMax - activeDomain.dayMin;
      const touchDay = activeDomain.dayMin + relX * span;
      const snappedDay = Math.max(1, Math.min(30, Math.round(touchDay)));
      setCrosshairDay(snappedDay);
    },
    [padding.left, plotW, activeDomain.dayMin, activeDomain.dayMax]
  );

  const handleCrosshairEnd = useCallback(() => {
    setCrosshairDay(null);
  }, []);

  const crosshairGesture = Gesture.Pan()
    .activateAfterLongPress(200)
    .onStart((e) => {
      runOnJS(handleCrosshairMove)(e.x);
    })
    .onUpdate((e) => {
      runOnJS(handleCrosshairMove)(e.x);
    })
    .onEnd(() => {
      runOnJS(handleCrosshairEnd)();
    })
    .onFinalize(() => {
      runOnJS(handleCrosshairEnd)();
    });

  // Combined Gestures: Crosshair (long press) vs Pinch & Pan vs Double Tap
  const combinedGestures = Gesture.Race(
    crosshairGesture,
    Gesture.Exclusive(
      doubleTapGesture,
      Gesture.Simultaneous(pinchGesture, panGesture)
    )
  );

  // Fallback Button Handlers
  const handleZoomIn = () => {
    const newZoom = Math.min(8, zoomLevel * 1.5);
    const oldSpan = 30 / zoomLevel;
    const newSpan = 30 / newZoom;
    const centerDay = dayOffset + oldSpan / 2;
    let newOffset = centerDay - newSpan / 2;
    newOffset = Math.max(0, Math.min(30 - newSpan, newOffset));
    setZoomLevel(newZoom);
    setDayOffset(newOffset);
  };

  const handleZoomOut = () => {
    const newZoom = Math.max(1, zoomLevel / 1.5);
    const oldSpan = 30 / zoomLevel;
    const newSpan = 30 / newZoom;
    const centerDay = dayOffset + oldSpan / 2;
    let newOffset = centerDay - newSpan / 2;
    newOffset = Math.max(0, Math.min(30 - newSpan, newOffset));
    setZoomLevel(newZoom);
    setDayOffset(newOffset);
  };

  const handleResetZoom = () => {
    setZoomLevel(1);
    setDayOffset(0);
    setCrosshairDay(null);
  };

  // Crosshair point for Tooltip details
  const activePt = useMemo(() => {
    if (crosshairDay === null) return null;
    return validData.find((p) => p.day === crosshairDay) ?? null;
  }, [crosshairDay, validData]);

  // Visible Range string for Modal Header
  const visibleRangeLabel = useMemo(() => {
    if (zoomLevel <= 1.05) return "Full 30 Days";
    const dStart = Math.max(1, Math.round(activeDomain.dayMin));
    const dEnd = Math.min(30, Math.round(activeDomain.dayMax));
    return `Day ${dStart} – Day ${dEnd}`;
  }, [zoomLevel, activeDomain.dayMin, activeDomain.dayMax]);

  return (
    <Modal
      visible={visible}
      statusBarTranslucent
      animationType="fade"
      transparent={false}
      onRequestClose={onClose}
    >
      <View
        style={[
          styles.container,
          {
            paddingTop: Math.max(12, insets.top),
            paddingBottom: Math.max(8, insets.bottom),
            paddingLeft: Math.max(12, insets.left),
            paddingRight: Math.max(12, insets.right),
          },
        ]}
      >
        {/* ─── MODAL HEADER ────────────────────────────────────────── */}
        <View style={styles.headerRow}>
          <View style={styles.headerTitleWrap}>
            <Text style={styles.stationTitle}>
              {stationName}
            </Text>
            <View style={styles.subtitleRow}>
              <Text style={styles.subtitleText}>30-Day Forecast</Text>
              <View style={styles.rangeBadge}>
                <Text style={styles.rangeBadgeText}>{visibleRangeLabel}</Text>
              </View>
            </View>
          </View>

          {/* Close Button */}
          <TouchableOpacity
            style={styles.closeButton}
            onPress={onClose}
            hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
            activeOpacity={0.7}
          >
            <Ionicons name="close" size={20} color={colors.textPrimary} />
          </TouchableOpacity>
        </View>

        {/* ─── INTERACTIVE CHART CANVAS (With Gestures) ─────────────── */}
        <View style={styles.chartWrapper}>
          <GestureDetector gesture={combinedGestures}>
            <View style={{ width: chartWidth, height: chartHeight }}>
              <ForecastChartCanvas
                data={validData}
                anchor={anchor}
                width={chartWidth}
                height={chartHeight}
                interactive={true}
                domain={activeDomain}
                crosshairDay={crosshairDay}
                showConfidenceZones={true}
              />

              {/* ─── FLOATING CROSSHAIR TOOLTIP ─────────────────────── */}
              {activePt && (
                <View
                  pointerEvents="none"
                  style={[
                    styles.tooltipCard,
                    {
                      left: Math.max(
                        padding.left + 4,
                        Math.min(
                          chartWidth - padding.right - 190,
                          toX(activePt.day) - 95
                        )
                      ),
                      top:
                        toY(activePt.q50) > 130
                          ? Math.max(padding.top - 8, toY(activePt.q50) - 110)
                          : Math.min(
                              chartHeight - 120,
                              toY(activePt.q50) + 16
                            ),
                    },
                  ]}
                >
                  <View style={styles.tooltipHeader}>
                    <Text style={styles.tooltipDayTitle}>
                      Day {activePt.day}
                    </Text>
                    {activePt.date ? (
                      <Text style={styles.tooltipDateText}>{activePt.date}</Text>
                    ) : null}
                  </View>

                  <View style={styles.tooltipRow}>
                    <Text style={styles.tooltipLabel}>q50 Median:</Text>
                    <Text style={styles.tooltipValBold}>
                      {Math.abs(activePt.q50).toFixed(2)} mbgl
                    </Text>
                  </View>

                  <View style={styles.tooltipRow}>
                    <Text style={styles.tooltipLabel}>90% Env:</Text>
                    <Text style={styles.tooltipValMuted}>
                      {Math.abs(activePt.q05).toFixed(2)}m – {Math.abs(activePt.q95).toFixed(2)}m
                    </Text>
                  </View>

                  <View style={styles.tooltipRow}>
                    <Text style={styles.tooltipLabel}>Band Width:</Text>
                    <Text style={styles.tooltipValMuted}>
                      {Math.abs(activePt.q95 - activePt.q05).toFixed(2)}m
                    </Text>
                  </View>

                  {/* Confidence Zone Badge */}
                  <View style={styles.tooltipZoneWrap}>
                    <View
                      style={[
                        styles.tooltipZoneDot,
                        {
                          backgroundColor:
                            activePt.day <= 4
                              ? colors.positive
                              : activePt.day <= 6
                              ? colors.warning
                              : colors.textMuted,
                        },
                      ]}
                    />
                    <Text style={styles.tooltipZoneText}>
                      {activePt.day <= 4
                        ? "D1-4: High Confidence"
                        : activePt.day <= 6
                        ? "D5-6: Directional"
                        : "D7-30: Wide Uncertainty"}
                    </Text>
                  </View>
                </View>
              )}
            </View>
          </GestureDetector>
        </View>

        {/* ─── FOOTER TOOLBAR: Legend & Fallback Controls ─────────── */}
        <View style={styles.footerToolbar}>
          {/* Mini Legend */}
          <View style={styles.legendRow}>
            <View style={styles.legendItem}>
              <View
                style={[
                  styles.legendDot,
                  { backgroundColor: colors.positive },
                ]}
              />
              <Text style={styles.legendText}>D1-4 High</Text>
            </View>
            <View style={styles.legendItem}>
              <View
                style={[styles.legendDot, { backgroundColor: colors.warning }]}
              />
              <Text style={styles.legendText}>D5-6 Dir</Text>
            </View>
            <View style={styles.legendItem}>
              <View
                style={[
                  styles.legendDot,
                  { backgroundColor: colors.textMuted },
                ]}
              />
              <Text style={styles.legendText}>D7-30 Wide</Text>
            </View>
          </View>

          {/* Zoom Buttons Fallback */}
          <View style={styles.zoomButtonsRow}>
            <TouchableOpacity
              style={[
                styles.zoomBtn,
                zoomLevel <= 1.01 && styles.zoomBtnDisabled,
              ]}
              onPress={handleZoomOut}
              disabled={zoomLevel <= 1.01}
              activeOpacity={0.7}
            >
              <Ionicons
                name="remove"
                size={16}
                color={
                  zoomLevel <= 1.01 ? colors.textMuted : colors.textPrimary
                }
              />
            </TouchableOpacity>

            <View style={styles.zoomTextPill}>
              <Text style={styles.zoomTextVal}>{zoomLevel.toFixed(1)}x</Text>
            </View>

            <TouchableOpacity
              style={[
                styles.zoomBtn,
                zoomLevel >= 7.95 && styles.zoomBtnDisabled,
              ]}
              onPress={handleZoomIn}
              disabled={zoomLevel >= 7.95}
              activeOpacity={0.7}
            >
              <Ionicons
                name="add"
                size={16}
                color={
                  zoomLevel >= 7.95 ? colors.textMuted : colors.textPrimary
                }
              />
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.resetBtn}
              onPress={handleResetZoom}
              activeOpacity={0.7}
            >
              <Ionicons
                name="refresh-outline"
                size={14}
                color={colors.primary}
              />
              <Text style={styles.resetBtnText}>Reset</Text>
            </TouchableOpacity>
          </View>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: colors.background,
    justifyContent: "space-between",
  },
  headerRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: spacing.sm,
    paddingBottom: spacing.xs,
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
  },
  headerTitleWrap: {
    flex: 1,
    marginRight: spacing.sm,
  },
  stationTitle: {
    fontSize: 16,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  subtitleRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    marginTop: 2,
  },
  subtitleText: {
    fontSize: 11,
    fontWeight: "500",
    color: colors.textMuted,
  },
  rangeBadge: {
    backgroundColor: colors.surfaceContainer,
    borderRadius: radii.sm,
    paddingHorizontal: 6,
    paddingVertical: 1,
  },
  rangeBadgeText: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.primary,
  },
  closeButton: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: colors.surface,
    justifyContent: "center",
    alignItems: "center",
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.low,
  },
  chartWrapper: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
  },
  tooltipCard: {
    position: "absolute",
    width: 190,
    backgroundColor: colors.surface,
    borderRadius: radii.md,
    padding: spacing.sm + 2,
    borderWidth: 1,
    borderColor: colors.border,
    ...elevation.high,
    zIndex: 99,
  },
  tooltipHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
    paddingBottom: 4,
    marginBottom: 4,
  },
  tooltipDayTitle: {
    fontSize: 11,
    fontWeight: "700",
    color: colors.primaryDeep,
  },
  tooltipDateText: {
    fontSize: 9.5,
    color: colors.textMuted,
  },
  tooltipRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginVertical: 1,
  },
  tooltipLabel: {
    fontSize: 9.5,
    color: colors.textMuted,
    fontWeight: "500",
  },
  tooltipValBold: {
    fontSize: 10,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  tooltipValMuted: {
    fontSize: 9.5,
    color: colors.textSecondary,
  },
  tooltipZoneWrap: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    marginTop: 4,
    paddingTop: 4,
    borderTopWidth: 1,
    borderTopColor: colors.border,
  },
  tooltipZoneDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  tooltipZoneText: {
    fontSize: 9,
    fontWeight: "600",
    color: colors.textSecondary,
  },
  footerToolbar: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingHorizontal: spacing.sm,
    paddingTop: spacing.xs,
    borderTopWidth: 1,
    borderTopColor: colors.border,
    flexWrap: "wrap",
    gap: spacing.xs,
  },
  legendRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
  },
  legendItem: {
    flexDirection: "row",
    alignItems: "center",
    gap: 3,
  },
  legendDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  legendText: {
    fontSize: 9.5,
    fontWeight: "500",
    color: colors.textMuted,
  },
  zoomButtonsRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
  },
  zoomBtn: {
    width: 28,
    height: 28,
    borderRadius: radii.sm,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
    justifyContent: "center",
    alignItems: "center",
  },
  zoomBtnDisabled: {
    opacity: 0.4,
  },
  zoomTextPill: {
    paddingHorizontal: 6,
    justifyContent: "center",
    alignItems: "center",
  },
  zoomTextVal: {
    fontSize: 10,
    fontWeight: "700",
    color: colors.textPrimary,
  },
  resetBtn: {
    flexDirection: "row",
    alignItems: "center",
    gap: 3,
    paddingHorizontal: 8,
    height: 28,
    borderRadius: radii.sm,
    backgroundColor: colors.surfaceContainerLow,
    borderWidth: 1,
    borderColor: colors.border,
  },
  resetBtnText: {
    fontSize: 10,
    fontWeight: "600",
    color: colors.primary,
  },
});
