import React from "react";
import { View, Text, StyleSheet } from "react-native";
import { colors, typography } from "@/constants/colors";
import { spacing } from "@/constants/spacing";

function renderInlineBold(text: string, baseStyle: object) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <Text key={idx} style={[baseStyle, styles.bold]}>
          {part.slice(2, -2)}
        </Text>
      );
    }
    return (
      <Text key={idx} style={baseStyle}>
        {part}
      </Text>
    );
  });
}

export function FormattedAssistantText({ text }: { text: string }) {
  const trimmed = (text ?? "").trim();
  if (!trimmed) {
    return (
      <Text style={styles.paragraph}>
        No response details were returned for this query.
      </Text>
    );
  }

  const lines = trimmed.split(/\r?\n/);

  return (
    <View style={styles.container}>
      {lines.map((rawLine, index) => {
        const line = rawLine.trim();
        if (!line) {
          return <View key={index} style={styles.spacer} />;
        }

        // Heading (e.g. ### Summary or ## Forecast)
        const headingMatch = line.match(/^#{1,3}\s+(.+)$/);
        if (headingMatch) {
          return (
            <Text key={index} style={styles.heading}>
              {headingMatch[1].replace(/\*\*/g, "")}
            </Text>
          );
        }

        // Bullet point (- , * , • )
        const bulletMatch = line.match(/^[-*•]\s+(.+)$/);
        if (bulletMatch) {
          return (
            <View key={index} style={styles.listRow}>
              <View style={styles.bulletDot} />
              <Text style={styles.listText}>
                {renderInlineBold(bulletMatch[1], styles.paragraph)}
              </Text>
            </View>
          );
        }

        // Numbered list (1. , 2. )
        const numberedMatch = line.match(/^(\d+[.)])\s+(.+)$/);
        if (numberedMatch) {
          return (
            <View key={index} style={styles.listRow}>
              <Text style={styles.numberBadge}>{numberedMatch[1]}</Text>
              <Text style={styles.listText}>
                {renderInlineBold(numberedMatch[2], styles.paragraph)}
              </Text>
            </View>
          );
        }

        return (
          <Text key={index} style={styles.paragraph}>
            {renderInlineBold(line, styles.paragraph)}
          </Text>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    gap: 4,
  },
  spacer: {
    height: 4,
  },
  heading: {
    ...typography.labelMd,
    fontWeight: "700",
    color: colors.primaryDeep,
    marginTop: spacing.xs,
    marginBottom: 2,
  },
  paragraph: {
    ...typography.body,
    color: colors.textPrimary,
    lineHeight: 21,
  },
  bold: {
    fontWeight: "700",
    color: colors.textPrimary,
  },
  listRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.sm,
    paddingLeft: 2,
  },
  bulletDot: {
    width: 5,
    height: 5,
    borderRadius: 2.5,
    backgroundColor: colors.primary,
    marginTop: 8,
  },
  numberBadge: {
    ...typography.bodySm,
    fontWeight: "700",
    color: colors.primary,
    minWidth: 18,
    marginTop: 2,
  },
  listText: {
    flex: 1,
    ...typography.body,
    color: colors.textPrimary,
    lineHeight: 21,
  },
});
