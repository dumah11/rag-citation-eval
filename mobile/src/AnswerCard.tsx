import { Pressable, StyleSheet, Text, View } from "react-native";
import { AskResponse, FLAG_LABELS, splitCitations } from "./api";
import { colors } from "./theme";

type Props = {
  res: AskResponse;
  rating?: boolean;
  onCitation: (section: string) => void;
  onRate: (helpful: boolean) => void;
};

export function AnswerCard({ res, rating, onCitation, onRate }: Props) {
  const text = res.answer.replace("[NO_ANSWER]", "").trim();
  return (
    <View style={[styles.card, res.refused && styles.refused]}>
      {res.refused && <Text style={styles.refusedLabel}>Not covered by the Act</Text>}
      <Text style={styles.answer}>
        {splitCitations(text || "(The model returned an empty answer.)").map((p, i) =>
          p.section ? (
            <Text key={i} style={styles.cite} onPress={() => onCitation(p.section!)} accessibilityRole="link">
              {p.text}
            </Text>
          ) : (
            <Text key={i}>{p.text}</Text>
          ),
        )}
      </Text>

      {res.cited_sections.length > 0 && (
        <View style={styles.chips}>
          {res.cited_sections.map((s) => (
            <Pressable key={s} style={styles.chip} onPress={() => onCitation(s)}>
              <Text style={styles.chipText}>Read s.{s}</Text>
            </Pressable>
          ))}
        </View>
      )}

      {res.flags.map((f) => (
        <View key={f} style={styles.flag}>
          <Text style={styles.flagText}>⚠ {FLAG_LABELS[f] ?? f}</Text>
        </View>
      ))}

      <View style={styles.footer}>
        <Text style={styles.meta}>{(res.latency_ms / 1000).toFixed(1)} s</Text>
        <View style={styles.rate}>
          <Pressable onPress={() => onRate(true)} hitSlop={8} accessibilityLabel="Helpful">
            <Text style={[styles.thumb, rating === true && styles.thumbOn]}>👍</Text>
          </Pressable>
          <Pressable onPress={() => onRate(false)} hitSlop={8} accessibilityLabel="Not helpful">
            <Text style={[styles.thumb, rating === false && styles.thumbOn]}>👎</Text>
          </Pressable>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.card, borderRadius: 14, padding: 14, borderWidth: 1, borderColor: colors.border, gap: 10 },
  refused: { backgroundColor: "#F2F4F7" },
  refusedLabel: { fontSize: 12, fontWeight: "600", color: colors.muted, textTransform: "uppercase" },
  answer: { fontSize: 16, lineHeight: 23, color: colors.text },
  cite: { color: colors.primary, fontWeight: "600", textDecorationLine: "underline" },
  chips: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  chip: { backgroundColor: colors.primarySoft, borderRadius: 999, paddingHorizontal: 10, paddingVertical: 5 },
  chipText: { color: colors.primary, fontSize: 13, fontWeight: "600" },
  flag: { backgroundColor: colors.warnSoft, borderRadius: 8, padding: 8 },
  flagText: { color: colors.warn, fontSize: 13 },
  footer: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  meta: { color: colors.muted, fontSize: 12 },
  rate: { flexDirection: "row", gap: 14 },
  thumb: { fontSize: 18, opacity: 0.35 },
  thumbOn: { opacity: 1 },
});
