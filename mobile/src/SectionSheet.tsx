import { useEffect, useState } from "react";
import { ActivityIndicator, Modal, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { api, Section } from "./api";
import { colors } from "./theme";

type Props = { base: string; section: string | null; onClose: () => void };

export function SectionSheet({ base, section, onClose }: Props) {
  const [data, setData] = useState<Section | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!section) return;
    setData(null);
    setError(null);
    api.section(base, section).then(setData, (e: Error) => setError(e.message));
  }, [base, section]);

  return (
    <Modal visible={!!section} animationType="slide" presentationStyle="pageSheet" onRequestClose={onClose}>
      <View style={styles.sheet}>
        <View style={styles.header}>
          <Text style={styles.title}>Section {section}{data?.title ? `: ${data.title}` : ""}</Text>
          <Pressable onPress={onClose} hitSlop={10}>
            <Text style={styles.close}>Done</Text>
          </Pressable>
        </View>
        {!data && !error && <ActivityIndicator style={{ marginTop: 40 }} />}
        {error && <Text style={styles.error}>{error}</Text>}
        {data && (
          <ScrollView contentContainerStyle={{ paddingBottom: 40 }}>
            <Text style={styles.body}>{data.text}</Text>
            <Text style={styles.note}>
              Residential Tenancies Act 2004 (revised, Law Reform Commission, CC BY 4.0). Not the official text.
            </Text>
          </ScrollView>
        )}
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  sheet: { flex: 1, backgroundColor: colors.card, padding: 18 },
  header: { flexDirection: "row", justifyContent: "space-between", alignItems: "flex-start", gap: 12, marginBottom: 14 },
  title: { flex: 1, fontSize: 18, fontWeight: "700", color: colors.text },
  close: { color: colors.primary, fontSize: 16, fontWeight: "600" },
  body: { fontSize: 15, lineHeight: 22, color: colors.text },
  note: { marginTop: 18, fontSize: 12, color: colors.muted },
  error: { color: colors.warn, marginTop: 20 },
});
