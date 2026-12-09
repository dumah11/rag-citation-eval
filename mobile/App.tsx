import { StatusBar } from "expo-status-bar";
import { useRef, useState } from "react";
import {
  ActivityIndicator, FlatList, KeyboardAvoidingView, Platform, Pressable, StyleSheet, Text, TextInput, View,
} from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { AnswerCard } from "./src/AnswerCard";
import { api, AskResponse } from "./src/api";
import { SectionSheet } from "./src/SectionSheet";
import { MODELS, SettingsSheet } from "./src/SettingsSheet";
import { colors } from "./src/theme";

// Set EXPO_PUBLIC_API_URL in mobile/.env.local to your laptop's address, e.g. http://192.168.1.20:8000
const DEFAULT_API = process.env.EXPO_PUBLIC_API_URL ?? "http://192.168.1.20:8000";

const EXAMPLES = [
  "How much notice does a landlord have to give after 9 years?",
  "What's the most a landlord can ask for as a deposit?",
  "Can my landlord come in to inspect whenever they like?",
  "Can I keep a dog in my rented apartment?",
];

type Turn = { id: number; question: string; res?: AskResponse; error?: string; rating?: boolean };

export default function App() {
  return (
    <SafeAreaProvider>
      <Chat />
    </SafeAreaProvider>
  );
}

function Chat() {
  const [base, setBase] = useState(DEFAULT_API);
  const [model, setModel] = useState("");
  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [section, setSection] = useState<string | null>(null);
  const [settings, setSettings] = useState(false);
  const list = useRef<FlatList<Turn>>(null);
  const nextId = useRef(1);

  const update = (id: number, patch: Partial<Turn>) =>
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...patch } : t)));

  const ask = async (q: string) => {
    const question = q.trim();
    if (question.length < 3 || busy) return;
    const id = nextId.current++;
    setTurns((ts) => [...ts, { id, question }]);
    setInput("");
    setBusy(true);
    try {
      update(id, { res: await api.ask(base, question, model) });
    } catch (e) {
      update(id, { error: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const rate = (t: Turn, helpful: boolean) => {
    if (!t.res) return;
    update(t.id, { rating: helpful });
    api.feedback(base, t.res.trace_id, helpful).catch(() => update(t.id, { rating: undefined }));
  };

  const modelLabel = MODELS.find((m) => m.id === model)?.label ?? model;

  return (
    <SafeAreaView style={styles.safe} edges={["top", "bottom"]}>
      <StatusBar style="dark" />
      <View style={styles.header}>
        <View style={{ flex: 1 }}>
          <Text style={styles.title}>Tenancy Law Helper</Text>
          <Text style={styles.subtitle}>Residential Tenancies Act 2004 · {modelLabel}</Text>
        </View>
        <Pressable onPress={() => setSettings(true)} hitSlop={10} accessibilityLabel="Settings">
          <Text style={styles.gear}>⚙︎</Text>
        </Pressable>
      </View>

      <KeyboardAvoidingView style={{ flex: 1 }} behavior={Platform.OS === "ios" ? "padding" : undefined}>
        <FlatList
          ref={list}
          data={turns}
          keyExtractor={(t) => String(t.id)}
          contentContainerStyle={styles.list}
          onContentSizeChange={() => list.current?.scrollToEnd({ animated: true })}
          ListEmptyComponent={
            <View style={styles.empty}>
              <Text style={styles.emptyTitle}>Ask about renting in Ireland</Text>
              <Text style={styles.emptyText}>
                Answers come only from the Act, with a citation you can tap to read the section.
              </Text>
              {EXAMPLES.map((e) => (
                <Pressable key={e} style={styles.example} onPress={() => ask(e)}>
                  <Text style={styles.exampleText}>{e}</Text>
                </Pressable>
              ))}
            </View>
          }
          renderItem={({ item: t }) => (
            <View style={{ gap: 8 }}>
              <View style={styles.bubble}>
                <Text style={styles.bubbleText}>{t.question}</Text>
              </View>
              {t.res && (
                <AnswerCard res={t.res} rating={t.rating} onCitation={setSection} onRate={(h) => rate(t, h)} />
              )}
              {t.error && <Text style={styles.error}>{t.error}</Text>}
              {!t.res && !t.error && (
                <View style={styles.loading}>
                  <ActivityIndicator color={colors.primary} />
                  <Text style={styles.loadingText}>Searching the Act…</Text>
                </View>
              )}
            </View>
          )}
        />

        <Text style={styles.disclaimer}>Summarises the Act. Not legal advice.</Text>
        <View style={styles.inputRow}>
          <TextInput
            style={styles.input}
            value={input}
            onChangeText={setInput}
            placeholder="Ask a question about renting…"
            multiline
            maxLength={1000}
          />
          <Pressable style={[styles.send, (busy || input.trim().length < 3) && { opacity: 0.4 }]}
                     onPress={() => ask(input)} disabled={busy} accessibilityLabel="Send">
            <Text style={styles.sendText}>↑</Text>
          </Pressable>
        </View>
      </KeyboardAvoidingView>

      <SectionSheet base={base} section={section} onClose={() => setSection(null)} />
      <SettingsSheet
        key={String(settings)}
        visible={settings}
        base={base}
        model={model}
        onClose={() => setSettings(false)}
        onSave={(b, m) => { setBase(b); setModel(m); setSettings(false); }}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: colors.bg },
  header: { flexDirection: "row", alignItems: "center", paddingHorizontal: 16, paddingVertical: 10,
            borderBottomWidth: 1, borderBottomColor: colors.border, backgroundColor: colors.card },
  title: { fontSize: 18, fontWeight: "700", color: colors.text },
  subtitle: { fontSize: 12, color: colors.muted, marginTop: 2 },
  gear: { fontSize: 24, color: colors.muted },
  list: { padding: 14, gap: 16, flexGrow: 1 },
  empty: { flex: 1, justifyContent: "center", gap: 10, paddingVertical: 30 },
  emptyTitle: { fontSize: 20, fontWeight: "700", color: colors.text },
  emptyText: { fontSize: 15, color: colors.muted, marginBottom: 8 },
  example: { backgroundColor: colors.card, borderWidth: 1, borderColor: colors.border, borderRadius: 12, padding: 12 },
  exampleText: { color: colors.primary, fontSize: 15 },
  bubble: { alignSelf: "flex-end", maxWidth: "85%", backgroundColor: colors.primary, borderRadius: 14,
            paddingHorizontal: 12, paddingVertical: 9 },
  bubbleText: { color: "#fff", fontSize: 15 },
  loading: { flexDirection: "row", alignItems: "center", gap: 8, padding: 6 },
  loadingText: { color: colors.muted },
  error: { color: colors.warn, backgroundColor: colors.warnSoft, padding: 10, borderRadius: 10 },
  disclaimer: { textAlign: "center", fontSize: 11, color: colors.muted, paddingTop: 4 },
  inputRow: { flexDirection: "row", alignItems: "flex-end", gap: 8, padding: 10 },
  input: { flex: 1, backgroundColor: colors.card, borderWidth: 1, borderColor: colors.border, borderRadius: 20,
           paddingHorizontal: 14, paddingVertical: 10, fontSize: 16, maxHeight: 120 },
  send: { width: 42, height: 42, borderRadius: 21, backgroundColor: colors.primary, alignItems: "center",
          justifyContent: "center" },
  sendText: { color: "#fff", fontSize: 20, fontWeight: "700" },
});
