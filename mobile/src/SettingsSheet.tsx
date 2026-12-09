import { useState } from "react";
import { Modal, Pressable, StyleSheet, Text, TextInput, View } from "react-native";
import { api } from "./api";
import { colors } from "./theme";

export const MODELS = [
  { id: "", label: "Server default" },
  { id: "groq/openai/gpt-oss-20b", label: "gpt-oss-20b (Groq, fast)" },
  { id: "ollama_chat/llama3.2", label: "Llama 3.2 (local, slow)" },
];

type Props = {
  visible: boolean;
  base: string;
  model: string;
  onSave: (base: string, model: string) => void;
  onClose: () => void;
};

export function SettingsSheet({ visible, base, model, onSave, onClose }: Props) {
  const [url, setUrl] = useState(base);
  const [picked, setPicked] = useState(model);
  const [status, setStatus] = useState<string | null>(null);

  const test = async () => {
    setStatus("Checking…");
    try {
      const h = await api.health(url);
      setStatus(`Connected. Server model: ${h.model}, retriever: ${h.retriever}`);
    } catch (e) {
      setStatus((e as Error).message);
    }
  };

  return (
    <Modal visible={visible} animationType="slide" presentationStyle="pageSheet" onRequestClose={onClose}>
      <View style={styles.sheet}>
        <Text style={styles.title}>Settings</Text>
        <Text style={styles.label}>Server address</Text>
        <TextInput
          style={styles.input}
          value={url}
          onChangeText={setUrl}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          placeholder="http://192.168.1.20:8000"
        />
        <Pressable style={styles.secondary} onPress={test}>
          <Text style={styles.secondaryText}>Test connection</Text>
        </Pressable>
        {status && <Text style={styles.status}>{status}</Text>}

        <Text style={[styles.label, { marginTop: 22 }]}>Model</Text>
        {MODELS.map((m) => (
          <Pressable key={m.id} style={styles.option} onPress={() => setPicked(m.id)}>
            <Text style={styles.radio}>{picked === m.id ? "◉" : "○"}</Text>
            <Text style={styles.optionText}>{m.label}</Text>
          </Pressable>
        ))}

        <Pressable style={styles.primary} onPress={() => onSave(url.trim(), picked)}>
          <Text style={styles.primaryText}>Save</Text>
        </Pressable>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  sheet: { flex: 1, backgroundColor: colors.card, padding: 20 },
  title: { fontSize: 20, fontWeight: "700", color: colors.text, marginBottom: 18 },
  label: { fontSize: 13, fontWeight: "600", color: colors.muted, marginBottom: 6 },
  input: { borderWidth: 1, borderColor: colors.border, borderRadius: 10, padding: 12, fontSize: 16 },
  secondary: { marginTop: 10, alignSelf: "flex-start" },
  secondaryText: { color: colors.primary, fontWeight: "600" },
  status: { marginTop: 8, color: colors.muted },
  option: { flexDirection: "row", alignItems: "center", gap: 10, paddingVertical: 9 },
  radio: { fontSize: 18, color: colors.primary },
  optionText: { fontSize: 16, color: colors.text },
  primary: { marginTop: 28, backgroundColor: colors.primary, borderRadius: 12, padding: 14, alignItems: "center" },
  primaryText: { color: "#fff", fontWeight: "700", fontSize: 16 },
});
