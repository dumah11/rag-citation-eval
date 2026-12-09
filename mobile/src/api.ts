// Typed client for the FastAPI service in ../service/app.py

export type AskResponse = {
  trace_id: string;
  answer: string;
  cited_sections: string[];
  refused: boolean;
  flags: string[];
  retrieved_sections: string[];
  latency_ms: number;
  disclaimer: string;
};

export type Section = { id: string; title: string; text: string };
export type Health = { status: string; model: string; retriever: string; k: number };

export class ApiError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(base: string, path: string, init?: RequestInit, timeoutMs = 120_000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${base.replace(/\/$/, "")}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
    if (!res.ok) {
      if (res.status === 429) throw new ApiError("The model is busy (rate limited). Try again in a minute.", 429);
      if (res.status === 404) throw new ApiError("Not found.", 404);
      throw new ApiError(`The server returned an error (${res.status}).`, res.status);
    }
    return (await res.json()) as T;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if ((e as Error).name === "AbortError") throw new ApiError("The request timed out.");
    throw new ApiError(`Can't reach the server at ${base}. Is it running, and is your phone on the same Wi-Fi?`);
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  health: (base: string) => request<Health>(base, "/health", undefined, 5_000),
  ask: (base: string, question: string, model?: string) =>
    request<AskResponse>(base, "/ask", { method: "POST", body: JSON.stringify({ question, model: model || undefined }) }),
  section: (base: string, id: string) => request<Section>(base, `/sections/${encodeURIComponent(id)}`),
  feedback: (base: string, trace_id: string, helpful: boolean) =>
    request<{ ok: boolean }>(base, "/feedback", { method: "POST", body: JSON.stringify({ trace_id, helpful }) }),
};

// Split an answer into plain text and citation pieces, e.g. "... notice [s.66(1)]." ->
// [{text: "... notice "}, {text: "[s.66(1)]", section: "66"}, {text: "."}]
export type Piece = { text: string; section?: string };

export function splitCitations(answer: string): Piece[] {
  const pieces: Piece[] = [];
  const re = /\[([^\]]*?s\.\s*(\d+[A-Z]*)[^\]]*)\]/gi;
  let last = 0;
  for (let m = re.exec(answer); m; m = re.exec(answer)) {
    if (m.index > last) pieces.push({ text: answer.slice(last, m.index) });
    pieces.push({ text: m[0], section: m[2].toUpperCase() });
    last = m.index + m[0].length;
  }
  if (last < answer.length) pieces.push({ text: answer.slice(last) });
  return pieces;
}

export const FLAG_LABELS: Record<string, string> = {
  invalid_citation: "Cites a section it wasn't given",
  uncited_answer: "No citation, so check before relying on it",
  bad_format: "Citation not in the standard format",
  low_retrieval: "Weak match in the Act",
};
