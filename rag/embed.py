"""Embedding-based (dense) retrieval and hybrid BM25 + embeddings retrieval.

Embeddings come from any LiteLLM embedding model; the default is nomic-embed-text running
locally in Ollama (free, no rate limits):

    ollama pull nomic-embed-text

Chunk embeddings are cached in data/embeddings/ so the Act is only embedded once.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .corpus import Chunk
from .retrieve import BM25

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "embeddings"
DEFAULT_EMBED_MODEL = "ollama/nomic-embed-text"

# nomic-embed-text is trained with task prefixes; without them retrieval quality drops.
PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}


def _prefixes(model: str) -> tuple[str, str]:
    for name, p in PREFIXES.items():
        if name in model:
            return p
    return "", ""


def embed(texts: list[str], model: str, batch: int = 32) -> list[list[float]]:
    import litellm  # imported lazily so BM25-only runs need nothing extra
    litellm.suppress_debug_info = True
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        resp = litellm.embedding(model=model, input=texts[i:i + batch])
        data = resp["data"] if isinstance(resp, dict) else resp.data
        out.extend(d["embedding"] if isinstance(d, dict) else d.embedding for d in data)
    return out


def _normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def chunk_document(c: Chunk) -> str:
    return f"Section {c.section}, {c.title}: {c.text}"


class DenseIndex:
    """Cosine similarity between the question's embedding and each chunk's embedding."""

    def __init__(self, chunks: list[Chunk], model: str = DEFAULT_EMBED_MODEL):
        self.chunks, self.model = chunks, model
        self.q_prefix, d_prefix = _prefixes(model)
        docs = [d_prefix + chunk_document(c) for c in chunks]
        key = hashlib.sha256(("\n\x00".join(docs) + model).encode()).hexdigest()[:16]
        cache = CACHE_DIR / f"{model.replace('/', '__')}__{key}.json"
        if cache.exists():
            vectors = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print(f"Embedding {len(docs)} chunks with {model} (cached afterwards)...")
            vectors = embed(docs, model)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(vectors), encoding="utf-8")
        self.vectors = [_normalise(v) for v in vectors]

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = _normalise(embed([self.q_prefix + query], self.model)[0])
        scored = [(c, sum(a * b for a, b in zip(q, v))) for c, v in zip(self.chunks, self.vectors)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


class HybridIndex:
    """Reciprocal Rank Fusion of BM25 and dense results: score = sum of 1 / (60 + rank).

    BM25 is good at exact terms ("Part 4", "section 19B"); embeddings match meaning
    ("inspect" vs "inspecting", "how much deposit" vs "security deposit limit").
    RRF combines ranks rather than raw scores, which live on different scales.
    """

    def __init__(self, chunks: list[Chunk], model: str = DEFAULT_EMBED_MODEL,
                 depth: int = 30, rrf_k: int = 60):
        self.bm25 = BM25(chunks)
        self.dense = DenseIndex(chunks, model)
        self.depth, self.rrf_k = depth, rrf_k

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        scores: dict[int, float] = {}
        chunk_by_id: dict[int, Chunk] = {}
        for results in (self.bm25.search(query, self.depth), self.dense.search(query, self.depth)):
            for rank, (c, _) in enumerate(results, start=1):
                scores[id(c)] = scores.get(id(c), 0.0) + 1.0 / (self.rrf_k + rank)
                chunk_by_id[id(c)] = c
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(chunk_by_id[i], scores[i]) for i in best]


def build_index(kind: str, chunks: list[Chunk], embed_model: str = DEFAULT_EMBED_MODEL):
    if kind == "bm25":
        return BM25(chunks)
    if kind == "dense":
        return DenseIndex(chunks, embed_model)
    if kind == "hybrid":
        return HybridIndex(chunks, embed_model)
    raise ValueError(f"Unknown retriever {kind!r} (bm25, dense, hybrid)")
