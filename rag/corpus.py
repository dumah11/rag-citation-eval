"""Load the downloaded Act and split it into retrievable chunks.

A chunk is one subsection, or several short subsections merged together, so each piece of
text the model sees maps back to a real section it can cite as [s.12] or [s.12(3)].
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "sections.jsonl"

MAX_CHARS = 1500          # merge subsections until a chunk would pass this size
SPLIT_CHARS = 2500        # a single subsection longer than this is split by paragraph
SUBSECTION_START = re.compile(r"^\((\d+[A-Z]*)\)\s")


@dataclass
class Chunk:
    section: str          # "12"
    label: str            # "12(1)-(3)" - shown to the model; the model cites by section
    title: str            # "Obligations of landlords"
    text: str

    @property
    def source_line(self) -> str:
        return f"[s.{self.label}] Section {self.section}, {self.title}:\n{self.text}"


def load_sections(path: Path = DEFAULT_CORPUS) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/fetch_rta.py")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _subsections(section: dict) -> list[tuple[str, str]]:
    """Split a section's text into (subsection number, text) pieces."""
    text = re.sub(rf"^{re.escape(section['id'])}\.\s*[—–-]\s*", "", section["text"])
    pieces: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        m = SUBSECTION_START.match(line)
        if m or not pieces:
            pieces.append((m.group(1) if m else "", [line]))
        else:
            pieces[-1][1].append(line)
    return [(num, "\n".join(lines)) for num, lines in pieces]


def chunk_section(section: dict) -> list[Chunk]:
    sid, title = section["id"], section.get("title", "")
    chunks: list[Chunk] = []
    buf_nums: list[str] = []
    buf_text: list[str] = []

    def flush():
        if not buf_text:
            return
        nums = [n for n in buf_nums if n]
        label = sid if not nums else (f"{sid}({nums[0]})" if len(nums) == 1 else f"{sid}({nums[0]})-({nums[-1]})")
        chunks.append(Chunk(sid, label, title, "\n".join(buf_text)))
        buf_nums.clear()
        buf_text.clear()

    for num, text in _subsections(section):
        if len(text) > SPLIT_CHARS:  # very long subsection: split by paragraph lines
            flush()
            part: list[str] = []
            for line in text.splitlines():
                if part and sum(map(len, part)) + len(line) > MAX_CHARS:
                    chunks.append(Chunk(sid, f"{sid}({num})" if num else sid, title, "\n".join(part)))
                    part = []
                part.append(line)
            if part:
                chunks.append(Chunk(sid, f"{sid}({num})" if num else sid, title, "\n".join(part)))
            continue
        if buf_text and sum(map(len, buf_text)) + len(text) > MAX_CHARS:
            flush()
        buf_nums.append(num)
        buf_text.append(text)
    flush()
    return chunks


def load_chunks(path: Path = DEFAULT_CORPUS) -> list[Chunk]:
    return [c for s in load_sections(path) for c in chunk_section(s)]
