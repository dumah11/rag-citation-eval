"""Download the Residential Tenancies Act 2004 (revised) section by section.

Source: Law Reform Commission Revised Acts, https://revisedacts.lawreform.ie
Licence: Open Data Licence incorporating CC BY 4.0. This is NOT the official text of the Act.

    python scripts/fetch_rta.py            # all sections
    python scripts/fetch_rta.py --limit 5  # quick test

Writes:
    data/raw/<section>.html    raw pages (kept so the parser can be checked and improved)
    data/sections.jsonl        one JSON object per section: id, title, text, url
Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://revisedacts.lawreform.ie"
FRONT = f"{BASE}/eli/2004/act/27/front/revised/en/html"
SECTION_URL = BASE + "/eli/2004/act/27/section/{sid}/revised/en/html"
SECTION_LINK = re.compile(r"/eli/2004/act/27/section/([0-9]+[A-Z]*)/revised/en/html")
HEADERS = {"User-Agent": "rag-citation-eval (educational project)"}

SKIP_SPAN_CLASSES = {"commentary-reference", "markup"}   # amendment markers like F11 and [ ]


class SectionParser(HTMLParser):
    """Pull the title and body text out of <section class="sect"> on a Revised Acts page.

    The page layout is: <section class="sect"><div class="title">..</div>
    <div class="number">12</div><p>12.-(1) ...</p>...</section>, then a separate
    <div class="annotations"> we ignore. Amendment markers sit in their own spans.
    """

    def __init__(self):
        super().__init__()
        self.title: list[str] = []
        self.body: list[str] = []
        self.in_sect = False
        self.sect_depth = 0
        self.mode = "body"          # body | title | number (number = skipped text)
        self.mode_div_depth = 0
        self.div_depth = 0
        self.skip_depth = 0         # >0 while inside a skipped span

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "") or ""
        if tag == "section":
            if "sect" in cls.split() and not self.in_sect:
                self.in_sect, self.sect_depth = True, 1
                return
            if self.in_sect:
                self.sect_depth += 1
        if not self.in_sect:
            return
        if tag == "div":
            self.div_depth += 1
            if cls in ("title", "number"):
                self.mode, self.mode_div_depth = cls, self.div_depth
            elif "annotations" in cls.split() and self.mode == "body":
                self.mode, self.mode_div_depth = "number", self.div_depth  # skip amendment history
        elif tag == "span" and (self.skip_depth or cls in SKIP_SPAN_CLASSES):
            self.skip_depth += 1
        elif tag in ("p", "br", "li", "tr") and self.mode == "body":
            self.body.append("\n")
        elif tag == "td" and self.mode == "body":
            self.body.append(" ")

    def handle_endtag(self, tag):
        if not self.in_sect:
            return
        if tag == "section":
            self.sect_depth -= 1
            if self.sect_depth == 0:
                self.in_sect = False
        elif tag == "div":
            if self.mode != "body" and self.div_depth == self.mode_div_depth:
                self.mode = "body"
            self.div_depth -= 1
        elif tag == "span" and self.skip_depth:
            self.skip_depth -= 1
        elif tag == "p" and self.mode == "body":
            self.body.append("\n")

    def handle_data(self, data):
        if not self.in_sect or self.skip_depth or self.mode == "number":
            return
        data = data.replace("\n", " ")        # line breaks inside the HTML source are not paragraphs
        (self.title if self.mode == "title" else self.body).append(data)


def _tidy(text: str) -> str:
    text = html.unescape(text).replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln and ln not in ("…", "..."))


def get(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def section_ids() -> list[str]:
    page = get(FRONT)
    seen: list[str] = []
    for sid in SECTION_LINK.findall(page):
        if sid not in seen:
            seen.append(sid)
    return seen


def parse_section(page: str, sid: str) -> dict | None:
    p = SectionParser()
    p.feed(page)
    title = _tidy("".join(p.title)).replace("\n", " ").rstrip(".").strip()
    body = _tidy("".join(p.body))
    remaining = re.sub(rf"^{re.escape(sid)}\.\s*[—–-]\s*", "", body).strip(" .…")
    if len(remaining) < 5:
        return None  # repealed section with no remaining text
    return {"id": sid, "title": title, "text": body, "url": SECTION_URL.format(sid=sid)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only fetch the first N sections")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests (be polite)")
    args = ap.parse_args()

    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ids = section_ids()
    if not ids:
        sys.exit("Could not find any section links on the front page; the site layout may have changed.")
    if args.limit:
        ids = ids[: args.limit]
    print(f"Found {len(ids)} sections", file=sys.stderr)

    sections, skipped = [], []
    for n, sid in enumerate(ids, 1):
        raw_path = raw_dir / f"{sid}.html"
        if raw_path.exists():
            page = raw_path.read_text(encoding="utf-8")
        else:
            page = get(SECTION_URL.format(sid=sid))
            raw_path.write_text(page, encoding="utf-8")
            time.sleep(args.delay)
        sec = parse_section(page, sid)
        (sections if sec else skipped).append(sec or sid)
        if n % 25 == 0:
            print(f"  {n}/{len(ids)}", file=sys.stderr)

    out = ROOT / "data" / "sections.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for s in sections:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Saved {len(sections)} sections to {out}; skipped {len(skipped)} "
          f"(repealed or unparsed): {', '.join(skipped[:30])}", file=sys.stderr)


if __name__ == "__main__":
    main()
