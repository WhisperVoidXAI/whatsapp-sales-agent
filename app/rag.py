"""Knowledge base: markdown chunking + BM25 retrieval with Arabic normalization.

Dependency-free on purpose: works offline, fast to index, and every answer
carries a citation (file + section) the UI can show.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "with", "do", "does", "you",
    "your", "we", "our", "it", "my", "i", "can", "what", "how",
    "في", "من", "على", "الى", "عن", "ما", "هل", "او", "و", "مع", "هذا", "هذه", "التي", "الذي", "كيف", "انا",
}


def normalize(text: str) -> str:
    text = _TASHKEEL.sub("", text.lower())
    text = re.sub("[إأآا]", "ا", text)
    return text.replace("ة", "ه").replace("ى", "ي")


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(normalize(text)):
        if tok in _STOP or len(tok) < 2:
            continue
        if len(tok) > 4 and tok.startswith("ال"):
            tok = tok[2:]  # light Arabic stemming: drop the definite article
        elif tok.isascii() and len(tok) > 4:
            for suffix in ("ing", "ed", "es", "s"):  # light English stemming
                if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
                    tok = tok[: -len(suffix)]
                    break
        out.append(tok)
    return out


@dataclass
class Chunk:
    source: str
    section: str
    text: str


def chunk_markdown(source: str, text: str, max_chars: int = 700) -> list[Chunk]:
    chunks: list[Chunk] = []
    section, buf = source, []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            for i in range(0, len(body), max_chars):
                chunks.append(Chunk(source, section, body[i : i + max_chars]))
        buf.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            section = line.lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    return chunks


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.section + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_dir(cls, directory: Path) -> "KnowledgeBase":
        chunks: list[Chunk] = []
        for path in sorted(directory.glob("*.md")):
            chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
        return cls(chunks)

    def search(self, query: str, k: int = 4) -> list[dict]:
        terms = tokenize(query)
        scored = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for t in terms:
                f = doc.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avgdl or 1))
                score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [
            {"source": self.chunks[i].source, "section": self.chunks[i].section,
             "text": self.chunks[i].text, "score": round(s, 3)}
            for s, i in scored[:k]
        ]
