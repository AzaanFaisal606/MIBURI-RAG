#!/usr/bin/env python
"""BM25 retrieval over the PDFs in `Corpus/` (or `MIBURI_CORPUS_DIR`).

Deliberately lexical: no embeddings, no vector store, no index server. For a
handful of papers BM25 is fast, deterministic and needs nothing running, which
is what makes it a good instrument for testing the RAG plumbing -- when a reply
is wrong you are debugging one thing, not two.

Two ways in, matching the two backend forms MIBURI RAG accepts:

    MIBURI_RAG_BACKEND=python:miburi.rag.backends.bm25:retrieve
    MIBURI_RAG_BACKEND="cmd:/path/to/python -m miburi.rag.backends.bm25"

Standalone, from the repo root:
    python -m miburi.rag.backends.bm25 "what is the gesture codec"
    echo "what is the gesture codec" | python -m miburi.rag.backends.bm25
    python -m miburi.rag.backends.bm25 --rebuild    # re-extract, ignoring the cache
"""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

# Default: Corpus/ at the repo root (this file is miburi/rag/backends/bm25.py).
CORPUS_DIR = Path(os.environ.get("MIBURI_CORPUS_DIR") or Path(__file__).resolve().parents[3] / "Corpus")
CACHE = CORPUS_DIR / ".bm25_cache.json"

# Passage size is a retrieval-quality knob, not a formatting one. Too small and
# a passage lacks the context to answer; too large and BM25's length
# normalisation buries the match. ~900 chars is roughly a paragraph or two.
CHUNK_CHARS = 900
CHUNK_OVERLAP = 200

# What gets handed back to the model. MoshiRAG speaks the reference aloud, so
# this is a budget on how much it can work into a reply, not on context length.
MAX_REFERENCE_CHARS = 1200
TOP_K = 3

# BM25 free parameters, standard Okapi values.
K1 = 1.5
B = 0.75

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
    "have", "he", "her", "his", "how", "i", "in", "is", "it", "its", "of", "on",
    "or", "she", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your", "do", "does", "did", "can", "could",
    "would", "should", "about", "into", "than", "so", "if", "not", "no", "me",
    "my", "our", "us", "am", "been", "being", "just", "like", "tell", "know",
}

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower())
            if t not in STOPWORDS and len(t) > 1]


def _clean(text: str) -> str:
    """Undo the worst of PDF text flow: hyphen breaks and hard-wrapped lines."""
    text = re.sub(r"-\n(?=[a-z])", "", text)      # re-join hyphenated line breaks
    text = re.sub(r"(?<![\n.])\n(?![\n])", " ", text)  # unwrap inside paragraphs
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(pdf: Path) -> str:
    import pymupdf
    doc = pymupdf.open(pdf)
    try:
        return _clean("\n".join(page.get_text() for page in doc))
    finally:
        doc.close()


def chunk(text: str, source: str) -> list[dict]:
    out, start = [], 0
    while start < len(text):
        end = start + CHUNK_CHARS
        piece = text[start:end]
        # Prefer to break on a sentence end so a passage does not start
        # mid-clause, which reads badly when spoken back.
        if end < len(text):
            cut = max(piece.rfind(". "), piece.rfind(".\n"))
            if cut > CHUNK_CHARS // 2:
                piece, end = piece[:cut + 1], start + cut + 1
        piece = piece.strip()
        if len(piece) > 100:
            out.append({"text": piece, "source": source})
        if end >= len(text):
            break
        # Step back by the overlap so a fact straddling a cut appears whole in
        # one of the two passages; always advance, however short the cut.
        start = max(end - CHUNK_OVERLAP, start + 1)
    return out


def corpus_fingerprint(pdfs: list[Path]) -> str:
    h = hashlib.sha256()
    for p in pdfs:
        h.update(p.name.encode())
        h.update(str(p.stat().st_size).encode())
        h.update(str(int(p.stat().st_mtime)).encode())
    return h.hexdigest()[:16]


def build(rebuild: bool = False) -> list[dict]:
    pdfs = sorted(CORPUS_DIR.glob("*.pdf"))
    if not pdfs:
        return []

    fingerprint = corpus_fingerprint(pdfs)
    if CACHE.exists() and not rebuild:
        try:
            cached = json.loads(CACHE.read_text())
            if cached.get("fingerprint") == fingerprint:
                return cached["chunks"]
        except Exception:
            pass  # a corrupt cache is not worth failing over; just rebuild

    # The folder holds byte-identical copies under different names; indexing
    # both would let one document win the top-k twice with the same passage.
    seen: dict[str, str] = {}
    chunks: list[dict] = []
    for pdf in pdfs:
        digest = hashlib.md5(pdf.read_bytes()).hexdigest()
        if digest in seen:
            print(f"skipping {pdf.name}: identical to {seen[digest]}", file=sys.stderr)
            continue
        seen[digest] = pdf.name
        chunks.extend(chunk(extract(pdf), pdf.name))

    CACHE.write_text(json.dumps({"fingerprint": fingerprint, "chunks": chunks}))
    print(f"indexed {len(chunks)} passages from {len(seen)} documents", file=sys.stderr)
    return chunks


class BM25:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.docs = [tokenize(c["text"]) for c in chunks]
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.freqs = [Counter(d) for d in self.docs]

        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        # Okapi IDF with the +0.5 smoothing, floored so that a term appearing in
        # nearly every passage cannot contribute a negative score.
        self.idf = {t: max(math.log((n - c + 0.5) / (c + 0.5) + 1.0), 0.0)
                    for t, c in df.items()}

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[float, dict]]:
        terms = tokenize(query)
        if not terms or not self.docs:
            return []
        scored = []
        for i, freq in enumerate(self.freqs):
            norm = K1 * (1 - B + B * self.lengths[i] / self.avg_len) if self.avg_len else K1
            score = sum(self.idf.get(t, 0.0) * (f * (K1 + 1)) / (f + norm)
                        for t in terms if (f := freq.get(t, 0)))
            if score > 0:
                scored.append((score, self.chunks[i]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]


_INDEX: BM25 | None = None


def get_index(rebuild: bool = False) -> BM25:
    global _INDEX
    if _INDEX is None or rebuild:
        _INDEX = BM25(build(rebuild))
    return _INDEX


def retrieve(query: str) -> str | None:
    """Entry point for the `python:` backend. Query in, reference text out."""
    hits = get_index().search(query)
    if not hits:
        return None

    parts, total = [], 0
    for _score, hit in hits:
        text = hit["text"]
        if total + len(text) > MAX_REFERENCE_CHARS:
            room = MAX_REFERENCE_CHARS - total
            if room < 200:
                break
            text = text[:room].rsplit(" ", 1)[0]
        parts.append(text)
        total += len(text)
    return "\n\n".join(parts) if parts else None


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--rebuild"]
    rebuild = "--rebuild" in sys.argv
    if rebuild:
        get_index(rebuild=True)
        if not args:
            return 0

    query = " ".join(args) if args else sys.stdin.read()
    query = query.strip()
    if not query:
        print("no query given", file=sys.stderr)
        return 1

    hits = get_index().search(query)
    if not hits:
        print(f"no match for {query!r}", file=sys.stderr)
        return 0
    for score, hit in hits:
        print(f"[{hit['source']} score={score:.1f}]", file=sys.stderr)
    print(retrieve(query) or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())