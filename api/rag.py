"""Lightweight, explainable RAG chunking, concept extraction, and BM25+bigram retrieval."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import Iterable

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "like", "may", "me", "more", "most", "my", "no", "not",
    "of", "on", "one", "only", "or", "other", "our", "out", "over", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "up", "use", "used", "using", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "why", "will", "with", "would", "you",
    "your",
}


@dataclass
class Chunk:
    id: str
    section: str
    text: str
    tokens: list[str] = field(default_factory=list)
    bigrams: set[str] = field(default_factory=set)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "section": self.section,
            "text": self.text,
        }


def _normalize_token(word: str) -> str:
    """Light inflection normalization so human phrasing ('committing', 'followers') matches notes."""
    if len(word) > 5 and word.endswith("ing"):
        stem = word[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(word) > 4 and word.endswith("ed"):
        stem = word[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and not word.endswith(("ses", "xes", "zes")):
        return word[:-1]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return [_normalize_token(w) for w in words if len(w) > 1 and w not in STOPWORDS]


def make_bigrams(tokens: list[str]) -> set[str]:
    if len(tokens) < 2:
        return set()
    return {f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)}


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    """Extract UTF-8 text from .md/.txt or PDF uploads."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF parsing requires pypdf installed on the server.") from exc

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                pages.append(f"## Page {idx}\n{content}")
        text = "\n\n".join(pages).strip()
        if not text:
            raise ValueError("Could not extract readable text from that PDF (it may be a scanned image).")
        return text

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")
    return text.strip()


def chunk_study_notes(notes_text: str, max_chars: int = 560) -> list[Chunk]:
    """Split study notes into heading-aware, citeable chunks [S1], [S2], ..."""
    lines = notes_text.replace("\r\n", "\n").split("\n")
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        heading_match = re.match(r"^#{1,4}\s+(.+)$", stripped)
        if heading_match:
            if buffer and "\n".join(buffer).strip():
                sections.append((current_heading, buffer))
            current_heading = re.sub(r"^\d+[\.\)]\s*", "", heading_match.group(1)).strip()
            buffer = []
        else:
            buffer.append(line)

    if buffer and "\n".join(buffer).strip():
        sections.append((current_heading, buffer))

    chunks: list[Chunk] = []
    idx = 1

    for section_title, sec_lines in sections:
        paragraphs = [p.strip() for p in "\n".join(sec_lines).split("\n\n") if p.strip()]
        current_piece = ""
        for para in paragraphs:
            candidate = f"{current_piece}\n\n{para}".strip() if current_piece else para
            if len(candidate) <= max_chars:
                current_piece = candidate
            else:
                if current_piece:
                    toks = tokenize(f"{section_title} {current_piece}")
                    chunks.append(
                        Chunk(
                            id=f"S{idx}",
                            section=section_title,
                            text=current_piece,
                            tokens=toks,
                            bigrams=make_bigrams(toks),
                        )
                    )
                    idx += 1
                    current_piece = para
                else:
                    # Single long paragraph: split by sentences cleanly
                    sentences = re.split(r"(?<=[.!?])\s+", para)
                    sent_buf = ""
                    for sent in sentences:
                        if len(sent_buf) + len(sent) + 1 <= max_chars:
                            sent_buf = f"{sent_buf} {sent}".strip()
                        else:
                            if sent_buf:
                                toks = tokenize(f"{section_title} {sent_buf}")
                                chunks.append(
                                    Chunk(
                                        id=f"S{idx}",
                                        section=section_title,
                                        text=sent_buf,
                                        tokens=toks,
                                        bigrams=make_bigrams(toks),
                                    )
                                )
                                idx += 1
                            sent_buf = sent
                    current_piece = sent_buf

        if current_piece:
            toks = tokenize(f"{section_title} {current_piece}")
            chunks.append(
                Chunk(
                    id=f"S{idx}",
                    section=section_title,
                    text=current_piece,
                    tokens=toks,
                    bigrams=make_bigrams(toks),
                )
            )
            idx += 1

    return chunks


def retrieve_relevant_chunks(
    query: str,
    chunks: Iterable[Chunk],
    top_k: int = 4,
) -> list[dict]:
    """Rank chunks using BM25 + bigram phrase bonus + section-title match."""
    chunk_list = list(chunks)
    if not chunk_list:
        return []

    query_tokens = tokenize(query)
    query_bigrams = make_bigrams(query_tokens)
    if not query_tokens:
        return [
            {**c.to_dict(), "score": 0.5, "matched_terms": []}
            for c in chunk_list[:top_k]
        ]

    doc_count = len(chunk_list)
    avg_dl = sum(max(len(c.tokens), 1) for c in chunk_list) / doc_count
    df: dict[str, int] = {}
    for c in chunk_list:
        for t in set(c.tokens):
            df[t] = df.get(t, 0) + 1

    k1 = 1.4
    b = 0.75
    scored: list[dict] = []

    for c in chunk_list:
        tf: dict[str, int] = {}
        for t in c.tokens:
            tf[t] = tf.get(t, 0) + 1

        dl = max(len(c.tokens), 1)
        bm25 = 0.0
        matched_terms: list[str] = []

        for qt in set(query_tokens):
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            matched_terms.append(qt)
            doc_freq = df.get(qt, 0)
            idf = math.log(1 + (doc_count - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1 - b + b * (dl / avg_dl))
            bm25 += idf * ((freq * (k1 + 1)) / denom)

        bigram_overlap = len(query_bigrams & c.bigrams)
        section_tokens = set(tokenize(c.section))
        section_overlap = len(set(query_tokens) & section_tokens)

        total_score = bm25 + (1.15 * bigram_overlap) + (0.65 * section_overlap)
        scored.append(
            {
                "id": c.id,
                "section": c.section,
                "text": c.text,
                "score": round(total_score, 3),
                "matched_terms": sorted(matched_terms)[:8],
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    # Ensure at least top_k chunks are returned so coach always has grounded context
    top = [item for item in scored if item["score"] > 0][:top_k]
    if len(top) < min(2, len(scored)):
        existing_ids = {item["id"] for item in top}
        for item in scored:
            if item["id"] not in existing_ids:
                top.append(item)
            if len(top) >= min(top_k, len(scored)):
                break
    return top


def extract_concepts_fallback(chunks: list[Chunk], max_concepts: int = 5) -> list[dict]:
    """Deterministic fallback concept map derived from study sections."""
    seen_sections: list[tuple[str, Chunk]] = []
    seen_names: set[str] = set()
    for c in chunks:
        sec = c.section.strip()
        if sec.lower() == "overview" and len(chunks) > 1:
            continue
        key = sec.lower()
        if key not in seen_names:
            seen_names.add(key)
            seen_sections.append((sec, c))

    if not seen_sections:
        seen_sections = [(c.section, c) for c in chunks[:max_concepts]]

    concepts = []
    for idx, (sec, chunk) in enumerate(seen_sections[:max_concepts], start=1):
        slug = re.sub(r"[^a-z0-9]+", "-", sec.lower()).strip("-") or f"concept-{idx}"
        first_sentence = re.split(r"(?<=[.!?])\s+", chunk.text.strip())[0]
        concepts.append(
            {
                "id": slug,
                "title": sec,
                "summary": first_sentence[:140],
                "source_id": chunk.id,
                "status": "untouched",
                "confidence": 0,
                "note": "Not explained yet — teach this in your own words.",
            }
        )
    return concepts
