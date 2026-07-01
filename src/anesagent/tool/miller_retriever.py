"""Local Miller anesthesia PDF retrieval utilities.

The index stores short page-level summaries/snippets for local evidence
alignment. It intentionally avoids returning long textbook excerpts.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import joblib
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:  # pragma: no cover
    joblib = None  # type: ignore
    cosine_similarity = None  # type: ignore


def _clean_text(text: str) -> str:
    return " ".join(str(text or "").replace("\x00", " ").split())


def build_query_from_context(fused: Dict[str, Any], dispatch: Dict[str, Any]) -> str:
    context = fused.get("structured_multimodal_context", {})
    vitals = context.get("vitals", {}) if isinstance(context, dict) else {}
    alarm_tags = context.get("alarm_tags", []) if isinstance(context, dict) else []
    waveform_flags = context.get("waveform_flags", []) if isinstance(context, dict) else []
    risk_flags = context.get("risk_flags", []) if isinstance(context, dict) else []
    parts = [
        "Miller anesthesia perioperative crisis monitoring",
        f"primary event {fused.get('primary_event', '')}",
        f"severity {fused.get('severity', '')}",
        f"dispatch {dispatch.get('dispatch_level', '')}",
        f"HR {vitals.get('HR_bpm')}",
        f"MAP {vitals.get('MAP_mmhg')}",
        f"SBP {vitals.get('SBP_mmhg')}",
        f"SpO2 {vitals.get('SpO2_pct')}",
        f"EtCO2 {vitals.get('EtCO2_mmhg')}",
        f"BIS {vitals.get('BIS')}",
        " ".join([str(x) for x in alarm_tags]),
        " ".join([str(x) for x in waveform_flags]),
        " ".join([str(x) for x in risk_flags]),
    ]
    return _clean_text(" ".join(parts))


@lru_cache(maxsize=4)
def load_miller_corpus(path: str) -> Dict[int, Dict[str, Any]]:
    """Load page-level Miller corpus text for short quote enrichment.

    The runtime never returns long textbook text. It keeps page text local and
    exposes at most a short quote through ``_quote_from_corpus``.
    """
    corpus_path = Path(path)
    if not corpus_path.exists():
        return {}
    pages: Dict[int, Dict[str, Any]] = {}
    with corpus_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                pdf_page = int(row.get("pdf_page") or row.get("page") or -1)
            except (TypeError, ValueError):
                continue
            if pdf_page < 0:
                continue
            current = pages.setdefault(
                pdf_page,
                {
                    "pdf_page": pdf_page,
                    "page": row.get("page"),
                    "page_label": row.get("page_label"),
                    "chapter": row.get("chapter", ""),
                    "section": row.get("section", ""),
                    "display_locator": row.get("display_locator", ""),
                    "texts": [],
                },
            )
            text = str(row.get("text", "") or "")
            if text:
                current["texts"].append(text)
            for key in ("chapter", "section", "display_locator", "page_label"):
                if row.get(key) and not current.get(key):
                    current[key] = row.get(key)
    return pages


def _default_corpus_path(index_path: Path) -> Path:
    same_dir = index_path.with_name("Miller_corpus.jsonl")
    if same_dir.exists():
        return same_dir
    parent_dir = index_path.parent.parent / "Miller_corpus.jsonl"
    if parent_dir.exists():
        return parent_dir
    return same_dir


def load_miller_index(path: str, corpus_path: Optional[str] = None) -> Dict[str, Any]:
    if joblib is None:
        raise RuntimeError("joblib and scikit-learn are required for Miller retrieval")
    resolved = Path(path)
    index = joblib.load(str(resolved))
    candidate = Path(corpus_path) if corpus_path else _default_corpus_path(resolved)
    index["_corpus_path"] = str(candidate)
    index["_corpus_by_pdf_page"] = load_miller_corpus(str(candidate))
    return index


def _strip_corpus_header(text: str) -> str:
    return re.sub(r"^\[书籍:[^\n]*\]\s*", "", str(text or "").strip())


def _quote_from_corpus(index: Dict[str, Any], chunk: Dict[str, Any], max_words: int = 25) -> str:
    corpus = index.get("_corpus_by_pdf_page") or {}
    try:
        pdf_page = int(chunk.get("pdf_page") or chunk.get("page") or -1)
    except (TypeError, ValueError):
        return ""
    page = corpus.get(pdf_page)
    if not page:
        return ""
    page_text = _strip_corpus_header(" ".join(page.get("texts", [])))
    words = _clean_text(page_text).split()
    if not words:
        return ""
    try:
        start = max(0, int(chunk.get("word_start") or 0))
    except (TypeError, ValueError):
        start = 0
    if start >= len(words):
        start = 0
    quote = " ".join(words[start : start + max_words]).strip()
    return quote


def _corpus_locator(index: Dict[str, Any], chunk: Dict[str, Any]) -> Dict[str, Any]:
    corpus = index.get("_corpus_by_pdf_page") or {}
    try:
        pdf_page = int(chunk.get("pdf_page") or chunk.get("page") or -1)
    except (TypeError, ValueError):
        return {}
    page = corpus.get(pdf_page) or {}
    return {
        "corpus_path": index.get("_corpus_path", ""),
        "corpus_display_locator": page.get("display_locator", ""),
        "corpus_chapter": page.get("chapter", ""),
        "corpus_section": page.get("section", ""),
        "corpus_page_label": page.get("page_label", ""),
    }


def retrieve_miller_evidence(index: Dict[str, Any], query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if cosine_similarity is None:
        raise RuntimeError("scikit-learn is required for Miller retrieval")
    vectorizer = index["vectorizer"]
    matrix = index["matrix"]
    chunks = index["chunks"]
    q = vectorizer.transform([query])
    scores = cosine_similarity(q, matrix)[0]
    ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)[: max(1, int(top_k))]
    evidence: List[Dict[str, Any]] = []
    for idx, score in ranked:
        chunk = chunks[int(idx)]
        corpus_meta = _corpus_locator(index, chunk)
        source_quote = (
            chunk.get("source_quote")
            or chunk.get("snippet")
            or chunk.get("excerpt")
            or _quote_from_corpus(index, chunk)
        )
        evidence.append(
            {
                "source": chunk.get("source", "Miller's Anesthesia"),
                "page": chunk.get("page"),
                "pdf_page": chunk.get("pdf_page", chunk.get("page")),
                "printed_page_candidate": chunk.get("printed_page_candidate"),
                "chapter_title": chunk.get("chapter_title", ""),
                "section_title": chunk.get("section_title", ""),
                "toc_path": chunk.get("toc_path", []),
                "word_start": chunk.get("word_start"),
                "word_end": chunk.get("word_end"),
                "page_locator_text": chunk.get("page_locator_text", ""),
                "chunk_id": chunk.get("chunk_id"),
                "score": round(float(score), 4),
                "matched_topic": query[:180],
                "evidence_summary": chunk.get("summary", ""),
                "source_quote": source_quote,
                "quote_source": "Miller_corpus.jsonl" if source_quote and not (chunk.get("source_quote") or chunk.get("snippet") or chunk.get("excerpt")) else "index",
                "text_policy": "short quote <=25 words from local Miller corpus or index snippet; no long textbook excerpt returned",
                **corpus_meta,
                "used_for": [
                    "theoretical_basis",
                    "knowledge_alignment",
                    "perioperative_event_support",
                ],
            }
        )
    return evidence


def find_default_miller_pdf() -> str:
    candidates = list(Path("knowledge").glob("*.pdf"))
    if candidates:
        return str(candidates[0])
    return "knowledge/Miller_Anesthesia.pdf"

def _read_rule_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gbk", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="ignore")


def retrieve_rule_evidence(rules_dir: str, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Reuse local YAML rule files as lightweight knowledge evidence.

    This is not a vector database. It is a deterministic fallback that scores
    rule files by lexical overlap with the case query and returns metadata only.
    """
    root = Path(rules_dir)
    if not root.exists():
        return []
    query_terms = {t.lower() for t in _clean_text(query).split() if len(t) >= 3}
    scored: List[tuple[float, Path, List[str]]] = []
    for path in root.glob("*.yaml"):
        text = _clean_text(_read_rule_file(path))
        lowered = text.lower()
        hits = sorted([term for term in query_terms if term in lowered])[:12]
        score = len(hits) / max(1, len(query_terms))
        if hits or "miller" in path.name.lower():
            scored.append((score, path, hits))
    scored.sort(key=lambda item: item[0], reverse=True)
    evidence: List[Dict[str, Any]] = []
    for score, path, hits in scored[: max(1, int(top_k))]:
        evidence.append(
            {
                "source": str(path),
                "source_type": "local_yaml_rule_knowledge",
                "score": round(float(score), 4),
                "matched_terms": hits,
                "evidence_summary": "Local Miller/support rule file matched the case query; use as rule-level knowledge alignment.",
                "text_policy": "rule metadata only; no long source excerpt returned",
                "used_for": [
                    "theoretical_basis",
                    "knowledge_alignment",
                    "safety_rule_support",
                ],
            }
        )
    return evidence


