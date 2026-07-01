"""Hybrid RAG tools for Miller's Anesthesia.

The implementation keeps the textbook retrieval stack local and lightweight:
PDF text is chunked once into a gzipped JSON index, then query-time retrieval
combines BM25 keyword ranking with either OpenAI-compatible embeddings or a
hashed n-gram fallback ranking.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


try:
    from anesagent.tools._decorators import tool  # type: ignore
except Exception:  # pragma: no cover - optional external tool decorator
    def tool(func):
        return func


MILLER_PDF_PATH = Path(
    "/Users/huangziwei/Documents/Anethesia/doc/"
    "Miller's Anesthesia, 2-Volume Set 10th Edition -- Michael A_ ....pdf"
)
_REPO_ROOT = Path(__file__).resolve().parents[3]
MILLER_INDEX_PATH = _REPO_ROOT / "data" / "indexes" / "miller_anesthesia_hybrid_index.json.gz"
MILLER_EMBEDDING_CACHE_PATH = _REPO_ROOT / "data" / "indexes" / "miller_anesthesia_embeddings.jsonl"
DEFAULT_EMBEDDING_BASE_URL = "https://api2.aigcbest.top/v1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-']{1,}|[0-9]+(?:\.[0-9]+)?")
_STOPWORDS = {
    "about",
    "after",
    "also",
    "among",
    "and",
    "are",
    "because",
    "been",
    "between",
    "both",
    "but",
    "can",
    "chapter",
    "could",
    "during",
    "each",
    "for",
    "from",
    "has",
    "have",
    "into",
    "may",
    "more",
    "most",
    "not",
    "of",
    "or",
    "other",
    "patients",
    "section",
    "such",
    "than",
    "that",
    "the",
    "their",
    "these",
    "this",
    "those",
    "to",
    "used",
    "using",
    "was",
    "were",
    "when",
    "which",
    "with",
    "within",
    "without",
}
_QUERY_EXPANSIONS = {
    "hypotension": ["low blood pressure", "decreased arterial blood pressure"],
    "hypertension": ["high blood pressure", "increased arterial blood pressure"],
    "mac": ["minimum alveolar concentration"],
    "mh": ["malignant hyperthermia"],
    "nmb": ["neuromuscular blockade", "neuromuscular blocking"],
    "ol v": ["one lung ventilation"],
    "olv": ["one lung ventilation", "one-lung ventilation"],
    "pnb": ["peripheral nerve block"],
    "ponv": ["postoperative nausea vomiting"],
    "rsi": ["rapid sequence induction"],
    "toxicity": ["toxic reaction", "adverse effects"],
}
_MILLER_INDEX_CACHE: dict[str, Any] | None = None


@dataclass(frozen=True)
class _ScoredChunk:
    index: int
    score: float


def _tokenize(text: str) -> list[str]:
    return [
        token.strip("-'").lower()
        for token in _WORD_RE.findall(text)
        if len(token.strip("-'")) > 1 and token.lower() not in _STOPWORDS
    ]


def _expand_query(query: str) -> str:
    lowered = query.lower()
    additions: list[str] = []
    for trigger, expansions in _QUERY_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(trigger)}\b", lowered):
            additions.extend(expansions)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


def _char_ngrams(text: str, n_values: tuple[int, ...] = (3, 4, 5)) -> list[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    grams: list[str] = []
    for token in normalized.split():
        if len(token) < 3:
            continue
        padded = f" {token} "
        for n in n_values:
            if len(padded) >= n:
                grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


def _hash_feature(feature: str, buckets: int) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % buckets


def _hashed_vector(text: str, buckets: int = 2048) -> dict[str, float]:
    counts: Counter[int] = Counter()
    for token in _tokenize(text):
        counts[_hash_feature(f"w:{token}", buckets)] += 1
    for gram in _char_ngrams(text):
        counts[_hash_feature(f"c:{gram}", buckets)] += 1

    norm = math.sqrt(sum(value * value for value in counts.values())) or 1.0
    return {str(key): value / norm for key, value in counts.items()}


def _cosine_sparse(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())


def _normalize_dense_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _cosine_dense(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(left_value * right_value for left_value, right_value in zip(left, right, strict=False))


def _resolve_embedding_api_key(api_key: str | None) -> str:
    resolved = api_key or os.getenv("MILLER_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not resolved:
        raise ValueError(
            "An embedding API key is required. Pass api_key or set MILLER_EMBEDDING_API_KEY."
        )
    return resolved


def _embedding_endpoint(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/embeddings"


def _request_embeddings(
    texts: list[str],
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
    timeout: float = 60.0,
    max_retries: int = 6,
) -> list[list[float]]:
    """Call an OpenAI-compatible embeddings endpoint and L2-normalize vectors."""

    if not texts:
        return []

    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - depends on local runtime.
        raise ImportError("httpx is required for OpenAI-compatible embedding calls.") from exc

    resolved_key = _resolve_embedding_api_key(api_key)
    endpoint = _embedding_endpoint(base_url)
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }
    embeddings: list[list[float]] = []

    with httpx.Client(timeout=timeout) as client:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = None
            for attempt in range(max_retries + 1):
                try:
                    response = client.post(
                        endpoint,
                        headers=headers,
                        json={"model": model, "input": batch},
                    )
                    response.raise_for_status()
                    break
                except httpx.HTTPStatusError as exc:
                    status_code = exc.response.status_code
                    retryable = status_code == 429 or status_code >= 500
                    if not retryable or attempt >= max_retries:
                        raise RuntimeError(
                            "Embedding request failed with HTTP "
                            f"{status_code}: {exc.response.text[:500]}"
                        ) from exc
                    retry_after = exc.response.headers.get("retry-after")
                    if retry_after and retry_after.isdigit():
                        wait_seconds = float(retry_after)
                    else:
                        wait_seconds = min(2**attempt, 60) + 0.25
                    time.sleep(wait_seconds)
                except httpx.HTTPError as exc:
                    if attempt >= max_retries:
                        raise RuntimeError(f"Embedding request failed: {exc}") from exc
                    time.sleep(min(2**attempt, 60) + 0.25)
            if response is None:
                raise RuntimeError("Embedding request failed before receiving a response.")
            payload = response.json()
            data = sorted(payload["data"], key=lambda item: item.get("index", 0))
            embeddings.extend(_normalize_dense_vector(item["embedding"]) for item in data)

    if len(embeddings) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, received {len(embeddings)}.")
    return embeddings


def _clean_pdf_text(text: str) -> str:
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_title(page_text: str, fallback: str) -> str:
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    for line in lines[:8]:
        if 8 <= len(line) <= 120 and not re.fullmatch(r"[\d\s.]+", line):
            return line
    return fallback


def _split_page_into_chunks(
    *,
    page_text: str,
    page_number: int,
    title: str,
    chunk_words: int,
    overlap_words: int,
) -> list[dict[str, Any]]:
    words = page_text.split()
    if not words:
        return []

    chunks: list[dict[str, Any]] = []
    step = max(chunk_words - overlap_words, 1)
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if len(window) < 80 and chunks:
            chunks[-1]["text"] = f"{chunks[-1]['text']} {' '.join(window)}"
            break
        chunks.append(
            {
                "id": f"miller-p{page_number}-c{len(chunks) + 1}",
                "source": "Miller's Anesthesia, 10th ed.",
                "title": title,
                "page_start": page_number,
                "page_end": page_number,
                "text": " ".join(window),
            }
        )
    return chunks


def _write_index(index: dict[str, Any], index_path: str | Path) -> None:
    resolved = Path(index_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as file:
        json.dump(index, file, ensure_ascii=False)
    tmp_path.replace(resolved)


def _load_index(index_path: str | Path = MILLER_INDEX_PATH) -> dict[str, Any]:
    global _MILLER_INDEX_CACHE
    resolved = Path(index_path)
    if _MILLER_INDEX_CACHE is not None and _MILLER_INDEX_CACHE.get("_path") == str(resolved):
        return _MILLER_INDEX_CACHE
    if not resolved.exists():
        raise FileNotFoundError(
            f"Miller index not found at {resolved}. Run build_miller_anesthesia_index first."
        )
    with gzip.open(resolved, "rt", encoding="utf-8") as file:
        index = json.load(file)
    index["_path"] = str(resolved)
    _MILLER_INDEX_CACHE = index
    return index


def _load_embedding_cache(cache_path: str | Path) -> dict[str, list[float]]:
    resolved = Path(cache_path)
    if not resolved.exists():
        return {}
    embeddings: dict[str, list[float]] = {}
    with resolved.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            embeddings[record["chunk_id"]] = record["embedding"]
    return embeddings


def _append_embedding_cache(cache_path: str | Path, records: list[dict[str, Any]]) -> None:
    resolved = Path(cache_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("a", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_hash_index(
    *,
    pdf_path: str | Path,
    max_pages: int | None,
    chunk_words: int,
    overlap_words: int,
) -> dict[str, Any]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on local runtime.
        raise ImportError(
            "pypdf is required to build the Miller index. Install pypdf or run with a "
            "PYTHONPATH that includes a pypdf installation."
        ) from exc

    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    page_limit = min(max_pages or total_pages, total_pages)

    chunks: list[dict[str, Any]] = []
    token_df: Counter[str] = Counter()
    doc_lens: list[int] = []
    last_title = "Miller's Anesthesia"

    for page_index in range(page_limit):
        page_number = page_index + 1
        raw_text = reader.pages[page_index].extract_text() or ""
        page_text = _clean_pdf_text(raw_text)
        if len(page_text) < 80:
            continue

        title = _extract_title(page_text, last_title)
        last_title = title
        page_chunks = _split_page_into_chunks(
            page_text=page_text,
            page_number=page_number,
            title=title,
            chunk_words=chunk_words,
            overlap_words=overlap_words,
        )
        for chunk in page_chunks:
            tokens = _tokenize(chunk["text"])
            token_counts = Counter(tokens)
            chunk["token_counts"] = dict(token_counts)
            chunk["doc_len"] = len(tokens)
            chunk["hash_vector"] = _hashed_vector(chunk["text"])
            chunks.append(chunk)
            doc_lens.append(len(tokens))
            token_df.update(token_counts.keys())

    return {
        "metadata": {
            "source_pdf": str(pdf_path),
            "source": "Miller's Anesthesia, 2-Volume Set, 10th Edition",
            "built_pages": page_limit,
            "total_pdf_pages": total_pages,
            "chunk_words": chunk_words,
            "overlap_words": overlap_words,
            "retrieval": "BM25 + hashed word/character n-gram cosine + reciprocal rank fusion",
            "embedding_backend": "hash",
            "embedding_model": None,
            "embedding_base_url": None,
            "embedding_dimension": None,
        },
        "stats": {
            "total_chunks": len(chunks),
            "avg_doc_len": sum(doc_lens) / max(len(doc_lens), 1),
            "vocabulary_size": len(token_df),
        },
        "token_df": dict(token_df),
        "chunks": chunks,
    }


def _bm25_scores(query_tokens: list[str], index: dict[str, Any]) -> list[_ScoredChunk]:
    chunks = index["chunks"]
    df = index["token_df"]
    avgdl = max(float(index["stats"]["avg_doc_len"]), 1.0)
    total_docs = max(int(index["stats"]["total_chunks"]), 1)
    k1 = 1.5
    b = 0.75
    scores: list[_ScoredChunk] = []

    for idx, chunk in enumerate(chunks):
        token_counts = chunk["token_counts"]
        doc_len = max(int(chunk["doc_len"]), 1)
        score = 0.0
        for token in query_tokens:
            freq = token_counts.get(token, 0)
            if not freq:
                continue
            idf = math.log(1 + (total_docs - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5))
            denom = freq + k1 * (1 - b + b * doc_len / avgdl)
            score += idf * (freq * (k1 + 1)) / denom
        if score > 0:
            scores.append(_ScoredChunk(idx, score))
    return sorted(scores, key=lambda item: item.score, reverse=True)


def _hash_dense_scores(query: str, index: dict[str, Any]) -> list[_ScoredChunk]:
    query_vector = _hashed_vector(query)
    scores = [
        _ScoredChunk(idx, _cosine_sparse(query_vector, chunk["hash_vector"]))
        for idx, chunk in enumerate(index["chunks"])
    ]
    return sorted((item for item in scores if item.score > 0), key=lambda item: item.score, reverse=True)


def _embedding_dense_scores(
    query: str,
    index: dict[str, Any],
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    model: str = DEFAULT_EMBEDDING_MODEL,
    timeout: float = 60.0,
    max_retries: int = 6,
) -> list[_ScoredChunk]:
    query_vector = _request_embeddings(
        [query],
        api_key=api_key,
        base_url=base_url,
        model=model,
        batch_size=1,
        timeout=timeout,
        max_retries=max_retries,
    )[0]
    scores = [
        _ScoredChunk(idx, _cosine_dense(query_vector, chunk.get("embedding", [])))
        for idx, chunk in enumerate(index["chunks"])
    ]
    return sorted((item for item in scores if item.score > 0), key=lambda item: item.score, reverse=True)


def _index_has_embeddings(index: dict[str, Any]) -> bool:
    chunks = index.get("chunks", [])
    return bool(chunks and chunks[0].get("embedding"))


def _dense_scores(
    query: str,
    index: dict[str, Any],
    *,
    embedding_backend: str = "auto",
    api_key: str | None = None,
    base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    model: str = DEFAULT_EMBEDDING_MODEL,
    timeout: float = 60.0,
    max_retries: int = 6,
) -> tuple[list[_ScoredChunk], str]:
    backend = embedding_backend.lower()
    if backend not in {"auto", "openai", "hash"}:
        raise ValueError("embedding_backend must be one of: auto, openai, hash.")

    if backend == "openai" or (backend == "auto" and _index_has_embeddings(index)):
        if not _index_has_embeddings(index):
            raise ValueError(
                "The index does not contain OpenAI-compatible embeddings. Rebuild with "
                "embedding_backend='openai' or use embedding_backend='hash'."
            )
        return (
            _embedding_dense_scores(
                query,
                index,
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=timeout,
                max_retries=max_retries,
            ),
            "openai",
        )

    return _hash_dense_scores(query, index), "hash"


def _reciprocal_rank_fusion(
    sparse_hits: list[_ScoredChunk],
    dense_hits: list[_ScoredChunk],
    *,
    rrf_k: int = 60,
    candidate_limit: int = 60,
) -> list[_ScoredChunk]:
    fused: dict[int, float] = {}
    for rank, hit in enumerate(sparse_hits[:candidate_limit], start=1):
        fused[hit.index] = fused.get(hit.index, 0.0) + 1.0 / (rrf_k + rank)
    for rank, hit in enumerate(dense_hits[:candidate_limit], start=1):
        fused[hit.index] = fused.get(hit.index, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(
        (_ScoredChunk(index, score) for index, score in fused.items()),
        key=lambda item: item.score,
        reverse=True,
    )


def _keyword_overlap(query_tokens: list[str], chunk: dict[str, Any]) -> int:
    token_counts = chunk["token_counts"]
    return sum(1 for token in set(query_tokens) if token in token_counts)


def _snippet(text: str, query_tokens: list[str], max_chars: int = 700) -> str:
    if len(text) <= max_chars:
        return text
    lowered = text.lower()
    positions = [lowered.find(token) for token in query_tokens if lowered.find(token) >= 0]
    center = min(positions) if positions else 0
    start = max(center - max_chars // 3, 0)
    end = min(start + max_chars, len(text))
    return text[start:end].strip()


def build_miller_anesthesia_index(
    pdf_path: str | Path = MILLER_PDF_PATH,
    index_path: str | Path = MILLER_INDEX_PATH,
    *,
    max_pages: int | None = None,
    chunk_words: int = 420,
    overlap_words: int = 70,
    embedding_backend: str = "hash",
    embedding_api_key: str | None = None,
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_batch_size: int = 64,
) -> dict[str, Any]:
    """Build a local hybrid retrieval index for Miller's Anesthesia.

    The index stores text chunks and BM25 statistics. The dense retrieval side
    can use OpenAI-compatible embeddings, or the dependency-free hashed n-gram
    fallback when embedding_backend is "hash".
    """

    index_path = Path(index_path)
    backend = embedding_backend.lower()
    if backend not in {"hash", "openai"}:
        raise ValueError("embedding_backend must be either 'hash' or 'openai'.")

    index = _build_hash_index(
        pdf_path=pdf_path,
        max_pages=max_pages,
        chunk_words=chunk_words,
        overlap_words=overlap_words,
    )
    chunks = index["chunks"]

    embedding_dimension: int | None = None
    if backend == "openai" and chunks:
        embeddings = _request_embeddings(
            [chunk["text"] for chunk in chunks],
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            model=embedding_model,
            batch_size=embedding_batch_size,
        )
        embedding_dimension = len(embeddings[0]) if embeddings else None
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            chunk["embedding"] = embedding

    index["metadata"].update(
        {
            "retrieval": (
                "BM25 + OpenAI-compatible embeddings + reciprocal rank fusion"
                if backend == "openai"
                else "BM25 + hashed word/character n-gram cosine + reciprocal rank fusion"
            ),
            "embedding_backend": backend,
            "embedding_model": embedding_model if backend == "openai" else None,
            "embedding_base_url": embedding_base_url if backend == "openai" else None,
            "embedding_dimension": embedding_dimension,
        }
    )

    _write_index(index, index_path)

    global _MILLER_INDEX_CACHE
    index["_path"] = str(index_path)
    _MILLER_INDEX_CACHE = index
    return {
        "index_path": str(index_path),
        "total_chunks": len(chunks),
        "built_pages": index["metadata"]["built_pages"],
        "total_pdf_pages": index["metadata"]["total_pdf_pages"],
        "avg_doc_len": round(index["stats"]["avg_doc_len"], 2),
        "vocabulary_size": index["stats"]["vocabulary_size"],
        "embedding_backend": backend,
        "embedding_dimension": embedding_dimension,
    }


def build_miller_anesthesia_embedding_index(
    pdf_path: str | Path = MILLER_PDF_PATH,
    index_path: str | Path = MILLER_INDEX_PATH,
    *,
    cache_path: str | Path = MILLER_EMBEDDING_CACHE_PATH,
    max_pages: int | None = None,
    chunk_words: int = 420,
    overlap_words: int = 70,
    embedding_api_key: str | None = None,
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_batch_size: int = 16,
    progress_every: int = 10,
) -> dict[str, Any]:
    """Build an embedding-backed Miller index with resumable JSONL checkpoints."""

    index = _build_hash_index(
        pdf_path=pdf_path,
        max_pages=max_pages,
        chunk_words=chunk_words,
        overlap_words=overlap_words,
    )
    chunks = index["chunks"]
    cached_embeddings = _load_embedding_cache(cache_path)
    completed = 0

    for start in range(0, len(chunks), embedding_batch_size):
        batch_chunks = chunks[start : start + embedding_batch_size]
        missing_chunks = [chunk for chunk in batch_chunks if chunk["id"] not in cached_embeddings]
        if missing_chunks:
            embeddings = _request_embeddings(
                [chunk["text"] for chunk in missing_chunks],
                api_key=embedding_api_key,
                base_url=embedding_base_url,
                model=embedding_model,
                batch_size=embedding_batch_size,
            )
            records = [
                {"chunk_id": chunk["id"], "embedding": embedding}
                for chunk, embedding in zip(missing_chunks, embeddings, strict=True)
            ]
            _append_embedding_cache(cache_path, records)
            cached_embeddings.update({record["chunk_id"]: record["embedding"] for record in records})

        completed = min(start + embedding_batch_size, len(chunks))
        if progress_every and completed % (embedding_batch_size * progress_every) == 0:
            print(f"Embedded {completed}/{len(chunks)} chunks", flush=True)

    missing_ids = [chunk["id"] for chunk in chunks if chunk["id"] not in cached_embeddings]
    if missing_ids:
        raise RuntimeError(f"Missing embeddings for {len(missing_ids)} chunks; first: {missing_ids[0]}")

    embedding_dimension = len(next(iter(cached_embeddings.values()))) if cached_embeddings else None
    for chunk in chunks:
        chunk["embedding"] = cached_embeddings[chunk["id"]]

    index["metadata"].update(
        {
            "retrieval": "BM25 + OpenAI-compatible embeddings + reciprocal rank fusion",
            "embedding_backend": "openai",
            "embedding_model": embedding_model,
            "embedding_base_url": embedding_base_url,
            "embedding_dimension": embedding_dimension,
            "embedding_cache_path": str(cache_path),
        }
    )
    _write_index(index, index_path)

    global _MILLER_INDEX_CACHE
    index["_path"] = str(index_path)
    _MILLER_INDEX_CACHE = index
    return {
        "index_path": str(index_path),
        "cache_path": str(cache_path),
        "total_chunks": len(chunks),
        "built_pages": index["metadata"]["built_pages"],
        "total_pdf_pages": index["metadata"]["total_pdf_pages"],
        "avg_doc_len": round(index["stats"]["avg_doc_len"], 2),
        "vocabulary_size": index["stats"]["vocabulary_size"],
        "embedding_backend": "openai",
        "embedding_model": embedding_model,
        "embedding_dimension": embedding_dimension,
    }


def search_miller_anesthesia(
    query: str,
    *,
    top_k: int = 5,
    index_path: str | Path = MILLER_INDEX_PATH,
    candidate_limit: int = 80,
    embedding_backend: str = "auto",
    embedding_api_key: str | None = None,
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_timeout_s: float = 60.0,
    embedding_retries: int = 6,
) -> dict[str, Any]:
    """Search Miller's Anesthesia with local hybrid retrieval."""

    index = _load_index(index_path)
    expanded_query = _expand_query(query)
    query_tokens = _tokenize(expanded_query)
    sparse_hits = _bm25_scores(query_tokens, index)
    dense_hits, resolved_dense_backend = _dense_scores(
        expanded_query,
        index,
        embedding_backend=embedding_backend,
        api_key=embedding_api_key,
        base_url=embedding_base_url,
        model=embedding_model,
        timeout=embedding_timeout_s,
        max_retries=embedding_retries,
    )
    fused_hits = _reciprocal_rank_fusion(
        sparse_hits,
        dense_hits,
        candidate_limit=candidate_limit,
    )

    sparse_rank = {hit.index: rank for rank, hit in enumerate(sparse_hits, start=1)}
    dense_rank = {hit.index: rank for rank, hit in enumerate(dense_hits, start=1)}
    chunks = index["chunks"]

    results = []
    for hit in fused_hits[:top_k]:
        chunk = chunks[hit.index]
        overlap = _keyword_overlap(query_tokens, chunk)
        results.append(
            {
                "chunk_id": chunk["id"],
                "source": chunk["source"],
                "title": chunk["title"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "score": round(hit.score, 6),
                "sparse_rank": sparse_rank.get(hit.index),
                "dense_rank": dense_rank.get(hit.index),
                "keyword_overlap": overlap,
                "snippet": _snippet(chunk["text"], query_tokens),
            }
        )

    return {
        "query": query,
        "expanded_query": expanded_query,
        "retrieval_method": index["metadata"]["retrieval"],
        "dense_backend": resolved_dense_backend,
        "index_metadata": index["metadata"],
        "results": results,
    }


def _citation_for_result(result: dict[str, Any], rank: int) -> str:
    title = str(result.get("title") or "Miller's Anesthesia")
    page = result.get("page_start") or result.get("page") or "unknown"
    return f"[MillerV2#{rank} | {title} | p.{page}]"


def retrieve_miller_evidence_v2(
    query: str,
    *,
    top_k: int = 3,
    index_path: str | Path = MILLER_INDEX_PATH,
    candidate_limit: int = 80,
    embedding_backend: str = "auto",
    embedding_api_key: str | None = None,
    embedding_api_key_env: str = "MILLER_EMBEDDING_API_KEY",
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_timeout_s: float = 60.0,
    embedding_retries: int = 6,
) -> list[dict[str, Any]]:
    """Return AnesAgent-compatible Miller evidence records.

    Pipeline: query rewrite -> BM25 exact-term retrieval -> text-embedding-3-small
    semantic retrieval when configured -> RRF fusion -> compact citation records.
    The API key is resolved from ``embedding_api_key``, ``embedding_api_key_env``,
    ``MILLER_EMBEDDING_API_KEY``, or ``OPENAI_API_KEY`` and is never stored in
    outputs.
    """

    resolved_key = embedding_api_key or os.getenv(str(embedding_api_key_env or ""))
    result = search_miller_anesthesia(
        query=query,
        top_k=top_k,
        index_path=index_path,
        candidate_limit=candidate_limit,
        embedding_backend=embedding_backend,
        embedding_api_key=resolved_key,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
        embedding_timeout_s=embedding_timeout_s,
        embedding_retries=embedding_retries,
    )
    evidence: list[dict[str, Any]] = []
    for rank, item in enumerate(result.get("results", []) or [], start=1):
        if not isinstance(item, dict):
            continue
        citation = _citation_for_result(item, rank)
        evidence.append(
            {
                "source": "Miller's Anesthesia, 10e",
                "source_type": "miller_hybrid_rag_v2",
                "retrieval_mode": "query_rewrite_bm25_embedding_rrf",
                "retrieval_method": result.get("retrieval_method", ""),
                "dense_backend": result.get("dense_backend", ""),
                "query": result.get("query", query),
                "expanded_query": result.get("expanded_query", query),
                "rank": rank,
                "chunk_id": item.get("chunk_id"),
                "title": item.get("title", ""),
                "section": item.get("title", ""),
                "page": item.get("page_start"),
                "pdf_page": item.get("page_start"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
                "score": item.get("score"),
                "sparse_rank": item.get("sparse_rank"),
                "dense_rank": item.get("dense_rank"),
                "keyword_overlap": item.get("keyword_overlap"),
                "snippet": item.get("snippet", ""),
                "source_quote": item.get("snippet", ""),
                "citation": citation,
                "text_policy": "short snippet from local Miller hybrid index; no long textbook excerpt returned",
                "used_for": [
                    "theoretical_basis",
                    "knowledge_alignment",
                    "perioperative_event_support",
                ],
            }
        )
    return evidence


def retrieve_miller_evidence(
    query: str,
    top_k: int = 3,
    index_path: str | Path = MILLER_INDEX_PATH,
    embedding_backend: str = "auto",
    embedding_api_key: str | None = None,
    embedding_api_key_env: str = "MILLER_EMBEDDING_API_KEY",
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_timeout_s: float = 60.0,
    embedding_retries: int = 6,
) -> list[dict[str, Any]]:
    """Compatibility wrapper for graph/agent code."""

    return retrieve_miller_evidence_v2(
        query,
        top_k=top_k,
        index_path=index_path,
        embedding_backend=embedding_backend,
        embedding_api_key=embedding_api_key,
        embedding_api_key_env=embedding_api_key_env,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
        embedding_timeout_s=embedding_timeout_s,
        embedding_retries=embedding_retries,
    )




def evaluate_miller_retrieval(
    *,
    index_path: str | Path = MILLER_INDEX_PATH,
    top_k: int = 5,
    embedding_backend: str = "auto",
    embedding_api_key: str | None = None,
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Run a small, transparent retrieval sanity check against known anesthesia topics."""

    benchmarks = [
        {
            "query": "malignant hyperthermia treatment dantrolene",
            "expected_concepts": [["malignant"], ["hyperthermia"], ["dantrolene"]],
        },
        {
            "query": "minimum alveolar concentration MAC volatile anesthetics",
            "expected_concepts": [["minimum"], ["alveolar"], ["concentration"]],
        },
        {
            "query": "train-of-four neuromuscular monitoring residual blockade",
            "expected_concepts": [["train-of-four", "train of four"], ["neuromuscular"], ["blockade"]],
        },
        {
            "query": "one-lung ventilation hypoxemia thoracic anesthesia",
            "expected_concepts": [["one-lung", "one lung"], ["ventilation"], ["hypoxemia"]],
        },
        {
            "query": "local anesthetic systemic toxicity lipid emulsion therapy",
            "expected_concepts": [["local"], ["anesthetic"], ["systemic"], ["toxicity", "toxic"]],
        },
        {
            "query": "propofol induction hypotension cardiovascular effects",
            "expected_concepts": [
                ["propofol"],
                ["hypotension", "decrease in arterial blood pressure", "reduction of systolic blood pressure"],
            ],
        },
        {
            "query": "awake intubation difficult airway management",
            "expected_concepts": [["awake"], ["intubation"], ["airway"]],
        },
        {
            "query": "aspiration risk rapid sequence induction anesthesia",
            "expected_concepts": [["aspiration"], ["rapid"], ["sequence"]],
        },
    ]

    index = _load_index(index_path)
    chunks_by_id = {chunk["id"]: chunk for chunk in index["chunks"]}
    cases = []
    hits = 0
    reciprocal_ranks = []
    for item in benchmarks:
        result = search_miller_anesthesia(
            item["query"],
            top_k=top_k,
            index_path=index_path,
            embedding_backend=embedding_backend,
            embedding_api_key=embedding_api_key,
            embedding_base_url=embedding_base_url,
            embedding_model=embedding_model,
        )
        expected_concepts = [
            [term.lower() for term in concept] for concept in item["expected_concepts"]
        ]
        first_match_rank: int | None = None
        best_overlap = 0
        top_pages = []
        for rank, hit in enumerate(result["results"], start=1):
            chunk = chunks_by_id[hit["chunk_id"]]
            haystack = f"{hit['title']} {chunk['text']}".lower()
            overlap = sum(
                1
                for concept in expected_concepts
                if any(term in haystack for term in concept)
            )
            best_overlap = max(best_overlap, overlap)
            top_pages.append(hit["page_start"])
            if (
                overlap >= max(2, math.ceil(len(expected_concepts) * 0.6))
                and first_match_rank is None
            ):
                first_match_rank = rank
        if first_match_rank is not None:
            hits += 1
            reciprocal_ranks.append(1 / first_match_rank)
        cases.append(
            {
                "query": item["query"],
                "expected_concepts": item["expected_concepts"],
                "hit": first_match_rank is not None,
                "first_match_rank": first_match_rank,
                "best_expected_term_overlap": best_overlap,
                "top_pages": top_pages,
            }
        )

    return {
        "top_k": top_k,
        "num_cases": len(benchmarks),
        "hit_at_k": round(hits / len(benchmarks), 3),
        "mean_reciprocal_rank": round(sum(reciprocal_ranks) / len(benchmarks), 3),
        "note": (
            "This is a lexical sanity check, not a clinical gold-standard evaluation. "
            "For publication-quality accuracy, build a clinician-labeled query set."
        ),
        "cases": cases,
    }


@tool
def build_miller_anesthesia_index_tool(
    pdf_path: str = str(MILLER_PDF_PATH),
    index_path: str = str(MILLER_INDEX_PATH),
    max_pages: int | None = None,
    embedding_backend: str = "hash",
    embedding_api_key: str | None = None,
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Build or rebuild the local Miller's Anesthesia hybrid RAG index."""

    return build_miller_anesthesia_index(
        pdf_path=pdf_path,
        index_path=index_path,
        max_pages=max_pages,
        embedding_backend=embedding_backend,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
    )


@tool
def miller_anesthesia_hybrid_search(
    query: str,
    top_k: int = 5,
    index_path: str = str(MILLER_INDEX_PATH),
    embedding_backend: str = "auto",
    embedding_api_key: str | None = None,
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Search Miller's Anesthesia using BM25 plus embedding or hash dense retrieval."""

    return search_miller_anesthesia(
        query=query,
        top_k=top_k,
        index_path=index_path,
        embedding_backend=embedding_backend,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
    )
