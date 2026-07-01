import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import fitz  # PyMuPDF
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception as exc:  # noqa: BLE001
    raise SystemExit(
        "Miller index dependencies are missing. Install with: pip install -r requirements-training.txt\n"
        f"Import error: {exc}"
    )

from anesagent.io import dump_json, ensure_dir
from anesagent.tool.miller_retriever import _clean_text, find_default_miller_pdf


def _normalize_title(title: str) -> str:
    return _clean_text(title).strip(" .")


def _first_numbered_chapter_page(doc: fitz.Document) -> int:
    for level, title, page in doc.get_toc(simple=True):
        if int(level) == 2 and re.match(r"^\d+\.\s+", _normalize_title(str(title))):
            return int(page)
    return 1


def _build_toc_page_map(doc: fitz.Document) -> Dict[int, Dict[str, Any]]:
    """Map 1-based PDF pages to the nearest active TOC hierarchy."""
    toc = sorted(doc.get_toc(simple=True), key=lambda row: (int(row[2]), int(row[0])))
    if not toc:
        return {}
    page_map: Dict[int, Dict[str, Any]] = {}
    stack: Dict[int, str] = {}
    ptr = 0
    active_path: List[str] = []
    active_level = 0
    active_title = ""
    for page in range(1, len(doc) + 1):
        while ptr < len(toc) and int(toc[ptr][2]) <= page:
            level, title, _toc_page = toc[ptr]
            level = int(level)
            title = _normalize_title(str(title))
            stack[level] = title
            for stale in [k for k in stack if k > level]:
                stack.pop(stale, None)
            active_path = [stack[k] for k in sorted(stack)]
            active_level = level
            active_title = title
            ptr += 1
        page_map[page] = {
            "toc_path": active_path,
            "toc_level": active_level,
            "toc_title": active_title,
            "chapter_title": next((x for x in active_path if re.match(r"^\d+\.\s+", x)), active_path[0] if active_path else ""),
            "section_title": active_path[-1] if active_path else "",
        }
    return page_map


def _printed_page_candidate(text: str) -> Optional[str]:
    lines = [_clean_text(x) for x in text.splitlines() if _clean_text(x)]
    edge_lines = lines[:6] + lines[-8:]
    roman = re.compile(r"^(?=[ivxlcdm]+$)[ivxlcdm]{1,12}$", re.I)
    numeric = re.compile(r"^\d{1,4}$")
    candidates = [x for x in edge_lines if numeric.match(x) or roman.match(x)]
    nums = [x for x in candidates if numeric.match(x)]
    if nums:
        return nums[-1]
    if candidates:
        return candidates[-1]
    return None


def _chunks_from_page(
    text: str,
    pdf_page: int,
    source: str,
    max_words: int,
    toc_info: Dict[str, Any],
    printed_page: Optional[str],
) -> List[Dict[str, Any]]:
    words = _clean_text(text).split()
    chunks: List[Dict[str, Any]] = []
    if not words:
        return chunks
    step = max(80, int(max_words * 0.75))
    for start in range(0, len(words), step):
        part = words[start : start + max_words]
        if len(part) < 40:
            continue
        body = " ".join(part)
        word_end = start + len(part)
        locator_text = f"PDF page {pdf_page}"
        if printed_page:
            locator_text += f", printed page candidate {printed_page}"
        if toc_info.get("section_title"):
            locator_text += f", section: {toc_info.get('section_title')}"
        chunks.append(
            {
                "source": source,
                "page": pdf_page,
                "pdf_page": pdf_page,
                "printed_page_candidate": printed_page,
                "toc_path": toc_info.get("toc_path", []),
                "chapter_title": toc_info.get("chapter_title", ""),
                "section_title": toc_info.get("section_title", ""),
                "word_start": start,
                "word_end": word_end,
                "page_locator_text": locator_text,
                "chunk_id": f"pdfp{pdf_page}_w{start}_{word_end}",
                "text": body,
                "summary": f"Local Miller PDF retrieval hit: {locator_text}. Review this page/chunk for the matched perioperative anesthesia topic.",
                "snippet": " ".join(body.split()[:25]),
            }
        )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local Miller anesthesia PDF retrieval index.")
    parser.add_argument("--pdf", default=find_default_miller_pdf())
    parser.add_argument("--out", default="data/indexes/miller_index")
    parser.add_argument("--max_pages", type=int, default=0, help="Optional debug limit; 0 means selected range end.")
    parser.add_argument("--start_page", type=int, default=1, help="1-based physical PDF page to start indexing.")
    parser.add_argument("--end_page", type=int, default=0, help="1-based physical PDF page to stop indexing; 0 means PDF end.")
    parser.add_argument("--chunk_words", type=int, default=220)
    parser.add_argument("--max_features", type=int, default=60000)
    parser.add_argument("--include_front_matter", action="store_true", help="Index cover, TOC, preface, and other front matter pages.")
    parser.add_argument("--include_references", action="store_true", help="Index References/Bibliography/Index sections.")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Miller PDF not found: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    first_chapter_page = _first_numbered_chapter_page(doc)
    start_page = max(1, int(args.start_page))
    if not bool(args.include_front_matter):
        start_page = max(start_page, first_chapter_page)
    end_page = int(args.end_page) if int(args.end_page) > 0 else page_count
    if int(args.max_pages) > 0:
        end_page = min(end_page, start_page + int(args.max_pages) - 1)
    end_page = min(page_count, end_page)

    toc_page_map = _build_toc_page_map(doc)
    chunks: List[Dict[str, Any]] = []
    source = pdf_path.name
    for pdf_page in range(start_page, end_page + 1):
        text = doc[pdf_page - 1].get_text("text")
        toc_info = toc_page_map.get(pdf_page, {})
        toc_path_text = " / ".join(toc_info.get("toc_path", []))
        if not bool(args.include_front_matter) and "Table of Contents" in toc_path_text:
            continue
        if not bool(args.include_references) and any(x in toc_path_text for x in ("References", "Bibliography", "Index")):
            continue
        printed_page = _printed_page_candidate(text)
        chunks.extend(_chunks_from_page(text, pdf_page, source, int(args.chunk_words), toc_info, printed_page))
    if not chunks:
        raise ValueError("No text chunks extracted from Miller PDF.")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=int(args.max_features),
        ngram_range=(1, 2),
        min_df=1,
    )
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])

    out_dir = Path(args.out)
    ensure_dir(str(out_dir))
    index_path = out_dir / "miller_tfidf.joblib"
    public_chunks = [{k: v for k, v in c.items() if k != "text"} for c in chunks]
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix, "chunks": public_chunks}, index_path, compress=3)
    dump_json(
        str(out_dir / "metadata.json"),
        {
            "pdf": str(pdf_path),
            "index_path": str(index_path),
            "pdf_pages": page_count,
            "first_numbered_chapter_page": first_chapter_page,
            "include_front_matter": bool(args.include_front_matter),
            "include_references": bool(args.include_references),
            "start_page": start_page,
            "end_page": end_page,
            "pages_indexed": end_page - start_page + 1,
            "chunks": len(chunks),
            "toc_entries": len(doc.get_toc(simple=True)),
            "method": "PyMuPDF page extraction + TOC page mapping + TF-IDF retrieval",
            "page_locator_fields": [
                "pdf_page",
                "printed_page_candidate",
                "toc_path",
                "chapter_title",
                "section_title",
                "word_start",
                "word_end",
            ],
        },
    )
    print(f"[ok] Miller index saved: {index_path}")
    print(f"pages_indexed={end_page - start_page + 1} chunks={len(chunks)} toc_entries={len(doc.get_toc(simple=True))}")


if __name__ == "__main__":
    main()

