#!/usr/bin/env python3
"""Build the RAG index over the TARGET project's documentation.

Corpus = README.md + docs/*.md + schemas/*.{json,yaml,yml} of TARGET_PROJECT.
Markdown is cleaned (code blocks kept — commands/schemas are valuable for Q&A);
JSON/YAML are indexed as raw text. Everything is chunked (sentence-based),
embedded locally with fastembed (bge-small, offline, cached), and saved to a
local numpy index (INDEX_DIR). Re-run any time via `reindex()` or `/reindex`.
"""

from __future__ import annotations

from pathlib import Path

from chunking import build_chunks
from config import (CORPUS_TITLE, DEFAULT_EMBEDDER, DOC_GLOBS, INDEX_DIR,
                    TARGET_PROJECT)
from embeddings import Embedder
from index_io import save_index_to
from md_extract import clean_markdown


def _collect_files() -> list[Path]:
    files: list[Path] = []
    for pattern in DOC_GLOBS:
        files.extend(sorted(TARGET_PROJECT.glob(pattern)))
    # de-dup, keep only real files
    seen, out = set(), []
    for f in files:
        if f.is_file() and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _page_from_file(path: Path) -> dict | None:
    rel = path.relative_to(TARGET_PROJECT).as_posix()
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if not raw.strip():
        return None
    if path.suffix.lower() == ".md":
        ex = clean_markdown(raw, url=rel, keep_code=True)
        title = ex.title or rel
        section = ex.section or path.parent.name
        text = ex.text
    else:  # json / yaml — index as raw text
        title = rel
        section = path.parent.name
        text = raw
    text = text.strip()
    if not text:
        return None
    return {"url": rel, "title": title, "section": section, "text": text}


def reindex() -> dict:
    """Rebuild the project docs index. Returns a summary dict."""
    files = _collect_files()
    pages = [p for p in (_page_from_file(f) for f in files) if p]
    if not pages:
        raise SystemExit(f"No docs found under {TARGET_PROJECT} (globs {DOC_GLOBS}).")
    chunks = build_chunks(pages, source=CORPUS_TITLE, id_prefix="ssoauth0")
    embedder = Embedder(DEFAULT_EMBEDDER)
    vectors = embedder.embed([c.text for c in chunks])
    manifest = {
        "embedder": DEFAULT_EMBEDDER,
        "corpus": CORPUS_TITLE,
        "target": str(TARGET_PROJECT),
        "n_files": len(pages),
        "n_chunks": len(chunks),
        "files": [p["url"] for p in pages],
    }
    save_index_to(INDEX_DIR, chunks, vectors, manifest, use_faiss=False)
    return {"files": len(pages), "chunks": len(chunks), "dir": str(INDEX_DIR),
            "file_list": [p["url"] for p in pages]}


if __name__ == "__main__":
    summary = reindex()
    print(f"Indexed {summary['files']} files → {summary['chunks']} chunks")
    print(f"Index: {summary['dir']}")
    for f in summary["file_list"]:
        print(f"  • {f}")
