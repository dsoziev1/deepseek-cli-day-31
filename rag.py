#!/usr/bin/env python3
"""RAG answer over the project docs index (docs sub-assistant engine).

question -> embed -> cosine top-k over the local index -> optional cross-encoder
rerank -> context [S1..Sn] -> DeepSeek grounded answer with inline [Sn] citations.
If nothing relevant passes the threshold, refuse WITHOUT calling the LLM
("not in the project docs") — the anti-hallucination behaviour from day24.

Retrieval is fully local (fastembed); only the final answer calls DeepSeek.
"""

from __future__ import annotations

import numpy as np

import config
from embeddings import Embedder
from index_io import load_index_from
from llm_client import LLMClient

_idx = None
_embedder: Embedder | None = None
_llm: LLMClient | None = None

_SYS = (
    "You are the documentation assistant for the project '{corpus}'. Answer the "
    "user's question USING ONLY the numbered sources below. After each statement "
    "put the citation(s) it comes from, like [S1] or [S2][S3]. Do NOT invent "
    "files, functions, endpoints or settings that are not in the sources. If the "
    "sources do not contain the answer, say so honestly (in the user's language) "
    "and do not guess. Answer in the SAME language as the question. Be concise "
    "and concrete; prefer file names and exact terms from the sources."
)

REFUSAL = ("В документации проекта нет ответа на этот вопрос "
           "(README / docs / schemas). Уточните вопрос или добавьте документацию.")


def _load():
    global _idx, _embedder, _llm
    if _idx is None:
        if not (config.INDEX_DIR / "manifest.json").exists():
            raise FileNotFoundError(
                f"No index at {config.INDEX_DIR}. Run `python3 ingest.py` first.")
        _idx = load_index_from(config.INDEX_DIR)
        name = _idx.manifest.get("embedder", config.DEFAULT_EMBEDDER)
        _embedder = Embedder(name)
    if _llm is None:
        _llm = LLMClient(config.DEEPSEEK_API_KEY, base_url=config.DEEPSEEK_BASE_URL)


def retrieve(question: str, k_before: int | None = None) -> list[dict]:
    """Cosine top-k candidates from the local index."""
    _load()
    k_before = k_before or config.RETRIEVE_K_BEFORE
    qv = _embedder.embed_query(question)
    sims = _idx.vectors @ qv                      # cosine (vectors L2-normalized)
    k = min(k_before, len(sims))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    out = []
    for rid in top:
        r = _idx.rows[int(rid)]
        out.append({"text": r["text"], "url": r["url"], "title": r["title"],
                    "section": r["section"], "source": r.get("source", ""),
                    "cos_score": float(sims[int(rid)])})
    return out


def _select(question: str) -> list[dict]:
    """Retrieve then (optionally) rerank; return the sources to answer from."""
    candidates = retrieve(question)
    if not candidates:
        return []
    if config.RERANK_ENABLED:
        try:
            from rerank import rerank
            kept = rerank(question, candidates)
            if kept:
                return kept
        except Exception:  # noqa: BLE001 - rerank model missing → fall back to cosine
            pass
        # fall back to cosine threshold
    # cosine path (rerank off or failed): keep top-k above a cosine floor
    picked = [c for c in candidates[:config.RERANK_K_AFTER] if c["cos_score"] >= 0.28]
    return picked


def _context(sources: list[dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, 1):
        head = s["title"] or s["url"]
        if s.get("section") and s["section"] not in head:
            head = f"{head} — {s['section']}"
        blocks.append(f"[S{i}] {head} · {s['url']}\n{s['text']}")
    return "\n\n".join(blocks)


def answer(question: str, temperature: float = 0.2) -> dict:
    """Grounded answer with [Sn] citations, or an honest refusal."""
    _load()
    sources = _select(question)
    if not sources:
        return {"answer": REFUSAL, "sources": [], "refused": True, "usage": {}}
    ctx = _context(sources)
    sys = _SYS.format(corpus=config.CORPUS_TITLE)
    msgs = [
        {"role": "system", "content": sys},
        {"role": "user",
         "content": f"Sources:\n{ctx}\n\nQuestion: {question}\n\n"
                    "Answer using only the sources, with [Sn] citations."},
    ]
    res = _llm.chat(msgs, model=config.DEEPSEEK_MODEL, temperature=temperature)
    labeled = [{"label": f"S{i}", "url": s["url"], "title": s["title"],
                "section": s.get("section", ""),
                "score": round(s.get("rerank_score", s.get("cos_score", 0.0)), 3)}
               for i, s in enumerate(sources, 1)]
    return {"answer": res.content, "sources": labeled, "refused": False,
            "usage": res.usage}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Как устроен provisioning.py и что он делает?"
    r = answer(q)
    print(r["answer"])
    print("\nИсточники:")
    for s in r["sources"]:
        print(f"  [{s['label']}] {s['url']} ({s['score']})")
