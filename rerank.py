#!/usr/bin/env python3
"""Двухступенчатый реранкинг результатов поиска (День 25).

Этап 1 (bi-encoder, косинус) достаёт кандидатов быстро, но грубо. Дальше:

  Этап 2а — БЫСТРЫЙ cross-encoder ms-marco-MiniLM-L6: смотрит пару
            (запрос, чанк) целиком и из всех кандидатов оставляет топ-N
            (дёшево на CPU, отсекает явный мусор);
  Этап 2б — СИЛЬНЫЙ reranker BAAI/bge-reranker-base: точно переранжирует
            выживших (дороже, но их уже мало);
  Дедуп по URL — из нескольких чанков одной страницы оставляем лучший, чтобы
            источники были РАЗНЫЕ (главная причина «слабой релевантности» —
            когда топ забит почти-дублями одного абзаца).

Оба cross-encoder'а: logit → sigmoid → скор в [0,1]. Итоговый rerank_score —
скор сильной модели (этап 2б).
"""

from __future__ import annotations

import math

from config import (RERANK_STAGE1_MODEL, RERANK_STAGE2_MODEL, RERANK_STAGE1_KEEP,
                    RERANK_K_AFTER, RERANK_MIN_SCORE, RERANK_DEDUP_BY_URL)

_MODELS: dict[str, object] = {}


def _ce(model_name: str):
    if model_name not in _MODELS:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _MODELS[model_name] = TextCrossEncoder(model_name)
    return _MODELS[model_name]


def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def _score(model_name: str, query: str, texts: list[str]) -> list[float]:
    logits = list(_ce(model_name).rerank(query, texts))
    return [_sigmoid(float(x)) for x in logits]


import re as _re


def _sig(text: str) -> str:
    """Сигнатура содержимого: первые ~110 значимых символов (для отсева
    почти-дублей, напр. когда github-репо docs-v2 зеркалит сайт docs)."""
    return _re.sub(r"[^a-zа-я0-9]", "", (text or "").lower())[:110]


def _dedup(ranked: list[dict], k: int) -> list[dict]:
    """Оставить не более одного (лучшего) чанка на страницу И на уникальное
    содержимое (URL + сигнатура текста), сохраняя порядок по скору."""
    seen_url: set[str] = set()
    seen_sig: set[str] = set()
    out: list[dict] = []
    for c in ranked:
        u, sg = c.get("url", ""), _sig(c.get("text", ""))
        if u in seen_url or (sg and sg in seen_sig):
            continue
        seen_url.add(u)
        seen_sig.add(sg)
        out.append(c)
        if len(out) >= k:
            break
    return out


def rerank(query_en: str, candidates: list[dict],
           k_after: int = RERANK_K_AFTER,
           min_score: float = RERANK_MIN_SCORE) -> list[dict]:
    """Двухступенчатый реранк + дедуп по страницам. Возвращает топ-k_after."""
    if not candidates:
        return []

    # --- этап 2а: быстрый предфильтр ms-marco-MiniLM-L6 ---
    s1 = _score(RERANK_STAGE1_MODEL, query_en, [c["text"] for c in candidates])
    for c, sc in zip(candidates, s1):
        c["ce1_score"] = sc
    stage1 = sorted(candidates, key=lambda c: c["ce1_score"], reverse=True)
    stage1 = stage1[:max(RERANK_STAGE1_KEEP, k_after)]

    # --- этап 2б: сильный reranker ---
    try:
        s2 = _score(RERANK_STAGE2_MODEL, query_en, [c["text"] for c in stage1])
    except Exception as e:                    # модель недоступна — не падаем
        print(f"  [rerank] этап 2 ({RERANK_STAGE2_MODEL}) недоступен: "
              f"{type(e).__name__}; используем скор этапа 1")
        s2 = [c["ce1_score"] for c in stage1]
    for c, sc in zip(stage1, s2):
        c["rerank_score"] = sc
    # у остальных кандидатов итоговый скор = скор этапа 1 (для полноты трассы)
    for c in candidates:
        c.setdefault("rerank_score", c.get("ce1_score", 0.0))

    ranked = sorted(stage1, key=lambda c: c["rerank_score"], reverse=True)

    # --- дедуп по URL и содержимому + порог ---
    if RERANK_DEDUP_BY_URL:
        pool = _dedup(ranked, len(ranked))
    else:
        pool = ranked
    kept = [c for c in pool if c["rerank_score"] >= min_score][:k_after]
    if not kept and pool:                    # порог отсёк всё — оставим лучшее
        kept = pool[:k_after]
    return kept
