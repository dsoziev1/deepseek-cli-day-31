#!/usr/bin/env python3
"""Сохранение и загрузка индекса (День 25, веб-схема метаданных).

Структура каталога индекса (совместима с общей папкой /home/denis/rag-indexes):

  vectors.npy    — матрица float32 (N, dim), L2-нормированная; rowid = i.
  chunks.sqlite  — метаданные чанков (rowid = строка матрицы).
  chunks.jsonl   — те же чанки построчным JSON (посмотреть глазами).
  manifest.json  — параметры сборки.
  index.faiss    — опционально, faiss.IndexFlatIP(dim) (косинус на L2-норме).

От дня 21 отличаются столбцы метаданных: url/title/section вместо file/страниц.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chunking import Chunk

_COLUMNS = ["chunk_id", "source", "url", "title", "section", "char_count", "text"]


@dataclass
class LoadedIndex:
    vectors: np.ndarray
    rows: list[dict]
    manifest: dict
    faiss_index: object | None


def _write_sqlite(path: Path, chunks: list[Chunk]) -> None:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        cols = ", ".join(
            f"{c} INTEGER" if c == "char_count" else f"{c} TEXT"
            for c in _COLUMNS)
        con.execute(f"CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, {cols})")
        con.executemany(
            f"INSERT INTO chunks (rowid, {', '.join(_COLUMNS)}) "
            f"VALUES ({', '.join(['?'] * (len(_COLUMNS) + 1))})",
            [(i, *[getattr(c, col) for col in _COLUMNS])
             for i, c in enumerate(chunks)])
        con.commit()
    finally:
        con.close()


def save_index_to(dest: Path, chunks: list[Chunk], vectors: np.ndarray,
                  manifest: dict, use_faiss: bool = True) -> Path:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)

    np.save(d / "vectors.npy", vectors.astype(np.float32))
    _write_sqlite(d / "chunks.sqlite", chunks)
    with (d / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_row(), ensure_ascii=False) + "\n")

    manifest = dict(manifest)
    manifest["num_chunks"] = len(chunks)
    manifest["use_faiss"] = bool(use_faiss)
    (d / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if use_faiss:
        try:
            import faiss
        except ImportError as e:
            raise RuntimeError("Нет faiss. Установите: pip install faiss-cpu") from e
        idx = faiss.IndexFlatIP(vectors.shape[1])
        idx.add(vectors.astype(np.float32))
        faiss.write_index(idx, str(d / "index.faiss"))
    return d


def load_index_from(dest: Path) -> LoadedIndex:
    d = Path(dest)
    if not (d / "manifest.json").is_file():
        raise FileNotFoundError(f"Индекс не найден: {d}. Сначала соберите его.")

    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(d / "vectors.npy")

    con = sqlite3.connect(d / "chunks.sqlite")
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(
            f"SELECT rowid, {', '.join(_COLUMNS)} FROM chunks ORDER BY rowid")
        rows = [dict(r) for r in cur.fetchall()]
    finally:
        con.close()

    faiss_index = None
    if manifest.get("use_faiss") and (d / "index.faiss").is_file():
        try:
            import faiss
            faiss_index = faiss.read_index(str(d / "index.faiss"))
        except ImportError:
            faiss_index = None
    return LoadedIndex(vectors=vectors, rows=rows, manifest=manifest,
                       faiss_index=faiss_index)
