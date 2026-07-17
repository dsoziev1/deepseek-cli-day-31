#!/usr/bin/env python3
"""Чанкинг по предложениям, 200-300 символов, перекрытие ~30% (День 25).

По условию задачи: чанк = группа целых предложений размером 200-300 символов
с достаточным перекрытием. Реализация:

  1. Текст страницы уже разбит на «строки»-блоки (абзацы, заголовки, пункты
     списков) — каждую дополнительно режем на предложения. Границы только на
     концах предложений и на границах блоков (заголовок не склеивается с
     абзацем).
  2. Предложение длиннее CHUNK_MAX (300) жёстко режем по границе слов на
     куски ≤300 — иначе в 300 символов оно бы не уместилось.
  3. Жадно набираем предложения в чанк, пока не наберём ~CHUNK_TARGET (250)
     и не выходя за CHUNK_MAX (300).
  4. Следующий чанк начинаем, «отступив назад» на ~CHUNK_OVERLAP (75) символов
     — последние предложения предыдущего чанка попадают и в следующий
     (скользящее окно по предложениям).

Метаданные чанка адаптированы под веб-источник: url, title, section
(вместо file/страниц у PDF в дне 21).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from config import CHUNK_TARGET, CHUNK_MIN, CHUNK_MAX, CHUNK_OVERLAP, CORPUS_TITLE

# Граница предложения: .!?:; + пробел + начало нового (заглавная/кавычка/цифра).
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9"“«(\[])')


@dataclass
class Chunk:
    chunk_id: str
    source: str            # название корпуса (Auth0 Documentation)
    url: str               # ссылка на страницу-источник
    title: str             # заголовок страницы
    section: str           # верхняя категория (authenticate/secure/api/…)
    char_count: int
    text: str

    def to_row(self) -> dict:
        return asdict(self)


def _split_sentences(text: str) -> list[str]:
    """Строки-блоки -> предложения (границы блоков сохраняем)."""
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for s in _SENT_SPLIT.split(line):
            s = s.strip()
            if s:
                units.append(s)
    return units


def _hard_split(sent: str, max_chars: int) -> list[str]:
    """Разрезать слишком длинное предложение по границе слов на куски ≤max_chars."""
    if len(sent) <= max_chars:
        return [sent]
    words = sent.split(" ")
    pieces, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_chars:
            pieces.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_page(text: str) -> list[str]:
    """Текст одной страницы -> список текстов-чанков (200-300 симв., overlap)."""
    # units: предложения, длинные — заранее дорезаны до CHUNK_MAX
    units: list[str] = []
    for s in _split_sentences(text):
        units.extend(_hard_split(s, CHUNK_MAX))
    if not units:
        return []

    chunks: list[str] = []
    i = 0
    n = len(units)
    while i < n:
        parts: list[str] = []
        cur = 0
        j = i
        while j < n:
            add = len(units[j]) + (1 if parts else 0)
            if parts and cur + add > CHUNK_MAX:
                break
            parts.append(units[j])
            cur += add
            j += 1
            if cur >= CHUNK_TARGET:      # набрали целевой размер
                break
        text = " ".join(parts)
        # из-за overlap короткий чанк может целиком войти в предыдущий — пропускаем
        if not (chunks and text in chunks[-1]):
            chunks.append(text)
        if j >= n:
            break
        # перекрытие: отступаем назад на ~CHUNK_OVERLAP символов (целые предложения)
        back, ov, k = 0, 0, j - 1
        while k > i and ov < CHUNK_OVERLAP:
            ov += len(units[k]) + 1
            k -= 1
            back += 1
        i = max(i + 1, j - back)
    return chunks


def build_chunks(pages: list[dict], source: str = CORPUS_TITLE,
                 id_prefix: str = "auth0__sentences") -> list[Chunk]:
    """pages.jsonl (список dict с url/title/section/text) -> список Chunk."""
    out: list[Chunk] = []
    seq = 0
    for p in pages:
        for text in chunk_page(p["text"]):
            out.append(Chunk(
                chunk_id=f"{id_prefix}__{seq:06d}",
                source=source,
                url=p["url"],
                title=p.get("title", ""),
                section=p.get("section", ""),
                char_count=len(text),
                text=text,
            ))
            seq += 1
    return out
