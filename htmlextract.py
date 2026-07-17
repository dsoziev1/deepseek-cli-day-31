#!/usr/bin/env python3
"""Извлечение чистого текста из HTML-страницы Auth0 docs (День 25).

Страницы Auth0 — тяжёлые server-rendered Next.js (~5 МБ). Основной контент
лежит в <main id="content-container">, но:
  * инлайновые <a>/<span>/<code> при наивном get_text('\\n') рвут предложения
    посреди фразы («...built on top of the / framework»);
  * вокруг статьи — навигация, боковое оглавление (TOC), хлебные крошки,
    виджеты обратной связи, футер.

Подход: убираем служебные контейнеры, затем собираем текст ТОЛЬКО из
«листовых» блочных элементов (p, li, h1-h6, blockquote, td...), внутри которых
нет вложенных блоков. get_text(' ') по такому листу естественно склеивает
инлайновые ссылки в цельное предложение. Код-блоки <pre> отбрасываем —
для чанкинга по предложениям они бесполезны и только мусорят.

На выходе: title (из <h1>), section (верхняя категория из URL) и text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString

# Инлайновые элементы — НЕ рвут строку, их текст склеивается в одно
# предложение с соседним текстом (ссылки, код, выделения и т.п.).
_INLINE_TAGS = {"a", "code", "span", "strong", "em", "b", "i", "u", "s",
                "sup", "sub", "small", "mark", "abbr", "kbd", "time", "label",
                "q", "cite", "data", "var", "samp", "wbr", "tt", "font",
                "ins", "del", "big", "nobr", "button"}
# ^ button тоже инлайн: Auth0 оборачивает глоссарные термины
#   (<button><span class="tooltip">OpenID</span></button>) в кнопки-подсказки;
#   их текст — часть предложения. UI-кнопки ("Copy") отсекает фильтр шума.

# Контейнеры-обёртки, которые сносим целиком (навигация/оформление/виджеты).
_DROP_TAGS = ["script", "style", "svg", "nav", "aside", "footer", "header",
              "form", "noscript", "iframe", "template"]

# Строки-шумы (кнопки, футеры, виджеты) — выкидываем по точному совпадению.
_NOISE_EXACT = {
    "copy", "copied", "copied!", "was this helpful?", "yes", "no",
    "edit this page", "edit on github", "give feedback", "sitemap",
    "on this page", "in this article", "table of contents",
    "expand all", "collapse all", "back to top", "print",
}
_NOISE_SUBSTR = ("was this article helpful", "provide feedback",
                 "sign up for", "start building", "get started for free")


@dataclass
class Extracted:
    title: str
    section: str
    text: str


def _section_from_url(url: str) -> str:
    """Верхняя категория из пути: /docs/authenticate/... -> 'authenticate'."""
    m = re.search(r"/docs/([^/?#]+)", url)
    seg = m.group(1) if m else ""
    # /docs/api/... — справочник API; всё остальное — гайды по категориям
    return seg or "docs"


def _clean_line(s: str) -> str:
    # убираем zero-width/якорные маркеры заголовков и схлопываем пробелы
    s = s.replace("​", "").replace("­", "")
    return re.sub(r"\s+", " ", s).strip()


def _is_noise(line: str) -> bool:
    low = line.lower()
    if low in _NOISE_EXACT:
        return True
    if any(sub in low for sub in _NOISE_SUBSTR):
        return True
    return False


def extract(html: str, url: str) -> Extracted:
    soup = BeautifulSoup(html, "html.parser")

    # Заголовок статьи (до вырезания контейнеров).
    h1 = soup.find("h1")
    title = _clean_line(h1.get_text(" ")) if h1 else ""
    if not title:
        t = soup.find("title")
        title = _clean_line(t.get_text(" ")) if t else url

    # Контейнер контента.
    main = soup.find("main", id="content-container") or soup.find("main") or soup.body
    if main is None:
        return Extracted(title=title, section=_section_from_url(url), text="")

    # Сносим служебные обёртки и боковое оглавление (id/class со словом sidebar).
    for tag in main.find_all(_DROP_TAGS):
        tag.decompose()
    for sb in main.select('[id*="sidebar"], [class*="sidebar"], [class*="breadcrumb"], '
                           '[aria-label="Breadcrumb"], [class*="toc"]'):
        sb.decompose()
    # Код-блоки не нужны для sentence-RAG.
    for pre in main.find_all("pre"):
        pre.decompose()

    # Рекурсивный обход: инлайновые узлы копятся в текущую строку, блочные —
    # рвут строку. Так ссылки/код не разрезают предложение, а текст из <div>
    # (Auth0 часто не оборачивает абзацы в <p>) не теряется.
    lines: list[str] = []
    seen: set[str] = set()
    buf: list[str] = []

    def flush():
        if not buf:
            return
        line = _clean_line("".join(buf))
        buf.clear()
        if not line or _is_noise(line):
            return
        key = line.lower()
        if key in seen:          # дедуп повторяющихся подписей/кнопок
            return
        seen.add(key)
        lines.append(line)

    def walk(node):
        for child in node.children:
            if isinstance(child, NavigableString):
                buf.append(str(child))
            elif child.name in _INLINE_TAGS:
                walk(child)               # та же строка
            elif child.name == "br":
                flush()
            else:                          # блочный элемент — граница строки
                flush()
                walk(child)
                flush()

    walk(main)
    flush()

    text = "\n".join(lines).strip()
    return Extracted(title=title, section=_section_from_url(url), text=text)
