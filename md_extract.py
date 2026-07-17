#!/usr/bin/env python3
"""Очистка markdown-версии страницы Auth0 docs (День 25).

Auth0 отдаёт чистый markdown по тому же URL с суффиксом `.md`
(напр. .../openid-connect-protocol.md) — на порядки чище и легче, чем 5-МБ
HTML. Здесь мы приводим этот MDX-markdown к «плоскому» тексту для чанкинга:

  * срезаем повторяющуюся шапку-boilerplate (Documentation Index …);
  * MDX/HTML-теги (<Tooltip ...>OpenID</Tooltip>) заменяем их внутренним
    текстом; самозакрывающиеся (<Image/>) выбрасываем;
  * ссылки [текст](url) -> текст; картинки ![alt](url) -> убираем;
  * блоки кода ``` ``` выбрасываем (для sentence-RAG бесполезны);
  * снимаем markdown-разметку (#, *, _, `, |), схлопываем пустые строки.

На выходе Extracted(title, section, text) — тот же контракт, что у
htmlextract.extract(), чтобы crawl/chunking не различали источник.
"""

from __future__ import annotations

import re

from htmlextract import Extracted, _section_from_url, _clean_line

# Шапка-boilerplate, повторяется на каждой странице.
_BOILERPLATE = (
    "## Documentation Index",
    "Fetch the complete documentation index",
    "Use this file to discover all available pages",
)

_FENCE = re.compile(r"^\s*`{3,}")                     # ``` или ```` — блок кода
# Начало встроенного MDX/JS-компонента (export const X = (...) => { ... };).
_JS_START = re.compile(r"^\s*export\s+(default\s+)?(const|function|let|var|class)\b"
                       r"|^\s*const\s+[A-Za-z_$][\w$]*\s*=\s*(\(|function|\{)")
_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")            # ![alt](url)
_EMPTY_LINK = re.compile(r"\[\s*\]\([^)]*\)")         # [](url) — пустой badge-линк
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")          # [text](url) -> text
_SELF_TAG = re.compile(r"<[A-Za-z][^>]*/>")           # <Image .../>
_TAG = re.compile(r"</?[A-Za-z][^>]*>")               # <Tooltip ...> / </Tooltip>
_EMPH = re.compile(r"(\*\*|\*|__|~~|`)")              # ** * __ ~~ `
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")           # ## Heading
_QUOTE = re.compile(r"^\s{0,3}>\s?")                  # > blockquote
_LIST = re.compile(r"^\s{0,3}[-*+]\s+|^\s{0,3}\d+\.\s+")  # маркеры списка
_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")    # | --- | --- |


def clean_markdown(md: str, url: str, keep_code: bool = False) -> Extracted:
    """keep_code=True — сохранять содержимое ```-блоков (для SDK-репозиториев,
    где ценность именно в примерах кода). Строки кода берём как есть, без
    markdown-обработки и без дедупа (одинаковые `}`/`using` — это нормально)."""
    title = ""
    out: list[str] = []
    seen: set[str] = set()
    in_fence = False
    brace_depth = 0                          # >0 пока внутри JS/JSX-компонента

    for raw in md.splitlines():
        line = raw.rstrip()

        if _FENCE.match(line):              # граница ```-блока
            in_fence = not in_fence
            continue
        if in_fence:
            if keep_code and line.strip():  # сохраняем строку кода как есть
                out.append(line)
            continue

        # Встроенные MDX-компоненты (export const … => { … };) — по балансу {}.
        if brace_depth == 0 and _JS_START.match(line):
            brace_depth = line.count("{") - line.count("}")
            continue
        if brace_depth > 0:
            brace_depth += line.count("{") - line.count("}")
            continue

        # заголовок статьи — первый '# ' верхнего уровня
        if not title:
            m = re.match(r"^\s{0,3}#\s+(.+)$", line)
            if m:
                title = _clean_line(m.group(1))

        line = _QUOTE.sub("", line)         # снять '>' у цитат/описания
        stripped = line.strip()
        if not stripped:
            continue
        if any(b in stripped for b in _BOILERPLATE):
            continue
        if _TABLE_SEP.match(stripped):      # разделитель таблицы '|---|'
            continue

        # разметка -> текст
        line = _HEADING.sub("", line)
        line = _LIST.sub("", line)
        line = _IMG.sub("", line)
        line = _EMPTY_LINK.sub("", line)
        line = _LINK.sub(r"\1", line)
        line = _SELF_TAG.sub("", line)
        line = _TAG.sub("", line)
        line = _EMPH.sub("", line)
        line = line.replace("|", " ")       # ячейки таблиц -> текст
        line = _clean_line(line)
        if not line:
            continue

        key = line.lower()
        if key in seen:                     # дедуп повторов
            continue
        seen.add(key)
        out.append(line)

    text = "\n".join(out).strip()
    if not title:
        title = url.rsplit("/", 1)[-1].replace("-", " ").title()
    return Extracted(title=title, section=_section_from_url(url), text=text)
