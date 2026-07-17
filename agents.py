#!/usr/bin/env python3
"""Sub-assistants + orchestrator for the developer assistant.

Four specialists, each with a narrow job:
  docs — RAG Q&A over the project docs (README/docs/schemas), with [Sn] citations
  git  — repo state via git_* MCP tools (branch/status/diff/log/changed)
  code — file navigation via fs_* MCP tools (list/read/grep), explains real code
  run  — project checks via run_checks (syntax-check tracked .py)

The orchestrator asks DeepSeek once which specialist should handle the message,
then delegates. `git/code/run` are day20 ChatAgents (function-calling over the
MCP tools, restricted by allowed_prefixes); `docs` is a thin RAG wrapper exposing
the same `.ask(text, on_event)` interface so routing is uniform.
"""

from __future__ import annotations

import json

import rag
from chat_agent import ChatAgent
from llm_client import LLMClient

# id -> (human description for the router, tool prefixes)  [docs has no MCP tools]
AGENTS: dict[str, tuple[str, list[str]]] = {
    "docs": ("Вопросы О ПРОЕКТЕ по документации: что он делает, архитектура, "
             "OAuth-флоу, политики безопасности (OWASP/PCI/NIST), HTTP API, схемы "
             "данных, как запускать и тестировать. Отвечает по README/docs/schemas.",
             []),
    "git": ("Состояние РЕПОЗИТОРИЯ: текущая git-ветка, git status, diff рабочего "
            "дерева, недавние коммиты, какие файлы изменены.", ["git_"]),
    "code": ("Навигация по КОДУ: список файлов, чтение конкретного файла, поиск по "
             "коду (grep), объяснение реализации по РЕАЛЬНЫМ файлам проекта.", ["fs_"]),
    "run": ("ПРОВЕРКИ проекта: синтаксическая проверка всех .py-файлов (run_checks).",
            ["run_"]),
}

_SPECIALIST_SYS = {
    "git": ("Ты git-ассистент проекта. Через инструменты git_* узнавай ветку, "
            "статус, diff, лог, изменённые файлы и кратко отвечай ПО-РУССКИ, "
            "опираясь ТОЛЬКО на реальный вывод инструментов. Не выдумывай."),
    "code": ("Ты код-ассистент проекта. Через инструменты fs_list/fs_read/fs_grep "
             "находи и читай РЕАЛЬНЫЕ файлы проекта и объясняй реализацию. Ссылайся "
             "на конкретные файлы и строки; не выдумывай код, которого не видел. "
             "Читай нужные файлы за МИНИМУМ вызовов и НЕ перечитывай один и тот же "
             "файл повторно — как только увидел нужный код, сразу давай ответ."),
    "run": ("Ты ассистент проверок. Вызови run_checks и кратко доложи ПО-РУССКИ, "
            "сколько файлов проверено и есть ли синтаксические ошибки."),
}

_ROUTER_SYS = (
    "Ты — маршрутизатор ассистента разработчика. По сообщению пользователя выбери "
    "ОДНОГО специалиста, который лучше всего ответит. Специалисты:\n{catalog}\n\n"
    "Верни СТРОГО JSON: {{\"agent\": \"<id>\", \"reason\": \"<кратко>\"}}. "
    "id — ровно один из: {ids}. Без markdown."
)


def _parse_json(text: str) -> dict:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(t[i:j + 1])
        except json.JSONDecodeError:
            pass
    return {}


class DocsAssistant:
    """RAG docs Q&A wrapped in the ChatAgent-compatible .ask() interface."""

    def __init__(self) -> None:
        self._cum = {"requests": 0, "prompt": 0, "completion": 0, "total": 0}

    def ask(self, text: str, on_event=None) -> dict:
        if on_event:
            on_event({"type": "tool_start", "name": "rag_search", "args": {"q": text}})
        res = rag.answer(text)
        u = res.get("usage") or {}
        p, c = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        if on_event:
            on_event({"type": "tool", "name": "rag_search", "ok": True,
                      "result": json.dumps({"sources": [s["url"] for s in res["sources"]]},
                                           ensure_ascii=False)})
            on_event({"type": "llm", "prompt": p, "completion": c})
        self._cum["requests"] += 1
        self._cum["prompt"] += p
        self._cum["completion"] += c
        self._cum["total"] += p + c
        # append a compact source list to the reply for CLI display
        reply = res["answer"]
        if res["sources"]:
            srcs = "  ".join(f"[{s['label']}] {s['url']}" for s in res["sources"])
            reply = f"{reply}\n\nИсточники: {srcs}"
        return {"reply": reply, "sources": res["sources"], "refused": res["refused"],
                "usage": {"turn": {"requests": 1, "prompt": p, "completion": c,
                                   "total": p + c}, "session": dict(self._cum)}}


class Orchestrator:
    """Routes each message to one specialist, then delegates."""

    def __init__(self, client: LLMClient, mcp, model: str = "deepseek-chat") -> None:
        self._client = client
        self.model = model
        self.docs = DocsAssistant()
        self.specialists: dict[str, object] = {"docs": self.docs}
        for aid, (_desc, prefixes) in AGENTS.items():
            if aid == "docs":
                continue
            self.specialists[aid] = ChatAgent(
                client, mcp, model=model, system=_SPECIALIST_SYS[aid],
                allowed_prefixes=prefixes, max_tool_loops=10)
        self._catalog = "\n".join(f"- {aid}: {desc}" for aid, (desc, _p) in AGENTS.items())

    def route(self, text: str) -> tuple[str, str, dict]:
        sys = _ROUTER_SYS.format(catalog=self._catalog, ids=", ".join(AGENTS))
        r = self._client.chat(
            [{"role": "system", "content": sys}, {"role": "user", "content": text}],
            model=self.model, temperature=0.1)
        d = _parse_json(r.content)
        agent = d.get("agent")
        if agent not in AGENTS:
            agent = "docs"   # safe default: answer from docs
        return agent, d.get("reason", ""), (r.usage or {})

    def handle(self, text: str, on_event=None, agent: str | None = None) -> dict:
        """Route (unless `agent` forced) and run the chosen specialist."""
        route_usage = {}
        if agent is None:
            agent, reason, route_usage = self.route(text)
            if on_event:
                on_event({"type": "route", "agent": agent, "reason": reason})
        wrapped = (lambda ev, a=agent: on_event({**ev, "agent": a})) if on_event else None
        out = self.specialists[agent].ask(text, on_event=wrapped)
        out["agent"] = agent
        out["route_usage"] = route_usage
        return out
