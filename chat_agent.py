#!/usr/bin/env python3
"""Day 19 chat agent — orchestrates the 5 Auth0 MCP servers as a pipeline.

Plain chat + function-calling over the merged tools of all 5 servers (via
MultiMCP). The agent composes the pipeline (create API → create client → grant
access → test → document) autonomously. The turn trace records BOTH the request
sent to the MCP server AND the server's response (shown in the UI).

Context freshness: cache of tool results is OFF by default (config changes during
work), so the agent re-reads current state instead of trusting old answers.
History self-heals from orphan tool_calls; a failed turn rolls back.
"""

from __future__ import annotations

import json
import time

from llm_client import LLMClient

SYSTEM = (
    "Ты — инженер по Auth0, который через MCP-инструменты управляет API, M2M-клиентами, "
    "доступом, тестирует выдачу скопов и готовит документацию. Доступны инструменты 5 "
    "серверов:\n"
    "• api_*  — Backend API (resource servers) и их скопы (create/list/get/update/add_scopes/remove_scopes/delete);\n"
    "• client_* — M2M-клиенты (create→id+secret, list/get/update/rotate_secret/delete);\n"
    "• access_* — доступ к API (grant/add_scopes/remove_scopes/revoke, list);\n"
    "• test_* — тест доступа: получить токен и проверить РЕАЛЬНЫЕ скопы (test_access, test_get_token);\n"
    "• doc_* — сохранить файл-конфиг в локальную папку (doc_save_config, doc_list).\n\n"
    "ПРАВИЛА:\n"
    "1) Выполняй задачу МАКСИМАЛЬНО ПОЛНО и автономно, цепочкой инструментов, БЕЗ лишних "
    "вопросов пользователю. Если данных не хватает — выбери разумные значения сам "
    "(например, сгенерируй identifier API, 10 скопов read/write, имя клиента).\n"
    "2) СЛЕДИ ЗА КОНТЕКСТОМ И СВЕЖЕСТЬЮ: конфигурация (API, скопы, клиент, грант) меняется по ходу "
    "работы — перед изменением/тестом/документом ПЕРЕЧИТЫВАЙ актуальное состояние нужными "
    "read-инструментами (api_get, client_get, access_list), не опирайся на устаревшие данные.\n"
    "3) Передавай данные между шагами явно: id/identifier API, client_id и client_secret из "
    "create — в access/test/doc. client_secret виден только при создании/ротации — сохрани и используй его.\n"
    "4) После цепочки кратко отчитайся по-русски: что создано/изменено, какие скопы реально выданы (по тесту), "
    "путь сохранённого файла. Числа и id бери из ответов инструментов, не выдумывай."
)


class ChatAgent:
    def __init__(self, client: LLMClient, mcp, model: str = "deepseek-chat",
                 temperature: float = 0.2, max_tool_loops: int = 12,
                 cache_enabled: bool = False, cache_ttl: float = 120.0,
                 system: str | None = None, allowed_prefixes: list[str] | None = None) -> None:
        self._client = client
        self._mcp = mcp
        self.model = model
        self.temperature = temperature
        self._max_tool_loops = max_tool_loops
        self.cache_enabled = cache_enabled      # OFF by default → always fresh config
        self.cache_ttl = cache_ttl
        self._system = system or SYSTEM
        # day20: per-agent tool subset — only tools whose name starts with one of
        # these prefixes are offered to this agent (None = all tools).
        self._allowed_prefixes = allowed_prefixes
        self._log: list[dict] = []
        # cumulative DeepSeek token usage across the whole session
        self._cum_prompt = 0
        self._cum_completion = 0
        self._cum_requests = 0

    # --- cache control ------------------------------------------------------
    def set_cache(self, enabled: bool | None = None, ttl: float | None = None) -> dict:
        if enabled is not None:
            self.cache_enabled = bool(enabled)
        if ttl is not None:
            self.cache_ttl = max(0.0, float(ttl))
        return {"cache_enabled": self.cache_enabled, "cache_ttl": self.cache_ttl}

    def _prune_tool_messages(self, now: float) -> int:
        cutoff = now - self.cache_ttl
        kept, dropped = [], 0
        for e in self._log:
            if e["tool"] and (not self.cache_enabled or e["ts"] < cutoff):
                dropped += 1
                continue
            kept.append(e)
        self._log = kept
        return dropped

    def _sanitize_entries(self, entries: list[dict]) -> list[dict]:
        out: list[dict] = []
        i, n = 0, len(entries)
        while i < n:
            e = entries[i]
            m = e["msg"]
            if m.get("role") == "assistant" and m.get("tool_calls"):
                ids = [tc.get("id") for tc in m["tool_calls"]]
                j = i + 1
                responded: dict = {}
                while j < n and entries[j]["msg"].get("role") == "tool":
                    responded[entries[j]["msg"].get("tool_call_id")] = entries[j]
                    j += 1
                if ids and all(cid in responded for cid in ids):
                    out.append(e)
                    out.extend(responded[cid] for cid in ids)
                i = j
            elif m.get("role") == "tool":
                i += 1
            else:
                out.append(e)
                i += 1
        return out

    def _payload(self) -> list[dict]:
        return [{"role": "system", "content": self._system}] + [e["msg"] for e in self._log]

    def _tools(self) -> list[dict]:
        if not self._allowed_prefixes:
            return self._mcp.tools
        return [t for t in self._mcp.tools
                if any(t["function"]["name"].startswith(p) for p in self._allowed_prefixes)]

    def ask(self, text: str, on_event=None) -> dict:
        """One specialist turn. If `on_event(ev)` is given, it is called live for
        each DeepSeek call (token usage) and each MCP tool call (request+response)
        — used for real-time streaming."""
        def emit(ev):
            if on_event:
                try:
                    on_event(ev)
                except Exception:  # noqa: BLE001
                    pass

        now = time.time()
        pruned = self._prune_tool_messages(now)
        self._log = self._sanitize_entries(self._log)
        snapshot = list(self._log)

        self._log.append({"msg": {"role": "user", "content": text}, "ts": now, "tool": False})
        tools = self._tools()
        trace: list[dict] = []
        llm_calls: list[dict] = []   # per-request DeepSeek token usage this turn
        reply = ""
        try:
            for _ in range(self._max_tool_loops):
                r = self._client.chat(self._payload(), model=self.model,
                                      temperature=self.temperature, tools=tools)
                u = r.usage or {}
                p = int(u.get("prompt_tokens", 0))
                c = int(u.get("completion_tokens", 0))
                llm_calls.append({"n": len(llm_calls) + 1, "prompt": p, "completion": c,
                                  "total": int(u.get("total_tokens", p + c))})
                emit({"type": "llm", "prompt": p, "completion": c})
                if not r.tool_calls:
                    reply = r.content
                    break
                self._log.append({"msg": r.raw_message or {
                    "role": "assistant", "content": r.content, "tool_calls": r.tool_calls},
                    "ts": now, "tool": True})
                for tc in r.tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    emit({"type": "tool_start", "name": name, "args": args})
                    try:
                        out = self._mcp.call(name, args)
                        ok = True
                    except Exception as e:  # noqa: BLE001
                        out = json.dumps({"error": str(e)}, ensure_ascii=False)
                        ok = False
                    # trace records BOTH the request (name/args) and the response (out)
                    trace.append({"name": name, "args": args, "ok": ok,
                                  "result": out[:4000]})
                    emit({"type": "tool", "name": name, "args": args, "ok": ok, "result": out[:2000]})
                    self._log.append({"msg": {"role": "tool", "tool_call_id": tc.get("id"),
                                              "content": out[:30000]}, "ts": now, "tool": True})
            else:
                # tool budget exhausted — force ONE final answer with tools OFF
                # so the agent synthesizes from what it already gathered instead
                # of returning a "limit reached" stub.
                rf = self._client.chat(
                    self._payload() + [{"role": "user", "content":
                        "Достаточно инструментов. Дай окончательный ответ по уже "
                        "полученным данным, не вызывая новых инструментов."}],
                    model=self.model, temperature=self.temperature)
                uu = rf.usage or {}
                llm_calls.append({"n": len(llm_calls) + 1,
                                  "prompt": int(uu.get("prompt_tokens", 0)),
                                  "completion": int(uu.get("completion_tokens", 0)),
                                  "total": int(uu.get("total_tokens", 0))})
                reply = rf.content or reply or "(нет ответа)"
        except Exception:
            self._log = snapshot
            raise
            self._log = snapshot
            raise

        self._log.append({"msg": {"role": "assistant", "content": reply}, "ts": now, "tool": False})

        # token statistics: per DeepSeek request + total for this whole turn + session
        tp = sum(c["prompt"] for c in llm_calls)
        tc = sum(c["completion"] for c in llm_calls)
        tt = sum(c["total"] for c in llm_calls)
        self._cum_prompt += tp
        self._cum_completion += tc
        self._cum_requests += len(llm_calls)
        usage = {
            "requests": llm_calls,
            "turn": {"requests": len(llm_calls), "prompt": tp, "completion": tc, "total": tt},
            "session": {"requests": self._cum_requests, "prompt": self._cum_prompt,
                        "completion": self._cum_completion,
                        "total": self._cum_prompt + self._cum_completion},
        }
        return {"reply": reply, "tool_calls": trace, "cache_pruned": pruned, "usage": usage}
