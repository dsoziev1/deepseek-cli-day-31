#!/usr/bin/env python3
"""Developer-assistant CLI REPL (DeepSeek harness for a target project).

A terminal assistant (like Claude Code, but on DeepSeek) with slash commands and
an orchestrator that routes free-text questions to one of four sub-assistants:
docs (RAG), git, code, run. Answers stream live to the terminal.

Usage:
    python3 assistant.py [--target /path/to/project]

Type /help for commands, or just ask a question in plain language.
"""

from __future__ import annotations

import argparse
import os
import sys


# --- parse args early so --target is set BEFORE config is imported ----------
def _parse_args():
    ap = argparse.ArgumentParser(description="Developer assistant (DeepSeek).")
    ap.add_argument("--target", help="Project the assistant works over "
                    "(default: $TARGET_PROJECT or /home/denis/sso-auth0).")
    return ap.parse_args()


_ARGS = _parse_args()
if _ARGS.target:
    os.environ["TARGET_PROJECT"] = _ARGS.target
os.environ.setdefault("DEEPSEEK_LOG_BODIES", "0")   # quiet by default in the REPL

import config                     # noqa: E402
import ingest                     # noqa: E402
from agents import AGENTS, Orchestrator  # noqa: E402
from llm_client import LLMClient  # noqa: E402
from mcp_client import SyncMCP    # noqa: E402

# ANSI
B, DIM, GRN, YEL, CYN, RST = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"

HELP = f"""{B}Команды:{RST}
  {CYN}/help{RST} [вопрос]     без аргумента — эта справка; с вопросом — ответ по докам проекта
  {CYN}/ask{RST} <вопрос>      спросить docs-ассистента (RAG по README/docs/schemas)
  {CYN}/branch{RST}            текущая git-ветка проекта
  {CYN}/status{RST}            git status
  {CYN}/diff{RST} [path]       diff рабочего дерева (опц. один путь)
  {CYN}/log{RST} [n]           последние n коммитов (по умолч. 10)
  {CYN}/files{RST} [subdir]    список файлов проекта
  {CYN}/read{RST} <path>       показать файл
  {CYN}/grep{RST} <шаблон>     поиск по коду
  {CYN}/check{RST}             синтаксическая проверка всех .py
  {CYN}/agents{RST}            список суб-ассистентов
  {CYN}/reindex{RST}           пересобрать RAG-индекс докладной базы
  {CYN}/reset{RST}             очистить контекст диалога
  {CYN}/target{RST}            показать целевой проект
  {CYN}/quit{RST}              выход
{DIM}Просто напишите вопрос без слэша — оркестратор сам выберет нужного ассистента.{RST}"""


def _emit(ev: dict) -> None:
    """Print a live stream event compactly."""
    t = ev.get("type")
    if t == "route":
        print(f"{DIM}  · роутинг → {ev.get('agent')}: {ev.get('reason','')}{RST}")
    elif t == "tool_start":
        args = ev.get("args") or {}
        astr = ", ".join(f"{k}={v}" for k, v in args.items())
        print(f"{DIM}  · {ev.get('agent','')}: {ev.get('name')}({astr}){RST}")
    elif t == "tool":
        ok = "ok" if ev.get("ok", True) else "err"
        print(f"{DIM}  ·   → {ev.get('name')} [{ok}]{RST}")


class Repl:
    def __init__(self) -> None:
        if not config.DEEPSEEK_API_KEY:
            sys.exit("DEEPSEEK_API_KEY не задан (см. .env.example).")
        self.client = LLMClient(config.DEEPSEEK_API_KEY,
                                base_url=config.DEEPSEEK_BASE_URL, log_bodies=False)
        self.mcp = SyncMCP()   # spawns mcp_server.py (stdio), cwd = target project
        self.orch = Orchestrator(self.client, self.mcp, model=config.DEEPSEEK_MODEL)
        self._ensure_index()

    def _ensure_index(self) -> None:
        if not (config.INDEX_DIR / "manifest.json").exists():
            print(f"{YEL}Индекс не найден — собираю по {config.TARGET_PROJECT} …{RST}")
            s = ingest.reindex()
            print(f"{GRN}Готово: {s['files']} файлов → {s['chunks']} чанков.{RST}")

    # --- direct MCP helpers -------------------------------------------------
    def _tool(self, name: str, args: dict | None = None) -> None:
        try:
            print(self.mcp.call(name, args or {}))
        except Exception as e:  # noqa: BLE001
            print(f"{YEL}ошибка инструмента {name}: {e}{RST}")

    def _dispatch(self, line: str) -> bool:
        """Return False to exit the loop."""
        parts = line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            return False
        elif cmd == "/help":
            if arg:
                self._answer(arg, agent="docs")
            else:
                print(HELP)
        elif cmd == "/ask":
            self._answer(arg or "", agent="docs")
        elif cmd == "/branch":
            self._tool("git_branch")
        elif cmd == "/status":
            self._tool("git_status")
        elif cmd == "/diff":
            self._tool("git_diff", {"path": arg} if arg else {})
        elif cmd == "/log":
            self._tool("git_log", {"n": int(arg)} if arg.isdigit() else {})
        elif cmd == "/files":
            self._tool("fs_list", {"subdir": arg} if arg else {})
        elif cmd == "/read":
            self._tool("fs_read", {"path": arg})
        elif cmd == "/grep":
            self._tool("fs_grep", {"pattern": arg})
        elif cmd == "/check":
            self._tool("run_checks")
        elif cmd == "/agents":
            for aid, (desc, _p) in AGENTS.items():
                print(f"  {CYN}{aid}{RST} — {desc}")
        elif cmd == "/reindex":
            s = ingest.reindex()
            print(f"{GRN}Переиндексировано: {s['files']} файлов → {s['chunks']} чанков.{RST}")
        elif cmd == "/reset":
            self.orch = Orchestrator(self.client, self.mcp, model=config.DEEPSEEK_MODEL)
            print(f"{DIM}Контекст очищен.{RST}")
        elif cmd == "/target":
            print(f"  {config.TARGET_PROJECT}")
        else:
            print(f"{YEL}Неизвестная команда {cmd}. /help — список.{RST}")
        return True

    def _answer(self, text: str, agent: str | None = None) -> None:
        if not text:
            print(f"{YEL}Пустой вопрос.{RST}")
            return
        try:
            out = self.orch.handle(text, on_event=_emit, agent=agent)
        except Exception as e:  # noqa: BLE001
            print(f"{YEL}ошибка: {e}{RST}")
            return
        print(f"\n{B}{out['reply']}{RST}")
        u = (out.get("usage") or {}).get("turn") or {}
        if u:
            print(f"{DIM}[{out['agent']}] токены: prompt {u.get('prompt',0)} + "
                  f"completion {u.get('completion',0)} = {u.get('total',0)}{RST}")

    def run(self) -> None:
        print(f"{B}sso-dev assistant{RST} {DIM}(DeepSeek) — проект: {config.TARGET_PROJECT}{RST}")
        print(f"{DIM}/help — команды. Просто задайте вопрос о проекте.{RST}\n")
        try:
            while True:
                try:
                    line = input(f"{GRN}sso-dev>{RST} ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line:
                    continue
                if line.startswith("/"):
                    if not self._dispatch(line):
                        break
                else:
                    self._answer(line)
        finally:
            self.mcp.close()
            print(f"{DIM}Пока!{RST}")


if __name__ == "__main__":
    Repl().run()
