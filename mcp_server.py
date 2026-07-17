#!/usr/bin/env python3
"""MCP server exposing read-only project tools for the developer assistant.

All tools operate on TARGET_PROJECT (default /home/denis/sso-auth0). Built on the
day20 mcpbase (stdio by default, `--http` for a standalone instance).

Tools:
  git_branch          — current branch (the task's MCP minimum)
  git_status          — porcelain status
  git_diff [path]     — working-tree diff (optionally one path)
  git_log [n]         — recent commits (oneline)
  git_changed_files   — list of modified/untracked files
  fs_list [subdir]    — tracked files (git ls-files) under an optional subdir
  fs_read {path}      — read one file (path confined to the project)
  fs_grep {pattern}   — search tracked files for a pattern
  run_checks          — syntax-check every tracked .py (pure read: compile(), no pyc)

Nothing here mutates the repository.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import mcpbase
from config import TARGET_PROJECT

logger = mcpbase.make_logger("proj")
ROOT = Path(TARGET_PROJECT)

MAX_BYTES = 24_000        # cap on a single file read / diff (fits one tool result)
MAX_LIST = 800            # cap on file listings
MAX_GREP = 200            # cap on grep hits


def _git(args: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                          text=True, timeout=timeout)


def _safe_path(rel: str) -> Path:
    """Resolve a project-relative path, refusing anything outside the project."""
    p = (ROOT / rel).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise ValueError(f"path escapes project: {rel}")
    return p


# --- git --------------------------------------------------------------------
def git_branch(_args: dict) -> dict:
    r = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    if r.returncode != 0:
        return {"error": r.stderr.strip() or "not a git repository", "project": str(ROOT)}
    return {"branch": r.stdout.strip(), "project": str(ROOT)}


def git_status(_args: dict) -> dict:
    r = _git(["status", "--short", "--branch"])
    return {"status": r.stdout.rstrip() or "(clean)"}


def git_diff(args: dict) -> dict:
    path = args.get("path")
    cmd = ["diff"]
    if path:
        _safe_path(path)   # validate
        cmd.append(path)
    r = _git(cmd, timeout=20)
    out = r.stdout
    truncated = len(out) > MAX_BYTES
    return {"diff": out[:MAX_BYTES] or "(no changes)", "truncated": truncated}


def git_log(args: dict) -> dict:
    n = int(args.get("n", 10))
    r = _git(["log", f"-{max(1, min(n, 50))}", "--oneline", "--decorate"])
    return {"log": r.stdout.rstrip() or "(no commits)"}


def git_changed_files(_args: dict) -> dict:
    r = _git(["status", "--porcelain"])
    files = []
    for line in r.stdout.splitlines():
        if len(line) > 3:
            files.append({"state": line[:2].strip(), "path": line[3:]})
    return {"count": len(files), "files": files}


# --- files ------------------------------------------------------------------
def fs_list(args: dict) -> dict:
    subdir = args.get("subdir", "")
    if subdir:
        _safe_path(subdir)
    r = _git(["ls-files", subdir] if subdir else ["ls-files"])
    files = [f for f in r.stdout.splitlines() if f]
    if not files and r.returncode != 0:  # not a git repo → walk
        base = _safe_path(subdir) if subdir else ROOT
        files = [str(p.relative_to(ROOT)) for p in sorted(base.rglob("*"))
                 if p.is_file()][:MAX_LIST]
    return {"count": len(files), "files": files[:MAX_LIST],
            "truncated": len(files) > MAX_LIST}


def fs_read(args: dict) -> dict:
    rel = args.get("path")
    if not rel:
        return {"error": "path is required"}
    p = _safe_path(rel)
    if not p.is_file():
        return {"error": f"not a file: {rel}"}
    data = p.read_text(encoding="utf-8", errors="ignore")
    return {"path": rel, "bytes": len(data), "truncated": len(data) > MAX_BYTES,
            "content": data[:MAX_BYTES]}


def fs_grep(args: dict) -> dict:
    pattern = args.get("pattern")
    if not pattern:
        return {"error": "pattern is required"}
    r = _git(["grep", "-n", "-I", "--", pattern], timeout=20)
    hits = [ln for ln in r.stdout.splitlines() if ln][:MAX_GREP]
    return {"count": len(hits), "hits": hits, "truncated": len(hits) >= MAX_GREP}


# --- run checks (pure read: compile, no bytecode written) -------------------
def run_checks(_args: dict) -> dict:
    r = _git(["ls-files", "*.py"])
    pyfiles = [f for f in r.stdout.splitlines() if f.endswith(".py")]
    errors = []
    for rel in pyfiles:
        p = ROOT / rel
        try:
            compile(p.read_text(encoding="utf-8", errors="ignore"), rel, "exec")
        except SyntaxError as e:
            errors.append({"file": rel, "line": e.lineno, "msg": e.msg})
    return {"checked": len(pyfiles), "syntax_errors": errors,
            "ok": not errors}


TOOLS = [
    mcpbase.Tool("git_branch", "Current git branch of the project.",
                 {"type": "object", "properties": {}, "additionalProperties": False},
                 git_branch),
    mcpbase.Tool("git_status", "Short git status (with branch line).",
                 {"type": "object", "properties": {}, "additionalProperties": False},
                 git_status),
    mcpbase.Tool("git_diff", "Working-tree diff, optionally for one path.",
                 {"type": "object", "properties": {"path": {"type": "string"}},
                  "additionalProperties": False}, git_diff),
    mcpbase.Tool("git_log", "Recent commits (oneline). Arg n (default 10, max 50).",
                 {"type": "object", "properties": {"n": {"type": "integer"}},
                  "additionalProperties": False}, git_log),
    mcpbase.Tool("git_changed_files", "List of modified/untracked files.",
                 {"type": "object", "properties": {}, "additionalProperties": False},
                 git_changed_files),
    mcpbase.Tool("fs_list", "List tracked files, optionally under a subdir.",
                 {"type": "object", "properties": {"subdir": {"type": "string"}},
                  "additionalProperties": False}, fs_list),
    mcpbase.Tool("fs_read", "Read one project file (path confined to the project).",
                 {"type": "object", "properties": {"path": {"type": "string"}},
                  "required": ["path"], "additionalProperties": False}, fs_read),
    mcpbase.Tool("fs_grep", "Search tracked files for a pattern (git grep).",
                 {"type": "object", "properties": {"pattern": {"type": "string"}},
                  "required": ["pattern"], "additionalProperties": False}, fs_grep),
    mcpbase.Tool("run_checks", "Syntax-check every tracked .py file (no side effects).",
                 {"type": "object", "properties": {}, "additionalProperties": False},
                 run_checks),
]


if __name__ == "__main__":
    mcpbase.run(mcpbase.build_server("project-tools", TOOLS, logger), logger,
                default_port=8830)
