#!/usr/bin/env python3
"""Configuration for the Day 31 developer assistant (DeepSeek harness).

The assistant works OVER a target project (default: /home/denis/sso-auth0):
  • RAG over its README.md + docs/*.md + schemas/*  (docs sub-assistant);
  • MCP git/file/run tools run with cwd = the target project.

LLM everywhere is cloud DeepSeek. Retrieval embeddings are local fastembed
(offline). Secrets come from .env (DEEPSEEK_API_KEY), never from source.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

HERE = Path(__file__).resolve().parent

# --- target project ---------------------------------------------------------
TARGET_PROJECT = Path(os.getenv("TARGET_PROJECT", "/home/denis/sso-auth0")).resolve()
# folders/globs of the target whose docs go into the RAG corpus
DOC_GLOBS = ["README.md", "docs/*.md", "schemas/*.json", "schemas/*.yaml",
             "schemas/*.yml"]

# --- local RAG index (project-specific; gitignored) -------------------------
INDEX_DIR = HERE / "index" / "project"
CACHE_DIR = HERE / "cache"                      # embedding cache (by hash)
CACHE_DIR.mkdir(exist_ok=True)
CORPUS_TITLE = "sso-auth0 project documentation"

# --- chunking (sentence-based) ----------------------------------------------
CHUNK_TARGET = int(os.getenv("CHUNK_TARGET", "260"))
CHUNK_MIN = int(os.getenv("CHUNK_MIN", "180"))
CHUNK_MAX = int(os.getenv("CHUNK_MAX", "340"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "70"))

# --- embeddings (fastembed, local, offline) ---------------------------------
EMBEDDERS = {
    "fastembed": ("fastembed", "BAAI/bge-small-en-v1.5", 384),
}
DEFAULT_EMBEDDER = "fastembed"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")  # only if ollama backend

# --- retrieval + rerank -----------------------------------------------------
RETRIEVE_K_BEFORE = int(os.getenv("RETRIEVE_K_BEFORE", "24"))   # candidates before rerank
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "1") != "0"
RERANK_STAGE1_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_STAGE2_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2"
CROSS_ENCODER_MODEL = RERANK_STAGE1_MODEL
RERANK_STAGE1_KEEP = int(os.getenv("RERANK_STAGE1_KEEP", "12"))
RERANK_K_AFTER = int(os.getenv("RERANK_K_AFTER", "6"))
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "0.02"))
RERANK_DEDUP_BY_URL = False   # small corpus: allow several chunks from one file

# threshold below which the docs assistant refuses ("not in the docs")
ANSWER_MIN_SCORE = float(os.getenv("ANSWER_MIN_SCORE", "0.03"))

# --- LLM (cloud DeepSeek) ---------------------------------------------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# MCP server file (spawned as a stdio subprocess by the REPL)
MCP_SERVER = HERE / "mcp_server.py"
