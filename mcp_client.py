#!/usr/bin/env python3
"""Generic MCP client + synchronous bridge for the Day 18 agent.

Connects to the Day 18 monitor MCP server (server.py) — over HTTP to a running
`server.py --http` instance (default http://127.0.0.1:8766/mcp) or by spawning it
over stdio. Exposes the server's tools to the agent in DeepSeek function-calling
format and runs tool calls. NOT tied to the old Auth0 98-tool server.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

_HERE = Path(__file__).resolve().parent
_SERVER = str(_HERE / "mcp_server.py")
_SHUTDOWN = object()


class MCPBridgeError(Exception):
    pass


@asynccontextmanager
async def _open(url: str | None):
    if url:
        async with streamablehttp_client(url) as (read, write, _):
            yield read, write
    else:
        params = StdioServerParameters(command=sys.executable, args=[_SERVER],
                                       env=dict(os.environ))
        async with stdio_client(params) as (read, write):
            yield read, write


class SyncMCP:
    """One long-lived MCP session on a background event loop, used synchronously.

    `tools` is the server's tool list in DeepSeek format; `tool_specs` keeps the
    raw name/description pairs for the UI panel. `call(name, args)` runs a tool."""

    def __init__(self, url: str | None = None, start_timeout: float = 30.0) -> None:
        self._url = url
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._queue: asyncio.Queue | None = None
        self._ready: Future = Future()
        self.tools: list[dict] = []
        self.tool_specs: list[dict] = []
        self._serve_fut = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        try:
            self.tools, self.tool_specs = self._ready.result(timeout=start_timeout)
        except Exception as e:  # noqa: BLE001
            self.close()
            raise MCPBridgeError(f"Cannot connect to MCP monitor: {e}") from e

    async def _serve(self) -> None:
        self._queue = asyncio.Queue()
        try:
            async with _open(self._url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    ds_tools, specs = [], []
                    for t in resp.tools:
                        ds_tools.append({"type": "function", "function": {
                            "name": t.name,
                            "description": t.description or t.title or t.name,
                            "parameters": t.inputSchema}})
                        specs.append({"name": t.name,
                                      "description": t.description or t.title or t.name})
                    self._ready.set_result((ds_tools, specs))
                    while True:
                        item = await self._queue.get()
                        if item is _SHUTDOWN:
                            return
                        name, args, fut = item
                        try:
                            r = await session.call_tool(name, args or None)
                            text = "\n".join(getattr(b, "text", "") for b in r.content)
                            self._loop.call_soon_threadsafe(fut.set_result, text)
                        except Exception as e:  # noqa: BLE001
                            self._loop.call_soon_threadsafe(fut.set_exception, e)
        except Exception as e:  # noqa: BLE001
            if not self._ready.done():
                self._ready.set_exception(e)

    def call(self, name: str, arguments: dict | None = None, timeout: float = 300.0) -> str:
        if self._queue is None:
            raise MCPBridgeError("MCP session not ready.")
        fut: Future = Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, arguments or {}, fut))
        return fut.result(timeout=timeout)

    def close(self) -> None:
        try:
            if self._queue is not None:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, _SHUTDOWN)
                try:
                    self._serve_fut.result(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
