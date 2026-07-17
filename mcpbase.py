#!/usr/bin/env python3
"""Shared base for the Day 19 MCP servers.

Each of the 5 servers (api / clients / access / test / docs) defines a list of
Tool(name, description, schema, handler) and calls run(). This module wires the
low-level MCP Server (list_tools / call_tool), runs stdio or a standalone HTTP
instance (--http --port), and logs the FULL HTTP request/response over HTTP
(secrets masked). No LLM here — pure tool servers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import dataclass
from typing import Callable

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

import logutil


def make_logger(tag: str) -> logging.Logger:
    lg = logging.getLogger(f"day19.{tag}")
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter(f"%(asctime)s [{tag}] %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    return lg


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    handler: Callable[[dict], object]   # sync, runs in a worker thread
    title: str = ""
    read_only: bool = True


def build_server(server_name: str, tools: list[Tool], logger: logging.Logger) -> Server:
    server = Server(server_name)
    by_name = {t.name: t for t in tools}

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        logger.info("MCP REQUEST [client -> server]: list_tools -> %d tools", len(tools))
        return [types.Tool(
            name=t.name, title=t.title or t.name, description=t.description,
            inputSchema=t.schema,
            annotations=types.ToolAnnotations(readOnlyHint=t.read_only, destructiveHint=False),
        ) for t in tools]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
        logger.info("MCP REQUEST [client -> server]: call_tool %s args=%s",
                    name, logutil.format_body(arguments or {}).strip())
        t = by_name.get(name)
        if t is None:
            return [types.TextContent(type="text", text=json.dumps({"error": f"unknown tool {name}"}))]
        try:
            result = await asyncio.to_thread(t.handler, arguments or {})
        except Exception as e:  # noqa: BLE001 — surface as data, keep server alive
            result = {"error": str(e)}
        text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
        logger.info("MCP RESPONSE [server -> client]: %s -> %d chars", name, len(text))
        return [types.TextContent(type="text", text=text)]

    return server


# --- HTTP transport with full request/response logging ----------------------
def _http_logging_middleware(inner, logger: logging.Logger):
    async def wrapped(scope, receive, send):
        if scope.get("type") != "http":
            return await inner(scope, receive, send)
        chunks: list[bytes] = []
        more = True
        while more:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            more = msg.get("more_body", False)
        req_body = b"".join(chunks)
        hdrs = {k.decode("latin1"): v.decode("latin1") for k, v in scope.get("headers", [])}
        logger.info(
            "\n#### HTTP REQUEST  [client -> MCP server] ####\n%s %s\nHeaders:\n%s\nBody:\n%s\n####",
            scope.get("method"), scope.get("path"),
            logutil.format_headers(hdrs), logutil.format_body(req_body))

        replayed = False

        async def recv():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": req_body, "more_body": False}
            return {"type": "http.disconnect"}

        status = {"code": 0, "headers": []}
        resp_chunks: list[bytes] = []

        async def snd(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                status["headers"] = message.get("headers", [])
            elif message["type"] == "http.response.body":
                resp_chunks.append(message.get("body", b""))
            await send(message)

        await inner(scope, recv, snd)
        rhdrs = {k.decode("latin1"): v.decode("latin1") for k, v in status["headers"]}
        logger.info(
            "\n.... HTTP RESPONSE [MCP server -> client] ....\nHTTP %s\nHeaders:\n%s\nBody:\n%s\n....",
            int(status["code"]), logutil.format_headers(rhdrs),
            logutil.format_body(b"".join(resp_chunks)))

    return wrapped


def _run_http(server: Server, host: str, port: int, logger: logging.Logger) -> None:
    import contextlib
    import uvicorn
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    manager = StreamableHTTPSessionManager(app=server, json_response=True, stateless=True)

    async def handle(scope, receive, send):
        await manager.handle_request(scope, receive, send)

    logged = _http_logging_middleware(handle, logger)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        async with manager.run():
            logger.info("MCP server '%s' listening on http://%s:%d/mcp", server.name, host, port)
            yield

    app = Starlette(routes=[Mount("/mcp", app=logged)], lifespan=lifespan)
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)


def run(server: Server, logger: logging.Logger, default_port: int) -> None:
    ap = argparse.ArgumentParser(description=f"Day 19 MCP server: {server.name}")
    ap.add_argument("--http", action="store_true", help="Run as a standalone HTTP server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=default_port)
    ns = ap.parse_args()
    if ns.http:
        logger.info("Starting %s (HTTP) on port %d", server.name, ns.port)
        _run_http(server, ns.host, ns.port, logger)
    else:
        logger.info("Starting %s (stdio)", server.name)
        asyncio.run(_stdio(server))


async def _stdio(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
