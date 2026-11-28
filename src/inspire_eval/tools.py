"""The tools a model is given, one set per mode.

    mcp          the INSPIRE MCP server's own tools, unchanged
    raw_api      one plain HTTP tool over the INSPIRE REST API (the baseline the server must beat)
    closed_book  no tools (shows what the model already knows)

Each toolset gives `definitions` in the shape the Messages API expects and an async `call`.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .inspire_api import BASE_URL

MCP_URL = "https://mcp.inspirehep.net/mcp"
MODES = ("mcp", "raw_api", "closed_book")
RAW_API_MAX_CHARS = 20_000


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool = False


class Toolset(Protocol):
    definitions: list[dict]

    async def call(self, name: str, arguments: dict) -> ToolResult: ...


class NoTools:
    def __init__(self) -> None:
        self.definitions: list[dict] = []

    async def call(self, name: str, arguments: dict) -> ToolResult:
        return ToolResult(f"No tool named {name!r} is available.", is_error=True)


class McpTools:
    """Tools read from a live MCP session. Names, descriptions and schemas are passed through as-is,
    because the wording of those descriptions is part of what is being evaluated."""

    def __init__(self, session: Any, definitions: list[dict]) -> None:
        self._session = session
        self.definitions = definitions

    async def call(self, name: str, arguments: dict) -> ToolResult:
        try:
            result = await self._session.call_tool(name, arguments)
        except Exception as error:  # noqa: BLE001 - a transport failure is data for the model and the log
            return ToolResult(f"Tool call failed: {error}", is_error=True)
        text = "\n".join(block.text for block in result.content if getattr(block, "text", None))
        return ToolResult(text, is_error=bool(getattr(result, "is_error", False)))


RAW_API_TOOL = {
    "name": "inspire_api_get",
    "description": (
        "GET a path under https://inspirehep.net/api and return the JSON response. "
        "Paths: 'literature' (search), 'literature/<record id>', 'authors', 'journals'. "
        "Search parameters: q (INSPIRE search syntax, e.g. 'a Witten, Edward and j JHEP and topcite 500+'), "
        "sort ('mostrecent' or 'mostcited'), size (1 to 25), page, fields (comma-separated metadata "
        "fields to return, e.g. 'titles,citation_count,control_number'). Search responses carry the "
        "number of matches in hits.total. Always pass `fields`: full records are very large."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path under /api, e.g. 'literature' or 'literature/451647'."},
            "params": {"type": "object", "description": "Query parameters.", "additionalProperties": True},
        },
        "required": ["path"],
    },
}


class RawApiTools:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self.definitions = [RAW_API_TOOL]

    async def call(self, name: str, arguments: dict) -> ToolResult:
        if name != RAW_API_TOOL["name"]:
            return ToolResult(f"No tool named {name!r} is available.", is_error=True)
        path = str(arguments.get("path", "")).lstrip("/")
        params = dict(arguments.get("params") or {})
        if path.split("/")[0] not in ("literature", "authors", "journals"):
            return ToolResult("Only the paths literature, authors and journals are available.", is_error=True)
        try:
            response = await self._client.get(f"{BASE_URL}/{path}", params=params)
        except httpx.HTTPError as error:
            return ToolResult(f"Request failed: {error}", is_error=True)
        if response.status_code >= 400:
            return ToolResult(f"HTTP {response.status_code} for /api/{path}", is_error=True)
        text = json.dumps(response.json(), ensure_ascii=False)
        if len(text) > RAW_API_MAX_CHARS:
            # Say so instead of cutting the JSON short: a silent cut would look like missing data.
            return ToolResult(
                f"The response is {len(text):,} characters, over the {RAW_API_MAX_CHARS:,} limit. "
                "Ask again with `fields` and a smaller `size`.",
                is_error=True,
            )
        return ToolResult(text)


@asynccontextmanager
async def open_toolset(mode: str, mcp_url: str = MCP_URL):
    """Open the toolset for a mode and close its connections afterwards."""
    if mode == "closed_book":
        yield NoTools()
    elif mode == "raw_api":
        async with httpx.AsyncClient(timeout=40, follow_redirects=True) as client:
            yield RawApiTools(client)
    elif mode == "mcp":
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with streamable_http_client(mcp_url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = (await session.list_tools()).tools
            definitions = [
                {"name": t.name, "description": t.description or "", "input_schema": t.input_schema} for t in listed
            ]
            yield McpTools(session, definitions)
    else:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
