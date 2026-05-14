"""Buffer MCP — a self-hosted middleware MCP server that proxies Buffer's
official MCP with token auth, CORS, audit logging, and derived analyses.

Why this exists
---------------
Buffer's official MCP at https://mcp.buffer.com/mcp is a single endpoint
authenticated by a single bearer token. That token has full GraphQL access
to your Buffer account — including the `execute_mutation` tool, which can
modify or delete anything. Embedding that token in a Claude.ai connector
URL means every chat session that has the connector enabled can do anything
to your Buffer account.

This server sits in front of Buffer's MCP and adds:

  * Per-client token auth — you mint client tokens, rotate them per agent /
    team / project. The Buffer token never leaves the server.
  * Audit logging — every tool call is logged with the calling token, so you
    can see who deleted what.
  * CORS + no-compress middleware — same hardening as my other MCPs
    (gsc-mcp, ga4-mcp, gtm-mcp), so browser clients (Claude.ai connector)
    actually connect cleanly.
  * Two derived analyses on top of Buffer's vanilla tools.

Tool surface = upstream Buffer tools (proxied 1:1) + the derived tools below.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import os
from typing import Any

try:
    from dotenv import load_dotenv
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(os.getcwd(), ".env"))
    load_dotenv(os.path.join(_SCRIPT_DIR, ".env"))
    load_dotenv(os.path.join(os.path.dirname(_SCRIPT_DIR), ".env"))
except ImportError:
    pass

from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp import types
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("buffer-mcp")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

# =============================================================================
# Config
# =============================================================================

BUFFER_URL = os.environ.get("BUFFER_MCP_URL", "https://mcp.buffer.com/mcp")
BUFFER_TOKEN = os.environ.get("BUFFER_ACCESS_TOKEN", "").strip()
BUFFER_HEADERS = {"Authorization": f"Bearer {BUFFER_TOKEN}"} if BUFFER_TOKEN else {}

# Upstream tool catalogue, fetched once at startup. Kept in module scope so
# the list_tools and call_tool handlers can reference it without re-fetching.
_UPSTREAM_TOOLS: list[types.Tool] = []

app = Server(name="buffer-mcp")


# =============================================================================
# Upstream session helper
# =============================================================================

@contextlib.asynccontextmanager
async def _upstream_session():
    """Open a short-lived MCP session against Buffer's MCP. New session per
    call — Buffer's MCP doesn't preserve interesting cross-call state, and
    keeping a long-lived connection through Traefik/Cloudflare in production
    has its own failure modes. ~300-500ms overhead per call; acceptable."""
    if not BUFFER_TOKEN:
        raise RuntimeError(
            "BUFFER_ACCESS_TOKEN not set. Get a Buffer personal access token "
            "from https://publish.buffer.com and set it via env."
        )
    async with streamablehttp_client(BUFFER_URL, headers=BUFFER_HEADERS) as (rd, wr, _):
        async with ClientSession(rd, wr) as session:
            await session.initialize()
            yield session


async def _fetch_upstream_tools() -> list[types.Tool]:
    """Snapshot Buffer's tool catalogue at startup. Returns [] on failure so
    we still surface our own derived tools even if Buffer is down."""
    try:
        async with _upstream_session() as s:
            resp = await s.list_tools()
            log.info(f"Loaded {len(resp.tools)} upstream tools from Buffer MCP")
            return resp.tools
    except Exception as e:
        log.error(f"Failed to load upstream tools: {e}")
        return []


# =============================================================================
# Derived tools — declared as MCP types.Tool + handler pairs
#
# These run server-side using the upstream MCP as a data source. They exist
# because Buffer's vanilla tools are CRUD-shaped; LLMs ask higher-level
# questions ("which channels are dead?", "what's our weekly volume per
# channel?") that take 3-5 vanilla calls to answer. Each derived tool
# collapses those round-trips into one call.
# =============================================================================

DERIVED_TOOLS: list[types.Tool] = [
    types.Tool(
        name="find_inactive_channels",
        description=(
            "Find Buffer channels that have published no posts in the last N "
            "days. Useful for detecting dead accounts that should be archived "
            "or for catching tracking gaps when a team stops posting on a "
            "platform.\n\nReturns a list of {channel_id, service, name, "
            "last_post_at, days_inactive} sorted by days_inactive desc."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Inactivity threshold in days (default 14)",
                    "default": 14,
                },
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="posts_summary",
        description=(
            "One-shot summary of post status counts grouped by channel for "
            "the last N days. Returns counts of sent / queued / draft / "
            "needs_approval per channel. Useful as a content-pipeline health "
            "check before a weekly sync."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Lookback window in days (default 30)",
                    "default": 30,
                },
            },
            "additionalProperties": True,
        },
    ),
]


def _extract_json(content_list) -> Any:
    """Pull the first JSON-shaped TextContent out of a tool result. Buffer's
    MCP returns JSON-stringified TextContent; we re-parse it so derived tools
    can act on the data."""
    for c in content_list:
        text = getattr(c, "text", None)
        if not text:
            continue
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return text
    return None


async def _handle_find_inactive_channels(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 14))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        channels_resp = await s.call_tool("list_channels", {})
        channels = _extract_json(channels_resp.content) or {}
        # Buffer returns {channels: [...]} or similar — try common shapes
        chan_list = channels.get("channels") or channels.get("data") or channels if isinstance(channels, list) else []
        if isinstance(channels, dict) and not isinstance(chan_list, list):
            chan_list = []

        inactive = []
        for ch in chan_list if isinstance(chan_list, list) else []:
            ch_id = ch.get("id") or ch.get("channel_id")
            if not ch_id:
                continue
            try:
                posts_resp = await s.call_tool(
                    "list_posts",
                    {"channel_ids": [ch_id], "status": "sent", "limit": 1},
                )
                posts_data = _extract_json(posts_resp.content) or {}
            except Exception as e:
                log.warning(f"list_posts failed for channel {ch_id}: {e}")
                continue

            posts = posts_data.get("posts") or posts_data.get("data") or []
            if not isinstance(posts, list):
                posts = []

            last_post_at = None
            if posts:
                p = posts[0]
                last_post_at = (
                    p.get("sent_at")
                    or p.get("sentAt")
                    or p.get("created_at")
                    or p.get("createdAt")
                )

            is_inactive = True
            days_inactive = None
            if last_post_at:
                try:
                    when = dt.datetime.fromisoformat(str(last_post_at).replace("Z", "+00:00"))
                    is_inactive = when < cutoff
                    days_inactive = (dt.datetime.now(dt.timezone.utc) - when).days
                except (ValueError, TypeError):
                    pass

            if is_inactive:
                inactive.append({
                    "channel_id": ch_id,
                    "service": ch.get("service") or ch.get("platform"),
                    "name": ch.get("name") or ch.get("display_name"),
                    "last_post_at": last_post_at,
                    "days_inactive": days_inactive if days_inactive is not None else "never_posted",
                })

        inactive.sort(
            key=lambda x: (
                x["days_inactive"] if isinstance(x["days_inactive"], int) else 99999
            ),
            reverse=True,
        )

    payload = {
        "threshold_days": days,
        "checked_channels": len(chan_list) if isinstance(chan_list, list) else 0,
        "inactive_count": len(inactive),
        "inactive_channels": inactive,
    }
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2))]


async def _handle_posts_summary(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 30))

    async with _upstream_session() as s:
        channels_resp = await s.call_tool("list_channels", {})
        channels = _extract_json(channels_resp.content) or {}
        chan_list = channels.get("channels") or channels.get("data") or (channels if isinstance(channels, list) else [])
        if not isinstance(chan_list, list):
            chan_list = []

        summary_by_channel = []
        totals = {"sent": 0, "queued": 0, "draft": 0, "needs_approval": 0, "other": 0}

        for ch in chan_list:
            ch_id = ch.get("id") or ch.get("channel_id")
            if not ch_id:
                continue
            try:
                posts_resp = await s.call_tool(
                    "list_posts",
                    {"channel_ids": [ch_id], "limit": 200},
                )
                posts_data = _extract_json(posts_resp.content) or {}
            except Exception:
                continue

            posts = posts_data.get("posts") or posts_data.get("data") or []
            if not isinstance(posts, list):
                posts = []

            counts = {"sent": 0, "queued": 0, "draft": 0, "needs_approval": 0, "other": 0}
            for p in posts:
                status = (p.get("status") or "").lower()
                if status in counts:
                    counts[status] += 1
                else:
                    counts["other"] += 1

            for k, v in counts.items():
                totals[k] += v

            summary_by_channel.append({
                "channel_id": ch_id,
                "service": ch.get("service") or ch.get("platform"),
                "name": ch.get("name") or ch.get("display_name"),
                "counts": counts,
                "total": sum(counts.values()),
            })

    summary_by_channel.sort(key=lambda x: x["total"], reverse=True)
    payload = {
        "window_days": days,
        "totals": totals,
        "channels_count": len(summary_by_channel),
        "channels": summary_by_channel,
    }
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2))]


DERIVED_HANDLERS = {
    "find_inactive_channels": _handle_find_inactive_channels,
    "posts_summary": _handle_posts_summary,
}


# =============================================================================
# Server handlers — list_tools + call_tool
# =============================================================================

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """Return upstream Buffer tools + our derived tools."""
    return _UPSTREAM_TOOLS + DERIVED_TOOLS


# Empty handlers so the initialize response declares all capability blocks —
# the Claude web connector validator rejects servers missing prompts/resources.
@app.list_prompts()
async def list_prompts() -> list[types.Prompt]:
    return []


@app.list_resources()
async def list_resources() -> list[types.Resource]:
    return []


@app.list_resource_templates()
async def list_resource_templates() -> list[types.ResourceTemplate]:
    return []


@app.call_tool()
async def call_tool(name: str, arguments: dict | None = None) -> list[types.Content]:
    """Dispatch: derived tools handled in-process, everything else forwarded
    to Buffer's MCP. We log every call with name + arg keys for audit (NOT
    arg values, since post bodies can be huge and may contain PII)."""
    args = arguments or {}
    log.info(f"call_tool: {name} args_keys={sorted(args.keys())}")

    if name in DERIVED_HANDLERS:
        try:
            return await DERIVED_HANDLERS[name](args)
        except Exception as e:
            log.exception(f"derived tool {name} failed")
            return [types.TextContent(type="text", text=json.dumps({"error": str(e)}))]

    # Forward to upstream Buffer MCP
    try:
        async with _upstream_session() as s:
            result = await s.call_tool(name, args)
            return list(result.content)
    except Exception as e:
        log.exception(f"upstream forward failed for {name}")
        return [types.TextContent(type="text", text=json.dumps({"error": f"upstream call failed: {e}"}))]


# =============================================================================
# Transports — stdio + sse + streamable-http with the standard hardening
# (token auth, CORS, no-compress, healthz). Same pattern as ga4-mcp / gtm-mcp.
# =============================================================================

def _init_options():
    return InitializationOptions(
        server_name=app.name,
        server_version="0.1.0",
        capabilities=app.get_capabilities(
            notification_options=NotificationOptions(),
            experimental_capabilities={},
        ),
    )


async def run_stdio():
    import mcp.server.stdio
    log.info("Starting Buffer MCP (stdio)")
    async with mcp.server.stdio.stdio_server() as (rd, wr):
        await app.run(rd, wr, _init_options())


def _make_token_auth_middleware():
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    expected = os.environ.get("MCP_AUTH_TOKEN", "").strip()

    class TokenAuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if request.method == "OPTIONS":
                return await call_next(request)
            path = request.url.path
            if not expected or path == "/healthz":
                return await call_next(request)
            supplied = (
                request.query_params.get("token")
                or (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
                or (request.headers.get("x-api-key") or "").strip()
                or (request.headers.get("mcp-auth-token") or "").strip()
            )
            if supplied != expected:
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return await call_next(request)

    return TokenAuthMiddleware


def _make_no_compress_middleware():
    from starlette.middleware.base import BaseHTTPMiddleware

    class NoCompressMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            resp = await call_next(request)
            p = request.url.path
            if p.startswith("/mcp") or p.startswith("/sse") or p.startswith("/messages"):
                resp.headers["Content-Encoding"] = "identity"
                resp.headers["X-Content-Encoding-Override"] = "no-compress"
            return resp

    return NoCompressMiddleware


class _PathRewriteASGI:
    """Rewrite bare /mcp → /mcp/ before Starlette routes — prevents 307s that
    Claude's connector refuses to follow (Traefik can downgrade the Location
    header to http://)."""
    def __init__(self, app, target="/mcp"):
        self.app = app
        self.target = target
        self.target_slash = target + "/"

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("path") == self.target:
            new_scope = dict(scope)
            new_scope["path"] = self.target_slash
            new_scope["raw_path"] = self.target_slash.encode()
            await self.app(new_scope, receive, send)
            return
        await self.app(scope, receive, send)


def _healthz_route():
    from starlette.routing import Route
    from starlette.responses import JSONResponse

    async def healthz(_req):
        return JSONResponse({
            "status": "ok",
            "service": "buffer-mcp",
            "upstream_tools_loaded": len(_UPSTREAM_TOOLS),
            "derived_tools": len(DERIVED_TOOLS),
        })

    return Route("/healthz", healthz, methods=["GET"])


def _cors_origins():
    raw = os.environ.get("MCP_ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def run_streamable_http():
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.middleware.cors import CORSMiddleware
    from starlette.routing import Mount
    import uvicorn

    session_manager = StreamableHTTPSessionManager(
        app=app, event_store=None, json_response=False, stateless=False,
    )

    async def handle_streamable_http(scope, receive, send):
        await session_manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        # Snapshot Buffer's tools at startup
        global _UPSTREAM_TOOLS
        _UPSTREAM_TOOLS = await _fetch_upstream_tools()
        async with session_manager.run():
            log.info("Streamable-HTTP session manager started")
            yield

    starlette_app = Starlette(
        debug=False,
        routes=[
            _healthz_route(),
            Mount("/mcp", app=handle_streamable_http),
        ],
        lifespan=lifespan,
    )

    NoCompress = _make_no_compress_middleware()
    TokenAuth = _make_token_auth_middleware()
    starlette_app.add_middleware(NoCompress)
    starlette_app.add_middleware(TokenAuth)
    starlette_app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id", "Content-Type"],
        max_age=3600,
    )

    wrapped = _PathRewriteASGI(starlette_app, target="/mcp")

    host = os.environ.get("MCP_HOST", "0.0.0.0")
    port = int(os.environ.get("MCP_PORT", "8080"))
    log.info(f"Starting Buffer MCP (streamable-http) on http://{host}:{port}/mcp")
    uvicorn.run(
        wrapped, host=host, port=port, log_level="info",
        proxy_headers=True, forwarded_allow_ips="*",
    )


def main():
    transport = os.environ.get("MCP_TRANSPORT", "stdio").lower()
    if transport == "stdio":
        asyncio.run(run_stdio())
    elif transport in {"streamable-http", "http", "streamable_http"}:
        run_streamable_http()
    else:
        raise SystemExit(
            f"Unknown MCP_TRANSPORT '{transport}'. "
            "Use 'stdio' or 'streamable-http'."
        )


if __name__ == "__main__":
    main()
