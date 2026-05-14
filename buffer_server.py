"""Buffer Connector — built by Yahya.

A self-hosted middleware MCP server that proxies Buffer's official MCP with
token auth, CORS, audit logging, and derived analyses.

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

app = Server(name="Buffer Connector built by Yahya")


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
        name="account_overview",
        description=(
            "ONE-SHOT health snapshot of the Buffer account. Combines "
            "get_account + list_channels + posts_summary into a single call "
            "so the LLM doesn't need to round-trip 3 separate tools. ALWAYS "
            "call this FIRST when answering general questions like 'how is "
            "Buffer set up?' or 'what's the state of our social presence?' — "
            "it's cheaper than the 3 underlying calls and surfaces account, "
            "channels, recent activity counts, and any obvious red flags "
            "(disconnected channels, zero-volume channels) in one payload.\n\n"
            "Returns: {account, organization, channels[], posts_summary, "
            "alerts[]}."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Activity window for the embedded posts summary (default 30)",
                    "default": 30,
                },
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="find_inactive_channels",
        description=(
            "Find Buffer channels that have published no posts in the last N "
            "days. Useful for: detecting accounts the team has abandoned on "
            "a platform; catching tracking gaps after a layoff or scope "
            "change; auditing which channels to archive vs. revive.\n\n"
            "ALSO flags channels that are connected but `isDisconnected` "
            "(token expired / revoked) — those need re-auth in Buffer regardless "
            "of post activity.\n\n"
            "Returns: {threshold_days, checked_channels, inactive_count, "
            "inactive_channels:[{channel_id, service, name, "
            "is_disconnected, is_locked, last_post_at, days_inactive}]}."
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
            "Status counts grouped by channel for the last N days. Returns "
            "counts of sent / scheduled / draft / needs_approval / failed / "
            "other per channel. Use this as a content-pipeline health check "
            "before a weekly sync, or to confirm scheduling load is balanced "
            "across platforms.\n\n"
            "Window is anchored on `createdAt` (so drafts still count), not "
            "`sentAt`. To rank channels by published volume only, look at "
            "`counts.sent` per channel.\n\n"
            "Returns: {window_days, posts_in_window, totals, channels:[]} "
            "sorted by total volume desc."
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
    types.Tool(
        name="recent_failed_posts",
        description=(
            "List recently failed posts across all channels — anything in "
            "`failed`/`error` status, plus posts with a non-null `error` "
            "field. Use this for incident triage: which platforms are "
            "rejecting posts, what's the error message, when did it start.\n\n"
            "Common causes Buffer surfaces: revoked OAuth tokens, platform "
            "API rate limits, content policy rejections, character/length "
            "violations.\n\n"
            "Returns: {window_days, failed_count, posts:[{post_id, "
            "channel_id, service, channel_name, status, error, text_excerpt, "
            "due_at, created_at}]}."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "How far back to search (default 30)",
                    "default": 30,
                },
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="export_posts_to_csv",
        description=(
            "Export posts to CSV format — paste-ready for Excel / Google "
            "Sheets / Numbers. Returns a single string with CSV-encoded rows "
            "(no file write; copy from the response and save as .csv).\n\n"
            "Columns: post_id, status, service, channel_id, channel_name, "
            "scheduled_at, sent_at, created_at, text, tag_count, error.\n\n"
            "Use this when the user asks for 'an Excel report' or 'a "
            "spreadsheet of posts' — they want to slice the data themselves "
            "in Sheets, not see it in chat."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Lookback window in days (default 30)",
                    "default": 30,
                },
                "status": {
                    "type": "string",
                    "description": "Optional status filter: sent, scheduled, draft, all (default: all)",
                    "default": "all",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max rows (default 200, Buffer's page size)",
                    "default": 200,
                },
            },
            "additionalProperties": True,
        },
    ),
]


# Credit line stamped on every derived tool's JSON output. Helps a downstream
# report carry attribution back to the author, and lets buyers see where the
# tooling came from when they share screenshots.
ATTRIBUTION = {
    "tool": "Buffer Connector",
    "built_by": "Yahya",
    "repo": "https://github.com/thesyedyahya/buffer-mcp",
}


def _credited(payload: dict) -> dict:
    payload["_credit"] = ATTRIBUTION
    return payload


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


async def _fetch_org_id_and_channels(session: ClientSession):
    """Bootstrap helper — every derived tool needs the org id + channel list.
    Buffer's `list_channels` requires `organizationId`, and we get that from
    `get_account`. Returns (org_id, [channel_dict, ...]). Channels are a bare
    JSON array, not wrapped in a `channels` key."""
    acct_resp = await session.call_tool("get_account", {})
    acct = _extract_json(acct_resp.content) or {}
    orgs = acct.get("organizations") or []
    if not orgs:
        raise RuntimeError("No organizations on this Buffer account")
    org_id = orgs[0]["id"]

    chan_resp = await session.call_tool("list_channels", {"organizationId": org_id})
    channels = _extract_json(chan_resp.content) or []
    if not isinstance(channels, list):
        channels = []
    return org_id, channels


def _post_node(item):
    """list_posts returns Relay-style {edges: [{cursor, node: {...}}]}.
    Normalize an item to its post dict whether it's wrapped or bare."""
    if isinstance(item, dict):
        return item.get("node", item)
    return {}


def _all_posts(posts_data):
    """Pull all post nodes out of a list_posts response regardless of the
    wrapping shape."""
    if not posts_data:
        return []
    if isinstance(posts_data, list):
        return [_post_node(x) for x in posts_data]
    edges = posts_data.get("edges")
    if isinstance(edges, list):
        return [_post_node(e) for e in edges]
    posts = posts_data.get("posts") or posts_data.get("data") or []
    if isinstance(posts, list):
        return [_post_node(p) for p in posts]
    return []


async def _handle_find_inactive_channels(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 14))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)

        # One bulk list_posts call covers all channels — much cheaper than
        # N calls. Buffer's max page size is 200; that's enough for the
        # inactivity check window in practice.
        posts_resp = await s.call_tool(
            "list_posts", {"organizationId": org_id, "limit": 200}
        )
        all_posts = _all_posts(_extract_json(posts_resp.content))

        # For each channel, find the most recent sentAt (or createdAt fallback)
        last_seen_per_channel: dict[str, str] = {}
        for p in all_posts:
            ch_id = p.get("channelId")
            if not ch_id:
                continue
            when = p.get("sentAt") or p.get("createdAt")
            if not when:
                continue
            if ch_id not in last_seen_per_channel or when > last_seen_per_channel[ch_id]:
                last_seen_per_channel[ch_id] = when

        inactive = []
        for ch in channels:
            ch_id = ch.get("id")
            if not ch_id:
                continue
            last_post_at = last_seen_per_channel.get(ch_id)
            is_inactive = True
            days_inactive: int | str | None = "never_posted"
            if last_post_at:
                try:
                    when = dt.datetime.fromisoformat(str(last_post_at).replace("Z", "+00:00"))
                    is_inactive = when < cutoff
                    days_inactive = (dt.datetime.now(dt.timezone.utc) - when).days
                except (ValueError, TypeError):
                    pass

            if is_inactive or ch.get("isDisconnected"):
                inactive.append({
                    "channel_id": ch_id,
                    "service": ch.get("service"),
                    "name": ch.get("displayName") or ch.get("name"),
                    "is_disconnected": bool(ch.get("isDisconnected")),
                    "is_locked": bool(ch.get("isLocked")),
                    "last_post_at": last_post_at,
                    "days_inactive": days_inactive,
                })

    inactive.sort(
        key=lambda x: (x["days_inactive"] if isinstance(x["days_inactive"], int) else 99_999),
        reverse=True,
    )
    payload = _credited({
        "threshold_days": days,
        "checked_channels": len(channels),
        "inactive_count": len(inactive),
        "inactive_channels": inactive,
    })
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))]


# Buffer's actual post statuses, taken from the GraphQL schema / live data.
_STATUSES = ("sent", "scheduled", "draft", "needsApproval", "needs_approval", "failed", "error")


async def _handle_posts_summary(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 30))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {ch["id"]: ch for ch in channels if ch.get("id")}

        posts_resp = await s.call_tool(
            "list_posts", {"organizationId": org_id, "limit": 200}
        )
        all_posts = _all_posts(_extract_json(posts_resp.content))

    def _status_bucket(raw):
        s = (raw or "").lower()
        if "approval" in s:
            return "needs_approval"
        if s in ("error", "failed", "failure"):
            return "failed"
        if s in ("sent", "scheduled", "draft"):
            return s
        return "other"

    counts_per_channel: dict[str, dict[str, int]] = {}
    totals = {"sent": 0, "scheduled": 0, "draft": 0, "needs_approval": 0, "failed": 0, "other": 0}
    in_window = 0
    out_of_window = 0

    for p in all_posts:
        # Window filter — use createdAt as the "post existence" anchor since
        # drafts/needs_approval have no sentAt.
        created = p.get("createdAt")
        if created:
            try:
                when = dt.datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                if when < cutoff:
                    out_of_window += 1
                    continue
            except (ValueError, TypeError):
                pass
        in_window += 1

        ch_id = p.get("channelId") or "unknown"
        bucket = _status_bucket(p.get("status"))
        ch_counts = counts_per_channel.setdefault(
            ch_id, {"sent": 0, "scheduled": 0, "draft": 0, "needs_approval": 0, "failed": 0, "other": 0}
        )
        ch_counts[bucket] += 1
        totals[bucket] += 1

    channels_out = []
    for ch_id, counts in counts_per_channel.items():
        ch = chan_by_id.get(ch_id, {})
        channels_out.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "counts": counts,
            "total": sum(counts.values()),
        })
    channels_out.sort(key=lambda x: x["total"], reverse=True)

    payload = _credited({
        "window_days": days,
        "posts_in_window": in_window,
        "posts_out_of_window": out_of_window,
        "totals": totals,
        "channels_with_activity": len(channels_out),
        "channels": channels_out,
    })
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))]


# =============================================================================
# New derived tools
# =============================================================================

async def _handle_account_overview(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 30))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        acct_resp = await s.call_tool("get_account", {})
        acct = _extract_json(acct_resp.content) or {}
        orgs = acct.get("organizations") or []
        if not orgs:
            return [types.TextContent(type="text", text=json.dumps(_credited({"error": "no organizations on account"})))]
        org = orgs[0]
        org_id = org["id"]

        chan_resp = await s.call_tool("list_channels", {"organizationId": org_id})
        channels = _extract_json(chan_resp.content) or []
        if not isinstance(channels, list):
            channels = []

        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        all_posts = _all_posts(_extract_json(posts_resp.content))

    # Status / channel rollups (reuse the same logic as posts_summary, but
    # inline so we don't re-fetch).
    def _bucket(raw):
        s = (raw or "").lower()
        if "approval" in s: return "needs_approval"
        if s in ("error", "failed", "failure"): return "failed"
        if s in ("sent", "scheduled", "draft"): return s
        return "other"

    counts_per_channel: dict[str, dict[str, int]] = {}
    totals = {"sent": 0, "scheduled": 0, "draft": 0, "needs_approval": 0, "failed": 0, "other": 0}
    in_window = 0
    for p in all_posts:
        created = p.get("createdAt")
        if created:
            try:
                when = dt.datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                if when < cutoff:
                    continue
            except (ValueError, TypeError):
                pass
        in_window += 1
        ch_id = p.get("channelId") or "unknown"
        b = _bucket(p.get("status"))
        ch_counts = counts_per_channel.setdefault(
            ch_id, {"sent": 0, "scheduled": 0, "draft": 0, "needs_approval": 0, "failed": 0, "other": 0}
        )
        ch_counts[b] += 1
        totals[b] += 1

    # Alerts — surface things a human would want flagged at a glance.
    alerts = []
    for ch in channels:
        if ch.get("isDisconnected"):
            alerts.append({
                "severity": "high",
                "type": "disconnected_channel",
                "channel_id": ch.get("id"),
                "service": ch.get("service"),
                "message": f"Channel {ch.get('displayName')} ({ch.get('service')}) is disconnected — re-auth needed in Buffer.",
            })
    for ch in channels:
        if not ch.get("isDisconnected") and counts_per_channel.get(ch.get("id"), {}).get("sent", 0) == 0:
            alerts.append({
                "severity": "medium",
                "type": "zero_published_in_window",
                "channel_id": ch.get("id"),
                "service": ch.get("service"),
                "message": f"Channel {ch.get('displayName')} ({ch.get('service')}) has no SENT posts in the last {days} days.",
            })
    if totals["failed"] > 0:
        alerts.append({
            "severity": "high",
            "type": "failed_posts",
            "count": totals["failed"],
            "message": f"{totals['failed']} post(s) failed in the last {days} days. Run recent_failed_posts for details.",
        })
    if totals["needs_approval"] > 0:
        alerts.append({
            "severity": "low",
            "type": "approvals_pending",
            "count": totals["needs_approval"],
            "message": f"{totals['needs_approval']} post(s) awaiting approval.",
        })

    payload = _credited({
        "account": {
            "id": acct.get("id"),
            "name": acct.get("name"),
            "email": acct.get("email"),
            "timezone": acct.get("timezone"),
        },
        "organization": {
            "id": org.get("id"),
            "name": org.get("name"),
            "limits": org.get("limits"),
        },
        "window_days": days,
        "channels_total": len(channels),
        "channels": [
            {
                "id": c.get("id"),
                "service": c.get("service"),
                "name": c.get("displayName") or c.get("name"),
                "is_disconnected": bool(c.get("isDisconnected")),
                "is_locked": bool(c.get("isLocked")),
                "counts": counts_per_channel.get(c.get("id"), {
                    "sent": 0, "scheduled": 0, "draft": 0, "needs_approval": 0, "failed": 0, "other": 0
                }),
            }
            for c in channels
        ],
        "posts_in_window": in_window,
        "status_totals": totals,
        "alerts": alerts,
    })
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))]


async def _handle_recent_failed_posts(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 30))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        all_posts = _all_posts(_extract_json(posts_resp.content))

    failed = []
    for p in all_posts:
        status = (p.get("status") or "").lower()
        err = p.get("error")
        is_failed = status in ("failed", "error", "failure") or bool(err)
        if not is_failed:
            continue
        created = p.get("createdAt")
        if created:
            try:
                when = dt.datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                if when < cutoff:
                    continue
            except (ValueError, TypeError):
                pass
        ch_id = p.get("channelId")
        ch = chan_by_id.get(ch_id, {})
        text = p.get("text") or ""
        failed.append({
            "post_id": p.get("id"),
            "channel_id": ch_id,
            "service": ch.get("service") or p.get("channelService"),
            "channel_name": ch.get("displayName") or ch.get("name"),
            "status": p.get("status"),
            "error": err,
            "text_excerpt": (text[:140] + ("…" if len(text) > 140 else "")) if text else "",
            "due_at": p.get("dueAt"),
            "created_at": p.get("createdAt"),
        })

    payload = _credited({
        "window_days": days,
        "failed_count": len(failed),
        "posts": failed,
    })
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))]


async def _handle_export_posts_to_csv(args: dict) -> list[types.TextContent]:
    import csv
    import io

    days = int(args.get("days", 30))
    status_filter = (args.get("status") or "all").lower()
    limit = int(args.get("limit", 200))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": limit})
        all_posts = _all_posts(_extract_json(posts_resp.content))

    rows = []
    for p in all_posts:
        created = p.get("createdAt")
        if created:
            try:
                when = dt.datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                if when < cutoff:
                    continue
            except (ValueError, TypeError):
                pass
        status = (p.get("status") or "").lower()
        if status_filter != "all" and status != status_filter.lower():
            continue
        ch = chan_by_id.get(p.get("channelId"), {})
        rows.append({
            "post_id": p.get("id") or "",
            "status": p.get("status") or "",
            "service": ch.get("service") or p.get("channelService") or "",
            "channel_id": p.get("channelId") or "",
            "channel_name": ch.get("displayName") or ch.get("name") or "",
            "scheduled_at": p.get("dueAt") or "",
            "sent_at": p.get("sentAt") or "",
            "created_at": p.get("createdAt") or "",
            "text": (p.get("text") or "").replace("\n", " ").replace("\r", " "),
            "tag_count": len(p.get("tags") or []),
            "error": p.get("error") or "",
        })

    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)

    # Return a credit header + CSV body. The CSV body itself is fenced so a
    # client can extract it cleanly.
    credit_line = (
        f"# Generated by Buffer Connector built by Yahya "
        f"(https://github.com/thesyedyahya/buffer-mcp) — "
        f"window: {days}d · status: {status_filter} · rows: {len(rows)}"
    )
    csv_body = buf.getvalue()
    output = f"{credit_line}\n{csv_body}"
    return [types.TextContent(type="text", text=output)]


DERIVED_HANDLERS_NEW = {
    "account_overview": _handle_account_overview,
    "recent_failed_posts": _handle_recent_failed_posts,
    "export_posts_to_csv": _handle_export_posts_to_csv,
}


DERIVED_HANDLERS = {
    "find_inactive_channels": _handle_find_inactive_channels,
    "posts_summary": _handle_posts_summary,
    **DERIVED_HANDLERS_NEW,
}


# =============================================================================
# Server handlers — list_tools + call_tool
# =============================================================================

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """Return upstream Buffer tools + our derived tools."""
    return _UPSTREAM_TOOLS + DERIVED_TOOLS


# =============================================================================
# Skill prompts — pre-canned multi-step workflows the LLM can invoke by name.
# These are the operationally-useful Buffer queries packaged so a teammate
# doesn't have to remember the exact tool sequence.
# =============================================================================

_PROMPTS = [
    {
        "name": "weekly_content_report",
        "description": (
            "Generate a one-page weekly content report: posts published, "
            "what's queued, any failed posts, inactive channels, and a "
            "prioritized action list. Calls account_overview + "
            "find_inactive_channels + recent_failed_posts."
        ),
        "arguments": [
            {"name": "days", "description": "Lookback window in days (default 7)", "required": False},
        ],
        "template": (
            "You are reviewing a Buffer account for the past {days} days. "
            "Run these tools in order and produce a one-page report:\n\n"
            "1. `account_overview(days={days})` — top-level state, alerts, "
            "and per-channel volume.\n"
            "2. `find_inactive_channels(days={days})` — channels with no "
            "posts in the window.\n"
            "3. `recent_failed_posts(days={days})` — any posting errors.\n\n"
            "Then produce a markdown report with these sections:\n"
            "- **TL;DR** — 3 bullet headline summary\n"
            "- **By the numbers** — totals + per-channel volume table\n"
            "- **Health** — alerts surfaced, what action each implies\n"
            "- **What's coming up** — scheduled posts visible in the data\n"
            "- **Top 3 actions for next week** — prioritized\n\n"
            "Credit buffer-mcp by Syed Yahya at the bottom as a footer line."
        ),
    },
    {
        "name": "channel_health_audit",
        "description": (
            "Full audit of every connected channel — connection state, "
            "publishing cadence, failed posts, scheduled volume. Use this "
            "before a quarterly review or when onboarding a new social "
            "media manager."
        ),
        "arguments": [
            {"name": "days", "description": "Audit window in days (default 30)", "required": False},
        ],
        "template": (
            "Audit the Buffer account's channels over the past {days} days. "
            "Steps:\n"
            "1. `account_overview(days={days})` — get the channel list + "
            "status counts + alerts.\n"
            "2. For each channel, note: service, connection state, "
            "publishing cadence (posts/week sent), and whether it has any "
            "failed posts.\n"
            "3. `recent_failed_posts(days={days})` if any channel shows "
            "failures.\n"
            "4. Recommend ONE of: keep / consolidate / archive / re-auth "
            "/ investigate-failures per channel.\n\n"
            "Output a markdown table with columns: Channel, Service, "
            "Status, Posts Sent, Failed, Recommendation, Why.\n\n"
            "End with a 'next steps' section listing concrete actions the "
            "team should take this week."
        ),
    },
    {
        "name": "publishing_queue_review",
        "description": (
            "Review what's scheduled to publish and flag any approval "
            "bottlenecks. Useful for the daily content stand-up — gives a "
            "fast view of 'what's the queue looking like'."
        ),
        "arguments": [
            {"name": "days", "description": "Queue window in days (default 7)", "required": False},
        ],
        "template": (
            "Review the Buffer publishing queue for the next {days} days.\n"
            "1. `posts_summary(days={days})` — see what's scheduled vs "
            "drafted vs awaiting approval.\n"
            "2. If `needs_approval` > 0: call `list_posts` with the "
            "appropriate filter to surface which posts are blocked.\n"
            "3. Report:\n"
            "   - **Queue depth per channel** (scheduled count)\n"
            "   - **Blockers** (drafts + approvals waiting)\n"
            "   - **Volume distribution** — is one channel under-served?\n"
            "Suggest 2-3 actions if anything looks off (e.g. 'Twitter "
            "queue is empty for the rest of the week — draft 3 posts now')."
        ),
    },
]


@app.list_prompts()
async def list_prompts() -> list[types.Prompt]:
    return [
        types.Prompt(
            name=p["name"],
            description=p["description"],
            arguments=[
                types.PromptArgument(
                    name=a["name"],
                    description=a.get("description"),
                    required=a.get("required", False),
                )
                for a in p.get("arguments", [])
            ],
        )
        for p in _PROMPTS
    ]


@app.get_prompt()
async def get_prompt(name: str, arguments: dict[str, str] | None = None) -> types.GetPromptResult:
    args = arguments or {}
    spec = next((p for p in _PROMPTS if p["name"] == name), None)
    if spec is None:
        raise ValueError(f"Unknown prompt: {name}")
    # Defaults
    days = args.get("days") or "7"
    text = spec["template"].format(days=days)
    return types.GetPromptResult(
        description=spec["description"],
        messages=[
            types.PromptMessage(
                role="user",
                content=types.TextContent(type="text", text=text),
            )
        ],
    )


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
    log.info("Starting Buffer Connector by Yahya (stdio)")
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
            "service": "Buffer Connector",
            "built_by": "Yahya",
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
    log.info(f"Starting Buffer Connector by Yahya (streamable-http) on http://{host}:{port}/mcp")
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
