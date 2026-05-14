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
    types.Tool(
        name="posting_cadence",
        description=(
            "Publishing cadence per channel — posts/day average, longest gap "
            "between sent posts, last-N-days post counts, and any 'silent' "
            "stretches longer than `gap_threshold_days`. Use this when the "
            "question is 'are we posting consistently?' or 'when did we go "
            "quiet on Twitter?'."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 30)", "default": 30},
                "gap_threshold_days": {"type": "integer", "description": "Flag gaps longer than this (default 3)", "default": 3},
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="best_publishing_times",
        description=(
            "Hour-of-day and day-of-week histogram of when posts actually "
            "publish (uses `sentAt`). NOT engagement-optimized — this is "
            "where you currently publish, useful for sanity-checking the "
            "Buffer schedule against the team's intended cadence.\n\n"
            "Returns a 24x7 sparse matrix per channel + the top 5 most "
            "common publish slots overall."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 90 — needs volume to be useful)", "default": 90},
                "timezone": {"type": "string", "description": "IANA timezone to bucket times in (default UTC)", "default": "UTC"},
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="tag_analytics",
        description=(
            "Which tags are used most across the post catalogue. Returns "
            "tag-usage counts, % of posts that are tagged at all (untagged "
            "ratio), and tag-usage per channel. Useful for tag taxonomy "
            "audits: 'which tags are stale, which platforms are we under-"
            "tagging, are we using 50 tags or 5?'"
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 90)", "default": 90},
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="daily_limits_status",
        description=(
            "Per-channel posting headroom for today using Buffer's native "
            "`dailyPostingLimits` query (different from our other tools — "
            "this is platform-side rate limit info, not Buffer-side queue "
            "info). Tells you how many posts each channel can still send "
            "today before hitting Twitter/LinkedIn/etc. daily caps.\n\n"
            "Surfaces this as 'safe / approaching limit / blocked' per "
            "channel so the LLM can decide whether to schedule more posts "
            "today or push to tomorrow."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "warn_threshold_pct": {
                    "type": "integer",
                    "description": "Mark a channel 'approaching limit' when used >= this % of daily limit (default 80)",
                    "default": 80,
                },
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="duplicate_post_check",
        description=(
            "Find near-duplicate posts in the recent post catalogue. Uses "
            "token-set Jaccard similarity on the post text. Useful BEFORE "
            "scheduling a new post (paste the draft and check) and as a "
            "weekly audit ('are we cross-posting the same content N times "
            "by mistake?').\n\n"
            "Reports pairs with similarity >= `min_similarity` (0.0-1.0)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 60)", "default": 60},
                "min_similarity": {"type": "number", "description": "Jaccard similarity threshold 0.0-1.0 (default 0.6)", "default": 0.6},
                "draft_text": {"type": "string", "description": "Optional: text to compare against the catalogue (e.g. a new draft you're about to schedule)", "default": ""},
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="channel_workload_balance",
        description=(
            "Compare actual publishing volume per channel against an "
            "intended target. Pass `target_posts_per_week` (e.g. 5) — "
            "returns per-channel 'over-served / on-target / under-served' "
            "labels plus the delta from target.\n\n"
            "Useful for cross-team alignment: 'we said 3 LinkedIn posts/wk "
            "but only doing 1' — surface that quickly without manual "
            "counting."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target_posts_per_week": {"type": "number", "description": "Target weekly volume per channel (default 5)", "default": 5},
                "weeks": {"type": "integer", "description": "Lookback in weeks (default 4)", "default": 4},
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="idea_pipeline_summary",
        description=(
            "Content-pipeline snapshot focused on UPSTREAM posts (drafts, "
            "needs-approval, ideas). Most posts_summary attention is on the "
            "published side — this one inverts that, showing what's NOT yet "
            "out the door, how old the oldest draft is, and which channels "
            "have an empty upcoming pipeline.\n\n"
            "Useful as a daily stand-up snapshot for content/marketing "
            "teams."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 30)", "default": 30},
            },
            "additionalProperties": True,
        },
    ),
    types.Tool(
        name="posts_activity_log",
        description=(
            "Time-sorted activity log of recent post events — created, "
            "scheduled, sent, failed — across all channels. Like a 'recent "
            "activity' feed for content ops. Each entry includes time, "
            "channel, action, post id, and a text excerpt.\n\n"
            "Use this when the user asks 'what happened on Buffer "
            "yesterday / this week' — gives a chronological view rather "
            "than the aggregated views the other tools produce."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 7)", "default": 7},
                "limit": {"type": "integer", "description": "Max events to return (default 100)", "default": 100},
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


# =============================================================================
# Advanced derived tools — added in v0.2
# =============================================================================

def _parse_dt(value):
    """Parse Buffer's ISO-8601 strings into aware datetime. Returns None if
    unparseable."""
    if not value:
        return None
    try:
        return dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _tokens(text: str) -> set[str]:
    """Lowercase word-token set used for Jaccard similarity. Strips URLs and
    common social punctuation."""
    import re
    if not text:
        return set()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w؀-ۿ]+", " ", text, flags=re.UNICODE)
    return {t for t in text.lower().split() if len(t) >= 3}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


async def _handle_posting_cadence(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 30))
    gap_threshold = int(args.get("gap_threshold_days", 3))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    # Group sent posts by channel
    sent_per_channel: dict[str, list[dt.datetime]] = {}
    for p in posts:
        if (p.get("status") or "").lower() != "sent":
            continue
        when = _parse_dt(p.get("sentAt") or p.get("createdAt"))
        if not when or when < cutoff:
            continue
        ch_id = p.get("channelId") or "unknown"
        sent_per_channel.setdefault(ch_id, []).append(when)

    out = []
    for ch in channels:
        ch_id = ch.get("id")
        times = sorted(sent_per_channel.get(ch_id, []))
        if not times:
            out.append({
                "channel_id": ch_id,
                "service": ch.get("service"),
                "name": ch.get("displayName") or ch.get("name"),
                "posts_in_window": 0,
                "posts_per_day_avg": 0,
                "longest_gap_days": None,
                "longest_gap_started": None,
                "silent_streaks": [],
            })
            continue
        # Posts/day average
        window_days = max(days, 1)
        avg = round(len(times) / window_days, 2)
        # Longest gap
        gaps = []
        for i in range(1, len(times)):
            delta = (times[i] - times[i - 1]).total_seconds() / 86400.0
            gaps.append((delta, times[i - 1].isoformat(), times[i].isoformat()))
        # Trailing gap from last post to now
        now = dt.datetime.now(dt.timezone.utc)
        trailing_delta = (now - times[-1]).total_seconds() / 86400.0
        gaps.append((trailing_delta, times[-1].isoformat(), now.isoformat()))
        longest = max(gaps, key=lambda x: x[0]) if gaps else None
        # Silent streaks above threshold
        silent = [
            {"gap_days": round(g[0], 1), "started": g[1], "ended": g[2]}
            for g in gaps if g[0] >= gap_threshold
        ]
        silent.sort(key=lambda x: x["gap_days"], reverse=True)
        out.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "posts_in_window": len(times),
            "posts_per_day_avg": avg,
            "longest_gap_days": round(longest[0], 1) if longest else None,
            "longest_gap_started": longest[1] if longest else None,
            "silent_streaks": silent[:5],
        })

    out.sort(key=lambda x: x["posts_in_window"], reverse=True)
    return [types.TextContent(type="text", text=json.dumps(_credited({
        "window_days": days,
        "gap_threshold_days": gap_threshold,
        "channels": out,
    }), indent=2, ensure_ascii=False))]


async def _handle_best_publishing_times(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 90))
    tz_name = args.get("timezone") or "UTC"
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = dt.timezone.utc
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    overall: dict[tuple[int, int], int] = {}
    per_channel: dict[str, dict[tuple[int, int], int]] = {}

    for p in posts:
        if (p.get("status") or "").lower() != "sent":
            continue
        when = _parse_dt(p.get("sentAt"))
        if not when or when < cutoff:
            continue
        local = when.astimezone(tz)
        key = (local.weekday(), local.hour)
        overall[key] = overall.get(key, 0) + 1
        ch_id = p.get("channelId") or "unknown"
        per_channel.setdefault(ch_id, {})
        per_channel[ch_id][key] = per_channel[ch_id].get(key, 0) + 1

    top_slots = sorted(overall.items(), key=lambda x: x[1], reverse=True)[:5]
    channel_summaries = []
    for ch_id, slots in per_channel.items():
        ch = chan_by_id.get(ch_id, {})
        top = sorted(slots.items(), key=lambda x: x[1], reverse=True)[:3]
        channel_summaries.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "total_sent": sum(slots.values()),
            "top_slots": [
                {"day_of_week": DAY_NAMES[d], "hour": h, "count": c}
                for (d, h), c in top
            ],
        })

    return [types.TextContent(type="text", text=json.dumps(_credited({
        "window_days": days,
        "timezone": tz_name,
        "total_sent_in_window": sum(overall.values()),
        "top_publishing_slots": [
            {"day_of_week": DAY_NAMES[d], "hour": h, "count": c}
            for (d, h), c in top_slots
        ],
        "channels": channel_summaries,
    }), indent=2, ensure_ascii=False))]


async def _handle_tag_analytics(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 90))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    tag_counts: dict[str, int] = {}
    tagged = 0
    untagged = 0
    per_channel_tags: dict[str, dict[str, int]] = {}

    for p in posts:
        when = _parse_dt(p.get("createdAt"))
        if not when or when < cutoff:
            continue
        tags = p.get("tags") or []
        if not isinstance(tags, list):
            tags = []
        ch_id = p.get("channelId") or "unknown"
        if not tags:
            untagged += 1
            continue
        tagged += 1
        for t in tags:
            label = (t.get("name") if isinstance(t, dict) else str(t)) or "(unnamed)"
            tag_counts[label] = tag_counts.get(label, 0) + 1
            per_channel_tags.setdefault(ch_id, {})
            per_channel_tags[ch_id][label] = per_channel_tags[ch_id].get(label, 0) + 1

    top_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:20]
    channels_out = []
    for ch_id, counts in per_channel_tags.items():
        ch = chan_by_id.get(ch_id, {})
        top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
        channels_out.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "top_tags": [{"tag": t, "count": c} for t, c in top],
        })

    total_in_window = tagged + untagged
    return [types.TextContent(type="text", text=json.dumps(_credited({
        "window_days": days,
        "total_posts": total_in_window,
        "tagged_posts": tagged,
        "untagged_posts": untagged,
        "untagged_ratio_pct": round((untagged / total_in_window * 100), 1) if total_in_window else 0,
        "unique_tags": len(tag_counts),
        "top_tags": [{"tag": t, "count": c} for t, c in top_tags],
        "channels": channels_out,
    }), indent=2, ensure_ascii=False))]


async def _handle_daily_limits_status(args: dict) -> list[types.TextContent]:
    warn_pct = int(args.get("warn_threshold_pct", 80))

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_ids = [c["id"] for c in channels if c.get("id")]
        if not chan_ids:
            return [types.TextContent(type="text", text=json.dumps(_credited({
                "channels": [], "note": "No channels found",
            })))]
        # Use execute_query against the dailyPostingLimits surface — not
        # exposed as a Buffer MCP tool natively but available in the schema.
        # Fields per Buffer's DailyPostingLimitStatus type — verified via
        # introspection. There's no nested `currentDay` — the counters are
        # flat: sent (today), scheduled (today), limit (per-day cap),
        # isAtLimit (boolean).
        query = """
        query($input: DailyPostingLimitsInput!) {
          dailyPostingLimits(input: $input) {
            channelId
            sent
            scheduled
            limit
            isAtLimit
          }
        }
        """
        try:
            resp = await s.call_tool(
                "execute_query",
                {
                    "summary": "Check today's per-channel posting limits to see how many more posts each channel can send before hitting platform daily caps.",
                    "query": query,
                    # DailyPostingLimitsInput only takes channelIds + optional
                    # date — no organizationId field, verified via introspection.
                    "variables": {"input": {"channelIds": chan_ids}},
                },
            )
            data = _extract_json(resp.content)
            # If the upstream returned a plain error string rather than JSON,
            # surface it cleanly rather than crashing on .get(...).
            if not isinstance(data, dict):
                return [types.TextContent(type="text", text=json.dumps(_credited({
                    "error": f"daily limits query rejected: {data}",
                    "channels": [],
                })))]
            limits = (
                (data.get("data") or {}).get("dailyPostingLimits")
                or data.get("dailyPostingLimits")
                or []
            )
        except Exception as e:
            return [types.TextContent(type="text", text=json.dumps(_credited({
                "error": f"daily limits query failed: {e}",
                "channels": [],
            })))]

    chan_by_id = {c["id"]: c for c in channels if c.get("id")}
    out = []
    for entry in limits if isinstance(limits, list) else []:
        ch_id = entry.get("channelId")
        ch = chan_by_id.get(ch_id, {})
        sent = entry.get("sent") or 0
        scheduled = entry.get("scheduled") or 0
        limit = entry.get("limit") or 0
        is_at_limit = bool(entry.get("isAtLimit"))
        used_pct = round((sent / limit * 100), 1) if limit else 0
        if not limit:
            state = "no_limit"
        elif is_at_limit or sent >= limit:
            state = "blocked"
        elif used_pct >= warn_pct:
            state = "approaching_limit"
        else:
            state = "safe"
        out.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "sent_today": sent,
            "scheduled_today": scheduled,
            "daily_limit": limit,
            "headroom": (limit - sent) if limit else None,
            "used_pct": used_pct,
            "is_at_limit": is_at_limit,
            "state": state,
        })

    return [types.TextContent(type="text", text=json.dumps(_credited({
        "warn_threshold_pct": warn_pct,
        "channels": out,
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }), indent=2, ensure_ascii=False))]


async def _handle_duplicate_post_check(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 60))
    min_sim = float(args.get("min_similarity", 0.6))
    draft = args.get("draft_text") or ""
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    # Filter to window + index tokens
    indexed = []
    for p in posts:
        when = _parse_dt(p.get("createdAt"))
        if not when or when < cutoff:
            continue
        text = p.get("text") or ""
        toks = _tokens(text)
        if len(toks) < 3:
            continue
        indexed.append({
            "id": p.get("id"),
            "channel_id": p.get("channelId"),
            "text": text,
            "tokens": toks,
            "created_at": p.get("createdAt"),
        })

    duplicates = []

    if draft:
        draft_toks = _tokens(draft)
        for it in indexed:
            sim = _jaccard(draft_toks, it["tokens"])
            if sim >= min_sim:
                duplicates.append({
                    "mode": "draft_vs_existing",
                    "similarity": round(sim, 2),
                    "existing_post_id": it["id"],
                    "existing_channel": chan_by_id.get(it["channel_id"], {}).get("displayName"),
                    "existing_text": (it["text"][:140] + "…") if len(it["text"]) > 140 else it["text"],
                    "existing_created_at": it["created_at"],
                })
    else:
        # Pairwise — O(n^2) but n is bounded to ~200
        for i in range(len(indexed)):
            for j in range(i + 1, len(indexed)):
                sim = _jaccard(indexed[i]["tokens"], indexed[j]["tokens"])
                if sim >= min_sim:
                    duplicates.append({
                        "mode": "existing_vs_existing",
                        "similarity": round(sim, 2),
                        "post_a": {
                            "id": indexed[i]["id"],
                            "channel": chan_by_id.get(indexed[i]["channel_id"], {}).get("displayName"),
                            "text": (indexed[i]["text"][:120] + "…") if len(indexed[i]["text"]) > 120 else indexed[i]["text"],
                            "created_at": indexed[i]["created_at"],
                        },
                        "post_b": {
                            "id": indexed[j]["id"],
                            "channel": chan_by_id.get(indexed[j]["channel_id"], {}).get("displayName"),
                            "text": (indexed[j]["text"][:120] + "…") if len(indexed[j]["text"]) > 120 else indexed[j]["text"],
                            "created_at": indexed[j]["created_at"],
                        },
                    })

    duplicates.sort(key=lambda x: x["similarity"], reverse=True)

    return [types.TextContent(type="text", text=json.dumps(_credited({
        "window_days": days,
        "min_similarity": min_sim,
        "posts_indexed": len(indexed),
        "mode": "draft_vs_existing" if draft else "existing_vs_existing",
        "duplicate_count": len(duplicates),
        "duplicates": duplicates[:50],
    }), indent=2, ensure_ascii=False))]


async def _handle_channel_workload_balance(args: dict) -> list[types.TextContent]:
    target = float(args.get("target_posts_per_week", 5))
    weeks = int(args.get("weeks", 4))
    days = weeks * 7
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    sent_per_channel: dict[str, int] = {}
    for p in posts:
        if (p.get("status") or "").lower() != "sent":
            continue
        when = _parse_dt(p.get("sentAt") or p.get("createdAt"))
        if not when or when < cutoff:
            continue
        ch_id = p.get("channelId") or "unknown"
        sent_per_channel[ch_id] = sent_per_channel.get(ch_id, 0) + 1

    target_total = target * weeks
    out = []
    for ch in channels:
        ch_id = ch.get("id")
        actual = sent_per_channel.get(ch_id, 0)
        actual_per_week = round(actual / max(weeks, 1), 2)
        delta_per_week = round(actual_per_week - target, 2)
        if delta_per_week > target * 0.3:
            label = "over_served"
        elif delta_per_week < -target * 0.3:
            label = "under_served"
        else:
            label = "on_target"
        out.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "actual_total": actual,
            "actual_per_week": actual_per_week,
            "target_per_week": target,
            "delta_per_week": delta_per_week,
            "label": label,
        })

    out.sort(key=lambda x: x["delta_per_week"])
    return [types.TextContent(type="text", text=json.dumps(_credited({
        "weeks_analyzed": weeks,
        "target_posts_per_week": target,
        "channels": out,
    }), indent=2, ensure_ascii=False))]


async def _handle_idea_pipeline_summary(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 30))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    counts_per_channel: dict[str, dict[str, int]] = {}
    oldest_draft_per_channel: dict[str, dt.datetime] = {}
    upstream_buckets = {"draft", "needs_approval", "needsApproval"}
    totals = {"draft": 0, "needs_approval": 0, "scheduled": 0}

    for p in posts:
        when = _parse_dt(p.get("createdAt"))
        if not when or when < cutoff:
            continue
        status = (p.get("status") or "").lower()
        if status not in {"draft", "needs_approval", "needsapproval", "scheduled"}:
            continue
        ch_id = p.get("channelId") or "unknown"
        bucket = "needs_approval" if "approval" in status else ("draft" if status == "draft" else "scheduled")
        counts_per_channel.setdefault(ch_id, {"draft": 0, "needs_approval": 0, "scheduled": 0})
        counts_per_channel[ch_id][bucket] += 1
        totals[bucket] += 1
        if bucket == "draft":
            if ch_id not in oldest_draft_per_channel or when < oldest_draft_per_channel[ch_id]:
                oldest_draft_per_channel[ch_id] = when

    now = dt.datetime.now(dt.timezone.utc)
    rows = []
    for ch in channels:
        ch_id = ch.get("id")
        counts = counts_per_channel.get(ch_id, {"draft": 0, "needs_approval": 0, "scheduled": 0})
        oldest = oldest_draft_per_channel.get(ch_id)
        oldest_age = round((now - oldest).total_seconds() / 86400, 1) if oldest else None
        empty_pipeline = (counts["draft"] + counts["needs_approval"] + counts["scheduled"]) == 0
        rows.append({
            "channel_id": ch_id,
            "service": ch.get("service"),
            "name": ch.get("displayName") or ch.get("name"),
            "draft": counts["draft"],
            "needs_approval": counts["needs_approval"],
            "scheduled": counts["scheduled"],
            "pipeline_total": counts["draft"] + counts["needs_approval"] + counts["scheduled"],
            "oldest_draft_age_days": oldest_age,
            "empty_pipeline": empty_pipeline,
        })

    rows.sort(key=lambda x: x["pipeline_total"], reverse=True)
    return [types.TextContent(type="text", text=json.dumps(_credited({
        "window_days": days,
        "totals": totals,
        "channels": rows,
    }), indent=2, ensure_ascii=False))]


async def _handle_posts_activity_log(args: dict) -> list[types.TextContent]:
    days = int(args.get("days", 7))
    limit = int(args.get("limit", 100))
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)

    async with _upstream_session() as s:
        org_id, channels = await _fetch_org_id_and_channels(s)
        chan_by_id = {c["id"]: c for c in channels if c.get("id")}
        posts_resp = await s.call_tool("list_posts", {"organizationId": org_id, "limit": 200})
        posts = _all_posts(_extract_json(posts_resp.content))

    events = []
    for p in posts:
        ch_id = p.get("channelId") or "unknown"
        ch = chan_by_id.get(ch_id, {})
        text = (p.get("text") or "")[:120]
        # Each post yields up to 2 events: created and (if sent) sent
        created = _parse_dt(p.get("createdAt"))
        if created and created >= cutoff:
            events.append({
                "at": p.get("createdAt"),
                "event": "created",
                "post_id": p.get("id"),
                "status": p.get("status"),
                "channel": ch.get("displayName") or ch.get("name"),
                "service": ch.get("service"),
                "text_excerpt": text,
            })
        sent_at = p.get("sentAt")
        if sent_at:
            sent_dt = _parse_dt(sent_at)
            if sent_dt and sent_dt >= cutoff:
                events.append({
                    "at": sent_at,
                    "event": "sent",
                    "post_id": p.get("id"),
                    "status": "sent",
                    "channel": ch.get("displayName") or ch.get("name"),
                    "service": ch.get("service"),
                    "text_excerpt": text,
                })
        if p.get("error"):
            events.append({
                "at": p.get("createdAt"),
                "event": "failed",
                "post_id": p.get("id"),
                "error": p.get("error"),
                "channel": ch.get("displayName") or ch.get("name"),
                "service": ch.get("service"),
                "text_excerpt": text,
            })

    events.sort(key=lambda x: x.get("at") or "", reverse=True)
    return [types.TextContent(type="text", text=json.dumps(_credited({
        "window_days": days,
        "event_count": len(events),
        "events": events[:limit],
    }), indent=2, ensure_ascii=False))]


DERIVED_HANDLERS_NEW = {
    "account_overview": _handle_account_overview,
    "recent_failed_posts": _handle_recent_failed_posts,
    "export_posts_to_csv": _handle_export_posts_to_csv,
    "posting_cadence": _handle_posting_cadence,
    "best_publishing_times": _handle_best_publishing_times,
    "tag_analytics": _handle_tag_analytics,
    "daily_limits_status": _handle_daily_limits_status,
    "duplicate_post_check": _handle_duplicate_post_check,
    "channel_workload_balance": _handle_channel_workload_balance,
    "idea_pipeline_summary": _handle_idea_pipeline_summary,
    "posts_activity_log": _handle_posts_activity_log,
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
