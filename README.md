# Buffer Connector

> **Buffer Connector — built by Yahya.** A self-hosted middleware MCP server that proxies Buffer's official MCP with token auth, CORS, audit logging, **13 derived analytics tools**, and 3 skill prompts.

A Model Context Protocol server that sits between your Claude / ChatGPT / Cursor clients and Buffer's hosted MCP at `mcp.buffer.com`. Wraps Buffer's 11 native tools 1:1, adds per-client token auth so multiple agents can share one Buffer account without sharing the Buffer access token, logs every tool call for audit, and adds 13 derived analyses + 3 skill prompts on top — **24 tools total**.

Built with the same hardening as my other MCPs ([gsc-mcp](https://github.com/thesyedyahya/gsc-mcp), [ga4-mcp](https://github.com/thesyedyahya/ga4-mcp), [gtm-mcp](https://github.com/thesyedyahya/gtm-mcp)) — streamable-HTTP transport, CORS, no-compress, `/healthz`, the bare-`/mcp` path-rewrite fix, and the missing-capabilities fix that makes the Claude web connector actually load.

## Why a middleware layer

Buffer's official MCP is a single endpoint guarded by one bearer token. That token has full GraphQL access to your Buffer account — including `execute_mutation`, which can delete or modify anything. Embedding it in a Claude.ai connector URL means every chat with the connector enabled has unrestricted write access.

This server fixes that:

- **Per-client tokens.** Issue one token per agent / team / project. Rotate any of them without touching the Buffer token.
- **Audit log.** Every tool call is logged (name + arg keys, not arg values for PII reasons).
- **Same hardening as my other MCPs.** Token auth (4 input paths), CORS, no-compress, `/healthz`, path-rewrite.

## Tool surface

**Proxied from Buffer (11 tools)**
`get_account` · `list_channels` · `get_channel` · `list_posts` · `get_post` · `create_idea` · `create_post` · `delete_post` · `introspect_schema` · `execute_query` · `execute_mutation`

These pass through 1:1 — same names, same schemas, same return shapes. Buffer's tool catalogue is fetched at startup and re-exported.

**Derived analyses (13 tools — added by this server)**

*Overview + audit*

| Tool | What it does |
|---|---|
| `account_overview` | One-shot snapshot: account + organization + channels + per-channel status counts + alerts. Call this first for general questions. |
| `posts_summary` | Counts of sent / scheduled / draft / needs_approval / failed posts per channel over a window. |
| `find_inactive_channels` | Channels with no posts in the last N days + connection state (disconnected/locked). |
| `recent_failed_posts` | Operational triage of failed/errored posts with cause and channel context. |

*Publishing intelligence*

| Tool | What it does |
|---|---|
| `posting_cadence` | Posts/day average, longest gap, and silent streaks per channel. |
| `best_publishing_times` | Hour-of-day × day-of-week histogram of when posts actually go out, in any IANA timezone. |
| `daily_limits_status` | Per-channel posting headroom for today via Buffer's `dailyPostingLimits` query — `safe` / `approaching_limit` / `blocked`. |
| `channel_workload_balance` | Compare actual publishing volume per channel against a target weekly volume. `over_served` / `on_target` / `under_served` labels. |
| `idea_pipeline_summary` | Upstream content snapshot — drafts, needs_approval, scheduled, oldest-draft age, empty-pipeline flags. |

*Content quality*

| Tool | What it does |
|---|---|
| `tag_analytics` | Tag-usage counts, untagged-post ratio, per-channel tag frequency. |
| `duplicate_post_check` | Find near-duplicate posts via token-set Jaccard similarity. Supports `draft_text` mode to check a new draft against the catalogue before publishing. |
| `posts_activity_log` | Time-sorted feed of recent post events (created/sent/failed) across all channels. |

*Export*

| Tool | What it does |
|---|---|
| `export_posts_to_csv` | CSV-formatted post export ready for Excel / Sheets. Status filter, configurable window, attribution footer. |

Every derived tool stamps a `_credit` field with attribution (tool name, author, repo) on its JSON output. Most collapse 2-5 Buffer calls into one, saving the LLM round-trips and the Buffer rate-limit budget.

## Highlights

- **MCP-over-MCP proxy** — your server speaks MCP on both sides (FastMCP downstream, MCP Python client upstream)
- **Three transports** — `stdio` (Claude Desktop), `streamable-http` (Claude web connector + Cursor + remote), `sse` (legacy)
- **Token-gated** — accepts the token via `?token=`, `Authorization: Bearer`, `X-Api-Key`, or `Mcp-Auth-Token`
- **CORS** wildcard by default; token gates access; restrict via `MCP_ALLOWED_ORIGINS`
- **No-compress middleware** on `/mcp`, `/sse`, `/messages` — prevents Traefik/Cloudflare from brotli-encoding event streams (Claude web connector parses event-stream strictly and fails on compressed bodies)
- **Pure-ASGI path rewriter** — bare `POST /mcp` works without a 307 → http:// redirect
- **`/healthz`** unauthenticated, returns upstream tool count for liveness + connectivity check
- **Audit logging** — every tool call logged with name + arg keys
- **Startup snapshot of upstream tools** — fast first-request latency

## Quick start — local (Claude Desktop)

```bash
git clone https://github.com/thesyedyahya/buffer-mcp.git
cd buffer-mcp
uv venv .venv
uv pip install -e .
export BUFFER_ACCESS_TOKEN=your-buffer-token
buffer-mcp
```

In `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "buffer": {
      "command": "/abs/path/to/.venv/bin/buffer-mcp",
      "env": {
        "BUFFER_ACCESS_TOKEN": "your-buffer-token"
      }
    }
  }
}
```

## Quick start — remote (Docker / Dokploy / any VPS)

```bash
docker build -t buffer-mcp .
docker run -d -p 8080:8080 \
  -e BUFFER_ACCESS_TOKEN="your-buffer-token" \
  -e MCP_AUTH_TOKEN="$(openssl rand -hex 32)" \
  -e MCP_ALLOWED_ORIGINS="*" \
  buffer-mcp
```

Put Caddy / Traefik in front for HTTPS, point a domain at it, then in Claude:

```
https://mcp-buffer.example.com/mcp?token=<your-mcp-auth-token>
```

See [.env.example](.env.example) for the full env reference.

## Auth — two layers

| Layer | Token | Stored | Used for |
|---|---|---|---|
| **Client → this server** | `MCP_AUTH_TOKEN` | env on your server | Gates Claude/Cursor/etc access to this MCP. Rotate freely. Issue multiple. |
| **This server → Buffer** | `BUFFER_ACCESS_TOKEN` | env on your server | Calls upstream Buffer MCP. Single token, server-side only. Never leaves the server. |

Get the Buffer token from https://publish.buffer.com → Settings → Developers (or via OAuth for production).

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `BUFFER_ACCESS_TOKEN` | **yes** | — | Upstream Buffer personal-access / OAuth token |
| `BUFFER_MCP_URL` | No | `https://mcp.buffer.com/mcp` | Override if Buffer relocates |
| `MCP_AUTH_TOKEN` | Public deploy | — | If unset, server runs open |
| `MCP_TRANSPORT` | No | `stdio` (local), `streamable-http` (Docker) | `stdio` / `streamable-http` |
| `MCP_HOST` | No | `0.0.0.0` (Docker) | Bind host |
| `MCP_PORT` | No | `8080` | Bind port |
| `MCP_ALLOWED_ORIGINS` | No | `*` | CORS allowlist (token gates access) |

## Sample prompts

After connecting:

- "Using buffer, get my account details and list all connected channels."
- "Using buffer, find inactive channels — anything with no posts in the last 21 days."
- "Using buffer, give me a posts summary for the last 30 days — which channels are most active?"
- "Using buffer, list draft posts that need approval, sorted oldest first."
- "Using buffer, create a draft idea for LinkedIn about MCP servers and AI integration."

## Architecture

```
   Claude.ai web                Cursor / Claude Desktop
        │                              │
        └──────────────┬───────────────┘
                       ▼
            ┌─────────────────────┐
            │  buffer-mcp (this)  │
            │  ┌──────────────┐   │
            │  │ TokenAuth    │   │  ← MCP_AUTH_TOKEN
            │  │ NoCompress   │   │
            │  │ CORS         │   │
            │  │ AuditLog     │   │
            │  └──────────────┘   │
            │  ┌──────────────┐   │
            │  │ FastMCP      │   │  ← /mcp, /healthz
            │  │ + derived    │   │
            │  │   handlers   │   │
            │  └──────────────┘   │
            │  ┌──────────────┐   │
            │  │ MCP client   │   │  ← BUFFER_ACCESS_TOKEN
            │  └──────────────┘   │
            └──────────┬──────────┘
                       ▼
                mcp.buffer.com/mcp
```

Connection lifecycle: a new upstream MCP session is opened per tool call (~300-500ms overhead). Trade-off is intentional — long-lived sessions through proxies have their own failure modes and Buffer's MCP doesn't preserve interesting cross-call state.

## License

MIT. See [LICENSE](LICENSE).

## About

**Buffer Connector** is built by Yahya ([@thesyedyahya](https://github.com/thesyedyahya)). I build production MCP servers and connectors for Claude, ChatGPT, and Cursor — custom ones over any API, or hardened middleware proxies in front of vendor MCPs. If you need one, open an issue or reach me on Upwork or Fiverr.
