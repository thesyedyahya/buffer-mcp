#!/bin/sh
# Container entrypoint — defaults MCP_* and execs the wrapped command.
# Unlike the Google-MCP entrypoints, this one doesn't need to materialize a
# credentials file: Buffer auth is a single bearer token passed via the
# BUFFER_ACCESS_TOKEN env var.
set -eu

: "${MCP_TRANSPORT:=streamable-http}"
: "${MCP_HOST:=0.0.0.0}"
: "${MCP_PORT:=8080}"
export MCP_TRANSPORT MCP_HOST MCP_PORT

if [ -z "${BUFFER_ACCESS_TOKEN:-}" ]; then
  echo "[entrypoint] WARNING: BUFFER_ACCESS_TOKEN not set — upstream calls will fail"
fi

exec "$@"
