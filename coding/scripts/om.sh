#!/bin/sh
# Tiny oMLX API helper. usage: om.sh METHOD PATH [json-body]
# Reads the key from OMLX_API_KEY and the server from OMLX_BASE_URL (default http://127.0.0.1:8000); never prints the key.
URL=${OMLX_BASE_URL:-http://127.0.0.1:8000}
if [ -n "${3:-}" ]; then
  curl -s -X "$1" -H "Authorization: Bearer ${OMLX_API_KEY:-}" -H "Content-Type: application/json" "$URL$2" -d "$3"
else
  curl -s -X "$1" -H "Authorization: Bearer ${OMLX_API_KEY:-}" "$URL$2"
fi
