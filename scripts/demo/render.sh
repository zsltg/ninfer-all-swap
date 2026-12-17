#!/usr/bin/env bash
# Render an asciinema .cast recording (v2 or v3) into a finished animated SVG.
#
# Usage: scripts/demo/render.sh <input.cast> <output.svg>
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <input.cast> <output.svg>" >&2
  exit 2
fi

CAST_IN="$1"
SVG_OUT="$2"
DEMO_THEME="${DEMO_THEME:-dracula}"
TERMSVG_PKG="${TERMSVG_PKG:-github.com/mrmarble/termsvg/cmd/termsvg}"
TERMSVG_VERSION="${TERMSVG_VERSION:-v0.11.0}"
MAX_IDLE="${DEMO_MAX_IDLE:-6s}"

for tool in asciinema go python3; do
  command -v "$tool" >/dev/null || { echo "render: $tool is not on PATH" >&2; exit 1; }
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

asciinema convert --overwrite -f asciicast-v2 "$CAST_IN" "$work/demo-v2.cast"

mkdir -p "$(dirname "$SVG_OUT")"
GOBIN="$work/bin" go install "${TERMSVG_PKG}@${TERMSVG_VERSION}"
if ! "$work/bin/termsvg" export --minify --max-idle "$MAX_IDLE" --theme "$DEMO_THEME" \
  "$work/demo-v2.cast" -o "$SVG_OUT" >"$work/termsvg.log" 2>&1; then
  tr '\r' '\n' <"$work/termsvg.log" | tail -n 20 >&2
  exit 1
fi

python3 scripts/demo/postrender.py "$SVG_OUT"
echo "render: wrote $SVG_OUT ($(stat -c %s "$SVG_OUT") bytes)"
