#!/usr/bin/env bash
# Regenerate the WOFF2 font subset that postrender.py embeds into each demo SVG.
#
# termsvg lays every text run and cursor on a 12px grid (20px font, 0.6em advance)
# and writes a generic font stack. Embedding a subset of Source Code Pro pins every
# glyph to the 0.6em grid in every browser.
#
# Outputs written next to this script:
#   demo-font.woff2    WOFF2 font subset for GLYPHS below
#   demo-font.chars    Covered glyphs on one line, verified by postrender.py
#   demo-font.LICENSE  Upstream OFL-1.1 license text
set -euo pipefail

cd "$(dirname "$0")"

RELEASE='2.042R-u/1.062R-i/1.026R-vf'
ZIP='TTF-source-code-pro-2.042R-u_1.062R-i.zip'
ZIP_SHA256='0c85bac90d15c040b82939aa92bc8404420fccc02e37bbcb9c93a7f21abb52c6'
TTF_IN_ZIP='TTF/SourceCodePro-Regular.ttf'
LICENSE_URL='https://raw.githubusercontent.com/adobe-fonts/source-code-pro/release/LICENSE.md'
LICENSE_SHA256='7c940e28a5388e9bba866cf0e408edda45fe0899ba98665b8f6ab31dc5e4b8ff'

# Printable ASCII plus tmux horizontal border (U+2500) and common typography glyphs
# that model responses can emit (en-dash, em-dash, ellipsis, curly quotes, middle dot).
GLYPHS="$(printf '%b' ' !"#$%&'"'"'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\xc2\xb7\xe2\x80\x93\xe2\x80\x94\xe2\x80\x99\xe2\x80\x9c\xe2\x80\x9d\xe2\x80\xa6\xe2\x94\x80')"

for tool in curl unzip sha256sum uvx; do
  command -v "$tool" >/dev/null || { echo "demo-font: $tool is not on PATH" >&2; exit 1; }
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -fsSL -o "$work/font.zip" "https://github.com/adobe-fonts/source-code-pro/releases/download/$RELEASE/$ZIP"
echo "$ZIP_SHA256  $work/font.zip" | sha256sum -c --quiet
unzip -q -j "$work/font.zip" "$TTF_IN_ZIP" -d "$work"

curl -fsSL -o "$work/LICENSE.md" "$LICENSE_URL"
echo "$LICENSE_SHA256  $work/LICENSE.md" | sha256sum -c --quiet

printf '%s' "$GLYPHS" > "$work/chars.txt"
uvx --quiet --from 'fonttools[woff]' pyftsubset "$work/SourceCodePro-Regular.ttf" \
  --text-file="$work/chars.txt" --flavor=woff2 --no-hinting --desubroutinize \
  --layout-features='' --name-IDs='' --output-file="$work/demo-font.woff2" 2>/dev/null

cp "$work/demo-font.woff2" demo-font.woff2
printf '%s\n' "$GLYPHS" > demo-font.chars
cp "$work/LICENSE.md" demo-font.LICENSE
echo "demo-font: wrote demo-font.woff2 ($(stat -c %s demo-font.woff2) bytes, ${#GLYPHS} glyphs), demo-font.chars, demo-font.LICENSE"
