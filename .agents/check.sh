#!/usr/bin/env bash
# Validate local Markdown file references in the agent guidance.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
failed=0
git diff --check || failed=1
git diff --cached --check || failed=1
link='\]\(([^)]+)\)'
for file in AGENTS.md .agents/*.md .agents/books/*.mini.md; do
    while IFS= read -r line || [[ -n "$line" ]]; do
        while [[ $line =~ $link ]]; do
            target=${BASH_REMATCH[1]%%#*}
            line=${line#*")"}
            case "$target" in
                ""|https://*|http://*) continue ;;
            esac
            if [[ ! -s "$(dirname -- "$file")/$target" ]]; then
                printf '%s links to a missing or empty file %s\n' "$file" "$target" >&2
                failed=1
            fi
        done
    done < "$file"
done
for book in .agents/books/*.mini.md; do
    if ! grep -Fq "($book)" AGENTS.md; then
        printf 'AGENTS.md does not reference %s\n' "$book" >&2
        failed=1
    fi
done
exit "$failed"
