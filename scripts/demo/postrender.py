#!/usr/bin/env python3
"""Finish a termsvg demo SVG in place.

This script performs four steps on a rendered SVG:
1. Verify that every character in the SVG is present in demo-font.chars.
2. Embed demo-font.woff2 as a data URI font-face (ninfer-demo-mono) so every
   browser draws glyphs on termsvg's 0.6em grid without cursor drift.
3. Add a viewBox attribute if termsvg omitted it so width="100%" scales cleanly.
4. Remove cursor blink animations and add a prefers-reduced-motion rule that
   freezes the animation on the final router metrics summary frame.

Usage: scripts/demo/postrender.py docs/assets/demo-suspend-swap.svg
"""

import base64
import html
import re
import sys
from pathlib import Path

FAMILY = "ninfer-demo-mono"
FREEZE_TOKEN = "ninfer:router_wakes_total"
HERE = Path(__file__).resolve().parent
FONT = HERE / "demo-font.woff2"
CHARS = HERE / "demo-font.chars"


def frame_lines(body: str) -> list[str]:
    """Return text rows of one frame from top to bottom."""
    rows: dict[float, list[str]] = {}
    for y, text in re.findall(r'<text[^>]*\by="([0-9.]+)"[^>]*>(.*?)</text>', body):
        rows.setdefault(float(y), []).append(html.unescape(re.sub(r"<[^>]+>", "", text)))
    return ["".join(parts).rstrip() for _, parts in sorted(rows.items())]


def freeze_delay(
    steps: list[tuple[float, int]], frames: dict[int, list[str]], duration: float
) -> float | None:
    """Return the timestamp in seconds for the reduced-motion freeze frame."""
    for (pct, offset), (next_pct, _) in zip(steps, steps[1:]):
        lines = frames.get(offset, [])
        if any(FREEZE_TOKEN in line for line in lines):
            return (pct + next_pct) / 2.0 / 100.0 * duration
    if steps:
        last_pct, last_offset = steps[-1]
        if any(FREEZE_TOKEN in line for line in frames.get(last_offset, [])):
            return last_pct / 100.0 * duration
    return None


def freeze_for_reduced_motion(svg: str) -> tuple[str, str]:
    """Insert a prefers-reduced-motion rule holding the metrics summary frame."""
    anim = re.search(r'style="animation:([\w-]+) ([0-9.]+)s ', svg)
    if not anim:
        return svg, "no frame animation found; termsvg output format may have changed"
    name, duration = anim.group(1), float(anim.group(2))
    keyframes = re.search(r"@keyframes " + re.escape(name) + r"\{(.*?)\}\}", svg, re.S)
    if not keyframes:
        return svg, f"no @keyframes {name} found"
    steps = [
        (float(pct), -int(x))
        for pct, x in re.findall(
            r"([0-9.]+)%\{transform:translateX\((-?\d+)px\)", keyframes.group(1)
        )
    ]
    frames = {
        int(x): frame_lines(body)
        for x, body in re.findall(r'<g transform="translate\((\d+),0\)">(.*?)</g>', svg)
    }
    delay = freeze_delay(steps, frames, duration)
    if delay is None:
        return svg, f"no frame contains {FREEZE_TOKEN!r} for the reduced-motion freeze"
    rule = (
        "@media (prefers-reduced-motion: reduce){"
        f'g[style*="animation:{name} "]'
        "{animation-play-state:paused!important;"
        f"animation-delay:-{delay:.3f}s!important}}}}"
    )
    return svg.replace("</style>", rule + "</style>", 1), ""


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: postrender.py <svg>", file=sys.stderr)
        return 2
    svg_path = Path(sys.argv[1])
    svg = svg_path.read_text(encoding="utf-8")
    if FAMILY in svg:
        print(f"postrender: {svg_path} already embeds {FAMILY}", file=sys.stderr)
        return 1

    covered = set(CHARS.read_text(encoding="utf-8").rstrip("\n"))
    typed: set[str] = set()
    for m in re.finditer(r"<text[^>]*>([^<]*)</text>", svg):
        typed.update(html.unescape(m.group(1)))
    missing = sorted(typed - covered)
    if missing:
        shown = " ".join(f"U+{ord(c):04X} {c!r}" for c in missing)
        print(
            f"postrender: recording uses glyphs absent from demo-font.chars: {shown}\n"
            "  add them to scripts/demo/font.sh, run `bash scripts/demo/font.sh`, "
            "and render again",
            file=sys.stderr,
        )
        return 1

    stack = re.search(r"font-family:([^;}]+)", svg)
    if not stack:
        print("postrender: no font-family found in SVG", file=sys.stderr)
        return 1
    svg = svg.replace(stack.group(0), f"font-family:'{FAMILY}',monospace", 1)

    woff2 = base64.b64encode(FONT.read_bytes()).decode("ascii")
    face = (
        f"@font-face{{font-family:'{FAMILY}';"
        f"src:url(data:font/woff2;base64,{woff2}) format('woff2')}}"
    )
    if "<style>" not in svg:
        print("postrender: no <style> element found in SVG", file=sys.stderr)
        return 1
    svg = svg.replace("<style>", "<style>" + face, 1)

    root = re.match(r'<svg\b[^>]*\bwidth="([0-9.e]+)"[^>]*\bheight="([0-9.e]+)"', svg)
    if not root:
        print("postrender: root <svg> lacks width/height", file=sys.stderr)
        return 1
    if "viewBox=" not in root.group(0):
        w, h = (int(float(v)) for v in root.groups())
        svg = svg.replace("<svg ", f'<svg viewBox="0 0 {w} {h}" ', 1)

    blink = re.search(r"@keyframes blink\{[^}]*\}[^}]*\}\}?", svg)
    if blink:
        svg = svg.replace(blink.group(0), "", 1)
        svg = re.sub(r";?animation:blink[^;}]*", "", svg, count=1)

    svg, err = freeze_for_reduced_motion(svg)
    if err:
        print(f"postrender: {err}", file=sys.stderr)
        return 1

    svg_path.write_text(svg, encoding="utf-8")
    print(
        f"postrender: embedded {FONT.name} ({FONT.stat().st_size} bytes) into {svg_path}, "
        "added viewBox and reduced-motion freeze"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
