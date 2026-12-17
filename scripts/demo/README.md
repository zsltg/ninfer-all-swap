# Recorded Router Demo

This directory builds the animated terminal SVG for [README.md](../../README.md):

- `docs/assets/demo-cross-family-swap.svg`: cross-family swapping between `qwen3.8-27b` (`Qwen3.8-27B GSQ-RCO IQ3_S`, suspend and wake in host RAM) and `gemma-4-26b-a4b` (`Gemma 4 26B-A4B QAT Q4_0`, evict and reload).

The recording uses a vertical `tmux` split. The top pane runs `ninfer-serve` in router mode so you can read the `router | <event>` lines in real time. The bottom pane sends three `POST /v1/chat/completions` requests (Model A, Model B, then Model A again).

## Prerequisites on the GPU host

Install `tmux`, `expect`, `curl`, `jq`, and `asciinema` 3.x on the Linux GPU machine (for example a Vast.ai 24 GB RTX 3090 or RTX 4090 instance with 64 GB or more of host RAM).

If you want to render the SVG on the same machine, install Go and Python 3. If Go is not installed on the GPU host, pass `RENDER=0` to record only the `.cast` file, copy it to a machine that has Go and `asciinema` 3.x, and run the `render` target there.

Download the two artifacts into a local `models/` folder:

```bash
hf download WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --local-dir models
hf download WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer --local-dir models
```

## Record the demo

Run the target from the repository root:

```bash
make -f scripts/demo/demo.mk record-cross-family-swap \
  NINFER_SERVE=./build/apps/ninfer-serve \
  MODEL_A_PATH="$PWD/models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer" \
  MODEL_B_PATH="$PWD/models/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer"
```

If you recorded with `RENDER=0` on Vast.ai, render the `.cast` file locally:

```bash
make -f scripts/demo/demo.mk render CAST=/tmp/ninfer-demo/cross-family-swap.cast OUT=docs/assets/demo-cross-family-swap.svg
```

## Embedded font subset

`scripts/demo/postrender.py` embeds `demo-font.woff2` (a Source Code Pro subset under OFL-1.1) so browsers draw every character on the `termsvg` monospace grid without cursor drift. If a recording prints a character outside `demo-font.chars`, `postrender.py` stops and lists the missing code points. Add them to `GLYPHS` in `scripts/demo/font.sh`, run `make -f scripts/demo/demo.mk demo-font`, and render the SVG again.
