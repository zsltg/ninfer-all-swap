# Record and render the two NInfer-all-swap terminal demos.
#
# Usage:
#   make -f scripts/demo/demo.mk record-suspend-swap \
#     MODEL_A_PATH=/models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
#     MODEL_B_PATH=/models/Ternary-Bonsai-2-27B-ninfer-v3.ninfer
#
#   make -f scripts/demo/demo.mk record-cross-family-swap \
#     MODEL_A_PATH=/models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
#     MODEL_B_PATH=/models/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer
#
# To record only the .cast file on a GPU host without Go installed, pass RENDER=0,
# then copy the .cast file back and run:
#   make -f scripts/demo/demo.mk render CAST=/path/to/demo.cast OUT=docs/assets/demo-suspend-swap.svg

DEMO_COLS          ?= 112
DEMO_ROWS          ?= 30
DEMO_TOP_ROWS      ?= 13
DEMO_PORT          ?= 8080
DEMO_THEME         ?= dracula
DEMO_IDLE_LIMIT    ?= 1.5
DEMO_READY_TIMEOUT ?= 180
DEMO_ROOT          ?= /tmp/ninfer-demo
NINFER_SERVE       ?= ./build/apps/ninfer-serve
RENDER             ?= 1

SUSPEND_CAST       := $(DEMO_ROOT)/suspend-swap.cast
SUSPEND_SVG        := docs/assets/demo-suspend-swap.svg
CROSS_CAST         := $(DEMO_ROOT)/cross-family-swap.cast
CROSS_SVG          := docs/assets/demo-cross-family-swap.svg

.PHONY: demo-font render record-suspend-swap record-cross-family-swap

demo-font:
	@bash scripts/demo/font.sh

render:
	@test -n "$(CAST)" && test -n "$(OUT)" || { echo "usage: make -f scripts/demo/demo.mk render CAST=<in.cast> OUT=<out.svg>"; exit 2; }
	@DEMO_THEME=$(DEMO_THEME) bash scripts/demo/render.sh "$(CAST)" "$(OUT)"

record-suspend-swap:
	@test -n "$(MODEL_A_PATH)" && test -n "$(MODEL_B_PATH)" || { echo "Set MODEL_A_PATH (Qwen3.8-27B) and MODEL_B_PATH (Ternary Bonsai 2 27B)."; exit 2; }
	@test -x "$(NINFER_SERVE)" || { echo "NINFER_SERVE=$(NINFER_SERVE) is not executable."; exit 1; }
	@for t in tmux expect asciinema curl jq; do command -v $$t >/dev/null || { echo "Missing tool: $$t"; exit 1; }; done
	@rm -rf "$(DEMO_ROOT)/suspend-swap" && mkdir -p "$(DEMO_ROOT)/suspend-swap"
	@sed -e "s|@MODEL_A_PATH@|$(MODEL_A_PATH)|g" -e "s|@MODEL_B_PATH@|$(MODEL_B_PATH)|g" \
		scripts/demo/suspend-swap.ini.in > "$(DEMO_ROOT)/suspend-swap/router.ini"
	@printf 'PS1="$$ "\nexport TERM=xterm-256color\n' > "$(DEMO_ROOT)/suspend-swap/bashrc"
	@TERM=xterm-256color \
		DEMO_ROOT="$(DEMO_ROOT)/suspend-swap" \
		DEMO_SOCKET="ninfer-demo-suspend-$$$$" \
		DEMO_SESSION="demo" \
		DEMO_COLS="$(DEMO_COLS)" \
		DEMO_ROWS="$(DEMO_ROWS)" \
		DEMO_TOP_ROWS="$(DEMO_TOP_ROWS)" \
		DEMO_PORT="$(DEMO_PORT)" \
		DEMO_MODEL_A="qwen3.8-27b" \
		DEMO_MODEL_B="bonsai2-27b" \
		DEMO_EXPECT_SWAP="suspend | qwen3.8-27b" \
		DEMO_EXPECT_BACK="suspend | bonsai2-27b" \
		DEMO_READY_TIMEOUT="$(DEMO_READY_TIMEOUT)" \
		DEMO_RCFILE="$(DEMO_ROOT)/suspend-swap/bashrc" \
		DEMO_SERVER_CMD="$(NINFER_SERVE) --models-preset $(DEMO_ROOT)/suspend-swap/router.ini --models-max auto --host 127.0.0.1 --port $(DEMO_PORT)" \
		asciinema rec --overwrite --quiet \
			--idle-time-limit "$(DEMO_IDLE_LIMIT)" \
			--window-size "$(DEMO_COLS)x$(DEMO_ROWS)" \
			--command "expect -f scripts/demo/record.exp" "$(SUSPEND_CAST)"
	@test -f "$(DEMO_ROOT)/suspend-swap/recorded.ok" || { echo "Recording aborted before completion. Inspect $(SUSPEND_CAST)."; exit 1; }
	@if [ "$(RENDER)" = "1" ]; then DEMO_THEME=$(DEMO_THEME) bash scripts/demo/render.sh "$(SUSPEND_CAST)" "$(SUSPEND_SVG)"; else echo "Saved cast to $(SUSPEND_CAST)"; fi

record-cross-family-swap:
	@test -n "$(MODEL_A_PATH)" && test -n "$(MODEL_B_PATH)" || { echo "Set MODEL_A_PATH (Qwen3.8-27B) and MODEL_B_PATH (Gemma 4 26B-A4B)."; exit 2; }
	@test -x "$(NINFER_SERVE)" || { echo "NINFER_SERVE=$(NINFER_SERVE) is not executable."; exit 1; }
	@for t in tmux expect asciinema curl jq; do command -v $$t >/dev/null || { echo "Missing tool: $$t"; exit 1; }; done
	@rm -rf "$(DEMO_ROOT)/cross-family-swap" && mkdir -p "$(DEMO_ROOT)/cross-family-swap"
	@sed -e "s|@MODEL_A_PATH@|$(MODEL_A_PATH)|g" -e "s|@MODEL_B_PATH@|$(MODEL_B_PATH)|g" \
		scripts/demo/cross-family-swap.ini.in > "$(DEMO_ROOT)/cross-family-swap/router.ini"
	@printf 'PS1="$$ "\nexport TERM=xterm-256color\n' > "$(DEMO_ROOT)/cross-family-swap/bashrc"
	@TERM=xterm-256color \
		DEMO_ROOT="$(DEMO_ROOT)/cross-family-swap" \
		DEMO_SOCKET="ninfer-demo-cross-$$$$" \
		DEMO_SESSION="demo" \
		DEMO_COLS="$(DEMO_COLS)" \
		DEMO_ROWS="$(DEMO_ROWS)" \
		DEMO_TOP_ROWS="$(DEMO_TOP_ROWS)" \
		DEMO_PORT="$(DEMO_PORT)" \
		DEMO_MODEL_A="qwen3.8-27b" \
		DEMO_MODEL_B="gemma-4-26b-a4b" \
		DEMO_EXPECT_SWAP="suspend | qwen3.8-27b" \
		DEMO_EXPECT_BACK="evict | gemma-4-26b-a4b" \
		DEMO_READY_TIMEOUT="$(DEMO_READY_TIMEOUT)" \
		DEMO_RCFILE="$(DEMO_ROOT)/cross-family-swap/bashrc" \
		DEMO_SERVER_CMD="$(NINFER_SERVE) --models-preset $(DEMO_ROOT)/cross-family-swap/router.ini --models-max auto --host 127.0.0.1 --port $(DEMO_PORT)" \
		asciinema rec --overwrite --quiet \
			--idle-time-limit "$(DEMO_IDLE_LIMIT)" \
			--window-size "$(DEMO_COLS)x$(DEMO_ROWS)" \
			--command "expect -f scripts/demo/record.exp" "$(CROSS_CAST)"
	@test -f "$(DEMO_ROOT)/cross-family-swap/recorded.ok" || { echo "Recording aborted before completion. Inspect $(CROSS_CAST)."; exit 1; }
	@if [ "$(RENDER)" = "1" ]; then DEMO_THEME=$(DEMO_THEME) bash scripts/demo/render.sh "$(CROSS_CAST)" "$(CROSS_SVG)"; else echo "Saved cast to $(CROSS_CAST)"; fi
