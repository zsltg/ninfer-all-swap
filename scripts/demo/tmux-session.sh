#!/usr/bin/env bash
# Launch an isolated tmux session with a vertical split for demo recording:
#   top pane    runs the server command (ninfer-serve)
#   bottom pane runs a clean bash shell for client curl commands
#
# Required environment variables:
#   DEMO_SOCKET   unique tmux socket name
#   DEMO_SESSION  tmux session name
#   DEMO_COLS     terminal width in columns
#   DEMO_ROWS     terminal height in rows
#   DEMO_TOP_ROWS height of the top pane in rows
#   DEMO_SERVER_CMD command line to run in the top pane
#   DEMO_RCFILE   minimal bash rcfile for the bottom pane
set -euo pipefail

export TERM=xterm-256color

tmux -L "$DEMO_SOCKET" -f /dev/null new-session -d -s "$DEMO_SESSION" \
  -x "$DEMO_COLS" -y "$DEMO_ROWS" \
  "bash --norc --noprofile -c $(printf '%q' "$DEMO_SERVER_CMD")"

tmux -L "$DEMO_SOCKET" set-option -g status off
tmux -L "$DEMO_SOCKET" set-option -g pane-border-status top
tmux -L "$DEMO_SOCKET" set-option -g pane-border-format " #{pane_title} "
tmux -L "$DEMO_SOCKET" set-option -g pane-border-lines single
tmux -L "$DEMO_SOCKET" set-option -g pane-border-style "fg=colour240"
tmux -L "$DEMO_SOCKET" set-option -g pane-active-border-style "fg=colour141"

tmux -L "$DEMO_SOCKET" select-pane -t "${DEMO_SESSION}:0.0" -T "ninfer-serve (router)"
tmux -L "$DEMO_SOCKET" split-window -v -t "${DEMO_SESSION}:0.0" \
  "bash --rcfile $(printf '%q' "$DEMO_RCFILE") -i"
tmux -L "$DEMO_SOCKET" select-pane -t "${DEMO_SESSION}:0.1" -T "client"
tmux -L "$DEMO_SOCKET" resize-pane -t "${DEMO_SESSION}:0.0" -y "$DEMO_TOP_ROWS"
tmux -L "$DEMO_SOCKET" select-pane -t "${DEMO_SESSION}:0.1"

exec tmux -L "$DEMO_SOCKET" attach-session -t "$DEMO_SESSION"
