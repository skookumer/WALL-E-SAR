#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ -z "$PYTHON" ]; then
  if [ -x "$HOME/anaconda3/envs/codebots/bin/python" ]; then
    PYTHON="$HOME/anaconda3/envs/codebots/bin/python"
  else
    PYTHON=python3
  fi
fi

# Hailo: optional hardware. On a PC this fails, which is fine, so it never stops the launch.
if [ -f init_hailo.sh ]; then
  if bash init_hailo.sh; then
    echo "[start] hailo ready"
  else
    echo "[start] hailo init failed (no Hailo device? running on a PC?), continuing without it"
  fi
else
  echo "[start] no init_hailo.sh, skipping hailo"
fi

# VLM server: runs in the background in its own process group, and is stopped when this script exits
VLM_PID=""
cleanup() {
  [ -n "$VLM_PID" ] && { kill -- "-$VLM_PID" 2>/dev/null || kill "$VLM_PID" 2>/dev/null; }
}
trap cleanup EXIT INT TERM

setsid bash run_vlm.sh &
VLM_PID=$!
sleep "${VLM_WAIT:-0}"                      # seconds to let the VLM come up first, if pi_module needs it at startup
kill -0 "$VLM_PID" 2>/dev/null || echo "[start] WARNING: run_vlm.sh exited early"

"$PYTHON" -X faulthandler pi_module.py "$@"