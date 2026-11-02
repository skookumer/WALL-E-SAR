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

exec "$PYTHON" -X faulthandler pi_module.py "$@"