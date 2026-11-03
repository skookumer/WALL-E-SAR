#!/usr/bin/env bash
LLAMA=~/git/llama.cpp
exec "$LLAMA/build/bin/llama-server" \
  -hf ggml-org/SmolVLM-500M-Instruct-GGUF \
  --threads 3 --port 8080