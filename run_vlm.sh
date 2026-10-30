#!/usr/bin/env bash
LLAMA=~/git/llama.cpp
exec "$LLAMA/build/bin/llama-server" \
  -m "$LLAMA/models/smolvlm-256m/SmolVLM-256M-Instruct-Q8_0.gguf" \
  --mmproj "$LLAMA/models/smolvlm-256m/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf" \
  --threads 3 --port 8080