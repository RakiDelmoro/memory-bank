#!/bin/sh
# Development-only model provisioning. Runs after the devcontainer is created
# and on each start. Existing files are verified by size and skipped.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

fetch() {
  url="$1"
  dest="$2"
  size="$3"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$size" ]; then
    echo "present: $dest"
    return
  fi
  mkdir -p "$(dirname "$dest")"
  tmp="$dest.part"
  rm -f "$tmp"
  echo "downloading: $url"
  curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 -o "$tmp" "$url"
  actual="$(stat -c%s "$tmp")"
  if [ "$actual" != "$size" ]; then
    rm -f "$tmp"
    echo "size mismatch for $dest: expected $size, got $actual" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "ready: $dest"
}

fetch \
  "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" \
  "$ROOT/models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" \
  2497281120

# Qwen3-ASR 1.7B Q8_0. The speech model; it auto-detects the spoken language
# and reports it, which the worker uses to keep English speech only.
fetch \
  "https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/resolve/main/Qwen3-ASR-1.7B-Q8_0.gguf" \
  "$ROOT/models/Qwen3-ASR-1.7B/Qwen3-ASR-1.7B-Q8_0.gguf" \
  2185030624

# The embedding model runs on CPU so it does not compete with the GPU scheduler.
fetch \
  "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf" \
  "$ROOT/models/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf" \
  639150592

echo "model assets ready in $ROOT/models"
