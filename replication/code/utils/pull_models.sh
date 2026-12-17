#!/bin/zsh
# Retrying model download for the Run 002 registry (local Ollama). Safe to re-run; skips installed tags.
TAGS=(qwen2.5:1.5b-instruct-q4_K_M smollm2:1.7b-instruct-q4_K_M falcon3:1b-instruct-q4_K_M granite3.3:2b
      qwen3:4b-instruct-2507-q4_K_M gemma3:4b-it-q4_K_M phi4-mini:3.8b-q4_K_M
      qwen2.5:7b-instruct-q4_K_M granite3.3:8b mistral:7b-instruct-v0.3-q4_K_M)
for round in {1..60}; do
  missing=0
  for t in $TAGS; do
    if ollama list | awk '{print $1}' | grep -qx "$t"; then continue; fi
    missing=1
    echo "$(date '+%F %T') round $round pulling $t"
    ollama pull "$t" 2>&1 | tr '\r' '\n' | grep -E "success|Error" | tail -1
  done
  [[ $missing == 0 ]] && { echo "$(date '+%F %T') all models present"; exit 0; }
  sleep 60
done
echo "$(date '+%F %T') gave up after 60 rounds"; exit 1
