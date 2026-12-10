#!/usr/bin/env bash
# Resumable download of the local STT model bundled with MoshiRAG.
set -uo pipefail
REPO=kyutai/stt-1b-en_fr-candle
HF="${HF_CLI:-huggingface-cli}"
# The STT is loaded through moshi-rag's loaders, which use the default HF cache.
# The old local launcher (run_rag_demo.sh) pointed HF_HUB_CACHE at the clone's kyutai_cache, so that is
# where it has to land -- anywhere else and the server silently refetches.
# scripts/local/ -> this repo -> the folder holding it and the miburi clone.
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CACHE="${PROJECT}/miburi/assets_dep/kyutai_cache"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=30
attempt=0
while true; do
    attempt=$((attempt+1)); echo "=== attempt $attempt $(date -Is)"
    "$HF" download "$REPO" config.json model.safetensors mimi-pytorch-e351c8d8@125.safetensors \
        tokenizer_en_fr_audio_8000.model \
        --cache-dir "$CACHE" && { echo STT_DOWNLOAD_DONE; exit 0; }
    echo "retrying in 15s" >&2; sleep 15
done
