#!/usr/bin/env bash
# Launch the MoshiRAG-driven MIBURI demo on localhost.
#
# Resolves `miburi` to MIBURI RAG via PYTHONPATH rather than a pip editable
# install, so the pristine clone stays the installed package and MIBURI User's
# offline pipeline is unaffected. Extra args pass through to gest-server.
#
#   bash "MIBURI RAG/run_rag_demo.sh"
#   bash "MIBURI RAG/run_rag_demo.sh" --mixamo-character y_bot

set -euo pipefail

# Resolved from this script's own location, so the tree can live anywhere:
# RAG is this repo, ROOT is the working tree that also holds moshi-rag/ and
# weights/. Override PY to use a different interpreter.
RAG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$RAG")"
PY="${MIBURI_PYTHON:-$HOME/miniforge3/envs/miburi/bin/python}"

# Corpus/ is on the path so the BM25 retriever imports as a plain module and
# keeps its index warm in-process (~0 ms/query once built); the `cmd:` backend
# form would re-load it per query instead. It lives inside this repo so the
# demo is self-contained; point MIBURI_RAG_BACKEND elsewhere for another corpus.
# moshi-rag is on the path for its STT only: that model needs extra_heads and a
# depformer-free path which MIBURI's fork lacks. Different package names
# (`miburi` vs `moshi`) let both load without clashing.
export PYTHONPATH="$RAG:$ROOT/moshi-rag/moshi:$RAG/Corpus${PYTHONPATH:+:$PYTHONPATH}"

# Retrieval backend. Swap this one line to point at anything else -- another
# module, or `cmd:...` for a script in any language.
export MIBURI_RAG_BACKEND="${MIBURI_RAG_BACKEND:-python:retrieve:retrieve}"

# One HF cache for everything the demo fetches by repo name. MIBURI's loaders
# pass cache_dir="./assets_dep/kyutai_cache" explicitly, but the STT (loaded
# through moshi-rag's loaders) and the ARC encoder's Llama tokenizer
# (transformers) use the default cache -- which follows HF_HOME, so without this
# they would miss the copies already in kyutai_cache and re-download them.
export HF_HUB_CACHE="${HF_HUB_CACHE:-$ROOT/miburi/assets_dep/kyutai_cache}"

# The Llama tokenizer is a gated repo, so the hub needs a token even for a cache
# hit. The token lives under HF_HOME by default; if HF_HOME points somewhere
# without one, fall back to the standard location `huggingface-cli login` uses.
if [[ -z "${HF_TOKEN:-}" && -z "${HF_TOKEN_PATH:-}" && ! -f "${HF_HOME:-$HOME/.cache/huggingface}/token" \
      && -f "$HOME/.cache/huggingface/token" ]]; then
    export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi

# The ARC encoder loads from disk instead of re-fetching 12 GB, and stays in
# bf16 on CPU (int8 QLinear needs CUDA, and xformers has no CPU backend -- the
# SDPA fallback in arc_encoder.py covers that).
export ARC_ENCODER_WEIGHTS="$ROOT/weights/ARC4_Encoder_Llama/model.bf16.safetensors"

# SMPL-X on CPU in the visualization subprocess. Not for its 117 MB of weights,
# but to avoid a second ~196 MB CUDA context: the card has ~0.7 GB spare once
# Moshi and the gesture stack are resident.
export MIBURI_VIS_DEVICE="${MIBURI_VIS_DEVICE:-cpu}"

# ~0.7 GB free on a 12 GB card makes allocator fragmentation the realistic
# failure mode over a long session.
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

cd "$RAG"

exec "$PY" -m miburi.gest-server \
    --config-path "$RAG/configs/moshika_rag_q8.json" \
    --moshi-weight "$ROOT/weights/moshika-rag-pytorch-bf16/model.q8.safetensors" \
    --glm-config "$RAG/experiments/demoexp_release_gtdm3_goodspk/config.yaml" \
    --glm-cfg-coef 1.3 \
    --host localhost \
    --port 8998 \
    --viser-port 8081 \
    "$@"
