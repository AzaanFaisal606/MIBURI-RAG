# MIBURI RAG — working notes

Fork of `m-hamza-mughal/miburi` at **`2a32e03`** (2026-07-20). The gesture stack
is upstream's and stays that way; the language model underneath it is MoshiRAG
instead of Moshi, so replies can be grounded in retrieved text.

## Layout

This repo is one directory in a larger tree and resolves paths relative to its
own location:

```
MIBURI/
├── miburi/          upstream clone — READ-ONLY, never patch
├── moshi-rag/       kyutai-labs/moshi-rag + our two patches (streaming ASR only)
├── weights/         MoshiRAG + ARC checkpoints and their derivatives
└── MIBURI RAG/      ← this repo
    ├── assets_dep/      symlinks into ../miburi/assets_dep/
    └── experiments/     symlinks into ../miburi/experiments/
```

`assets_dep/` and `experiments/` are empty here by design — they're linked to the
clone, not copied. The Mimi/tokenizer cache written into the clone's
`assets_dep/kyutai_cache` is the one sanctioned write to it.

## What this fork changes

| file | change |
| --- | --- |
| `conditioners/arc_encoder.py` | new — ARC-Encoder conditioner, ported from moshi-rag with `patches/arc_encoder.patch` applied |
| `conditioners/base.py` | `streaming_sum` fuse method + `get_streaming_sum`; conditions masked before fusing; output projection honours its own dtype; conditioners keep the device they were built on |
| `models/lm.py` | `rag_token_id`; `forward_text` takes pre-embedded input and a per-step streaming sum; `LMGen` carries the prepend/streaming-sum buffers and gains `update_streaming_sum` |
| `models/loaders.py` | `arc_encoder`/`multi_arc_encoder` types, `streaming_sum` in the fuser, non-strict load + a `load_weights` pass for conditioners owning external weights, `get_rag_lm_kwargs()` |
| `miburi/rag/` | new — `RetrievalManager`, a text-in/text-out backend, `stt_worker` |
| `gest-server.py` | retrieval + ASR wired into the audio loop |
| `motion_vis_server.py` | SMPL-X on CPU by default (`MIBURI_VIS_DEVICE`) |
| `run_gestinference.py` | recognises the MoshiRAG conditioner set |
| `Corpus/retrieve.py` | new — BM25 over local PDFs, the reference backend |

Everything else is upstream, byte-for-byte. **Don't edit upstream files that
aren't in this table** — keeping the diff small is what makes rebasing possible.

## How retrieval actually works

`<ret>` (token id 4) on the text stream means "I want external knowledge".
`RetrievalManager.maybe_trigger` sees it, hands the recent ASR transcript to the
backend on a worker thread, and the audio loop carries on. When
`manager.poll()` returns, the reference has been encoded by the ARC encoder into
a `[T, dim]` tensor; `lm_gen.update_streaming_sum(ref)` queues it and one row is
summed into the LM input per step. The utterance in flight is never restarted.

Retrieval must never block the audio loop: the frame budget is 80 ms and ~46 ms
is already spent. ARC encoding alone costs ~730 ms on CPU.

## Constraints that drive the design

One RTX 5070 — **12 GB VRAM**, Blackwell sm_120, so the CUDA 13 torch build.
31 GB RAM.

- Moshi is **int8**; bf16 is 15.4 GB and does not fit.
- The ARC encoder is **bf16 on CPU** — int8 QLinear needs CUDA, and there's no
  room for 6 GB beside Moshi.
- The viewer subprocess runs SMPL-X on CPU: a second CUDA context is ~196 MB out
  of ~0.7 GB spare.
- **xformers is optional.** It has no CPU backend. `arc_encoder.py` falls back to
  torch SDPA and carries pure-torch block-diagonal attention masks.
  `ARC_ATTENTION=sdpa|xformers` forces the choice.

## Before touching the conditioner path

```bash
python "../MIBURI User/scripts/test_rag_conditioners.py" --device cpu --skip-weights
```

Builds the LM, encodes a reference, injects it, steps the generator — no weights
needed. It's the fastest way to find out you broke something.

## Working style

- Verify against the source before repeating a claim; cite `file:line`.
- Use `conda`/`mamba`, not `venv` + `pip`.
- Nothing we generate goes inside the upstream clone.
