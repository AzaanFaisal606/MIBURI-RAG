# Local inference — fitting it on one card

How the demo runs on this machine, what each part costs, and where it ran out
of room. **Historical:** this 12 GB int8 path is no longer supported. The project runs
on Modal, or locally at full precision on a 48 GB+ GPU with `run_local.py` (see
[`README.md`](../README.md)). The int8 launcher `run_rag_demo.sh` has been
removed; recover it with `git show 3c0d415:run_rag_demo.sh`. It put
`../moshi-rag/moshi` and `Corpus/` on `PYTHONPATH`; the retriever is now
`python:miburi.rag.backends.bm25:retrieve`.

## Hardware

- **GPU:** RTX 5070, **12 GB VRAM** (12,227 MiB). Blackwell sm_120 needs a CUDA 13
  torch build: the `miburi` env has torch 2.9.0+cu130 and bitsandbytes 0.50.2.
- **CPU:** Ryzen 5 9600X, 6 cores / 12 threads. Its integrated GPU has no monitor
  attached; both monitors are on the NVIDIA card.
- **RAM:** 31 GB.

## Where each component runs

| component | form | where | cost |
| --- | --- | --- | --- |
| MoshiRAG LM | **int8** (`model.q8.safetensors`, from `scripts/local/quantize_moshi_q8.py`) | GPU | 8.04 GB on disk; 7.5 GiB VRAM loaded, 9.0 GiB peak; 26 ms/step |
| ARC-Encoder | **bf16** (`model.bf16.safetensors`, from `scripts/local/cast_arc_bf16.py`) | CPU | 6.05 GB; ~0.2–1 s per reference |
| Mimi + gesture LM + 3 codecs | released checkpoints | GPU | ~3 GB peak VRAM (measured in the offline pipeline) |
| streaming ASR (stt-1b-en_fr) | **int8** Linear weights, the rest fp32 (`miburi/rag/stt_int8.py`; `--stt-bf16` turns it off) | CPU | 2.0 GB on disk (bf16); 48 ms of CPU per 80 ms frame (bf16: 91 ms) |
| the ASR's own Mimi (32 codebooks) | — | CPU | ~17 ms per frame, included in the ASR figure |
| SMPL-X viewer | 1 torch thread (`MIBURI_VIS_THREADS`) | CPU | 2.6 ms per 40 ms frame |
| Mimi, text tokenizer, Llama-3.2 tokenizer | — | — | `miburi/assets_dep/kyutai_cache` |

The downloaded bf16/fp32 sources are deleted once the derived files are
verified; re-download them only to re-derive. bf16 MoshiRAG (15.4 GB) does not
fit on the card, and int8 QLinear needs CUDA, so the ARC encoder stays bf16 on
CPU. Allocator fragmentation is the realistic failure mode in long sessions
(`PYTORCH_ALLOC_CONF=expandable_segments:True`).

## Measured budgets (2026-11-25)

- **VRAM:** the warmed-up demo takes ≈11.2 GB (11,668 MiB in use with a 444 MiB
  desktop), leaving ~0.5 GB. Moshi's KV cache alone is ~1.5 GB
  (`"context": 3000` frames × 32 layers × 4096 × K and V, 2 bytes each).
- **Audio loop:** 58 ms per 80 ms frame at the median, 75 ms at p99.
- **CPU during a call:** gest-server ~420% (it was ~640% before the int8 ASR and
  the viewer thread cap).

## Limits we hit

1. **The desktop shares the card.** Xorg, Chrome and VS Code use 450–650 MiB of
   NVIDIA memory, depending on what is open. Startup peaks during CUDA-graph
   capture in `state.warmup()` and only succeeds when the desktop is at
   ≤ ~450 MiB. It worked at 444 MiB, and failed with `CUDA error: out of memory`
   at 600–642 MiB.
2. **A running demo can starve the desktop.** On 2026-11-25 at 18:10, with the
   demo up and the viewer tab reopened, the NVIDIA driver logged
   `NV_ERR_NO_MEMORY` while allocating channels for other apps. The desktop
   broke and needed a reboot.
3. **CPU is shared by everything that is not on the GPU:** the ASR, the ARC
   encoder, the viewer, and the browser. The bf16 ASR ran at 0.88× realtime
   even with the demo idle. int8 brought it to 1.68×, but the margin is thin.
4. **The stock Moshi web client buffers only 80 ms** (+10 ms) of audio, so any
   timing wobble on a loaded machine is audible as stutter.

## Running locally anyway

- Close the demo tabs (or Chrome) before `bash run_rag_demo.sh`. Reopen them
  after `Running on http://0.0.0.0:8998`.
- Options measured or scoped but not taken:
  - **Shorter LM context.** `configs/moshika_rag_q8.json` `"context": 3000 → 2000`
    frees ~0.5 GB of KV cache. The cost is a shorter conversation memory: 4 min
    becomes 2.7 min. Retrieved references are unaffected.
  - **Desktop on the iGPU.** Plug the monitors into the motherboard so Xorg and
    the browser leave the NVIDIA card. This frees ~0.6 GB and removes the
    desktop-crash risk.
  - **Bigger client audio buffer.** Copy `assets_dep/demo-static` into this repo
    (the original lives in the read-only upstream clone) and raise the
    audio-processor's 80 ms initial buffer to ~200 ms. This smooths audio and
    adds ~120 ms of latency.
