# Handoff — 2026-12-10

Two parts: (1) an analysis of the architecture and project structure, (2) the
changes made after it. **Nothing below is committed yet** — see
[Uncommitted state](#uncommitted-state).

---

## 1. Architecture analysis

### Runtime

```
Browser ── dashboard + audio WebSocket :8998 ──┐      ┌── iframe: Viser avatar :8081
                                               ▼      │
┌─ Process 1: miburi/gest-server.py ───────────────────────┐   ┌─ Process 2: miburi/motion_vis_server.py
│ main asyncio loop, one 80 ms frame at a time:            │   │ spawned by gest-server (subprocess)
│   Mimi encode → MoshiRAG LMGen.step → Mimi decode → 🔊   │   │ SMPL-X / Mixamo posing on CPU, 1 thread
│                   └─ text + audio tokens → gesture LM    │   │ Viser UI on :8081
│                        → 3 gesture codecs → SMPL-X params├──►│ receives motion over ws :9900
│ "stt" thread: Kyutai STT 1B → user transcript            │   └──────────────────────────────────────
│ "rag" thread: BM25 retrieve(transcript) → ARC encode     │
│   → main loop: update_streaming_sum                      │
└──────────────────────────────────────────────────────────┘
```

One Python process except the viewer. On Modal everything model-side is on the
GPU; locally (12 GB card) the ASR and ARC encoder run on CPU.

### Where each model lives

| Model | Code | Weights — local | Weights — Modal (Volume `miburi-weights`) |
|---|---|---|---|
| **MoshiRAG LM** 7.7B | `miburi/models/lm.py`, `loaders.py` | `../weights/moshika-rag-pytorch-bf16/model.q8.safetensors` (8.0 GB int8 — the dir name says bf16) | `/vol/assets_dep/kyutai_cache/…moshika-rag…/model.safetensors` (15.4 GB bf16) |
| **ARC-Encoder** 3B | `miburi/conditioners/arc_encoder.py` | `../weights/ARC4_Encoder_Llama/model.bf16.safetensors` (6 GB), via `ARC_ENCODER_WEIGHTS` | same HF cache, fp32 (12.1 GB) |
| Llama-3.2 tokenizer (gated, for ARC) | transformers | `../miburi/assets_dep/kyutai_cache/models--meta-llama--…` | same HF cache |
| **Mimi audio codec** + text tokenizer | `miburi/models/compression.py` | `kyutai_cache/models--kyutai--moshiko-pytorch-bf16` (368 MB) | same HF cache |
| **Kyutai STT 1B** (ASR) | `moshi-rag`'s `moshi/stt/local_stt.py` + ours: `miburi/rag/stt_worker.py`, `stt_int8.py` | `kyutai_cache/models--kyutai--stt-1b-en_fr-candle` (2.3 GB, has its own Mimi copy) | same HF cache |
| **Gesture LM** | `miburi/models/gesture_lm.py` | `../miburi/experiments/demoexp_release_gtdm3_goodspk/last_6500.safetensors` (590 MB) + idle slices + speaker map | `/vol/experiments/…` |
| **3 gesture codecs** (upper+hands, lower+trans, face) | `miburi/models/gesture_codec.py`; arch in `configs/mimi_causalrvq_*.yaml` | `../miburi/experiments/demoexp_release_{upper,lower,face}codec/last_*.safetensors` (~270 MB) | `/vol/experiments/…` |
| SMPL-X, Mixamo y_bot, demo web page | `motion_vis_server.py`, `utils/` | `../miburi/assets_dep/{smplx_2020,mixamo_characters_release,demo-static}` | `/vol/assets_dep/…` |

How paths resolve:
- Gesture checkpoint paths come from the gesture LM's `config.yaml`
  (`experiments/demoexp_release_uppercodec/last_180.safetensors` …) and are
  **relative to the working directory**. Hence `run_rag_demo.sh` does
  `cd "$RAG"`, `MIBURI RAG/{experiments,assets_dep}/` are symlinks into
  `../miburi/`, and Modal builds `/root/run` with the same two symlinks onto
  the volume.
- MIBURI's loaders hardcode `cache_dir="./assets_dep/kyutai_cache"`
  (`loaders.py:385`). The STT and the Llama tokenizer use the default HF cache,
  so `run_rag_demo.sh` points `HF_HUB_CACHE` at that same folder.

### Why moshi-rag is a whole clone

Used **only for the streaming ASR**. Kyutai's `stt-1b-en_fr` needs
`extra_heads` and a depformer-free path, which MIBURI's older Moshi fork lacks;
porting means editing `LMGen.step`, which the main path runs every frame. The
packages are named differently (`miburi` vs `moshi`), so both load in one
process. The clone is 9.5 MB and only `moshi/moshi` is used.

Verified: `import moshi.stt` loads neither `moshi.conditioners.arc_encoder` nor
xformers, so **`arc_encoder.patch` is not needed for the ASR** — only
`moshi_stt_init.patch` (lazy `gradium` import) is. The clone sits at upstream
`8c6dfc1` ("Initial commit", still upstream HEAD as of today).

### Structure improvements identified (most value first)

| # | Issue | Status |
|---|---|---|
| 1 | Weights scattered over `../weights/`, `../miburi/assets_dep/kyutai_cache` (2.7 GB inside the "read-only" clone) and `../miburi/experiments/`; `weights/moshika-rag-pytorch-bf16/` holds only q8. Fix: one weights root mirroring the Modal volume, `assets_dep/kyutai_cache` kept as a symlink for the hardcoded path. | Open (local only; Modal no longer needs any of it) |
| 2 | moshi-rag as a loose, hand-patched clone with no pinned commit. | **Done**: pinned fork installed with pip, `patches/` removed (see `moshi-fork.md`). Local still uses `../moshi-rag`. |
| 3 | The `miburi` env has the *upstream* clone pip-installed; only `PYTHONPATH` order selects the fork, so `python -m miburi.gest-server` without the launcher silently runs upstream (no RAG). Fix: separate env with the fork installed editable, or a `miburi.__file__` check in the launcher. | Open |
| 4 | `Corpus/` mixes code (`retrieve.py`) with data (PDFs, `.bm25_cache.json`). Move the retriever to e.g. `miburi/rag/backends/bm25.py`. | Open |
| 5 | `gest-server.py` (1,309 lines, upstream) carries most of the RAG/STT wiring → rebase pain. Move setup into `miburi/rag/` helpers, leave hook lines. | Open |
| 6 | `run_rag_demo.sh` and `modal_app.py` duplicate server flags/env; will drift. One shared definition. | Open |
| 7 | RAG tests lived in the sibling `MIBURI User` repo; upstream ignores `tests/`. | **Done** |
| 8 | Unused `allspk_release_*` checkpoints (~860 MB) symlinked; the two `moshika_rag_*.json` differ in 3 fields; patches README had no upstream SHA. | SHA **done**; rest open |

Leave the upstream training code (`scripts/trainers`, `datasets/`, training
configs) alone: byte-for-byte upstream is what keeps rebasing possible.

---

## 2. Changes made

### a. Modal no longer depends on anything local (`modal_app.py`)

Only this repo is uploaded; nothing has to be downloaded locally first.

1. **moshi-rag cloned in the image.** `git clone` at pinned
   `MOSHI_RAG_COMMIT = 8c6dfc1…`, then `patches/arc_encoder.patch` and
   `patches/moshi_stt_init.patch` applied. The upload of `../moshi-rag` is gone.
   Both patches are applied (only the STT one is required) so the result is
   byte-identical to the clone Run 1 used — verified with `diff -r` on a fresh
   patched clone.
2. **Llama tokenizer fetched on Modal.** New function `fetch_llama_tokenizer`
   replaces `_upload_llama_tokenizer` (which copied from the local HF cache).
   `setup` reads the local token (`HF_TOKEN`, `HF_TOKEN_PATH`, `$HF_HOME/token`,
   then `~/.cache/huggingface/token` — this machine's `HF_HOME` has no token)
   and passes it as an **ephemeral** `modal.Secret.from_dict` for that one call;
   nothing is stored on Modal. Skipped (no token needed) once the tokenizer is
   on the volume. It loads the tokenizer online once, which writes exactly the
   cache entries (incl. `.no_exist` markers) the server's offline load reads.
3. `ROOT` (the parent folder) is no longer referenced by `modal_app.py`.

Verified: `modal run modal_app.py::setup` passed end to end — image built with
the cloned moshi-rag, weights/dtypes checked, Llama tokenizer offline OK,
`gest-server` and `moshi.stt` import, BM25 returns the CEO passage. The
tokenizer *download* path was tested locally into a scratch cache (Modal took
the "already on the volume" path).

### b. Demo corpus tracked (`Corpus/.gitignore`)

- `!bluebird_*.pdf` added: the three Bluebird PDFs (~4 KB) are tracked, so every
  clone runs the demo on the same documents. Other PDFs (a real company's) stay
  ignored so they can't be committed by accident. `.bm25_cache.json` stays
  ignored (rebuilt from a fingerprint of the PDFs).
- The interim Modal fallback that generated the PDFs when `Corpus/` was empty
  was removed again — the docs now ship with the repo.
- Note: re-running `make_demo_docs.py` rewrites tracked files; commit them if so.

### c. Scripts brought in from `../MIBURI User/scripts/` (copied; originals still there)

| Now at | Purpose |
|---|---|
| `tests/test_rag_conditioners.py` | the no-weights conditioner check (`--device cpu --skip-weights`, ~60 s) |
| `scripts/local/quantize_moshi_q8.py` | MoshiRAG LM → int8 for the 12 GB card |
| `scripts/local/cast_arc_bf16.py` | ARC encoder fp32 → bf16 (CPU path) |
| `scripts/local/quantize_arc_q8.py` | ARC encoder → int8 (CUDA only) |
| `scripts/local/dl_stt.sh` | resumable STT download into the local cache |

- `from paths import PROJECT` (a `MIBURI User` module) replaced with paths derived
  from each file's location (`parents[3]` = the folder holding this repo,
  `weights/`, `moshi-rag/`).
- The test now defaults `HF_HUB_CACHE` to `../miburi/assets_dep/kyutai_cache` and
  falls back to `~/.cache/huggingface/token`, as `run_rag_demo.sh` does — before
  that it failed on this machine with a gated-repo 401.
- `.gitignore`: `!tests/` added in the "MIBURI RAG additions" section (upstream's
  `tests/` rule left in place above it); comment now points at `scripts/local/`.

Verified: `python tests/test_rag_conditioners.py --device cpu --skip-weights` →
`OK in 62s` with no env vars set; all scripts `py_compile` / `bash -n` clean.

### d. Docs

- `README.md`: Modal setup is now "clone this repo, `modal setup`,
  `huggingface-cli login`"; corpus section says the PDFs are tracked; Docs list
  adds `local_inference.md` and the test.
- `CLAUDE.md`: layout lists `tests/`, `scripts/local/`; siblings marked local-only;
  token handling; test command path.
- `patches/README.md`: Modal applies the patches automatically; pinned SHA;
  only the STT patch is required.
- `local_inference.md`: weight-prep script paths.

---

## Uncommitted state

```
 M .gitignore  CLAUDE.md  Corpus/.gitignore  README.md  local_inference.md
 M modal_app.py  patches/README.md
?? Corpus/bluebird_{company_overview,customer_faq,products_and_prices}.pdf
?? scripts/local/  tests/  handoff.md
```

## Next steps

- Commit (message to be chosen by the user).
- Decide whether to delete the originals in `../MIBURI User/scripts/`.
- Structure items 1, 3–6 above.
- From `CLAUDE.md` open work: query snapshot is cut off (wait ~0.5 s after
  `<ret>`), untested corpus questions, `strict=False` checkpoint load, Zoom
  integration.
