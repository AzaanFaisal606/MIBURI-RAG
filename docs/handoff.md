# Handoff — 2026-12-10

State after the 2026-12-10 session. Two commits on `main`, both pushed:

- `3c0d415` deps: pin moshi-rag fork, move docs
- refactor: corpus backend, local launcher

---

## 1. Architecture (current)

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

Everything model-side on the GPU at released precision (bf16 LM + ASR, fp32
ARC under bf16 autocast); only the viewer is on CPU.

**Two launchers, one definition.** `launch_common.py` holds the weights list,
server flags, server env, the download steps and the no-GPU check.

| | `modal_app.py` | `run_local.py` |
|---|---|---|
| Hardware | Modal RTX PRO 6000 (96 GB) | own NVIDIA GPU, 48 GB+ (est. ~35 GB used, not measured) |
| Weights | Volume `miburi-weights` (`/vol/assets_dep/kyutai_cache`, `/vol/experiments`) | the repo's `assets_dep/kyutai_cache`, `assets_dep/`, `experiments/` |
| Commands | `setup` / `check` / `serve` / `session` | `setup` / `check` / `serve [-- flags]` |
| Status | verified (`setup` + `check` passed after the refactor) | `--help`, `serve --dry-run`, offline `check` tested; never run on a 48 GB card |

Both use upstream MIBURI's layout: the loaders hardcode
`./assets_dep/kyutai_cache` and the gesture config's checkpoint paths are
relative to the working directory, so the server runs from the repo root (Modal:
a copy at `/root/run` with `assets_dep`/`experiments` symlinked to the volume).

**moshi-rag** (streaming ASR only) is a pip dependency pinned to the fork
`AzaanFaisal606/moshi-rag@a0fbf8f` (`moshi_rag_requirements.txt`, always
`--no-deps`). Details and update steps: `docs/moshi-fork.md`.

**Retrieval** backend: `MIBURI_RAG_BACKEND=python:miburi.rag.backends.bm25:retrieve`,
BM25 over `Corpus/` (`MIBURI_CORPUS_DIR` overrides).

---

## 2. Done this session

### In scope

1. **Weights question.** The scattered local weights (`../weights` 13.2 GB,
   STT 2.3 GB in `../miburi/assets_dep/kyutai_cache`) do not affect Modal.
   Modal's layout already matches upstream. Decision: **leave local weights as
   they are** — nothing deleted.
2. **moshi-rag as a proper dependency** (`3c0d415`).
   - Upstream at `8c6dfc1` is not pip-installable (hatchling rejects
     `readme = "../README.md"`), and its deps clash with ours.
   - Forked to `AzaanFaisal606/moshi-rag`, branch `miburi-rag` (`main` =
     untouched upstream mirror). Three commits: `df2ea22` lazy gradium import,
     `a5ce4d6` arc_encoder (optional xformers, int8, local weights), `a0fbf8f`
     packaging (distribution `moshi-rag`, readme line removed, wheel package
     `moshi`). The `moshi` package is byte-identical to Run 1's patched clone.
   - `modal_app.py` pip-installs it with `--no-deps`; `patches/` deleted.
   - New `docs/moshi-fork.md`.
3. **`docs/` folder** (`3c0d415`): `results.md`, `local_inference.md`,
   `handoff.md`, `moshi-fork.md`, `MIBURI-RAG-architecture.pptx`; all links updated.
4. Earlier uncommitted work from the previous handoff went into `3c0d415`
   too: Modal independent of local files, Bluebird PDFs tracked,
   `tests/test_rag_conditioners.py`, `scripts/local/`.
5. **`Corpus/` is data only** (second commit). `Corpus/retrieve.py` →
   `miburi/rag/backends/bm25.py`; `Corpus/make_demo_docs.py` →
   `scripts/make_demo_docs.py`; both honour `MIBURI_CORPUS_DIR`. `Corpus/` no
   longer goes on `PYTHONPATH`. Both `.gitignore`s updated.
6. **One launcher definition** (second commit). `run_rag_demo.sh` (the 12 GB
   int8 launcher) deleted; recover with `git show 3c0d415:run_rag_demo.sh`.
   `docs/local_inference.md` marked historical.
7. **Local launcher** (second commit): `launch_common.py` + `run_local.py`;
   `modal_app.py` refactored onto `launch_common.py`. README "Running it
   (local)": hardware, install (same pins as the Modal image), run steps.
8. Docs updated throughout: `README.md`, `CLAUDE.md`, `docs/moshi-fork.md`,
   `docs/local_inference.md`, comments in `loaders.py`, the test and
   `scripts/local/`.

Verified: conditioner test `OK in 65s`; BM25 from the CLI and via
`load_backend`; `make_demo_docs.py` into a scratch `MIBURI_CORPUS_DIR`;
`modal run modal_app.py::setup` and `::check` passed after the refactor.

### Out of scope (outside this repo)

- **GitHub:** created the fork `AzaanFaisal606/moshi-rag` and pushed branch
  `miburi-rag` (3 commits).
- **Modal:** several CPU-only `setup` / `check` runs (image rebuilt; the
  volume was already full, nothing re-downloaded). No GPU session was run.
- **Local cache incident:** the first version of the local `check` was not
  strictly offline and started downloading the 15 GB MoshiRAG checkpoint into
  `../miburi/assets_dep/kyutai_cache`. Stopped at 1.3 GB and the partial files
  deleted (cache back to 2.6 GB). `check` now uses `local_files_only=True`.
- Siblings untouched: `../weights`, `../moshi-rag`, `../miburi`,
  `../MIBURI User` (its `scripts/` originals still there).

---

## 3. Structure items

| # | Issue | Status |
|---|---|---|
| 1 | Weights scattered over `../weights/`, `../miburi/assets_dep/kyutai_cache`, `../miburi/experiments/` | Won't fix (local only; neither launcher needs them) |
| 2 | moshi-rag as a loose, hand-patched clone | **Done** (pinned fork) |
| 3 | The `miburi` conda env has the *upstream* clone pip-installed; only `PYTHONPATH` order picks the fork | Mitigated: both launchers put the repo first on `PYTHONPATH`. A raw `python -m miburi.gest-server` in that env still runs upstream |
| 4 | `Corpus/` mixes code with data | **Done** |
| 5 | `gest-server.py` (upstream, 1,309 lines) carries most of the RAG/STT wiring → rebase pain | Open |
| 6 | Two launchers duplicating flags/env | **Done** (`launch_common.py`) |
| 7 | RAG tests lived in `MIBURI User` | **Done** |
| 8 | Unused `allspk_release_*` checkpoints; two `moshika_rag_*.json` differ in 3 fields | Open (minor) |

---

## 4. Next steps

- Run `run_local.py setup` + `serve` on a real 48 GB+ GPU; measure peak VRAM
  (also unmeasured on Modal) and pin the README figure.
- `CLAUDE.md` open work: query snapshot cut off (wait ~0.5 s after `<ret>`),
  untested corpus questions, `strict=False` checkpoint load, Zoom integration.
- Structure items 5 and 8.
- Decide whether to delete the originals in `../MIBURI User/scripts/` and the
  old `../moshi-rag` clone.
