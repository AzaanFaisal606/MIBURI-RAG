# MIBURI RAG — project context

## What we are building

An **AI marketing assistant that can sit in a Zoom call**. It appears as a
gesturing avatar, holds a live spoken conversation (full-duplex: it listens
while it talks and can be interrupted), and answers questions about *the
company* — products, prices, policies, launches — by looking them up in the
company's own documents rather than inventing them.

Two published systems do most of the work, and this repo joins them:

- **MIBURI** gives the avatar a body: realtime co-speech gestures and facial
  expressions, driven by a speech model's tokens.
- **MoshiRAG** gives it knowledge: a speech model that notices when it needs a
  fact, fetches it in the background, and folds it into the reply mid-sentence.

**Where it is today:** works end to end on Modal (one RTX PRO 6000, released
precision): a browser page for the voice conversation plus a Viser 3D viewer
for the avatar. Run 1 (2026-11-26, `docs/results.md`): retrieval and ASR 5/5,
~55 ms per 80 ms frame. Run 2 (2026-12-10): the whole current question as the
query 10/10, but the spoken price right only 1 of 5 times. The same setup runs locally on a 48 GB+ GPU via
`run_local.py` (not yet run on real hardware). Zoom integration (virtual camera
+ mic) is not built.

## The original MIBURI

Mughal, Dabral, Demberg, Theobalt — *MIBURI: Towards Expressive Interactive
Gesture Synthesis*, CVPR 2026 ([arXiv 2603.03282](https://arxiv.org/abs/2603.03282),
[project page](https://vcai.mpi-inf.mpg.de/projects/MIBURI/),
[code](https://github.com/m-hamza-mughal/miburi)).

The first *online, causal* model for full-body gestures + face during live
dialogue. Pipeline, per 80 ms frame:

1. **Moshi 7B** ([Kyutai](https://arxiv.org/abs/2410.00037)) — a full-duplex
   speech-text model. It hears the user through the **Mimi** audio codec and
   generates its own spoken reply as text tokens + Mimi audio tokens.
2. Those tokens form a `[B, 9, T]` conditioning tensor (row 0 text, rows 1–8
   Mimi codes) for the **gesture LM** (`GTemporalDepthModel3`), a 2-D causal
   transformer over time × body-part token levels.
3. Three **body-part gesture codecs** (upper body + hands, lower body +
   translation, face) decode those tokens to SMPL-X parameters at 25 fps.
4. `motion_vis_server.py` poses an SMPL-X (or Mixamo) body and streams it to
   a Viser viewer.

The avatar gestures to **Moshi's own reply** — so whatever changes what the
model says changes the gestures with it, without retraining anything.

Stock MIBURI needs 24 GB+ of VRAM (bf16 Moshi 7B) and only knows what Moshi
learned in pre-training — useless for talking about one specific company.

## What this fork changes, and why

Fork of `m-hamza-mughal/miburi` at **`2a32e03`** (2026-07-20). The gesture
stack is untouched; the language model underneath is swapped.

**MoshiRAG instead of Moshi** — Chien et al., *MoshiRAG: Asynchronous Knowledge
Retrieval for Full-Duplex Speech Language Models*
([arXiv 2604.12928](https://arxiv.org/abs/2604.12928),
[code](https://github.com/kyutai-labs/moshi-rag),
[weights](https://huggingface.co/kyutai/moshika-rag-pytorch-bf16)). It emits a
`<ret>` text token (id 4) when a question needs outside knowledge. Retrieval
runs in parallel while the model keeps talking ("let me check…"); the retrieved
text is compressed by an **ARC-Encoder** (Pilchen et al.,
[arXiv 2510.20535](https://arxiv.org/abs/2510.20535)) and summed into the LM
input one row per step, so the rest of the reply is grounded without restarting
it. Because MIBURI's gestures follow the LM's tokens, the avatar keeps
gesturing to the grounded reply for free.

| file | change | why |
| --- | --- | --- |
| `miburi/conditioners/arc_encoder.py` | new — ARC-Encoder conditioner, ported from moshi-rag with the fork's `arc_encoder` commit (`docs/moshi-fork.md`) | turns retrieved text into the per-step tensor the LM sums in; runs without xformers (pure-torch SDPA + block-diagonal masks) |
| `miburi/conditioners/base.py` | `streaming_sum` fuse method + `get_streaming_sum`; conditions masked before fusing; output projection honours its own dtype; conditioners keep their own device | lets a reference arrive mid-stream |
| `miburi/models/lm.py` | `rag_token_id`; `forward_text` takes pre-embedded input + a per-step streaming sum; `LMGen` owns prepend/streaming-sum buffers (moved to the LM's device), `update_streaming_sum`, and re-primes the speaker prompt after every reset; the first text token after every reset is forced to padding | MoshiRAG's generation loop, ported into MIBURI's LM; a sampled step-0 token (near-uniform logits) sends Moshi into an endless monologue |
| `miburi/models/loaders.py` | `arc_encoder`/`multi_arc_encoder` types, `streaming_sum` fuser, non-strict load + `load_weights` pass, conditioners returned to their pinned device after loading, `get_rag_lm_kwargs()` | the ARC weights ship separately from the Moshi checkpoint |
| `miburi/rag/` | new — `RetrievalManager` (query: the current question, taken 0.8 s after `<ret>`; an `on_event` hook: words, `<ret>`, outcomes), pluggable text-in/text-out backends, `STTWorker` (on CUDA it captures the ASR's CUDA graphs at startup) | watches for `<ret>`, runs retrieval + encoding off the audio thread; a lazy capture on the ASR thread would collide with the audio loop on a shared GPU |
| `miburi/gest-server.py` | retrieval + streaming ASR wired into the audio loop; ASR loop ends with the connection; per-call ASR totals logged; connections wait for the ASR to be ready; `MIBURI_MOTION_UI_URL` overrides the viewer iframe URL; `/api/asr` route + ASR box injected into the Moshi page | the query is built from what the *user* said; behind a tunnel the viewer has its own https URL |
| `miburi/motion_vis_server.py` | SMPL-X on CPU by default (`MIBURI_VIS_DEVICE`), 1 torch thread (`MIBURI_VIS_THREADS`) | keeps the viewer off the GPU; the default thread pool spun ~2 cores away from the ASR |
| `miburi/run_gestinference.py` | recognises the MoshiRAG conditioner set | |
| `miburi/rag/asr_panel.py`, `miburi/rag/static/` | new — ASR box: `/api/asr` event stream + a panel injected into the Moshi page under its transcript (not in `--minimal-audio-ui`) | shows what the ASR heard, which words became the query, and whether each `<ret>` was injected; a separate socket because the Moshi bundle throws on unknown `/api/chat` messages |
| `miburi/rag/backends/bm25.py` | new — BM25 over the PDFs in `Corpus/` (`MIBURI_CORPUS_DIR` overrides) | the reference backend: the "company documents" |
| `scripts/make_demo_docs.py` | new — writes a made-up company corpus into `Corpus/` | verifiable test data (below) |
| `launch_common.py`, `run_local.py` | new — weights, server flags and env shared by both launchers; local launcher (48 GB+ GPU) | one definition, so Modal and local cannot drift |
| `modal_app.py`, `modal_requirements.txt`, `moshi_rag_requirements.txt`, `configs/moshika_rag_bf16.json` | new — the demo on a Modal RTX PRO 6000 at released precision (bf16 LM, fp32 ARC under bf16 autocast, bf16 ASR, all on GPU) | |

Everything else is upstream byte-for-byte. **Don't edit upstream files outside
this table** — a small diff is what keeps rebasing on upstream possible.

## How a question flows through the system

```
mic ──► gest-server (asyncio, 80 ms frames, ~55 ms spent on Modal)
          ├─► Mimi ─► MoshiRAG (GPU) ─► text + audio tokens ─► speaker
          │                  │                     └─► gesture LM + codecs (GPU) ─► viewer (CPU)
          │                  └─ emits <ret> ─► RetrievalManager.maybe_trigger
          └─► STTWorker thread (kyutai/stt-1b-en_fr) ─► user transcript ─┘
                                                             │
         worker thread: backend.retrieve(transcript) ─► ARC encode
                                                             │
         audio loop: manager.poll() ─► lm_gen.update_streaming_sum(ref) ─► 1 row/step
```

- The query comes from the **user's** words (streaming ASR,
  [Kyutai STT / DSM, arXiv 2509.08753](https://arxiv.org/abs/2509.08753)).
  Moshi emits `<ret>` *before* it speaks, so its own monologue is empty then.
- The query is taken **0.8 s after `<ret>`** (`query_delay_s` in
  `rag/manager.py`, upstream's `--stt-wait-time`): the ASR writes a word ~0.5 s
  after hearing it, and a snapshot at `<ret>` cut 4 of 5 Run 1 questions short;
  0.5 s still dropped the last word on Modal. Longer means the reference lands
  later in Moshi's reply.
  `manager.poll()`, called every frame, starts the search when the wait is up.
- The query is the **current question only**: words after the previous query
  and after the last 1.5 s with no words (`pause_s`), at most 400 characters.
- **Nothing may block the audio loop.** Retrieval and ARC encoding run on the
  `rag` worker thread; ASR runs on its own thread with its own event loop.
- `update_streaming_sum` requires `cfg_coef == 1` (the server default).

Placement: everything is on the GPU (bf16 LM and ASR, fp32 ARC under bf16
autocast) except the SMPL-X viewer.

**Local, same setup as Modal** (48 GB+ GPU): `python run_local.py setup|serve`,
see README "Running it (local)". The old 12 GB int8 path is not supported
(historical notes: [`docs/local_inference.md`](docs/local_inference.md)).

## Layout

```
MIBURI-clean/
├── miburi/          upstream clone @ 2a32e03 — READ-ONLY, never patch
│   ├── assets_dep/      SMPL-X, y_bot, demo static, kyutai_cache (HF cache for the demo)
│   └── experiments/     released gesture checkpoints
├── moshi-rag/       old patched clone of kyutai-labs/moshi-rag — only the 12 GB int8 scripts use it (superseded by the fork, `docs/moshi-fork.md`)
├── MIBURI User/     sibling repo: offline pipeline
└── MIBURI RAG/      ← this repo
    ├── assets_dep/, experiments/   weights (untracked); on this machine symlinks into ../miburi/
    ├── Corpus/                      data only: the documents the assistant knows about (Bluebird PDFs tracked)
    ├── tests/                       test_rag_conditioners.py (the conditioner check), test_asr_events.py (query + ASR box)
    ├── scripts/                     upstream, plus make_demo_docs.py and local/ (weight prep for the old 12 GB int8 path)
    ├── docs/                        results.md, moshi-fork.md (the pinned moshi-rag fork), local_inference.md,
    │                                handoff.md, architecture deck (.pptx)
    ├── moshi_rag_requirements.txt   the moshi-rag pin; install with --no-deps
    ├── launch_common.py             weights, flags, env shared by the two launchers
    ├── run_local.py                 local launcher (setup / check / serve), 48 GB+ GPU
    └── modal_app.py                 the Modal deployment (setup / check / serve / session)
```

The siblings (`../miburi`, `../moshi-rag`, `../weights`) are only needed for
the old 12 GB int8 scripts and `MIBURI User`. Neither launcher needs them:
`run_local.py setup` downloads into this repo's `assets_dep/` and `experiments/`
(upstream's layout), and Modal needs nothing but this repo: weights go from HF straight
to the volume, the image pip-installs moshi-rag from the pinned fork
(`docs/moshi-fork.md`), and the Bluebird PDFs are tracked in `Corpus/`.
`miburi/assets_dep/kyutai_cache` is the one sanctioned write into the clone
(local HF cache).

## Running it

```bash
modal run modal_app.py::setup   # once (conda env `modal`, modal-client; NOT `conda install modal`)
modal run modal_app.py::serve   # prints the URLs; Ctrl-C ends it; 2 h cap
python run_local.py setup        # local, 48 GB+ GPU: download ~31 GB, then check
python run_local.py serve        # http://localhost:8998
```

Weights, server flags and env live once in `launch_common.py`; change them there.

The image pins torch 2.9.0+cu130 plus `modal_requirements.txt`. No HF token is
stored on Modal: `setup` passes the local one (`HF_TOKEN`, or the file
`huggingface-cli login` wrote) as an ephemeral secret to the one function that
fetches the gated Llama tokenizer, which uses it only if the tokenizer is not on
the volume yet. Retrieval backend: `MIBURI_RAG_BACKEND` — `python:module:func`,
`cmd:...`, or unset for a null backend that only logs `<ret>`.

**Before touching the conditioner path**, run the no-weights check (~70 s):

```bash
python tests/test_rag_conditioners.py --device cpu --skip-weights
```

## The test corpus

`scripts/make_demo_docs.py` writes three PDFs about **Bluebird Bikes**, an
invented e-bike company. Every fact is made up, so if the avatar says one, it
came through retrieval. Regenerate with `python scripts/make_demo_docs.py &&
python -m miburi.rag.backends.bm25 --rebuild`. Questions to ask out loud:

| ask | answer in the docs |
| --- | --- |
| Who is the CEO of Bluebird Bikes? | Maya Lopez |
| How much does the Sparrow cost? | 1,200 dollars (red or teal, 40 miles per charge) |
| How much is the Falcon? | 2,400 dollars, 60 miles, black |
| What's the office dog called? | Pickles, a beagle |
| Is there a discount code? | SPRING20, 20 percent off |
| When is the launch event? | June 12, Portland waterfront |
| How long is the battery warranty? | 1 year (frame: 3 years) |

Test BM25 alone without the model: `python -m miburi.rag.backends.bm25 "who is the CEO"`.
For a real deployment, drop the company's PDFs into `Corpus/` instead.

## Open work

- **Spoken numbers are wrong.** Run 2 (`docs/results.md`): the right price
  document reached the model in all 5 Sparrow lookups, but it said "1,200
  dollars" cleanly once ("fifty-five", "one thousand", …). Names survive
  (Maya Lopez 5/5). Cause unknown: ARC compression losing digits, or the
  model starting the number before the reference lands. Find out before
  pointing it at real price lists.
- **The ASR drifts into French.** `kyutai/stt-1b-en_fr` picks the language
  itself and has no setting to pin English; on Modal it once wrote a question
  in French, then switched back (likely Moshi's greeting echoing into the mic;
  headphones help). Run 2 stayed English throughout.
- **Coverage.** Runs 1–2 only asked the CEO and Sparrow questions; the rest of
  the table above is untested. A larger, realistic corpus is next.
- **The main checkpoint loads with `strict=False`** (`loaders.py`). Because the
  model is built on `meta`, a missing tensor fails at first use rather than
  loading random, but unexpected keys are silently dropped and nothing is
  reported at load time. Validate missing/unexpected keys there.
- **Zoom integration** — virtual camera + mic — not started.

## Licensing — read before any commercial use

MIBURI weights are **CC-BY-NC 4.0** and SMPL-X is **non-commercial**; the
ARC-Encoder inherits the **Llama 3.2 license**; MoshiRAG and Kyutai STT are
CC-BY 4.0. As built, this is a **research demo**. A commercial marketing
product would need a commercially licensed body model and gesture weights.

## References

- MIBURI — Mughal et al., CVPR 2026. [arXiv 2603.03282](https://arxiv.org/abs/2603.03282)
- Moshi — Défossez et al., 2024. [arXiv 2410.00037](https://arxiv.org/abs/2410.00037)
- MoshiRAG — Chien et al., 2026. [arXiv 2604.12928](https://arxiv.org/abs/2604.12928) · [kyutai-labs/moshi-rag](https://github.com/kyutai-labs/moshi-rag)
- ARC-Encoder — Pilchen, Grave, Pérez, TMLR 2026. [arXiv 2510.20535](https://arxiv.org/abs/2510.20535)
- Kyutai STT (Delayed Streams Modeling), 2025. [arXiv 2509.08753](https://arxiv.org/abs/2509.08753)
- Upstream docs: `README.upstream.md` (training, datasets, configs, citation)

## Working style

- Verify against the source before repeating a claim; cite `file:line`.
- Use `conda`/`mamba`, not `venv` + `pip`.
- Nothing we generate goes inside the upstream clone (`kyutai_cache` excepted).
