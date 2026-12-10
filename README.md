# MIBURI RAG

A fork of [MIBURI](https://github.com/m-hamza-mughal/miburi) (at `2a32e03`) that
swaps the frozen Moshi 7B front-end for
[MoshiRAG](https://huggingface.co/kyutai/moshika-rag-pytorch-bf16), so the avatar
gestures to a reply grounded in retrieved text instead of one the model made up.

The gesture stack is untouched. Only the language model underneath it changed.
Results: [`docs/results.md`](docs/results.md).

## What's different from MIBURI

- **MoshiRAG instead of Moshi.** The model emits a `<ret>` token when it wants
  external knowledge; retrieval runs on a worker thread and the result is folded
  into the reply *already in flight*, one frame per step, rather than restarting
  it.
- **Pluggable retrieval.** The backend is text in, text out
  (`MIBURI_RAG_BACKEND`). `miburi/rag/backends/bm25.py` is the reference one:
  BM25 over the PDFs in `Corpus/`, no vector store, no server.
- **Streaming ASR wired in** (Kyutai STT), so the retrieval query is built from
  what the user said rather than from Moshi's own monologue. The query is taken
  0.8 s after `<ret>`, once the ASR has caught up with the end of the question,
  and holds only the current question: the words since the previous query and
  since the last pause.
- **ASR box on the Moshi page**, under its transcript: what the ASR heard, the
  words sent as the query highlighted, and whether each lookup was injected
  (`miburi/rag/asr_panel.py`, `miburi/rag/static/`).
- **Runs without xformers.**

Files changed: `conditioners/{base,arc_encoder}.py`, `models/{lm,loaders}.py`,
`gest-server.py`, `motion_vis_server.py`, `run_gestinference.py`, plus the new
`miburi/rag/` package. Everything else is upstream, unmodified.

## Running it (Modal)

Runs on one Modal RTX PRO 6000 (96 GB), every model at its released precision.
Nothing is downloaded locally: weights go from Hugging Face straight into a
Modal volume, and the image installs
[moshi-rag](https://github.com/kyutai-labs/moshi-rag) (for its streaming ASR)
from a pinned fork itself.

**Requirements**

- A [Modal](https://modal.com) account and the client, in its own Python 3.12
  env: `pip install modal && modal setup`.
- Hugging Face access to the gated
  [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
  (only its tokenizer is used) and `huggingface-cli login` (or `HF_TOKEN`).
  `setup` hands the token to Modal for that one download only; it is not
  stored there.
- This repo: `git clone https://github.com/AzaanFaisal606/MIBURI-RAG.git`

**Run** (from the repo root)

```bash
modal run modal_app.py::setup                 # once: fill the volume, check the image (CPU only)
modal run modal_app.py::serve                 # GPU session; prints the URLs; Ctrl-C ends it and the billing
modal run modal_app.py::session --region eu   # same, pinned to a region (1.15x)
```

Sessions are capped at 2 h.

## Running it (local)

The same setup as Modal (same weights, flags and environment, from
`launch_common.py`) on your own GPU, via `run_local.py`.

**Hardware**

- NVIDIA GPU with **48 GB+ VRAM** (e.g. RTX 6000 Ada, A6000, L40S, A100, H100).
  Everything runs on the GPU at released precision, which needs an estimated
  ~35 GB. Smaller cards are not supported.
- A driver that supports CUDA 13 (580+), Linux x86-64, ~32 GB RAM, ~35 GB free disk.

**Install** (from the repo root; the same pins as the Modal image)

```bash
sudo apt install libgl1 libglib2.0-0 libportaudio2 git
conda create -n miburi-rag python=3.12 -y && conda activate miburi-rag
pip install torch==2.9.0 torchaudio==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r modal_requirements.txt
pip install --no-deps -r moshi_rag_requirements.txt   # see docs/moshi-fork.md
```

You also need the Hugging Face access and repo clone listed under the Modal requirements.

**Run**

```bash
python run_local.py setup    # once: ~31 GB into assets_dep/ and experiments/, then a check
python run_local.py serve    # open http://localhost:8998 once the models have loaded
```

Pass extra server flags after `--`, e.g. `python run_local.py serve -- --mixamo-character y_bot`.
The browser only allows the mic on `localhost` or https. To use the demo from
another machine, put both ports (8998, 8081) behind an https tunnel and set
`MIBURI_MOTION_UI_URL` to the viewer's URL.

## Test corpus

`scripts/make_demo_docs.py` writes three PDFs about an invented company
(Bluebird Bikes), so any fact the avatar says must have come through retrieval.
They are tracked in git, so every clone runs the demo on the same documents.
For your own documents, drop PDFs into `Corpus/`; they are uploaded with the repo.

## Docs

- [`docs/results.md`](docs/results.md): test results
- [`docs/moshi-fork.md`](docs/moshi-fork.md): the pinned `moshi-rag` fork (streaming ASR) and how to update it
- [`docs/local_inference.md`](docs/local_inference.md): historical notes on the old 12 GB int8 path (weight prep in `scripts/local/`)
- `tests/test_rag_conditioners.py`: the conditioner check (`--device cpu --skip-weights`, ~70 s, no weights)
- `tests/test_asr_events.py`: the query delay, the current-question query and the ASR box events (seconds, no GPU)
- [`README.upstream.md`](README.upstream.md): upstream's README (training, datasets, citation)

## Licensing

MIBURI weights are CC-BY-NC 4.0; SMPL-X is non-commercial. Research and demo
only.
