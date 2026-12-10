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
  (`MIBURI_RAG_BACKEND`). `Corpus/retrieve.py` is the reference one: BM25 over
  the PDFs in `Corpus/`, no vector store, no server.
- **Streaming ASR wired in** (Kyutai STT), so the retrieval query is built from
  what the user said rather than from Moshi's own monologue.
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

## Test corpus

`Corpus/make_demo_docs.py` writes three PDFs about an invented company
(Bluebird Bikes), so any fact the avatar says must have come through retrieval.
They are tracked in git, so every clone runs the demo on the same documents.
For your own documents, drop PDFs into `Corpus/`; they are uploaded with the repo.

## Docs

- [`docs/results.md`](docs/results.md): test results
- [`docs/moshi-fork.md`](docs/moshi-fork.md): the pinned `moshi-rag` fork (streaming ASR) and how to update it
- [`docs/local_inference.md`](docs/local_inference.md): running on a 12 GB card; weight prep in `scripts/local/`
- `tests/test_rag_conditioners.py`: the conditioner check (`--device cpu --skip-weights`, ~70 s, no weights)
- [`README.upstream.md`](README.upstream.md): upstream's README (training, datasets, citation)

## Licensing

MIBURI weights are CC-BY-NC 4.0; SMPL-X is non-commercial. Research and demo
only.
