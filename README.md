# MIBURI RAG

A fork of [MIBURI](https://github.com/m-hamza-mughal/miburi) (at `2a32e03`) that
swaps the frozen Moshi 7B front-end for
[MoshiRAG](https://huggingface.co/kyutai/moshika-rag-pytorch-bf16), so the avatar
gestures to a reply grounded in retrieved text instead of one the model made up.

The gesture stack is untouched. Only the language model underneath it changed.
Results: [`results.md`](results.md).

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
Weights are fetched from Hugging Face straight into a Modal volume.

**Requirements**

- A [Modal](https://modal.com) account and the client, in its own Python 3.12
  env: `pip install modal && modal setup`.
- Hugging Face access to the gated
  [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
  (only its tokenizer is used) and `huggingface-cli login`.
- This layout, with `moshi-rag` patched as in [`patches/README.md`](patches/README.md)
  (its streaming ASR is used):

  ```bash
  mkdir -p ~/MIBURI && cd ~/MIBURI
  git clone https://github.com/kyutai-labs/moshi-rag.git
  git clone https://github.com/AzaanFaisal606/MIBURI-RAG.git "MIBURI RAG"
  HF_HUB_CACHE=miburi/assets_dep/kyutai_cache huggingface-cli download \
      meta-llama/Llama-3.2-3B-Instruct config.json generation_config.json \
      special_tokens_map.json tokenizer_config.json tokenizer.json
  ```

  The tokenizer is copied from that cache to Modal, so no HF token is stored there.

**Run** (from `MIBURI RAG/`)

```bash
modal run modal_app.py::setup                 # once: fill the volume, check the image (CPU only)
modal run modal_app.py::serve                 # GPU session; prints the URLs; Ctrl-C ends it and the billing
modal run modal_app.py::session --region eu   # same, pinned to a region (1.15x)
```

Sessions are capped at 2 h.

## Test corpus

`Corpus/make_demo_docs.py` writes three PDFs about an invented company
(Bluebird Bikes), so any fact the avatar says must have come through retrieval.
For your own documents, drop PDFs into `Corpus/` and run
`python Corpus/retrieve.py --rebuild`.

## Docs

- [`results.md`](results.md): test results
- [`patches/README.md`](patches/README.md): the two `moshi-rag` patches
- [`README.upstream.md`](README.upstream.md): upstream's README (training, datasets, citation)

## Licensing

MIBURI weights are CC-BY-NC 4.0; SMPL-X is non-commercial. Research and demo
only.
