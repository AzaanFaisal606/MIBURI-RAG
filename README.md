# MIBURI RAG

A fork of [MIBURI](https://github.com/m-hamza-mughal/miburi) (at `2a32e03`) that
swaps the frozen Moshi 7B front-end for
[MoshiRAG](https://huggingface.co/kyutai/moshika-rag-pytorch-bf16), so the avatar
gestures to a reply grounded in retrieved text instead of one the model made up.

The gesture stack is untouched. Only the language model underneath it changed.
Tested end to end on Modal; see [`results.md`](results.md).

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

## Layout

Sits next to a read-only upstream clone and a patched `moshi-rag` clone (its
streaming ASR is used):

```bash
mkdir -p ~/MIBURI && cd ~/MIBURI
git clone https://github.com/m-hamza-mughal/miburi.git miburi && git -C miburi checkout 2a32e03
git clone https://github.com/kyutai-labs/moshi-rag.git      # then apply patches/, see patches/README.md
git clone https://github.com/AzaanFaisal606/MIBURI-RAG.git "MIBURI RAG"
```

Link the upstream assets instead of duplicating them:

```bash
cd "MIBURI RAG"
for d in ../miburi/assets_dep/*/;  do ln -sfn "../../miburi/assets_dep/$(basename "$d")"  "assets_dep/$(basename "$d")";  done
for d in ../miburi/experiments/*/; do ln -sfn "../../miburi/experiments/$(basename "$d")" "experiments/$(basename "$d")"; done
mkdir -p ../miburi/assets_dep/kyutai_cache && ln -sfn ../../miburi/assets_dep/kyutai_cache assets_dep/kyutai_cache
```

## Run on Modal (recommended)

Every model at its released precision on one RTX PRO 6000 (96 GB). Weights are
fetched from Hugging Face straight into a Modal volume.

Prerequisites: a Modal account (`pip install modal && modal setup`, in its own
env), the patched `moshi-rag` clone above, and the gated Llama-3.2 tokenizer in
the local cache. Request access on Hugging Face, then:

```bash
HF_HUB_CACHE=../miburi/assets_dep/kyutai_cache huggingface-cli download \
    meta-llama/Llama-3.2-3B-Instruct config.json generation_config.json \
    special_tokens_map.json tokenizer_config.json tokenizer.json
```

```bash
modal run modal_app.py::setup     # once: fill the volume, check the image (CPU only)
modal run modal_app.py::serve     # GPU session; prints the URLs; Ctrl-C ends it and the billing
modal run modal_app.py::session --region eu   # same, pinned to a region (1.15x)
```

Sessions are capped at 2 h. No HF token is stored on Modal; the tokenizer is
copied from your local cache.

## Run locally (12 GB card)

Fits on one 12 GB card with int8 MoshiRAG, the ARC encoder in bf16 on CPU and an
int8 ASR on CPU. Tight; see [`local_inference.md`](local_inference.md).

```bash
conda create -n miburi python=3.12 -y && conda activate miburi
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
    --index-url https://download.pytorch.org/whl/cu130      # cu126 for Ampere/Ada
pip install -e ../miburi bitsandbytes pydantic
huggingface-cli download kyutai/ARC4_Encoder_Llama       --local-dir ../weights/ARC4_Encoder_Llama
huggingface-cli download kyutai/moshika-rag-pytorch-bf16 --local-dir ../weights/moshika-rag-pytorch-bf16
python "../MIBURI User/scripts/quantize_moshi_q8.py"   # from MIBURI-Self; 15.4 GB -> 8.0 GB
python "../MIBURI User/scripts/cast_arc_bf16.py"       # 12.1 GB -> 6.1 GB
bash "../MIBURI User/scripts/dl_stt.sh"
bash run_rag_demo.sh                                   # localhost:8998, viewer on :8081
```

The derivation scripts live in the sibling
[MIBURI-Self](https://github.com/AzaanFaisal606/MIBURI-Self) repo.

## Test corpus

`Corpus/make_demo_docs.py` writes three PDFs about an invented company
(Bluebird Bikes), so any fact the avatar says must have come through retrieval.
For your own documents, drop PDFs into `Corpus/` and run
`python Corpus/retrieve.py --rebuild`.

## Docs

- [`results.md`](results.md): test results on Modal
- [`local_inference.md`](local_inference.md): running on a 12 GB card
- [`patches/README.md`](patches/README.md): the two `moshi-rag` patches
- [`README.upstream.md`](README.upstream.md): upstream's README (training, datasets, citation)

## Licensing

MIBURI weights are CC-BY-NC 4.0; SMPL-X is non-commercial. Research and demo
only.
