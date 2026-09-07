# MIBURI RAG

A fork of [MIBURI](https://github.com/m-hamza-mughal/miburi) (at `2a32e03`) that
swaps the frozen Moshi 7B front-end for
[MoshiRAG](https://huggingface.co/kyutai/moshika-rag-pytorch-bf16), so the avatar
gestures to a reply grounded in retrieved text instead of one the model made up.

The gesture stack is untouched. Only the language model underneath it changed.

## What's different from MIBURI

- **MoshiRAG instead of Moshi.** The model emits a `<ret>` token when it wants
  external knowledge; retrieval runs on a worker thread and the result is folded
  into the reply *already in flight*, one frame per step, rather than restarting
  it.
- **Pluggable retrieval.** The backend is text in, text out, and knows nothing
  about the corpus. `Corpus/retrieve.py` is the reference one: BM25 over local
  PDFs, no vector store, no server.
- **Streaming ASR wired in**, so the retrieval query is built from what the user
  actually said rather than from Moshi's own monologue.
- **Fits on one 12 GB card.** Moshi runs int8, the ARC reference encoder runs
  bf16 on CPU, and the viewer process runs SMPL-X on CPU too — a second CUDA
  context costs ~196 MB the card doesn't have. Unquantized Moshi (15.4 GB) does
  not fit at all.
- **Runs without xformers**, which has no CPU build.

Files changed: `conditioners/{base,arc_encoder}.py`, `models/{lm,loaders}.py`,
`gest-server.py`, `motion_vis_server.py`, `run_gestinference.py`, plus the new
`miburi/rag/` package. Everything else is upstream, unmodified.

## Setup

Needs Python 3.12, an NVIDIA card, and ffmpeg. Sits next to a read-only clone of
upstream MIBURI:

```bash
mkdir -p ~/MIBURI && cd ~/MIBURI
git clone https://github.com/m-hamza-mughal/miburi.git miburi
git -C miburi checkout 2a32e03
git clone https://github.com/AzaanFaisal606/MIBURI-RAG.git "MIBURI RAG"
```

**1. Environment**

```bash
conda create -n miburi python=3.12 -y && conda activate miburi
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
    --index-url https://download.pytorch.org/whl/cu130      # cu126 for Ampere/Ada
pip install -e miburi bitsandbytes pydantic
```

**2. Weights** (~28 GB, both public)

```bash
huggingface-cli download kyutai/ARC4_Encoder_Llama       --local-dir weights/ARC4_Encoder_Llama
huggingface-cli download kyutai/moshika-rag-pytorch-bf16 --local-dir weights/moshika-rag-pytorch-bf16
```

**3. Derive the two files the demo actually loads.** Neither ships; both come
from scripts in the sibling
[MIBURI-Self](https://github.com/AzaanFaisal606/MIBURI-Self) repo, which clones
to `MIBURI User/`:

```bash
python "MIBURI User/scripts/quantize_moshi_q8.py"   # 15.4 GB bf16 -> 8.0 GB int8
python "MIBURI User/scripts/cast_arc_bf16.py"       # 12.1 GB fp32 -> 6.1 GB bf16
```

**4. Point the asset dirs at the clone.** The demo resolves them relative to this
directory, but they live upstream and shouldn't be duplicated:

```bash
cd "MIBURI RAG"
for d in ../miburi/assets_dep/*/;  do ln -sfn "../../miburi/assets_dep/$(basename "$d")"  "assets_dep/$(basename "$d")";  done
for d in ../miburi/experiments/*/; do ln -sfn "../../miburi/experiments/$(basename "$d")" "experiments/$(basename "$d")"; done
mkdir -p ../miburi/assets_dep/kyutai_cache && ln -sfn ../../miburi/assets_dep/kyutai_cache assets_dep/kyutai_cache
```

Also fetch the release assets and checkpoints into the clone
(`miburi-download-assets`, `miburi-download-checkpoints`).

**5. ASR clone** — `kyutai-labs/moshi-rag` as a sibling, with both patches
applied. See [`patches/README.md`](patches/README.md). Then
`bash "MIBURI User/scripts/dl_stt.sh"`.

**6. Run**

```bash
bash run_rag_demo.sh              # localhost:8998, viser on :8081
```

`run_rag_demo.sh` documents every environment variable it sets and why.

## Checking it without the weights

Builds the whole conditioner stack and drives the retrieval injection with no
checkpoints at all — useful before committing to 28 GB:

```bash
python "../MIBURI User/scripts/test_rag_conditioners.py" --device cpu --skip-weights
```

## Docs

- [`patches/README.md`](patches/README.md) — the two `moshi-rag` patches and why
- [`README.upstream.md`](README.upstream.md) — upstream's README, verbatim
  (training, datasets, configs, citation)

## Licensing

MIBURI weights are CC-BY-NC 4.0; SMPL-X is non-commercial. Research and demo
only.
