# `moshi-rag` patches

MIBURI RAG needs a clone of [`kyutai-labs/moshi-rag`](https://github.com/kyutai-labs/moshi-rag)
on `PYTHONPATH` **for its streaming ASR only** — `run_rag_demo.sh` puts it there.
MIBURI's own fork of Moshi predates `extra_heads` and still assumes a depformer,
so it cannot load the `stt-1b-en_fr` model; the different package names
(`miburi` vs `moshi`) let both live in one process.

Two patches are needed on that clone. Apply from its root:

```bash
git clone https://github.com/kyutai-labs/moshi-rag.git
cd moshi-rag
patch -p1 < ".../MIBURI RAG/patches/arc_encoder.patch"
patch -p1 < ".../MIBURI RAG/patches/moshi_stt_init.patch"
pip install pydantic          # moshi.stt needs it; miburi's own deps do not
```

Check it took:

```bash
PYTHONPATH=moshi python -c "import moshi.stt, sys; \
  assert 'gradium' not in sys.modules; print(moshi.stt.LocalSpeechToText)"
```

Unpatched, that import fails outright.

## `arc_encoder.patch`

`moshi/moshi/conditioners/arc_encoder.py`. Three changes, all driven by this
machine having 12 GB of VRAM and no xformers build for it:

- **xformers becomes optional.** `memory_efficient_attention` and the
  block-diagonal attention biases move behind `try/except ImportError`, with
  `_sdpa_attention()` standing in — built on
  `torch.nn.functional.scaled_dot_product_attention`, transposing
  `(B,N,H,Dh) ↔ (B,H,N,Dh)` either side of the call and materialising an
  xformers `attn_bias` into a dense mask. xformers has no CPU backend, and the
  ARC encoder runs on CPU here.
- **Q8 support.** An `os`-gated path calls `replace_linear_with_qlinear` on the
  embedder and the bridge module before any weights are loaded, because int8
  needs the QLinear modules in place first.
- **A local, q8-aware weight loader.** `ARC_ENCODER_WEIGHTS` points at a file on
  disk instead of re-fetching 12 GB; the loader picks `model.q8.safetensors` or
  `model.safetensors` and validates the state dict strictly, whitelisting keys
  that are legitimately absent (`output_proj` and `learnt_padding` arrive with
  the Moshi checkpoint) and known ARC-pretraining leftovers
  (`cont_tok.0.weight`, `rec_tok.0.weight`). Anything else raises.

The same three changes are carried in this repo's own
`miburi/conditioners/arc_encoder.py`, which is that patched file adapted to
MIBURI's conditioner API.

## `moshi_stt_init.patch`

`moshi/moshi/stt/__init__.py`. Makes `GradiumSpeechToText` a lazy
`__getattr__` import: `gradium` is the paid-API client, is not installed, and
importing it eagerly makes the *local* model unusable for want of a package it
never calls.

## Provenance

`arc_encoder.patch` is the original file, recovered intact (6,586 B, headers
dated 2026-08-26); it still applies cleanly to upstream `HEAD`.
`moshi_stt_init.patch` is a regeneration: the original was destroyed, but the
already-patched `stt/__init__.py` survived on disk, so diffing it against
upstream reproduces the patch exactly — re-applying it to a fresh clone yields a
file byte-identical to the survivor.
