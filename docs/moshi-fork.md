# moshi-rag fork

MIBURI RAG uses [kyutai-labs/moshi-rag](https://github.com/kyutai-labs/moshi-rag)
**for its streaming ASR only** (`moshi.stt`, Kyutai STT 1B). MIBURI's own Moshi
fork predates `extra_heads` and can't load that model. The import names differ
(`miburi` vs `moshi`), so both run in one process.

## The dependency

[`moshi_rag_requirements.txt`](../moshi_rag_requirements.txt), pinned to a commit:

```
moshi-rag @ git+https://github.com/AzaanFaisal606/moshi-rag.git@a0fbf8f…#subdirectory=moshi
```

Always install it with `--no-deps`: upstream's declared deps clash with ours
(`transformers==4.55.3`, `sphn>=0.2`, `bitsandbytes<0.50`) and pull in
`xformers`, `gradio`, `openai` and `gradium`, none of which the ASR uses.
`moshi.stt` needs only `pydantic` beyond MIBURI's own deps.

- **Modal:** automatic. `modal_app.py` installs the file in the image.
- **Local:** `pip install --no-deps -r moshi_rag_requirements.txt` (README "Running it (local)").

## The fork

[AzaanFaisal606/moshi-rag](https://github.com/AzaanFaisal606/moshi-rag), branch
`miburi-rag`, on top of upstream `8c6dfc1` (upstream HEAD on 2026-12-10). `main`
is an untouched mirror of upstream.

| commit | change | why |
| --- | --- | --- |
| `df2ea22` | `stt/__init__.py`: import `GradiumSpeechToText` lazily | `gradium` is a paid-API client; the eager import breaks the local model |
| `a5ce4d6` | `conditioners/arc_encoder.py`: optional xformers (SDPA fallback), int8, local weight loader (`ARC_ENCODER_WEIGHTS`) | only the local int8 scripts use it (`scripts/local/`); the same changes are in `miburi/conditioners/arc_encoder.py` |
| `a0fbf8f` | `pyproject.toml`: distribution renamed `moshi-rag`, readme pointing outside the package folder removed, wheel package set to `moshi` | upstream isn't pip-installable (hatchling rejects `../README.md`); `moshi` on PyPI is Kyutai's main package |

The `moshi` package is byte-identical to the patched clone the Run 1 results
came from. These commits replace the old `patches/` folder.

## Updating

```bash
git clone -b miburi-rag https://github.com/AzaanFaisal606/moshi-rag.git && cd moshi-rag
git remote add upstream https://github.com/kyutai-labs/moshi-rag.git
git fetch upstream && git rebase upstream/main && git push --force-with-lease
```

Then put the new commit hash in `moshi_rag_requirements.txt` and run
`modal run modal_app.py::check`.
