"""What a MIBURI RAG launch needs, shared by modal_app.py and run_local.py.

One definition of the weights, server flags and environment, so the two
launchers cannot drift. Standard library only at import time: Modal imports
this on the machine that runs `modal run`.

Layout under a root (the repo locally, the volume on Modal), which is upstream
MIBURI's own: `assets_dep/kyutai_cache` (HF cache), `assets_dep/...`,
`experiments/...`.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

AUDIO_PORT = 8998
VISER_PORT = 8081

MOSHI_REPO = "kyutai/moshika-rag-pytorch-bf16"
ARC_REPO = "kyutai/ARC4_Encoder_Llama"
STT_REPO = "kyutai/stt-1b-en_fr-candle"
MIMI_REPO = "kyutai/moshiko-pytorch-bf16"      # loaders.DEFAULT_REPO: Mimi + text tokenizer
LLAMA_REPO = "meta-llama/Llama-3.2-3B-Instruct"
ASSETS_REPO = "m-hamza-mughal/miburi-release-assets"
CKPT_REPO = "m-hamza-mughal/miburi-release-checkpoints"
GLM_EXP = "demoexp_release_gtdm3_goodspk"

WEIGHT_FILES = {
    MOSHI_REPO: ["config.json", "model.safetensors"],               # 15.4 GB bf16
    ARC_REPO: ["model.safetensors"],                                # 12.1 GB fp32
    STT_REPO: ["config.json", "model.safetensors",                  # 2.0 GB bf16
               "tokenizer_en_fr_audio_8000.model",
               "mimi-pytorch-e351c8d8@125.safetensors"],
    MIMI_REPO: ["tokenizer-e351c8d8-checkpoint125.safetensors",
                "tokenizer_spm_32k_3.model"],
}
# Released precision; check() fails if a checkpoint is anything else.
WEIGHT_DTYPES = {
    (MOSHI_REPO, "model.safetensors"): "BF16",
    (ARC_REPO, "model.safetensors"): "F32",
    (STT_REPO, "model.safetensors"): "BF16",
}
GESTURE_FILES = [
    f"experiments/{GLM_EXP}/config.yaml",
    f"experiments/{GLM_EXP}/speaker_id_to_index.json",
    f"experiments/{GLM_EXP}/tokens_idle_slices/idle_upper_tokens_slices.npz",
    "experiments/demoexp_release_uppercodec/last_180.safetensors",
    "experiments/demoexp_release_lowercodec/last_440.safetensors",
    "experiments/demoexp_release_facecodec/last_100.safetensors",
    "assets_dep/demo-static/index.html",
    "assets_dep/smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz",
]

# Set for the server on top of PYTHONPATH and HF_HUB_CACHE, which depend on the root.
SERVER_ENV = {
    "HF_HUB_OFFLINE": "1",
    "MIBURI_RAG_BACKEND": "python:miburi.rag.backends.bm25:retrieve",
    # The viewer poses SMPL-X on CPU, on one thread.
    "MIBURI_VIS_DEVICE": "cpu",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    # Server output reaches a log or pipe promptly and in order.
    "PYTHONUNBUFFERED": "1",
}


def hf_cache(root: str | Path) -> str:
    """MIBURI's loaders hardcode this cache; the STT and tokenizer follow HF_HUB_CACHE."""
    return f"{root}/assets_dep/kyutai_cache"


def server_args(run: str | Path) -> list[str]:
    """gest-server flags: the released bf16 config and checkpoint, the ASR on the GPU."""
    return [
        "--config-path", f"{run}/configs/moshika_rag_bf16.json",
        "--moshi-weight", f"hf://{MOSHI_REPO}/model.safetensors",
        "--glm-config", f"{run}/experiments/{GLM_EXP}/config.yaml",
        "--glm-cfg-coef", "1.3",
        "--host", "localhost",
        "--port", str(AUDIO_PORT),
        "--viser-port", str(VISER_PORT),
        "--stt-device", "cuda",
    ]


def fetch_weights(root: str | Path) -> None:
    """Download every model and asset into `root`. Re-running skips what is there."""
    from huggingface_hub import hf_hub_download, snapshot_download

    for repo, names in WEIGHT_FILES.items():
        for name in names:
            path = hf_hub_download(repo, name, cache_dir=hf_cache(root))
            print(f"{repo}/{name}: {os.path.getsize(path) / 1e9:.2f} GB", flush=True)
    snapshot_download(
        ASSETS_REPO, local_dir=f"{root}/assets_dep",
        allow_patterns=["demo-static/**", "mixamo_characters_release/**", "smplx_2020/**"],
    )
    print("gesture assets done", flush=True)
    # The repo's experiments/ subtree lands at <root>/experiments/<run>/...
    snapshot_download(CKPT_REPO, local_dir=str(root), allow_patterns=["experiments/demoexp_release_*/**"])
    print("gesture checkpoints done", flush=True)


def llama_tokenizer_present(root: str | Path) -> bool:
    return (Path(hf_cache(root)) / ("models--" + LLAMA_REPO.replace("/", "--")) / "refs" / "main").is_file()


def fetch_llama_tokenizer(root: str | Path) -> None:
    """Put the gated Llama-3.2 tokenizer into the HF cache. Needs an HF token.

    Loading it once online writes exactly what the server's offline load reads
    later, including the `.no_exist` markers for optional files it probes for.
    """
    os.environ["HF_HUB_CACHE"] = hf_cache(root)
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    # cache_dir explicitly: the hub reads HF_HUB_CACHE once, at first import.
    hf_hub_download(LLAMA_REPO, "config.json", cache_dir=hf_cache(root))   # read alongside the tokenizer
    tok = AutoTokenizer.from_pretrained(LLAMA_REPO, use_fast=False, cache_dir=hf_cache(root))
    print(f"fetched {LLAMA_REPO} tokenizer ({type(tok).__name__})", flush=True)


def local_hf_token() -> str | None:
    """The token `huggingface-cli login` saved, or $HF_TOKEN."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    default = os.path.expanduser("~/.cache/huggingface")
    # HF_HOME may point at a cache without a token; fall back to the default
    # location, where `huggingface-cli login` writes it.
    for path in (os.environ.get("HF_TOKEN_PATH"),
                 os.path.join(os.environ.get("HF_HOME", default), "token"),
                 os.path.join(default, "token")):
        if path and os.path.isfile(path):
            token = Path(path).read_text().strip()
            if token:
                return token
    return None


def _safetensors_dtypes(path: str) -> dict[str, int]:
    with open(path, "rb") as fh:
        header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    header.pop("__metadata__", None)
    out: dict[str, int] = {}
    for t in header.values():
        n = 1
        for d in t["shape"]:
            n *= d
        out[t["dtype"]] = out.get(t["dtype"], 0) + n
    return out


def check(run: str | Path, root: str | Path) -> None:
    """Without a GPU: the environment imports, `root` holds the released weights.

    `run` is the repo the server runs from; the server and the BM25 backend
    run as subprocesses with the server's environment.
    """
    # Before the hub is imported: it reads these once, at first import.
    os.environ["HF_HUB_CACHE"] = hf_cache(root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from huggingface_hub import hf_hub_download

    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"arches {torch.cuda.get_arch_list() if torch.cuda.is_available() else 'n/a (no GPU here)'}")

    for (repo, name), dtype in WEIGHT_DTYPES.items():
        try:
            path = hf_hub_download(repo, name, cache_dir=hf_cache(root), local_files_only=True)
        except Exception as e:   # LocalEntryNotFoundError
            raise RuntimeError(f"{repo}/{name} is not in {hf_cache(root)}: run setup first") from e
        counts = _safetensors_dtypes(path)
        share = counts.get(dtype, 0) / sum(counts.values())
        print(f"{repo}/{name}: {os.path.getsize(path) / 1e9:.2f} GB, "
              f"{sum(counts.values()) / 1e9:.2f}B params, {share:.1%} {dtype}")
        if share < 0.95:
            raise RuntimeError(f"{repo}/{name} is not {dtype}: {counts}")

    for rel in GESTURE_FILES:
        if not (Path(run) / rel).is_file():
            raise RuntimeError(f"missing: {rel} (run setup first)")
    print("gesture checkpoints and assets present")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLAMA_REPO, use_fast=False, cache_dir=hf_cache(root),
                                        local_files_only=True)
    print(f"Llama tokenizer offline: {type(tok).__name__}, "
          f"{len(tok('Who is the CEO of Bluebird Bikes?')['input_ids'])} tokens")

    env = server_env(run, root)

    def sh(*cmd: str) -> str:
        out = subprocess.run(cmd, cwd=run, env=env, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
        return out.stdout + out.stderr

    # Imports the whole server and the upstream ASR; --help exits before loading.
    sh(sys.executable, "-m", "miburi.gest-server", "--help")
    sh(sys.executable, "-c", "from moshi.stt import LocalSpeechToText")
    print("gest-server and moshi.stt import")
    print("BM25:", sh(sys.executable, "-m", "miburi.rag.backends.bm25", "who is the CEO").strip()[:300])


def server_env(run: str | Path, root: str | Path) -> dict[str, str]:
    """os.environ plus everything the server needs; `run` goes first on PYTHONPATH.

    First, so this repo's `miburi` wins over any upstream MIBURI installed in the env.
    """
    path = os.environ.get("PYTHONPATH")
    return {
        **os.environ,
        **SERVER_ENV,
        "PYTHONPATH": f"{run}{os.pathsep}{path}" if path else str(run),
        "HF_HUB_CACHE": hf_cache(root),
    }
