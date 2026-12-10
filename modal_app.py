"""Run the MIBURI RAG demo on a Modal RTX PRO 6000 (96 GB) at the papers' precision.

Locally the 12 GB card forced int8 MoshiRAG, a bf16 ARC encoder on CPU and an
int8 ASR on CPU. Here every model runs as its authors released it:

    MoshiRAG LM (7.7B)       bf16, GPU   kyutai/moshika-rag-pytorch-bf16 model.safetensors
    ARC4 encoder (3.0B)      fp32 weights under bf16 autocast, GPU (as upstream)
    Kyutai STT 1B en_fr      bf16, GPU
    Mimi (x2), gesture LM, 3 gesture codecs   as released (fp32 / bf16 / fp32)

Everything is fetched on Modal; this repo is the only thing uploaded. Weights
land in the Modal Volume `miburi-weights` straight from Hugging Face, and the
image pip-installs moshi-rag (its streaming ASR) from a pinned fork, see
`docs/moshi-fork.md`. The one gated file, the Llama-3.2 tokenizer the ARC encoder
uses, is fetched with your local Hugging Face token, handed to that one
function as an ephemeral secret: nothing is stored on Modal, and once the
tokenizer is on the volume no token is needed again. The documents the
assistant answers from are the PDFs in `Corpus/`, uploaded with the repo (the
made-up Bluebird corpus is tracked in git).

Run from this directory, in the `modal` conda env:

    modal run modal_app.py::setup    # once: fill the volume, then check the image (CPU only)
    modal run modal_app.py::check    # re-check the image and volume (CPU only)
    modal run modal_app.py::serve    # a live session on the GPU; Ctrl-C ends it and the billing
    modal run modal_app.py::session --region ap   # the same, pinned to a region (1.15x)

`serve` prints the dashboard URL once the models are loaded and warmed up.
Extra gest-server flags go through `--args`, e.g.
`modal run modal_app.py::serve --args "--mixamo-character y_bot"`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent          # MIBURI RAG/

APP_NAME = "miburi-rag"
GPU = "RTX-PRO-6000"
SESSION_TIMEOUT_S = 2 * 60 * 60                 # hard stop for a forgotten session

VOL = "/vol"
REPO = "/root/rag"                              # this repo, as uploaded
RUN = "/root/run"                               # writable copy of REPO the server runs in
HF_CACHE = f"{VOL}/assets_dep/kyutai_cache"     # same layout as miburi/assets_dep/kyutai_cache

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

# The same flags as run_rag_demo.sh, with the q8 config and checkpoint swapped
# for the released bf16 ones and the ASR moved onto the GPU (bf16 there; int8 is
# only ever applied on CPU).
SERVER_ARGS = [
    "--config-path", f"{RUN}/configs/moshika_rag_bf16.json",
    "--moshi-weight", f"hf://{MOSHI_REPO}/model.safetensors",
    "--glm-config", f"{RUN}/experiments/{GLM_EXP}/config.yaml",
    "--glm-cfg-coef", "1.3",
    "--host", "localhost",
    "--port", str(AUDIO_PORT),
    "--viser-port", str(VISER_PORT),
    "--stt-device", "cuda",
]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("miburi-weights", create_if_missing=True)

# Mirrors the local `miburi` env: torch 2.9.0+cu130 (sm_120, the same Blackwell
# generation as the RTX 5070) plus modal_requirements.txt, pinned from pip freeze.
image = (
    modal.Image.debian_slim(python_version="3.12")
    # libgl/glib for opencv, portaudio for sounddevice: imported, never used.
    # git for pip's git+https install of moshi-rag below.
    .apt_install("libgl1", "libglib2.0-0", "libportaudio2", "git")
    .pip_install(
        "torch==2.9.0", "torchaudio==2.9.0", "torchvision==0.24.0",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install_from_requirements(str(HERE / "modal_requirements.txt"))
    # moshi-rag for its streaming ASR only, pinned to a fork commit. --no-deps:
    # its declared deps clash with the pins above (see docs/moshi-fork.md).
    .pip_install_from_requirements(str(HERE / "moshi_rag_requirements.txt"), extra_options="--no-deps")
    .env({
        "PYTHONPATH": f"{RUN}:{RUN}/Corpus",
        "HF_HUB_CACHE": HF_CACHE,
        "HF_HUB_OFFLINE": "1",
        "MIBURI_RAG_BACKEND": "python:retrieve:retrieve",
        # As locally: the viewer poses SMPL-X on CPU, on one thread.
        "MIBURI_VIS_DEVICE": "cpu",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        # The server's stdout is a pipe to the Modal log; without this its
        # lines arrive in delayed blocks, out of order with stderr.
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir(
        HERE, REPO,
        ignore=[
            ".git", ".git/**",
            "**/__pycache__", "**/__pycache__/**",
            # Symlinks into the upstream clone; the volume supplies both.
            "assets_dep", "assets_dep/**",
            "experiments", "experiments/**",
            "datasets", "datasets/**",
            "assets", "assets/**",
        ],
    )
)

# Downloads need none of the above, only the hub client. Pinned to the runtime's
# huggingface-hub so the cache layout it writes is the one the server reads.
dl_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface-hub==0.28.1", "hf_transfer==0.1.9",
).env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})


def _prepare_run_dir() -> Path:
    """Lay out RUN like the local repo: a copy of it plus the two symlinks.

    The server resolves `assets_dep/...` and `experiments/...` against its
    working directory, and retrieve.py writes its BM25 cache next to the PDFs,
    so it runs from a writable copy rather than the uploaded tree.
    """
    run = Path(RUN)
    if not run.exists():
        shutil.copytree(REPO, run, symlinks=True)
    for name in ("assets_dep", "experiments"):
        link = run / name
        if not link.is_symlink():
            link.symlink_to(f"{VOL}/{name}")
    return run


@app.function(image=dl_image, volumes={VOL: volume}, cpu=4.0, memory=8192, timeout=3600)
def fetch_weights() -> None:
    """Fill the volume from Hugging Face. Re-running skips what is already there."""
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    files = {
        MOSHI_REPO: ["config.json", "model.safetensors"],               # 15.4 GB bf16
        ARC_REPO: ["model.safetensors"],                                # 12.1 GB fp32
        STT_REPO: ["config.json", "model.safetensors",                  # 2.0 GB bf16
                   "tokenizer_en_fr_audio_8000.model",
                   "mimi-pytorch-e351c8d8@125.safetensors"],
        MIMI_REPO: ["tokenizer-e351c8d8-checkpoint125.safetensors",
                    "tokenizer_spm_32k_3.model"],
    }
    for repo, names in files.items():
        for name in names:
            path = hf_hub_download(repo, name, cache_dir=HF_CACHE)
            print(f"{repo}/{name}: {os.path.getsize(path) / 1e9:.2f} GB", flush=True)

    snapshot_download(
        ASSETS_REPO, local_dir=f"{VOL}/assets_dep",
        allow_patterns=["demo-static/**", "mixamo_characters_release/**", "smplx_2020/**"],
    )
    print("gesture assets done", flush=True)
    # The repo's experiments/ subtree lands at /vol/experiments/<run>/...
    snapshot_download(CKPT_REPO, local_dir=VOL, allow_patterns=["experiments/demoexp_release_*/**"])
    print("gesture checkpoints done", flush=True)

    volume.commit()
    print(f"volume filled in {time.time() - t0:.0f} s", flush=True)


@app.function(image=image, volumes={VOL: volume}, cpu=2.0, memory=4096, timeout=600)
def fetch_llama_tokenizer() -> None:
    """Put the gated Llama-3.2 tokenizer on the volume, in HF cache layout.

    Loading it once online writes exactly what the server's offline load reads
    later, including the `.no_exist` markers for optional files it probes for.
    Skipped when already there; only then is no token needed.
    """
    marker = Path(HF_CACHE) / ("models--" + LLAMA_REPO.replace("/", "--")) / "refs" / "main"
    if marker.is_file():
        print(f"{LLAMA_REPO} tokenizer already on the volume", flush=True)
        return
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            f"{LLAMA_REPO} is gated and not on the volume yet: accept its license on "
            "huggingface.co, then `huggingface-cli login` (or set HF_TOKEN) and re-run setup."
        )
    os.environ["HF_HUB_OFFLINE"] = "0"   # the image runs offline; this one call may not
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    hf_hub_download(LLAMA_REPO, "config.json")   # read alongside the tokenizer files
    tok = AutoTokenizer.from_pretrained(LLAMA_REPO, use_fast=False)
    volume.commit()
    print(f"fetched {LLAMA_REPO} tokenizer ({type(tok).__name__})", flush=True)


def _local_hf_token() -> str | None:
    """The token `huggingface-cli login` saved, or $HF_TOKEN; read on this machine."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    default = os.path.expanduser("~/.cache/huggingface")
    # HF_HOME may point at a cache without a token; fall back to the default
    # location, where `huggingface-cli login` writes it (as run_rag_demo.sh does).
    for path in (os.environ.get("HF_TOKEN_PATH"),
                 os.path.join(os.environ.get("HF_HOME", default), "token"),
                 os.path.join(default, "token")):
        if path and os.path.isfile(path):
            token = Path(path).read_text().strip()
            if token:
                return token
    return None


def _safetensors_dtypes(path: str) -> dict[str, int]:
    import json
    import struct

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


@app.function(image=image, volumes={VOL: volume}, cpu=2.0, memory=8192, timeout=900)
def check() -> None:
    """CPU-only: the image imports, the volume holds the paper-precision weights."""
    import torch
    from huggingface_hub import hf_hub_download

    run = _prepare_run_dir()
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"arches {torch.cuda.get_arch_list() if torch.cuda.is_available() else 'n/a (no GPU here)'}")

    expect = {
        (MOSHI_REPO, "model.safetensors"): "BF16",
        (ARC_REPO, "model.safetensors"): "F32",
        (STT_REPO, "model.safetensors"): "BF16",
    }
    for (repo, name), dtype in expect.items():
        path = hf_hub_download(repo, name, cache_dir=HF_CACHE)   # offline: cache only
        counts = _safetensors_dtypes(path)
        share = counts.get(dtype, 0) / sum(counts.values())
        print(f"{repo}/{name}: {os.path.getsize(path) / 1e9:.2f} GB, "
              f"{sum(counts.values()) / 1e9:.2f}B params, {share:.1%} {dtype}")
        if share < 0.95:
            raise RuntimeError(f"{repo}/{name} is not {dtype}: {counts}")

    for rel in [
        f"experiments/{GLM_EXP}/config.yaml",
        f"experiments/{GLM_EXP}/speaker_id_to_index.json",
        f"experiments/{GLM_EXP}/tokens_idle_slices/idle_upper_tokens_slices.npz",
        "experiments/demoexp_release_uppercodec/last_180.safetensors",
        "experiments/demoexp_release_lowercodec/last_440.safetensors",
        "experiments/demoexp_release_facecodec/last_100.safetensors",
        "assets_dep/demo-static/index.html",
        "assets_dep/smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz",
    ]:
        if not (run / rel).is_file():
            raise RuntimeError(f"missing on the volume: {rel}")
    print("gesture checkpoints and assets present")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLAMA_REPO, use_fast=False)
    print(f"Llama tokenizer offline: {type(tok).__name__}, "
          f"{len(tok('Who is the CEO of Bluebird Bikes?')['input_ids'])} tokens")

    def sh(*cmd: str) -> str:
        out = subprocess.run(cmd, cwd=run, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
        return out.stdout + out.stderr

    # Imports the whole server and the upstream ASR; --help exits before loading.
    sh(sys.executable, "-m", "miburi.gest-server", "--help")
    sh(sys.executable, "-c", "from moshi.stt import LocalSpeechToText")
    print("gest-server and moshi.stt import")
    print("BM25:", sh(sys.executable, "Corpus/retrieve.py", "who is the CEO").strip()[:300])


@app.local_entrypoint()
def setup() -> None:
    # Ephemeral: the secret lives only for this call and is never saved on Modal.
    token = _local_hf_token()
    secrets = [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []
    fetch_llama_tokenizer.with_options(secrets=secrets).remote()
    fetch_weights.remote()
    check.remote()


def _wait_until_serving(proc: subprocess.Popen, timeout_s: float = 900) -> None:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"gest-server exited with code {proc.returncode} during startup")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{AUDIO_PORT}/__dashboard_probe", timeout=2):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"gest-server not serving after {timeout_s:.0f} s")


@app.function(
    image=image, gpu=GPU, volumes={VOL: volume},
    cpu=6.0, memory=32768, timeout=SESSION_TIMEOUT_S,
)
def serve(args: str = "") -> None:
    """One live session: load everything, expose both UIs, run until stopped."""
    import shlex

    run = _prepare_run_dir()
    # Two tunnels: the dashboard + audio WebSocket, and the Viser avatar viewer
    # the dashboard frames. Both are TLS, so the browser grants the mic and the
    # Moshi client switches to wss on its own.
    with modal.forward(AUDIO_PORT) as audio, modal.forward(VISER_PORT) as viewer:
        env = dict(os.environ, MIBURI_MOTION_UI_URL=viewer.url)
        cmd = [sys.executable, "-m", "miburi.gest-server", *SERVER_ARGS, *shlex.split(args)]
        print("starting:", " ".join(cmd), flush=True)
        t0 = time.time()
        rc: int | None = None
        proc = subprocess.Popen(cmd, cwd=run, env=env)
        try:
            _wait_until_serving(proc)
            mem = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True,
            ).stdout.strip()
            bar = "=" * 72
            # Where the container landed decides the network round trip.
            where = f"{os.environ.get('MODAL_CLOUD_PROVIDER', '?')} {os.environ.get('MODAL_REGION', '?')}"
            print(f"\n{bar}\nREADY after {time.time() - t0:.0f} s  ({mem}; region {where})\n"
                  f"  dashboard : {audio.url}/\n"
                  f"  audio only: {audio.url}/audio\n"
                  f"  avatar    : {viewer.url}\n"
                  f"Ctrl-C here ends the session (and the billing).\n{bar}\n", flush=True)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    if rc:
        raise RuntimeError(f"gest-server exited with code {rc}")


@app.local_entrypoint()
def session(region: str = "", args: str = "") -> None:
    """`serve`, optionally pinned to a Modal region (e.g. `--region ap`).

    Placement decides the network path, and the tunnel relay sits near the
    container. Measured from here on 2026-11-26: ap-south and me gave the best
    paths, us-east was fine, and one RTX PRO 6000 host in us-central was
    unusable. A broad region (us, eu, ap) costs 1.15x, a narrow one 1.75x.
    """
    fn = serve.with_options(region=region) if region else serve
    fn.remote(args)
