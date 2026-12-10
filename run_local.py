#!/usr/bin/env python
"""Run the MIBURI RAG demo on your own GPU, the way modal_app.py runs it on Modal.

Same weights (released precision, all on the GPU), flags and environment, all
from launch_common.py. Weights download into this repo, in upstream MIBURI's
layout: `assets_dep/` (incl. the HF cache `assets_dep/kyutai_cache`) and
`experiments/`. Needs a 48 GB+ NVIDIA GPU; see README "Running it (local)".

    python run_local.py setup             # once: download ~31 GB, then check
    python run_local.py check             # re-check the env and weights (no GPU)
    python run_local.py serve             # start; open http://localhost:8998
    python run_local.py serve -- --mixamo-character y_bot   # extra gest-server flags
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import launch_common as lc

ROOT = Path(__file__).resolve().parent
MIN_VRAM_GB = 40   # estimated need ~35 GB: bf16 LM 15.4 + fp32 ARC 12.1 + STT 2 + gestures + runtime


def setup() -> None:
    token = lc.local_hf_token()
    if not lc.llama_tokenizer_present(ROOT) and not token:
        sys.exit(f"{lc.LLAMA_REPO} is gated: accept its license on huggingface.co, "
                 "then `huggingface-cli login` (or set HF_TOKEN) and re-run setup.")
    if token:
        os.environ["HF_TOKEN"] = token
    os.environ["HF_HUB_OFFLINE"] = "0"
    try:
        import hf_transfer  # noqa: F401  (in the requirements; much faster for the big files)
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except ImportError:
        pass
    lc.fetch_weights(ROOT)
    if lc.llama_tokenizer_present(ROOT):
        print(f"{lc.LLAMA_REPO} tokenizer already present", flush=True)
    else:
        lc.fetch_llama_tokenizer(ROOT)
    # Fresh process: the hub reads HF_HUB_OFFLINE once, at first import.
    subprocess.run([sys.executable, __file__, "check"], check=True)


def vram_gb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return max(float(x) for x in out.split()) / 1024
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def serve(extra: list[str], dry_run: bool) -> None:
    cmd = [sys.executable, "-m", "miburi.gest-server", *lc.server_args(ROOT), *extra]
    env = lc.server_env(ROOT, ROOT)
    print("starting:", shlex.join(cmd), flush=True)
    if dry_run:
        return
    vram = vram_gb()
    if vram is None:
        print("warning: nvidia-smi not found; an NVIDIA GPU is required", flush=True)
    elif vram < MIN_VRAM_GB:
        print(f"warning: {vram:.0f} GB of VRAM; this setup needs about {MIN_VRAM_GB} GB "
              "and will likely run out of memory", flush=True)
    print(f"Once loaded: dashboard http://localhost:{lc.AUDIO_PORT}/ , "
          f"avatar http://localhost:{lc.VISER_PORT}  (Ctrl-C stops)", flush=True)
    os.chdir(ROOT)   # the server resolves assets_dep/ and experiments/ against its cwd
    os.execvpe(cmd[0], cmd, env)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="download the weights, then check")
    sub.add_parser("check", help="check the environment and weights (no GPU needed)")
    s = sub.add_parser("serve", help="start the server")
    s.add_argument("--dry-run", action="store_true", help="print the command and exit")
    s.add_argument("extra", nargs=argparse.REMAINDER, help="extra gest-server flags, after --")
    a = p.parse_args()
    if a.cmd == "setup":
        setup()
    elif a.cmd == "check":
        lc.check(ROOT, ROOT)
    else:
        serve([x for x in a.extra if x != "--"], a.dry_run)


if __name__ == "__main__":
    main()
