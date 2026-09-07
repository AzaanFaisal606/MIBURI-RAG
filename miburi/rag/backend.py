# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Retrieval backends: text in, text out.

A backend knows nothing about Moshi, audio, or gestures, and MoshiRAG knows
nothing about how a backend finds its text. That seam is the whole point of
Kyutai's front-end/back-end split, so swapping BM25 for an embedder, a search
API or an LLM is a backend swap and nothing else.

Selected by the MIBURI_RAG_BACKEND environment variable:

    (unset)                     NullBackend -- log the request, retrieve nothing
    python:my.module:my_func    import the callable, call it with the query
    cmd:/path/to/script         run the script, query on stdin, reference on stdout

A python backend is any callable taking `str` and returning `str` or `None`.
"""

import importlib
import os
import subprocess
import typing as tp

from ..client_utils import log


class RetrievalBackend(tp.Protocol):
    """Anything that turns a conversation query into reference text."""

    def retrieve(self, query: str) -> str | None:
        """Return reference text for `query`, or None if nothing is relevant.

        Called off the audio thread, so blocking is acceptable -- but the model
        degrades past roughly 3 seconds of retrieval delay, so slow backends
        cost conversational quality even though they cannot stall the stream.
        """
        ...


class NullBackend:
    """Retrieves nothing. Used to observe when and how often <ret> fires."""

    name = "null"

    def retrieve(self, query: str) -> str | None:
        return None


class CallableBackend:
    """Wraps a plain Python callable, `str -> str | None`."""

    def __init__(self, func: tp.Callable[[str], str | None], name: str):
        self._func = func
        self.name = name

    def retrieve(self, query: str) -> str | None:
        return self._func(query)


class CommandBackend:
    """Runs an external program: query on stdin, reference text on stdout.

    Lets a backend be written in any language, or be a shell one-liner, without
    it having to import anything from this project.
    """

    def __init__(self, command: str, timeout: float = 10.0):
        self.command = command
        self.timeout = timeout
        self.name = f"cmd:{command}"

    def retrieve(self, query: str) -> str | None:
        try:
            proc = subprocess.run(
                self.command, shell=True, input=query, capture_output=True,
                text=True, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            log("warning", f"retrieval backend timed out after {self.timeout}s")
            return None
        if proc.returncode != 0:
            log("warning", f"retrieval backend exited {proc.returncode}: {proc.stderr[:200]}")
            return None
        out = proc.stdout.strip()
        return out or None


def load_backend(spec: str | None = None) -> RetrievalBackend:
    """Build the backend named by `spec`, defaulting to MIBURI_RAG_BACKEND."""
    if spec is None:
        spec = os.environ.get("MIBURI_RAG_BACKEND", "").strip()

    if not spec or spec == "null":
        log("info", "retrieval backend: null (no retrieval, <ret> is only logged)")
        return NullBackend()

    if spec.startswith("python:"):
        target = spec[len("python:"):]
        module_name, _, attr = target.partition(":")
        if not attr:
            raise ValueError(
                f"MIBURI_RAG_BACKEND={spec!r}: expected 'python:module:callable'")
        module = importlib.import_module(module_name)
        func = getattr(module, attr)
        if not callable(func):
            raise TypeError(f"{target} is not callable")
        log("info", f"retrieval backend: python {target}")
        return CallableBackend(func, name=target)

    if spec.startswith("cmd:"):
        command = spec[len("cmd:"):]
        log("info", f"retrieval backend: command {command!r}")
        return CommandBackend(command)

    raise ValueError(
        f"MIBURI_RAG_BACKEND={spec!r}: expected 'null', 'python:module:callable' "
        f"or 'cmd:...'")
