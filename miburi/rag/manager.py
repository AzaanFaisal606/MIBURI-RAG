# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Runs retrieval off the audio thread and reports what happened.

The audio loop has an 80 ms budget per frame and already spends ~46 ms of it, so
nothing here may block it. Retrieval runs on a worker thread; the caller polls
for a result and injects it whenever it lands, which is exactly the behaviour
MoshiRAG was trained for -- the model keeps talking during the gap and folds the
reference into the later part of its reply.
"""

import time
import typing as tp
from concurrent.futures import Future, ThreadPoolExecutor

from ..client_utils import log
from .backend import RetrievalBackend


class RetrievalManager:
    """Watches the text stream for <ret> and turns it into reference text."""

    def __init__(
        self,
        backend: RetrievalBackend,
        rag_token_id: int | None,
        encoder: tp.Callable[[str], tp.Any] | None = None,
        context_chars: int = 400,
        cooldown_s: float = 2.0,
    ):
        self.backend = backend
        # Turns reference text into the tensor the LM consumes. Runs on the
        # worker thread with retrieval, because the ARC encoder costs ~730 ms on
        # CPU -- nine frames' worth of the 80 ms audio budget.
        self.encoder = encoder
        self.rag_token_id = rag_token_id
        # How much of the recent transcript is handed to the backend as a query.
        self.context_chars = context_chars
        # A retrieval trigger often shows up as a short burst of <ret> tokens;
        # without a floor between requests the backend gets hammered.
        self.cooldown_s = cooldown_s

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag")
        self._pending: Future | None = None
        self._last_request_at = 0.0
        self._context: list[str] = []

        # Observability: the point of step one is finding out whether <ret>
        # fires at all in real conversation, and how often.
        self.n_triggers = 0
        self.n_suppressed = 0
        self.n_results = 0
        self.n_empty = 0

    def note_text(self, piece: str) -> None:
        """Feed a decoded text piece from Moshi's inner monologue."""
        if not piece:
            return
        self._context.append(piece)
        # Keep the tail only; this is a query, not a transcript.
        total = sum(len(p) for p in self._context)
        while total > self.context_chars * 2 and len(self._context) > 1:
            total -= len(self._context.pop(0))

    @property
    def context(self) -> str:
        return "".join(self._context)[-self.context_chars:].strip()

    def is_rag_token(self, text_token: int) -> bool:
        return self.rag_token_id is not None and text_token == self.rag_token_id

    def maybe_trigger(self, text_token: int) -> bool:
        """Handle one text token. Returns True if a retrieval was started."""
        if not self.is_rag_token(text_token):
            return False

        self.n_triggers += 1
        now = time.time()

        if self._pending is not None and not self._pending.done():
            self.n_suppressed += 1
            log("info", f"<ret> #{self.n_triggers} ignored: retrieval already in flight")
            return False
        if now - self._last_request_at < self.cooldown_s:
            self.n_suppressed += 1
            log("info", f"<ret> #{self.n_triggers} ignored: within {self.cooldown_s}s cooldown")
            return False

        query = self.context
        if not query:
            self.n_suppressed += 1
            log("info", f"<ret> #{self.n_triggers} ignored: no query text yet "
                        f"(is the ASR feeding note_text?)")
            return False
        self._last_request_at = now
        log("info", f"<ret> #{self.n_triggers} fired; query={query[-120:]!r}")

        started = now

        def run():
            try:
                out = self.backend.retrieve(query)
            except Exception as exc:  # a bad backend must not kill the session
                log("error", f"retrieval backend raised: {exc!r}")
                return None
            log("info", f"retrieval took {1000 * (time.time() - started):.0f}ms, "
                        f"{'no result' if not out else str(len(out)) + ' chars'}")
            if not out or self.encoder is None:
                return None
            enc_started = time.time()
            try:
                tensor = self.encoder(out)
            except Exception as exc:
                log("error", f"reference encoder raised: {exc!r}")
                return None
            log("info", f"reference encoded in {1000 * (time.time() - enc_started):.0f}ms "
                        f"-> {tuple(tensor.shape)} frames")
            return tensor

        self._pending = self._pool.submit(run)
        return True

    def poll(self):
        """Return the encoded reference if a retrieval has finished, else None."""
        if self._pending is None or not self._pending.done():
            return None
        future, self._pending = self._pending, None
        try:
            result = future.result()
        except Exception as exc:
            log("error", f"retrieval future failed: {exc!r}")
            return None
        # `result` is a tensor once an encoder is configured, and a tensor with
        # more than one element has no truth value -- testing it raises and, from
        # inside the audio loop, drops the connection.
        if result is None:
            self.n_empty += 1
        else:
            self.n_results += 1
        return result

    def reset(self) -> None:
        """Clear per-session state. Counters are kept across sessions."""
        self._context.clear()
        self._pending = None
        self._last_request_at = 0.0

    def stats(self) -> str:
        return (f"<ret> triggers={self.n_triggers} suppressed={self.n_suppressed} "
                f"results={self.n_results} empty={self.n_empty}")

    def close(self) -> None:
        self._pool.shutdown(wait=False)
