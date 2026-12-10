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
        query_delay_s: float = 0.8,
        pause_s: float = 1.5,
        on_event: tp.Callable[[dict], None] | None = None,
    ):
        self.backend = backend
        # Turns reference text into the tensor the LM consumes. Runs on the
        # worker thread with retrieval, because the ARC encoder costs ~730 ms on
        # CPU -- nine frames' worth of the 80 ms audio budget.
        self.encoder = encoder
        self.rag_token_id = rag_token_id
        # Upper bound on the query, in characters of recent transcript.
        self.context_chars = context_chars
        # The query is the current question only: words after the previous
        # query, and after the last gap of `pause_s` with no words. Run 1's
        # plain 400-char tail made a second question carry the first along,
        # so BM25 fetched the first answer again. 1.5 s is longer than a
        # hesitation mid-question and shorter than Moshi answering in between.
        self.pause_s = pause_s
        # A retrieval trigger often shows up as a short burst of <ret> tokens;
        # without a floor between requests the backend gets hammered.
        self.cooldown_s = cooldown_s
        # Moshi emits <ret> about when the question ends, but the ASR writes each
        # word down ~0.5 s after hearing it, so a snapshot taken at <ret> misses
        # the last words (4 of 5 Run 1 queries were cut short). The query is
        # taken this long after <ret> instead, as upstream MoshiRAG does
        # (`--stt-wait-time`); Moshi keeps talking meanwhile. 0.5 s still
        # dropped the last word on Modal; every extra second is one more that
        # Moshi answers without the reference, so keep it short.
        self.query_delay_s = query_delay_s
        # Told about every word, <ret> and outcome, so the UI can show which
        # words became the query. Called on the caller's thread, never from the
        # worker, so a listener can touch event-loop state without locking.
        self.on_event = on_event
        self._event_error_logged = False

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag")
        self._pending: Future | None = None
        self._pending_n = 0
        # An accepted <ret> waiting out `query_delay_s`: (when, trigger number).
        self._armed: tuple[float, int] | None = None
        self._last_request_at = 0.0
        # (word id, piece, arrival time): the ids let a listener map the query
        # back onto the words it already showed. Arrival times carry the ASR's
        # constant lag, so the gaps between them are the speaker's pauses.
        self._context: list[tuple[int, str, float]] = []
        self._next_word_id = 0
        # First word id the next query may use: the one after the last query.
        self._query_from_id = 0

        # Observability: the point of step one is finding out whether <ret>
        # fires at all in real conversation, and how often.
        self.n_triggers = 0
        self.n_suppressed = 0
        self.n_results = 0
        self.n_empty = 0

    def note_text(self, piece: str, at: float | None = None) -> None:
        """Feed a transcribed word of the user's; `at` is its arrival time."""
        if not piece:
            return
        word_id = self._next_word_id
        self._next_word_id += 1
        self._context.append((word_id, piece, time.time() if at is None else at))
        # Keep the tail only; this is a query, not a transcript.
        total = sum(len(p) for _, p, _ in self._context)
        while total > self.context_chars * 2 and len(self._context) > 1:
            total -= len(self._context.pop(0)[1])
        self._emit({"type": "word", "id": word_id, "text": piece})

    def _question_words(self) -> list[tuple[int, str, float]]:
        """The current question: words after the last query and the last pause."""
        words = [w for w in self._context if w[0] >= self._query_from_id]
        start = 0
        for k in range(1, len(words)):
            if words[k][2] - words[k - 1][2] >= self.pause_s:
                start = k
        return words[start:]

    @property
    def context(self) -> str:
        """The query a snapshot would take now."""
        words = self._question_words()
        return "".join(p for _, p, _ in words)[-self.context_chars:].strip()

    def _query_word_range(self) -> tuple[int | None, int | None]:
        """Ids of the first and last word with characters in `context`.

        Mirrors the slice-then-strip in `context`: a word cut by the slice
        counts if any non-blank part of it survives.
        """
        start = end = None
        remaining = self.context_chars
        for word_id, piece, _ in reversed(self._question_words()):
            if remaining <= 0:
                break
            kept = piece[-remaining:]
            remaining -= len(piece)
            if kept.strip():
                start = word_id
                if end is None:
                    end = word_id
        return start, end

    def _emit(self, event: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception as exc:  # a broken listener must never break retrieval
            if not self._event_error_logged:
                self._event_error_logged = True
                log("error", f"rag event listener raised: {exc!r}")

    def is_rag_token(self, text_token: int) -> bool:
        return self.rag_token_id is not None and text_token == self.rag_token_id

    def maybe_trigger(self, text_token: int) -> bool:
        """Handle one text token. Returns True if a <ret> was accepted.

        An accepted <ret> does not search yet: `poll` takes the query and
        starts the retrieval once `query_delay_s` has passed.
        """
        if not self.is_rag_token(text_token):
            return False

        self.n_triggers += 1
        now = time.time()

        if self._armed is not None or (self._pending is not None and not self._pending.done()):
            self.n_suppressed += 1
            log("info", f"<ret> #{self.n_triggers} ignored: retrieval already in flight")
            return False
        if now - self._last_request_at < self.cooldown_s:
            self.n_suppressed += 1
            log("info", f"<ret> #{self.n_triggers} ignored: within {self.cooldown_s}s cooldown")
            return False

        self._last_request_at = now
        self._armed = (now, self.n_triggers)
        if self.query_delay_s > 0:
            log("info", f"<ret> #{self.n_triggers} accepted; query in {self.query_delay_s}s")
        else:
            self._start_retrieval()
        return True

    def _start_retrieval(self) -> None:
        """Snapshot the query for the armed <ret> and hand it to the worker."""
        _, n = self._armed
        self._armed = None
        query = self.context
        if not query:
            self.n_suppressed += 1
            log("info", f"<ret> #{n} dropped: no new words since the last query "
                        f"(is the ASR feeding note_text?)")
            return
        log("info", f"<ret> #{n} fired; query={query[-120:]!r}")
        start_id, end_id = self._query_word_range()
        # Words heard after the snapshot belong to the next question.
        self._query_from_id = self._next_word_id
        self._emit({"type": "ret", "n": n, "status": "fired",
                    "start": start_id, "end": end_id, "query": query})

        started = time.time()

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
        self._pending_n = n

    def poll(self):
        """Return the encoded reference if a retrieval has finished, else None.

        Called once per audio frame; it also starts a retrieval whose
        `query_delay_s` is up.
        """
        if self._armed is not None and time.time() - self._armed[0] >= self.query_delay_s:
            self._start_retrieval()
        if self._pending is None or not self._pending.done():
            return None
        future, self._pending = self._pending, None
        try:
            result = future.result()
        except Exception as exc:
            log("error", f"retrieval future failed: {exc!r}")
            self._emit({"type": "ret_done", "n": self._pending_n, "status": "empty"})
            return None
        # `result` is a tensor once an encoder is configured, and a tensor with
        # more than one element has no truth value -- testing it raises and, from
        # inside the audio loop, drops the connection.
        if result is None:
            self.n_empty += 1
        else:
            self.n_results += 1
        # The caller injects a non-None result straight after this returns.
        self._emit({"type": "ret_done", "n": self._pending_n,
                    "status": "empty" if result is None else "injected"})
        return result

    def reset(self) -> None:
        """Clear per-session state. Counters are kept across sessions."""
        self._context.clear()
        self._next_word_id = 0
        self._query_from_id = 0
        self._pending = None
        self._armed = None
        self._last_request_at = 0.0
        self._emit({"type": "reset"})

    def stats(self) -> str:
        return (f"<ret> triggers={self.n_triggers} suppressed={self.n_suppressed} "
                f"results={self.n_results} empty={self.n_empty}")

    def close(self) -> None:
        self._pool.shutdown(wait=False)
