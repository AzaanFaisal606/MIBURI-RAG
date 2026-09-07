# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Runs the ASR on its own thread so it cannot stall the audio loop.

`LocalSpeechToText.send_audio` is declared async but its body is synchronous
torch work, so awaiting it from the server's event loop blocks every other
coroutine -- including the 80 ms audio frame loop, which already spends ~46 ms.
Measured on this machine the ASR runs at ~1.2x realtime on CPU, meaning a 4 s
utterance costs ~3.3 s of compute; inline, that is fatal.

So the ASR gets a dedicated thread with its own event loop. Audio is handed over
without blocking, transcribed words come back through a thread-safe queue, and
the ASR is free to lag slightly behind the conversation -- which is fine, since
the transcript only has to exist by the time <ret> fires.
"""

import asyncio
import queue
import threading
import typing as tp

import numpy as np

from ..client_utils import log


class STTWorker:
    """Owns the ASR, its thread, and its event loop."""

    def __init__(self, stt, num_threads: int = 6, max_pending_chunks: int = 32):
        self.stt = stt
        # Oversubscribing hurts: measured 1.22x realtime at 6 threads versus
        # 0.47x at 12, because the ASR competes with the server's own threads.
        self.num_threads = num_threads
        self._audio_in: queue.Queue = queue.Queue(maxsize=max_pending_chunks)
        self._words_out: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()
        self.n_dropped = 0
        self.n_words = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="stt", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import torch
        torch.set_num_threads(self.num_threads)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as exc:
            log("error", f"stt worker died: {exc!r}")
        finally:
            self._loop.close()

    async def _main(self) -> None:
        await self.stt.start_up()
        log("info", f"stt worker running ({self.num_threads} torch threads)")

        async def feed():
            while not self._stop.is_set():
                try:
                    chunk = self._audio_in.get(timeout=0.1)
                except queue.Empty:
                    await asyncio.sleep(0)
                    continue
                if chunk is None:
                    return
                try:
                    await self.stt.send_audio(chunk)
                except Exception as exc:
                    log("error", f"stt send_audio failed: {exc!r}")

        async def drain():
            try:
                async for msg in self.stt:
                    text = getattr(msg, "text", None)
                    if text:
                        self.n_words += 1
                        self._words_out.put(text)
            except Exception as exc:
                log("error", f"stt iterator failed: {exc!r}")

        await asyncio.gather(feed(), drain())

    def send_audio(self, pcm: np.ndarray) -> None:
        """Hand audio to the ASR. Never blocks; drops when the queue is full.

        Dropping is the right failure mode: a backlog would make the transcript
        progressively staler until it describes something the user said minutes
        ago, which is worse for query building than a gap.
        """
        try:
            self._audio_in.put_nowait(pcm)
        except queue.Full:
            self.n_dropped += 1
            if self.n_dropped % 50 == 1:
                log("warning", f"stt input queue full, dropped {self.n_dropped} chunks "
                               f"(ASR is not keeping up)")

    def poll_words(self) -> list[str]:
        """Collect whatever has been transcribed since the last call."""
        out = []
        while True:
            try:
                out.append(self._words_out.get_nowait())
            except queue.Empty:
                return out

    def stop(self) -> None:
        self._stop.set()
        try:
            self._audio_in.put_nowait(None)
        except queue.Full:
            pass
