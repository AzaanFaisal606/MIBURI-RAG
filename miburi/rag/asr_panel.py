"""The ASR box under Moshi's transcript: what the user said, and what was queried.

`RetrievalManager` reports words, <ret> tokens and their outcomes through its
`on_event` hook; `AsrEventBus` fans them out to every open page over
`/api/asr`. That is a WebSocket of its own because the bundled Moshi frontend
throws on any message kind it does not know, so nothing new can ride on
`/api/chat`. The page side (`static/asr_panel.{css,js}`) is injected into the
served HTML, since the bundle itself is minified upstream code.
"""

import asyncio
import collections
import contextlib
import functools
import json
from pathlib import Path

from aiohttp import web

from ..client_utils import log

STATIC = Path(__file__).resolve().parent / "static"


class AsrEventBus:
    """Keeps the current call's events and pushes new ones to subscribers.

    `publish` is called from the audio loop, so it never waits: a subscriber
    whose queue is full is dropped rather than awaited. Call it from the
    event-loop thread only -- asyncio queues are not thread-safe.
    """

    def __init__(self, history: int = 2000, queue_size: int = 1000):
        # Replayed to a page that connects mid-call, so a reload keeps the call.
        self._history: collections.deque[dict] = collections.deque(maxlen=history)
        self._queue_size = queue_size
        self._subscribers: set[asyncio.Queue] = set()
        # Subscribers dropped for falling behind; their handler closes them.
        self.dropped: set[asyncio.Queue] = set()
        self.asr_enabled = False

    def publish(self, event: dict) -> None:
        if event.get("type") == "reset":
            self._history.clear()
        self._history.append(event)
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                self._subscribers.discard(q)
                self.dropped.add(q)
                log("warning", "asr panel subscriber fell behind; dropping it")

    def subscribe(self) -> asyncio.Queue:
        # Room for the replay on top of the live limit, so a long call's
        # history cannot get a fresh page dropped before it reads anything.
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size + len(self._history) + 1)
        q.put_nowait({"type": "hello", "asr": self.asr_enabled})
        for event in self._history:
            q.put_nowait(event)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)
        self.dropped.discard(q)


def make_asr_ws_handler(bus: AsrEventBus):
    async def handle_asr(request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        q = bus.subscribe()

        async def reader():
            # Only here to notice the page going away while no events flow.
            async for _ in ws:
                pass

        async def writer():
            while True:
                event = await q.get()
                await ws.send_str(json.dumps(event))
                # Drain what is already queued before checking the drop flag,
                # so a dropped page still gets everything it was sent.
                if q.empty() and q in bus.dropped:
                    return

        tasks = [asyncio.create_task(reader()), asyncio.create_task(writer())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            for t in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
            bus.unsubscribe(q)
            await ws.close()
        return ws

    return handle_asr


@functools.cache
def asr_panel_head() -> str:
    css = (STATIC / "asr_panel.css").read_text()
    js = (STATIC / "asr_panel.js").read_text()
    return f"<style>{css}</style><script>{js}</script>"
