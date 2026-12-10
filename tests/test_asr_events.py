"""Check of the ASR box's event path: RetrievalManager -> AsrEventBus -> /api/asr.

No weights, no GPU; runs in a few seconds.

  python tests/test_asr_events.py
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import torch

RAG = Path(__file__).resolve().parents[1]   # this repo
sys.path.insert(0, str(RAG))

from miburi.rag.manager import RetrievalManager  # noqa: E402
from miburi.rag.asr_panel import AsrEventBus, make_asr_ws_handler, asr_panel_head  # noqa: E402

RET = 4


class Backend:
    def __init__(self, out="Maya Lopez is the CEO."):
        self.out = out

    def retrieve(self, query):
        return self.out


def encoder(text):
    return torch.zeros(1, 3, 8)


def wait_poll(manager, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if manager._pending is None or manager._pending.done():
            return manager.poll()
        time.sleep(0.01)
    raise AssertionError("retrieval never finished")


def check(cond, what):
    if not cond:
        raise AssertionError(what)


def test_manager_events():
    events = []
    m = RetrievalManager(Backend(), RET, encoder=encoder, cooldown_s=60,
                         query_delay_s=0.2, on_event=events.append)
    for w in ["who ", "is ", "the ", "CEO "]:
        m.note_text(w)
    words = [e for e in events if e["type"] == "word"]
    check([e["id"] for e in words] == [0, 1, 2, 3], f"word ids not sequential: {words}")

    check(not m.maybe_trigger(7), "non-<ret> token started a retrieval")
    check(m.maybe_trigger(RET), "<ret> was not accepted")
    # Nothing is searched yet: the ASR is still catching up on the question.
    check(events[-1]["type"] == "word", f"query taken before the delay: {events[-1]}")
    for w in ["of ", "Bluebird "]:
        m.note_text(w)
    n_before = len(events)
    check(not m.maybe_trigger(RET), "second <ret> accepted while one was waiting")
    check(m.poll() is None, "poll returned a reference before the delay")
    check(len(events) == n_before, f"ignored <ret> or early poll emitted: {events[n_before:]}")

    time.sleep(0.25)
    check(m.poll() is None, "reference arrived without retrieval running")
    fired = events[-1]
    check(fired["type"] == "ret" and fired["status"] == "fired" and fired["n"] == 1, fired)
    check(fired["query"] == "who is the CEO of Bluebird", fired)
    check(m.context == "", f"query words offered again: {m.context!r}")
    check((fired["start"], fired["end"]) == (0, 5), fired)

    ref = wait_poll(m)
    check(ref is not None, "no reference")
    check(events[-1] == {"type": "ret_done", "n": 1, "status": "injected"}, events[-1])

    n_before = len(events)
    check(not m.maybe_trigger(RET), "<ret> accepted within cooldown")
    check(len(events) == n_before, "ignored <ret> emitted an event")

    m.reset()
    check(events[-1] == {"type": "reset"}, events[-1])
    # Accepted, but with no words by the time the delay is up it is dropped.
    m.cooldown_s = 0
    check(m.maybe_trigger(RET), "<ret> after reset was not accepted")
    time.sleep(0.25)
    check(m.poll() is None and events[-1] == {"type": "reset"}, events[-1])
    check(m._pending is None and m._armed is None, "empty query left state behind")
    m.note_text("again ")
    check(events[-1] == {"type": "word", "id": 0, "text": "again "}, events[-1])
    m.close()


def test_current_question_only():
    """The query is the latest question: after the last query and the last pause."""
    events = []
    m = RetrievalManager(Backend(), RET, encoder=None, cooldown_s=0, query_delay_s=0,
                         pause_s=1.5, on_event=events.append)

    def say(text, t):
        for k, w in enumerate(text.split()):
            m.note_text(w + " ", at=t + 0.2 * k)

    def fire():
        n = len(events)
        check(m.maybe_trigger(RET), "<ret> was not accepted")
        wait_poll(m)
        fired = [e for e in events[n:] if e["type"] == "ret"]
        return fired[0] if fired else None

    # Words before a long pause are not part of the question.
    say("hello there how are you", 0.0)
    say("who is the CEO of Bluebird Bikes?", 5.0)
    first = fire()
    check(first["query"] == "who is the CEO of Bluebird Bikes?", first)
    check((first["start"], first["end"]) == (5, 11), first)

    # No pause in between (e.g. Moshi's voice echoed into the mic): the
    # previous query still marks where the new question starts.
    say("and how much is the Sparrow?", 6.6)
    second = fire()
    check(second["query"] == "and how much is the Sparrow?", second)
    check(second["start"] == 12, second)

    # Nothing new since the last query: dropped, no search, no event.
    check(fire() is None, "re-ran a query with no new words")
    check(m._pending is None, "a search started with no new words")

    # A hesitation shorter than the pause stays inside the question.
    say("what is the", 20.0)
    say("discount code?", 21.0)
    third = fire()
    check(third["query"] == "what is the discount code?", third)
    m.close()


def test_empty_result():
    events = []
    m = RetrievalManager(Backend(out=""), RET, encoder=encoder, query_delay_s=0,
                         on_event=events.append)
    m.note_text("hello ")
    check(m.maybe_trigger(RET), "<ret> did not fire")
    check(wait_poll(m) is None, "empty backend produced a reference")
    check(events[-1] == {"type": "ret_done", "n": 1, "status": "empty"}, events[-1])
    m.close()


def test_long_context_range():
    words = ["alpha ", "bravo ", "charlie ", "delta ", "echo ", "foxtrot "]
    # 22 chars ends inside "charlie " ("ie "), which counts; 20 keeps only
    # its trailing space, which `context` strips, so it does not.
    for chars, start, query in [(22, 2, "ie delta echo foxtrot"),
                                (20, 3, "delta echo foxtrot")]:
        events = []
        m = RetrievalManager(Backend(), RET, encoder=None, context_chars=chars,
                             query_delay_s=0, on_event=events.append)
        for w in words:
            m.note_text(w)
        check(m.maybe_trigger(RET), "<ret> did not fire")
        fired = events[-1]
        check(fired["query"] == query, fired)
        check((fired["start"], fired["end"]) == (start, 5), fired)
        joined = "".join(words[fired["start"]:fired["end"] + 1])
        check(query in joined, f"{query!r} not in {joined!r}")
        m.close()


def test_listener_raises():
    def bad(_):
        raise RuntimeError("listener broke")

    m = RetrievalManager(Backend(), RET, encoder=None, query_delay_s=0, on_event=bad)
    m.note_text("hi ")
    check(m.maybe_trigger(RET), "a raising listener broke maybe_trigger")
    wait_poll(m)
    m.reset()
    m.close()


def test_bus():
    async def run():
        bus = AsrEventBus(history=10, queue_size=2)
        bus.asr_enabled = True
        bus.publish({"type": "word", "id": 0, "text": "old "})
        bus.publish({"type": "reset"})
        bus.publish({"type": "word", "id": 0, "text": "hi "})
        q = bus.subscribe()
        got = [q.get_nowait() for _ in range(q.qsize())]
        check(got == [{"type": "hello", "asr": True}, {"type": "reset"},
                      {"type": "word", "id": 0, "text": "hi "}], got)

        # Nobody reads q: it fills, gets dropped, and publish never raises.
        for i in range(10):
            bus.publish({"type": "word", "id": i + 1, "text": "x "})
        check(q in bus.dropped and q not in bus._subscribers, "full subscriber not dropped")
        bus.unsubscribe(q)
        check(q not in bus.dropped, "unsubscribe left the queue behind")

    asyncio.run(run())


def test_ws_handler():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def run():
        bus = AsrEventBus()
        bus.publish({"type": "word", "id": 0, "text": "who "})
        app = web.Application()
        app.router.add_get("/api/asr", make_asr_ws_handler(bus))
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/api/asr")
            first = json.loads((await ws.receive(timeout=5)).data)
            check(first == {"type": "hello", "asr": False}, first)
            replay = json.loads((await ws.receive(timeout=5)).data)
            check(replay == {"type": "word", "id": 0, "text": "who "}, replay)
            live = {"type": "ret", "n": 1, "status": "fired", "start": 0, "end": 0, "query": "who"}
            bus.publish(live)
            got = json.loads((await ws.receive(timeout=5)).data)
            check(got == live, got)
            await ws.close()
            # The handler notices the close and unsubscribes.
            for _ in range(100):
                if not bus._subscribers:
                    break
                await asyncio.sleep(0.01)
            check(not bus._subscribers, "closed page still subscribed")

    asyncio.run(run())


def test_head():
    head = asr_panel_head()
    check(head.startswith("<style>") and head.endswith("</script>"), "bad head markup")
    check(head.count("</script>") == 1, "a '</script>' inside the JS would end the tag early")


def main() -> int:
    tests = [test_manager_events, test_current_question_only, test_empty_result,
             test_long_context_range,
             test_listener_raises, test_bus, test_ws_handler, test_head]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK   {t.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc!r}")
    print("OK" if not failed else f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
