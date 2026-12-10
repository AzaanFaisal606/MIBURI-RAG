// ASR box: the user's words as the streaming ASR hears them, with the words
// that became each retrieval query highlighted and a tag per <ret>.
// Events come from /api/asr; the Moshi bundle is never touched, so the panel is
// mounted next to its .player-text from outside and re-mounted if React
// re-renders that subtree.
(function () {
  "use strict";

  var panel = document.createElement("div");
  panel.className = "asr-panel scrollbar";

  var head = document.createElement("div");
  head.className = "asr-head";
  var dot = document.createElement("span");
  dot.className = "asr-dot";
  dot.title = "disconnected";
  var title = document.createElement("span");
  title.textContent = "ASR — what the user said";
  var legend = document.createElement("span");
  legend.className = "asr-legend";
  var sample = document.createElement("span");
  sample.className = "asr-w asr-q";
  sample.textContent = "highlighted";
  legend.appendChild(sample);
  legend.appendChild(document.createTextNode(" = sent as the query"));
  head.appendChild(dot);
  head.appendChild(title);
  head.appendChild(legend);

  var notice = document.createElement("div");
  notice.className = "asr-notice";
  notice.hidden = true;
  notice.textContent = "ASR disabled — retrieval queries will be empty";

  var body = document.createElement("div");
  body.className = "asr-body";

  panel.appendChild(head);
  panel.appendChild(notice);
  panel.appendChild(body);

  var words = {};   // word id -> span
  var tags = {};    // <ret> n -> tag of a fired retrieval

  function clear() {
    body.textContent = "";
    words = {};
    tags = {};
  }

  function nearBottom() {
    return body.scrollHeight - body.scrollTop - body.clientHeight < 40;
  }

  // Inserts after the span of word `id`, past any tags already sitting there,
  // so tags at one position keep their arrival order.
  function insertAfterWord(id, node) {
    var anchor = id === null || id === undefined ? null : words[id];
    if (!anchor) {
      body.appendChild(node);
      return;
    }
    var ref = anchor;
    while (ref.nextSibling && ref.nextSibling.classList &&
           ref.nextSibling.classList.contains("asr-tag")) {
      ref = ref.nextSibling;
    }
    body.insertBefore(node, ref.nextSibling);
  }

  function makeTag(cls, text) {
    var tag = document.createElement("span");
    tag.className = "asr-tag " + cls;
    tag.textContent = text;
    return tag;
  }

  function onWord(ev) {
    var span = document.createElement("span");
    span.className = "asr-w";
    span.dataset.id = ev.id;
    span.textContent = ev.text;
    words[ev.id] = span;
    body.appendChild(span);
  }

  function onFired(ev) {
    var old = body.querySelectorAll(".asr-w.asr-q");
    for (var i = 0; i < old.length; i++) {
      old[i].classList.remove("asr-q");
      old[i].classList.add("asr-q-old");
    }
    if (ev.start !== null && ev.end !== null) {
      for (var id = ev.start; id <= ev.end; id++) {
        var w = words[id];
        if (w) {
          w.classList.remove("asr-q-old");
          w.classList.add("asr-q");
        }
      }
    }
    var tag = makeTag("searching", "⟨ret⟩ #" + ev.n + " searching…");
    tag.title = ev.query || "";
    tags[ev.n] = tag;
    insertAfterWord(ev.end, tag);
  }

  function onDone(ev) {
    var tag = tags[ev.n];
    if (!tag) return;
    if (ev.status === "injected") {
      tag.className = "asr-tag injected";
      tag.textContent = "⟨ret⟩ #" + ev.n + " injected";
    } else {
      tag.className = "asr-tag empty";
      tag.textContent = "⟨ret⟩ #" + ev.n + " no result";
    }
  }

  function handle(ev) {
    var stick = nearBottom();
    switch (ev.type) {
      case "hello": notice.hidden = !!ev.asr; break;
      case "reset": clear(); break;
      case "word": onWord(ev); break;
      case "ret": if (ev.status === "fired") onFired(ev); break;
      case "ret_done": onDone(ev); break;
      default: return;
    }
    if (stick) body.scrollTop = body.scrollHeight;
  }

  var delay = 1000;
  function connect() {
    var proto = location.protocol === "https:" ? "wss" : "ws";
    var ws = new WebSocket(proto + "://" + location.host + "/api/asr");
    ws.onopen = function () {
      delay = 1000;
      // The server replays the current call after its hello.
      clear();
      dot.classList.add("on");
      dot.title = "connected";
    };
    ws.onmessage = function (msg) {
      var ev;
      try { ev = JSON.parse(msg.data); } catch (e) { return; }
      handle(ev);
    };
    ws.onclose = function () {
      dot.classList.remove("on");
      dot.title = "disconnected";
      setTimeout(connect, delay);
      delay = Math.min(delay * 2, 5000);
    };
  }

  // React renders .player-text only once the conversation view is up, and may
  // re-render it; this keeps the panel next to whichever one is current.
  function mount() {
    if (panel.isConnected) return;
    var target = document.querySelector(".player-text");
    if (target) target.insertAdjacentElement("afterend", panel);
  }

  function start() {
    mount();
    new MutationObserver(mount).observe(document.body, { childList: true, subtree: true });
    connect();
  }

  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start);
})();
