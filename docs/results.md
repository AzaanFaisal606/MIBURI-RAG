# Results

## Run 1 — first proper run (2026-11-26)

Modal, one RTX PRO 6000, every model at its released precision. 5 calls:
3 with a real mic (2 on the audio-only page, 1 on the dashboard with the
avatar) and 2 with a synthetic test voice.

### What worked

- **Retrieval: 5 of 5.** Every time the model decided it needed a fact, it
  looked it up, got the right document back, and answered from it.
- **Speech recognition: 5 of 5.** It transcribed the caller in every call:
  120 words in total, with no audio lost.
- **Timing: everything kept up.** Each 80 ms slice of the conversation
  (hearing, thinking, speaking, retrieval, gestures) took about 55 ms, so we
  ran about 25 ms (30%) under budget. 1,947 of 1,950 slices finished on time.
- **Gestures follow the grounded answers.** The avatar moved about twice as
  much while speaking as while silent, the same before and after retrieval,
  and its hand motion stayed tied to the speech. There was no jump when
  retrieval kicked in. The gesture model was never trained on retrieval, but
  it only follows what the voice says, so it didn't need to be.

### Questions and answers

| # | Call | Question (as the ASR heard it) | Model's answer | Document says |
|---|---|---|---|---|
| 1 | mic, audio only | "Who was the CD, though, of Bluebird Bikes?" | "Bluebird's CEO is Maya Lopez." | "The CEO of Bluebird Bikes is Maya Lopez." |
| 2 | mic, audio only | "…can you tell me who the CEO of Bluebird" | "The CEO is Maya Lopez. Bluebird … started as a small company in Portland, Oregon." | "…founded in 2019 in Portland, Oregon. Maya Lopez started the company in her garage." |
| 3 | mic, dashboard | "Can you tell me who the CEO of Blue" | "Maya Lopez founded Bluebird Bikes in twenty-nineteen in Portland, Oregon. She's the current CEO." | "…founded in 2019 in Portland, Oregon." |
| 4 | test voice | "…Who is the CEO of" | "Bluebird Bikes is a small electric bike company. Maya Lopez founded it in twenty-nineteen, and they have forty-two employees." | "…a small company that makes electric bicycles." "Bluebird Bikes has 42 employees." |
| 5 | test voice | "…Who is the CEO of" | "Maya Lopez founded Bluebird Bikes in two thousand nineteen and is currently the CEO. They're known for their bright orange color." | "The brand colour of Bluebird Bikes is bright orange." |

Every fact in the answers above is invented and exists only in the test
documents, so the model can only have got them through retrieval.

### Issues

- **The question gets cut off.** The search runs the moment the model decides
  to look something up, which is usually before the caller has finished
  speaking. In 4 of 5 calls the question was cut short ("…CEO of Blue",
  "Who is the CEO of"). It still worked because the test documents are tiny
  and only one mentions a CEO. With real company documents it would fetch the
  wrong page. Fix: wait about 0.5 s for the transcript to catch up before
  searching, as upstream MoshiRAG does. *Since done: the query is now taken
  0.8 s after `<ret>` (`query_delay_s` in `miburi/rag/manager.py`); 0.5 s
  still missed the last word on Modal. Run 2 below.*

## Run 2 — query delay, current-question query, ASR box (2026-12-10)

Same Modal setup, branch `UI-Edit`. Changed since Run 1: the query is taken
0.8 s after `<ret>` and holds only the current question (`miburi/rag/manager.py`),
and the Moshi page has an ASR box under its transcript. 5 calls with a real
mic, the same two questions in each: 10 lookups.

### What worked

- **Queries: 10 of 10 were the question just asked.** No greeting, no earlier
  question carried along (Run 1's query was the last 400 characters, so a
  second question dragged the first one with it). 8 were word-perfect; 2 lost
  the last word ("…how much the Sparrow cost", "…how much the Sparrow Bike")
  and still found the right document.
- **Retrieval: 10 of 10 injected**, the right document every time, search in
  1–170 ms.
- **Speech recognition: English throughout** (an earlier session that day, with a 0.5 s
  delay, wrote a whole question in French). 186 words, no audio lost.
- **Timing:** 2,978 slices, 60 ms on average, 3 over 80 ms.
- **ASR box:** showed the words, the query highlighted, and each `<ret>` going
  from "searching" to "injected".

### Questions and answers

| # | Query (as sent) | Model's answer | Right? |
|---|---|---|---|
| 1, 3, 5, 7, 9 | "Can you tell me who the CEO of Bluebird Bikes is?" | Maya Lopez, every time (founded 2019, Portland) | 5 of 5 |
| 2 | "Can you tell me how much the Sparrow costs?" | "twenty-two dollars… one thousand dollars" | no |
| 4 | "How much does the Sparrow Bike cost?" | "fifty-five dollars" | no |
| 6 | "Can you tell me how much the Sparrow cost" | "one-thousand-two-hundred dollars. It's a city e-bike for commuters." | yes |
| 8 | "Can you tell me how much the Sparrow Bike" | "one thousand two dollars… one thousand two hundred dollars. The Falcon is two thousand four hundred" (and the Robin "six hundred": it is 450) | partly |
| 10 | "Can you tell me how much the Sparrow Bike costs?" | "one thousand dollars… two thousand dollars" | no |

The document says: "The Sparrow costs 1,200 dollars."

### Issues

- **Numbers come out wrong.** The right document reached the model in all 5
  price lookups, yet it said 1,200 dollars cleanly only once. Names survive
  (Maya Lopez 5 of 5); exact figures do not, and small details get
  embellished ("Bluebird Sports", "scooters", a reworded slogan). Not yet
  known why. Candidates: the ARC-Encoder compresses the passage to 39–71 rows
  and may lose exact digits, or the model starts a number before the
  reference has landed.

## The 80 ms budget

Moshi handles a conversation in slices of 80 ms of audio, which is 12.5 slices per second. Every 80 ms a new slice of your voice arrives, and the system must finish all its work on the previous slice before it does. If it takes longer, it falls behind: the voice starts to stutter and the delay keeps growing.

Think of a bus that leaves every 80 ms. Everything has to be loaded before it goes. We load it in about 55 ms on average, so 25 ms are left over. Only 3 of 1,950 slices missed the bus in this run.

## What happens inside the 55 ms

These steps run one after another for every slice (`miburi/gest-server.py:566` to `:749`):

| Step | Component | What it does |
|---|---|---|
| 1 | Mimi (encoder) | Turns your 80 ms of mic audio into tokens, a compact code the model can read |
| 2 | MoshiRAG (the 7B "brain") | Reads those tokens and decides its next text token and the next 80 ms of its own voice |
| 3 | Mimi (decoder) | Turns Moshi's voice tokens back into sound |
| 4 | Gesture LM | Reads what Moshi is saying and decides how the body should move |
| 5 | 3 gesture codecs | Turn those decisions into poses: upper body and hands, lower body and movement, face |
| 6 | Retrieval check | Two quick checks: "did Moshi ask for a lookup?" and "has a looked-up answer arrived?" |
| 7 | Send | Audio goes to your browser, motion goes to the avatar viewer |

I only measured the total for each slice, not each step on its own.

Some things are deliberately not in the 55 ms. They run on the side so they can't slow the slices down:
- speech recognition (ASR);
- the document search;
- converting the found text into something Moshi can use;
- drawing the avatar.

## What we did right to keep ASR and retrieval in sync

1. **The ASR gets its own lane.** Each piece of your audio is handed to the ASR thread without waiting for it (`miburi/gest-server.py:560`). If the main loop waited for the ASR, every slice would blow far past 80 ms.

2. **The ASR is warmed up before the first call.** At startup it records the GPU steps it will repeat, so it doesn't have to do that mid-call on the GPU it shares with Moshi. A call only starts once the ASR says it's ready. Before this fix, the two collided and the ASR produced no words during calls.

3. **Retrieval works like a drop-off and pick-up.** When Moshi emits its "I need to look this up" token (`<ret>`), the main loop drops off a request (`maybe_trigger`) and keeps going. A worker thread searches the documents and encodes the result. On each later slice the loop asks "is it ready?" (`poll`), which costs almost nothing. In this run, searching took 0–228 ms and encoding 28–225 ms. So the answer arrived a few slices later, while Moshi was already saying "That's a good question!".

4. **The answer is mixed in without restarting the sentence.** The found information is blended into Moshi's input one row per slice (`update_streaming_sum`). Moshi keeps talking and the rest of the sentence becomes grounded, like a colleague slipping you a note mid-sentence.

5. **The search uses your words, not Moshi's.** The query comes from the ASR transcript of what you said. Moshi asks for a lookup before it starts answering, so its own words wouldn't help.

6. **Everything runs on one big GPU at released precision.** The ASR keeps up easily.

## The one weak spot

The search takes a snapshot of the transcript the instant Moshi asks for a lookup. The ASR writes each word down roughly half a second after hearing it, so the end of your question often isn't there yet ("…CEO of Blue"). Waiting about 0.5 s before taking the snapshot, as upstream MoshiRAG does, would fix that. *(Since done, after Run 1: the snapshot is now taken 0.8 s after the lookup request, and Run 2 got the whole question 10 of 10 times.)*
