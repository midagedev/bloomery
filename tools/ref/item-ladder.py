#!/usr/bin/env python3
"""item-ladder.py: round cache046 F3a, the item ladder against one running bloomery-serve.

One bulk classification item is one chat request: the long system message (the prefix, resent whole each time, the
way a client does today) and a short user message, answered by a json_schema enum of seven letters (a constrained
jump: one prompt call, no decode step). The server reports its own `timings`; this runner only sends the requests,
keeps what the server reports and the client's wall, and prints tables. It times nothing itself: the numbers are
the server's (prompt_ms, cache_ms, predicted_ms) and the client's wall beside them, read under tools/ref/lease-hold.sh
by tools/ref/item-ladder.sh. Standard library only.

  item-ladder.py cells --port P --out DIR --arm S1|S2|S3|S4|S5 [--scale full|smoke] [--cells default|deep-m] [--log SERVER_LOG]
  item-ladder.py report --out DIR
  item-ladder.py selftest

Cells (arm S1: ctx 262144 --parallel 1; S2: ctx 32768 --parallel 1; S3: --parallel 4; S4: --parallel 8): a cell is a
prefix of P cached ids (a synthetic few-shot system message: seven topics, each example a run of one-token words of
one topic and its letter), N items of m rows (the user message: one-token words of one topic, one in five mixed with a
second topic, so the A/A comparison has near-ties), C client threads. The first request of a cell is the cold prefix
(not counted), then warm-up items (not counted, they also calibrate m), then N counted items. A counted item is a
rows-of-record line in rows-<arm>-<cell>.jsonl: the server's prompt_n, cache_n, prompt_ms, cache_ms, predicted_ms,
the constrained counts, and the client's wall; H = wall - (prompt_ms + cache_ms + predicted_ms), what the server
did outside its prompt call plus the client's own work.

`--cells deep-m` (arm S5 only, round cache046 b0) swaps the plan for the item-rows ladder at the deep prefix: m = 256, 13 and 2,048
(and 256 again, the drift) over P = 131,072 cached ids, the prompt cache off: does the depth term ride the rows or the call.
The template's overhead around the system message is calibrated from three requests over a probe of the P8 cell's own size, so a cell's cache_n
is its P (the first sitting's 1,024-token probe read a checkpoint at the template's head, cache_n 13, and every cell read 1,029 ids over).

Exit: 0 it ran (the verdict is in the printed tables), 65 a bad argument, 66 the server answered something that is
not a defect of this runner's (a named refusal, printed), 70 a cell broke its own invariant (cache_n more than 2 off P, a cache_n
that is not constant over the counted items, an item whose prompt_n is more than 2 off the cell's m) or the calibration
read a template overhead outside 1..64 — printed, the cell's rows kept.
"""
import argparse
import bisect
import http.client
import json
import os
import random
import re
import statistics
import sys
import threading
import time

LETTERS = "ABCDEFG"
TOPICS = [
    "food",
    "animals",
    "sports",
    "weather",
    "music",
    "computing",
    "travel",
]
POOL = {
    0: "apple banana cherry grape lemon mango melon olive peach pear plum berry bread cheese butter rice pasta salad soup sugar honey cake pizza noodle bean corn carrot potato onion garlic pepper tomato lettuce cabbage orange coffee tea milk juice egg beef pork chicken shrimp cookie candy chocolate cream sauce spice flour oil vinegar mushroom",
    1: "dog cat horse cow sheep goat pig rabbit mouse tiger lion bear wolf fox deer monkey elephant zebra giraffe camel eagle hawk owl duck goose swan crow sparrow parrot snake lizard frog turtle shark whale dolphin seal crab lobster bee ant spider butterfly beetle insect bird donkey buffalo leopard cheetah squirrel",
    2: "soccer tennis golf rugby hockey baseball basketball cricket boxing swimming running cycling skiing skating surfing rowing archery fencing judo karate marathon sprint goal score team coach referee stadium league match tournament champion medal trophy racket helmet ball bat net pitch court track relay penalty striker goalie",
    3: "rain snow storm wind cloud fog thunder lightning sunny cloudy windy humid dry cold warm hot cool frost hail breeze drizzle flood drought tornado hurricane monsoon climate forecast season spring summer autumn winter temperature pressure rainbow mist shower blizzard heatwave",
    4: "guitar piano violin drum flute trumpet cello harp bass singer song melody rhythm chord album concert band orchestra choir opera jazz rock folk blues tune lyrics note scale tempo harmony symphony sonata studio record vocal chorus verse beat",
    5: "computer laptop server router network cable keyboard monitor printer software hardware program code compiler kernel memory disk driver browser website database query cache thread socket packet protocol encryption password firewall backup update patch script function variable array pointer module",
    6: "ocean river mountain valley desert forest island beach lake canyon glacier volcano harbor bridge tunnel airport station hotel ticket passport luggage tourist journey voyage cruise train flight highway village city capital border continent peninsula coast cliff cave waterfall",
}
FILLER = "the and with over under near then very some many each other about after before while where which also only just such even still every another through between during without against".split()
HEAD = (
    "You label short texts by topic. The topics are A food, B animals, C sports, D weather, E music, F computing, "
    'G travel. Reply with one JSON object {"label": "<letter>"} holding the letter of the text\'s topic.\n\nExamples:\n\n'
)
SEED_ITEMS = 20260925
CPU_COMMS = {"cargo", "rustc", "cc1plus", "nvcc", "cicc", "ptxas", "llama-bench", "generate_ds41"}
CPU_BUSY_PCT = 50.0
OVH_MAX = 64  # the template's tokens before the user message are a few tens; a calibration outside 1..OVH_MAX (0 is the checkpoint grid) did not read the boundary cut
# prompt_ms p50 at cache_n 9,221, ctx 262144, --parallel 1, 100 items a cell: the first sitting's m ladder (cache046 f3a run1-report.txt, 2026-12-07,
# the same binary sha b58356c598fb and card) [measured elsewhere]; the deep cells' per-row depth slope is read against it.
REF_9K = {13: 28.92, 256: 49.36, 2048: 164.12}
# the decision rule on m2048 / 8 at the deep prefix (docs/cards/cache046-segpass.card; the proposal's section 4.6): at or under the first line build for
# deep prefixes, between the lines for P <= 34k only, over the second drop the deep case. The two hypotheses' predicted m2048 [derived, proposal 4.6].
DEEP_LINES = (29.4, 35.0)
DEEP_PRED = {"per row": 235.4, "per call": 173.0}


class Refusal(SystemExit):
    """A named stop: printed, exit code 66 or 70."""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def pct(xs, q):
    """Nearest-rank percentile q (0..100) of xs; None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(-(-q * len(s) // 100)) - 1))
    return s[k]


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


class Server:
    """One loopback server; one persistent connection per calling thread."""

    def __init__(self, port):
        self.port = port
        self.tl = threading.local()

    def conn(self):
        c = getattr(self.tl, "c", None)
        if c is None:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
            self.tl.c = c
        return c

    def raw(self, method, path, body=None):
        """(status, bytes, wall_ms). The body is bytes or None."""
        hdr = {"Content-Type": "application/json"}
        for attempt in (0, 1):
            c = self.conn()
            t0 = time.perf_counter()
            try:
                c.request(method, path, body=body, headers=hdr)
                r = c.getresponse()
                data = r.read()
                wall = (time.perf_counter() - t0) * 1000.0
                if r.getheader("Connection", "").lower() == "close":
                    c.close()
                    self.tl.c = None
                return r.status, data, wall
            except (http.client.HTTPException, ConnectionError, OSError):
                c.close()
                self.tl.c = None
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def call(self, method, path, obj=None):
        body = None if obj is None else json.dumps(obj, ensure_ascii=False).encode()
        st, data, wall = self.raw(method, path, body)
        if st != 200:
            raise Refusal(66, f"{method} {path}: HTTP {st}: {data[:500]!r}")
        return json.loads(data), wall

    def tokenize(self, text):
        d, _ = self.call("POST", "/tokenize", {"content": text, "add_special": False})
        return d["tokens"]

    def ntok(self, text):
        return len(self.tokenize(text))


THINK_OFF = {"enable_thinking": False}


def schema():
    return {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": list(LETTERS)}},
        "required": ["label"],
    }


def body_split(system, max_tokens=32, extra=None):
    """The request bytes before and after the user message's JSON string: the prefix is serialized once."""
    marker = "@@ITEM@@"
    b = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": marker}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "chat_template_kwargs": THINK_OFF,
        "response_format": {"type": "json_schema", "json_schema": {"name": "label", "schema": schema()}},
    }
    if extra:
        b.update(extra)
    s = json.dumps(b, ensure_ascii=False)
    key = json.dumps(marker)
    i = s.index(key)
    return s[:i].encode(), s[i + len(key):].encode()


class Words:
    """The one-token words of each topic, checked against the server's tokenizer, and the filler."""

    def __init__(self, srv):
        self.topic = []
        for g in range(7):
            ok = [w for w in POOL[g].split() if srv.ntok(" " + w) == 1]
            if len(ok) < 20:
                raise Refusal(66, f"topic {TOPICS[g]}: {len(ok)} one-token words of {len(POOL[g].split())} tried; need 20")
            self.topic.append(ok)
        self.filler = [w for w in FILLER if srv.ntok(" " + w) == 1]
        if len(self.filler) < 10:
            raise Refusal(66, f"only {len(self.filler)} one-token filler words")

    def run(self, rng, g, n, g2=None):
        """n one-token words of topic g (a fifth of them filler), a mix with topic g2 when it is given."""
        out = []
        for _ in range(n):
            r = rng.random()
            if r < 0.15:
                out.append(rng.choice(self.filler))
            elif g2 is not None and r < 0.575:
                out.append(rng.choice(self.topic[g2]))
            else:
                out.append(rng.choice(self.topic[g]))
        return out


def example(words, rng, k=12):
    g = rng.randrange(7)
    return f"Text: {' '.join(words.run(rng, g, k))}\nLabel: {LETTERS[g]}\n\n"


def build_system(srv, words, target):
    """A system message of exactly `target` tokens as the tokenizer counts it: whole examples, then a padding line fixed by recount."""
    rng = random.Random(2)
    exs = []

    def ex(k):
        while len(exs) < k:
            exs.append(example(words, rng))
        return exs[:k]

    def pad(d):
        if d <= 0:
            return ""
        return " the" * d if d < 3 else "Note:" + " the" * (d - 2)

    def text(k, d=0):
        return HEAD + "".join(ex(k)) + pad(d)

    per = max(1.0, (srv.ntok(text(40)) - srv.ntok(HEAD)) / 40.0)
    k = max(0, int((target - srv.ntok(HEAD)) / per) - 2)
    c = srv.ntok(text(k))
    for _ in range(60):
        if c > target:
            k = max(0, k - max(1, int((c - target) / per)))
        elif k < len(exs) + 4096 and srv.ntok(text(k + 1)) <= target:
            k += max(1, int((target - c) / per) - 1)
        else:
            break
        c = srv.ntok(text(k))
    d = target - c
    if d < 0:
        raise Refusal(70, f"could not build a system message of {target} tokens: {k} examples count {c}")
    for _ in range(8):
        have = srv.ntok(text(k, d))
        if have == target:
            return text(k, d)
        d += target - have
        if d < 0:
            k -= 1
            c = srv.ntok(text(k))
            d = target - c
    raise Refusal(70, f"could not build a system message of {target} tokens (last count {srv.ntok(text(k, d))})")


def user_text(words, i, m_words):
    """Item i: `Text:` and m_words one-token words; every fifth item is a mix of two topics (a near-tie)."""
    rng = random.Random(SEED_ITEMS + i)
    g = i % 7
    g2 = (g + 1 + (i // 7) % 6) % 7 if i % 5 == 4 else None
    return "Text:" + "".join(" " + w for w in words.run(rng, g, m_words, g2)), g, g2


def timings_of(d):
    t = d.get("timings") or {}
    j = t.get("constrained") or {}
    return {
        "prompt_n": t.get("prompt_n"),
        "cache_n": t.get("cache_n"),
        "prompt_ms": t.get("prompt_ms"),
        "cache_ms": t.get("cache_ms"),
        "predicted_n": t.get("predicted_n"),
        "predicted_ms": t.get("predicted_ms"),
        "next_calls": j.get("next_calls"),
        "prefill_calls": j.get("prefill_calls"),
        "next_after_calls": j.get("next_after_calls"),
        "lead": j.get("lead"),
        "arm": j.get("arm"),
    }


def cpu_snapshot():
    """pid -> (comm, start, ticks) of the processes whose name is in CPU_COMMS."""
    out = {}
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return None
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
        except OSError:
            continue
        i, j = s.find("("), s.rfind(")")
        comm = s[i + 1:j]
        if comm not in CPU_COMMS:
            continue
        f = s[j + 2:].split()
        out[p] = (comm, f[19], int(f[11]) + int(f[12]))
    return out


def cpu_busy(a, b, wall_s):
    """Percent of one cpu the named processes used between snapshots a and b (a process that began in between counts whole)."""
    if a is None or b is None or wall_s <= 0:
        return None
    hz = os.sysconf("SC_CLK_TCK")
    t = 0
    for p, (comm, st, ticks) in b.items():
        t += ticks - a[p][2] if p in a and a[p][1] == st else ticks
    return 100.0 * t / hz / wall_s


class LogTail:
    """The server's stderr log from an offset: what a cell's window added."""

    def __init__(self, path):
        self.path = path
        self.off = os.path.getsize(path) if path and os.path.exists(path) else 0

    def take(self):
        if not self.path or not os.path.exists(self.path):
            return ""
        with open(self.path, "rb") as f:
            f.seek(self.off)
            data = f.read()
        self.off += len(data)
        return data.decode(errors="replace")


def server_spill(path):
    """The largest kv_host_bytes any `kv room` line of the server's whole log names (0: every row of every slot lives on the card), None without a log.
    A card that is short of memory at the load (a foreign process still holding it) makes the plan spill K/V rows to the host: every row that selects
    a spilled pool then waits on PCIe, a per-row cost the cells would carry as if it were the model's (round cache046 b0, 2026-12-07: 81.8 MB spilled,
    m2048 1,971 ms against 235 ms)."""
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        text = f.read().decode(errors="replace")
    return max([int(x) for x in re.findall(r"kv room slot=\d+ .*?kv_host_bytes=(\d+)", text)] or [0])


def log_digest(text):
    """Counts and bytes from the server's own prints in a window: cache reuse reasons, kv room, card bytes."""
    reasons = {}
    for m in re.finditer(r"cache reuse .*? reason=(\S+?):?[ :]", text):
        reasons[m.group(1)] = reasons.get(m.group(1), 0) + 1
    rooms = {}
    for m in re.finditer(r"kv room slot=(\d+) positions=(\d+) mapped_bytes=(\d+) shared_bytes=(\d+)", text):
        rooms[m.group(1)] = {"positions": int(m.group(2)), "mapped_bytes": int(m.group(3)), "shared_bytes": int(m.group(4))}
    cards = [int(x) for x in re.findall(r"card bytes phase=\S+ .*? now=(\d+)", text)]
    other = {}
    for m in re.finditer(r"cache (share|load|save|skip)\S* ", text):
        other[m.group(1)] = other.get(m.group(1), 0) + 1
    # the snapshot of a finished request: its bytes, the copy's ms and what the next request waited for it (`cache landed`), what did not fit
    sv = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"cache save positions=(\d+) bytes=(\d+) ", text)]
    ld = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in re.finditer(r"cache landed positions=\d+ bytes=(\d+) calls=\d+ copy_ms=([\d.]+) alloc_ms=[\d.]+ waited_ms=([\d.]+)", text)]
    fb = {}
    for m in re.finditer(r"cache save [^\n]*? fallback=(\S+)", text):
        fb[m.group(1)] = fb.get(m.group(1), 0) + 1
    ent = [int(x) for x in re.findall(r"cache save [^\n]*? entries=(\d+)", text)]
    snap = {
        "saves": len(sv), "save_bytes_p50": pct([b for _, b in sv], 50) if sv else None,
        "landed": len(ld), "landed_bytes_p50": pct([b for b, _, _ in ld], 50) if ld else None,
        "copy_ms_p50": pct([c for _, c, _ in ld], 50) if ld else None, "waited_ms_p50": pct([w for _, _, w in ld], 50) if ld else None,
        "gb_per_s_p50": pct([b / 1e9 / (c / 1e3) for b, c, _ in ld if c > 0], 50) if ld else None,
        "fallback": fb, "entries_max": max(ent) if ent else None,
    }
    return {"reuse_reasons": reasons, "kv_room_last": rooms, "card_now_bytes": cards[-3:], "cache_notes": other, "snapshot": snap}


def one_request(srv, pre, post, text, want_scores=False):
    body = pre + json.dumps(text, ensure_ascii=False).encode() + post
    st, data, wall = srv.raw("POST", "/v1/chat/completions", body)
    if st != 200:
        raise Refusal(66, f"chat request: HTTP {st}: {data[:500]!r}")
    d = json.loads(data)
    ch = d["choices"][0]
    return {"wall_ms": wall, "content": ch["message"].get("content"), "finish": ch.get("finish_reason"), "d": d, **timings_of(d)}


def run_cell(srv, words, cell, sysmem, ovh, log, rows_path, out):
    """One cell. Returns its summary dict. cell: name, P, m, n, clients, scores."""
    P, m, n, C = cell["P"], cell["m"], cell["n"], cell["clients"]
    base = cell.get("base", 0)
    if (P) not in sysmem:
        sysmem[P] = build_system(srv, words, P - ovh)
    pre, post = body_split(sysmem[P])
    note = lambda s: print(f"[cell {cell['name']}] {s}", flush=True)  # noqa: E731
    # the cold prefix: the first request of the cell (the prefix is prefilled, or restored from a state the cache kept)
    t0 = time.time()
    txt, _, _ = user_text(words, 10**6, 8)
    cold = one_request(srv, pre, post, txt)
    note(f"prefix request: wall {cold['wall_ms']:.0f} ms, prompt_n {cold['prompt_n']}, cache_n {cold['cache_n']}, prompt_ms {fmt(cold['prompt_ms'], 1)}")
    # warm-ups calibrate m: the user message's words so that prompt_n lands on m
    mw = max(1, m - 14)
    seen = []
    for k in range(max(3, 2 * C if C > 1 else 3)):
        txt, _, _ = user_text(words, 10**6 + 1 + k, mw)
        r = one_request(srv, pre, post, txt)
        seen.append(r)
        if k < 2 and r["prompt_n"] is not None and r["prompt_n"] != m:
            mw = max(1, mw + (m - r["prompt_n"]))
    last = seen[-1]
    note(f"warm-up: prompt_n {last['prompt_n']} (target {m}, {mw} words), cache_n {last['cache_n']}")
    if C > 1:
        # one concurrent round so every slot has taken its first request of the prefix
        ths = []
        for k in range(C):
            txt, _, _ = user_text(words, 2 * 10**6 + k, mw)
            ths.append(threading.Thread(target=lambda t=txt: one_request(srv, pre, post, t)))
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    log.take()
    cpu0, load0, io0 = cpu_snapshot(), os.getloadavg() if hasattr(os, "getloadavg") else None, io_pressure()
    rows = [None] * n
    nxt = [0]
    lock = threading.Lock()
    errs = []

    def worker():
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= n:
                return
            txt, g, g2 = user_text(words, base + i, mw)
            try:
                t_send = time.perf_counter()
                r = one_request(srv, pre, post, txt)
                r["t_send"], r["t_end"] = t_send, time.perf_counter()
            except Exception as e:  # noqa: BLE001 - reported below, the cell's rows kept
                errs.append(repr(e))
                return
            r.pop("d")
            r["i"], r["gold"], r["gold2"] = i, g, g2
            rows[i] = r

    ts = [threading.Thread(target=worker) for _ in range(C)]
    w0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.perf_counter() - w0
    cpu1, load1, io1 = cpu_snapshot(), os.getloadavg() if hasattr(os, "getloadavg") else None, io_pressure()
    busy = cpu_busy(cpu0, cpu1, wall)
    digest = log_digest(log.take())
    if errs:
        raise Refusal(66, f"cell {cell['name']}: {len(errs)} request(s) failed, first: {errs[0]}")
    for r in rows:
        r["H_ms"] = r["wall_ms"] - (r["prompt_ms"] or 0) - (r["cache_ms"] or 0) - (r["predicted_ms"] or 0)
    with open(rows_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pn = [r["prompt_n"] for r in rows]
    cn = [r["cache_n"] for r in rows]
    summ = {
        "arm": cell["arm"], "name": cell["name"], "P_asked": P, "m_asked": m, "n": n, "clients": C,
        "cache_n_median": statistics.median(cn), "cache_n_all_equal": len(set(cn)) == 1, "cache_n_min": min(cn), "cache_n_max": max(cn),
        "prompt_n_median": statistics.median(pn), "prompt_n_min": min(pn), "prompt_n_max": max(pn),
        "prompt_ms_p50": pct([r["prompt_ms"] for r in rows], 50), "prompt_ms_p90": pct([r["prompt_ms"] for r in rows], 90),
        "cache_ms_p50": pct([r["cache_ms"] for r in rows], 50), "cache_ms_p90": pct([r["cache_ms"] for r in rows], 90),
        "item_ms_p50": pct([(r["prompt_ms"] or 0) + (r["cache_ms"] or 0) for r in rows], 50),
        "item_ms_p90": pct([(r["prompt_ms"] or 0) + (r["cache_ms"] or 0) for r in rows], 90),
        "mw": mw, "base": base, "extra_args": cell.get("extra_args"),
        "H_ms_p50": pct([r["H_ms"] for r in rows], 50), "H_ms_p90": pct([r["H_ms"] for r in rows], 90),
        "wall_ms_p50": pct([r["wall_ms"] for r in rows], 50), "wall_ms_p90": pct([r["wall_ms"] for r in rows], 90),
        "predicted_n_median": statistics.median([r["predicted_n"] or 0 for r in rows]),
        "next_calls_max": max(r["next_calls"] or 0 for r in rows), "prefill_calls_max": max(r["prefill_calls"] or 0 for r in rows),
        "lead_min": min(r["lead"] or 0 for r in rows), "arm_jump": sum(1 for r in rows if r["arm"] == "jump"),
        "items_per_s": n / wall, "span_s": wall, "cpu_busy_pct": busy, "cpu_busy_tag": bool(busy is not None and busy > CPU_BUSY_PCT),
        "load0": load0, "load1": load1, "io_some0": io0, "io_some1": io1,
        "cold_prefix": {k: cold[k] for k in ("wall_ms", "prompt_n", "cache_n", "prompt_ms", "cache_ms")},
        "log": digest,
        "answers": [r["content"] for r in rows], "finish": sorted(set(r["finish"] for r in rows)),
        "t_start_epoch": t0,
    }
    if cell.get("scores"):
        summ["scores"] = scores_pass(srv, pre, words, mw, n, sysmem[P], base)
    note(
        f"n={n} C={C}: prompt_ms p50 {fmt(summ['prompt_ms_p50'])} p90 {fmt(summ['prompt_ms_p90'])}; cache_ms p50 {fmt(summ['cache_ms_p50'])}; "
        f"item (prompt+cache) p50 {fmt(summ['item_ms_p50'])}; H p50 {fmt(summ['H_ms_p50'])}; wall p50 {fmt(summ['wall_ms_p50'])}; items/s {summ['items_per_s']:.2f}; cache_n {summ['cache_n_min']}..{summ['cache_n_max']}; "
        f"prompt_n {summ['prompt_n_min']}..{summ['prompt_n_max']}; snapshot {json.dumps({k: v for k, v in digest['snapshot'].items() if v})}; cpu_busy {fmt(busy, 1)}{' [cpu-busy]' if summ['cpu_busy_tag'] else ''}"
    )
    # the cell's own invariants: named, the rows kept
    spill = server_spill(log.path)
    summ["kv_host_bytes_max"] = spill
    if spill:
        print(f"[cell {cell['name']}] INVARIANT: the server's K/V spilled to the host ({spill} bytes in a `kv room` line): the card was short of memory at its load; "
              f"the cell's per-row costs carry PCIe waits, not the model's", flush=True)
        summ["invariant_broken"] = "kv spilled to host"
    if summ["cache_n_min"] != summ["cache_n_max"]:
        print(f"[cell {cell['name']}] INVARIANT: cache_n is not constant ({summ['cache_n_min']}..{summ['cache_n_max']}) over the counted items", flush=True)
        summ["invariant_broken"] = "cache_n varies"
    if abs(summ["cache_n_median"] - P) > 2:
        print(f"[cell {cell['name']}] INVARIANT: cache_n median {summ['cache_n_median']:.0f} is more than 2 off the asked P {P}", flush=True)
        summ["invariant_broken"] = "cache_n off P"
    if abs(summ["prompt_n_median"] - m) > 2 and not (mw == 1 and summ["prompt_n_median"] > m):
        print(f"[cell {cell['name']}] INVARIANT: prompt_n median {summ['prompt_n_median']} is more than 2 off the asked m {m}", flush=True)
        summ["invariant_broken"] = "prompt_n off m"
    if summ["next_calls_max"] or summ["prefill_calls_max"] or summ["lead_min"] < 3 or summ["arm_jump"] != n:
        print(f"[cell {cell['name']}] INVARIANT: not every item is one prompt call on the jump arm "
              f"(next_calls max {summ['next_calls_max']}, prefill_calls max {summ['prefill_calls_max']}, lead min {summ['lead_min']}, jump {summ['arm_jump']}/{n})", flush=True)
        summ["invariant_broken"] = "not a jump call"
    with open(os.path.join(out, f"cell-{cell['arm']}-{cell['name']}.json"), "w") as f:
        json.dump(summ, f)
    return summ


def io_pressure():
    try:
        with open("/proc/pressure/io") as f:
            for ln in f:
                if ln.startswith("some"):
                    return ln.split()[1]
    except OSError:
        return None
    return None


def scores_pass(srv, pre, words, mw, n, system, base=0):
    """Not timed, not counted: each item once more with logprobs, the label position's top 10, for the A/A comparison."""
    pre2, post2 = body_split(system, 64, {"logprobs": True, "top_logprobs": 10})
    res = []
    for i in range(n):
        txt, _, _ = user_text(words, base + i, mw)
        body = pre2 + json.dumps(txt, ensure_ascii=False).encode() + post2
        st, data, _ = srv.raw("POST", "/v1/chat/completions", body)
        if st != 200:
            res.append({"error": f"HTTP {st}"})
            continue
        ch = json.loads(data)["choices"][0]
        ent = (ch.get("logprobs") or {}).get("content") or []
        pick = None
        for e in ent:
            if (e.get("token") or "").strip().strip('"') in list(LETTERS):
                pick = {"token": e["token"], "logprob": e.get("logprob"), "top": [(t.get("token"), t.get("logprob")) for t in e.get("top_logprobs", [])]}
                break
        res.append({"content": ch["message"].get("content"), "label_pos": pick})
    return res


PLANS = {
    "S1": {"ctx": 262144, "parallel": 1},
    "S5": {"ctx": 262144, "parallel": 1, "args": ["--cache-ram", "0"]},
    "S2": {"ctx": 32768, "parallel": 1},
    "S3": {"ctx": 262144, "parallel": 4},
    "S4": {"ctx": 262144, "parallel": 8},
}


def plan_cells(arm, scale, cells="default"):
    s = scale == "smoke"
    k = (lambda full, small: small if s else full)
    P8, P32, P128 = k(8192, 2048), k(32768, 4096), k(131072, 6144)
    n = k(100, 6)
    n2 = k(200, 10)
    ms = [(13, "m13"), (32, "m32"), (128, "m128"), (512, "m512"), (k(2048, 256), "m2048")]
    # every cell has its own items (a base offset into the item stream): a repeated prompt would be an exact hit of the prompt cache. The A/A set
    # (base AA) is the one item set the --parallel 1, 4, 8 and cache-off lives all answer, each in a life of its own, so no life has seen it before.
    AA = 50000
    nb = [0]

    def cell(**kw):
        nb[0] += 1
        return {"base": 1000 * nb[0], "n": n, "clients": 1, "P": P8, "m": 256, **kw}

    if cells == "deep-m":
        # round cache046 b0: the item rows at the deep prefix, the prompt cache off: m = 256 first (the tie to the first sitting's S5 d128k), then 13
        # and 2,048, and 256 again last (drift). Every cell its own items, P = 131,072 cached ids, 100 counted items each.
        if arm != "S5":
            raise Refusal(65, f"--cells deep-m is defined for arm S5 (the cache off), not {arm}")
        return [
            cell(name="dm256", P=P128),
            cell(name="dm13", P=P128, m=13),
            cell(name="dm2048", P=P128, m=k(2048, 256)),
            cell(name="dm256_again", P=P128),
        ]
    if cells != "default":
        raise Refusal(65, f"--cells {cells!r}: default or deep-m")
    ladder = [cell(name=nm, m=m) for m, nm in ms]
    d8 = cell(name="d8k")
    if arm == "S1":
        return [
            d8,
            *ladder,
            cell(name="p1c1", n=n2, scores=True, base=AA),
            cell(name="p1c2", n=n2, clients=2),
            cell(name="d32k", P=P32),
            cell(name="d128k", P=P128),
            cell(name="d8k_again"),
            cell(name="d128k_again", P=P128),
        ]
    if arm == "S2":
        return [*ladder, d8]
    if arm == "S3":
        return [cell(name="p4c4", n=n2, clients=4, scores=True, base=AA), cell(name="p4c8", n=n2, clients=8)]
    if arm == "S4":
        return [cell(name="p8c8", n=n2, clients=8, base=AA)]
    if arm == "S5":
        # the prompt cache off (--cache-ram 0): the same depth ladder and the A/A set, what the snapshot of each finished item costs
        return [d8, cell(name="d32k", P=P32), cell(name="d128k", P=P128), cell(name="p1c1", n=n2, scores=True, base=AA), cell(name="d8k_again")]
    raise Refusal(65, f"arm {arm!r}: S1, S2, S3, S4 or S5")


def cmd_cells(a):
    os.makedirs(a.out, exist_ok=True)
    srv = Server(a.port)
    props, _ = srv.call("GET", "/props")
    with open(os.path.join(a.out, f"props-{a.arm}.json"), "w") as f:
        json.dump(props, f)
    slots = props.get("total_slots")
    want = PLANS[a.arm]["parallel"]
    if slots != want:
        raise Refusal(66, f"arm {a.arm} wants --parallel {want}; /props says total_slots {slots}")
    words = Words(srv)
    log = LogTail(a.log)
    sysmem = {}
    # the template's overhead around the system message: calibrated once, from the server's own cache_n, on a probe of the P8 cell's size. The
    # server cuts a prompt call at the last message start only when the call continues a held sequence: the first request prefills the probe from
    # a cold slot (checkpoints at the template's head and on the 4,096-id grid only: cache_n 8192 at the second request, an overhead of 0), the
    # second continues it (its call is cut at the user message's start, the boundary the cells' items restore to), the third reads that cut. The
    # first sitting's 1,024-id probe kept cache_n 13 (the head) at its second request, read as an overhead of -1,011 tokens, and labelled every
    # cell 1,029 ids short of its measured cache_n (shakedown 2026-12-07, b0: the cells' cut is at the system message's tokens + 18).
    probe_n = 2048 if a.scale == "smoke" else 8192
    probe_sys = build_system(srv, words, probe_n)
    pre, post = body_split(probe_sys)
    reads = []
    for k in range(3):
        r = one_request(srv, pre, post, user_text(words, 10**7 + k, 8)[0])
        reads.append(r["cache_n"])
    print(f"[calibration] a {probe_n}-token system message: cache_n of its three requests {reads}", flush=True)
    if reads[2] in (None, 0):
        raise Refusal(66, f"calibration: the third request kept cache_n {reads[2]}: the prefix is not cached")
    ovh = reads[2] - probe_n
    print(f"[calibration] template overhead {ovh} tokens (cache_n {reads[2]} - {probe_n})", flush=True)
    if not 1 <= ovh <= OVH_MAX:
        raise Refusal(70, f"calibration: a {probe_n}-token system message kept cache_n {reads[2]} at its third request, an overhead of {ovh} tokens outside 1..{OVH_MAX}: "
                          f"not the user message's start cut (the checkpoint grid reads 0); the cells' P would be mislabelled")
    sysmem[probe_n + ovh] = probe_sys
    summaries = []
    code = 0
    plan = plan_cells(a.arm, a.scale, a.cells)
    if a.only:
        names = a.only.split(",")
        plan = [c for c in plan if c["name"] in names]
        if not plan:
            raise Refusal(65, f"--only {a.only}: no cell of arm {a.arm} is named")
    if a.n:
        for c in plan:
            c["n"] = a.n
    for cell in plan:
        cell["arm"] = a.arm
        rows_path = os.path.join(a.out, f"rows-{a.arm}-{cell['name']}.jsonl")
        s = run_cell(srv, words, cell, sysmem, ovh, log, rows_path, a.out)
        summaries.append(s)
        if s.get("invariant_broken"):
            code = 70
    with open(os.path.join(a.out, f"summary-{a.arm}{'' if a.cells == 'default' else '-' + a.cells}.json"), "w") as f:
        json.dump({"arm": a.arm, "cells_plan": a.cells, "plan": PLANS[a.arm], "ovh": ovh, "cells": [{k: v for k, v in s.items() if k not in ("answers",)} for s in summaries]}, f)
    return code


def psi(kind):
    try:
        with open(f"/proc/pressure/{kind}") as f:
            for ln in f:
                if ln.startswith("some"):
                    return float(ln.split()[1].split("=")[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def cmd_quiet(a):
    """Wait until no named build process is busy and the cpu and io pressure read low; 0 quiet, 1 not quiet when the wait ran out."""
    end = time.time() + a.wait
    while True:
        s0, t0 = cpu_snapshot(), time.time()
        time.sleep(3)
        busy = cpu_busy(s0, cpu_snapshot(), time.time() - t0)
        cp, ip = psi("cpu"), psi("io")
        ok = busy is not None and busy <= CPU_BUSY_PCT and (cp is None or cp <= a.cpu_max) and (ip is None or ip <= a.io_max)
        print(f"[quiet] build processes {fmt(busy, 1)} % of one cpu (limit {CPU_BUSY_PCT:.0f}), cpu pressure some avg10 {cp}, io pressure some avg10 {ip} "
              f"(limits {a.cpu_max}, {a.io_max}): {'quiet' if ok else 'not quiet'}", flush=True)
        if ok:
            return 0
        if time.time() >= end:
            print(f"[quiet] NOT QUIET after {a.wait} s: the rows of this life carry [not-quiet-start]", flush=True)
            return 1
        time.sleep(5)


def load_cells(out):
    cells = {}
    for fn in sorted(os.listdir(out)):
        if fn.startswith("cell-") and fn.endswith(".json"):
            with open(os.path.join(out, fn)) as f:
                c = json.load(f)
            cells[(c.get("arm"), c["name"])] = c
    return cells


def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def deep_report(g):
    """The item rows at the deep prefix (--cells deep-m, arm S5): the cells, the per-row depth slope against the first sitting's 9k cells, m2048 / 8 and the rule."""
    names = ("dm256", "dm13", "dm2048", "dm256_again")
    cs = {nm: g("S5", nm) for nm in names}
    if not any(cs.values()):
        return
    print("== item rows at the deep prefix (S5: ctx 262144, --parallel 1, --cache-ram 0, prompt_ms p50 by m) ==")
    print("cell          cache_n  prompt_n  prompt_ms p50/p90   cache_ms p50/p90   H p50   wall p50  items/s  cpu")
    for nm in names:
        c = cs[nm]
        if c:
            print(f"{nm:<13} {c['cache_n_median']:>7.0f}  {c['prompt_n_median']:>8.0f}  {fmt(c['prompt_ms_p50'])}/{fmt(c['prompt_ms_p90'])}  {fmt(c['cache_ms_p50'])}/{fmt(c['cache_ms_p90'])}  "
                  f"{fmt(c['H_ms_p50'])}  {fmt(c['wall_ms_p50'])}  {c['items_per_s']:.2f}  {fmt(c['cpu_busy_pct'], 0)}{' [cpu-busy]' if c['cpu_busy_tag'] else ''}")
    by_m = {13: cs["dm13"], 256: cs["dm256"], 2048: cs["dm2048"]}
    print(f"per-row depth slope = (prompt_ms p50 at the deep prefix - the first sitting's 9,221-id cell, {REF_9K}) / m  [the 9k values are measured elsewhere: run1-report.txt]")
    for m, c in by_m.items():
        if c:
            print(f"  m {m:>5}: ({c['prompt_ms_p50']:.2f} - {REF_9K[m]:.2f}) / {m} = {(c['prompt_ms_p50'] - REF_9K[m]) / m * 1000:.1f} us/row  (depth adds {c['prompt_ms_p50'] - REF_9K[m]:.2f} ms)")
    c256, c2048 = cs["dm256"], cs["dm2048"]
    if c256 and c2048:
        in_run = (c2048["prompt_ms_p50"] - c256["prompt_ms_p50"]) / (2048 - 256) * 1000
        at9k = (REF_9K[2048] - REF_9K[256]) / (2048 - 256) * 1000
        print(f"  slope m 256 -> 2048 at the deep prefix {in_run:.1f} us/row, at 9k {at9k:.1f} us/row: depth adds {in_run - at9k:.1f} us/row (per row predicts 34.8, per call 0)")
    if cs["dm256"] and cs["dm256_again"]:
        a, b = cs["dm256"]["prompt_ms_p50"], cs["dm256_again"]["prompt_ms_p50"]
        print(f"  drift: dm256 {a:.2f} -> dm256_again {b:.2f} ms ({(b - a) / a * 100:+.2f} %)")
    if c2048:
        v = c2048["prompt_ms_p50"]
        per8 = v / 8
        lo, hi = DEEP_LINES
        rule = ("<= %.1f: build the N-item pass for deep prefixes" % lo if per8 <= lo
                else "%.1f..%.1f: build it for P <= 34k only" % (lo, hi) if per8 <= hi
                else "> %.1f: drop the deep-prefix case" % hi)
        near = min(DEEP_PRED, key=lambda h: abs(v - DEEP_PRED[h]))
        print(f"  m2048 p50 {v:.2f} ms; m2048 / 8 = {per8:.2f} ms ({(c256["prompt_ms_p50"] / per8 if c256 else float("nan")):.2f}x over this run's m256 {fmt(c256 and c256["prompt_ms_p50"])} ms); the rule's line {lo} and {hi}: {rule}")
        print(f"  predicted m2048 [derived]: per-row depth {DEEP_PRED['per row']}, per-call depth {DEEP_PRED['per call']}: nearer {near}")
    print()


def cmd_report(a):
    cells = load_cells(a.out)
    g = lambda arm, nm: cells.get((arm, nm))  # noqa: E731
    hdr = "cell      P(cache_n)  prompt_n  prompt_ms p50/p90   cache_ms p50/p90   item=prompt+cache p50/p90  H p50/p90   wall p50   items/s  cpu"
    printed = False
    for arm, title in (("S1", "prompt cache at its default"), ("S5", "prompt cache off, --cache-ram 0")):
        if not any(g(arm, nm) for nm in ("d8k", "d32k", "d128k", "d8k_again", "d128k_again")):
            continue
        if not printed:
            print("== depth ladder (S1: ctx 262144, --parallel 1, m ~ 256, 1 client) ==")
            printed = True
        print(f"-- {arm}: {title}")
        print(hdr)
        for nm in ("d8k", "d32k", "d128k", "d8k_again", "d128k_again"):
            c = g(arm, nm)
            if c:
                sn = c["log"].get("snapshot") or {}
                print(f"{nm:<9} {c['cache_n_median']:>9.0f} {c['prompt_n_median']:>8.0f}  {fmt(c['prompt_ms_p50'])}/{fmt(c['prompt_ms_p90'])}  {fmt(c['cache_ms_p50'])}/{fmt(c['cache_ms_p90'])}  "
                      f"{fmt(c['item_ms_p50'])}/{fmt(c['item_ms_p90'])}  {fmt(c['H_ms_p50'])}/{fmt(c['H_ms_p90'])}  {fmt(c['wall_ms_p50'])}  {c['items_per_s']:.2f}  "
                      f"{fmt(c['cpu_busy_pct'], 0)}{' [cpu-busy]' if c['cpu_busy_tag'] else ''}"
                      f"  cold-prefix {c['cold_prefix']['wall_ms'] / 1000:.2f} s (prompt_n {c['cold_prefix']['prompt_n']})"
                      f"  snapshot: {format(sn['landed_bytes_p50'] / 1e6, '.0f') + ' MB' if sn.get('landed_bytes_p50') else '-'} copy {fmt(sn.get('copy_ms_p50'))} ms ({fmt(sn.get('gb_per_s_p50'))} GB/s) "
                      f"waited {fmt(sn.get('waited_ms_p50'))} ms, saves {sn.get('saves')}, fallback {json.dumps(sn.get('fallback'))}, entries max {sn.get('entries_max')}")
    deep_report(g)
    if all(nm.startswith("dm") for _, nm in cells):  # a deep-m directory holds no other ladder
        return report_tags(a, cells)
    print("\n== m ladder at P = 8k (prompt_ms p50 by ctx) ==")
    print("cell    prompt_n   ctx262144 prompt_ms p50 (p90)   ctx32768 prompt_ms p50 (p90)   G = diff   cache_ms p50 (262144/32768)")
    rows = {}
    for nm in ("m13", "m32", "m128", "m512", "m2048", "d8k"):
        c1, c2 = g("S1", nm), g("S2", nm)
        if c1 and c2:
            print(f"{nm:<7} {c1['prompt_n_median']:>7.0f}   {fmt(c1['prompt_ms_p50'])} ({fmt(c1['prompt_ms_p90'])})   {fmt(c2['prompt_ms_p50'])} ({fmt(c2['prompt_ms_p90'])})   "
                  f"{fmt(c1['prompt_ms_p50'] - c2['prompt_ms_p50'])}   {fmt(c1['cache_ms_p50'])}/{fmt(c2['cache_ms_p50'])}")
            if nm != "d8k":
                rows[nm] = (c1, c2)
        elif c1 or c2:
            c = c1 or c2
            print(f"{nm:<7} {c['prompt_n_median']:>7.0f}   {fmt(c['prompt_ms_p50'])} (one ctx only)")
    for tag, k in (("ctx262144", 0), ("ctx32768", 1)):
        if len(rows) >= 3:
            xs = [r[k]["prompt_n_median"] for r in rows.values()]
            ys = [r[k]["prompt_ms_p50"] for r in rows.values()]
            ic, sl = linfit(xs, ys)
            lo = [(x, y) for x, y in zip(xs, ys) if x <= 128]
            loc = linfit(*zip(*lo)) if len(lo) >= 2 else (None, None)
            print(f"  fit {tag}: all cells intercept {ic:.1f} ms, slope {sl * 1000:.1f} us/row; rows <= 128: intercept {fmt(loc[0], 1)} ms, slope {fmt(loc[1] and loc[1] * 1000, 1)} us/row")
    print("\n== parallel at P = 8k, m ~ 256 (items/s combined; per-item client wall; server prompt_ms and cache_ms) ==")
    print("cell    slots clients  items/s  wall p50/p90   prompt_ms p50  cache_ms p50/p90  H p50   kv room last")
    for arm, nm in (("S1", "p1c1"), ("S1", "p1c2"), ("S3", "p4c4"), ("S3", "p4c8"), ("S4", "p8c8")):
        c = g(arm, nm)
        if c:
            print(f"{nm:<7} {PLANS[arm]['parallel']:>5} {c['clients']:>7}  {c['items_per_s']:>7.2f}  {fmt(c['wall_ms_p50'])}/{fmt(c['wall_ms_p90'])}   {fmt(c['prompt_ms_p50'])}   "
                  f"{fmt(c['cache_ms_p50'])}/{fmt(c['cache_ms_p90'])}  {fmt(c['H_ms_p50'])}  {json.dumps(c['log']['kv_room_last'])}  reuse={json.dumps(c['log']['reuse_reasons'])} notes={json.dumps(c['log']['cache_notes'])}")
    base = g("S1", "p1c1")
    if base:
        for arm, nm in (("S1", "p1c2"), ("S3", "p4c4"), ("S3", "p4c8"), ("S4", "p8c8")):
            c = g(arm, nm)
            if c:
                print(f"  {nm}: items/s {c['items_per_s']:.2f} = {c['items_per_s'] / base['items_per_s']:.2f} x p1c1")
    print("\n== A/A: the same items at --parallel 1 and 4 (and 8) ==")
    a1 = g("S1", "p1c1")
    for arm, nm in (("S3", "p4c4"), ("S4", "p8c8"), ("S5", "p1c1")):
        c = g(arm, nm)
        if not (a1 and c):
            continue
        if (a1["base"], a1["mw"], a1["n"]) != (c["base"], c["mw"], c["n"]):
            print(f"  p1c1 vs {arm}/{nm}: NOT COMPARABLE, the item sets differ (base/words/n: {a1['base']}/{a1['mw']}/{a1['n']} against {c['base']}/{c['mw']}/{c['n']})")
            continue
        diff = [i for i, (x, y) in enumerate(zip(a1["answers"], c["answers"])) if x != y]
        print(f"  S1/p1c1 vs {arm}/{nm}: {len(diff)} of {len(a1['answers'])} outputs differ")
        if diff:
            i = diff[0]
            print(f"    first: item {i}: p1c1 {a1['answers'][i]!r} vs {nm} {c['answers'][i]!r}")
            for lab, cc in (("S1/p1c1", a1), (f"{arm}/{nm}", c)):
                sc = (cc.get("scores") or [None] * (i + 1))[i]
                print(f"      scores {lab}: {json.dumps(sc)}")
    for arm, nm in (("S1", "p1c1"),):
        c = g(arm, nm)
        if c:
            rows = [json.loads(ln) for ln in open(os.path.join(a.out, f"rows-{arm}-{nm}.jsonl"))]
            ok = clear = 0
            for r in rows:
                lab = None
                try:
                    lab = json.loads(r["content"])["label"]
                except (TypeError, ValueError, KeyError):
                    pass
                if r["gold2"] is None:
                    clear += 1
                    ok += lab == LETTERS[r["gold"]]
            print(f"  sanity (not a result): p1c1 clear items answered with their topic's letter: {ok}/{clear}")
    return report_tags(a, cells)


def report_tags(a, cells):
    print("\n== invariants and tags ==")
    for fn in sorted(os.listdir(a.out)):
        if fn.startswith("notquiet-"):
            print(f"  {fn[len('notquiet-'):]}: [not-quiet-start] (the life started while the machine read busy: see quiet-{fn[len('notquiet-'):]}.log)")
    for (arm, nm), c in sorted(cells.items(), key=lambda kv: (kv[0][0] or "", kv[0][1])):
        flags = []
        if c.get("invariant_broken"):
            flags.append("INVARIANT " + c["invariant_broken"])
        if c["cpu_busy_tag"]:
            flags.append("[cpu-busy]")
        if not c["cache_n_all_equal"]:
            flags.append(f"cache_n {c['cache_n_min']}..{c['cache_n_max']}")
        print(f"  {arm}/{nm}: {'; '.join(flags) if flags else 'ok'} (finish {c['finish']}, io some {c['io_some0']}->{c['io_some1']}, load {c['load1']})")
    return 0


# ---- selftest: a mock server that answers the way the real one is read above -----------------------------------------

def _mock(port_holder):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    tok = lambda s: len(re.findall(r"\w+|[^\w\s]|\n", s))  # noqa: E731
    state = {"held": None, "lock": threading.Lock()}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.send({"total_slots": 1} if self.path == "/props" else {"status": "ok"})

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            b = json.loads(self.rfile.read(n))
            if self.path == "/tokenize":
                return self.send({"tokens": list(range(tok(b["content"])))})
            if self.path == "/v1/chat/completions":
                sysm, user = b["messages"][0]["content"], b["messages"][1]["content"]
                P = tok(sysm) + 6
                with state["lock"]:
                    cache_n = P if state["held"] == sysm else 0
                    state["held"] = sysm
                pn = P - cache_n + tok(user) + 13
                label = LETTERS[sum(map(ord, user)) % 7]
                ch = {"message": {"content": json.dumps({"label": label})}, "finish_reason": "stop"}
                if b.get("logprobs"):
                    ch["logprobs"] = {"content": [{"token": label, "logprob": -0.1, "top_logprobs": [{"token": label, "logprob": -0.1}]}]}
                time.sleep(0.002)
                return self.send({"choices": [ch], "timings": {
                    "prompt_n": pn, "cache_n": cache_n, "prompt_ms": 20 + 0.06 * pn, "cache_ms": 2.0, "predicted_n": 7, "predicted_ms": 0.02,
                    "constrained": {"arm": "jump", "next_calls": 0, "prefill_calls": 0, "next_after_calls": 0, "lead": 4}}})
            self.send({})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port_holder.append(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def cmd_selftest(_a):
    import tempfile

    ph = []
    srv = _mock(ph)
    out = tempfile.mkdtemp(prefix="item-ladder-selftest.")
    for arm in ("S1", "S5"):
        ns = argparse.Namespace(port=ph[0], out=out, arm=arm, scale="smoke", log=None, only=None, n=None, cells="default")
        # the mock has one slot: run the S1 plan
        rc = cmd_cells(ns)
        assert rc == 0, rc
    deep = tempfile.mkdtemp(prefix="item-ladder-selftest-deep.")
    rc = cmd_cells(argparse.Namespace(port=ph[0], out=deep, arm="S5", scale="smoke", log=None, only=None, n=None, cells="deep-m"))
    assert rc == 0, rc
    cmd_report(argparse.Namespace(out=deep))
    dcells = load_cells(deep)
    assert sorted(nm for _, nm in dcells) == ["dm13", "dm2048", "dm256", "dm256_again"], sorted(dcells)
    assert all(c["cache_n_median"] == c["P_asked"] for c in dcells.values()), [(c["cache_n_median"], c["P_asked"]) for c in dcells.values()]
    try:
        plan_cells("S1", "smoke", "deep-m")
        raise AssertionError("deep-m on S1 must be refused")
    except Refusal as e:
        assert e.code == 65, e.code
    cmd_report(argparse.Namespace(out=out))
    cells = load_cells(out)
    c = cells[("S1", "d8k")]
    assert c["cache_n_all_equal"] and c["prompt_n_median"] == 256, (c["cache_n_median"], c["prompt_n_median"])
    assert pct([1, 2, 3, 4], 50) == 2 and pct([1, 2, 3, 4], 90) == 4 and pct([], 50) is None
    a, b = linfit([1, 2, 3], [3, 5, 7])
    assert abs(a - 1) < 1e-9 and abs(b - 2) < 1e-9
    srv.shutdown()
    print("selftest ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cells")
    c.add_argument("--port", type=int, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--scale", default="full", choices=("full", "smoke"))
    c.add_argument("--cells", default="default", choices=("default", "deep-m"), help="the plan: the default ladder, or the item rows at the deep prefix (arm S5)")
    c.add_argument("--log", default=None)
    c.add_argument("--only", default=None, help="comma list of cell names (a shakedown: no result)")
    c.add_argument("--n", type=int, default=None, help="items per cell, replacing the plan's (a shakedown: no result)")
    q = sub.add_parser("quiet")
    q.add_argument("--wait", type=int, default=180)
    q.add_argument("--cpu-max", type=float, default=10.0)
    q.add_argument("--io-max", type=float, default=5.0)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    try:
        return {"cells": cmd_cells, "report": cmd_report, "selftest": cmd_selftest, "quiet": cmd_quiet}[a.cmd](a)
    except Refusal as e:
        print(f"item-ladder: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
