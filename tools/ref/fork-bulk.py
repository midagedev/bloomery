#!/usr/bin/env python3
"""The bulk-classification run of docs/serving.md section 6, as a functional check (no lease, no timing).

  fork-bulk.py cached ADDR OUT    fork `base` (an instruction of about --base-tokens), fork `base+ex` from it (one
                                  example an image), then --items classification items by `"cache": "base+ex"`, a
                                  single-letter enum with `scores`, --width at a time; reads GET /cache and /metrics;
                                  clears `base` and shows `base+ex` still serving.
                                  Then the same items one at a time, each after every slot is erased, so each must
                                  restore the entry from the host (`restored`).
  fork-bulk.py whole  ADDR OUT    the same items, each the whole conversation, no `cache` field (a fresh server): first
                                  `split` (the conversation's base, then its example, sent as requests of their own so the
                                  prefix is fed in the same two pieces a fork feeds it), then the slots erased and the
                                  prompt cache cleared, then `whole` (the conversation's first request carries it all).
  fork-bulk.py compare OUT        the runs side by side: content, picked label, option labels and logits.

Everything it prints is a reading of one run: `prompt_ms`/`cache_ms` per item are side readings, not a result.
Python 3 standard library only.
"""
import argparse
import base64
import concurrent.futures
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

LABELS = ["A", "B", "C", "D", "E"]
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "ticket",
        "schema": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": LABELS}},
            "required": ["label"],
        },
    },
}
KWARGS = {"enable_thinking": False}
TOPICS = [
    "a double charge", "a refund", "a card that expired", "a missing invoice", "a failed update", "a crash on start",
    "a slow page", "a broken link", "a parcel that is late", "a wrong address", "a damaged box", "a lost parcel",
    "a locked account", "a reset email that never came", "a changed password", "a deleted profile", "a price question",
    "a feature request", "a compliment", "a press enquiry",
]
TICKETS = [
    "I was charged twice for March and want one of the payments back.",
    "The app closes by itself as soon as I open the settings page.",
    "My parcel was due on Monday and the tracking page has not moved for six days.",
    "I cannot log in: the reset email never arrives in my inbox.",
    "Please send me a copy of last quarter's invoice for our accounting.",
    "After the update the export button does nothing at all.",
    "The courier left the box at the wrong door and it is soaked through.",
    "My account was locked after I changed my phone number.",
    "Do you have a student price for the yearly plan?",
    "The card on file expired and the renewal failed without a warning.",
    "Search returns an empty page whenever I use an accent in the query.",
    "I ordered two items and only one of them arrived.",
    "Someone else seems to be using my login, I see sessions I do not know.",
    "I would like the dark theme to follow the system setting.",
    "The refund you promised ten days ago has not reached my bank.",
    "The upload bar reaches one hundred percent and then the file is gone.",
    "The delivery note lists a street I moved away from last year.",
    "I cannot remember which email I signed up with.",
    "Thank you, the new release fixed my problem.",
    "Your price list on the website and in the app differ by a few euros.",
]


def call(base, path, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            status = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        status = e.code
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    return status, value, time.time() - t0


def ntok(base, text):
    status, v, _ = call(base, "/tokenize", {"content": text, "add_special": False})
    if status != 200:
        sys.exit(f"fork-bulk.py: /tokenize {status}: {v}")
    return len(v["tokens"])


def instruction(base, want):
    head = (
        "You route customer support tickets. Answer with one JSON object {\"label\": X} where X is one letter.\n"
        "A is billing, B is a technical fault, C is shipping, D is account access, E is none of these.\n"
    )
    lines, i = [], 0
    while True:
        i += 1
        lines.append(
            f"Rule {i}: a ticket about {TOPICS[i % len(TOPICS)]} goes to class {LABELS[i % 5]}, unless it also "
            f"names {TOPICS[(i * 7 + 3) % len(TOPICS)]}, which goes to class {LABELS[(i * 3) % 5]}."
        )
        if i % 8 == 0:
            text = head + "\n".join(lines)
            if ntok(base, text) >= want:
                return text


def png(w, h):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw += bytes(((x * 5) % 256, (y * 3) % 256, ((x ^ y) * 4) % 256))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


def conversation(base_text, image_url):
    """The messages every item continues: the instruction, then one example that is an image."""
    return [
        {"role": "system", "content": base_text},
        {"role": "user", "content": "These are the rules. Examples follow, then the tickets."},
        {"role": "assistant", "content": "Ready for the examples."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Example, class D: the screenshot of a locked-account notice."},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        },
    ]


def item_messages(text):
    return [
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Ticket: " + text},
    ]


def item_body(messages, cache=None):
    body = {
        "messages": messages,
        "response_format": SCHEMA,
        "scores": True,
        "max_tokens": 24,
        "temperature": 0,
        "chat_template_kwargs": KWARGS,
    }
    if cache is not None:
        body["cache"] = cache
    return body


def answer_of(index, status, v, wall):
    row = {"item": index, "status": status, "wall_s": round(wall, 3)}
    if status != 200:
        row["error"] = v
        return row
    choice = v["choices"][0]
    row["content"] = choice["message"]["content"]
    row["finish_reason"] = choice["finish_reason"]
    row["scores"] = choice.get("scores")
    row["usage"] = v.get("usage")
    row["timings"] = v.get("timings")
    return row


def run_items(base, name, width, count, messages_for):
    def one(i):
        status, v, wall = call(base, "/v1/chat/completions", item_body(messages_for(i), name))
        return answer_of(i, status, v, wall)

    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
        return list(pool.map(one, range(count)))


def run_items_at(base, name, i, messages_for):
    """Item `i` alone, as run_items does for a list of one."""
    status, v, wall = call(base, "/v1/chat/completions", item_body(messages_for(i), name))
    return [answer_of(i, status, v, wall)]


def erase_all(base, slots):
    for i in range(slots):
        status, v, _ = call(base, f"/slots/{i}?action=erase", {})
        if status != 200:
            sys.exit(f"fork-bulk.py: erase of slot {i}: {status} {v}")


def option_logits(row):
    scores = (row.get("scores") or [{}])[0]
    return scores.get("picked"), [(o["label"], o["logit"]) for o in scores.get("options", [])]


def margin(row):
    """The gap between the two largest option logits of the item's first score."""
    logits = sorted((o for _, o in option_logits(row)[1]), reverse=True)
    return logits[0] - logits[1] if len(logits) > 1 else float("inf")


def diff_rows(names, xs, ys):
    """Per item: same content, picked label and option labels, and the largest logit difference.

    Returns (strict, explained, worst, flips): `strict` when every item is the same; `explained` when each item that
    differs is a flip the logits' own shift can cause: its two gaps together (the picked pair's gap in one run and in
    the other) are at most twice the item's largest logit difference d, since the gap moves by at most 2 d."""
    strict = len(xs) == len(ys)
    explained = strict
    worst = 0.0
    flips = 0
    for x, y in zip(xs, ys):
        px, lx = option_logits(x)
        py, ly = option_logits(y)
        same = x["content"] == y["content"] and px == py and [l for l, _ in lx] == [l for l, _ in ly]
        d = max((abs(p - q) for (_, p), (_, q) in zip(lx, ly)), default=0.0)
        worst = max(worst, d)
        note = "same"
        if not same:
            strict = False
            flips += 1
            gaps = margin(x) + margin(y)
            inside = [l for l, _ in lx] == [l for l, _ in ly] and gaps <= 2 * d
            explained = explained and inside
            note = f"DIFFERENT (gaps {margin(x):.3f}+{margin(y):.3f} {'<=' if inside else '>'} 2 d = {2 * d:.3f})"
        print(
            f"item {x['item']:2d}: {names[0]} {x['content']!r} {names[1]} {y['content']!r} picked {px}/{py} "
            f"max|dlogit|={d:.5f} {note}"
        )
    return strict, explained, worst, flips


def summary(label, rows):
    """Mean, median and largest of what the items' timings say: side readings, no lease."""
    for key in ("prompt_n", "cache_n", "prompt_ms", "cache_ms"):
        v = sorted(float((r.get("timings") or {}).get(key) or 0.0) for r in rows)
        print(f"  {label:9s} {key:9s} mean {sum(v) / len(v):9.3f} median {v[len(v) // 2]:9.3f} max {v[-1]:9.3f}  [side reading, no lease]")
    v = sorted(r["wall_s"] * 1e3 for r in rows)
    print(f"  {label:9s} wall_ms   mean {sum(v) / len(v):9.3f} median {v[len(v) // 2]:9.3f} max {v[-1]:9.3f}  [side reading, no lease]")


def metric(base, name):
    status, text, _ = call(base, "/metrics")
    for line in str(text).splitlines():
        if line.startswith("llamacpp:" + name + " "):
            return float(line.split()[-1])
    return None


def show(label, value):
    print(f"{label}: {json.dumps(value, sort_keys=True)}")


def cached(a):
    base = a.addr
    image = "data:image/png;base64," + base64.b64encode(png(224, 224)).decode()
    text = instruction(base, a.base_tokens)
    show("base text tokens", ntok(base, text))
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok = ok and passed
        print(f"check {name}: {'PASS' if passed else 'FAIL'} {detail}")

    misses0 = metric(base, "prepared_image_misses_total")
    s, made_base, wall = call(
        base,
        "/cache/fork",
        {
            "name": "base",
            "label": "router base",
            "append": {"messages": conversation(text, image)[:2]},
            "chat_template_kwargs": KWARGS,
        },
    )
    show(f"fork base ({s}, wall {wall:.2f} s)", made_base)
    check("fork_base_is_200", s == 200)
    s, made_ex, wall = call(
        base,
        "/cache/fork",
        {
            "name": "base+ex",
            "from": "base",
            "label": "router base with one image example",
            "append": {"messages": conversation(text, image)[2:]},
            "chat_template_kwargs": KWARGS,
        },
    )
    show(f"fork base+ex ({s}, wall {wall:.2f} s)", made_ex)
    check("fork_ex_is_200", s == 200)
    if not ok:
        sys.exit(1)
    entry = made_ex["tokens"]
    check("ex_parent_is_base", made_ex["parent"] == "base")
    check(
        "ex_tokens_are_base_plus_appended",
        entry == made_base["tokens"] + made_ex["appended_tokens"],
        f"{entry} = {made_base['tokens']} + {made_ex['appended_tokens']}",
    )
    check("ex_encoded_an_image", made_ex["timings"]["encode_ms"] > 0, f"encode_ms={made_ex['timings']['encode_ms']}")
    misses1 = metric(base, "prepared_image_misses_total")
    hits1 = metric(base, "prepared_image_hits_total")

    full = conversation(text, image)
    rows = run_items(base, "base+ex", a.width, a.items, lambda i: item_messages(TICKETS[i % len(TICKETS)]))
    misses2 = metric(base, "prepared_image_misses_total")
    hits2 = metric(base, "prepared_image_hits_total")
    for r in rows:
        t = r.get("timings") or {}
        print(
            f"item {r['item']:2d}: status={r['status']} content={r.get('content')!r} cache_n={t.get('cache_n')} "
            f"prompt_n={t.get('prompt_n')} prompt_ms={t.get('prompt_ms')} cache_ms={t.get('cache_ms')} "
            f"wall_s={r['wall_s']}  [side reading, no lease]"
        )
    check("items_all_200", all(r["status"] == 200 for r in rows))
    cache_ns = [(r.get("timings") or {}).get("cache_n") for r in rows]
    # A slot that served an item holds its sequence, and the next item's own opening is the same few positions:
    # a slot reuses its own longer match before the entry's, so cache_n is the entry or the entry and that lead.
    check(
        "items_cache_n_covers_the_entry",
        all(n is not None and n >= entry for n in cache_ns),
        f"entry={entry} cache_n values={sorted(set(map(str, cache_ns)))}",
    )
    prompt_ns = [(r.get("timings") or {}).get("prompt_n") for r in rows]
    prompts = [(r.get("usage") or {}).get("prompt_tokens") for r in rows]
    check(
        "items_prompt_n_is_the_prompt_less_cache_n",
        all(p is not None and n is not None and c is not None and p - c == n for p, n, c in zip(prompts, prompt_ns, cache_ns)),
        f"prompt_tokens-cache_n vs prompt_n: {[(p - c if p and c else None, n) for p, n, c in zip(prompts, prompt_ns, cache_ns)][:3]}...",
    )
    check(
        "items_fed_no_image_positions",
        all(n is not None and n < 64 for n in prompt_ns),
        f"max prompt_n={max(n for n in prompt_ns if n is not None)}",
    )
    check(
        "encoder_ran_for_the_fork_only",
        misses1 == misses2 and misses1 is not None,
        f"prepared_image_misses_total before/after forks/items = {misses0}/{misses1}/{misses2}; hits {hits1}->{hits2}",
    )
    check("items_scores_present", all(r.get("scores") for r in rows))

    # The same items once more, each after every slot is erased: the entry is the only thing that can serve it.
    restored = []
    for i in range(a.items):
        erase_all(base, a.slots)
        restored += run_items_at(base, "base+ex", i, lambda i: item_messages(TICKETS[i % len(TICKETS)]))
    for r in restored:
        t = r.get("timings") or {}
        print(
            f"restored item {r['item']:2d}: status={r['status']} content={r.get('content')!r} cache_n={t.get('cache_n')} "
            f"prompt_n={t.get('prompt_n')} prompt_ms={t.get('prompt_ms')} cache_ms={t.get('cache_ms')} "
            f"wall_s={r['wall_s']}  [side reading, no lease]"
        )
    r_cache = [(r.get("timings") or {}).get("cache_n") for r in restored]
    r_prompt = [(r.get("timings") or {}).get("prompt_n") for r in restored]
    r_used = [(r.get("usage") or {}).get("prompt_tokens") for r in restored]
    check("restored_items_all_200", all(r["status"] == 200 for r in restored))
    check("restored_items_cache_n_is_the_entry", all(n == entry for n in r_cache), f"entry={entry} cache_n={sorted(set(map(str, r_cache)))}")
    check(
        "restored_items_prompt_n_is_the_prompt_less_the_entry",
        all(p is not None and n is not None and p - entry == n for p, n in zip(r_used, r_prompt)),
    )
    print("restored vs slot-own (the same items, the entry restored from the host against the slot's own sequence):")
    same, _, worst, _ = diff_rows(("restored", "slot-own"), restored, rows)
    check("restored_items_equal_the_slot_own_items", same and worst == 0.0, f"max |dlogit| over all options {worst:.5f}")
    misses3 = metric(base, "prepared_image_misses_total")
    hits3 = metric(base, "prepared_image_hits_total")
    check("restored_items_ran_no_encoder", misses3 == misses2, f"misses {misses2}->{misses3}; hits {hits2}->{hits3}")

    s, tree, _ = call(base, "/cache")
    show("GET /cache entries", [{k: e.get(k) for k in ("id", "name", "parent", "parent_alive", "tokens", "bytes", "pinned", "children", "message_count", "messages_bytes") if k in e} for e in tree["entries"] if e.get("name")])
    s, cleared, _ = call(base, "/cache/clear", {"names": ["base"]})
    show(f"clear base ({s})", cleared)
    check("clear_base_is_200", s == 200)
    s, tree, _ = call(base, "/cache")
    ex = [e for e in tree["entries"] if e.get("name") == "base+ex"]
    check("ex_survives_with_parent_gone", len(ex) == 1 and ex[0].get("parent_alive") is False, str(ex[:1]))
    # Every slot erased: the entry (its parent gone) is the only thing that can serve the items.
    after = []
    for i in range(2):
        erase_all(base, a.slots)
        after += run_items_at(base, "base+ex", i, lambda i: item_messages(TICKETS[i]))
    for r in after:
        t = r.get("timings") or {}
        print(f"after-clear item {r['item']}: status={r['status']} content={r.get('content')!r} cache_n={t.get('cache_n')} prompt_n={t.get('prompt_n')}")
    check("items_after_clear_serve_from_ex", all(r["status"] == 200 and (r["timings"] or {}).get("cache_n") == entry for r in after))
    s, gone, _ = call(base, "/v1/chat/completions", item_body(item_messages("x"), "base"))
    check("a_cleared_name_is_404_cache_not_found", s == 404 and gone["error"]["type"] == "cache_not_found", f"{s} {gone}")
    with open(a.out + "/cached.json", "w") as f:
        json.dump({"entry": entry, "rows": rows, "restored": restored, "base": made_base, "ex": made_ex}, f)
    print("fork-bulk cached:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def whole(a):
    base = a.addr
    image = "data:image/png;base64," + base64.b64encode(png(224, 224)).decode()
    text = instruction(base, a.base_tokens)
    full = conversation(text, image)
    body = lambda messages: {"messages": messages, "max_tokens": 1, "temperature": 0, "chat_template_kwargs": KWARGS}

    def show_rows(label, rows):
        for r in rows:
            t = r.get("timings") or {}
            print(f"{label} {r['item']:2d}: status={r['status']} content={r.get('content')!r} cache_n={t.get('cache_n')} prompt_n={t.get('prompt_n')}")

    # `split`: the base and then the base with its example as requests of their own, so the prefix is fed in the
    # pieces a fork feeds it (the text, then the call that carries the image), then the items whole.
    for part in (full[:2], full):
        s, v, _ = call(base, "/v1/chat/completions", body(part))
        t = (v.get("timings") or {}) if s == 200 else {}
        print(f"split prime {len(part)} messages: status={s} cache_n={t.get('cache_n')} prompt_n={t.get('prompt_n')}")
        if s != 200:
            sys.exit(1)
    split = run_items(base, None, a.width, a.items, lambda i: full + item_messages(TICKETS[i % len(TICKETS)]))
    show_rows("split", split)
    # Nothing of the split arm may serve the whole arm.
    erase_all(base, a.slots)
    s, cleared, _ = call(base, "/cache/clear", {"kind": "prompt"})
    print(f"clean state before the whole arm: clear {s} {json.dumps(cleared, sort_keys=True)[:200]}")
    rows = run_items(base, None, a.width, a.items, lambda i: full + item_messages(TICKETS[i % len(TICKETS)]))
    show_rows("whole", rows)
    with open(a.out + "/whole.json", "w") as f:
        json.dump({"rows": rows, "split": split}, f)
    sys.exit(0 if all(r["status"] == 200 for r in rows + split) else 1)


def compare(a):
    c = json.load(open(a.out + "/cached.json"))
    w = json.load(open(a.out + "/whole.json"))
    ok = True
    print("per-item cost by arm:")
    for label, rows in (("slot-own", c["rows"]), ("restored", c["restored"]), ("split", w["split"]), ("whole", w["rows"])):
        summary(label, rows)
    # The cache's own claim is exact: the entry restored from the host gives the slot's own sequence's logits. Two feeds of
    # the same ids differ by the engine's own numerics (the pieces a prompt is fed in), so against another feed the
    # items must agree but for flips inside that shift.
    for title, names, xs, ys, name in (
        ("cached (slot-own) vs the whole conversations", ("cached", "whole"), c["rows"], w["rows"], "items_agree_with_the_whole_conversations"),
        ("cached (slot-own) vs the whole conversations after a split prime", ("cached", "split"), c["rows"], w["split"], "items_agree_with_the_split_whole"),
        ("split vs whole (two feeds with no cache field involved)", ("split", "whole"), w["split"], w["rows"], "two_plain_feeds_agree"),
        ("restored vs the whole conversations", ("restored", "whole"), c["restored"], w["rows"], "restored_items_agree_with_the_whole_conversations"),
    ):
        print(title + ":")
        strict, explained, worst, flips = diff_rows(names, xs, ys)
        print(
            f"check {name}: {'PASS' if explained else 'FAIL'} ({flips} of {len(xs)} items flip; every flip inside the logits' "
            f"own shift: {explained}; max |dlogit| over all options {worst:.5f})"
        )
        ok = ok and explained
    if a.also:
        prev = json.load(open(a.also + "/whole.json"))
        print("whole vs the earlier run's whole (the same arm twice, a fresh server each):")
        strict, _, worst, _ = diff_rows(("whole", "earlier"), w["rows"], prev["rows"])
        print(f"reading whole_vs_earlier_whole: {'same' if strict and worst == 0.0 else 'DIFFERENT'} (max |dlogit| over all options {worst:.5f})")
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("cached", cached), ("whole", whole)):
        s = sub.add_parser(name)
        s.add_argument("addr", help="http://host:port")
        s.add_argument("out")
        s.add_argument("--base-tokens", type=int, default=2000)
        s.add_argument("--items", type=int, default=20)
        s.add_argument("--width", type=int, default=2)
        s.add_argument("--slots", type=int, default=2)
        s.set_defaults(fn=fn)
    s = sub.add_parser("compare")
    s.add_argument("out")
    s.add_argument("--also", help="another run's out dir whose whole.json is read as the arm run twice")
    s.set_defaults(fn=compare)
    a = p.parse_args()
    a.fn(a)


main()
