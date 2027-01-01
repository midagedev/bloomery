#!/usr/bin/env python3
"""A drafted round's time by part, from the `stat round` records a server under BLOOMERY_STEP_STATS=1 printed.

  round-times.py LOG [--bin B] [--from R]
  round-times.py --self-test

One table a number of draft walks and of the ids proposed from them (the verify runs one row more than those): each
part's mean, median and 90th percentile, us, the card's parts (events on the
engine's stream: launch latencies and waits for the host included) and then the engine thread's, each set with its
sum, which is one round. A round with no gap to the one before it (a request's first, a round after other work) is
left out of the table and counted. Then the first draft by the rows it runs, the ids the round before accepted and
one: it replays them. --from leaves out the first R records. Read-only.
"""
import argparse
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bloomery"))
import records  # noqa: E402

BIN = "bloomery-serve-qwen38"


def parts(f):
    """One record's parts in the round's order, the card's and the thread's; None for a round with no gap before it."""
    gap = "card_to_draft_us" if f["card_draft_us"] else "card_to_verify_us"
    if gap not in f or "host_turn_us" not in f:
        return None
    card = {}
    if f["card_draft_us"]:
        card["to_draft"] = f["card_to_draft_us"]
        card |= {f"draft {i}": float(d) for i, d in enumerate(f["card_draft_us"], 1)}
    card |= {"to_verify": f["card_to_verify_us"], "verify": f["card_verify_us"]}
    host = {k[5:-3]: v for k, v in f.items() if k.startswith("host_")}
    return card, host


def tables(recs):
    by, replay, apart, before = {}, {}, 0, None
    for f in recs:
        p, last, before = parts(f), before, f
        if p is None:
            apart += 1
            continue
        by.setdefault((len(f["card_draft_us"]), f["proposed"]), []).append((f, *p))
        if last is not None and "draft 1" in p[0]:
            replay.setdefault(last["accepted"] + 1, []).append(p[0]["draft 1"])
    return by, replay, apart


def show(by, replay, apart, left_out):
    for (n, proposed), rows in sorted(by.items()):
        accepted = sum(f["accepted"] for f, _, _ in rows) / len(rows)
        print(f"{n} drafts, {proposed} proposed: {len(rows)} rounds, {accepted:.2f} accepted a round")
        for title, at in (("card", 1), ("host", 2)):
            for name in [*rows[0][at], "sum"]:
                v = sorted(sum(r[at].values()) if name == "sum" else r[at][name] for r in rows)
                print(f"  {title} {name:<11}{statistics.fmean(v):9.1f} {statistics.median(v):9.1f} "
                      f"{v[min(len(v) - 1, len(v) * 9 // 10)]:9.1f}")
    for m, v in sorted(replay.items()):
        print(f"draft 1 over {m} rows: {statistics.fmean(v):.1f} {statistics.median(v):.1f}, {len(v)} rounds")
    print(f"mean, median, p90 in us; {apart} rounds with no gap before them, {left_out} no drafted round")


def read(path, bin_name):
    found = records.of_kind(records.read(path, bin_name), "stat round")
    recs = [r.fields for r in found if not r.loose]
    if len(recs) < len(found):
        print(f"{len(found) - len(recs)} `stat round` lines not whole, left out", file=sys.stderr)
    if not recs:
        sys.exit(f"round-times.py: no `stat round` record in {path} (BLOOMERY_STEP_STATS=1, one slot, a drafted load)")
    return recs


def self_test():
    host = "host_propose_us=1.0 host_queue_us=2.0 host_draft_wait_us=3.0 host_plan_us=4.0 host_launch_us=5.0 " \
           "host_serve_us=6.0 host_answer_us=0.5 host_read_wait_us=7.0 host_keep_us={k}"
    line = "stat round proposed={p} accepted={a} card_to_draft_us={g} card_draft_us=[20.0,30.5] " \
           "card_to_verify_us=4.0 card_verify_us=100.0 host_turn_us=9.0 " + host + " left_out={l}"
    first = "stat round proposed=2 accepted=0 card_draft_us=[1.0,1.0] card_to_verify_us=1.0 card_verify_us=1.0 " \
            + host.format(k="1.0") + " left_out=0"
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "log"
        log.write_text("\n".join(["a server's own line", first, line.format(p=2, a=1, g="10.0", k="8.0", l=0),
                                  line.format(p=2, a=2, g="30.0", k="10.0", l=3),
                                  line.format(p=1, a=1, g="30.0", k="10.0", l=0),
                                  line.format(p=2, a=2, g="30.0", k="10.0", l=3)[:90]]) + "\n")
        recs = read(log, BIN)
    by, replay, apart = tables(recs)
    rows = by.get((2, 2), [])
    got = {"rounds": (len(recs), apart), "tables": {k: len(v) for k, v in by.items()}, "replay": replay,
           "drafts": [r[1]["draft 2"] for r in rows],
           "card": [sum(r[1].values()) for r in rows], "host": [sum(r[2].values()) for r in rows]}
    want = {"rounds": (4, 1), "tables": {(2, 2): 2, (2, 1): 1}, "replay": {1: [20.0], 2: [20.0], 3: [20.0]},
            "drafts": [30.5, 30.5], "card": [164.5, 184.5], "host": [45.5, 47.5]}
    bad = {k: (got[k], w) for k, w in want.items() if got[k] != w}
    print(f"round-times self-test: {len(want) - len(bad)} of {len(want)} as built" + (f", not {bad}" if bad else ""))
    sys.exit(bool(bad))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("log", nargs="?")
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if not a.log:
        ap.error("a server's log, or --self-test")
    recs = read(a.log, a.bin)[a.start:]
    if not recs:
        sys.exit(f"round-times.py: no record from {a.start} on")
    by, replay, apart = tables(recs)
    show(by, replay, apart, sum(f["left_out"] for f in recs))
