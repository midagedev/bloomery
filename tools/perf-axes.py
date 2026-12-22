#!/usr/bin/env python3
"""The decode axes of docs/perf-method.md priced for one model on one machine.

usage: perf-axes.py SHEET.json | --self-test

A sheet holds today's terms and, per axis, the terms' values at that axis's ceiling:
  now   card_gb (bytes the card reads a step), card_peak_gbs (plain-read rate), card_extra_ms (step time beyond bytes / peak),
        host_ms (the host leg), overlap (0 the legs wait for each other, 1 the shorter one is hidden), spec (tokens kept a pass over
        the pass's cost against a plain step; 1 = no drafter)
  axes  name -> {"set": {term: value}, "basis": text} or {"unknown": what has to be measured}
Every output is derived from the sheet: a model of the step, never a measurement.
"""
import json
import sys

TERMS = ("card_gb", "card_peak_gbs", "card_extra_ms", "host_ms", "overlap", "spec")


def step_ms(t):
    card = t["card_gb"] / t["card_peak_gbs"] * 1e3 + t["card_extra_ms"]
    host = t["host_ms"]
    return card + host - t["overlap"] * min(card, host)


def rate(t):
    return 1e3 / step_ms(t) * t["spec"]


def check(sheet):
    now = sheet["now"]
    if set(now) != set(TERMS):
        raise SystemExit(f"perf-axes: `now` must name exactly {', '.join(TERMS)}")
    if not 0 <= now["overlap"] <= 1 or min(now["card_gb"], now["card_peak_gbs"], now["spec"]) <= 0:
        raise SystemExit("perf-axes: overlap is 0..1; card_gb, card_peak_gbs and spec are above 0")
    owner = {}
    for name, a in sheet["axes"].items():
        if ("set" in a) == ("unknown" in a):
            raise SystemExit(f"perf-axes: axis {name!r} needs one of `set` and `unknown`")
        for k in a.get("set", {}):
            if k not in TERMS:
                raise SystemExit(f"perf-axes: axis {name!r} sets {k!r}, no term of the step")
            if k in owner:
                raise SystemExit(f"perf-axes: {name!r} and {owner[k]!r} both set {k!r}: one term has one axis")
            owner[k] = name


def table(sheet):
    now = sheet["now"]
    known = {n: a["set"] for n, a in sheet["axes"].items() if "set" in a}
    full = dict(now)
    for s in known.values():
        full.update(s)
    rows = []
    for n, s in known.items():
        rest = dict(now)
        for m, o in known.items():
            if m != n:
                rest.update(o)
        rows.append((n, rate({**now, **s}) / rate(now) - 1, 1 - rate(rest) / rate(full)))
    return rate(now), rate(full), sorted(rows, key=lambda r: -r[2])


def self_test():
    now = dict(card_gb=1.0, card_peak_gbs=1000.0, card_extra_ms=1.0, host_ms=2.0, overlap=1.0, spec=1.0)
    assert step_ms(now) == 2.0
    assert step_ms({**now, "overlap": 0.0}) == 4.0
    sheet = {"now": now, "axes": {"fixed": {"set": {"card_extra_ms": 0.0}, "basis": ""}, "place": {"set": {"host_ms": 0.0}, "basis": ""}}}
    check(sheet)
    r, full, rows = table(sheet)
    by = {n: (a, b) for n, a, b in rows}
    # Equal legs: each axis alone is worth 0 under the other's shadow, and together they double the rate.
    assert (r, full) == (500.0, 1000.0) and by == {"fixed": (0.0, 0.5), "place": (0.0, 0.5)}
    for bad in ({"set": {"nope": 1}}, {}, {"set": {"host_ms": 1.0}, "unknown": "x"}):
        try:
            check({"now": now, "axes": {"a": bad}})
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad}")
    print("perf-axes: self-test ok")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--self-test":
        return self_test()
    with open(sys.argv[1]) as f:
        sheet = json.load(f)
    check(sheet)
    r, full, rows = table(sheet)
    print(f"{sheet['model']} | {sheet['machine']} | {sheet['conditions']}")
    print(f"model of today's step: {r:.1f} tok/s (measured {sheet['measured_tok_s']})  known axes at their ceilings: {full:.1f} tok/s  [derived]")
    print(f"{'axis':<24}{'alone':>9}{'lost if left':>14}  basis")
    for n, a, b in rows:
        print(f"{n:<24}{a:>+8.0%}{b:>13.0%}  {sheet['axes'][n]['basis']}")
    for n, a in sheet["axes"].items():
        if "unknown" in a:
            print(f"{n:<24}{'unknown':>9}{'':>14}  measure: {a['unknown']}")


if __name__ == "__main__":
    main()
