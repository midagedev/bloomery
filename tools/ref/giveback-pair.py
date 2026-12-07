#!/usr/bin/env python3
"""The K/V give-back's pair (cache046 give1, docs/cards/cache046-giveback-pair.card).

  giveback-pair.py hook      the client one `just depth-serve` call runs after its timed request
                             (DEPTH_SERVE_AFTER): on the server that answered the short request first, a long
                             request (L1, which demotes card experts for its K/V pages), the short request again
                             (S1, after the reset that may give them back), and the long request again (L2).
  giveback-pair.py table OFF_LOG RESET_LOG
                             the two calls' logs (`--kv-giveback off`, `--kv-giveback reset`) as one table, from
                             their `ROW` and `PAIR` lines, with the card's verdict rules.

The hook's environment is the runner's (BLOOMERY_SESSION_URL, BLOOMERY_SESSION_STDERR) and the card's:
  GIVEBACK_PAIR_ARM     off | reset, the setting of the call's `--kv-giveback` (named in every line)
  GIVEBACK_PAIR_IDS     the prose ids file the call's timed request reads (DEPTH_SERVE_IDS or the profile's); the
                        long prompt is that corpus tiled to GIVEBACK_PAIR_LONG ids, the short one its first
                        GIVEBACK_PAIR_SHORT, so S1 is S0's prompt
  GIVEBACK_PAIR_SHORT   short prompt ids, default 512 (the runner's D)
  GIVEBACK_PAIR_LONG    long prompt ids, default 98000 (past the floor 8192 by ~89,900 positions)
  GIVEBACK_PAIR_N       short request's n_predict, default 128 (the runner's N)
  GIVEBACK_PAIR_NLONG   long request's n_predict, default 8
  GIVEBACK_PAIR_BOUND   seconds one request may take, default 1200

Every request is a /completion with cache_prompt false, temperature 0, ignore_eos: the server resets the sequence at
its start (no prefix to keep), which is where the give-back runs. A line is `PAIR <arm> <req> D=<D> N=<N> pp_ms=
pp_tps= tg_tps= wall_ms= cache_n=`: pp and tg are the server's own timings (llama-server's, as the runner's rows),
wall_ms the client's clock over the whole exchange. The server's `kv_giveback reset` and `elastic` lines the request
caused follow it as `PAIR-LOG <arm> <req> <line>`. A request whose prompt_n, cache_n or predicted_n is not what was
sent ends the hook with rc 1 and its reason.
"""

import json
import os
import re
import sys
import time
import urllib.request

NOISE = 2.4  # %: 1.96 * 0.85 % * sqrt(2), the card's single-pair interval [derived, ink2floor-ab.card sd]


def env_int(name, default):
    return int(os.environ.get(name, default))


def post(url, ids, n_predict, bound):
    body = json.dumps(
        {
            "prompt": ids,
            "n_predict": n_predict,
            "temperature": 0,
            "top_k": 1,
            "ignore_eos": True,
            "cache_prompt": False,
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(
        url + "/completion", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=bound) as r:
        resp = json.load(r)
    return resp["timings"], (time.monotonic() - t0) * 1e3


def hook():
    arm = os.environ["GIVEBACK_PAIR_ARM"]
    if arm not in ("off", "reset"):
        sys.exit(f"GIVEBACK_PAIR_ARM is off or reset, got {arm!r}")
    url = os.environ["BLOOMERY_SESSION_URL"]
    log = os.environ["BLOOMERY_SESSION_STDERR"]
    corpus = [int(x) for x in open(os.environ["GIVEBACK_PAIR_IDS"]).read().split()]
    short, long_, n, nlong = (
        env_int("GIVEBACK_PAIR_SHORT", 512),
        env_int("GIVEBACK_PAIR_LONG", 98000),
        env_int("GIVEBACK_PAIR_N", 128),
        env_int("GIVEBACK_PAIR_NLONG", 8),
    )
    bound = env_int("GIVEBACK_PAIR_BOUND", 1200)
    tile = lambda d: [corpus[i % len(corpus)] for i in range(d)]
    short_ids, long_ids = tile(short), tile(long_)
    if short_ids != corpus[:short]:
        sys.exit("the short prompt is not the corpus's first ids: the runner's request would differ")
    seen = os.path.getsize(log)
    rc = 0
    for req, ids, np_ in (("L1", long_ids, nlong), ("S1", short_ids, n), ("L2", long_ids, nlong)):
        t, wall = post(url, ids, np_, bound)
        why = ""
        if t["prompt_n"] != len(ids):
            why = f"prompt_n {t['prompt_n']}, not {len(ids)}"
        elif t.get("cache_n", 0) != 0:
            why = f"cache_n {t['cache_n']}: the prompt was not processed whole"
        elif t["predicted_n"] != np_:
            why = f"predicted_n {t['predicted_n']}, not {np_}"
        print(
            f"PAIR {arm} {req} D={len(ids)} N={np_} pp_ms={t['prompt_ms']:.1f} "
            f"pp_tps={t['prompt_per_second']:.3f} tg_tps={t['predicted_per_second']:.3f} "
            f"wall_ms={wall:.1f} cache_n={t.get('cache_n', 0)}",
            flush=True,
        )
        with open(log, "rb") as f:
            f.seek(seen)
            new = f.read().decode("utf-8", "replace")
        seen += len(new.encode())
        for line in new.splitlines():
            if line.startswith(("kv_giveback reset", "elastic ", "stat elastic")):
                print(f"PAIR-LOG {arm} {req} {line}", flush=True)
        if why:
            print(f"PAIR-FAIL {arm} {req}: {why}", flush=True)
            rc = 1
            break
    return rc


def rows(path):
    """The sitting's own rows: S0 from the runner's ROW line (D=short, the first request), the pair's from PAIR."""
    out, logs = {}, {}
    for line in open(path):
        m = re.match(r"ROW r\d+ \S.* D=(\d+) \| tg_tok/s ([\d.]+) \| pp_tok/s ([\d.]+) \|", line)
        if m and "S0" not in out:
            out["S0"] = {"D": int(m[1]), "tg_tps": float(m[2]), "pp_tps": float(m[3])}
        m = re.match(
            r"PAIR (\w+) (\w+) D=(\d+) N=(\d+) pp_ms=([\d.]+) pp_tps=([\d.]+) tg_tps=([\d.]+) wall_ms=([\d.]+)",
            line,
        )
        if m:
            out[m[2]] = {
                "D": int(m[3]),
                "pp_ms": float(m[5]),
                "pp_tps": float(m[6]),
                "tg_tps": float(m[7]),
                "wall_ms": float(m[8]),
            }
        m = re.match(r"PAIR-LOG \w+ (\w+) kv_giveback reset wall_ms=([\d.]+) moves=(\d+)", line)
        if m:
            logs.setdefault(m[1], []).append((float(m[2]), int(m[3])))
        if re.match(r"PAIR-LOG \w+ \w+ elastic ", line) or "PAIR-FAIL" in line:
            logs.setdefault("lines", []).append(line.rstrip())
    return out, logs


def pct(a, b):
    return (a / b - 1) * 100


def table(off_log, reset_log):
    off, off_l = rows(off_log)
    rst, rst_l = rows(reset_log)
    need = ["S0", "L1", "S1", "L2"]
    for name, r in (("off", off), ("reset", rst)):
        miss = [k for k in need if k not in r]
        if miss:
            sys.exit(f"the {name} log holds no {miss}: the call did not finish (see PAIR-FAIL lines)")
    print(f"{'':16}{'off':>14}{'reset':>14}{'reset/off %':>14}")

    def line(label, key, fld, fmt):
        a, b = off[key][fld], rst[key][fld]
        print(f"{label:16}{fmt % a:>14}{fmt % b:>14}{pct(b, a):>+14.2f}")
        return pct(b, a)

    line("S0 tg tok/s", "S0", "tg_tps", "%.3f")
    line("S0 pp tok/s", "S0", "pp_tps", "%.3f")
    n1 = line("L1 wall s", "L1", "wall_ms", "%.1f")
    line("L1 pp tok/s", "L1", "pp_tps", "%.3f")
    line("S1 tg tok/s", "S1", "tg_tps", "%.3f")
    line("S1 pp tok/s", "S1", "pp_tps", "%.3f")
    line("L2 pp tok/s", "L2", "pp_tps", "%.3f")
    w2 = line("L2 wall ms", "L2", "wall_ms", "%.1f")
    print()
    s1 = {}
    for name, r in (("off", off), ("reset", rst)):
        s1[name] = (pct(r["S1"]["tg_tps"], r["S0"]["tg_tps"]), pct(r["S1"]["pp_tps"], r["S0"]["pp_tps"]))
        print(f"S1 against its own S0 ({name}): tg {s1[name][0]:+.2f} %, pp {s1[name][1]:+.2f} %")
    n0 = pct(rst["S0"]["tg_tps"], off["S0"]["tg_tps"])
    print(
        f"noise pairs (the two servers answer the same request on the same pool): S0 tg {n0:+.2f} %, "
        f"L1 wall {n1:+.2f} % (the card's interval {NOISE} %)"
    )
    for name, logs in (("off", off_l), ("reset", rst_l)):
        for req in ("L1", "S1", "L2"):
            for wall, moves in logs.get(req, []):
                print(f"reset wall in {name}, at the start of {req}: {wall:.1f} ms, {moves} moves")
    for line_ in rst_l.get("lines", []) + off_l.get("lines", []):
        print(line_)
    i_ok = abs(s1["reset"][0]) <= NOISE and abs(s1["reset"][1]) <= NOISE
    ii_ok = w2 <= NOISE
    void = abs(n0) > NOISE or abs(n1) > NOISE
    print()
    print(f"(i) reset's S1 within {NOISE} % of its fresh S0 (tg and pp): {'yes' if i_ok else 'NO'}")
    print(f"(ii) reset's L2 wall not slower than off's beyond {NOISE} %: {'yes' if ii_ok else 'NO'} ({w2:+.2f} %)")
    print(f"sitting noise inside {NOISE} %: {'yes' if not void else 'NO: repeat before any verdict'}")
    print(
        "verdict: "
        + ("decide-in for default=reset" if i_ok and ii_ok and not void else "the default stays off")
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "hook":
        sys.exit(hook())
    if len(sys.argv) == 4 and sys.argv[1] == "table":
        sys.exit(table(sys.argv[2], sys.argv[3]))
    sys.exit(__doc__)
