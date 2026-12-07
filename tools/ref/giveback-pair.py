#!/usr/bin/env python3
"""The K/V give-back's pair (cache046 give1 and givefix; docs/cards/cache046-giveback-pair.card, ...-pair2.card).

  giveback-pair.py hook [--order ORDER]
                             the client one `just depth-serve` call runs after its timed request
                             (DEPTH_SERVE_AFTER): on the server that answered the short request first (S0), the
                             requests of ORDER, a word of `S` (short) and `L` (long, which demotes card experts for
                             its K/V pages), sent in that order. `LSL` (the default, GIVEBACK_PAIR_ORDER) is the
                             first pair: L1, S1 (after the reset that may give the experts back), L2. `SLSS` is the
                             second: S1 (the server's second short request, the first-request bias out), L1, S2
                             (after the reset), S3 (after a reset that gives nothing back). A request is named
                             by its kind and the count of its kind in ORDER: S0 is the runner's, so ORDER's first
                             `S` is S1, its first `L` is L1.
  giveback-pair.py table OFF_LOG RESET_LOG
                             the two calls' logs (`--kv-giveback off`, `--kv-giveback reset`) as one table, from
                             their `ROW` and `PAIR` lines, with the card's rules: the first pair's verdict for
                             `LSL`, the second pair's readings (b, X_a, X_b) for any order with a short request
                             before and one after the first long one. Both calls must carry the same requests.
  giveback-pair.py --self-test
                             the hook against a stub server and the table against canned logs, no box, no card.

The hook's environment is the runner's (BLOOMERY_SESSION_URL, BLOOMERY_SESSION_STDERR) and the card's:
  GIVEBACK_PAIR_ARM     off | reset, the setting of the call's `--kv-giveback` (named in every line)
  GIVEBACK_PAIR_ORDER   the request order, default LSL (`--order` overrides it)
  GIVEBACK_PAIR_IDS     the prose ids file the call's timed request reads (DEPTH_SERVE_IDS or the profile's); the
                        long prompt is that corpus tiled to GIVEBACK_PAIR_LONG ids, the short one its first
                        GIVEBACK_PAIR_SHORT, so every short request is S0's prompt
  GIVEBACK_PAIR_SHORT   short prompt ids, default 512 (the runner's D)
  GIVEBACK_PAIR_LONG    long prompt ids, default 98000 (past the floor 8192 by ~89,900 positions)
  GIVEBACK_PAIR_N       short request's n_predict, default 128 (the runner's N)
  GIVEBACK_PAIR_NLONG   long request's n_predict, default 8
  GIVEBACK_PAIR_BOUND   seconds one request may take, default 1200

Every request is a /completion with cache_prompt false, temperature 0, ignore_eos: the server resets the sequence at
its start (no prefix to keep), which is where the give-back runs. A line is `PAIR <arm> <req> D=<D> N=<N> pp_ms=
pp_tps= tg_tps= wall_ms= cache_n=`: pp and tg are the server's own timings (llama-server's, as the runner's rows),
wall_ms the client's clock over the whole exchange. The server's `kv_giveback reset` and `elastic` lines the request
caused follow it as `PAIR-LOG <arm> <req> <line>`; a reset line's words (`wall_ms`, `moves`, `seed_ms`, `m_copies`,
`m_sent`, ...) are the table's columns. A request whose prompt_n, cache_n or predicted_n is not what was sent ends
the hook with rc 1 and its reason.
"""

import contextlib
import http.server
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.request

NOISE = 2.4  # %: 1.96 * 0.85 % * sqrt(2), the card's single-pair interval [derived, ink2floor-ab.card sd]
# The second pair's term (docs/cards/cache046-giveback-pair2.card): X, the short request after the long one, reset
# against off, each over its own arm's last short request before the long one. `predict` is the band, X_COST the
# card's split of its below-band decision.
X_BAND = (1.0, 2.1)  # %
X_COST = -1.0  # %
DEFAULT_ORDER = "LSL"


def env_int(name, default):
    return int(os.environ.get(name, default))


def parse_order(order):
    """The request order: a word of S and L holding both, or a named exit."""
    if not re.fullmatch(r"[SL]+", order or "") or "S" not in order or "L" not in order:
        sys.exit(f"the request order is a word of S and L holding both (LSL, SLSS), got {order!r}")
    return order


def plan_of(order):
    """The requests of an order, named by kind and the count of that kind: SLSS is S1, L1, S2, S3 (S0 is the runner's)."""
    count = {"S": 0, "L": 0}
    out = []
    for kind in order:
        count[kind] += 1
        out.append((f"{kind}{count[kind]}", kind))
    return out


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


def hook(order):
    arm = os.environ["GIVEBACK_PAIR_ARM"]
    if arm not in ("off", "reset"):
        sys.exit(f"GIVEBACK_PAIR_ARM is off or reset, got {arm!r}")
    plan = plan_of(parse_order(order))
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
    print(f"PAIR-ORDER {arm} {order}", flush=True)
    seen = os.path.getsize(log)
    rc = 0
    for req, kind in plan:
        ids, np_ = (long_ids, nlong) if kind == "L" else (short_ids, n)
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
    """One call's log: the requests in the order they ran (S0 first, from the runner's ROW line), their numbers, the
    reset lines' words by request, the other server lines, and the order the hook was given (LSL for a log that
    names none: the first pair's)."""
    out, seq, resets, lines, order = {}, [], {}, [], DEFAULT_ORDER
    for line in open(path):
        m = re.match(r"ROW r\d+ \S.* D=(\d+) \| tg_tok/s ([\d.]+) \| pp_tok/s ([\d.]+) \|", line)
        if m and "S0" not in out:
            out["S0"] = {"D": int(m[1]), "tg_tps": float(m[2]), "pp_tps": float(m[3])}
            seq.insert(0, "S0")
        m = re.match(r"PAIR-ORDER \w+ (\w+)", line)
        if m:
            order = m[1]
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
            seq.append(m[2])
        m = re.match(r"PAIR-LOG \w+ (\w+) kv_giveback reset (.*)", line)
        if m:
            resets.setdefault(m[1], []).append(dict(re.findall(r"(\w+)=(\S+)", m[2])))
        elif re.match(r"PAIR-LOG \w+ \w+ elastic ", line) or "PAIR-FAIL" in line:
            lines.append(line.rstrip())
    return out, seq, resets, lines, order


def pct(a, b):
    return (a / b - 1) * 100


def reset_words(arm, resets):
    """The reset lines of one call, with the phase words the seat prints since give1land (a log before it shows `-`)."""
    for req in sorted(resets, key=lambda r: (r[0], int(r[1:]))):
        for w in resets[req]:
            miss = lambda k: w.get(k, "-")
            print(
                f"reset wall in {arm}, at the start of {req}: {float(miss('wall_ms')):.1f} ms, {miss('moves')} moves, "
                f"seed_ms={miss('seed_ms')} m_copies={miss('m_copies')} m_sent={miss('m_sent')}"
            )


def table(off_log, reset_log):
    off, off_seq, off_r, off_l, off_order = rows(off_log)
    rst, rst_seq, rst_r, rst_l, rst_order = rows(reset_log)
    for name, seq, order, ls in (("off", off_seq, off_order, off_l), ("reset", rst_seq, rst_order, rst_l)):
        want = ["S0"] + [n for n, _ in plan_of(order)]
        if seq != want:
            fails = [x for x in ls if "PAIR-FAIL" in x]
            sys.exit(
                f"the {name} log holds {seq}, not {want}: the call did not finish "
                + (f"({'; '.join(fails)})" if fails else "(no PAIR-FAIL line: read its tail)")
            )
    if off_order != rst_order:
        sys.exit(f"the two calls ran different orders: off {off_order}, reset {rst_order}")
    seq = off_seq
    print(f"{'order ' + off_order:16}{'off':>14}{'reset':>14}{'reset/off %':>14}")

    def line(label, key, fld, fmt, scale=1.0):
        a, b = off[key][fld] * scale, rst[key][fld] * scale
        print(f"{label:16}{fmt % a:>14}{fmt % b:>14}{pct(b, a):>+14.2f}")
        return pct(b, a)

    walls = {}
    for name in seq:
        if name[0] == "S":
            line(f"{name} tg tok/s", name, "tg_tps", "%.3f")
            line(f"{name} pp tok/s", name, "pp_tps", "%.3f")
            if name != "S0":
                line(f"{name} wall s", name, "wall_ms", "%.2f", 1e-3)
        else:
            walls[name] = line(f"{name} wall s", name, "wall_ms", "%.1f", 1e-3)
            line(f"{name} pp tok/s", name, "pp_tps", "%.3f")
    print()
    if seq == ["S0", "L1", "S1", "L2"]:
        return pair1(off, rst, off_r, rst_r, off_l, rst_l, walls)
    return pair2(seq, off, rst, off_r, rst_r, off_l, rst_l, walls)


def pair1(off, rst, off_r, rst_r, off_l, rst_l, walls):
    """The first pair's rules (docs/cards/cache046-giveback-pair.card)."""
    n1, w2 = walls["L1"], walls["L2"]
    s1 = {}
    for name, r in (("off", off), ("reset", rst)):
        s1[name] = (pct(r["S1"]["tg_tps"], r["S0"]["tg_tps"]), pct(r["S1"]["pp_tps"], r["S0"]["pp_tps"]))
        print(f"S1 against its own S0 ({name}): tg {s1[name][0]:+.2f} %, pp {s1[name][1]:+.2f} %")
    n0 = pct(rst["S0"]["tg_tps"], off["S0"]["tg_tps"])
    print(
        f"noise pairs (the two servers answer the same request on the same pool): S0 tg {n0:+.2f} %, "
        f"L1 wall {n1:+.2f} % (the card's interval {NOISE} %)"
    )
    reset_words("off", off_r)
    reset_words("reset", rst_r)
    for line_ in rst_l + off_l:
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


def pair2(seq, off, rst, off_r, rst_r, off_l, rst_l, walls):
    """The second pair's readings (docs/cards/cache046-giveback-pair2.card): b, the first-request bias, from the shorts
    before the first long request; X, each short request after it, reset against off, each over its own arm's last
    short request before the long one (the pool and the bias the same in both)."""
    first_l = next(i for i, n in enumerate(seq) if n[0] == "L")
    before, after = seq[:first_l], [n for n in seq[first_l + 1 :] if n[0] == "S"]
    if not after:
        sys.exit(f"no short request after the first long one in {seq}: nothing to read")
    base = before[-1]
    void = abs(pct(rst["S0"]["tg_tps"], off["S0"]["tg_tps"])) > NOISE
    noise = [f"S0 tg {pct(rst['S0']['tg_tps'], off['S0']['tg_tps']):+.2f} %"]
    if base != "S0":
        for name, r in (("off", off), ("reset", rst)):
            b = (pct(r[base]["tg_tps"], r["S0"]["tg_tps"]), pct(r[base]["pp_tps"], r["S0"]["pp_tps"]))
            print(f"b, {base} against S0 on an untouched pool ({name}): tg {b[0]:+.2f} %, pp {b[1]:+.2f} %")
        n_b = pct(rst[base]["tg_tps"], off[base]["tg_tps"])
        void = void or abs(n_b) > NOISE
        noise.append(f"{base} tg {n_b:+.2f} %")
    first_long = next(n for n in seq if n[0] == "L")
    n_l = walls[first_long]
    void = void or abs(n_l) > NOISE
    noise.append(f"{first_long} wall {n_l:+.2f} %")
    xs = {}
    for name in after:
        per = {}
        for arm, r in (("off", off), ("reset", rst)):
            per[arm] = (r[name]["tg_tps"] / r[base]["tg_tps"], r[name]["pp_tps"] / r[base]["pp_tps"])
            print(
                f"{name} against {base} ({arm}): tg {(per[arm][0] - 1) * 100:+.2f} %, "
                f"pp {(per[arm][1] - 1) * 100:+.2f} %"
            )
        xs[name] = ((per["reset"][0] / per["off"][0] - 1) * 100, (per["reset"][1] / per["off"][1] - 1) * 100)
    print(
        f"noise pairs (the same request on the same pool, no restore in either): {', '.join(noise)} "
        f"(the card's interval {NOISE} %)"
    )
    reset_words("off", off_r)
    reset_words("reset", rst_r)
    for line_ in rst_l + off_l:
        print(line_)
    print()
    for i, name in enumerate(after):
        print(
            f"X_{'ab'[i] if i < 2 else i} = {name} tg, reset against off, each over its own {base}: "
            f"{xs[name][0]:+.2f} % (pp {xs[name][1]:+.2f} %)"
        )
    x = xs[after[0]][0]
    lo, hi = X_BAND
    region = (
        f"below {X_COST:+.1f} %: reset costs the short request"
        if x < X_COST
        else f"{X_COST:+.1f}..{lo:+.1f} %: inside the noise of zero, not resolved"
        if x < lo
        else f"in the card's band {lo:+.1f}..{hi:+.1f} %: the restored pool's gain, no cost"
        if x <= hi
        else f"above {hi:+.1f} %: more than the pool model gives"
    )
    print(f"region of X_a ({after[0]}): {region}")
    print(f"sitting noise inside {NOISE} %: {'yes' if not void else 'NO: repeat before any verdict'}")
    return 0


class Stub(http.server.BaseHTTPRequestHandler):
    """A /completion that answers the prompt's length: tg 40 tok/s for a short one, 5 for a long one, and, after a long
    one, a `kv_giveback reset` line in the log as the seat prints it when `reset` is the arm. `wrong_n` answers one
    token too few."""

    cut = 20
    log = ""
    arm = "off"
    wrong_n = False
    last_long = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        long_ = len(req["prompt"]) > Stub.cut
        if Stub.last_long and Stub.arm == "reset":
            with open(Stub.log, "a") as f:
                f.write(
                    "kv_giveback reset wall_ms=1721.6 moves=192 body_ms=1700.0 seed_ms=1500.0 m_sent=3 m_copies=197\n"
                )
        Stub.last_long = long_
        n = req["n_predict"] - (1 if Stub.wrong_n else 0)
        body = json.dumps(
            {
                "timings": {
                    "prompt_n": len(req["prompt"]),
                    "cache_n": 0,
                    "predicted_n": n,
                    "prompt_ms": 100.0,
                    "prompt_per_second": 5.0 if long_ else 180.0,
                    "predicted_per_second": 5.0 if long_ else 40.0,
                }
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def self_test():
    """The hook against a stub server and the table against canned logs; nothing leaves the process."""
    failures = []

    def check(name, ok, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))
        if not ok:
            failures.append(name)

    def captured(fn, *a):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = fn(*a)
        except SystemExit as e:
            rc = e.code
        return rc, buf.getvalue()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    tmp = tempfile.mkdtemp(prefix="giveback-pair-selftest-")
    ids = os.path.join(tmp, "ids")
    open(ids, "w").write(" ".join(str(i) for i in range(16)))
    env = {
        "BLOOMERY_SESSION_URL": f"http://127.0.0.1:{srv.server_port}",
        "GIVEBACK_PAIR_IDS": ids,
        "GIVEBACK_PAIR_SHORT": "8",
        "GIVEBACK_PAIR_LONG": "40",
        "GIVEBACK_PAIR_N": "4",
        "GIVEBACK_PAIR_NLONG": "2",
    }
    os.environ.update(env)
    logs = {}
    for order in ("LSL", "SLSS"):
        for arm in ("off", "reset"):
            path = os.path.join(tmp, f"{order}-{arm}.log")
            server_log = os.path.join(tmp, f"{order}-{arm}.server")
            open(server_log, "w").write("")
            os.environ.update(GIVEBACK_PAIR_ARM=arm, BLOOMERY_SESSION_STDERR=server_log)
            Stub.arm, Stub.log, Stub.last_long, Stub.wrong_n = arm, server_log, False, False
            rc, out = captured(hook, order)
            names = re.findall(r"^PAIR \w+ (\w+) ", out, re.M)
            want = [n for n, _ in plan_of(order)]
            check(f"hook {order} {arm}: rc 0 and the requests {want}", rc == 0 and names == want, f"{rc} {names}")
            logged = re.findall(r"^PAIR-LOG \w+ (\w+) kv_giveback reset .*m_copies=197", out, re.M)
            first_after = want[[k for _, k in plan_of(order)].index("L") + 1]
            check(
                f"hook {order} {arm}: the reset line follows {first_after if arm == 'reset' else 'nothing'}",
                logged == ([first_after] if arm == "reset" else []),
                str(logged),
            )
            row = "ROW r1 x D=8 | tg_tok/s 40.0 | pp_tok/s 180.0 |\n"
            open(path, "w").write(row + out)
            logs[order, arm] = path
    for order in ("LSL", "SLSS"):
        rc, out = captured(table, logs[order, "off"], logs[order, "reset"])
        check(f"table {order}: rc 0", rc == 0, f"{rc}\n{out}")
        check(f"table {order}: the reset's phase words", "seed_ms=1500.0 m_copies=197 m_sent=3" in out, out)
    rc, out = captured(table, logs["SLSS", "off"], logs["SLSS", "reset"])
    check("table SLSS: X_a and the noise pairs read", "X_a = S2 tg" in out and "b, S1 against S0" in out, out)
    # Canned numbers: the model's case. S1 = S0; after the long request off loses 3 %, reset 1 %: X = 0.99 / 0.97 - 1.
    canned = {}
    for arm, f in (("off", 0.97), ("reset", 0.99)):
        path = os.path.join(tmp, f"canned-{arm}.log")
        with open(path, "w") as w:
            w.write("ROW r1 x D=8 | tg_tok/s 40.0 | pp_tok/s 180.0 |\nPAIR-ORDER x SLSS\n")
            for req, tg, wall in (("S1", 40.0, 6000), ("L1", 5.0, 573000), ("S2", 40 * f, 6000), ("S3", 40 * f, 6000)):
                w.write(f"PAIR {arm} {req} D=8 N=4 pp_ms=1.0 pp_tps=180.000 tg_tps={tg:.3f} wall_ms={wall:.1f} cache_n=0\n")
        canned[arm] = path
    rc, out = captured(table, canned["off"], canned["reset"])
    check("table: X_a = +2.06 % in the card's band", "+2.06 %" in out and "in the card's band" in out, out)
    # A sibling arm that did not finish, and two arms of different orders, are named exits.
    rc, out = captured(table, canned["off"], logs["LSL", "reset"])
    check("table: calls of different orders are refused by name", isinstance(rc, str) and "different orders" in rc, str(rc))
    short = os.path.join(tmp, "short.log")
    open(short, "w").write(open(canned["reset"]).read().rsplit("PAIR reset S3", 1)[0] + "PAIR-FAIL reset S2: x\n")
    rc, out = captured(table, canned["off"], short)
    check("table: an unfinished call is refused naming its PAIR-FAIL", isinstance(rc, str) and "did not finish" in rc, str(rc))
    # The order word and a wrong answer.
    for bad in ("", "SSS", "LLL", "LXS"):
        rc, _ = captured(parse_order, bad)
        check(f"order {bad!r} is refused by name", isinstance(rc, str) and "word of S and L" in rc, str(rc))
    Stub.wrong_n, Stub.last_long = True, False
    os.environ.update(GIVEBACK_PAIR_ARM="off", BLOOMERY_SESSION_STDERR=os.path.join(tmp, "LSL-off.server"))
    rc, out = captured(hook, "SLSS")
    check("a wrong predicted_n ends the hook with rc 1 and a PAIR-FAIL line", rc == 1 and "PAIR-FAIL off S1: predicted_n" in out, f"{rc} {out}")
    srv.shutdown()
    print(f"self-test: {'FAIL ' + ', '.join(failures) if failures else 'ok'}")
    return 1 if failures else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["hook"] and (len(args) == 1 or (len(args) == 3 and args[1] == "--order")):
        sys.exit(hook(args[2] if len(args) == 3 else os.environ.get("GIVEBACK_PAIR_ORDER", DEFAULT_ORDER)))
    if len(args) == 3 and args[0] == "table":
        sys.exit(table(args[1], args[2]))
    if args == ["--self-test"]:
        sys.exit(self_test())
    sys.exit(__doc__)
