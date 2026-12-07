#!/usr/bin/env python3
"""Repeat one greedy /completion request on one bloomery-serve process and say whether the ids repeat.

Starts the server (`--exe`, `--model`, `-m`, `--slot-ctx`, `--parallel`, anything after `--`; the environment passes
through, so a lever is `BLOOMERY_X=y tools/ref/serve-repeat.py ...`), sends the same request `--runs` times in turn
(optionally another request between run 1 and run 2, `--between`), and prints one JSON line a run (its ids' first
difference against run 1 and against the run before) and a closing `verdict` line. With `--n-probs N` the request asks
for the top N probabilities and the line of a run that differs carries both runs' entries at the first differing
position (a near-tie reads as two probabilities a few ulps apart).

Exit 0 when every run's ids equal run 1's, 1 when any differs, 2 when the server or a request failed (named on stderr).
No timing claim: nothing here reads a clock for a result. Run it on the box under `tools/gpu-gate.sh --executable` or a
card lock of your own, never beside a timed sitting.
"""
import argparse, json, re, signal, subprocess, sys, time, urllib.error, urllib.request


def http(method, url, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="target/release/bloomery-serve")
    ap.add_argument("--model", required=True, help="the seat word (--model of bloomery-serve)")
    ap.add_argument("-m", dest="file", required=True)
    ap.add_argument("--slot-ctx", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--prompt", default="The three primary colours are")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--between", default=None, help="a different prompt sent once between run 1 and run 2")
    ap.add_argument("--cache-prompt", action="store_true")
    ap.add_argument("--n-probs", type=int, default=0)
    ap.add_argument("--log", default="serve-repeat.log")
    ap.add_argument("--bound", type=int, default=300, help="seconds to wait for the server's ready line")
    ap.add_argument("extra", nargs="*", help="after --: more bloomery-serve arguments")
    a = ap.parse_args()

    cmd = [a.exe, "--model", a.model, "-m", a.file, "--port", "0", "--parallel", str(a.parallel),
           "--slot-ctx", str(a.slot_ctx)] + a.extra
    err = open(a.log, "w")
    p = subprocess.Popen(cmd, stdout=err, stderr=err, stdin=subprocess.DEVNULL)
    addr = None
    t0 = time.time()
    while time.time() - t0 < a.bound and p.poll() is None:
        m = re.search(r"listening on http://(\S+)", open(a.log).read())
        if m:
            addr = m.group(1)
            break
        time.sleep(0.5)
    rc = 2
    try:
        if addr is None:
            print(f"serve-repeat: the server did not come up (exit {p.poll()}); its log: {a.log}", file=sys.stderr)
            return 2

        def run(prompt):
            body = {"prompt": prompt, "n_predict": a.n, "temperature": 0, "cache_prompt": a.cache_prompt,
                    "return_tokens": True, "stream": False}
            if a.n_probs:
                body["n_probs"] = a.n_probs
            st, txt = http("POST", f"http://{addr}/completion", body)
            if st != 200:
                raise RuntimeError(f"HTTP {st}: {txt[:300]}")
            j = json.loads(txt)
            return j.get("tokens") or [], j.get("completion_probabilities") or []

        runs = []
        for i in range(a.runs):
            if i == 1 and a.between is not None:
                ids, _ = run(a.between)
                print(json.dumps({"between": a.between, "ids": ids}), flush=True)
            ids, probs = run(a.prompt)
            runs.append((ids, probs))
            line = {"run": i + 1, "n": len(ids), "ids": ids}
            if i:
                d1 = first_diff(runs[0][0], ids)
                dp = first_diff(runs[i - 1][0], ids)
                line["diff_vs_run1"] = d1
                line["diff_vs_prev"] = dp
                if d1 is not None and a.n_probs:
                    line["at"] = {"run1": runs[0][1][d1] if d1 < len(runs[0][1]) else None,
                                  f"run{i + 1}": probs[d1] if d1 < len(probs) else None}
            print(json.dumps(line), flush=True)
        diffs = [first_diff(runs[0][0], r[0]) for r in runs[1:]]
        same = all(d is None for d in diffs)
        print(json.dumps({"verdict": "equal" if same else "differ", "first_diffs": diffs,
                          "cmd": " ".join(cmd)}), flush=True)
        rc = 0 if same else 1
        return rc
    except Exception as e:
        print(f"serve-repeat: {e}", file=sys.stderr)
        return 2
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        err.close()


if __name__ == "__main__":
    sys.exit(main())
