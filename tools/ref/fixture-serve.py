#!/usr/bin/env python3
"""Rates of `bloomery-serve` on a directory of token-id fixtures, the same ids another engine's bench reads.

The directory holds conv.ids, struct.ids and prose.ids (one line of comma-separated token ids: a chat-templated prompt) and
prefill.ids (three lines: the ids before the body, the body, the ids after it), the layout of Basalt's `data/bench/<model>`. The
requests are that bench's: conv and prose 1,200 tokens at temperature 0.6, struct up to 8,192 at temperature 0, top-p 0.95, top-k 20,
end-of-turn ends the text; a prefill of depth P is the ids before the body, four nonce ids, P ids of the body (repeated when P is
longer) and the ids after it. Runs on the box under the lease:

    tools/box.sh 'tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- python3 -I tools/ref/fixture-serve.py \\
        --bin target/release/bloomery-serve -m <file> --fixtures <dir> --arm plain: --arm mtp:BLOOMERY_DRAFT=mtp'

An arm is NAME:K=V[,K=V...], its levers, on `--bin` or on the server `--arm-bin NAME=PATH` names for it. A round starts one server an arm, in an order that rotates by one a round, and asks every
fixture `--reps` times (a server's first repetition is its cold one and is marked so). A line a request: decode tok/s and prompt tok/s are the
server's own timings (`other-busy` names a compute process of someone else's on the card before or after it), `rounds` its generated ids over its accepted drafts. The table at the end holds the mean of the warm requests.
conv0, prose0 and ko0 are conv's, prose's and ko's prompts at temperature 0. `--n` gives every text one count of ids in place of its own, and
`--prefill-reps` asks each prefill in that many of the repetitions, the last ones. The table ends with each text's ids by arm: at temperature 0, and at any with
`--by-steps`, arms that differ are named with the first position that does, and the exit code is 2; another sampled text's difference is printed as
information (an arm that steps the prompt's last id rounds its first row otherwise than one that reads it in the last ubatch).
An arm whose server ends or does not come up is a REFUSED row with the server's last lines; the other arms run on, and the exit code is 1.
"""

import argparse
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

DECODE = {"conv": (1200, 0.6), "struct": (8192, 0.0), "prose": (1200, 0.6), "ko": (1200, 0.6)}
# The sampled texts' prompts at temperature 0, where every arm of one build owes the same ids.
GREEDY = {"conv0": "conv", "prose0": "prose", "ko0": "ko"}
DECODE |= {k: (DECODE[of][0], 0.0) for k, of in GREEDY.items()}


def id_lines(path):
    return [[int(x) for x in line.split(",")] for line in Path(path).read_text().split("\n") if line.strip()]


def prefill_ids(parts, depth, rng):
    pre, body, post = parts
    nonce = [rng.randrange(1000, 150000) for _ in range(4)]
    return pre + nonce + [body[k % len(body)] for k in range(depth)] + post


def others(own):
    """The compute processes on the cards other than `own`, as `name:MiB`: a timed row beside one is marked."""
    q = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]
    got = subprocess.run(q, capture_output=True, text=True, timeout=20)
    if got.returncode != 0:
        raise SystemExit(f"nvidia-smi ended {got.returncode}: {got.stderr.strip()[:200]}")
    rows = [[f.strip() for f in line.split(",")] for line in got.stdout.splitlines() if line.strip()]
    return {f"{Path(name).name}:{mib}" for pid, name, mib in rows if int(pid) != own}


def wait_clear(bound):
    """Returns once no compute process is on the card; one still there after `bound` seconds ends the run by name (75, retry)."""
    t0 = time.time()
    while on := others(-1):
        if time.time() - t0 > bound:
            print(f"fixture-serve: the card still holds {' '.join(sorted(on))} after {bound:.0f} s", file=sys.stderr, flush=True)
            sys.exit(75)
        time.sleep(1)


class Refused(Exception):
    """An arm's server that never listened: its last lines."""


class Server:
    def __init__(self, a, name, env, log):
        self.log = log
        e = dict(os.environ)
        e.pop("BLOOMERY_REF_MODEL", None)
        e.update(env)
        cmd = [a.arm_bins.get(name, a.bin), "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port), "--ctx-size", str(a.ctx), *a.serve_args.split()]
        print(f"[server] arm {name}: {' '.join(f'{k}={v}' for k, v in env.items())} {' '.join(cmd)} > {log}", flush=True)
        t0 = time.time()
        with open(log, "wb") as f:
            self.p = subprocess.Popen(cmd, env=e, stdout=f, stderr=subprocess.STDOUT)
        while True:
            if self.p.poll() is not None:
                raise Refused(f"the server ended {self.p.returncode} before it listened:\n{self.tail()}")
            if time.time() - t0 > a.load_bound:
                self.stop()
                raise Refused(f"not ready in {a.load_bound} s:\n{self.tail()}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.2)
        print(f"[server] ready in {time.time() - t0:.1f} s", flush=True)

    def tail(self):
        return "\n".join(Path(self.log).read_text(errors="replace").splitlines()[-15:])

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(40)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


def ask(a, own, ids, n, temp, fresh=None):
    """A completion of `ids`; `fresh` of them (all, unless given) are the ones the server must read, the rest it holds."""
    beside = others(own)
    fresh = len(ids) if fresh is None else fresh
    body = {"prompt": ids, "n_predict": n, "temperature": temp, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": a.seed,
            "cache_prompt": fresh < len(ids), "return_tokens": True}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=a.req_bound) as r:
        v = json.load(r)
    t = v.get("timings")
    if not t:
        raise SystemExit(f"a reply without timings: {str(v)[:400]}")
    if t["prompt_n"] != fresh:
        raise SystemExit(f"the server read {t['prompt_n']} of {len(ids)} ids, not {fresh}")
    return v, t, beside | others(own)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--fixtures", required=True)
    p.add_argument("--arm", action="append", required=True, help="NAME:K=V[,K=V...]")
    p.add_argument("--arm-bin", action="append", default=[], help="NAME=PATH: the arm's own server")
    p.add_argument("-t", default="conv,struct,prose", help="decode fixtures; empty for none")
    p.add_argument("-p", default="16384", help="prefill depths; empty for none")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--ctx", type=int, default=40960)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--port", type=int, default=18196)
    p.add_argument("--serve-args", default="")
    p.add_argument("--load-bound", type=float, default=300)
    p.add_argument("--clear-bound", type=float, default=90, help="seconds a server waits for a card free of other processes")
    p.add_argument("--req-bound", type=float, default=300)
    p.add_argument("--out", default="/dev/shm/fixture-serve")
    p.add_argument("--by-steps", action="store_true", help="grow a text's prompt by one id a request: every arm "
                   "steps every prompt id alone, so the arms of one build owe the same ids at any temperature")
    p.add_argument("--struct-n", type=int, default=DECODE["struct"][0])
    p.add_argument("--n", type=int, help="ids of every decode request, --struct-n's too; unset, each text's own")
    p.add_argument("--prefill-reps", type=int, help="repetitions that ask the prefills, the last ones; unset, all")
    a = p.parse_args()
    prefill_reps = a.reps if a.prefill_reps is None else a.prefill_reps
    if not 0 <= prefill_reps <= a.reps:
        raise SystemExit(f"--prefill-reps {prefill_reps} of --reps {a.reps}")
    fx = Path(a.fixtures)
    tests = [t for t in a.t.split(",") if t]
    depths = [int(d) for d in a.p.split(",") if d]
    prompts = {t: id_lines(fx / f"{GREEDY.get(t, t)}.ids")[0] for t in tests}
    parts = id_lines(fx / "prefill.ids") if depths else None
    if parts is not None and len(parts) != 3:
        raise SystemExit(f"{fx / 'prefill.ids'}: {len(parts)} lines of ids, not 3")
    arms = []
    for s in a.arm:
        name, _, levers = s.partition(":")
        if any(name == n for n, _ in arms):
            raise SystemExit(f"arm {name} is named twice")
        arms.append((name, dict(kv.split("=", 1) for kv in levers.split(",") if kv)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.arm_bins = dict(s.split("=", 1) for s in a.arm_bin)
    if unknown := set(a.arm_bins) - {name for name, _ in arms}:
        raise SystemExit(f"--arm-bin names no arm: {sorted(unknown)}")
    for b in dict.fromkeys([a.bin, *a.arm_bins.values()]):
        print(f"[bin] {b} sha256 {hashlib.sha256(Path(b).read_bytes()).hexdigest()[:12]}", flush=True)
    warm = defaultdict(list)
    texts, kept = {}, {}
    refused = set()
    for r in range(a.rounds):
        rng = random.Random(a.seed * 1000 + r)
        order = [arms[(k + r) % len(arms)] for k in range(len(arms))]
        nonced = {(d, k): prefill_ids(parts, d, rng) for d in depths for k in range(a.reps)}
        for name, env in order:
            wait_clear(a.clear_bound)
            try:
                srv = Server(a, name, env, out / f"{name}-r{r + 1}.log")
            except Refused as why:
                print(f"ROW r{r + 1} {name:12s} REFUSED: {why}", flush=True)
                refused.add(name)
                continue
            try:
                for k in range(a.reps):
                    for t in tests:
                        n, temp = DECODE[t]
                        n = a.n or (a.struct_n if t == "struct" else n)
                        if a.by_steps:
                            for m in range(1, len(prompts[t])):
                                ask(a, srv.p.pid, prompts[t][:m], 1, 0.0, 1)
                        v, tm, beside = ask(a, srv.p.pid, prompts[t], n, temp, 1 if a.by_steps else None)
                        row(warm, r, name, t, k, tm, f"tok/s {tm['predicted_per_second']:8.1f}", tm["predicted_per_second"], a.reps, beside)
                        ids = v.get("tokens") or []
                        h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:10]
                        texts.setdefault((t, h), []).append(f"{name}/r{r + 1}/{k + 1}")
                        kept.setdefault(t, {})[h] = ids
                        (out / f"{name}-r{r + 1}-{k + 1}-{t}.json").write_text(json.dumps({"ids": ids, "text": v.get("content"), "timings": tm}))
                    for d in depths if k >= a.reps - prefill_reps else []:
                        v, tm, beside = ask(a, srv.p.pid, nonced[(d, k)], 2, 0.0)
                        row(warm, r, name, f"pp{d}", k, tm, f"pp {tm['prompt_per_second']:8.0f}", tm["prompt_per_second"], a.reps, beside)
            finally:
                srv.stop()
    print("\n| arm | " + " | ".join([*tests, *(f"pp{d}" for d in depths)]) + " |")
    for name, _ in arms:
        cells = []
        for q in [*tests, *(f"pp{d}" for d in depths)]:
            v = warm[(name, q)]
            cells.append(f"{sum(v) / len(v):.1f} [{min(v):.1f}..{max(v):.1f}]" if v else ("refused" if name in refused else "-"))
        print(f"| {name} | " + " | ".join(cells) + " |")
    for (t, h), who in sorted(texts.items()):
        print(f"[ids] {t} {h}: {' '.join(who)}")
    differ = False
    for t, by in kept.items():
        if len(by) < 2:
            continue
        (h0, one), *rest = by.items()
        for h, ids in rest:
            at = next((i for i, (x, y) in enumerate(zip(one, ids)) if x != y), min(len(one), len(ids)))
            owed = a.by_steps or DECODE[t][1] == 0.0
            differ |= owed
            print(f"[ids] {t}: {h0} and {h} part at position {at} {'IDS DIFFER WHERE THEY OWE EACH OTHER' if owed else '(sampled: information)'}")
    return 1 if refused else 2 if differ else 0


def row(warm, r, name, what, k, tm, head, value, reps, beside):
    dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
    n = tm["predicted_n"]
    passes = n - da
    extra = f" | draft {dn}/{da}, {n / max(passes, 1):.2f} ids and {tm['predicted_ms'] / max(passes, 1):.3f} ms a round" if dn else ""
    cold = k == 0 and reps > 1
    print(f"ROW r{r + 1} {name:12s} {what:8s} rep {k + 1}{' [cold]' if cold else ''} | {head} | prompt {tm['prompt_n']} in {tm['prompt_ms']:.1f} ms"
          f" | {n} ids in {tm['predicted_ms']:.1f} ms{extra}"
          f"{' | other-busy ' + ' '.join(sorted(beside)) if beside else ''}", flush=True)
    if not cold:
        warm[(name, what)].append(value)


if __name__ == "__main__":
    if re.match(r"darwin", sys.platform):
        raise SystemExit("fixture-serve runs on the box (tools/box.sh)")
    sys.exit(main())
