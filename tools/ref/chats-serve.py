#!/usr/bin/env python3
"""The total rate of several chats at once on bloomery-serve, arm against arm: each round starts every arm's server once and
sends 1, 2, 4, ... chats at the same time, each a prompt of its own and the same number of new ids, greedy, no prompt cache.

    python3 tools/ref/chats-serve.py -m MODEL --ids IDS --arm LABEL=BIN[@NAME=VALUE...] [--arm ...] [--rounds 3]
        [--cell PROMPT:CHATS[,CHATS...]]... [--new 256] [--parallel 8] [--slot-ctx 4096] [--log-dir DIR]

A sitting runs it under the lease (tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- python3 ...); on its own it is a
diagnostic. IDS is a file of prompt ids, one a line; chat i of a cell takes its own window of it. The arms' order turns each
round. `total` is every chat's new ids over the wall from the first request to the last answer, prompts included; `decode` is the
sum of the chats' own predicted_per_second, as the server counts them. A request that fails, or answers another number of ids, ends
the run with 1. Each server takes a free port of its own and is asked at the address its log names. The caller's BLOOMERY_* values are
dropped, so an arm runs with the ones it names. The log opens with each arm's program, its sha256 and its environment, and names what each
server said of itself (`parallel`, `slot_rows`). A server that says no `parallel` line or ends with another code than 0 ends the run with 1.
Stdlib only.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chats(url, windows, new):
    """The windows sent at once: the wall in seconds and each answer's timings."""
    out = [None] * len(windows)

    def one(i):
        try:
            body = {"prompt": windows[i], "n_predict": new, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
            out[i] = post(url + "/completion", body)["timings"]
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            print(f"chat {i}: {e}", file=sys.stderr)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(windows))]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    for i, t in enumerate(out):
        if t is None or t["predicted_n"] != new or t["prompt_n"] != len(windows[i]):
            sys.exit(f"chats-serve: chat {i} of {len(windows)} answered {t}, wanted {new} ids after {len(windows[i])}")
    return wall, out


def lease_fds():
    """The lease's descriptor (tools/ref/lease.sh holds it on 9), handed on so a server left running still holds the lease."""
    try:
        fcntl.fcntl(9, fcntl.F_GETFD)
        return (9,)
    except OSError:
        return ()


def start(arm, args, log):
    """The arm's server, listening: the process and its address."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("BLOOMERY_")}
    env.update(arm["env"])
    cmd = [arm["bin"], "-m", args.model, "--host", "127.0.0.1", "--port", "0", "--parallel", str(args.parallel),
           "--ctx-size", str(args.parallel * args.slot_ctx)]
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, pass_fds=lease_fds())
    try:
        end = time.monotonic() + 600
        while time.monotonic() < end:
            if server.poll() is not None:
                sys.exit(f"chats-serve: {arm['label']}'s server ended with {server.returncode} before it listened: {log.name}")
            with open(log.name, encoding="utf-8", errors="replace") as f:
                found = re.search(r"listening on (http://127\.0\.0\.1:[0-9]+)\s", f.read())
            if found:
                return server, found[1]
            time.sleep(0.5)
        sys.exit(f"chats-serve: {arm['label']}'s server did not listen in 600 s: {log.name}")
    except BaseException:
        stop(server)
        raise


def stop(server):
    """The server's exit code, or None where it had to be killed."""
    if server.poll() is None:
        server.send_signal(signal.SIGTERM)
    try:
        return server.wait(60)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
        return None


def said(path):
    """The server's `parallel` line and its `slot_rows` word."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    parallel = re.search(r"^parallel .*$", text, re.M)
    rows = re.search(r"\bslot_rows=\S+", text)
    return parallel and parallel[0].strip(), rows[0] if rows else "slot_rows=(not said)"


def arm_of(text):
    label, _, rest = text.partition("=")
    path, *env = rest.split("@")
    if not label or not os.access(path, os.X_OK) or any("=" not in e for e in env):
        raise argparse.ArgumentTypeError(f"{text!r}: LABEL=BIN[@NAME=VALUE...], BIN a program")
    return {"label": label, "bin": path, "env": dict(e.split("=", 1) for e in env)}


def cell_of(text):
    prompt, _, counts = text.partition(":")
    return int(prompt), [int(c) for c in counts.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--arm", type=arm_of, action="append", required=True)
    p.add_argument("--cell", type=cell_of, action="append")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--new", type=int, default=256)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--slot-ctx", type=int, default=4096)
    p.add_argument("--log-dir", default=".")
    args = p.parse_args()
    labels = [a["label"] for a in args.arm]
    if len(set(labels)) != len(labels):
        p.error("two arms of one label would be averaged as one")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    for arm in args.arm:
        with open(arm["bin"], "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        print(f"arm={arm['label']} bin={arm['bin']} sha256={sha} env={arm['env']}", flush=True)
    cells = args.cell or [(512, [1, 2, 4, 8])]
    with open(args.ids, encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    for prompt, counts in cells:
        if max(counts) > args.parallel or prompt + args.new > args.slot_ctx or prompt * max(counts) > len(ids):
            sys.exit(f"chats-serve: {max(counts)} chats of {prompt}+{args.new} ids: {args.parallel} slots of {args.slot_ctx}, {len(ids)} ids")
    rows = {}
    for r in range(args.rounds):
        k = r % len(args.arm)
        for arm in args.arm[k:] + args.arm[:k]:
            path = os.path.join(args.log_dir, f"chats-{arm['label']}-r{r + 1}.log")
            with open(path, "w", encoding="utf-8") as log:
                server, url = start(arm, args, log)
                try:
                    most = max(max(counts) for _, counts in cells)
                    chats(url, [ids[i * 64:(i + 1) * 64] for i in range(most)], 32)
                    for prompt, counts in cells:
                        for n in counts:
                            wall, out = chats(url, [ids[i * prompt:(i + 1) * prompt] for i in range(n)], args.new)
                            total, decode = n * args.new / wall, sum(t["predicted_per_second"] for t in out)
                            rows.setdefault((prompt, n), {}).setdefault(arm["label"], []).append((total, decode))
                            print(f"r{r + 1} arm={arm['label']} prompt={prompt} chats={n} wall_s={wall:.2f} total={total:.1f} "
                                  f"decode={decode:.1f}", flush=True)
                finally:
                    code = stop(server)
            parallel, slot_rows = said(path)
            print(f"r{r + 1} arm={arm['label']} {parallel} {slot_rows} exit={code}", flush=True)
            if not parallel or code != 0:
                sys.exit(f"chats-serve: {arm['label']}'s server said no parallel line or ended with {code}: {path}")
    print("prompt chats arm total_mean total_min total_max decode_mean  (tok/s)")
    for (prompt, n), arms in rows.items():
        for label, got in arms.items():
            total = [t for t, _ in got]
            print(prompt, n, label, f"{statistics.mean(total):.1f} {min(total):.1f} {max(total):.1f}",
                  f"{statistics.mean(d for _, d in got):.1f}")


if __name__ == "__main__":
    main()
