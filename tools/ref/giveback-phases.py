#!/usr/bin/env python3
"""Where a K/V give-back reset's wall goes (cache046 give1land; a functional probe, not a timing runner).

  giveback-phases.py --bin BLOOMERY_SERVE --model GGUF --ids CORPUS.ids [--ctx 98304] [--long 24000,98000]
                     [--port 18190] [--bound 1500] [--arg FLAG ...]

Starts one `bloomery-serve --kv-giveback reset` at the serving defaults beside --ctx-size, and for each long length L
in --long: one `/completion` of L prose ids (the corpus tiled to L, n_predict 8, cache_prompt false), which demotes
card experts for its K/V pages past the floor, then `POST /cache/clear {"kind":"slot","slot":0}`, whose reset gives
them back. Prints, for each length, the clear's `gave_back` and wall, the demotion the request made and the server's
own `kv_giveback reset ...` line with its phases, as `PHASES <L> <key>=<value>` lines and the raw lines after them.

Not a lease sitting: the walls are `[side reading, no lease]`. The server runs on whatever card the box.sh pin names,
alone: the script reads `nvidia-smi` once before it starts and stops by name when a compute process holds the card.
The server's pid is captured at spawn and is the only process this script signals.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

# The runner's own environment hygiene (tools/ref/depth-serve.sh): a server under test reads no reference override.
DROP = (
    "BLOOMERY_TIER",
    "BLOOMERY_FIXTURE_VARIANT",
    "BLOOMERY_REF_MODEL",
    "BLOOMERY_REF_MODEL_PROFILE",
    "BLOOMERY_TIMING_CARDS",
)


def post(url, path, body, bound):
    req = urllib.request.Request(
        url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=bound) as r:
        out = json.load(r)
    return out, (time.monotonic() - t0) * 1e3


def read_from(path, offset):
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    return data.decode("utf-8", "replace"), offset + len(data)


def fields(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--long", default="24000,98000")
    ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--bound", type=int, default=1500, help="seconds one request or the load may take")
    ap.add_argument("--arg", action="append", default=[], help="a flag handed to the server as given")
    a = ap.parse_args()
    # `timeout` ends this script with SIGTERM: leave through `finally` so the server it started is stopped.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    corpus = [int(x) for x in open(a.ids).read().split()]
    lengths = [int(x) for x in a.long.split(",")]
    if max(lengths) + 8 > a.ctx:
        sys.exit(f"--long {max(lengths)} and 8 generated tokens pass --ctx {a.ctx}")
    env = {k: v for k, v in os.environ.items() if k not in DROP}
    log = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"giveback-phases-{os.getpid()}.log")
    cmd = [
        a.bin,
        "-m",
        a.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--ctx-size",
        str(a.ctx),
        "--kv-giveback",
        "reset",
        *a.arg,
    ]
    print(f"PHASES-RUN server: {' '.join(cmd)}  (stderr: {log})", flush=True)
    t_start = time.monotonic()
    with open(log, "wb") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err, env=env)
    print(f"PHASES-RUN server pid {proc.pid}", flush=True)
    rc = 0
    try:
        url = f"http://127.0.0.1:{a.port}"
        while True:
            text = open(log, "rb").read().decode("utf-8", "replace")
            if "listening on http://" in text:
                break
            if proc.poll() is not None:
                print(text[-4000:])
                sys.exit(f"the server ended (rc {proc.returncode}) before it listened")
            if time.monotonic() - t_start > a.bound:
                sys.exit(f"the server did not listen within {a.bound} s")
            time.sleep(1)
        print(f"PHASES-RUN loaded and listening in {time.monotonic() - t_start:.1f} s", flush=True)
        for line in text.splitlines():
            if line.startswith(("plan ", "listening", "load ")) or "kv_floor" in line:
                print(f"PHASES-LOG load {line}", flush=True)
        seen = os.path.getsize(log)
        for length in lengths:
            ids = [corpus[i % len(corpus)] for i in range(length)]
            t, wall = post(
                url,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": 8,
                    "temperature": 0,
                    "top_k": 1,
                    "ignore_eos": True,
                    "cache_prompt": False,
                    "stream": False,
                },
                a.bound,
            )
            tm = t["timings"]
            print(
                f"PHASES {length} long_request prompt_n={tm['prompt_n']} pp_tps={tm['prompt_per_second']:.1f} "
                f"wall_ms={wall:.1f} [side reading, no lease]",
                flush=True,
            )
            before, seen = read_from(log, seen)
            for line in before.splitlines():
                if line.startswith(("elastic ", "stat elastic")):
                    print(f"PHASES-LOG {length} request {line}", flush=True)
            clear, clear_wall = post(url, "/cache/clear", {"kind": "slot", "slot": 0}, a.bound)
            print(
                f"PHASES {length} clear gave_back={clear['gave_back']} clear_ms={clear['timings']['clear_ms']} "
                f"http_wall_ms={clear_wall:.1f} freed={json.dumps(clear['freed'])} [side reading, no lease]",
                flush=True,
            )
            after, seen = read_from(log, seen)
            lines = after.splitlines()
            for line in lines:
                if line.startswith(("kv_giveback reset", "elastic ", "stat elastic")):
                    print(f"PHASES-LOG {length} clear {line}", flush=True)
            reset = [l for l in lines if l.startswith("kv_giveback reset")]
            if not reset:
                # The clear left the sequence for the next request's start to reset (the pair's S1): send that one.
                short = [corpus[i] for i in range(512)]
                t, wall = post(
                    url,
                    "/completion",
                    {
                        "prompt": short,
                        "n_predict": 8,
                        "temperature": 0,
                        "top_k": 1,
                        "ignore_eos": True,
                        "cache_prompt": False,
                        "stream": False,
                    },
                    a.bound,
                )
                print(f"PHASES {length} short_after_clear wall_ms={wall:.1f} [side reading, no lease]", flush=True)
                after, seen = read_from(log, seen)
                lines = after.splitlines()
                for line in lines:
                    if line.startswith(("kv_giveback reset", "elastic ", "stat elastic")):
                        print(f"PHASES-LOG {length} short {line}", flush=True)
                reset = [l for l in lines if l.startswith("kv_giveback reset")]
            if len(reset) != 1:
                print(f"PHASES-FAIL {length}: {len(reset)} `kv_giveback reset` lines after the clear, not 1", flush=True)
                rc = 1
                continue
            for k, v in fields(reset[0]).items():
                print(f"PHASES {length} {k}={v}", flush=True)
    finally:
        stop(proc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
