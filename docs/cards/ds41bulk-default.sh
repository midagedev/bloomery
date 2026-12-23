#!/bin/bash
# The ds41bulk-default sitting (docs/cards/ds41bulk-default.card), inside tools/ref/lease-hold.sh: $1 = the server, $2 = the
# GGUF's first shard, $3 = the log directory, $4 = the prompts as `ids:steps` in turn, the first a warm-up,
# $5 = the arms (off, unset, and old: unset on the server $6). The server runs at its defaults: no BLOOMERY_ variable but the lever reaches it.
# Stops only the pids it started.
B=$1 C=$6 M=$2 O=$3 L=${4:-1000:64 700:64 4096:64 16384:256} A=${5:-off unset}; mkdir -p "$O"
for v in $(compgen -e | grep '^BLOOMERY_'); do unset "$v"; done
one() { # arm round
  local s=$B; [ "$1" = old ] && s=$C
  # A server that has ended gives the card back a moment later: the next one starts on an empty card.
  local i; for i in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 1; done
  python3 -I - "$s" "$M" "$O/$1-r$2.log" "$1" "$2" "$L" <<'PY'
import json, os, re, subprocess, sys, threading, time, urllib.request
server, model, log, arm, rnd, prompts = sys.argv[1:]
URL = "http://127.0.0.1:18915"
def avail():
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 1048576
def disk(pid): # major faults, and GB the disk gave this process
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return int(f[9]), int(re.search(r"^read_bytes: (\d+)", open(f"/proc/{pid}/io").read(), re.M)[1]) / 1e9
def psi(k): return open("/proc/pressure/" + k).readline().split()[1]
least, on = [1e9], [True]
def watch():
    while on[0]:
        least[0] = min(least[0], avail()); time.sleep(0.1)
def phase():
    v, least[0] = least[0], 1e9
    return v
env = dict(os.environ)
if arm == "off": env["BLOOMERY_PREFILL_BULK"] = "off"
t0, before = time.time(), avail()
threading.Thread(target=watch, daemon=True).start()
p = subprocess.Popen([server, "-m", model, "--port", "18915"], stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
try:
    while True:
        try: urllib.request.urlopen(URL + "/health", timeout=2); break
        except OSError: pass
        if p.poll() is not None or time.time() - t0 > 240: sys.exit(f"AB {arm} r{rnd} no server: {open(log).read()[-600:]}")
        time.sleep(0.5)
    free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print(f"AB {arm} r{rnd} ready in {time.time() - t0:.0f} s, card free {free}, host available {before:.1f} GiB before, least {phase():.1f} in the load", flush=True)
    ids = [int(x) for x in re.findall(r"\d+", open("/root/bloomery-data/deepseek41/corpus-prose.ids").read())]
    at = 0
    for k, (n, out) in enumerate(map(int, p.split(":")) for p in prompts.split()):
        prompt = ids[at:at + n]; at += n
        body = {"prompt": prompt, "n_predict": out, "temperature": 0, "ignore_eos": True, "cache_prompt": False, "stream": True}
        t, first, last, came, was = time.time(), None, {}, [], disk(p.pid)
        with urllib.request.urlopen(urllib.request.Request(URL + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=240) as r:
            for line in r:
                if not line.startswith(b"data: {"): continue
                last = json.loads(line[6:]); came.append(time.time())
                if first is None: first, mid_way = time.time() - t, disk(p.pid)
        g, end = last["timings"], disk(p.pid)
        steps = [1000 * (b - a) for a, b in zip(came, came[1:])]
        parts = " / ".join(f"{sum(w) / len(w):.1f}" for w in (steps[:32], steps[32:128], steps[128:]) if w)
        gaps = sorted(steps) or [0]
        mid = gaps[len(gaps) // 2]; slow = [v for v in gaps if v > 2 * mid]
        print(f"AB {arm} r{rnd} n={g['prompt_n']}{'' if k else ' warm-up'} pp {g['prompt_per_second']:.1f} first {first:.2f} s tg {g['predicted_per_second']:.2f} over {g['predicted_n']}"
              f" step ms p50 {mid:.1f} p90 {gaps[len(gaps) * 9 // 10]:.1f} max {gaps[-1]:.0f}, {len(slow)} over twice the median take {sum(slow):.0f}, mean of 1-32 / 33-128 / 129- {parts}"
              f" disk in the prompt {mid_way[0] - was[0]} faults {mid_way[1] - was[1]:.2f} GB, in the steps {end[0] - mid_way[0]} faults {end[1] - mid_way[1]:.2f} GB"
              f" least {phase():.1f} GiB io {psi('io')} cpu {psi('cpu')}", flush=True)
finally:
    on[0] = False
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
PY
  local rc=$?
  grep -aE "^bulk prompt pass|^host yield|^load host_tier r8|^plan place|^host room|serve plan" "$O/$1-r$2.log" | cut -c1-520
  return $rc
}
for a in $A; do one $a 1 || exit 1; done
for a in $(printf '%s\n' $A | tac); do one $a 2 || exit 1; done
