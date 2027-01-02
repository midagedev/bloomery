#!/usr/bin/env python3
"""One functional run of the cache file routes on a real model file, across a server restart (no lease, no timing).

    tools/box.sh 'python3 tools/ref/cache-file-real.py /root/cache-file-real/<stamp> \
        /data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/<first shard>.gguf'   (target/release/bloomery-serve built by a recipe)
    python3 tools/ref/cache-file-real.py <out dir> <model file> [--seat WORD] [--ctx-size N] [--prompt-ids N] [--n-predict N]
    python3 tools/ref/cache-file-real.py --self-test        (a stub server; runs anywhere)

The server is `bloomery-serve --model <seat, default qwen38> -m <model file> --ctx-size N --parallel 1 --slot-save-path <out>/save --no-keep-cache`, every
lever unset (the serving defaults) but the qwen38 seat's BLOOMERY_PASS_WEIGHTS, and the one flag the routes need, --slot-save-path.
That one is `file` unless set: under `int8` the question's few rows read the file's values where the full prefill reads them in a
long unit's planes, and the two answers need not be equal. --no-keep-cache turns the restart keep off
(a stop with --slot-save-path writes the model's restart file and the next start reads it back by default): this script saves and loads its own
file by name, and a kept cache of server A's stop would sit in server B's cache before its /cache/load. What the script does:

  server A  a document of --prompt-ids ids (default 8192) as ids, one token asked (the slot holds the document and
            nothing else), POST /cache/save {slot, name} into <out>/save, then the document plus a short question as one
            greedy request (the uninterrupted run: served from the slot), then the server is stopped;
  server B  a fresh process on the same folder: GET /cache/files, POST /cache/load, the same document plus the same
            question (served from the file's state), then the same request with cache_prompt false (a full prefill).

It prints one line a fact and a verdict line: the ids of B equal A's and the full prefill's, B's cache_n equals A's and the
document's length, B's prompt_n is the question's, the file is mode 0600, and the file's bytes next to the formula's terms
(the container's fixed bytes and the entry's ids are derived here; the state's bytes are the file less those, to be set
against the seat's own figure). `[side reading, no lease]`: write_ms, read_ms, engine_ms and the request walls are the
server's own timings; VmRSS and the peak VmHWM (reset by clear_refs 5 just before) of the server process around the save and
around the load come from /proc.

The servers run under tools/gpu-gate.sh (the owner of the card's gate lock and of the bound; BLOOMERY_GATE_BOUND, here 3000
s unless set), each started with its pid captured at spawn; the server's own pid is read from /props (`engine.server_pid`) and
signalled, the gate runner waited on. A lock not taken in 1800 s is contention (exit 75), not a failure.

The out dir is an absolute path outside the synced tree (the sync is `rsync --delete`) and new. Exit codes: 0 every verdict
held, 1 one failed or a server failed, 64 usage, 75 contention.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

BIN = "bloomery-serve"
NAME = "doc"
FILE = "real"
QUESTION = "\n\nQuestion: what is the first line of the document above?\nAnswer:"
LOCK_WAIT = 1800
LISTEN_WAIT = 1800


def die(rc, msg):
    print(f"cache-file-real.py: {msg}", file=sys.stderr)
    sys.exit(rc)


def call(addr, path, body=None, timeout=1800):
    """The status and JSON of one request (a GET without a body)."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{addr}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"null")
        except ValueError:
            return e.code, {"raw": raw.decode(errors="replace")}


class Server:
    """A server under the gate runner: started with its pid captured, stopped by the pid /props names."""

    def __init__(self, out, name, args, env):
        self.name = name
        self.log_path = os.path.join(out, f"{name}.log")
        self.log = open(self.log_path, "w")
        self.gate = subprocess.Popen(
            ["bash", "tools/gpu-gate.sh", BIN, "--host", "127.0.0.1", "--port", "0", *args],
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self.pid = None
        self.addr = None

    def text(self):
        with open(self.log_path) as f:
            return f.read()

    def wait_listening(self, locked_wait=LOCK_WAIT, listen_wait=LISTEN_WAIT, poll=2.0):
        t0 = time.monotonic()
        while not re.search(rf"^gpu-gate\.sh: {BIN} on ", self.text(), re.M):
            if self.gate.poll() is not None:
                die(1, f"{self.name}: the gate runner ended before it held the lock (rc {self.gate.returncode}): {self.text()[-300:]!r}")
            if time.monotonic() - t0 > locked_wait:
                self.stop()
                die(75, f"{self.name}: the card's gate lock was not taken in {locked_wait} s: contention, not a failure")
            time.sleep(poll)
        t1 = time.monotonic()
        while True:
            m = re.search(r"listening on http://(\S+)", self.text())
            if m:
                self.addr = m.group(1)
                break
            if self.gate.poll() is not None:
                die(1, f"{self.name}: the server ended before it listened (rc {self.gate.returncode}): {self.text()[-300:]!r}")
            if time.monotonic() - t1 > listen_wait:
                self.stop()
                die(1, f"{self.name}: the server did not listen in {listen_wait} s after the lock")
            time.sleep(poll)
        st, props = call(self.addr, "/props")
        self.pid = (props or {}).get("engine", {}).get("server_pid") if st == 200 else None
        self.load_s = time.monotonic() - t1
        return self.addr

    def stop(self):
        if self.gate.poll() is not None:
            return
        target = self.pid or self.gate.pid
        try:
            os.kill(target, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.gate.wait(timeout=90)
        except subprocess.TimeoutExpired:
            for p in (self.pid, self.gate.pid):
                if p:
                    try:
                        os.kill(p, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self.gate.wait()


def document(addr, n):
    """The ids of a deterministic document of exactly n ids, through the server's own tokenizer."""
    lines, ids, k = [], [], 0
    while len(ids) < n:
        lines.extend(f"Line {k + j}: the ledger entry {(k + j) * 7919 % 10007} records a delivery of {(k + j) % 17 + 3} crates to bay {(k + j) % 23}." for j in range(200))
        k += 200
        st, v = call(addr, "/tokenize", {"content": "\n".join(lines), "add_special": False})
        if st != 200:
            die(1, f"/tokenize answered {st}: {v}")
        ids = v["tokens"]
    return ids[:n]


def mem(pid, reset=False):
    """The server's VmRSS and VmHWM in bytes from /proc (None where /proc has no such process); `reset` first sets the peak
    (VmHWM) to the current resident size (clear_refs 5), so the next reading is the peak since this call."""
    if not pid:
        return None
    try:
        if reset:
            with open(f"/proc/{pid}/clear_refs", "w") as f:
                f.write("5")
        out = {}
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    k, v = line.split(":")
                    out[k] = int(v.split()[0]) * 1024
        return out or None
    except OSError:
        return None


def has_key(v, key):
    """Whether the JSON value v holds an object key `key` anywhere."""
    if isinstance(v, dict):
        return key in v or any(has_key(x, key) for x in v.values())
    if isinstance(v, list):
        return any(has_key(x, key) for x in v)
    return False


def completion(addr, ids, n_predict, cache=True):
    t = time.monotonic()
    st, v = call(addr, "/completion", {"prompt": ids, "n_predict": n_predict, "temperature": 0, "return_tokens": True, "cache_prompt": cache})
    wall = time.monotonic() - t
    if st != 200:
        die(1, f"/completion answered {st}: {v}")
    return {"ids": v["tokens"], "timings": v["timings"], "wall_s": round(wall, 3)}


def run(out, model, ctx, prompt_ids, n_predict, seat="qwen38"):
    save = os.path.join(out, "save")
    os.makedirs(save)
    env = dict(os.environ)
    env.setdefault("BLOOMERY_GATE_BOUND", "3000")
    if seat == "qwen38":
        env.setdefault("BLOOMERY_PASS_WEIGHTS", "file")
    args = ["--model", seat, "-m", model, "--ctx-size", str(ctx), "--parallel", "1", "--slot-save-path", save, "--no-keep-cache"]
    facts, verdicts = {}, {}

    a = Server(out, "A", args, env)
    try:
        addr = a.wait_listening()
        facts["A_load_s"] = round(a.load_s, 1)
        doc = document(addr, prompt_ids)
        st, v = call(addr, "/tokenize", {"content": QUESTION, "add_special": False})
        question = v["tokens"]
        whole = doc + question
        facts["document_ids"], facts["question_ids"] = len(doc), len(question)
        r0 = completion(addr, doc, 1)
        facts["A_document"] = {"cache_n": r0["timings"]["cache_n"], "prompt_n": r0["timings"]["prompt_n"], "wall_s": r0["wall_s"]}
        facts["A_mem_before_save"] = mem(a.pid, reset=True)
        st, saved = call(addr, "/cache/save", {"file": FILE, "slot": 0, "name": NAME})
        facts["A_mem_after_save"] = mem(a.pid)
        facts["save"] = {"status": st, **(saved if st != 200 else {"entries": saved["entries"], "bytes": saved["bytes"], "timings": saved["timings"]})}
        if st != 200:
            die(1, f"/cache/save answered {st}: {saved}")
        r1 = completion(addr, whole, n_predict)
        facts["A_continuation"] = {"cache_n": r1["timings"]["cache_n"], "prompt_n": r1["timings"]["prompt_n"], "wall_s": r1["wall_s"], "ids": r1["ids"]}
    finally:
        a.stop()
    facts["A_stopped_rc"] = a.gate.returncode

    path = os.path.join(save, f"{FILE}.bcache")
    st_file = os.stat(path)
    entry = saved["entries"][0]
    facts["file"] = {
        "bytes": st_file.st_size,
        "mode": oct(st_file.st_mode & 0o777),
        "entry_tokens": entry["tokens"],
        "entry_bytes": entry["bytes"],
        "container_fixed_bytes": 17 + 8 + 32 + 20,
        "ids_bytes": 4 * entry["tokens"],
    }

    b = Server(out, "B", args, env)
    try:
        addr = b.wait_listening()
        facts["B_load_s"] = round(b.load_s, 1)
        st_list, listed = call(addr, "/cache/files")
        facts["files"] = {"status": st_list, "listing": listed}
        facts["B_mem_before_load"] = mem(b.pid, reset=True)
        st_load, loaded = call(addr, "/cache/load", {"file": FILE})
        facts["B_mem_after_load"] = mem(b.pid)
        facts["load"] = {"status": st_load, **loaded}
        r2 = completion(addr, whole, n_predict)
        r3 = completion(addr, whole, n_predict, cache=False)
        facts["B_continuation"] = {"cache_n": r2["timings"]["cache_n"], "prompt_n": r2["timings"]["prompt_n"], "wall_s": r2["wall_s"], "ids": r2["ids"]}
        facts["B_full_prefill"] = {"cache_n": r3["timings"]["cache_n"], "prompt_n": r3["timings"]["prompt_n"], "wall_s": r3["wall_s"], "ids": r3["ids"]}
    finally:
        b.stop()
    facts["B_stopped_rc"] = b.gate.returncode

    one = facts["file"]
    listed_file = next((f for f in (listed.get("files") or []) if f.get("file") == FILE), None)
    verdicts["ids_after_load_equal_the_uninterrupted_run"] = r2["ids"] == r1["ids"]
    verdicts["ids_equal_a_full_prefill"] = r2["ids"] == r3["ids"]
    verdicts["cache_n_is_the_document_and_the_uninterrupted_runs"] = r2["timings"]["cache_n"] == r1["timings"]["cache_n"] == len(doc)
    verdicts["prompt_n_is_the_question"] = r2["timings"]["prompt_n"] == len(question)
    verdicts["full_prefill_read_nothing_from_the_file"] = r3["timings"]["cache_n"] == 0
    verdicts["file_is_mode_0600"] = one["mode"] == "0o600"
    verdicts["listing_says_loadable_and_names_no_ids"] = bool(listed_file and listed_file.get("loadable") is True) and not has_key(listed, "ids")
    verdicts["load_answered_200_with_the_entry"] = st_load == 200 and (loaded.get("loaded") or [{}])[0].get("tokens") == len(doc)
    verdicts["servers_stopped_cleanly"] = a.gate.returncode in (0, -15, 143) and b.gate.returncode in (0, -15, 143)
    return facts, verdicts


def report(facts, verdicts, out):
    for k, v in facts.items():
        print(f"{k}: {json.dumps(v)}")
    ok = all(verdicts.values())
    for k, v in verdicts.items():
        print(f"verdict {k}: {'PASS' if v else 'FAIL'}")
    with open(os.path.join(out, "facts.json"), "w") as f:
        json.dump({"facts": facts, "verdicts": verdicts}, f, indent=1)
    print(f"cache-file-real: {'every verdict held' if ok else 'a verdict failed'} (facts in {out}/facts.json)")
    return 0 if ok else 1


def self_test():
    """A stub server (a stdlib HTTP server that keeps one slot, saves it and loads it) and a stub gate runner."""
    import tempfile

    t = tempfile.mkdtemp(prefix="cache-file-real-self-")
    os.makedirs(os.path.join(t, "tools"))
    stub = os.path.join(t, "stub_server.py")
    with open(stub, "w") as f:
        f.write(STUB)
    with open(os.path.join(t, "tools", "gpu-gate.sh"), "w") as f:
        f.write(f'#!/usr/bin/env bash\necho "gpu-gate.sh: $1 on the card" >&2\nshift\nexec python3 {stub} "$@"\n')
    os.chdir(t)
    out = os.path.join(t, "out")
    os.makedirs(out)
    global LOCK_WAIT, LISTEN_WAIT
    LOCK_WAIT = LISTEN_WAIT = 30
    facts, verdicts = run(out, "/stub/model.gguf", 4096, 300, 8)
    rc = report(facts, verdicts, out)
    print("self-test:", "ok" if rc == 0 else "FAILED")
    return rc


STUB = r'''
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
save = args[args.index("--slot-save-path") + 1]
state = {"slot": [], "cache": {}}
def toks(s):
    return [ord(c) % 251 for c in s]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/props": return self.send(200, {"engine": {"server_pid": os.getpid()}})
        if self.path == "/cache/files":
            fs = [{"file": n[:-7], "loadable": True, "entries": [{"name": "doc", "tokens": 1}]} for n in sorted(os.listdir(save)) if n.endswith(".bcache")]
            return self.send(200, {"files": fs})
        self.send(404, {})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path == "/tokenize": return self.send(200, {"tokens": toks(b["content"])})
        if self.path == "/cache/save":
            p = os.path.join(save, b["file"] + ".bcache"); fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.write(fd, json.dumps(state["slot"]).encode()); os.close(fd)
            return self.send(200, {"entries": [{"name": b["name"], "tokens": len(state["slot"]), "bytes": 8, "kind": "slot"}], "bytes": os.path.getsize(p), "timings": {}})
        if self.path == "/cache/load":
            state["cache"] = json.load(open(os.path.join(save, b["file"] + ".bcache")))
            return self.send(200, {"loaded": [{"name": "doc", "tokens": len(state["cache"])}]})
        if self.path == "/completion":
            ids = b["prompt"]; held = state["slot"] if b.get("cache_prompt") else []
            for base in (held, state["cache"] if b.get("cache_prompt") else []):
                pass
            best = max((held, state["cache"] if b.get("cache_prompt") else []), key=lambda h: len(h) if ids[:len(h)] == h else -1)
            n = len(best) if ids[:len(best)] == best else 0
            out = [(sum(ids) + i) % 251 for i in range(b["n_predict"])]
            state["slot"] = ids + out[:-1]
            return self.send(200, {"tokens": out, "timings": {"cache_n": n, "prompt_n": len(ids) - n}})
        self.send(404, {})
srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
sys.stderr.write(f"stub: listening on http://127.0.0.1:{srv.server_address[1]}\n"); sys.stderr.flush()
srv.serve_forever()
'''


def main():
    argv = sys.argv[1:]
    if argv == ["--self-test"]:
        sys.exit(self_test())
    ctx, prompt_ids, n_predict, seat, pos = 32768, 8192, 16, "qwen38", []
    it = iter(argv)
    for a in it:
        if a == "--seat":
            seat = next(it, "")
            if not re.fullmatch(r"[a-z0-9]+", seat):
                die(64, f"--seat takes a seat word (qwen38, mistrallarge4, ...), got {seat!r}")
        elif a in ("--ctx-size", "--prompt-ids", "--n-predict"):
            v = next(it, "")
            if not v.isdigit() or int(v) == 0:
                die(64, f"{a} takes a whole number above 0, got {v!r}")
            if a == "--ctx-size":
                ctx = int(v)
            elif a == "--prompt-ids":
                prompt_ids = int(v)
            else:
                n_predict = int(v)
        elif a.startswith("-"):
            die(64, f"unknown argument {a!r}")
        else:
            pos.append(a)
    if len(pos) != 2:
        die(64, "usage: cache-file-real.py <out dir> <model file> [--seat WORD] [--ctx-size N] [--prompt-ids N] [--n-predict N] | --self-test")
    out, model = pos
    if not os.path.isabs(out):
        die(64, f"the out dir is an absolute path outside the synced tree, got {out!r}")
    if os.path.realpath(out).startswith(os.path.realpath(os.getcwd()) + os.sep):
        die(64, f"the out dir {out} is inside the synced tree {os.getcwd()}: rsync --delete removes what it does not carry")
    if os.path.exists(out):
        die(64, f"the out dir {out} exists: a run writes a new one")
    if prompt_ids + 64 + n_predict > ctx:
        die(64, f"--prompt-ids {prompt_ids} plus the question and {n_predict} predicted ids does not fit --ctx-size {ctx}")
    os.makedirs(out)
    facts, verdicts = run(out, model, ctx, prompt_ids, n_predict, seat)
    sys.exit(report(facts, verdicts, out))


if __name__ == "__main__":
    main()
