#!/usr/bin/env python3
"""How long a busy stream waits while the server reads a long prompt.

    tools/ref/yield-probe.py --url http://127.0.0.1:8080 --prompt-ids 16384 [--ids FILE]
                             [--stream-tokens 4096] [--lead 32] [--answer 8] [--alone]
                             [--api-key KEY] [--json FILE]
    tools/ref/yield-probe.py --self-test

The server is running and serves two slots or more (`--parallel 2`). Request A streams a long
answer. When A has produced `--lead` tokens, request B sends a prompt of `--prompt-ids` ids: the
first of FILE (decimal ids, separated by white space or commas), or a text repeated until it holds
that many. The probe prints

  - A's gaps between two tokens, the median and the longest, before B was sent, while B's prompt was
    read and after it. Tokens that arrive together (a draft's window) count as one arrival;
  - A's tokens a second in the same three spans;
  - the parts B's prompt was read in: the server sends B one empty event ahead of every part but the
    first, and `prompt_progress` when the prompt is read;
  - B's first-token time and its `timings`;
  - with `--alone`, B sent once before A starts, on the idle server: its prompt rate alone, and what
    of that rate is left beside A, by `prompt_ms`, which leaves A's rounds between two parts out. That
    run also makes what a first long prompt makes once.

A reading is worth something only if A was still generating while B's prompt was read, on another
slot. The probe checks both and exits 3 with the reason where they do not hold; it stops A once B
is answered. The arm without parts is the same server started with BLOOMERY_PROMPT_YIELD=off. A
published number is taken under the timing lease like any other.

Exit codes: 0 a reading; 1 a request the server refused or a connection that failed; 2 the
arguments; 3 a run that measured nothing.
"""

import argparse
import http.client
import json
import re
import statistics
import sys
import threading
import time
import urllib.parse

TEXT = (
    "The harbour office kept the keeper's ledger beside its maps: every ship that passed the "
    "point, the wind, the tide and the names read through the glass, one page an evening for "
    "forty years. "
)
STREAM_PROMPT = "Write a long story about a lighthouse, a storm and the boats it saved.\n\n"
# How long a request may go without a byte: a long prompt's first event comes when it is read.
QUIET = 900.0


class Failed(Exception):
    """A request the server refused, or an answer the probe cannot read."""


class Nothing(Exception):
    """A run that measured nothing."""


class Server:
    def __init__(self, url, key=None):
        at = urllib.parse.urlsplit(url)
        if at.scheme != "http" or not at.hostname:
            raise Failed(f"--url {url}: want http://HOST:PORT")
        self.host, self.port, self.key = at.hostname, at.port or 80, key

    def open(self, path, body=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=QUIET)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = None if body is None else json.dumps(body)
        conn.request("GET" if body is None else "POST", path, data, headers)
        answer = conn.getresponse()
        if answer.status != 200:
            text = answer.read().decode("utf-8", "replace")
            raise Failed(f"{path}: HTTP {answer.status}: {text[:500]}")
        return conn, answer

    def ask(self, path, body=None):
        conn, answer = self.open(path, body)
        try:
            return json.loads(answer.read())
        finally:
            conn.close()


class Stream(threading.Thread):
    """A streamed /completion, each event with its time.

    `arrivals` holds (time, tokens so far) of every event that brought tokens. `ahead` counts the
    events ahead of the prompt's `prompt_progress`, which came at `read`.
    """

    def __init__(self, server, ids_or_text, tokens):
        super().__init__(daemon=True)
        self.server = server
        self.body = {
            "prompt": ids_or_text,
            "n_predict": tokens,
            "temperature": 0,
            "ignore_eos": True,
            "cache_prompt": False,
            "stream": True,
            "return_progress": True,
            "timings_per_token": True,
        }
        self.news = threading.Condition()
        self.sent = self.read = self.first = self.ended = None
        self.ahead, self.arrivals = 0, []
        self.slot = self.timings = self.error = None
        self.dropped = False

    def run(self):
        try:
            self.follow()
        except (OSError, http.client.HTTPException, ValueError, Failed) as e:
            if not self.dropped:
                self.error = f"{type(e).__name__}: {e}"
        finally:
            with self.news:
                self.ended = time.perf_counter()
                self.news.notify_all()

    def follow(self):
        self.sent = time.perf_counter()
        conn, answer = self.server.open("/completion", self.body)
        try:
            while not self.dropped:
                line = answer.readline()
                if not line:
                    raise Failed("the stream ended with no last event")
                now = time.perf_counter()
                if line.startswith(b"data: ") and self.event(json.loads(line[6:]), now):
                    return
        finally:
            conn.close()

    def event(self, v, now):
        """Books one event; true for the last one."""
        if "error" in v:
            raise Failed(f"the server ended the stream: {v['error']}")
        with self.news:
            self.slot = v.get("id_slot", self.slot)
            made = v.get("timings", {}).get("predicted_n", 0)
            if "prompt_progress" in v:
                self.read = now
            elif self.read is None and not v.get("stop"):
                self.ahead += 1
            elif made > (self.arrivals[-1][1] if self.arrivals else 0):
                self.first = self.first or now
                self.arrivals.append((now, made))
            if v.get("stop"):
                self.timings = v.get("timings", {})
            self.news.notify_all()
        return bool(v.get("stop"))

    def until(self, holds, what):
        """Waits until `holds()`; an ended stream that does not hold it is an error."""
        with self.news:
            self.news.wait_for(lambda: holds() or self.ended is not None)
            if self.error:
                raise Failed(f"{what}: {self.error}")
            if not holds():
                raise Nothing(f"{what}: the stream ended first")

    def made(self):
        return self.arrivals[-1][1] if self.arrivals else 0

    def drop(self):
        self.dropped = True


def span(arrivals, start, end):
    """The gaps between A's arrivals that touch the time from `start` to `end`, and its rate there.

    A gap that begins before the span or ends behind it counts whole: it is how long the client
    waited. The rate is the tokens that arrived inside the span over the span.
    """
    gaps = [b - a for (a, _), (b, _) in zip(arrivals, arrivals[1:]) if b > start and a < end]
    inside = [(t, n) for t, n in arrivals if start < t <= end]
    ahead = [n for t, n in arrivals if t <= start]
    made = inside[-1][1] - (ahead[-1] if ahead else 0) if inside else 0
    return {
        "gaps": len(gaps),
        "median_ms": statistics.median(gaps) * 1e3 if gaps else None,
        "longest_ms": max(gaps) * 1e3 if gaps else None,
        "tokens": made,
        "seconds": end - start,
        "tok_s": made / (end - start) if end > start else None,
    }


def reading(a, b):
    """What the two finished streams say; refused where A did not generate beside B's prompt."""
    if a.slot == b.slot:
        raise Nothing(f"both requests ran on slot {a.slot}: B waited for A, or A for B")
    last = a.arrivals[-1][0]
    if last <= b.read:
        raise Nothing(
            f"A made its last token {b.read - last:.2f} s before B's prompt was read "
            f"({a.made()} tokens): raise --stream-tokens"
        )
    return {
        "before": span(a.arrivals, a.arrivals[0][0], b.sent),
        "during": span(a.arrivals, b.sent, b.read),
        "after": span(a.arrivals, b.read, last),
        "parts": b.ahead + 1,
        "prompt_read_s": b.read - b.sent,
        "first_token_s": b.first - b.sent,
        "slots": {"a": a.slot, "b": b.slot},
        "timings": b.timings,
    }


def prompt_ids(server, n, path):
    if path:
        with open(path, encoding="ascii") as f:
            words = re.split(r"[\s,]+", f.read().strip())
        if len(words) < n:
            raise Failed(f"{path} holds {len(words)} ids, --prompt-ids asks {n}")
        if not all(w.isdigit() for w in words[:n]):
            raise Failed(f"{path}: a word among the first {n} that is no id")
        return [int(w) for w in words[:n]]
    # A copy after another can take fewer ids than one alone, so what the first try holds says how many it needs.
    times = n // max(len(server.ask("/tokenize", {"content": TEXT})["tokens"]), 1) + 2
    for _ in range(3):
        ids = server.ask("/tokenize", {"content": TEXT * times})["tokens"]
        if len(ids) >= n:
            return ids[:n]
        times = times * n // max(len(ids), 1) + 2
    raise Failed(f"the repeated text holds {len(ids)} ids, --prompt-ids asks {n}")


def probe(server, args):
    slots = server.ask("/props").get("total_slots")
    if not isinstance(slots, int) or slots < 2:
        raise Nothing(f"the server serves {slots} slot(s): start it with --parallel 2")
    ids = prompt_ids(server, args.prompt_ids, args.ids)
    alone = None
    if args.alone:
        run = Stream(server, ids, args.answer)
        run.start()
        run.until(lambda: run.timings is not None, "B alone")
        alone = {
            "parts": run.ahead + 1,
            "prompt_read_s": run.read - run.sent,
            "timings": run.timings,
        }
    a = Stream(server, STREAM_PROMPT, args.stream_tokens)
    a.start()
    a.until(lambda: a.made() >= args.lead, "A")
    b = Stream(server, ids, args.answer)
    b.start()
    b.until(lambda: b.timings is not None and b.first is not None, "B")
    # What A makes behind B's prompt needs one arrival at least.
    want = a.made() + 1
    try:
        a.until(lambda: a.made() >= want, "A")
    except Nothing:
        pass  # A finished: `reading` says whether it outlived the prompt.
    a.drop()
    out = {"prompt_ids": args.prompt_ids, "alone": alone, **reading(a, b)}
    if alone:
        whole, beside = alone["timings"], out["timings"]
        out["prompt_rate_left"] = whole["prompt_ms"] / beside["prompt_ms"]
    return out


def show(out):
    def ms(v):
        return "-" if v is None else f"{v:.1f} ms"

    print(f"B: {out['prompt_ids']} ids read in {out['parts']} part(s), beside A on another slot")
    print(f"{'A':<8}{'median gap':>14}{'longest gap':>14}{'tokens':>9}{'tok/s':>9}")
    for name in ("before", "during", "after"):
        s = out[name]
        rate = "-" if s["tok_s"] is None else f"{s['tok_s']:.1f}"
        print(
            f"{name:<8}{ms(s['median_ms']):>14}{ms(s['longest_ms']):>14}{s['tokens']:>9}{rate:>9}"
        )
    print(f"B: prompt read after {out['prompt_read_s']:.2f} s, first token after {out['first_token_s']:.2f} s")
    print(f"B timings: {json.dumps(out['timings'])}")
    if out["alone"]:
        alone = out["alone"]
        print(
            f"B alone: {alone['parts']} part(s), prompt read after {alone['prompt_read_s']:.2f} s; "
            f"timings {json.dumps(alone['timings'])}"
        )
        print(
            f"B's prompt rate beside A, by the time of its own calls (prompt_ms): "
            f"{out['prompt_rate_left'] * 100:.1f} % of the rate alone"
        )


def self_test():
    """The reading of made-up arrivals, and a run against a server made up here."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    s = span([(0.0, 1), (1.0, 2), (4.0, 5), (5.0, 6)], 1.5, 4.5)
    assert (s["gaps"], s["longest_ms"], s["median_ms"], s["tokens"]) == (2, 3000.0, 2000.0, 3), s
    assert span([(0.0, 1)], 1.0, 2.0)["longest_ms"] is None

    # A token of A each 2 ms; a prompt of B holds the engine 60 ms a part of 100 ids.
    engine, parts = threading.Lock(), {"ids": 100}

    class Fake(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def whole(self, v):
            data = json.dumps(v).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.whole({"total_slots": 2})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                # A copy of the text that follows another takes one id fewer, as a real tokenizer's joins do.
                joins = max(body["content"].count(TEXT) - 1, 0)
                return self.whole({"tokens": list(range(len(body["content"].split()) - joins))})
            slot = int(isinstance(body["prompt"], list))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send(v):
                data = b"data: " + json.dumps({"stop": False, "id_slot": slot, **v}).encode() + b"\n\n"
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            try:
                for i in range(-(-len(body["prompt"]) // parts["ids"]) if slot else 1):
                    if i:
                        send({"content": ""})
                    with engine:
                        time.sleep(0.06 if slot else 0)
                    time.sleep(0.005)
                send({"content": "", "prompt_progress": {}})
                for i in range(body["n_predict"]):
                    with engine:
                        time.sleep(0.002)
                    send({"content": "a", "timings": {"predicted_n": i + 1, "prompt_ms": 1.0}})
                send({"stop": True, "timings": {"predicted_n": body["n_predict"], "prompt_ms": 1.0}})
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                self.close_connection = True

    fake = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    fake.daemon_threads = True
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{fake.server_address[1]}"
    try:
        args = arguments(["--url", url, "--prompt-ids", "300", "--alone"])
        out = probe(Server(url), args)
        assert out["parts"] == 3 and out["alone"]["parts"] == 3, out
        assert out["during"]["longest_ms"] >= 50 > out["before"]["median_ms"], out
        assert out["during"]["tokens"] > 0, out
        show(out)
        # A stream that ends before the prompt is read says nothing, by name.
        args = arguments(["--url", url, "--prompt-ids", "300", "--stream-tokens", "33"])
        try:
            probe(Server(url), args)
        except Nothing as e:
            assert "raise --stream-tokens" in str(e) or "ended first" in str(e), e
        else:
            raise AssertionError("a stream that ended early was read")
    finally:
        fake.shutdown()
    print("self-test: PASS")


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--prompt-ids", type=int, default=16384, metavar="N")
    p.add_argument("--ids", metavar="FILE", help="take B's ids from FILE")
    p.add_argument("--stream-tokens", type=int, default=4096, metavar="N", help="A's most tokens")
    p.add_argument("--lead", type=int, default=32, metavar="N", help="A's tokens before B is sent")
    p.add_argument("--answer", type=int, default=8, metavar="N", help="B's tokens")
    p.add_argument("--alone", action="store_true", help="run B once alone first")
    p.add_argument("--api-key", metavar="KEY")
    p.add_argument("--json", metavar="FILE", help="write the reading to FILE")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if min(args.prompt_ids, args.answer) < 1 or args.lead < 2 or args.stream_tokens <= args.lead:
        p.error("want --prompt-ids and --answer from 1, --lead from 2, --stream-tokens past --lead")
    return args


def main():
    args = arguments(sys.argv[1:])
    if args.self_test:
        self_test()
        return 0
    try:
        out = probe(Server(args.url, args.api_key), args)
    except Nothing as e:
        print(f"yield-probe: nothing measured: {e}", file=sys.stderr)
        return 3
    except (Failed, OSError, http.client.HTTPException, KeyError, ValueError) as e:
        print(f"yield-probe: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    show(out)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
