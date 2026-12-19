#!/usr/bin/env python3
"""The first tool call a chat request draws, counted over N samples.

    first-call.py URL BODY.json N OUT.jsonl [--max-tokens M] [--band NAME=LO:HI ...]

Sends BODY (an OpenAI chat request with `tools`) N times to URL's
/v1/chat/completions, streaming, at the body's own sampling (the server's
defaults where the body names none), and writes each sample's reasoning,
content, calls and finish reason to OUT.jsonl. It prints one line per sample
and a `RESULT` line with the first call's counts. Any engine that serves the
route works (bloomery-serve, llama-server), so the same body and N give two
engines' counts side by side. `--max-tokens` sets the body's `max_tokens`, so
two engines stop a long answer at the same length.

`--band NAME=LO:HI` exits 1 when NAME's first-call count is outside LO..HI
(inclusive). The band is a binomial interval at N around the rate the other
engine drew, which the caller derives: for Cascade-3's agent turn whose first
call llama-server draws as `shell` in 19 of 48 (0.396), N = 24 gives a mean of
9.5 and a standard deviation of 2.4, and `shell=3:16` is red for an engine
that draws at that rate with probability 0.08 % below and 0.19 % above, while
an engine that draws `shell` at 0.005 a sample is green with probability
0.02 %.
"""

import argparse
import collections
import json
import sys
import time
import urllib.request


def sample(url, body):
    """One streamed answer: its calls in order, finish, reasoning, content."""
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    calls, reasoning, content, finish = {}, [], [], None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            for ch in json.loads(data).get("choices", []):
                delta = ch.get("delta", {})
                reasoning.append(delta.get("reasoning_content") or "")
                content.append(delta.get("content") or "")
                for tc in delta.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    return [calls[k] for k in sorted(calls)], finish, "".join(reasoning), "".join(content)


def band(text):
    name, _, span = text.partition("=")
    lo, _, hi = span.partition(":")
    return name, int(lo), int(hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("body")
    ap.add_argument("n", type=int)
    ap.add_argument("out")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--band", type=band, action="append", default=[])
    a = ap.parse_args()
    with open(a.body) as f:
        body = json.load(f)
    body["stream"] = True
    if a.max_tokens:
        body["max_tokens"] = a.max_tokens
    first, finishes, t0 = collections.Counter(), collections.Counter(), time.time()
    with open(a.out, "w") as w:
        for i in range(a.n):
            calls, finish, reasoning, content = sample(a.url.rstrip("/"), body)
            name = calls[0]["name"] if calls else "none"
            first[name] += 1
            finishes[finish] += 1
            row = {"i": i, "calls": calls, "finish": finish, "reasoning": reasoning, "content": content}
            w.write(json.dumps(row) + "\n")
            print(f"  sample {i}: first call {name}, {len(calls)} call(s), finish {finish}", flush=True)
    print(f"RESULT {a.out} n={a.n}: first call {dict(first)} | finish {dict(finishes)} | {time.time() - t0:.0f} s")
    out = [f"{name}={first[name]} outside {lo}:{hi}" for name, lo, hi in a.band if not lo <= first[name] <= hi]
    for line in out:
        print(f"BAND RED {line}")
    sys.exit(1 if out else 0)


if __name__ == "__main__":
    main()
