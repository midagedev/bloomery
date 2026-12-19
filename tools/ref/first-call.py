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
two engines stop a long answer at the same length. tools/ref/first-call-serve.sh
starts the tree's bloomery-serve on a model under a card's lock, runs this
against it and stops it.

Exit codes: 0 every band holds, 1 a band is red, 2 a bad argument, 3 a sample failed by name (`FAIL sample i: ...`
on stderr: the server did not answer, answered an HTTP error or an error event, sent a line no SSE stream holds,
or ended its stream with no finish reason). A failed sample ends the run before any RESULT line.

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
import http.client
import json
import sys
import time
import urllib.error
import urllib.request


class SampleError(Exception):
    """A sample that gave no answer to count, with the reason."""


def call_key(tc, calls, last):
    """The call a tool_calls delta belongs to. A delta with an `index` is that call's. One with none opens a call
    when it carries an `id` (the first delta of a call always does) or when no call is open, and goes on with the
    last call otherwise."""
    if tc.get("index") is not None:
        return tc["index"]
    if tc.get("id") or last is None:
        return max(calls, default=-1) + 1
    return last


def stream_lines(req):
    """The `data:` payloads of one streamed answer; any line that is no SSE field is a named failure."""
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith((":", "event:", "id:", "retry:")):
                    continue
                if not line.startswith("data:"):
                    raise SampleError(f"a line that is no SSE field: {line[:200]!r}")
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                yield data
    except urllib.error.HTTPError as e:
        raise SampleError(f"HTTP {e.code} {e.reason}: {e.read(200)!r}") from e
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        raise SampleError(f"{req.full_url}: {type(e).__name__}: {e}") from e


def sample(url, body):
    """One streamed answer: its calls in order, finish, reasoning, content."""
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    calls, reasoning, content, finish, last = {}, [], [], None, None
    for data in stream_lines(req):
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as e:
            raise SampleError(f"a data line that is no JSON: {data[:200]!r}") from e
        if "error" in chunk:
            raise SampleError(f"an error event: {json.dumps(chunk['error'])[:300]}")
        for ch in chunk.get("choices", []):
            delta = ch.get("delta", {})
            reasoning.append(delta.get("reasoning_content") or "")
            content.append(delta.get("content") or "")
            for tc in delta.get("tool_calls") or []:
                last = call_key(tc, calls, last)
                c = calls.setdefault(last, {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["arguments"] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    if finish is None:
        raise SampleError("the stream ended with no finish reason (cut off)")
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
            try:
                calls, finish, reasoning, content = sample(a.url.rstrip("/"), body)
            except SampleError as e:
                print(f"FAIL sample {i}: {e}", file=sys.stderr)
                sys.exit(3)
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
