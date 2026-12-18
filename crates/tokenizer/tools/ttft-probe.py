#!/usr/bin/env python3
"""Where a chat request's time to the first token goes, on a running `bloomery-serve`.

    ttft-probe.py --base http://127.0.0.1:18787 --docs FINEWEB.docs --depths 4096,65536 [--reps 5] [--out FILE]

For each depth (a conversation of about that many prompt tokens, built from the docs as user/assistant turns):

  1. `fill`: the conversation, no generation prompt, `max_tokens` 1: a cold prefill of the whole depth.
  2. `warm`: `--reps` chat requests, each the previous request's conversation plus one assistant turn and one
     short user turn. No request asks for a generation prompt: the held sequence is then exactly the previous prompt,
     which is a byte-and-token prefix of the next one (with a generation prompt, the held sequence ends in tokens
     the next render replaces, and a hybrid seat that cannot step its recurrent state back prefills all of it),
     `max_tokens` 1, no streaming: the client's wall from the last byte sent to the answer read is the time to
     the first token; the server's own `timings` (`cache_ms`, `prompt_ms`) are the engine's part of it, so
     wall - engine is the host path: reading the body, JSON parse, guard, template render, encode, the
     prefix match's hand-off and the reply.
  3. `aux`, on the last warm conversation, `--reps` of each: `/tokenize` with the conversation riding as a
     field it ignores (read + JSON parse of the same bytes), `/apply-template` (parse + guard + render) and
     `/apply-template` with `return_prompt_ids` (+ encode).

Each measurement is one JSON line on stdout and in `--out`.
"""

import argparse
import http.client
import json
import sys
import time
import urllib.parse


def docs_of(path, need):
    out = []
    with open(path, "rb") as f:
        for d in f.read().split(b"\0"):
            if d:
                out.append(d.decode("utf-8"))
                if len(out) >= need:
                    break
    return out


def turns(docs, start, count):
    """`count` user/assistant message pairs from docs[start:]: a question of the doc's first sentence, an answer of its text."""
    msgs = []
    for k in range(count):
        doc = docs[(start + k) % len(docs)]
        first = doc.replace("\n", " ").split(". ")[0][:240]
        msgs.append({"role": "user", "content": first + "?"})
        msgs.append({"role": "assistant", "content": doc[:1800]})
    return msgs


class Client:
    def __init__(self, base):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port

    def post(self, path, body):
        """(wall ms from the last byte sent to the body read, status, parsed json or None, request bytes)"""
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=1800)
        conn.request("POST", path, data, {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        resp = conn.getresponse()
        raw = resp.read()
        wall = (time.perf_counter() - t0) * 1e3
        conn.close()
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        return wall, resp.status, parsed, len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--docs", required=True)
    p.add_argument("--depths", required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--bytes-per-token", type=float, default=4.4)
    p.add_argument("--out")
    p.add_argument("--kwargs", default='{"enable_thinking": false}', help="chat_template_kwargs, JSON")
    a = p.parse_args()
    kwargs = json.loads(a.kwargs)
    c = Client(a.base)
    out = open(a.out, "w") if a.out else None

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()

    docs = docs_of(a.docs, 3000)
    system = {"role": "system", "content": "You are a careful assistant. Answer in the user's language."}
    for depth in [int(x) for x in a.depths.split(",")]:
        pairs = max(1, round(depth * a.bytes_per_token / 2060))
        conv = [system] + turns(docs, 0, pairs)
        conv.append({"role": "user", "content": "Summarise the discussion so far in one sentence."})
        body = {"messages": conv, "max_tokens": 1, "temperature": 0, "stream": False, "add_generation_prompt": False,
                "chat_template_kwargs": kwargs}

        def chat_rec(step, wall, status, r, nbytes):
            t = (r or {}).get("timings", {}) if status == 200 else {}
            rec = {"depth": depth, "step": step, "status": status, "wall_ms": round(wall, 2), "body_bytes": nbytes}
            if status == 200:
                rec.update({k: t.get(k) for k in ("prompt_n", "cache_n", "cache_ms", "prompt_ms", "predicted_ms")})
                rec["n_prompt"] = (r.get("usage") or {}).get("prompt_tokens")
                engine = (t.get("cache_ms") or 0) + (t.get("prompt_ms") or 0) + (t.get("predicted_ms") or 0)
                rec["engine_ms"] = round(engine, 2)
                rec["host_ms"] = round(wall - engine, 2)
            else:
                rec["error"] = (r or {}) if r is not None else "non-json"
            emit(rec)
            return rec

        wall, status, r, nbytes = c.post("/v1/chat/completions", body)
        fill = chat_rec("fill", wall, status, r, nbytes)
        if status != 200:
            continue
        for i in range(a.reps):
            conv = conv + [{"role": "assistant", "content": f"Noted, turn {i}."},
                           {"role": "user", "content": f"Question {i}: and what follows from that?"}]
            body = {"messages": conv, "max_tokens": 1, "temperature": 0, "stream": False, "add_generation_prompt": False,
                    "chat_template_kwargs": kwargs}
            wall, status, r, nbytes = c.post("/v1/chat/completions", body)
            chat_rec(f"warm{i}", wall, status, r, nbytes)
        base = {"messages": conv, "chat_template_kwargs": kwargs}
        for step, path, extra in (
            ("aux_parse", "/tokenize", {"content": "x"}),
            ("aux_template", "/apply-template", {}),
            ("aux_template_ids", "/apply-template", {"return_prompt_ids": True}),
        ):
            for i in range(a.reps):
                wall, status, r, nbytes = c.post(path, {**base, **extra})
                emit({"depth": depth, "step": step, "status": status, "wall_ms": round(wall, 2), "body_bytes": nbytes,
                      "n_prompt_ids": len(r.get("prompt_ids", [])) if status == 200 and r else None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
