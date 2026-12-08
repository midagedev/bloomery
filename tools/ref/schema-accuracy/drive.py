#!/usr/bin/env python3
"""Driver: one arm = N items, one /v1/chat/completions request each, appended to WORK/res/<arm>.jsonl as it goes.

usage: drive.py WORK --arm NAME --prompt P0|P2|P8 [options]

  --reply schema|free   schema: `response_format` json_schema {"category": enum of the classes} (max_tokens 48);
                        free: no schema, the answer is the reply's text (max_tokens 16)
  --thinking default|off|on
                        default: the field is not sent; off: `enable_thinking: false`; on: `enable_thinking: true`
  --cut CHARS           cut every item to its first CHARS characters at a word boundary (0 = the whole item)
  --n N                 the first N items (default 200)
  --step                send `logprobs: true` (a request that asks for them runs the constrained program step by step;
                        add `--extra '{"top_logprobs": 10}'` for the alternatives)
  --scores              send `scores: true` (the jump arm's per-position scores, where the server has them)
  --extra JSON          more body fields, merged last
  --no-cache            `cache_prompt: false`
  --strict              stop on the first reply that is not the bare document (HTTP 200, finish `stop`, a JSON object
                        with a known class, no `<|` marker in the text, no reasoning)
  --base URL            the server (default http://127.0.0.1:8080)

Resumable: an item id already in the file is skipped. Three failures in a row, or every one of the first three, stop the
arm with no retry. Every field of a record is copied from the server's answer (timings, usage) or is the client's own
wall clock around the request; nothing is filled in. Python 3.8+, standard library only.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

USER = "Classify this document.\n\n<document>\n%s\n</document>"


def cut_text(text, n):
    if n <= 0 or len(text) <= n:
        return text
    c = text[:n]
    i = max(c.rfind(" "), c.rfind("\n"))
    return c[:i] if i > n * 0.8 else c


def post(base, body, timeout):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, code = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read(), e.code
    except Exception as e:  # connection refused, reset, timeout: a named failure, not a made-up answer
        raw, code = ("%s: %s" % (type(e).__name__, e)).encode(), 0
    return code, raw, time.perf_counter() - t0


def read_pred(content, schema):
    c = content or ""
    if schema:
        try:
            return json.loads(c).get("category")
        except Exception:
            return None
    return c.strip().strip("\"'`.").lower() or None


def unclean(rec, classes):
    """Why a reply is not the bare document, or None."""
    c = rec.get("content") or ""
    if rec.get("finish") != "stop":
        return "finish %r" % rec.get("finish")
    if "<|" in c:
        return "a block marker in the text"
    if rec.get("reasoning"):
        return "reasoning_content present"
    try:
        doc = json.loads(c)
    except Exception:
        return "the text is not JSON"
    if not isinstance(doc, dict) or doc.get("category") not in classes:
        return "no known class in the document"
    return None


def done_ids(path):
    out = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                out.add(json.loads(line)["id"])
            except Exception:
                pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--prompt", required=True, help="P0, P2 or P8 (WORK/build/sys_<name>.txt), or a path to a system prompt file")
    ap.add_argument("--reply", choices=("schema", "free"), default="schema")
    ap.add_argument("--thinking", choices=("default", "off", "on"), default="default")
    ap.add_argument("--cut", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--step", action="store_true")
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--extra", default="")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="")
    ap.add_argument("--deadline", type=float, default=0.0, help="stop starting items after this epoch second")
    ap.add_argument("--timeout", type=float, default=180.0)
    a = ap.parse_args()

    sysf = a.prompt if os.path.exists(a.prompt) else "%s/build/sys_%s.txt" % (a.work, a.prompt)
    system = open(sysf).read()
    items = json.load(open(a.work + "/data/items.json"))[: a.n]
    classes = set(json.load(open(a.work + "/data/classes.json")))
    schema = json.load(open(a.work + "/build/schema.json")) if a.reply == "schema" else None
    out = a.out or "%s/res/%s.jsonl" % (a.work, a.arm)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    done = done_ids(out)
    todo = [d for d in items if d["id"] not in done]
    # the load average is a Unix call: a host without it prints none
    load = os.getloadavg() if hasattr(os, "getloadavg") else "n/a"
    print("arm %s: %d items, %d done, %d to run, load %s" % (a.arm, len(items), len(done), len(todo), load), flush=True)
    f = open(out, "a")
    ran = consec = ok200 = 0
    for d in todo:
        if a.deadline and time.time() > a.deadline:
            print("arm %s: deadline reached after %d items" % (a.arm, ran), flush=True)
            break
        body = {"messages": [{"role": "system", "content": system},
                             {"role": "user", "content": USER % cut_text(d["text"], a.cut)}],
                "temperature": 0, "max_tokens": 48 if schema else 16, "stream": False,
                "cache_prompt": not a.no_cache}
        if schema:
            body["response_format"] = schema
        if a.thinking != "default":
            body["enable_thinking"] = a.thinking == "on"
        if a.step:
            body["logprobs"] = True
        if a.scores:
            body["scores"] = True
        if a.extra:
            body.update(json.loads(a.extra))
        code, raw, wall = post(a.base, body, a.timeout)
        rec = {"arm": a.arm, "id": d["id"], "label": d["label"], "http": code, "wall": wall}
        try:
            j = json.loads(raw)
        except Exception:
            j = None
            rec["raw"] = raw[:400].decode("utf-8", "replace")
        if j is not None and code == 200:
            ch = j["choices"][0]
            msg = ch.get("message", {})
            rec["content"] = msg.get("content")
            rec["reasoning"] = bool(msg.get("reasoning_content"))
            rec["finish"] = ch.get("finish_reason")
            rec["timings"] = j.get("timings")
            rec["usage"] = j.get("usage")
            rec["pred"] = read_pred(rec["content"], schema)
            if ch.get("scores") is not None:
                rec["scores"] = ch["scores"]
            lp = (ch.get("logprobs") or {}).get("content")
            if lp:
                rec["logprobs"] = [{"token": x.get("token"), "logprob": x.get("logprob"),
                                    "top": [[y.get("token"), y.get("logprob")] for y in (x.get("top_logprobs") or [])]} for x in lp]
        elif j is not None:
            rec["raw"] = json.dumps(j)[:600]
        f.write(json.dumps(rec) + "\n")
        f.flush()
        ran += 1
        if code == 200:
            ok200 += 1
        consec = consec + 1 if code != 200 else 0
        if a.strict and code == 200 and schema:
            why = unclean(rec, classes)
            if why:
                print("arm %s item %s: UNCLEAN reply (%s), stop: %r" % (a.arm, d["id"], why, rec.get("content")), flush=True)
                sys.exit(3)
        if code != 200:
            print("arm %s item %s: HTTP %s %s" % (a.arm, d["id"], code, rec.get("raw", "")[:200]), flush=True)
            if consec >= 3 or (ran >= 3 and ok200 == 0):
                print("arm %s: failures in a row, stop (no retry)" % a.arm, flush=True)
                sys.exit(4)
        elif ran % 20 == 0:
            print("arm %s: %d items, last wall %.2f s" % (a.arm, ran, wall), flush=True)
    print("arm %s: end, ran %d" % (a.arm, ran), flush=True)


if __name__ == "__main__":
    main()
