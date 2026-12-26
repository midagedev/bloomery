#!/usr/bin/env python3
"""The Ling 3.3 seat with its DSpark draft, asked as a client asks (tools/ref/with-serve.sh's client).

    python3 tools/ref/ling33-dspark/serve.py [MAX_TOKENS]      # the server's address in BLOOMERY_URL

- `answers`: the four texts of this directory, greedy, then the chat once more at temperature 0.7: a line each with the
  server's own counters. A text whose answer took no drafted id is red.
- `switch`: a long conversation, a short one that takes the slot, then the long one's next turn. The turn keeps the long
  prefix (`cache_n`) and still drafts: the draft starts over on the ids read after the prefix, and does not wait for a
  window of 2,048 of them. No kept prefix, or no drafted id, is red.

Exit 1 on a red line. The rates are the server's reading, never a sitting number.
"""

import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = ("math", "code", "chat", "korean")
MAX_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 256
LEDGER = "\n".join(
    f"Entry {i}: the {('north', 'south', 'east')[i % 3]} depot moved {7 * i % 53 + 4} crates on day {i % 28 + 1}."
    for i in range(240)
)


def user_of(name):
    """The user's message of a text, which the files hold with the template's markup spelled out."""
    with open(os.path.join(HERE, f"{name}.txt"), encoding="utf-8") as f:
        got = re.findall(r"<role>HUMAN</role>(.*?)<\|role_end\|>", f.read(), re.S)
    if len(got) != 1:
        raise SystemExit(f"{name}.txt: {len(got)} user messages, one expected")
    return got[0]


def ask(messages, thinking=False, temperature=0.0, max_tokens=MAX_TOKENS):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "cache_prompt": True}
    if not thinking:
        body["reasoning_effort"] = "none"
    request = urllib.request.Request(
        os.environ["BLOOMERY_URL"] + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as r:
        got = json.load(r)
    return got["choices"][0]["message"].get("content") or "", got.get("timings", {})


def line(name, t, ok):
    print(
        f"{name}: prompt_n={t.get('prompt_n')} cache_n={t.get('cache_n')} ids={t.get('predicted_n')} "
        f"ids_s={t.get('predicted_per_second') or 0:.1f} draft_n={t.get('draft_n')} "
        f"accepted={t.get('draft_n_accepted')} {'ok' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def main():
    ok = True
    for name in TEXTS:
        _, t = ask([{"role": "user", "content": user_of(name)}], thinking=name == "math")
        ok &= line(f"answers {name}", t, bool(t.get("draft_n")))
    _, t = ask([{"role": "user", "content": user_of("chat")}], temperature=0.7)
    ok &= line("answers chat sampled", t, bool(t.get("draft_n")))

    long = [{"role": "user", "content": f"{LEDGER}\n\nWhich depot moved the most crates on day 9?"}]
    said, t = ask(long)
    prefix = t.get("prompt_n") or 0
    line("switch first", t, True)
    _, t = ask([{"role": "user", "content": "Name this session in four words."}], max_tokens=24)
    line("switch between", t, True)
    long += [{"role": "assistant", "content": said or "Noted."}, {"role": "user", "content": user_of("code")}]
    _, t = ask(long)
    ok &= line("switch back", t, (t.get("cache_n") or 0) > prefix // 2 and bool(t.get("draft_n")))
    print("PASSED: ling33-dspark serve" if ok else "FAILED: ling33-dspark serve")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
