"""A growing agent-like conversation against a chat server (tools/ref/with-serve.sh's client): TURNS turns, each request the
previous one, the reply and ~500 tokens of new tool output, asked first with the prompt cache on (the seat keeps the prefix) and
then the same requests with it off (`cache_prompt` false). One line a request and a table at the end, with the server's own
timings (prompt_n, cache_n, prompt_ms): a reading, never a sitting number.

    python3 tools/ref/turns-serve.py OUT.json [TURNS]      # the server's address in BLOOMERY_URL

A tongs-shaped session (a long system prompt and tool list, ~2.5k tokens of tool output a turn) is
TURNS_SYSTEM_LINES=500 TURNS_BLOCK_LINES=180. The cache-off arm is the prompt a seat with no checkpoint
feeds (a request that shares less than the whole held sequence resets); `host_ms` is a request's wall less the server's
prompt_ms and predicted_ms (the host's render, tokenize and framing).
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

URL = os.environ["BLOOMERY_URL"]
OUT = sys.argv[1]
TURNS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
REPLY = 160
BLOCK_LINES = int(os.environ.get("TURNS_BLOCK_LINES", "36"))
SYSTEM_LINES = int(os.environ.get("TURNS_SYSTEM_LINES", "0"))
# TURNS_THINKING=off asks for no thinking (reasoning_effort "none"): the generation prompt then carries the template's own
# no-thinking form, so the history re-render and the held sequence part at a different place than in the thinking mode.
THINKING_OFF = os.environ.get("TURNS_THINKING", "on") == "off"
# TURNS_RETRY=1 adds the retry arm after the cold arm (see main): an edited last tool result, then an edited assistant message.
RETRY = os.environ.get("TURNS_RETRY", "0") == "1"
# TURNS_TALKS=1 adds the arm of several conversations last (see main): each of its three requests comes after a short one that
# takes the slot, so what it keeps comes from the prompt cache.
TALKS = os.environ.get("TURNS_TALKS", "0") == "1"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    for name, desc in [
        ("read_file", "Read a file of the project."),
        ("write_file", "Write a file of the project."),
        ("run", "Run a shell command in the project and return its output."),
    ]
]

SYSTEM = (
    "You are a careful coding agent working in a small Python project. Read the tool output you "
    "are given, say in two or three sentences what it shows and what you would do next."
)
if SYSTEM_LINES:
    SYSTEM += "\n" + "\n".join(
        f"Rule {i}: keep module {i % 17} under {100 + i % 40} lines, name tests test_{i % 29}_case, and "
        f"run `make check-{i % 13}` before a change to package {i % 11} is reported."
        for i in range(SYSTEM_LINES)
    )


def post(body):
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code} from the server: {e.read().decode(errors='replace')[:2000]}")


def block(k):
    """~500 tokens of test-runner output, different every turn."""
    lines = [f"$ pytest -q tests/test_step_{k}.py"]
    for i in range(BLOCK_LINES):
        state = "PASSED" if (i * 7 + k) % 5 else "FAILED"
        lines.append(f"tests/test_step_{k}.py::test_case_{i:02d} {state} [{(i + 1) * 100 // BLOCK_LINES:3d}%] "
                     f"value={(i * 37 + k * 11) % 997}")
    lines.append(f"==== {BLOCK_LINES - BLOCK_LINES // 5} passed, {BLOCK_LINES // 5} failed in {k + 1}.{k * 3 % 10}s ====")
    return "\n".join(lines)


def ask(messages, cache):
    began = time.monotonic()
    body = {"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": REPLY, "cache_prompt": cache}
    if THINKING_OFF:
        body["reasoning_effort"] = "none"
    r = post(body)
    wall = (time.monotonic() - began) * 1000
    t = r.get("timings", {})
    return r, {
        "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
        "prompt_n": t.get("prompt_n"),
        "cache_n": t.get("cache_n"),
        "prompt_ms": t.get("prompt_ms"),
        "host_ms": wall - (t.get("prompt_ms") or 0) - (t.get("predicted_ms") or 0),
        "finish": r["choices"][0].get("finish_reason"),
    }


def main():
    rows = {"reuse": [], "cold": []}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": block(0)}]
    asked = []
    for k in range(TURNS):
        asked.append(json.loads(json.dumps(messages)))
        r, row = ask(messages, True)
        rows["reuse"].append(row)
        print(json.dumps({"arm": "reuse", "turn": k + 1, **row}), flush=True)
        msg = r["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if calls:
            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
            for c in calls:
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": block(k + 1)})
        else:
            # A reply cut inside its reasoning has no content, and the template refuses an empty
            # assistant message: the history carries a line of the client's own instead.
            messages.append({"role": "assistant", "content": msg.get("content") or "Noted."})
            messages.append({"role": "user", "content": block(k + 1)})
    for k, m in enumerate(asked):
        _, row = ask(m, False)
        rows["cold"].append(row)
        print(json.dumps({"arm": "cold", "turn": k + 1, **row}), flush=True)
    if RETRY:
        # The last cold request left the slot holding turn TURNS' prompt, cut at the marks a cold call takes. A retry of the
        # last turn's tool results (a turn may call more than one tool, and its results then share one message start) and then
        # of the assistant message before them shares the prompt up to that message and restarts from the nearest checkpoint at
        # or below it: a call cut at each of its last message starts keeps nearly the whole prompt, one cut only at its first
        # message start keeps the 16,384-position point.
        last = json.loads(json.dumps(asked[-1]))
        asst = max(i for i, m in enumerate(last) if m["role"] == "assistant")
        rows["retry"] = []
        for name, at in (("retry_tool", len(last) - 1), ("retry_assistant", asst)):
            last[at] = {**last[at], "content": block(97 + at)}
            _, row = ask(last, True)
            rows["retry"].append({"edited": name, "index": at, **row})
            print(json.dumps({"arm": "retry", "edited": name, "index": at, **row}), flush=True)
    if TALKS:
        # back: the conversation's next turn. edited: its last user message replaced (the first, where every turn since was a
        # tool's). fresh: another conversation under the same system prompt and tools. A seat that keeps a point where a user's
        # message opens feeds that message alone in the last two; one that keeps none there feeds the whole prompt.
        last = asked[-1]
        user = max(i for i, m in enumerate(last) if m["role"] == "user")
        rows["talks"] = []
        for name, m in (
            ("back", messages),
            ("edited", last[:user] + [{"role": "user", "content": block(200)}]),
            ("fresh", [last[0], {"role": "user", "content": block(201)}]),
        ):
            _, between = ask([{"role": "user", "content": "Name this session in four words."}], True)
            _, row = ask(m, True)
            rows["talks"].append({"talk": name, "between": between, **row})
            print(json.dumps({"arm": "talks", "talk": name, **row}), flush=True)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    print("turn prompt_tokens | reuse: prompt_n cache_n prompt_ms host_ms | cold: prompt_n cache_n prompt_ms host_ms")
    for k in range(TURNS):
        a, b = rows["reuse"][k], rows["cold"][k]
        total = (a["prompt_n"] or 0) + (a["cache_n"] or 0)
        print(f"{k + 1:4d} {a['prompt_tokens']!s:>13} | {a['prompt_n']!s:>14} {a['cache_n']!s:>7} "
              f"{a['prompt_ms'] or 0:9.1f} {a['host_ms']:8.1f} ({100 * (a['cache_n'] or 0) / max(total, 1):4.1f} % reused) | "
              f"{b['prompt_n']!s:>13} {b['cache_n']!s:>7} {b['prompt_ms'] or 0:9.1f} {b['host_ms']:8.1f}")


main()
