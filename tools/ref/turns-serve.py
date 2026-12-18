"""A growing agent-like conversation against a chat server (tools/ref/with-serve.sh's client): TURNS turns, each request the
previous one, the reply and ~500 tokens of new tool output, asked first with the prompt cache on (the seat keeps the prefix) and
then the same requests with it off (`cache_prompt` false). One line a request and a table at the end, with the server's own
timings (prompt_n, cache_n, prompt_ms): a reading, never a sitting number.

    python3 tools/ref/turns-serve.py OUT.json [TURNS]      # the server's address in BLOOMERY_URL
"""

import json
import os
import sys
import urllib.error
import urllib.request

URL = os.environ["BLOOMERY_URL"]
OUT = sys.argv[1]
TURNS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
REPLY = 160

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
    for i in range(36):
        state = "PASSED" if (i * 7 + k) % 5 else "FAILED"
        lines.append(f"tests/test_step_{k}.py::test_case_{i:02d} {state} [{(i + 1) * 100 // 36:3d}%] "
                     f"value={(i * 37 + k * 11) % 997}")
    lines.append(f"==== {36 - 36 // 5} passed, {36 // 5} failed in {k + 1}.{k * 3 % 10}s ====")
    return "\n".join(lines)


def ask(messages, cache):
    r = post({"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": REPLY,
              "cache_prompt": cache})
    t = r.get("timings", {})
    return r, {
        "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
        "prompt_n": t.get("prompt_n"),
        "cache_n": t.get("cache_n"),
        "prompt_ms": t.get("prompt_ms"),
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
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    print("turn prompt_tokens | reuse: prompt_n cache_n prompt_ms | cold: prompt_n cache_n prompt_ms")
    for k in range(TURNS):
        a, b = rows["reuse"][k], rows["cold"][k]
        print(f"{k + 1:4d} {a['prompt_tokens']!s:>13} | {a['prompt_n']!s:>14} {a['cache_n']!s:>7} "
              f"{a['prompt_ms'] or 0:9.1f} | {b['prompt_n']!s:>13} {b['cache_n']!s:>7} {b['prompt_ms'] or 0:9.1f}")


main()
