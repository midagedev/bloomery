"""Reference renders of Amazon Ergo's chat template for ergo-renders.json.

usage (jinja2 3.1.x; the chat template is the file's own, `tokenizer.chat_template`, byte for byte the
fixture's and the mixed file's first shard: 5,978 bytes, sha256 e97f1384e4a53798..., 2026-12-06):
    python3 render_ergo.py ergo-chat-template.jinja > ergo-renders.json

The environment is render_glm5.py's, line for line (ik_llama.cpp tests/test-jinja.cpp's py_script): SandboxedEnvironment
with trim_blocks, lstrip_blocks and the loopcontrols extension; `tojson` is json.dumps with ensure_ascii=False, indent=None,
separators=None, sort_keys=False as defaults; the globals strftime_now and raise_exception.

The format: each turn is `Label<ctrl0>...<ctrl100>`, turns joined by a newline; with no system or developer message the
first turn is the template's default system prompt; an assistant turn is `<ctrl1>`, its reasoning, `<ctrl2>`, its content,
its calls each `<ctrl3>{"name":...,"arguments":...}<ctrl4>`; the tool definitions follow the first system turn; a tool
result follows the assistant turn it answers, in the order of the calls that carry ids, then every result matching no call;
the generation prompt is `\\nAssistant<ctrl0><ctrl1>`, closed by `<ctrl2>` when `enable_thinking` is false.

The variables are the ones bloomery-serve's render_chat (crates/serve/src/api.rs) passes for a body: messages,
add_generation_prompt (the body's boolean, else true), tools and enable_thinking when present, `tools` undefined where
the request names none. Every object is written with its keys sorted, at every level, as the other fixtures are.

A case jinja2 refused carries its error in place of a prompt.
"""
import json
import sys
from datetime import datetime

import jinja2
import jinja2.ext as jinja2_ext
from jinja2.sandbox import SandboxedEnvironment

env = SandboxedEnvironment(
    trim_blocks=True,
    lstrip_blocks=True,
    extensions=[jinja2_ext.loopcontrols],
)


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
)
env.globals["strftime_now"] = lambda format: datetime.now().strftime(format)
env.globals["raise_exception"] = raise_exception

WEATHER = {
    "function": {
        "description": "Current weather for a city.",
        "name": "get_weather",
        "parameters": {
            "properties": {
                "days": {"type": "integer"},
                "location": {"description": "City name, e.g. 서울.", "type": "string"},
            },
            "required": ["location"],
            "type": "object",
        },
    },
    "type": "function",
}
TIME = {
    "function": {"description": "The time now.", "name": "get_time", "parameters": {"properties": {}, "type": "object"}},
    "type": "function",
}
# No `type` and no `description`: the template's root defaults go in first.
NOTE = {
    "function": {
        "name": "save_note",
        "parameters": {
            "properties": {
                "filter": {"type": "object"},
                "n": {"minimum": 0.5, "type": "number"},
                "on": {"type": "boolean"},
                "tags": {"items": {"type": "string"}, "type": "array"},
                "text": {"type": "string"},
            }
        },
    },
    "type": "function",
}
# A `type` alone: the template appends empty properties.
TYPED = {"function": {"name": "typed", "parameters": {"type": "object"}}, "type": "function"}
# No `parameters` at all: the template plans the empty object for it; ones that are no object it refuses.
BARE = {"function": {"name": "bare"}, "type": "function"}
LISTED = {"function": {"name": "listed", "parameters": ["a"]}, "type": "function"}


def call(id_, name, arguments):
    return {"function": {"arguments": arguments, "name": name}, "id": id_, "type": "function"}


HI = [{"content": "Hi", "role": "user"}]
THINKING = [
    {"content": "What is the capital of France?", "role": "user"},
    {"content": "Paris.", "reasoning_content": "The user asks for a capital.\n", "role": "assistant"},
    {"content": "And of Italy?", "role": "user"},
    {"content": "Hello again.", "reasoning_content": "The user repeats.", "role": "assistant"},
]

CASES = [
    ("a user turn", {"messages": HI, "add_generation_prompt": True}),
    ("a system turn and a user turn", {"add_generation_prompt": True, "messages": [
        {"content": "  You are terse.\n", "role": "system"},
        {"content": "Hi", "role": "user"},
    ]}),
    ("a developer turn is the system's", {"add_generation_prompt": True, "messages": [
        {"content": "Be brief.", "role": "developer"},
        {"content": "Hi", "role": "user"},
    ]}),
    ("a Korean user turn", {"add_generation_prompt": True, "messages": [
        {"content": "안녕하세요. 서울을 소개해 주세요. ☃ \"quoted\" <b>", "role": "user"},
    ]}),
    ("no generation prompt", {"add_generation_prompt": False, "messages": HI}),
    ("thinking off closes the span the generation prompt opens", {
        "add_generation_prompt": True, "enable_thinking": False, "messages": HI,
    }),
    ("a history with the reasoning of every assistant turn", {"add_generation_prompt": True, "messages": THINKING}),
    ("an assistant turn with no reasoning still has its span", {"add_generation_prompt": True, "messages": [
        {"content": "Hi", "role": "user"},
        {"content": "Hello!", "role": "assistant"},
        {"content": "Again?", "role": "user"},
    ]}),
    ("content parts", {"add_generation_prompt": True, "messages": [
        {"content": [{"text": "Be brief.", "type": "text"}, {"text": "No lists.", "type": "text"}], "role": "system"},
        {"content": [{"text": "서울 날씨? ☃ \"quoted\" <b>", "type": "text"}, "a bare string part"], "role": "user"},
        {"content": [{"text": "Sunny.", "type": "text"}, {"text": " Cold.", "type": "text"}], "reasoning_content": [
            {"text": "Looked it up.", "type": "text"},
        ], "role": "assistant"},
        {"content": "Thanks.", "role": "user"},
    ]}),
    ("a null content is an empty turn", {"add_generation_prompt": True, "messages": [
        {"content": None, "role": "system"},
        {"content": None, "role": "user"},
    ]}),
    ("a tool-role turn before any call is a turn of its own", {"add_generation_prompt": True, "messages": [
        {"content": "12:00", "role": "function"},
        {"content": "Thanks.", "role": "user"},
    ]}),
    ("the definitions after the default system turn", {"add_generation_prompt": True, "messages": HI, "tools": [WEATHER, TIME]}),
    ("the definitions after the request's system turn, a later system turn without them", {
        "add_generation_prompt": True,
        "messages": [
            {"content": "You are terse.", "role": "system"},
            {"content": "No lists.", "role": "system"},
            {"content": "Weather and time in Seoul?", "role": "user"},
        ],
        "tools": [WEATHER, TIME],
    }),
    ("a schema with no type, one typed alone", {"add_generation_prompt": True, "messages": HI, "tools": [NOTE, TYPED]}),
    ("a call and its answer", {"add_generation_prompt": False, "messages": [
        {"content": "Weather in Seoul?", "role": "user"},
        {"content": "", "reasoning_content": "Look it up.", "role": "assistant", "tool_calls": [
            call("c1", "get_weather", {"days": 3, "detail": {"hourly": True, "n": [1, 2.5, None]}, "location": "서울"}),
        ]},
        {"content": "{\"temp\": 21}", "role": "tool", "tool_call_id": "c1"},
        {"content": "21 degrees.", "role": "assistant"},
    ], "tools": [WEATHER, TIME]}),
    ("two calls, two answers, then a user turn", {"add_generation_prompt": True, "messages": [
        {"content": "Weather and time in Seoul?", "role": "user"},
        {"content": "", "role": "assistant", "tool_calls": [
            call("", "get_weather", {"location": "Seoul"}),
            call("c2", "get_time", {}),
        ]},
        {"content": "12:00", "role": "tool", "tool_call_id": "c2"},
        {"content": "21", "role": "tool", "tool_call_id": "c1"},
        {"content": "Thanks.", "role": "user"},
    ], "tools": [WEATHER, TIME]}),
    ("an answer matching no call is written after the calls' answers", {"add_generation_prompt": True, "messages": [
        {"content": "Weather and time in Seoul?", "role": "user"},
        {"content": "", "role": "assistant", "tool_calls": [
            call("c1", "get_weather", {"location": "Seoul"}),
            call("c2", "get_time", {}),
        ]},
        {"content": "orphan", "role": "tool", "tool_call_id": "zz"},
        {"content": "12:00", "role": "tool", "tool_call_id": "c2"},
        {"content": "21", "role": "tool", "tool_call_id": "c1"},
        {"content": "later", "role": "tool", "tool_call_id": "yy"},
        {"content": "Thanks.", "role": "user"},
    ], "tools": [WEATHER, TIME]}),
    ("a call with no id: its answer matches no call", {"add_generation_prompt": False, "messages": [
        {"content": "Time?", "role": "user"},
        {"content": "", "role": "assistant", "tool_calls": [{"function": {"arguments": {}, "name": "get_time"}}]},
        {"content": "12:00", "role": "tool", "tool_call_id": "c"},
    ], "tools": [TIME]}),
    ("two calls of one id: each answer of it is written once", {"add_generation_prompt": False, "messages": [
        {"content": "Weather in Seoul and Busan?", "role": "user"},
        {"content": "", "role": "assistant", "tool_calls": [
            call("same", "get_weather", {"location": "Seoul"}),
            call("same", "get_weather", {"location": "Busan"}),
        ]},
        {"content": "21", "role": "tool", "tool_call_id": "same"},
    ], "tools": [WEATHER]}),
    ("a call with a string argument value", {"add_generation_prompt": False, "messages": [
        {"content": "Note.", "role": "user"},
        {"content": "", "role": "assistant", "tool_calls": [call("n", "save_note", '{"text": "a\\nb", "n": 1, "ok": false}')]},
        {"content": "saved", "role": "tool", "tool_call_id": "n"},
        {"content": "Saved.", "role": "assistant"},
    ], "tools": [NOTE]}),
    ("a call with no arguments key and no content", {"add_generation_prompt": False, "messages": [
        {"content": "Time?", "role": "user"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "get_time"}}]},
    ], "tools": [TIME]}),
    ("a generation prompt after a call and its answer", {"add_generation_prompt": True, "messages": [
        {"content": "Time?", "role": "user"},
        {"content": "", "role": "assistant", "tool_calls": [call("c", "get_time", {})]},
        {"content": "12:00", "role": "tool", "tool_call_id": "c"},
    ], "tools": [TIME]}),
    ("a tool with no parameters takes the empty object", {"add_generation_prompt": True, "messages": HI, "tools": [BARE]}),
    ("tool parameters that are no object are refused", {"add_generation_prompt": True, "messages": HI, "tools": [LISTED]}),
    ("an unknown role is refused", {"add_generation_prompt": True, "messages": [
        {"content": "Hi", "role": "user"},
        {"content": "...", "role": "narrator"},
    ]}),
    ("an image part is refused", {"add_generation_prompt": True, "messages": [
        {"content": [{"image": "x", "type": "image"}], "role": "user"},
    ]}),
]


def main():
    source = open(sys.argv[1], encoding="utf-8").read()
    template = env.from_string(source)
    cases = []
    for name, vars in CASES:
        case = {"name": name, "vars": vars}
        try:
            case["prompt"] = template.render(**vars)
        except Exception as e:  # jinja2 raised: the case records its error
            case["error"] = f"{type(e).__name__}: {e}"
        cases.append(case)
    out = {
        "template": "ergo-chat-template.jinja",
        "reference": (
            f"jinja2 {jinja2.__version__} (Python {sys.version.split()[0]}), the Hugging Face chat-template "
            "environment (SandboxedEnvironment with trim_blocks, lstrip_blocks and the loopcontrols extension; "
            "tojson = json.dumps with ensure_ascii=False, indent=None, separators=None, sort_keys=False as defaults; "
            "the globals strftime_now and raise_exception); a case jinja2 refused carries its error in place of a "
            "prompt. Script: crates/serve/tests/fixtures/render_ergo.py, run as "
            "`python3 render_ergo.py ergo-chat-template.jinja > ergo-renders.json`"
        ),
        "cases": cases,
    }
    sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


main()
