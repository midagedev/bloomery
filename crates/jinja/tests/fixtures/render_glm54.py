"""Reference renders of the GLM-5.4 chat template for glm54-renders.json.

usage (jinja2 3.1.x; the chat template is the model folder's own `chat_template.jinja`, 10,830 bytes):
    python3 render_glm54.py glm54-chat-template.jinja > glm54-renders.json

The environment is Hugging Face's `apply_chat_template` one: an immutable sandboxed environment with trim_blocks,
lstrip_blocks, the loopcontrols extension and the `generation` tag (transformers' AssistantTracker: the block renders its
body); `tojson` is json.dumps with ensure_ascii=False, indent=None, separators=None and sort_keys=False as defaults; the
global raise_exception. The template takes no bos_token: it writes `[gMASK]<sop>` itself.

Each case's `vars` are the variables the template renders with. The tool cases hold the template's two orders: answers
sorted into their calls' order by id where every id is there once, and left as they came where one repeats or is missing.
"""
import json
import sys

import jinja2
import jinja2.ext as jinja2_ext
from jinja2 import nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

class Generation(jinja2_ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_generation", []), [], [], body).set_lineno(lineno)

    def _generation(self, caller):
        return caller()


env = ImmutableSandboxedEnvironment(
    trim_blocks=True,
    lstrip_blocks=True,
    extensions=[jinja2_ext.loopcontrols, Generation],
)


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
)
env.globals["raise_exception"] = raise_exception

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string", "description": "City name, e.g. 서울."}, "days": {"type": "integer"}},
            "required": ["location"],
        },
        "strict": True,
    },
}
TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "The time now.",
        "parameters": {"type": "object", "properties": {}},
        "defer_loading": True,
    },
}

HI = [{"role": "user", "content": "Hi"}]


def call(id_, name, arguments):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def answer(id_, content):
    return {"role": "tool", "tool_call_id": id_, "content": content}


CALLS = [
    {"role": "user", "content": "Weather in Seoul and Busan?"},
    {"role": "assistant", "content": "Checking.", "reasoning_content": "Two cities.", "tool_calls": [
        call("c2", "get_weather", {"location": "서울", "days": 3, "detail": {"hourly": True, "n": [1, 2.5, None]}}),
        call("c1", "get_weather", {"location": "Busan"}),
    ]},
]
HISTORY = [
    {"role": "user", "content": "1+1?"},
    {"role": "assistant", "content": "2", "reasoning_content": "Add."},
    {"role": "user", "content": "And 2+2?"},
    {"role": "assistant", "content": "<think>Add again.</think>\n4 "},
    {"role": "user", "content": "Thanks."},
]
REFERENCE = [{"type": "tool_reference", "name": "get_time"}]

CASES = [
    ("a user turn, the default effort", {"messages": HI, "add_generation_prompt": True}),
    ("effort low", {"messages": HI, "add_generation_prompt": True, "reasoning_effort": "low"}),
    ("effort high", {"messages": HI, "add_generation_prompt": True, "reasoning_effort": "high"}),
    ("an effort the template does not name is its default", {"messages": HI, "add_generation_prompt": True, "reasoning_effort": "medium"}),
    ("a system turn, Korean, no generation prompt", {"messages": [
        {"role": "system", "content": "짧게 답하라."},
        {"role": "user", "content": "하늘은 왜 파란가? ☃ \"quoted\""},
    ], "add_generation_prompt": False}),
    ("content parts", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Look: "},
        {"type": "image_url", "image_url": {"url": "x"}},
        {"type": "video", "video": "y"},
        {"type": "input_audio", "input_audio": {}},
        " and tell me.",
    ]}], "add_generation_prompt": True}),
    ("thinking of earlier turns kept", {"messages": HISTORY, "add_generation_prompt": True}),
    ("thinking of earlier turns cleared", {"messages": HISTORY, "add_generation_prompt": True, "clear_thinking": True}),
    ("two tools, one deferred", {"messages": HI, "tools": [WEATHER, TIME], "add_generation_prompt": True}),
    ("answers put in their calls' order", {"messages": CALLS + [answer("c1", "Busan 9"), answer("c2", "Seoul 3")],
        "tools": [WEATHER], "add_generation_prompt": True}),
    ("an answer's id twice: the order they came in", {"messages": CALLS + [answer("c1", "Busan 9"), answer("c1", "Busan 8")],
        "tools": [WEATHER], "add_generation_prompt": True}),
    ("an answer whose id no call has", {"messages": CALLS + [answer("c9", "?"), answer("c2", "Seoul 3")],
        "tools": [WEATHER], "add_generation_prompt": True}),
    ("answers in one turn's list of outputs", {"messages": CALLS + [{"role": "tool", "content": [
        {"tool_call_id": "c1", "output": "Busan 9"},
        {"tool_call_id": "c2", "output": [{"type": "text", "text": "Seoul "}, "3"]},
    ]}], "tools": [WEATHER], "add_generation_prompt": True}),
    ("a deferred tool given by reference", {"messages": CALLS + [answer("c1", REFERENCE), answer("c2", "Seoul 3")],
        "tools": [WEATHER, TIME], "add_generation_prompt": True}),
    ("a reference inside a list of outputs", {"messages": CALLS + [{"role": "tool", "content": [
        {"tool_call_id": "c2", "output": REFERENCE},
        {"tool_call_id": "c1", "output": "Busan 9"},
    ]}], "tools": [WEATHER, TIME], "add_generation_prompt": True}),
    ("an answer in text parts, then the turn goes on", {"messages": CALLS + [
        answer("c2", [{"type": "text", "text": "Seoul 3"}]), answer("c1", ""),
        {"role": "assistant", "content": "Seoul 3, Busan unknown."},
        {"role": "user", "content": "Thanks."},
    ], "tools": [WEATHER], "add_generation_prompt": True}),
    ("an answer with no call before it", {"messages": [
        {"role": "user", "content": "Time?"}, answer("t1", "12:00"),
    ], "add_generation_prompt": True}),
]


def main(path):
    template = env.from_string(open(path, encoding="utf-8").read())
    cases = []
    for name, vars_ in CASES:
        vars_ = dict(vars_)
        entry = {"name": name, "vars": vars_}
        try:
            entry["prompt"] = template.render(**vars_)
        except jinja2.exceptions.TemplateError as e:
            entry["error"] = f"TemplateError: {e}"
        cases.append(entry)
    json.dump(
        {
            "template": "glm54-chat-template.jinja",
            "reference": f"jinja2 {jinja2.__version__} (Python {sys.version.split()[0]}), the Hugging Face chat-template environment "
            "(ImmutableSandboxedEnvironment with trim_blocks, lstrip_blocks, the loopcontrols extension and the generation tag; "
            "tojson = json.dumps with ensure_ascii=False, indent=None, separators=None, sort_keys=False as defaults; the global "
            "raise_exception; no strftime_now); a case jinja2 refused carries its error in place of a prompt. Script: "
            "crates/jinja/tests/fixtures/render_glm54.py, run as `python3 render_glm54.py glm54-chat-template.jinja > glm54-renders.json`",
            "cases": cases,
        },
        sys.stdout,
        ensure_ascii=False,
        indent=2,
    )
    print()


main(sys.argv[1])
