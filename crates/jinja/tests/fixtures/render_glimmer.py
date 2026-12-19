"""Reference renders of the Muse Glimmer 1.5 chat template for glimmer-renders.json.

usage (jinja2 3.1.x; the chat template is the file's own: `chat_template.jinja` of the NVFP4 folder, which is
`tokenizer.chat_template` of Meta's GGUF, byte for byte, 17,034 bytes):
    python3 render_glimmer.py glimmer-chat-template.jinja > glimmer-renders.json

The environment is Hugging Face's `apply_chat_template` one: an immutable sandboxed environment with trim_blocks,
lstrip_blocks, the loopcontrols extension and the `generation` tag (transformers' AssistantTracker: the block renders its
body); `tojson` is json.dumps with ensure_ascii=False, indent=None, separators=None and sort_keys=False as defaults; the
global raise_exception. `strftime_now` is not defined, as in bloomery-serve, so no `Current date` line is written (a
render that read the clock could not be a fixture). `bos_token` is the vocabulary's token 200000.

Each case's `vars` are the variables the template renders with. A case jinja2 refused carries its error in place of a
prompt. The cases with tools hold the template's `rt.names | unique(case_sensitive=true) | sort(case_sensitive=true)`
(the valid-recipients line): the namespaces named alike and the ones that differ by case only tell a `unique` that
ignores case, or that keeps every item, from jinja2's.
"""
import json
import sys

import jinja2
import jinja2.ext as jinja2_ext
from jinja2 import nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

BOS = "<|begin_of_text|>"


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
            "properties": {
                "location": {"type": "string", "description": "City name, e.g. 서울."},
                "days": {"type": "integer"},
            },
            "required": ["location"],
        },
    },
}
TIME = {
    "type": "function",
    "function": {"name": "get_time", "description": "The time now.", "parameters": {"type": "object", "properties": {}}},
}


def namespace(name, *functions):
    return {"type": "namespace", "name": name, "description": f"The {name} tools.", "tools": list(functions)}


HI = [{"role": "user", "content": "Hi"}]
ASK = [{"role": "user", "content": "Weather in Seoul?"}]


def call(id_, name, arguments):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


CASES = [
    ("a user turn, the default effort", {"messages": HI, "add_generation_prompt": True}),
    ("effort low", {"messages": HI, "add_generation_prompt": True, "reasoning_effort": "low"}),
    ("effort medium, a system turn that names the effort", {"messages": [
        {"role": "system", "content": "Be terse. Reasoning effort is yours to pick."},
        {"role": "user", "content": "Hi"},
    ], "add_generation_prompt": True, "reasoning_effort": "medium"}),
    ("effort high, a developer turn", {"messages": [
        {"role": "developer", "content": "Answer in Korean."},
        {"role": "user", "content": "Hi"},
    ], "add_generation_prompt": True, "reasoning_effort": "high"}),
    ("one tool", {"messages": ASK, "tools": [WEATHER], "add_generation_prompt": True}),
    ("one tool, effort low", {"messages": ASK, "tools": [WEATHER], "add_generation_prompt": True, "reasoning_effort": "low"}),
    ("two plain tools", {"messages": ASK, "tools": [WEATHER, TIME], "add_generation_prompt": True}),
    ("namespaces: one name twice and two that differ by case", {"messages": ASK, "tools": [
        namespace("tools", WEATHER["function"]),
        namespace("Tools", TIME["function"]),
        namespace("tools", TIME["function"]),
        WEATHER,
    ], "add_generation_prompt": True}),
    ("namespaces named alike", {"messages": ASK, "tools": [
        namespace("zeta", WEATHER["function"]),
        namespace("zeta", TIME["function"]),
        namespace("alpha", TIME["function"]),
    ], "add_generation_prompt": True}),
    ("a tool call and its answer by id", {"messages": [
        {"role": "user", "content": "Weather in Seoul?"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [
            call("c1", "get_weather", {"location": "서울", "days": 3, "detail": {"hourly": True, "n": [1, 2.5, None]}}),
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"},
        {"role": "assistant", "content": "21 degrees."},
        {"role": "user", "content": "Thanks."},
    ], "tools": [WEATHER, TIME], "add_generation_prompt": True}),
    ("reasoning and a call in one assistant turn", {"messages": [
        {"role": "user", "content": "Time?"},
        {"role": "assistant", "content": "", "reasoning_content": "The user wants the time.",
         "tool_calls": [call("t1", "get_time", {})]},
    ], "tools": [TIME], "add_generation_prompt": False}),
    ("a json_schema response format", {"messages": HI, "add_generation_prompt": True, "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "r", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
    }}),
    ("content parts with an image and a video", {"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "서울 날씨? ☃ \"quoted\" <|eot|> <image>"},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "video", "video": "y"},
        ]},
    ], "add_generation_prompt": True}),
    ("an unsupported effort is refused", {"messages": HI, "add_generation_prompt": True, "reasoning_effort": "max"}),
    ("a tool answer that names no call is refused", {"messages": [
        {"role": "user", "content": "Time?"},
        {"role": "tool", "content": "12:00"},
    ], "add_generation_prompt": False}),
    ("JSON-encoded arguments are refused", {"messages": [
        {"role": "user", "content": "Time?"},
        {"role": "assistant", "content": "", "tool_calls": [call("t1", "get_time", "{\"tz\": \"UTC\"}")]},
    ], "add_generation_prompt": False}),
]


def main(path):
    template = env.from_string(open(path, encoding="utf-8").read())
    cases = []
    for name, vars_ in CASES:
        vars_ = dict(vars_, bos_token=BOS)
        entry = {"name": name, "vars": vars_}
        try:
            entry["prompt"] = template.render(**vars_)
        except jinja2.exceptions.TemplateError as e:
            entry["error"] = f"TemplateError: {e}"
        cases.append(entry)
    json.dump(
        {
            "template": "glimmer-chat-template.jinja",
            "reference": f"jinja2 {jinja2.__version__} (Python {sys.version.split()[0]}), the Hugging Face chat-template environment "
            "(ImmutableSandboxedEnvironment with trim_blocks, lstrip_blocks, the loopcontrols extension and the generation tag; "
            "tojson = json.dumps with ensure_ascii=False, indent=None, separators=None, sort_keys=False as defaults; the global "
            "raise_exception; no strftime_now); a case jinja2 refused carries its error in place of a prompt. Script: "
            "crates/jinja/tests/fixtures/render_glimmer.py, run as `python3 render_glimmer.py glimmer-chat-template.jinja > glimmer-renders.json`",
            "cases": cases,
        },
        sys.stdout,
        ensure_ascii=False,
        indent=2,
    )
    print()


main(sys.argv[1])
