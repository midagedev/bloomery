"""Reference renders of Ling 3.3's chat template for ling33-renders.json.

usage (jinja2 3.1.x; the chat template is the model folder's own `chat_template.jinja`, 11,107 bytes):
    python3 render_ling33.py ling33-chat-template.jinja > ling33-renders.json

The environment is Hugging Face's `apply_chat_template` one: an immutable sandboxed environment with trim_blocks,
lstrip_blocks, the loopcontrols extension and the `generation` tag (transformers' AssistantTracker: the block renders its
body); `tojson` is json.dumps with ensure_ascii=False, indent=None, separators=None and sort_keys=False as defaults; the
global raise_exception. The template writes no BOS: a prompt starts at `<role>SYSTEM</role>`.

Each case's `vars` are the variables the template renders with. The token ids of every prompt are
crates/tokenizer/tests/ling33-chat-ids.tsv (`tools/hf-pins.py <folder> ling33-renders.json`), in this order.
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
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search <docs> & \"notes\" — it's fast.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filter": {"type": "object", "properties": {"lang": {"enum": ["ko", "en", None]}, "min": {"type": "number", "default": 0.5}}},
            },
        },
    },
}
BARE = {"name": "get_time", "description": "The time now.", "parameters": {"type": "object", "properties": {}}}

HI = [{"role": "user", "content": "Hi"}]


def system(content):
    return {"role": "system", "content": content}


def user(content):
    return {"role": "user", "content": content}


def said(content, reasoning=None, calls=None):
    turn = {"role": "assistant", "content": content}
    if reasoning is not None:
        turn["reasoning_content"] = reasoning
    if calls is not None:
        turn["tool_calls"] = calls
    return turn


def call(id_, name, arguments):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def answer(id_, content):
    return {"role": "tool", "tool_call_id": id_, "content": content}


def turns(messages, **more):
    return {"messages": messages, "add_generation_prompt": True, **more}


HISTORY = [user("1+1?"), said("2", "Add."), user("And 2+2?"), said("4", "\nAdd again.\n"), user("Thanks.")]
TWO = [
    user("Weather in Seoul and Busan?"),
    said("Checking.", "Two cities.", [
        call("c2", "get_weather", {"location": "서울", "days": 3}),
        call("c1", "get_weather", {"location": "Busan"}),
    ]),
]
STEPS = [
    system("You are a coding agent."),
    user("Fix the test."),
    said("", "Read it first.", [call("a", "search", {"query": "test_sum"})]),
    answer("a", "def test_sum(): assert sum([1, 2]) == 4"),
    said("The expected value is wrong.", "4 should be 3.", [call("b", "search", {"query": "sum(", "filter": {"lang": "en", "min": 1}})]),
    answer("b", "1 match"),
]
IMAGE = {"type": "image", "image": "x"}
VIDEO = {"type": "video", "video": "y"}

CASES = [
    # The switch, the system turn and the generation prompt.
    ("a user turn, thinking by default", turns(HI)),
    ("thinking on by name", turns(HI, enable_thinking=True)),
    ("thinking off", turns(HI, enable_thinking=False)),
    ("no generation prompt", {"messages": HI, "add_generation_prompt": False}),
    ("no generation prompt, thinking off", {"messages": HI, "enable_thinking": False}),
    ("a system turn", turns([system("Answer in one sentence."), user("Why is the sky blue?")])),
    ("a system turn that ends its line", turns([system("Answer in one sentence.\n"), user("Why?")])),
    ("an empty system turn", turns([system(""), user("Hi")])),
    ("a system turn with no content", turns([system(None), user("Hi")])),
    ("a system turn that says thinking on, the switch off", turns([system("detailed thinking on"), user("Hi")], enable_thinking=False)),
    ("a system turn that says thinking off", turns([system("Be brief. detailed thinking off"), user("Hi")])),
    ("a system turn that says thinking off, with tools", turns([system("detailed thinking off"), user("Hi")], tools=[WEATHER])),
    ("a system turn in text parts", turns([system([{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}]), user("Hi")])),
    ("a second system turn", turns([system("One."), user("Hi"), said("Hello."), system("Now in Korean."), user("Again.")])),
    ("a turn of another role", turns([{"role": "developer", "content": "Use tabs."}, user("Hi")])),
    ("Korean, Chinese, emoji and template marks", turns([system("짧게 답하라."), user("하늘은 왜 파란가? 天空 ☃ 🙂‍↕️ \"q\" {{ x }} {% y %} <b>&amp;")])),
    ("an empty user turn", turns([user("")])),
    ("text parts, one with no type", turns([user([{"type": "text", "text": "Look: "}, {"text": "and tell me."}])])),
    # Tools.
    ("a tool", turns(HI, tools=[WEATHER])),
    ("a tool, thinking off", turns(HI, tools=[WEATHER], enable_thinking=False)),
    ("a system turn and two tools", turns([system("Use the tools."), user("Hi")], tools=[WEATHER, SEARCH])),
    ("a tool with no function wrapper", turns(HI, tools=[BARE])),
    ("an empty tool list", turns([system("Use the tools."), user("Hi")], tools=[])),
    # Thinking over several turns.
    ("the thinking of earlier turns kept", turns(HISTORY)),
    ("the thinking of earlier turns kept, thinking off now", turns(HISTORY, enable_thinking=False)),
    ("the thinking of earlier turns dropped", turns(HISTORY, preserve_thinking=False)),
    ("thinking written in the content", turns([user("1+1?"), said("<think>\nAdd.\n</think>\n\n2"), user("Sure?")])),
    ("thinking closed in the content and never opened", turns([user("1+1?"), said("Add.</think>2"), user("Sure?")])),
    ("empty reasoning beside thinking in the content", turns([user("1+1?"), said("<think>Add.</think>2", ""), user("Sure?")])),
    ("reasoning beside a think tag in the content", turns([user("1+1?"), said("The tag is </think>.", "Say it."), user("Sure?")])),
    ("content that starts with line ends, with reasoning and without", turns([user("A"), said("\n\nx\n", "\nr\n"), user("B"), said("\n\ny\n"), user("C")])),
    ("an answer to go on from", {"messages": [user("Count."), said("One, two,", "Slowly.")], "add_generation_prompt": False}),
    # Calls and their results.
    ("two calls and their results in order", turns(TWO + [answer("c2", "Seoul 3"), answer("c1", "Busan 9")], tools=[WEATHER])),
    ("results put in their calls' order", turns(TWO + [answer("c1", "Busan 9"), answer("c2", "Seoul 3")], tools=[WEATHER])),
    ("a result's id twice: the order they came in", turns(TWO + [answer("c1", "Busan 9"), answer("c1", "Busan 8")], tools=[WEATHER])),
    ("a result whose id no call has", turns(TWO + [answer("c9", "?"), answer("c2", "Seoul 3")], tools=[WEATHER])),
    ("results with no ids", turns(TWO + [{"role": "tool", "content": "Busan 9"}, {"role": "tool", "content": "Seoul 3"}], tools=[WEATHER])),
    ("one result for two calls", turns(TWO + [answer("c1", "Busan 9")], tools=[WEATHER])),
    ("integer ids out of order", turns([user("Both?"), said("", None, [call(7, "search", {"query": "a"}), call(8, "search", {"query": "b"})]), answer(8, "B"), answer(7, "A")])),
    ("a result that holds an image stays where it came", turns(TWO + [answer("c1", [IMAGE]), answer("c2", "Seoul 3")], tools=[WEATHER])),
    ("a result in text parts, an empty one", turns(TWO + [answer("c2", [{"type": "text", "text": "Seoul "}, {"type": "text", "text": "3"}]), answer("c1", "")])),
    ("a result with no call before it", turns([user("Time?"), answer("t1", "12:00")])),
    ("a result as the first turn", turns([answer("t1", "12:00"), user("Go on.")])),
    ("a call with no arguments and no content", turns([user("Time?"), said(None, None, [call("t", "get_time", {})]), answer("t", "12:00")], tools=[BARE])),
    ("a call with no function wrapper", turns([user("Time?"), said("", "Ask.", [{"id": "t", "name": "get_time", "arguments": {"zone": "Asia/Seoul"}}]), answer("t", "12:00")])),
    ("argument values of every kind", turns([user("Go."), said("On it.\n\n", None, [call("k", "search", {
        "query": "a \"b\"\n  c <d> & 'e' 한글", "n": 3, "x": 2.5, "tiny": 1e-07, "big": 1e20, "yes": True, "no": False, "none": None,
        "list": [1, "두", {"z": 1, "a": []}], "empty": "", "json": "{\"k\": 1}",
    })]), answer("k", "ok")])),
    ("three calls, content that ends its lines", turns([user("Go."), said("On it.\n", "Three.", [
        call("1", "search", {"query": "a"}), call("2", "get_time", {}), call("3", "search", {"query": "c"})])])),
    ("steps of an agent, its thinking kept", turns(STEPS, tools=[SEARCH])),
    ("steps of an agent, its thinking dropped before the last question only", turns(HISTORY[:2] + STEPS[1:], tools=[SEARCH], preserve_thinking=False)),
    ("steps of an agent, answered, and a new question", turns(STEPS + [said("Fixed.", "Done."), user("And the docs?")], tools=[SEARCH], preserve_thinking=False)),
    ("a user turn that is a tool response is no question", turns([user("Go."), said("x", "r1"), user("<tool_response>\n1\n</tool_response>"), said("y", "r2"), user("<tool_response>\n2\n</tool_response>")], preserve_thinking=False)),
    # Media, which the seat refuses before a render, and the template's own refusals.
    ("an image and a video", turns([user([IMAGE, {"type": "text", "text": "What is it?"}, VIDEO])])),
    ("images counted by name", turns([user([IMAGE, {"image_url": {"url": "z"}}]), said("Two."), user([IMAGE, VIDEO])], add_vision_id=True)),
    ("no turns", turns([])),
    ("content that is a number", turns([user(3)])),
    ("a part of an unknown kind", turns([user([{"type": "input_audio", "input_audio": {}}])])),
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
            "template": "ling33-chat-template.jinja",
            "reference": f"jinja2 {jinja2.__version__} (Python {sys.version.split()[0]}), the Hugging Face chat-template environment "
            "(ImmutableSandboxedEnvironment with trim_blocks, lstrip_blocks, the loopcontrols extension and the generation tag; "
            "tojson = json.dumps with ensure_ascii=False, indent=None, separators=None, sort_keys=False as defaults; the global "
            "raise_exception; no strftime_now); a case jinja2 refused carries its error in place of a prompt. Script: "
            "crates/jinja/tests/fixtures/render_ling33.py, run as `python3 render_ling33.py ling33-chat-template.jinja > ling33-renders.json`",
            "cases": cases,
        },
        sys.stdout,
        ensure_ascii=False,
        indent=2,
    )
    print()


main(sys.argv[1])
