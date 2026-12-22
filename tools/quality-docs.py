#!/usr/bin/env python3
"""quality-docs.py — the token set of the quality tool (`tools/quality.sh`): four domains of documents, each a run of
ids by the model's own tokenizer.

    quality-docs.py --kind mistral --tokenizer tekken.json --en wiki.test.raw --ko eval-ko.txt --code eval-code.txt \\
        --out docs.tsv [--docs 12] [--len 256] [--tools-len 768]
    quality-docs.py --kind hf --tokenizer <dir with tokenizer.json> ... (a transformers tokenizer and its chat template)
    quality-docs.py ... --long 4 [--long-prompt 512 16384] [--long-tail 768] (several files a domain are read in order)

`en`, `ko` and `code` documents are windows of the text files at evenly spaced line starts (`en` at article headings of
the wikitext), BOS first where the tokenizer's chats begin with one, cut at `--len` ids. `tools` documents (cut at `--tools-len`) are
tool-calling chats written by the model's own template: user request, assistant tool call, tool result (rows and file
text cut from the code and English files), assistant answer, further rounds until `--len` ids are reached. The tool
chats' request and answer sentences are the fixed ones below, the rest comes from the files; the tool order rotates
from one document to the next. Only the positions that predict an assistant turn's ids are scored in `tools` (the rest
is the fixed prompt). Deterministic: one input, one output.

`--long N` writes instead N documents a domain and prompt length (`en-p512`, `en-p16384`, ..., no tools) of that
prompt and tail length, one after another in the files, scored from the row that predicts the first tail id: the set
for a change of the prompt pass, which the warm walk (`--score-path warm`: the prompt by the prompt pass, then steps)
reads. A short and a long prompt show an error that grows with length.

Run with the tokenizer's library present: mistral needs `mistral-common` (`uv run --no-project --prerelease allow --with
'mistral-common==2.0.0rc1' python -I tools/quality-docs.py ...`), hf needs `transformers`.

The output is `<domain>\\t<name>\\t<id,id,...>[\\t<from-to,from-to>]` a document after `#` lines naming the inputs by
sha256; the fourth column, when there, lists the half-open position ranges the scorer reads. exit: 0 written;
64 a usage error; 65 a file that is too small or a tokenizer refusal.
"""
import argparse
import hashlib
import json
import sys


class Refused(Exception):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


class Mistral:
    def __init__(self, path):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.tok = MistralTokenizer.from_file(path)
        self.base = self.tok.instruct_tokenizer.tokenizer
        self.name = f"mistral-common tekken {sha(path)}"

    def text(self, s):
        return self.base.encode(s, bos=True, eos=False)

    def chat(self, messages, tools):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        req = ChatCompletionRequest.from_openai(messages=messages, tools=tools)
        if messages[-1].get("prefix"):
            # `from_openai` drops the field.
            req.messages[-1].prefix = True
        return list(self.tok.encode_chat_completion(req).tokens)

    def spans(self, ids, messages, tools):
        """The `[start, end)` id ranges the assistant wrote: after `[/INST]` or `[/TOOL_RESULTS]`, to the end
        token (kept), the next `[INST]` or the next tool results."""
        c = self.base.get_special_token
        after = {c("[/INST]"), c("[/TOOL_RESULTS]")}
        eos = c("</s>")
        stop = {c("[INST]"), c("[TOOL_RESULTS]"), eos}
        out, i = [], 0
        while i < len(ids):
            if ids[i] not in after:
                i += 1
                continue
            start = j = i + 1
            while j < len(ids) and ids[j] not in stop:
                j += 1
            if j < len(ids) and ids[j] == eos:
                j += 1
            if j > start:
                out.append((start, j))
            i = j
        return out


class Hf:
    def __init__(self, path):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.name = f"transformers {path}"
        if self.tok.chat_template is None:
            # No template ships with the tokenizer: the tools domain is a JSON transcript, and the
            # provenance line says so.
            self.name += " (no chat template: tools as a JSON transcript)"

    def text(self, s):
        return self.tok(s, add_special_tokens=True)["input_ids"]

    def lines(self, messages, tools):
        msgs = [self.plain(m) for m in messages]
        return [json.dumps({"tools": tools}, ensure_ascii=False)] + [json.dumps(m, ensure_ascii=False) for m in msgs], msgs

    def plain(self, m):
        m = dict(m)
        m.pop("prefix", None)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    "type": "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"]),
                    },
                }
                for c in m["tool_calls"]
            ]
        return m

    def spans(self, ids, messages, tools):
        """The `[start, end)` id ranges the assistant wrote."""
        if self.tok.chat_template is None:
            lines, msgs = self.lines(messages, tools)
            out = []
            for i, m in enumerate(msgs, 1):
                if m["role"] != "assistant":
                    continue
                head = self.text("\n".join(lines[:i]) + "\n")
                end = len(self.text("\n".join(lines[:i + 1])))
                if ids[:len(head)] == head[:len(ids)] and len(head) < len(ids):
                    out.append((len(head), min(end, len(ids))))
            return out
        start = self.tok.convert_tokens_to_ids("<|im_start|>")
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if start is None or end is None or self.tok.unk_token_id in (start, end):
            raise Refused(f"{self.name}: no <|im_start|>/<|im_end|> to find assistant turns by")
        role = self.tok("assistant\n", add_special_tokens=False)["input_ids"]
        out, i = [], 0
        while i < len(ids):
            if ids[i] != start or ids[i + 1:i + 1 + len(role)] != role:
                i += 1
                continue
            at = j = i + 1 + len(role)
            while j < len(ids) and ids[j] != end:
                j += 1
            out.append((at, min(j + 1, len(ids))))
            i = j + 1
        return out

    def chat(self, messages, tools):
        if self.tok.chat_template is None:
            return self.text("\n".join(self.lines(messages, tools)[0]))
        msgs = [self.plain(m) for m in messages]
        out = self.tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=False)
        # A BatchEncoding is a mapping but no dict: `list` of one is its keys, a chat of two "ids".
        return list(out["input_ids"] if hasattr(out, "keys") else out)


def fn(name, desc, **props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                "required": list(props),
            },
        },
    }


TOOLS = [
    fn("search_files", "Search the repository for a pattern and return matching lines.",
       pattern=("string", "Regular expression"), path=("string", "Directory to search")),
    fn("read_file", "Read a text file from the repository.", path=("string", "File path"),
       offset=("integer", "First line"), limit=("integer", "Line count")),
    fn("run_query", "Run a read-only SQL query against the metrics database.", sql=("string", "SQL text")),
    fn("get_weather", "Current weather in a city.", city=("string", "City name")),
    fn("create_event", "Create a calendar event.", title=("string", "Title"), start=("string", "ISO 8601 start"),
       minutes=("integer", "Duration")),
    fn("send_message", "Send a message to a teammate.", to=("string", "Recipient"), body=("string", "Message text")),
]

# (request, tool name, arguments, answer); `{k}` in the arguments takes the scenario index.
SCENARIOS = [
    ("Find where the retry limit is set and tell me its value.", "search_files",
     {"pattern": "retry", "path": "src"}, "The retry limit sits in the matches above; the loop stops after the configured count."),
    ("설정 파일에서 타임아웃 값이 어떻게 정해지는지 확인해 줘.", "read_file",
     {"path": "src/config.rs", "offset": 1, "limit": 40}, "파일을 보면 타임아웃은 기본값이 있고 설정으로 덮어쓸 수 있습니다."),
    ("How many requests failed yesterday, grouped by status code?", "run_query",
     {"sql": "SELECT status, COUNT(*) FROM requests WHERE day = '2026-03-14' AND status >= 400 GROUP BY status"},
     "Most failures were server errors; the table above lists each status with its count."),
    ("서울 날씨 어때? 우산 챙겨야 할까?", "get_weather", {"city": "Seoul"},
     "지금 비가 오락가락하니 우산을 챙기는 것이 좋겠습니다."),
    ("Schedule a 45 minute review of the loader change next Tuesday at 2pm.", "create_event",
     {"title": "Loader change review", "start": "2026-03-17T14:00:00+09:00", "minutes": 45},
     "I created the review on Tuesday at 2pm for 45 minutes."),
    ("팀원에게 빌드가 끝났다고 알려 줘.", "send_message",
     {"to": "platform-team", "body": "빌드가 성공적으로 끝났습니다. 배포를 진행해도 됩니다."},
     "알림을 보냈습니다. 답장이 오면 전해 드리겠습니다."),
    ("Which files define an error type?", "search_files", {"pattern": "enum .*Error", "path": "crates"},
     "Several modules declare their own error enum; the list above shows each file and line."),
    ("Show me the first lines of the decode loop.", "read_file", {"path": "src/decode.rs", "offset": 120, "limit": 30},
     "The loop reads the next token, checks the stop condition and appends the piece to the reply."),
]


def rows(text, k, n):
    """`n` lines of `text` from a start that differs with `k`."""
    lines = [l for l in text.split("\n") if l.strip()]
    start = (k * 997) % max(1, len(lines) - n)
    return "\n".join(lines[start:start + n])


def table(k):
    out = ["status | count"]
    for i, code in enumerate((400, 401, 403, 404, 429, 500, 502, 503)):
        out.append(f"{code} | {(k * 37 + i * 101) % 613 + 3}")
    return "\n".join(out)


def tool_result(name, k, i, args, code, english):
    if name == "search_files":
        return "\n".join(f"src/mod_{(k + j) % 7}.rs:{(j * 53 + k) % 400 + 1}: {l.strip()}"
                         for j, l in enumerate(rows(code, k + i, 12).split("\n")))
    if name == "read_file":
        return rows(code, k + i + 3, 28)
    if name == "run_query":
        return table(k + i)
    if name == "get_weather":
        return json.dumps({"city": args["city"], "condition": "light rain", "temp_c": 11 + (k % 9),
                           "humidity": 70 + (k % 20), "wind_kmh": 8 + (k % 13)})
    if name == "create_event":
        return json.dumps({"id": f"evt_{k:04d}", "status": "confirmed", "start": args["start"]})
    return json.dumps({"delivered": True, "channel": args["to"], "note": rows(english, k + i, 2)})


def tool_doc(tok, k, length, code, english):
    """The document's ids, cut at `length`, and the position ranges that predict the assistant's ids."""
    tools = TOOLS[k % len(TOOLS):] + TOOLS[:k % len(TOOLS)]
    messages = [{"role": "system", "content": "You are a coding assistant. Use a tool when it helps."}]
    for i in range(12):
        request, name, args, answer = SCENARIOS[(k + i) % len(SCENARIOS)]
        call = f"c{k:02d}{i:02d}AbCd"[:9].ljust(9, "x")
        messages += [
            {"role": "user", "content": request},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": call, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": call, "name": name,
             "content": tool_result(name, k, i, args, code, english)},
            {"role": "assistant", "content": answer},
        ]
        # The last answer is a prefix: the chat ends inside it, as a served turn does.
        ids = tok.chat(messages[:-1] + [dict(messages[-1], prefix=True)], tools)
        if len(ids) >= length:
            ids = ids[:length]
            # Row p predicts id p+1.
            ranges = [(a - 1, min(b - 1, length - 1)) for a, b in tok.spans(ids, messages, tools)]
            ranges = [(a, b) for a, b in ranges if b > a >= 0]
            if not ranges:
                raise Refused(f"tools document {k}: no assistant turn inside {length} ids")
            return ids, ranges
    raise Refused(f"tools document {k}: under {length} ids after 12 rounds")


def read(paths):
    """The files' text, in the order given, one after another."""
    parts = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            parts.append(f.read())
    return "\n".join(parts)


def long_windows(tok, domain, lines, n, length, at=0):
    """`n` documents of `length` ids from line `at` of the files' text, one after another, and the line after them."""
    out = []
    for k in range(n):
        end, ids = at, []
        while len(ids) < length:
            if end >= len(lines):
                raise Refused(f"{domain}: {k} documents of {length} ids fit in the files, {n} wanted")
            end = min(len(lines), end + max(1, length // 40))
            ids = tok.text("\n".join(lines[at:end]))
        out.append((f"{domain}{k:02d}@{at}", ids[:length]))
        at = end
    return out, at


def windows(tok, domain, paths, n, length):
    path = " ".join(paths)
    lines = read(paths).split("\n")
    if domain == "en":
        starts = [i for i, l in enumerate(lines) if l.startswith(" = ") and not l.startswith(" = = ")]
    else:
        starts = [i for i, l in enumerate(lines) if l.strip()]
    if len(starts) < n:
        raise Refused(f"{path}: {len(starts)} line starts for {n} documents")
    out = []
    for k in range(n):
        at = starts[k * len(starts) // n]
        take = 60
        while True:
            ids = tok.text("\n".join(lines[at:at + take]))
            if len(ids) >= length:
                break
            if at + take >= len(lines):
                raise Refused(f"{path}: the window at line {at} is {len(ids)} ids, {length} wanted")
            take *= 2
        out.append((f"{domain}{k:02d}@{at}", ids[:length]))
    return out


def main(argv):
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--kind", required=True, choices=["mistral", "hf"])
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--en", required=True, nargs="+")
    p.add_argument("--ko", required=True, nargs="+")
    p.add_argument("--code", required=True, nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--docs", type=int, default=12)
    p.add_argument("--len", type=int, default=256, dest="length")
    p.add_argument("--tools-len", type=int, default=768)
    p.add_argument("--long", type=int, default=0, help="write N long documents a domain (en, ko, code) instead")
    p.add_argument("--long-prompt", type=int, nargs="+", default=[16384], help="one set of documents a prompt length")
    p.add_argument("--long-tail", type=int, default=768)
    a = p.parse_args(argv)
    try:
        tok = Mistral(a.tokenizer) if a.kind == "mistral" else Hf(a.tokenizer)
        docs = []
        for domain, paths in (("en", a.en), ("ko", a.ko), ("code", a.code)):
            if a.long:
                lines, at = read(paths).split("\n"), 0
                for prompt in sorted(a.long_prompt, reverse=True):
                    # The last prompt row predicts the first scored id: positions P-1 to P+T-2.
                    span = [(prompt - 1, prompt + a.long_tail - 1)]
                    found, at = long_windows(tok, domain, lines, a.long, prompt + a.long_tail, at)
                    docs += [(f"{domain}-p{prompt}", name, ids, span) for name, ids in found]
            else:
                docs += [(domain, name, ids, []) for name, ids in windows(tok, domain, paths, a.docs, a.length)]
        if not a.long:
            code, english = read(a.code), read(a.en)
            docs += [("tools", f"tools{k:02d}", *tool_doc(tok, k, a.tools_len, code, english)) for k in range(a.docs)]
        if len({tuple(d[2]) for d in docs}) != len(docs):
            raise Refused("two documents hold the same ids")
        with open(a.out, "w", encoding="utf-8") as f:
            hashes = "; ".join(f"{d} {' '.join(sha(p) for p in v)}" for d, v in (("en", a.en), ("ko", a.ko), ("code", a.code)))
            f.write(f"# quality-docs: tokenizer {tok.name}; {hashes}\n")
            for domain, name, ids, ranges in docs:
                tail = "\t" + ",".join(f"{x}-{y}" for x, y in ranges) if ranges else ""
                f.write(f"{domain}\t{name}\t{','.join(map(str, ids))}{tail}\n")
        ranged = sum(y - x for d in docs for x, y in d[3])
        print(f"quality-docs: {len(docs)} documents, {sum(len(d[2]) for d in docs)} ids, "
              f"{ranged} ranged positions -> {a.out}")
        return 0
    except Refused as e:
        print(f"quality-docs: {e}", file=sys.stderr)
        return 65


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
