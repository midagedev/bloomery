#!/usr/bin/env python3
"""The corpora of `bloomery-tokbench`: NUL-separated documents, written from public sources.

    tokbench-corpus.py fineweb OUT [--rows 10000]        the first rows of one pinned FineWeb-Edu shard
    tokbench-corpus.py json OUT [--rows 10000]           the same rows as JSON lines (text escaped, metadata kept)
    tokbench-corpus.py wiki OUT --lang ko|ja [--mb 8]     the first articles of a Wikipedia dump
    tokbench-corpus.py code OUT --root DIR [--mb 8]       the `.rs` files under DIR, one document each
    tokbench-corpus.py chat OUT --from FINEWEB_DOCS [--mb 8] [--turns 24] [--format chatml|gemma|mistral]
                                                          transcripts built from those documents, in a family's turn markup

Downloads are anonymous: `huggingface_hub`'s file system with no token, which reads only the row
groups it needs. Needs `pyarrow` and `huggingface_hub`.
"""

import argparse
import json
import os
import sys

# The pinned sample of the write-up this corpus reproduces: the first rows of one file.
FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_FILE = "sample/10BT/000_00000.parquet"
WIKI_REPO = "wikimedia/wikipedia"


def parquet_rows(fs, path, columns, limit_rows=None, limit_bytes=None):
    """Rows of a parquet file, row group by row group, until a limit."""
    import pyarrow.parquet as pq

    with fs.open(path, "rb") as handle:
        file = pq.ParquetFile(handle)
        rows = size = 0
        for group in range(file.metadata.num_row_groups):
            table = file.read_row_group(group, columns=columns)
            for row in table.to_pylist():
                yield row
                rows += 1
                size += sum(len(str(v)) for v in row.values())
                if (limit_rows and rows >= limit_rows) or (limit_bytes and size >= limit_bytes):
                    return


def write_docs(path, docs):
    n = size = 0
    with open(path, "wb") as out:
        for doc in docs:
            data = doc.encode("utf-8") if isinstance(doc, str) else doc
            if not data or b"\0" in data:
                continue
            out.write(data + b"\0")
            n += 1
            size += len(data)
    print(f"{path}: {n} documents, {size} bytes", file=sys.stderr)


def fineweb_rows(rows, columns):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    path = f"datasets/{FINEWEB_REPO}@{FINEWEB_REVISION}/{FINEWEB_FILE}"
    return parquet_rows(fs, path, columns, limit_rows=rows)


def cmd_fineweb(a):
    write_docs(a.out, (r["text"] for r in fineweb_rows(a.rows, ["text"])))


def cmd_json(a):
    cols = ["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count", "score", "int_score"]
    write_docs(a.out, (json.dumps(r, ensure_ascii=False) for r in fineweb_rows(a.rows, cols)))


def cmd_wiki(a):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    config = f"20231101.{a.lang}"
    files = sorted(f for f in fs.ls(f"datasets/{WIKI_REPO}/{config}", detail=False) if f.endswith(".parquet"))
    rows = parquet_rows(fs, files[0], ["title", "text"], limit_bytes=a.mb * 1_000_000)
    write_docs(a.out, (f"{r['title']}\n\n{r['text']}" for r in rows))


def cmd_code(a):
    docs, size = [], 0
    for base, _, names in sorted(os.walk(a.root)):
        if "target" in base.split(os.sep) or ".git" in base.split(os.sep):
            continue
        for name in sorted(names):
            if not name.endswith(".rs"):
                continue
            with open(os.path.join(base, name), "rb") as f:
                data = f.read()
            docs.append(data)
            size += len(data)
            if size >= a.mb * 1_000_000:
                write_docs(a.out, docs)
                return
    write_docs(a.out, docs)


# Each format: the text before the first turn, a user turn, an assistant turn, as the family's template writes them.
CHAT_FORMATS = {
    "chatml": (
        "<|im_start|>system\nYou are a careful assistant. Answer in the user's language.<|im_end|>\n",
        "<|im_start|>user\n{}<|im_end|>\n",
        "<|im_start|>assistant\n{}<|im_end|>\n",
    ),
    "gemma": ("<bos>", "<start_of_turn>user\n{}<end_of_turn>\n", "<start_of_turn>model\n{}<end_of_turn>\n"),
    "mistral": ("<s>[SYSTEM_PROMPT]You are a careful assistant.[/SYSTEM_PROMPT]", "[INST]{}[/INST]", "{}</s>"),
}


def cmd_chat(a):
    with open(a.src, "rb") as f:
        docs = [d.decode("utf-8") for d in f.read().split(b"\0") if d]
    head, user, assistant = CHAT_FORMATS[a.format]
    sentences = lambda doc: [s.strip() for s in doc.replace("\n", " ").split(". ") if s.strip()]
    out, size, k = [], 0, 0
    while size < a.mb * 1_000_000 and k + a.turns < len(docs):
        parts = [head]
        for t in range(a.turns):
            doc = docs[k + t]
            s = sentences(doc)
            question = (s[0] if s else doc[:120])[:240] + "?"
            parts.append(user.format(question) + assistant.format(doc[:1800]))
        k += a.turns
        text = "".join(parts)
        out.append(text)
        size += len(text)
    write_docs(a.out, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("fineweb", cmd_fineweb), ("json", cmd_json), ("wiki", cmd_wiki), ("code", cmd_code), ("chat", cmd_chat)):
        s = sub.add_parser(name)
        s.add_argument("out")
        s.set_defaults(fn=fn)
        if name in ("fineweb", "json"):
            s.add_argument("--rows", type=int, default=10000)
        if name in ("wiki", "code", "chat"):
            s.add_argument("--mb", type=int, default=8)
        if name == "wiki":
            s.add_argument("--lang", required=True, choices=["ko", "ja"])
        if name == "code":
            s.add_argument("--root", required=True)
        if name == "chat":
            s.add_argument("--from", dest="src", required=True)
            s.add_argument("--turns", type=int, default=24)
            s.add_argument("--format", choices=sorted(CHAT_FORMATS), default="chatml")
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
