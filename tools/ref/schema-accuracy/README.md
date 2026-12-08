# schema-accuracy

A lab tool: does a JSON-schema reply answer as well as a free reply? It sorts 200 posts from a public set into 10
classes, one request each, and compares the arms (free text, JSON schema, thinking off or the template's default, an
item cut, the step arm) on the same items. A reply format that costs accuracy shows as a gap between the arms. No gate
reads this tool, and the repository holds no data file: the set is downloaded.

Python 3.8+, standard library only. It talks to any server that answers `POST /v1/chat/completions` with
`response_format` `json_schema` (`bloomery-serve`, llama.cpp's server, others). `--thinking off` sends
`enable_thinking: false`; a server that reads another field gets it with `--extra '{"...": ...}'`.

## Run

```
python3 prep_data.py WORK        # downloads the two files of SetFit/20_newsgroups into WORK/download, writes WORK/data
python3 build_prompts.py WORK    # WORK/build: sys_P0.txt, sys_P2.txt, sys_P8.txt, schema.json
python3 drive.py WORK --arm schema-off --prompt P8 --reply schema --thinking off --strict --base http://127.0.0.1:8080
python3 drive.py WORK --arm schema-default --prompt P8 --reply schema --strict --base http://127.0.0.1:8080
python3 drive.py WORK --arm free-off --prompt P8 --reply free --thinking off --base http://127.0.0.1:8080
python3 analyze.py WORK free-off schema-off schema-default --watch xwindows \
    --pair free-off schema-off --pair schema-off schema-default
```

| file | what it does |
|---|---|
| `prep_data.py` | the 10 classes, `PER_CLASS` 20 test items each (seeded, shuffled, 200) and the train-split pool of taught examples, disjoint from the items. Two ways in: the download, pinned to one dataset commit and checked by SHA-256 (a mismatch is a named exit, with the file left for you to remove), or `--train` / `--test` for files on disk, which are used as they are. |
| `build_prompts.py` | three taught contexts: P0 (class list), P2 (the rules for the confusable pairs and 5 worked examples), P8 (the rules and 36 examples). The schema is `{"category": enum of the classes}`. |
| `drive.py` | one arm: one request an item, a record appended to `WORK/res/<arm>.jsonl` as it goes, resumable, no retry. `--reply schema\|free`, `--thinking default\|off\|on`, `--cut CHARS` (the item's first CHARS characters at a word boundary), `--n N`, `--step` (`logprobs: true`, which sends a constrained reply down the step by step arm), `--scores`, `--no-cache`, `--extra JSON`. `--strict` stops at the first reply that is not the bare document (finish `stop`, a JSON object with a known class, no `<\|` marker, no `reasoning_content`). |
| `run-box.sh` | one server under the card's gate lock (`tools/gpu-gate.sh`) and the arms of a plan file against it, then the server stopped: `bash tools/ref/schema-accuracy/run-box.sh WORK SERVER MODEL PLAN [MAXSEC]` (it prepares `WORK` when `data/` is missing). A plan line is an arm's name and its `drive.py` arguments. |
| `analyze.py` | per arm: accuracy with a Wilson 95 % interval, answers that are not a class, the over-answered class (the class whose answer count exceeds its true count the most) and `--watch CLASS`, the confusion pairs above 3 items, `--per-class`; `--pair FIRST SECOND`: b, c, the exact two-sided McNemar p and the count of items with the same answer. An arm is a name under `WORK/res/` or a path to a `.jsonl`. |

`WORK/data` and `WORK/build` come out byte-identical on every run and on every host (the seed and the dataset commit are in `prep_data.py`). Every field of a
record is read from the server's answer (`timings`, `usage`) or is the client's own wall clock around the request. A
200-item arm at the P8 context took 273 s on the card below; the wall belongs to that run, not to the tool.

## Reference reading, 2026-12-08

Inkling 2 Mini `UD-Q4_K_XL` GGUF on one RTX 5090, `bloomery-serve` at the serving defaults (the DSpark draft attached,
one slot, `ctx` 262144), temperature 0, P8 context (`prompt_n` median 8,535), 200 items, one request an item, no cache hit
(`cache_n` 0). The two "before" arms ran on commit 348a0cba4, where a JSON reply's prompt ended with no answer-block
opener and the document's first id was forced there; the "after" arms ran with the opener appended
(`<|message_model|><|content_text|>`, `docs/serving.md` section 11.4).

| arm | request | correct | accuracy | 95 % Wilson [derived] | `xwindows` answers (true 20) | of them wrong |
|---|---|---|---|---|---|---|
| free | no schema, thinking off | 164 | 82.0 % | 76.1-86.7 % | 17 | 0 |
| before | schema, thinking off | 154 | 77.0 % | 70.7-82.3 % | 31 | 14 |
| before | schema, template default | 128 | 64.0 % | 57.1-70.3 % | 69 | 51 |
| after | schema, thinking off | 165 | 82.5 % | 76.6-87.1 % | 19 | 2 |
| after | schema, template default | 165 | 82.5 % | 76.6-87.1 % | 19 | 2 |

Paired on the same 200 items (exact two-sided McNemar [derived]): before-off to after-off b 3, c 14, p 0.013;
before-default to after-default b 5, c 42, p < 0.0001; after-off to after-default b 2, c 2, p 1.0 with the same answer
on 195 of 200; free to after-off the same answer on 192 of 200. With the item cut to 440 characters (`--cut 440`) the
free arm scored 165 (82.5 %), the "before" schema arm with thinking off 131 (65.5 %) and the "after" arm 163
(81.5 %). All 600 "after" requests answered the bare document, finish `stop`, no `reasoning_content`.

How to read a run: a schema arm within a point or two of the free arm, with the over-answered class near its true
count, means the reply format costs nothing on that model and prompt. A schema arm that sits many points under the
free arm with one class answered far above its true count means the program started its document from a state the
model does not answer from; read the prompt's tail (`POST /apply-template`) and the first ids before blaming the
model. The server's own tests pin where the document starts (`crates/serve/src/jsonstart_tests.rs`,
`gate-inkling2-serve`); this tool measures what that start is worth.
