#!/usr/bin/env python3
"""The answers of Nemotron 3.5 Decision over a whole release of its weights, on a CPU.

  python nemotron_decision_answers.py RELEASE_CODE WEIGHTS OUT.jsonl REQUESTS.jsonl...

RELEASE_CODE is nemotron_decision_ref.py's RELEASE_DIR (the release's own decision_utils.py, which
writes the reads and turns the scores into answers). WEIGHTS is the NVFP4 or the BF16 release. A line
of OUT is a request's `request`, its `answers` and each read's label scores. The trunk is transformers' Ministral 3
over the weights decoded to f32, a layer at a time, every position attending every other; no
activation is quantized, so an engine that quantizes its own is held to a band. A REQUESTS of `long`
is one request of over 32,768 tokens, where the release's scale of its queries has stepped twice.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from nemotron_decision_layers import decode
from nemotron_decision_ref import release_tools


def long():
    """A service log with one failure halfway, and what a reader is asked of it."""
    services = ["billing", "search", "login", "upload"]
    lines = [f"{i // 60 % 24:02}:{i % 60:02} {services[i % 4]} answered {200 + 37 * i % 900} requests, no error."
             for i in range(2000)]
    lines[960] = "16:00 upload stopped: the disk is full, and every request since fails."
    return {"state": "\n".join(lines), "questions": {
        "failed": {"type": "choice", "instructions": "Which service stopped?",
                   "criteria": {s: f"The {s} service" for s in services}},
        "urgency": {"type": "score", "instructions": "How urgent is the problem in this log?",
                    "criteria": ["No action is needed.", "Look at it this week.", "Wake someone now."]}}}


def main():
    code, weights, out = map(Path, sys.argv[1:4])
    requests = [r for f in sys.argv[4:] for r in
                ([long()] if f == "long" else map(json.loads, Path(f).read_text().splitlines()))]
    requests = [{k: r[k] for k in ("state", "questions")} for r in requests]
    from transformers import Ministral3Config
    from transformers.models.ministral3 import modeling_ministral3 as ministral

    utils, tokenizer, config = release_tools(code)
    kept, batches = [], []
    for request in requests:
        try:
            reads = utils.prepare_decisions(request, tokenizer, config, 131072)
        except ValueError as refused:
            print(f"the release refuses a request: {refused}", flush=True)
            continue
        batches += [(len(kept), b) for b in reads]
        kept.append(request)
    requests = kept
    keys = json.loads((weights / "config.json").read_text())
    for key in ("architectures", "quantization_config", "model_type", "torch_dtype"):
        keys.pop(key, None)
    trunk = Ministral3Config(**keys)
    trunk._attn_implementation = "sdpa"
    files = [safe_open(f, "pt") for f in sorted(weights.glob("*.safetensors"))]
    held = {name: f for f in files for name in f.keys()}

    def get(name):
        return held[name].get_tensor(name)

    table = get("model.embed_tokens.weight")
    ids = [b.model_inputs["input_ids"][0] for _, b in batches]
    print(f"{len(ids)} reads, the longest {max(map(len, ids))} tokens", flush=True)
    rows = [table[i].float()[None] for i in ids]
    rope = ministral.Ministral3RotaryEmbedding(trunk)
    at = [torch.arange(len(i))[None] for i in ids]
    turns = [rope(x, p) for x, p in zip(rows, at)]
    with torch.no_grad():
        for l in range(trunk.num_hidden_layers):
            prefix = f"model.layers.{l}."
            layer = ministral.Ministral3DecoderLayer(trunk, l).eval()
            names = [n for n in held if n.startswith(prefix) and n.endswith(".weight")]
            layer.load_state_dict({
                n[len(prefix):]: decode(get, n[: -len(".weight")]) if "_proj." in n else get(n).float()
                for n in names
            }, strict=True)
            for r, (x, p) in enumerate(zip(rows, at)):
                n = x.shape[1]
                y = layer(x, attention_mask=torch.zeros(1, 1, n, n), position_ids=p,
                          position_embeddings=turns[r])
                rows[r] = y[0] if isinstance(y, tuple) else y
            print(f"layer {l}", flush=True)
        norm = ministral.Ministral3RMSNorm(trunk.hidden_size, trunk.rms_norm_eps)
        norm.load_state_dict({"weight": get("model.norm.weight").float()})
        last = [norm(x[0, -1]) for x in rows]
    head, results = get("lm_head.weight"), [{"answers": {}, "scores": []} for _ in requests]
    for (i, batch), row in zip(batches, last):
        scores = head[batch.model_inputs["candidate_ids"][0]].float() @ row
        answer = utils.decode_decision([scores], batch.questions)
        results[i]["answers"] |= {k: v if isinstance(v, dict) else vars(v) for k, v in answer.items()}
        results[i]["scores"].append(scores.tolist())
    with open(out, "w") as f:
        for request, result in zip(requests, results):
            f.write(json.dumps({"request": request} | result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
