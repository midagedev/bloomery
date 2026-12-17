#!/usr/bin/env python3
"""The layer cut of Nemotron 3.5 Decision and the reference a pass over it is held to.

Four layers of NVIDIA's NVFP4 file, one of each mix of formats it holds, with the token and label
rows the reads need, written as a checkpoint of the release's own layout; then the hidden rows
transformers' Ministral 3 gives over the same weights decoded to f32, every position attending every
other. No activation is quantized, so a pass that quantizes its own is held to a band, not to bits.

  python nemotron_decision_layers.py OUT READS.jsonl
  python nemotron_decision_layers.py long OUT
  python nemotron_decision_layers.py --activations OUT

OUT gets cut/{model.safetensors,config.json}, layers.safetensors (a read's ids, its hidden rows after
each layer, its last normed row, its scores over the whole vocabulary rows kept) and check.txt. `long`
adds long.safetensors over the cut OUT holds: a read of 20,000 ids (the reads end to end, repeated),
past the positions where the release starts to scale its queries, and its normed rows at a few, with
that scale and without. `--activations` runs OUT's reads again with every projection's input quantized
as the release's calibration has a runtime do it, and prints the mean relative error of each layer's rows.
"""

import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-{}/resolve/{}/{}"
NVFP4 = ("NVFP4", "ef1a265d1bb1cf78685ef48cf249a9e3e0b28535")
BF16 = ("BF16", "23d5cfcfa6df559b92b1d4be81c7d980055f829e")
# All FP8; FP8 attention under NVFP4 feed-forward; all NVFP4; NVFP4 attention under FP8.
LAYERS = [3, 18, 20, 33]
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


def fetch(repo, name, start, end):
    request = urllib.request.Request(
        REPO.format(*repo, name), headers={"Range": f"bytes={start}-{end - 1}"}
    )
    with urllib.request.urlopen(request, timeout=120) as reply:
        data = reply.read()
    if reply.status != 206 or len(data) != end - start:
        raise SystemExit(f"{name} {start}..{end}: status {reply.status}, {len(data)} bytes")
    return data


class File:
    def __init__(self, repo, name):
        self.repo, self.name = repo, name
        size = struct.unpack("<Q", fetch(repo, name, 0, 8))[0]
        self.base = 8 + size
        self.header = json.loads(fetch(repo, name, 8, self.base))

    def rows(self, tensor, first=0, count=None):
        entry = self.header[tensor]
        shape, (start, end) = list(entry["shape"]), entry["data_offsets"]
        if count is not None:
            row = (end - start) // shape[0]
            start, end = start + first * row, start + (first + count) * row
            shape[0] = count
        data = bytearray(fetch(self.repo, self.name, self.base + start, self.base + end))
        return torch.frombuffer(data, dtype=DTYPES[entry["dtype"]]).reshape(shape).clone()


def decode(get, stem):
    """A projection's values: each 4-bit code (the low nibble first) times its block's scale times
    the tensor's, or each FP8 value times the tensor's; a BF16 weight is its values."""
    weight = get(stem + ".weight")
    if weight.dtype == torch.bfloat16:
        return weight.float()
    scale = get(stem + ".weight_scale")
    if weight.dtype != torch.uint8:
        return weight.float() * scale.float()
    codes = torch.stack([weight & 15, weight >> 4], -1).flatten(-2).long()
    values = torch.tensor(E2M1)[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)
    blocks = scale.float().repeat_interleave(16, -1)
    return values * blocks * get(stem + ".weight_scale_2").float()


def cut_config(config):
    """`config` for the cut: the count of its layers, and each layer's formats at its new number."""
    new = {f"model.layers.{old}.": f"model.layers.{at}." for at, old in enumerate(LAYERS)}

    def kept(module):
        for old, to in new.items():
            if module.startswith(old):
                return to + module[len(old) :]
        return None

    config["num_hidden_layers"] = len(LAYERS)
    quant = config["quantization_config"]
    for group in quant["config_groups"].values():
        group["targets"] = [k for m in group["targets"] if (k := kept(m))]
    quant["quantized_layers"] = {k: v for m, v in quant["quantized_layers"].items() if (k := kept(m))}


def trunk(config, cut, attention):
    """transformers' Ministral 3 over `cut`'s weights decoded to f32."""
    from transformers import Ministral3Config, Ministral3Model

    for key in ("architectures", "quantization_config", "model_type", "torch_dtype"):
        config.pop(key, None)
    model = Ministral3Model._from_config(
        Ministral3Config(**config), attn_implementation=attention, dtype=torch.float32
    ).eval()
    state = {
        name[len("model.") :]: decode(cut.__getitem__, name[: -len(".weight")])
        if "_proj." in name
        else tensor.float()
        for name, tensor in cut.items()
        if name.endswith(".weight") and name.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    return model


def long(out, n=20_000):
    reads = load_file(out / "layers.safetensors")
    ids = torch.cat([reads[f"{i}.ids"] for i in range(sum(k.endswith(".ids") for k in reads))]).long()
    ids = ids.repeat(n // len(ids) + 1)[:n]
    config = json.loads((out / "cut" / "config.json").read_text())
    model = trunk(config, load_file(out / "cut" / "model.safetensors"), "sdpa")
    at = torch.tensor([0, 4095, 4096, 16_383, 16_384, n - 1])
    rows = []
    # With the release's scale, then with none: how far a pass that drops it lands.
    for beta in (model.config.rope_parameters["llama_4_scaling_beta"], 0.0):
        model.config.rope_parameters["llama_4_scaling_beta"] = beta
        with torch.no_grad():
            everyone = torch.zeros(1, 1, n, n)
            rows.append(model(ids[None], attention_mask=everyone, use_cache=False).last_hidden_state[0, at])
    save_file({"ids": ids, "at": at, "rows": rows[0].contiguous(), "unscaled": rows[1].contiguous()}, out / "long.safetensors")
    error = torch.linalg.norm(rows[1] - rows[0], dim=1) / torch.linalg.norm(rows[0], dim=1)
    note = f"long: {n} ids, rows {at.tolist()}, without the queries' scale {[f'{e:.4f}' for e in error.tolist()]}"
    with open(out / "check.txt", "a") as f:
        f.write(note + "\n")
    print(note)


def activations(out):
    from nemotron_decision_answers import quantized

    cut, want = load_file(out / "cut" / "model.safetensors"), load_file(out / "layers.safetensors")
    model = trunk(json.loads((out / "cut" / "config.json").read_text()), cut, "eager")
    for name, module in model.named_modules():
        if name.endswith("_proj"):
            module.register_forward_pre_hook(quantized(cut.__getitem__, "model." + name))
    rows = []
    for layer in model.layers:
        layer.register_forward_hook(lambda _m, _i, o: rows.append(o[0] if isinstance(o, tuple) else o))
    for at in range(sum(k.endswith(".ids") for k in want)):
        ids = want[f"{at}.ids"].long()
        rows.clear()
        with torch.no_grad():
            model(ids[None], attention_mask=torch.zeros(1, 1, len(ids), len(ids)), use_cache=False)
        errors = []
        for got, exact in zip(rows, want[f"{at}.layers"]):
            got, exact = got.reshape(-1, got.shape[-1]), exact.reshape(-1, got.shape[-1])
            errors.append(((got - exact).norm(dim=1) / exact.norm(dim=1)).mean().item())
        note = f"activations: read {at}, {len(ids)} ids, layers {[f'{e:.4f}' for e in errors]}"
        with open(out / "check.txt", "a") as f:
            f.write(note + "\n")
        print(note)


def main():
    if sys.argv[1] == "long":
        return long(Path(sys.argv[2]))
    if sys.argv[1] == "--activations":
        return activations(Path(sys.argv[2]))
    out, reads_file = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "cut").mkdir(parents=True, exist_ok=True)
    reads = [r for line in reads_file.read_text().splitlines() for r in json.loads(line)["reads"]]
    source = File(NVFP4, "model.safetensors")
    cut, notes = {}, []
    for new, old in enumerate(LAYERS):
        prefix = f"model.layers.{old}."
        for name in [n for n in source.header if n.startswith(prefix)]:
            cut[f"model.layers.{new}." + name[len(prefix) :]] = source.rows(name)
    cut["model.norm.weight"] = source.rows("model.norm.weight")
    # A row no read uses is zero: the cut keeps the table's shape and not its gigabyte.
    ids = sorted({i for r in reads for i in r})
    labels = sorted({i for line in reads_file.read_text().splitlines()
                     for group in json.loads(line)["labels"] for i in group})
    for name, kept in [("model.embed_tokens.weight", ids), ("lm_head.weight", labels)]:
        table = torch.zeros(source.header[name]["shape"], dtype=torch.bfloat16)
        for i in kept:
            table[i] = source.rows(name, i, 1)[0]
        cut[name] = table
    save_file(cut, out / "cut" / "model.safetensors", {"format": "pt"})
    config = json.loads(urllib.request.urlopen(REPO.format(*NVFP4, "config.json")).read())
    cut_config(config)
    (out / "cut" / "config.json").write_text(json.dumps(config, indent=1))

    # The decode against the unquantized release: the same rows of one NVFP4 and one FP8 weight.
    index = json.loads(
        urllib.request.urlopen(REPO.format(*BF16, "model.safetensors.index.json")).read()
    )["weight_map"]
    for new, old in [(2, 20), (0, 3)]:
        name = f"model.layers.{old}.self_attn.q_proj.weight"
        want = File(BF16, index[name]).rows(name, 0, 64).float()
        got = decode(cut.__getitem__, f"model.layers.{new}.self_attn.q_proj")[:64]
        error = ((got - want).norm() / want.norm()).item()
        notes.append(f"{name}: decoded against BF16, relative error {error:.4f}")
        if error > 0.2:
            raise SystemExit(notes[-1])

    model = trunk(config, cut, "eager")
    head, result = cut["lm_head.weight"].float(), {"labels": torch.tensor(labels, dtype=torch.int32)}
    for at, read in enumerate(reads):
        n = len(read)
        rows = []
        hooks = [l.register_forward_hook(lambda _m, _i, o: rows.append(o[0] if isinstance(o, tuple) else o))
                 for l in model.layers]
        with torch.no_grad():
            everyone = torch.zeros(1, 1, n, n)
            last = model(torch.tensor([read]), attention_mask=everyone, use_cache=False).last_hidden_state
            causal = torch.full((n, n), float("-inf")).triu(1)[None, None]
            other = model(torch.tensor([read]), attention_mask=causal, use_cache=False).last_hidden_state
        for hook in hooks:
            hook.remove()
        result[f"{at}.ids"] = torch.tensor(read)
        result[f"{at}.layers"] = torch.stack([r.reshape(n, -1) for r in rows[: len(LAYERS)]])
        result[f"{at}.last"] = last[0, -1].clone()
        result[f"{at}.scores"] = head[labels] @ last[0, -1]
        # The row a causal pass gives: what a wrong mask would read, so a band below it decides.
        first = torch.linalg.norm(other[0, 0] - last[0, 0]) / torch.linalg.norm(last[0, 0])
        end = torch.linalg.norm(other[0, -1] - last[0, -1]) / torch.linalg.norm(last[0, -1])
        notes.append(f"read {at}: {n} ids, causal against bidirectional: first row {first:.3f}, last row {end:.3f}")
    save_file({k: v.contiguous() for k, v in result.items()}, out / "layers.safetensors")
    import transformers

    notes.append(f"torch {torch.__version__}, transformers {transformers.__version__}, numpy {np.__version__}")
    (out / "check.txt").write_text("\n".join(notes) + "\n")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
