#!/usr/bin/env python3
"""The fixture cut of Meta's Muse Glimmer 1.5 INT4 Q4_K GGUF: its first decoder layers, the embedding, the output norm and the
head, every tensor in the file's stored bytes.

    PYTHONPATH=<llama.cpp>/gguf-py python3 tools/ref/glimmer-q4k-cut.py SRC.gguf OUT_DIR [--layers 4]

It writes `OUT_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K-cut<N>.gguf` (the box's fixture root keeps it as
`/models/fixtures/glimmer-q4k/`, where `gate_glimmer_body` reads the cut of 4 layers and `gate_glimmer_host` the one of 10) and then reads the cut back against the source tensor by
tensor, byte for byte. The key/value block is the source's but for `muse-glimmer.block_count` (N), the per-layer
`muse-glimmer.attention.sliding_window_pattern` (its first N entries) and `general.name` and `general.description` (which say
what the file is).

The cut is the GGUF family's fixture tier: layer l of the cut is layer l of the file in the same bits, so the frozen mainline
llama.cpp node dumps (refset family `lcpp-glimmer`, dumped from the whole file) hold the cut's `embd_norm` and each kept layer's
taps, and the cut's `result_output` is the N-layer head's, which no frozen set holds. llama.cpp reads the cut as it reads the
file, so a set of the cut's own head is the dumper's to write when one is needed (`tools/ref/glimmer-dump.sh`).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:
    sys.exit("glimmer-q4k-cut.py: no `gguf` module: put llama.cpp's gguf-py on PYTHONPATH")

ARCH = "muse-glimmer"
LAYER_KEY = f"{ARCH}.block_count"
PATTERN_KEY = f"{ARCH}.attention.sliding_window_pattern"
WHOLE = ("token_embd.weight", "output.weight", "output_norm.weight")


def kept(name: str, layers: int) -> bool:
    """Whether the cut holds the tensor: a tensor of the whole file, or one of the first `layers` blocks."""
    if name in WHOLE:
        return True
    head, _, rest = name.partition(".")
    return head == "blk" and rest.split(".", 1)[0].isdigit() and int(rest.split(".", 1)[0]) < layers


def cut(src: Path, out: Path, layers: int) -> None:
    reader = gguf.GGUFReader(src, "r")
    arch = reader.get_field("general.architecture").contents()
    if arch != ARCH:
        sys.exit(f"{src}: general.architecture is {arch!r}, want {ARCH!r}")
    total = reader.get_field(LAYER_KEY).contents()
    if not 1 <= layers < total:
        sys.exit(f"--layers {layers}: the file has {total}, a cut keeps 1 to {total - 1}")
    writer = gguf.GGUFWriter(out, ARCH)
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name == LAYER_KEY:
            value = layers
        elif field.name == PATTERN_KEY:
            if len(value) != total:
                sys.exit(f"{PATTERN_KEY} holds {len(value)} entries for {total} layers")
            value = list(value[:layers])
        elif field.name == "general.name":
            value = f"{value} (cut: layers 0 to {layers - 1})"
        elif field.name == "general.description":
            value = f"{value} A fixture cut of its first {layers} layers in the file's stored bytes (tools/ref/glimmer-q4k-cut.py)."
        writer.add_key_value(field.name, value, vtype, sub_type=sub)
    tensors = [t for t in reader.tensors if kept(t.name, layers)]
    want = len(WHOLE) + 14 * layers
    if len(tensors) != want:
        sys.exit(f"{src}: {len(tensors)} tensors kept, a {layers}-layer cut holds {want}")
    for t in tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in tensors:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    writer.close()


def verify(src: Path, out: Path, layers: int) -> int:
    """The cut read back: its layer count, its pattern, and every tensor the source's bytes. Returns the tensor count."""
    a, b = gguf.GGUFReader(src, "r"), gguf.GGUFReader(out, "r")
    if b.get_field(LAYER_KEY).contents() != layers:
        sys.exit(f"{out}: {LAYER_KEY} is not {layers}")
    if list(b.get_field(PATTERN_KEY).contents()) != list(a.get_field(PATTERN_KEY).contents())[:layers]:
        sys.exit(f"{out}: {PATTERN_KEY} is not the source's first {layers}")
    by_name = {t.name: t for t in a.tensors}
    held = list(b.tensors)
    if len(held) != len(WHOLE) + 14 * layers:
        sys.exit(f"{out}: {len(held)} tensors")
    for t in held:
        s = by_name[t.name]
        same = (
            t.tensor_type == s.tensor_type
            and list(t.shape) == list(s.shape)
            and t.data.shape == s.data.shape
            and np.array_equal(t.data, s.data)
        )
        if not same:
            sys.exit(f"{out}: tensor {t.name} is not the source's bytes")
    return len(held)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("src", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--layers", type=int, default=4)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"Muse-Glimmer-1.5-30B-INT4-Q4_K-cut{args.layers}.gguf"
    cut(args.src, out, args.layers)
    n = verify(args.src, out, args.layers)
    print(f"glimmer-q4k-cut.py: {out}: {n} tensors, {out.stat().st_size} bytes, layers 0..{args.layers - 1}, every tensor the source's bytes")


if __name__ == "__main__":
    main()
