#!/usr/bin/env python3
"""The Mistral 5 Flash fixture with seeded weights: `cut.py`'s folder without the checkpoint (numpy only).

The params and the tensor table are the Flash's own (`crates/hf/tests/fixtures/mistral5-flash-{params.json,names.tsv}`:
every name, dtype and shape of the release's shard headers); the bytes are a function of this file and the tensor's
name. The cut is `cut.py`'s: the same flags give the same names, shapes and params.json as the real folder's cut.

Nothing here is a trained model. The scales keep every stage in the range the real weights work in: projections of unit
output on a normed row, the feed-forward hidden rows at rms ~8 against the clamp's 16, router logits of unit spread with
biases on +-1 (so a bias added after the sigmoid instead of before it picks other experts), log decays from 0.05 up.

usage: synth_flash.py --dst DIR [cut.py's flags; default: --sublayers 9 --expert-width 512 --topk 128 --vocab-rows 4096 --mtp]
"""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

import cut

FIXTURES = Path(__file__).resolve().parents[3] / "crates/hf/tests/fixtures"
SEED = 0x5EED_F1A5
DEFAULT = ["--sublayers", "9", "--expert-width", "512", "--topk", "128", "--vocab-rows", "4096", "--mtp"]


def bf16(v):
    """float32 values as BF16 words, truncated."""
    return (v.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


class Synth:
    """`cut.Src` over the recorded table: `raw` draws a tensor's bytes instead of reading them."""

    width = 512

    def __init__(self, _folder):
        self.params = json.loads((FIXTURES / "mistral5-flash-params.json").read_text())
        self.map, self.table = {}, {}
        for line in (FIXTURES / "mistral5-flash-names.tsv").read_text().splitlines():
            name, dt, shape = line.split("\t")
            shape = [int(n) for n in shape.split(",")]
            m = re.match(r"(.*\.)(\d+)\.\.(\d+)(\..*)$", name)
            for n in [f"{m[1]}{k}{m[4]}" for k in range(int(m[2]), int(m[3]))] if m else [name]:
                self.map[n], self.table[n] = "synth", (dt, shape)

    def meta(self, name):
        return self.table[name]

    def rows(self, name):
        dt, shape = self.table[name]
        return self.raw(name).reshape(shape[0], -1), dt, shape

    def raw(self, name):
        dt, shape = self.table[name]
        rng = np.random.default_rng([SEED, zlib.crc32(name.encode())])
        n = int(np.prod(shape))
        if dt == "U8":
            if not name.endswith("_scale"):
                return rng.integers(0, 256, n, dtype=np.uint8)
            # MXFP4 values are ~2.9 rms under scale 1: the first matrix to hidden rms ~8, the second to unit output.
            return (rng.integers(-1, 2, n) + 127 + (-4 if ".w1." in name else -12)).astype(np.uint8)
        uni = lambda lo, hi: rng.random(n, dtype=np.float32) * (hi - lo) + lo
        if dt == "F32":
            assert name.endswith("router_biases"), name
            return uni(-1.0, 1.0).view(np.uint8)
        assert dt == "BF16", (name, dt)
        k = shape[-1]
        if name.endswith("A_log"):
            v = uni(np.log(0.05), np.log(200.0))
        elif name.endswith("dt_bias"):
            v = uni(-4.0, -1.0)
        elif name.endswith("conv1d.weight"):
            v = uni(-0.5, 0.5)
        elif name.endswith("_logit"):
            v = uni(-2.0, 2.0)
        elif name.endswith("norm.bias"):
            v = uni(-0.25, 0.25)
        elif len(shape) == 1:
            v = uni(0.5, 1.5)
        elif re.search(r"(ffn|shared_experts)\.w1\.", name):
            v = uni(-1.0, 1.0) * (8.0 * (3.0 / k) ** 0.5)
        elif re.search(r"(ffn|shared_experts)\.w2\.", name):
            fan = self.width if "shared" in name else k
            v = uni(-1.0, 1.0) * ((3.0 / fan) ** 0.5 / 80.0)
        elif name.startswith("tok_embeddings"):
            v = uni(-1.7, 1.7)
        else:
            v = uni(-1.0, 1.0) * (3.0 / k) ** 0.5
        return bf16(v).view(np.uint8)


def main():
    argv = sys.argv[1:]
    if "--sublayers" not in argv:
        argv += DEFAULT
    if "--expert-width" in argv:
        Synth.width = int(argv[argv.index("--expert-width") + 1])
    cut.main(["--src", "synth"] + argv, open_src=Synth)


if __name__ == "__main__":
    main()
