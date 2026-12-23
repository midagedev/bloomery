#!/usr/bin/env python3
"""The bytes the mistral5 header declares by type, derived from the checkpoint's tensor table
alone (no map code), for the unit test that holds the map to them.

    python3 mistral5-header-bytes.py tensors.json

Rules (the BF16 tensors that stay BF16 are those the map reads as matrices with no Q8_0 rewrite):
a U8 expert weight is MXFP4, 17 bytes a 32 values; a BF16 weight with a `qscale_weight` beside it
is MXFP8, 33 bytes a 32 values, and so are the delta-product mixers' seven matrices, the decay and
beta projections among them, which the map fits to MXFP8; in a folder with no `qscale_weight` at
all the attention, the shared experts, the dense blocks and the draft's join are fitted too; the embedding, the head, the routers, the
indexer's key and weights projections and the latent projections stay BF16; everything else the
trunk holds is F32. The vision tower is skipped.
"""
import json
import re
import sys
from collections import Counter

SIZE = {"BF16": 2, "F32": 4, "U8": 1}
t = json.load(open(sys.argv[1]))
vision = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
gdp_layers = {n.rsplit(".attention.", 1)[0] for n in t if n.endswith(".attention.o_norm.weight")}
bf16_stems = (
    ".gate.weight",
    ".indexer.wk.weight", ".indexer.weights_proj.weight",
    ".routed_expert_down_proj.weight", ".routed_expert_up_proj.weight",
)
plain = not any(n.endswith(".qscale_weight") for n in t)
trained = re.compile(
    r"(\.attention\.(wq|wk|wv|wo)|\.indexer\.wq_b|\.shared_experts\.w[12]|\.ffn\.ffn\.w[12]|^mtp_linear)\.weight$"
)
by_type, skipped, scaled, fitted = Counter(), 0, 0, 0
for name, (dtype, shape, nbytes, _shard) in t.items():
    n = 1
    for d in shape:
        n *= d
    if name.startswith(vision):
        skipped += nbytes
    elif name.endswith(".weight_scale") or name.endswith(".qscale_weight"):
        continue  # a companion: its bytes are inside the type that reads it
    elif ".experts." in name and dtype == "U8":
        by_type["MXFP4"] += n * 2 // 32 * 17
    elif dtype == "BF16" and name.removesuffix(".weight") + ".qscale_weight" in t:
        by_type["MXFP8"] += n // 32 * 33
        scaled += n
    elif plain and trained.search(name):
        by_type["MXFP8"] += n // 32 * 33
        fitted += n
    elif name in ("tok_embeddings.weight", "output.weight") or name.endswith(bf16_stems):
        by_type["BF16"] += n * 2
    elif name.rsplit(".attention.", 1)[0] in gdp_layers and re.search(
        r"\.attention\.(wq|wk|wv|wo|wo_gate|w_decay|w_beta)\.weight$", name
    ):
        by_type["MXFP8"] += n // 32 * 33
        fitted += n
    else:
        by_type["F32"] += n * 4
print(dict(by_type), "skipped", skipped, "scaled elements", scaled, "fitted elements", fitted)
