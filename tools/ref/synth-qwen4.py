#!/usr/bin/env python3
"""synth-qwen4: the synthetic four-layer Qwen4 (`qwen4exp`) GGUF the Metal e2e gate's `qwen38` row runs on.

    python3 tools/ref/synth-qwen4.py [OUT_DIR]        # OUT_DIR default: $BLOOMERY_FIXTURE_ROOT/qwen4exp-synth4
    python3 tools/ref/synth-qwen4.py --self-test      # the table, the header and one tensor of each type against their pins (<1 s)
    python3 tools/ref/synth-qwen4.py --print-sha      # build under a temporary name, print the SHA-256, keep nothing (to re-pin)
    python3 tools/ref/synth-qwen4.py --shapes OUT_DIR # two headers over holes, for a server's `--plan` (see `shapes`)
    python3 tools/ref/synth-qwen4.py --routed [OUT_DIR]             # the same layers with the routed types of ROUTED, under NAME_ROUTED
    python3 tools/ref/synth-qwen4.py --routed --print-sha [OUT_DIR] # its SHA-256, nothing kept (to re-pin)
    python3 tools/ref/synth-qwen4.py --deep [--print-sha] [OUT_DIR] # eight layers, the four's pattern twice, under NAME_DEEP

Writes OUT_DIR/qwen4exp-synth4.gguf (about 2.9 GB) from nothing: the Qwen4-35B-A3B hyperparameters at four layers
(three gated-delta layers and the one selecting-attention layer, the PLE site on layer 1, the PLE table cut to
16,384 rows), a synthetic byte-level vocabulary of the model's 248,320 ids with no merges, the 99 tensors of the
four layers at the real file's shapes and quantization types, and finite synthetic weights. Nothing here is a
trained model: the clauses that run on it (`k_state`, `k_cache`) compare the session with itself and need no
reference, and its sequence-state byte counts are those of the shapes (601 positions: 9,201,996 bytes; 4,097:
16,585,548; 12,001: 33,278,796). `k_state` holds for any finite weights (it compares bits). `k_cache` compares picks of
paths that round differently, and random weights leave a pick now and then within the noise of a tie: the seed below
is one that passed.

Standard library only, so a Mac with the system python makes it: every byte is a function of this file. Each
tensor's bytes come from SHAKE-256 over a tag and the tensor's name; the finite floats and the scale fields of the
quantized blocks are set by byte-wise tables and strided stores, never by a float library, so the file is the same
on every machine and python. The finished file's SHA-256 is held against EXPECTED_SHA256; a file that differs is
not left under its name (exit 65). It is written under a temporary name and renamed when whole, so a file under the
name is a whole one; a file already under the name is held to the same pin by its SHA-256 (a few seconds) and kept.

Exit codes: 0 done (or already there), 64 usage, 65 a SHA-256 is not its pin (the file just made, or the one already
there; or a self-test pin), 70 the disk cannot hold the file.
"""
import hashlib
import os
import shutil
import struct
import sys

# The seed: every byte of every tensor is a function of it and the tensor's name.
# PIN(2026-12-08): seed 2. Seed 1 failed the Qwen4 row's `k_cache` on an M1 Pro: after a clear, a cold 636-id prompt
# call picked 49626 where the plain session's chunked path (a 599-id call, 16 steps, a 20-id call, steps) picked 174727,
# at pick 1 of request C. Measured (the gate's `Probe`, `--row qwen38 --only k_cache`): a tie of the two paths, not a
# defect. The server's two largest log-probabilities at each of the 16 picks equal a fresh session's fed the same ids in
# the same call (the clear leaves nothing behind); at pick 1 the plain feed's two largest logits are 2.0101252 (174727)
# and 2.01005 (49626), a gap of 7.5e-5, the cold feed's 2.0101833 (49626) and 2.009956 (174727), a gap of 2.3e-4, and
# the two feeds' rows differ by up to 1.9e-3 (the contenders' own by 1.7e-4). Seed 2: the smallest top-two gap over C's
# 16 picks is 4.9e-3 (pick 15) with the feeds' rows at most 1.37e-3 apart anywhere (a gap moves by less than twice
# that, so no pick can flip), and its tightest pick (3) has a gap 133x the distance of the feeds' rows at its
# contenders; seed 3's tightest is 27x (a gap of 2.8e-2 at pick 14); seed 1's is 0.44x. The gate holds every run to
# 8x its own measured contender distance (`TIE_FACTOR` in `crates/metal/src/bin/gate_metal_qwen35moe_e2e/qwen4.rs`),
# so a seed or a chip whose picks sit inside the paths' noise fails there as a tie, by name, with both feeds'
# numbers. A new seed is a new pin: run `--row qwen38` on it, on every kind of Mac, before it lands.
SEED = 2
TAG = b"bloomery-synth-qwen4/v%d/" % SEED
NAME = "qwen4exp-synth4.gguf"
# The finished file's SHA-256 (PIN(2026-12-08): measured by `--print-sha` on the first run of this generator, and
# again on the second Mac's system python: the same).
EXPECTED_SHA256 = "11acc5d1c3aa181bbfe5cbb48d1c213c5709173ee2b6034052b5b5f8ece02d30"
# What `--self-test` holds the generator to without making the 2.9 GB: the header's SHA-256, and one digest over the
# first chunk of the smallest tensor of each type (PIN(2026-12-08): measured with the file's pin above).
HEADER_SHA256 = "8b0da3a767cb6b2e0c588876952ef642ba0ea6c4b32c635e3586a9280ebf33e2"
PROBE_SHA256 = "3e1179d3a2c7e73cae466184d1eaf8a235aba643105fda7550bc97664438f3d1"
FILE_BYTES = 2900373600
ALIGN = 32
N_VOCAB = 248320

# `--routed`: the four layers with the routed gate, up and down types of ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO Q3_K and
# Q3_K_XXS files (their headers: gates and ups Q2_K, Q3_K and Q2_0, id 42; downs those and Q4_K), one mix a layer, so one
# load's prompt GEMM reads a gate and up of 32-value blocks (Q2_0) beside the K-quants' super-blocks. A routed down's
# weights are ROUTED_DOWN_SCALE times the others', so the routed sum is of the mixer's size in a stream and not a few
# percent of it: a walk that reads a routed stack wrongly moves the stream by as much.
NAME_ROUTED = "qwen4exp-synth4-routed.gguf"
ROUTED = {0: (42, 10), 1: (11, 11), 2: (10, 42), 3: (42, 12)}
ROUTED_DOWN_SCALE = 16.0
# PIN(2027-01-01): measured by `--routed --print-sha` on a Mac, where the generator before it gave its own pin (4ee95315...).
# It differs from that file in the sign bit of the Q2_0 blocks' scales alone (`quant`). With every scale positive, layer
# 2's Q2_0 down wrote its rounding into the sum of a stream's values and layer 3's Q2_0 gate and up read that sum in every
# row, 0.41 * sqrt(2048) = 18 times what they read of any other direction: rounding alone put a row of the ubatch walk
# 0.35 to 1.2 from the step's (the narrow gate's clause (g), band 0.136, read 0.543), and a swapped gate and up in layer 3
# left the middle row at 0.11. [derived: a numpy forward of both files] With the signs drawn, rounding reads 0.060 to 0.066.
EXPECTED_SHA256_ROUTED = "36a700d03f46644c4e93516e594b8d6695495966aa8008cbe9497cdb87edd494"

# `--deep`: eight layers, the four's pattern twice (the PLE site on layer 1 alone), at the same types. A long prompt that
# reads whole layers two ahead borrows two layers' experts of the card's own slots, and a layer lends the upper half of
# its slots, so four layers hold no such loan and the rows beside it: the e2e gate's clause (bk2) runs on this file.
NAME_DEEP = "qwen4exp-synth8.gguf"
DEEP_LAYERS = 8
# PIN(2027-01-01): measured by this generator's `build` on a Mac, its bytes hashed and not written; the same run gave the
# two files above their own pins. `--self-test` holds the header.
EXPECTED_SHA256_DEEP = "cb1b783328d78450ef8b7f84bfa794d726db00718822cf25863f8127fa7d39d2"
HEADER_SHA256_DEEP = "e2a32de93e37379f5f1865ce59e8efefc7275b838b0389f727a888a29c9d2a27"

# ggml tensor types used below -> (elements per block, bytes per block).
F32, F16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16, Q2_0 = 0, 1, 8, 10, 11, 12, 13, 14, 20, 30, 42
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176),
         Q6_K: (256, 210), IQ4_NL: (32, 18), Q2_K: (256, 84), Q3_K: (256, 110), Q2_0: (64, 18)}
# GGUF value types.
U8, I8, U16, I16, U32, I32, F32V, BOOL, STR, ARR, U64 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
SD = 0.02  # the standard deviation the quantized blocks' scales aim at

# The key-values, in the order of the Qwen4-35B-A3B four-layer cut this file reproduces (the tokenizer's
# arrays and the chat template are written by `tokenizer_kv`).
KV = [
    ("general.architecture", STR, "qwen4exp"),
    ("general.type", STR, "model"),
    ("general.name", STR, "qwen4exp-synth4"),
    ("general.size_label", STR, "256x23B"),
    ("general.quantized_by", STR, "bloomery tools/ref/synth-qwen4.py"),
    ("qwen4exp.block_count", U32, 4),
    ("qwen4exp.context_length", U32, 1048576),
    ("qwen4exp.embedding_length", U32, 2048),
    ("qwen4exp.attention.head_count", U32, 16),
    ("qwen4exp.attention.head_count_kv", U32, 2),
    ("qwen4exp.rope.dimension_sections", (I32, [11, 11, 10, 0])),
    ("qwen4exp.rope.freq_base", F32V, 10000000.0),
    ("qwen4exp.attention.layer_norm_rms_epsilon", F32V, 9.999999974752427e-07),
    ("qwen4exp.expert_count", U32, 256),
    ("qwen4exp.expert_used_count", U32, 8),
    ("qwen4exp.attention.key_length", U32, 256),
    ("qwen4exp.attention.value_length", U32, 256),
    ("qwen4exp.expert_feed_forward_length", U32, 512),
    ("qwen4exp.expert_shared_feed_forward_length", U32, 512),
    ("qwen4exp.nextn_predict_layers", U32, 0),
    ("qwen4exp.ssm.conv_kernel", U32, 4),
    ("qwen4exp.ssm.state_size", U32, 128),
    ("qwen4exp.ssm.group_count", U32, 16),
    ("qwen4exp.ssm.time_step_rank", U32, 32),
    ("qwen4exp.ssm.inner_size", U32, 4096),
    ("qwen4exp.attention.recurrent_layers", (BOOL, [True, True, True, False])),
    ("qwen4exp.full_attention_interval", U32, 4),
    ("qwen4exp.rope.dimension_count", U32, 64),
    ("qwen4exp.hyper_connection.count", U32, 4),
    ("qwen4exp.hyper_connection.low_rank", U32, 256),
    ("qwen4exp.attention.indexer.head_count", U32, 4),
    ("qwen4exp.attention.indexer.key_length", U32, 128),
    ("qwen4exp.attention.indexer.top_k", U32, 2048),
    ("qwen4exp.attention.compress_ratios", (I32, [0, 0, 0, 4])),
    ("qwen4exp.ple.layers", (I32, [1])),
    ("qwen4exp.ple.ngram_size", U32, 3),
    ("qwen4exp.ple.heads_per_ngram", U32, 8),
    ("qwen4exp.ple.conv_kernel", U32, 4),
    ("qwen4exp.ple.eos_token_id", U32, 248044),
    ("qwen4exp.ple.image_token_id", U32, 248056),
    ("qwen4exp.embedding_length_per_layer_input", U32, 128),
    ("qwen4exp.ple.layer_multipliers", (U64, [23703573157769, 20109073645365, 8052911324071])),
    ("qwen4exp.ple.head_offsets", (U64, [i * 1024 for i in range(16)])),
    ("qwen4exp.ple.head_vocab_sizes", (U64, [1024] * 16)),
    ("general.quantization_version", U32, 2),
    ("general.file_type", U32, 15),
]

# name, dims (innermost first, as GGUF stores them), ggml type: the order and the shapes of the four layers' tensors.
TENSORS = """
    blk.0.ffn_gate_inp.weight 2048x256 0
    blk.0.ffn_gate_inp_shexp.weight 2048 0
    blk.0.hc_attn_down_inject.weight 8192x260 8
    blk.0.hc_attn_norm.weight 8192 0
    blk.0.hc_ffn_down_inject.weight 8192x260 8
    blk.0.hc_ffn_norm.weight 8192 0
    blk.0.ssm_a 32 0
    blk.0.ssm_beta_alpha.weight 2048x64 8
    blk.0.ssm_conv1d.weight 4x8192 0
    blk.0.ssm_dt.bias 32 0
    blk.0.ssm_norm.weight 128 0
    blk.1.ffn_gate_inp.weight 2048x256 0
    blk.1.ffn_gate_inp_shexp.weight 2048 0
    blk.1.hc_attn_down_inject.weight 8192x260 8
    blk.1.hc_attn_norm.weight 8192 0
    blk.1.hc_ffn_down_inject.weight 8192x260 8
    blk.1.hc_ffn_norm.weight 8192 0
    blk.1.ple_conv1d.weight 4x8192 1
    blk.1.ple_key.weight 2048x8192 30
    blk.1.ple_norm_conv.weight 8192 0
    blk.1.ple_norm_key.weight 8192 0
    blk.1.ple_norm_query.weight 8192 0
    blk.1.ple_value.weight 2048x2048 30
    blk.1.ssm_a 32 0
    blk.1.ssm_beta_alpha.weight 2048x64 8
    blk.1.ssm_conv1d.weight 4x8192 0
    blk.1.ssm_dt.bias 32 0
    blk.1.ssm_norm.weight 128 0
    blk.2.ffn_gate_inp.weight 2048x256 0
    blk.2.ffn_gate_inp_shexp.weight 2048 0
    blk.2.hc_attn_down_inject.weight 8192x260 8
    blk.2.hc_attn_norm.weight 8192 0
    blk.2.hc_ffn_down_inject.weight 8192x260 8
    blk.2.hc_ffn_norm.weight 8192 0
    blk.2.ssm_a 32 0
    blk.2.ssm_beta_alpha.weight 2048x64 8
    blk.2.ssm_conv1d.weight 4x8192 0
    blk.2.ssm_dt.bias 32 0
    blk.2.ssm_norm.weight 128 0
    blk.3.attn_k_norm.weight 256 0
    blk.3.attn_q_norm.weight 256 0
    blk.3.ffn_gate_inp.weight 2048x256 0
    blk.3.ffn_gate_inp_shexp.weight 2048 0
    blk.3.hc_attn_down_inject.weight 8192x260 8
    blk.3.hc_attn_norm.weight 8192 0
    blk.3.hc_ffn_down_inject.weight 8192x260 8
    blk.3.hc_ffn_norm.weight 8192 0
    blk.3.indexer.k_norm.weight 128 0
    blk.3.indexer.k_proj.weight 2048x128 30
    blk.3.indexer.q_norm.weight 128 0
    blk.3.indexer.q_proj.weight 2048x512 30
    output_hc_down.weight 8192x256 8
    output_hc_norm.weight 8192 0
    output_hc_up.weight 256x8192 8
    blk.0.ffn_gate_exps.weight 2048x512x256 12
    blk.0.ffn_up_exps.weight 2048x512x256 12
    blk.1.ffn_gate_exps.weight 2048x512x256 12
    blk.1.ffn_up_exps.weight 2048x512x256 12
    blk.2.ffn_gate_exps.weight 2048x512x256 12
    blk.2.ffn_up_exps.weight 2048x512x256 12
    blk.3.ffn_gate_exps.weight 2048x512x256 12
    blk.3.ffn_up_exps.weight 2048x512x256 12
    blk.0.ffn_down_exps.weight 512x2048x256 13
    blk.1.ffn_down_exps.weight 512x2048x256 13
    blk.2.ffn_down_exps.weight 512x2048x256 13
    blk.3.ffn_down_exps.weight 512x2048x256 13
    blk.0.ffn_down_shexp.weight 512x2048 8
    blk.0.ffn_gate_shexp.weight 2048x512 8
    blk.0.ffn_up_shexp.weight 2048x512 8
    blk.1.ffn_down_shexp.weight 512x2048 8
    blk.1.ffn_gate_shexp.weight 2048x512 8
    blk.1.ffn_up_shexp.weight 2048x512 8
    blk.2.ffn_down_shexp.weight 512x2048 8
    blk.2.ffn_gate_shexp.weight 2048x512 8
    blk.2.ffn_up_shexp.weight 2048x512 8
    blk.3.ffn_down_shexp.weight 512x2048 8
    blk.3.ffn_gate_shexp.weight 2048x512 8
    blk.3.ffn_up_shexp.weight 2048x512 8
    blk.0.attn_qkv_gate.weight 2048x12288 8
    blk.1.attn_qkv_gate.weight 2048x12288 8
    blk.2.attn_qkv_gate.weight 2048x12288 8
    blk.0.ssm_out.weight 4096x2048 8
    blk.1.ssm_out.weight 4096x2048 8
    blk.2.ssm_out.weight 4096x2048 8
    blk.3.attn_k.weight 2048x512 8
    blk.3.attn_output.weight 4096x2048 8
    blk.3.attn_q.weight 2048x8192 8
    blk.3.attn_v.weight 2048x512 8
    blk.0.hc_attn_up.weight 256x8192 8
    blk.0.hc_ffn_up.weight 256x8192 8
    blk.1.hc_attn_up.weight 256x8192 8
    blk.1.hc_ffn_up.weight 256x8192 8
    blk.2.hc_attn_up.weight 256x8192 8
    blk.2.hc_ffn_up.weight 256x8192 8
    blk.3.hc_attn_up.weight 256x8192 8
    blk.3.hc_ffn_up.weight 256x8192 8
    output.weight 2048x248320 14
    token_embd.weight 2048x248320 20
    per_layer_token_embd.weight 128x16384 20
""".strip().split("\n")

# The ids the vocabulary names (every other id is a filler word): the model's end of text, its image pad, ...
SPECIALS = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>", 248056: "<|image_pad|>"}
CHAT_TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"


def die(code, msg):
    print(f"synth-qwen4: {msg}", file=sys.stderr)
    sys.exit(code)


def pstr(s):
    b = s.encode("utf8")
    return struct.pack("<Q", len(b)) + b


def pval(t, v):
    if t == STR:
        return pstr(v)
    fmt = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32V: "<f", BOOL: "<B", U64: "<Q"}[t]
    return struct.pack(fmt, int(v) if t == BOOL else v)


def pkv(entry):
    """One key-value: (key, type, value), or (key, (element type, values)) for an array."""
    if len(entry) == 2:
        key, (et, vals) = entry
        return pstr(key) + struct.pack("<IIQ", ARR, et, len(vals)) + b"".join(pval(et, x) for x in vals)
    key, t, v = entry
    return pstr(key) + struct.pack("<I", t) + pval(t, v)


def byte_chars():
    """GPT-2's byte-to-character table: the 256 one-character words a byte-level BPE vocabulary starts with."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = {}, 0
    for b in range(256):
        if b in keep:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + extra)
            extra += 1
    return [chars[b] for b in range(256)]


def tokenizer_kv():
    """The vocabulary: 256 byte characters, the named specials, and filler words to the model's 248,320 ids; no merges."""
    tokens = byte_chars()
    types = [1] * 256
    for i in range(256, N_VOCAB):
        if i in SPECIALS:
            tokens.append(SPECIALS[i])
            types.append(3)
        else:
            tokens.append(f"<fill{i}>")
            types.append(1)
    assert len(tokens) == N_VOCAB and len(set(tokens)) == N_VOCAB
    return [
        ("tokenizer.ggml.model", STR, "gpt2"),
        ("tokenizer.ggml.pre", STR, "qwen4"),
        ("tokenizer.ggml.tokens", (STR, tokens)),
        ("tokenizer.ggml.token_type", (I32, types)),
        ("tokenizer.ggml.merges", (STR, [])),
        ("tokenizer.ggml.eos_token_id", U32, 248046),
        ("tokenizer.ggml.padding_token_id", U32, 248044),
        ("tokenizer.ggml.add_bos_token", BOOL, False),
        ("tokenizer.ggml.add_eos_token", BOOL, False),
        ("tokenizer.chat_template", STR, CHAT_TEMPLATE),
        ("tokenizer.ggml.clean_spaces", BOOL, False),
    ]


def tensor_table(tensors=None):
    rows, off = [], 0
    for line in tensors or TENSORS:
        name, dims, ty = line.split()
        dims = [int(d) for d in dims.split("x")]
        el, by = BLOCK[int(ty)]
        assert dims[0] % el == 0, line
        n = by * (dims[0] // el)
        for d in dims[1:]:
            n *= d
        off = -(-off // ALIGN) * ALIGN
        rows.append((name, dims, int(ty), off, n))
        off += n
    return rows, off


def header(rows, kvs=None):
    kvs = kvs or KV + tokenizer_kv()
    out = [b"GGUF", struct.pack("<IQQ", 3, len(rows), len(kvs))]
    out += [pkv(e) for e in kvs]
    for name, dims, ty, off, _ in rows:
        out.append(pstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) +
                   struct.pack("<IQ", ty, off))
    head = b"".join(out)
    return head + b"\0" * (-len(head) % ALIGN)


def stream(name, n):
    """n bytes, a function of the tensor's name alone."""
    return hashlib.shake_256(TAG + name.encode("utf8")).digest(n)


def table(values):
    """A 256-entry translate table: byte b becomes values[b % len(values)]."""
    return bytes(values[b % len(values)] for b in range(256))


# The high byte of a float whose magnitude is 2^-7 .. 2^-4 (the low exponent bit and the mantissa are the next byte):
# f32 b3 = sign | exponent >> 1, with exponent 0x78..0x7B; f16/bf16 high byte likewise.
HI_F32 = table([0x3C, 0x3D, 0xBC, 0xBD])
HI_BF16 = HI_F32
# f16: sign | exponent (5 bits, 8..11) << 2 | the mantissa's top 2 bits.
HI_F16 = table([(s << 7) | (e << 2) | m for s in (0, 1) for e in (8, 9, 10, 11) for m in range(4)])


CHUNK = 64 << 20  # bytes of one chunk of a tensor's stream: a tensor is filled a chunk at a time


def noise(name, ty, n):
    """n floats of type ty, finite, of magnitude 2^-7 .. 2^-4 and either sign."""
    if ty == F32:
        out = bytearray(stream(name, 4 * n))
        out[3::4] = bytes(out[3::4]).translate(HI_F32)
    elif ty in (F16, BF16):
        out = bytearray(stream(name, 2 * n))
        out[1::2] = bytes(out[1::2]).translate(HI_F16 if ty == F16 else HI_BF16)
    else:
        raise AssertionError(ty)
    return bytes(out)


def ones(name, n):
    """n f32 near 1: 1 + (a 16-bit fraction) * 2^-23, a norm weight."""
    out = bytearray(stream(name, 4 * n))
    out[2::4] = b"\x80" * n
    out[3::4] = b"\x3f" * n
    return bytes(out)


def ssm_a(name, n):
    """The decay rates: negative, from -0.5 to -4."""
    raw = stream(name, 2 * n)
    return b"".join(struct.pack("<f", -(0.5 + 3.5 * (raw[2 * i] | raw[2 * i + 1] << 8) / 65536.0)) for i in range(n))


def quant(name, ty, blocks, wide=1.0):
    """Random block payloads, each block's f16 scale fields set to finite values for weights near SD (`wide` times it).

    A Q2_0 block's four codes are the values -1, 0, 1 and 2 of its scale, half a scale each on the mean, so its scale's
    sign is drawn too: with one sign, every row of a stack would hold the same mean, and a routed gate and up would read
    the sum of their input in every row at once."""
    el, by = BLOCK[ty]
    out = bytearray(stream(name, blocks * by))
    if ty == Q2_K:
        d = wide * SD / 13.9
        scales = [(80, d), (82, 1.5 * d)]
    elif ty == Q3_K:
        scales = [(108, wide * SD / 43.4)]
    elif ty == Q2_0:
        scales = [(0, wide * SD / 1.22)]
    elif ty == Q8_0:
        scales = [(0, SD / 74.0)]
    elif ty == Q4_K:
        d = wide * SD / 255.0
        scales = [(0, d), (2, 7.5 * d)]
    elif ty == Q5_K:
        d = SD / 521.0
        scales = [(0, d), (2, 15.5 * d)]
    elif ty == Q6_K:
        scales = [(208, SD / 1370.0)]
    elif ty == IQ4_NL:
        scales = [(0, SD / 70.0)]
    else:
        raise AssertionError(ty)
    for col, v in scales:
        lo, hi = struct.pack("<e", v)
        out[col::by] = bytes([lo]) * blocks
        # The payload's own top bit is the drawn sign.
        high = bytes(hi | (b & 0x80 if ty == Q2_0 else 0) for b in range(256))
        out[col + 1::by] = out[col + 1::by].translate(high)
    return bytes(out)


def fill(name, ty, dims, wide=1.0):
    """The tensor's bytes, a chunk at a time; `wide` scales a quantized tensor's weights."""
    count = 1
    for d in dims:
        count *= d
    el, by = BLOCK[ty]
    if ty == F32 and name.endswith("ssm_a"):
        yield ssm_a(name, count)
        return
    # One unit is a block (a quantized type) or an element; a chunk is whole units, so a block never straddles one.
    units = count // el
    per = max(1, CHUNK // by)
    for i, first in enumerate(range(0, units, per)):
        n = min(per, units - first)
        tag = f"{name}/{i}"
        if ty in (F32, F16, BF16):
            yield ones(tag, n) if ty == F32 and name.endswith("norm.weight") else noise(tag, ty, n)
        else:
            yield quant(tag, ty, n, wide)


def routed_table():
    """TENSORS with the routed stacks in ROUTED's types."""
    out = []
    for line in TENSORS:
        name, dims, ty = line.split()
        stem = name.split(".", 2)[-1]
        if stem in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
            ty = ROUTED[int(name.split(".")[1])][stem.startswith("ffn_down")]
        out.append(f"{name} {dims} {ty}")
    return out


def layered_kv(per_key):
    """KV with the values of `per_key` in the place of its own."""
    return [(e[0], e[1], per_key[e[0]]) if len(e) == 3 and e[0] in per_key else
            (e[0], per_key.get(e[0], e[1])) if len(e) == 2 else e for e in KV]


def layered(trunk):
    """The names of each of the four layers' tensors, and the tensors of `trunk` layers of their pattern (the PLE site on
    layer 1 alone)."""
    names = [t.strip() for t in TENSORS]
    layers = {i: [t.split(".", 2)[2] for t in names if t.startswith(f"blk.{i}.")] for i in range(4)}
    tensors = [t for t in names if not t.startswith("blk.")]
    for i in range(trunk):
        src = i if i < 4 else (0 if i % 4 == 1 else i % 4)
        tensors += [f"blk.{i}.{t}" for t in layers[src]]
    return layers, tensors


def deep_shape():
    """The key-values and tensors of the `--deep` file."""
    n = DEEP_LAYERS
    kv = layered_kv({
        "general.name": NAME_DEEP.removesuffix(".gguf"),
        "qwen4exp.block_count": n,
        "qwen4exp.attention.recurrent_layers": (BOOL, [i % 4 != 3 for i in range(n)]),
        "qwen4exp.attention.compress_ratios": (I32, [4 * (i % 4 == 3) for i in range(n)]),
    })
    return kv + tokenizer_kv(), layered(n)[1]


def build(path, tensors=None, kvs=None, down=1.0):
    """The file at `path`: `tensors` and `kvs`, the four layers' where none is given, a routed down's weights `down` times
    the others'. Its SHA-256 and its bytes."""
    rows, end = tensor_table(tensors)
    head = header(rows, kvs)
    sha = hashlib.sha256()
    with open(path, "wb") as f:
        f.write(head)
        sha.update(head)
        for name, dims, ty, off, n in rows:
            pad = off + len(head) - f.tell()
            assert pad >= 0, (name, pad)
            if pad:
                f.write(b"\0" * pad)
                sha.update(b"\0" * pad)
            wrote = 0
            wide = down if name.endswith("ffn_down_exps.weight") else 1.0
            for data in fill(name, ty, dims, wide):
                f.write(data)
                sha.update(data)
                wrote += len(data)
            assert wrote == n, (name, wrote, n)
    return sha.hexdigest(), len(head) + end


def file_sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(8 << 20)
            if not block:
                return sha.hexdigest()
            sha.update(block)


def probe():
    """One digest over the header and the first chunk of the smallest tensor of each type, and the finiteness of it."""
    rows, end = tensor_table()
    head = header(rows)
    sha = hashlib.sha256(hashlib.sha256(head).digest())
    seen = {}
    for r in sorted(rows, key=lambda r: (r[4], r[0])):
        seen.setdefault(r[2], r)
    for ty, (name, dims, _, _, _) in sorted(seen.items()):
        data = next(fill(name, ty, dims))
        again = next(fill(name, ty, dims))
        assert data == again, f"{name}: two fills of one tensor differ"
        sha.update(hashlib.sha256(data).digest())
        if ty == F32:
            vals = struct.unpack(f"<{len(data) // 4}f", data)
            assert all(abs(v) < 8.0 for v in vals), f"{name}: an f32 outside (-8, 8) or not finite"
        elif ty == F16:
            vals = struct.unpack(f"<{len(data) // 2}e", data)
            assert all(abs(v) < 1.0 for v in vals), f"{name}: an f16 outside (-1, 1) or not finite"
        elif ty != BF16:
            el, by = BLOCK[ty]
            for col in {Q8_0: [0], Q4_K: [0, 2], Q5_K: [0, 2], Q6_K: [208], IQ4_NL: [0]}[ty]:
                for b in range(0, min(len(data), 64 * by), by):
                    (v,) = struct.unpack("<e", data[b + col:b + col + 2])
                    assert 0.0 < v < 1.0, f"{name}: block scale {v} at {b}+{col}"
    return head, sha.hexdigest(), end


def self_test(print_only):
    head, probe_sha, end = probe()
    got = {"HEADER_SHA256": hashlib.sha256(head).hexdigest(), "PROBE_SHA256": probe_sha}
    got["FILE_BYTES"] = str(len(head) + end)
    kvs, tensors = deep_shape()
    got["HEADER_SHA256_DEEP"] = hashlib.sha256(header(tensor_table(tensors)[0], kvs)).hexdigest()
    if print_only:
        for k, v in got.items():
            print(f"{k} = {v}")
        return 0
    bad = [k for k, want in (("HEADER_SHA256", HEADER_SHA256), ("PROBE_SHA256", PROBE_SHA256),
                             ("FILE_BYTES", str(FILE_BYTES)), ("HEADER_SHA256_DEEP", HEADER_SHA256_DEEP))
           if got[k] != want]
    for k in bad:
        print(f"synth-qwen4: self-test: {k} is {got[k]}; the generator pins {globals()[k]}", file=sys.stderr)
    if bad:
        return 65
    print(f"synth-qwen4: self-test ok ({len(TENSORS)} tensors, {FILE_BYTES} bytes, header and one tensor of each type held; "
          f"{NAME_DEEP}'s header held)")
    return 0


def trunk_shape():
    """The key-values and tensors of a 40-layer Qwen4-35B-A3B file with its own MTP layer (`blk.40`): the four layers'
    pattern ten times (the PLE site on layer 1 alone)."""
    trunk, mtp = 40, 40
    kv = layered_kv({
        "qwen4exp.block_count": trunk + 1,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.attention.recurrent_layers": (BOOL, [i % 4 != 3 for i in range(trunk)] + [False]),
        "qwen4exp.attention.compress_ratios": (I32, [4 * (i % 4 == 3) for i in range(trunk)] + [4]),
    })
    layers, tensors = layered(trunk)
    tensors += [f"blk.{mtp}.{t}" for t in layers[3] if not t.startswith("indexer.")]
    tensors += [f"blk.{mtp}.nextn.{t}" for t in (
        "eh_proj.weight 4096x2048 8", "enorm.weight 2048 0", "hnorm.weight 8192 0", "hc_head_norm.weight 8192 0",
        "hc_head_down.weight 8192x256 8", "hc_head_up.weight 256x8192 8")]
    return kv + tokenizer_kv(), tensors


def draft_shape():
    """The key-values and tensors of a two-layer DFlash 2 draft for that trunk."""
    n, embd, ff, heads, kv_heads, dim, kernel, group, rank, taps = 2, 2048, 6144, 16, 4, 128, 2, 16, 256, [8, 20, 32]
    a = "dflash."
    kv = [
        ("general.architecture", STR, "dflash"), ("general.name", STR, "dflash2-shape"),
        (a + "block_count", U32, n), (a + "embedding_length", U32, embd), (a + "feed_forward_length", U32, ff),
        (a + "attention.head_count", U32, heads), (a + "attention.head_count_kv", U32, kv_heads),
        (a + "attention.key_length", U32, dim), (a + "attention.value_length", U32, dim),
        (a + "rope.freq_base", F32V, 1e7), (a + "attention.layer_norm_rms_epsilon", F32V, 1e-6),
        (a + "attention.causal", BOOL, True), (a + "attention.sliding_window", U32, 2048),
        (a + "attention.sliding_window_pattern", (BOOL, [True] * n)), (a + "context_length", U32, 262144),
        (a + "block_size", U32, 8), (a + "conv_kernel_size", U32, kernel), (a + "conv_group_size", U32, group),
        (a + "selector_rank", U32, rank), (a + "selector_top_k", U32, 32), (a + "target_layers", (U32, taps)),
        (a + "target_feature_tap", STR, "attn_input"), (a + "vocab_size", U32, N_VOCAB),
        ("tokenizer.ggml.mask_token_id", U32, 248043),
    ]
    coeffs = embd // group * kernel * 2
    tensors = []
    for i in range(n):
        tensors += [f"blk.{i}.{t}" for t in (
            f"attn_norm.weight {embd} 0", f"attn_conv_proj.weight {embd}x{coeffs} 8", f"attn_conv_base {embd}x{kernel}x2 0",
            f"attn_q.weight {embd}x{heads * dim} 8", f"attn_k.weight {embd}x{kv_heads * dim} 8",
            f"attn_v.weight {embd}x{kv_heads * dim} 8", f"attn_q_norm.weight {dim} 0", f"attn_k_norm.weight {dim} 0",
            f"attn_output.weight {heads * dim}x{embd} 8", f"ffn_norm.weight {embd} 0",
            f"ffn_conv_proj.weight {embd}x{coeffs} 8", f"ffn_conv_base {embd}x{kernel}x2 0", f"ffn_gate.weight {embd}x{ff} 8",
            f"ffn_up.weight {embd}x{ff} 8", f"ffn_down.weight {ff}x{embd} 8")]
    tensors += [f"fc.weight {len(taps) * embd}x{embd} 8", f"enc.output_norm.weight {embd} 0", f"output_norm.weight {embd} 0",
                f"selector_hidden.weight {embd}x{rank} 8", f"selector_predecessor.weight {rank}x{N_VOCAB} 8",
                f"selector_successor.weight {rank}x{N_VOCAB} 8"]
    return kv, tensors


def shapes(root):
    """OUT_DIR/qwen4-35b-shape.gguf and OUT_DIR/dflash2-shape.gguf: the measured trunk's header with an MTP layer in it, and
    a DFlash 2 draft's, each over a hole of the tensors' size (no weights, and next to no disk). What a server decides from
    a header (`--plan`) is read from them; nothing loads them. The gate's `dense_rule` clause makes and removes them."""
    os.makedirs(root, exist_ok=True)
    for name, (kv, tensors) in (("qwen4-35b-shape.gguf", trunk_shape()), ("dflash2-shape.gguf", draft_shape())):
        rows, end = tensor_table(tensors)
        head = header(rows, kv)
        path = os.path.join(root, name)
        with open(path, "wb") as f:
            f.write(head)
            f.truncate(len(head) + end)
        print(f"synth-qwen4: {path}: {len(rows)} tensors, a header of {len(head)} bytes over {end} bytes of hole")
    return 0


def routed_file():
    return NAME_ROUTED, EXPECTED_SHA256_ROUTED, routed_table(), None, ROUTED_DOWN_SCALE


def deep_file():
    kvs, tensors = deep_shape()
    return NAME_DEEP, EXPECTED_SHA256_DEEP, tensors, kvs, 1.0


# The files beside the four layers' own: each flag's name, pin, tensors, key-values and the scale of its routed downs.
VARIANTS = {"--routed": routed_file, "--deep": deep_file}


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    flags = [a for a in argv if a.startswith("--")]
    if flags == ["--shapes"] and len(args) == 1:
        return shapes(args[0])
    variant = [f for f in flags if f in VARIANTS]
    flags = [f for f in flags if f not in VARIANTS]
    if any(f not in ("--print-sha", "--self-test", "--print-probe") for f in flags) or len(args) > 1:
        die(64, "usage: synth-qwen4.py [--self-test | --print-sha | --print-probe | --shapes | "
                "--routed [--print-sha] | --deep [--print-sha]] [OUT_DIR]")
    if variant and (len(variant) > 1 or flags not in ([], ["--print-sha"])):
        die(64, f"{' '.join(variant)}: one variant at a time, with --print-sha alone beside it")
    name, pin, tensors, kvs, down = VARIANTS[variant[0]]() if variant else (NAME, EXPECTED_SHA256, None, None, 1.0)
    if "--self-test" in flags:
        return self_test(False)
    if "--print-probe" in flags:
        return self_test(True)
    root = args[0] if args else os.path.join(os.environ.get("BLOOMERY_FIXTURE_ROOT", "/models/fixtures"), "qwen4exp-synth4")
    final = os.path.join(root, name)
    if "--print-sha" not in flags and os.path.exists(final):
        digest = file_sha256(final)
        if digest != pin:
            die(65, f"{final} has sha256 {digest}, not the pinned {pin}: another file under this name; "
                    "remove it to have this generator make its own")
        print(f"synth-qwen4: {final} is there, sha256 {digest} as pinned")
        return 0
    rows, end = tensor_table(tensors)
    size = len(header(rows, kvs)) + end
    os.makedirs(root, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < size + (512 << 20):
        die(70, f"{root} has {free} bytes free; the file needs {size} and 512 MiB beside it")
    tmp = f"{final}.tmp.{os.getpid()}"
    try:
        digest, n = build(tmp, tensors, kvs, down)
        print(f"synth-qwen4: wrote {n} bytes, sha256 {digest}")
        if "--print-sha" in flags:
            return 0
        if digest != pin:
            die(65, f"the file's sha256 is {digest}; this generator pins {pin}: the file is not kept")
        os.replace(tmp, final)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"synth-qwen4: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
