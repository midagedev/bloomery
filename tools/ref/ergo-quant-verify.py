#!/usr/bin/env python3
"""ergo-quant-verify.py IN_FIRST_SHARD OUT_DIR RULES [FTYPE] — an independent read of an Amazon Ergo set tools/ref/ergo-quant.sh wrote from
the bootstrap GGUF (the 1.8 bpw set, or the Q3_K band of tools/quant-rules/ergo-mixed.rules).

Parses every GGUF header by itself (nothing of bloomery's): per output shard the tensor names and dims equal the input shard's; each
type is the one the tool's plan gives it (`expected_type`): a tensor quantization never allows keeps the input's type, a tensor a rule's
regex is found in takes that rule's type, any other takes the file type FTYPE (Q8_0, the runner's word; any other ends this script by name:
the standard logic of another file type is the tool's, not ported here); offsets are aligned and contiguous with the type's byte size; the
last tensor ends where the file ends; and a payload spot check reads a sample of blocks of the spot stacks (`spot_stacks`: four fixed, and
both ends of every routed type and orientation they leave uncovered — under the mixed rules four Q3_K stacks): the f16 scale of a block
finite, the bytes not constant, and a zero scale only where it is explained: the MXFP4 input under that block is all +-0 or its largest
weight is at most the type's ZERO_W_MAX (`zero_scale_explained`). Prints one line a check and `ergo-quant-verify: OK`; any failure prints
FAIL lines and exits 1. `--self-test` runs the zero-scale rule on synthetic input blocks, per type, and the file checks on a synthetic set
(no real file): its good copy passes, and each mutant of it goes red — a Q3_K stack the rules expect as IQ1_S, a Q3_K block with a NaN
scale, a Q3_K zero scale over a large weight, an embedding left as the input holds it where the file type moves it, and Q3_K's scale read
where the I-quants keep theirs.
"""
import os, re, struct, sys, math, glob, io, contextlib, tempfile

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 11: ("Q3_K", 256, 110), 16: ("IQ2_XXS", 256, 66), 19: ("IQ1_S", 256, 50), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17)}
NAMES = {name for name, _, _ in TYPES.values()}
# Where a block's f16 `d` sits among its bytes (crates/gguf/src/quant.rs, the `dequant_*` ports' block geometry): first in the I-quants'
# blocks, last in Q3_K's (`block_q3_K`: hmask[32] @0, qs[64] @32, scales[12] @96, d @108 of 110).
D_AT = {"IQ2_XXS": 0, "IQ1_S": 0, "Q3_K": 108}

# ---- the zero-scale rule (round ergo8bfix) --------------------------------------------------------------------------------
# A block's f16 `d` is 0 once the quantizer's value for it is at or under 2^-25: `f32_to_f16_bits` rounds to nearest even, and 2^-25, half
# the smallest subnormal 2^-24, ties to even (crates/gguf/src/quant.rs). What a block then reconstructs, per unit of `d`, is the format's:
#   IQ2_XXS  d = max_scale / 31 (iq_quant.rs `iq2_xxs_finish`); a value d * (0.5 + s) * 0.25 * grid with s <= 15 and grid <= 43
#            (`dequant_iq2_xxs`): at most (0.5 + 15) * 0.25 * 43 = 166.625 d.
#   IQ1_S   d = max_scale / 15 * 1.125 (`iq1_s_finish`); a value d * (2 s + 1) * (grid + delta) with s <= 7 and |grid + delta| <= 1.125:
#            at most 15 * 1.125 = 16.875 d.
#   Q3_K    d = the importance-weighted least-squares scale of the 16 sub-block scales, each the same fit over 16 weights (`q3k_block`
#            under an importance, kquant.rs: `make_qx_quants(4, ..)` a sub-block, `make_qx_quants(32, ..)` the block); a value d * s * q
#            with s the 6-bit scale code less 32, -32 <= s <= 31, and -4 <= q <= 3 (`dequant_q3_k`): at most 32 * 4 = 128 d.
# CAP * 2^-25 is so the largest weight a block can hold under a zero scale [derived]: IQ2_XXS 4.966e-6, IQ1_S 5.029e-7, Q3_K 3.815e-6.
# It is the format's capacity, not the threshold the quantizer applies: a 32-value sub-block's scale is an importance-weighted least-squares fit
# (`weights`; `iq2_sums`: scale = sumqx / sumq2; IQ1_S `iq1_s_sub`), and `d` is the largest of the block's eight, stored with no floor.
# [measured 2026-12-06, whole stacks of the 1.8 bpw set read without sampling] blk.1's up stack (IQ2_XXS): 2,568,264 zero-scale blocks
# of 33,554,432 (7.654 %). Their largest weight is at or under the capacity in 2,510,040 (97.7 %; the largest E8M0 byte over them runs
# 100..108) and reaches 6 * 2^(108 - 127) = 1.1444e-5, 2.305 x the capacity, in 58,224. The IQ1_S up stacks (blk.32, 40, 50, 63) reach
# 4 * 2^(105 - 127) = 9.5367e-7, 1.896 x (blk.40: 3,160 of its 147,808). In 90 % of blk.1's blocks past the capacity the largest weight
# lies on a column whose importance is under a tenth of the block's largest: the fit leaves it under-reconstructed. (The earlier rule
# read the largest E8M0 byte alone, which presumes the block's largest nibble is 6: that was 97.7 % of the gap it measured.)
# [provisional — backlog] ZERO_W_MAX is that measured frontier per type, not a bound: the importance a column carries is free to make
# the fit leave a larger weight out. A block past it is refused and counted. Q3_K's is its capacity [derived], and the mixed set holds none
# past it on its up stacks [measured 2026-12-06, the whole stacks of up 9, 12, 20 and 31]: 916, 5,649, 62,782 and 196,345 zero-scale blocks
# (0.003 % to 0.585 %), the largest weight under them at most 3.8147e-6, 1.000 x the capacity. The dead-column class below is on the Q3_K
# downs too [measured, the whole stacks of down 9, 10, 20, 29 and 30]: blk.9's holds 1 block (expert 88) and blk.10's 2 (expert 133), each
# a 0.125 weight on an exactly-dead column beside live weights up to 7.8e-3 (under an eighth of it: level 0 in `make_qx_quants`, so the
# fit's sums are 0 [derived]); the other three hold none.
# A second class, which no floor explains, sits on the IQ1_S down stacks: blk.62's down holds 611 zero-scale blocks over weights up to
# 0.25 (experts 29, 58 and 119; expert 58 had one calibration pick and 4,018 of its 4,096 columns of importance exactly 0). In every one
# the columns of importance > 0 carry exactly-zero MXFP4 weights, so `iq1_s_sub`'s sums are 0, its scale 0 and the block's `d` 0; the
# large weights lie on the dead columns. The rule refuses them. The spot check's sample of 2,001 blocks a stack meets one with
# probability 3.6 % [derived: 611 / 16,744]: a green line is not a census.
# The capacity per unit of `d`: the largest weight a block reconstructs, so CAP * 2^-25 the largest under a zero scale.
CAP = {"IQ2_XXS": (0.5 + 15) * 0.25 * 43, "IQ1_S": 15 * 1.125, "Q3_K": 32 * 4}
# PIN(2026-12-06): the measured frontier of the 1.8 bpw set (round ergo8bfix, out/logs/zero-frontier-*.log) [provisional — backlog];
# Q3_K's the capacity [derived], which the mixed set's up stacks do not pass (above).
ZERO_W_MAX = {"IQ2_XXS": 6 * 2.0 ** (108 - 127), "IQ1_S": 4 * 2.0 ** (105 - 127), "Q3_K": 128 * 2.0 ** -25}

# The magnitude an FP4 code (a nibble's low three bits) stands for: E2M1.
E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def nibbles(inp):
    """The 128 nibble bytes of `inp` (the 136 bytes of eight MXFP4 blocks): a byte's low nibble is one value, its high nibble another."""
    return [b for k in range(8) for b in inp[17 * k + 1:17 * k + 17]]


def largest_weight(inp):
    """The largest |weight| under `inp`: each sub-block's largest FP4 magnitude times its E8M0 scale 2^(e - 127)."""
    assert len(inp) == 136
    most = 0.0
    for k in range(8):
        code = max(max(b & 7, (b >> 4) & 7) for b in inp[17 * k + 1:17 * k + 17])
        most = max(most, E2M1[code] * 2.0 ** (inp[17 * k] - 127))
    return most


def zero_scale_explained(inp, ty):
    """inp: the 136 bytes of the eight MXFP4 blocks under one 256-weight block whose scale is 0; ty: the block's type's name. True when
    every input value is +-0, or the block's largest weight is at most ZERO_W_MAX[ty]."""
    assert len(inp) == 136
    if all((b & 7) == 0 and ((b >> 4) & 7) == 0 for b in nibbles(inp)):
        return True  # every input value is +-0
    return largest_weight(inp) <= ZERO_W_MAX[ty]


def block(byte, code):
    """Eight MXFP4 blocks of E8M0 byte `byte` whose every nibble has the magnitude code `code` (0..7): weights E2M1[code] * 2^(byte - 127)."""
    return bytes([byte] + [code] * 16) * 8


# ---- the file checks ---------------------------------------------------------------------------------------------------------
# A routed stack: `blk.N.ffn_up_exps.weight` or `blk.N.ffn_down_exps.weight` (layer N; the second group names its kind).
ROUTED = re.compile(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight$")
# The stacks the spot check always reads when the set holds them: the four this script read from its first version.
FIXED_SPOTS = ("blk.1.ffn_up_exps.weight", "blk.31.ffn_down_exps.weight", "blk.40.ffn_up_exps.weight", "blk.62.ffn_down_exps.weight")

# `tensor_allows_quantization` as the tool's `resolve` reads it for a set of `ergo` (crates/quantize/src/resolve.rs `allows_quantization`:
# its arch-free checks; of its architecture rows only ernie5_5 has any). A tensor one of these lines names is never quantized: it keeps its
# input type, whatever a rule says. A copy, because this script reads nothing of bloomery's: a line added there and not here shows as a
# type this script expects and the file does not hold.
KEPT_NAMES = ("position_embd.weight", "token_types.weight")
KEPT_PREFIXES = ("a.conv1d.", "a.gen.wav.")
KEPT_FRAGMENTS = (
    "_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight", "engram_gate.weight", "engram_q.weight", "engram_k.weight",
    "altup", "laurel", "per_layer_model_proj", "ssm_conv1d", "shortconv.conv.weight", "conv2d_spatial.weight", "conv_dw",
    "indexer.k_proj.weight", "indexer.q_proj.weight", "time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight",
    "time_mix_w2.weight", "time_mix_v0.weight", "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_a0.weight", "time_mix_a1.weight",
    "time_mix_a2.weight", "time_mix_g1.weight", "time_mix_g2.weight", "time_mix_decay_w1.weight", "time_mix_decay_w2.weight",
    "time_mix_lerp_fused.weight", "attn_rel_b.weight", ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_", ".rel_pos",
    ".patch_embd", ".patch_merger", "a.rvq.codebook", "mm.a.code_embd",
)


def allows_quantization(name, dims):
    """`n_dims` past the trailing 1s under two, a name that does not end in `weight`, or one of the kept lines: never quantized."""
    n_dims = max([i + 1 for i, d in enumerate(dims) if d != 1] + [1])
    if n_dims < 2 or not name.endswith("weight"):
        return False
    return not (any(f in name for f in KEPT_FRAGMENTS) or name.startswith(KEPT_PREFIXES) or name in KEPT_NAMES)


def rules_type(lines, name):
    """The type the rules file gives `name`: the first rule whose pattern is found in its lowercased name (llama-quantize's order), None if
    no rule is."""
    lower = name.lower()
    for pat, ty in lines:
        if re.search(pat, lower):
            return ty.upper()
    return None


def expected_type(name, dims, tyi, lines, ftype):
    """The type the tool's plan gives a tensor and the clause that says so (a failure line reads `<name>: <held>, <clause>`):
    crates/quantize/src/resolve.rs `resolve`, then plan.rs `decide`. A tensor quantization never allows keeps its input type; any other
    takes the first rule found in its name, and with none the file type — `type_impl` leaves every category at Q8_0 under the Q8_0 file
    type. A resolved type equal to the input's is a copy: the same type either way."""
    if not allows_quantization(name, dims):
        return TYPES[tyi][0], f"never quantized: the input's {TYPES[tyi][0]}"
    rule = rules_type(lines, name)
    if rule is not None:
        return rule, f"the rules file says {rule}"
    return ftype, f"the file type says {ftype}"


def spot_stacks(stacks):
    """The routed stacks the spot check reads, in order: the fixed four the set holds, then the lowest and the highest layer of every
    (type, up or down) they leave uncovered. `stacks`: name -> (type, up or down)."""
    layers = {}
    for name, key in stacks.items():
        layers.setdefault(key, []).append(int(ROUTED.match(name).group(1)))
    sample = [n for n in FIXED_SPOTS if n in stacks]
    covered = {stacks[n] for n in sample}
    for key in sorted(layers):
        if key not in covered:
            for layer in sorted({min(layers[key]), max(layers[key])}):
                sample.append(f"blk.{layer}.ffn_{key[1]}_exps.weight")
    return sample


def read_rules(path):
    """The rules of a file as the tool reads it (crates/quantize/src/rules.rs `Rules::parse`): whitespace-separated `regex=type` tokens,
    each split at its first `=`, the type upper-cased. A token that is not one ends this script by name."""
    with open(path) as f:
        text = f.read()
    lines = []
    for i, token in enumerate(text.split()):
        pat, eq, ty = token.partition("=")
        if not eq or not pat or not ty:
            sys.exit(f"ergo-quant-verify: rules token {i + 1} {token!r} is not regex=type ({path})")
        lines.append((pat, ty.upper()))
    return lines


SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rd(f, fmt):
    n = struct.calcsize("<" + fmt)
    b = f.read(n)
    if len(b) != n:
        raise EOFError
    return struct.unpack("<" + fmt, b)


def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode()


def skip_value(f, t):
    if t in SCALAR:
        f.read(SCALAR[t])
    elif t == 8:
        rstr(f)
    elif t == 9:
        (et,) = rd(f, "I")
        (n,) = rd(f, "Q")
        for _ in range(n):
            skip_value(f, et)
    else:
        raise ValueError(f"kv type {t}")


def header(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", path
        ver, nt, nkv = rd(f, "IQQ")
        align = 32
        for _ in range(nkv):
            k = rstr(f)
            (t,) = rd(f, "I")
            if k == "general.alignment" and t == 4:
                (align,) = rd(f, "I")
            else:
                skip_value(f, t)
        ts = []
        for _ in range(nt):
            name = rstr(f)
            (nd,) = rd(f, "I")
            dims = rd(f, "Q" * nd)
            ty, off = rd(f, "IQ")
            ts.append((name, tuple(dims), ty, off))
        end = f.tell()
    data = (end + align - 1) // align * align
    return ts, data, align


def nbytes(dims, ty):
    name, bs, ts = TYPES[ty]
    n = 1
    for d in dims:
        n *= d
    assert n % bs == 0, (dims, name)
    return n // bs * ts


def shards(first):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    assert m, first
    return [f"{m.group(1)}-{i:05}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def spot(name, po, at, nb, ty, pin, ati, tyi):
    """The payload spot check of one stack: `n_s` blocks of it a stride apart — the f16 `d` finite; a zero `d` explained under the eight MXFP4
    input blocks; the first eight bytes of the rest not one value over half the sample. Prints its line; None when the stack passes, else why."""
    tname, bs, ts = TYPES[ty]
    d_at = D_AT[tname]
    blocks = nb // ts
    stride = max(1, blocks // 2000)
    zero = unexplained = nonfin = 0
    seen = set()
    with open(po, "rb") as f, open(pin, "rb") as fi:
        assert TYPES[tyi][0] == "MXFP4", (name, TYPES[tyi])
        for b in range(0, blocks, stride):
            f.seek(at + b * ts)
            blk = f.read(ts)
            if len(blk) != ts:
                raise EOFError(f"{name}: block {b} of {po}")
            (d,) = struct.unpack("<e", blk[d_at:d_at + 2])
            if not math.isfinite(d):
                nonfin += 1
            if d == 0:
                zero += 1
                fi.seek(ati + b * 8 * 17)  # eight MXFP4 blocks of 32 under one 256-weight block
                if not zero_scale_explained(fi.read(136), tname):
                    unexplained += 1
            seen.add((blk[:d_at] + blk[d_at + 2:])[:8])
    n_s = len(range(0, blocks, stride))
    ok = nonfin == 0 and unexplained == 0 and len(seen) > n_s // 2
    where = "" if d_at == 0 else f" (d at byte {d_at})"
    print(f"spot {name} {tname}{where}: {n_s} blocks, scale non-finite {nonfin}, zero {zero} (a largest weight past ZERO_W_MAX {ZERO_W_MAX[tname]:.3e}: {unexplained}), distinct payload heads {len(seen)} -> {'ok' if ok else 'FAIL'}")
    return None if ok else f"scale non-finite {nonfin}, a zero scale over a largest weight past ZERO_W_MAX {unexplained}, distinct {len(seen)}"


def verify(first_in, out, lines, ftype):
    """The checks over an output set: one line a check, the failures as a list (empty: the set passes)."""
    ins = shards(first_in)
    outs = sorted(glob.glob(os.path.join(out, "*-of-*.gguf")))
    bad = []
    if len(outs) != len(ins):
        bad.append(f"{len(outs)} output shards for {len(ins)} input shards: {outs}")
    counts, total = {}, 0
    stacks = {}  # a routed stack: name -> where its bytes are (the spot check's arguments)
    for i, (pi, po) in enumerate(zip(ins, outs)):
        ti, data_i, _ = header(pi)
        to, data, _ = header(po)
        if [(n, d) for n, d, _, _ in ti] != [(n, d) for n, d, _, _ in to]:
            bad.append(f"shard {i + 1}: tensor names or dims differ from the input's")
            continue
        pos = 0
        for (n, d, ty, off), (_, _, tyi, off_i) in zip(to, ti):
            if ty not in TYPES or tyi not in TYPES:
                bad.append(f"{n}: type id {ty} in the output, {tyi} in the input; this script reads {sorted(NAMES)}")
                break  # the bytes past a type it cannot size cannot be laid out
            nm = TYPES[ty][0]
            want, clause = expected_type(n, d, tyi, lines, ftype)
            if want not in NAMES:
                bad.append(f"{n}: {clause}, not a type this script reads")
                break
            if nm != want:
                bad.append(f"{n}: {nm}, {clause}")
            if off != pos:
                bad.append(f"{n}: offset {off}, expected {pos}")
            pos = off + nbytes(d, ty)
            pos = (pos + 31) // 32 * 32
            routed = ROUTED.match(n) is not None
            counts[(nm, routed)] = counts.get((nm, routed), 0) + 1
            if routed:
                stacks[n] = (po, data + off, nbytes(d, ty), ty, pi, data_i + off_i, tyi)
        size = os.path.getsize(po)
        last = to[-1]
        end = data + last[3] + nbytes(last[1], last[2])
        if size < end or size - end >= 32:
            bad.append(f"shard {i + 1}: file {size} B, last tensor ends at {end}")
        total += size
    kinds = {n: (TYPES[v[3]][0], ROUTED.match(n).group(2)) for n, v in stacks.items()}
    for n in spot_stacks(kinds):
        failed = spot(n, *stacks[n])
        if failed:
            bad.append(f"spot {n}: {failed}")
    for (nm, routed), c in sorted(counts.items()):
        print(f"tensors {nm}{' (routed stacks)' if routed else ''}: {c}")
    print(f"output {len(outs)} shards, {total} bytes ({total / 1e9:.2f} GB)")
    return bad


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: ergo-quant-verify.py IN_FIRST_SHARD OUT_DIR RULES [FTYPE]")
    first_in, out, rules = sys.argv[1:4]
    ftype = sys.argv[4].upper() if len(sys.argv) > 4 else "Q8_0"
    if ftype != "Q8_0":
        sys.exit(f"ergo-quant-verify: file type {sys.argv[4]}: this script reads the trunk of a Q8_0 file type alone (the runner's word); the standard logic of another is the tool's, not ported here")
    bad = verify(first_in, out, read_rules(rules), ftype)
    if bad:
        for b in bad:
            print("FAIL", b)
        sys.exit(1)
    print("ergo-quant-verify: OK (a spot check of 2,001 blocks a stack, not a census)")


# ---- the self-test -----------------------------------------------------------------------------------------------------------
def gguf(tensors):
    """The bytes of a one-shard GGUF v3 holding `tensors` (name, dims, type id, payload): no metadata, every tensor's start a multiple of 32,
    as the tool writes."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0)
    body = b""
    for name, dims, ty, payload in tensors:
        body += bytes(-len(body) % 32)
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        head += struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", ty, len(body))
        body += payload
    return head + bytes(-len(head) % 32) + body


def out_block(ty, k, d=1.0):
    """Block `k` of a written stack of type `ty` under a finite scale `d`, its first bytes unlike any other block's. A Q3_K block opens with
    00 7e, an f16 NaN where the I-quants keep their scale: a reader of Q3_K's `d` at byte 0 refuses it."""
    n = TYPES[ty][2] - 2
    if ty == 11:
        return bytes([0x00, 0x7e] + [(7 * k + i) & 0xff for i in range(n - 2)]) + struct.pack("<e", d)
    return struct.pack("<e", d) + bytes([(13 * k + i) & 0xff for i in range(n)])


def synthetic(dir_):
    """Under `dir_`, a bootstrap set (`in/`) and the means to write the set a rules file of the mixed set's shape makes of it: a 1-D norm, a
    Q8_0 matrix, an F32 embedding two rows wide and seven routed stacks of [256, 2, 2] — blk.1 up and down, blk.9 up and down, blk.31 down,
    blk.40 up and blk.62 down — in one shard each. Returns the input's first shard, the rules file's path, and `write_out(name, patch,
    emb)`, which writes the output set `dir_/name` (the norm and the matrix as the input holds them, `emb` the embedding, every stack four
    blocks of its rules' type, `patch(name, blocks)` replacing a stack's blocks) and returns its directory."""
    stacks = ("blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight", "blk.9.ffn_up_exps.weight", "blk.9.ffn_down_exps.weight",
              "blk.31.ffn_down_exps.weight", "blk.40.ffn_up_exps.weight", "blk.62.ffn_down_exps.weight")
    types = {n: {"1": 16, "9": 11}.get(n.split(".")[1], 19) for n in stacks}  # the rules' types: IQ2_XXS, Q3_K, IQ1_S
    norm = ("blk.1.ffn_norm.weight", (8,), 0, bytes(range(32)))
    q8 = ("blk.1.attn_qkv.weight", (32, 2), 8, bytes(range(68)))
    emb_f32 = ("token_embd.weight", (32, 2), 0, bytes(range(256)))
    emb_q8 = ("token_embd.weight", (32, 2), 8, bytes(range(68)))
    mx = block(116, 7) * 4  # four 256-weight blocks whose largest weight is 2.9e-3
    with open(f"{dir_}/rules.txt", "w") as f:
        f.write("blk\\.1\\.ffn_(up|down)_exps\\.weight$=iq2_xxs\nblk\\.9\\.ffn_(up|down)_exps\\.weight$=q3_k\nffn_(up|down)_exps\\.weight$=iq1_s\n")
    os.mkdir(f"{dir_}/in")
    with open(f"{dir_}/in/Set-00001-of-00001.gguf", "wb") as f:
        f.write(gguf([norm, q8, emb_f32] + [(n, (256, 2, 2), 39, mx) for n in stacks]))

    def write_out(name, patch=None, emb=emb_q8):
        ts = [norm, q8, emb]
        for n in stacks:
            blocks = [out_block(types[n], k) for k in range(4)]
            ts.append((n, (256, 2, 2), types[n], b"".join(patch(n, blocks) if patch else blocks)))
        os.mkdir(f"{dir_}/{name}")
        with open(f"{dir_}/{name}/Set-00001-of-00001.gguf", "wb") as f:
            f.write(gguf(ts))
        return f"{dir_}/{name}"
    return f"{dir_}/in/Set-00001-of-00001.gguf", f"{dir_}/rules.txt", write_out


def self_test():
    x, s, q = "IQ2_XXS", "IQ1_S", "Q3_K"
    zeros = bytes([127] + [0x00] * 16) * 8
    cases = [
        (x, "all +-0 input at a large scale byte", zeros, True),
        (s, "all +-0 input at a large scale byte", zeros, True),
        (q, "all +-0 input at a large scale byte", zeros, True),
        (x, "large input (E8M0 116, 2.9e-3)", block(116, 7), False),
        (s, "large input (E8M0 116, 2.9e-3)", block(116, 7), False),
        (q, "large input (E8M0 116, 2.9e-3)", block(116, 7), False),
        (x, "under the capacity (E8M0 106, 2.9e-6)", block(106, 7), True),
        (s, "under the capacity (E8M0 103, 3.6e-7)", block(103, 7), True),
        (q, "under the capacity (E8M0 106, 2.9e-6)", block(106, 7), True),
        (x, "past the capacity, under the frontier (E8M0 107, 5.7e-6)", block(107, 7), True),
        (s, "past the capacity, under the frontier (E8M0 105, 7.2e-7)", block(105, 5), True),
        (q, "at the capacity (E8M0 108, nibble 4, 3.8e-6)", block(108, 4), True),
        (x, "at the frontier (E8M0 108, 1.1e-5)", block(108, 7), True),
        (s, "at the frontier (E8M0 105, 9.5e-7)", block(105, 6), True),
        (q, "one level over the capacity (E8M0 108, nibble 5, 5.7e-6)", block(108, 5), False),
        (x, "one level over the frontier (E8M0 109, 1.5e-5)", block(109, 6), False),
        (s, "one level over the frontier (E8M0 105, 1.4e-6)", block(105, 7), False),
        (x, "a byte over any byte rule, a small nibble (E8M0 110, 3.8e-6)", block(110, 1), True),
        (s, "a byte over any byte rule, a small nibble (E8M0 106, 4.8e-7)", block(106, 2), True),
        (q, "a byte over any byte rule, a small nibble (E8M0 110, 3.8e-6)", block(110, 1), True),
        (x, "E8M0 105, 1.4e-6 under IQ2_XXS", block(105, 7), True),
        (s, "E8M0 105, 1.4e-6 under IQ1_S", block(105, 7), False),
        (q, "E8M0 107, 5.7e-6 under Q3_K", block(107, 7), False),
    ]
    print("limits: " + ", ".join(f"{t} {v:.4e} = {v / (CAP[t] * 2.0 ** -25):.3f} x the capacity {CAP[t] * 2.0 ** -25:.4e}" for t, v in ZERO_W_MAX.items()))
    bad = 0
    for ty, n, b, want in cases:
        got = zero_scale_explained(b, ty)
        print(f"self-test {ty} {n}: largest {largest_weight(b):.3e} -> {got} {'ok' if got == want else 'FAIL (want %s)' % want}")
        bad += got != want
    # The file checks on a synthetic set: the good copy passes and each mutant goes red.
    with tempfile.TemporaryDirectory() as dir_:
        first_in, rules, write_out = synthetic(dir_)
        lines = read_rules(rules)

        def run(label, out, rule_lines, want_red):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                found = verify(first_in, out, rule_lines, "Q8_0")
            ok = bool(found) == want_red
            shown = found[0] if found else buf.getvalue().strip().splitlines()[-1]
            print(f"self-test file {label}: {'red as wanted' if ok and want_red else 'ok' if ok else 'FAIL'}: {shown}")
            return ok

        def scale_set(name, at, d_bytes):
            """A patch setting block `at` of the stack `name` to the scale bytes `d_bytes` (a Q3_K block's: its last two)."""
            def patch(n, blocks):
                return blocks[:at] + [blocks[at][:108] + d_bytes] + blocks[at + 1:] if n == name else blocks
            return patch
        no_q3k = [ln for ln in lines if ln[1] != "Q3_K"]
        for label, out, rule_lines, want_red in [
            ("the good set", write_out("good"), lines, False),
            ("a Q3_K stack the rules expect as IQ1_S", write_out("m1"), no_q3k, True),
            ("a Q3_K block with a NaN d", write_out("m2", patch=scale_set("blk.9.ffn_up_exps.weight", 1, b"\x00\x7e")), lines, True),
            ("a Q3_K zero d over a large weight", write_out("m3", patch=scale_set("blk.9.ffn_down_exps.weight", 2, b"\x00\x00")), lines, True),
            ("an embedding left F32 where the file type says Q8_0", write_out("m4", emb=("token_embd.weight", (32, 2), 0, bytes(range(256)))), lines, True),
        ]:
            bad += not run(label, out, rule_lines, want_red)
        saved = D_AT["Q3_K"]
        D_AT["Q3_K"] = 0  # the mutant: Q3_K's d read where the I-quants keep theirs
        bad += not run("Q3_K's d read at byte 0", write_out("m5"), lines, True)
        D_AT["Q3_K"] = saved
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    main()
