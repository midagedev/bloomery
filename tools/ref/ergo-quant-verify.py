#!/usr/bin/env python3
"""ergo-quant-verify.py IN_FIRST_SHARD OUT_DIR RULES — an independent read of Amazon Ergo's 1.8 bpw set (tools/ref/ergo-quant.sh verify).

Parses every GGUF header by itself (nothing of bloomery's): per output shard the tensor names and dims equal the input shard's; each
type is the rules' (blk.N.ffn_up_exps IQ2_XXS for N 1..31, ffn_down_exps for N 1..30, every other routed stack IQ1_S, every other tensor
the input's); offsets are aligned and contiguous with the type's byte size; the last tensor ends where the file ends; and a payload spot
check reads a sample of blocks of four stacks (the f16 scale of a block finite, the bytes not constant, and a zero scale only where it is
explained: the MXFP4 input under that block is all +-0 or its largest weight is at most the type's ZERO_W_MAX, `zero_scale_explained`).
Prints one line a check and `ergo-quant-verify: OK`; any failure prints FAIL lines and exits 1. `--self-test` runs the zero-scale rule on
synthetic input blocks, per type (no file).
"""
import os, re, struct, sys, math, glob

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 16: ("IQ2_XXS", 256, 66), 19: ("IQ1_S", 256, 50), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17)}

# ---- the zero-scale rule (round ergo8bfix) --------------------------------------------------------------------------------
# A block's f16 `d` is 0 once the quantizer's value for it is at or under 2^-25: `f32_to_f16_bits` rounds to nearest even, and 2^-25, half
# the smallest subnormal 2^-24, ties to even (crates/gguf/src/quant.rs). What a block then reconstructs, per unit of `d`, is the format's:
#   IQ2_XXS  d = max_scale / 31 (iq_quant.rs `iq2_xxs_finish`); a value d * (0.5 + s) * 0.25 * grid with s <= 15 and grid <= 43
#            (`dequant_iq2_xxs`): at most (0.5 + 15) * 0.25 * 43 = 166.625 d.
#   IQ1_S   d = max_scale / 15 * 1.125 (`iq1_s_finish`); a value d * (2 s + 1) * (grid + delta) with s <= 7 and |grid + delta| <= 1.125:
#            at most 15 * 1.125 = 16.875 d.
# CAP * 2^-25 is so the largest weight a block can hold under a zero scale [derived]: IQ2_XXS 4.966e-6, IQ1_S 5.029e-7. It is the
# format's capacity, not the threshold the quantizer applies: a 32-value sub-block's scale is an importance-weighted least-squares fit
# (`weights`; `iq2_sums`: scale = sumqx / sumq2; IQ1_S `iq1_s_sub`), and `d` is the largest of the block's eight, stored with no floor.
# [measured 2026-12-06, whole stacks of the 1.8 bpw set read without sampling] blk.1's up stack (IQ2_XXS): 2,568,264 zero-scale blocks
# of 33,554,432 (7.654 %). Their largest weight is at or under the capacity in 2,510,040 (97.7 %; the largest E8M0 byte over them runs
# 100..108) and reaches 6 * 2^(108 - 127) = 1.1444e-5, 2.305 x the capacity, in 58,224. The IQ1_S up stacks (blk.32, 40, 50, 63) reach
# 4 * 2^(105 - 127) = 9.5367e-7, 1.896 x (blk.40: 3,160 of its 147,808). In 90 % of blk.1's blocks past the capacity the largest weight
# lies on a column whose importance is under a tenth of the block's largest: the fit leaves it under-reconstructed. (The earlier rule
# read the largest E8M0 byte alone, which presumes the block's largest nibble is 6: that was 97.7 % of the gap it measured.)
# [provisional — backlog] ZERO_W_MAX is that measured frontier per type, not a bound: the importance a column carries is free to make
# the fit leave a larger weight out. A block past it is refused and counted.
# A second class, which no floor explains, sits on the IQ1_S down stacks: blk.62's down holds 611 zero-scale blocks over weights up to
# 0.25 (experts 29, 58 and 119; expert 58 had one calibration pick and 4,018 of its 4,096 columns of importance exactly 0). In every one
# the columns of importance > 0 carry exactly-zero MXFP4 weights, so `iq1_s_sub`'s sums are 0, its scale 0 and the block's `d` 0; the
# large weights lie on the dead columns. The rule refuses them. The spot check's sample of 2,001 blocks a stack meets one with
# probability 3.6 % [derived: 611 / 16,744]: a green line is not a census.
# The capacity per unit of `d`: the largest weight a block reconstructs, so CAP * 2^-25 the largest under a zero scale.
CAP = {"IQ2_XXS": (0.5 + 15) * 0.25 * 43, "IQ1_S": 15 * 1.125}
# PIN(2026-12-06): the measured frontier of the 1.8 bpw set (round ergo8bfix, out/logs/zero-frontier-*.log) [provisional — backlog].
ZERO_W_MAX = {"IQ2_XXS": 6 * 2.0 ** (108 - 127), "IQ1_S": 4 * 2.0 ** (105 - 127)}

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


def self_test():
    x, s = "IQ2_XXS", "IQ1_S"
    zeros = bytes([127] + [0x00] * 16) * 8
    cases = [
        (x, "all +-0 input at a large scale byte", zeros, True),
        (s, "all +-0 input at a large scale byte", zeros, True),
        (x, "large input (E8M0 116, 2.9e-3)", block(116, 7), False),
        (s, "large input (E8M0 116, 2.9e-3)", block(116, 7), False),
        (x, "under the capacity (E8M0 106, 2.9e-6)", block(106, 7), True),
        (s, "under the capacity (E8M0 103, 3.6e-7)", block(103, 7), True),
        (x, "past the capacity, under the frontier (E8M0 107, 5.7e-6)", block(107, 7), True),
        (s, "past the capacity, under the frontier (E8M0 105, 7.2e-7)", block(105, 5), True),
        (x, "at the frontier (E8M0 108, 1.1e-5)", block(108, 7), True),
        (s, "at the frontier (E8M0 105, 9.5e-7)", block(105, 6), True),
        (x, "one level over the frontier (E8M0 109, 1.5e-5)", block(109, 6), False),
        (s, "one level over the frontier (E8M0 105, 1.4e-6)", block(105, 7), False),
        (x, "a byte over any byte rule, a small nibble (E8M0 110, 3.8e-6)", block(110, 1), True),
        (s, "a byte over any byte rule, a small nibble (E8M0 106, 4.8e-7)", block(106, 2), True),
        (x, "E8M0 105, 1.4e-6 under IQ2_XXS", block(105, 7), True),
        (s, "E8M0 105, 1.4e-6 under IQ1_S", block(105, 7), False),
    ]
    print("limits: " + ", ".join(f"{t} {v:.4e} = {v / (CAP[t] * 2.0 ** -25):.3f} x the capacity {CAP[t] * 2.0 ** -25:.4e}" for t, v in ZERO_W_MAX.items()))
    bad = 0
    for ty, n, b, want in cases:
        got = zero_scale_explained(b, ty)
        print(f"self-test {ty} {n}: largest {largest_weight(b):.3e} -> {got} {'ok' if got == want else 'FAIL (want %s)' % want}")
        bad += got != want
    sys.exit(1 if bad else 0)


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
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def want_iq(name):
    m = re.match(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight$", name)
    if not m:
        return None
    n, k = int(m.group(1)), m.group(2)
    return "IQ2_XXS" if (k == "up" and 1 <= n <= 31) or (k == "down" and 1 <= n <= 30) else "IQ1_S"


def rules_type(lines, name):
    """The type the rules file gives `name`: the first line whose pattern is found in it (llama-quantize's order), None if no line is."""
    for pat, ty in lines:
        if re.search(pat, name):
            return ty.upper()
    return None


def main():
    first_in, out, rules = sys.argv[1:4]
    with open(rules) as f:
        rule_lines = [ln.rstrip("\n").rsplit("=", 1) for ln in f if "=" in ln and not ln.startswith("#")]
    ins = shards(first_in)
    outs = sorted(glob.glob(os.path.join(out, "*-of-*.gguf")))
    bad = []
    if len(outs) != len(ins):
        bad.append(f"{len(outs)} output shards for {len(ins)} input shards: {outs}")
    counts, total = {}, 0
    spots = []
    for i, (pi, po) in enumerate(zip(ins, outs)):
        ti, data_i, _ = header(pi)
        to, data, _ = header(po)
        if [(n, d) for n, d, _, _ in ti] != [(n, d) for n, d, _, _ in to]:
            bad.append(f"shard {i + 1}: tensor names or dims differ from the input's")
            continue
        pos = 0
        for (n, d, ty, off), (_, _, tyi, off_i) in zip(to, ti):
            nm = TYPES[ty][0]
            w = want_iq(n)
            if w is not None and nm != w:
                bad.append(f"{n}: {nm}, rules say {w}")
            if rules_type(rule_lines, n) != w:
                bad.append(f"{n}: the rules file {rules} gives {rules_type(rule_lines, n)}, this script's table {w}")
            if w is None and ty != tyi:
                bad.append(f"{n}: {nm}, input {TYPES[tyi][0]}")
            if off != pos:
                bad.append(f"{n}: offset {off}, expected {pos}")
            pos = off + nbytes(d, ty)
            pos = (pos + 31) // 32 * 32
            counts[(nm, w is not None)] = counts.get((nm, w is not None), 0) + 1
            if n in ("blk.1.ffn_up_exps.weight", "blk.31.ffn_down_exps.weight", "blk.40.ffn_up_exps.weight", "blk.62.ffn_down_exps.weight"):
                spots.append((po, data + off, nbytes(d, ty), ty, n, pi, data_i + off_i, tyi))
        size = os.path.getsize(po)
        last = to[-1]
        end = data + last[3] + nbytes(last[1], last[2])
        if size < end or size - end >= 32:
            bad.append(f"shard {i + 1}: file {size} B, last tensor ends at {end}")
        total += size
    for po, at, nb, ty, n, pin, ati, tyi in spots:
        name, bs, ts = TYPES[ty]
        blocks = nb // ts
        stride = max(1, blocks // 2000)
        zero = unexplained = nonfin = 0
        seen = set()
        with open(po, "rb") as f, open(pin, "rb") as fi:
            assert TYPES[tyi][0] == "MXFP4", (n, TYPES[tyi])
            for b in range(0, blocks, stride):
                f.seek(at + b * ts)
                blk = f.read(ts)
                (d,) = struct.unpack("<e", blk[:2])
                if not math.isfinite(d):
                    nonfin += 1
                if d == 0:
                    zero += 1
                    fi.seek(ati + b * 8 * 17)  # eight MXFP4 blocks of 32 under one 256-weight block
                    if not zero_scale_explained(fi.read(136), name):
                        unexplained += 1
                seen.add(blk[2:10])
        n_s = len(range(0, blocks, stride))
        ok = nonfin == 0 and unexplained == 0 and len(seen) > n_s // 2
        print(f"spot {n} {name}: {n_s} blocks, scale non-finite {nonfin}, zero {zero} (a largest weight past ZERO_W_MAX {ZERO_W_MAX[name]:.3e}: {unexplained}), distinct payload heads {len(seen)} -> {'ok' if ok else 'FAIL'}")
        if not ok:
            bad.append(f"spot {n}: scale non-finite {nonfin}, a zero scale over a largest weight past ZERO_W_MAX {unexplained}, distinct {len(seen)}")
    for (nm, routed), c in sorted(counts.items()):
        print(f"tensors {nm}{' (routed stacks)' if routed else ''}: {c}")
    print(f"output {len(outs)} shards, {total} bytes ({total / 1e9:.2f} GB)")
    if bad:
        for b in bad:
            print("FAIL", b)
        sys.exit(1)
    print("ergo-quant-verify: OK (a spot check of 2,001 blocks a stack, not a census)")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    main()
