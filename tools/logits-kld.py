#!/usr/bin/env python3
"""logits-kld.py — how far a model file's logits stand from a base file's, from two `generate_metal --logits-dump` files.

A development instrument, not a gate and not a timing runner. Both dumps come from the same teacher-forced ids (the
variant's run takes the ids the base's run wrote with `--ids-out`); a sequence whose ids differ is refused by name.

    generate_metal -m BASE.gguf  --ids prompts.txt --extend-to 512 --ids-out seqs.txt --logits-dump base.dump
    generate_metal -m OTHER.gguf --ids seqs.txt --logits-dump other.dump
    python3 tools/logits-kld.py base.dump other.dump [--labels LABELS]

Per position a dump holds the argmax, the row's log-sum-exp and the top-k (id, logit). One `kld` line prints over every
position (`bucket=all`), once a position bucket (0-128, 128-512, 512+), and the two again for each label of `--labels`:

    kld base=<dump> variant=<dump> [label=<label>] bucket=<b> positions=<n> same_top=<fraction> mean_kld=<v>
        median_kld=<v> p99_kld=<v> max_kld=<v> kld_over_1=<positions> base_top_mass=<v> variant_top_mass=<v>
        variant_mass_outside_base_top=<v> positions_outside=<positions>

`same_top` is the top-1 agreement: the share of positions whose argmax is one id in both dumps. `kld` is KL(variant ‖
base) a position, in nats: the variant's probabilities on its own top-k ids against the base's on the same ids, and the
rest of the vocabulary as one bucket a side (p_rest * log(p_rest / q_rest)). An id of the variant's top-k that the
base's top-k does not hold takes the base's k-th logit, an upper bound of its own, so the KL reads low there: by at
most `variant_mass_outside_base_top`, the variant's mean probability on such ids, times the log of that bound over
the id's own probability (`positions_outside` counts the positions with any such id). `*_top_mass` is the mean
probability a side keeps on its top-k, how much of the distribution the estimate sees. `kld_over_1` counts the positions
above one nat. LABELS is a line `<sequence index><TAB><label>` a sequence (`#` lines skipped).

exit: 0 printed; 64 a usage error; 65 a malformed line, two dumps whose sequences or ids differ, a missing label, a file
that cannot be read.
"""
import math
import sys
from collections import defaultdict

BUCKETS = [(0, 128, "0-128"), (128, 512, "128-512"), (512, 1 << 62, "512+")]


class Refused(Exception):
    """A named refusal: the line, the sequence, the file."""


def read_dump(path):
    """The dump's top-k and its sequences: `{index: (ids, [(position, argmax, log-sum-exp, [(id, logit), ...])])}`."""
    top = None
    seqs = {}
    k = None
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            fields = line.split()
            if line.startswith("# logits-dump "):
                for field in fields:
                    if field.startswith("top="):
                        top = int(field[4:])
            elif line.startswith("seq "):
                if len(fields) != 5 or not fields[2].startswith("n=") or not fields[4].startswith("ids="):
                    raise Refused(f"{path} line {n}: not `seq <k> n=<count> given=<count> ids=<id,id,...>`")
                k = int(fields[1])
                ids = [int(x) for x in fields[4][4:].split(",")]
                if len(ids) != int(fields[2][2:]):
                    raise Refused(f"{path} line {n}: {len(ids)} ids, the line says n={fields[2][2:]}")
                seqs[k] = (ids, [])
            elif line.startswith("pos "):
                if (
                    k is None
                    or len(fields) < 6
                    or not fields[3].startswith("id=")
                    or not fields[4].startswith("lse=")
                    or not fields[5].startswith("top=")
                ):
                    raise Refused(
                        f"{path} line {n}: not `pos <seq> <position> id=<argmax> lse=<v> top=<id>:<logit> <id>:<logit> ...`"
                        " after its seq line"
                    )
                pairs = []
                for word in [fields[5][4:], *fields[6:]]:
                    i, sep, l = word.partition(":")
                    if not sep:
                        raise Refused(f"{path} line {n}: {word!r} is not <id>:<logit>")
                    try:
                        pairs.append((int(i), float(l)))
                    except ValueError as e:
                        raise Refused(f"{path} line {n}: {word!r} is not <id>:<logit> ({e})") from None
                try:
                    seqs[k][1].append((int(fields[2]), int(fields[3][3:]), float(fields[4][4:]), pairs))
                except ValueError as e:
                    raise Refused(f"{path} line {n}: {e}") from None
            elif fields:
                raise Refused(f"{path} line {n}: not a header, a seq line, a pos line or a comment")
    if top is None or not seqs:
        raise Refused(f"{path}: no logits-dump header, or no sequence")
    for k, (ids, positions) in seqs.items():
        if [p for p, _, _, _ in positions] != list(range(len(ids))):
            raise Refused(f"{path} sequence {k}: {len(positions)} positions for {len(ids)} ids")
    return top, seqs


def kl_variant_base(variant, base, top):
    """KL(variant ‖ base) at one position, the variant's probability on the ids of its top-k outside the base's, and
    the two top-k masses."""
    _, _, lse_v, tv = variant
    _, _, lse_b, tb = base
    if len(tv) != top or len(tb) != top:
        raise Refused(f"a position with {len(tv)} and {len(tb)} top ids, a header says {top}")
    q_at = dict(tb)
    q_floor = min(l for _, l in tb)
    (p_sum, q_sum, total, p_outside) = (0.0, 0.0, 0.0, 0.0)
    for i, l in tv:
        p = math.exp(l - lse_v)
        if i in q_at:
            q = math.exp(q_at[i] - lse_b)
        else:
            q = math.exp(q_floor - lse_b)
            p_outside += p
        p_sum += p
        q_sum += q
        if p > 0.0:
            total += p * math.log(p / q)
    p_rest = 1.0 - p_sum
    q_rest = 1.0 - q_sum
    if p_rest > 0.0 and q_rest > 0.0:
        total += p_rest * math.log(p_rest / q_rest)
    return total, p_outside, p_sum, q_sum


def quantile(sorted_values, q):
    """The value at quantile `q` of a sorted list, by the nearest rank."""
    if not sorted_values:
        return float("nan")
    return sorted_values[min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))]


def summarize(base, variant, rows, bucket, label=None):
    """One `kld` line over `rows`, each `(kl, variant mass outside the base's top-k, variant top mass, base top mass,
    same argmax)`."""
    n = len(rows)
    if n == 0:
        return
    kls = sorted(r[0] for r in rows)
    same = sum(1 for r in rows if r[4])
    print(
        f"kld base={base} variant={variant}{' label=' + label if label else ''} bucket={bucket} positions={n} "
        f"same_top={same / n:.6f} mean_kld={sum(kls) / n:.6f} median_kld={quantile(kls, 0.5):.6f} "
        f"p99_kld={quantile(kls, 0.99):.6f} max_kld={kls[-1]:.6f} kld_over_1={sum(1 for v in kls if v > 1.0)} "
        f"base_top_mass={sum(r[3] for r in rows) / n:.6f} variant_top_mass={sum(r[2] for r in rows) / n:.6f} "
        f"variant_mass_outside_base_top={sum(r[1] for r in rows) / n:.6f} "
        f"positions_outside={sum(1 for r in rows if r[1] > 0.0)}"
    )


def read_labels(path):
    """`{sequence index: label}` of a labels file."""
    label_of = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip() and not line.startswith("#"):
                k, sep, label = line.rstrip("\n").partition("\t")
                if not sep or not label or not k.isdigit():
                    raise Refused(f"{path} line {n}: not `<sequence index><TAB><label>`")
                label_of[int(k)] = label
    return label_of


def main(argv):
    args = list(argv[1:])
    label_path = None
    if "--labels" in args:
        i = args.index("--labels")
        label_path = args[i + 1]
        del args[i : i + 2]
    if len(args) != 2 or any(a.startswith("-") for a in args) or (label_path is not None and label_path.startswith("-")):
        print("usage: logits-kld.py BASE.dump VARIANT.dump [--labels LABELS]", file=sys.stderr)
        return 64
    base, variant = args
    try:
        top_b, b = read_dump(base)
        top_v, v = read_dump(variant)
        if top_b != top_v:
            raise Refused(f"{base} holds top={top_b}, {variant} top={top_v}")
        if sorted(b) != sorted(v):
            raise Refused(
                f"{variant} holds sequences {sorted(v)[:8]}, {base} {sorted(b)[:8]}: "
                "run the variant on the ids the base's run wrote with --ids-out"
            )
        label_of = read_labels(label_path) if label_path is not None else None
        if label_of is not None:
            for k in b:
                if k not in label_of:
                    raise Refused(f"{label_path}: no label for sequence {k}")
        rows = defaultdict(list)  # (bucket, label) -> rows
        for k in sorted(b):
            ids_b, pos_b = b[k]
            ids_v, pos_v = v[k]
            if ids_b != ids_v:
                raise Refused(f"sequence {k}: {len(ids_b)} ids in {base}, {len(ids_v)} in {variant}")
            label = None if label_of is None else label_of[k]
            for pb, pv in zip(pos_b, pos_v):
                if pb[0] != pv[0]:
                    raise Refused(f"sequence {k}: position {pb[0]} in {base} against {pv[0]} in {variant}")
                value, p_outside, p_mass, q_mass = kl_variant_base(pv, pb, top_b)
                row = (value, p_outside, p_mass, q_mass, pb[1] == pv[1])
                bucket = next(tag for lo, hi, tag in BUCKETS if lo <= pb[0] < hi)
                # every position goes over all labels and, under --labels, under its own
                keys = [("all", None), (bucket, None)]
                if label is not None:
                    keys += [("all", label), (bucket, label)]
                for key in keys:
                    rows[key].append(row)
        labels = [None] + sorted({key[1] for key in rows if key[1] is not None}, key=str)
        for label in labels:
            for bucket in ["all", *(tag for _, _, tag in BUCKETS)]:
                summarize(base, variant, rows.get((bucket, label), []), bucket, label)
        return 0
    except Refused as e:
        print(f"logits-kld: {e}", file=sys.stderr)
        return 65
    except (OSError, ValueError, OverflowError) as e:
        print(f"logits-kld: {e}", file=sys.stderr)
        return 65


if __name__ == "__main__":
    sys.exit(main(sys.argv))
