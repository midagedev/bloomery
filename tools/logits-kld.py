#!/usr/bin/env python3
"""logits-kld.py — how far a model file's logits stand from a base file's, from two `generate_metal --logits-dump` files.

A development instrument, not a gate and not a timing runner. Both dumps come from the same teacher-forced ids (the
variant's run takes the ids the base's run wrote with `--ids-out`); a sequence whose ids differ is refused by name.

    generate_metal -m BASE.gguf  --ids prompts.txt --extend-to 512 --ids-out seqs.txt --logits-dump base.dump
    generate_metal -m OTHER.gguf --ids seqs.txt --logits-dump other.dump
    python3 tools/logits-kld.py base.dump other.dump [--labels LABELS]

A dump of the CUDA walk (`tools/quality.sh`, `generate_mistral5 --score-docs`) is the same text with a larger top-k and
`nx=<logit of the next id>` before `top=`.

    logits-kld.py --boot N [--skip S] [--labels LABELS] [--per-doc] BASE.dump VARIANT.dump [VARIANT.dump ...]

scores against a reference instead: KL(base ‖ variant), the direction llama.cpp's perplexity tool and Basalt's suite
report, over positions S.. of each sequence, one `quality` line per variant and label: mean KLD, top-1 agreement with
the base, PPL of both on the given next ids and the ratio, each with a bootstrap over sequences (N resamples, a fixed
seed) as its standard error, and the base's probability mass on ids its variant's top-k missed (`mass_outside`, where the
KLD reads low). `--per-doc` adds a line a sequence, `label=doc<index>:<label>`, its standard errors 0.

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
above one nat. LABELS is a line `<sequence index><TAB><label>` a sequence (`#` lines skipped); under `--boot` a third
column `from-to,from-to` scores only those positions of the sequence.

`--self-test` scores crafted dumps and holds the `quality` lines to sums computed here from the rows themselves.

exit: 0 printed; 64 a usage error; 65 a malformed line, two dumps whose sequences or ids differ, a missing label, a file
that cannot be read.
"""
import math
import random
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
                at = 6 if len(fields) > 5 and fields[5].startswith("nx=") else 5
                if (
                    k is None
                    or len(fields) <= at
                    or not fields[3].startswith("id=")
                    or not fields[4].startswith("lse=")
                    or not fields[at].startswith("top=")
                ):
                    raise Refused(
                        f"{path} line {n}: not `pos <seq> <position> id=<argmax> lse=<v> [nx=<v>] top=<id>:<logit> ...`"
                        " after its seq line"
                    )
                pairs = []
                for word in [fields[at][4:], *fields[at + 1 :]]:
                    i, sep, l = word.partition(":")
                    if not sep:
                        raise Refused(f"{path} line {n}: {word!r} is not <id>:<logit>")
                    try:
                        pairs.append((int(i), float(l)))
                    except ValueError as e:
                        raise Refused(f"{path} line {n}: {word!r} is not <id>:<logit> ({e})") from None
                try:
                    nx = float(fields[5][3:]) if at == 6 else None
                    seqs[k][1].append((int(fields[2]), int(fields[3][3:]), float(fields[4][4:]), pairs, nx))
                except ValueError as e:
                    raise Refused(f"{path} line {n}: {e}") from None
            elif fields:
                raise Refused(f"{path} line {n}: not a header, a seq line, a pos line or a comment")
    if top is None or not seqs:
        raise Refused(f"{path}: no logits-dump header, or no sequence")
    for k, (ids, positions) in seqs.items():
        # A warm walk's sequence starts at its prompt's last row; every other starts at 0.
        first = positions[0][0] if positions else 0
        if not positions or [row[0] for row in positions] != list(range(first, len(ids))):
            raise Refused(f"{path} sequence {k}: {len(positions)} positions for {len(ids)} ids")
    return top, seqs


def kl_variant_base(variant, base, top):
    """KL(variant ‖ base) at one position, the variant's probability on the ids of its top-k outside the base's, and
    the two top-k masses."""
    _, _, lse_v, tv = variant[:4]
    _, _, lse_b, tb = base[:4]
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
    return read_label_file(path)[0]


def read_label_file(path):
    """`({sequence index: label}, {sequence index: [(from, to)]})` of a labels file. The third column, when a line
    has one, lists the half-open position ranges `--boot` scores of that sequence."""
    label_of, ranges_of = {}, {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip() and not line.startswith("#"):
                k, sep, label = line.rstrip("\n").partition("\t")
                label, _, ranges = label.partition("\t")
                if not sep or not label or not k.isdigit():
                    raise Refused(f"{path} line {n}: not `<sequence index><TAB><label>[<TAB><ranges>]`")
                label_of[int(k)] = label
                if ranges:
                    try:
                        ranges_of[int(k)] = [tuple(map(int, r.split("-", 1))) for r in ranges.split(",")]
                    except ValueError:
                        raise Refused(f"{path} line {n}: ranges are `from-to,from-to`, not {ranges!r}")
    return label_of, ranges_of


def check_pair(base, b, variant, v, label_of, label_path):
    """The two dumps hold one set of sequences and ids, and every sequence has a label where a file names them."""
    if sorted(b) != sorted(v):
        raise Refused(
            f"{variant} holds sequences {sorted(v)[:8]}, {base} {sorted(b)[:8]}: "
            "run the variant on the ids the base's run wrote with --ids-out"
        )
    for k in b:
        if label_of is not None and k not in label_of:
            raise Refused(f"{label_path}: no label for sequence {k}")
        if b[k][0] != v[k][0]:
            raise Refused(f"sequence {k}: {len(b[k][0])} ids in {base}, {len(v[k][0])} in {variant}")


def doc_sums(base, variant, b, v, top, skip, ranges_of):
    """Per sequence: the position rows' KLDs, the top-1 agreements, the two negative log-likelihoods of the given next
    ids, and the base's mass outside the variant's top-k."""
    out = {}
    for k in sorted(b):
        kls, same, nll_b, nll_v, outside = [], 0, [], [], 0.0
        ranges = ranges_of.get(k)
        if [row[0] for row in b[k][1]] != [row[0] for row in v[k][1]]:
            raise Refused(f"sequence {k}: {base} and {variant} hold different positions")
        for pb, pv in zip(b[k][1], v[k][1]):
            if pb[0] < skip or (ranges is not None and not any(a <= pb[0] < z for a, z in ranges)):
                continue
            if pb[0] != pv[0]:
                raise Refused(f"sequence {k}: position {pb[0]} in {base} against {pv[0]} in {variant}")
            value, p_outside, _, _ = kl_variant_base(pb, pv, top)
            kls.append(value)
            outside += p_outside
            same += pb[1] == pv[1]
            if (pb[4] is None) != (pv[4] is None):
                raise Refused(f"sequence {k} position {pb[0]}: a next id's logit in one dump and not the other")
            if pb[4] is not None:
                nll_b.append(pb[2] - pb[4])
                nll_v.append(pv[2] - pv[4])
        if not kls:
            raise Refused(f"sequence {k}: no position past --skip {skip}")
        out[k] = (kls, same, nll_b, nll_v, outside)
    return out


def pooled(docs):
    """(mean KLD, top-1, PPL base, PPL variant, their ratio) over the sequences `docs` (a sequence may repeat)."""
    n = sum(len(d[0]) for d in docs)
    m = sum(len(d[2]) for d in docs)
    kld = sum(sum(d[0]) for d in docs) / n
    top1 = sum(d[1] for d in docs) / n
    nll_b = sum(sum(d[2]) for d in docs) / m if m else float("nan")
    nll_v = sum(sum(d[3]) for d in docs) / m if m else float("nan")
    return kld, top1, math.exp(nll_b), math.exp(nll_v), math.exp(nll_v - nll_b)


def bootstrap(docs, resamples, rng):
    """The standard error of (mean KLD, top-1, PPL ratio) over `resamples` draws of the sequences with replacement."""
    reps = [pooled([docs[rng.randrange(len(docs))] for _ in docs]) for _ in range(resamples)]

    def std(i):
        mean = sum(r[i] for r in reps) / len(reps)
        return math.sqrt(sum((r[i] - mean) ** 2 for r in reps) / max(1, len(reps) - 1))

    return std(0), std(1), std(4)


def report(base, variant, sums, label_of, resamples, per_doc=False):
    labels = ["all"] + (sorted({label_of[k] for k in sums}) if label_of is not None else [])
    # The long sets' labels are `<domain>-p<prompt length>`: a line per prompt length over the domains too.
    lengths = {label.rsplit("-", 1)[1] for label in labels if "-p" in label}
    groups = [
        (label, [sums[k] for k in sorted(sums) if label == "all" or label_of[k] == label or label_of[k].endswith("-" + label)])
        for label in labels + sorted(lengths, key=lambda v: int(v[1:]))
    ]
    if per_doc:
        groups += [(f"doc{k}" + (f":{label_of[k]}" if label_of is not None else ""), [sums[k]]) for k in sorted(sums)]
    for label, docs in groups:
        kld, top1, ppl_b, ppl_v, ratio = pooled(docs)
        e_kld, e_top1, e_ratio = bootstrap(docs, resamples, random.Random(12345))
        kls = sorted(x for d in docs for x in d[0])
        print(
            f"quality base={base} variant={variant} label={label} docs={len(docs)} positions={len(kls)} "
            f"mean_kld={kld:.6f} kld_err={e_kld:.6f} median_kld={quantile(kls, 0.5):.6f} "
            f"p99_kld={quantile(kls, 0.99):.6f} max_kld={kls[-1]:.6f} top1={top1:.6f} top1_err={e_top1:.6f} "
            f"ppl_base={ppl_b:.4f} ppl_variant={ppl_v:.4f} ppl_ratio={ratio:.6f} ppl_ratio_err={e_ratio:.6f} "
            f"mass_outside={sum(d[4] for d in docs) / len(kls):.2e}"
        )


def score(base, variants, label_path, resamples, skip, per_doc=False):
    top_b, b = read_dump(base)
    label_of, ranges_of = read_label_file(label_path) if label_path is not None else (None, {})
    for variant in variants:
        top_v, v = read_dump(variant)
        if top_b != top_v:
            raise Refused(f"{base} holds top={top_b}, {variant} top={top_v}")
        check_pair(base, b, variant, v, label_of, label_path)
        report(base, variant, doc_sums(base, variant, b, v, top_b, skip, ranges_of), label_of, resamples, per_doc)


def self_test():
    """`--boot`'s mean KLD, top-1 agreement, PPL ratio and position count on random dumps (top-k the whole
    vocabulary, so nothing falls outside it), with and without scored ranges, against sums over the rows; and a
    dump against itself."""
    import contextlib
    import io
    import os
    import tempfile

    rng = random.Random(1)
    vocab, n_seq, length, skip = 50, 6, 12, 2

    def lse(r):
        m = max(r)
        return m + math.log(sum(math.exp(x - m) for x in r))

    ids = [[rng.randrange(vocab) for _ in range(length)] for _ in range(n_seq)]
    base = [[[rng.gauss(0, 3) for _ in range(vocab)] for _ in s] for s in ids]
    var = [[[x + rng.gauss(0, 0.2) for x in r] for r in s] for s in base]
    ranges = {0: [(3, 7), (9, 11)], 1: [(3, 7), (9, 11)]}

    def write(path, rows, first=0):
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# logits-dump 1 x top={vocab} sequences={n_seq}\n")
            for k, seq in enumerate(ids):
                f.write(f"seq {k} n={len(seq)} given={len(seq)} ids={','.join(map(str, seq))}\n")
                for p, r in enumerate(rows[k]):
                    if p < first:
                        continue
                    order = sorted(range(vocab), key=lambda i: (-r[i], i))
                    nx = f" nx={r[seq[p + 1]]}" if p + 1 < len(seq) else ""
                    top = " ".join(f"{i}:{r[i]}" for i in order)
                    f.write(f"pos {k} {p} id={order[0]} lse={lse(r)}{nx} top={top}\n")

    def expected(rows, scored, first=0):
        kl, same, nb, nv = [], [], [], []
        for k, seq in enumerate(ids):
            for p in range(max(skip, first), len(seq)):
                if k in scored and not any(a <= p < z for a, z in scored[k]):
                    continue
                b, v = base[k][p], rows[k][p]
                lb, lv = lse(b), lse(v)
                kl.append(sum(math.exp(b[i] - lb) * ((b[i] - lb) - (v[i] - lv)) for i in range(vocab)))
                same.append(max(range(vocab), key=b.__getitem__) == max(range(vocab), key=v.__getitem__))
                if p + 1 < len(seq):
                    nb.append(lb - b[seq[p + 1]])
                    nv.append(lv - v[seq[p + 1]])
        return (sum(kl) / len(kl), sum(same) / len(same), math.exp(sum(nv) / len(nv) - sum(nb) / len(nb)), len(kl))

    def line_of(dump_base, dump_var, labels):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score(dump_base, [dump_var], labels, 50, skip)
        return dict(w.split("=", 1) for w in out.getvalue().splitlines()[0].split()[1:])

    failed = []
    with tempfile.TemporaryDirectory() as d:
        b_path, v_path = os.path.join(d, "base.dump"), os.path.join(d, "var.dump")
        write(b_path, base)
        write(v_path, var)
        for name, scored in (("plain", {}), ("ranged", ranges)):
            labels = os.path.join(d, f"labels-{name}")
            with open(labels, "w", encoding="utf-8") as f:
                for k in range(n_seq):
                    cell = ",".join(f"{a}-{z}" for a, z in scored.get(k, []))
                    f.write(f"{k}\t{'a' if k < 3 else 'b'}" + (f"\t{cell}" if cell else "") + "\n")
            for variant, path, rows in (("var", v_path, var), ("self", b_path, base)):
                got = line_of(b_path, path, labels)
                kld, top1, ratio, n = expected(rows, scored)
                for key, want in (("mean_kld", f"{kld:.6f}"), ("top1", f"{top1:.6f}"), ("ppl_ratio", f"{ratio:.6f}")):
                    if abs(float(got[key]) - float(want)) > 2e-6:
                        failed.append(f"{name}/{variant}: {key}={got[key]}, expected {want}")
                if int(got["positions"]) != n:
                    failed.append(f"{name}/{variant}: positions={got['positions']}, expected {n}")
        # `--per-doc`: a line a sequence behind the groups', over its own positions alone.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score(b_path, [v_path], os.path.join(d, "labels-plain"), 50, skip, True)
        lines = [dict(w.split("=", 1) for w in line.split()[1:]) for line in out.getvalue().splitlines()]
        docs = [line for line in lines if line["label"].startswith("doc")]
        if [line["label"] for line in docs] != [f"doc{k}:{'a' if k < 3 else 'b'}" for k in range(n_seq)]:
            failed.append(f"per-doc: {[line['label'] for line in docs]}")
        kld, _, _, n = expected(var, {k: [] for k in range(1, n_seq)})
        if abs(float(docs[0]["mean_kld"]) - kld) > 2e-6 or int(docs[0]["positions"]) != n:
            failed.append(f"per-doc: doc0 mean_kld={docs[0]['mean_kld']}, expected {kld:.6f}")
        # A warm walk's dumps start past 0 (position 4 here, past --skip).
        b_warm, v_warm = os.path.join(d, "base-warm.dump"), os.path.join(d, "var-warm.dump")
        write(b_warm, base, 4)
        write(v_warm, var, 4)
        got = line_of(b_warm, v_warm, os.path.join(d, "labels-plain"))
        kld, top1, ratio, n = expected(var, {}, 4)
        if abs(float(got["mean_kld"]) - kld) > 2e-6 or int(got["positions"]) != n:
            failed.append(f"warm: mean_kld={got['mean_kld']} positions={got['positions']}, expected {kld:.6f} {n}")
    if failed:
        print("logits-kld: self-test failed: " + "; ".join(failed), file=sys.stderr)
        return 1
    print("logits-kld: self-test ok")
    return 0


def main(argv):
    args = list(argv[1:])
    if args == ["--self-test"]:
        return self_test()
    label_path = None
    resamples, skip = None, 0
    per_doc = "--per-doc" in args
    args = [a for a in args if a != "--per-doc"]
    for flag in ("--boot", "--skip"):
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args) or not args[i + 1].isdigit():
                print(f"logits-kld: {flag} takes a whole number", file=sys.stderr)
                return 64
            value = int(args[i + 1])
            resamples, skip = (value, skip) if flag == "--boot" else (resamples, value)
            del args[i : i + 2]
    if "--labels" in args:
        i = args.index("--labels")
        label_path = args[i + 1]
        del args[i : i + 2]
    if (
        len(args) < 2
        or (resamples is None and (len(args) != 2 or skip or per_doc))
        or any(a.startswith("-") for a in args)
        or (label_path is not None and label_path.startswith("-"))
    ):
        print(
            "usage: logits-kld.py BASE.dump VARIANT.dump [--labels LABELS]\n"
            "       logits-kld.py --boot N [--skip S] [--labels LABELS] [--per-doc] BASE.dump VARIANT.dump...",
            file=sys.stderr,
        )
        return 64
    base, variant = args[0], args[1]
    try:
        if resamples is not None:
            score(base, args[1:], label_path, resamples, skip, per_doc)
            return 0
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
