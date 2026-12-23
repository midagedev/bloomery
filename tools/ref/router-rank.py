#!/usr/bin/env python3
"""A router rank file for the expert planner, from router sets (tools/ref/router_trace.cpp).

    tools/ref/router-rank.py rank <set> [<set>...] --out FILE [--data DIR] [--layers 2-39]
    tools/ref/router-rank.py slots <text> [<text>...] --rank FILE --slots N [--blocks B] [--data DIR]
    tools/ref/router-rank.py --self-test

A set is a directory router_trace wrote (counts.tsv, topk-<layer>.u16, MANIFEST.tsv), read through
tools/ref/router-coverage.py: a set whose manifest has no `# complete` trailer is refused. With
--data DIR each <set> is the name of a directory under DIR; without it, a path.

rank  Writes FILE, the input of BLOOMERY_EXPERT_RANK (crates/placement/src/placement/rank.rs): one
      TSV, a header line

          # router-rank<TAB>n_expert=<N><TAB>n_used=<U><TAB>sets=<a,b><TAB>positions=<total>

      then one row `<layer><TAB><id>,<id>,...` per layer, ascending: every expert id of the layer
      exactly once, the hottest first, ties to the lower id. The sets' counts are pooled (a layer's
      count of an expert is the sum over the sets of the tokens that selected it), `positions` is
      their tokens in all. Every set must name the same `# model` (the first shard's full path) and
      `# build` and hold the same number of experts and of experts a token selects. The layers are --layers (ranges `a-b` inclusive), else every layer the sets have,
      which then must be the same list in every set. Refused by name, nothing written: a set
      without its trailer, a set twice, a layer a set lacks, sets of another model file or build or
      with none named, sets of other shapes, a topk file with an id past n_expert or a token that
      selects an expert twice, counts.tsv that disagree with topk. FILE is written whole or not at all.
slots Prints each layer's card slots as shares of the even one, for a plan's layer weights (a family
      ships them beside its rank, as crates/model/src/arch/mistral5/place.rs NANO_SLOTS does). A text is
      a set, or a routes file `*.u16` of an engine's own steps ([steps][B blocks][n_used] u16, as
      generate_mistral5 --routes writes; --blocks B names its blocks). Each text is replayed a layer at a
      time under least-recently-used slots that start from the rank FILE's order, which gives the layer's
      misses at every slot count at once (stack distances); the texts weigh the same. N slots a layer on
      average are then dealt to the layer whose next slots save the most misses each. Beside the
      shares it prints a token's misses at the even deal and at the shares, and the held-out reading: the
      shares fitted on every other text, read on the rest, both ways. Refused by name: a text of
      other layers or an id past n_expert, a routes file no whole number of steps, no --blocks for one,
      one text (nothing to hold out), N outside 1..n_expert.
"""
import importlib.util
import io
import os
import sys
import tempfile
from array import array
from contextlib import redirect_stderr, redirect_stdout

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("router_coverage", os.path.join(_here, "router-coverage.py"))
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

SetError = rc.SetError
HEADER = "# router-rank"


def set_name(arg):
    return os.path.basename(os.path.normpath(arg))


def read_sets(args, data):
    """The sets named by `args`, read through router-coverage's reader; a set twice is refused."""
    if not args:
        raise SetError("rank: at least one set")
    sets, names = [], []
    for a in args:
        d = os.path.join(data, a) if data is not None else a
        name = set_name(d)
        if name in names:
            raise SetError(f"rank: set {name} is given twice: its counts would be pooled twice")
        names.append(name)
        sets.append(rc.read_manifest(d))
    first = sets[0]
    for name, s in zip(names, sets):
        for key in ("model", "build"):
            want, got = first["header"].get(key), s["header"].get(key)
            if not got:
                raise SetError(f"rank: set {name} has no `# {key}` line: what it was traced from is unknown")
            if got != want:
                raise SetError(
                    f"rank: set {name} has `# {key}` {got!r}, set {names[0]} {want!r}: "
                    f"counts of two traces are not pooled into one rank")
        if (s["n_expert"], s["n_used"]) != (first["n_expert"], first["n_used"]):
            raise SetError(
                f"rank: set {name} has {s['n_expert']} experts and selects {s['n_used']}, "
                f"set {names[0]} has {first['n_expert']} and {first['n_used']}")
    return names, sets


def rank_layers(names, sets, keep):
    """The layers to rank: `keep` when given, else the one list every set has; a layer a set lacks is
    refused."""
    if keep is None:
        for name, s in zip(names, sets):
            if s["layers"] != sets[0]["layers"]:
                raise SetError(
                    f"rank: set {name} holds layers {s['layers']} and set {names[0]} {sets[0]['layers']}: "
                    f"name the layers to rank with --layers")
        keep = list(sets[0]["layers"])
    if not keep or len(set(keep)) != len(keep):
        raise SetError("rank: --layers names no layer, or a layer twice")
    for name, s in zip(names, sets):
        for layer in keep:
            if layer not in s["layers"]:
                raise SetError(f"rank: set {name} has no layer {layer}")
    return sorted(keep)


def layer_counts(s, layer):
    """The layer's selections per expert, counted from its topk file and held to counts.tsv."""
    E, T, K = s["n_expert"], s["tokens"], s["n_used"]
    ids = rc.read_topk(s, layer)
    over = [e for e in ids if e >= E]
    if over:
        raise SetError(f"{s['dir']}: layer {layer} has id {over[0]}, not below n_expert {E}")
    counted = rc.count(ids, E, 0, T, K)
    if counted != s["counts"][layer]:
        raise SetError(f"{s['dir']}: layer {layer} counts.tsv does not match topk-{layer}.u16")
    return counted


def rank(args, data, keep, out):
    """Write the rank file of the sets `args` to `out`; returns its header line."""
    names, sets = read_sets(args, data)
    layers = rank_layers(names, sets, keep)
    for s in sets:
        s["counts"] = rc.read_counts(s)
    E = sets[0]["n_expert"]
    rows = []
    for layer in layers:
        pooled = [0] * E
        for s in sets:
            for e, c in enumerate(layer_counts(s, layer)):
                pooled[e] += c
        order = rc.hot(pooled, E)
        if sorted(order) != list(range(E)):
            raise SetError(f"rank: layer {layer}: the order is not a permutation of 0..{E}")
        rows.append(f"{layer}\t{','.join(str(e) for e in order)}\n")
    head = (f"{HEADER}\tn_expert={E}\tn_used={sets[0]['n_used']}\tsets={','.join(names)}"
            f"\tpositions={sum(s['tokens'] for s in sets)}")
    tmp = f"{out}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(head + "\n")
            f.writelines(rows)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return head


def read_rank(path):
    """The header fields and the layers' id lists of a rank file, as the planner's reader takes it."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not text.endswith("\n"):
        raise SetError(f"{path}: a rank file ends with a newline")
    head, *rows = text[:-1].split("\n")
    first, *fields = head.split("\t")
    if first != HEADER:
        raise SetError(f"{path}: not a rank file: first field {first!r}, not {HEADER!r}")
    meta = dict(f.split("=", 1) for f in fields)
    layers = {}
    for row in rows:
        layer, ids = row.split("\t")
        if int(layer) in layers:
            raise SetError(f"{path}: layer {layer} is listed twice")
        layers[int(layer)] = [int(e) for e in ids.split(",")]
    return meta, layers


def slot_texts(args, data, meta, layers, blocks):
    """Each text's picks of the rank's layers, [tokens][layer][n_used], a set or a routes file."""
    import numpy as np

    E, K = int(meta["n_expert"]), int(meta["n_used"])
    out = []
    for a in args:
        path = os.path.join(data, a) if data is not None else a
        if path.endswith(".u16"):
            if blocks is None:
                raise SetError(f"slots: {path} is a routes file: --blocks names its blocks a step")
            ids = np.fromfile(path, "<u2")
            if ids.size == 0 or ids.size % (blocks * K) or max(layers) >= blocks:
                raise SetError(f"slots: {path} holds {ids.size} ids, no whole steps of {blocks} blocks by {K}")
            picks = ids.reshape(-1, blocks, K)[:, layers].astype(np.int64)
        else:
            s = rc.read_manifest(path)
            lacks = [l for l in layers if l not in s["layers"]]
            if lacks or (s["n_expert"], s["n_used"]) != (E, K):
                raise SetError(f"slots: set {path} lacks layers {lacks} of the rank, or is of another shape")
            picks = np.stack([np.frombuffer(rc.read_topk(s, l), dtype=np.uint16).reshape(-1, K) for l in layers], 1)
            picks = picks.astype(np.int64)
        if picks.max() >= E:
            raise SetError(f"slots: {path} has id {picks.max()}, not below n_expert {E}")
        out.append(picks)
    return out


def slot_misses(picks, order, E):
    """misses[layer][c]: a token's misses of the layer with c slots, least recently used first out, starting from the
    first c ids of `order[layer]`."""
    import numpy as np

    T, L, _ = picks.shape
    far = np.zeros((L, E))
    for i in range(L):
        last = np.empty(E)
        last[np.array(order[i])] = -np.arange(1, E + 1.0)
        for t in range(T):
            ids = picks[t, i]
            far[i] += np.bincount((last[None, :] > last[ids][:, None]).sum(1), minlength=E)
            last[ids] = t + 1
    far /= T
    every = far.sum(1, keepdims=True)
    return np.concatenate([every, every - np.cumsum(far, 1)], 1)


def deal_slots(misses, total):
    """`total` slots over the layers, one at least each: at every turn the layer whose next slots save the most misses
    a slot takes them (the run of slots of the steepest saving, so a flat step before a steep one is no wall)."""
    import numpy as np

    L, E = misses.shape[0], misses.shape[1] - 1
    c = np.ones(L, dtype=np.int64)
    while c.sum() < total:
        best = None
        for l in range(L):
            if c[l] < E:
                k = np.arange(c[l] + 1, E + 1)
                save = (misses[l, c[l]] - misses[l, k]) / (k - c[l])
                j = int(np.argmax(save))
                if best is None or save[j] > best[0]:
                    best = (save[j], l, int(k[j] - c[l]))
        _, l, run = best
        c[l] += min(run, total - c.sum())
    return c


def slots(args, data, rank_path, n, blocks):
    """The lines `slots` prints: the misses at the even deal and at the shares, held out and not, then the shares."""
    import numpy as np

    meta, ranked = read_rank(rank_path)
    layers, E = sorted(ranked), int(meta["n_expert"])
    if len(args) < 2:
        raise SetError("slots: at least two texts: the shares of one are read on the other")
    if not 1 <= n <= E:
        raise SetError(f"slots: --slots {n} is outside 1..{E}")
    each = [slot_misses(p, [ranked[l] for l in layers], E) for p in slot_texts(args, data, meta, layers, blocks)]
    total, at = n * len(layers), np.arange(len(layers))
    read = lambda m, c: float(m[at, c].sum())
    pool = lambda ms: np.mean(ms, 0)
    even, every = np.full(len(layers), n), pool(each)
    lines = []
    for name, fit, held in (("odd on even", each[1::2], each[::2]), ("even on odd", each[::2], each[1::2])):
        m = pool(held)
        lines.append(f"held out, {name}: a token's misses {read(m, even):.2f} even, "
                     f"{read(m, deal_slots(pool(fit), total)):.2f} at the shares, {read(m, deal_slots(m, total)):.2f} at their own")
    c = deal_slots(every, total)
    lines.append(f"{len(args)} texts, {n} slots a layer: a token's misses {read(every, even):.2f} even, {read(every, c):.2f} at the shares")
    lines.append(f"layers {','.join(map(str, layers))}")
    lines.append(f"shares {','.join(f'{x:.3f}' for x in c / c.mean())}")
    return lines


def parse_slots(argv):
    texts, opts = [], {}
    it = iter(argv)
    for a in it:
        if a in ("--rank", "--slots", "--blocks", "--data"):
            v = next(it, None)
            if v is None or a in opts:
                raise SetError(f"slots: {a} takes one value, once")
            opts[a] = v
        elif a.startswith("-"):
            raise SetError(f"slots: unknown flag {a}")
        else:
            texts.append(a)
    for need in ("--rank", "--slots"):
        if need not in opts:
            raise SetError(f"slots: {need} is needed")
    try:
        n, blocks = int(opts["--slots"]), int(opts["--blocks"]) if "--blocks" in opts else None
    except ValueError as e:
        raise SetError(f"slots: {e}") from e
    return texts, opts.get("--data"), opts["--rank"], n, blocks


def parse_args(argv):
    sets, opts = [], {}
    it = iter(argv)
    for a in it:
        if a in ("--out", "--data", "--layers"):
            if a in opts:
                raise SetError(f"rank: {a} supplied more than once")
            v = next(it, None)
            if v is None:
                raise SetError(f"rank: {a} takes a value")
            opts[a] = v
        elif a.startswith("-"):
            raise SetError(f"rank: unknown flag {a}")
        else:
            sets.append(a)
    if "--out" not in opts:
        raise SetError("rank: --out FILE names where the rank is written")
    keep = rc.layer_list(opts["--layers"]) if "--layers" in opts else None
    return sets, opts.get("--data"), keep, opts["--out"]


def self_test():
    """Synthetic sets with known orders: the pooled order, ties, the file's shape and each refusal."""
    E, K = 8, 2

    MODEL = "/models/q3/m-00001-of-00002.gguf"

    def make(tmp, name, rows_by_layer, complete=True, n_expert=E, model=MODEL, build="b"):
        d = os.path.join(tmp, name)
        os.mkdir(d)
        T = len(next(iter(rows_by_layer.values())))
        with open(os.path.join(d, "counts.tsv"), "w") as f:
            f.write("# layer\texpert\tcount\n")
            for l, rows in rows_by_layer.items():
                c = [0] * n_expert
                for r in rows:
                    for e in r:
                        c[e] += 1
                for e in range(n_expert):
                    f.write(f"{l}\t{e}\t{c[e]}\n")
                with open(os.path.join(d, f"topk-{l}.u16"), "wb") as g:
                    g.write(array("H", [e for r in rows for e in r]).tobytes())
        with open(os.path.join(d, "MANIFEST.tsv"), "w") as f:
            f.write("# router_trace — self-test\n# tokens\t%d\n# n_expert\t%d\n# n_expert_used\t%d\n"
                    % (T, n_expert, len(next(iter(rows_by_layer.values()))[0])))
            for key, value in (("model", model), ("model_file", "m.gguf"), ("build", build), ("ids", f"{d}/ids")):
                if value is not None:
                    f.write(f"# {key}\t{value}\n")
            f.write("# layer\tlayer\tsource\tproducer\ttokens\tid_sum\tignored\tfile\n")
            for l in rows_by_layer:
                f.write(f"layer\t{l}\tVIEW-of-ARGSORT\tp\t{T}\t0\t0\ttopk-{l}.u16\n")
            if complete:
                f.write(f"# complete\t{T}\t{len(rows_by_layer)}\n")
        with open(os.path.join(d, "ids"), "w") as f:
            f.write("\n".join(str(t) for t in range(T)) + "\n")
        return d

    def refused(why, args, data, keep):
        never = os.path.join(tmp, f"never-{why.replace(' ', '-')}.tsv")
        try:
            rank(args, data, keep, never)
        except SetError as e:
            assert why in str(e), (why, str(e))
            assert not os.path.exists(never), "a refused rank wrote a file"
            assert [f for f in os.listdir(tmp) if ".tmp." in f] == [], "a refused rank left a temp file"
            return
        raise AssertionError(f"expected a refusal naming {why!r}")

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rank.tsv")
        # layer 2: expert 5 takes 6 selections, 1 takes 4, 3 and 7 one each (a tie: 3 first), the rest
        # none; layer 3 selects experts 0 and 1 alone, six each.
        a2 = [[5, 1]] * 4 + [[5, 3], [5, 7]]
        a3 = [[0, 1]] * 6
        a = make(tmp, "a", {2: a2, 3: a3})
        head = rank([a], None, None, out)
        assert head == "# router-rank\tn_expert=8\tn_used=2\tsets=a\tpositions=6", head
        meta, layers = read_rank(out)
        assert meta == {"n_expert": "8", "n_used": "2", "sets": "a", "positions": "6"}, meta
        assert sorted(layers) == [2, 3]
        for l, ids in layers.items():
            assert sorted(ids) == list(range(E)), (l, ids)
        assert layers[2] == [5, 1, 3, 7, 0, 2, 4, 6], layers[2]  # hottest first, ties and the idle to the lower id
        assert layers[3] == [0, 1, 2, 3, 4, 5, 6, 7], layers[3]
        assert open(out).readline().rstrip("\n") == head
        assert [f for f in os.listdir(tmp) if ".tmp." in f] == [], "the temp file is gone"
        # two sets pool: b alone puts 7 and 6 first; pooled the counts add (7: 1 + 6, 5: 6 + 0, 6: 0 + 6)
        b = make(tmp, "b", {2: [[7, 6]] * 6, 3: a3})
        head = rank([a, b], None, [2], out)
        assert head == "# router-rank\tn_expert=8\tn_used=2\tsets=a,b\tpositions=12", head
        _, layers = read_rank(out)
        assert list(layers) == [2] and layers[2][:4] == [7, 5, 6, 1], layers
        # --data joins names to its directory, and a set name is its directory's last part
        head = rank(["a", "b"], tmp, [2], out)
        assert "sets=a,b" in head
        # refusals, each naming its cause, none leaving a file
        cut = make(tmp, "cut", {2: a2}, complete=False)
        refused("complete", [cut], None, None)
        refused("given twice", [a, a], None, None)
        refused("no layer 4", [a, b], None, [2, 3, 4])
        refused("name the layers", [a, make(tmp, "c", {2: a2})], None, None)
        refused("at least one set", [], None, None)
        wide = make(tmp, "wide", {2: [[9, 1]] * 2}, n_expert=16)
        refused("16 experts", [a, wide], None, None)
        refused("names no layer", [a], None, [])
        # one rank is learned from one model file and one build: a set of another identity, or one that
        # names none, is refused before any count is pooled
        def like_a(name, **identity):
            return make(tmp, name, {2: a2, 3: a3}, **identity)

        refused("`# model`", [a, like_a("other-model", model="/models/q3-requant/m-00001-of-00002.gguf")], None, None)
        refused("`# build`", [a, like_a("other-build", build="b2")], None, None)
        refused("no `# model` line", [a, like_a("no-model", model=None)], None, None)
        refused("no `# build` line", [like_a("no-build", build=None)], None, None)
        # a token that selects one expert twice is no top-k: refused with its token, counts.tsv agreeing
        twice = make(tmp, "twice", {2: [[0, 1], [1, 1], [2, 3]]})
        refused("token 1 selects an expert twice", [twice], None, None)
        # topk and counts.tsv must agree, and no id may pass n_expert
        skew = make(tmp, "skew", {2: [[0, 1]] * 2})
        with open(os.path.join(skew, "topk-2.u16"), "wb") as f:
            f.write(array("H", [2, 3, 2, 3]).tobytes())
        refused("does not match", [skew], None, None)
        past = make(tmp, "past", {2: [[0, 1]] * 2})
        with open(os.path.join(past, "topk-2.u16"), "wb") as f:
            f.write(array("H", [0, 9, 0, 9]).tobytes())
        refused("not below n_expert", [past], None, None)
        # slots: layer 3 cycles through all 8 experts and layer 2 picks two, so of 4 slots a layer the deal gives layer 3
        # all it can use and layer 2 the two it needs; the misses are the LRU's own (a cycle past its slots always misses)
        import numpy as np

        cycle = [[(2 * t) % 8, (2 * t + 1) % 8] for t in range(12)]
        two = make(tmp, "two", {2: [[4, 6]] * 12, 3: cycle})
        ranked = os.path.join(tmp, "two.tsv")
        rank([two], None, None, ranked)
        steps = np.zeros((12, 5, 2), "<u2")
        steps[:, 2], steps[:, 3] = [4, 6], cycle
        steps.tofile(os.path.join(tmp, "steps.u16"))
        texts = [two, os.path.join(tmp, "steps.u16")]
        shown = slots(texts, None, ranked, 5, 5)
        assert shown[-2:] == ["layers 2,3", "shares 0.400,1.600"], shown
        # five slots under the cycle: tokens 0 and 1 hit, token 2 misses one id, the nine after it both: 19 misses in 12 tokens
        assert "misses 1.58 even, 0.00 at the shares" in shown[-3], shown
        m = slot_misses(np.array(cycle)[:, None], [list(range(8))], 8)[0]
        assert m[0] == 2.0 and m[8] == 0.0 and all(a >= b for a, b in zip(m, m[1:])), m
        for why, bad in (("at least two", ([two], None, ranked, 5, 5)), ("outside 1..8", (texts, None, ranked, 9, 5)),
                         ("--blocks", (texts, None, ranked, 5, None)), ("no whole steps", (texts, None, ranked, 5, 7)),
                         ("lacks layers [3]", ([two, make(tmp, "less", {2: a2})], None, ranked, 5, 5))):
            try:
                slots(*bad)
            except SetError as e:
                assert why in str(e), (why, str(e))
                continue
            raise AssertionError(f"expected a refusal naming {why!r}")
        # the command line: flags, a missing --out, a missing value
        assert parse_args(["a", "b", "--out", "o", "--layers", "2-4,7"]) == (["a", "b"], None, [2, 3, 4, 7], "o")
        for bad in (["a"], ["a", "--out"], ["a", "--out", "o", "--out", "p"], ["a", "--out", "o", "--x"]):
            try:
                parse_args(bad)
            except SetError:
                continue
            raise AssertionError(f"{bad} was taken")
        with redirect_stdout(io.StringIO()) as shown, redirect_stderr(io.StringIO()):
            assert main(["rank", a, "--out", out]) == 0
            assert main(["rank", cut, "--out", out]) == 1
            assert main(["nonsense"]) == 64
        assert shown.getvalue().splitlines()[-1].startswith("# router-rank\tn_expert=8"), shown.getvalue()
    print("router-rank --self-test: ok")
    return 0


def main(argv):
    if argv[:1] == ["--self-test"]:
        return self_test()
    if argv[:1] == ["rank"]:
        try:
            sets, data, keep, out = parse_args(argv[1:])
            head = rank(sets, data, keep, out)
        except SetError as e:
            print(f"router-rank: {e}", file=sys.stderr)
            return 1
        print(f"router-rank: wrote {out}")
        print(head)
        return 0
    if argv[:1] == ["slots"]:
        try:
            lines = slots(*parse_slots(argv[1:]))
        except SetError as e:
            print(f"router-rank: {e}", file=sys.stderr)
            return 1
        print("\n".join(lines))
        return 0
    print(__doc__, file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
