#!/usr/bin/env python3
"""Long real-text prompts (2,500 and 5,000 tekken ids) for the DSA-indexer taps of `mistral5`.

The short prompts of `dump_taps.py prompts` stop at 300 ids, where the indexer's top-k (2048) lists every earlier row and an
indexer error is invisible. These two are long enough to make it select. They are real text in several languages and code,
cut into chunks of 200-400 ids and interleaved (so a layer's keys are never one domain), and no text is tiled: every chunk
appears once, and `p2500` and `p5000` draw on disjoint halves of the chunk pool.

    idx_prompts.py --corpus DIR --text DIR --out prompts_idx.json [--tekken PATH]

`--corpus DIR` holds `en/`, `code/`, `ko/` (any files; chunks are cut at line boundaries) and `--text DIR` the `*.txt` paragraphs of
`idx_text/` (French, German, Spanish, Japanese, one chunk each). The output has the same shape as `prompts.json`
(`{name: {ids, text, max_id}}`) plus `chunks` (kind, source file, ids) so the mix can be read back.
"""
import argparse
import json
import random
from pathlib import Path

KIND_WEIGHT = {"en": 0.30, "code": 0.30, "ko": 0.20, "multi": 0.20}


def chunks_of(tk, text, rng, lo=200, hi=400):
    """Cut `text` at line boundaries into pieces of about `lo`..`hi` ids; returns [(text, ids)]."""
    out, cur, cur_ids = [], [], 0
    target = rng.randint(lo, hi)
    for line in text.splitlines(keepends=True):
        n = len(tk.encode(line, bos=False, eos=False))
        if cur and cur_ids + n > target:
            piece = "".join(cur)
            out.append((piece, tk.encode(piece, bos=False, eos=False)))
            cur, cur_ids, target = [], 0, rng.randint(lo, hi)
        cur.append(line)
        cur_ids += n
    if cur_ids > 0:
        piece = "".join(cur)
        out.append((piece, tk.encode(piece, bos=False, eos=False)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tekken", default="/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tk = Tekkenizer.from_file(a.tekken)
    rng = random.Random(a.seed)
    pool = {k: [] for k in KIND_WEIGHT}
    for kind in ("en", "code", "ko"):
        for f in sorted((Path(a.corpus) / kind).iterdir()):
            for text, ids in chunks_of(tk, f.read_text(errors="strict"), rng):
                pool[kind].append(dict(kind=kind, src=f.name, text=text, ids=ids, cid=f"{kind}/{f.name}#{len(pool[kind])}"))
    for f in sorted(Path(a.text).glob("*.txt")):
        text = f.read_text().strip() + "\n"
        pool["multi"].append(dict(kind="multi", src=f.name, text=text, ids=tk.encode(text, bos=False, eos=False), cid=f"multi/{f.name}"))
    # Disjoint halves of every kind's chunk list (alternating, after a seeded shuffle): the prompts share no text.
    halves = {"p2500": {}, "p5000": {}}
    for kind, lst in pool.items():
        rng.shuffle(lst)
        halves["p2500"][kind], halves["p5000"][kind] = lst[0::2], lst[1::2]
    out = {}
    for name, n in (("p2500", 2500), ("p5000", 5000)):
        avail = {k: list(v) for k, v in halves[name].items()}
        picked, ids, last = [], [tk.bos_id], None
        while len(ids) < n:
            kinds = [k for k in KIND_WEIGHT if avail[k]]
            assert kinds, f"{name}: the corpus ran out at {len(ids)} of {n} ids"
            cand = [k for k in kinds if k != last] or kinds
            kind = rng.choices(cand, weights=[KIND_WEIGHT[k] for k in cand])[0]
            ch = avail[kind].pop(0)
            take = ch["ids"][: n - len(ids)]
            ids += take
            picked.append(dict(kind=kind, src=ch["src"], n=len(take), cid=ch["cid"]))
            last = kind
        assert len(ids) == n and len({c["cid"] for c in picked}) == len(picked), name
        out[name] = dict(ids=ids, max_id=max(ids), chunks=picked,
                         mix={k: sum(c["n"] for c in picked if c["kind"] == k) for k in KIND_WEIGHT},
                         text=tk.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP))
        print(name, len(ids), out[name]["mix"], f"{len(picked)} chunks")
    shared = {c["cid"] for c in out["p2500"]["chunks"]} & {c["cid"] for c in out["p5000"]["chunks"]}
    assert not shared, f"the two prompts share chunks: {shared}"
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
