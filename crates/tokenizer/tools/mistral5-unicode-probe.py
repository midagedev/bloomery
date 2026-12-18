"""Piece boundaries of tiktoken under tekken.json's pattern, per code point.

For each code point c (surrogates skipped) five probes: "a"+c, c+"A", "A"+c, c+"1", "!"+c.  Between
them they tell a lower-case letter, an upper-case one, a mark, a number and a symbol apart.  Each
probe string and each part is a token, so a one-piece probe encodes to 1 token and a split one to 2.
Output: one line per code point: hex, then 0/1 for each probe, as the engine's
`hw_tekken_num3_hf_boundaries_dump` (crates/tokenizer/src/pretok.rs) writes them; compare the files.

    uv run --no-project --prerelease allow --with 'mistral-common[image]==2.0.0rc1' \
        python -I crates/tokenizer/tools/mistral5-unicode-probe.py <tekken.json> <out.txt>
"""
import json, sys, tiktoken
tek = sys.argv[1]
out = sys.argv[2]
pat = json.load(open(tek))["config"]["pattern"]
ranges = [(0, 0x32400), (0xE0000, 0xE0200)]
cps = [c for lo, hi in ranges for c in range(lo, hi) if not (0xD800 <= c < 0xE000)]
ranks = {bytes([i]): i for i in range(256)}
def add(s):
    b = s.encode()
    if b not in ranks:
        ranks[b] = len(ranks)
for c in cps:
    ch = chr(c)
    for s in (ch, "a" + ch, ch + "A", "A" + ch, ch + "1", "!" + ch):
        add(s)
enc = tiktoken.Encoding("probe", pat_str=pat, mergeable_ranks=ranks, special_tokens={})
print("tiktoken", tiktoken.__version__, "tokens", len(ranks), file=sys.stderr)
with open(out, "w") as f:
    for c in cps:
        ch = chr(c)
        r = [int(len(enc.encode(s)) == 1) for s in ("a" + ch, ch + "A", "A" + ch, ch + "1", "!" + ch)]
        f.write(f"{c:x} {' '.join(map(str, r))}\n")
