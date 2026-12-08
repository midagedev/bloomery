#!/usr/bin/env python3
"""Data for the schema-accuracy lab tool: a 10-class text-classification set cut from a public dataset.

Set: 20 Newsgroups as served by the Hugging Face dataset SetFit/20_newsgroups (headers, signatures and quotes already
removed by the scikit-learn recipe), 10 of the 20 groups, chosen so that 4 pairs are confusable. The two files
(train.jsonl, test.jsonl) are downloaded into WORK/download when they are not there; nothing from the dataset is kept in
the repository.

Rule: an item is eligible when its text has at least MIN_CHARS characters; its text is cut to the first CUT_CHARS
characters at a word boundary (about 400 tokens at about 4 characters a token). Test items: the test split, PER_CLASS a
class, seeded and shuffled (200). Pool for taught examples: the train split, minus any item whose first 200 characters
equal a test item's.

usage: prep_data.py WORK [--train FILE --test FILE]      Python 3.8+, standard library only.
writes WORK/data/{items.json, pool.json, classes.json}
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import urllib.request

BASE_URL = "https://huggingface.co/datasets/SetFit/20_newsgroups/resolve/main/"
SEED = 20261208
MIN_CHARS = 800
CUT_CHARS = 1600
PER_CLASS = 20

# label key -> (20NG group, one sentence for the class list)
CLASSES = collections.OrderedDict([
    ("graphics",     ("comp.graphics",            "Computer graphics: images, image file formats, rendering, 3D, ray tracing, graphics programs and libraries.")),
    ("xwindows",     ("comp.windows.x",           "The X Window System: X servers and clients, Xlib, Motif and other toolkits, window managers, xterm, X configuration.")),
    ("pc_hardware",  ("comp.sys.ibm.pc.hardware", "Hardware of IBM-compatible PCs: motherboards, BIOS, drives and controllers, memory, video and sound cards, modems.")),
    ("mac_hardware", ("comp.sys.mac.hardware",    "Hardware of Apple Macintosh computers: PowerBook, Quadra, Centris, Mac drives, monitors, memory and upgrades.")),
    ("autos",        ("rec.autos",                "Cars and light trucks: buying, driving, maintenance, engines, models and makes, car safety.")),
    ("motorcycles",  ("rec.motorcycles",          "Motorcycles: riding, bikes, gear, maintenance, models and makes, biker culture.")),
    ("electronics",  ("sci.electronics",          "Electronics: circuits, components, schematics, power supplies, repair, radio, building and designing devices.")),
    ("medicine",     ("sci.med",                  "Medicine: diseases, symptoms, drugs, treatments, diet, doctors and medical research.")),
    ("guns",         ("talk.politics.guns",       "Firearms and the laws and politics about firearms: gun control, the NRA, the ATF, specific guns, self-defense.")),
    ("politics",     ("talk.politics.misc",       "General politics: government, elections, taxes, the economy, laws and rights, not mainly about firearms.")),
])
G2K = {v[0]: k for k, v in CLASSES.items()}


def cut(text):
    t = re.sub(r"[ \t]+\n", "\n", text.strip())
    t = re.sub(r"\n{3,}", "\n\n", t)
    if len(t) <= CUT_CHARS:
        return t
    c = t[:CUT_CHARS]
    i = max(c.rfind(" "), c.rfind("\n"))
    return c[:i] if i > CUT_CHARS * 0.8 else c


def load(path):
    out = []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        k = G2K.get(d["label_text"])
        if k is None or len(d["text"].strip()) < MIN_CHARS:
            continue
        out.append({"label": k, "text": cut(d["text"])})
    return out


def fetch(name, dest):
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = BASE_URL + name
    print("download", url, flush=True)
    part = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(part, dest)
    return dest


def build(train_path, test_path, outdir):
    rng = random.Random(SEED)
    test_all, pool_all = load(test_path), load(train_path)
    by = collections.defaultdict(list)
    for d in test_all:
        by[d["label"]].append(d)
    items = []
    for k in CLASSES:
        rng.shuffle(by[k])
        seen, n = set(), 0
        for d in by[k]:
            key = d["text"][:200]
            if key in seen:
                continue
            seen.add(key)
            items.append(d)
            n += 1
            if n == PER_CLASS:
                break
        if n != PER_CLASS:
            sys.exit("prep_data: class %s has %d eligible test items, need %d" % (k, n, PER_CLASS))
    rng.shuffle(items)
    test_keys = {d["text"][:200] for d in items}
    pool = [d for d in pool_all if d["text"][:200] not in test_keys]
    rng.shuffle(pool)
    for i, d in enumerate(items):
        d["id"] = "t%03d" % i
    for i, d in enumerate(pool):
        d["id"] = "p%04d" % i
    os.makedirs(outdir, exist_ok=True)
    json.dump(items, open(outdir + "/items.json", "w"), ensure_ascii=False)
    json.dump(pool, open(outdir + "/pool.json", "w"), ensure_ascii=False)
    json.dump({k: {"group": v[0], "sentence": v[1]} for k, v in CLASSES.items()}, open(outdir + "/classes.json", "w"), indent=1)
    print("items", len(items), dict(collections.Counter(d["label"] for d in items)))
    print("pool", len(pool), dict(collections.Counter(d["label"] for d in pool)))
    ls = sorted(len(d["text"]) for d in items)
    print("item chars min/median/max", ls[0], ls[len(ls) // 2], ls[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work", help="work directory (created); data goes to WORK/data")
    ap.add_argument("--train", default="", help="train.jsonl already on disk (default: download)")
    ap.add_argument("--test", default="", help="test.jsonl already on disk (default: download)")
    a = ap.parse_args()
    train = a.train or fetch("train.jsonl", os.path.join(a.work, "download", "train.jsonl"))
    test = a.test or fetch("test.jsonl", os.path.join(a.work, "download", "test.jsonl"))
    build(train, test, os.path.join(a.work, "data"))


if __name__ == "__main__":
    main()
