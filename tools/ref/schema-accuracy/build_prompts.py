#!/usr/bin/env python3
"""Build the three taught-context system prompts (P0, P2, P8) and the JSON schema from the data of prep_data.py.

usage: build_prompts.py WORK [--n2 N] [--n8 N]      reads WORK/data, writes WORK/build
P0 is the class list alone. P2 and P8 add rules for the confusable pairs and worked examples: the pool documents named
in HARD (each with a hand-written note: the wrong first guess and the cue that corrects it), then the best-scoring
typical pool documents of each class, interleaved class by class. P2 takes the first n2 of that order, P8 the first n8.
Every example is cut to EX_CHARS characters at a word boundary. Python 3.8+, standard library only.
"""
import collections
import json
import os
import re
import sys

EX_CHARS = 650

# pool id -> note. Written from the pool documents only; no test item was read.
HARD = collections.OrderedDict([
    ("p0061", "A first guess is xwindows, because X and PEX are named. It is graphics: the question is which 3D graphics API to program with."),
    ("p1483", "A first guess is graphics, because of gif and pixmaps. It is xwindows: the gif is only data, the problem is how an X/Motif program shows it."),
    ("p0762", "A first guess is pc_hardware, because a PC is in it. It is mac_hardware: the machine that fails is a Mac Duo 210."),
    ("p0212", "A first guess is autos, because of miles, dealer, price and blue book. It is motorcycles: the vehicle is a Honda VFR 750 bike."),
    ("p0167", "A first guess is politics, because it attacks the government. It is guns: the argument is about weapons used on civilians and who may have arms."),
    ("p0015", "A first guess is pc_hardware, because of DOS and VGA. It is graphics: the subject is an MPEG video decoder."),
    ("p0509", "A first guess is pc_hardware, because of a SCSI drive and a video board. It is mac_hardware: the IIcx and the Quadra name the platform."),
    ("p1437", "A first guess is autos, because of a for-sale post with model, year and price. It is motorcycles: a Husqvarna 510 TE is an enduro bike."),
    ("p0111", "A first guess is pc_hardware, because of a graphics card. It is electronics: the job is to build a circuit that detects a 15 ns pulse."),
    ("p0009", "BMW also builds motorcycles, but a 325i convertible with snow tires is a car, so autos."),
])

RULES = """You sort Usenet posts into exactly one of ten categories. Answer with the category name only.

Rules for the pairs that get mixed up:
1. graphics or xwindows. graphics is about pictures and the programs and algorithms that make or change them: image file formats (gif, jpeg, tiff), conversion, rendering, ray tracing, 3D, fractals, video and image decoders, drawing and plotting packages, graphics APIs and graphics hardware as image software. xwindows is about the X Window System itself: X servers and clients, Xlib, Xt, Motif and other toolkits, window managers, xterm, DISPLAY, resources, colormaps and fonts of X, and setting X up on a machine. When both appear, the thing the poster is stuck on decides: the picture is graphics, the X program or X setup is xwindows.
2. pc_hardware or mac_hardware. pc_hardware is about IBM-compatible PCs: ISA, VLB and EISA cards, IDE and SCSI on a PC, BIOS, motherboards, SIMMs, 386 and 486 machines, DOS-era modems, sound cards and monitors. mac_hardware is about Apple Macintosh machines: Mac Plus, SE, II and IIcx, LC, Quadra, Centris, PowerBook and Duo, NuBus, System 7 era drives, monitors and upgrades. A hardware post with no platform word is pc_hardware; a Mac or Apple machine name decides for mac_hardware, and when both platforms are named, the machine that has the problem decides.
3. autos or motorcycles. autos is about cars and light trucks: buying, insurance, tires, engines, dealers, car safety, and makes seen as cars. motorcycles is about bikes with two wheels: riding, helmets, countersteering, chains, bikers and their groups, and bike makes and models. Honda, BMW, Suzuki and Yamaha build both, so the vehicle in the post decides: a bike, a rider or a model like VFR, Katana or Husqvarna means motorcycles.
4. guns or politics. guns is about firearms and the argument over them: specific guns and ammunition, the NRA, the ATF, gun laws, self-defense, and armed citizens against the state. politics is about government in general: the president, Congress, elections, taxes, jobs, regulation, laws and rights, with firearms at most an example. When the thing argued about is weapons or the right to have them, it is guns; when it is government or society in general, it is politics.
5. electronics is about building, repairing and designing circuits and parts: resistors, op-amps, power supplies, signals, audio and radio circuits, test gear. A computer part is pc_hardware, but a post about the circuit inside it or a circuit built around it is electronics.
6. medicine is about illness, symptoms, drugs, treatment, diet and doctors; it does not overlap with the others.
"""

# typical examples named by hand where the density pick was one-sided (politics came out as White House releases)
TYPICAL = {"politics": ["p0049", "p0897", "p0701", "p0034"]}

SCHEMA_NAME = "answer"


def cut_ex(t):
    if len(t) <= EX_CHARS:
        return t
    c = t[:EX_CHARS]
    i = max(c.rfind(" "), c.rfind("\n"))
    return c[:i] if i > EX_CHARS * 0.8 else c


CUE = {
    "graphics": "image gif jpeg jpg tiff render ray 3d pixel polygon bitmap mpeg fractal rendering".split(),
    "xwindows": "xlib motif xterm widget x11 xt openwindows twm mwm xdm xserver display server window".split(),
    "pc_hardware": "ide scsi isa vlb bios dos 386 486 motherboard simm modem sound blaster pc controller".split(),
    "mac_hardware": "mac macintosh apple powerbook quadra centris nubus performa lc".split(),
    "autos": "car cars engine sedan dealer ford toyota honda transmission mpg brakes".split(),
    "motorcycles": "bike motorcycle ride riding helmet harley dod countersteer chain bikes rider".split(),
    "electronics": "circuit resistor voltage capacitor transistor amp schematic solder battery ohm led".split(),
    "medicine": "patient doctor disease drug treatment symptoms medical dose pain infection".split(),
    "guns": "gun guns firearm firearms nra atf batf weapon rifle pistol ammo".split(),
    "politics": "government president clinton tax congress law election party rights constitution".split(),
}


def density(d):
    t = cut_ex(d["text"]).lower()
    w = re.findall(r"[a-z0-9]+", t)
    s = set(CUE[d["label"]])
    own = sum(1 for x in w if x in s)
    other = sum(1 for k, v in CUE.items() if k != d["label"] for x in w if x in set(v))
    return own, other, len(w)


def order_examples(pool, classes):
    by = {d["id"]: d for d in pool}
    fixed = [by[i] for i in HARD]
    perclass = collections.OrderedDict((k, []) for k in classes)
    for d in fixed:
        perclass[d["label"]].append(d)
    for k, ids in TYPICAL.items():
        for i in ids:
            perclass[k].append(by[i])
    for k in classes:
        cands = [d for d in pool if d["label"] == k and d["id"] not in HARD and d["id"] not in TYPICAL.get(k, [])]
        sc = []
        for d in cands:
            own, other, n = density(d)
            if own >= 3 and other == 0 and n >= 60:
                sc.append((own / float(n), d))
        sc.sort(key=lambda x: -x[0])
        for _, d in sc:
            if len(perclass[k]) >= 5:
                break
            perclass[k].append(d)
    # P2's first examples: the pair-teaching ones, in HARD order; then round robin
    out = list(fixed)
    seen = set(d["id"] for d in out)
    r = 0
    while True:
        added = False
        for k in classes:
            rest = [d for d in perclass[k] if d["id"] not in seen]
            if rest:
                out.append(rest[0])
                seen.add(rest[0]["id"])
                added = True
        if not added:
            break
    return out


def class_list(classes):
    return "\n".join("- %s: %s" % (k, v["sentence"]) for k, v in classes.items())


def fmt_example(i, d):
    s = "Example %d\nDocument:\n%s\nCategory: %s\n" % (i, cut_ex(d["text"]), d["label"])
    if d["id"] in HARD:
        s += "Note: %s\n" % HARD[d["id"]]
    return s


def build(classes, examples, n):
    head = "Categories:\n" + class_list(classes) + "\n"
    if n < 0:
        return "You sort Usenet posts into exactly one of ten categories. Answer with the category name only.\n\n" + head
    s = RULES + "\n" + head + "\nWorked examples:\n\n"
    for i, d in enumerate(examples[:n], 1):
        s += fmt_example(i, d) + "\n"
    return s.rstrip() + "\n"


def schema(classes):
    return {"type": "json_schema", "json_schema": {"name": SCHEMA_NAME, "schema": {
        "type": "object", "properties": {"category": {"type": "string", "enum": list(classes)}},
        "required": ["category"]}}}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    work = sys.argv[1]
    args = sys.argv[2:]
    data, outd = work + "/data", work + "/build"
    n2 = int(args[args.index("--n2") + 1]) if "--n2" in args else 5
    n8 = int(args[args.index("--n8") + 1]) if "--n8" in args else 36
    classes = collections.OrderedDict(json.load(open(data + "/classes.json"), object_pairs_hook=collections.OrderedDict))
    pool = json.load(open(data + "/pool.json"))
    os.makedirs(outd, exist_ok=True)
    ex = order_examples(pool, list(classes))
    json.dump([{"id": d["id"], "label": d["label"], "chars": len(cut_ex(d["text"]))} for d in ex], open(outd + "/examples_order.json", "w"), indent=0)
    for name, n in (("P0", -1), ("P2", n2), ("P8", n8)):
        open("%s/sys_%s.txt" % (outd, name), "w").write(build(classes, ex, n))
    json.dump(schema(classes), open(outd + "/schema.json", "w"))
    print("examples available", len(ex), "n2", n2, "n8", n8)
    for name in ("P0", "P2", "P8"):
        t = open("%s/sys_%s.txt" % (outd, name)).read()
        print(name, "chars", len(t))


if __name__ == "__main__":
    main()
