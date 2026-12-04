#!/usr/bin/env python3
"""Write the ten test images of the image-input oracle (eight of the Qwen3-VL seats' tower sets, one glm5v-only, one MiniCPM-only) into images/ beside this file.
Two more, the text images, are committed files this script does not write (see below).

The pixels are a pure function of the coordinates (integer arithmetic, no RNG), so the set can be
rebuilt anywhere with numpy and Pillow. The PNG bytes also depend on the zlib that writes them, so
nothing trusts a rebuild: dump_mtmd records each file's sha256 in set A's header, and the gates read
the committed files.

Every image is 8-bit RGB with no alpha and no palette, so decoding is the only step before the size
plan. Each size exercises one branch of llama.cpp mtmd's `qwen3vl_merger` preprocessing at 171527522
and later (`calc_size_preserved_ratio` with align 32, min 8 tokens, max 4096 tokens and round half to
even, then one bicubic resize to the aligned size: PAD_NONE, the image is stretched, never padded),
with the aligned size computed by `plan()` below in f32, op for op:

  free-448x448.png      448x448     a multiple of 32 inside the token budget: copied, no resize, no pad
  free-640x480.png      640x480     the same
  free-1024x768.png     1024x768    the same
  min-96x64.png         96x64       below min_pixels: scaled up to 128x96 (12 tokens), bicubic up in both axes
  pad-1000x700.png      1000x700    aligns to 992x704: bicubic to 992x704 in both axes (the name is from the black-pad
                                    rule the first sets were dumped under: 992x695 on black, 4 rows above)
  pad-777x513.png       777x513     aligns to 768x512: bicubic to 768x512 (first dumped as 768x508 on black)
  max-2600x1800.png     2600x1800   above max_pixels: 2432x1696 (4028 tokens), bicubic down in both axes
  strip-1000x1.png      1000x1      aligns to 992x32 (31x1 tokens): the one image row replicated down 32 rows
                                    (first dumped as that row at row 15 on black)

Two more files are the text witnesses of round q3vlpre, committed and not written by `main()` (drawn once; the sha256 each
set's header records is their identity): text-bloomery-640x400.png and text-qxvrzt-640x400.png, both 640x400. 400/32 = 12.5
is a tie, which round half to even takes to 12 (640x384, 240 tokens) and half away from zero to 13 (the old plan: 640x416,
260 tokens, 8 black rows above and below). Padded, the first read "BLOOMBERG" and the second (a string with no language
prior) "QWERTZ5877"; stretched, as mainline reads them, "bloomery 2026" and "QXVRZT 5817".

One more file is for the glm5v seat only (images-glm5v.tsv; images.tsv, which every Qwen seat's tower sets follow, does
not list it): cap-3000x2200.png, 3000x2200, whose 28-aligned canvas 3024x2212 is over glm5v's image_max_pixels (6,272,000),
so mtmd's glm5v preprocess takes its budget branch. `main()` writes it with the others and states no Qwen plan for it.

One more is for the MiniCPM-V 4.7 seat only (images-minicpmv47.tsv, which also names free-448x448.png and pad-1000x700.png
from above): small-200x200.png, 200x200, below one 448 slice, so mtmd's minicpmv preprocess keeps the overview alone and stretches
it to 448x448. Neither images.tsv nor images-glm5v.tsv lists it.

Five more are for the Inkling 2 seat only (images-inkling2.tsv; mtmd's `inkling2v` preprocess aligns to 40 pixels and pads the
bottom and right with -1.0 on the 0..255 scale, it does not resize inside the token budget; `INKLING_IMAGES` below, written to the same
directory, 100 KiB at most beside the 200 KiB of the images above):

  vis-640x400.png       640x400     COMMITTED, not written here: a drawn picture (a red circle, a blue square, the words BLOOMERY 2026),
                                    the one the llama.cpp reference answered ("A red circle ... blue square ... BLOOMERY 2026");
                                    16x10 = 160 tokens, no pad. Its font makes the bytes a function of the machine that drew it,
                                    so it is a file of the repository, sha256 bb909b2325227682e3a90996c6e97f3a5f99b080833166367e959d49c51296f4
  pad-641x401.png       641x401     aligns to 680x440 (17x11 = 187 tokens): 39 padded columns on the right, 39 padded rows below
  rgba-320x200.png      320x200     an RGBA PNG whose alpha ramps 0..255 along x: 8x5 = 40 tokens, no pad. stb_image (mtmd's decoder) drops
                                    the alpha channel, the Inkling Hugging Face processor composites it onto a checkerboard
  free-1280x720.png     1280x720    32x18 = 576 tokens, no pad: the tower's 2,305-row case
  tall-70x1500.png      70x1500     aligns to 80x1520 (2x38 = 76 tokens): the extreme aspect, padded right and below

The content is smooth colour ramps, rings and coarse checkers, so each file compresses to a few
kilobytes and a resize still meets edges and every one of the 256 levels.
"""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "images"

PATCH, MERGE = 16, 2
ALIGN = PATCH * MERGE
MIN_TOKENS, MAX_TOKENS = 8, 4096
MIN_PIXELS = MIN_TOKENS * ALIGN * ALIGN
MAX_PIXELS = MAX_TOKENS * ALIGN * ALIGN

F32 = np.float32


def round_half_even(x):
    """std::nearbyint of an f32 quotient (ties to even), Python's round(): mtmd's `image_round_half_even`."""
    return round(float(x))


def plan(w, h, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """mtmd's `calc_size_preserved_ratio` (align 32, round half to even), every operation in f32: (w_bar, h_bar)."""
    f = F32(ALIGN)

    def rnd(x):
        return round_half_even(F32(x) / f) * ALIGN

    def ceil(x):
        return int(math.ceil(float(F32(x) / f))) * ALIGN

    def floor(x):
        return int(math.floor(float(F32(x) / f))) * ALIGN

    w_bar, h_bar = max(ALIGN, rnd(w)), max(ALIGN, rnd(h))
    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        beta = np.sqrt(F32(F32(h) * F32(w)) / F32(max_pixels))
        h_bar = max(ALIGN, floor(F32(h) / beta))
        w_bar = max(ALIGN, floor(F32(w) / beta))
    elif min_pixels > 0 and h_bar * w_bar < min_pixels:
        beta = np.sqrt(F32(min_pixels) / F32(F32(h) * F32(w)))
        h_bar = ceil(F32(h) * beta)
        w_bar = ceil(F32(w) * beta)
    return w_bar, h_bar


def ramp(w, h):
    """Colour ramps: red along x, green along y, blue against red; every level 0..255 occurs."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.int64)
    r = xs * 255 // max(w - 1, 1)
    g = ys * 255 // max(h - 1, 1)
    b = 255 - r
    return np.stack([r, g, b], axis=-1)


def rings(w, h, step):
    """Concentric rings around the centre, `step` squared-pixels wide, tinted by ring parity."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.int64)
    cx, cy = w // 2, h // 2
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    band = (d2 // step) % 2
    base = ramp(w, h)
    return np.where(band[..., None] == 1, 255 - base, base)


def checker(w, h, cell):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.int64)
    on = ((xs // cell) + (ys // cell)) % 2
    base = ramp(w, h)
    return np.where(on[..., None] == 1, 40 + base * 175 // 255, 215 - base * 175 // 255)


def mixed(w, h, cell, step):
    """A checker left, rings right, a ramp strip along the bottom: edges, curves and flat gradients."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.int64)
    img = np.where((xs < w // 2)[..., None], checker(w, h, cell), rings(w, h, step))
    return np.where((ys >= h - max(h // 8, 1))[..., None], ramp(w, h), img)


def strip(w):
    """One row: a ramp with a hard step every 100 pixels."""
    xs = np.arange(w, dtype=np.int64)
    r = xs * 255 // max(w - 1, 1)
    g = np.where((xs // 100) % 2 == 1, 255, 0)
    b = 255 - r
    return np.stack([r, g, b], axis=-1)[None, :, :]


IMAGES = {
    "free-448x448.png": lambda: mixed(448, 448, 28, 6000),
    "free-640x480.png": lambda: mixed(640, 480, 32, 9000),
    "free-1024x768.png": lambda: mixed(1024, 768, 64, 40000),
    "min-96x64.png": lambda: mixed(96, 64, 8, 600),
    "pad-1000x700.png": lambda: mixed(1000, 700, 50, 40000),
    "pad-777x513.png": lambda: mixed(777, 513, 27, 12000),
    "max-2600x1800.png": lambda: mixed(2600, 1800, 130, 600000),
    "strip-1000x1.png": lambda: strip(1000),
    "cap-3000x2200.png": lambda: mixed(3000, 2200, 150, 800000),
    "small-200x200.png": lambda: mixed(200, 200, 25, 3000),
}
def rgba(w, h, cell, step):
    """`mixed` colour with an alpha channel that ramps 0..255 along x: every alpha level occurs."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.int64)
    alpha = xs * 255 // max(w - 1, 1)
    return np.concatenate([mixed(w, h, cell, step), alpha[..., None]], axis=-1)


INKLING_IMAGES = {
    "pad-641x401.png": lambda: mixed(641, 401, 41, 9000),
    "rgba-320x200.png": lambda: rgba(320, 200, 20, 3000),
    "free-1280x720.png": lambda: mixed(1280, 720, 80, 150000),
    "tall-70x1500.png": lambda: mixed(70, 1500, 10, 2000),
}
INKLING_ALIGN = 40
GLM_ONLY = {"cap-3000x2200.png"}
MC_ONLY = {"small-200x200.png"}


def main():
    OUT.mkdir(exist_ok=True)
    total = 0
    for name, make in IMAGES.items():
        a = np.clip(make(), 0, 255).astype(np.uint8)
        img = Image.fromarray(a)
        assert img.mode == "RGB", img.mode
        w, h = img.size
        stem = name[: -len(".png")]
        assert stem.endswith(f"{w}x{h}"), (name, w, h)
        path = OUT / name
        img.save(path, optimize=True)
        total += path.stat().st_size
        if name in GLM_ONLY or name in MC_ONLY:
            seat = "glm5v" if name in GLM_ONLY else "minicpmv4_7"
            print(f"{name}\t{w}x{h}\t{path.stat().st_size} B\t({seat} only: no Qwen plan)")
            continue
        w_bar, h_bar = plan(w, h)
        print(f"{name}\t{w}x{h}\t{path.stat().st_size} B\t-> {w_bar}x{h_bar} ({w_bar // ALIGN}x{h_bar // ALIGN} tokens)"
              f" {'copied' if (w, h) == (w_bar, h_bar) else 'stretched'}")
    print(f"total\t{total} B")
    ink_total = 0
    for name, make in INKLING_IMAGES.items():
        a = np.clip(make(), 0, 255).astype(np.uint8)
        img = Image.fromarray(a)
        assert img.mode == ("RGBA" if a.shape[2] == 4 else "RGB"), img.mode
        w, h = img.size
        assert name[: -len(".png")].endswith(f"{w}x{h}"), (name, w, h)
        path = OUT / name
        img.save(path, optimize=True)
        ink_total += path.stat().st_size
        nx, ny = -(-w // INKLING_ALIGN), -(-h // INKLING_ALIGN)
        print(f"{name}\t{w}x{h}\t{path.stat().st_size} B\t-> {nx * INKLING_ALIGN}x{ny * INKLING_ALIGN} ({nx}x{ny} tokens) (inkling2v only)")
    print(f"inkling total\t{ink_total} B")
    return 0 if total < 200 * 1024 and ink_total < 100 * 1024 else 1


if __name__ == "__main__":
    sys.exit(main())
