#!/usr/bin/env python3
"""mlx-ink2-media.py — mlx-lm's own Inkling 2 over the oracle's image request: the pin of
`gate_metal_inkling2_media`'s `first_ids` and `text_ids` clauses.

    tools/mlx-ink2-media.py <folder> --data DIR [--steps N] [--text] --out FILE
    tools/mlx-ink2-media.py --self-test

`<folder>` is an Inkling 2 MLX folder (`mlx-community/Inkling-2-Mini-4bit`), loaded with mlx-lm
as it is stored: the 4-bit weights and mlx-lm's own arithmetic. The pin is another engine's
answer to the same request, read by the gate's margin rule, not an f32 dump.

The request is the oracle's (`DIR/ref_inkling2_vis_chatids_i1`: llama-server's 192 chat ids of
`tools/ref/clefvis/requests-inkling2.jsonl`, the picture's 160 pad ids at 14..174, its
`# span` line) and the picture's rows are the frozen tower's (`DIR/ref_inkling2_vis_taps`,
`vis-640x400_embd.0.f32`: mtmd's final embeddings, 160 rows of 2304 f32, the rows llama-server
hands its text model). The prompt's input embeddings are built as mlx-lm's own
`Model.embed_inputs` builds them: the ids' embedded and normed rows (`TextModel.embed`) with the
picture's rows put over its pads' rows, cast to the embeddings' dtype. The prompt runs once,
then the model's own greedy pick is fed back `--steps` times (16 unset).

`--text` is the calibration request: the same ids with the span's pad ids taken out (the text
around the picture), no rows; the same rule read on it says whether the instrument holds on text.

FILE:

    version 1
    family inkling2-media | inkling2-media-text
    prompt <ids>
    span <first> <len>            (the image request only)
    rows_sha256 <sha256 of the f32 bytes put over the pads>   (the image request only)
    ids_sha256 <sha256 of the prompt's ids as u32 little-endian>
    steps <N>
    ids <pick>,<pick>,...          (N picks: after the prompt, then after each fed pick)
    margins <m>,<m>,...            (top-1 minus top-2 logit of each pick's row, after the softcap)
"""

import argparse
import hashlib
import pathlib
import struct
import sys

CHATIDS = "ref_inkling2_vis_chatids_i1"
TAPS = "ref_inkling2_vis_taps"
PICTURE = "vis-640x400"
WIDTH = 2304
PAD = 200_054


def read_span(manifest: pathlib.Path) -> tuple[int, int]:
    """The one `# span` line of a chat-ids set: (first index, length)."""
    spans = [
        line.split("\t")
        for line in manifest.read_text().splitlines()
        if line.startswith("# span\t")
    ]
    if len(spans) != 1:
        raise SystemExit(f"mlx-ink2-media: {manifest}: {len(spans)} `# span` lines, want 1")
    f = spans[0]
    # `# span\tindex image at len nx ny n_pos start_pos end_pos`
    if f[2] != PICTURE:
        raise SystemExit(f"mlx-ink2-media: {manifest}: the span is {f[2]!r}, want {PICTURE!r}")
    return int(f[3]), int(f[4])


def read_request(data: pathlib.Path):
    """The oracle's ids, the picture's span and its frozen rows (f32 bytes)."""
    ids_raw = (data / CHATIDS / "ids.0.i32").read_bytes()
    ids = list(struct.unpack(f"<{len(ids_raw) // 4}i", ids_raw))
    at, n = read_span(data / CHATIDS / "MANIFEST.tsv")
    rows = (data / TAPS / f"{PICTURE}_embd.0.f32").read_bytes()
    check_request(ids, at, n, rows)
    return ids, at, n, rows


def check_request(ids: list[int], at: int, n: int, rows: bytes) -> None:
    """Every refusal of a request the pin is not made from, by name."""
    if any(t != PAD for t in ids[at : at + n]) or len(ids) < at + n:
        raise SystemExit(f"mlx-ink2-media: the span {at}..{at + n} is not {n} pad ids {PAD}")
    if PAD in ids[:at] + ids[at + n :]:
        raise SystemExit("mlx-ink2-media: a pad id outside the span")
    if len(rows) != n * WIDTH * 4:
        raise SystemExit(f"mlx-ink2-media: {len(rows)} row bytes for {n} rows of {WIDTH} f32")


def text_ids(ids: list[int], at: int, n: int) -> list[int]:
    """The calibration request: the ids around the span."""
    return ids[:at] + ids[at + n :]


def margin(row) -> float:
    """Top-1 minus top-2 of a logits row (a 1-D numpy array)."""
    import numpy as np

    top = np.partition(row, -2)[-2:]
    return float(top[1] - top[0])


def run(folder: str, ids: list[int], span, rows: bytes | None, steps: int):
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models import cache as mlx_cache
    from mlx_lm.utils import load

    model, _ = load(folder)
    lm = model.model.language_model
    x = mx.array([ids])
    emb = lm.embed(x)
    if rows is not None:
        at, n = span
        image = mx.array(np.frombuffer(rows, dtype="<f4").reshape(n, WIDTH)).astype(emb.dtype)
        emb = mx.concatenate([emb[:, :at], image[None], emb[:, at + n :]], axis=1)
    cache = mlx_cache.make_prompt_cache(model)
    logits = model(x, cache=cache, input_embeddings=emb)[0, -1]
    picks, margins = [], []
    for step in range(steps):
        row = np.array(logits.astype(mx.float32))
        pick = int(row.argmax())
        picks.append(pick)
        margins.append(margin(row))
        if step + 1 < steps:
            logits = model(mx.array([[pick]]), cache=cache)[0, -1]
    return picks, margins


def pin_text(family, ids, span, rows, picks, margins) -> str:
    raw = struct.pack(f"<{len(ids)}I", *ids)
    lines = ["version 1", f"family {family}", f"prompt {len(ids)}"]
    if span is not None:
        lines.append(f"span {span[0]} {span[1]}")
        lines.append(f"rows_sha256 {hashlib.sha256(rows).hexdigest()}")
    lines += [
        f"ids_sha256 {hashlib.sha256(raw).hexdigest()}",
        f"steps {len(picks)}",
        "ids " + ",".join(str(p) for p in picks),
        "margins " + ",".join(f"{m:.6f}" for m in margins),
    ]
    return "\n".join(lines) + "\n"


def self_test() -> None:
    ids = [1, 2] + [PAD] * 3 + [7]
    check_request(ids, 2, 3, bytes(3 * WIDTH * 4))
    assert text_ids(ids, 2, 3) == [1, 2, 7]
    for bad in ([1, PAD] + [PAD] * 3 + [7], [1, 2, PAD, 9, PAD, 7]):
        try:
            check_request(bad, 2, 3, bytes(3 * WIDTH * 4))
        except SystemExit:
            continue
        raise AssertionError(f"{bad} was taken")
    try:
        check_request(ids, 2, 3, bytes(4))
        raise AssertionError("short rows were taken")
    except SystemExit:
        pass
    import numpy as np

    assert abs(margin(np.array([0.0, 3.0, 1.5, -2.0])) - 1.5) < 1e-9
    text = pin_text("inkling2-media", ids, (2, 3), bytes(8), [5, 6], [1.0, 0.25])
    assert "span 2 3" in text and "ids 5,6" in text and "margins 1.000000,0.250000" in text
    print("mlx-ink2-media: self-test ok")


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder")
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--text", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ids, at, n, rows = read_request(pathlib.Path(a.data))
    if a.text:
        family, prompt, span, put = "inkling2-media-text", text_ids(ids, at, n), None, None
    else:
        family, prompt, span, put = "inkling2-media", ids, (at, n), rows
    picks, margins = run(a.folder, prompt, span, put, a.steps)
    text = pin_text(family, prompt, span, put, picks, margins)
    pathlib.Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
