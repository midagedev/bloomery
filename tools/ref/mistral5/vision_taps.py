#!/usr/bin/env python3
"""Oracle taps for Mistral 5 Nano's image input (NemoChonk-Nano-95B-A7B-Preview), family `mistral5`.

The image path of Mistral's vLLM fork, run in plain torch beside `dump_taps.py` (the text model's oracle, whose `Oracle` this
file reuses for the language-model passes):

  * preprocessing: mistral-common's own `ImageEncoder` (REF mistral_common/tokens/tokenizers/image.py: the grid rule, the
    original image stretched to `cols*28 x rows*28` by `cv2.resize(INTER_CUBIC)` on float32, `(x/255 - mean)/std` in f32) and the
    prompt's ids from its tekken tokenizer; nothing of this is re-implemented here.
  * tower: REF vllm/model_executor/models/pixtral.py `VisionTransformer.forward_packed` (patch convolution as one linear over
    the patches, `ln_pre`, 30 blocks of pre-norm attention with 2D RoPE and a gated SiLU MLP), `_process_image_input`
    (`pre_mm_projector_norm`, then `PatchMerger` = unfold 2x2 and one linear, then `VisionLanguageAdapter`: linear, GELU (tanh:
    REF mistral_large5/nvidia/model.py:1239-1246), linear). A standalone RMSNorm rounds twice (as `dump_taps.rms_two_round`),
    every linear is a bf16 GEMM with fp32 accumulation (cuBLAS, TF32 off), the rotation is the fork's complex multiply in fp32 and
    rounds to bf16, attention is torch's SDPA on bf16 (the fork's `MMEncoderAttention`; its backend is a free choice of the
    platform, the tap band covers it).
  * embedding rows: only the `[IMG]` positions take the adapter's rows (REF pixtral.py:363-375 `select_token_id`, vLLM's
    `embed_input_ids` with `is_multimodal`); `[IMG_BREAK]` and `[IMG_END]` keep the text model's own embeddings.

For each image `NAME=path` the dump writes `NAME.safetensors` (+ `NAME.json`) holding, besides `dump_taps.py`'s own keys
(`prompt_ids`, `gen_ids`, `passK.*`): `image` [3,H,W] f32 (mistral-common's processed array), `grid` [2] i32 (columns, rows),
`patch_embed`, `ln_pre`, `blk.B` (each block's output), `pre_norm` [n_patches, 2048] f32 holding bf16 values in the tower's raster
patch order, `merged` [n_tokens, 2048], `adapter` [n_tokens, 3072] (the rows the `[IMG]` positions take), `img_break` [3072].
Blocks are tapped every block for images of at most 512 patches and every fourth plus the last above that.

usage:
  vision_taps.py dump --model DIR --image NAME=PATH [--image ...] --out DIR [--question TEXT] [--steps 4] [--tekken PATH] [--no-lm] [--acts on|off]
                      [--mutate patch_order|rope_swap|merge_order|no_pre_norm|norm_eps|norm_eps_big]

Mutations (FAIL-first checks, tower taps only, never used for a published dump; each is one plausible port defect of the tower):
  patch_order  each patch flattened (ph, pw, C) where the patch convolution's weight reads (C, ph, pw)
  rope_swap    the 2D RoPE's row and column halves of a head swapped
  merge_order  the merger's 2x2 block read (channel, kx, ky) where unfold reads (channel, ky, kx)
  no_pre_norm  the pre-projector RMS norm left out
  norm_eps     every tower RMS norm's epsilon 1e-4 where the reference's is 1e-5 (the gate measured 2.6 times its controls at the first block's
               output, under the 4 it refuses above: the first norm's input has a mean square of 1e-3 to 0.2, the later ones 0.2 and up)
  norm_eps_big every tower RMS norm's epsilon 1e-2: the first norm's output moves by about 10 % on a median patch
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import dump_taps as dt  # noqa: E402  (sets TF32 off, deterministic algorithms)

try:
    import cv2  # noqa: F401
except ImportError:  # opencv is installed privately beside the oracle venv, never into it (its numpy stays the venv's)
    sys.path.append(os.environ.get("VISION_PYLIB", "/root/chonk/vision/pylib"))
    import cv2  # noqa: F401

from PIL import Image  # noqa: E402

BF16, F32, DEV = torch.bfloat16, torch.float32, "cuda"
IMG, IMG_BREAK, IMG_END = 10, 12, 13  # params.json vision_encoder.image_*_token_id
INST, END_INST = 3, 4  # [INST], [/INST]
TEKKEN = "/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json"
# The default-effort header of a chat: `[BOS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` (the model's template puts it
# into every prompt), encoded here with the file's own tekken. PIN(2026-12-18): a first version of this script copied the tokenizer round's
# fixture ids (`fixture-ids.json` `plain-default-high`), which are the FIXTURE vocabulary's ids and spell nonsense in the real tekken;
# found when the product CLI's prompt ids were compared with the frozen sets' `prompt_ids`, and every set re-dumped.
BOS, MODEL_SETTINGS, END_MODEL_SETTINGS = 1, 36, 37
SETTINGS_TEXT = '{"reasoning_effort": "high"}'


def rms(x, w, eps):
    return dt.rms_two_round(x, w, eps)


def freqs_table(head_dim, side, theta):
    """REF pixtral.py:964-989 `precompute_freqs_cis_2d`, as the real view the model indexes (`VisionTransformer.freqs_cis`)."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    h, w = torch.arange(side), torch.arange(side)
    fh = torch.outer(h, freqs[::2]).float()
    fw = torch.outer(w, freqs[1::2]).float()
    f2d = torch.cat([fh[:, None, :].repeat(1, side, 1), fw[None, :, :].repeat(side, 1, 1)], dim=-1)
    return torch.view_as_real(torch.polar(torch.ones_like(f2d), f2d))


def rotate(x, freqs_cis):
    """REF pixtral.py:1007-1019 `_apply_rotary_emb_vit_complex`: x [1, n, heads, 128] bf16, freqs_cis [n, 64, 2] f32."""
    freqs = torch.view_as_complex(freqs_cis)[None, :, None, :]
    x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(x_ * freqs).flatten(3).type_as(x)


class Tower:
    """The tower of a consolidated folder, weights on the card as bf16."""

    def __init__(self, folder, log=print, mutate=None):
        self.f = folder
        self.mutate = mutate
        v = folder.params["vision_encoder"]
        self.v = v
        assert v["hidden_size"] == 2048 and v["num_attention_heads"] == 16 and v["patch_size"] == 14 and v["spatial_merge_size"] == 2
        assert v["add_pre_mm_projector_layer_norm"] and v["adapter_bias"] is False and v["projector_gelu_tanh_approximate"] is True
        self.n_layer, self.dim, self.heads, self.ff = v["num_hidden_layers"], v["hidden_size"], v["num_attention_heads"], v["intermediate_size"]
        self.hd, self.patch, self.merge = self.dim // self.heads, v["patch_size"], v["spatial_merge_size"]
        self.eps = {"norm_eps": 1e-4, "norm_eps_big": 1e-2}.get(mutate, 1e-5)  # TransformerBlock RMSNorm(eps=1e-5); the pre-projector norm takes the text model's rms_norm_eps = norm_eps
        assert folder.params["norm_eps"] == 1e-5
        t0 = time.time()
        g = lambda n: folder.get(n).to(DEV)
        self.patch_w = g("vision_encoder.patch_conv.weight").reshape(self.dim, -1)
        self.ln_pre = g("vision_encoder.ln_pre.weight")
        self.layers = []
        for b in range(self.n_layer):
            p = f"vision_encoder.transformer.layers.{b}."
            self.layers.append(dict(
                an=g(p + "attention_norm.weight"),
                wqkv=torch.cat([g(p + "attention.wq.weight"), g(p + "attention.wk.weight"), g(p + "attention.wv.weight")], 0),
                wo=g(p + "attention.wo.weight"),
                fn=g(p + "ffn_norm.weight"),
                w13=torch.cat([g(p + "feed_forward.w1.weight"), g(p + "feed_forward.w3.weight")], 0),  # gate then up (MergedColumnParallelLinear)
                w2=g(p + "feed_forward.w2.weight"),
            ))
        self.pre_mm = g("pre_mm_projector_norm.weight")
        self.merge_w = g("patch_merger.merging_layer.weight")
        self.w_in = g("vision_language_adapter.w_in.weight")
        self.w_out = g("vision_language_adapter.w_out.weight")
        self.freqs = freqs_table(self.hd, v["image_size"] // self.patch, v["rope_theta"]).to(DEV)
        torch.cuda.synchronize()
        log(f"[tower] {self.n_layer} blocks on the card in {time.time() - t0:.1f} s")

    def forward(self, image, taps, all_blocks):
        """image [3,H,W] f32 (mistral-common's array). Returns the adapter's rows [n_tokens, out] bf16."""
        p, m = self.patch, self.merge
        _, H, W = image.shape
        rows, cols = H // p, W // p
        img = image.to(DEV)
        # REF pixtral.py:1824-1855 pack_image_patches: row-major patches, each flattened (C, ph, pw); the model casts to the weight's dtype
        order = (1, 3, 2, 4, 0) if self.mutate == "patch_order" else (1, 3, 0, 2, 4)
        patches = img[:, : rows * p, : cols * p].reshape(3, rows, p, cols, p).permute(*order).reshape(rows * cols, 3 * p * p).to(BF16)
        x = F.linear(patches, self.patch_w)
        taps["patch_embed"] = x.float().cpu()
        x = rms(x, self.ln_pre, self.eps)
        taps["ln_pre"] = x.float().cpu()
        pos = np.indices((rows, cols)).reshape(2, -1).T
        freqs = self.freqs[torch.as_tensor(pos[:, 0], device=DEV), torch.as_tensor(pos[:, 1], device=DEV)]
        if self.mutate == "rope_swap":  # [n, 64 pairs, 2]: the first 32 pairs turn by the row, the last 32 by the column
            freqs = torch.cat([freqs[:, self.hd // 4 :], freqs[:, : self.hd // 4]], dim=1)
        x = x.unsqueeze(0)
        n = rows * cols
        for b, L in enumerate(self.layers):
            a = rms(x, L["an"], self.eps)
            qkv = F.linear(a, L["wqkv"])
            q, k, v = qkv.chunk(3, dim=-1)
            q, k, v = (t.reshape(1, n, self.heads, self.hd) for t in (q, k, v))
            q, k = rotate(q, freqs), rotate(k, freqs)
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))  # non-causal, scale 128^-0.5
            o = o.transpose(1, 2).reshape(1, n, self.dim)
            h = x + F.linear(o, L["wo"])
            gu = F.linear(rms(h, L["fn"], self.eps), L["w13"])
            act = (F.silu(gu[..., : self.ff].float()) * gu[..., self.ff :].float()).to(BF16)  # SiluAndMul: one rounding
            x = h + F.linear(act, L["w2"])
            if all_blocks or b % 4 == 3 or b == self.n_layer - 1:
                taps[f"blk.{b}"] = x[0].float().cpu()
        x = x[0]
        if self.mutate != "no_pre_norm":
            x = rms(x, self.pre_mm, self.eps)  # REF pixtral.py:716-718, eps = the text model's rms_norm_eps
        taps["pre_norm"] = x.float().cpu()
        # REF pixtral.py:1425-1530 PatchMerger.permute: unfold 2x2 stride 2 of the (d, h, w) grid; K = (channel, ky, kx), blocks in raster order
        grid = x.reshape(rows, cols, self.dim).permute(2, 0, 1)[None]
        sub = F.unfold(grid, kernel_size=m, stride=m).view(1, self.dim, m, m, -1)[0]
        if self.mutate == "merge_order":
            sub = sub.transpose(1, 2)
        mg = F.linear(sub.reshape(-1, sub.shape[-1]).t().contiguous(), self.merge_w)
        taps["merged"] = mg.float().cpu()
        ad = F.linear(F.gelu(F.linear(mg, self.w_in), approximate="tanh"), self.w_out)
        taps["adapter"] = ad.float().cpu()
        return ad


class ImageEmb:
    """The text model's embedding table with the adapter's rows at the `[IMG]` positions of one pending prompt."""

    def __init__(self, base):
        self.base, self.pending = base, None
        self.dtype, self.shape = base.dtype, base.shape

    def __getitem__(self, idx):
        rows = self.base[idx]
        if self.pending is not None:
            ids = idx.tolist()
            at = [i for i, t in enumerate(ids) if t == IMG]
            assert len(at) == self.pending.shape[0], f"{len(at)} [IMG] positions for {self.pending.shape[0]} adapter rows"
            rows = rows.clone()
            rows[torch.as_tensor(at)] = self.pending.to(rows.dtype)
            self.pending = None
        return rows


def mistral_tokenizer(path):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(path)


def image_ids(enc, tek, img, question):
    """The chat `[INST] <image> <question> [/INST]` of the tokenizer round's goldens (`image-turn`: the image before the text)."""
    from mistral_common.protocol.instruct.chunk import ImageChunk

    e = enc(ImageChunk(image=img))
    text = tek.encode(question, bos=False, eos=False)
    assert (tek.id_to_piece(BOS), tek.id_to_piece(MODEL_SETTINGS), tek.id_to_piece(END_MODEL_SETTINGS)) == ("<s>", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")
    header = [BOS, MODEL_SETTINGS] + tek.encode(SETTINGS_TEXT, bos=False, eos=False) + [END_MODEL_SETTINGS]
    assert tek.decode(header[2:-1]) == SETTINGS_TEXT, tek.decode(header[2:-1])
    ids = header + [INST] + e.tokens + text + [END_INST]
    return ids, e


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--model", required=True)
    d.add_argument("--image", action="append", required=True, help="NAME=PATH")
    d.add_argument("--out", required=True)
    d.add_argument("--question", default="Describe this image.")
    d.add_argument("--steps", type=int, default=4)
    d.add_argument("--tekken", default=TEKKEN)
    d.add_argument("--no-lm", action="store_true", help="the tower's taps only (no text model pass)")
    d.add_argument("--acts", choices=["on", "off"], default="on", help="the text model's MXFP8 activation quantization (dump_taps.py's)")
    d.add_argument("--weights", choices=["stored", "mxfp8"], default="stored", help="the text model's dense weights (dump_taps.py's)")
    d.add_argument("--mutate", choices=["patch_order", "rope_swap", "merge_order", "no_pre_norm", "norm_eps", "norm_eps_big"], default=None)
    a = ap.parse_args()

    folder = dt.Folder(a.model)
    mt = mistral_tokenizer(a.tekken)
    enc, tek = mt.instruct_tokenizer.image_encoder, mt.instruct_tokenizer.tokenizer
    cfg = enc.image_config
    assert (cfg.image_patch_size, cfg.max_image_size, cfg.spatial_merge_size) == (14, 1540, 2), cfg
    assert a.mutate is None or a.no_lm, "a mutation changes the tower only: dump it with --no-lm"
    tower = Tower(folder, mutate=a.mutate)
    brk = folder.get("tok_embeddings.weight")[IMG_BREAK].to(DEV)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    prompts = {}
    for spec in a.image:
        name, path = spec.split("=", 1)
        img = Image.open(path)
        mode = img.mode
        ids, e = image_ids(enc, tek, img, a.question)
        cols, rows = e.tokens.count(IMG) // max(e.tokens.count(IMG_BREAK) + 1, 1), e.tokens.count(IMG_BREAK) + 1
        arr = torch.from_numpy(np.ascontiguousarray(e.image))
        assert arr.dtype == torch.float32 and arr.shape[1] == rows * 28 and arr.shape[2] == cols * 28, (arr.shape, cols, rows)
        taps = {}
        t0 = time.time()
        adapter = tower.forward(arr, taps, all_blocks=(arr.shape[1] // 14) * (arr.shape[2] // 14) <= 512)
        torch.cuda.synchronize()
        print(f"[{name}] {path} mode {mode} {img.size[0]}x{img.size[1]}: grid {cols}x{rows}, {adapter.shape[0]} rows, tower {time.time() - t0:.2f} s", flush=True)
        taps["image"], taps["grid"] = arr, torch.tensor([cols, rows], dtype=torch.int32)
        taps["img_break"] = brk.float().cpu()
        made[name] = dict(taps=taps, adapter=adapter.cpu(), mode=mode, size=list(img.size), cols=cols, rows=rows)
        prompts[name] = dict(ids=ids)
    # beside the dump dir, not in it: freeze-taps.sh takes every *.json of the dump dir for a prompt's manifest
    prompts_file = out_dir.parent / f"{out_dir.name}.prompts.json"
    prompts_file.write_text(json.dumps(prompts))
    from safetensors.torch import load_file, save_file

    if a.no_lm:
        src = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        for name, m in made.items():
            t = {k: v.contiguous() for k, v in m["taps"].items()}
            t["adapter"] = t["adapter"].contiguous()
            t["prompt_ids"] = torch.tensor(prompts[name]["ids"], dtype=torch.int32)
            save_file(t, str(out_dir / f"{name}.safetensors"))
            # the shape freeze-taps.sh reads: the dumper's own hash (the text oracle's pin), and the path of this dump
            dump_src = hashlib.sha256(Path(dt.__file__).read_bytes()).hexdigest()
            (out_dir / f"{name}.json").write_text(json.dumps(dict(
                prompt=name, n_prompt=len(prompts[name]["ids"]), source_sha256=dump_src,
                path=dict(streams="bf16", acts="on", mid="fp32", mutate=a.mutate),
                vision=dict(vision_source_sha256=src, image=name, mode=m["mode"], size=m["size"], cols=m["cols"], rows=m["rows"], tower_only=True, mutate=a.mutate)), indent=1))
        return

    registry = {tuple(prompts[n]["ids"]): made[n]["adapter"] for n in made}

    class Vision(dt.Oracle):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.img_emb = ImageEmb(self.emb)
            self.emb = self.img_emb

        def run(self, ids, pos0, st, all_pos=False):
            rows = registry.get(tuple(ids)) if pos0 == 0 else None
            self.img_emb.pending = rows
            return super().run(ids, pos0, st, all_pos)

    del tower
    torch.cuda.empty_cache()
    dt.Oracle = Vision
    ns = argparse.Namespace(
        model=a.model, prompts=str(prompts_file), out=str(out_dir), which=",".join(made), steps=a.steps, streams="auto", acts=a.acts,
        mid="fp32", weights=a.weights, mutate=None, indexer="auto", no_big=True, idx_ref=dt.Opts.idx_ref, idx_work=dt.Opts.idx_work, idx_deepgemm=dt.Opts.idx_deepgemm,
        idx_scorer="auto", all_pos_p8=False, timing=False, feed_from=None)
    dt.cmd_dump(ns)
    src = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name, m in made.items():
        f = out_dir / f"{name}.safetensors"
        t = load_file(str(f))
        t.update({k: v.contiguous() for k, v in m["taps"].items()})
        save_file(t, str(f))
        j = json.loads((out_dir / f"{name}.json").read_text())
        text = tek.decode(j["gen_ids"][: a.steps], **{}) if hasattr(tek, "decode") else None
        print(f"[{name}] greedy continuation: {text!r}")
        j["vision"] = dict(generated_text=text, vision_source_sha256=src, image=name, mode=m["mode"], size=m["size"], cols=m["cols"], rows=m["rows"], question=a.question,
                           mistral_common=__import__("mistral_common").__version__, cv2=cv2.__version__, tower="torch transcription of pixtral.py (see this file's docstring)")
        (out_dir / f"{name}.json").write_text(json.dumps(j, indent=1))
        print(f"[{name}] vision taps added to {f}")


if __name__ == "__main__":
    main()
