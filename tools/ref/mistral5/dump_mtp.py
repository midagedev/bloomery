#!/usr/bin/env python3
"""The next-token (MTP) block of the Mistral 5 Nano checkpoint as a plain-torch transcription of the reference
(`vllm/model_executor/models/mistral/mistral_large5/nvidia/mtp.py`), beside `dump_taps.py`'s trunk, which it imports and
does not edit (that file's sha256 is the frozen trunk sets' build).

    dump_mtp.py dump --model M --prompts prompts.json --out DIR [--which p8,p64,p300] [--depth 3]
    dump_mtp.py accept --model M --ids FILE --prompt-len P

`dump`, per prompt: the trunk's pass over the prompt (`dump_taps.Oracle.run`, every position's final-normed readout row),
the draft's pass over the prompt's positions (row p reads the readout row at p and the id at p + 1, the last row the trunk's
argmax after the prompt), then the drafts of depth 2..D, each reading the step before's output row and drafted id at the next
position (REF `spec_decode/target_dependent_ar/speculator.py:330-354`, `mtp.py:276-297`). Writes `<prompt>.safetensors`
(`mtp.out.d<j>` [dim] and `mtp.logits.d<j>` [vocab] for j = 1..D, `mtp.draft_ids` [D], `mtp.out_all` [T, dim] the prompt pass's
output rows, `trunk.first`, `prompt_ids`) and `<prompt>.json` (`source_sha256` this file's, `path` as `freeze-taps.sh` reads it).

`accept`: the depth-1 acceptance over a token sequence (an engine's greedy walk, ids apart by anything not a digit): one trunk
pass over it, one draft pass over its positions; the draft at position p is kept when its argmax is the id at p + 2. Prints the
rate over the walk past the prompt (positions P - 1 .. T - 3) and over every position.

The block (REF mtp.py:120-182, 276-297, the checkpoint's `mtp_*` names): x = eagle_linear([norm_e(embed(t)) | norm_h(h)])
(MXFP8 weights and activations as the trunk's FP8 linears); residual = x; attn = SparseMQA(input_layernorm(x)) with its own
cache of bf16 K/V rows (params `mtp.dsa.fp8_kv_cache` false: no row quantization) and every row listed below `dsa.topk`
positions (refused past it); normed_ffn, residual = post_attention_layernorm(attn, residual) (the fused add rounds the sum to
bf16); routed on shortcut_norm(x), the shared expert on normed_ffn (`dump_taps.Oracle.moe_ffn`); ffn = bf16(routed + shared);
out = norm(ffn, residual).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import dump_taps as dt  # noqa: E402
from dump_taps import BF16, DEV, F32, LOG2E, Opts, Oracle, argmax_first, fp8_lin, rms_two_round, wide_read  # noqa: E402

MTP = "mtp_layers.0."


class Draft:
    """The draft block's weights on the card and its cache of K/V rows."""

    def __init__(self, o, ctx):
        self.o = o
        w = o._w
        a = MTP + "attention."
        self.norm_e = w("mtp_norm_e.weight")
        self.norm_h = w("mtp_norm_h.weight")
        self.norm = w("mtp_norm.weight")
        self.linear = o._fp8("mtp_linear")
        self.attn_norm = w(MTP + "attention_norm.weight")
        self.ffn_norm = w(MTP + "ffn_norm.weight")
        b = dt.Blk()
        b.mi = "mtp"
        b.wqkv = torch.cat([o._fp8(a + n) for n in ("wq", "wk", "wv")])
        b.wo = o._fp8(a + "wo")
        b.sc_norm = w(MTP + "shortcut_moe_pre_norm.weight")
        b.gate = w(MTP + "gate.weight")
        b.rbias = w(MTP + "router_biases").float()
        b.down = w(MTP + "routed_expert_down_proj.weight")
        b.rnorm = w(MTP + "routed_expert_norm.weight")
        b.up = w(MTP + "routed_expert_up_proj.weight")
        b.sh1 = o._fp8(MTP + "shared_experts.w1")
        b.sh2 = o._fp8(MTP + "shared_experts.w2")
        b.ex_prefix = MTP + "experts."
        self.b = b
        mtp = o.p.get("mtp") or {}
        assert not mtp.get("dsa", {}).get("fp8_kv_cache", False), "the transcription keeps bf16 K/V rows (mtp.dsa.fp8_kv_cache false)"
        self.ctx = ctx
        self.K = torch.zeros(ctx, 256, dtype=BF16, device=DEV)
        self.V = torch.zeros(ctx, 256, dtype=BF16, device=DEV)

    def attn(self, xn, pos0):
        """SparseMQA of rows at positions pos0 .. pos0 + T - 1 over the cache rows below each (every row listed: the
        transcription stops at dsa.topk positions, as dump_taps.Oracle.dsa's dense branch)."""
        T = xn.shape[0]
        if pos0 + T > self.o.topk or pos0 + T > self.ctx:
            raise NotImplementedError(f"draft rows to position {pos0 + T}: the transcription lists every row, up to dsa.topk {self.o.topk}")
        qkv = fp8_lin(xn, self.b.wqkv)
        q = qkv[:, :4096].reshape(T, 16, 256)
        self.K[pos0 : pos0 + T] = qkv[:, 4096:4352]
        self.V[pos0 : pos0 + T] = qkv[:, 4352:]
        L = pos0 + T
        s = torch.einsum("thd,ld->thl", q.float(), self.K[:L].float()) * float((256**-0.5) * LOG2E)
        pos = torch.arange(pos0, pos0 + T, device=DEV)[:, None, None]
        s = s.masked_fill(torch.arange(L, device=DEV)[None, None, :] > pos, float("-inf"))
        m = s.amax(-1, keepdim=True)
        p = torch.exp2(s - m)
        den = p.sum(-1, keepdim=True)
        acc = torch.einsum("thl,ld->thd", p.to(BF16).float(), self.V[:L].float())
        o = (acc / den).to(BF16).reshape(T, 4096)
        return fp8_lin(o, self.b.wo)

    @torch.no_grad()
    def forward(self, toks, h, pos0):
        """The block over rows at positions pos0 ..: row i reads id toks[i] and hidden row h[i] ([T, dim]); its output rows
        [T, dim] bf16 (REF mtp.py:276-297)."""
        o = self.o
        e = o.emb[torch.as_tensor(toks)].to(DEV)
        en = rms_two_round(e, self.norm_e, o.eps)
        hn = rms_two_round(h.to(DEV).to(BF16), self.norm_h, o.eps)
        x = fp8_lin(torch.cat([en, hn], -1), self.linear)
        ao = self.attn(rms_two_round(x, self.attn_norm, o.eps), pos0)
        r1 = (ao.float() + x.float()).to(BF16)
        nf = rms_two_round(r1, self.ffn_norm, o.eps)
        routed_in = rms_two_round(x, self.b.sc_norm, o.eps)
        taps = dict(router_ids={}, router_w={}, router_margin={})
        ffn = o.moe_ffn(self.b, nf, routed_in, taps, "mtp").to(BF16)
        r2 = (ffn.float() + r1.float()).to(BF16)
        return rms_two_round(r2, self.norm, o.eps)

    def logits(self, rows):
        return torch.mm(rows, self.o.head.t(), out_dtype=F32)


def trunk_rows(o, ids):
    """The trunk's pass over ids from position 0: every position's final-normed readout row [T, dim] and the argmax after the
    last (dump_taps.Oracle.run with every position's streams kept)."""
    st = o.new_state()
    taps = o.run(ids, 0, st, all_pos=True)
    last = max(taps["resid_all"])
    x = taps["resid_all"][last].to(DEV).to(o.sdt)
    h = wide_read(x, o.ro_logit, o.norm_w, o.eps)
    assert torch.equal(h[-1].float().cpu(), taps["final_hidden"]), "the readout rows' last is not the trunk's own final row"
    return h, argmax_first(taps["logits"])


def manifest(o, extra):
    return dict(
        path=dict(streams=str(o.sdt).split(".")[1], acts=Opts.acts, mid=Opts.mid, weights=Opts.weights, mutate=None, kv_cache="the draft's own: bf16 rows",
                  draft="dump_mtp.py: the next-token block over the trunk's readout rows", matmul="fp32 accumulate, TF32 off"),
        torch=torch.__version__, device=torch.cuda.get_device_name(0),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trunk_source_sha256=hashlib.sha256(Path(dt.__file__).read_bytes()).hexdigest(),
        **extra,
    )


def cmd_dump(a):
    from safetensors.torch import save_file

    prompts = json.loads(Path(a.prompts).read_text())
    Opts.weights = a.weights
    o = Oracle(a.model)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = Draft(o, o.topk)
    for name in a.which.split(","):
        ids = prompts[name]["ids"]
        t0 = time.time()
        h, first = trunk_rows(o, ids)
        rows = d.forward(ids[1:] + [first], h, 0)
        out = {"mtp.out_all": rows.float().cpu(), "prompt_ids": torch.tensor(ids, dtype=torch.int32), "trunk.first": torch.tensor([first], dtype=torch.int32)}
        row, drafts = rows[-1:], []
        for j in range(1, a.depth + 1):
            if j > 1:
                row = d.forward([drafts[-1]], row, len(ids) + j - 2)
            lg = d.logits(row)[0]
            drafts.append(argmax_first(lg))
            out[f"mtp.out.d{j}"] = row[0].float().cpu()
            out[f"mtp.logits.d{j}"] = lg.cpu()
        out["mtp.draft_ids"] = torch.tensor(drafts, dtype=torch.int32)
        save_file({k: v.contiguous() for k, v in out.items()}, str(out_dir / f"{name}.safetensors"))
        man = manifest(o, dict(prompt=name, n_prompt=len(ids), trunk_first=first, draft_ids=drafts, depth=a.depth, vocab=o.vocab))
        (out_dir / f"{name}.json").write_text(json.dumps(man, indent=1))
        o.log(f"[{name}] T={len(ids)} first={first} drafts={drafts} {time.time() - t0:.1f} s")


def cmd_accept(a):
    text = Path(a.ids).read_text()
    seq = [int(w) for w in "".join(c if c.isdigit() else " " for c in text).split()]
    P, T = a.prompt_len, len(seq)
    assert 1 <= P < T - 2, f"a prompt of {P} ids in a walk of {T}"
    o = Oracle(a.model)
    t0 = time.time()
    h, _ = trunk_rows(o, seq)
    d = Draft(o, o.topk)
    rows = d.forward(seq[1:], h[:-1], 0)
    pred = torch.cat([d.logits(rows[i : i + 64]).argmax(-1) for i in range(0, rows.shape[0], 64)]).cpu().tolist()
    hit = [pred[p] == seq[p + 2] for p in range(T - 2)]
    walk = hit[P - 1 :]
    print(json.dumps(dict(ids=T, prompt=P, walk_positions=len(walk), walk_accept=sum(walk) / len(walk), all_accept=sum(hit) / len(hit),
                          secs=round(time.time() - t0, 1), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--model", required=True)
    d.add_argument("--prompts", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--which", default="p8,p64,p300")
    d.add_argument("--depth", type=int, default=3)
    d.add_argument("--weights", choices=["stored", "mxfp8", "e2m3"], default="stored", help="the dense matrices' words (dump_taps.py's)")
    c = sub.add_parser("accept")
    c.add_argument("--model", required=True)
    c.add_argument("--ids", required=True)
    c.add_argument("--prompt-len", type=int, required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    {"dump": cmd_dump, "accept": cmd_accept}[a.cmd](a)


if __name__ == "__main__":
    main()
