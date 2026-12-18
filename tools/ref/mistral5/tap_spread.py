#!/usr/bin/env python3
"""How far two dumps of one prompt are from each other, in the statistics `crates/model-hf/tests/mistral5_host.rs` judges a host forward by:
the residual `l2` per sublayer (relative to B), the update `l2` by kind (`E` and the others), the final hidden `l2`, the logit cosine and max |delta|,
for passes 0..4. Use it for an oracle against its own rerun, or against a variant (`--acts off`): the spread a host forward cannot be asked to beat.

    tap_spread.py A_DIR B_DIR [--which p2500] [--sublayers 28:41]
"""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--which", default="p2500")
    ap.add_argument("--sublayers", default="28:41", help="pass 0's residual l2 is listed for this range of sublayers")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.sublayers.split(":"))
    for name in a.which.split(","):
        pat = json.loads((Path(a.b) / f"{name}.json").read_text())["pattern"]
        A, B = load_file(str(Path(a.a) / f"{name}.safetensors")), load_file(str(Path(a.b) / f"{name}.safetensors"))
        print(f"== {name}: {a.a} against {a.b}")
        for k in range(5):
            ra, rb, ua, ub = A[f"pass{k}.resid"], B[f"pass{k}.resid"], A[f"pass{k}.update"], B[f"pass{k}.update"]
            resid = [rel(ra[i], rb[i]) for i in range(len(pat))]
            upd = [rel(ua[i], ub[i]) for i in range(len(pat))]
            la, lb = A[f"pass{k}.logits"], B[f"pass{k}.logits"]
            r = max((resid[i], i) for i in range(len(pat)))
            e = max((upd[i], i) for i in range(len(pat)) if pat[i] == "E")
            o = max((upd[i], i) for i in range(len(pat)) if pat[i] != "E")
            cos = float((la @ lb) / (la.norm() * lb.norm()))
            print(f" pass{k}: resid_l2 max {r[0]:.3e}@{r[1]}({pat[r[1]]}) | E update max {e[0]:.3e}@{e[1]} | other update max {o[0]:.3e}@{o[1]}({pat[o[1]]}) | "
                  f"hidden {rel(A[f'pass{k}.final_hidden'], B[f'pass{k}.final_hidden']):.3e} | cos {cos:.6f} | max|d| {float((la - lb).abs().max()):.3f}")
            if k == 0:
                print(f" pass0 resid_l2, sublayers {lo}..{hi - 1}:", " ".join(f"{i}{pat[i]}:{resid[i]:.3f}" for i in range(lo, hi)))


if __name__ == "__main__":
    main()
