#!/usr/bin/env bash
# The I-quant fixture of Amazon Ergo, the file gate-gpu-ergo-e2e's `--iq` arms open: the cut's GGUF twin (/models/fixtures/ergo-gguf/ergo-cut.gguf,
# routed stacks MXFP4, the rest Q8_0) with its three routed layers retyped as the 1.8 bpw file's three pairs of (up, down) are
# (tools/quant-rules/ergo-fixture-iq.rules, from tools/quant-rules/ergo-1p8bpw.rules): layer 1 IQ2_XXS and IQ2_XXS (the file's layers 1-30),
# layer 2 IQ2_XXS up over IQ1_S down (its layer 31), layer 3 IQ1_S and IQ1_S (its layers 32-63: the file's up is IQ2_XXS on 1-31, its down on 1-30, every other routed stack IQ1_S). Run from the repo root on the box with
# bloomery-quantize built (`just quantize` builds it; the build line is in that recipe) and the walk's binary for step 1:
#
#   BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/ergo-iq-fixture.sh [OUT_DIR]'
#
# 1. the importance matrix: ERGO_FX_IMATRIX when it names a file (the engine's own walk over the cut, `generate_ergo --imatrix`), else the
#    walk over AGENTS.md at ctx 512 x 4 chunks, a card under the gate lock, a minute, written beside the output;
# 2. `bloomery-quantize --cpu` over the cut's GGUF writes the one-shard file (9 GB in, about 1 GB out, minutes on the host's cores, no card).
#
# The file is a coverage fixture for the host tier's IQ1_S and IQ2_XXS read paths on Ergo's shapes and for the NVMe tier's strides over them,
# not a quality reference (the cut's logits are near uniform). OUT_DIR is the directory the gate reads (default /models/fixtures/ergo-iq-gguf,
# the profile's GGUF_FIXTURE_IQ); an existing output is refused by the quantizer.
# Exit: 0 written; 2 a binary missing; 66 the cut's GGUF missing.
set -euo pipefail
in=/models/fixtures/ergo-gguf/ergo-cut.gguf
out=${1:-/models/fixtures/ergo-iq-gguf}
im=${ERGO_FX_IMATRIX:-$out/ergo-cut.imatrix.gguf}
[ -e "$in" ] || { echo "ergo-iq-fixture.sh: $in is missing (exit 66; just cut-ergo-gguf writes it)" >&2; exit 66; }
for b in generate_ergo bloomery-quantize; do
  [ "$b" = generate_ergo ] && [ -e "$im" ] && continue
  [ -x "target/release/$b" ] || { echo "ergo-iq-fixture.sh: target/release/$b is not built (exit 2)" >&2; exit 2; }
done
mkdir -p "$out"
if [ ! -e "$im" ]; then
  BLOOMERY_REF_MODEL=$in bash tools/gpu-gate.sh generate_ergo --gguf "$in" --imatrix "$im" --text AGENTS.md --ctx 512 --chunks 4 --save-every 2
fi
CUDA_VISIBLE_DEVICES='' ./target/release/bloomery-quantize "$in" "$out/ergo-iq-fixture" Q8_0 \
  --imatrix "$im" --tensor-type-file tools/quant-rules/ergo-fixture-iq.rules --allow-requantize --keep-split --cpu
