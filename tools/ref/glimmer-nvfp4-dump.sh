#!/usr/bin/env bash
# Dump the Glimmer NVFP4 oracle sets (tools/ref/glimmer-nvfp4-oracle.py, refset family hf-glimmer-nvfp4): the f32 CPU forward of
# Muse Glimmer 1.5's ModelOpt NVFP4 folder, with its weights dequantized a layer at a time, into $BLOOMERY_DATA/hf-glimmer-nvfp4/
# (the fixture tier: $BLOOMERY_DATA/fx_hf-glimmer-nvfp4/, on the cut `fixture cut` writes, each set naming the cut's first shard
# and its `# fixture` line). Two arms a sequence: w4a16 (f32 activations at every linear) and w4a4 (the MLP's inputs through the
# vendor's static-input_scale NVFP4 quantization); a third, w4a4dyn, is the oracle's --arms away and is not frozen.
#
# The sequences (tools/ref/data/glimmer; the oracle takes `<name>.full.ids` at the prompt's length: a, b and c are the prompt and the
# greedy tokens llama.cpp's dump of it continued with, d the prompt and the 8 tokens llama.cpp's server continued it with, e two ids
# of a scan with no prompt file and no llama.cpp dump):
#   a  English, 16 + 24 ids     b  Korean, 11 + 24     c  Python, 14 + 24     the three short prompts of the llama.cpp sets
#   d  the first 2,200 ids of the repository README + 8: the only context past the 2,048-position window. Its taps cover the
#      positions from 2,040 (eight before the first position that loses the BOS) to the end.
#   e  two ids, BOS and 2223: the pair of the 3,500 two-id sequences scanned whose attn_o_proj at layer 2 has the smallest mean
#      square (1.0e-3), the site where the post-norm eps is most visible in the cut's four layers.
# Every set holds embd_norm and l_out-N at every layer, result_norm and result_output at the continuation's rows, and the seven
# optional taps (attn_norm, attn_o_proj, attn_post_norm, ffn_inp, ffn_norm, ffn_out, ffn_post_norm) at the layers TAP_LAYERS names:
# 0-3 (three sliding layers and the first full one, the whole cut) and, in the real tier, 36-41 (layers 36 to 38, 40 and 41 sliding
# and 39 full: the layers where the BOS position's ffn_out has the smallest mean square of the stack, 5e-5, so a post norm that reads
# eps 1e-5 for 1e-8 moves it by 8 to 9 % there).
#
# CPU only, no lease, no card (the oracle hides CUDA); one layer resident at a time. Wall [measured, 32 threads]: the
# real short run 33 s and the long one 208 s (1.6 GB of sets), the cut's 4 s and 19 s (610 MB).
set -euo pipefail
export BLOOMERY_MODEL=muse-glimmer
HERE=$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)
# shellcheck source=tools/ref/ref-paths.sh
source "${BASH_SOURCE[0]%/*}/ref-paths.sh"
fixture_dump_tier glimmer-nvfp4-dump.sh
LINE=$(fixture_line glimmer-nvfp4-dump.sh)
OUT=$BLOOMERY_DATA/${SET_PREFIX}hf-glimmer-nvfp4
D=$HERE/tools/ref/data/glimmer
TAPS=attn_norm,attn_o_proj,attn_post_norm,ffn_inp,ffn_norm,ffn_out,ffn_post_norm
if [ -n "$LINE" ]; then
  FOLDER_ARGS=(--model "$MODEL" --fixture-line "$LINE")
  TAP_LAYERS=0-3
else
  FOLDER_ARGS=(--model "$FOLDER")
  TAP_LAYERS=0-3,36-41
fi
mkdir -p "$OUT"
run() { "$GLIMMER_PY" "$HERE/tools/ref/glimmer-nvfp4-oracle.py" "${FOLDER_ARGS[@]}" --out "$OUT" --arms w4a16,w4a4 --taps "$TAPS" "$@"; }
run --tap-layers "$TAP_LAYERS" --seq "a=$D/a.full.ids@16" --seq "b=$D/b.full.ids@11" --seq "c=$D/c.full.ids@14" --seq "e=$D/e.full.ids@2"
run --tap-layers 0-3 --tap-rows from:2040 --seq "d=$D/d.full.ids@2200"
echo "glimmer-nvfp4-dump: sets under $OUT"
