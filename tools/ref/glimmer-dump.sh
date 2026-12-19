#!/usr/bin/env bash
# Dump the Muse Glimmer 1.5 oracle sets of mainline llama.cpp (e922afc6e, the merge of PR 35153, CPU backend, no patch): the
# forward pass over the four prompts of tools/ref/data/glimmer on Meta's INT4 Q4_K file, from ONE model load, as dump_ref-format
# sets under $BLOOMERY_DATA:
#   ref_glimmer_a  English, 16 ids: every per-layer tap below, 24 greedy tokens
#   ref_glimmer_b  Korean, 11 ids: each layer's output, 24 greedy tokens
#   ref_glimmer_c  Python, 14 ids: the same as b
#   ref_glimmer_d  the first 2,200 ids of the repository README, a decode-step prompt: the 2,199 before the last run quietly and the
#                  last id's position (2,199) is the one step dumped. The sliding layers read their 2,048-position window there and
#                  not cells 0 to 151, the 13 full layers read all of them, so each layer's output and attention output state
#                  a window that is applied (a window of 2,048 is no window for a, b and c)
# Each set also holds topk.tsv (the last position's 40 largest logits with their f64 log-softmax) and greedy.tsv (the argmax tokens
# with their margins). Set names are the family's (crates/refset/src/arch/glimmer). llama.cpp reads no safetensors, so there is no
# fixture tier: the cut's oracle is the NVFP4 family's (tools/ref/glimmer-nvfp4-dump.sh), and BLOOMERY_TIER=fixture stops here by name.
#
# The harness is the shared one: tools/ref/cb_dump.cpp is the dumper, tools/ref/cb-dump.sh the build and the run (staging, install);
# this file is Glimmer's part of them, the tree, the taps and the prompts. `bash tools/ref/glimmer-dump.sh --build` links the dumper
# against the Glimmer tree (tools/ref/glimmer-dump-build.sh is that call). The tree's build directory is not under the tree
# (LCPP_BUILD_DIR in tools/ref/models/muse-glimmer.sh).
#
# The ids are the prompts' tokens by the NVFP4 folder's tokenizer (the `tokenizers` library on its tokenizer.json, the BOS 200000 the
# post-processor prepends) and kept in tools/ref/data/glimmer as <name>.ids, with <name>.txt the prompt text. The dumper never
# tokenizes (a tokenizer difference would read as a kernel bug). d has no .txt: its ids are the first 2,200 of this repository's
# README.md, kept as ids. <name>.full.ids is the sequence the NVFP4 oracle runs (tools/ref/glimmer-nvfp4-dump.sh): for a, b and c
# the prompt and the 24 greedy tokens this dump continues with (greedy.tsv); for d the prompt and the 8 tokens llama.cpp's server
# continued it with on the same file (this dump of d is one decode step and continues nothing); e has only a .full.ids, two ids
# that no prompt of this dump gives.
#
# The taps are the graph's cb() names (src/models/muse-glimmer.cpp), a layer's name `<node>-<il>`:
#   embd_norm, result_norm                      the weightless embedding norm and the head's norm
#   attn_norm                                   the layer input through (1 + w) of the shifted norm
#   Qcur_normed, Kcur_normed                    the per-head q/k norms (the q one carries the 3.87 scale)
#   Qcur_rope, Kcur_rope                        the roped q/k; on the 13 full layers (NoPE) build_rope returns its input, so the name
#                                              is the unroped tensor's
#   attn_out, attn_gate_proj, attn_gate_sig     the attention output, the output gate's projection and its sigmoid
#   attn_gated, attn_o_proj, attn_post_norm     the gated product, the output projection and the post norm (eps 1e-8)
#   ffn_inp, ffn_norm, ffn_out, ffn_post_norm   the residual, the pre-FFN norm, the FFN and the post norm
#   l_out                                       the layer output
# `result_output` (logits x output_multiplier, softcap 20 tanh(x / 20)) is always the last logits row. On the last layer
# the graph keeps only the output rows after attn_out (inp_out_ids), so the taps after it hold those rows.
#
# CPU only: CUDA_VISIBLE_DEVICES is emptied and the dumper asks for no GPU layers. The functional dump takes no lease
# (REF_DUMP_LEASE=0 by default here: nothing in it is timed, and a CPU reduction order is the same under any load); REF_DUMP_LEASE=1
# takes it. DUMP_DRY=1 prints what would run and stops with 0, before anything on disk.
#
# Wall [measured, 32 threads, the CPU backend repacking Q4_K to q4_K_8x8 at load]: 84 s in the dumper, of which d's 2,199
# quiet ids 52 s and a, b and c about 3 s of prompt and 3 s of greedy each; the sets are 257 MB (a), 16 MB, 19 MB and 3.9 MB.
set -euo pipefail
if [ "${BLOOMERY_TIER:-real}" = fixture ]; then
  echo "glimmer-dump.sh: llama.cpp reads no safetensors cut, so the GGUF sets have no fixture tier; the cut's oracle is tools/ref/glimmer-nvfp4-dump.sh (exit 66)" >&2
  exit 66
fi
export BLOOMERY_MODEL=muse-glimmer
export REF_DUMP_LEASE=${REF_DUMP_LEASE:-0}
# shellcheck source=tools/ref/ref-paths.sh
source "${BASH_SOURCE[0]%/*}/ref-paths.sh"
# shellcheck source=tools/ref/cb-dump.sh
source "${BASH_SOURCE[0]%/*}/cb-dump.sh"

CB_FAMILY=glimmer
CB_ENV=GLIMMER
CB_SCRIPT=glimmer-dump.sh
CB_TREE=$LCPP
CB_BUILD_DIR=$LCPP_BUILD_DIR
CB_PATCH=
CB_ARCH=muse-glimmer
CB_TITLE="glimmer-dump — mainline llama.cpp's intermediate tensors, raw f32, little-endian"
CB_IDS=glimmer
TAPS=embd_norm+attn_norm+Qcur_normed+Kcur_normed+Qcur_rope+Kcur_rope+attn_out+attn_gate_proj+attn_gate_sig+attn_gated+attn_o_proj+attn_post_norm+ffn_inp+ffn_norm+ffn_out+ffn_post_norm+l_out+result_norm
# name:ids:nodes:greedy[:step] — nodes joined by `+`.
CB_PROMPTS=("a:a:$TAPS:24" "b:b:l_out:24" "c:c:l_out:24" "d:d:l_out+attn_out:0:step")
CB_FLAGS=()

case ${1:-} in
  --build) cb_dump_build ;;
  '')
    # shellcheck source=tools/ref/lease.sh
    source "${BASH_SOURCE[0]%/*}/lease.sh"
    cb_dump_run
    ;;
  *) echo "glimmer-dump.sh: no argument (the dump) or --build, got $1" >&2; exit 64 ;;
esac
