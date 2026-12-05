#!/usr/bin/env bash
# Dump the Amazon Ergo oracle sets: mainline llama.cpp's (tools/ref/models/ergo.sh LCPP, CPU build, no patch: `src/models/ergo.cpp`
# is mainline's own graph) forward pass over the five prompts of tools/ref/data/ergo on the cut's GGUF twin (the bootstrap mix of
# the cut folder /models/fixtures/ergo: the routed stacks MXFP4 byte for byte, every other matrix Q8_0, F32 vectors; written by
# `just cut-ergo-gguf`, the profile's GGUF_FIXTURE), from ONE model load, as dump_ref-format sets under $BLOOMERY_DATA:
#   ref_ergo_a  English paragraph                every tap below, 32 greedy tokens
#   ref_ergo_b  Korean paragraph                 the layer taps (TAPS), 32 greedy tokens
#   ref_ergo_c  Rust function head               the same as b
#   ref_ergo_d  "The capital of France is"       the same as b
#   ref_ergo_e  Alice, chapter I (1,207 ids)      the window's edge: the long prompt (past the 512-key sliding window, three ubatches
#                                                of 512), `kqv_out`, `l_out` and the router's ids, 16 greedy tokens
# Each set also holds result_output (the last position's whole logits row), topk.tsv (its 40 largest logits with their f64
# log-softmax) and greedy.tsv (the argmax tokens with their margins). Set names are the family's (crates/refset/src/arch/ergo).
#
# Why a long prompt: a, b, c and d are at most 35 ids, and with their greedy tokens no position passes 67: a query never sees more
# than 512 keys, so the sliding-window mask (window 512, 48 of 64 layers; the cut's layers 0, 1 and 2) is never cut in them and a
# full layer (the cut's layer 3, NoPE) cannot be told from a window layer by the mask. e is the one prompt that crosses the window
# (positions 512 and on see only their last 512 keys) and the ubatch boundary together.
#
# The prompts are raw text, no chat template; the ids come from the tree's own llama-tokenize (`tools/ref/ergo-ids.sh`) taken once
# and kept in tools/ref/data/ergo beside their text (the texts hold no final newline: one would be an id); the dumper never
# tokenizes (a tokenizer difference would read as a kernel bug).
#
# The harness is the shared one: tools/ref/cb_dump.cpp is the dumper, tools/ref/cb-dump.sh the build and the run (staging, lease,
# install); this file is Ergo's part of them, the tree, the taps and the prompts. `bash tools/ref/ergo-dump.sh --build` links the
# dumper against the profile's tree (tools/ref/ergo-dump-build.sh is that call; `just build-ergo-dumper`).
#
# The taps are the graph's cb() names (src/models/ergo.cpp, llama-graph.cpp build_qkv, build_attn, build_moe_ffn), a layer's name
# `<node>-<il>`; a name a layer's kind does not have is absent from that layer, and a name a graph gives twice is written once an
# occurrence (`.0`, `.1`, in graph order). The layer kinds: layer 0 is the dense block (no router nodes, no shared expert: its
# `ffn_out` is the dense relu² stack), layers 1 and up the routed ones; every fourth layer from 3 (`(il + 1) % 4 == 0`) is full
# attention with no rope (`build_rope` returns its input when n_rot is 0, so a full layer's `Qcur_normed` and `Kcur_normed` are
# renamed `Qcur` and `Kcur` by the cb() that follows and are absent there; its `Qcur` occurrence 1 is the normed head). TAPS, every
# prompt:
#   attn_norm, attn_post_norm   the attention site's input after the norm; the post norm of the output projection (the branch gate is
#                               folded into its weight, so this is the branch the residual adds)
#   ffn_inp, ffn_norm           the residual sum (the post norm plus the stream times the attention residual scale); its norm
#   ffn_moe_topk                the router's chosen expert ids (an i32 node: the f32 file, its i32 twin and its `int` row)
#   ffn_moe_weights_scaled      the weights the experts take: the unbiased sigmoid scores of the chosen ids over their sum, times
#                               2.8284271247461903
#   ffn_moe_out, ffn_shexp_out  the routed stack's sum (each expert normed and gained, then weighted) and the shared expert's
#                               output after its own norm
#   ffn_out, ffn_post_norm      the ffn site's output (the dense lead's, or routed plus shared) and its post norm
#   l_out, result_norm          the stream after the layer; the head's norm of the last row
# TAPS_A, prompt a, beside TAPS:
#   Qcur_normed, Kcur_normed    the query and the key after their per-head RMS norms, before rope
#   Qcur, Kcur, Vcur            the fused projection's three views (occurrence 0, before the norm; the value is named once, measured),
#                               and the roped query and key (occurrence 1; on a NoPE layer, the normed head)
#   kqv_out                     the attention output before the output projection (mainline names no node after it: the projection's
#                               result is unnamed, and `attn_post_norm` is its first named product)
#   ffn_moe_logits, ffn_moe_probs, ffn_moe_probs_biased   the router: F32 logits, sigmoid probabilities, the selection scores with the
#                               correction bias
#   ffn_moe_weights, ffn_moe_weights_sum, ffn_moe_weights_sum_clamped, ffn_moe_weights_norm   the chosen probabilities, their row
#                               sum, its floor, and their normalization
#   ffn_moe_up, ffn_moe_relu_sqr   the experts' up projection and its squared ReLU (there is no gate stack)
#   ffn_moe_down, ffn_moe_post_exp_norm, ffn_moe_weighted   the experts' down projection, the per-expert RMS norm and gain
#                               ([8192, 8, tokens]: norm first, then the expert's own gain) and the router weight applied
# The greedy continuation runs with no node asked for, so a set's `ffn_moe_topk` covers the prompt's own positions only.
#
# CPU only: CUDA_VISIBLE_DEVICES is emptied and the dumper asks for no GPU layers, so the reference is a CPU reduction order, as
# dump.sh's. -fa on: the engine's attention is the flash one. The run takes the CPU lease (docs/cards/ergo-dump.card; BLOOMERY_LEASE_CARD
# names it; REF_DUMP_LEASE=0 only for a dry reading). DUMP_DRY=1 prints what would run and stops with 0, before the lease and anything
# on disk. BLOOMERY_TIER=fixture is refused by name: the sets are the GGUF twin's, one file in every tier.
#
# Wall [derived, docs/cards/ergo-dump.card]: the load maps the one 9.1 GB file and repacks the MXFP4 stacks (3.4 GB) and the Q8_0
# matrices the CPU backend interleaves; every prompt and greedy token then reads the page cache. A greedy step reads the non-routed
# 3.5 GB (head 2.28 GB, attention and shared experts 1.07 GB) and 8 of 256 experts a routed layer (~36 MB a layer): ~0.04 s at ~90 GB/s.
set -euo pipefail
export BLOOMERY_MODEL=ergo
# shellcheck source=tools/ref/ref-paths.sh
source "${BASH_SOURCE[0]%/*}/ref-paths.sh"
# shellcheck source=tools/ref/cb-dump.sh
source "${BASH_SOURCE[0]%/*}/cb-dump.sh"
# shellcheck source=tools/ref/need-tree.sh
source "${BASH_SOURCE[0]%/*}/need-tree.sh"

if [ "${BLOOMERY_TIER:-real}" != real ]; then
  echo "ergo-dump.sh: BLOOMERY_TIER=${BLOOMERY_TIER}: the sets are the cut's GGUF twin's, which is one file in every tier (refset's family names it); run the dump with no tier (exit 64)" >&2
  exit 64
fi
# The model is the cut's GGUF twin, not the profile's checkpoint folder (the tree reads no safetensors): the path GGUF_FIXTURE forms
# under the fixture root, a caller's BLOOMERY_REF_GGUF_MODEL over it (its sets are then stale for the family by their `# model`).
MODEL=${BLOOMERY_REF_GGUF_MODEL:-${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE}
need_tree ergo-dump.sh LCPP "$LCPP/build/bin/libllama.so" "the tree is built out of tree first: just build-ergo-lcpp"

CB_FAMILY=ergo
CB_ENV=ERGO
CB_SCRIPT=ergo-dump.sh
CB_TREE=$LCPP
CB_PATCH=
CB_ARCH=ergo
CB_TITLE="ergo-dump — mainline llama.cpp's intermediate tensors, raw f32, little-endian"
CB_IDS=ergo
TAPS=attn_norm+attn_post_norm+ffn_inp+ffn_norm+ffn_moe_topk+ffn_moe_weights_scaled+ffn_moe_out+ffn_shexp_out+ffn_out+ffn_post_norm+l_out+result_norm
TAPS_A=$TAPS+Qcur_normed+Kcur_normed+Qcur+Kcur+Vcur+kqv_out+ffn_moe_logits+ffn_moe_probs+ffn_moe_probs_biased+ffn_moe_weights+ffn_moe_weights_sum+ffn_moe_weights_sum_clamped+ffn_moe_weights_norm+ffn_moe_up+ffn_moe_relu_sqr+ffn_moe_down+ffn_moe_post_exp_norm+ffn_moe_weighted
TAPS_E=kqv_out+l_out+ffn_moe_topk+result_norm
# name:ids:nodes:greedy — nodes joined by `+`.
CB_PROMPTS=("a:a:$TAPS_A:32" "b:b:$TAPS:32" "c:c:$TAPS:32" "d:d:$TAPS:32" "e:e:$TAPS_E:16")
CB_FLAGS=(-fa on)

case ${1:-} in
  --build) cb_dump_build ;;
  '')
    need_tree ergo-dump.sh MODEL "$MODEL" "the cut's GGUF twin is written first: just cut-ergo-gguf"
    # shellcheck source=tools/ref/lease.sh
    source "${BASH_SOURCE[0]%/*}/lease.sh"
    cb_dump_run
    ;;
  *) echo "ergo-dump.sh: no argument (the dump) or --build, got $1" >&2; exit 64 ;;
esac
