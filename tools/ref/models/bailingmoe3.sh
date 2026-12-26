#!/usr/bin/env bash
# shellcheck shell=bash
# The bailingmoe3 profile (Ling 3.3 Flash): what the gates need that is a property of the model. Sourced by ref-paths.sh when
# BLOOMERY_MODEL=bailingmoe3; never executed, and it exports nothing.
#
#   MODEL   the real tier's file, which no gate of this family opens: empty unless the caller's BLOOMERY_REF_MODEL names one. The
#           fixture tier's model is the folder `fixture cut` writes (tools/fixture-dirs.tsv, tools/fixture-cuts/ling33.json),
#           resolved by ref-paths.sh; the reference sets are dumped of it (tools/ref/ling33-dump.sh).
#   GGUF_FIXTURE
#           the cut's GGUF under the fixture root, in a directory beside the cut's because refset::fixture refuses a folder and a
#           GGUF in one directory: the file the body opens first (gate_ling33_e2e). Its mixers are the checkpoint's own bytes (FP8
#           matrices, BF16 gates and output head). Its gate and up stacks are Q5_K and its down stacks Q6_K, the widest types the
#           common card leg launches in each role (no leg, card or host, reads FP8 experts); the dense layer's and the shared
#           experts' matrices are Q8_0, the widest the shared block's sites take, and so are the per-head latent matrices, the one
#           type the quantizer writes them in. Written from the lossless cut (ling33-cut-FP8-BF16.gguf):
#             bloomery-quantize --cpu --allow-requantize --tensor-type-file tools/quant-rules/ling33-cut-wide.rules <lossless> <this file> Q8_0
#   GGUF_FIXTURE_Q8, GGUF_FIXTURE_IQ3, GGUF_FIXTURE_IQ2
#           the cut in Q8_0, and in the two expert mixes the released file may take: IQ3_XXS in every stack, and IQ2_XXS gates and
#           ups over Q3_K downs, both over the 4-bit trunk with 8-bit latents. The gate reads all of them.
#   GGUF_FIXTURE_DSPARK
#           a DSpark draft for the cut (gate_ling33_serve --draft): the released draft (inclusionAI/Ling-3.3-flash-dspark, Q4_K_M,
#           docs/quantize.md) reading the cut's layers. The cut has the released model's width, heads and vocabulary, so the tensors
#           stay and one key changes. Nothing is claimed of what it proposes. It has a folder of its own: a server knows a draft beside its
#           model by the header, whatever its name, and the clauses without one would run with it. Written by
#             tools/gguf-shards.py --set 'dflash.target_layers=i32[]:4,5,6' <fixture root>/ling33-gguf/dspark/ling33-cut-dspark <released draft>
#   IK      empty: ik has no `bailingmoe3`, so no reference of the family is ik's.
#
# SC2034: every name here is read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=bailingmoe3
: "${IK:=}"
MODEL=${BLOOMERY_REF_MODEL:-}
GGUF_MODEL=${BLOOMERY_REF_GGUF_MODEL:-}
GGUF_FIXTURE=ling33-gguf/ling33-cut-wide.gguf
GGUF_FIXTURE_Q8=ling33-gguf/ling33-cut-Q8_0.gguf
GGUF_FIXTURE_IQ3=ling33-gguf/ling33-cut-IQ3_XXS.gguf
GGUF_FIXTURE_IQ2=ling33-gguf/ling33-cut-IQ2_XXS-Q3_K.gguf
GGUF_FIXTURE_DSPARK=ling33-gguf/dspark/ling33-cut-dspark-00001-of-00001.gguf
