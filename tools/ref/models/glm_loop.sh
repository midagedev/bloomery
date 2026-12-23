#!/usr/bin/env bash
# shellcheck shell=bash
# The glm_loop profile (GLM-5.4): what the gates need that is a property of the model. Sourced by ref-paths.sh when
# BLOOMERY_MODEL=glm_loop; never executed, and it exports nothing.
#
#   MODEL   the real tier's file, which no gate of this family opens: empty unless the caller's BLOOMERY_REF_MODEL names one. The
#           fixture tier's model is the folder `fixture cut` writes (tools/fixture-dirs.tsv, tools/fixture-cuts/glm54.json),
#           resolved by ref-paths.sh; the reference sets are dumped of it (tools/ref/glm54-dump.sh).
#   GGUF_FIXTURE
#           the cut's GGUF under the fixture root, in a directory beside the cut's because refset::fixture refuses a folder and a
#           GGUF in one directory: the file the body opens (gate_glmloop_e2e, whose recipe takes the path from ref-paths.sh's
#           gguf_model). Its gate and up stacks are Q5_K and its down stacks Q6_K, the widest types the common card leg has a
#           launch for in each role (placement::kernels card_gate_up_runs, card_q8act_down_runs: a Q8_0 gate or up has none, and a
#           file of them plans no expert on the card); every other matrix is Q8_0. Written from the cut, RULES the two lines
#           `ffn_(gate|up)_exps\.weight$=q5_k` and `ffn_down_exps\.weight$=q6_k`:
#             bloomery-quantize --hf <the cut> <this file> Q8_0 --tensor-type-file RULES --cpu
#
# SC2034: every name here is read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=glm_loop
: "${IK:=/home/user/ik-idxkey}"
MODEL=${BLOOMERY_REF_MODEL:-}
GGUF_MODEL=${BLOOMERY_REF_GGUF_MODEL:-}
GGUF_FIXTURE=glm54-gguf/glm54-cut.q5k.gguf
