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
#           GGUF_FIXTURE_MIX is the same cut with Q3_K experts over the Q4_K_M trunk, which the gate's recipe hands the gate
#           beside it:
#             bloomery-quantize --hf <the cut> <this file> Q4_K_M --tensor-type-file tools/quant-rules/glm54-q3k.rules --cpu
#           GGUF_FIXTURE_LOWBIT is the cut in the served file's experts (IQ2_XXS gate and up, Q3_K down, the next-token
#           layer's at Q3_K) over the same trunk, the gate's third file. IQ2_XXS wants an importance matrix, the engine's own over
#           GGUF_FIXTURE_MIX:
#             generate_glmloop --imatrix <IM> --text AGENTS.md --ctx 512 --chunks 2   (BLOOMERY_REF_MODEL at GGUF_FIXTURE_MIX)
#             bloomery-quantize --hf <the cut> --cpu --imatrix <IM> --tensor-type-file tools/quant-rules/glm54-cut-iq2q3.rules
#               <this file> Q4_K_M
#           GGUF_FIXTURE_LLAMA_CPP is the cut's trunk as published files hold it, the gate's fifth file: llama.cpp's form of the
#           model, written by llama.cpp's own quantizer in their types (IQ2_S gate, IQ2_XS up and down, every projection Q6_K, the
#           values' heads too, the keys' at Q8_0) from the cut in Q8_0 (<Q8>: GGUF_FIXTURE's command with no rules), with the
#           importance matrix above:
#             fixture other-form <Q8> <Q8 in llama.cpp's form>
#             llama-quantize --allow-requantize --imatrix <IM> --tensor-type ffn_gate_exps=iq2_s --tensor-type ffn_up_exps=iq2_xs
#               --tensor-type ffn_down_exps=iq2_xs <Q8 in llama.cpp's form> <this file> Q6_K
#           GGUF_FIXTURE_PUBLISHED is that file in this workspace's form, the gate's fourth:
#             fixture other-form <GGUF_FIXTURE_LLAMA_CPP> <this file>
#   IK      empty: ik has no `glm_loop`, so no reference of the family is ik's.
#
# SC2034: every name here is read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=glm_loop
: "${IK:=}"
MODEL=${BLOOMERY_REF_MODEL:-}
GGUF_MODEL=${BLOOMERY_REF_GGUF_MODEL:-}
GGUF_FIXTURE=glm54-gguf/glm54-cut.q5k.gguf
GGUF_FIXTURE_MIX=glm54-gguf/glm54-cut.q3k.gguf
GGUF_FIXTURE_LOWBIT=glm54-gguf/glm54-cut.iq2q3.gguf
GGUF_FIXTURE_PUBLISHED=glm54-gguf/glm54-cut.pub.gguf
GGUF_FIXTURE_LLAMA_CPP=glm54-gguf/glm54-cut.pub-llama-cpp.gguf
