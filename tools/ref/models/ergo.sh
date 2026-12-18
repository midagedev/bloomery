#!/usr/bin/env bash
# shellcheck shell=bash
# The ergo profile (Amazon Ergo, Amazon-FMR/Ergo): what the gates need that is a property of the model. Sourced by ref-paths.sh
# when BLOOMERY_MODEL=ergo; never executed, and it exports nothing.
#
# The name is the GGUF general.architecture value the folder map writes (gguf::arch::ergo::ARCH), so `grep ergo` finds this
# profile, the fixture directory and the cut's spec.
#
#   MODEL   the vendor's MXFP4 checkpoint folder (65 safetensors shards, 626 GB: BF16 attention, dense block, head and shared
#           experts, the F32 token embedding, MXFP4 routed experts as one 3-D U8 plane a projection beside its E8M0 scales). The
#           quantizer and the folder loader read it in its own formats. The box does not keep it, so MODEL has no default path:
#           BLOOMERY_REF_MODEL names it, and a real-tier command with none set ends by name in the gates' `model_file::none`. The fixture tier's model is
#           the folder `fixture cut` writes (tools/fixture-dirs.tsv, tools/fixture-cuts/ergo.json): layers 0 (the dense block),
#           1 and 2 (window-512 layers, the router, the per-expert output norm) and 3 (the full NoPE layer) of the checkpoint's own
#           first four, in their stored bits, the dense width 1,024 and the expert width 512; the card budget is the first shard's
#           (bloomery.fixture.card_budget, `fixture rebudget` moves it):
#             cargo build --release -p bloomery-model-hf --bin fixture
#             target/release/fixture cut <vendor folder> /models/fixtures/ergo \
#               --spec tools/fixture-cuts/ergo.json --card-budget 12G
#             target/release/fixture verify /models/fixtures/ergo --source <vendor folder>
#   GGUF_MODEL
#           none: the real tier's GGUF is not written yet, so a command that needs it ends at `gguf_model`'s named 66
#           (BLOOMERY_REF_GGUF_MODEL names one). The bootstrap set `bloomery-quantize --hf` writes of MODEL (`docs/quantize.md`,
#           Amazon Ergo) is the routed stacks the checkpoint's MXFP4 byte for byte, every other matrix Q8_0, the vectors F32, in
#           the ggml-org file's names.
#   GGUF_FIXTURE
#           ergo-gguf/ergo-cut.gguf: the cut's bootstrap GGUF under the fixture root ($BLOOMERY_FIXTURE_ROOT, default
#           /models/fixtures), in a directory of the family's own beside its fixture directory (ergo), because
#           refset::fixture refuses a folder and a GGUF in one directory. The cut's `bloomery.fixture.*` keys carry into the
#           GGUF, so the fixture tier opens it as the fixture it is. RULES is the one line `ffn_(up|down)_exps\.weight$=mxfp4`;
#           `just gate-ergo-quant` holds what the tool writes to the cut's bytes. The file is written from the cut by
#           `just cut-ergo-gguf` (the quantize gate's cut test with ERGOQ_OUT set, 9.1 GB [derived]); until it is there the
#           path names nothing and `gguf_model` ends at its named 66. The oracle (tools/ref/ergo-dump.sh) reads this file by
#           the path this row forms.
#   GGUF_FIXTURE_IQ
#           ergo-iq-gguf/ergo-iq-fixture-00001-of-00001.gguf: the I-quant fixture, the cut's GGUF twin with its three routed layers retyped as the 1.8 bpw
#           file's (up, down) pairs are (IQ2_XXS and IQ2_XXS, IQ2_XXS over IQ1_S, IQ1_S and IQ1_S), under the same fixture root, written by
#           tools/ref/ergo-iq-fixture.sh over the engine's own importance matrix. `just gate-gpu-ergo-e2e` opens it for its `iq_*` arms; no
#           oracle set describes it.
#
#   LCPP    mainline llama.cpp at 9cc2807ba (the commit the plan read `src/models/ergo.cpp` at), the CPU backend alone, no patch:
#           the `ergo` architecture is mainline's own (PR 33485), so the oracle and the public baseline are one engine. The
#           oracle (tools/ref/ergo-dump.sh) and the tokenizer's reference (llama-tokenize) run from it. It is built, out of tree,
#           by `just build-ergo-lcpp` (tools/ref/build-lcpp-commit.sh); ik has no ergo, and the default IK is only so IKBIN can be
#           formed.
#
# SC2034: every name here is read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=ergo
# The default IK is only so IKBIN can be formed: ik has no ergo.
: "${IK:=/home/user/ik-idxkey}"
MODEL=${BLOOMERY_REF_MODEL:-}
GGUF_MODEL=${BLOOMERY_REF_GGUF_MODEL:-}
GGUF_FIXTURE=ergo-gguf/ergo-cut.gguf
GGUF_FIXTURE_IQ=ergo-iq-gguf/ergo-iq-fixture-00001-of-00001.gguf
: "${LCPP:=/root/lcpp-ergo}"
# The commit LCPP is built at, in full (`just build-ergo-lcpp`); crates/refset/src/arch/ergo's COMMIT is its first nine digits,
# which that crate's tests hold to this line.
: "${LCPP_COMMIT:=9cc2807ba29e14abc8acf966c0b4976820e5eb2d}"
