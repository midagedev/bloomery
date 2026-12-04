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
#           quantizer and the folder loader read it in its own formats. BLOOMERY_REF_MODEL moves it. The fixture tier's model is
#           the folder `fixture cut` writes (tools/fixture-dirs.tsv, tools/fixture-cuts/ergo.json): layers 0 (the dense block),
#           1 and 2 (window-512 layers, the router, the per-expert output norm) and 3 (the full NoPE layer) of the checkpoint's own
#           first four, in their stored bits, the dense width 1,024 and the expert width 512; the card budget is the first shard's
#           (bloomery.fixture.card_budget, `fixture rebudget` moves it):
#             cargo build --release -p bloomery-model-hf --bin fixture
#             target/release/fixture cut /data/moved/models/Ergo-MXFP4 /models/fixtures/ergo \
#               --spec tools/fixture-cuts/ergo.json --card-budget 12G
#             target/release/fixture verify /models/fixtures/ergo --source /data/moved/models/Ergo-MXFP4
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
#           `just gate-ergo-quant` holds what the tool writes to the cut's bytes. The file is written from the cut:
#             target/release/bloomery-quantize --hf /models/fixtures/ergo --hf-arch ergo \
#               /models/fixtures/ergo-gguf/ergo-cut.gguf Q8_0 --tensor-type-file RULES --cpu
#
# SC2034: every name here is read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=ergo
# The default IK is only so IKBIN can be formed: ik has no ergo.
: "${IK:=/home/user/ik-idxkey}"
MODEL=${BLOOMERY_REF_MODEL:-/data/moved/models/Ergo-MXFP4}
GGUF_MODEL=${BLOOMERY_REF_GGUF_MODEL:-}
GGUF_FIXTURE=ergo-gguf/ergo-cut.gguf
