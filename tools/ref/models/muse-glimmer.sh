#!/usr/bin/env bash
# shellcheck shell=bash
# The muse-glimmer profile (Muse Glimmer 1.5 30B): what the reference harness needs that is a property of the model. Sourced by
# ref-paths.sh when BLOOMERY_MODEL=muse-glimmer; never executed, and it exports nothing.
#
# The name is the GGUF general.architecture value, so `grep muse-glimmer` finds this profile, the fixture directory, the cut's
# spec and the oracle families (crates/refset/src/arch/glimmer).
#
#   MODEL   Meta's INT4 Q4_K GGUF (meta-models/Muse-Glimmer-1.5-30B-GGUF, 15.7 GB, one file), the file mainline llama.cpp's node
#           dump reads (tools/ref/glimmer-dump.sh, family lcpp-glimmer). BLOOMERY_REF_MODEL moves it. The path is the family's
#           identity (refset::arch::glimmer::MODEL): a set names its file's full path. The fixture tier's model is the folder
#           `fixture cut` writes of the NVFP4 checkpoint (tools/fixture-dirs.tsv, tools/fixture-cuts/glimmer-nvfp4.json): layers 0
#           to 3 (three sliding layers, then a full NoPE one), the embedding, the head and the final norm in their stored bits,
#           2.6 GB:
#             cargo build --release -p bloomery-model-hf --bin fixture
#             target/release/fixture cut /models/Muse-Glimmer-1.5-30B-NVFP4 /models/fixtures/glimmer-nvfp4 \
#               --spec tools/fixture-cuts/glimmer-nvfp4.json --card-budget 16G
#             target/release/fixture verify /models/fixtures/glimmer-nvfp4 --source /models/Muse-Glimmer-1.5-30B-NVFP4
#           llama.cpp reads no safetensors, so the GGUF family has no fixture tier; the cut's oracle is the NVFP4 family
#           (tools/ref/glimmer-nvfp4-dump.sh, `BLOOMERY_TIER=fixture just dump-ref-glimmer-nvfp4`).
#   FOLDER  the vendor's NVFP4 checkpoint folder (ModelOpt MIXED_PRECISION, 17.4 GB, 5 shards) the NVFP4 oracle reads in the real tier.
#   LCPP    mainline llama.cpp at e922afc6e (PR 35153's merge), CPU backend, no patch: `src/models/muse-glimmer.cpp` is mainline's
#           own graph, so the oracle and the public baseline are one engine. The tree and its out-of-tree build directory are two
#           directories on the box (LCPP_BUILD_DIR, which cb-dump.sh reads as CB_BUILD_DIR). ik has no muse-glimmer; the default IK
#           is only so IKBIN can be formed.
#   GLIMMER_PY  a Python with torch (CPU), numpy and safetensors, which the NVFP4 oracle runs under: `python3` unless the caller
#           names one (BLOOMERY_BOX_ENV='GLIMMER_PY=<venv>/bin/python' on a machine whose python3 has no torch).
#
# SC2034: every name here is read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=muse-glimmer
: "${IK:=/home/user/ik-idxkey}"
: "${LCPP:=/root/llamacpp-glimmer/llama.cpp}"
: "${LCPP_BUILD_DIR:=/root/llamacpp-glimmer/build}"
: "${GLIMMER_PY:=python3}"
FOLDER=/models/Muse-Glimmer-1.5-30B-NVFP4
MODEL=${BLOOMERY_REF_MODEL:-/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
