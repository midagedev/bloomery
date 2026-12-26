#!/usr/bin/env bash
# shellcheck shell=bash
# The nemotron-super-folder profile: Nemotron 3.5 Super VL's ModelOpt NVFP4 checkpoint folder
# (nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4), the model of gate_nemotron_h_moe_folder. Sourced by ref-paths.sh when
# BLOOMERY_MODEL=nemotron-super-folder; never executed, and it exports nothing. The folder's architecture is nemotron_h_moe (the
# profile's name picks the folder, the architecture picks the engine); every other name is the nemotron_h_moe profile's.
#
#   MODEL     the real tier's model: the checkpoint folder. BLOOMERY_REF_MODEL moves it.
#   The cut   the fixture tier's model: layers 0, 1 and 7 of the folder (the first Mamba-2, MoE and attention layers) in
#             their stored bits, the embedding, the FP8 head and the final norm, the tokenizer and chat files,
#             `hf_quant_config.json` with its layer names renumbered, no `language_model.mtp.*` and no vision tower:
#             tools/fixture-cuts/nemsvlf.json, in $BLOOMERY_FIXTURE_ROOT/nemsvlf. The folder's other shards need not be on the
#             machine (--partial-source):
#               cargo build --release -p bloomery-model-hf --bin fixture
#               target/release/fixture cut <the folder> <root>/nemsvlf --spec tools/fixture-cuts/nemsvlf.json \
#                 --card-budget 8G --partial-source
#               target/release/fixture verify <root>/nemsvlf --source <the folder> --partial-source
__super_dir=${BASH_SOURCE[0]%/*}
[ "$__super_dir" != "${BASH_SOURCE[0]}" ] || __super_dir=.
# shellcheck source=tools/ref/models/nemotron_h_moe.sh
source "$__super_dir/nemotron_h_moe.sh"
unset __super_dir
# SC2034: read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=nemotron-super-folder
MODEL=${BLOOMERY_REF_MODEL:-/data/models/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4}
