#!/usr/bin/env bash
# shellcheck shell=bash
# The hy_v4_flash-conv profile: a Hy4.1-flash file in the form llama.cpp's converter gives it (Xylolabs/Hy4.1-flash-GGUF Q4_K_M: an
# IQ4_NL n-gram table, F32 compressor projections, rope sections, no next-token block), the profile whose GGUF fixture is the cut of
# that file's header (crates/model/src/arch/registry.rs PROFILE_FIXTURES, the hy41 row of tools/fixture-dirs.tsv). Sourced by
# ref-paths.sh when BLOOMERY_MODEL=hy_v4_flash-conv; never executed, and it exports nothing. Every name but MODEL_NAME and MODEL is
# the hy_v4_flash profile's.
__conv_dir=${BASH_SOURCE[0]%/*}
[ "$__conv_dir" != "${BASH_SOURCE[0]}" ] || __conv_dir=.
# shellcheck source=tools/ref/models/hy_v4_flash.sh
source "$__conv_dir/hy_v4_flash.sh"
unset __conv_dir
# SC2034: read by the file that sources this one.
# shellcheck disable=SC2034
MODEL_NAME=hy_v4_flash-conv
# shellcheck disable=SC2034
MODEL=${BLOOMERY_REF_MODEL:-/data/models/Hy4.1-flash-Xylolabs-GGUF/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf}
