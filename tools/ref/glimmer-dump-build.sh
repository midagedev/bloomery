#!/usr/bin/env bash
# Link glimmer_dump (tools/ref/cb_dump.cpp, with tools/ref/ref_io.h) against the existing mainline build of the muse-glimmer profile
# ($LCPP_BUILD_DIR/bin: llama.cpp e922afc6e, PR 35153's merge, CPU, no patch; the tree's tracked files must be clean). This does not
# configure or rebuild that tree: a rebuild moves the libllama md5 the oracle sets name. Output: $BLOOMERY_DATA/bin/glimmer_dump and
# glimmer_dump.build beside it (GLIMMER_OUT moves them), the record tools/ref/glimmer-dump.sh compares: the source sha256 (cpp then
# header), the tree's commit and the md5 of the libllama the binary loads, the 12 digits the refset family pins. The build is
# tools/ref/cb-dump.sh's; the family's part is glimmer-dump.sh.
set -euo pipefail
exec bash "${BASH_SOURCE[0]%/*}/glimmer-dump.sh" --build
