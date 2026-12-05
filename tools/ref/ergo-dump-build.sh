#!/usr/bin/env bash
# Link ergo_dump (tools/ref/cb_dump.cpp, with tools/ref/ref_io.h) against the existing mainline build of the ergo profile
# ($LCPP/build/bin: llama.cpp 9cc2807ba, CPU, no patch; its tracked files must be clean). This does not configure or rebuild that
# tree (`just build-ergo-lcpp` does, once): a rebuild moves the libllama md5 the oracle sets name. Output:
# $BLOOMERY_DATA/bin/ergo_dump and ergo_dump.build beside it (ERGO_OUT moves them), the record tools/ref/ergo-dump.sh compares: the
# source sha256 (cpp then headers), the tree's commit and the md5 of the libllama the binary loads. The build is
# tools/ref/cb-dump.sh's; the family's part is ergo-dump.sh.
set -euo pipefail
exec bash "${BASH_SOURCE[0]%/*}/ergo-dump.sh" --build
