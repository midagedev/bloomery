#!/usr/bin/env bash
# The give-back pair's DEPTH_SERVE_AFTER command (docs/cards/cache046-giveback-pair*.card): no blank in its name, so
# BLOOMERY_BOX_ENV carries it. It runs giveback-pair.py's hook on the server the runner's timed request just
# answered, reading the runner's own prose ids unless GIVEBACK_PAIR_IDS names a file; the request order is
# GIVEBACK_PAIR_ORDER (LSL unless giveback-pair-run.sh --order set it).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
: "${GIVEBACK_PAIR_IDS:=${DEPTH_SERVE_IDS:-${BLOOMERY_DATA:?BLOOMERY_DATA is unset}/${BLOOMERY_MODEL:-inkling2}/corpus-prose.ids}}"
export GIVEBACK_PAIR_IDS
exec python3 -I "$here/giveback-pair.py" hook
