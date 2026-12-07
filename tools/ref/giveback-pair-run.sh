#!/usr/bin/env bash
# One call of the K/V give-back pair (docs/cards/cache046-giveback-pair.card): run from the tree's root,
#   bash tools/ref/giveback-pair-run.sh off|reset      the call with --kv-giveback off or reset
#   bash tools/ref/giveback-pair-run.sh table OFF_LOG RESET_LOG      the two calls' logs as the card's table
# Through `just depth-serve`: the runner's lease (taken under the card), witness blocks, guards and timed request
# (S0, the fresh server's short request) are its own; DEPTH_SERVE_AFTER is giveback-pair-hook.sh, which sends the
# long request L1, the short S1 and the long L2 to the same server. BLOOMERY_DRY=1 in the environment prints the
# plan and each binary's state and takes no lease. The tree names its own binary: `just depth-serve` builds it
# when the arm names this tree, and the runner refuses a binary older than its sources.
set -eu
arm=${1:-}
case $arm in
  off | reset) ;;
  table) exec python3 -I "$(dirname "$0")/giveback-pair.py" table "${2:?OFF_LOG}" "${3:?RESET_LOG}" ;;
  *) echo "usage: giveback-pair-run.sh off|reset | table OFF_LOG RESET_LOG" >&2; exit 64 ;;
esac
tree=$(basename "$PWD")
small=/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
echo "giveback-pair-run: arm $arm; predicted wall 20..28 min [derived: 40 s load + S0 7 s + two long requests of 98,000 ids at pp 120..180 tok/s]" >&2
BLOOMERY_MODEL=inkling2 BLOOMERY_AB_ROUNDS=1 BLOOMERY_BOX_ENV="BLOOMERY_LEASE_CARD=docs/cards/cache046-giveback-pair.card BLOOMERY_REF_MODEL=$small DEPTH_SERVE_CTX=98304 DEPTH_SERVE_N=128 DEPTH_SERVE_SERVER_ARGS=--kv-giveback,$arm BLOOMERY_ARM_BOUND=3000 DEPTH_SERVE_AFTER_BOUND=2800 DEPTH_SERVE_AFTER=tools/ref/giveback-pair-hook.sh GIVEBACK_PAIR_ARM=$arm GIVEBACK_PAIR_BOUND=1500 ${BLOOMERY_BOX_ENV:-}" \
  exec just depth-serve "$tree:512"
