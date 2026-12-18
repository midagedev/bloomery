#!/usr/bin/env bash
# One call of the K/V give-back pair (docs/cards/cache046-giveback-pair.card, ...-pair2.card): run from the tree's root,
#   bash tools/ref/giveback-pair-run.sh off|reset [--order LSL|SLSS]    the call with --kv-giveback off or reset
#   bash tools/ref/giveback-pair-run.sh table OFF_LOG RESET_LOG         the two calls' logs as the card's table
#   bash tools/ref/giveback-pair-run.sh self-test                       the hook and the table against a stub, no box
# --order names the requests the hook sends after the runner's S0 (giveback-pair.py's doc): LSL, the first pair
# (card cache046-giveback-pair.card, the default), or SLSS, the second (card cache046-giveback-pair2.card): two short
# requests before the long one and two after it, so the short request's first-request bias is measured, not assumed.
# Through `just depth-serve`: the runner's lease (taken under the card), witness blocks, guards and timed request
# (S0, the fresh server's short request) are its own; DEPTH_SERVE_AFTER is giveback-pair-hook.sh, which sends the
# order's requests to the same server. BLOOMERY_DRY=1 in the environment prints the plan and each binary's state and
# takes no lease. The tree names its own binary: `just depth-serve` builds it when the arm names this tree, and the
# runner refuses a binary older than its sources. Both calls of a pair take the same --order.
set -eu
arm=${1:-}
case $arm in
  off | reset) ;;
  table) exec python3 -I "$(dirname "$0")/giveback-pair.py" table "${2:?OFF_LOG}" "${3:?RESET_LOG}" ;;
  self-test) exec python3 -I "$(dirname "$0")/giveback-pair.py" --self-test ;;
  *) echo "usage: giveback-pair-run.sh off|reset [--order LSL|SLSS] | table OFF_LOG RESET_LOG | self-test" >&2; exit 64 ;;
esac
shift
order=LSL
if [ "${1:-}" = --order ]; then
  order=${2:-}
  shift 2
fi
[ $# -eq 0 ] || { echo "giveback-pair-run: unexpected argument '$1'" >&2; exit 64; }
case $order in
  LSL) card=cache046-giveback-pair.card; wall="20..28 min [derived: 40 s load + S0 7 s + two long requests of 98,000 ids at pp 120..180 tok/s]" ;;
  SLSS) card=cache046-giveback-pair2.card; wall="10..13 min [derived: one long request of 573 s (the first pair's L1) + 32 s (warm) or 166 s (cold load) of the rest, the first pair's two calls]" ;;
  *) echo "giveback-pair-run: --order is LSL or SLSS (a new order gets its own card), got '$order'" >&2; exit 64 ;;
esac
tree=$(basename "$PWD")
small=/data/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
echo "giveback-pair-run: arm $arm, order $order; predicted wall $wall" >&2
BLOOMERY_MODEL=inkling2 BLOOMERY_AB_ROUNDS=1 BLOOMERY_BOX_ENV="BLOOMERY_LEASE_CARD=docs/cards/$card BLOOMERY_REF_MODEL=$small DEPTH_SERVE_CTX=98304 DEPTH_SERVE_N=128 DEPTH_SERVE_SERVER_ARGS=--kv-giveback,$arm BLOOMERY_ARM_BOUND=3000 DEPTH_SERVE_AFTER_BOUND=2800 DEPTH_SERVE_AFTER=tools/ref/giveback-pair-hook.sh GIVEBACK_PAIR_ARM=$arm GIVEBACK_PAIR_ORDER=$order GIVEBACK_PAIR_BOUND=1500 ${BLOOMERY_BOX_ENV:-}" \
  exec just depth-serve "$tree:512"
