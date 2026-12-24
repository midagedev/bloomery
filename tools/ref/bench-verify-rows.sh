#!/usr/bin/env bash
# The verify-cost bench under the machine-wide lease: `bench_verify_rows` times one plain step, the captured passes of
# 2..8 rows and the wide arm's 9..64-row units at seeded depths, and prints the `verify rows` records (c_v per unit and
# depth) and the card's `verify witness` records. Runs under tools/box.sh after `just bench-verify-rows` (or the build
# line in its recipe) has built the binary; witness blocks bracket the timed run. On the box the timing card is the one
# timing-card.sh picks; on a machine with one card, under tools/box.sh's local mode (BLOOMERY_BOX_LOCAL=1), the card
# in view and the lease in BLOOMERY_LOCK_DIR. A prediction card is required (BLOOMERY_LEASE_CARD=docs/cards/<slug>.card).
# BLOOMERY_VERIFY_BIN names another verify bench of target/release (bench_hy4_verify, `just bench-hy4-verify`).
# Usage: bench-verify-rows.sh [bench_verify_rows args…]     (--model, --depths, --ks, --ctx; the model defaults to BLOOMERY_REF_MODEL)
set -euo pipefail
TIMING_LOCAL_RUNNER=1
# shellcheck source=tools/ref/timing-card.sh
source "${BASH_SOURCE[0]%/*}/timing-card.sh"
# shellcheck source=tools/ref/lease.sh
source "${BASH_SOURCE[0]%/*}/lease.sh"
ARGS=("$@")
NAME=${BLOOMERY_VERIFY_BIN:-bench_verify_rows}
BIN=target/release/$NAME
assert_fresh_binary "$BIN" || exit $?
WITNESS=(head-open indent card gpu-apps binary busiest)
timing_cards_before_lease
lease_take
timing_cards_start
witness pre
# `|| rc=$?`: a failed timed run still prints its post witness and rc line (see time-gate.sh).
rc=0
run_bounded timeout --kill-after=10 1800 "$BIN" ${ARGS[@]+"${ARGS[@]}"} || rc=$?
if ! timing_cards_arm ''; then
  echo "bench-verify-rows: invalid witness: $TWOCARD_WHY" >&2
  rc=1
fi
witness post
echo "$NAME ${ARGS[*]-} rc=$rc"
exit $rc
