#!/usr/bin/env bash
# Hold the machine-wide lease for a job that has no timing runner: a sysctl A/B, a probe beside a
# concurrent load, a conversion that needs the box to itself. The one sanctioned way; a raw `flock`
# on the lease file is not a lease — it carries no card and no witness, so its log cannot say what
# the run was for or what it predicted.
#
#   tools/ref/lease-hold.sh --card docs/cards/<slug>.card [--no-card] -- <command…>
#
# The run names the card it times in TIMING_GPU (the take then waits until that card is empty), or says
# --no-card: a run on the host alone, or one whose rates nobody reads. With neither it is refused (64),
# since it would run beside a gate on the card and its log would not say so.
#
# The card goes through lease_take (tools/ref/lease.sh), the same check every runner gets: its path,
# sha256 and body go into the log as [lease] lines, and a missing or refused card exits with
# tools/ref/card.py's code before the lease is taken. An ab or noninf card is checked at its own `rounds` (or
# BLOOMERY_AB_ROUNDS): the command's arms are its own to count. The lease is held on descriptor 9 for
# the command's life, `witness pre` and `witness post` bracket the command, and the command's exit
# code is this script's. The command inherits descriptor 9, like every runner's child: a process it
# leaves running is still heavy work — a conversion beside a timed run evicts that run's page cache —
# so it keeps the lease until it exits, and the next waiter names it (lease_holders) instead of
# recording rows beside it. The lease ends when the last process holding the descriptor ends, on
# every exit path — the kernel closes it even when a process is killed. The command must not take
# the lease itself: it runs with BLOOMERY_LEASE_HELD set to this script's pid, and lease_take refuses
# under it (exit 64) rather than wait on the lease held here. Runs on the box, through tools/box.sh.
set -euo pipefail
# shellcheck source=tools/ref/lease.sh
source "${BASH_SOURCE[0]%/*}/lease.sh"
USAGE='usage: tools/ref/lease-hold.sh --card docs/cards/<slug>.card [--no-card] -- <command…>'
card=
no_card=0
while [ $# -gt 0 ]; do
  case $1 in
    --card)
      [ $# -ge 2 ] || { echo "lease-hold: --card needs a path; $USAGE" >&2; exit 64; }
      card=$2
      shift 2
      ;;
    --no-card)
      no_card=1
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "lease-hold: unknown argument '$1'; $USAGE" >&2
      exit 64
      ;;
  esac
done
[ -n "$card" ] || { echo "lease-hold: no --card; $USAGE" >&2; exit 64; }
[ $# -gt 0 ] || { echo "lease-hold: no command after --; $USAGE" >&2; exit 64; }
if [ -z "${TIMING_GPU:-}" ] && [ "$no_card" = 0 ]; then
  echo "lease-hold: TIMING_GPU names no card, so the take would not wait for an empty one: export TIMING_GPU, or pass --no-card for a run that times no card" >&2
  exit 64
fi
if [ -n "${TIMING_GPU:-}" ] && [ "$no_card" = 1 ]; then
  echo "lease-hold: --no-card, and TIMING_GPU names $TIMING_GPU" >&2
  exit 64
fi
if [ -n "${BLOOMERY_LEASE_CARD:-}" ] && [ "$BLOOMERY_LEASE_CARD" != "$card" ]; then
  echo "lease-hold: --card $card and BLOOMERY_LEASE_CARD=$BLOOMERY_LEASE_CARD name two cards" >&2
  exit 64
fi
# Exported, so a process the command starts carries the card in its environment, where a waiter's
# holder line reads it (lease_holders).
export BLOOMERY_LEASE_CARD=$card
# Machine-wide fields only: the command is not this script's to describe. head-epoch gives the
# seconds a command's own log can be lined up against. card-empty is the take's own finding on the card
# the caller names in TIMING_GPU (the gate lock free, no compute process, lease_take): a caller that
# exports TIMING_GPU gets the wait for the card and the line in the start block, one that does not times no card.
WITNESS=(head-epoch indent loadavg pressure-cpu pressure-io meminfo pgmajfault gpu-apps card-empty busiest lock-holder)
lease_take
# The release line says whether the lease is free: a process the command left running still holds it.
# The trace (lease.sh) gets the same answer as a `let_go` line; its `free` line is the waiter's.
trap 'lease_release; lease_hold_released' EXIT
lease_hold_released() {
  local rc=0
  lease_free || rc=$?
  case $rc in
    0) lease_trace_let_go 0 ;;
    1) lease_trace_let_go 1 ;;
    *) lease_trace_let_go '?' ;;
  esac
  case $rc in
    0) echo "[lease] released at $(now)" ;;
    1)
      echo "[lease] this process let go at $(now), but the lease is still held — by what the command left running, or by the next runner that took it:"
      lease_holders "$LEASE_LOCK"
      ;;
    *) echo "[lease] this process let go at $(now); whether the lease is free cannot be told (above)" ;;
  esac
}
echo "[lease-hold] command: $*"
witness pre
t0=$(date +%s)
rc=0
# No duration limit: timeout supplies the child group for run_bounded's cancellation.
BLOOMERY_LEASE_HELD=$$ run_bounded timeout --kill-after=10 0 "$@" || rc=$?
witness post
echo "[lease-hold] rc=$rc held=$(($(date +%s) - t0)) s"
exit "$rc"
