#!/usr/bin/env bash
# Bring the box's Cargo.lock back to this tree after a box-side cargo run.
#
# box.sh syncs one way (Mac -> box). After a dependency edit, cargo rewrites the
# box's copy of Cargo.lock and nothing carries it back: the next sync restores the
# old lock, cargo rewrites it again, and every timing runner refuses its binary as
# older than its sources (the lock's box-side mtime keeps moving). `just check`
# calls this last, so the refreshed lock lands in the worktree and in the round's
# diff. Prints one line when the lock changed; silent when it did not.
# Under BLOOMERY_BOX_LOCAL=1 (box.sh's local mode) cargo ran in this tree, so there is nothing to bring back.
# Under BLOOMERY_BOX_VIA=pumasi cargo ran in pumasi's checkout, not in $REMOTE, whose lock may be an older run's: the lock comes back with
# the command itself (BLOOMERY_BOX_GET=Cargo.lock on both lines of `just check`), and a call without that is refused (64).
set -euo pipefail
[ "${BLOOMERY_BOX_LOCAL:-0}" != 1 ] || exit 0
if [ "${BLOOMERY_BOX_VIA:-ssh}" = pumasi ]; then
  case " ${BLOOMERY_BOX_GET:-} " in *" Cargo.lock "*) exit 0 ;; esac
  echo "lock-back: with BLOOMERY_BOX_VIA=pumasi the box's remote directory is not where cargo ran, so its Cargo.lock is not read: run the command itself with BLOOMERY_BOX_GET=Cargo.lock" >&2
  exit 64
fi
HOST=${BLOOMERY_BOX:-ws}
HERE=$(cd "$(dirname "$0")/.." && pwd)
REMOTE=${BLOOMERY_REMOTE:-"~/repo/$(basename "$HERE")"}
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
# $REMOTE expands here on purpose; its "~" stays literal and the box shell expands it.
# shellcheck disable=SC2029
ssh "$HOST" "cat $REMOTE/Cargo.lock" > "$tmp"
if [ ! -s "$tmp" ]; then
  echo "lock-back: the box's $REMOTE/Cargo.lock is empty or missing" >&2
  exit 1
fi
if ! cmp -s "$HERE/Cargo.lock" "$tmp"; then
  cp "$tmp" "$HERE/Cargo.lock"
  echo "lock-back: Cargo.lock refreshed from the box ($REMOTE) — commit it with the dependency edit"
fi
