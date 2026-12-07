#!/usr/bin/env bash
# The Windows test runner. It runs on an x86_64 Windows host under Git Bash: it refuses every other host by name, then
# hands its arguments to tools/gate.sh, which puts them after `cargo test` and owns the build and run bounds and the
# exit code.
#   ./tools/win-gate.sh -p bloomery-os -p bloomery-gguf
#   ./tools/win-gate.sh --oxide -p bloomery-gpu --release --lib -- --ignored --exact <test name>
#   ./tools/win-gate.sh --self-test
#
# Host crates (no --oxide): plain cargo. A device crate builds with `cargo oxide` (AGENTS.md "Never"), so its tests take
# --oxide.
#
# --oxide, the first word, is a device crate's call: tools/gate.sh runs it as `cargo oxide test --arch $BLOOMERY_ARCH --`
# (tools/arch.sh reads the card in view). gate.sh's --gpu is refused: its capture and replay is tools/gpu-gate.sh's, which
# needs flock and /proc. What this runner adds around gate.sh:
#   1. the pin's cargo-oxide goes first on PATH (docs/windows-build.md: ~/.cargo/cuda-oxide-bloomery/<rev>/bin, the rev
#      from ./Cargo.toml) when that directory is there; a PATH with no cargo-oxide is refused by name (70);
#      tools/oxide-host.sh then makes .cargo/cuda-oxide.toml and refuses by name an llc or a backend that is not the pin's (70);
#   2. the build runs first, outside the card's lock (gate.sh with BLOOMERY_BUILD_ONLY=1: its build bound), so a cold build
#      never holds the card; the test run then takes the lock and gives it back on every end, a signal included. The lock is
#      a hook: WIN_GATE_CARD_LOCK names a script that answers `take OWNER WAIT_S` (0 taken, 75 still held after WAIT_S
#      seconds) and `release OWNER`; unset, no lock is taken and one line says so. WIN_GATE_CARD_OWNER is the holder's name
#      (letters, digits, `_` and `-`; default win-gate-<pid>). The call waits 1800 s for the card, as tools/gpu-gate.sh does.
# A call with BLOOMERY_BUILD_ONLY set (the removed tools/gate-batch.sh (eae0d60f2)'s build lane) is gate.sh's alone after step 1: it opens no card, so no lock.
# `just lab-windows` and `just lab-windows-gpu` are its callers; tools/recipes.py reads a recipe that runs this script as
# one whose tests run on x86_64-pc-windows-msvc (the orphan check, the selection's manifest views).
#
# Exit codes: tools/gate.sh's (the tests' own, 124/137 a bound passed). 64 = no arguments, --gpu, --oxide not first or
# alone, a bad WIN_GATE_CARD_OWNER or a WIN_GATE_CARD_LOCK that is not a file, or a host that is not x86_64 Windows under
# Git Bash (`uname -s` MINGW64_NT-* or MSYS_NT-*, `uname -m` x86_64). 70 = --oxide with no cargo-oxide, tools/oxide-host.sh's
# refusal, a lock helper that failed on `take`, or one that could not `release` after a green run. 75 = the card's lock
# stayed held for 1800 s (contention, not a gate failure; the test never ran).
#
# Test seams, read only while --self-test runs its children (it sets WIN_GATE_SELF_TEST): WIN_GATE_TEST_OS (in place of
# `uname -s`), WIN_GATE_TEST_ARCH (`uname -m`), WIN_GATE_TEST_GATE (the script run in tools/gate.sh's place),
# WIN_GATE_TEST_OXIDE_HOST (in tools/oxide-host.sh's), WIN_GATE_TEST_CARD_WAIT (seconds, in place of 1800).
set -u

PROG="$(basename "$0")"
PROG_DIR="$(cd "$(dirname "$0")" && pwd)"
CARD_WAIT=1800

die() {
  # die <code> <message...>
  local code=$1
  shift
  echo "$PROG: $*" >&2
  exit "$code"
}

# seam <name>: the test seam's value, only while the self-test runs its children; empty otherwise.
seam() {
  if [ -n "${WIN_GATE_SELF_TEST:-}" ]; then
    eval "printf '%s' \"\${$1:-}\""
  fi
}

host_os() {
  local v
  v=$(seam WIN_GATE_TEST_OS)
  if [ -n "$v" ]; then printf '%s' "$v"; else uname -s; fi
}

host_arch() {
  local v
  v=$(seam WIN_GATE_TEST_ARCH)
  if [ -n "$v" ]; then printf '%s' "$v"; else uname -m; fi
}

self_test() {
  local pass=0 fail=0 dir out rc
  dir=$(mktemp -d) || die 70 "mktemp failed"
  # The stand-in for tools/gate.sh: prints the words it was handed, one per line, and ends 7.
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\nexit 7\n' >"$dir/gate.sh"
  check() {
    # check <name> <want rc> <want text> <os> <arch> <args...>: one child run; its output holds the text, or is
    # the text after a leading '=' exactly.
    local name=$1 want=$2 text=$3 os=$4 arch=$5
    shift 5
    out=$(WIN_GATE_SELF_TEST=1 WIN_GATE_TEST_OS="$os" WIN_GATE_TEST_ARCH="$arch" WIN_GATE_TEST_GATE="$dir/gate.sh" \
      bash "$PROG_DIR/$PROG" "$@" 2>&1)
    rc=$?
    if [ "$rc" = "$want" ] && case "$text" in =*) [ "$out" = "${text#=}" ] ;; *) printf '%s\n' "$out" | grep -Fq -- "$text" ;; esac; then
      pass=$((pass + 1))
      echo "self-test $name: PASS"
    else
      fail=$((fail + 1))
      echo "self-test $name: FAIL (rc $rc, want $want and '$text'): $out"
    fi
  }
  check "a Linux host is refused by name" 64 "Linux x86_64 is not an x86_64 Windows host" Linux x86_64 -p p
  check "a Mac is refused by name" 64 "Darwin arm64 is not an x86_64 Windows host" Darwin arm64 -p p
  check "Windows on Arm is refused by name" 64 "MINGW64_NT-10.0-26100 aarch64 is not" MINGW64_NT-10.0-26100 aarch64 -p p
  check "Cygwin is refused by name" 64 "CYGWIN_NT-10.0 x86_64 is not" CYGWIN_NT-10.0 x86_64 -p p
  check "--oxide after another word is refused: gate.sh reads it first only" 64 "--oxide is the call's first word" MINGW64_NT-10.0-26100 x86_64 -p p --oxide
  check "--oxide alone is refused" 64 "--oxide needs cargo test arguments" MINGW64_NT-10.0-26100 x86_64 --oxide
  check "--gpu is refused: gpu-gate.sh's flock and /proc" 64 "--gpu is gate.sh's capture and replay" MINGW64_NT-10.0-26100 x86_64 --gpu -p p
  check "no arguments is a usage error" 64 "usage:" MINGW64_NT-10.0-26100 x86_64
  check "Git Bash hands every word to the gate runner and keeps its code" 7 \
    $'=-p\nbloomery-os\n--lib\n--\n--nocapture' MINGW64_NT-10.0-26100 x86_64 -p bloomery-os --lib -- --nocapture
  check "an MSYS shell is a Windows host" 7 "bloomery-os" MSYS_NT-10.0-26100 x86_64 -p bloomery-os

  # --oxide on stand-ins: gate.sh (logs `build` for its BLOOMERY_BUILD_ONLY call and `run` for the other), oxide-host.sh and
  # the card's lock helper append what they were asked to one log. The child runs in a tree whose Cargo.toml names the rev
  # abc123, with HOME holding that rev's cargo-oxide stand-in, and a PATH that holds none.
  mkdir -p "$dir/tree" "$dir/home/.cargo/cuda-oxide-bloomery/abc123/bin" "$dir/nohome"
  printf 'cuda-device = { git = "https://x/y", rev = "abc123" }\n' >"$dir/tree/Cargo.toml"
  printf '#!/bin/sh\n' >"$dir/home/.cargo/cuda-oxide-bloomery/abc123/bin/cargo-oxide"
  chmod +x "$dir/home/.cargo/cuda-oxide-bloomery/abc123/bin/cargo-oxide"
  cat >"$dir/oxgate.sh" <<'EOF'
if [ "${BLOOMERY_BUILD_ONLY:-}" = 1 ]; then
  echo "build $*" >>"$OXLOG"
  exit "${OXBUILD_RC:-0}"
fi
echo "run $*" >>"$OXLOG"
[ -z "${OXHANG:-}" ] || exec sleep 30
exit "${OXRC:-0}"
EOF
  cat >"$dir/oxhost.sh" <<'EOF'
echo oxide-host >>"$OXLOG"
exit "${OXHOST_RC:-0}"
EOF
  cat >"$dir/lock.sh" <<'EOF'
echo "lock $*" >>"$OXLOG"
case "$1" in
  take) exit "${LOCK_TAKE_RC:-0}" ;;
  release) exit "${LOCK_RELEASE_RC:-0}" ;;
esac
EOF
  oxrun() {
    # oxrun <extra env words...> -- <runner args...>: one child run in the tree, its output in $out, its code in $rc.
    local envs=()
    while [ "$1" != -- ]; do
      envs+=("$1")
      shift
    done
    shift
    : >"$dir/ox.log"
    out=$(cd "$dir/tree" && env WIN_GATE_SELF_TEST=1 WIN_GATE_TEST_OS=MINGW64_NT-10.0-26100 WIN_GATE_TEST_ARCH=x86_64 \
      WIN_GATE_TEST_GATE="$dir/oxgate.sh" WIN_GATE_TEST_OXIDE_HOST="$dir/oxhost.sh" WIN_GATE_TEST_CARD_WAIT=3 \
      OXLOG="$dir/ox.log" HOME="$dir/home" PATH=/usr/bin:/bin WIN_GATE_CARD_LOCK="$dir/lock.sh" WIN_GATE_CARD_OWNER=ox \
      ${envs[@]+"${envs[@]}"} bash "$PROG_DIR/$PROG" "$@" 2>&1)
    rc=$?
  }
  ocheck() {
    # ocheck <name> <want rc> <want log, lines joined by |> <want text in the output or ''> <extra env words...>: --oxide -p p --lib
    local name=$1 want=$2 wlog=$3 text=$4 log
    shift 4
    oxrun ${1+"$@"} -- --oxide -p p --lib
    log=$(paste -sd'|' "$dir/ox.log")
    if [ "$rc" = "$want" ] && [ "$log" = "$wlog" ] && printf '%s\n' "$out" | grep -Fq -- "$text"; then
      pass=$((pass + 1))
      echo "self-test $name: PASS"
    else
      fail=$((fail + 1))
      echo "self-test $name: FAIL (rc $rc, want $want; log '$log', want '$wlog'; want '$text'): $out"
    fi
  }
  local ran='oxide-host|build --oxide -p p --lib|lock take ox 3|run --oxide -p p --lib'
  ocheck "--oxide: the pin's cargo-oxide, oxide-host, the build outside the lock, the run inside it" 0 "$ran|lock release ox" ''
  ocheck "--oxide: a red run keeps its code and gives the lock back" 101 "$ran|lock release ox" '' OXRC=101
  ocheck "--oxide: a red build takes no lock" 101 'oxide-host|build --oxide -p p --lib' '' OXBUILD_RC=101
  ocheck "--oxide: a lock held past the wait ends 75 and runs nothing" 75 'oxide-host|build --oxide -p p --lib|lock take ox 3' \
    "stayed held for 3s" LOCK_TAKE_RC=75
  ocheck "--oxide: a lock helper that fails on take ends 70" 70 'oxide-host|build --oxide -p p --lib|lock take ox 3' \
    "ended 3 on take" LOCK_TAKE_RC=3
  ocheck "--oxide: a lock that cannot be released after a green run ends 70" 70 "$ran|lock release ox" \
    "could not release ox" LOCK_RELEASE_RC=1
  ocheck "--oxide: a lock that cannot be released does not mask a red run" 101 "$ran|lock release ox" \
    "could not release ox" LOCK_RELEASE_RC=1 OXRC=101
  ocheck "--oxide: oxide-host's refusal ends the call before the build" 70 'oxide-host' '' OXHOST_RC=70
  ocheck "--oxide: no cargo-oxide on PATH is refused by name" 70 '' "no cargo-oxide on PATH" HOME="$dir/nohome"
  ocheck "--oxide: no WIN_GATE_CARD_LOCK runs unlocked and says so" 0 'oxide-host|build --oxide -p p --lib|run --oxide -p p --lib' \
    "WIN_GATE_CARD_LOCK is unset" WIN_GATE_CARD_LOCK=
  ocheck "--oxide: a lock hook that is no file is refused" 64 '' \
    "is not a file" WIN_GATE_CARD_LOCK="$dir/none.sh"
  ocheck "--oxide: an owner with a space is refused" 64 '' "WIN_GATE_CARD_OWNER" 'WIN_GATE_CARD_OWNER=a b'
  ocheck "--oxide: a build-only call (the removed batch runner's build lane) is gate.sh's alone" 0 'oxide-host|build --oxide -p p --lib' '' BLOOMERY_BUILD_ONLY=1
  # A TERM to the runner while the test runs: the test is stopped, the lock given back, the code 143. The runner's pid is
  # the one captured here.
  : >"$dir/ox.log"
  (cd "$dir/tree" && exec env WIN_GATE_SELF_TEST=1 WIN_GATE_TEST_OS=MINGW64_NT-10.0-26100 WIN_GATE_TEST_ARCH=x86_64 \
    WIN_GATE_TEST_GATE="$dir/oxgate.sh" WIN_GATE_TEST_OXIDE_HOST="$dir/oxhost.sh" WIN_GATE_TEST_CARD_WAIT=3 \
    OXLOG="$dir/ox.log" HOME="$dir/home" PATH=/usr/bin:/bin WIN_GATE_CARD_LOCK="$dir/lock.sh" WIN_GATE_CARD_OWNER=ox OXHANG=1 \
    bash "$PROG_DIR/$PROG" --oxide -p p --lib >/dev/null 2>&1) &
  local runner=$! tries=0 log
  while ! grep -q '^run ' "$dir/ox.log" && [ "$tries" -lt 100 ]; do
    tries=$((tries + 1))
    sleep 0.1
  done
  kill -TERM "$runner" 2>/dev/null
  wait "$runner"
  rc=$?
  log=$(paste -sd'|' "$dir/ox.log")
  if [ "$rc" = 143 ] && [ "$log" = "$ran|lock release ox" ]; then
    pass=$((pass + 1))
    echo "self-test --oxide: a TERM stops the run and gives the lock back: PASS"
  else
    fail=$((fail + 1))
    echo "self-test --oxide: a TERM stops the run and gives the lock back: FAIL (rc $rc, want 143; log '$log')"
  fi
  rm -rf "$dir"
  echo "self-test: $pass passed, $fail failed"
  [ "$fail" -eq 0 ]
}

if [ "${1:-}" = "--self-test" ]; then
  self_test
  exit $?
fi

[ $# -gt 0 ] || die 64 "usage: $PROG [--oxide] <cargo test arguments> (tools/gate.sh's), or --self-test"
os=$(host_os)
arch=$(host_arch)
case "$os" in
  MINGW64_NT-* | MSYS_NT-*) [ "$arch" = x86_64 ] || die 64 "$os $arch is not an x86_64 Windows host under Git Bash" ;;
  *) die 64 "$os $arch is not an x86_64 Windows host under Git Bash: run \`just lab-windows\` there" ;;
esac
oxide=0
first=1
for a in "$@"; do
  [ "$a" = -- ] && break
  case "$a" in
    --gpu) die 64 "--gpu is gate.sh's capture and replay through tools/gpu-gate.sh (flock, /proc); a device test runs here with --oxide as the first word, under the card's lock" ;;
    --oxide)
      [ "$first" = 1 ] || die 64 "--oxide is the call's first word: gate.sh reads it there only"
      oxide=1
      ;;
  esac
  first=0
done
[ "$oxide" = 0 ] || [ $# -gt 1 ] || die 64 "--oxide needs cargo test arguments after it (-p <crate> --lib …)"
gate=$(seam WIN_GATE_TEST_GATE)
[ -n "$gate" ] || gate="$PROG_DIR/gate.sh"
[ "$oxide" = 1 ] || exec bash "$gate" "$@"

# --oxide: a device crate's tests. The environment's words first, then the toolchain: the pin's cargo-oxide, then
# tools/oxide-host.sh's checks.
CARD_LOCK=${WIN_GATE_CARD_LOCK:-}
OWNER=${WIN_GATE_CARD_OWNER:-win-gate-$$}
[[ $OWNER =~ ^[A-Za-z0-9_-]+$ ]] || die 64 "WIN_GATE_CARD_OWNER is letters, digits, _ and - (unset: win-gate-<pid>), got '$OWNER'"
[ -z "$CARD_LOCK" ] || [ -f "$CARD_LOCK" ] || die 64 "WIN_GATE_CARD_LOCK names $CARD_LOCK, which is not a file"
HELD=0
CHILD=''
rev=$(sed -n 's/^cuda-device = .*rev = "\([0-9a-f]*\)".*/\1/p' Cargo.toml 2> /dev/null | head -n 1)
if [ -n "$rev" ] && [ -d "$HOME/.cargo/cuda-oxide-bloomery/$rev/bin" ]; then
  PATH="$HOME/.cargo/cuda-oxide-bloomery/$rev/bin:$PATH"
  export PATH
fi
command -v cargo-oxide > /dev/null 2>&1 || die 70 "no cargo-oxide on PATH (docs/windows-build.md: the pin's is ~/.cargo/cuda-oxide-bloomery/<rev>/bin)"
oxide_host=$(seam WIN_GATE_TEST_OXIDE_HOST)
[ -n "$oxide_host" ] || oxide_host="$PROG_DIR/oxide-host.sh"
bash "$oxide_host" || exit $?
# A build-only call (the removed tools/gate-batch.sh (eae0d60f2)'s build lane) opens no card, so it takes no lock.
[ "${BLOOMERY_BUILD_ONLY:-0}" = 0 ] || exec bash "$gate" "$@"

take_card() {
  local wait rc
  if [ -z "$CARD_LOCK" ]; then
    echo "$PROG: WIN_GATE_CARD_LOCK is unset: the test runs on the card without a lock" >&2
    return 0
  fi
  wait=$(seam WIN_GATE_TEST_CARD_WAIT)
  [ -n "$wait" ] || wait=$CARD_WAIT
  bash "$CARD_LOCK" take "$OWNER" "$wait"
  rc=$?
  case $rc in
    0) HELD=1 ;;
    75) die 75 "the card's lock stayed held for ${wait}s: contention, not a gate failure; the test did not run" ;;
    *) die 70 "the lock helper $CARD_LOCK ended $rc on take" ;;
  esac
}

release_card() {
  [ "$HELD" = 1 ] || return 0
  HELD=0
  bash "$CARD_LOCK" release "$OWNER" || {
    echo "$PROG: the lock helper $CARD_LOCK could not release $OWNER" >&2
    return 70
  }
}

# stop <code>: a signal stops the run (a pid this runner started), then ends the runner; the EXIT trap gives the lock back.
# shellcheck disable=SC2329 # the signal traps below run it
stop() {
  if [ -n "$CHILD" ]; then
    kill -TERM "$CHILD" 2> /dev/null
    wait "$CHILD" 2> /dev/null
    CHILD=''
  fi
  exit "$1"
}

# The build, outside the lock: gate.sh's build phase under its build bound, its own code on a red one.
BLOOMERY_BUILD_ONLY=1 bash "$gate" "$@" || exit $?
take_card
trap release_card EXIT
trap 'stop 143' TERM
trap 'stop 130' INT
trap 'stop 129' HUP
# The run, a child this shell waits on, so that a signal reaches the traps while it runs.
bash "$gate" "$@" &
CHILD=$!
wait "$CHILD"
rc=$?
CHILD=''
release_card || [ "$rc" -ne 0 ] || rc=70
trap - EXIT
exit "$rc"
