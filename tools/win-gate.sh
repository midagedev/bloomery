#!/usr/bin/env bash
# The Windows host-test runner. It runs on an x86_64 Windows host under Git Bash: it refuses every other host by
# name, then hands its arguments to tools/gate.sh, which puts them after `cargo test` and owns the build and run
# bounds and the exit code.
#   ./tools/win-gate.sh -p bloomery-os -p bloomery-gguf
#   ./tools/win-gate.sh --self-test
#
# Plain cargo only: a device crate builds with `cargo oxide` (AGENTS.md "Never"), so --gpu and --oxide are refused.
# `just lab-windows` is its one caller; tools/recipes.py reads a recipe that runs this script as one whose tests run on
# x86_64-pc-windows-msvc (the orphan check, the selection's manifest views).
#
# Exit codes: tools/gate.sh's (the tests' own, 124/137 a bound passed). 64 = no arguments, --gpu or --oxide, or a host
# that is not x86_64 Windows under Git Bash (`uname -s` MINGW64_NT-* or MSYS_NT-*, `uname -m` x86_64).
#
# Test seams, read only while --self-test runs its children (it sets WIN_GATE_SELF_TEST): WIN_GATE_TEST_OS (in place of
# `uname -s`), WIN_GATE_TEST_ARCH (`uname -m`), WIN_GATE_TEST_GATE (the script run in tools/gate.sh's place).
set -u

PROG="$(basename "$0")"
PROG_DIR="$(cd "$(dirname "$0")" && pwd)"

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
  check "--oxide is refused: plain cargo only" 64 "--oxide builds a device crate" MINGW64_NT-10.0-26100 x86_64 -p p --oxide
  check "--gpu is refused: plain cargo only" 64 "--gpu builds a device crate" MINGW64_NT-10.0-26100 x86_64 --gpu -p p
  check "no arguments is a usage error" 64 "usage:" MINGW64_NT-10.0-26100 x86_64
  check "Git Bash hands every word to the gate runner and keeps its code" 7 \
    $'=-p\nbloomery-os\n--lib\n--\n--nocapture' MINGW64_NT-10.0-26100 x86_64 -p bloomery-os --lib -- --nocapture
  check "an MSYS shell is a Windows host" 7 "bloomery-os" MSYS_NT-10.0-26100 x86_64 -p bloomery-os
  rm -rf "$dir"
  echo "self-test: $pass passed, $fail failed"
  [ "$fail" -eq 0 ]
}

if [ "${1:-}" = "--self-test" ]; then
  self_test
  exit $?
fi

[ $# -gt 0 ] || die 64 "usage: $PROG <cargo test arguments> (tools/gate.sh's), or --self-test"
os=$(host_os)
arch=$(host_arch)
case "$os" in
  MINGW64_NT-* | MSYS_NT-*) [ "$arch" = x86_64 ] || die 64 "$os $arch is not an x86_64 Windows host under Git Bash" ;;
  *) die 64 "$os $arch is not an x86_64 Windows host under Git Bash: run \`just lab-windows\` there" ;;
esac
for a in "$@"; do
  [ "$a" = -- ] && break
  case "$a" in
    --oxide | --gpu) die 64 "$a builds a device crate (cargo oxide); this runner runs plain cargo on the host crates" ;;
  esac
done
gate=$(seam WIN_GATE_TEST_GATE)
[ -n "$gate" ] || gate="$PROG_DIR/gate.sh"
exec bash "$gate" "$@"
