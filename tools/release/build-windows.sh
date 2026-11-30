#!/usr/bin/env bash
# Builds the prebuilt Windows release on a Windows host (Git Bash, x86_64-pc-windows-msvc) and packs it as a zip:
# bloomery-<v>-windows-x86_64-cuda-sm120a.zip, the same binaries and layout words as the Linux tarball
# (tools/release/build.sh): bin/, LICENSE, THIRD_PARTY_NOTICES.md, serving.md, README.md, VERSION.
#
# The GPU code stays PTX in the binary's `.oxart` section, which the driver compiles for the card on the first start and
# caches, as the Linux sm_86 archive does: the cubin packing of the Linux sm_120a archive (tools/oxart-pack.sh) renames
# an ELF section, which a PE file cannot take. The engine reads the bundles from the running executable alike on both.
#
# The failures it blocks, each checked before anything is packed:
#   - a binary that is not x86-64 (a PE's machine field);
#   - a binary that imports a DLL a machine with only the NVIDIA driver lacks: the allowed set is Windows' own DLLs, the
#     driver's nvcuda.dll, and the VC runtime DLLs the archive carries beside the binaries (copied from the build host's
#     VC redist folder, which licenses them for that);
#   - a binary with no embedded PTX of sm_120a, or PTX for another target;
#   - a --version that does not name the version and the commit;
#   - host code built for the build host's CPU: the release builds with -C target-cpu=x86-64-v3, as the Linux archives do.
# Usage: tools/release/build-windows.sh <version> <commit>
#        tools/release/build-windows.sh --check <dir>   (the binary checks alone, on <dir>/<bin>.exe; builds and packs nothing)
#        tools/release/build-windows.sh --self-test     (the import and PTX checks on stub tools; runs on any host)
# Tools: cargo oxide (docs/windows-build.md), llvm-readobj and llvm-strings (LLVM 21's bin), python3 (the zip), sha256sum.
# Writes target/release-dist/$NAME.zip and $NAME.zip.sha256; the zip holds a SHA256SUMS of its own files.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
BINS=(bloomery-serve bloomery-quantize)
ARCH=sm_120a
PLATFORM=windows-x86_64-cuda-sm120a
HOST_CPU=x86-64-v3
FEATURES=glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint
# Windows' own DLLs, and the driver's. A name is compared in lower case.
SYSTEM_DLLS='^(kernel32|kernelbase|ntdll|advapi32|user32|shell32|ole32|oleaut32|ws2_32|bcrypt|bcryptprimitives|crypt32|secur32|userenv|psapi|dbghelp|iphlpapi|shlwapi|synchronization|powrprof|winmm|version|setupapi|cfgmgr32|ucrtbase|api-ms-win-[a-z0-9-]+|ext-ms-win-[a-z0-9-]+|nvcuda)\.dll$'
# The VC runtime the archive carries beside the binaries.
VC_DLLS='^(vcruntime140|vcruntime140_1|msvcp140|msvcp140_1|msvcp140_2|concrt140)\.dll$'

fail() { echo "build-windows.sh: $*" >&2; exit 1; }

# imports <exe>: the DLLs <exe> imports, one a line, in lower case (llvm-readobj --coff-imports).
imports() {
  llvm-readobj --coff-imports "$1" | sed -n 's/^ *Name: *\(.*\.[dD][lL][lL]\) *$/\1/p' | tr 'A-Z' 'a-z' | sort -u
}

# check_bin <exe> <version> <commit>: the archive's checks on one binary; prints one summary line, rc 1 on a failed check.
check_bin() {
  local f=$1 version=$2 commit=$3 b machine bad targets v rc=0
  b=${f##*/}
  machine=$(llvm-readobj --file-headers "$f" | sed -n 's/^ *Machine: *\([A-Z0-9_]*\).*/\1/p' | head -1)
  if [ "$machine" != IMAGE_FILE_MACHINE_AMD64 ]; then
    echo "build-windows.sh: $b is a binary for '$machine', not IMAGE_FILE_MACHINE_AMD64" >&2
    rc=1
  fi
  bad=$(imports "$f" | grep -Ev "$SYSTEM_DLLS" | grep -Ev "$VC_DLLS" || true)
  if [ -n "$bad" ]; then
    echo "build-windows.sh: $b imports a DLL outside Windows, the driver and the VC runtime: $(echo $bad)" >&2
    rc=1
  fi
  targets=$(llvm-strings -n 8 "$f" | sed -n 's/^\.target[[:space:]][[:space:]]*\([a-z0-9_]*\).*/\1/p' | sort -u | tr '\n' ' ')
  if [ "$targets" != "$ARCH " ]; then
    echo "build-windows.sh: $b embeds PTX targets [$targets], not $ARCH alone" >&2
    rc=1
  fi
  if [ -n "$commit" ]; then
    if ! v=$("$f" --version); then
      echo "build-windows.sh: $b --version failed" >&2
      rc=1
    elif [[ "$v" != *"$commit"* || "$v" != *" $version ("* ]]; then
      echo "build-windows.sh: $b --version does not name the version $version and the commit $commit: $v" >&2
      rc=1
    fi
  fi
  echo "build-windows.sh: $b machine=$machine imports=[$(imports "$f" | tr '\n' ' ')] ptx=[$targets] bytes=$(stat -c %s "$f")"
  return "$rc"
}

# vc_redist: the folder of the build host's VC runtime DLLs that a redistributing application copies (VCToolsRedistDir's
# x64\Microsoft.VC*.CRT, found through vswhere when the variable is not set).
vc_redist() {
  local base vswhere
  base=${VCToolsRedistDir:-}
  if [ -z "$base" ]; then
    vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    [ -x "$vswhere" ] || fail "no VCToolsRedistDir and no vswhere.exe: the VC runtime DLLs cannot be found"
    base=$("$vswhere" -latest -products '*' -property installationPath | tr -d '\r')
    base=$(cygpath -u "$base")/VC/Redist/MSVC
    base=$(ls -d "$base"/14.* 2> /dev/null | sort -V | tail -1)
  fi
  ls -d "$(cygpath -u "$base")"/x64/Microsoft.VC*.CRT 2> /dev/null | sort -V | tail -1
}

self_test() {
  local t fails=0
  t=$(mktemp -d)
  trap 'rm -rf "$t"' RETURN
  mkdir "$t/stubs"
  # A stub llvm-readobj answers from STUB_MACHINE and STUB_IMPORTS; a stub llvm-strings from STUB_STRINGS.
  printf '#!/bin/sh\ncase "$1" in --file-headers) echo "  Machine: $STUB_MACHINE (0x8664)";; --coff-imports) for d in $STUB_IMPORTS; do echo "  Name: $d"; done;; esac\n' > "$t/stubs/llvm-readobj"
  printf '#!/bin/sh\nprintf "%%b\\n" "$STUB_STRINGS"\n' > "$t/stubs/llvm-strings"
  chmod +x "$t/stubs/"*
  : > "$t/bin.exe"
  expect() {
    local name=$1 want=$2 want_line=$3 out rc
    shift 3
    out=$(env PATH="$t/stubs:$PATH" "$@" "$t/bin.exe" 0.3.19 "" 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$want" ] || [[ "$out" != *"$want_line"* ]]; then
      echo "self-test $name: rc $rc (want $want): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $name: ok"
    fi
  }
  export -f check_bin imports
  export SYSTEM_DLLS VC_DLLS ARCH
  expect clean 0 "imports=[kernel32.dll nvcuda.dll vcruntime140.dll ] ptx=[sm_120a ]" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll nvcuda.dll VCRUNTIME140.dll" STUB_STRINGS='.target sm_120a' bash -c 'check_bin "$@"' x
  expect toolkit-dll 1 "imports a DLL outside Windows, the driver and the VC runtime: cudart64_13.dll" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll cudart64_13.dll" STUB_STRINGS='.target sm_120a' bash -c 'check_bin "$@"' x
  expect ffi 1 "imports a DLL outside Windows, the driver and the VC runtime: ffi-8.dll" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="ffi-8.dll" STUB_STRINGS='.target sm_120a' bash -c 'check_bin "$@"' x
  expect two-targets 1 "embeds PTX targets [sm_120a sm_86 ], not sm_120a alone" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a\n.target sm_86' bash -c 'check_bin "$@"' x
  expect no-ptx 1 "embeds PTX targets [], not sm_120a alone" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='' bash -c 'check_bin "$@"' x
  expect arm64 1 "is a binary for 'IMAGE_FILE_MACHINE_ARM64', not IMAGE_FILE_MACHINE_AMD64" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_ARM64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' bash -c 'check_bin "$@"' x
  [ "$fails" = 0 ] && echo "self-test: all green" || { echo "self-test: $fails failed" >&2; return 1; }
}

case "${1:-}" in
  --self-test)
    [ $# = 1 ] || { echo "usage: tools/release/build-windows.sh --self-test" >&2; exit 64; }
    self_test
    exit $?
    ;;
  --check)
    [ $# = 2 ] || { echo "usage: tools/release/build-windows.sh --check <dir>" >&2; exit 64; }
    rc=0
    for b in "${BINS[@]}"; do check_bin "$2/$b.exe" "" "" || rc=1; done
    exit "$rc"
    ;;
esac
[ $# = 2 ] || { echo "usage: tools/release/build-windows.sh <version> <commit>" >&2; exit 64; }
VERSION=$1 COMMIT=$2
case "$(uname -s)" in
  MINGW64_NT* | MSYS_NT*) ;;
  *) echo "build-windows.sh: builds on a Windows host in Git Bash; this is $(uname -s)" >&2; exit 69 ;;
esac
for t in cargo llvm-readobj llvm-strings sha256sum; do
  command -v "$t" > /dev/null || { echo "build-windows.sh: $t is not on PATH (docs/windows-build.md)" >&2; exit 69; }
done
# Python writes the zip. Windows may put a python3 stub on PATH that only opens the Store, so the one that runs is taken.
PY=
for p in python python3; do
  if "$p" -c 'import zipfile' > /dev/null 2>&1; then PY=$p && break; fi
done
[ -n "$PY" ] || { echo "build-windows.sh: no Python on PATH that runs (docs/windows-build.md)" >&2; exit 69; }
redist=$(vc_redist)
[ -n "$redist" ] && [ -f "$redist/vcruntime140.dll" ] || fail "no VC runtime folder with vcruntime140.dll under the VC redist folder"

NAME="bloomery-$VERSION-$PLATFORM"
DIST="$ROOT/target/release-dist"
STAGE="$DIST/$NAME"
CARGO_TARGET_DIR="$ROOT/target/portable-windows-sm120a"
OXIDE_OUT="$CARGO_TARGET_DIR/oxide-out"
mkdir -p "$OXIDE_OUT"
export CARGO_TARGET_DIR CUDA_OXIDE_PTX_DIR="$OXIDE_OUT"
# cargo-oxide appends RUSTFLAGS after the project's extra-rustflags (.cargo/cuda-oxide.toml, which keeps the stack
# reserve), and rustc keeps the last -C target-cpu.
export RUSTFLAGS="-C target-cpu=$HOST_CPU"
bin_args=()
for b in "${BINS[@]}"; do bin_args+=(--bin "$b"); done
BLOOMERY_GIT_COMMIT="$COMMIT" cargo oxide build --arch "$ARCH" -- -p bloomery-gpu-gates --features "$FEATURES" --release "${bin_args[@]}"

BIN_DIR="$CARGO_TARGET_DIR/release"
fail_any=0
for b in "${BINS[@]}"; do
  [ -f "$BIN_DIR/$b.exe" ] || fail "$BIN_DIR/$b.exe was not built"
  check_bin "$BIN_DIR/$b.exe" "$VERSION" "$COMMIT" || fail_any=1
done
[ "$fail_any" = 0 ] || exit 1

rm -rf "$STAGE"
mkdir -p "$STAGE/bin"
vc=()
for b in "${BINS[@]}"; do
  cp "$BIN_DIR/$b.exe" "$STAGE/bin/"
  while IFS= read -r d; do vc+=("$d"); done < <(imports "$BIN_DIR/$b.exe" | grep -E "$VC_DLLS" || true)
done
for d in $(printf '%s\n' ${vc[@]+"${vc[@]}"} | sort -u); do
  src=
  for f in "$redist"/*; do
    if [ "$(basename "$f" | tr 'A-Z' 'a-z')" = "$d" ]; then src=$f && break; fi
  done
  [ -n "$src" ] || fail "the binaries import $d, which $redist does not hold"
  cp "$src" "$STAGE/bin/$d"
done
cp LICENSE THIRD_PARTY_NOTICES.md "$STAGE/"
cp docs/serving.md "$STAGE/serving.md"
cp tools/release/README.release-windows.md "$STAGE/README.md"
printf '%s\n%s\n' "$VERSION" "$COMMIT" > "$STAGE/VERSION"
(cd "$STAGE" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
rm -f "$DIST/$NAME.zip"
"$PY" - "$DIST" "$NAME" << 'PY'
import os, sys, zipfile
dist, name = sys.argv[1], sys.argv[2]
files = []
for top, _, names in os.walk(os.path.join(dist, name)):
    files += [os.path.join(top, n) for n in names]
with zipfile.ZipFile(os.path.join(dist, name + '.zip'), 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in sorted(files):
        z.write(f, os.path.relpath(f, dist).replace(os.sep, '/'))
PY
(cd "$DIST" && sha256sum "$NAME.zip" > "$NAME.zip.sha256")
echo "build-windows.sh: $DIST/$NAME.zip $(stat -c %s "$DIST/$NAME.zip") bytes"
cat "$DIST/$NAME.zip.sha256"
