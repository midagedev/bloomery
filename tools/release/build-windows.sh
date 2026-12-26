#!/usr/bin/env bash
# Builds the prebuilt Windows release on a Windows host (Git Bash, x86_64-pc-windows-msvc) and packs it as a zip, the
# archive of one CUDA arch a run, as tools/release/build.sh does (BLOOMERY_ARCH picks it; a release is two runs):
#   - sm_120a (unset): bloomery-<v>-windows-x86_64-cuda-sm120a.zip, sm_120a PTX, which loads on compute capability 12.0 alone
#     (the RTX 50 series and the RTX PRO Blackwell cards); built in target/portable-windows-sm120a/;
#   - BLOOMERY_ARCH=sm_86: bloomery-<v>-windows-x86_64-cuda-sm86.zip, sm_86 PTX, which the driver compiles for any card of
#     compute capability 8.6 or newer (the RTX 30 series on); built in target/portable-windows-sm86/, a directory of its own,
#     so a run of one arch never reads the other's build output.
# Any other BLOOMERY_ARCH, set-and-empty included, ends 64 before anything is built. Both zips hold the same binaries and layout
# words as the Linux tarball: bin/, LICENSE, THIRD_PARTY_NOTICES.md, serving.md, README.md, VERSION.
#
# The GPU code stays PTX in the binary's `.oxart` section, which the driver compiles for the card on the first start and
# caches, as the Linux sm_86 archive does: the cubin packing of the Linux sm_120a archive (tools/oxart-pack.sh) renames
# an ELF section, which a PE file cannot take. The engine reads the bundles from the running executable alike on both.
#
# Before it builds, it runs tools/oxide-host.sh, as every other `cargo oxide` build does: that writes the untracked
# .cargo/cuda-oxide.toml (the host CPU flags, the /STACK link-arg and the codegen backend) and refuses by name an llc of
# another major, a backend of another rev and a backend built without tools/oxide-backend/opt-api-file.patch. Without the
# file cargo-oxide takes its default backend, which on Windows never runs `opt` on a large crate and builds on without a
# word, and no /STACK link-arg reaches the link.
#
# The failures it blocks, each checked before anything is packed:
#   - a device module (*.linked.ll in the device codegen's output) with no *.linked.opt.ll beside it, or none of
#     DEVICE_CRATE's: `opt` did not run on it;
#   - a binary whose embedded PTX holds more than MAX_DEVICE_FUNCS `.func` declarations: the device IR it was made from
#     was not optimized (an optimized module inlines its helpers; this reads the shipped file, not a side file);
#   - a binary whose PE stack reserve is not the /STACK link-arg of .cargo/config.toml's Windows rustflags (the main thread
#     would have the linker's default, 1 MiB);
#   - a binary that is not x86-64 (a PE's machine field);
#   - a binary that imports a DLL a machine with only the NVIDIA driver lacks: the allowed set is Windows' own DLLs, the
#     driver's nvcuda.dll, and the VC runtime DLLs the archive carries beside the binaries (copied from the build host's
#     VC redist folder, which licenses them for that);
#   - a binary whose embedded PTX is not of the archive's arch alone (sm_120a, or sm_86 under BLOOMERY_ARCH=sm_86): none, or
#     PTX for another target as well;
#   - a --version line that is not exactly `<binary> <version> (commit <commit>)`;
#   - host code past x86-64-v3 (EVEX, opmask registers, SHA, VAES and VPCLMULQDQ on ymm and the like) in any function
#     but the ones that run only after a CPU check (DISPATCHED): the release builds with -C target-cpu=x86-64-v3, as the
#     Linux archives do, and a flag that did not reach the build puts such instructions in code every CPU runs. A PE has
#     no function names of its own, so the scan reads them from the PDB the linker wrote (llvm-symbolizer finds it by the
#     path in the binary's debug directory, else beside the binary), and a function the PDB does not name is outside the
#     set. The PDB names a function only where its crate carries debug
#     info: the four crates that hold the dispatched arms are built with line tables (DEBUG_CRATES).
# The tree it builds must be the commit it names: the commit comes from `git rev-parse` when the tree has a .git, and a
# tree with uncommitted changes is refused unless --allow-dirty names that choice.
# Usage: [BLOOMERY_ARCH=sm_86] tools/release/build-windows.sh [--allow-dirty] <version> [<commit>]
#        [BLOOMERY_ARCH=sm_86] tools/release/build-windows.sh --check <dir> [<oxide-out>]   (the binary checks alone, on
#                                                       <dir>/<bin>.exe, with the PDB each names, at the arch BLOOMERY_ARCH
#                                                       names (unset: sm_120a), and the device codegen's output <oxide-out>
#                                                       when given; builds and packs nothing)
#        tools/release/build-windows.sh --self-test     (the checks and the arguments on stub tools; runs on any host)
# <commit> is optional in a git tree and must then be HEAD's; a tree with no .git (a synced copy) takes it from here.
# Tools: cargo oxide (docs/windows-build.md), llvm-readobj, llvm-strings, llvm-objdump and llvm-symbolizer (LLVM 21's
# bin), awk, python3 (the zip, and tools/oxide-host.sh), sha256sum.
# Writes target/release-dist/$NAME.zip and $NAME.zip.sha256; the zip holds a SHA256SUMS of its own files.
# Exit: 64 a malformed command line or a BLOOMERY_ARCH that is no arch of the Windows archives; 69 a host or tool the build
# lacks; 70 tools/oxide-host.sh's refusal; 1 a refused tree or binary.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
BINS=(bloomery-serve bloomery-quantize)
TRIPLE=x86_64-pc-windows-msvc
HOST_CPU=x86-64-v3
FEATURES=glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,ergo,mistral5-chat,glimmer,glmloop,ling33
# Windows' own DLLs, and the driver's. A name is compared in lower case.
SYSTEM_DLLS='^(kernel32|kernelbase|ntdll|advapi32|user32|shell32|ole32|oleaut32|ws2_32|bcrypt|bcryptprimitives|crypt32|secur32|userenv|psapi|dbghelp|iphlpapi|shlwapi|synchronization|powrprof|winmm|version|setupapi|cfgmgr32|ucrtbase|api-ms-win-[a-z0-9-]+|ext-ms-win-[a-z0-9-]+|nvcuda)\.dll$'
# The functions that hold instructions past x86-64-v3 because they run only after a CPU check: tools/release/build.sh's
# list, as the PDB names them (a const generic is printed `<N>`, not `::<N>`).
DISPATCHED='^(sha2::sha256::x86::digest_blocks|sha1::compress::x86::digest_blocks|crc32fast::specialized::pclmulqdq::calculate_avx(512|2)|qdot::dot_(q4k_q82x4_tile|lanes)_avx512<[0-9]+>)$'
# The packages those functions are in: built with line tables, so the PDB holds their functions' names. Debug info is
# the PDB's and moves no kernel.
DEBUG_CRATES=(bloomery-qdot sha1 sha2 crc32fast)
# The crate whose device module is the largest, so the one whose `opt` run a backend that cannot pass a long command line
# skips while the small crates' modules still get theirs: its module must be in the device codegen's output.
DEVICE_CRATE=bloomery_gpu
# The most `.func` declarations the PTX of a binary may hold. The optimizer inlines the device helpers and leaves a handful
# of public functions; unoptimized IR keeps every helper as a function, thousands. The bound sits far from both.
MAX_DEVICE_FUNCS=64
# The VC runtime the archive carries beside the binaries.
VC_DLLS='^(vcruntime140|vcruntime140_1|msvcp140|msvcp140_1|msvcp140_2|concrt140)\.dll$'

fail() { echo "build-windows.sh: $*" >&2; exit 1; }

# set_arch <arch>: sets the archive's ARCH (the one PTX target its binaries embed), PLATFORM (its name) and TARGET_DIR (its build
# directory under target/, one for each arch so the two archives share no build output) for the arch the archive is for. Any
# arch but the two Windows archives', the empty one included, is refused by name, rc 64: a build would hand `--arch ` to
# cargo-oxide. The callers pass BLOOMERY_ARCH, else sm_120a, the archive the Windows release carried alone before the sm_86 one.
set_arch() {
  case "$1" in
    sm_120a) ARCH=sm_120a PLATFORM=windows-x86_64-cuda-sm120a TARGET_DIR=portable-windows-sm120a ;;
    sm_86) ARCH=sm_86 PLATFORM=windows-x86_64-cuda-sm86 TARGET_DIR=portable-windows-sm86 ;;
    *)
      echo "build-windows.sh: no Windows archive for the arch '$1'; the Windows archives are sm_86 and sm_120a (BLOOMERY_ARCH, unset: sm_120a)" >&2
      return 64 ;;
  esac
}

# imports <exe>: the DLLs <exe> imports, one a line, in lower case (llvm-readobj --coff-imports).
imports() {
  llvm-readobj --coff-imports "$1" | sed -n 's/^ *Name: *\(.*\.[dD][lL][lL]\) *$/\1/p' | tr 'A-Z' 'a-z' | sort -u
}

# scan_past_v3 <exe>: `llvm-objdump -d` of <exe>, then the PDB's name for the function of each instruction past
# x86-64-v3 (llvm-symbolizer). Prints `<count> <function>, first at <address>: <instruction>` for each function outside
# DISPATCHED that holds one, then `past-v3=[<n> instructions in <k> dispatched functions]` on the last line, and ends 1
# when a function outside holds one or the listing cannot be read. A past-v3 instruction is:
#   - an EVEX one: its opcode byte (after any 0x67 or segment prefix) is 0x62, which in 64-bit mode is EVEX alone; this
#     is AVX-512 at any vector width, masked or not;
#   - one that names an opmask register (%k0 to %k7);
#   - one from an extension x86-64-v3 lacks, by its mnemonic: SHA, SSE4a, clzero, monitorx, mwaitx, rdpid, AVX-VNNI and
#     its INT8 and INT16 forms, AVX-IFMA, GFNI, and VAES and VPCLMULQDQ on ymm (their xmm forms need only AES-NI or
#     PCLMULQDQ with AVX, which dependencies select at run time).
# A listing with an instruction line and no bytes, or with no instruction, is refused by name: either would pass every
# function.
scan_past_v3() {
  local exe=$1 w insns unread n lines rc=0
  w=$(mktemp -d) || return 1
  if ! llvm-objdump -d "$exe" | awk -v counts="$w/counts" '
    BEGIN { cand = "^[0-9a-f]+: ((26|2e|36|3e|64|65|67) )*62 |%k[0-7]|sha1|sha256|extrq|insertq|clzero|monitorx|mwaitx|rdpid|vpdp|vpmadd52|gf2p8|vaes|vpclmul" }
    /^[0-9a-f]+: / {
      if ($0 !~ /^[0-9a-f]+: [0-9a-f][0-9a-f][ \t]/) { unread++; next }
      insns++
      if ($0 !~ cand) next # one pattern settles the instructions that cannot be past v3
      n = split($0, f, "\t")
      bytes = f[1]; sub(/^[0-9a-f]+: */, "", bytes)
      split(bytes, b, " ")
      i = 1
      while (b[i] ~ /^(26|2e|36|3e|64|65|67)$/) i++
      t = f[2]
      for (k = 3; k <= n; k++) t = t " " f[k]
      m = t
      while (sub(/^(\{[a-z0-9]+\}|addr(16|32)|data(16|32)|rex[.A-Z0-9]*|lock|rep[a-z]*|notrack|bnd|xacquire|xrelease|[c-gs]s) +/, "", m)) ;
      sub(/ .*/, "", m)
      kind = ""
      if (b[i] == "62") kind = "evex"
      else if (t ~ /%k[0-7]/) kind = "opmask"
      else if (m ~ /^(sha1[a-z0-9]*|sha256[a-z0-9]*|extrq|insertq|clzero|monitorx|mwaitx|rdpid|vpdp[a-z]+|vpmadd52[a-z]+|v?gf2p8[a-z]+)$/) kind = "extension"
      else if (m ~ /^(vaes[a-z]*|vpclmul[a-z]*)$/ && t ~ /%ymm/) kind = "ymm"
      if (kind != "") { a = f[1]; sub(/:.*/, "", a); print a "\t" t }
    }
    END { print insns + 0, unread + 0 > counts }' > "$w/hits"; then
    echo "build-windows.sh: llvm-objdump -d ${exe##*/} failed" >&2
    rm -rf "$w"
    return 1
  fi
  read -r insns unread < "$w/counts"
  if [ "$unread" != 0 ]; then
    echo "build-windows.sh: instruction lines with no bytes in the llvm-objdump listing of ${exe##*/}: $unread; the scan reads the bytes" >&2
    rc=1
  elif [ "$insns" = 0 ]; then
    echo "build-windows.sh: the llvm-objdump listing of ${exe##*/} holds no instruction; the scan reads llvm-objdump -d lines (address, colon, bytes, tab, instruction)" >&2
    rc=1
  fi
  n=$(wc -l < "$w/hits" | tr -d ' ')
  : > "$w/syms"
  if [ "$rc" = 0 ] && [ "$n" != 0 ]; then
    cut -f1 "$w/hits" | sed 's/^/0x/' | llvm-symbolizer --obj="$exe" --functions=short --demangle --no-inlines > "$w/syms" || rc=1
    lines=$(wc -l < "$w/syms" | tr -d ' ')
    if [ "$rc" = 0 ] && [ "$lines" != $((3 * n)) ]; then
      echo "build-windows.sh: llvm-symbolizer printed $lines lines for $n addresses, not three each (function, location, blank)" >&2
      rc=1
    fi
  fi
  if [ "$rc" = 0 ]; then
    awk 'NR % 3 == 1' "$w/syms" | paste -d '\t' "$w/hits" - | awk -F '\t' -v allow="$DISPATCHED" '
      $3 ~ allow { inside++; ok[$3] = 1; next }
      { if (!bad[$3]++) first[$3] = $1 ": " $2; count[$3]++ }
      END {
        for (k in ok) funcs++
        for (k in bad) print count[k] " " k ", first at " first[k]
        print "past-v3=[" inside + 0 " instructions in " funcs + 0 " dispatched functions]"
      }' > "$w/report"
    grep -v '^past-v3=' "$w/report" || true
    tail -n 1 "$w/report"
    if grep -q '^[0-9]* ??,' "$w/report"; then
      echo "build-windows.sh: ${exe##*/}: the PDB the exe names does not name a function that holds such an instruction (the PDB is missing, or the function's crate has no debug info)" >&2
    fi
    if [ -n "$(grep -v '^past-v3=' "$w/report")" ]; then rc=1; fi
  fi
  rm -rf "$w"
  return "$rc"
}

# stack_reserve_of <root>: the main-thread stack reserve, in bytes, that <root>'s .cargo/config.toml asks the Windows build
# for: the /STACK link-arg of the TRIPLE's rustflags, read through tools/oxide-host.sh, the one reader of that table. A
# table with none is refused by name (the binary would get the linker's default); a /STACK:<reserve>,<commit> gives its reserve.
stack_reserve_of() {
  local root=$1 flags n
  flags=$(bash "$root/tools/oxide-host.sh" --flags "$TRIPLE") || {
    echo "build-windows.sh: tools/oxide-host.sh --flags $TRIPLE ended $? in $root" >&2
    return 1
  }
  n=$(printf '%s\n' "$flags" | sed -n 's|^link-arg=/STACK:\([0-9][0-9]*\)\(,.*\)\{0,1\}$|\1|p' | tail -n 1)
  if [ -z "$n" ]; then
    echo "build-windows.sh: $root/.cargo/config.toml's [target.$TRIPLE] rustflags carry no \"link-arg=/STACK:<bytes>\": the binaries would get the linker's default stack reserve" >&2
    return 1
  fi
  printf '%s\n' "$n"
}

# check_oxide_out <dir>: <dir> is the device codegen's output of the build (CUDA_OXIDE_PTX_DIR). Every module the codegen
# linked (*.linked.ll) has the optimizer's output beside it (*.linked.opt.ll), which is the proof `opt` ran on it, and
# DEVICE_CRATE's module is among them. Prints one summary line, rc 1 on a refusal.
check_oxide_out() {
  local d=$1 ll m n=0 rc=0
  for ll in "$d"/*.linked.ll; do
    [ -f "$ll" ] || continue
    n=$((n + 1))
    m=${ll##*/}
    m=${m%.linked.ll}
    if [ ! -f "${ll%.ll}.opt.ll" ]; then
      echo "build-windows.sh: the module $m has no $m.linked.opt.ll in $d: \`opt\` did not run on its device IR, so its kernels are unoptimized (tools/oxide-host.sh refuses the backends that cause it)" >&2
      rc=1
    fi
  done
  if [ ! -f "$d/$DEVICE_CRATE.linked.ll" ]; then
    echo "build-windows.sh: no module $DEVICE_CRATE.linked.ll in $d: the device codegen's output is not this build's" >&2
    rc=1
  fi
  [ "$rc" != 0 ] || echo "build-windows.sh: $d holds $n device modules, each with its linked.opt.ll"
  return "$rc"
}

# check_bin <exe> <version> <commit>: the archive's checks on one binary; prints one summary line, rc 1 on a failed check.
# An empty <version> and <commit> (--check) leave the --version line out; one empty and not the other is refused. STACK_WANT
# (stack_reserve_of) is the stack reserve the PE header must carry.
check_bin() {
  local f=$1 version=$2 commit=$3 b machine bad targets funcs stack v rc=0 scan scan_rc=0 want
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
  funcs=$(llvm-strings -n 8 "$f" | grep -cE '^(\.(visible|weak|extern|common) )?\.func ' || true)
  if [ "$funcs" -gt "$MAX_DEVICE_FUNCS" ]; then
    echo "build-windows.sh: $b embeds PTX with $funcs .func declarations, past $MAX_DEVICE_FUNCS: the device IR it was made from was not optimized (\`opt\` did not run; tools/oxide-host.sh refuses the backends that cause it)" >&2
    rc=1
  fi
  stack=$(llvm-readobj --file-headers "$f" | sed -n 's/^ *SizeOfStackReserve: *\([0-9]*\).*/\1/p' | head -1)
  if [ "$stack" != "$STACK_WANT" ]; then
    echo "build-windows.sh: $b has a stack reserve of '${stack:-none}' bytes in its PE header, not the $STACK_WANT that .cargo/config.toml's /STACK link-arg asks for (the link-arg did not reach the link)" >&2
    rc=1
  fi
  if [ -n "$version$commit" ]; then
    if [ -z "$version" ] || [ -z "$commit" ]; then
      echo "build-windows.sh: $b: the --version check needs both a version ('$version') and a commit ('$commit')" >&2
      rc=1
    elif ! v=$("$f" --version); then
      echo "build-windows.sh: $b --version failed" >&2
      rc=1
    else
      v=${v//$'\r'/}
      want="${b%.exe} $version (commit $commit)"
      if [ "$v" != "$want" ]; then
        echo "build-windows.sh: $b --version is not '$want': $v" >&2
        rc=1
      fi
    fi
  fi
  scan=$(scan_past_v3 "$f") || scan_rc=$?
  if [ "$scan_rc" != 0 ]; then
    [ -z "$scan" ] || echo "build-windows.sh: $b holds an instruction past x86-64-v3 outside the dispatched functions: $(echo "$scan" | grep -v '^past-v3=' | tr '\n' ';')" >&2
    rc=1
  fi
  echo "build-windows.sh: $b machine=$machine imports=[$(imports "$f" | tr '\n' ' ')] ptx=[$targets] funcs=$funcs stack=$stack $(echo "$scan" | grep '^past-v3=' | head -1) bytes=$(wc -c < "$f" | tr -d ' ')"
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

RELEASE_USAGE="usage: tools/release/build-windows.sh [--allow-dirty] <version> [<commit>]"

# need_tools <tool>…: ends 69 naming the first tool that is not on PATH.
need_tools() {
  local t
  for t in "$@"; do
    command -v "$t" > /dev/null || { echo "build-windows.sh: $t is not on PATH (docs/windows-build.md)" >&2; exit 69; }
  done
}

# release_args <root> <argument>…: sets VERSION and COMMIT for a build of the tree <root>, from `[--allow-dirty]
# <version> [<commit>]`. In a git tree the commit is HEAD's (`git rev-parse --short=12 HEAD`, as `just release-build`
# takes it), a <commit> that is another is refused, and a tree with uncommitted changes to tracked files is refused
# unless --allow-dirty says so. A tree with no .git takes the commit from the caller and cannot say whether it is clean.
# Returns 64 for a malformed command line, 1 for a refused tree.
release_args() {
  local root=$1 allow_dirty=0 head dirty pos=()
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --allow-dirty) allow_dirty=1; shift ;;
      -*) echo "build-windows.sh: unknown argument $1; $RELEASE_USAGE" >&2; return 64 ;;
      *) pos+=("$1"); shift ;;
    esac
  done
  if [ "${#pos[@]}" != 1 ] && [ "${#pos[@]}" != 2 ]; then echo "$RELEASE_USAGE" >&2; return 64; fi
  VERSION=${pos[0]}
  COMMIT=
  [ -n "$VERSION" ] || { echo "build-windows.sh: the version is empty; $RELEASE_USAGE" >&2; return 64; }
  if [ "${#pos[@]}" = 2 ]; then
    COMMIT=${pos[1]}
    [ -n "$COMMIT" ] || { echo "build-windows.sh: the commit is empty; $RELEASE_USAGE" >&2; return 64; }
  fi
  if head=$(git -C "$root" rev-parse --short=12 HEAD 2> /dev/null); then
    if [ -n "$COMMIT" ] && [ "$COMMIT" != "$head" ]; then
      echo "build-windows.sh: the commit $COMMIT is not the tree's HEAD $head (git rev-parse --short=12 HEAD)" >&2
      return 1
    fi
    COMMIT=$head
    dirty=$(git -C "$root" status --porcelain --untracked-files=no)
    if [ -n "$dirty" ] && [ "$allow_dirty" = 0 ]; then
      echo "build-windows.sh: the tree has uncommitted changes (--allow-dirty builds it under the commit $head anyway):" >&2
      echo "$dirty" | head -n 5 >&2
      return 1
    fi
    [ -z "$dirty" ] || echo "build-windows.sh: the tree has uncommitted changes; --allow-dirty builds it under the commit $head"
  else
    [ -n "$COMMIT" ] || { echo "build-windows.sh: $root has no .git, so the commit must be named; $RELEASE_USAGE" >&2; return 1; }
    echo "build-windows.sh: $root has no .git: the commit $COMMIT and a clean tree are the caller's word"
  fi
}

self_test() {
  local t fails=0
  set_arch sm_120a
  t=$(mktemp -d)
  trap 'rm -rf "$t"' RETURN
  mkdir "$t/stubs"
  # A stub llvm-readobj answers from STUB_MACHINE, STUB_STACK and STUB_IMPORTS; a stub llvm-strings from STUB_STRINGS; a stub
  # llvm-objdump prints the file STUB_LISTING; a stub llvm-symbolizer names an address by the line "<address> <name>" of
  # STUB_SYMS, else `??`, in llvm-symbolizer's three lines an address (function, location, blank).
  printf '#!/bin/sh\ncase "$1" in --file-headers) echo "  Machine: $STUB_MACHINE (0x8664)"; [ -z "$STUB_STACK" ] || echo "  SizeOfStackReserve: $STUB_STACK";; --coff-imports) for d in $STUB_IMPORTS; do echo "  Name: $d"; done;; esac\n' > "$t/stubs/llvm-readobj"
  printf '#!/bin/sh\nprintf "%%b\\n" "$STUB_STRINGS"\n' > "$t/stubs/llvm-strings"
  printf '#!/bin/sh\ncat "$STUB_LISTING"\n' > "$t/stubs/llvm-objdump"
  printf '#!/bin/sh\nwhile read -r a; do n=$(grep "^$a " "$STUB_SYMS" | cut -d" " -f2-); printf "%%s\\n??:0:0\\n\\n" "${n:-??}"; done\n' > "$t/stubs/llvm-symbolizer"
  chmod +x "$t/stubs/"*
  # The binary prints STUB_VERSION for --version, as bloomery-serve prints "bloomery-serve <version> (commit <commit>)".
  printf '#!/bin/sh\n[ "$1" = --version ] && [ -n "$STUB_VERSION" ] && echo "$STUB_VERSION"\n' > "$t/bloomery-serve.exe"
  chmod +x "$t/bloomery-serve.exe"
  # The listing of llvm-objdump -d: address, colon, bytes, tab, mnemonic, tab, operands.
  local tab insn_plain insn_evex insn_opmask insn_sha insn_vaes_ymm insn_vaes_xmm
  tab=$(printf '\t')
  insn_plain="140001000: 55                           ${tab}pushq${tab}%rbp"
  insn_evex="140001010: 62 f1 7c 48 29 44 24 0d     ${tab}vmovaps${tab}%zmm0, 0x340(%rsp)"
  insn_opmask="140001020: c5 f8 90 c1                 ${tab}kmovw${tab}%k1, %eax"
  insn_sha="140001030: 0f 38 cb d1                 ${tab}sha256rnds2${tab}%xmm0, %xmm1, %xmm2"
  insn_vaes_ymm="140001040: c4 e2 7d dc c1              ${tab}vaesenc${tab}%ymm1, %ymm0, %ymm0"
  insn_vaes_xmm="140001050: c4 e2 79 dc c1              ${tab}vaesenc${tab}%xmm1, %xmm0, %xmm0"
  listing() { # listing NAME LINE…: the stub listing of a case
    local f=$t/$1.dis
    shift
    { echo "$t/bloomery-serve.exe:${tab}file format coff-x86-64"; echo; echo "Disassembly of section .text:"; echo; echo "0000000140001000 <.text>:"; printf '%s\n' "$@"; } > "$f"
    echo "$f"
  }
  syms() { # syms NAME "ADDRESS FUNCTION"…: the stub symbol table of a case
    local f=$t/$1.sym
    shift
    printf '%s\n' "$@" > "$f"
    echo "$f"
  }
  local clean_listing clean_syms
  clean_listing=$(listing clean "$insn_plain" "$insn_evex" "$insn_sha")
  clean_syms=$(syms clean "0x140001000 bloomery_serve::main" "0x140001010 qdot::dot_lanes_avx512<4>" "0x140001030 sha2::sha256::x86::digest_blocks")
  : > "$t/bin.exe"
  # A case runs check_bin on the stub binary with the version and the commit of arg_version and arg_commit, and the
  # binary prints stub_version for --version (the clean line unless a case sets them).
  local stub_version="bloomery-serve 0.3.19 (commit abc123456789)" arg_version=0.3.19 arg_commit=abc123456789
  expect() {
    local name=$1 want=$2 want_line=$3 out rc
    shift 3
    out=$(env PATH="$t/stubs:$PATH" STUB_VERSION="$stub_version" "$@" "$t/bloomery-serve.exe" "$arg_version" "$arg_commit" 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$want" ] || [[ "$out" != *"$want_line"* ]]; then
      echo "self-test $name: rc $rc (want $want): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $name: ok"
    fi
  }
  export -f check_bin imports scan_past_v3 check_oxide_out
  export SYSTEM_DLLS VC_DLLS ARCH DISPATCHED MAX_DEVICE_FUNCS DEVICE_CRATE
  # The stack reserve a clean binary carries, and the one the config asks for (a case sets either alone).
  export STUB_STACK=8388608 STACK_WANT=8388608
  expect clean 0 "imports=[kernel32.dll nvcuda.dll vcruntime140.dll ] ptx=[sm_120a ]" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll nvcuda.dll VCRUNTIME140.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect toolkit-dll 1 "imports a DLL outside Windows, the driver and the VC runtime: cudart64_13.dll" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll cudart64_13.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect ffi 1 "imports a DLL outside Windows, the driver and the VC runtime: ffi-8.dll" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="ffi-8.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect two-targets 1 "embeds PTX targets [sm_120a sm_86 ], not sm_120a alone" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a\n.target sm_86' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect no-ptx 1 "embeds PTX targets [], not sm_120a alone" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  # The sm_86 archive is held to sm_86's PTX alone, as the sm_120a one is held to sm_120a's: a binary of the other archive, or
  # of both, is refused by name at either arch (ARCH is what set_arch gave the run).
  expect clean-sm86 0 "ptx=[sm_86 ]" \
    env ARCH=sm_86 STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_86' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect sm120a-ptx-in-the-sm86-archive 1 "embeds PTX targets [sm_120a ], not sm_86 alone" \
    env ARCH=sm_86 STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect two-targets-in-the-sm86-archive 1 "embeds PTX targets [sm_120a sm_86 ], not sm_86 alone" \
    env ARCH=sm_86 STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a\n.target sm_86' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect sm86-ptx-in-the-sm120a-archive 1 "embeds PTX targets [sm_86 ], not sm_120a alone" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_86' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect arm64 1 "is a binary for 'IMAGE_FILE_MACHINE_ARM64', not IMAGE_FILE_MACHINE_AMD64" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_ARM64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  # The host code past x86-64-v3: only the dispatched functions may hold it.
  local l s
  l=$(listing evex-outside "$insn_plain" "$insn_evex")
  s=$(syms evex-outside "0x140001000 bloomery_serve::main" "0x140001010 bloomery_serve::main")
  expect evex-outside 1 "holds an instruction past x86-64-v3 outside the dispatched functions: 1 bloomery_serve::main, first at 140001010: vmovaps" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  l=$(listing opmask-outside "$insn_plain" "$insn_opmask")
  s=$(syms opmask-outside "0x140001020 bloomery_serve::main")
  expect opmask-outside 1 "1 bloomery_serve::main, first at 140001020: kmovw" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  l=$(listing sha-outside "$insn_plain" "$insn_sha")
  s=$(syms sha-outside "0x140001030 bloomery_hf::digest")
  expect sha-outside 1 "1 bloomery_hf::digest, first at 140001030: sha256rnds2" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  l=$(listing vaes-ymm-outside "$insn_plain" "$insn_vaes_ymm")
  s=$(syms vaes-ymm-outside "0x140001040 bloomery_serve::main")
  expect vaes-ymm-outside 1 "1 bloomery_serve::main, first at 140001040: vaesenc" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  l=$(listing vaes-xmm "$insn_plain" "$insn_vaes_xmm")
  s=$(syms vaes-xmm "0x140001050 bloomery_serve::main")
  expect vaes-xmm-is-v3 0 "past-v3=[0 instructions" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  l=$(listing unnamed "$insn_plain" "$insn_evex")
  s=$(syms unnamed "0x140001000 bloomery_serve::main")
  expect unnamed-function 1 "1 ??, first at 140001010: vmovaps" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  expect unnamed-says-why 1 "the PDB the exe names does not name" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$s" bash -c 'check_bin "$@"' x
  : > "$t/empty.dis"
  expect empty-listing 1 "holds no instruction" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$t/empty.dis" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  l=$(listing no-bytes "$insn_plain" "140001060: ${tab}pushq${tab}%rbp")
  expect listing-without-bytes 1 "instruction lines with no bytes" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$l" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  # The --version line: the binary's name, the version and the whole commit, nothing else.
  vcase() { # vcase NAME WANT LINE STUB_VERSION VERSION COMMIT
    stub_version=$4 arg_version=$5 arg_commit=$6
    expect "$1" "$2" "$3" \
      env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
    stub_version="bloomery-serve 0.3.19 (commit abc123456789)" arg_version=0.3.19 arg_commit=abc123456789
  }
  vcase version-ok 0 "bytes=" "bloomery-serve 0.3.19 (commit abc123456789)" 0.3.19 abc123456789
  vcase version-crlf 0 "bytes=" "$(printf 'bloomery-serve 0.3.19 (commit abc123456789)\r')" 0.3.19 abc123456789
  vcase commit-is-a-prefix-of-the-binarys 1 "--version is not 'bloomery-serve 0.3.19 (commit abc1)'" "bloomery-serve 0.3.19 (commit abc123456789)" 0.3.19 abc1
  vcase commit-is-longer-than-the-binarys 1 "--version is not 'bloomery-serve 0.3.19 (commit abc123456789ff)'" "bloomery-serve 0.3.19 (commit abc123456789)" 0.3.19 abc123456789ff
  vcase wrong-commit 1 "--version is not 'bloomery-serve 0.3.19 (commit def456789012)'" "bloomery-serve 0.3.19 (commit abc123456789)" 0.3.19 def456789012
  vcase wrong-version 1 "--version is not 'bloomery-serve 0.3.20 (commit abc123456789)'" "bloomery-serve 0.3.19 (commit abc123456789)" 0.3.20 abc123456789
  vcase version-names-no-binary 1 "--version is not 'bloomery-serve 0.3.19 (commit abc123456789)'" "0.3.19 (commit abc123456789)" 0.3.19 abc123456789
  vcase version-fails 1 "bloomery-serve.exe --version failed" "" 0.3.19 abc123456789
  vcase empty-commit 1 "needs both a version ('0.3.19') and a commit ('')" "bloomery-serve 0.3.19 (commit abc123456789)" 0.3.19 ""
  # The stack reserve: the PE header must carry the config's, and a header with none is refused too.
  expect stack-reserve-is-the-linkers-default 1 "has a stack reserve of '1048576' bytes in its PE header, not the 8388608" \
    env STUB_STACK=1048576 STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect stack-reserve-missing 1 "has a stack reserve of 'none' bytes in its PE header" \
    env STUB_STACK= STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect stack-reserve-differs-from-the-config 1 "has a stack reserve of '8388608' bytes in its PE header, not the 16777216" \
    env STACK_WANT=16777216 STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS='.target sm_120a' STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  # The device functions in the embedded PTX: the bound passes, one past it is an unoptimized module.
  local k=0 funcs_at_bound='' funcs_past_bound=''
  while [ "$k" -lt "$MAX_DEVICE_FUNCS" ]; do funcs_at_bound="$funcs_at_bound\\n.visible .func k$k("; k=$((k + 1)); done
  funcs_past_bound="$funcs_at_bound\\n.weak .func k$k("
  expect device-funcs-at-the-bound 0 "funcs=$MAX_DEVICE_FUNCS stack=8388608" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS=".target sm_120a$funcs_at_bound" STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  expect device-funcs-past-the-bound 1 "embeds PTX with $((MAX_DEVICE_FUNCS + 1)) .func declarations, past $MAX_DEVICE_FUNCS: the device IR it was made from was not optimized" \
    env STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS=".target sm_120a$funcs_past_bound" STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" bash -c 'check_bin "$@"' x
  # The device codegen's output: each module has its optimizer output, and the device crate's module is there.
  local d
  oxout() { # oxout NAME FILE…: a scratch device codegen output holding the empty files
    local o=$t/ox-$1 f
    shift
    mkdir -p "$o"
    for f in "$@"; do : > "$o/$f"; done
    echo "$o"
  }
  oexpect() { # oexpect NAME WANT LINE DIR
    local out rc
    out=$(bash -c 'check_oxide_out "$@"' x "$4" 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$2" ] || [[ "$out" != *"$3"* ]]; then
      echo "self-test $1: rc $rc (want $2): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $1: ok"
    fi
  }
  d=$(oxout good bloomery_gpu.linked.ll bloomery_gpu.linked.opt.ll small.linked.ll small.linked.opt.ll bloomery_gpu.ptx)
  oexpect oxide-out-optimized 0 "holds 2 device modules, each with its linked.opt.ll" "$d"
  d=$(oxout device-unoptimized bloomery_gpu.linked.ll small.linked.ll small.linked.opt.ll bloomery_gpu.ptx)
  oexpect oxide-out-device-module-unoptimized 1 "the module bloomery_gpu has no bloomery_gpu.linked.opt.ll" "$d"
  d=$(oxout small-unoptimized bloomery_gpu.linked.ll bloomery_gpu.linked.opt.ll small.linked.ll)
  oexpect oxide-out-small-module-unoptimized 1 "the module small has no small.linked.opt.ll" "$d"
  d=$(oxout no-device-crate small.linked.ll small.linked.opt.ll)
  oexpect oxide-out-without-the-device-crate 1 "no module bloomery_gpu.linked.ll in $d" "$d"
  d=$(oxout empty)
  oexpect oxide-out-empty 1 "no module bloomery_gpu.linked.ll in $d" "$d"
  # The arch of the archive: each of the two names its PTX target, its zip and a build directory of its own; any other, the
  # empty one included, is refused 64 by name.
  aexpect_arch() { # aexpect_arch NAME WANT LINE ARCH
    local out rc
    out=$( (set_arch "$4" && echo "$ARCH $PLATFORM $TARGET_DIR") 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$2" ] || [[ "$out" != *"$3"* ]]; then
      echo "self-test $1: rc $rc (want $2): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $1: ok"
    fi
  }
  aexpect_arch arch-sm120a 0 "sm_120a windows-x86_64-cuda-sm120a portable-windows-sm120a" sm_120a
  aexpect_arch arch-sm86 0 "sm_86 windows-x86_64-cuda-sm86 portable-windows-sm86" sm_86
  aexpect_arch arch-sm121a 64 "no Windows archive for the arch 'sm_121a'; the Windows archives are sm_86 and sm_120a" sm_121a
  aexpect_arch arch-sm120 64 "no Windows archive for the arch 'sm_120'" sm_120
  aexpect_arch arch-empty 64 "no Windows archive for the arch ''" ""
  # The config's stack reserve, read through tools/oxide-host.sh on a scratch tree each: this tree's own is a number, a reserve
  # with a commit size gives its reserve, a table with no /STACK and a config with no table are refused by name.
  mktree() { # mktree NAME RUSTFLAGS: a scratch tree with this tree's oxide-host.sh and a config whose Windows table is RUSTFLAGS
    local r=$t/tree-$1
    mkdir -p "$r/.cargo" "$r/tools"
    cp "$ROOT/tools/oxide-host.sh" "$r/tools/oxide-host.sh"
    printf '[target.%s]\nrustflags = %s\n' "$TRIPLE" "$2" > "$r/.cargo/config.toml"
    echo "$r"
  }
  sexpect() { # sexpect NAME WANT LINE ROOT
    local out rc
    out=$(stack_reserve_of "$4" 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$2" ] || [[ "$out" != *"$3"* ]]; then
      echo "self-test $1: rc $rc (want $2): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $1: ok"
    fi
  }
  if out=$(stack_reserve_of "$ROOT" 2>&1) && [[ "$out" =~ ^[0-9]+$ ]]; then
    echo "self-test stack-reserve-of-this-tree: ok"
  else
    echo "self-test stack-reserve-of-this-tree: not a number ($out)" >&2
    fails=$((fails + 1))
  fi
  d=$(mktree plain '["-C", "target-cpu=znver3", "-C", "link-arg=/STACK:8388608"]')
  sexpect stack-reserve-of-a-table 0 "8388608" "$d"
  d=$(mktree commit '["-C", "link-arg=/STACK:4194304,65536"]')
  sexpect stack-reserve-with-a-commit-size 0 "4194304" "$d"
  d=$(mktree none '["-C", "target-cpu=znver3"]')
  sexpect stack-reserve-absent-from-the-table 1 "rustflags carry no \"link-arg=/STACK:<bytes>\"" "$d"
  d=$(mktree notable '["-C", "target-cpu=znver3"]')
  printf '[target.x86_64-unknown-linux-gnu]\nrustflags = ["-C", "target-cpu=znver3"]\n' > "$d/.cargo/config.toml"
  sexpect stack-reserve-no-windows-table 1 "--flags $TRIPLE ended" "$d"
  # The build's order, on the whole script in a scratch tree with stub tools: tools/oxide-host.sh runs before cargo oxide, a
  # refusal of it stops the build before cargo, and a build whose output holds an unoptimized device module or a binary with
  # the linker's default stack reserve is refused before anything is packed.
  local tree=$t/tree-build bin=$t/build-bin bhead
  mkdir -p "$tree/tools/release" "$tree/docs" "$bin" "$t/redist/x64/Microsoft.VC143.CRT"
  cp "$0" "$tree/tools/release/build-windows.sh"
  : > "$t/redist/x64/Microsoft.VC143.CRT/vcruntime140.dll"
  printf 'l\n' > "$tree/LICENSE"
  printf 'n\n' > "$tree/THIRD_PARTY_NOTICES.md"
  printf 's\n' > "$tree/docs/serving.md"
  printf 'r\n' > "$tree/tools/release/README.release-windows.md"
  printf '#!/bin/sh\ncase "$1" in --flags) printf -- "-C\\nlink-arg=/STACK:8388608\\n"; exit 0;; esac\necho host >> "$BUILD_LOG"\n[ "${BUILD_HOST_RC:-0}" = 0 ] || { echo "oxide-host: refused (stub)" >&2; exit "$BUILD_HOST_RC"; }\n' > "$tree/tools/oxide-host.sh"
  git init -q "$tree"
  git -C "$tree" add -A
  git -C "$tree" -c user.name=selftest -c user.email=selftest@example.invalid -c commit.gpgsign=false -c core.hooksPath=/dev/null commit -q -m a
  bhead=$(git -C "$tree" rev-parse --short=12 HEAD)
  printf '#!/bin/sh\necho MINGW64_NT-10.0-26300\n' > "$bin/uname"
  printf '#!/bin/sh\nfor a; do :; done\necho "$a"\n' > "$bin/cygpath"
  command -v sha256sum > /dev/null || printf '#!/bin/sh\nexec shasum -a 256 "$@"\n' > "$bin/sha256sum"
  # The stub cargo logs its call, then makes the build's output as BUILD_CARGO says: `fail` ends 3, `unoptimized` leaves the
  # device crate's module without its optimizer output, `default-stack` is a good output whose exes the stub readobj gives the
  # linker's default stack reserve.
  printf '#!/bin/sh\necho "cargo $*" >> "$BUILD_LOG"\n[ "$BUILD_CARGO" != fail ] || exit 3\nmkdir -p "$CUDA_OXIDE_PTX_DIR" "$CARGO_TARGET_DIR/release"\n: > "$CUDA_OXIDE_PTX_DIR/bloomery_gpu.linked.ll"\n[ "$BUILD_CARGO" = unoptimized ] || : > "$CUDA_OXIDE_PTX_DIR/bloomery_gpu.linked.opt.ll"\nfor b in bloomery-serve bloomery-quantize; do printf "#!/bin/sh\\necho \\"$b 0.3.19 (commit %%s)\\"\\n" "$BUILD_COMMIT" > "$CARGO_TARGET_DIR/release/$b.exe"; chmod +x "$CARGO_TARGET_DIR/release/$b.exe"; done\n' > "$bin/cargo"
  chmod +x "$bin/"*
  # bexpect NAME WANT LINE LOGWANT HOSTRC CARGOMODE STACK: the script on the scratch tree; its status and output, the order of
  # the calls it made (host, cargo) and the zip it did or did not write.
  # The case's arch: `barch` is BLOOMERY_ARCH's value (`unset`: the variable is not set), `btag` the zip's arch word and `bptx` the
  # PTX target the stub binaries embed.
  local barch=unset btag=sm120a bptx=sm_120a
  bexpect() {
    local out rc calls zip arch_env=()
    [ "$barch" = unset ] || arch_env=(BLOOMERY_ARCH="$barch")
    rm -rf "$tree/target" "$t/build.log"
    : > "$t/build.log"
    out=$(cd "$tree" && env PATH="$bin:$t/stubs:$PATH" BUILD_LOG="$t/build.log" BUILD_HOST_RC="$5" BUILD_CARGO="$6" BUILD_COMMIT="$bhead" VCToolsRedistDir="$t/redist" \
      ${arch_env[@]+"${arch_env[@]}"} \
      STUB_STACK="$7" STUB_MACHINE=IMAGE_FILE_MACHINE_AMD64 STUB_IMPORTS="KERNEL32.dll" STUB_STRINGS=".target $bptx" STUB_LISTING="$clean_listing" STUB_SYMS="$clean_syms" \
      bash tools/release/build-windows.sh 0.3.19 2>&1) && rc=0 || rc=$?
    calls=$(cut -d' ' -f1 "$t/build.log" 2> /dev/null | tr '\n' ' ')
    zip=none
    [ ! -f "$tree/target/release-dist/bloomery-0.3.19-windows-x86_64-cuda-$btag.zip" ] || zip=written
    if [ "$rc" != "$2" ] || [[ "$out" != *"$3"* ]] || [ "$calls" != "$4" ] || [ "$zip" != "$8" ]; then
      echo "self-test $1: rc $rc (want $2), calls '$calls' (want '$4'), zip $zip (want $8): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $1: ok"
    fi
  }
  bexpect build-runs-the-host-check-before-cargo 3 "" "host cargo " 0 fail 8388608 none
  bexpect build-stops-at-the-host-checks-refusal 70 "tools/oxide-host.sh ended 70: nothing is built" "host " 70 fail 8388608 none
  bexpect build-refused-for-an-unoptimized-device-module 1 "the module bloomery_gpu has no bloomery_gpu.linked.opt.ll" "host cargo " 0 unoptimized 8388608 none
  bexpect build-refused-for-the-default-stack-reserve 1 "has a stack reserve of '1048576' bytes in its PE header, not the 8388608" "host cargo " 0 default-stack 1048576 none
  # The arch: a BLOOMERY_ARCH that is no Windows archive's ends 64 before the host check or cargo run; sm_86 builds in its own
  # directory with cargo oxide at sm_86 and no sm_120a one; each archive refuses the other's PTX before it packs.
  barch=sm_121a bexpect build-refused-for-an-arch-with-no-archive 64 "no Windows archive for the arch 'sm_121a'" "" 0 fail 8388608 none
  barch= bexpect build-refused-for-an-empty-arch 64 "no Windows archive for the arch ''" "" 0 fail 8388608 none
  barch=sm_86 btag=sm86 bptx=sm_86 bexpect build-sm86-runs-cargo-oxide-at-sm86 3 "" "host cargo " 0 fail 8388608 none
  if grep -q 'cargo oxide build --arch sm_86 ' "$t/build.log" && [ -d "$tree/target/portable-windows-sm86/oxide-out" ] && [ ! -e "$tree/target/portable-windows-sm120a" ]; then
    echo "self-test build-sm86-builds-in-its-own-directory: ok"
  else
    echo "self-test build-sm86-builds-in-its-own-directory: the log or the build directories are not sm_86's: $(cat "$t/build.log" 2> /dev/null; ls "$tree/target" 2> /dev/null | tr '\n' ' ')" >&2
    fails=$((fails + 1))
  fi
  barch=unset bexpect build-defaults-to-sm120a 3 "" "host cargo " 0 fail 8388608 none
  if grep -q 'cargo oxide build --arch sm_120a ' "$t/build.log" && [ -d "$tree/target/portable-windows-sm120a/oxide-out" ] && [ ! -e "$tree/target/portable-windows-sm86" ]; then
    echo "self-test build-sm120a-builds-in-its-own-directory: ok"
  else
    echo "self-test build-sm120a-builds-in-its-own-directory: the log or the build directories are not sm_120a's: $(cat "$t/build.log" 2> /dev/null; ls "$tree/target" 2> /dev/null | tr '\n' ' ')" >&2
    fails=$((fails + 1))
  fi
  barch=sm_86 btag=sm86 bptx=sm_120a bexpect build-sm86-refused-for-sm120a-ptx 1 "embeds PTX targets [sm_120a ], not sm_86 alone" "host cargo " 0 default-stack 8388608 none
  barch=sm_120a btag=sm120a bptx=sm_86 bexpect build-sm120a-refused-for-sm86-ptx 1 "embeds PTX targets [sm_86 ], not sm_120a alone" "host cargo " 0 default-stack 8388608 none
  barch=unset btag=sm120a bptx=sm_120a
  # The command line and the tree: the commit is HEAD's, a dirty tree needs its flag.
  local repo=$t/repo nogit=$t/nogit head
  mkdir "$repo" "$nogit"
  git init -q "$repo"
  echo a > "$repo/file"
  git -C "$repo" add file
  git -C "$repo" -c user.name=selftest -c user.email=selftest@example.invalid -c commit.gpgsign=false -c core.hooksPath=/dev/null commit -q -m a
  head=$(git -C "$repo" rev-parse --short=12 HEAD)
  aexpect() { # aexpect NAME WANT LINE ROOT ARGS…: release_args on ROOT, its status and what it printed
    local name=$1 want=$2 want_line=$3 root=$4 out rc
    shift 4
    out=$( (GIT_CEILING_DIRECTORIES=$t release_args "$root" "$@" && echo "VERSION=$VERSION COMMIT=$COMMIT") 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$want" ] || [[ "$out" != *"$want_line"* ]]; then
      echo "self-test $name: rc $rc (want $want): $out" >&2
      fails=$((fails + 1))
    else
      echo "self-test $name: ok"
    fi
  }
  aexpect commit-from-head 0 "VERSION=0.3.19 COMMIT=$head" "$repo" 0.3.19
  aexpect commit-named-as-head 0 "VERSION=0.3.19 COMMIT=$head" "$repo" 0.3.19 "$head"
  aexpect commit-is-not-head 1 "the commit abc123456789 is not the tree's HEAD $head" "$repo" 0.3.19 abc123456789
  aexpect commit-is-a-prefix-of-head 1 "the commit ${head%????} is not the tree's HEAD $head" "$repo" 0.3.19 "${head%????}"
  aexpect commit-is-empty 64 "the commit is empty" "$repo" 0.3.19 ""
  aexpect version-is-empty 64 "the version is empty" "$repo" ""
  aexpect no-arguments 64 "usage: tools/release/build-windows.sh" "$repo"
  aexpect three-arguments 64 "usage: tools/release/build-windows.sh" "$repo" 0.3.19 "$head" extra
  aexpect unknown-flag 64 "unknown argument --force" "$repo" --force 0.3.19
  echo b >> "$repo/file"
  aexpect dirty-tree 1 "the tree has uncommitted changes (--allow-dirty builds it under the commit $head anyway)" "$repo" 0.3.19
  aexpect dirty-tree-named 0 "VERSION=0.3.19 COMMIT=$head" "$repo" --allow-dirty 0.3.19
  git -C "$repo" checkout -q file
  echo u > "$repo/untracked"
  aexpect untracked-file-is-clean 0 "VERSION=0.3.19 COMMIT=$head" "$repo" 0.3.19
  aexpect no-git-no-commit 1 "has no .git, so the commit must be named" "$nogit" 0.3.19
  aexpect no-git-commit-named 0 "VERSION=0.3.19 COMMIT=abc123456789" "$nogit" 0.3.19 abc123456789
  [ "$fails" = 0 ] && echo "self-test: all green" || { echo "self-test: $fails failed" >&2; return 1; }
}

case "${1:-}" in
  --self-test)
    [ $# = 1 ] || { echo "usage: tools/release/build-windows.sh --self-test" >&2; exit 64; }
    self_test
    exit $?
    ;;
  --check)
    [ $# = 2 ] || [ $# = 3 ] || { echo "usage: tools/release/build-windows.sh --check <dir> [<oxide-out>]" >&2; exit 64; }
    set_arch "${BLOOMERY_ARCH-sm_120a}" || exit $?
    need_tools llvm-readobj llvm-strings llvm-objdump llvm-symbolizer awk
    STACK_WANT=$(stack_reserve_of "$ROOT") || exit 1
    rc=0
    if [ $# = 3 ]; then check_oxide_out "$3" || rc=1; fi
    for b in "${BINS[@]}"; do check_bin "$2/$b.exe" "" "" || rc=1; done
    exit "$rc"
    ;;
esac
release_args "$ROOT" "$@" || exit $?
set_arch "${BLOOMERY_ARCH-sm_120a}" || exit $?
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) ;;
  *) echo "build-windows.sh: builds on a Windows host in Git Bash; this is $(uname -s)" >&2; exit 69 ;;
esac
need_tools cargo llvm-readobj llvm-strings llvm-objdump llvm-symbolizer awk sha256sum
# Python writes the zip. Windows may put a python3 stub on PATH that only opens the Store, so the one that runs is taken.
PY=
for p in python python3; do
  if "$p" -c 'import zipfile' > /dev/null 2>&1; then PY=$p && break; fi
done
[ -n "$PY" ] || { echo "build-windows.sh: no Python on PATH that runs (docs/windows-build.md)" >&2; exit 69; }
redist=$(vc_redist)
[ -n "$redist" ] && [ -f "$redist/vcruntime140.dll" ] || fail "no VC runtime folder with vcruntime140.dll under the VC redist folder"

# The host's turn before any build, as every other `cargo oxide` build takes it (tools/box.sh): the generated
# .cargo/cuda-oxide.toml, and the refusal of an llc, a backend rev or an unpatched backend that would build the device code
# wrong and say nothing. Past it, the stack reserve the binaries must carry is the config's.
bash tools/oxide-host.sh || {
  rc=$?
  echo "build-windows.sh: tools/oxide-host.sh ended $rc: nothing is built (its environment is docs/windows-build.md's, python3 that runs included)" >&2
  exit "$rc"
}
STACK_WANT=$(stack_reserve_of "$ROOT") || exit 1

NAME="bloomery-$VERSION-$PLATFORM"
DIST="$ROOT/target/release-dist"
STAGE="$DIST/$NAME"
CARGO_TARGET_DIR="$ROOT/target/$TARGET_DIR"
OXIDE_OUT="$CARGO_TARGET_DIR/oxide-out"
mkdir -p "$OXIDE_OUT"
export CARGO_TARGET_DIR CUDA_OXIDE_PTX_DIR="$OXIDE_OUT"
# cargo-oxide appends RUSTFLAGS after the project's extra-rustflags (.cargo/cuda-oxide.toml, which keeps the stack
# reserve), and rustc keeps the last -C target-cpu.
export RUSTFLAGS="-C target-cpu=$HOST_CPU"
bin_args=()
for b in "${BINS[@]}"; do bin_args+=(--bin "$b"); done
debug_args=()
for c in "${DEBUG_CRATES[@]}"; do debug_args+=(--config "profile.release.package.$c.debug=1"); done
BLOOMERY_GIT_COMMIT="$COMMIT" cargo oxide build --arch "$ARCH" -- -p bloomery-gpu-gates --features "$FEATURES" --release "${bin_args[@]}" "${debug_args[@]}"

BIN_DIR="$CARGO_TARGET_DIR/release"
fail_any=0
check_oxide_out "$OXIDE_OUT" || fail_any=1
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
