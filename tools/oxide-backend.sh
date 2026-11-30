#!/usr/bin/env bash
# The cuda-oxide codegen backend bloomery builds with: the pin's backend source, built here with the release profile.
#   tools/oxide-backend.sh                build the backend for the pin and install it in its directory
#   tools/oxide-backend.sh --path         where the backend of the pin is installed
#   tools/oxide-backend.sh --check [SO]   SO (default: CUDA_OXIDE_BACKEND, else the installed one) is the pin's backend
#   tools/oxide-backend.sh --self-test
# Exit 0 when done; 70 names what is missing or wrong and nothing is installed past it; 64 is a usage error.
#
# Why built here. cargo-oxide builds the backend in the dev profile, where the device lowering of a crate as large as
# bloomery-gpu runs several times slower; the profile changes the compiler's speed, not the PTX it writes. It also keeps one
# backend cache slot that every track's build rewrites in place. So the backend is built here, by cargo-oxide's own backend
# command plus --release, in a directory of its own per rev, and every build of this workspace names it: the generated
# .cargo/cuda-oxide.toml carries `backend = <path>` (tools/oxide-host.sh), and tools/box.sh exports CUDA_OXIDE_BACKEND to the
# same file.
#
# The directory. <root>/<rev>/ holds the backend (librustc_codegen_cuda.so; rustc_codegen_cuda.dll on Windows), source-rev.txt
# (the pin rev) and PROVENANCE (the source, the command, the toolchain, the wall, the md5). <root> is BLOOMERY_OXIDE_BACKENDS,
# else ${CARGO_HOME:-~/.cargo}/cuda-oxide-bloomery (a host with no HOME is refused by name). A file in it is written once, by temp file and mv (a rustc that has the .so
# mapped keeps the old inode). --check refuses by name a backend with another source rev or no file: tools/oxide-host.sh runs it
# before every `cargo oxide` build, so a build never runs on the backend of another rev.
#
# Windows. Under Git Bash (uname MINGW*/MSYS*/CYGWIN*) the default root is %USERPROFILE%/.cargo, where cargo keeps its home
# there, and a root that is a drive path or a relative one is written with forward slashes (C:/Users/...), which bash and the
# native cargo-oxide read alike. An absolute POSIX root (/tmp/x, /c/x) is printed as given, which a native program cannot read:
# name a drive path. The build runs with the environment cargo-oxide's Windows backend command gives it (backend.rs
# backend_build_command_in): ffi.lib's directory first on LIB, looked up as cargo-oxide looks (LIBFFI_LIB_DIR, each LIB entry,
# VCPKG_ROOT when it is a directory, each PATH directory that holds vcpkg); lld-link as the linker when it is on PATH and no linker
# is named; libffi's bin directory (LIBFFI_BIN_DIR, else the sibling of its lib directory) and the toolchain's bin directory first
# on PATH. One difference: cargo-oxide goes on without an ffi.lib and lets the link fail, this script refuses by name before the
# build.
#
# The patch, on Windows only. cuda-oxide passes `opt` every public symbol of a module as one argument
# (-internalize-public-api-list=a,b,c,...). For a crate with hundreds of kernels that line passes the 32,767 characters
# Windows allows a command line, the spawn fails (os error 206), and the pin goes on with unoptimized IR on its legacy path
# (strict_optimization is false there), so a green build holds unoptimized kernels. tools/oxide-backend/opt-api-file.patch
# writes the list to a file next to the module's IR and passes -internalize-public-api-file=<file> (LLVM reads both the same
# way), and makes that path strict: an `opt` that cannot run fails the build. The pin has no switch for either. A Windows
# backend is built from a copy of the pin's checkout without .git (<root>/work-<rev>/src) with the patch applied; the line
# `patch-sha256: <hex> tools/oxide-backend/opt-api-file.patch` in PROVENANCE names it, and --check refuses by name a Windows
# backend with no such line or with the line of another patch, which is how tools/oxide-host.sh keeps an unpatched backend
# from running a build. A patch the pin's source no longer takes is refused by name at build time. Linux is built from the pin
# as published (its command line has no such cap), so its backend and its PTX stay as they are: patch_wanted below is the one
# line that would apply the patch there too, and that backend would then be rebuilt and `just canon-check` run on it.
#
# The build. The pin's checkout is the one cargo made for the cuda-device dependency (`cargo metadata`, as cargo-oxide finds
# it). Its cuda-oxide/crates/rustc-codegen-cuda is built in place, as cargo-oxide builds it, with the toolchain its
# cuda-oxide/rust-toolchain.toml names; the build tree stays in <root>/work-<rev>/target.
set -euo pipefail

# on_windows: the shell is Git Bash (or another MSYS or Cygwin shell) on Windows, where the toolchain is the msvc one.
on_windows() {
  case $(uname -s 2> /dev/null) in MINGW* | MSYS* | CYGWIN*) return 0 ;; esac
  return 1
}

# The tree as a native program reads it: Git Bash's `pwd -W` is the drive path; elsewhere `pwd` is.
ROOT=$(cd "$(dirname "$0")/.." && { { on_windows && pwd -W 2> /dev/null; } || pwd; })
PATCH_REL=tools/oxide-backend/opt-api-file.patch

# patch_wanted: this host's backend is the pin's source plus PATCH_REL (see "The patch" above).
patch_wanted() { on_windows; }

sha256() { # sha256 FILE
  if command -v sha256sum > /dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

patch_sha() { # the patch's sha256; a tree without the file is refused by name
  [ -f "$ROOT/$PATCH_REL" ] || refuse "no $PATCH_REL in $ROOT: a Windows backend is built from the pin's source plus it"
  sha256 "$ROOT/$PATCH_REL"
}

refuse() { # refuse <message>: the one exit for a backend that is not ready
  echo "oxide-backend: $1" >&2
  exit 70
}

pin_rev() { # the first cuda-device rev of Cargo.toml's [workspace.dependencies], the one tools/box.sh reads
  local rev
  rev=$(sed -n 's/^cuda-device = .*rev = "\([0-9a-f]*\)".*/\1/p' "$ROOT/Cargo.toml" | head -n 1)
  [ -n "$rev" ] || refuse "no cuda-oxide rev in $ROOT/Cargo.toml"
  printf '%s\n' "$rev"
}

# The backend's file name: rustc loads a codegen backend as the host's shared library.
backend_file() {
  if on_windows; then echo rustc_codegen_cuda.dll; else echo librustc_codegen_cuda.so; fi
}

# A relative root is the tree's: the build changes directory into its copy, and a later --path or --check runs from anywhere.
# On Windows a drive path is absolute too, and a backslash path (a Windows CARGO_HOME) is written with forward slashes.
backends_root() {
  local root=${BLOOMERY_OXIDE_BACKENDS:-} absolute=0
  if [ -z "$root" ]; then
    if [ -n "${CARGO_HOME:-}" ]; then
      root=$CARGO_HOME
    elif on_windows; then
      [ -n "${USERPROFILE:-}" ] || refuse "USERPROFILE is not set: the default root is %USERPROFILE%/.cargo/cuda-oxide-bloomery; set BLOOMERY_OXIDE_BACKENDS or CARGO_HOME"
      root=$USERPROFILE/.cargo
    else
      [ -n "${HOME:-}" ] || refuse "HOME is not set: the default root is ~/.cargo/cuda-oxide-bloomery; set BLOOMERY_OXIDE_BACKENDS or CARGO_HOME"
      root=$HOME/.cargo
    fi
    root=$root/cuda-oxide-bloomery
  fi
  if on_windows; then
    root=${root//\\//}
    case $root in [A-Za-z]:/*) absolute=1 ;; esac
  fi
  case $root in /*) absolute=1 ;; esac
  if [ "$absolute" = 1 ]; then printf '%s\n' "$root"; else printf '%s/%s\n' "$ROOT" "$root"; fi
}

# The refusals of backends_root and pin_rev end their own subshell: every caller takes the rc (`|| exit $?`), so a `$(backend_path)`
# inside another substitution, where `set -e` does not reach, still ends with the refusal and prints no half path.
backend_path() {
  local root rev file
  root=$(backends_root) || exit $?
  rev=$(pin_rev) || exit $?
  file=$(backend_file)
  printf '%s/%s/%s\n' "$root" "$rev" "$file"
}

# check [SO]: SO is the pin's backend; prints its path.
check() {
  local so=${1:-${CUDA_OXIDE_BACKEND:-}} dir rev recorded want have
  rev=$(pin_rev) || exit $?
  if [ -z "$so" ]; then so=$(backend_path) || exit $?; fi
  dir=$(dirname "$so")
  [ -f "$so" ] || refuse "no backend at $so: build it with tools/oxide-backend.sh"
  recorded=$(cat "$dir/source-rev.txt" 2> /dev/null || true)
  [ "$recorded" = "$rev" ] || refuse "the backend at $so records source rev '$recorded', not the pin $rev: build it with tools/oxide-backend.sh"
  if patch_wanted; then
    # PROVENANCE describes the installed file only: another file of the directory (a kept older build) is not what it names.
    [ "$(basename "$so")" = "$(backend_file)" ] || refuse "the backend at $so is not the $(backend_file) its directory's PROVENANCE describes: build it with tools/oxide-backend.sh"
    want=$(patch_sha) || exit $?
    have=$(sed -n 's/^patch-sha256: \([0-9a-f]\{64\}\) .*/\1/p' "$dir/PROVENANCE" 2> /dev/null | head -n 1 || true)
    [ -n "$have" ] || refuse "the backend at $so was built without $PATCH_REL (its PROVENANCE names no patch): on Windows its opt never runs on a large crate's device IR and the build goes on with unoptimized kernels; build it with tools/oxide-backend.sh"
    [ "$have" = "$want" ] || refuse "the backend at $so was built with patch sha256 ${have:0:12}, this tree's $PATCH_REL is ${want:0:12}: build it with tools/oxide-backend.sh"
  fi
  echo "oxide-backend: $so rev ${rev:0:8}" >&2
}

# checkout_of_pin: the cuda-rust checkout cargo made for cuda-device (cargo-oxide builds its backend from there).
checkout_of_pin() {
  local meta
  meta=$(cargo metadata --format-version 1 --manifest-path "$ROOT/Cargo.toml" 2> /dev/null) || refuse "\`cargo metadata\` failed in $ROOT: run \`cargo fetch\` there first"
  printf '%s' "$meta" | python3 -I -c '
import json, os, sys
for pkg in json.load(sys.stdin)["packages"]:
    if pkg["name"] == "cuda-device" and "NVIDIA/cuda-rust" in (pkg.get("source") or ""):
        d = os.path.dirname(pkg["manifest_path"])
        while d != os.path.dirname(d):
            if os.path.isfile(os.path.join(d, "cuda-oxide/crates/rustc-codegen-cuda/Cargo.toml")):
                sys.stdout.write(d.replace(os.sep, "/"))
                sys.exit(0)
            d = os.path.dirname(d)
sys.exit(1)
' || refuse "cargo metadata names no NVIDIA/cuda-rust checkout with cuda-oxide/crates/rustc-codegen-cuda for cuda-device"
}

# posix_path P: a drive path (C:/x or C:\x) as Git Bash's PATH holds it (/c/x); any other path as is.
posix_path() {
  local p=${1//\\//} drive
  case $p in
    [A-Za-z]:/*)
      drive=$(printf '%s' "${p:0:1}" | tr '[:upper:]' '[:lower:]')
      printf '/%s%s\n' "$drive" "${p:2}"
      ;;
    *) printf '%s\n' "$p" ;;
  esac
}

# ffi_candidates: the directories cargo-oxide's find_windows_libffi_paths (backend.rs) tries for ffi.lib, in its order, one a line.
ffi_candidates() {
  local dir vcpkg=${VCPKG_ROOT:-}
  vcpkg=${vcpkg//\\//}
  if [ -n "${LIBFFI_LIB_DIR:-}" ]; then printf '%s\n' "${LIBFFI_LIB_DIR//\\//}"; fi
  if [ -n "${LIB:-}" ]; then printf '%s\n' "${LIB//\\//}" | tr ';' '\n'; fi
  if [ -n "$vcpkg" ] && [ -d "$vcpkg" ]; then printf '%s/installed/x64-windows/lib\n' "${vcpkg%/}"; fi
  while IFS= read -r dir; do
    if [ -n "$dir" ] && { [ -f "$dir/vcpkg.exe" ] || [ -f "$dir/vcpkg" ]; }; then printf '%s/installed/x64-windows/lib\n' "${dir%/}"; fi
  done <<< "$(printf '%s\n' "$PATH" | tr ':' '\n')"
}

# ffi_lib_dir: the first of those that holds an ffi.lib; rc 1 when none does.
ffi_lib_dir() {
  local cands cand
  cands=$(ffi_candidates)
  while IFS= read -r cand; do
    if [ -n "$cand" ] && [ -f "$cand/ffi.lib" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done <<< "$cands"
  return 1
}

# ffi_bin_dir LIBDIR: libffi's runtime directory: LIBFFI_BIN_DIR when it is a directory, else the bin beside LIBDIR when that is one.
ffi_bin_dir() {
  local bin=${LIBFFI_BIN_DIR:-}
  bin=${bin//\\//}
  if [ -z "$bin" ] || [ ! -d "$bin" ]; then
    bin=${1%/}
    bin=${bin%/*}/bin
    [ -d "$bin" ] || bin=
  fi
  printf '%s\n' "$bin"
}

# windows_link_env SYSROOT: the environment cargo-oxide's Windows backend command adds (backend.rs backend_build_command_in), set in
# this shell (the refusal must end it): ffi.lib's directory first on LIB, lld-link as the linker when it is on PATH and no linker is
# named. LOADER_PATH is what the build puts first on PATH (libffi's bin, the toolchain's bin) and LINK_WORDS the PROVENANCE words.
windows_link_env() {
  local ffi bin linker
  ffi=$(ffi_lib_dir) || refuse "no ffi.lib (LIBFFI_LIB_DIR '${LIBFFI_LIB_DIR:-}', VCPKG_ROOT '${VCPKG_ROOT:-}'): the Windows backend links libffi; install libffi:x64-windows with vcpkg and set VCPKG_ROOT, or set LIBFFI_LIB_DIR"
  export LIB="$ffi${LIB:+;$LIB}"
  linker=${CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER:-}
  if [ -z "$linker" ] && command -v lld-link > /dev/null 2>&1; then
    linker=lld-link
    export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=$linker
  fi
  bin=$(ffi_bin_dir "$ffi")
  LOADER_PATH=
  if [ -n "$bin" ]; then LOADER_PATH=$(posix_path "$bin"):; fi
  LOADER_PATH=$LOADER_PATH$(posix_path "$1")/bin
  LINK_WORDS="LIB with $ffi first, PATH with $LOADER_PATH first, linker ${linker:-the default}"
}

build() {
  local rev co root work src target sysroot so out wall start md5 tool file envline patchline=
  for tool in cargo python3 rustc; do
    command -v "$tool" > /dev/null 2>&1 || refuse "\`$tool\` is not on PATH"
  done
  if patch_wanted; then
    for tool in patch tar; do
      command -v "$tool" > /dev/null 2>&1 || refuse "\`$tool\` is not on PATH: this host's backend is built from the pin's source plus $PATCH_REL"
    done
    patch_sha > /dev/null
  fi
  file=$(backend_file)
  rev=$(pin_rev)
  co=$(checkout_of_pin)
  if [ -e "$co/.git" ]; then
    [ "$(git -C "$co" rev-parse HEAD 2> /dev/null)" = "$rev" ] || refuse "the checkout $co is not at the pin $rev"
  else
    case $(basename "$co") in "${rev:0:7}"*) ;; *) refuse "the checkout $co is not named for the pin $rev" ;; esac
  fi
  root=$(backends_root)
  work=$root/work-$rev
  target=$work/target
  out=$root/$rev
  src=$co
  if patch_wanted; then
    # A copy of the pin's checkout without .git: the checkout is cargo's, other builds read it, and it stays as published.
    src=$work/src
    mkdir -p "$work"
    rm -rf "$src"
    mkdir -p "$src"
    (cd "$co" && tar --exclude=.git -cf - .) | tar -C "$src" -xf -
    patch -p1 -F0 -d "$src" --dry-run -s < "$ROOT/$PATCH_REL" > /dev/null 2>&1 \
      || refuse "$PATCH_REL does not apply to cuda-rust $rev: the pin may hold the change already (drop the patch) or have moved the code (rebase it)"
    patch -p1 -F0 -d "$src" -s --no-backup-if-mismatch < "$ROOT/$PATCH_REL"
    patchline="patch-sha256: $(patch_sha) $PATCH_REL, applied to a copy of the checkout without .git at $src"$'\n'
  fi
  # cargo-oxide's backend command (crates/cargo-oxide/src/backend.rs backend_build_command_in): the backend crate's own cargo
  # run for the host, with no ambient rustc flags and the toolchain's lib directory on the library path. Plus --release:
  # cargo-oxide builds the backend in the dev profile, where the device lowering of a crate as large as bloomery-gpu runs
  # several times slower; the profile changes the compiler's speed, not the PTX it writes.
  cd "$src/cuda-oxide/crates/rustc-codegen-cuda"
  sysroot=$(rustc --print sysroot)
  if on_windows; then
    windows_link_env "$sysroot"
    envline=$LINK_WORDS
  else
    envline="LIBRARY_PATH and LD_LIBRARY_PATH $sysroot/lib"
  fi
  start=$(date +%s)
  (
    unset RUSTFLAGS CARGO_BUILD_RUSTFLAGS CARGO_BUILD_TARGET
    export CARGO_ENCODED_RUSTFLAGS= RUSTC_BOOTSTRAP=1
    if on_windows; then export PATH="$LOADER_PATH:$PATH"; else export LIBRARY_PATH="$sysroot/lib" LD_LIBRARY_PATH="$sysroot/lib"; fi
    cargo build --lib --release --target host-tuple --locked --target-dir "$target" --message-format=short
  )
  wall=$(($(date +%s) - start))
  so=$(ls "$target"/*/release/"$file" 2> /dev/null | head -n 1 || true)
  [ -n "$so" ] && [ -f "$so" ] || refuse "the backend build left no $file under $target"
  mkdir -p "$out"
  cp "$so" "$out/.$file.tmp"
  mv "$out/.$file.tmp" "$out/$file" || { rm -f "$out/.$file.tmp"; refuse "cannot replace $out/$file: a running \`cargo oxide\` build may have it loaded (Windows keeps a loaded dll); retry when none runs, or build under another BLOOMERY_OXIDE_BACKENDS"; }
  md5=$( (md5sum "$out/$file" 2> /dev/null || md5 -r "$out/$file") | cut -d' ' -f1)
  printf '%s\n' "$rev" > "$out/.source-rev.tmp"
  mv "$out/.source-rev.tmp" "$out/source-rev.txt"
  printf 'source: NVIDIA/cuda-rust %s, checkout %s\nbuild: cargo build --lib --release --target host-tuple --locked (cargo-oxide'"'"'s backend command plus --release), CARGO_ENCODED_RUSTFLAGS empty, RUSTFLAGS/CARGO_BUILD_RUSTFLAGS/CARGO_BUILD_TARGET unset, %s\n%stoolchain: %s\ntarget dir: %s, wall %s s, on %s\nmd5 %s\n' \
    "$rev" "$co" "$envline" "$patchline" "$(rustc -V)" "$target" "$wall" "$(date -u +%FT%TZ)" "$md5" > "$out/.PROVENANCE.tmp"
  mv "$out/.PROVENANCE.tmp" "$out/PROVENANCE"
  check "$out/$file"
}

self_test() {
  local t tn fails=0 out rc rev=0123456789abcdef0123456789abcdef01234567 d
  t=$(mktemp -d "${TMPDIR:-/tmp}/oxide-backend.XXXXXX")
  trap 'rm -rf "$t"' RETURN
  # The fixture's paths as a native Windows program sees them: Git Bash turns a POSIX path argument of a native
  # program into a drive path, and a native program reads only drive paths.
  tn=$t
  case $(uname -s 2> /dev/null) in MINGW* | MSYS* | CYGWIN*) tn=$(cygpath -m "$t") ;; esac
  mkdir -p "$t/tree/tools/oxide-backend" "$t/bin" "$t/win" "$t/lld" "$t/ffi/lib" "$t/ffi2/lib" "$t/nolib/lib" "$t/ffi3/lib" "$t/ffibin" "$t/vcpkg/installed/x64-windows/lib" "$t/vcpkg/installed/x64-windows/bin" "$t/vcp/installed/x64-windows/lib" "$t/ck/${rev:0:7}/cuda-oxide/crates/rustc-codegen-cuda" "$t/ck/${rev:0:7}/cuda-oxide/crates/cuda-device" "$t/backends"
  cp "$0" "$t/tree/tools/oxide-backend.sh"
  printf '[workspace.dependencies]\ncuda-device = { git = "https://github.com/NVIDIA/cuda-rust.git", rev = "%s" }\n' "$rev" > "$t/tree/Cargo.toml"
  printf 'one\ntwo\nthree\n' > "$t/ck/${rev:0:7}/cuda-oxide/stub.txt"
  # The stub patch the Windows cases apply: line two of the stub file. The shipped patch is held to its own hunks below.
  printf -- '--- a/cuda-oxide/stub.txt\n+++ b/cuda-oxide/stub.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO-PATCHED\n three\n' > "$t/tree/$PATCH_REL"
  : > "$t/ck/${rev:0:7}/cuda-oxide/crates/rustc-codegen-cuda/Cargo.toml"
  : > "$t/ck/${rev:0:7}/cuda-oxide/crates/cuda-device/Cargo.toml"
  # A stub cargo: `metadata` names the stub checkout (the directory $CK_NAME, default the pin's), `build` leaves a backend
  # holding the stub file of the directory it runs in, under the name uname says the host takes, and logs the LIB it saw.
  cat > "$t/bin/cargo" <<EOF
#!/bin/sh
case "\$1" in
  metadata) printf '{"packages":[{"name":"cuda-device","source":"git+https://github.com/NVIDIA/cuda-rust.git?rev=$rev#0123456","manifest_path":"%s/ck/%s/cuda-oxide/crates/cuda-device/Cargo.toml"}]}' "$tn" "\${CK_NAME:-${rev:0:7}}" ;;
  build)
    while [ "\$#" -gt 0 ]; do [ "\$1" = --target-dir ] && dir=\$2; shift; done
    mkdir -p "\$dir/x86_64-unknown-linux-gnu/release"
    case \$(uname -s) in MINGW*) f=rustc_codegen_cuda.dll ;; *) f=librustc_codegen_cuda.so ;; esac
    printf 'LIB=%s\\nLINKER=%s\\nPATH=%s\\n' "\${LIB-}" "\${CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER-}" "\${PATH-}" > "$t/cargo-env"
    cat "\$PWD/../../stub.txt" > "\$dir/x86_64-unknown-linux-gnu/release/\$f" ;;
esac
EOF
  # Stub unames: Linux for every case (the cases mean the same on any host, Git Bash included), and Windows (Git Bash)
  # first on PATH in the Windows cases.
  printf '#!/bin/sh\necho Linux\n' > "$t/bin/uname"
  printf '#!/bin/sh\necho MINGW64_NT-10.0-26300\n' > "$t/win/uname"
  chmod +x "$t/bin/uname" "$t/win/uname"
  : > "$t/ffi/lib/ffi.lib"
  : > "$t/ffi2/lib/ffi.lib"
  : > "$t/ffi3/lib/ffi.lib"
  : > "$t/vcpkg/installed/x64-windows/lib/ffi.lib"
  : > "$t/vcp/installed/x64-windows/lib/ffi.lib"
  printf '#!/bin/sh\n' > "$t/vcp/vcpkg"
  printf '#!/bin/sh\n' > "$t/lld/lld-link"
  chmod +x "$t/vcp/vcpkg" "$t/lld/lld-link"
  printf '#!/bin/sh\ncase "$1" in --print) printf "%%s\\n" "${STUB_SYSROOT:-%s/sysroot}" ;; *) echo "rustc 0.0.0 (stub)" ;; esac\n' "$t" > "$t/bin/rustc"
  chmod +x "$t/bin/cargo" "$t/bin/rustc"
  run() { # run NAME WANT_RC PATTERN [ENV…] -- ARGS…
    local name=$1 want=$2 pat=$3
    shift 3
    out=$(cd "$t/tree" && env -u CUDA_OXIDE_BACKEND BLOOMERY_OXIDE_BACKENDS="$t/backends" PATH="$t/bin:$PATH" "$@" 2>&1) && rc=0 || rc=$?
    if [ "$rc" = "$want" ] && printf '%s\n' "$out" | grep -Eq -- "$pat"; then
      echo "oxide-backend self-test: ok  $name"
    else
      echo "oxide-backend self-test: BAD $name: rc $rc (want $want), output: $out"
      fails=$((fails + 1))
    fi
  }
  cargo_env() { sed -n "s/^$1=//p" "$t/cargo-env"; } # what the stub cargo saw: LIB, LINKER or PATH
  is() { # is NAME WANT GOT: one equality of the self-test
    if [ "$3" = "$2" ]; then
      echo "oxide-backend self-test: ok  $1"
    else
      echo "oxide-backend self-test: BAD $1: got '$3', want '$2'"
      fails=$((fails + 1))
    fi
  }
  starts() { # starts NAME PREFIX GOT
    case $3 in
      "$2"*) echo "oxide-backend self-test: ok  $1" ;;
      *)
        echo "oxide-backend self-test: BAD $1: got '${3:0:200}', want it to start with '$2'"
        fails=$((fails + 1))
        ;;
    esac
  }
  prov() { # prov NAME TEXT: the build line of the installed PROVENANCE holds TEXT
    if sed -n 2p "$t/backends/$rev/PROVENANCE" 2> /dev/null | grep -qF -- "$2"; then
      echo "oxide-backend self-test: ok  $1"
    else
      echo "oxide-backend self-test: BAD $1: '$2' is not in $(sed -n 2p "$t/backends/$rev/PROVENANCE" 2> /dev/null)"
      fails=$((fails + 1))
    fi
  }
  local ob="$t/tree/tools/oxide-backend.sh" psha
  d="$t/backends/$rev"
  run 'the backend of the pin is under the root' 0 "^$t/backends/$rev/librustc_codegen_cuda\.so$" bash "$ob" --path
  run 'no backend is refused by name' 70 'no backend at .*: build it with tools/oxide-backend\.sh' bash "$ob" --check
  run 'the build installs the backend of the pin' 0 "oxide-backend: $d/librustc_codegen_cuda\.so rev 01234567\$" bash "$ob"
  if [ "$(cat "$d/librustc_codegen_cuda.so")" = "$(printf 'one\ntwo\nthree')" ]; then
    echo "oxide-backend self-test: ok  the backend was built from the pin's checkout"
  else
    echo "oxide-backend self-test: BAD the installed backend is not the checkout's build: $(cat "$d/librustc_codegen_cuda.so")"
    fails=$((fails + 1))
  fi
  [ "$(head -n 1 "$d/PROVENANCE")" = "source: NVIDIA/cuda-rust $rev, checkout $tn/ck/${rev:0:7}" ] && echo "oxide-backend self-test: ok  PROVENANCE opens with the source rev and checkout" || { echo "oxide-backend self-test: BAD PROVENANCE: $(head -n 1 "$d/PROVENANCE")"; fails=$((fails + 1)); }
  run 'the built backend passes --check' 0 'oxide-backend: .* rev 01234567$' bash "$ob" --check
  run 'CUDA_OXIDE_BACKEND is the file --check reads' 70 'no backend at /nowhere/lib\.so' env CUDA_OXIDE_BACKEND=/nowhere/lib.so bash "$ob" --check
  printf 'ffffffffffffffffffffffffffffffffffffffff\n' > "$d/source-rev.txt"
  run 'a backend of another rev is refused' 70 "records source rev 'f+', not the pin $rev" bash "$ob" --check
  printf '%s\n' "$rev" > "$d/source-rev.txt"
  run 'the restored backend passes' 0 'rev 01234567' bash "$ob" --check
  # a relative root: the build installs under the tree, and a separate --check from elsewhere finds it there
  # the tree as the script sees it ($ROOT is a cd-and-pwd path; a TMPDIR ending in / doubles the slash in $t)
  local tr
  tr=$(cd "$t/tree" && pwd)
  run 'a relative root builds under the tree' 0 "oxide-backend: $tr/rel/$rev/librustc_codegen_cuda\\.so rev" env BLOOMERY_OXIDE_BACKENDS=rel bash "$ob"
  run 'a relative root names the same backend from another directory' 0 'rev 01234567' sh -c "cd / && BLOOMERY_OXIDE_BACKENDS=rel bash '$ob' --check"
  # a checkout that is not the pin's
  cp -R "$t/ck/${rev:0:7}" "$t/ck/fffffff"
  rm -rf "$t/backends"
  run 'a checkout of another rev is refused by name and installs nothing' 70 "the checkout $tn/ck/fffffff is not named for the pin $rev" env CK_NAME=fffffff bash "$ob"
  [ ! -e "$t/backends/$rev/librustc_codegen_cuda.so" ] && echo "oxide-backend self-test: ok  nothing was installed" || { echo "oxide-backend self-test: BAD a backend was installed"; fails=$((fails + 1)); }
  run 'a usage error ends 64' 64 'usage:' bash "$ob" --nonsense
  # No home to default the root from: a named refusal, never a path under /.
  run 'with HOME unset --path is refused by name' 70 'oxide-backend: HOME is not set' env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME -u HOME bash "$ob" --path
  run 'with HOME unset --path prints nothing' 70 '^$' sh -c "env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME -u HOME bash '$ob' --path 2> /dev/null"
  run 'with HOME unset --check is refused by name' 70 'oxide-backend: HOME is not set' env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME -u HOME bash "$ob" --check
  run 'with HOME unset a named root still works' 0 "^$t/backends/$rev/librustc_codegen_cuda\\.so\$" env -u HOME bash "$ob" --path
  run 'a drive-looking root is a relative path on Linux' 0 "^$tr/C:/x/$rev/librustc_codegen_cuda\\.so\$" env BLOOMERY_OXIDE_BACKENDS=C:/x bash "$ob" --path
  # Windows (Git Bash): the backend is a .dll, and every path is a drive path with forward slashes.
  local w="$t/win:$t/bin:$PATH"
  rm -rf "$t/backends"
  run 'on Windows the backend is the .dll under the root' 0 "^$t/backends/$rev/rustc_codegen_cuda\\.dll\$" env PATH="$w" bash "$ob" --path
  run 'on Windows the default root is USERPROFILE/.cargo with forward slashes' 0 "^C:/Users/me/\\.cargo/cuda-oxide-bloomery/$rev/rustc_codegen_cuda\\.dll\$" env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME 'USERPROFILE=C:\Users\me' PATH="$w" bash "$ob" --path
  run 'a backslash CARGO_HOME is a drive path, not a path under the tree' 0 "^D:/cargo/cuda-oxide-bloomery/$rev/rustc_codegen_cuda\\.dll\$" env -u BLOOMERY_OXIDE_BACKENDS 'CARGO_HOME=D:\cargo' PATH="$w" bash "$ob" --path
  run 'the Windows build with no ffi.lib is refused by name' 70 'no ffi\.lib .*install libffi:x64-windows with vcpkg' env -u VCPKG_ROOT -u LIBFFI_LIB_DIR PATH="$w" bash "$ob"
  [ ! -e "$t/backends/$rev" ] && echo "oxide-backend self-test: ok  nothing was built or installed without ffi.lib" || { echo "oxide-backend self-test: BAD something was installed without ffi.lib"; fails=$((fails + 1)); }
  run 'the Windows build installs the .dll of the pin' 0 "oxide-backend: $t/backends/$rev/rustc_codegen_cuda\\.dll rev 01234567\$" env -u VCPKG_ROOT LIBFFI_LIB_DIR="$t/ffi/lib" LIB='C:/sdk/lib' PATH="$w" bash "$ob"
  [ "$(cargo_env LIB)" = "$t/ffi/lib;C:/sdk/lib" ] && echo "oxide-backend self-test: ok  the Windows build puts ffi.lib's directory first on LIB" || { echo "oxide-backend self-test: BAD the build saw LIB=$(cargo_env LIB), not $t/ffi/lib;C:/sdk/lib"; fails=$((fails + 1)); }
  run 'the installed .dll passes --check on Windows' 0 'rev 01234567$' env PATH="$w" bash "$ob" --check
  if [ "$(cat "$t/backends/$rev/rustc_codegen_cuda.dll")" = "$(printf 'one\nTWO-PATCHED\nthree')" ]; then
    echo "oxide-backend self-test: ok  the Windows backend was built from the patched copy"
  else
    echo "oxide-backend self-test: BAD the Windows backend is not the patched copy: $(cat "$t/backends/$rev/rustc_codegen_cuda.dll")"
    fails=$((fails + 1))
  fi
  is "the pin's checkout is untouched by the Windows build" "$(printf 'one\ntwo\nthree')" "$(cat "$t/ck/${rev:0:7}/cuda-oxide/stub.txt")"
  psha=$(sha256 "$t/tree/$PATCH_REL")
  starts 'PROVENANCE names the patch sha256 and file' "patch-sha256: $psha $PATCH_REL, applied to a copy of the checkout without .git at " "$(sed -n 's/^\(patch-sha256: .*\)$/\1/p' "$t/backends/$rev/PROVENANCE")"
  is 'PROVENANCE keeps the build line second' build "$(sed -n 2p "$t/backends/$rev/PROVENANCE" | cut -d: -f1)"
  # The same files with a PROVENANCE that names no patch, and then another patch.
  d="$t/backends/$rev"
  cp "$d/PROVENANCE" "$t/PROVENANCE.good"
  printf 'source: x\nbuild: y\nmd5 0\n' > "$d/PROVENANCE"
  run 'a Windows backend with no patch line is refused by name' 70 "built without $PATCH_REL \\(its PROVENANCE names no patch\\)" env PATH="$w" bash "$ob" --check
  run 'a Linux host does not ask for the patch' 0 'rev 01234567$' bash "$ob" --check "$d/rustc_codegen_cuda.dll"
  cp "$d/rustc_codegen_cuda.dll" "$d/rustc_codegen_cuda.unpatched.dll"
  run 'a Windows host refuses a kept file of the directory that its PROVENANCE does not describe' 70 "is not the rustc_codegen_cuda\\.dll its directory's PROVENANCE describes" env PATH="$w" bash "$ob" --check "$d/rustc_codegen_cuda.unpatched.dll"
  rm -f "$d/rustc_codegen_cuda.unpatched.dll"
  cp "$t/PROVENANCE.good" "$d/PROVENANCE"
  printf -- '--- a/cuda-oxide/stub.txt\n+++ b/cuda-oxide/stub.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO-OTHER\n three\n' > "$t/tree/$PATCH_REL"
  run 'a Windows backend built with another patch is refused naming both' 70 "built with patch sha256 ${psha:0:12}, this tree's $PATCH_REL is" env PATH="$w" bash "$ob" --check
  printf -- '--- a/cuda-oxide/stub.txt\n+++ b/cuda-oxide/stub.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO-PATCHED\n three\n' > "$t/tree/$PATCH_REL"
  run 'the restored patch passes again' 0 'rev 01234567$' env PATH="$w" bash "$ob" --check
  run 'on Windows with USERPROFILE unset --path is refused by name' 70 'oxide-backend: USERPROFILE is not set' env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME -u USERPROFILE PATH="$w" bash "$ob" --path
  run 'on Windows with USERPROFILE unset --path prints nothing' 70 '^$' sh -c "env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME -u USERPROFILE PATH='$w' bash '$ob' --path 2> /dev/null"
  run 'on Windows with USERPROFILE unset --check is refused by name' 70 'oxide-backend: USERPROFILE is not set' env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME -u USERPROFILE PATH="$w" bash "$ob" --check
  run 'on Windows a drive path is an absolute root' 0 "^E:/b/cuda-oxide-bloomery/$rev/rustc_codegen_cuda\\.dll\$" env BLOOMERY_OXIDE_BACKENDS=E:/b/cuda-oxide-bloomery PATH="$w" bash "$ob" --path
  run 'on Windows a backslash drive root is a drive path' 0 "^E:/b/$rev/rustc_codegen_cuda\\.dll\$" env 'BLOOMERY_OXIDE_BACKENDS=E:\b' PATH="$w" bash "$ob" --path
  # A relative root is the tree's, written as the path `pwd -W` gives (where bash has no -W, a shim answers it with a link to the tree).
  ln -s "$t/tree" "$t/treelink"
  run 'on Windows a relative root is under the tree as `pwd -W` prints it' 0 "^$t/treelink/rel/$rev/rustc_codegen_cuda\\.dll\$" env BLOOMERY_OXIDE_BACKENDS=rel PATH="$w" SHIM_W="$t/treelink" bash -c 'pwd() { if [ "${1-}" = -W ]; then echo "$SHIM_W"; else builtin pwd "$@"; fi; }; export -f pwd; exec bash "$0" "$@"' "$ob" --path
  case $(uname -s 2> /dev/null) in
    MINGW* | MSYS* | CYGWIN*)
      run 'on Git Bash a relative root is under the tree as `pwd -W` prints it' 0 "^$(cd "$t/tree" && pwd -W)/rel/$rev/rustc_codegen_cuda\\.dll\$" env BLOOMERY_OXIDE_BACKENDS=rel PATH="$PATH" bash "$ob" --path
      ;;
  esac
  # The Windows build's environment, the way cargo-oxide's backend command finds it (backend.rs): ffi.lib from LIBFFI_LIB_DIR, each
  # LIB entry, VCPKG_ROOT, then each PATH directory that holds vcpkg; lld-link when it is on PATH and no linker is named; libffi's
  # bin directory and the toolchain's first on PATH.
  winbuild() { # winbuild NAME WANT PATTERN [VAR=value…]: a Windows build in a fresh root, with none of those lookups set but the ones given
    local name=$1 want=$2 pat=$3
    shift 3
    rm -rf "$t/backends"
    run "$name" "$want" "$pat" env -u VCPKG_ROOT -u LIBFFI_LIB_DIR -u LIBFFI_BIN_DIR -u LIB -u CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER PATH="$w" "$@" bash "$ob"
  }
  local sr=$t/sysroot/bin vx=$t/vcpkg/installed/x64-windows
  winbuild 'VCPKG_ROOT names ffi.lib under installed/x64-windows/lib' 0 'oxide-backend: ' VCPKG_ROOT="$t/vcpkg"
  is 'the VCPKG_ROOT build puts that lib directory first on LIB' "$vx/lib" "$(cargo_env LIB)"
  starts 'the VCPKG_ROOT build puts that bin directory and the toolchain bin first on PATH' "$vx/bin:$sr:" "$(cargo_env PATH)"
  prov 'PROVENANCE names the lib and the loader PATH' "LIB with $vx/lib first, PATH with $vx/bin:$sr first, linker"
  winbuild 'a LIB entry that holds ffi.lib is found' 0 'oxide-backend: ' LIB="$t/nolib/lib;$t/ffi2/lib"
  is 'the LIB entry that holds ffi.lib goes first, the LIB it came from stays' "$t/ffi2/lib;$t/nolib/lib;$t/ffi2/lib" "$(cargo_env LIB)"
  winbuild 'a PATH directory that holds vcpkg names its installed/x64-windows/lib' 0 'oxide-backend: ' PATH="$t/vcp:$w"
  is 'the vcpkg directory of PATH puts its lib first on LIB' "$t/vcp/installed/x64-windows/lib" "$(cargo_env LIB)"
  winbuild 'a LIBFFI_LIB_DIR without ffi.lib falls through to VCPKG_ROOT' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/nolib/lib" VCPKG_ROOT="$t/vcpkg"
  is 'the fall-through lands on the VCPKG_ROOT lib directory' "$vx/lib" "$(cargo_env LIB)"
  winbuild 'a VCPKG_ROOT that is no directory is not a source' 70 'no ffi\.lib ' VCPKG_ROOT="$t/vcpkg-none"
  winbuild 'LIBFFI_LIB_DIR comes before VCPKG_ROOT' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi2/lib" VCPKG_ROOT="$t/vcpkg"
  is 'LIBFFI_LIB_DIR is the first on LIB' "$t/ffi2/lib" "$(cargo_env LIB)"
  winbuild 'LIBFFI_BIN_DIR, a directory, is libffi bin on PATH' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi3/lib" LIBFFI_BIN_DIR="$t/ffibin"
  starts 'LIBFFI_BIN_DIR leads PATH, then the toolchain bin' "$t/ffibin:$sr:" "$(cargo_env PATH)"
  winbuild 'a lib directory with no sibling bin adds only the toolchain bin' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi3/lib"
  starts 'PATH leads with the toolchain bin alone' "$sr:" "$(cargo_env PATH)"
  winbuild 'a drive-path sysroot is written the way Git Bash holds it on PATH' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi3/lib" 'STUB_SYSROOT=C:\Users\me\tc'
  starts 'the toolchain bin is /c/Users/me/tc/bin' "/c/Users/me/tc/bin:" "$(cargo_env PATH)"
  winbuild 'the Windows build takes lld-link when it is on PATH' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi/lib" PATH="$t/lld:$w"
  is 'lld-link is the linker cargo saw' lld-link "$(cargo_env LINKER)"
  prov 'PROVENANCE names lld-link' ', linker lld-link'
  winbuild 'a linker the caller names is kept over lld-link' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi/lib" PATH="$t/lld:$w" CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=link.exe
  is 'link.exe is the linker cargo saw' link.exe "$(cargo_env LINKER)"
  if ! (PATH="$w" command -v lld-link > /dev/null 2>&1); then
    winbuild 'with no lld-link on PATH no linker is named' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi/lib"
    is 'no linker reached cargo' '' "$(cargo_env LINKER)"
    prov 'PROVENANCE names the default linker' ', linker the default'
  else
    echo "oxide-backend self-test: skip the case with no lld-link: this host has one on PATH"
  fi
  # A pin whose source the patch no longer takes, and a tree with no patch file: refused by name on Windows, nothing installed.
  printf 'one\nchanged\nthree\n' > "$t/ck/${rev:0:7}/cuda-oxide/stub.txt"
  winbuild 'a Windows patch that does not apply is refused by name' 70 "$PATCH_REL does not apply to cuda-rust 0123456789abcdef" LIBFFI_LIB_DIR="$t/ffi/lib"
  is 'nothing was installed past the patch that does not apply' none "$(ls "$t/backends/$rev/rustc_codegen_cuda.dll" 2> /dev/null || echo none)"
  printf 'one\ntwo\nthree\n' > "$t/ck/${rev:0:7}/cuda-oxide/stub.txt"
  winbuild 'a Windows backend is built again from the restored pin' 0 'oxide-backend: ' LIBFFI_LIB_DIR="$t/ffi/lib"
  mv "$t/tree/$PATCH_REL" "$t/patch.away"
  run 'a Windows --check with no patch file in the tree is refused by name' 70 "no $PATCH_REL in " env PATH="$w" bash "$ob" --check
  winbuild 'a Windows build with no patch file in the tree is refused by name' 70 "no $PATCH_REL in " LIBFFI_LIB_DIR="$t/ffi/lib"
  mv "$t/patch.away" "$t/tree/$PATCH_REL"
  # The shipped patch applies to the text its own hunks expect, at the lines its headers name, and leaves the list in a file and
  # the build strict. That text is rebuilt from the hunks' old sides, the lines between them filled in.
  local real="$t/real/cuda-oxide/crates/cuda-oxide-codegen/src/ptx.rs"
  mkdir -p "${real%/*}"
  awk '/^@@/ { split($2, a, ","); while (n < -a[1] - 1) { print "//"; n++ } inhunk = 1; next } inhunk && /^\+/ { next } inhunk { print substr($0, 2); n++ }' "$ROOT/$PATCH_REL" > "$real"
  if patch -p1 -F0 -s -d "$t/real" < "$ROOT/$PATCH_REL" && grep -q -- '"-internalize-public-api-file={}"' "$real" && grep -qx '        true,' "$real" && ! grep -qx '        false,' "$real"; then
    echo "oxide-backend self-test: ok  the shipped patch applies to its own hunks and sets the file form and strict opt"
  else
    echo "oxide-backend self-test: BAD the shipped patch does not apply to its own hunks, or leaves the list form or the lenient opt"
    fails=$((fails + 1))
  fi
  if [ "$fails" = 0 ]; then
    echo "oxide-backend self-test: all green"
  else
    echo "oxide-backend self-test: $fails red"
    return 1
  fi
}

case "${1-}" in
  '') build ;;
  --path) backend_path ;;
  --check)
    [ "$#" -le 2 ] || { echo "usage: tools/oxide-backend.sh [--path | --check [SO] | --self-test]" >&2; exit 64; }
    check "${2-}"
    ;;
  --self-test) self_test ;;
  *)
    echo "usage: tools/oxide-backend.sh [--path | --check [SO] | --self-test]" >&2
    exit 64
    ;;
esac
