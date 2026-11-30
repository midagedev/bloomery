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
# else ${CARGO_HOME:-~/.cargo}/cuda-oxide-bloomery. A file in it is written once, by temp file and mv (a rustc that has the .so
# mapped keeps the old inode). --check refuses by name a backend with another source rev or no file: tools/oxide-host.sh runs it
# before every `cargo oxide` build, so a build never runs on the backend of another rev.
#
# Windows. Under Git Bash (uname MINGW*/MSYS*/CYGWIN*) every path this prints is a drive path with forward slashes
# (C:/Users/...), which bash and the native cargo-oxide read alike; the default root is %USERPROFILE%/.cargo, where cargo
# keeps its home there. The build links ffi.lib (cargo-oxide's Windows backend command needs it): LIBFFI_LIB_DIR, else
# $VCPKG_ROOT/installed/x64-windows/lib, and a host with neither is refused by name before the build.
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
  local root=${BLOOMERY_OXIDE_BACKENDS:-}
  if [ -z "$root" ]; then
    if [ -n "${CARGO_HOME:-}" ]; then
      root=$CARGO_HOME
    elif on_windows; then
      [ -n "${USERPROFILE:-}" ] || refuse "USERPROFILE is not set: the default root is %USERPROFILE%/.cargo/cuda-oxide-bloomery"
      root=$USERPROFILE/.cargo
    else
      root=$HOME/.cargo
    fi
    root=$root/cuda-oxide-bloomery
  fi
  if on_windows; then root=${root//\\//}; fi
  case $root in
    /* | [A-Za-z]:/*) printf '%s\n' "$root" ;;
    *) printf '%s/%s\n' "$ROOT" "$root" ;;
  esac
}

backend_path() { printf '%s/%s/%s\n' "$(backends_root)" "$(pin_rev)" "$(backend_file)"; }

# check [SO]: SO is the pin's backend; prints its path.
check() {
  local so=${1:-${CUDA_OXIDE_BACKEND:-$(backend_path)}} dir rev recorded
  rev=$(pin_rev)
  dir=$(dirname "$so")
  [ -f "$so" ] || refuse "no backend at $so: build it with tools/oxide-backend.sh"
  recorded=$(cat "$dir/source-rev.txt" 2> /dev/null || true)
  [ "$recorded" = "$rev" ] || refuse "the backend at $so records source rev '$recorded', not the pin $rev: build it with tools/oxide-backend.sh"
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

# windows_link_env: the environment cargo-oxide's Windows backend command adds (backend.rs backend_build_command_in): ffi.lib
# on LIB, and lld-link as the linker when it is on PATH and no linker is named. Prints the PROVENANCE words for it.
windows_link_env() {
  local ffi=${LIBFFI_LIB_DIR:-}
  [ -n "$ffi" ] || { [ -n "${VCPKG_ROOT:-}" ] && ffi=${VCPKG_ROOT//\\//}/installed/x64-windows/lib; }
  [ -n "$ffi" ] && [ -f "$ffi/ffi.lib" ] || refuse "no ffi.lib (LIBFFI_LIB_DIR '${LIBFFI_LIB_DIR:-}', VCPKG_ROOT '${VCPKG_ROOT:-}'): the Windows backend links libffi; install libffi:x64-windows with vcpkg and set VCPKG_ROOT, or set LIBFFI_LIB_DIR"
  export LIB="$ffi${LIB:+;$LIB}"
  if [ -z "${CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER:-}" ] && command -v lld-link > /dev/null 2>&1; then
    export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=lld-link
  fi
  printf 'LIB with %s first, linker %s' "$ffi" "${CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER:-the default}"
}

build() {
  local rev co root work target sysroot so out wall start md5 tool file envline
  for tool in cargo python3 rustc; do
    command -v "$tool" > /dev/null 2>&1 || refuse "\`$tool\` is not on PATH"
  done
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
  # cargo-oxide's backend command (crates/cargo-oxide/src/backend.rs backend_build_command_in): the backend crate's own cargo
  # run for the host, with no ambient rustc flags and the toolchain's lib directory on the library path. Plus --release:
  # cargo-oxide builds the backend in the dev profile, where the device lowering of a crate as large as bloomery-gpu runs
  # several times slower; the profile changes the compiler's speed, not the PTX it writes.
  cd "$co/cuda-oxide/crates/rustc-codegen-cuda"
  sysroot=$(rustc --print sysroot)
  if on_windows; then
    envline=$(windows_link_env) || exit 70
    windows_link_env > /dev/null
  else
    envline="LIBRARY_PATH and LD_LIBRARY_PATH $sysroot/lib"
  fi
  start=$(date +%s)
  (
    unset RUSTFLAGS CARGO_BUILD_RUSTFLAGS CARGO_BUILD_TARGET
    export CARGO_ENCODED_RUSTFLAGS= RUSTC_BOOTSTRAP=1
    on_windows || export LIBRARY_PATH="$sysroot/lib" LD_LIBRARY_PATH="$sysroot/lib"
    cargo build --lib --release --target host-tuple --locked --target-dir "$target" --message-format=short
  )
  wall=$(($(date +%s) - start))
  so=$(ls "$target"/*/release/"$file" 2> /dev/null | head -n 1 || true)
  [ -n "$so" ] && [ -f "$so" ] || refuse "the backend build left no $file under $target"
  mkdir -p "$out"
  cp "$so" "$out/.$file.tmp"
  mv "$out/.$file.tmp" "$out/$file"
  md5=$( (md5sum "$out/$file" 2> /dev/null || md5 -r "$out/$file") | cut -d' ' -f1)
  printf '%s\n' "$rev" > "$out/.source-rev.tmp"
  mv "$out/.source-rev.tmp" "$out/source-rev.txt"
  printf 'source: NVIDIA/cuda-rust %s, checkout %s\nbuild: cargo build --lib --release --target host-tuple --locked (cargo-oxide'"'"'s backend command plus --release), CARGO_ENCODED_RUSTFLAGS empty, RUSTFLAGS/CARGO_BUILD_RUSTFLAGS/CARGO_BUILD_TARGET unset, %s\ntoolchain: %s\ntarget dir: %s, wall %s s, on %s\nmd5 %s\n' \
    "$rev" "$co" "$envline" "$(rustc -V)" "$target" "$wall" "$(date -u +%FT%TZ)" "$md5" > "$out/.PROVENANCE.tmp"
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
  mkdir -p "$t/tree/tools" "$t/bin" "$t/win" "$t/ffi" "$t/ck/${rev:0:7}/cuda-oxide/crates/rustc-codegen-cuda" "$t/ck/${rev:0:7}/cuda-oxide/crates/cuda-device" "$t/backends"
  cp "$0" "$t/tree/tools/oxide-backend.sh"
  printf '[workspace.dependencies]\ncuda-device = { git = "https://github.com/NVIDIA/cuda-rust.git", rev = "%s" }\n' "$rev" > "$t/tree/Cargo.toml"
  printf 'one\ntwo\nthree\n' > "$t/ck/${rev:0:7}/cuda-oxide/stub.txt"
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
    printf 'LIB=%s\\n' "\${LIB-}" > "$t/cargo-env"
    cat "\$PWD/../../stub.txt" > "\$dir/x86_64-unknown-linux-gnu/release/\$f" ;;
esac
EOF
  # Stub unames: Linux for every case (the cases mean the same on any host, Git Bash included), and Windows (Git Bash)
  # first on PATH in the Windows cases.
  printf '#!/bin/sh\necho Linux\n' > "$t/bin/uname"
  printf '#!/bin/sh\necho MINGW64_NT-10.0-26300\n' > "$t/win/uname"
  chmod +x "$t/bin/uname" "$t/win/uname"
  : > "$t/ffi/ffi.lib"
  printf '#!/bin/sh\ncase "$1" in --print) echo "%s/sysroot" ;; *) echo "rustc 0.0.0 (stub)" ;; esac\n' "$t" > "$t/bin/rustc"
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
  local ob="$t/tree/tools/oxide-backend.sh"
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
  # Windows (Git Bash): the backend is a .dll, and every path is a drive path with forward slashes.
  local w="$t/win:$t/bin:$PATH"
  rm -rf "$t/backends"
  run 'on Windows the backend is the .dll under the root' 0 "^$t/backends/$rev/rustc_codegen_cuda\\.dll\$" env PATH="$w" bash "$ob" --path
  run 'on Windows the default root is USERPROFILE/.cargo with forward slashes' 0 "^C:/Users/me/\\.cargo/cuda-oxide-bloomery/$rev/rustc_codegen_cuda\\.dll\$" env -u BLOOMERY_OXIDE_BACKENDS -u CARGO_HOME 'USERPROFILE=C:\Users\me' PATH="$w" bash "$ob" --path
  run 'a backslash CARGO_HOME is a drive path, not a path under the tree' 0 "^D:/cargo/cuda-oxide-bloomery/$rev/rustc_codegen_cuda\\.dll\$" env -u BLOOMERY_OXIDE_BACKENDS 'CARGO_HOME=D:\cargo' PATH="$w" bash "$ob" --path
  run 'the Windows build with no ffi.lib is refused by name' 70 'no ffi\.lib .*install libffi:x64-windows with vcpkg' env -u VCPKG_ROOT -u LIBFFI_LIB_DIR PATH="$w" bash "$ob"
  [ ! -e "$t/backends/$rev" ] && echo "oxide-backend self-test: ok  nothing was built or installed without ffi.lib" || { echo "oxide-backend self-test: BAD something was installed without ffi.lib"; fails=$((fails + 1)); }
  run 'the Windows build installs the .dll of the pin' 0 "oxide-backend: $t/backends/$rev/rustc_codegen_cuda\\.dll rev 01234567\$" env -u VCPKG_ROOT LIBFFI_LIB_DIR="$t/ffi" LIB='C:/sdk/lib' PATH="$w" bash "$ob"
  [ "$(cat "$t/cargo-env")" = "LIB=$t/ffi;C:/sdk/lib" ] && echo "oxide-backend self-test: ok  the Windows build puts ffi.lib's directory first on LIB" || { echo "oxide-backend self-test: BAD the build saw $(cat "$t/cargo-env"), not LIB=$t/ffi;C:/sdk/lib"; fails=$((fails + 1)); }
  run 'the installed .dll passes --check on Windows' 0 'rev 01234567$' env PATH="$w" bash "$ob" --check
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
