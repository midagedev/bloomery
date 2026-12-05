#!/usr/bin/env bash
# Builds one mainline llama.cpp commit in a tree of its own, the CPU, shared-library flavor the node dumper links
# (tools/ref/cb-dump.sh: libllama.so, libggml*.so; no CUDA, no card), for a model whose architecture mainline holds and no tree
# of ours does yet (Amazon Ergo: tools/ref/models/ergo.sh). The tree is never moved: an existing one at another commit is refused
# by name, since a moved tree changes the libllama md5 the oracle sets name.
#
#   BLOOMERY_REMOTE='~/repo/bloomery-<track>' tools/box.sh 'bash tools/ref/build-lcpp-commit.sh build <tree> <40-hex commit>'
#
# build <tree> <commit>: `git init` and `git fetch --depth 1 <upstream> <commit>` into <tree> when it is not there (upstream is
# https://github.com/ggml-org/llama.cpp; LCPP_UPSTREAM names another), the commit checked out detached and held against HEAD,
# then cmake (-DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF, Release, every other option at its
# default, so GGML_NATIVE stays on: the CPU's own kernels) and the targets llama-tokenize and llama-completion, which also build
# libllama and libggml. The build starts only while the timing lease is free (75 otherwise: a compile beside a sitting would
# tag its rows [cpu-busy]; the lease is probed, never taken), runs under `taskset -c 0-31 nice -n 19` with 16 jobs, and is
# bounded at 30 minutes (LCPP_BUILD_BOUND moves it). A tree that is already built at the commit is left as it is and the
# record below is printed again: the script is idempotent. Prints the commit, the build's wall, and the md5 of libllama.so and
# of both binaries: the `# build` line of a set dumped from this tree is `<commit, 9 digits>+libllama-<12 hex of that md5>`
# (tools/ref/cb-dump.sh cb_tree_build).
#
# Exit codes: 64 usage, 65 a tree at another commit or a fetch that did not give the commit, 66 no git or cmake, 75 the lease is held,
# 70 the lease cannot be tested, otherwise the failing step's own.
set -euo pipefail

HERE=$(cd "${BASH_SOURCE[0]%/*}" && pwd)
usage() {
  echo "usage: build-lcpp-commit.sh build <tree, an absolute path> <40-hex commit>" >&2
  exit 64
}
[ $# = 3 ] && [ "$1" = build ] || usage
TREE=$2
COMMIT=$3
case $TREE in /*) ;; *) usage ;; esac
case $COMMIT in
  *[!0-9a-f]* | '') usage ;;
esac
[ "${#COMMIT}" = 40 ] || usage
UPSTREAM=${LCPP_UPSTREAM:-https://github.com/ggml-org/llama.cpp}
BOUND=${LCPP_BUILD_BOUND:-1800}
case $BOUND in '' | *[!0-9]* | 0) echo "build-lcpp-commit.sh: LCPP_BUILD_BOUND is whole seconds above 0, got '$BOUND' (exit 64)" >&2; exit 64 ;; esac
for tool in git cmake; do
  command -v "$tool" > /dev/null || { echo "build-lcpp-commit.sh: no $tool on PATH (exit 66)" >&2; exit 66; }
done

# shellcheck source=tools/ref/lease.sh
source "$HERE/lease.sh"
lease_free || case $? in
  1) echo "build-lcpp-commit.sh: the timing lease is held (a sitting is running); start again after it (exit 75)" >&2; exit 75 ;;
  *) echo "build-lcpp-commit.sh: the timing lease cannot be tested (above); not starting (exit 70)" >&2; exit 70 ;;
esac

tgit() { git -c safe.directory='*' -C "$TREE" "$@"; }
if [ -d "$TREE/.git" ]; then
  have=$(tgit rev-parse HEAD)
  [ "$have" = "$COMMIT" ] || {
    echo "build-lcpp-commit.sh: $TREE is at $have, not $COMMIT: a moved tree changes the build every set of it names; use another tree or move it by hand knowing which sets came from it (exit 65)" >&2
    exit 65
  }
  echo "build-lcpp-commit: $TREE is at $COMMIT"
else
  [ ! -e "$TREE" ] || [ -z "$(ls -A "$TREE")" ] || { echo "build-lcpp-commit.sh: $TREE exists and is not a git tree (exit 65)" >&2; exit 65; }
  mkdir -p "$TREE"
  tgit init --quiet
  tgit fetch --quiet --depth 1 "$UPSTREAM" "$COMMIT"
  tgit checkout --quiet --detach FETCH_HEAD
  have=$(tgit rev-parse HEAD)
  [ "$have" = "$COMMIT" ] || { echo "build-lcpp-commit.sh: the fetch of $COMMIT gave $have (exit 65)" >&2; exit 65; }
  echo "build-lcpp-commit: fetched $COMMIT from $UPSTREAM"
fi
echo "build-lcpp-commit: HEAD $(tgit log -1 --format='%H %cI %s')"

t0=$(date +%s)
cmake -S "$TREE" -B "$TREE/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release > "$TREE.configure.log" 2>&1 || {
  tail -n 20 "$TREE.configure.log" >&2
  echo "build-lcpp-commit.sh: cmake configure failed (the whole log: $TREE.configure.log)" >&2
  exit 1
}
echo "build-lcpp-commit: configured in $(($(date +%s) - t0)) s (log $TREE.configure.log)"
rc=0
bounded "$BOUND" taskset -c 0-31 nice -n 19 cmake --build "$TREE/build" --config Release -j 16 --target llama-tokenize llama-completion || rc=$?
echo "build-lcpp-commit: build rc $rc in $(($(date +%s) - t0)) s"
[ "$rc" = 0 ] || exit "$rc"
for f in build/bin/libllama.so build/bin/llama-tokenize build/bin/llama-completion; do
  [ -e "$TREE/$f" ] || { echo "build-lcpp-commit.sh: the build left no $TREE/$f (exit 1)" >&2; exit 1; }
done
lib=$(readlink -f "$TREE/build/bin/libllama.so")
md5sum "$lib" "$TREE/build/bin/llama-tokenize" "$TREE/build/bin/llama-completion"
sum=$(md5sum < "$lib")
echo "build-lcpp-commit: the sets' build is ${COMMIT:0:9}+libllama-${sum:0:12}"
