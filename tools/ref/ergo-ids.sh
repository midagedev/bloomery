#!/usr/bin/env bash
# The token ids of the Amazon Ergo oracle prompts (tools/ref/data/ergo/<name>.txt -> <name>.ids), made by the tokenizer of the
# dump's own tree: mainline llama.cpp (tools/ref/models/ergo.sh LCPP, built by `just build-ergo-lcpp`) reading the cut's GGUF twin
# (the profile's GGUF_FIXTURE; the vocabulary is the real checkpoint's, one SentencePiece-style `llama` model with byte fallback and
# no BOS). The dumper never tokenizes (tools/ref/cb_dump.cpp reads the .ids files), so a tokenizer difference never reads as a
# kernel bug; the same ids are what bloomery-tokenize must give (round 10's id oracle, `check` below is its reference side).
#
#   BLOOMERY_REMOTE='~/repo/bloomery-<track>' BLOOMERY_BOX_READONLY=0 tools/box.sh 'bash tools/ref/ergo-ids.sh print <name|text file>'
#   ... 'bash tools/ref/ergo-ids.sh check [name ...]'
#
# print <name | /abs/file.txt>  one decimal id a line on stdout (nothing else on stdout), `llama-tokenize -m <GGUF> -f <text> --ids
#                               --no-escape --log-disable`: the text is taken literally, no final newline is added (a file ends
#                               without one: a newline would be an id). How a data file's .ids is made:
#                                 ... 'bash tools/ref/ergo-ids.sh print a' > tools/ref/data/ergo/a.ids
# check [name ...]              every named prompt (default: a b c d e) re-tokenized three ways (the plain call, with --no-bos, with
#                               --no-parse-special) must equal the committed .ids and each other; a difference exits 1 naming the
#                               prompt, the way and the first differing index. It also holds that no text ends in a newline.
#
# Exit codes: 64 usage, 66 no tree or no GGUF (need_tree's named line), 65 a tokenizer output that is not `[id, id, ...]`, 1 a
# check that failed. The only machine the script reads is the profile's (LCPP, the GGUF under the fixture root); no lease: the
# tokenizer reads the GGUF's header and vocabulary, never its tensors.
set -euo pipefail
export BLOOMERY_MODEL=ergo
# shellcheck source=tools/ref/ref-paths.sh
source "${BASH_SOURCE[0]%/*}/ref-paths.sh"
# shellcheck source=tools/ref/need-tree.sh
source "${BASH_SOURCE[0]%/*}/need-tree.sh"

HERE=$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)
DATA=$HERE/tools/ref/data/ergo
MODEL=${BLOOMERY_REF_GGUF_MODEL:-${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE}
TOK=$LCPP/build/bin/llama-tokenize

usage() {
  echo "usage: ergo-ids.sh print <name | /abs/file.txt>   |   ergo-ids.sh check [name ...]" >&2
  exit 64
}

# tok <text file> [extra llama-tokenize flags]: the ids, one a line.
tok() {
  local text=$1 out
  shift
  out=$(LD_LIBRARY_PATH="$LCPP/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$TOK" -m "$MODEL" -f "$text" --ids --no-escape --log-disable "$@") || {
    echo "ergo-ids.sh: $TOK failed on $text (exit $?)" >&2
    exit 65
  }
  case $out in
    '['*']') ;;
    *) echo "ergo-ids.sh: $TOK printed '${out:0:80}', not [id, id, ...] (exit 65)" >&2; exit 65 ;;
  esac
  out=${out#\[}
  out=${out%\]}
  printf '%s\n' "$out" | tr ',' '\n' | tr -d ' ' | grep -v '^$'
}

text_of() {
  case $1 in
    /*) printf '%s' "$1" ;;
    *) printf '%s/%s.txt' "$DATA" "$1" ;;
  esac
}

case ${1:-} in
  print)
    [ $# = 2 ] || usage
    need_tree ergo-ids.sh LCPP "$TOK" "the tree is built out of tree first: just build-ergo-lcpp"
    need_tree ergo-ids.sh MODEL "$MODEL" "the cut's GGUF twin is written first: just cut-ergo-gguf"
    t=$(text_of "$2")
    [ -f "$t" ] || { echo "ergo-ids.sh: no text file $t (exit 66)" >&2; exit 66; }
    tok "$t"
    ;;
  check)
    shift
    need_tree ergo-ids.sh LCPP "$TOK" "the tree is built out of tree first: just build-ergo-lcpp"
    need_tree ergo-ids.sh MODEL "$MODEL" "the cut's GGUF twin is written first: just cut-ergo-gguf"
    names=("$@")
    [ ${#names[@]} -gt 0 ] || names=(a b c d e)
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/ergo-ids.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    fails=0
    for n in "${names[@]}"; do
      t=$(text_of "$n")
      want=$DATA/$n.ids
      [ -f "$t" ] || { echo "FAIL $n: no text file $t"; fails=$((fails + 1)); continue; }
      [ -f "$want" ] || { echo "FAIL $n: no ids file $want"; fails=$((fails + 1)); continue; }
      if [ "$(tail -c 1 "$t" | od -An -c | tr -d ' ')" = '\n' ]; then
        echo "FAIL $n: $t ends in a newline (an id the prompt does not mean)"
        fails=$((fails + 1))
        continue
      fi
      tok "$t" > "$tmp/plain"
      tok "$t" --no-bos > "$tmp/nobos"
      tok "$t" --no-parse-special > "$tmp/nospecial"
      ok=1
      for way in plain nobos nospecial; do
        if ! cmp -s "$tmp/$way" "$want"; then
          i=$({ cmp "$tmp/$way" "$want" 2>&1 || true; } | awk '/differ: byte/ { print $5 }' | tr -d ',')
          echo "FAIL $n: the $way ids differ from $want (first difference near byte ${i:-eof}; $(wc -l < "$tmp/$way" | tr -d ' ') ids, committed $(wc -l < "$want" | tr -d ' '))"
          ok=0
        fi
      done
      if [ "$ok" = 1 ]; then
        echo "ok   $n: $(wc -l < "$want" | tr -d ' ') ids, three ways equal the committed file"
      else
        fails=$((fails + 1))
      fi
    done
    echo "ergo-ids: $([ "$fails" = 0 ] && echo ok || echo FAIL) (${#names[@]} prompts, $fails failed)"
    [ "$fails" = 0 ]
    ;;
  *) usage ;;
esac
