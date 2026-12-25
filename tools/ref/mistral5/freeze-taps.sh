#!/usr/bin/env bash
# Freeze a dump directory of tools/ref/mistral5/dump_taps.py as a tap set (refset::arch::mistral5::TapSet):
#
#   bash tools/ref/mistral5/freeze-taps.sh <dump dir> <set name> <model path>
#
# copies every <prompt>.safetensors and <prompt>.json of <dump dir> into $BLOOMERY_DATA/<set name> (default /root/bloomery-data)
# and writes its MANIFEST.tsv: `# model` (<model path>, the folder the dump ran), `# arch mistral5`, `# build` (dump_taps- and the
# first 12 hex digits of the dumper's sha256, read from the first JSON's `source_sha256`), `# path` (the JSON's path: streams,
# acts, mutate), one `file<TAB><name><TAB><sha256>` row a file, then `# complete`. The JSONs of one set must name one dumper and
# one path. A set already there is refused (exit 65): a set is frozen once, and a new dump is a new set name or a removal by hand.
#
# Exit codes: 64 usage, 65 a set already there or a dump with no prompt, 66 JSONs that disagree.
set -euo pipefail
if [ $# != 3 ]; then
  echo "freeze-taps.sh: usage: bash tools/ref/mistral5/freeze-taps.sh <dump dir> <set name> <model path>" >&2
  exit 64
fi
src=$1 set=$2 model=$3
dst="${BLOOMERY_DATA:-/root/bloomery-data}/$set"
if [ -e "$dst" ]; then
  echo "freeze-taps.sh: $dst is there: a set is frozen once (exit 65)" >&2
  exit 65
fi
shopt -s nullglob
jsons=("$src"/*.json)
if [ ${#jsons[@]} = 0 ]; then
  echo "freeze-taps.sh: $src holds no <prompt>.json (exit 65)" >&2
  exit 65
fi
meta=$(python3 - "${jsons[@]}" <<'PY'
import json, sys
seen = set()
for f in sys.argv[1:]:
    j = json.load(open(f))
    p = j["path"]
    seen.add((j["source_sha256"][:12], f"streams={p['streams']} acts={p['acts']} mid={p['mid']}{' weights=' + p['weights'] if p.get('weights', 'stored') != 'stored' else ''} mutate={p.get('mutate') or '-'}"))
if len(seen) != 1:
    sys.stderr.write(f"freeze-taps.sh: the JSONs name {len(seen)} dumpers or paths: {sorted(seen)}\n")
    sys.exit(66)
sha, path = seen.pop()
print(f"dump_taps-{sha}\t{path}")
PY
)
build=${meta%%$'\t'*}
path=${meta#*$'\t'}
tmp="$dst.partial.$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
{
  printf '# model\t%s\n# arch\tmistral5\n# build\t%s\n# path\t%s\n' "$model" "$build" "$path"
  for j in "${jsons[@]}"; do
    base=$(basename "$j" .json)
    for f in "$src/$base.json" "$src/$base.safetensors"; do
      cp "$f" "$tmp/"
      printf 'file\t%s\t%s\n' "$(basename "$f")" "$(sha256sum "$f" | cut -d' ' -f1)"
    done
  done
  printf '# complete\n'
} > "$tmp/MANIFEST.tsv"
mv "$tmp" "$dst"
trap - EXIT
echo "freeze-taps.sh: $dst: $(grep -c '^file' "$dst/MANIFEST.tsv") files, $build, $path"
