#!/usr/bin/env bash
# FAIL-first of `draft::draft_source` on a checkpoint folder: one next-token tensor renamed, `generate_mistral5` must refuse
# by name before any model byte loads. The folder is never touched: a temporary folder holds a rewritten copy of the
# smallest shard that carries a next-token tensor (its header with one `mtp_layers.0.*` key renamed, its data copied as it
# is) and symlinks to the other shards and the params, and the run is `BLOOMERY_DRAFT=mtp generate_mistral5 -m <that folder>`.
#
#   bash tools/ref/mistral5/draft-rename-probe.sh <checkpoint folder>
#
# Exit codes: 0 the run was refused and its error names the renamed tensor; 1 the run was not refused, or was refused without
# naming it; 64 usage; 66 no generate_mistral5 binary or no next-token tensor in the folder.
set -euo pipefail
if [ $# != 1 ]; then
  echo "draft-rename-probe.sh: usage: bash tools/ref/mistral5/draft-rename-probe.sh <checkpoint folder>" >&2
  exit 64
fi
model=$1
bin=target/release/generate_mistral5
if [ ! -x "$bin" ]; then
  echo "draft-rename-probe.sh: $bin is not built (exit 66)" >&2
  exit 66
fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/m5-draft-rename.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
renamed=$(python3 - "$model" "$tmp" <<'EOF'
import json, os, shutil, struct, sys

src, dst = sys.argv[1], sys.argv[2]
shards = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))


def header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return n, json.loads(f.read(n))


carrying = []
for f in shards:
    n, h = header(os.path.join(src, f))
    names = sorted(k for k in h if k.startswith("mtp_layers.0."))
    if names:
        carrying.append((os.path.getsize(os.path.join(src, f)), f, names[0]))
if not carrying:
    sys.exit(66)
_, shard, name = min(carrying)
new = name + ".renamed"
n, h = header(os.path.join(src, shard))
h[new] = h.pop(name)
blob = json.dumps(h, separators=(",", ":")).encode()
blob += b" " * (-len(blob) % 8)
with open(os.path.join(src, shard), "rb") as r, open(os.path.join(dst, shard), "wb") as w:
    w.write(struct.pack("<Q", len(blob)))
    w.write(blob)
    r.seek(8 + n)
    shutil.copyfileobj(r, w, 64 << 20)
for f in os.listdir(src):
    if f == shard or f.endswith(".index.json") or f in ("tekken.json",) or f.startswith("."):
        continue
    if f.endswith(".safetensors") or f == "params.json":
        os.symlink(os.path.join(src, f), os.path.join(dst, f))
print(new)
EOF
) || { echo "draft-rename-probe.sh: $model carries no next-token tensor (exit 66)" >&2; exit 66; }
echo "draft-rename-probe.sh: $renamed in the copy of its shard, $tmp"
set +e
out=$(BLOOMERY_DRAFT=mtp bash tools/gpu-gate.sh generate_mistral5 -m "$tmp" --placed --synthetic 8 -n 2 --ctx 256 2>&1)
rc=$?
set -e
echo "$out" | tail -5
if [ "$rc" = 0 ]; then
  echo "draft-rename-probe.sh: the run was not refused (rc 0)" >&2
  exit 1
fi
if ! grep -qF "$renamed" <<<"$out"; then
  echo "draft-rename-probe.sh: refused (rc $rc) without naming $renamed" >&2
  exit 1
fi
echo "draft-rename-probe.sh: refused by name, rc $rc: $renamed"
