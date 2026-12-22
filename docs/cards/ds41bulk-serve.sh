#!/bin/bash
# The ds41bulk-serve sitting, inside tools/ref/lease-hold.sh: $1 = the server, $2 = the GGUF's first shard, $3 = the log directory. Stops only the pids it started.
# The host's room is given, so the arms do not depend on what is free: paged = the plan that leaves 17 GB of experts on the disk and runs the residency machine, full = the one that
# holds every expert and has no room left for the machine's pool, so runs without it; flat = paged with the
# K/V planned at the whole 32,768 positions, which the lever needs; bulk = flat with the lever; new = full on the server NEW
# names (docs/cards/poolroom.card). ARMS names the arms of a sitting in order, the second round runs them backwards.
B=$1 M=$2 O=$3; mkdir -p "$O"
one() { # arm round
  local L=$O/$1-r$2.log p t0=$SECONDS
  local e=(); case $1 in paged) e=(BLOOMERY_HOST_ROOM=232948383744) ;; full | new) e=(BLOOMERY_HOST_ROOM=238715871232) ;; flat) e=(BLOOMERY_HOST_ROOM=232948383744 BLOOMERY_KV_FLOOR=off) ;; bulk) e=(BLOOMERY_HOST_ROOM=232948383744 BLOOMERY_KV_FLOOR=off BLOOMERY_PREFILL_BULK=16384) ;; esac
  local c=(); case $1 in flat | bulk) c=(--ctx-size 32768) ;; esac
  local b=$B; [ "$1" = new ] && b=${NEW:?the server of the arm new}
  env "${e[@]}" "$b" -m "$M" "${c[@]}" --port 18915 > "$L" 2>&1 & p=$!
  for _ in $(seq 360); do curl -sf -m 2 http://127.0.0.1:18915/health > /dev/null && break; kill -0 $p 2>/dev/null || { echo "AB $1 r$2 no server"; tail -4 "$L"; return 1; }; sleep 0.5; done
  echo "AB $1 r$2 ready in $((SECONDS - t0)) s, card free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
  python3 -I - "$1" "$2" <<'PY'
import json,re,sys,urllib.request
ids=[int(x) for x in re.findall(r"\d+",open("/root/bloomery-data/deepseek41/corpus-prose.ids").read())]
def psi(k): return open("/proc/pressure/"+k).readline().split()[1]
at=0
for n in (3000,2100,4096,16384):
    p=ids[at:at+n]; at+=n
    b=json.dumps({"prompt":p,"n_predict":64,"temperature":0,"ignore_eos":True,"cache_prompt":False}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18915/completion",b,{"Content-Type":"application/json"}),timeout=200)); t=r["timings"]
    print(f"AB {sys.argv[1]} r{sys.argv[2]} n={t['prompt_n']}{' warm-up' if at==3000 else ''} pp {t['prompt_per_second']:.1f} tg {t['predicted_per_second']:.2f} io {psi('io')} cpu {psi('cpu')} | {r['content'][:40]!r}",flush=True)
PY
  kill $p; wait $p 2>/dev/null
}
read -ra arms <<< "${ARMS:-flat bulk}"
for a in "${arms[@]}"; do one "$a" 1 || exit 1; done
for ((i = ${#arms[@]} - 1; i >= 0; i--)); do one "${arms[i]}" 2 || exit 1; done
