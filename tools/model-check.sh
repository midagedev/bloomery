#!/bin/bash
# model-check.sh: runs TLC over the protocol models of proof/tla (docs/guarantees.md).
#
# The real models have to come out without an error, over all their states. Then each planted defect has to be refused by
# the property named beside it: a model that lets one pass says nothing about the code either.
#
# Needs Java 11 or later. TLC comes from its release, checked against the hash below; TLC_JAR names one already here.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
url=https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
sha=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
at=$here/target/tla
jar=${TLC_JAR:-$at/tla2tools-1.7.4.jar}
mkdir -p "$at"

sum() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
if [ ! -f "$jar" ]; then
  curl -sSfL --retry 3 -o "$jar.part" "$url"
  mv "$jar.part" "$jar"
fi
[ "$(sum "$jar")" = "$sha" ] || { echo "model-check: $jar is not TLC 1.7.4 ($sha)"; exit 1; }

# MODEL, its constants, and its invariants and temporal properties.
go_wait='ReadsItsSum HandoffStands InFlight CountersRest|HostEnds CardDrains'
lent_slots='NoLentRead AllBack FailureIsTold OnlyThen Seated PicksWhole DropWaits|CallEnds BackOrRefused'

# run NAME MODEL PROPERTIES CONSTANT=VALUE...: TLC's output goes to target/tla/NAME.out; its exit code is the function's.
run() {
  local name=$1 model=$2 properties=$3 it
  shift 3
  local dir=$at/$name
  rm -rf "$dir"
  mkdir -p "$dir"
  cp "$here/proof/tla/$model.tla" "$dir/"
  {
    echo "SPECIFICATION Spec"
    for it in "$@"; do echo "CONSTANT ${it%%=*} = ${it#*=}"; done
    echo "INVARIANTS ${properties%%|*}"
    echo "PROPERTIES ${properties#*|}"
    echo "CHECK_DEADLOCK FALSE"
  } > "$dir/$model.cfg"
  (cd "$dir" && java -XX:+UseParallelGC -Xmx2g -cp "$jar" tlc2.TLC -workers 4 -metadir "$dir/states" "$model.tla") > "$at/$name.out" 2>&1
}

states() { sed -n 's/^\([0-9]*\) states generated, \([0-9]*\) distinct.*/\2 states/p' "$at/$1.out" | tail -1; }

failed=0
# holds NAME MODEL PROPERTIES CONSTANT=VALUE...
holds() {
  if run "$@" && grep -q '^Model checking completed. No error has been found.' "$at/$1.out"; then
    echo "holds    $1: $(states "$1")"
  else
    echo "FAILED   $1: see $at/$1.out"
    grep -m3 '^Error' "$at/$1.out" || tail -5 "$at/$1.out"
    failed=1
  fi
}
# refused NAME PROPERTY MODEL PROPERTIES CONSTANT=VALUE...: only that property is checked, and it has to fail.
refused() {
  local name=$1 property=$2 model=$3 all=$4 only
  shift 4
  case " ${all%%|*} " in *" $property "*) only="$property|" ;; *) only="|$property" ;; esac
  if run "$name" "$model" "$only" "$@"; then
    echo "NOT SEEN $name: $property holds with the defect planted"
    failed=1
  elif grep -qE "^Error: (Invariant $property is violated|Temporal properties were violated)" "$at/$name.out"; then
    echo "refused  $name: $property"
  else
    echo "FAILED   $name: TLC stopped for another reason, see $at/$name.out"
    failed=1
  fi
}

holds go-wait-step GoWait "$go_wait" Layers=48 Rows=1 'Defect="none"'
holds go-wait-pair GoWait "$go_wait" Layers=12 Rows=2 'Defect="none"'
refused go-wait.keeps-waits CardDrains GoWait "$go_wait" Layers=3 Rows=2 'Defect="keeps-waits"'
refused go-wait.no-deadline HostEnds GoWait "$go_wait" Layers=3 Rows=2 'Defect="no-deadline"'
refused go-wait.signals-twice ReadsItsSum GoWait "$go_wait" Layers=3 Rows=2 'Defect="signals-twice"'
refused go-wait.skips-wait HandoffStands GoWait "$go_wait" Layers=3 Rows=1 'Defect="skips-wait"'
refused go-wait.skips-wait InFlight GoWait "$go_wait" Layers=3 Rows=1 'Defect="skips-wait"'
refused go-wait.counter-left CountersRest GoWait "$go_wait" Layers=3 Rows=1 'Defect="signals-twice"'

holds lent-slots LentSlots "$lent_slots" 'Slots={1,2,3}' Units=2 'Defect="none"' Early=TRUE
holds lent-slots.as-it-was LentSlots "$lent_slots" 'Slots={1,2}' Units=2 'Defect="none"' Early=FALSE
# What the early token is for: TLC finds it out with the copies on their way, and never in the order before.
refused lent-slots.token-leaves TokenWaits LentSlots 'TokenWaits|CallEnds' 'Slots={1,2}' Units=2 'Defect="none"' Early=TRUE
holds lent-slots.token-waited LentSlots 'TokenWaits|CallEnds' 'Slots={1,2}' Units=2 'Defect="none"' Early=FALSE
for it in open-settles:AllBack reads-lent:NoLentRead no-settle:NoLentRead drops-record:NoLentRead back-early:AllBack reset-forgives:AllBack \
  copy-unseen:FailureIsTold cancel-keeps:OnlyThen stop-unseen:BackOrRefused never-lands:CallEnds \
  pick-at-once:PicksWhole pick-forgotten:Seated pick-by-its-own:Seated no-settle:PicksWhole drops-early:DropWaits; do
  refused "lent-slots.${it%%:*}.${it#*:}" "${it#*:}" LentSlots "$lent_slots" 'Slots={1,2}' Units=2 "Defect=\"${it%%:*}\"" Early=TRUE
done
exit $failed
