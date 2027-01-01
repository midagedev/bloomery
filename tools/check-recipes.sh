#!/usr/bin/env bash
# Fast justfile sanity check (<0.2s, grep + just syntax check only).
# Catches swallowed exit codes (`||` after cargo test / gate.sh), bare cargo test
# inside box.sh, raw GPU gate lock usage, and a `smoke` recipe whose gate the fixture
# tier cannot run (see smoke_tier_guard). `--self-test` runs the guard alone on crafted justfiles.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
JF="$HERE/justfile"

# The body of recipe $2 in justfile $1: its indented lines, up to the next line that starts in column 0.
recipe_body() {
  awk -v r="$2" '
    body && /^[[:space:]]/ { print; next }
    body && /^$/ { next }
    { body = 0 }
    $0 !~ /^[[:space:]]/ && $0 ~ ("^" r "([[:space:]]|:)") && $0 ~ /:/ { body = 1 }
  ' "$1"
}

# The fixture tier's runnable-gate guard. `just smoke` is the contract's one fast GPU check (AGENTS.md), and it is one line,
# `BLOOMERY_TIER=fixture just <gate>`. Under that tier tools/ref/ref-paths.sh resolves the gate's model through the family's row
# of tools/fixture-dirs.tsv: a directory is a fixture the gate opens; `self` leaves the profile's real file, which the gate fence
# (Tier::check_file) refuses ("has no bloomery.fixture.version key"); no row is exit 66; and a recipe that opens with
# tools/ref/real-only.sh exits 66. Each of those ends `just smoke` before any card work, so each is named here instead.
# Arguments: the justfile, tools/fixture-dirs.tsv, tools/ref/ref-paths.sh (whose default profile a recipe with no
# BLOOMERY_MODEL takes), tools/ref/models (one <profile>.sh each).
smoke_tier_guard() {
  local jf=$1 table=$2 refpaths=$3 models=$4
  local body one line envs gate arch row a d default=
  local shape='^[[:space:]]*((BLOOMERY_[A-Z_]+=[^[:space:]]+[[:space:]]+)*)just[[:space:]]+([a-z0-9][a-z0-9-]*)[[:space:]]*$'
  local env_word='(^|[[:space:]])BLOOMERY_MODEL=([A-Za-z0-9_]+)([[:space:]]|$)'
  local model_word='BLOOMERY_MODEL=([A-Za-z0-9_]+)'
  local default_line='^: "\$\{BLOOMERY_MODEL:=\$\{BLOOMERY_REF_MODEL_PROFILE:-([A-Za-z0-9_]+)\}\}"$'
  body=$(recipe_body "$jf" smoke)
  one=
  while IFS= read -r line; do
    case $line in *[![:space:]]*) one=${one:+$one$'\n'}$line ;; esac
  done <<<"$body"
  if [ -z "$one" ] || [[ $one == *$'\n'* ]] || ! [[ $one =~ $shape ]]; then
    echo "check-recipes: the \`smoke\` recipe is not the one line \`BLOOMERY_TIER=fixture just <gate>\` this guard reads: $one" >&2
    return 1
  fi
  envs=${BASH_REMATCH[1]}
  gate=${BASH_REMATCH[3]}
  case " $envs" in
    *" BLOOMERY_TIER=fixture "*) ;;
    *) echo "check-recipes: \`smoke\` runs \`just $gate\` without BLOOMERY_TIER=fixture: the contract's smoke is a fixture-tier run" >&2; return 1 ;;
  esac
  body=$(recipe_body "$jf" "$gate")
  if [ -z "$body" ]; then
    echo "check-recipes: \`smoke\` runs \`just $gate\`, which the justfile does not define" >&2
    return 1
  fi
  if [[ $body == *real-only.sh* ]]; then
    echo "check-recipes: \`smoke\` runs \`just $gate\` at the fixture tier, but that recipe opens with tools/ref/real-only.sh, which exits 66 there" >&2
    return 1
  fi
  if [[ " $envs" =~ $env_word ]]; then
    arch=${BASH_REMATCH[2]}
  elif [[ $body =~ $model_word ]]; then
    arch=${BASH_REMATCH[1]}
  else
    while IFS= read -r line; do
      if [[ $line =~ $default_line ]]; then default=${BASH_REMATCH[1]}; break; fi
    done < "$refpaths"
    if [ -z "$default" ]; then
      echo "check-recipes: $refpaths has no default-profile line for the guard to read" >&2
      return 1
    fi
    arch=$default
  fi
  if [ ! -f "$models/$arch.sh" ]; then
    echo "check-recipes: \`smoke\` runs \`just $gate\` on the profile '$arch', which has no $models/$arch.sh" >&2
    return 1
  fi
  row=none
  while IFS=$'\t' read -r a d _; do
    case $a in '#'*|'') continue ;; esac
    if [ "$a" = "$arch" ]; then row=$d; break; fi
  done < "$table"
  case $row in
    self)
      echo "check-recipes: \`smoke\` runs \`just $gate\` at the fixture tier on '$arch', whose row in tools/fixture-dirs.tsv is \`self\`: the gate opens the real file and the gate fence refuses it" >&2
      return 1 ;;
    none)
      echo "check-recipes: \`smoke\` runs \`just $gate\` at the fixture tier on '$arch', which has no row in tools/fixture-dirs.tsv: ref-paths.sh ends it with exit 66" >&2
      return 1 ;;
  esac
  return 0
}

# The guard against crafted inputs: one accepted shape and each refusal it names. A mutant that stops reading a row, the recipe's
# body or the tier fails the matching case.
smoke_guard_self_test() {
  local d rc=0
  d=$(mktemp -d "${TMPDIR:-/tmp}/check-recipes.XXXXXX")
  mkdir -p "$d/models"
  printf '%s\n' ': "${BLOOMERY_MODEL:=${BLOOMERY_REF_MODEL_PROFILE:-famdefault}}"' > "$d/ref-paths.sh"
  : > "$d/models/famgood.sh"; : > "$d/models/famself.sh"; : > "$d/models/famdefault.sh"; : > "$d/models/famnorow.sh"
  printf '# arch<TAB>dir\nfamgood\tgooddir\nfamself\tself\nfamdefault\tself\n' > "$d/table.tsv"
  want() { # name, expected rc, smoke body, recipe body
    local name=$1 exp=$2 smoke=$3 recipe=$4 got=0
    printf '# head\nsmoke:\n    %s\n\n# the gate\ngate-x *ARGS:\n    %s\n\ngate-y:\n    echo y\n' "$smoke" "$recipe" > "$d/justfile"
    smoke_tier_guard "$d/justfile" "$d/table.tsv" "$d/ref-paths.sh" "$d/models" 2> "$d/err" || got=$?
    if [ "$got" != "$exp" ]; then
      echo "check-recipes: self-test '$name': rc $got, expected $exp: $(cat "$d/err")" >&2
      rc=1
    fi
  }
  want 'a fixture row passes' 0 'BLOOMERY_TIER=fixture just gate-x' "BLOOMERY_MODEL=famgood ./tools/box.sh 'run'"
  want 'a self row is refused' 1 'BLOOMERY_TIER=fixture just gate-x' "BLOOMERY_MODEL=famself ./tools/box.sh 'run'"
  want 'no BLOOMERY_MODEL takes the default profile, here self' 1 'BLOOMERY_TIER=fixture just gate-x' "./tools/box.sh 'run'"
  want 'a profile with no row is refused' 1 'BLOOMERY_TIER=fixture just gate-x' "BLOOMERY_MODEL=famnorow ./tools/box.sh 'run'"
  want 'a profile with no file is refused' 1 'BLOOMERY_TIER=fixture just gate-x' "BLOOMERY_MODEL=famnofile ./tools/box.sh 'run'"
  want 'a real-only recipe is refused' 1 'BLOOMERY_TIER=fixture just gate-x' "BLOOMERY_MODEL=famgood ./tools/box.sh 'bash tools/ref/real-only.sh gate-x && run'"
  want 'a caller BLOOMERY_MODEL wins over the recipe' 0 'BLOOMERY_TIER=fixture BLOOMERY_MODEL=famgood just gate-x' "BLOOMERY_MODEL=famself ./tools/box.sh 'run'"
  want 'a smoke with no tier is refused' 1 'just gate-x' "BLOOMERY_MODEL=famgood ./tools/box.sh 'run'"
  want 'the real tier is refused' 1 'BLOOMERY_TIER=real just gate-x' "BLOOMERY_MODEL=famgood ./tools/box.sh 'run'"
  want 'a gate the justfile lacks is refused' 1 'BLOOMERY_TIER=fixture just gate-z' "BLOOMERY_MODEL=famgood ./tools/box.sh 'run'"
  want 'a smoke of two lines is refused' 1 'BLOOMERY_TIER=fixture just gate-x
    just gate-y' "BLOOMERY_MODEL=famgood ./tools/box.sh 'run'"
  rm -rf "$d"
  return $rc
}

if [ "${1:-}" = "--self-test" ]; then
  smoke_guard_self_test
  echo "check-recipes: self-test ok"
  exit 0
fi

bad=$(grep -nE '(cargo (oxide )?test|tools/gate\.sh).*\|\|' "$JF" || true)
if [ -n "$bad" ]; then
  echo "check-recipes: a test-running recipe line carries '||' — it swallows the exit code:" >&2
  echo "$bad" >&2
  exit 1
fi

raw=$(grep -nE "box\.sh '.*cargo (oxide )?test" "$JF" || true)
if [ -n "$raw" ]; then
  echo "check-recipes: bare 'cargo test' in a box recipe — route it through tools/gate.sh:" >&2
  echo "$raw" >&2
  exit 1
fi

lock=$(grep -nE '^[^#]*bloomery-gate\.lock' "$JF" || true)
if [ -n "$lock" ]; then
  echo "check-recipes: a recipe takes bloomery-gate.lock directly — use tools/gpu-gate.sh:" >&2
  echo "$lock" >&2
  exit 1
fi

smoke_guard_self_test
smoke_tier_guard "$JF" "$HERE/tools/fixture-dirs.tsv" "$HERE/tools/ref/ref-paths.sh" "$HERE/tools/ref/models"

# The one source rule only the device compiler knows, minutes into a box build.
python3 "$HERE/tools/check-device-index.py" --self-test > /dev/null
python3 "$HERE/tools/check-device-index.py" >&2

# The guards docs/guarantees.md names are all there.
"$HERE/tools/check-guarantees.sh" >&2

if command -v just > /dev/null 2>&1; then
  just --justfile "$JF" --summary > /dev/null
fi

echo "check-recipes: ok"
