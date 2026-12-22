#!/usr/bin/env bash
# shellcheck shell=bash
# The machine-wide lease and what the runners under it share. Sourced, never executed: it defines
# functions and variables and exports nothing, and nothing here may exit or fail at top level
# (most runners run under `set -e`). The one execution is its own `--self-test`, the last block,
# which a sourcing runner never enters.
#
#   source "${BASH_SOURCE[0]%/*}/lease.sh"
#   WITNESS=(head loadavg pressure-io lock-holder model)   # this runner's witness fields, in order
#   lease_take                                              # check the card, wait up to 30 min, or exit
#   witness pre; <the measured run>; witness post
#
# What it owns, so that the runners cannot drift apart:
#   the lease's take: its descriptor (9), the 30-minute wait, exit 75 when the wait runs out;
#   the take's timing-card check (lease_gate_idle, then lease_gpu_idle): the machine lock excludes lease
#   runners only, so a gate that started before the lease (its card lock held, its server perhaps still
#   loading and invisible to nvidia-smi) and a compute process that started before it are waited out —
#   the lease held — or the run ends at 75; an nvidia-smi that cannot read the card ends it at 69, a gate
#   lock that cannot be tested at 70;
#   the read side, from tools/ref/lease-probe.sh, which this file sources first: the lease's file
#   (LEASE_LOCK), its probe (lease_free, a shared lock), the holds (/root/bloomery-<owner>-hold),
#   tools/box.sh's guard (lease_guard) and naming the lease's holder to a waiter (lease_holders);
#   which process on a card is the runner's own (lease_pid_is_ours): the one rule the card guards
#   share, so a load group's engine between its arms is not read as a co-tenant;
#   the bound on every process a runner starts under the lease (lease_bounded) and on the wait for a reader of a
#   FIFO the runner made (lease_reader_wait);
#   the card every lease needs (tools/ref/card.py, at lease_take below): no card, no lease;
#   the lease's trace (lease_trace_take, lease_trace_let_go): who took the lease and when it was free;
#   the witness block: its four header forms and every field a runner can list, each spelled once;
#   the CPU-contention guard between arms (guard_cpu), the CPU side of timing-card.sh's guard_other;
#   the two arm helpers the depth and A/B runners share: the LCG prompt of a depth and the
#   bloomery-decode binary of a tree.
# Which card is timed, and the card's own witness lines, stay in timing-card.sh (the `card` field).
#
# The codes it ends a runner with or returns of its own (a started command's status passes through unchanged):
#   64   a refused value or use (a bound, a handle, a lease taken inside lease-hold.sh, a lease file override on the box)
#   66   the tree of this file, and so its card, is not found
#   69   nvidia-smi cannot be read, so the timing card's emptiness is unknown
#   70   a failure of the runner's own: a capture directory, a cleanup that failed or had no budget, a gate lock
#        that cannot be tested (lease_gate_idle)
#   74   a FIFO that never paired: lease_reader_wait stopped a reader whose writer never opened it (lease_filter returns
#        it unless the command failed first); gate-bound.sh's bounded returns it when it gave up opening the write end
#   75   contention: the lease, the timing card's gate lock or the card did not come free within its wait
#   a card refusal ends the runner with tools/ref/card.py's code (it lists them; never 75)
#
# Witness fields. `witness <tag>` prints the runner's WITNESS list in order; the first entry is a
# header form, and `indent` makes every field after it start with four spaces. A field that reads a
# runner variable names it in brackets; the runner sets that variable before its first witness.
#   head            --- witness <tag> <utc> ---
#   head-open       --- witness <tag> <utc>
#   head-epoch      --- witness <tag> <utc> epoch <seconds> ---
#   head-load       --- witness <tag> <utc> load=<1 5 15> io=<some avg10> gpu=<utilization per card>
#   card            the timing card's lines: timing-card.sh's witness_card; an apps line of a card
#                   this run times ends with ` [timing-card-busy]` when it lists a process; the `pre`
#                   block ends with the take's `card-empty` line
#   card-empty      the `pre` block only: what lease_take found on the timing card (the gate lock(s) free, no
#                   compute process, read when and by whom); empty for a run that times no card. `card` prints
#                   it too, so a runner lists one of the two
#   loadavg pressure-cpu pressure-io pressure-io-avg10
#   gpus            index, name, utilization and power of every card
#   gpu-apps        the compute processes on every card
#   stage0-gpus stage0-apps   measure.sh's two tables: every card with memory, the 3090's processes
#   lock-holder     this runner's pid, which holds the lease
#   model           the profile [MODEL_NAME]
#   busiest         the four busiest processes by CPU — a process that ignores the lease shows here only
#   threads         BLOOMERY_THREADS and BLOOMERY_SPIN as the run reads them; empty means the default
#   core core-mhz   the core the run is pinned to and its clock [CORE]
#   cpu cpu-mhz-range   the CPU model and the lowest and highest core clock
#   cpu-freq        every cpu's cpufreq scaling_cur_freq as MHz mean, min and max, and cpu0's governor:
#                   one awk over /sys, no process per core; a reading at the block's instant, not over
#                   the run (timing-card.sh's `card` field prints it too, so every GPU runner has it)
#   meminfo         page cache and free memory, kB
#   mem pgmajfault  available memory and page cache, and the major-fault count
#   read-sectors    sectors read from the model file's block device [MODEL]; the count is machine-wide,
#                   so under the lease the difference between two blocks is what the run paged in
#   table blockstat the engram table's mount and block device, and that device's completed read I/Os
#                   and sectors — the difference between two blocks is what the drive did [DIR SRC DEV STAT]
#   binary          the measured binary and its short sha256 [BIN BIN_SHA]
# The tree this file is in, resolved when it is sourced (a runner may change directory later): the
# root BLOOMERY_LEASE_CARD is relative to, and where card.py lives.
__lease_dir=${BASH_SOURCE[0]%/*}
[ "$__lease_dir" != "${BASH_SOURCE[0]}" ] || __lease_dir=.
LEASE_TREE=$(cd "$__lease_dir/../.." 2> /dev/null && pwd) || LEASE_TREE=
# The lease's file, its probe, the holds, box.sh's guard, lease_holders and now: lease-probe.sh.
# shellcheck source=tools/ref/lease-probe.sh
source "$__lease_dir/lease-probe.sh"
# run_bounded and lease_stop, the shared bounded-command cleanup: tools/gate-bound.sh.
# shellcheck source=tools/gate-bound.sh
source "$__lease_dir/../gate-bound.sh" || exit 70
unset __lease_dir

# The lease is descriptor 9 on LEASE_LOCK, held until the runner exits or calls lease_release — and
# by every process that inherited the descriptor, for as long as it lives: a child that outlives its
# runner is still heavy work beside the next sitting, so it keeps the lease and the next runner waits
# rather than records rows beside it. That wait is never anonymous: when the lease is busy the waiter
# names its holder at once (lease_holders), again once a minute, and again when the 30-minute wait
# runs out. A wait that runs out is contention, not a failed measurement: exit 75.
#
# No card, no lease. BLOOMERY_LEASE_CARD names the run's card, docs/cards/<slug>.card relative to
# this tree (tools/ref/card.py has the format and the exit codes). It reaches the box only through
# BLOOMERY_BOX_ENV: tools/box.sh does not carry it otherwise. card.py checks it before the lease file
# is opened and prints its path, sha256 and body as [lease] lines, so the log carries the card ahead
# of the run; a missing or refused card exits with card.py's code (card.py lists them; never 75).
# A runner that runs its arms in rounds sets ROUNDS before lease_take, and an ab or noninf card is checked at
# that count; with no ROUNDS, at BLOOMERY_AB_ROUNDS (the count of a caller that starts this runner
# once per arm, like tools/gpu-ab.py); else at the card's own `rounds`. ROUND_MINUTES, a runner's box
# minutes per round, prices a ruler or margin refusal.
# BLOOMERY_LEASE_LOCK names another lock file, for the Mac stub tests (tools/ref/card-tests/run.sh).
# The machine lease is bloomery-cpu.lock in the lock directory (lease-probe.sh's LOCK_DIR: /root, or
# BLOOMERY_LOCK_DIR in tools/box.sh's local mode). A run under any other file holds no machine lease, so
# where /root/bloomery-cpu.lock exists (the box) lease_take refuses the override (exit 64): a fake lock
# during a real sitting would contaminate it.
# A command that tools/ref/lease-hold.sh runs carries BLOOMERY_LEASE_HELD (that script's pid): a lease
# taken inside it would wait on the one already held and end as contention, so it exits 64 at once.
# The record beside the lock names the run's timing cards: TIMING_GPU, and in timing-card.sh's two-card
# mode TIMING_GPU2 after a comma. tools/gpu-gate.sh reads a two-card record as naming neither card, a
# doubt, and so refuses a gate forced onto either card and passes both by under `any`.
# LEASE_CARDS_RECORD says so to timing-card.sh, whose two-card precheck refuses a lease.sh without it.
LEASE_CARDS_RECORD=1
# A compute process on a card this run times voids the numbers: a gate that started before the
# lease (gpu-gate.sh refuses a new gate on the timing card only while the lease is held, so a
# pre-lease process is the hole), a hung one inside the gate runners' 900 s + 10 s bound.
# The take closes it in two looks, both with the lease held (a gate that reads it held yields, so
# nothing new starts while the take waits), the first before the second:
#   lease_gate_idle waits for the timing card's gate lock (tools/gpu-gate.sh's, named in lease-probe.sh)
#   to be free: a gate holds it for its binary's whole life and every child's, a server still loading
#   its host set included — which holds no CUDA context yet, so nvidia-smi lists nothing (2026-12-07,
#   the cache046 B0 sitting: the take read the card idle at 11:33:07Z, the first witness block of that
#   second listed a peer gate's `bloomery-serve` on it, and the sitting's server loaded short, `card
#   bytes phase=load verdict=past`). LEASE_GATE_WAIT s at most, 1800 (a gate's bound is 900 s, and a
#   quantize gate sets its own); still held at the end is contention (75), a lock that cannot be
#   tested ends the run (70).
#   lease_gpu_idle waits for any other compute process on the card — a non-gate one (a service,
#   a binary a gate did not start) or one of ours — polling every LEASE_GPU_POLL s and reprinting the
#   holder list every LEASE_GPU_REPORT s, for up to LEASE_GPU_WAIT s (inside which a hung gate ends);
#   still busy at the end is contention (75), and an nvidia-smi that is missing or fails is a card
#   whose emptiness cannot be read, so the run ends (69).
# Lock order. The lease holder waits for the gate lock holding the lease, and never holds a gate lock
# (its probe is a shared lock let go at once). A gate holding a gate lock never waits for the lease: it
# reads it (gpu-gate.sh, after its lock and again right before its binary starts) and lets the lock
# go when it is held. So no wait runs in a circle, and a gate that takes its lock before the lease is
# taken is the one the take waits out, a gate that reads the lease after it is the one that yields.
# A gate lock held by an ancestor of this runner (tools/ref/dump-draft.sh takes the 3090's lock, then
# the lease) is the run's own and is not waited for. Not BLOOMERY_* names — those are the binaries',
# refused by name when the levers registry does not know them; these are the lease's own, and its
# self-test scales its waits with them.
LEASE_GPU_WAIT=${LEASE_GPU_WAIT:-900}
LEASE_GPU_POLL=${LEASE_GPU_POLL:-15}
LEASE_GPU_REPORT=${LEASE_GPU_REPORT:-30}
LEASE_GATE_WAIT=${LEASE_GATE_WAIT:-1800}
LEASE_GATE_REPORT=${LEASE_GATE_REPORT:-30}
# What the take saw, for its `[lease] timing card empty` line and the witness's start block (`card-empty`): empty until a take
# of a run that times a card has finished both looks.
LEASE_CARD_EMPTY=''

# lease_pid_is_ours <pid>: 0 when <pid> is this runner's own process — the one rule the card guards
# share (lease_gpu_idle here, guard_other and guard_cards in timing-card.sh). A load group
# (tools/ref/load-groups.sh) keeps one engine process across a round's arms, resident on the card
# between them, so a guard must tell it from a co-tenant. Two proofs, either closes it: the process
# holds the lease's descriptor 9 — the same file, compared as device and inode, not by path, because
# a path can be recreated where an inode cannot — or it descends from the runner (LEASE_OWNER_PID,
# recorded at the take: $$ in a subshell stays the runner's, so a helper called from one compares
# against the runner). While this runner holds the lease's flock no other runner's process can hold
# that descriptor: an inherited descriptor keeps the lock, so a leftover of an earlier sitting blocks
# the take instead of reading as ours here. A pid whose /proc entry is gone or unreadable cannot be
# proven ours, so it is waited on as foreign; a pid that is not a number is named and waited on the
# same way. BLOOMERY_LEASE_PROC names another /proc tree, as it does for guard_cpu (the self-test,
# which runs where /proc does not exist).
lease_pid_is_ours() {
  local proc=${BLOOMERY_LEASE_PROC:-/proc} owner=${LEASE_OWNER_PID:-$$} ppid id mine seen=0
  case $1 in
    '' | *[!0-9]* | 0)
      echo "[lease] lease_pid_is_ours: a pid is a positive number, got '$1': it cannot be proven ours, so it counts as busy" >&2
      return 1
      ;;
  esac
  if mine=$(__lease_file_id "$proc/$owner/fd/9"); then
    if id=$(__lease_file_id "$proc/$1/fd/9"); then
      [ "$id" = "$mine" ] && return 0
    fi
  fi
  # The ppid walk, bounded as guard_cpu's is: a chain longer than this is not a process tree.
  ppid=$1
  while [ "$ppid" -gt 1 ] && [ "$seen" -lt 256 ]; do
    [ "$ppid" != "$owner" ] || return 0
    ppid=$(__lease_ppid "$proc" "$ppid") || return 1
    seen=$((seen + 1))
  done
  return 1
}
# __lease_file_id <path>: `<device>:<inode>` of the file the path names, following symlinks (a
# /proc fd entry). GNU stat and BSD stat spell it differently, and the self-test runs on both.
__lease_file_id() {
  local id
  id=$(stat -Lc '%d:%i' "$1" 2> /dev/null) || id=$(stat -L -f '%d:%i' "$1" 2> /dev/null) || return 1
  printf '%s' "$id"
}
# __lease_ppid <proc root> <pid>: the pid's ppid from its stat line, read past the comm (which can
# hold spaces and parens: everything through the last ')' is the pid and the comm). 1 when the line
# is gone or is not a stat line.
__lease_ppid() {
  local s
  [ -r "$1/$2/stat" ] || return 1
  read -r s < "$1/$2/stat" || return 1
  s=${s##*)}
  set -- $s
  case ${2:-} in
    '' | *[!0-9]*) return 1 ;;
  esac
  printf '%s' "$2"
}
# __lease_apps_split_own <rows> <pid field>: nvidia-smi compute-apps csv rows split by
# lease_pid_is_ours — the runner's own rows into LEASE_APPS_OWN, the rest (foreign, or a pid that
# cannot be proven ours) into LEASE_APPS_FOREIGN, each row unchanged. The pid field is 2 in
# guard_cards's gpu_uuid,pid,used_memory rows and 1 in the pid,used_memory rows.
__lease_apps_split_own() {
  local row pid
  LEASE_APPS_OWN='' LEASE_APPS_FOREIGN=''
  while IFS= read -r row; do
    [ -n "$row" ] || continue
    pid=$(printf '%s\n' "$row" | cut -d, -f"$2" | tr -d ' ')
    if lease_pid_is_ours "$pid"; then
      LEASE_APPS_OWN+="${LEASE_APPS_OWN:+$'\n'}$row"
    else
      LEASE_APPS_FOREIGN+="${LEASE_APPS_FOREIGN:+$'\n'}$row"
    fi
  done <<< "$1"
}
# __lease_apps_own_line <rows> <pid field> <where>: one line naming the runner's own process(es) a
# guard did not count, each pid once with its exe (one process spans both cards as one pid), so the
# log still shows what was on the card.
__lease_apps_own_line() {
  local row pid exe said='' list=''
  while IFS= read -r row; do
    [ -n "$row" ] || continue
    pid=$(printf '%s\n' "$row" | cut -d, -f"$2" | tr -d ' ')
    case ",$said," in
      *",$pid,"*) continue ;;
    esac
    said+="${said:+,}$pid"
    exe=$(readlink "/proc/$pid/exe" 2> /dev/null) || exe='?'
    list+="${list:+, }pid $pid (${exe:-?})"
  done <<< "$1"
  [ -n "$list" ] || return 0
  echo "[cards-own] $(now) the runner's own process(es) on $3, not counted: $list"
}

# __lease_gpu_holders <uuid> <compute-apps csv>: one line per process nvidia-smi listed — its pid,
# its exe and cwd, its age in seconds, its card memory — what a waiter, or the log of a run that
# ended beside the process, needs to name the co-tenant.
__lease_gpu_holders() {
  local row pid mem etime exe cwd
  while IFS= read -r row; do
    [ -n "$row" ] || continue
    pid=${row%%,*} mem=${row#*,}
    pid=${pid// /}
    etime=$(ps -o etimes= -p "$pid" 2> /dev/null | tr -d ' ') || true
    exe=$(readlink "/proc/$pid/exe" 2> /dev/null) || true
    cwd=$(readlink "/proc/$pid/cwd" 2> /dev/null) || true
    echo "[lease]   pid $pid etime=${etime:-?} s exe=${exe:-?} cwd=${cwd:-?} mem=${mem# }"
  done <<< "$2"
}

LEASE_GPU_SEEN=''
lease_gpu_idle() {
  local uuid waited reported pids v
  LEASE_GPU_SEEN=''
  [ -n "${TIMING_GPU:-}" ] || return 0
  for v in LEASE_GPU_WAIT LEASE_GPU_POLL LEASE_GPU_REPORT; do
    case ${!v} in
      '' | *[!0-9]* | 0)
        echo "[lease] $v is whole seconds above 0, got '${!v}'" >&2
        exit 64
        ;;
    esac
  done
  if ! command -v nvidia-smi > /dev/null 2>&1; then
    echo "[lease] nvidia-smi is not on PATH: the timing card's compute processes cannot be read, so no timed run starts beside them (exit 69)" >&2
    exit 69
  fi
  for uuid in $TIMING_GPU ${TIMING_GPU2:-}; do
    waited=0 reported=-1
    while :; do
      # Bounded (__witness_smi): a card off the bus can hang nvidia-smi, and this loop is inside
      # the lease.
      __witness_smi --query-compute-apps=pid,used_memory --format=csv,noheader -i "$uuid"
      if [ "$__witness_rc" != 0 ]; then
        echo "[lease] nvidia-smi on the timing card ($uuid) failed (rc $__witness_rc): its compute processes cannot be read, so no timed run starts beside them (exit 69)" >&2
        exit 69
      fi
      # The runner's own rows are not co-tenants (lease_pid_is_ours) — the rule the guards between
      # arms use; at the take no child of the runner exists yet, so this drops nothing here.
      __lease_apps_split_own "$__witness_out" 1
      [ -z "$LEASE_APPS_OWN" ] || __lease_apps_own_line "$LEASE_APPS_OWN" 1 'the timing card' >&2
      __witness_out=$LEASE_APPS_FOREIGN
      if [ -z "$__witness_out" ]; then
        if [ "$waited" = 0 ]; then
          echo "[lease] timing card idle: $uuid"
          LEASE_GPU_SEEN+="${LEASE_GPU_SEEN:+; }no compute process on $uuid"
        else
          echo "[lease] timing card idle after ${waited} s: $uuid"
          LEASE_GPU_SEEN+="${LEASE_GPU_SEEN:+; }no compute process on $uuid after ${waited} s"
        fi
        break
      fi
      if [ "$reported" -lt 0 ] || [ $((waited - reported)) -ge "$LEASE_GPU_REPORT" ]; then
        echo "[lease] compute process(es) on the timing card ($uuid); waiting up to ${LEASE_GPU_WAIT} s, the lease held while it waits:"
        __lease_gpu_holders "$uuid" "$__witness_out"
        reported=$waited
      fi
      if [ "$waited" -lt "$LEASE_GPU_WAIT" ]; then
        sleep "$LEASE_GPU_POLL"
        waited=$((waited + LEASE_GPU_POLL))
      else
        pids=$(printf '%s\n' "$__witness_out" | cut -d, -f1 | tr -d ' ' | tr '\n' ' ')
        echo "[lease] the timing card ($uuid) still runs compute process(es) after ${LEASE_GPU_WAIT} s (pid $pids): contention, the run ends (exit 75)" >&2
        if [ "$reported" != "$waited" ]; then
          __lease_gpu_holders "$uuid" "$__witness_out"
        fi
        exit 75
      fi
    done
  done
}
# lease_gate_locks: the gate lock file(s) of the card(s) this run times, one per line (a path may hold a space). In local mode
# (tools/box.sh's, BLOOMERY_BOX_CARD=local, or timing-card.sh's TIMING_LOCAL) one lock holds every card of the machine: the gate lock itself
# on the box, LOCAL_LOCK elsewhere, as tools/gpu-gate.sh takes it. Otherwise the 3090's lock for the 3090, the A6000's for the A6000, by the
# UUIDs tools/ref/cards.sh resolved for whoever sourced this file; a timing card neither names (or names that cannot be resolved) is a
# doubt, read as every card: all three locks.
lease_gate_locks() {
  local uuid f
  if [ "${BLOOMERY_BOX_CARD:-}" = local ] || [ -n "${TIMING_LOCAL:-}" ]; then
    if on_box; then printf '%s\n' "$GATE_LOCK"; else printf '%s\n' "$LOCAL_LOCK"; fi
    return 0
  fi
  for uuid in ${TIMING_GPU:-} ${TIMING_GPU2:-}; do
    if [ -n "${GPU_3090:-}" ] && [ "$uuid" = "$GPU_3090" ]; then
      printf '%s\n' "$GATE_LOCK"
    elif [ -n "${GPU_A6000:-}" ] && [ "$uuid" = "$GPU_A6000" ]; then
      printf '%s\n' "$A6000_LOCK"
    else
      printf '%s\n' "$GATE_LOCK" "$A6000_LOCK" "$LOCAL_LOCK"
    fi
  done | awk '!seen[$0]++'
}

# __lease_lock_ancestor <lock file>: 0, and the pid on stdout, when this shell or an ancestor of it has a descriptor on the file that
# carries the lock (/proc/<pid>/fdinfo, as lease_holders reads it): the run was started by the gate that holds it (a gate's binary
# inherits the descriptor), or took it itself (tools/ref/dump-draft.sh), and waiting for it would wait for itself. BLOOMERY_LEASE_PROC names
# another /proc tree, for the stub tests.
__lease_lock_ancestor() {
  python3 - "$1" "${BLOOMERY_LEASE_PROC:-/proc}" "$$" << 'PY'
import os
import sys

lock, proc, me = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    want = os.stat(lock)
except OSError:
    sys.exit(1)


def ppid(pid):
    try:
        with open(f'{proc}/{pid}/stat') as f:
            stat = f.read()
        return int(stat[stat.rindex(')') + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


pid, seen = me, 0
while pid > 1 and seen < 256:
    try:
        fds = os.listdir(f'{proc}/{pid}/fd')
    except OSError:
        fds = []
    for fd in fds:
        try:
            st = os.stat(f'{proc}/{pid}/fd/{fd}')
            with open(f'{proc}/{pid}/fdinfo/{fd}') as f:
                info = f.read()
        except OSError:
            continue
        if (st.st_dev, st.st_ino) == (want.st_dev, want.st_ino) and any(
                ln.startswith('lock:') and '->' not in ln for ln in info.split('\n')):
            print(pid)
            sys.exit(0)
    pid, seen = ppid(pid), seen + 1
sys.exit(1)
PY
}

# lease_gate_idle: the take's first look (the comment above LEASE_GPU_WAIT): waits, the lease held, until the gate lock of every card
# this run times is free, naming its holders at once and every LEASE_GATE_REPORT s, for up to LEASE_GATE_WAIT s (75 after). The probe
# is a shared lock taken and let go inside one `flock … true` — lease_free's rule, never an exclusive try, which a gate's own poll
# would read as a holder — and a gate that polls takes its lock for a few ms before it reads the lease, so the first look waits 1 s
# before it says anyone holds it. A lock file nobody ever opened is held by nobody. LEASE_GATE_SEEN says what it found.
LEASE_GATE_SEEN=''
lease_gate_idle() {
  local v f locks rc err first wait_s t0 waited anc
  LEASE_GATE_SEEN=''
  [ -n "${TIMING_GPU:-}" ] || return 0
  for v in LEASE_GATE_WAIT LEASE_GATE_REPORT; do
    case ${!v} in
      '' | *[!0-9]* | 0)
        echo "[lease] $v is whole seconds above 0, got '${!v}'" >&2
        exit 64
        ;;
    esac
  done
  locks=$(lease_gate_locks)
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    if [ ! -e "$f" ]; then
      LEASE_GATE_SEEN+="${LEASE_GATE_SEEN:+; }no gate lock file $f (no gate has run under this lock directory)"
      continue
    fi
    t0=$(date +%s) first=1 wait_s=1
    while :; do
      rc=0
      err=$(flock -s -w "$wait_s" -E 75 "$f" true 2>&1) || rc=$?
      case $rc in
        0) break ;;
        75) ;;
        *)
          echo "[lease] gate lock $f cannot be tested (flock rc $rc${err:+: ${err%%$'\n'*}}): a gate that may hold the timing card cannot be waited for, so no timed run starts (exit 70)" >&2
          exit 70
          ;;
      esac
      if anc=$(__lease_lock_ancestor "$f"); then
        echo "[lease] gate lock $f is held by pid $anc, this runner or an ancestor of it: that gate is the run's own, not waited for"
        LEASE_GATE_SEEN+="${LEASE_GATE_SEEN:+; }gate lock $f held by the run's own ancestor (pid $anc)"
        continue 2
      fi
      waited=$(($(date +%s) - t0))
      if [ "$waited" -ge "$LEASE_GATE_WAIT" ]; then
        {
          echo "[lease] gate lock $f is still held after ${waited} s (the bound, LEASE_GATE_WAIT=$LEASE_GATE_WAIT): contention, the run ends (exit 75); its holders:"
          lease_holders "$f"
        } >&2
        exit 75
      fi
      if [ "$first" = 1 ]; then
        echo "[lease] gate lock $f is held: a gate, or a server it started that has no CUDA context yet, runs on the timing card; waiting up to ${LEASE_GATE_WAIT} s, the lease held while it waits (a gate that reads it held lets its lock go). Its holders:"
        first=0 wait_s=$LEASE_GATE_REPORT
      else
        echo "[lease] still waiting for gate lock $f after ${waited} s; its holders:"
      fi
      lease_holders "$f"
      wait_s=$((LEASE_GATE_WAIT - waited))
      [ "$wait_s" -le "$LEASE_GATE_REPORT" ] || wait_s=$LEASE_GATE_REPORT
      [ "$wait_s" -ge 1 ] || wait_s=1
    done
    waited=$(($(date +%s) - t0))
    if [ "$first" = 1 ]; then
      echo "[lease] gate lock $f free"
      LEASE_GATE_SEEN+="${LEASE_GATE_SEEN:+; }gate lock $f free"
    else
      echo "[lease] gate lock $f free after ${waited} s"
      LEASE_GATE_SEEN+="${LEASE_GATE_SEEN:+; }gate lock $f free after ${waited} s"
    fi
  done <<< "$locks"
}
# The lease's trace: one line per event in a file that outlives every runner, so a sitting can be
# read back with its owner, card and pid. /var/log/netdata-lease-gate.log stays the timing source
# (take and free at 0.5-2 s); this file adds who. The file is BLOOMERY_LEASE_TRACE, else
# bloomery-sittings.log in the lock directory under the machine lease (/root/bloomery-sittings.log on the
# box); under any other lock file (the stub tests) no trace is written unless BLOOMERY_LEASE_TRACE names
# one. A line that cannot be written is one named `[lease] trace not written` line on stderr and the
# lease goes on, as the timing-card record does.
#   take    lease_take, once the lease is held: its id (<epoch>.<pid>), the runner, the owner (the
#           tree's directory), the queue job when BLOOMERY_Q_JOB is set, the timing card(s), the card file
#   free    when the lease file turns free: a detached waiter probes it every 0.5 s (never a blocking
#           shared flock, which would fail the next take's `flock -n` for the probe's ms), so a runner
#           that died with a child holding descriptor 9 is still paired; held_s runs from the take to
#           the probe
#   free ... by=next-take   written by the next take when the last take has no free: the waiter died,
#           or it had not probed yet when the lease was free for less than a probe interval between
#           two takes; held_s is an upper bound
#   let_go  tools/ref/lease-hold.sh's exit: its descriptor is closed, the lease may be held on by
#           what the command left running (still_held=1; `?` when the probe could not tell)
LEASE_TRACE_ID=
LEASE_TRACE_FILE=
# __lease_trace_file: the trace's path for this lease, or nothing.
__lease_trace_file() {
  if [ -n "${BLOOMERY_LEASE_TRACE:-}" ]; then
    printf '%s' "$BLOOMERY_LEASE_TRACE"
  elif [ "$LEASE_LOCK" = "$LOCK_DIR/bloomery-cpu.lock" ]; then
    printf '%s' "$LOCK_DIR/bloomery-sittings.log"
  fi
}
# __lease_trace_header: the lines that open a new trace file.
__lease_trace_header() {
  cat << 'EOF'
# The machine lease's trace (tools/ref/lease.sh). /var/log/netdata-lease-gate.log stays the timing source
# (take and free at 0.5-2 s); this file adds the owner, the card and the pid.
# <utc> take id=<epoch>.<pid> epoch=<s> pid=<runner pid> owner=<tree> [job=<queue job>] runner=<script> timing_gpu=<uuid[,uuid]|none> card_file=<card>
# <utc> free id=<id> epoch=<s> held_s=<s> by=waiter|next-take   (next-take: no waiter line came first, the waiter died or the lease was free for less than one 0.5 s probe; held_s is an upper bound)
# <utc> let_go id=<id> still_held=0|1|?   (tools/ref/lease-hold.sh exited; the lease may be held on by what it left running)
EOF
}
# __lease_trace_write <file> <lines>: the lines appended in one write; one named line on stderr and 1
# when the write fails.
__lease_trace_write() {
  local err
  if err=$({ printf '%s' "$2" >> "$1"; } 2>&1); then return 0; fi
  echo "[lease] trace not written: ${err##*: } ($1); the lease goes on" >&2
  return 1
}
# __lease_trace_waiter <lease file> <trace file> <id> <take epoch>: runs detached (lease_trace_take):
# probes the lease file every 0.5 s and, when it is free, appends the `free` line of <id>, unless the
# next take already closed it (a probe can miss a short gap between two runs of a sitting). It ends
# without a line on a lease file it cannot test 20 probes in a row: the next take pairs the line.
__lease_trace_waiter() {
  local rc bad=0 e
  while :; do
    rc=0
    flock -s -n -E 75 "$1" true 2> /dev/null || rc=$?
    case $rc in
      0) break ;;
      75) bad=0 ;;
      *)
        bad=$((bad + 1))
        [ "$bad" -lt 20 ] || return 1
        ;;
    esac
    sleep 0.5
  done
  e=$(date +%s)
  ! grep -q " free id=$3 " "$2" 2> /dev/null || return 0
  printf '%s free id=%s epoch=%s held_s=%s by=waiter\n' "$(now)" "$3" "$e" "$((e - $4))" >> "$2" 2> /dev/null
}
# lease_trace_take: the take's line, after the lease is held; the previous take's `free` first when it
# has none. Starts the waiter. Sets LEASE_TRACE_ID and LEASE_TRACE_FILE (empty when nothing was written).
lease_trace_take() {
  local f epoch id last lid lt payload line gpu
  LEASE_TRACE_ID='' LEASE_TRACE_FILE=''
  f=$(__lease_trace_file)
  [ -n "$f" ] || return 0
  epoch=$(date +%s)
  id=$epoch.$$
  gpu=${TIMING_GPU:-none}${TIMING_GPU2:+,$TIMING_GPU2}
  payload=''
  if [ -e "$f" ]; then
    last=$(grep -E '^[^#].* take id=' "$f" 2> /dev/null | tail -n 1) || true
    if [ -n "$last" ]; then
      lid=${last#* take id=}
      lid=${lid%% *}
      if ! grep -q " free id=$lid " "$f" 2> /dev/null; then
        lt=${lid%%.*}
        case $lt in '' | *[!0-9]*) lt=$epoch ;; esac
        payload="$(now) free id=$lid epoch=$epoch held_s=$((epoch - lt)) by=next-take"$'\n'
      fi
    fi
  else
    payload=$(__lease_trace_header)$'\n'
  fi
  line="$(now) take id=$id epoch=$epoch pid=$$ owner=${LEASE_TREE##*/}${BLOOMERY_Q_JOB:+ job=$BLOOMERY_Q_JOB} runner=${0##*/} timing_gpu=$gpu card_file=${BLOOMERY_LEASE_CARD:--}"
  __lease_trace_write "$f" "$payload${line:0:399}"$'\n' || return 0
  LEASE_TRACE_ID=$id LEASE_TRACE_FILE=$f
  if ! command -v setsid > /dev/null 2>&1; then
    echo "[lease] trace waiter not started: setsid is not on PATH, so the free line is left to the next take" >&2
    return 0
  fi
  # Detached: a subshell that exits at once, so no `wait` of the runner meets it; its own session; no
  # descriptor 9, or it would hold the lease it waits for; no stdin, stdout or stderr, or an ssh
  # session never ends; its directory is /, so it pins no track's directory while it waits.
  # Descriptor 9 is closed first, by the subshell itself: a `9>&-` on the command is applied after its
  # words are expanded, and the background child holds the lease through the $(declare -f …) fork in
  # between — on a loaded CI runner long enough for the next take or probe to find it held (#27).
  (exec 9>&-; setsid bash -c "$(declare -f now __lease_trace_waiter)"$'\n''cd / && __lease_trace_waiter "$@"' _ "$LEASE_LOCK" "$f" "$id" "$epoch" < /dev/null > /dev/null 2>&1 &)
}
# lease_trace_let_go <0|1|?>: lease-hold.sh's `let_go` line for the lease this process took.
lease_trace_let_go() {
  [ -n "$LEASE_TRACE_ID" ] || return 0
  __lease_trace_write "$LEASE_TRACE_FILE" "$(now) let_go id=$LEASE_TRACE_ID still_held=$1"$'\n' || true
}

lease_take() {
  if [ -n "${BLOOMERY_LEASE_HELD:-}" ]; then
    echo "[lease] refused: this run is inside tools/ref/lease-hold.sh (pid $BLOOMERY_LEASE_HELD), which holds the lease; a second lease would wait on it" >&2
    exit 64
  fi
  # A GPU runner (timing-card.sh sourced: it defines witness_card) must name its timing card, or the
  # record below would say `none` and let a forced gate share that card.
  if declare -F witness_card > /dev/null && [ -z "${TIMING_GPU:-}" ]; then
    echo "[lease] refused: a GPU timing runner (timing-card.sh sourced) with TIMING_GPU empty — the lease would record no timing card${TIMING_CARDS_WHY:+ ($TIMING_CARDS_WHY)}" >&2
    exit 64
  fi
  if [ "$LEASE_LOCK" != /root/bloomery-cpu.lock ] && on_box; then
    echo "[lease] refused: BLOOMERY_LEASE_LOCK=$LEASE_LOCK on the machine whose lease is /root/bloomery-cpu.lock: a run under another lock would share the box with a real sitting" >&2
    exit 64
  fi
  lease_card || exit $?
  [ "$LEASE_LOCK" = "$LOCK_DIR/bloomery-cpu.lock" ] ||
    echo "[lease] BLOOMERY_LEASE_LOCK=$LEASE_LOCK is not the machine lease: nothing measured under it is admissible"
  # The runner the card guards compare against (lease_pid_is_ours): recorded once, so a helper
  # called from a subshell still compares against the runner.
  LEASE_OWNER_PID=$$
  exec 9>"$LEASE_LOCK"
  if ! flock -n 9; then
    local waited=0
    echo "[lease] $LEASE_LOCK is held; waiting up to 30 min. Its holder:"
    lease_holders "$LEASE_LOCK"
    until flock -w 60 9; do
      waited=$((waited + 1))
      if [ "$waited" -ge 30 ]; then
        {
          echo "[lease] timed out after 30 min; the holder at the timeout:"
          lease_holders "$LEASE_LOCK"
        } >&2
        exit 75
      fi
      echo "[lease] still held after $waited min by:"
      lease_holders "$LEASE_LOCK"
    done
  fi
  # The two looks at the timing card (the comment above LEASE_GPU_WAIT), the lease held, the gate lock first: a gate's server that is
  # still loading is on the card and not in nvidia-smi's list. Then the sitting's start block says the card was empty.
  lease_gate_idle
  lease_gpu_idle
  LEASE_CARD_EMPTY=''
  if [ -n "${TIMING_GPU:-}" ]; then
    LEASE_CARD_EMPTY="${LEASE_GATE_SEEN}; ${LEASE_GPU_SEEN} (read $(now) by pid $$, the lease held)"
    echo "[lease] timing card empty: $LEASE_CARD_EMPTY"
  fi
  # The timing-card record tools/gpu-gate.sh reads while the lease is held: this runner and its card (both
  # cards in the two-card mode, the A6000 first), `none` for one that times no GPU.
  { printf 'pid=%s timing_gpu=%s\n' "$$" "${TIMING_GPU:-none}${TIMING_GPU2:+,$TIMING_GPU2}" > "$LEASE_LOCK.card.$$" && mv -f "$LEASE_LOCK.card.$$" "$LEASE_LOCK.card"; } ||
    echo "[lease] the timing-card record $LEASE_LOCK.card was not written: forced GPU gates refuse (75) while this lease is held" >&2
  lease_trace_take
  echo "[lease] held by pid $$ at $(now)"
  lease_netdata
}

# lease_bounded <seconds> <command…>: (with LEASE_BOUNDED_OUT=<file> set for the call, the command's stdout
# and stderr go to that file, stderr to LEASE_BOUNDED_ERR when that is set too, and the runner's own
# trap output stays on the runner's stdout) the command under `timeout --kill-after=G <seconds>`, its exit
# code returned. G is the inherited LEASE_STOP_GRACE (9 s at the root); run_bounded gives the
# command half that cleanup budget, leaving time for this shell to reap it before an enclosing KILL.
# Every process a runner starts under the lease goes through it (or bounded_bg, tools/gate-bound.sh):
# the lease stays held while any process that inherited descriptor 9 lives, so a hung child must end
# at a bound instead of holding the machine. A command cut off there prints `[bound]` on stderr: a
# child that hangs is a failed run, not a slow one. The command runs through run_bounded
# (tools/gate-bound.sh): a TERM, INT or HUP to the runner stops timeout and its process group through
# lease_stop, then the runner stops on that signal as it would have (by its own trap, if it set one),
# not at its next arm. Where
# lease_bounded runs in a subshell (`out=$(lease_bounded …)`, a pipeline), a signal to the runner's
# pid alone does not reach it: the runner ends and the command runs on to its bound, holding the
# lease. So a runner calls it in its own shell and takes the output from a file: lease_capture, or a
# LEASE_BOUNDED_OUT=$LEASE_OUT_FILE after lease_out_init, or $LEASE_OUT_FIFO for a filter that must see each
# line as it is printed. The command is an executable, not a shell
# function or an assignment: `lease_bounded "$LEASE_ARM_BOUND" env K=V "$BIN" …`. LEASE_ARM_BOUND is
# BLOOMERY_ARM_BOUND, default 900 s — the arm bound the depth, nsys and ncu runners read too; a
# runner whose children run longer names its own. A bound that is not a positive integer is refused
# (rc 64) before anything runs. LEASE_BOUNDED_PIDFILE, when set, records timeout's PID from its child
# before the executable starts, so callers need no asynchronous launch to publish the supervisor.
# shellcheck disable=SC2034 # read by the runners that source this file
LEASE_ARM_BOUND=${BLOOMERY_ARM_BOUND:-900}
lease_bounded() { bounded "$@"; }

# lease_out_init: a temp dir for the runner's own shell to capture a lease_bounded command's output in
# (LEASE_OUT_FILE, and LEASE_OUT_FIFO for a live filter; pass either as LEASE_BOUNDED_OUT), removed by lease_out_clean, which it adds to
# the runner's EXIT trap without replacing it (call it again after a later `trap … EXIT`). A handler that exits must call
# lease_out_clean itself first: the one appended after it would not run, so lease_out_init refuses such a handler (70).
# The directory is the capture's own: whatever a caller keeps in it (a stderr file for LEASE_BOUNDED_ERR) goes with it, and
# the cleanup returns 0, so it never changes the status of a runner that exits under set -e.
LEASE_OUT_DIR='' LEASE_OUT_FILE='' LEASE_OUT_FIFO='' LEASE_OUT=''
lease_out_clean() {
  [ -z "$LEASE_OUT_DIR" ] || rm -rf -- "$LEASE_OUT_DIR" || :
  return 0
}
lease_out_init() {
  local cur exit_trap fresh=''
  if [ -z "$LEASE_OUT_DIR" ]; then
    LEASE_OUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/lease-out.XXXXXX") || return 70
    LEASE_OUT_FILE=$LEASE_OUT_DIR/out LEASE_OUT_FIFO=$LEASE_OUT_DIR/fifo
    mkfifo "$LEASE_OUT_FIFO" || return 70
    fresh=1
  fi
  trap -p EXIT > "$LEASE_OUT_FILE"
  cur=$(< "$LEASE_OUT_FILE")
  case $cur in
    *lease_out_clean*) ;;
    *exit*)
      # The cleanup is appended after the runner's EXIT handler, so a handler that exits first would skip it: refused by
      # name, never a directory left behind. A handler that calls lease_out_clean itself before its exit may exit.
      echo "[bound] lease_out_init: the runner's EXIT handler exits, so the capture directory's cleanup appended after it would never run: call lease_out_clean in the handler before its exit" >&2
      if [ -n "$fresh" ]; then
        lease_out_clean
        LEASE_OUT_DIR='' LEASE_OUT_FILE='' LEASE_OUT_FIFO=''
      fi
      return 70
      ;;
    *)
      eval "exit_trap=(${cur#trap -- })"
      # shellcheck disable=SC2064 # the runner's trap text now, to run again at exit
      trap "${exit_trap[0]:+${exit_trap[0]}$'\n'}lease_out_clean" EXIT
      ;;
  esac
}

# lease_capture <seconds> <command…>: lease_bounded with stdout and stderr in LEASE_OUT (as `$(…) 2>&1`
# gives them, the last newlines cut), its rc returned. Call it in the runner's shell, never in a
# substitution or a pipeline.
lease_capture() {
  local rc=0
  lease_out_init || return 70
  LEASE_BOUNDED_OUT=$LEASE_OUT_FILE lease_bounded "$@" || rc=$?
  LEASE_OUT=$(< "$LEASE_OUT_FILE")
  return "$rc"
}

# lease_reader_wait <pid> <what>: wait for the reader <pid> of a FIFO the runner made, which ends at EOF once every write
# end of the FIFO is closed, for up to LEASE_FILTER_DRAIN s (30 when unset); its status is returned. A reader whose writer
# never opened the FIFO waits in its own open for ever, and so does a plain `wait` on it: the bound is what turns that
# into a failed run. At the bound the reader is stopped (lease_stop), the line names <what>, and the status is 74 (70
# when the stop failed).
LEASE_FILTER_DRAIN=${LEASE_FILTER_DRAIN:-30}
lease_reader_wait() {
  local pid=$1 what=${2:-reader} deadline rc=0
  deadline=$((SECONDS + LEASE_FILTER_DRAIN))
  while kill -0 "$pid" 2> /dev/null; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "[lease] $what (pid $pid) still running $LEASE_FILTER_DRAIN s after its writer ended: its FIFO got no write end, stopping it (rc 74)" >&2
      lease_stop "$pid" || return $?
      return 74
    fi
    sleep 0.1 9>&-
  done
  wait "$pid" || rc=$?
  return "$rc"
}

# lease_filter <seconds> <stdout|stderr> <file> <filter command...> -- <command...>:
# a live filter in the output file, with the bounded command owned by the runner's shell.
# stdout filters the combined output; stderr leaves stdout in LEASE_OUT_FILE. The filter ends at EOF of its FIFO;
# lease_reader_wait bounds that wait, so a writer that never opened the FIFO ends the call (74), never hangs it.
lease_filter() {
  local bound=$1 stream=$2 output=$3 rc=0 reader='' filter_rc=0
  local -a filter=()
  shift 3
  lease_bound "$bound" || return $?
  case $stream in stdout | stderr) ;; *) echo "lease_filter: stream is stdout or stderr, got '$stream'" >&2; return 64 ;; esac
  while [ "$#" -gt 0 ] && [ "$1" != -- ]; do filter+=("$1"); shift; done
  [ "$#" -gt 1 ] && [ "${#filter[@]}" -gt 0 ] || { echo 'lease_filter: a filter and -- command are required' >&2; return 64; }
  shift
  lease_out_init || return 70
  local filter_traps pending='' s signal_rc
  filter_traps=$(trap -p TERM INT HUP)
  # Hold early signals until the reader PID is known; restore the caller before forwarding them.
  for s in TERM INT HUP; do
    case $s in TERM) signal_rc=143 ;; INT) signal_rc=130 ;; HUP) signal_rc=129 ;; esac
    # shellcheck disable=SC2064 # the signal and its status now, the reader when the trap runs
    trap "pending=$s; [ -z \"\$reader\" ] || {
      trap '' TERM INT HUP
      kill -TERM \"\$reader\" 2> /dev/null || :
      wait \"\$reader\" 2> /dev/null || :
      reader=''
      trap - TERM INT HUP
      eval \"\$filter_traps\"
      kill -s $s \$\$
      return $signal_rc
    }" "$s"
  done
  "${filter[@]}" 9>&- < "$LEASE_OUT_FIFO" > "$output" &
  reader=$!
  [ -z "$pending" ] || kill -s "$pending" $$
  case $stream in
    stdout) LEASE_BOUNDED_OUT=$LEASE_OUT_FIFO LEASE_BOUNDED_ERR= lease_bounded "$bound" "$@" || rc=$? ;;
    stderr) LEASE_BOUNDED_OUT=$LEASE_OUT_FILE LEASE_BOUNDED_ERR=$LEASE_OUT_FIFO lease_bounded "$bound" "$@" || rc=$? ;;
  esac
  if [ -n "$reader" ]; then
    lease_reader_wait "$reader" "lease_filter's filter" || filter_rc=$?
    reader=''
  fi
  trap - TERM INT HUP
  eval "$filter_traps"
  [ -z "$pending" ] || kill -s "$pending" $$
  [ "$rc" -ne 0 ] || rc=$filter_rc
  return "$rc"
}

# netdata-lease-gate.service (rig-log configs/) freezes netdata while this lease is held; it polls,
# so wait up to 2 s for the freeze and print the state. `running` on this line means the run was
# measured with netdata's collectors live (its GPU collector queries both cards every 2 s).
lease_netdata() {
  local i s
  if ! systemctl is-active --quiet netdata.service 2> /dev/null; then
    echo "[lease] netdata: not active"
    return 0
  fi
  for ((i = 0; i < 20; i++)); do
    s=$(systemctl show -p FreezerState --value netdata.service 2> /dev/null || true)
    [ "$s" = frozen ] && break
    sleep 0.1
  done
  echo "[lease] netdata: ${s:-unknown}"
}

lease_release() { exec 9>&-; }

# lease_card: card.py's check of BLOOMERY_LEASE_CARD and its [lease] lines; returns card.py's code.
lease_card() {
  local rounds=${ROUNDS:-${BLOOMERY_AB_ROUNDS:-}}
  if [ -z "$LEASE_TREE" ]; then
    echo "[lease] refused: the tree of tools/ref/lease.sh is not found, so neither is its card" >&2
    return 66
  fi
  python3 "$LEASE_TREE/tools/ref/card.py" lease "${BLOOMERY_LEASE_CARD:-}" \
    ${rounds:+--rounds "$rounds"} ${ROUND_MINUTES:+--round-minutes "$ROUND_MINUTES"}
}

# CPU contention between arms. The lease serializes timed runs, not builds: another round's cargo
# build, a CUDA C++ build (nvcc drives cicc and ptxas, which carry its long passes — build-ref, the
# mistral.rs build), or a reference engine this runner did not start, shares the cores a timed arm
# runs on, and the `busiest` witness field only shows it. guard_cpu reads the cpu time of the
# processes whose name is in CPU_BUSY_COMMS (BLOOMERY_CPU_BUSY_COMMS) over the interval since its
# last reading — utime + stime from /proc/<pid>/stat (BLOOMERY_LEASE_PROC names another tree, for the
# stub tests), a process that started inside the interval counted whole — and leaves out the
# runner's own: every process under the runner's pid ($$), such as the load process an arm list
# keeps between its arms. Above CPU_BUSY_PCT (BLOOMERY_CPU_BUSY_PCT, percent of one cpu — a chosen
# threshold, not a measured one) it prints `[cpu-busy]` on stderr and sets CPU_BUSY_TAG to
# ` [cpu-busy]` for the runner's row; with BLOOMERY_OTHER_STRICT=1 it prints a witness block and
# exits 75 instead, as guard_other does for a busy other card. A reading spans at least a second: a
# call less than a second after the last reading only starts the next interval (a pre-arm guard right
# after the previous arm's post guard: the arm's own interval is then the post guard's), and the
# first call waits out a second when a named process is running. A process that exits inside an
# interval is not counted. The runner clears CPU_BUSY_TAG when a row starts.
CPU_BUSY_COMMS=${BLOOMERY_CPU_BUSY_COMMS:-cargo rustc cc1plus nvcc cicc ptxas llama-bench generate_ds41}
CPU_BUSY_PCT=${BLOOMERY_CPU_BUSY_PCT:-50}
CPU_BUSY_TAG=
# The last reading: the uptime and every process's (pid, start, cpu ticks) then (CPU_BUSY_SNAP); the
# named processes that are not the runner's, `<sum of %CPU> <name %CPU;...>` (CPU_BUSY_READING), the
# runner's own it left out (CPU_BUSY_OWN), the interval in seconds (CPU_BUSY_SPAN, empty when the
# call only started one), and why no reading was taken (CPU_BUSY_ERR).
CPU_BUSY_SNAP='' CPU_BUSY_READING='' CPU_BUSY_OWN='' CPU_BUSY_SPAN='' CPU_BUSY_ERR=''

# cpu_busy_sample: a reading over the interval since the last one, into the variables above; with no
# earlier reading, over the next second (at once when no named process runs). Returns 1 with
# CPU_BUSY_ERR set when the process tree cannot be read.
cpu_busy_sample() {
  local out
  # The last reading goes in on stdin: a few hundred processes' lines can outgrow one argument.
  out=$(python3 -c "$(cpu_busy_py)" "${BLOOMERY_LEASE_PROC:-/proc}" "$$" "$CPU_BUSY_COMMS" <<< "$CPU_BUSY_SNAP") \
    || { CPU_BUSY_ERR="python3 failed reading ${BLOOMERY_LEASE_PROC:-/proc}"; return 1; }
  eval "$out"
  [ -z "$CPU_BUSY_ERR" ]
}

# cpu_busy_py: cpu_busy_sample's program — argv the tree, the runner's pid and the names, stdin the
# last reading; out, the variables as shell assignments.
cpu_busy_py() {
  cat << 'PY'
import os
import shlex
import sys
import time

proc, root, comms = sys.argv[1], int(sys.argv[2]), set(sys.argv[3].split())
snap = sys.stdin.read().strip()
MIN_SPAN = 1.0
hz = os.sysconf('SC_CLK_TCK')


def emit(**kv):
    for k, v in kv.items():
        print(f'CPU_BUSY_{k}={shlex.quote(v)}')
    sys.exit(0)


def now():
    """The uptime, and pid -> (comm, ppid, start, ticks) of every process."""
    try:
        with open(os.path.join(proc, 'uptime')) as f:
            up = float(f.read().split()[0])
        pids = [d for d in os.listdir(proc) if d.isdigit()]
    except (OSError, ValueError, IndexError) as e:
        emit(ERR=f'{proc} cannot be read ({e})')
    ps = {}
    for d in pids:
        try:
            with open(os.path.join(proc, d, 'stat')) as f:
                s = f.read()
        except OSError:
            continue
        lo, hi = s.find('('), s.rfind(')')
        f = s[hi + 2:].split()
        if lo < 0 or hi < lo or len(f) < 20:
            emit(ERR=f'{proc}/{d}/stat is not a stat line: {s[:80]!r}')
        ps[int(d)] = (s[lo + 1:hi], int(f[1]), int(f[19]), int(f[11]) + int(f[12]))
    return up, ps


def text(up, ps):
    return '\n'.join([repr(up)] + [f'{p} {v[2]} {v[3]}' for p, v in ps.items()])


cur = now()
if not snap:
    if not any(v[0] in comms for v in cur[1].values()):
        emit(SNAP=text(*cur), SPAN='', READING='0.0 ', OWN='', ERR='')
    prev = cur
    time.sleep(MIN_SPAN)
    cur = now()
else:
    lines = snap.split('\n')
    prev = (float(lines[0]), {int(p): (None, None, int(st), int(t))
                              for p, st, t in (x.split() for x in lines[1:])})
span = cur[0] - prev[0]
if span < MIN_SPAN and snap:
    emit(SNAP=text(*cur), SPAN='', READING='0.0 ', OWN='', ERR='')
if span <= 0:
    emit(ERR=f'an interval of {span:.2f} s: the uptime in {proc} did not move')


def own(pid):
    seen = 0
    while pid in cur[1] and seen < 256:
        if pid == root:
            return True
        pid, seen = cur[1][pid][1], seen + 1
    return False


mine, theirs, total = [], [], 0.0
for pid, (comm, _, start, ticks) in sorted(cur[1].items()):
    if comm not in comms:
        continue
    was = prev[1].get(pid)
    base = was[3] if was is not None and was[2] == start else 0
    if ticks < base:
        emit(ERR=f'pid {pid} ({comm}): cpu time {ticks} ticks, {base} at the interval start')
    pct = (ticks - base) / hz / span * 100
    if own(pid):
        mine.append(f'{comm} {pct:.1f}%;')
    else:
        theirs.append(f'{comm} {pct:.1f}%;')
        total += pct
emit(SNAP=text(*cur), SPAN=f'{span:.1f}', READING=f'{total:.1f} ' + ''.join(theirs), OWN=''.join(mine), ERR='')
PY
}

# cpu_busy_reading: `<sum of %CPU> <name %CPU;...>` over the named processes that are not the
# runner's (cpu_busy_sample), or `no reading: <why>`.
cpu_busy_reading() {
  if cpu_busy_sample; then echo "$CPU_BUSY_READING"; else echo "no reading: $CPU_BUSY_ERR"; fi
}

guard_cpu() {
  local tag=$1 sum
  case $CPU_BUSY_PCT in
    '' | *[!0-9.]* | *.*.*)
      echo "guard_cpu: BLOOMERY_CPU_BUSY_PCT is a percentage, got '$CPU_BUSY_PCT'" >&2
      exit 64
      ;;
  esac
  if ! cpu_busy_sample; then
    echo "guard_cpu: $tag: no cpu reading: $CPU_BUSY_ERR" >&2
    exit 70
  fi
  sum=${CPU_BUSY_READING%% *}
  awk -v s="$sum" -v t="$CPU_BUSY_PCT" 'BEGIN { exit !(s > t) }' || return 0
  echo "[cpu-busy] $(now) $tag: ${sum}% > ${CPU_BUSY_PCT}% of one cpu over ${CPU_BUSY_SPAN} s [${CPU_BUSY_READING#* }]${CPU_BUSY_OWN:+ (not counted, under the runner: $CPU_BUSY_OWN)}" >&2
  # shellcheck disable=SC2034 # the sourcing runner reads it into its row
  CPU_BUSY_TAG=' [cpu-busy]'
  if [ "${BLOOMERY_OTHER_STRICT:-}" = 1 ]; then
    witness abort-cpu >&2
    exit 75
  fi
  return 0
}

# __witness_needs <field>: the runner variables a field reads (the brackets in the list above), one owner for
# witness's refusal and for the self-test's scan of every runner.
__witness_needs() {
  case $1 in
    table) echo DIR SRC DEV ;;
    blockstat) echo DEV STAT ;;
    binary) echo BIN BIN_SHA ;;
    core | core-mhz) echo CORE ;;
    read-sectors) echo MODEL ;;
  esac
}

witness() {
  local tag=$1 field fn v unset_vars=
  __witness_indent=
  if [ -z "${WITNESS[*]+set}" ]; then
    echo "witness: this runner lists no WITNESS fields" >&2
    return 64
  fi
  # Every field's variables are checked before the first line prints, so a runner that never set one ends
  # by name at its first witness instead of on an unbound variable halfway through the block.
  for field in "${WITNESS[@]}"; do
    for v in $(__witness_needs "$field"); do
      [ -n "${!v+set}" ] || unset_vars+=" $field:$v"
    done
  done
  if [ -n "$unset_vars" ]; then
    echo "witness: the runner did not set the variables its fields read (field:variable):$unset_vars" >&2
    return 64
  fi
  for field in "${WITNESS[@]}"; do
    if [ "$field" = indent ]; then
      __witness_indent='    '
      continue
    fi
    fn=__witness_${field//-/_}
    if ! declare -F "$fn" > /dev/null; then
      echo "witness: no field '$field' (tools/ref/lease.sh lists them)" >&2
      return 64
    fi
    "$fn" "$tag"
  done
}

__witness_head() { echo "--- witness $1 $(now) ---"; }
__witness_head_open() { echo "--- witness $1 $(now)"; }
__witness_head_epoch() { echo "--- witness $1 $(now) epoch $(date +%s) ---"; }
# The fields that ask the cards. nvidia-smi fails when a card falls off the bus (Xid 79), and a field
# must then say so — `<field>: unavailable (rc N)` — rather than print nothing, print an empty list
# that reads as "no process", or end a runner under `set -e -o pipefail` before its witness is out.
# __witness_smi <nvidia-smi arguments…> puts the output in __witness_out and the exit code in
# __witness_rc.
# A card that falls off the bus can also hang nvidia-smi: where `timeout` exists (the box) the query is
# cut off after 30 s and the field reads `unavailable (rc 124)`.
__witness_smi() {
  __witness_rc=0
  if command -v timeout > /dev/null; then
    __witness_out=$(timeout --kill-after=5 30 nvidia-smi "$@") || __witness_rc=$?
  else
    __witness_out=$(nvidia-smi "$@") || __witness_rc=$?
  fi
}
# shellcheck disable=SC2001 # a prefix on every line of a multi-line value: sed, not ${var//}
__witness_lines() { [ -z "$__witness_out" ] || sed "s/^/${__witness_indent}/" <<< "$__witness_out"; }
__witness_joined() { [ -z "$__witness_out" ] || printf '%s\n' "$__witness_out" | tr '\n' "$1"; }
__witness_head_load() {
  local gpu
  __witness_smi --query-gpu=utilization.gpu --format=csv,noheader
  if [ "$__witness_rc" = 0 ]; then gpu=$(__witness_joined ' '); else gpu="unavailable (rc $__witness_rc)"; fi
  echo "--- witness $1 $(now) load=$(cut -d' ' -f1-3 /proc/loadavg) io=$(grep '^some' /proc/pressure/io | cut -d' ' -f2) gpu=$gpu"
}
# __lease_timing_labels: the `card` field's apps-line labels of the cards this run times (`a6000`,
# `3090`) — TIMING_GPU and TIMING_GPU2 against the UUIDs tools/ref/cards.sh resolved for whoever
# sourced this file; empty when no timed card is one of them (its apps lines stay untagged; a card
# cards.sh could not name is named in those lines themselves). In timing-card.sh's local mode
# (TIMING_LOCAL) the timed card's label is `local`.
__lease_timing_labels() {
  local uuid out=''
  if [ -n "${TIMING_LOCAL:-}" ]; then
    printf '%s' "${TIMING_GPU:+local}"
    return 0
  fi
  for uuid in ${TIMING_GPU:-} ${TIMING_GPU2:-}; do
    if [ -n "${GPU_A6000:-}" ] && [ "$uuid" = "$GPU_A6000" ]; then out="$out a6000"; fi
    if [ -n "${GPU_3090:-}" ] && [ "$uuid" = "$GPU_3090" ]; then out="$out 3090"; fi
  done
  printf '%s' "$out"
}
# The `card` field's lines are timing-card.sh's witness_card; the tag is the lease's view of them.
# An apps line of a card this run times that lists a process is a witness block taken beside a
# co-tenant (the take refused one in lease_gpu_idle; guard_other and guard_cards police the arms),
# so those lines end with ` [timing-card-busy]` and one log grep finds the runs whose numbers were
# measured beside one. The regex rides in a variable: in [[ =~ ]] an unquoted \[ would lose its
# backslash to quote removal and open a bracket expression.
__witness_card() {
  __witness_card_lines
  __witness_card_empty "${1:-}"
}
# The `card-empty` field (lease_take's `[lease] timing card empty` line): the start block of a run that times a card says what the take
# found — the gate lock(s) free, no compute process — so a block that lists a process beside it (the `card` field's [timing-card-busy]) is a
# co-tenant that came after the take, never one the take missed. It is the take's reading, not a new one; only the `pre` block carries it, and
# `card` prints it too, so a runner lists one of the two.
__witness_card_empty() {
  [ "$1" = pre ] && [ -n "${LEASE_CARD_EMPTY:-}" ] || return 0
  echo "${__witness_indent}card-empty: $LEASE_CARD_EMPTY"
}
__witness_card_lines() {
  local line label re out labels
  out=$(witness_card)
  labels=$(__lease_timing_labels)
  if [ -z "$out" ] || [ -z "$labels" ]; then
    [ -z "$out" ] || printf '%s\n' "$out"
    return 0
  fi
  while IFS= read -r line; do
    for label in $labels; do
      re="^( *${label}-apps): \[(.+)\]$"
      if [[ $line =~ $re ]]; then
        if [ -n "${BASH_REMATCH[2]}" ]; then
          line="$line [timing-card-busy]"
        fi
        break
      fi
    done
    printf '%s\n' "$line"
  done <<< "$out"
}
__witness_loadavg() { echo "${__witness_indent}loadavg: $(cat /proc/loadavg)"; }
__witness_pressure_cpu() { echo "${__witness_indent}pressure-cpu: $(grep '^some' /proc/pressure/cpu | head -n1)"; }
__witness_pressure_io() { echo "${__witness_indent}pressure-io: $(grep '^some' /proc/pressure/io | head -n1)"; }
__witness_pressure_io_avg10() { echo "${__witness_indent}pressure-io avg10: $(grep '^some' /proc/pressure/io | head -n 1)"; }
__witness_gpus() {
  __witness_smi --query-gpu=index,name,utilization.gpu,power.draw --format=csv,noheader
  if [ "$__witness_rc" = 0 ]; then __witness_lines; else echo "${__witness_indent}gpus: unavailable (rc $__witness_rc)"; fi
}
__witness_gpu_apps() {
  __witness_smi --query-compute-apps=pid,used_memory --format=csv,noheader
  if [ "$__witness_rc" = 0 ]; then
    echo "${__witness_indent}gpu-apps: [$(__witness_joined ';')]"
  else
    echo "${__witness_indent}gpu-apps: unavailable (rc $__witness_rc)"
  fi
}
__witness_stage0_gpus() {
  __witness_smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw --format=csv
  if [ "$__witness_rc" = 0 ]; then __witness_lines; else echo "${__witness_indent}stage0-gpus: unavailable (rc $__witness_rc)"; fi
}
__witness_stage0_apps() {
  # The 3090's UUID comes from tools/ref/cards.sh through whoever sourced this file; a card it
  # could not name is named here, not queried with an empty -i (an empty list would read as
  # "no process").
  if [ -z "${GPU_3090:-}" ]; then
    echo "${__witness_indent}compute-apps-3090: unresolved (no 3090 UUID${CARDS_ERROR:+: $CARDS_ERROR})"
    return 0
  fi
  __witness_smi --query-compute-apps=pid,used_memory --format=csv -i "$GPU_3090"
  if [ "$__witness_rc" = 0 ]; then
    echo "${__witness_indent}compute-apps-3090:"
    __witness_lines
  else
    echo "${__witness_indent}compute-apps-3090: unavailable (rc $__witness_rc)"
  fi
}
__witness_lock_holder() { echo "${__witness_indent}lock-holder-pid: $$"; }
__witness_model() { echo "${__witness_indent}model: ${MODEL_NAME:-?}"; }
__witness_busiest() {
  echo "${__witness_indent}busiest: $(ps -eo comm,pcpu --sort=-pcpu --no-headers | head -n 4 | awk '{printf "%s %s%% | ", $1, $2}')"
}
__witness_threads() {
  echo "${__witness_indent}threads: BLOOMERY_THREADS=${BLOOMERY_THREADS:-<default>} spin=${BLOOMERY_SPIN:-<default>}"
}
__witness_core() {
  echo "${__witness_indent}core: $CORE ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'))"
}
__witness_core_mhz() {
  echo "${__witness_indent}cpu-mhz: $(awk -v c="$CORE" '$1 == "processor" { p = $3 } $1 == "cpu" && $2 == "MHz" && p == c { print $4; exit }' /proc/cpuinfo)"
}
__witness_cpu() { echo "${__witness_indent}cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"; }
__witness_cpu_mhz_range() {
  echo "${__witness_indent}cpu-mhz min/max: $(awk '$1 == "cpu" && $2 == "MHz" { if (lo == "" || $4 < lo) lo = $4; if ($4 > hi) hi = $4 } END { print lo, hi }' /proc/cpuinfo)"
}
# cpu_freq_summary: `MHz mean <m> min <lo> max <hi> over <n> cpus governor=<g>` from every cpu's
# cpufreq scaling_cur_freq (kHz), read by one awk; `unavailable (…)` where the files are missing.
cpu_freq_summary() {
  local gov='?' g=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
  local -a files=(/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq)
  if [ ! -r "${files[0]}" ]; then
    echo "unavailable (no cpufreq scaling_cur_freq under /sys/devices/system/cpu)"
    return 0
  fi
  [ -r "$g" ] && gov=$(< "$g")
  awk -v gov="$gov" '{ s += $1; n++; if (n == 1 || $1 < lo) lo = $1; if ($1 > hi) hi = $1 }
    END { printf "MHz mean %.0f min %.0f max %.0f over %d cpus governor=%s\n", s / n / 1000, lo / 1000, hi / 1000, n, gov }' "${files[@]}"
}
__witness_cpu_freq() { echo "${__witness_indent}cpu-freq: $(cpu_freq_summary)"; }
__witness_meminfo() {
  echo "${__witness_indent}meminfo cached/free kB: $(awk '/^Cached:/{c=$2} /^MemFree:/{f=$2} END{print c, f}' /proc/meminfo)"
}
__witness_mem() {
  echo "${__witness_indent}mem: $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
}
__witness_pgmajfault() { echo "${__witness_indent}pgmajfault: $(awk '$1 == "pgmajfault" {print $2}' /proc/vmstat)"; }
__witness_read_sectors() {
  local dev sectors
  dev=$(df --output=source "$MODEL" 2>/dev/null | tail -n 1) || true
  sectors=$(awk '{print $3}' "/sys/class/block/${dev#/dev/}/stat" 2>/dev/null || echo '?')
  echo "${__witness_indent}read-sectors: $sectors ($dev, 512 B each)"
}
__witness_table() { echo "${__witness_indent}table: $DIR on $SRC (block device $DEV)"; }
# Fields 1 and 3 of /sys/block/<dev>/stat: completed read I/Os and sectors read (512 B).
__witness_blockstat() { echo "${__witness_indent}blockstat($DEV) read_ios/read_sectors: $(awk '{print $1, $3}' "$STAT")"; }
__witness_binary() { echo "${__witness_indent}binary: $BIN sha256=$BIN_SHA"; }

# The prompt of the depth tables, n ids: BOS (100000), then an LCG walk over ids [1000, 91000).
# deepseek2's ids. The CPU and GPU depth runners and the two counter runners feed this one sequence,
# so their rows are about the same prompt. awk computes it in doubles, so past the second id it is
# not the exact 64-bit LCG that gate_e2e's lcg_prompt computes: the tables' prompt is this one.
lcg_prompt() {
  awk -v n="$1" 'BEGIN{s=12345; printf "100000"; for(i=1;i<n;i++){s=(s*1103515245+12345)%2147483648; printf ",%d", 1000+(s%90000)}}'
}

# The bloomery-decode binary: DECODE_BIN in the tree the runner stands in (tools/box.sh runs every
# command from the track's own directory), `decode_bin <tree>` in a sibling tree under ~/repo on the box.
DECODE_BIN=target/release/bloomery-decode
decode_bin() { echo "$HOME/repo/$1/$DECODE_BIN"; }

# `bash tools/ref/lease.sh --self-test`: lease_gpu_idle and the witness tag, on a stub nvidia-smi
# first on PATH in a temp dir (the made-up UUIDs the stub tests use, never the box's), with no
# card, no lock and no /proc — the holder lines name a pid that does not resolve. The waits scale
# to seconds (LEASE_GPU_POLL/REPORT/WAIT of 1/1/2), and the four lease_gpu_idle cases sleep 4 s
# between them; the trace cases (a temp lease and trace, no /root) follow, then lease_bounded's under
# a TERM (a temp lease; the stand-in timeout where there is no timeout). just check-recipes runs this
# on the Mac.
# Trace-write checks name the failed path and preserve continuation, not the OS's localized wording.
if [ "${BASH_SOURCE[0]}" = "$0" ] && [ "${1:-}" = --self-test ]; then
  # The cases are written for the root cleanup budget; a runner above this one (run_unit) hands down half of its own.
  unset LEASE_STOP_GRACE
  # shellcheck source=tools/ref/cancel-stubs.sh
  source "$LEASE_TREE/tools/ref/cancel-stubs.sh"
  fails=0
  check() {
    if [ "$2" = "$3" ]; then echo "ok $1"; else echo "FAIL $1: got [$2], want [$3]"; fails=$((fails + 1)); fi
  }
  matches() { # <name> <ERE> <text>: the text has a line matching the ERE
    if printf '%s\n' "$3" | grep -E -- "$2" > /dev/null; then echo "ok $1"; else echo "FAIL $1: no line matches /$2/ in [$3]"; fails=$((fails + 1)); fi
  }
  # reap_reader <pid>: a test's capture reader, waited for within the drain bound: a reader that never got its writer ends
  # the self-test by name (74), any other failure of the wait is 70.
  reap_reader() {
    local rc=0
    lease_reader_wait "$1" 'the self-test reader' || rc=$?
    [ "$rc" = 0 ] || exit $((rc == 74 ? 74 : 70))
  }
  t=$(mktemp -d "${TMPDIR:-/tmp}/lease-self-test.XXXXXX") || exit 70
  trap 'rm -rf "$t"' EXIT
  # perf_own_timeout <stub pid> <recorded parent>: 0 only when the parent is the stub's live timeout. A timeout (GNU's
  # and both stand-ins) leads the process group its child runs in, so the stub's group is the timeout's pid. An orphan
  # records whoever adopted it, 1 or a child subreaper above 1, and its group still names the timeout that ended. A
  # stub that is gone cannot vouch for its parent, which is then not signalled; a timeout whose child is gone exits.
  perf_own_timeout() {
    local g
    case ${2:-} in '' | *[!0-9]*) return 1 ;; esac
    [ "$((10#$2))" -gt 1 ] && kill -0 "$2" 2> /dev/null || return 1
    g=$(ps -o pgid= -p "$1" 2> /dev/null) || return 1
    read -r g <<< "$g"
    [ "$g" = "$((10#$2))" ]
  }
  mkdir "$t/bin" "$t/nothing"
  # The stub nvidia-smi: rc $STUB_RC when set; its call count in $t/calls; the compute apps of
  # $STUB_APPS, suppressed once the count reaches $STUB_VANISH_AT.
  cat > "$t/bin/nvidia-smi" << 'EOF'
#!/bin/sh
n=$(cat "$STUB_DIR/calls" 2> /dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$STUB_DIR/calls"
[ "${STUB_RC:-0}" = 0 ] || exit "$STUB_RC"
if [ -n "${STUB_VANISH_AT:-}" ] && [ "$n" -ge "$STUB_VANISH_AT" ]; then exit 0; fi
[ -z "${STUB_APPS:-}" ] || printf '%s\n' "$STUB_APPS"
exit 0
EOF
  chmod +x "$t/bin/nvidia-smi"
  A6000=GPU-00000000-0000-0000-0000-000000000000
  # idle <K=V…>: lease_gpu_idle in a subshell (its refusal exits stay there) with the stub first on
  # PATH, TIMING_GPU=$A6000 and the waits scaled; its output in OUT, its rc in RC.
  idle() {
    local k
    RC=0
    OUT=$(
      export STUB_DIR="$t"
      for k in "$@"; do export "$k"; done
      export PATH="$t/bin:$PATH" TIMING_GPU="$A6000" LEASE_GPU_POLL=1 LEASE_GPU_REPORT=1 LEASE_GPU_WAIT=2
      export BLOOMERY_LEASE_PROC="$t/nothing" LEASE_OWNER_PID=1
      lease_gpu_idle 2>&1
    ) || RC=$?
  }
  printf '0\n' > "$t/calls"
  idle
  check a-idle-rc "$RC" 0
  matches a-idle-line "^\[lease\] timing card idle: $A6000\$" "$OUT"
  idle 'STUB_APPS=4242, 100 MiB' 'STUB_VANISH_AT=3'
  check b-vanish-rc "$RC" 0
  matches b-idle-after "^\[lease\] timing card idle after [0-9]+ s: $A6000\$" "$OUT"
  matches b-holder-named '^\[lease\]   pid 4242 etime=' "$OUT"
  idle 'STUB_APPS=4242, 100 MiB'
  check c-stay-rc "$RC" 75
  matches c-final-line "^\[lease\] the timing card \($A6000\) still runs compute process\(es\) after 2 s \(pid 4242 \): contention, the run ends \(exit 75\)" "$OUT"
  matches c-holder-named '^\[lease\]   pid 4242 etime=' "$OUT"
  idle 'STUB_RC=9'
  check d-smi-fail-rc "$RC" 69
  matches d-smi-fail-line "nvidia-smi on the timing card \($A6000\) failed \(rc 9\)" "$OUT"
  # No nvidia-smi anywhere (an empty PATH: the branch runs builtins only — command -v, echo, exit).
  RC=0
  OUT=$(export PATH="$t/nothing" TIMING_GPU="$A6000"; lease_gpu_idle 2>&1) || RC=$?
  check e-no-smi-rc "$RC" 69
  matches e-no-smi-line '^\[lease\] nvidia-smi is not on PATH' "$OUT"
  # The witness tag: a busy apps line of a timed card ends with ` [timing-card-busy]`, an empty
  # one and the other card's stay as they are, both cards carry it in the two-card mode, and a
  # runner that times no card tags nothing.
  GPU_A6000=$A6000 GPU_3090=GPU-11111111-1111-1111-1111-111111111111
  witness_card() {
    printf '    3090-apps: [%s]\n' "${W3090_APPS:-}"
    printf '    a6000-apps: [%s]\n' "${WA6000_APPS:-}"
  }
  TIMING_GPU=$A6000 W3090_APPS='' WA6000_APPS='4242, 100 MiB;'
  RC=0
  OUT=$(__witness_card 2>&1) || RC=$?
  check tag-rc "$RC" 0
  matches tag-busy '^    a6000-apps: \[4242, 100 MiB;\] \[timing-card-busy\]$' "$OUT"
  matches tag-other-card-untouched '^    3090-apps: \[\]$' "$OUT"
  WA6000_APPS=''
  OUT=$(__witness_card 2>&1)
  matches tag-empty-untouched '^    a6000-apps: \[\]$' "$OUT"
  WA6000_APPS='4242, 100 MiB;' W3090_APPS='4243, 64 MiB;' TIMING_GPU2=$GPU_3090
  OUT=$(__witness_card 2>&1)
  matches tag-twocard-a6000 '^    a6000-apps: \[4242, 100 MiB;\] \[timing-card-busy\]$' "$OUT"
  matches tag-twocard-3090 '^    3090-apps: \[4243, 64 MiB;\] \[timing-card-busy\]$' "$OUT"
  unset TIMING_GPU2
  TIMING_GPU='' WA6000_APPS='4242, 100 MiB;'
  OUT=$(__witness_card 2>&1)
  matches tag-no-timing-passthrough '^    a6000-apps: \[4242, 100 MiB;\]$' "$OUT"
  TIMING_GPU=$A6000
  witness_card() { echo '    a6000-apps: unresolved (no A6000 UUID)'; }
  OUT=$(__witness_card 2>&1)
  matches tag-unresolved-untouched '^    a6000-apps: unresolved \(no A6000 UUID\)$' "$OUT"
  # timing-card.sh's local mode (TIMING_LOCAL): the timed card's apps line is `local-apps`, tagged as the
  # box's are.
  TIMING_LOCAL=1
  witness_card() { echo '    local-apps: [4242, 100 MiB;]'; }
  OUT=$(__witness_card 2>&1)
  matches tag-local-busy '^    local-apps: \[4242, 100 MiB;\] \[timing-card-busy\]$' "$OUT"
  unset TIMING_LOCAL
  # ---- lease_pid_is_ours ----
  # Independent descriptor and ancestry proofs in a synthetic /proc tree. Runner 103 and
  # disjoint fixture pids make the collision check independent of the shell's pid.
  proc=$t/proc
  runner=103
  own=$((runner + 1)) descendant=$((runner + 2)) foreign=$((runner + 3)) gone=$((runner + 4))
  mkdir -p "$proc/$runner/fd" "$proc/$own/fd" "$proc/$descendant" "$proc/$foreign"
  exec 9>"$t/lease"
  ln -s "$t/lease" "$proc/$runner/fd/9"
  ln -s "$t/lease" "$proc/$own/fd/9"
  printf '%s (own descriptor) S 1 1 0 0 0 0\n' "$own" > "$proc/$own/stat"
  printf '%s (foreign) S 1 1 0 0 0 0\n' "$foreign" > "$proc/$foreign/stat"
  LEASE_OWNER_PID=$runner BLOOMERY_LEASE_PROC=$proc
  # A numeric pid is answered in silence: a guard asks per row and per poll, so the not-ours path
  # prints nothing (the named line is the non-numeric pid's alone).
  RC=0 OUT=$(lease_pid_is_ours "$own" 2>&1) || RC=$?
  check own-fd9-rc "$RC" 0
  check own-fd9-silent "$OUT" ''
  printf '%s (own child) S %s 1 0 0 0 0\n' "$own" "$runner" > "$proc/$own/stat"
  printf '%s (own grandchild) S %s 1 0 0 0 0\n' "$descendant" "$own" > "$proc/$descendant/stat"
  RC=0 OUT=$(lease_pid_is_ours "$descendant" 2>&1) || RC=$?
  check own-descend-rc "$RC" 0
  RC=0 OUT=$(lease_pid_is_ours "$foreign" 2>&1) || RC=$?
  check foreign-rc "$RC" 1
  check foreign-silent "$OUT" ''
  RC=0 OUT=$(lease_pid_is_ours "$gone" 2>&1) || RC=$?
  check gone-rc "$RC" 1
  check gone-silent "$OUT" ''
  # The runner itself (a runner that execs into its engine keeps LEASE_OWNER_PID's pid) is ours.
  RC=0 OUT=$(lease_pid_is_ours "$runner" 2>&1) || RC=$?
  check own-self-rc "$RC" 0
  RC=0
  OUT=$(lease_pid_is_ours not-a-pid 2>&1) || RC=$?
  check nonnumeric-rc "$RC" 1
  matches nonnumeric-line "^\[lease\] lease_pid_is_ours: a pid is a positive number, got 'not-a-pid': it cannot be proven ours, so it counts as busy\$" "$OUT"
  unset LEASE_OWNER_PID BLOOMERY_LEASE_PROC
  exec 9>&-
  # ---- end lease_pid_is_ours ----
  # ---- the trace ----
  # Real flock(1) and setsid(1) where the machine has them (the box); on the Mac the flock stand-in
  # of tools/ref/card-tests/bin and a setsid that only execs (a runner is never taken on the Mac, so
  # the session it starts is not what the cases read). The lease is a temp file, never the machine's.
  mkdir "$t/tbin"
  command -v flock > /dev/null 2>&1 || ln -s "$LEASE_TREE/tools/ref/card-tests/bin/flock" "$t/tbin/flock"
  command -v setsid > /dev/null 2>&1 || printf '#!/bin/sh\nexec "$@"\n' > "$t/tbin/setsid"
  chmod +x "$t/tbin/"* 2> /dev/null || true
  PATH="$t/tbin:$PATH"
  if ! command -v flock > /dev/null 2>&1; then
    echo "skip trace: no flock(1) and no tools/ref/card-tests/bin/flock stand-in"
  else
    unset BLOOMERY_LEASE_TRACE BLOOMERY_Q_JOB TIMING_GPU TIMING_GPU2
    LEASE_LOCK=$t/tlock
    # trace_free_wait <trace> <id>: the `free` line of <id> within 2 s, else the empty string.
    trace_free_wait() {
      local i
      for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        grep " free id=$2 " "$1" 2> /dev/null && return 0
        sleep 0.1
      done
      return 0
    }
    # A take in a subshell that holds descriptor 9 as a runner does, and ends: its output in OUT.
    trace_take() {
      OUT=$(exec 9>"$LEASE_LOCK" && flock -n 9 && lease_trace_take 2>&1; echo "id=$LEASE_TRACE_ID")
    }
    BLOOMERY_LEASE_TRACE=$t/trace1.log BLOOMERY_LEASE_CARD=docs/cards/x.card
    export BLOOMERY_LEASE_TRACE BLOOMERY_LEASE_CARD
    trace_take
    id=${OUT##*id=}
    # The header's example also contains "take id=", and the waiter can write free first.
    tlines=$(grep -Ec '^[^#].* take id=' "$t/trace1.log" || true)
    check trace-take-one-line "$tlines" 1
    matches trace-header '^# The machine lease.s trace' "$(head -n 1 "$t/trace1.log")"
    take=$(grep ' take id=' "$t/trace1.log")
    matches trace-take-fields "^[0-9T:Z-]+ take id=$id epoch=[0-9]+ pid=$$ owner=${LEASE_TREE##*/} runner=lease.sh timing_gpu=none card_file=docs/cards/x.card\$" "$take"
    check trace-take-size "$([ "${#take}" -le 400 ] && echo le400 || echo "${#take}")" le400
    # The waiter: the runner (the subshell above) is gone, the lease file turns free, the pair closes.
    free=$(trace_free_wait "$t/trace1.log" "$id")
    matches trace-free-by-waiter "^[0-9T:Z-]+ free id=$id epoch=[0-9]+ held_s=[0-9]+ by=waiter\$" "$free"
    # The waiter holds no descriptor 9: the lease is free right after the runner exits, not when the
    # waiter does (it lives until it has probed and written; a held lease here is its descriptor).
    (exec 9>"$t/tlock2" && flock -n 9 && LEASE_LOCK=$t/tlock2 lease_trace_take)
    RC=0
    lease_free "$t/tlock2" 2> /dev/null || RC=$?
    check trace-waiter-frees-lease "$RC" 0
    # The same with the waiter's spawn slowed between its fork and its exec (#27): a function named `declare`
    # shadows the builtin for 0.3 s, as the $(declare -f …) fork takes on a loaded CI runner. The spawn must have
    # closed descriptor 9 before that, or the lease reads held right after the runner exits.
    (declare() { sleep 0.3; builtin declare "$@"; } && exec 9>"$t/tlock3" && flock -n 9 && LEASE_LOCK=$t/tlock3 lease_trace_take)
    RC=0
    lease_free "$t/tlock3" 2> /dev/null || RC=$?
    check trace-waiter-frees-lease-slow-fork "$RC" 0
    # A take whose runner took a queue job and two cards names them.
    BLOOMERY_LEASE_TRACE=$t/trace2.log BLOOMERY_Q_JOB=q42 TIMING_GPU=GPU-a TIMING_GPU2=GPU-b
    export BLOOMERY_LEASE_TRACE BLOOMERY_Q_JOB TIMING_GPU TIMING_GPU2
    trace_take
    id=${OUT##*id=}
    matches trace-take-job-cards " take id=$id .* owner=${LEASE_TREE##*/} job=q42 runner=lease.sh timing_gpu=GPU-a,GPU-b card_file=" "$(cat "$t/trace2.log")"
    trace_free_wait "$t/trace2.log" "$id" > /dev/null
    unset BLOOMERY_Q_JOB TIMING_GPU TIMING_GPU2
    # An unpaired take (its waiter died) is closed by the next take, before that take's own line.
    BLOOMERY_LEASE_TRACE=$t/trace3.log
    export BLOOMERY_LEASE_TRACE
    printf '# header\n2000-01-01T00:00:00Z take id=100.7 epoch=100 pid=7 owner=x runner=r timing_gpu=none card_file=-\n' > "$t/trace3.log"
    trace_take
    id=${OUT##*id=}
    trace_free_wait "$t/trace3.log" "$id" > /dev/null
    order=$(grep -v '^#' "$t/trace3.log" | awk '{print $2 " " $3}' | tr '\n' ',')
    check trace-next-take-order "$order" "take id=100.7,free id=100.7,take id=$id,free id=$id,"
    matches trace-next-take-line '^[0-9T:Z-]+ free id=100\.7 epoch=[0-9]+ held_s=[0-9]+ by=next-take$' "$(cat "$t/trace3.log")"
    # A waiter that finds its `free` already written (the next take closed it) adds none.
    printf '2000-01-01T00:00:00Z free id=100.7 epoch=200 held_s=100 by=next-take\n' >> "$t/trace3.log"
    __lease_trace_waiter "$t/tlock4" "$t/trace3.log" 100.7 100
    check trace-waiter-no-duplicate "$(grep -c ' free id=100.7 ' "$t/trace3.log")" 2
    # A write that fails: one named line, the take goes on (rc 0, no id, no waiter).
    # The slow-fork waiter's shared probe can still hold its lock.
    exec 8>"$t/tlock3"
    flock -s -n 8 || exit 70
    BLOOMERY_LEASE_TRACE=$t/no-such-dir/trace.log
    export BLOOMERY_LEASE_TRACE
    RC=0
    (exec 9>"$t/tlock5" && flock -n 9 && lease_trace_take 2> "$t/err" && echo "id=[$LEASE_TRACE_ID]" > "$t/out") || RC=$?
    exec 8>&-
    check trace-write-fail-rc "$RC" 0
    check trace-write-fail-lines "$(wc -l < "$t/err" | tr -d '[:space:]')" 1
    case $(cat "$t/err") in
      "[lease] trace not written: "*"$BLOOMERY_LEASE_TRACE"*) check trace-write-fail-named yes yes ;;
      *) check trace-write-fail-named no yes ;;
    esac
    check trace-write-fail-no-id "$(cat "$t/out")" 'id=[]'
    # No trace file and a lock that is not the machine's: nothing written, nothing named.
    unset BLOOMERY_LEASE_TRACE
    check trace-file-other-lock "$(__lease_trace_file)" ''
    check trace-file-machine-lock "$(LOCK_DIR=/root LEASE_LOCK=/root/bloomery-cpu.lock __lease_trace_file)" /root/bloomery-sittings.log
    # The machine lease in another lock directory (tools/box.sh's local mode): the trace beside it.
    check trace-file-lock-dir "$(LOCK_DIR=$t/locks LEASE_LOCK=$t/locks/bloomery-cpu.lock __lease_trace_file)" "$t/locks/bloomery-sittings.log"
    # let_go: the line of the id this process took; none when nothing was written.
    LEASE_TRACE_ID=9.9 LEASE_TRACE_FILE=$t/trace4.log
    lease_trace_let_go 1
    matches trace-let-go '^[0-9T:Z-]+ let_go id=9\.9 still_held=1$' "$(cat "$t/trace4.log")"
    LEASE_TRACE_ID='' LEASE_TRACE_FILE=$t/trace5.log
    lease_trace_let_go 0
    check trace-let-go-none "$([ -e "$t/trace5.log" ] && echo written || echo none)" none
    # lease_take and lease-hold.sh write them. The machine's own lease refuses a lock override
    # (lease_take, exit 64), so these two take a lock of their own only where there is no machine lease.
    if on_box; then
      echo "skip trace wiring: /root/bloomery-cpu.lock exists, a lease_take under another lock is refused; these two cases run off the box"
    else
      wenv=(env -u BLOOMERY_LEASE_HELD -u ROUNDS -u BLOOMERY_AB_ROUNDS BLOOMERY_LEASE_CARD=docs/cards/selftest-lease-hold.card
        BLOOMERY_LEASE_LOCK="$t/wlock" BLOOMERY_LEASE_TRACE="$t/wtrace.log")
      OUT=$("${wenv[@]}" bash -c 'source "$1" && lease_take 2>&1' _ "$LEASE_TREE/tools/ref/lease.sh")
      id=$(grep -v '^#' "$t/wtrace.log" | grep ' take id=' | sed 's/.* take id=\([^ ]*\) .*/\1/')
      matches wiring-take-card "^[0-9T:Z-]+ take id=[0-9]+\.[0-9]+ .* card_file=docs/cards/selftest-lease-hold\.card\$" "$(cat "$t/wtrace.log")"
      matches wiring-free-by-waiter " free id=$id .* by=waiter\$" "$(trace_free_wait "$t/wtrace.log" "$id")"
      # The runner's name is built, not written: a scan that follows a script a file names (the walk of
      # the removed tools/gate-batch.sh (commit eae0d60f2) did) must not read this self-test as a taker.
      hold=lease-hold
      OUT=$("${wenv[@]}" BLOOMERY_LEASE_LOCK="$t/hlock" BLOOMERY_LEASE_TRACE="$t/htrace.log" "$LEASE_TREE/tools/ref/$hold.sh" --card docs/cards/selftest-lease-hold.card --no-card -- true 2>&1)
      id=$(grep -v '^#' "$t/htrace.log" | grep ' take id=' | sed 's/.* take id=\([^ ]*\) .*/\1/')
      trace_free_wait "$t/htrace.log" "$id" > /dev/null
      # let_go and the waiter's free race by a few ms: the set of kinds, not their order.
      check wiring-hold-kinds "$(grep -v '^#' "$t/htrace.log" | awk '{print $2}' | sort | tr '\n' ,)" free,let_go,take,
      matches wiring-hold-let-go " let_go id=$id still_held=0\$" "$(cat "$t/htrace.log")"
    fi
    unset BLOOMERY_LEASE_TRACE BLOOMERY_LEASE_CARD
  fi
  # ---- end the trace ----
  # ---- lease_bounded ----
  # A runner that holds a lease (a temp file) runs a stub under lease_bounded and then its next arm; the
  # stub sets a trap that ends it one second after TERM, writes its pid and its parent's (its timeout) and holds.
  # A TERM to the runner's pid, sent after that PID file exists and its timeout sleeps, ends the stub, its timeout and
  # then the runner, by the runner's own TERM trap when it set one, and not by the stub's bound (which would print its
  # cut-off line): the lease is free once the runner is gone and the next arm never starts. A stub still there once the
  # checks are made is let go. Of the output only the runner's own two lines are read: the stub's /bin/sh may report its
  # sleep ended by the group's TERM. The command reads the runner's stdin.
  # Every step below is waited on by its event (a pid file, a process state, an exit, a line), and every bound is a failsafe
  # that catches a hang, FAILSAFE seconds: a bound a run must fit in would read the machine's load, not the contract. A
  # bound that is itself the subject (an enclosing timeout's) runs out on an event: an ALRM to its monitor.
  FAILSAFE=120
  export FAILSAFE
  if command -v flock > /dev/null 2>&1; then
    # Without a timeout the stand-in is the tree's (an ALRM to it is its bound running out, as with GNU timeout).
    if ! command -v timeout > /dev/null; then
      cp "$LEASE_TREE/tools/ref/stub-timeout.py" "$t/tbin/timeout" && chmod +x "$t/tbin/timeout" || exit 70
    fi
    printf '%s\n' '#!/bin/sh' 'trap '\''trap "" TERM INT HUP; sleep 1; exit "${HELD_TERM:-7}"'\'' TERM' 'echo "$$ $PPID" > "${HELD_PID:-$1}"' 'while :; do sleep 1; done' > "$t/held"
    chmod +x "$t/held"
    printf '%s\n' '#!/bin/sh' 'trap "" TERM INT HUP' 'echo "$$ $PPID" > "$HELD_PID"' 'while :; do sleep 1; done' > "$t/held-profiler"
    chmod +x "$t/held-profiler"
    profiler=nsys-gpu
    sed -n '/^  witness "pre d=\$d"$/,/^  rc=\$?$/p' "$LEASE_TREE/tools/ref/$profiler.sh" > "$t/profiler-arm"
    awk '
      { print }
      /^  LEASE_STOP_GRACE=.* "\$@" <&0 &$/ {
        print "  echo gap > \"$START_READY\""
        print "  while [ ! -e \"$START_RELEASE\" ]; do sleep 0.01 9>&-; done"
      }
    ' "$LEASE_TREE/tools/gate-bound.sh" > "$t/startup-gate-bound.sh"
    for model in ds41 qwen3moe glm5next; do
      sed -n '/^ref_arm() {/,/^}/p; /^ours_arm() {/,/^}/p; /^preheat_arm() {/,/^}/p' \
        "$LEASE_TREE/tools/ref/depth-$model.sh" > "$t/$model-arm-functions"
    done
    qwen3moe=depth-qwen3moe
    sed -n "/^MEM_SCOPE_SCRIPT='/,/^'$/p" "$LEASE_TREE/tools/ref/$qwen3moe.sh" >> "$t/qwen3moe-arm-functions"
    cstate='cstate-ab'
    sed -n '/^for ((r = 1;/,$p' "$LEASE_TREE/tools/ref/$cstate.sh" > "$t/cstate-arms"
    cat > "$t/depth-arm-harness" << 'EOF'
TEST_BIN=$3 TEST_PID=$4
N=1 WARM='' PH_DIR=''
A_DEP=(6) A_BIN=("$TEST_BIN") A_PLACE=(a) A_MEM=('') A_PREFILL=('')
arm_envs() { ARM_ENVS=(); }
arm_feed() { ARM_FEED=("$TEST_PID"); }
arm_prompt() { echo 0; }
arm_ctx() { echo 64; }
ph_k() { PHK=1; }
set_disable() { :; }
evict_arm() { :; }
majflt_now() { echo 0; }
majflt_mark() { cat; }
witness() { :; }
timing_cards_arm() { :; }
ref_witness() { :; }
ours_pre() { :; }
ref_cmd() { REF_BIN=$TEST_BIN; REF_ARGS=("$TEST_PID"); REF_ENV=(); REF_MARK=''; }
pp_eng() { [ "$1" = pp ]; }
EOF
    cat > "$t/held-preheat.py" << 'EOF'
import os
import signal
import sys
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit(7))
assert sys.argv[1:] == ['preheat', os.environ['HELD_PID'] + '.ranges/k1.tsv']
with open(os.environ['HELD_PID'], 'w') as f:
    f.write(f'{os.getpid()} {os.getppid()}\n')
while True:
    time.sleep(1)
EOF
    cat > "$t/tbin/systemd-run" << 'EOF'
#!/bin/sh
while [ "$#" -gt 0 ]; do
  case $1 in -p) shift 2 ;; --scope | --quiet) shift ;; *) break ;; esac
done
exec "$@"
EOF
    chmod +x "$t/tbin/systemd-run"
    # A timeout that has made its group and child but exits on TERM without forwarding it, as GNU
    # timeout can before fork returns. The held command keeps descriptor 9 in that orphaned group.
    mkdir "$t/fork-bin"
    cancel_timeout "$t/fork-bin/timeout"
    chmod +x "$t/fork-bin/timeout"
    # Cancellation at trap restoration must still stop the server holding the lease. A sample of cancel_ready is a
    # state, which the polling monitor leaves again at once: the shim reads the first sample that finds the monitor
    # waiting as it is and every later one as running, as a loaded machine can at any moment.
    mkdir "$t/flip-bin"
    cat > "$t/flip-bin/ps" << 'EOF'
#!/bin/sh
case "$*" in
  "-o stat= -p "*)
    st=$("$FLIP_PS" "$@") || exit $?
    if [ -e "$FLIP_SEEN" ]; then
      echo RN
      exit 0
    fi
    case $st in *S*) : > "$FLIP_SEEN" ;; esac
    echo "$st"
    ;;
  *) exec "$FLIP_PS" "$@" ;;
esac
EOF
    chmod +x "$t/flip-bin/ps"
    mkfifo "$t/restore-stream" || exit 70
    { cat "$t/restore-stream" > "$t/restore-out" && echo eof > "$t/restore-eof"; } &
    reader=$!
    bash -c '
      source "$1"
      source "$LEASE_TREE/tools/ref/cancel-stubs.sh"
      FLIP_PS=$(command -v ps) FLIP_SEEN=$2/flip-seen
      export FLIP_PS FLIP_SEEN
      PATH="$2/flip-bin:$PATH"
      exec 9> "$2/restore-lock"
      flock -n 9 || exit 75
      timeout --kill-after=10 "$FAILSAFE" "$2/held" "$2/restore-pid" &
      server=$!
      # The handler stands for a runner whose cleanup budget is the failsafe: the stop ends when nothing of the server
      # lives, and a machine too loaded for the root budget (9 s) must not decide whether the TERM was heard.
      trap '\''trap "" TERM INT HUP; LEASE_STOP_GRACE=$FAILSAFE lease_stop "$server" || exit $?; echo server-stopped; exit 143'\'' TERM
      # Readiness is the signal; the bound is only the hang guard: the failsafe bound of the held stub. The first sample
      # that holds is kept: a second one is another state.
      ready=''
      for ((i = 0; i < 10 * FAILSAFE; i++)); do
        if cancel_ready "$2/restore-pid"; then ready=yes; break; fi
        sleep 0.1
      done
      [ -n "$ready" ] || exit 70
      eval() { kill -TERM "$$"; builtin eval "$@"; }
      run_bounded timeout --kill-after=10 "$FAILSAFE" true
      [ -z "$BIN_SIGNAL" ] || kill -s "$BIN_SIGNAL" "$$"
      echo next-arm
    ' _ "$LEASE_TREE/tools/ref/lease.sh" "$t" > "$t/restore-stream" 2>&1 &
    rp=$!
    RC=0
    wait "$rp" || RC=$?
    check bounded-restore-rc "$RC" 143
    lk=free
    lease_free "$t/restore-lock" 2> /dev/null || lk=held
    check bounded-restore-lock "$lk" free
    read -r sp ip < "$t/restore-pid" || exit 70
    check bounded-restore-server "$(cancel_alive "$sp" && echo alive || echo gone)" gone
    i=0
    until [ -s "$t/restore-eof" ] || [ "$i" = $((10 * FAILSAFE)) ]; do sleep 0.1; i=$((i + 1)); done
    check bounded-restore-eof "$([ -s "$t/restore-eof" ] && echo yes || echo no)" yes
    check bounded-restore-handler "$(grep -E '^(server-stopped|next-arm)$' "$t/restore-out")" server-stopped
    [ "$lk" = free ] || lease_stop "$ip" || exit 70
    reap_reader "$reader"
    # An enclosing timeout must not KILL the shell before its inner group releases the lease and output. Its bound runs out
    # once the held command is up (the profiler stub waiting): the shell that holds it sends an ALRM to the enclosing monitor,
    # whose own bound is the failsafe, as GNU timeout takes its bound running out.
    # PIN(2026-10-19): the enclosing bound was 3 s of wall clock, which a loaded host can run out before the inner shell is ready.
    # The rc 124 and lock assertions are unchanged; the bound now runs out on the event.
    for enclosing in external owned; do
      mkdir "$t/nested-$enclosing" || exit 70
      mkfifo "$t/nested-$enclosing-stream" || exit 70
      { cat "$t/nested-$enclosing-stream" > "$t/nested-$enclosing-out" && echo eof > "$t/nested-$enclosing-eof"; } &
      reader=$!
      RC=0
      bash -c '
        source "$1"
        enclosing=$2 dir=$3
        set -- timeout --kill-after=10 "$FAILSAFE" bash -c '\''
          source "$1"
          source "${1%/*}/cancel-stubs.sh"
          exec 9> "$2/lock"
          flock -n 9 || exit 75
          # A slow start, as a loaded machine has: the bound does not run from the spawn.
          [ "$4" != external ] || sleep 4
          trap "echo outer-trap; exit 143" TERM
          # The enclosing bound runs out when the held command is up, not at a time after the spawn: its own timer (the
          # failsafe) is only the hang guard, and the SIGALRM is what that timer raises.
          outer=$PPID
          ( for ((i = 0; i < 10 * FAILSAFE; i++)); do
              ! cancel_ready "$2/child" || { kill -ALRM "$outer"; break; }
              sleep 0.1
            done ) 9>&- > /dev/null 2>&1 &
          # Leave a scheduling gap before delivering KILL to the surviving group.
          kill() {
            case "$*" in
              "-s KILL -- -"*)
                [ "$SECONDS" -lt "$deadline" ] || { echo "cleanup budget exhausted before group KILL" >&2; return 70; }
                sleep 1.1 ;;
            esac
            builtin kill "$@"
          }
          echo "grace=${LEASE_STOP_GRACE:-unset}"
          [ "$4" != owned ] || PATH="$2/../fork-bin:$PATH"
          HELD_PID="$2/child" LEASE_BOUNDED_PIDFILE="$2/monitor" lease_bounded "$FAILSAFE" "$3"
          echo next-arm
        '\'' _ "$1" "$dir" "$4" "$enclosing"
        if [ "$enclosing" = owned ]; then run_bounded "$@"; else "$@"; fi
      ' _ "$LEASE_TREE/tools/ref/lease.sh" "$enclosing" "$t/nested-$enclosing" "$t/held-profiler" > "$t/nested-$enclosing-stream" 2>&1 &
      rp=$!
      wait "$rp" || RC=$?
      check "bounded-nested-$enclosing-rc" "$RC" 124
      lk=free
      lease_free "$t/nested-$enclosing/lock" 2> /dev/null || lk=held
      check "bounded-nested-$enclosing-lock" "$lk" free
      i=0
      until [ -s "$t/nested-$enclosing-eof" ] || [ "$i" = $((10 * FAILSAFE)) ]; do sleep 0.1; i=$((i + 1)); done
      check "bounded-nested-$enclosing-eof" "$([ -s "$t/nested-$enclosing-eof" ] && echo yes || echo no)" yes
      check "bounded-nested-$enclosing-trap" "$(grep -E '^(outer-trap|next-arm)$' "$t/nested-$enclosing-out")" outer-trap
      check "bounded-nested-$enclosing-cleanup" "$(grep '^\[bound\].*cleanup budget' "$t/nested-$enclosing-out")" ''
      want_grace=unset
      [ "$enclosing" != owned ] || want_grace=4
      check "bounded-nested-$enclosing-grace" "$(grep '^grace=' "$t/nested-$enclosing-out")" "grace=$want_grace"
      if [ -s "$t/nested-$enclosing/monitor" ]; then
        read -r ip < "$t/nested-$enclosing/monitor" || exit 70
        [ "$lk" = free ] || lease_stop "$ip" || exit 70
      fi
      reap_reader "$reader"
    done
    # Keep the Clefvis command lines in a shell beneath the gate's outer timeout.
    for arm in chat tower hidden; do
      printf '%s\n' 'source "$1"' 'BIN=$2 BOUND=60; run=(env)' > "$t/clefvis-$arm" || exit 70
      awk -v arm="$arm" '
        /if .*"\$BIN"/ && index($0, "\"$BIN\" " arm " ") { copying=1 }
        copying { print; if (/; then$/) exit }
      ' "$LEASE_TREE/tools/ref/clefvis/clefvis.sh" >> "$t/clefvis-$arm" || exit 70
      printf '%s\n' ':' 'fi' 'echo next arm' >> "$t/clefvis-$arm" || exit 70
    done
    # The stubs' bound is the failsafe: the TERM ends each one, and a bound that ended one is the line `bounded` prints.
    n=0 BOUND=$FAILSAFE
    # form: the runner calls lease_bounded in its own shell (direct), or takes its output through the
    # capture helper (capture). A runner that captured it with `out=$(lease_bounded …)` is the form this
    # case was made to refuse: the stub and its timeout stay and hold the lease to their bound.
    for form in direct capture startup fork profiler clefvis-chat clefvis-chat-zero clefvis-tower clefvis-tower-zero clefvis-hidden clefvis-hidden-zero ds41-load ds41-load-fork ds41-ours ds41-ref ds41-pp ds41-preheat glm5next-preheat cstate qwen3moe-ours qwen3moe-ref qwen3moe-mem; do
      case $form in ds41-load*)
        if ! bash -c '[ "${BASH_VERSINFO[0]}" -gt 4 ] || { [ "${BASH_VERSINFO[0]}" = 4 ] && [ "${BASH_VERSINFO[1]}" -ge 1 ]; }'; then
          echo "skip bounded-$form: the runner's bash has no exec {fd}<>"
          continue
        fi
        ;;
      esac
      for trp in '' "trap 'echo trap ran; exit 143' TERM;"; do
        n=$((n + 1))
        funcs=''
        case $form in
          direct | fork) call='lease_bounded "$BOUND" "$3" "$4"' ;;
          capture) call='lease_out_init; echo "capture dir $LEASE_OUT_DIR"; lease_capture "$BOUND" "$3" "$4"' ;;
          startup) call='source "$7"; lease_bounded "$BOUND" "$3" "$4"' ;;
          clefvis-*) call='lease_bounded "$BOUND" bash "$5" "$1" "$3"' ;;
          profiler) call='source "$6"; CMD=(env "BLOOMERY_REF_MODEL=unused" timeout --kill-after=10 "$BOUND" "$TEST_BIN"); d=6 out=$TEST_PID LEASE_BOUNDED_PIDFILE=$TEST_PID.monitor; source "$5"' ;;
          ds41-load*) call='source "$6"; source "$LEASE_TREE/tools/ref/load-groups.sh"; lg_cmd() { LG_CMD=("$TEST_BIN" "$TEST_PID"); LG_ENV=(); }; ARMS=(stub); lg_process 1 0' ;;
          ds41-ours | qwen3moe-ours) call='source "$5"; source "$6"; ours_arm 0 1' ;;
          ds41-ref | qwen3moe-ref) call='source "$5"; source "$6"; ref_arm stub 6 1' ;;
          ds41-pp) call='source "$5"; source "$6"; ref_arm pp 6 1' ;;
          ds41-preheat) call='source "$5"; source "$6"; PH_DIR=$TEST_PID.ranges GGUF_RANGES=$8; ref_arm stub 6 1' ;;
          glm5next-preheat) call='source "$5"; source "$6"; PH_DIR=$TEST_PID.ranges GGUF_RANGES=$8; A_PHK=(1); A_LABEL=(stub); preheat_arm 0' ;;
          cstate) call='source "$6"; ROUNDS=1 STATE=stub KEEP="."; source "$5" "$TEST_BIN" "$TEST_PID"' ;;
          qwen3moe-mem) call='source "$5"; source "$6"; A_MEM=(1); ours_arm 0 1' ;;
        esac
        case $form in ds41-*) funcs=$t/ds41-arm-functions ;; qwen3moe-*) funcs=$t/qwen3moe-arm-functions ;; glm5next-*) funcs=$t/glm5next-arm-functions ;; cstate) funcs=$t/cstate-arms ;; esac
        bpath=$t/tbin:$PATH test_bin=$t/held
        case $form in *fork) bpath=$t/fork-bin:$bpath ;; profiler) funcs=$t/profiler-arm test_bin=$t/held-profiler ;; esac
        term_status=7
        case $form in
          clefvis-*) arm=${form#clefvis-}; funcs=$t/clefvis-${arm%%-*} ;;
        esac
        case $form in clefvis-*-zero) term_status=0 ;; esac
        mkfifo "$t/bstream$n" || exit 70
        { cat "$t/bstream$n" > "$t/bout$n" && echo eof > "$t/beof$n"; } &
        reader=$!
        HELD_TERM=$term_status BOUND=$BOUND HELD_PID="$t/held$n.pid" START_READY="$t/gap$n" START_RELEASE="$t/go$n" PATH="$bpath" \
          bash -c "source \"\$1\" && exec 9> \"\$2\" && flock -n 9 && { $trp $call; echo next arm; }" \
          _ "$LEASE_TREE/tools/ref/lease.sh" "$t/blease$n" "$test_bin" "$t/held$n.pid" \
          "$funcs" "$t/depth-arm-harness" "$t/startup-gate-bound.sh" "$t/held-preheat.py" > "$t/bstream$n" 2>&1 &
        rp=$!
        # Sleeping is a readiness observation, not a permanent process state.
        i=0 ready=no
        until { cancel_ready "$t/held$n.pid" && { [ "$form" != startup ] || [ -s "$t/gap$n" ]; } && ready=yes; } || ! cancel_alive "$rp" || [ "$i" = $((10 * FAILSAFE)) ]; do
          sleep 0.1
          i=$((i + 1))
        done
        check "bounded-$form-ready${trp:+-trap}" "$ready" yes
        kill -TERM "$rp" 2> /dev/null
        [ "$form" != startup ] || { check "bounded-startup-gap${trp:+-trap}" "$(cat "$t/gap$n")" gap; touch "$t/go$n"; }
        RC=0
        wait "$rp" || RC=$?
        left='' sp=''
        if [ -s "$t/held$n.pid" ]; then
          read -r sp ip < "$t/held$n.pid"
          # An ended process not yet reaped (a zombie) holds nothing.
          ! cancel_alive "$sp" || left="$left stub"
          ! cancel_alive "$ip" || left="$left timeout"
        fi
        [ "$form" != profiler ] || check "bounded-profiler-pid${trp:+-trap}" "$(cat "$t/held$n.pid.monitor")" "$ip"
        lk=free
        lease_free "$t/blease$n" 2> /dev/null || lk=held
        i=0
        until [ -s "$t/beof$n" ] || [ "$i" = $((10 * FAILSAFE)) ]; do sleep 0.1; i=$((i + 1)); done
        check "bounded-$form-eof${trp:+-trap}" "$([ -s "$t/beof$n" ] && echo yes || echo no)" yes
        cdir=$(sed -n 's/^capture dir //p' "$t/bout$n")
        logs=("$t/bout$n")
        [ "$form" != profiler ] || logs+=("$t/held$n.pid.txt")
        # The bound ending the stub is the line `bounded` prints for timeout's 124: the TERM, not the bound, ended it.
        # PIN(2026-10-19): replaces `ended before the 20 s bound`, a wall reading that a loaded host fails with no fault in the
        # runner. The bound is the failsafe now and the assertion is that its cut-off line is absent: a stub the bound ended
        # prints it, so the TERM ended the stub at any load.
        OUT="stub ran: $([ -n "$sp" ] && echo yes || echo no), left:${left:- none}, lease: $lk, bound: $(cat "${logs[@]}" 2> /dev/null | grep -q '^\[bound\] .* cut off at its ' && echo reached || echo not reached), out: [$(grep -hE '^(trap ran|next arm)$' "${logs[@]}" | tr '\n' ' ')]"
        cfix=''
        [ "$form" != capture ] || { cfix=', capture dir: removed'; [ -n "$cdir" ] && [ ! -e "$cdir" ] && OUT="$OUT, capture dir: removed" || OUT="$OUT, capture dir: left"; }
        check "bounded-$form-term${trp:+-trap}-rc" "$RC" 143
        matches "bounded-$form-term${trp:+-trap}" "^stub ran: yes, left: none, lease: free, bound: not reached, out: \[${trp:+trap ran }\]${cfix}\$" "$OUT"
        if [ -n "$left" ]; then
          if kill -0 "$ip" 2> /dev/null; then lease_stop "$ip" || :; fi
          if kill -0 "$sp" 2> /dev/null; then lease_stop "$sp" || :; fi
        fi
        reap_reader "$reader"
      done
    done
    # The real memory scope must wait through a second TERM and return its late child's code.
    source "$t/qwen3moe-arm-functions"
    BOUND_LIB="$LEASE_TREE/tools/gate-bound.sh" HELD_PID="$t/scope.pid" bash -c "$MEM_SCOPE_SCRIPT" -- "$t/held" > "$t/scope.log" 2>&1 &
    rp=$!
    i=0 ready=no
    until { cancel_ready "$t/scope.pid" && ready=yes; } || ! cancel_alive "$rp" || [ "$i" = $((10 * FAILSAFE)) ]; do sleep 0.1; i=$((i + 1)); done
    check bounded-mem-scope-ready "$ready" yes
    kill -TERM "$rp"
    sleep 0.1
    kill -TERM "$rp" 2> /dev/null || :
    RC=0
    wait "$rp" || RC=$?
    check bounded-mem-scope-rc "$RC" 7
    read -r sp ip < "$t/scope.pid"
    check bounded-mem-scope-child-gone "$(cancel_alive "$sp" && echo no || echo yes)" yes
    if kill -0 "$sp" 2> /dev/null; then lease_stop "$sp" || :; fi
    # Cancel profiling during record, before the decoder PID is assigned and during annotate/callers;
    # failed decoders report their code and the last 20 log lines.
    perf='perf-decode'
    awk '/^trap .* EXIT$/ { print; found++ } END { if (found != 1) exit 1 }' \
      "$LEASE_TREE/tools/ref/$perf.sh" > "$t/perf-exit" || exit 70
    for child_status in 0 23; do
      for cleanup_rc in 0 70; do
        RC=0
        bash -c '
          source "$4/tools/gate-bound.sh"
          source "$1"
          BG_LIVE=1 BG_PID=unused cleanup_rc=$2
          lease_stop() { return "$cleanup_rc"; }
          lease_out_clean() { echo clean; }
          exit "$3"
        ' _ "$t/perf-exit" "$cleanup_rc" "$child_status" "$LEASE_TREE" > "$t/perf-exit.log" 2>&1 || RC=$?
        want=$child_status
        [ "$cleanup_rc" = 0 ] || want=$cleanup_rc
        check "bounded-perf-exit-$child_status-cleanup-$cleanup_rc-rc" "$RC" "$want"
        check "bounded-perf-exit-$child_status-cleanup-$cleanup_rc-clean" "$(cat "$t/perf-exit.log")" clean
      done
    done
    mkdir -p "$t/perf-tree/tools/ref" "$t/perf-bin"
    cp "$LEASE_TREE/tools/ref/$perf.sh" "$t/perf-tree/tools/ref/"
    printf '%s\n' 'MODEL=unused REF_TOKENS=0' > "$t/perf-tree/tools/ref/ref-paths.sh"
    # The startup phase delivers TERM with the owner's traps set but before the decoder's pid is assigned: the owner's launch
    # with a TERM to its own shell between the fork and `bg_pid=$!`.
    cat > "$t/perf-tree/tools/ref/lease.sh" << 'EOF'
source "$STUB_PERF_LEASE"
lease_take() { exec 9> "$STUB_PERF_LOCK"; flock -n 9; }
witness() { :; }
if [ "${STUB_PERF_PHASE:-}" = startup ]; then
  eval "$(declare -f bounded_bg | sed 's/bg_pid=\$!/kill -TERM $$; bg_pid=$!/')"
fi
EOF
    cat > "$t/perf-bin/decoder" << 'EOF'
#!/bin/sh
echo 'step '
case $STUB_PERF_PHASE in
  record | fork | startup) exec "$STUB_PERF_HELD" "$STUB_PERF_PID" ;;
esac
echo "$$ $PPID" > "$STUB_PERF_PID"
while [ ! -e "$STUB_PERF_GO" ]; do sleep 0.01; done
if [ "${STUB_DECODE_RC:-0}" != 0 ]; then
  i=1
  while [ "$i" -le 24 ]; do echo "decode line $i"; i=$((i + 1)); done
fi
echo ' 0 0 1.0 '
echo 'decode steps in 1 s, per step mean 1.0 ms'
exit "${STUB_DECODE_RC:-0}"
EOF
    cat > "$t/perf-bin/perf" << 'EOF'
#!/bin/sh
echo "$1" >> "$STUB_PERF_CALLS"
case $1 in
  record)
    case $STUB_PERF_PHASE in record | fork | startup) exec "$STUB_PERF_HELD" "$STUB_PERF_RECORD" ;; esac
    touch "$STUB_PERF_GO"
    ;;
  script) echo '0 stub' ;;
  annotate | report)
    while [ "$#" -gt 1 ]; do
      case "$1:$2" in -s:next | -S:next) exit 0 ;; esac
      shift
    done
    exec "$STUB_PERF_HELD" "$STUB_PERF_RECORD"
    ;;
  *) exit 64 ;;
esac
EOF
    # The PID file supplies the timeout-child lookup on every host, so the test needs no /proc.
    cat > "$t/perf-bin/awk" << 'EOF'
#!/bin/sh
case ${2:-} in
  /proc/*/task/*/children)
    read -r child parent < "$STUB_PERF_PID" || exit 1
    [ "$2" = "/proc/$parent/task/$parent/children" ] || exit 1
    echo "$child"
    ;;
  *) exec /usr/bin/awk "$@" ;;
esac
EOF
    cat > "$t/perf-bin/mktemp" << 'EOF'
#!/bin/sh
if [ "$*" = '-d /tmp/perf-decode.XXXXXX' ]; then
  exec /usr/bin/mktemp -d "$STUB_PERF_DIR/out.XXXXXX"
fi
exec /usr/bin/mktemp "$@"
EOF
    chmod +x "$t/perf-bin/"*
    # perf-own-timeout: the cleanup's identity check. A real timeout's child vouches for it; an orphan's recorded parent
    # (1, or a live subreaper above 1, here a process outside the stub's group) and a gone stub do not.
    tdir=$t/own-timeout
    mkdir "$tdir"
    PATH="$t/tbin:$PATH" timeout 30 sh -c 'echo "$$ $PPID" > "$1"; exec sleep 30' _ "$tdir/real" &
    own_tp=$!
    sleep 30 &
    own_stub=$!
    sleep 30 &
    own_reaper=$!
    i=0
    until [ -s "$tdir/real" ] || [ "$i" = 100 ]; do sleep 0.1; i=$((i + 1)); done
    read -r own_sp own_ip < "$tdir/real" || own_sp='' own_ip=''
    got=''
    for c in "real:$own_sp:$own_ip" "subreaper:$own_stub:$own_reaper" "init:$own_stub:1" "zero:$own_stub:0" \
      "empty:$own_stub:" "gone:999999999:$own_tp"; do
      IFS=: read -r name a b <<< "$c"
      if perf_own_timeout "$a" "$b"; then got="$got $name=ours"; else got="$got $name=no"; fi
    done
    check perf-own-timeout "$got" " real=ours subreaper=no init=no zero=no empty=no gone=no"
    kill "$own_tp" "$own_stub" "$own_reaper" 2> /dev/null
    wait "$own_tp" "$own_stub" "$own_reaper" 2> /dev/null
    for phase in record fork startup annotate callers fail bound; do
      # A path holding `next`, `-s next` and `-S next` checks that the stub skips only the `next` symbol argument.
      pdir="$t/perf-next -s next -S next $phase"
      mkdir "$pdir"
      bpath=$t/perf-bin:$PATH
      [ "$phase" != fork ] || bpath=$t/fork-bin:$bpath
      annotate='' callers='' decode_rc=0
      case $phase in
        annotate) annotate='stub next' ;;
        callers) callers='stub next' ;;
        fail) decode_rc=23 ;;
        bound) decode_rc=124 ;;
      esac
      cp "$LEASE_TREE/tools/ref/$perf.sh" "$t/perf-tree/tools/ref/$perf.sh"
      STUB_PERF_LEASE="$LEASE_TREE/tools/ref/lease.sh" STUB_PERF_LOCK="$pdir/lease" \
        STUB_PERF_HELD="$t/held" STUB_PERF_PID="$pdir/decoder.pid" STUB_PERF_RECORD="$pdir/record.pid" \
        STUB_PERF_PHASE=$phase STUB_PERF_CALLS="$pdir/calls" STUB_DECODE_RC=$decode_rc \
        STUB_PERF_GO="$pdir/go" \
        BLOOMERY_DECODE_BIN="$t/perf-bin/decoder" STUB_PERF_DIR="$pdir" BLOOMERY_ARM_BOUND=$BOUND \
        PERF_ANNOTATE=$annotate PERF_CALLERS=$callers PERF_KEEP=1 \
        PATH="$bpath" bash "$t/perf-tree/tools/ref/$perf.sh" > "$pdir/log" 2> "$pdir/err" &
      rp=$!
      if [ "$phase" != startup ] && [ "$decode_rc" = 0 ]; then
        i=0 ready=no decoder_ready=yes
        case $phase in record | fork) decoder_ready=no ;; esac
        until {
          [ "$ready" = yes ] || { cancel_ready "$pdir/record.pid" && ready=yes; }
          [ "$decoder_ready" = yes ] || { cancel_ready "$pdir/decoder.pid" && decoder_ready=yes; }
          [ "$ready" = yes ] && [ "$decoder_ready" = yes ];
        } || ! cancel_alive "$rp" || [ "$i" = $((10 * FAILSAFE)) ]; do sleep 0.1; i=$((i + 1)); done
        check "bounded-perf-$phase-ready" "$ready" yes
        [ "$ready" = yes ] || sed 's/^/  err: /' "$pdir/err" >&2
        case $phase in record | fork)
          check "bounded-perf-$phase-decoder-ready" "$decoder_ready" yes
          ;;
        esac
        lk=free
        lease_free "$pdir/lease" 2> /dev/null || lk=held
        check "bounded-perf-$phase-lease-held" "$lk" held
        kill -TERM "$rp" 2> /dev/null
      fi
      RC=0
      wait "$rp" || RC=$?
      if [ "$decode_rc" != 0 ]; then
        check "bounded-perf-$phase-rc" "$RC" "$decode_rc"
        matches "bounded-perf-$phase-reason" "^decode exited $decode_rc: " "$(cat "$pdir/err")"
        matches "bounded-perf-$phase-tail" '^decode steps in 1 s, per step mean 1.0 ms$' "$(cat "$pdir/err")"
        matches "bounded-perf-$phase-tail-first" '^decode line 7$' "$(cat "$pdir/err")"
        check "bounded-perf-$phase-tail-lines" "$(grep -cE '^decode line |^ 0 |^decode steps in ' "$pdir/err")" 20
        continue
      fi
      check "bounded-perf-$phase-term-rc" "$RC" 143
      left=''
      for child in decoder record; do
        if [ -s "$pdir/$child.pid" ]; then
          read -r sp ip < "$pdir/$child.pid"
          # An ended process not yet reaped (a zombie) holds nothing.
          ! cancel_alive "$sp" || left="$left $child"
          ! { perf_own_timeout "$sp" "$ip" && cancel_alive "$ip"; } || left="$left $child-timeout"
        fi
      done
      lk=free
      lease_free "$pdir/lease" 2> /dev/null || lk=held
      # The bound ending a stub is the line `bounded` prints for timeout's 124: the TERM, not the bound, ended it.
      # PIN(2026-10-19): the same replacement as `bounded-$form-term` above (was `ended before the 20 s bound`).
      check "bounded-perf-$phase-term" "left:${left:- none}, lease: $lk, bound: $(cat "$pdir/err" "$pdir/log" 2> /dev/null | grep -q '^\[bound\] .* cut off at its ' && echo reached || echo not reached)" \
        "left: none, lease: free, bound: not reached"
      check "bounded-perf-$phase-stopped" "$(grep -c '^\[perf\] kept ' "$pdir/log")" 0
      [ "$phase" != startup ] || check bounded-perf-startup-no-perf "$([ -s "$pdir/calls" ] && echo called || echo none)" none
      # Signal only a survivor, after the assertions, including on an unfixed runner.
      if [ -n "$left" ]; then
        for child in decoder record; do
          if [ -s "$pdir/$child.pid" ]; then
            read -r sp ip < "$pdir/$child.pid"
            if perf_own_timeout "$sp" "$ip"; then lease_stop "$ip" || :; fi
            if kill -0 "$sp" 2> /dev/null; then lease_stop "$sp" || :; fi
          fi
        done
      fi
    done
    RC=0
    lease_capture "$FAILSAFE" sh -c 'echo out; echo err >&2; exit 3' || RC=$?
    check bounded-capture-rc "$RC" 3
    check bounded-capture-out "$LEASE_OUT" "$(printf 'out\nerr')"
    check bounded-capture-exit-trap "$(trap -p EXIT)" $'trap -- \'rm -rf "$t"\nlease_out_clean\' EXIT'
    # An EXIT handler that exits would skip the cleanup appended after it: the init refuses it by name and makes no directory;
    # one that calls lease_out_clean before its exit is accepted, and its directory is gone when it has exited.
    OUT=$(bash -c 'source "$1"; trap "echo handler; exit 5" EXIT; rc=0; lease_out_init || rc=$?; echo "init=$rc dir=[$LEASE_OUT_DIR]"; trap - EXIT' \
      _ "$LEASE_TREE/tools/ref/lease.sh" 2>&1)
    matches bounded-out-exit-handler-refused '^init=70 dir=\[\]$' "$OUT"
    matches bounded-out-exit-handler-named "the runner's EXIT handler exits, so the capture directory's cleanup" "$OUT"
    RC=0
    bash -c 'source "$1"; trap "lease_out_clean; exit 5" EXIT; lease_out_init || exit 70; echo "$LEASE_OUT_DIR" > "$2"; exit 0' \
      _ "$LEASE_TREE/tools/ref/lease.sh" "$t/exit-handler.dir" > /dev/null 2>&1 || RC=$?
    check bounded-out-exit-handler-rc "$RC" 5
    check bounded-out-exit-handler-clean "$([ -d "$(cat "$t/exit-handler.dir" 2> /dev/null)" ] && echo left || echo gone)" gone
    # A file a caller keeps in the directory (the stderr file of LEASE_BOUNDED_ERR) goes with it, and under the runner's set -e the
    # cleanup leaves the runner's exit status alone.
    RC=0
    bash -c 'set -e; source "$1"; lease_out_init; : > "$LEASE_OUT_DIR/err"; echo "$LEASE_OUT_DIR" > "$2"; exit 0' \
      _ "$LEASE_TREE/tools/ref/lease.sh" "$t/stray.dir" > /dev/null 2>&1 || RC=$?
    check bounded-out-stray-file-rc "$RC" 0
    cdir=$(cat "$t/stray.dir" 2> /dev/null)
    check bounded-out-stray-file-clean "$([ -n "$cdir" ] && [ ! -e "$cdir" ] && echo removed || echo left)" removed
    cat > "$t/exit-trap-runner" << 'EOF'
source "$1"
TRAP_READS=$3.reads
trap() {
  if [ "$*" = '-p EXIT' ]; then printf "%s\n" "$BASH_SUBSHELL" >> "$TRAP_READS"; fi
  builtin trap "$@"
}
trap 'printf "%s\n" "runner'\''s trap" > "$2"
printf "%s\n" kept >> "$2"' EXIT
RETURN_ARGS=$3.args
set -T
trap 'if [ "${FUNCNAME[0]}" = lease_out_init ]; then printf "%s\n" "$#" >> "$RETURN_ARGS"; fi' RETURN
lease_capture "$FAILSAFE" true
lease_out_init
echo "$LEASE_OUT_DIR" > "$3"
EOF
    RC=0
    lease_bounded "$FAILSAFE" bash "$t/exit-trap-runner" "$LEASE_TREE/tools/ref/lease.sh" \
      "$t/exit-marker" "$t/exit-dir" > "$t/exit-log" 2>&1 || RC=$?
    check bounded-capture-quoted-exit-rc "$RC" 0
    check bounded-capture-quoted-exit-ran "$(cat "$t/exit-marker")" "$(printf "runner's trap\nkept")"
    check bounded-capture-exit-trap-shell "$(cat "$t/exit-dir.reads")" "$(printf '0\n0')"
    check bounded-capture-exit-positional "$(cat "$t/exit-dir.args")" "$(printf '0\n0')"
    cdir=$(cat "$t/exit-dir")
    check bounded-capture-quoted-exit-clean "$([ -n "$cdir" ] && [ ! -e "$cdir" ] && echo removed || echo left)" removed
    cat > "$t/comment-exit-runner" << 'EOF'
source "$1"
trap 'echo runner > "$2" # trailing comment' EXIT
lease_capture "$FAILSAFE" true
echo "$LEASE_OUT_DIR" > "$3"
EOF
    RC=0
    lease_bounded "$FAILSAFE" bash "$t/comment-exit-runner" "$LEASE_TREE/tools/ref/lease.sh" \
      "$t/comment-marker" "$t/comment-dir" > "$t/comment-log" 2>&1 || RC=$?
    check bounded-capture-comment-exit-rc "$RC" 0
    check bounded-capture-comment-exit-ran "$(cat "$t/comment-marker")" runner
    cdir=$(cat "$t/comment-dir")
    check bounded-capture-comment-exit-clean "$([ -n "$cdir" ] && [ ! -e "$cdir" ] && echo removed || echo left)" removed
    RC=0
    lease_capture "$FAILSAFE" bash -c '
      set -u
      source "$1"
      mktemp() { return 1; }
      rc=0
      lease_capture "$FAILSAFE" true || rc=$?
      printf "rc=%s out=[%s]\n" "$rc" "$LEASE_OUT"
    ' _ "$LEASE_TREE/tools/ref/lease.sh" || RC=$?
    check bounded-capture-init-failure-rc "$RC" 0
    check bounded-capture-init-failure-output "$LEASE_OUT" 'rc=70 out=[]'
    RC=0
    lease_filter "$FAILSAFE" stdout "$t/filter-both" cat -- sh -c 'echo out; echo err >&2; exit 3' || RC=$?
    check bounded-filter-command-rc "$RC" 3
    check bounded-filter-combined-output "$(cat "$t/filter-both")" "$(printf 'out\nerr')"
    RC=0
    lease_filter "$FAILSAFE" stderr "$t/filter-stderr" cat -- sh -c 'echo out; echo err >&2; exit 3' || RC=$?
    check bounded-filter-stderr-rc "$RC" 3
    check bounded-filter-stdout "$(cat "$LEASE_OUT_FILE")" out
    check bounded-filter-stderr "$(cat "$t/filter-stderr")" err
    RC=0
    lease_filter "$FAILSAFE" stdout "$t/filter-failed" sh -c 'cat; exit 4' -- echo out || RC=$?
    check bounded-filter-reader-rc "$RC" 4
    # lease_reader_wait: a reader whose writer never opened its FIFO is stopped at the drain bound, by name, status 74 (a
    # plain `wait` on it hangs); a reader that ended by itself gives its own status. Only a hang reaches the case's 40 s bound.
    RC=0
    lease_bounded 40 bash -c '
      source "$1"
      mkfifo "$2/orphan.fifo" || exit 70
      cat "$2/orphan.fifo" > "$2/orphan.out" &
      reader=$!
      s0=$SECONDS rc=0
      LEASE_FILTER_DRAIN=2 lease_reader_wait "$reader" "the orphan reader" || rc=$?
      echo "rc=$rc waited=$((SECONDS - s0))"
      if kill -0 "$reader" 2> /dev/null; then echo reader=alive; else echo reader=gone; fi
      sh -c "exit 3" &
      rc=0
      LEASE_FILTER_DRAIN=2 lease_reader_wait "$!" "an ended reader" || rc=$?
      echo "ended=$rc"
    ' _ "$LEASE_TREE/tools/ref/lease.sh" "$t" > "$t/orphan.log" 2>&1 || RC=$?
    check lease-reader-wait-script-rc "$RC" 0
    matches lease-reader-wait-orphan-rc '^rc=74 waited=[0-9]+$' "$(cat "$t/orphan.log")"
    matches lease-reader-wait-orphan-named '^\[lease\] the orphan reader \(pid [0-9]+\) still running 2 s after its writer ended: its FIFO got no write end, stopping it \(rc 74\)$' "$(cat "$t/orphan.log")"
    matches lease-reader-wait-orphan-gone '^reader=gone$' "$(cat "$t/orphan.log")"
    matches lease-reader-wait-ended-status '^ended=3$' "$(cat "$t/orphan.log")"
    RC=0
    lease_bounded "$FAILSAFE" bash -c 'source "$1"; lease_filter 0600 stdout "$2" cat -- true' \
      _ "$LEASE_TREE/tools/ref/lease.sh" "$t/refused-filter" > "$t/refused-filter-log" 2>&1 || RC=$?
    check bounded-filter-refused-rc "$RC" 64
    check bounded-filter-refused-no-reader "$([ -e "$t/refused-filter" ] && echo created || echo absent)" absent
    RC=0
    dma='dma-dram-share'
    env BLOOMERY_HOST_BOUND=0600 bash "$LEASE_TREE/tools/ref/$dma.sh" --parse-only \
      > "$t/refused-dma-log" 2>&1 || RC=$?
    check dma-leading-zero-bound-rc "$RC" 64
    cat > "$t/filter-open-runner" << 'EOF'
source "$1"
eval "$(sed -n '/^lease_filter() {/,/^}/p' "$1" | awk '
  { print }
  $0 == "  \"${filter[@]}\" 9>&- < \"$LEASE_OUT_FIFO\" > \"$output\" &" {
    print "  echo \"$! $LEASE_OUT_FIFO\" > \"$TEST_READY\""
    print "  while [ ! -e \"$TEST_RELEASE\" ]; do sleep 0.01 9>&-; done"
  }
')"
exec 9> "$2"
flock -n 9 || exit 75
case $TEST_TRAP in
  exit) trap 'echo trap ran; exit 143' TERM ;;
  return) trap 'echo trap ran' TERM ;;
esac
saved=$(trap -p TERM)
rc=0
lease_filter "$FAILSAFE" stdout "$3" cat -- true || rc=$?
echo "filter=$rc"
[ "$(trap -p TERM)" != "$saved" ] || echo restored
EOF
    for trp in none exit return; do
      RC=0
      OUT=$(python3 - "$LEASE_TREE/tools/ref/lease.sh" "$t" "$trp" "$FAILSAFE" << 'PY'
import errno
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

source, root, mode, failsafe = sys.argv[1:]
failsafe = float(failsafe)
# Every wait below ends when its event does; this is only the hang guard, which a loaded machine's slow start must not reach.
prefix = Path(root) / ("filter-" + mode)
ready, release = Path(str(prefix) + ".ready"), Path(str(prefix) + ".release")
fifo_link = str(prefix) + ".fifo"
env = dict(os.environ, TEST_READY=str(ready), TEST_RELEASE=str(release), TEST_TRAP=mode)
with open(str(prefix) + ".out", "w") as output:
    runner = subprocess.Popen(["bash", str(Path(root) / "filter-open-runner"), source,
                               str(prefix) + ".lock", str(prefix) + ".filtered"],
                              stdout=output, stderr=subprocess.PIPE, env=env)
    try:
        deadline = time.monotonic() + failsafe
        while not ready.exists() or not ready.read_text().strip():
            if time.monotonic() >= deadline:
                raise RuntimeError("filter reader did not reach its startup gap")
            time.sleep(0.01)
        reader, fifo = ready.read_text().split()
        # Keep a FIFO name for cleanup after the assertions: opening its writer lets an orphan
        # finish normally, without the test sending the reader a signal.
        os.link(fifo, fifo_link)
        runner.send_signal(signal.SIGTERM)
        time.sleep(0.1)
        release.touch()
        rc = runner.wait(timeout=failsafe)
        rc = 128 - rc if rc < 0 else rc
        try:
            os.kill(int(reader), 0)
            state = "alive"
        except ProcessLookupError:
            state = "gone"
        eof = False
        deadline = time.monotonic() + failsafe
        while time.monotonic() < deadline:
            if select.select([runner.stderr], [], [], max(0, deadline - time.monotonic()))[0]:
                if not os.read(runner.stderr.fileno(), 4096):
                    eof = True
                    break
        text = Path(str(prefix) + ".out").read_text()
        expected = {"none": "", "exit": "trap ran\n",
                    "return": "trap ran\nfilter=143\nrestored\n"}[mode]
        print(f"runner={rc} reader={state} stderr={'eof' if eof else 'open'} "
              f"caller={'kept' if text == expected else repr(text)}")
        sys.exit(0 if rc == (0 if mode == "return" else 143) and state == "gone"
                 and eof and text == expected else 1)
    finally:
        release.touch()
        if runner.poll() is None:
            runner.terminate()
            runner.wait(timeout=failsafe)
        try:
            os.close(os.open(fifo_link, os.O_WRONLY | os.O_NONBLOCK))
        except OSError as error:
            if error.errno not in (errno.ENXIO, errno.ENOENT):
                raise
        runner.stderr.close()
PY
      ) || RC=$?
      check "bounded-filter-open-term-$trp-rc" "$RC" 0
      check "bounded-filter-open-term-$trp-reader" "$OUT" \
        "runner=$([ "$trp" = return ] && echo 0 || echo 143) reader=gone stderr=eof caller=kept"
      state=free
      lease_free "$t/filter-$trp.lock" 2> /dev/null || state=held
      check "bounded-filter-open-term-$trp-lease" "$state" free
    done
    for s in TERM HUP; do
      case $s in TERM) want=143 ;; HUP) want=129 ;; esac
      for errexit in off on; do
        RC=0
        bash -c '
          source "$1"
          [ "$4" = off ] || set -e
          reaped_signal=$3
          set -T
          trap '\''if [ "${FUNCNAME[0]:-}" = lease_filter ] &&
            [ "$BASH_COMMAND" = "trap - TERM INT HUP" ] && [ -z "$reader" ]; then
              trap - DEBUG
              kill -s "$reaped_signal" $$
            fi'\'' DEBUG
          lease_filter "$FAILSAFE" stdout "$2" cat -- true
          echo NEXT_ARM_STARTED
        ' _ "$LEASE_TREE/tools/ref/lease.sh" "$t/reaped-filter" "$s" "$errexit" \
          > "$t/reaped-filter.log" 2>&1 || RC=$?
        check "bounded-filter-reaped-$s-$errexit-rc" "$RC" "$want"
        check "bounded-filter-reaped-$s-$errexit-no-next-arm" "$(grep -c NEXT_ARM_STARTED "$t/reaped-filter.log")" 0
      done
    done
    mkdir -p "$t/expert-tree/tools/ref"
    expert='expert-union-dump'
    cp "$LEASE_TREE/tools/ref/$expert.sh" "$t/expert-tree/tools/ref/"
    printf '%s\n' 'MODEL=unused' 'REF_PROMPTS=$STUB_EXPERT_PROMPTS' > "$t/expert-tree/tools/ref/ref-paths.sh"
    printf '%s\n' 'DECODE_BIN=$STUB_EXPERT_BIN' 'LEASE_ARM_BOUND=10' \
      'lease_take() { :; }' 'lease_bounded() { shift; "$@"; }' > "$t/expert-tree/tools/ref/lease.sh"
    cat > "$t/expert-bin" << 'EOF'
#!/bin/sh
while [ "$#" -gt 0 ]; do
  if [ "$1" = --tokens ]; then tokens=$2; break; fi
  shift
done
echo "$tokens" >> "$STUB_EXPERT_CALLS"
[ "$tokens" != 2 ] || exit 3
echo 'generated 7'
EOF
    chmod +x "$t/expert-bin"
    printf 'first\tstub\t1\nsecond\tstub\t2\nthird\tstub\t3\n' > "$t/expert-prompts"
    RC=0
    lease_bounded "$FAILSAFE" env STUB_EXPERT_BIN="$t/expert-bin" STUB_EXPERT_PROMPTS="$t/expert-prompts" \
      STUB_EXPERT_CALLS="$t/expert-calls" bash "$t/expert-tree/tools/ref/$expert.sh" \
      "$t/expert-out" > "$t/expert-log" 2>&1 || RC=$?
    check expert-dump-failed-prompt-rc "$RC" 1
    check expert-dump-stops-at-failure "$(cat "$t/expert-calls")" "$(printf '1\n2')"
    check expert-dump-first-collected "$(cat "$t/expert-out/first.gen")" 'generated 7'
    matches expert-dump-names-failure '^prompt second failed$' "$(cat "$t/expert-log")"
    check bounded-stdin "$(printf 'stdin reaches it\n' | lease_bounded "$FAILSAFE" cat 2>&1)" 'stdin reaches it'
  else
    echo "skip lease_bounded: no flock(1) and no tools/ref/card-tests/bin/flock stand-in"
  fi
  # ---- end lease_bounded ----
  # ---- the witness fields' variables ----
  # witness refuses by name, before any line, a field whose variable the runner did not set.
  OUT=$(WITNESS=(head table); DIR=/d; DEV=sda; unset SRC; witness pre 2>&1); RC=$?
  check needs-refused-rc "$RC" 64
  matches needs-refused-line '^witness: the runner did not set the variables its fields read \(field:variable\): table:SRC$' "$OUT"
  check needs-refused-nothing-printed "$(printf '%s\n' "$OUT" | grep -c -- '--- witness')" 0
  OUT=$(WITNESS=(head table); DIR=/d; SRC=/dev/sda1; DEV=sda; witness pre 2>&1); RC=$?
  check needs-set-rc "$RC" 0
  matches needs-set-line '^table: /d on /dev/sda1 \(block device sda\)$' "$OUT"
  # Every runner under tools/ref that lists a field assigns that field's variables, itself or in a file it
  # sources from tools/ref (a box run is the only other place this would show, at the first witness).
  # MODEL is the profile's (tools/ref/models/<profile>.sh through ref-paths.sh), so only witness checks it.
  for f in "$LEASE_TREE"/tools/ref/*.sh; do
    w=$(grep -h '^[[:space:]]*WITNESS=(' "$f" | tr '\n' ' ')
    [ -n "$w" ] || continue
    srcs=("$f")
    for s in $(grep -E '^[[:space:]]*(\.|source) ' "$f" | grep -oE '/[a-z0-9-]+\.sh' | sort -u); do
      # lease.sh sets none of them; its own self-test's assignments above would read as the runner's.
      [ "$s" != /lease.sh ] && [ -e "$LEASE_TREE/tools/ref$s" ] && srcs+=("$LEASE_TREE/tools/ref$s")
    done
    miss=
    for field in $(printf '%s\n' "$w" | grep -oE '\(.*\)' | tr -d '()'); do
      for v in $(__witness_needs "$field"); do
        [ "$v" != MODEL ] || continue
        grep -Eq "(^|[[:space:];(|&])(local |export |readonly )?$v=" "${srcs[@]}" || miss+=" $field:$v"
      done
    done
    check "needs-assigned-${f##*/}" "${miss# }" ''
  done
  # ---- end the witness fields' variables ----
  echo "self-test: $([ "$fails" = 0 ] && echo ok || echo FAIL) ($fails failures)"
  [ "$fails" = 0 ]
  exit
fi
