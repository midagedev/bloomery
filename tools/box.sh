#!/usr/bin/env bash
# bloomery — 박스(워크스테이션)에서 빌드·실행하는 러너.
# 소스 트리를 박스의 ~/repo/bloomery로 rsync한 뒤 인자를 그 디렉터리에서 실행한다.
# 환경(nightly, LLVM 21 타르볼, CUDA 13.3, 3090 핀)은 박스의 ~/bloomery-env.sh가 소유한다.
# 데이터·참조 바이너리 디렉터리는 BLOOMERY_DATA 하나가 소유한다. 병렬 트랙은 이 값과 REMOTE만 바꾼다.
#   tools/box.sh cargo oxide doctor
#   tools/box.sh cargo oxide run q3k_gemv --arch sm_86
#   tools/box.sh --hold up <owner> [reason…] | down <owner>   the hold on this side (below); `just box-hold`
#   tools/box.sh --tree-id [DIR]                             the id a queued call gives DIR's tree (default: this tree)
#   tools/box.sh --self-test [SCRIPT]                        the hold's rules, the sync's skip and the connection sharing against
#                                                            a stub ssh and rsync, no box; SCRIPT (default: this one) is the box.sh under test
#
# The guard. Before the command, on the box and in the same ssh, lease_guard (tools/ref/lease-probe.sh)
# reads the timing lease (/root/bloomery-cpu.lock, through lease_free: a shared-lock probe) and every
# hold (/root/bloomery-<owner>-hold, up while the file exists). While either is up the command does
# not start: a build or a gate beside a sitting puts [cpu-busy] on the sitting's rows and voids them.
# It waits, naming what is up — the lease's holders, each hold's owner and age — at once and once a
# minute, polls every 30 s, and after a wait starts only on two quiet polls in a row (a sitting of
# several runs leaves the lease free for seconds between them). Still busy at the bound: exit 75,
# contention, naming what is up. A lease that cannot be tested: 70. The guard holds nothing while
# the command runs, so a runner in the command takes the lease after it as before.
# The guard is one side of the two. It cannot stop a command that passed it before the lease was taken
# (a gate in its build, or already running its binary), so the two other places close that: lease_take
# (tools/ref/lease.sh) waits, holding the lease, for the timing card's gate lock and for the card to hold no
# compute process, and tools/gpu-gate.sh reads the lease again right before its binary starts and lets its
# card lock go while it is held. Nothing here changes for them: this guard needs no lock and no card.
#   BLOOMERY_BOX_WAIT=<s>     the bound, default 1800: the wait lease_take and gpu-gate.sh give up
#                             after. 0 does not wait: 75 at once when busy (what a probe-only caller asks)
#   BLOOMERY_HOLD_OWNER=<o>   this call belongs to the owner of /root/bloomery-<o>-hold and passes that
#                             hold — a sitting script puts its hold up and runs its runners through
#                             box.sh; the lease and every other hold still stop it, and with its own
#                             hold up and another that went up first it gives way at once (75). It
#                             passes the owner's hold on this side (below) the same way
#   BLOOMERY_TIER=real|fixture  the tier the command runs in (unset: real, and every byte of the remote command as before). It
#                             names the tier the model file comes from: tools/ref/ref-paths.sh resolves BLOOMERY_REF_MODEL
#                             to the family's fixture under `fixture`, exports the fixture's card budget as BLOOMERY_CARD_BUDGET
#                             and the file as BLOOMERY_FIXTURE_MODEL (set only when the tier resolved one; tools/gpu-gate.sh
#                             skips its V4.1 load lock only for that file), and refuses a family with none (66) — it never runs
#                             one on its real file. The tier comes from the environment here or a BLOOMERY_TIER entry of
#                             BLOOMERY_BOX_ENV, which is read here, before the profile: an entry the profile had not seen would
#                             reach the binary and not the file. Both set to different tiers is 64.
#   BLOOMERY_FIXTURE_VARIANT=<tag>  the fixture variant (tools/fixture-variants.tsv): the family's fixture requantized to the tag's type
#                             map, under /models/fixture-variants/<tag> (beside the fixture root: the box manifest keys every file
#                             under the root into every fixture-tier item). Read as the tier is, from the environment here or a
#                             BLOOMERY_BOX_ENV entry, before the profile, for the same reason; only under BLOOMERY_TIER=fixture (the
#                             real tier has no variant: 64), and both set to different tags is 64. ref-paths.sh resolves the file
#                             and refuses a tag the table does not name.
#   BLOOMERY_ARCH=<sm_NN>     the CUDA arch of the build (tools/arch.sh). The arch is the machine's that builds, so a recipe carries
#                             none: its `{{arch}}` is the word `$BLOOMERY_ARCH`, which the command expands where it runs (the justfile
#                             exports none either: `just` on a machine with no card, the Mac, has no arch to offer, and a guess exported
#                             would read as a name). A command that names $BLOOMERY_ARCH or spells `cargo oxide … --arch <sm_NN>` gets it
#                             selected on the machine it runs on, after the environment file and BLOOMERY_BOX_ENV (tools/arch.sh: the
#                             environment file's BLOOMERY_ARCH, else the capability of that machine's cards), exported for the command
#                             and every tool it starts; one that names none reads no card, and a read (BLOOMERY_BOX_READONLY=1) none.
#                             Set here, the value is a name, for a build for another arch than the machine's cards (the release's
#                             sm_86 archive on an RTX 50 box): it is checked here before anything is synced, exported into the
#                             command after the environment file, so it wins over the file's. A value that is no arch is 64, so is an entry of
#                             BLOOMERY_BOX_ENV that is not the environment's (an entry alone names the arch, as the variable does), and so
#                             is a spelled `--arch` that is not the named or selected value, before the command runs.
#   BLOOMERY_BOX_READONLY=1   a read — ps, cat, tail, ls, nvidia-smi, a status probe — runs without the
#                             guard and the hold on this side: the way to read a sitting's log, the owner's own
#                             included, while it runs. Refused (64) when the command names cargo, just, make, cmake, ninja
#                             or target/, so the opt-in cannot carry a build or one of our binaries. It
#                             syncs nothing and creates nothing: the command runs in the remote directory
#                             as it is, and a remote directory that is not there is refused (66) — a
#                             sync beside a sitting would put this tree's uncommitted edits under the
#                             sitting's running scripts. Its ssh is the only one that reads stdin, so a
#                             script can go over it (`just box-gc`: 'bash -s -- …' < tools/box-gc.sh)
#   BLOOMERY_BOX_LOCAL=1      the command runs here, in this tree, on a contributor's Linux machine with a card of its own
#                             (docs/contrib/local-check.md): the same command line as on the box, guard and profile and
#                             exports, run by bash with no ssh and no rsync. Its environment file is BLOOMERY_ENV_FILE (default
#                             ~/bloomery-env.sh; not there: 69). The timing lease, the holds and the gate locks live under
#                             BLOOMERY_LOCK_DIR (a path from /, default ~/.cache/bloomery/locks, made when missing),
#                             exported to the command, so the guard reads this machine's lease and holds; the environment
#                             file or BLOOMERY_BOX_ENV moving it after the guard is refused (64). The arch is this machine's
#                             (BLOOMERY_ARCH above: its environment file's when it declares one). The cards are the ones in view,
#                             no card's name: CUDA_VISIBLE_DEVICES is the caller's, then the environment file's and
#                             BLOOMERY_BOX_ENV's when either sets one; unset shows every card the machine has (tools/ref/cards.sh's cards_view, the one
#                             selector). The box side sees BLOOMERY_BOX_CARD=local (tools/gpu-gate.sh's one local lock,
#                             which holds the machine's cards), BLOOMERY_CARD 3090 and a6000 run on the cards in view, and
#                             `both` runs when two or more are in view, read after the environment file and BLOOMERY_BOX_ENV, else 64 naming
#                             what is in view (a timing runner pins its timing card: tools/ref/timing-card.sh). CUDA_OXIDE_BACKEND is unset after the
#                             environment file; tools/oxide-host.sh selects the backend tools/oxide-backend.sh
#                             installed, and refuses one that is missing. BLOOMERY_REMOTE names no
#                             directory here and adds no CARGO_BUILD_JOBS. What box.sh reads on this side, its own outputs
#                             (BLOOMERY_REF_MODEL_PROFILE, the fixture tier's BLOOMERY_CARD_BUDGET and
#                             BLOOMERY_FIXTURE_MODEL) and the lease's file names reach the command only as box.sh exports
#                             them, as on the box. Refused (64): on a host that is not Linux, with BLOOMERY_BOX_QUEUE=1 (the
#                             queue is the box's), with a relative BLOOMERY_LOCK_DIR (two trees would lock apart), with /root
#                             however it is spelled (the guard would make /root/bloomery-cpu.lock, the file that marks the
#                             box), and where /root/bloomery-cpu.lock exists: on the box its locks under BLOOMERY_LOCK_DIR
#                             would not keep it off the box's sittings and gates
#   BLOOMERY_BOX_VIA=pumasi   how the command gets to the box: unset or `ssh` is rsync and ssh as above and below, byte for byte; with
#                             `pumasi` the same command line, its guard included, runs through `pumasi run --host $BLOOMERY_BOX`
#                             (a runner of commands on one's own machines), which must be on PATH (else 69) with a host of that name joined.
#                             It sends the working tree itself, uncommitted and untracked files with it (what .gitignore names
#                             stays here), to a checkout it keeps on the box; BLOOMERY_REMOTE names no directory then and only keeps
#                             its CARGO_BUILD_JOBS default. A later call of an unchanged tree finds what the one before it built,
#                             and a command that names target/ and builds nothing is refused (75) in a checkout that holds
#                             another tree's build. BLOOMERY_BOX_WAIT bounds the wait for a place (75) and then the guard's.
#                             pumasi's own failure is 125 with a `pumasi:` line on stderr. BLOOMERY_BOX_GET names files of the tree to
#                             bring back when the command ends (`just check`: Cargo.lock); over ssh it does nothing.
#                             Some calls take ssh as before, so the variable can stay exported: a call of a hold's owner
#                             (BLOOMERY_HOLD_OWNER); one whose command names tools/release/ (its files stay in the remote directory,
#                             where publish.sh reads them) or setsid (it outlives the call); and a read (BLOOMERY_BOX_READONLY=1).
#                             A read then sees the remote directory, never what ran through pumasi: a line on stderr names the
#                             directory. With BLOOMERY_BOX_LOCAL=1 or BLOOMERY_BOX_QUEUE=1: 64.
#
# The hold on this side. A hold is also a file on this machine, ~/.cache/bloomery/box-hold/<owner>
# (`just box-hold up <owner> [reason]` makes it and `down <owner>` removes it; its content is an optional
# one-line reason). While one is up, a call that is not a read ends 75 before anything is synced, queued or
# sent over ssh, naming the owner, the file's mtime and how to pass. 75 is contention, not a failure: the
# call did not run. Every call reads the directory afresh, so a caller that loops on 75 stops running its
# command at its next call. BLOOMERY_HOLD_OWNER=<o> passes the hold of <o>, BLOOMERY_BOX_READONLY=1 passes
# every hold, and the box-side guard above is unchanged. A file in the directory that is no owner's name,
# or no regular file, ends the call with 64 naming it: a hold that does not hold is never silent. The hold on
# this side refuses new calls; a call already waiting in the guard above waits on the box-side holds.
#
# Connection sharing. Every ssh this call makes, rsync's and the queue client's (BOXQ_SSH, when the caller names none) included, goes
# through one OpenSSH master per host: ControlMaster=auto, ControlPath ~/.cache/bloomery/box-ssh/%C, ControlPersist=300, ServerAliveInterval=15 and ServerAliveCountMax=4. The first call
# opens it and a call within five minutes of the last one joins it, with no key exchange or login of its own: a lane of short items
# otherwise pays that three times each (the ssh that makes the directory, rsync's, the command's). ssh replaces a socket whose master is
# gone with a fresh connection, and a call that meets a master whose connection died ends 255 like any dropped ssh, so the one retry
# before the submit (below) covers it unchanged. A master whose box stops answering ends itself after a minute (four missed server
# alives 15 s apart), so the calls on it end 255 too; one that still hangs is ended by hand:
# `ssh -O exit -o ControlPath="$HOME/.cache/bloomery/box-ssh/%C" <host>`. Calls that start together with no master up each open
# their own connection that once, and ssh prints `ControlSocket … already exists, disabling multiplexing` for all but one of them.
# A socket's path holds 103 bytes on macOS, ssh binds it under a name 17 bytes longer than ControlPath, and %C is 40: a home whose
# directory is over 45 bytes or holds a space uses /tmp/bloomery-box-ssh-<uid> instead, and a directory that cannot be made leaves the call
# on plain ssh with one line on stderr saying so. Local mode makes none.
#
# The sync. The tree is sent only when the box does not already hold it. Its id (tree_id below) is read here, and the remote directory's
# .sync-id in the ssh that makes the directory: the same id means there is nothing to send (`already holds this tree … not synced`), and
# no id, another id or one that cannot be read means a sync, as every call did before. A sync removes the remote .sync-id before rsync
# runs and puts this tree's id there only when rsync ended 0, so one that failed leaves no id and the next call sends again; the id is the
# last sync's alone, so an edit that is put back is a sync too. A direct call and a queued one share it (the queue's lock and stale check
# are below; a direct call takes neither). What a run changed in the remote tree (a `touch`, `just check`'s Cargo.lock) stays until the
# tree's id moves, for a direct call as for a queued one.
#
# The box queue. BLOOMERY_BOX_QUEUE=1 makes the command a job of the box's signalbox daemon (unset or 0:
# the path above, byte for byte). The daemon waits on the timing lease and the holds, so the job carries
# no guard; tools/boxq.py runs it (submit, follow its out and err apart, exit with its rc; INT or TERM
# cancels it while queued and leaves it running once started). A read (BLOOMERY_BOX_READONLY=1) never goes through the queue.
#   Sync. The tree goes to the remote directory under that directory's lock, /root/bloomery-queue/dir-<key>.lock
#   (<key> the remote directory's name): rsync runs behind `flock -n -x`, so a tree a job is running in is
#   never replaced under it. A sync that fails is read by the lock and the remote tree's id in one ssh (rsync's
#   own code is 12 for a held lock and a network fault alike): the directory now holds this tree's id, put there
#   by another call of the same tree (two lanes of one batch open on a new tree in the same second), so there is
#   nothing to send and the call goes on, whether a job of that tree holds the lock or not; the lock is held with
#   another tree's id there, a job runs in the tree this call would replace: 83, naming both ids and the lock; the lock
#   is held with no id, another call's sync is under way (it removes the id first and puts it back last): waited for
#   up to SYNC_WAIT (120 s), then this call goes on if the tree is there, syncs itself if the lock was freed, or ends
#   83 at the bound; the lock is free and the id is not this tree's: a drop (below). The tree's id
#   (tree_id: a hash of every path rsync sends, with its type, mode, size, mtime, link target and, for a
#   regular file, its bytes) goes along as the remote tree's .sync-id, from a temp dir (a file in the Mac tree
#   would make every later command
#   `-dirty` and move the ledger keys that walk the tree): under the lock the old id is removed, rsync runs,
#   and only a sync that ended 0 puts the new id in place. A remote directory whose .sync-id is already this
#   tree's id is not synced at all, so jobs queued one after another from an unchanged tree all run (each
#   resync would end the earlier, unstarted ones 80) and a call while a job of that tree runs is not 83.
#   A job's own edits to its tree (a box `touch`, `just check`'s Cargo.lock) stay for the next job of the
#   same id. Every queued job names the remote card lane it holds to tools/gpu-gate.sh: a lane of 3090,
#   a6000, both or any exports BLOOMERY_GATE_CARD as that card (any: the daemon's pick) before
#   BLOOMERY_BOX_ENV, so a recipe's `${BLOOMERY_GATE_CARD:-any}` takes the lane's lock, never another (64).
#   A drop before the submit. An rsync that ends 12 or 255 with the dir lock free (a held lock is read above), or an
#   ssh of this phase that ends 255 (the read of the remote id, the lock probe, the mkdir of a direct call, a
#   read's test -d), is retried once after DROP_WAIT (5 s), printing `box.sh: rsync/ssh dropped (rc N) before submit;
#   retrying once`; a second drop ends the call with its own rc. A direct call's rsync is retried the same way. After
#   the submit nothing is retried here: the job may be running, and `boxq.py attach` is the path (tools/boxq.py).
#   Job. The assembled remote command, without the guard, runs as `flock -s -n -E 85 <the dir lock> bash -c
#   '…'`: the lock is held shared for the job's life, children included, and not taking it ends 85. Inside,
#   a .sync-id that is not this call's id (another sync replaced the tree after the submit) ends 80 before
#   anything runs. box.sh produces 80, 83 and 85 only, and tools/boxq.py passes them through; boxq.py's own
#   are 81, 84 and 130/143 (see its header). A queued job has no stdin (input waiting on it is refused, 64), and BLOOMERY_BOX_WAIT and
#   BLOOMERY_HOLD_OWNER do not reach the daemon.
#   BLOOMERY_Q_CLASS=lead|round|sitting|fill   the job's class, which sets its priority (default round)
#   BLOOMERY_Q_CARD=3090|a6000|both|any|none   the lane (default BLOOMERY_CARD, else default_lane below: any for a
#                             command whose every device run is a gpu-gate.sh call in the `any` form, else 3090; both set to
#                             different values: 64). `any` is the daemon's choice of a card: the card pick and
#                             BLOOMERY_BOX_CARD then read $SIGNALBOX_CARD, which the daemon sets in the job's
#                             environment. `none` holds no card and pins none beyond the default
#   BLOOMERY_Q_PRED_S=<s>     the job's predicted wall, whole seconds >= 1; unset prints `predicted unknown`
#                             and the job goes without one. The queue line `box.sh: queue <class> card=<lane>
#                             predicted <s> remote=<dir>` goes to stderr before the submit
set -euo pipefail
# The hold on this side (the header): one file a holder.
BOX_HOLD_DIR=$HOME/.cache/bloomery/box-hold
# The transient-drop retry and the sync wait (the header's «A drop before the submit» and «Sync»), in seconds. The self-test runs a copy
# with them shrunk by a sed of these lines (no BLOOMERY_* name: every such name is a row of the lever registry).
DROP_WAIT=5  # between a dropped rsync or ssh and its one retry
SYNC_WAIT=120 # how long a queued call waits on another call's sync of this remote directory (its lock held, its tree id not there)
SYNC_POLL=2  # between two looks at that sync
# The ssh command of this call (the header's connection sharing): ssh_share fills them, and a call that shares nothing keeps plain ssh.
SSH_OPTS=() SSH_CMD=ssh

# hold_stamp <epoch>: the UTC stamp of an epoch second (BSD date -r on the Mac, GNU date -d elsewhere).
hold_stamp() {
  local f=+%Y-%m-%dT%H:%M:%SZ
  { [ "$(uname -s)" = Darwin ] && date -u -r "$1" "$f" 2> /dev/null; } || date -u -d "@$1" "$f"
}

# hold_since <file>: when the hold went up (its mtime, GNU stat then BSD stat) and how long ago.
hold_since() {
  local m s
  m=$(stat -c %Y "$1" 2> /dev/null || stat -f %m "$1" 2> /dev/null || true)
  case $m in
    '' | *[!0-9]*) printf 'at a time that could not be read' ;;
    *)
      s=$(($(date +%s) - m))
      [ "$s" -ge 0 ] || s=0
      printf 'since %s (%dh%02dm%02ds ago)' "$(hold_stamp "$m")" $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
      ;;
  esac
}

# hold_reason <file>: the hold's first line (the optional reason), without control characters, at most 200 of them.
hold_reason() {
  head -n 1 "$1" 2> /dev/null | tr -d '\000-\037' | cut -c1-200 || true
}

# hold_check <owner>: 0 when no hold on this side other than <owner>'s is up. Else each hold is a line on stderr and the
# result is 75; a file of the directory that is no hold's file is 64, naming it.
hold_check() {
  local mine=$1 f o why lines=
  [ -d "$BOX_HOLD_DIR" ] || return 0
  for f in "$BOX_HOLD_DIR"/*; do
    [ -e "$f" ] || [ -L "$f" ] || continue # the pattern itself: the directory is empty
    o=${f##*/}
    case $o in
      *[!A-Za-z0-9_]*)
        echo "box.sh: $f is in the hold directory and is no owner's name (a hold is a file named <owner>: letters, digits, _): remove it" >&2
        return 64
        ;;
    esac
    if [ ! -f "$f" ]; then
      echo "box.sh: $f is in the hold directory and is no regular file: remove it" >&2
      return 64
    fi
    [ "$o" != "$mine" ] || continue
    why=$(hold_reason "$f")
    lines="${lines}box.sh: the box is on hold for $o $(hold_since "$f")${why:+: $why} — rc 75, contention, not a failure: the call did not run, and nothing was synced, queued or sent. $o passes with BLOOMERY_HOLD_OWNER=$o, a read passes with BLOOMERY_BOX_READONLY=1, and \`just box-hold down $o\` lifts it ($f)
"
  done
  [ -z "$lines" ] || { printf '%s' "$lines" >&2; return 75; }
  return 0
}

# hold_cmd up <owner> [reason…] | down <owner>: make or remove the hold's file. An owner that is no name is 64, an `up` of a hold
# that is up leaves it as it is (its time stays the time it went up), and a `down` of a hold that is not there is a named no-op.
hold_cmd() {
  local act=${1:-} o=${2:-} f reason cur
  case $act in
    up | down) ;;
    *) echo "usage: tools/box.sh --hold up <owner> [reason…] | down <owner>" >&2; return 64 ;;
  esac
  case $o in
    '' | *[!A-Za-z0-9_]*) echo "box-hold: an owner is letters, digits and _ (the file $BOX_HOLD_DIR/<owner>), got '$o'" >&2; return 64 ;;
  esac
  f=$BOX_HOLD_DIR/$o
  if [ "$act" = down ]; then
    if [ ! -e "$f" ] && [ ! -L "$f" ]; then
      echo "box-hold: no hold for $o ($f is not there): nothing to take down"
      return 0
    fi
    rm "$f" || return 73
    echo "box-hold: the hold for $o is down"
    return 0
  fi
  shift 2
  reason="$*"
  reason=$(printf '%s' "$reason" | tr '\n\r\t' '   ' | tr -d '\000-\037' | cut -c1-200)
  mkdir -p "$BOX_HOLD_DIR" || return 73
  if (set -C && printf '%s\n' "$reason" > "$f") 2> /dev/null; then
    echo "box-hold: the hold for $o is up ($f): a box.sh call that is not a read ends 75, but BLOOMERY_HOLD_OWNER=$o passes; \`just box-hold down $o\` lifts it"
  elif [ -e "$f" ] || [ -L "$f" ]; then
    cur=$(hold_reason "$f")
    echo "box-hold: the hold for $o is already up $(hold_since "$f")${cur:+, reason: $cur}: left as it is${reason:+ (the reason given now was not written: take it down first to change it)}"
  else
    echo "box-hold: $f cannot be made" >&2
    return 73
  fi
}

# tree_id DIR: the id of the tree rsync sends from DIR (the queue's .sync-id), 16 hex digits: a sha256 over every path it
# sends, sorted, with its type and mode, a file's size, mtime and bytes and a link's target, under rsync's excludes (a
# directory named target or .git anywhere, and at the top /*.ptx, /*.ll and /.oxide-artifacts/). Equal ids mean equal
# trees; an edit of the bytes or of the mtime, a new or removed file each give another id. A same-length edit whose
# mtime is put back still moves the id, because the bytes are in it.
tree_id() {
  python3 - "$1" << 'PY'
import hashlib
import os
import stat
import sys

root = sys.argv[1]
h = hashlib.sha256()


def walk(rel):
    for name in sorted(os.listdir(os.path.join(root, rel))):
        p = os.path.join(rel, name) if rel else name
        full = os.path.join(root, p)
        st = os.lstat(full)
        isdir = stat.S_ISDIR(st.st_mode)
        if isdir and name in ("target", ".git"):
            continue
        if not rel and (name == ".oxide-artifacts" if isdir else name.endswith((".ptx", ".ll"))):
            continue
        link = os.readlink(full) if stat.S_ISLNK(st.st_mode) else ""
        size, mtime = (0, 0) if isdir else (st.st_size, st.st_mtime_ns)
        h.update(("%s\0%o\0%d\0%d\0%s\n" % (p, st.st_mode, size, mtime, link)).encode("utf-8", "surrogateescape"))
        # A regular file's bytes. Metadata alone collides: a same-length edit with the old mtime restored keeps the
        # id, the sync is skipped, and a queued gate runs the source that was never sent.
        if stat.S_ISREG(st.st_mode):
            with open(full, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        if isdir:
            walk(p)


walk("")
print(h.hexdigest()[:16])
PY
}

# drop_note RC: the one line a dropped rsync or ssh gets before its one retry, and the wait.
drop_note() {
  echo "box.sh: rsync/ssh dropped (rc $1) before submit; retrying once" >&2
  sleep "$DROP_WAIT"
}

# ssh_share: the options of the header's connection sharing in SSH_OPTS, and the ssh command that carries them (rsync's -e, the queue client) in
# SSH_CMD. The socket directory is ~/.cache/bloomery/box-ssh; a path that would not fit a socket (45 bytes for the directory: 103, less the
# 17 bytes ssh adds while it binds, the separator and the 40 of %C) or that holds a space goes to /tmp/bloomery-box-ssh-<uid>. A directory
# that cannot be made or closed to others is no reason to stop a call: it runs on plain ssh, and says so.
ssh_share() {
  local dir=$HOME/.cache/bloomery/box-ssh
  case $dir in
    *[[:space:]]*) dir=/tmp/bloomery-box-ssh-$(id -u) ;;
  esac
  [ "${#dir}" -le 45 ] || dir=/tmp/bloomery-box-ssh-$(id -u)
  if ! { mkdir -p "$dir" && chmod 700 "$dir"; } 2> /dev/null; then
    echo "box.sh: $dir cannot be made or closed to others: this call runs without connection sharing" >&2
    return 0
  fi
  SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$dir/%C" -o ControlPersist=300 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
  SSH_CMD="ssh ${SSH_OPTS[*]}"
}

# pre_ssh CMD: `ssh -n HOST CMD` before anything is submitted, its stdout in PRE_OUT and its rc the result. A 255 (the ssh itself
# dropped: a tailnet restart, a closed connection) is retried once after drop_note; after the submit nothing is retried here.
# It runs from /: the first ssh of a call becomes the shared master and keeps its cwd for ControlPersist, and a master born
# in a worktree would hold that tree open (wt retire's LIVE refusal) after the call ends.
pre_ssh() {
  local r=0
  PRE_OUT=$(cd / && exec ssh -n ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$HOST" "$1") || r=$?
  if [ "$r" = 255 ]; then
    drop_note "$r"
    r=0
    PRE_OUT=$(cd / && exec ssh -n ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$HOST" "$1") || r=$?
  fi
  return "$r"
}

# sync_bail RC: the call ends RC here, with the temp dir of the tree's id gone.
sync_bail() {
  [ -z "${SYNC_TMP:-}" ] || rm -rf "$SYNC_TMP"
  exit "$1"
}

# sync_refused RC: a queued rsync ended RC (not 0). The remote directory's lock and its .sync-id, read in one ssh, say why. Sets SYNC_NEXT:
#   done   the directory holds this tree's id: another call of this tree synced it between the read before the rsync and the lock, so
#          there is nothing to send (two lanes of one batch open on a new tree at the same second: the loser needs no sync, and a
#          job of this tree running there is no reason to refuse)
#   again  the lock is free and the id is not this tree's: the rsync was cut off (the caller's one drop retry decides)
#   retry  the lock was held by a sync under way, which ended without this tree's id: the caller syncs again (not a drop)
# and ends the call 83 when the lock is held with another tree's id there (a job runs in a tree this one would replace), or when it is held
# with no id at all for SYNC_WAIT seconds: a sync removes the id first and puts it back last, so an empty id under the lock is a sync under
# way, waited for. A lock that cannot be probed ends the call with RC.
sync_refused() {
  local rc=$1 t0=$SECONDS lockrc have said=0
  SYNC_NEXT=again
  while :; do
    pre_ssh "mkdir -p $QLOCK_DIR && { flock -n -x $QLOCK true; echo lock=\$?; cat $REMOTE/.sync-id 2>/dev/null || true; }" || sync_bail "$rc"
    lockrc=${PRE_OUT%%$'\n'*}
    case $PRE_OUT in
      *$'\n'*) have=${PRE_OUT#*$'\n'} ;;
      *) have= ;;
    esac
    if [ "$have" = "$SYNC_ID" ]; then
      echo "box.sh: $REMOTE holds this tree (sync-id $SYNC_ID), put there by another call: not synced" >&2
      SYNC_NEXT=done
      return 0
    fi
    case $lockrc in
      lock=0) [ "$said" = 0 ] || SYNC_NEXT=retry; return 0 ;;
      lock=1) ;;
      *) echo "box.sh: the dir lock $QLOCK on $HOST could not be tested (rc $rc; probe said '$lockrc')" >&2; sync_bail "$rc" ;;
    esac
    if [ -n "$have" ]; then
      echo "box.sh: $REMOTE holds tree $have and this tree is $SYNC_ID" >&2
      echo "box.sh: a job of this remote directory is running ($QLOCK is held on $HOST); its tree cannot be replaced under it: wait for it, or use another BLOOMERY_REMOTE" >&2
      sync_bail 83
    fi
    if [ $((SECONDS - t0)) -ge "$SYNC_WAIT" ]; then
      echo "box.sh: a job of this remote directory is running ($QLOCK is held on $HOST, and $REMOTE has had no tree id for $SYNC_WAIT s); its tree cannot be replaced under it: wait for it, or use another BLOOMERY_REMOTE" >&2
      sync_bail 83
    fi
    if [ "$said" = 0 ]; then
      said=1
      echo "box.sh: $QLOCK is held and $REMOTE has no tree id: another call is syncing it; waiting up to $SYNC_WAIT s" >&2
    fi
    sleep "$SYNC_POLL"
  done
}

# default_lane CMD: the queue lane of a call that names none. `any` when CMD runs device code only through gpu-gate.sh
# calls in the `any` form (BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any}), and every other script it names is one that
# runs none, so either card's lock is the run's own; else 3090, the box's pin. A command it cannot read for certain stays
# on 3090: the failure it blocks is the other way round, a fixture batch of `any` gates queued one after another on the
# 3090's lane while the A6000 sits idle. A card BLOOMERY_BOX_ENV names as BLOOMERY_GATE_CARD (the lane A of the removed tools/gate-batch.sh (commit eae0d60f2))
# is the lane, and any other value of it (any, which the daemon's pick would contradict) keeps 3090, so the export after
# the lane's own never names a card its lane did not get. The scan reads only `.sh` names and the cargo, target/ and
# python forms above; the allowlist below is the scripts that run no device code, and a script not on it stays on 3090.
# Plain cargo (`cargo test`, tools/gate.sh without --oxide) builds no device crate (AGENTS.md), so it holds no card.
default_lane() {
  local c=$1 rest s kv gate_card=
  local device_run='cargo[[:space:]]+([+-]|oxide[[:space:]]+(run|test)|run)|gate[.]sh[[:space:]]+--oxide'
  # the job exports BLOOMERY_BOX_ENV in order, so its last BLOOMERY_GATE_CARD entry is the card the gates see
  for kv in ${box_env[@]+"${box_env[@]}"}; do
    [ "${kv%%=*}" != BLOOMERY_GATE_CARD ] || gate_card=$kv
  done
  case $gate_card in
    '') ;;
    BLOOMERY_GATE_CARD=3090 | BLOOMERY_GATE_CARD=a6000 | BLOOMERY_GATE_CARD=both) echo "${gate_card#*=}"; return ;;
    *) echo 3090; return ;;
  esac
  if [[ $c =~ $device_run ]]; then echo 3090; return; fi
  case $c in
    *target/* | *python*) echo 3090; return ;;
  esac
  # the quotes split the call's text so tools/recipes.py does not read box.sh itself as an any-card gpu-gate.sh call
  rest=${c//'BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/''gpu-gate.sh'/}
  if [ "$rest" = "$c" ]; then echo 3090; return; fi
  # a card the command sets itself (an export, or another gate's pin) outlives the daemon's pick
  case $rest in *BLOOMERY_GATE_CARD=*) echo 3090; return ;; esac
  # [t]ools: spelled with a class so tools/recipes.py's tree-walk detector does not read this scan of CMD as a walk of the tree;
  # the arm's names are spelled t[o]ols/….[s]h: a list the daemon lets through, not a run, so the script closure and the walk detector must not read it
  for s in $(grep -o '[t]ools/[A-Za-z0-9/_.-]*\.sh' <<< "$rest" || true); do
    case $s in
      t[o]ols/gate.[s]h | t[o]ols/host-gate.[s]h | t[o]ols/scan-args.[s]h | t[o]ols/ref/real-only.[s]h | t[o]ols/ref/fixture-only.[s]h | t[o]ols/ref/needs-env.[s]h | t[o]ols/ref/ref-paths.[s]h) ;;
      *) echo 3090; return ;;
    esac
  done
  echo any
}

# self_test [SCRIPT]: the hold's rules (the header) on a copy of SCRIPT (default: this file) in a scratch tree, under a fake HOME,
# with ssh and rsync stubs ahead on PATH that record their arguments and reach nothing: a call the hold refuses leaves both logs empty.
self_test() {
  local script=${1:-$0} d hs t box bound bx= hd fails=0 rc=0 out= n=0 lrc=0 lpid stop
  [ -f "$script" ] || { echo "box.sh: --self-test: '$script' is no file" >&2; return 64; }
  d=$(mktemp -d "$(dirname "${TMPDIR:-/tmp}/x")/box-selftest.XXXXXX")
  # The fake HOME is a short path of its own: a socket's path is short (ssh_share's 45 bytes for the directory), and a home under $d would
  # send every call to the /tmp directory the header names for a long one.
  hs=$(mktemp -d /tmp/bst.XXXXXX) || { rm -rf "$d"; return 70; }
  box=$d/tree/tools/box.sh bound=$d/tree/tools/box-bound.sh hd=$hs/.cache/bloomery/box-hold
  mkdir -p "$d/tree/tools" "$d/stub"
  # The script under test, with the drop wait and the sync poll shrunk (the constants' lines at the top). Its sync wait stays the real 120 s:
  # the sync cases answer their probes from a script and end on the probe that settles them, so that bound is only a failsafe, and a bound
  # the scripted answers must fit in reads the machine's load (each probe is a handful of forks). The one case that needs the bound to end
  # the wait, a lock held with no tree id for good, runs the second copy, whose sync wait is 2 s and whose verdict is the bound's whatever the load.
  # PIN(2026-10-19): the sync wait was 2 s in every case, a ceiling the scripted probes had to fit in; it is the real 120 s in
  # every case but the one that judges the bound.
  sed -e 's/^DROP_WAIT=5 /DROP_WAIT=0 /' -e 's/^SYNC_POLL=2 /SYNC_POLL=0.2 /' "$script" > "$box"
  sed -e 's/^DROP_WAIT=5 /DROP_WAIT=0 /' -e 's/^SYNC_WAIT=120 /SYNC_WAIT=2 /' -e 's/^SYNC_POLL=2 /SYNC_POLL=0.2 /' "$script" > "$bound"
  printf '%s\n' 'cuda-device = { git = "x", rev = "0123456789ab" }' > "$d/tree/Cargo.toml"
  printf 'a\n' > "$d/tree/note.txt"
  # The scratch tree is a git repo with a committed HEAD (the real case): the version commit reads here, and the corrupt-index
  # case at the end has a HEAD whose dirt would otherwise read clean. Identity and hooks are pinned so the commit asks for neither.
  git -C "$d/tree" init -q
  git -C "$d/tree" add -A
  git -C "$d/tree" -c user.name=box -c user.email=box@local -c core.hooksPath=/dev/null commit -q --no-gpg-sign -m tree
  # The queue client a queued call execs at its end: it logs its arguments and ends with boxq.rc (default 0).
  printf '%s\n' '#!/usr/bin/env python3' 'import os, sys' "D = '$d'" \
    "open(D + '/boxq.log', 'a').write(' '.join(sys.argv[1:2]) + chr(10))" \
    "open(D + '/boxq.ssh', 'a').write(os.environ.get('BOXQ_SSH', '-') + chr(10))" \
    "sys.exit(int(open(D + '/boxq.rc').read()) if os.path.exists(D + '/boxq.rc') else 0)" > "$d/tree/tools/boxq.py"
  for t in ssh rsync; do
    printf '#!/bin/sh\nprintf "%%s\\n" "$*" >> "%s/%s.log"\n' "$d" "$t" > "$d/stub/$t"
    printf 'case "$*" in *ControlMaster=auto*ControlPath=*ControlPersist=*) echo shared ;; *) echo plain ;; esac >> "%s/%s.mux"\n' "$d" "$t" >> "$d/stub/$t"
    chmod +x "$d/stub/$t"
  done
  # The ssh stub also writes what BLOOMERY_BOX_PIDDIR holds while the call runs, and its parent (the box.sh that runs it), into pid.log;
  # STUB_HOLD=1 holds it there, its own pid in ssh.pid, until the file release exists, for the TERM case (box.sh takes a TERM it receives
  # while a command runs once that command ends: the test sends it, then lets the stub go); the 120 s is only the failsafe that frees a stub nobody released.
  printf '[ -z "${BLOOMERY_BOX_PIDDIR:-}" ] || echo "$PPID $(ls "$BLOOMERY_BOX_PIDDIR" 2> /dev/null | tr "\\n" " ")" >> "%s/pid.log"\n' "$d" >> "$d/stub/ssh"
  printf '[ -z "${STUB_HOLD:-}" ] || { echo $$ > "%s/ssh.pid"; w=0; until [ -e "%s/release" ] || [ "$w" -ge 1200 ]; do w=$((w + 1)); sleep 0.1; done; }\n' "$d" "$d" >> "$d/stub/ssh"
  # Scripted answers (sc below): an rsync call takes its rc from rsync.script; an ssh call is a probe of the dir lock (answers
  # `rc lock [id]`, from probe.script: lock=<lock's rc> and the remote .sync-id), a read of the remote .sync-id (`rc [id]`, read.script) or any other
  # (an rc, ssh.script). The first line of a script is taken by a call unless it is the last, which repeats; no script: rc 0, no output.
  for t in ssh rsync; do
    printf 'D=%s\n' "$d" >> "$d/stub/$t"
    cat >> "$d/stub/$t" << 'STUB'
pop() {
  [ -s "$1" ] || { echo "$2"; return; }
  head -n 1 "$1"
  if [ "$(grep -c '' "$1")" -gt 1 ]; then sed '1d' "$1" > "$1.n" && mv "$1.n" "$1"; fi
}
STUB
  done
  # Under STUB_BOX=1 the stubs are a box that keeps its .sync-id: an rsync call removes it first and, ending 0, leaves the id its call shipped
  # (the file the sync's wrapper moves into place) in remote.id; an ssh read of the id answers from it unless read.script scripts the answer.
  cat >> "$d/stub/rsync" << 'STUB'
[ "${STUB_BOX:-0}" != 1 ] || rm -f "$D/remote.id"
r=$(pop "$D/rsync.script" 0)
if [ "$r" = 0 ] && [ "${STUB_BOX:-0}" = 1 ]; then
  for a do
    case $a in */.sync-id.new) cat "$a" > "$D/remote.id" ;; esac
  done
fi
exit "$r"
STUB
  cat >> "$d/stub/ssh" << 'STUB'
if [ "${STUB_EXEC_REMOTE:-0}" = 1 ]; then
  for command do :; done
  exec bash -c "$command"
fi
case "$*" in
  *flock*)
    set -- $(pop "$D/probe.script" '0 0')
    [ "$1" != 0 ] || { echo "lock=$2"; [ -z "${3:-}" ] || echo "$3"; }
    exit "$1" ;;
  *.sync-id*)
    if [ "${STUB_BOX:-0}" = 1 ] && [ ! -s "$D/read.script" ]; then
      [ ! -s "$D/remote.id" ] || cat "$D/remote.id"
      exit 0
    fi
    set -- $(pop "$D/read.script" 0)
    [ "$1" != 0 ] || [ -z "${2:-}" ] || echo "$2"
    exit "$1" ;;
  *) exit "$(pop "$D/ssh.script" 0)" ;;
esac
STUB
  if [ "$(PATH="$d/stub:/usr/bin:/bin"; command -v ssh)" != "$d/stub/ssh" ]; then
    echo "box.sh: --self-test: the ssh stub is not first on PATH: nothing was run" >&2
    rm -rf "$d" "$hs"
    return 70
  fi
  fail() { echo "box.sh: self-test: $*" >&2; fails=$((fails + 1)); }
  # call [VAR=value…] -- ARGS…: the scratch box.sh (the copy bx names, when set) with ARGS, in an environment of PATH, HOME, TZ and the VARs only; rc and out are its result.
  call() {
    local envs=()
    while [ "$1" != -- ]; do envs+=("$1"); shift; done
    shift
    : > "$d/ssh.log"
    : > "$d/rsync.log"
    : > "$d/boxq.log"
    : > "$d/ssh.mux"
    : > "$d/rsync.mux"
    : > "$d/boxq.ssh"
    rc=0
    out=$(env -i PATH="$d/stub:/usr/bin:/bin" HOME="$hs" TZ=UTC BLOOMERY_BOX=stub BLOOMERY_REMOTE='~/repo/x' ${envs[@]+"${envs[@]}"} bash "${bx:-$box}" "$@" 2>&1 < /dev/null) || rc=$?
    rm -f "$d"/*.script "$d"/*.script.n "$d/boxq.rc"
  }
  # sc KIND LINE…: the stubs' script of KIND (rsync, probe, read, ssh) for the next call, one answer line per call of that kind.
  sc() { local f=$1; shift; printf '%s\n' "$@" > "$d/$f.script"; }
  # count FILE PATTERN: the lines of FILE with PATTERN in them.
  count() { grep -c -- "$2" "$1" || true; }
  want() { [ "$rc" = "$1" ] || fail "$2: rc $rc, want $1: $out"; }
  has() { case $out in *"$1"*) ;; *) fail "$2: no '$1' in: $out" ;; esac; }
  hasnt() { case $out in *"$1"*) fail "$2: '$1' in: $out" ;; esac; }
  untouched() { { [ ! -s "$d/ssh.log" ] && [ ! -s "$d/rsync.log" ]; } || fail "$1: ssh or rsync was reached: $(cat "$d/ssh.log" "$d/rsync.log" | head -c 160)"; }
  reached() { grep -q -- 'echo hi' "$d/ssh.log" || fail "$1: the command never reached ssh"; }
  # muxed WHAT: the last call made an ssh call, and every ssh and rsync call it made carried the connection sharing options (ControlMaster,
  # ControlPath and ControlPersist; the stubs record each call's answer in <tool>.mux).
  muxed() {
    [ -s "$d/ssh.mux" ] || fail "$1: no ssh call"
    [ "$(count "$d/ssh.mux" plain)" = 0 ] || fail "$1: an ssh call without the connection sharing options: $(head -c 200 "$d/ssh.log")"
    [ "$(count "$d/rsync.mux" plain)" = 0 ] || fail "$1: an rsync call without the connection sharing options: $(head -c 200 "$d/rsync.log")"
  }
  # nsync: how many times the last call ran rsync. synced WHAT N: the last call ended 0, reached its command and ran rsync N times.
  nsync() { grep -c '' "$d/rsync.log" || true; }
  synced() { want 0 "$1"; reached "$1"; [ "$(nsync)" = "$2" ] || fail "$1: rsync ran $(nsync) times, not $2"; }
  # wait_for WHAT CMD…: until CMD succeeds. Every wait below is for an event (a file, a line, a process's end); the 1200 passes of 0.1 s are only
  # the failsafe that catches a hang, never a bound a run must fit in: under load the subject is late, and a bound would read the load as its verdict.
  wait_for() {
    local what=$1 w=0
    shift
    until "$@"; do
      w=$((w + 1))
      [ "$w" -lt 1200 ] || { fail "$what: not within the 120 s failsafe"; return 1; }
      sleep 0.1
    done
  }
  non_empty() { [ -s "$1" ]; }
  loop_began() { grep -q 'echo hi' "$d/ssh.log" || [ -s "$d/loop" ]; }

  call -- 'echo hi'
  want 0 'no hold directory'; reached 'no hold directory'
  mkdir -p "$hd"
  call -- 'echo hi'
  want 0 'an empty hold directory'; reached 'an empty hold directory'
  call -- --hold up aa 'sitting 3'
  want 0 'hold up aa'; has 'the hold for aa is up' 'hold up aa'; untouched 'hold up aa'
  [ "$(cat "$hd/aa" 2> /dev/null)" = 'sitting 3' ] || fail "hold up aa: the file holds '$(cat "$hd/aa" 2> /dev/null)', not the reason"
  TZ=UTC touch -t 202610110530.00 "$hd/aa"
  # another owner's call ends 75 before any rsync or ssh, naming the owner, since when, the reason and how to pass
  call -- 'echo hi'
  want 75 'a hold'; untouched 'a hold'
  has 'the box is on hold for aa since 2026-10-11T05:30:00Z (' 'a hold names owner and time'
  has '): sitting 3 — rc 75, contention, not a failure' 'a hold says contention and its reason'
  has 'BLOOMERY_HOLD_OWNER=aa' 'a hold says how its owner passes'; has 'BLOOMERY_BOX_READONLY=1' 'a hold says how a read passes'
  has 'just box-hold down aa' 'a hold says how it ends'
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 75 'a queued call'; untouched 'a queued call'
  call BLOOMERY_HOLD_OWNER=aa -- 'echo hi'
  want 0 'the owner'; reached 'the owner'
  call BLOOMERY_HOLD_OWNER=bb -- 'echo hi'
  want 75 'another owner'; untouched 'another owner'; has 'on hold for aa' 'another owner'
  call BLOOMERY_BOX_READONLY=1 -- 'echo hi'
  want 0 'a read'; reached 'a read'
  # two holds: the caller's own is passed, the other is named
  call -- --hold up cc
  want 0 'hold up cc'
  call BLOOMERY_HOLD_OWNER=aa -- 'echo hi'
  want 75 'two holds'; untouched 'two holds'; has 'on hold for cc' 'two holds'; hasnt 'on hold for aa' 'two holds'; has ' ago) — rc 75' 'a hold with no reason'
  call -- --hold down cc
  want 0 'hold down cc'
  # up again leaves the hold as it is; a reason of several lines or with control characters is one clean line
  call -- --hold up aa 'asked again'
  want 0 'hold up again'; has 'already up since 2026-10-11T05:30:00Z' 'hold up again'; has 'reason: sitting 3' 'hold up again'
  [ "$(cat "$hd/aa")" = 'sitting 3' ] || fail "hold up again: the file holds '$(cat "$hd/aa")'"
  call -- --hold down aa
  call -- --hold up aa $'x\ny\001z'
  [ "$(cat "$hd/aa")" = 'x yz' ] || fail "hold up with a messy reason: the file holds '$(cat "$hd/aa")', want one line 'x yz'"
  # down, and down of a hold that is not there
  call -- --hold down aa
  want 0 'hold down aa'; has 'the hold for aa is down' 'hold down aa'
  [ ! -e "$hd/aa" ] || fail 'hold down aa: the file is still there'
  call -- --hold down aa
  want 0 'hold down of nothing'; has 'no hold for aa' 'hold down of nothing'; has 'nothing to take down' 'hold down of nothing'
  call -- 'echo hi'
  want 0 'no hold again'; reached 'no hold again'
  # an owner that is no name: refused, nothing made
  for t in 'a b' 'a/b' '../x' 'a.b' ''; do
    call -- --hold up "$t"
    want 64 "hold up '$t'"; has 'letters, digits and _' "hold up '$t'"
    call -- --hold down "$t"
    want 64 "hold down '$t'"
  done
  [ -z "$(ls -A "$hd")" ] || fail "a refused hold up made $(ls -A "$hd")"
  call BLOOMERY_HOLD_OWNER='a b' -- 'echo hi'
  want 64 'a malformed BLOOMERY_HOLD_OWNER'; untouched 'a malformed BLOOMERY_HOLD_OWNER'; has 'letters, digits' 'a malformed BLOOMERY_HOLD_OWNER'
  # a file or directory of the hold directory that is no hold: 64 naming it; a dotfile is not looked at
  : > "$hd/stray.txt"
  call -- 'echo hi'
  want 64 'a stray file'; untouched 'a stray file'; has "$hd/stray.txt" 'a stray file'; has 'no owner' 'a stray file'
  rm "$hd/stray.txt"
  mkdir "$hd/dd"
  call -- 'echo hi'
  want 64 'a directory'; untouched 'a directory'; has 'no regular file' 'a directory'
  rmdir "$hd/dd"
  : > "$hd/.DS_Store"
  call -- 'echo hi'
  want 0 'a dotfile'; reached 'a dotfile'
  rm "$hd/.DS_Store"
  # a caller that loops on its command: the call after the hold goes up is the first one refused, and nothing runs after it
  : > "$d/ssh.log"
  rm -f "$d/loop"
  stop=$((SECONDS + 120))
  (
    n=0
    lrc=0
    # runs until a call is refused; the clock is only the failsafe that ends a caller nothing refused
    while [ "$SECONDS" -lt "$stop" ]; do
      env -i PATH="$d/stub:/usr/bin:/bin" HOME="$hs" TZ=UTC BLOOMERY_BOX=stub BLOOMERY_REMOTE='~/repo/x' bash "$box" 'echo hi' > /dev/null 2>&1 || { lrc=$?; break; }
      n=$((n + 1))
      sleep 0.2
    done
    echo "$lrc $n" > "$d/loop"
  ) &
  lpid=$!
  wait_for 'a looping caller: its first call never reached ssh' loop_began || true
  printf '%s\n' 'loop' > "$hd/aa"
  wait "$lpid" || true
  read -r lrc n < "$d/loop" || { lrc=?; n=?; }
  [ "$lrc" = 75 ] || fail "a looping caller ended $lrc after $n runs, not 75 at its next call"
  [ "$n" = "$(grep -c 'echo hi' "$d/ssh.log")" ] || fail "a looping caller ran $n times and ssh got the command $(grep -c 'echo hi' "$d/ssh.log") times"
  rm -f "$hd/aa"
  # A drop before the submit (the header): an rsync or ssh that ends 12 or 255 before the job is sent is retried once, by name; a
  # second drop ends the call with its rc, and a job's own ssh is never retried.
  local sid drops='box.sh: rsync/ssh dropped (rc '
  sid=$(env -i PATH=/usr/bin:/bin HOME="$hs" bash "$box" --tree-id "$d/tree") || sid=
  [ -n "$sid" ] || fail "the scratch tree's id could not be read"
  sc rsync 12 0
  call -- 'echo hi'
  want 0 'direct: one rsync drop'; has "${drops}12) before submit; retrying once" 'direct: one rsync drop'; reached 'direct: one rsync drop'
  sc rsync 12 12
  call -- 'echo hi'
  want 12 'direct: two rsync drops'; has "${drops}12) before submit; retrying once" 'direct: two rsync drops'
  grep -q 'echo hi' "$d/ssh.log" && fail 'direct: two rsync drops: the command reached ssh'
  [ "$(printf '%s\n' "$out" | grep -c 'retrying once')" = 1 ] || fail "direct: two rsync drops: the line is not printed once: $out"
  sc rsync 23
  call -- 'echo hi'
  want 23 'direct: an rsync that ended 23 is not a drop'; hasnt 'retrying once' 'direct: an rsync that ended 23 is not a drop'
  # two direct calls of one tree sync at once: the loser's wrapper ends 1 (its mv found .sync-id.new gone) and the box holds this tree
  sc rsync 1
  sc read 0 "0 $sid"
  call -- 'echo hi'
  want 0 'direct: a sibling synced this tree'; has 'put there by another call: not synced' 'direct: a sibling synced this tree'; reached 'direct: a sibling synced this tree'
  sc rsync 1
  call -- 'echo hi'
  want 1 'direct: an rsync that ended 1 with no id on the box'; hasnt 'put there by another call' 'direct: an rsync that ended 1 with no id on the box'
  sc read 255 0
  call -- 'echo hi'
  want 0 'direct: the ssh before the sync dropped'; has "${drops}255) before submit; retrying once" 'direct: the ssh before the sync dropped'
  sc ssh 255
  call -- 'echo hi'
  want 255 'direct: the job'"'"'s own ssh ends 255'; hasnt 'retrying once' 'direct: the job'"'"'s own ssh ends 255'
  [ "$(count "$d/ssh.log" 'echo hi')" = 1 ] || fail "direct: the job's own ssh ran $(count "$d/ssh.log" 'echo hi') times, not once"
  sc ssh 255 0
  call BLOOMERY_BOX_READONLY=1 -- 'echo hi'
  want 0 'a read: the ssh that looks for the directory dropped'; has "${drops}255) before submit; retrying once" 'a read: the ssh that looks for the directory dropped'
  # The queued sync. The stubs answer the read of the remote .sync-id (read.script: `rc [id]`), the rsync (rsync.script: rc) and the lock probe
  # after a failed rsync (probe.script: `rc lock [id]`, lock the flock's rc).
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: a tree the box lacks is synced and queued'
  [ -s "$d/rsync.log" ] || fail 'queue: a tree the box lacks: rsync was never called'
  sc read "0 $sid"
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: the box holds this tree'; has 'already holds this tree' 'queue: the box holds this tree'
  [ ! -s "$d/rsync.log" ] || fail 'queue: the box holds this tree: rsync ran'
  sc rsync 255 0
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: an rsync drop with the lock free'; has "${drops}255) before submit; retrying once" 'queue: an rsync drop with the lock free'
  [ "$(grep -c '' "$d/rsync.log")" = 2 ] || fail "queue: an rsync drop with the lock free: rsync ran $(grep -c '' "$d/rsync.log") times, not twice"
  sc rsync 12 0
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: an rsync 12 with the lock free is a drop'; has "${drops}12) before submit; retrying once" 'queue: an rsync 12 with the lock free is a drop'
  sc rsync 12 12
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 12 'queue: two rsync drops'; hasnt 'a job of this remote directory is running' 'queue: two rsync drops'
  sc read 255 0
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: the read of the remote id dropped'; has "${drops}255) before submit; retrying once" 'queue: the read of the remote id dropped'
  sc read 255 255
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 255 'queue: the read dropped twice'; [ ! -s "$d/rsync.log" ] || fail 'queue: the read dropped twice: rsync ran'
  # rc 83 with an equal tree: two lanes of one tree open on a box that lacks it; the loser's rsync cannot take the lock, and by its probe the
  # box holds this tree already (the lock still held by the winner's job, or free): it needs no sync and is not refused.
  sc rsync 12
  sc probe "0 1 $sid"
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: a sibling synced this tree, a job of it holds the lock'; [ -s "$d/boxq.log" ] || fail 'queue: a sibling synced this tree: no job was queued'; has 'put there by another call: not synced' 'queue: a sibling synced this tree, a job of it holds the lock'
  hasnt 'is running' 'queue: a sibling synced this tree, a job of it holds the lock'; hasnt 'retrying once' 'queue: a sibling synced this tree, a job of it holds the lock'
  [ "$(grep -c '' "$d/rsync.log")" = 1 ] || fail 'queue: a sibling synced this tree: rsync ran again'
  sc rsync 12
  sc probe "0 0 $sid"
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: a sibling synced this tree, the lock is free'; has 'put there by another call: not synced' 'queue: a sibling synced this tree, the lock is free'
  # a real race stays refused: a job runs in another tree
  sc read '0 ff'
  sc rsync 12
  sc probe '0 1 0123456789abcdef'
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 83 'queue: a job of another tree holds the lock'; has 'is held on stub); its tree cannot be replaced under it' 'queue: a job of another tree holds the lock'
  has "holds tree 0123456789abcdef and this tree is $sid" 'queue: a job of another tree holds the lock'; hasnt 'retrying once' 'queue: a job of another tree holds the lock'
  [ ! -s "$d/boxq.log" ] || fail 'queue: a job of another tree holds the lock: a job was queued'
  # a sync under way (lock held, no id): waited for, then this tree is there, or the lock is free and the call syncs itself, or the bound ends it 83
  sc rsync 12
  sc probe '0 1' '0 1' "0 1 $sid"
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: another call'"'"'s sync of this tree ends'; has 'another call is syncing it; waiting' 'queue: another call'"'"'s sync of this tree ends'
  has 'put there by another call' 'queue: another call'"'"'s sync of this tree ends'
  sc rsync 12 0
  sc probe '0 1' '0 0'
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: another call'"'"'s sync ended with another tree'; hasnt 'retrying once' 'queue: another call'"'"'s sync ended with another tree'
  [ "$(grep -c '' "$d/rsync.log")" = 2 ] || fail 'queue: another call'"'"'s sync ended with another tree: this call did not sync'
  sc rsync 12
  sc probe '0 1'
  bx=$bound
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  bx=
  want 83 'queue: a lock held with no tree id for good'; has 'has had no tree id for 2 s' 'queue: a lock held with no tree id for good'
  # after the submit nothing is retried here: the queue client's own rc passes
  printf '%s\n' 255 > "$d/boxq.rc"
  call BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 255 'queue: the queue client ends 255'; hasnt 'retrying once' 'queue: the queue client ends 255'
  [ "$(grep -c '' "$d/boxq.log")" = 1 ] || fail "queue: the queue client ran $(grep -c '' "$d/boxq.log") times, not once"
  # The sync is skipped when the box holds the tree (the header): under STUB_BOX=1 the stubs are a box that keeps its .sync-id. The tree's
  # id moves with an edit of one byte whose size and mtime stayed, a file added or taken away; a file rsync does not send moves nothing.
  local note=$d/tree/note.txt m0 box_sig='ControlMaster=auto -o ControlPath=' fb fbhad=0 hx
  fb=/tmp/bloomery-box-ssh-$(id -u)
  mtime() { python3 -c 'import os, sys; print(os.stat(sys.argv[1]).st_mtime_ns)' "$1"; }
  rm -f "$d/remote.id" "$d/mt"
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: a box with no id' 1
  [ "$(cat "$d/remote.id" 2> /dev/null)" = "$sid" ] || fail "sync: the id the box was left is '$(cat "$d/remote.id" 2> /dev/null)', not the tree's $sid"
  grep -qF -- 'rm -f ~/repo/x/.sync-id && rsync "$@" && mv -f ~/repo/x/.sync-id.new ~/repo/x/.sync-id' "$d/rsync.log" ||
    fail "sync: the rsync path does not remove the id before the sync and put it back after it: $(head -c 300 "$d/rsync.log")"
  muxed 'sync: a first call'
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the second call of an unchanged tree' 0
  has 'already holds this tree' 'sync: the second call of an unchanged tree'
  muxed 'sync: the second call'
  m0=$(mtime "$note")
  touch -r "$note" "$d/mt"
  printf 'b\n' > "$note"
  touch -r "$d/mt" "$note"
  [ "$(mtime "$note")" = "$m0" ] || fail 'sync: the test could not put the mtime back, so the next case would pass on it'
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: a tracked file edited by one byte, size and mtime as they were' 1
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the edited tree again' 0
  printf 'a\n' > "$note"
  touch -r "$d/mt" "$note"
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the edit put back (the box holds the edited tree)' 1
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the tree after the edit was put back' 0
  printf 'x\n' > "$d/tree/new.txt"
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: an untracked file' 1
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the tree with the untracked file' 0
  rm "$d/tree/new.txt"
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the untracked file taken away' 1
  mkdir -p "$d/tree/target"
  printf 'x' > "$d/tree/target/o"
  : > "$d/tree/x.ptx"
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: files rsync does not send (target/, a top-level .ptx)' 0
  rm -rf "$d/tree/target" "$d/tree/x.ptx"
  for hx in ffffffffffffffff ''; do
    printf '%s\n' "$hx" > "$d/remote.id"
    call STUB_BOX=1 -- 'echo hi'
    synced "sync: the box holds the id '$hx'" 1
    [ "$(cat "$d/remote.id")" = "$sid" ] || fail "sync: the id the box was left after '$hx' is '$(cat "$d/remote.id")', not $sid"
  done
  printf '%s\n' ffffffffffffffff > "$d/remote.id"
  sc rsync 23
  call STUB_BOX=1 -- 'echo hi'
  want 23 'sync: a sync that failed'
  [ ! -s "$d/remote.id" ] || fail "sync: a sync that failed left the id '$(cat "$d/remote.id")' on the box"
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: the call after a failed sync' 1
  sc read 255 255
  call STUB_BOX=1 -- 'echo hi'
  want 255 'sync: the read of the id dropped twice'; [ "$(nsync)" = 0 ] || fail 'sync: the read of the id dropped twice: rsync ran'
  # a read syncs nothing and a queued call shares the record with a direct one
  call STUB_BOX=1 BLOOMERY_BOX_READONLY=1 -- 'echo hi'
  synced 'sync: a read' 0
  muxed 'sync: a read'
  grep -qF -- "ControlPath=$hs/.cache/bloomery/box-ssh/%C" "$d/ssh.log" || fail "sync: the socket is not under ~/.cache/bloomery/box-ssh: $(head -c 300 "$d/ssh.log")"
  [ -d "$hs/.cache/bloomery/box-ssh" ] || fail 'sync: the socket directory was not made'
  call STUB_BOX=1 BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: after a direct call of the same tree'; [ "$(nsync)" = 0 ] || fail "queue: after a direct call of the same tree: rsync ran $(nsync) times"
  [ -s "$d/boxq.log" ] || fail 'queue: after a direct call of the same tree: no job was queued'
  muxed 'queue: the ssh before the submit'
  case $(cat "$d/boxq.ssh") in
    "ssh -o $box_sig"*"/%C -o ControlPersist=300 -o ServerAliveInterval=15 -o ServerAliveCountMax=4") ;;
    *) fail "queue: the queue client's ssh is '$(cat "$d/boxq.ssh")', not one with the connection sharing options" ;;
  esac
  call BOXQ_SSH=mine STUB_BOX=1 BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  [ "$(cat "$d/boxq.ssh")" = mine ] || fail "queue: the caller's BOXQ_SSH became '$(cat "$d/boxq.ssh")'"
  printf 'b\n' > "$note"
  call STUB_BOX=1 BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  want 0 'queue: a changed tree'; [ "$(nsync)" = 1 ] || fail "queue: a changed tree: rsync ran $(nsync) times, not once"
  muxed 'queue: a changed tree'
  grep -qF -- 'flock -n -x /root/bloomery-queue/dir-x.lock' "$d/rsync.log" || fail 'queue: the sync is not behind the dir lock'
  call STUB_BOX=1 -- 'echo hi'
  synced 'sync: a direct call of the tree a queued call synced' 0
  printf 'a\n' > "$note"
  touch -r "$d/mt" "$note"
  rm -f "$d/mt" "$d/remote.id"
  # a home whose directory is too long for a socket (or holds a space) uses /tmp/bloomery-box-ssh-<uid>; one whose directory cannot be made
  # leaves the call on plain ssh, with a line saying so
  [ ! -d "$fb" ] || fbhad=1
  for hx in "$hs/a-home-whose-directory-is-too-long-for-a-socket" "$hs/a b"; do
    call HOME="$hx" -- 'echo hi'
    want 0 "sharing: the home '${hx#"$hs"/}'"; muxed "sharing: the home '${hx#"$hs"/}'"
    grep -qF -- "ControlPath=$fb/%C" "$d/ssh.log" || fail "sharing: the home '${hx#"$hs"/}' did not use $fb: $(head -c 300 "$d/ssh.log")"
  done
  [ "$fbhad" = 1 ] || rmdir "$fb" 2> /dev/null || true
  mkdir -p "$hs/nh"
  : > "$hs/nh/.cache"
  call HOME="$hs/nh" -- 'echo hi'
  want 0 'sharing: a directory that cannot be made'; reached 'sharing: a directory that cannot be made'
  has 'cannot be made or closed to others: this call runs without connection sharing' 'sharing: a directory that cannot be made'
  [ "$(count "$d/ssh.mux" shared)" = 0 ] && [ "$(count "$d/rsync.mux" shared)" = 0 ] || fail 'sharing: a directory that cannot be made: a call carried the options'
  # BLOOMERY_BOX_PIDDIR (the reap of the removed tools/gate-batch.sh (commit eae0d60f2)): a call files its own pid there while it runs and removes it on exit, TERM included;
  # queue mode files nothing (it execs this shell away), and unset, nothing is filed anywhere.
  local pd=$d/pids line bpid
  : > "$d/pid.log"
  call BLOOMERY_BOX_PIDDIR="$pd" -- 'echo hi'
  want 0 'a registered call'; reached 'a registered call'
  read -r line < "$d/pid.log" || line=
  bpid=${line%% *}
  [ -n "$bpid" ] && [ "$line" = "$bpid $bpid" ] || fail "a registered call: the ssh stub read '<its parent> <the directory>' as '$line', want '$bpid $bpid'"
  [ -z "$(ls "$pd" 2> /dev/null)" ] || fail "a registered call: its pid file outlived it: $(ls "$pd")"
  rm -rf "$pd"
  call BLOOMERY_BOX_PIDDIR="$pd" BLOOMERY_BOX_QUEUE=1 -- 'echo hi'
  [ ! -e "$pd" ] || fail "a queued call filed a pid: $(ls "$pd")"
  rm -f "$d/ssh.pid" "$d/release"
  env -i PATH="$d/stub:/usr/bin:/bin" HOME="$hs" TZ=UTC BLOOMERY_BOX=stub BLOOMERY_REMOTE='~/repo/x' BLOOMERY_BOX_PIDDIR="$pd" STUB_HOLD=1 \
    bash "$box" 'echo hi' > /dev/null 2>&1 &
  bpid=$!
  wait_for 'a running call: the ssh stub never held it' non_empty "$d/ssh.pid" || true
  [ -e "$pd/$bpid" ] || fail "a running call: no pid file $pd/$bpid (the directory holds '$(ls "$pd" 2> /dev/null)')"
  kill -TERM "$bpid" 2> /dev/null || true
  : > "$d/release"
  wait "$bpid" 2> /dev/null || true
  [ ! -e "$pd/$bpid" ] || fail "a call ended by TERM left its pid file $pd/$bpid"
  # BLOOMERY_BOX_VIA=pumasi: the call goes through a stub pumasi and never reaches ssh or rsync; a read and a hold owner's call keep to ssh.
  call BLOOMERY_BOX_VIA=pumasi -- 'echo hi'
  want 69 'no pumasi'; untouched 'no pumasi'; has 'no pumasi on PATH' 'no pumasi'
  cat > "$d/stub/pumasi" << 'STUB'
#!/bin/sh
D=$(cd "$(dirname "$0")/.." && pwd)
printf '%s\n' "$PWD" "$@" > "$D/pumasi.log"
[ "${STUB_EXEC_REMOTE:-0}" = 1 ] || exit "${STUB_RC:-0}"
for command do :; done
cd "$D/tree" && exec bash -c "$command"
STUB
  chmod +x "$d/stub/pumasi"
  call BLOOMERY_BOX_VIA=pumasi BLOOMERY_BOX_WAIT=7 STUB_RC=3 -- 'echo hi'
  want 3 'via pumasi'; untouched 'via pumasi'
  [ "$(head -n 1 "$d/pumasi.log")" = "$(cd "$(dirname "$box")/.." && pwd)" ] || fail "via pumasi: it ran in $(head -n 1 "$d/pumasi.log"), not at the top of the tree"
  [ "$(sed -n '2,11p' "$d/pumasi.log" | tr '\n' ' ')" = 'run --host stub --wait 7s --as echo hi -- bash -c ' ] || fail "via pumasi: its words are $(sed -n '2,11p' "$d/pumasi.log" | tr '\n' ' ')"
  { grep -q 'lease_guard 7 ' "$d/pumasi.log" && grep -q 'echo hi$' "$d/pumasi.log"; } || fail 'via pumasi: the command went without the guard'
  ! grep -q '/repo/x' "$d/pumasi.log" || fail 'via pumasi: the command names the remote directory'
  : > "$d/pumasi.log"
  call BLOOMERY_BOX_VIA=pumasi BLOOMERY_BOX_READONLY=1 -- 'echo hi'
  want 0 'a read via pumasi'; reached 'a read via pumasi'; has 'a read goes over ssh to ~/repo/x, although' 'a read via pumasi says which directory it reads'
  call BLOOMERY_BOX_VIA=pumasi BLOOMERY_HOLD_OWNER=aa -- 'echo hi'
  want 0 'an owner via pumasi'; reached 'an owner via pumasi'
  call BLOOMERY_BOX_VIA=pumasi -- 'bash tools/release/build.sh 0.0.2; echo hi'
  want 0 'a release via pumasi'; reached 'a release via pumasi'; has 'a release command goes over ssh' 'a release via pumasi'
  call BLOOMERY_BOX_VIA=pumasi -- 'setsid -f sleep 1; echo hi'
  want 0 'setsid via pumasi'; reached 'setsid via pumasi'; has 'outlives its call goes over ssh' 'setsid via pumasi'
  call BLOOMERY_BOX_VIA=ssh -- 'echo hi'
  want 0 'via ssh'; reached 'via ssh'
  for t in 'BLOOMERY_BOX_VIA=rsh' 'BLOOMERY_BOX_VIA=pumasi BLOOMERY_BOX_QUEUE=1'; do
    # shellcheck disable=SC2086 # the words are the variables
    call $t -- 'echo hi'
    want 64 "$t"; untouched "$t"
  done
  call -- --hold up aa
  call BLOOMERY_BOX_VIA=pumasi -- 'echo hi'
  want 75 'a hold, via pumasi'
  call -- --hold down aa
  [ ! -s "$d/pumasi.log" ] || fail "pumasi was reached by a call that must not: $(head -c 200 "$d/pumasi.log")"
  # BLOOMERY_BOX_GET, and lock-back.sh, which has nothing of its own to read there
  call BLOOMERY_BOX_VIA=pumasi BLOOMERY_BOX_GET='Cargo.lock a/b' -- 'echo hi'
  want 0 'files to bring back'
  [ "$(sed -n '2,8p' "$d/pumasi.log" | tr '\n' ' ')" = 'run --get Cargo.lock --get a/b --host stub ' ] || fail "files to bring back: its words are $(sed -n '2,8p' "$d/pumasi.log" | tr '\n' ' ')"
  local lb
  lb=$(dirname "$box")/lock-back.sh
  if [ -f "$lb" ]; then
    : > "$d/ssh.log"
    rc=0
    out=$(env -i PATH="$d/stub:/usr/bin:/bin" HOME="$hs" BLOOMERY_BOX=stub BLOOMERY_BOX_VIA=pumasi bash "$lb" 2>&1 < /dev/null) || rc=$?
    want 64 'lock-back via pumasi, nothing brought'; untouched 'lock-back via pumasi, nothing brought'; has 'BLOOMERY_BOX_GET' 'lock-back via pumasi, nothing brought'
    rc=0
    out=$(env -i PATH="$d/stub:/usr/bin:/bin" HOME="$hs" BLOOMERY_BOX=stub BLOOMERY_BOX_VIA=pumasi BLOOMERY_BOX_GET=Cargo.lock bash "$lb" 2>&1 < /dev/null) || rc=$?
    want 0 'lock-back via pumasi'; untouched 'lock-back via pumasi'
  fi
  # a command that runs a binary of target/ and builds none answers only for this tree's build
  call BLOOMERY_BOX_VIA=pumasi -- 'target/release/x'
  want 0 'a bare binary'; grep -q 'PUMASI_CHECKOUT-}" = tree' "$d/pumasi.log" || fail 'a bare binary: whose build it is goes unasked'
  call BLOOMERY_BOX_VIA=pumasi -- 'cargo build && target/debug/x'
  want 0 'a build and its binary'; ! grep -q PUMASI_CHECKOUT "$d/pumasi.log" || fail 'a build and its binary: asked whose build it is'
  # Execute the actual remote command under a fake environment: query failures must stop
  # both A6000 selections before the command's side effect, even when a Bloomery lock is held.
  mkdir -p "$d/tree/tools/ref/models"
  printf ':\n' > "$hs/bloomery-env.sh"
  printf 'BLOOMERY_MODEL=stub\nMODEL=/unused\nBLOOMERY_DATA=/unused\n' > "$d/tree/tools/ref/ref-paths.sh"
  printf 'V41_MODEL=/unused\n' > "$d/tree/tools/ref/models/deepseek41.sh"
  cat > "$d/stub/nvidia-smi" << 'STUB'
#!/bin/sh
case "$*" in
  *--query-gpu=*) printf 'GPU-A6000, NVIDIA RTX A6000\nGPU-3090, NVIDIA GeForce RTX 3090\n' ;;
  *--query-compute-apps=pid*)
    [ -z "$STUB_APPS" ] || printf '%s\n' "$STUB_APPS"
    exit "$STUB_APPS_RC" ;;
  *) exit 64 ;;
esac
STUB
  printf '#!/bin/sh\nprintf "inactive\\n"\nexit 3\n' > "$d/stub/systemctl"
  cat > "$d/stub/flock" << 'STUB'
#!/bin/sh
case "$*" in
  *bloomery-gate-a6000.lock*) exit "$STUB_GATE_RC" ;;
  *bloomery-cpu.lock*) exit "$STUB_LEASE_RC" ;;
  *) exit 64 ;;
esac
STUB
  chmod +x "$d/stub/nvidia-smi" "$d/stub/systemctl" "$d/stub/flock"
  local card name query_rc apps gate_rc lease_rc expected visible
  for card in a6000 both; do
    visible=GPU-A6000
    [ "$card" != both ] || visible=GPU-3090,GPU-A6000
    while read -r name query_rc apps gate_rc lease_rc expected; do
      [ "$apps" != - ] || apps=
      rm -f "$d/launched"
      # Keep the marker relative: read-only command inspection must not interpret
      # TMPDIR's directory names as build commands.
      call BLOOMERY_BOX_READONLY=1 BLOOMERY_REMOTE="$d/tree" BLOOMERY_CARD="$card" STUB_EXEC_REMOTE=1 \
        STUB_APPS="$apps" STUB_APPS_RC="$query_rc" STUB_GATE_RC="$gate_rc" STUB_LEASE_RC="$lease_rc" \
        -- 'printf "%s\n" "$CUDA_VISIBLE_DEVICES" > ../launched'
      want "$expected" "$card $name"
      if [ "$expected" = 0 ]; then
        [ -f "$d/launched" ] && [ "$(cat "$d/launched")" = "$visible" ] || fail "$card $name: command did not run with the selected devices"
      else
        [ ! -e "$d/launched" ] || fail "$card $name: refused command still ran"
      fi
    done << 'CASES'
empty 0 - 0 0 0
busy 0 1234 0 0 75
failed-empty 42 - 0 0 75
failed-partial 42 1234 0 0 75
busy-gate-held 0 1234 1 0 0
busy-lease-held 0 1234 0 1 0
failed-gate-held 42 1234 1 0 75
failed-lease-held 42 - 0 1 75
CASES
  done
  # A machine with one card declares it in its environment file (BLOOMERY_BOX_CARD=local): a lane that names a card means the card in view,
  # the pin is read against nvidia-smi's list, and the command sees BLOOMERY_BOX_CARD=local. Undeclared, a lane that names a card the machine
  # does not list is a refusal (64) that names the list, never contention (75).
  cat > "$d/stub/nvidia-smi" << 'STUB'
#!/bin/sh
case "$*" in
  *--query-gpu=uuid\ *) printf 'GPU-5090\n' ;;
  *--query-gpu=name,uuid*) printf 'NVIDIA GeForce RTX 5090, GPU-5090\n' ;;
  *--query-gpu=uuid,name*) printf 'GPU-5090, NVIDIA GeForce RTX 5090\n' ;;
  *--query-compute-apps=*) ;;
  *) exit 64 ;;
esac
STUB
  chmod +x "$d/stub/nvidia-smi"
  mkdir -p "$d/tree/tools/ref"
  cp "$(dirname "$0")/ref/cards.sh" "$d/tree/tools/ref/cards.sh"
  printf 'export CUDA_VISIBLE_DEVICES=GPU-5090\n' > "$hs/bloomery-env.sh"
  for card in a6000 both; do
    rm -f "$d/launched"
    call BLOOMERY_BOX_READONLY=1 BLOOMERY_REMOTE="$d/tree" BLOOMERY_CARD="$card" STUB_EXEC_REMOTE=1 -- 'printf "%s %s\n" "$CUDA_VISIBLE_DEVICES" "$BLOOMERY_BOX_CARD" > ../launched'
    want 64 "undeclared one-card box, lane $card"
    has "names $([ "$card" = a6000 ] && echo 'the A6000' || echo 'the A6000 and the 3090') and nvidia-smi lists no such card: NVIDIA GeForce RTX 5090, GPU-5090 " "undeclared one-card box, lane $card"
    has 'declares it in its environment file (BLOOMERY_BOX_CARD=local)' "undeclared one-card box, lane $card says what to do"
    [ ! -e "$d/launched" ] || fail "undeclared one-card box, lane $card: the refused command ran"
  done
  printf 'export CUDA_VISIBLE_DEVICES=GPU-5090 BLOOMERY_BOX_CARD=local\n' > "$hs/bloomery-env.sh"
  for card in 3090 a6000; do
    rm -f "$d/launched"
    call BLOOMERY_BOX_READONLY=1 BLOOMERY_REMOTE="$d/tree" BLOOMERY_CARD="$card" STUB_EXEC_REMOTE=1 -- 'printf "%s %s\n" "$CUDA_VISIBLE_DEVICES" "$BLOOMERY_BOX_CARD" > ../launched'
    want 0 "declared one-card box, lane $card"
    [ "$(cat "$d/launched" 2> /dev/null)" = 'GPU-5090 local' ] || fail "declared one-card box, lane $card: the command saw '$(cat "$d/launched" 2> /dev/null)', not 'GPU-5090 local'"
  done
  rm -f "$d/launched"
  call BLOOMERY_BOX_READONLY=1 BLOOMERY_REMOTE="$d/tree" BLOOMERY_CARD=both STUB_EXEC_REMOTE=1 -- 'printf "%s %s\n" "$CUDA_VISIBLE_DEVICES" "$BLOOMERY_BOX_CARD" > ../launched'
  want 64 'declared one-card box, lane both'; has 'BLOOMERY_CARD=both runs on two or more cards in view, and this machine has 1 in view: GPU-5090' 'declared one-card box, lane both'
  [ ! -e "$d/launched" ] || fail 'declared one-card box, lane both: the refused command ran'
  # the pin check is part of every call that is not a read (and not a lane `none` job), and of no read
  printf ':\n' > "$hs/bloomery-env.sh"
  call -- 'echo hi'
  want 0 'a call that is not a read'; grep -q -- 'cards_pin_check box.sh' "$d/ssh.log" || fail "a call that is not a read: no card pin check in the remote command: $(head -c 200 "$d/ssh.log")"
  call BLOOMERY_BOX_READONLY=1 -- 'echo hi'
  want 0 'a read'; ! grep -q -- 'cards_pin_check' "$d/ssh.log" || fail "a read: the remote command checks the card pin: $(head -c 200 "$d/ssh.log")"
  # A tree whose HEAD reads but whose status does not (a corrupt index): the call stops 70 naming the tree and Git's exit
  # code, and the command never reaches ssh — a commit whose dirt is unreadable is not one BLOOMERY_GIT_COMMIT gets to export.
  printf 'x' > "$d/tree/.git/index"
  call -- 'echo hi'
  want 70 'a corrupt index'
  has "box.sh: git status in $d/tree failed (git exit 128)" 'a corrupt index names the tree and Git exit code'
  has '-dirty mark' 'a corrupt index says what the mark would have been'
  grep -q -- 'echo hi' "$d/ssh.log" && fail "a corrupt index: the command reached ssh (REMOTE_CMD was built): $(head -c 160 "$d/ssh.log")"
  rm -rf "$d" "$hs"
  if [ "$fails" != 0 ]; then
    echo "box.sh: self-test $fails failed" >&2
    return 1
  fi
  echo "box.sh: self-test ok"
}

case ${1:-} in
  --hold) shift; rc=0; hold_cmd "$@" || rc=$?; exit "$rc" ;;
  --self-test) shift; rc=0; self_test "$@" || rc=$?; exit "$rc" ;;
  --tree-id) shift; tree_id "${1:-$(cd "$(dirname "$0")/.." && pwd)}"; exit ;;
esac
# The registration the removed tools/gate-batch.sh (commit eae0d60f2) reaped by (its stop and dead-lane paths): BLOOMERY_BOX_PIDDIR names a directory, and a call that finds
# it set files its own pid there while it runs, an empty file named <pid>, removed on exit, TERM included (a KILLed call leaves its file, so the
# reader checks the process still reads as box.sh). Unset: nothing happens. Not in local or queue mode, which exec this shell away (the pid would be
# bash -c's or boxq.py's).
BOX_PIDFILE=
if [ -n "${BLOOMERY_BOX_PIDDIR:-}" ] && [ "${BLOOMERY_BOX_LOCAL:-0}" != 1 ] && [ "${BLOOMERY_BOX_QUEUE:-0}" != 1 ]; then
  if { mkdir -p "$BLOOMERY_BOX_PIDDIR" && : > "$BLOOMERY_BOX_PIDDIR/$$"; } 2> /dev/null; then
    BOX_PIDFILE=$BLOOMERY_BOX_PIDDIR/$$
    trap 'rm -f "$BOX_PIDFILE"' EXIT
  fi
fi
HOST=${BLOOMERY_BOX:-ws}
REMOTE=${BLOOMERY_REMOTE:-"~/repo/$(basename "$(cd "$(dirname "$0")/.." && pwd)")"}
HERE=$(cd "$(dirname "$0")/.." && pwd)
BOX_WAIT=${BLOOMERY_BOX_WAIT:-1800}
case $BOX_WAIT in
  '' | *[!0-9]*) echo "box.sh: BLOOMERY_BOX_WAIT is whole seconds (0: do not wait), got '$BOX_WAIT'" >&2; exit 64 ;;
esac
HOLD_OWNER=${BLOOMERY_HOLD_OWNER:-}
case $HOLD_OWNER in
  *[!A-Za-z0-9_]*) echo "box.sh: BLOOMERY_HOLD_OWNER is the <owner> of /root/bloomery-<owner>-hold (letters, digits, _), got '$HOLD_OWNER'" >&2; exit 64 ;;
esac
# The tier (the header), named before anything is synced: a refusal touches nothing on the box.
TIER_MAC=${BLOOMERY_TIER:-} TIER_BOX=
# BLOOMERY_BOX_ENV is split once, on spaces, tabs and newlines (as the removed tools/gate-batch.sh (commit eae0d60f2) word-split it).
read -r -d '' -a box_env < <(printf '%s\0' "${BLOOMERY_BOX_ENV:-}") ||
  { echo "box.sh: BLOOMERY_BOX_ENV could not be read" >&2; exit 70; }
for kv in ${box_env[@]+"${box_env[@]}"}; do
  [ "${kv%%=*}" != BLOOMERY_TIER ] || TIER_BOX=${kv#*=}
done
for t in "$TIER_MAC" "$TIER_BOX"; do
  case "$t" in
    '' | real | fixture) ;;
    *) echo "box.sh: BLOOMERY_TIER is real or fixture (unset: real), got '$t'" >&2; exit 64 ;;
  esac
done
if [ -n "$TIER_MAC" ] && [ -n "$TIER_BOX" ] && [ "$TIER_MAC" != "$TIER_BOX" ]; then
  echo "box.sh: BLOOMERY_TIER is '$TIER_MAC' in the environment and '$TIER_BOX' in BLOOMERY_BOX_ENV: name one" >&2
  exit 64
fi
TIER=${TIER_BOX:-${TIER_MAC:-real}}
# Exported ahead of the profile below, so ref-paths.sh sees it; nothing is added for a command that names none.
TIERX=
[ -z "$TIER_MAC$TIER_BOX" ] || TIERX="export BLOOMERY_TIER=$TIER && "
# The fixture variant (the header), read the same way: a BLOOMERY_BOX_ENV entry is exported after the profile, too late for the file it names.
VAR_MAC=${BLOOMERY_FIXTURE_VARIANT:-} VAR_BOX=
for kv in ${box_env[@]+"${box_env[@]}"}; do
  [ "${kv%%=*}" != BLOOMERY_FIXTURE_VARIANT ] || VAR_BOX=${kv#*=}
done
if [ -n "$VAR_MAC" ] && [ -n "$VAR_BOX" ] && [ "$VAR_MAC" != "$VAR_BOX" ]; then
  echo "box.sh: BLOOMERY_FIXTURE_VARIANT is '$VAR_MAC' in the environment and '$VAR_BOX' in BLOOMERY_BOX_ENV: name one" >&2
  exit 64
fi
VARIANT=${VAR_BOX:-$VAR_MAC}
case "$VARIANT" in
  *[!a-z0-9]*) echo "box.sh: BLOOMERY_FIXTURE_VARIANT is a tag of tools/fixture-variants.tsv, lower-case letters and digits, got '$VARIANT'" >&2; exit 64 ;;
esac
if [ -n "$VARIANT" ] && [ "$TIER" != fixture ]; then
  echo "box.sh: BLOOMERY_FIXTURE_VARIANT=$VARIANT, but the tier is $TIER: a variant is a requantized fixture file, and nothing runs on a real file under a variant's name" >&2
  exit 64
fi
VARX=
[ -z "$VARIANT" ] || VARX="export BLOOMERY_FIXTURE_VARIANT=$VARIANT && "
# The arch (the header), named before anything is synced: a refusal touches nothing on the box. Only an arch somebody NAMED crosses
# from this side: BLOOMERY_ARCH in the environment (the justfile exports none: `just` on a machine with no card has no arch to offer, and
# a guess exported would read as a name) or an entry of BLOOMERY_BOX_ENV. An unnamed arch is the one of the machine the command runs on,
# selected there (ARCHR, below).
ARCHX='' ARCH_ENTRY='' ARCH_SEEN=0 ARCH_VALUE=''
for kv in ${box_env[@]+"${box_env[@]}"}; do
  if [ "${kv%%=*}" = BLOOMERY_ARCH ]; then
    ARCH_SEEN=1 ARCH_ENTRY=${kv#*=}
  fi
done
if [ -n "${BLOOMERY_ARCH+x}" ] || [ "$ARCH_SEEN" = 1 ]; then
  # shellcheck source=tools/arch.sh
  source "$HERE/tools/arch.sh"
  if [ -n "${BLOOMERY_ARCH+x}" ]; then
    bloomery_arch box.sh || exit $?
    ARCH_VALUE=$ARCH ARCHX="export BLOOMERY_ARCH=$ARCH && "
    if [ "$ARCH_SEEN" = 1 ] && [ "$ARCH_ENTRY" != "$ARCH" ]; then
      echo "box.sh: BLOOMERY_ARCH is '$ARCH_ENTRY' in BLOOMERY_BOX_ENV and '$ARCH' in the environment: name it once" >&2
      exit 64
    fi
  else
    # An entry alone names the arch of the command (ENVS exports it); only its shape is read here.
    ( BLOOMERY_ARCH=$ARCH_ENTRY; bloomery_arch box.sh ) || exit $?
    ARCH_VALUE=$ARCH_ENTRY
  fi
fi
# An arch the command spells itself (`cargo oxide build --arch sm_86`) is a build for that arch, whatever tools/arch.sh would select on
# the machine it runs on: the tools it runs there read BLOOMERY_ARCH, so a spelled arch that is not that value is refused by name, here
# when an arch was named and on the machine itself when none was (ARCHR). A recipe spells none: its `{{arch}}` is `$BLOOMERY_ARCH`.
ARCH_LITS=
arch_rest=$*
arch_re='oxide[^&|;]*--arch[[:space:]]+(sm_[0-9]+[af]?)([^A-Za-z0-9_]|$)'
while [[ $arch_rest =~ $arch_re ]]; do
  case " $ARCH_LITS " in *" ${BASH_REMATCH[1]} "*) ;; *) ARCH_LITS="$ARCH_LITS ${BASH_REMATCH[1]}" ;; esac
  arch_rest=${arch_rest#*"${BASH_REMATCH[0]}"}
done
if [ -n "$ARCH_VALUE" ]; then
  for arch_lit in $ARCH_LITS; do
    if [ "$arch_lit" != "$ARCH_VALUE" ]; then
      echo "box.sh: the command builds --arch $arch_lit, and BLOOMERY_ARCH is $ARCH_VALUE: name the arch once, in the environment, and write \$BLOOMERY_ARCH in the command" >&2
      exit 64
    fi
  done
fi
QUEUE=0
case ${BLOOMERY_BOX_QUEUE:-0} in
  0) ;;
  1) QUEUE=1 ;;
  *) echo "box.sh: BLOOMERY_BOX_QUEUE is 1 (a job of the box queue), or 0 or unset (the command runs directly), got '$BLOOMERY_BOX_QUEUE'" >&2; exit 64 ;;
esac
# Local mode (the header): the command's directory is this tree, and nothing below syncs or ssh's.
LOCAL=${BLOOMERY_BOX_LOCAL:-0}
# shellcheck disable=SC2088 # the box's shell expands the '~'
DIR=$REMOTE ENVF='~/bloomery-env.sh'
case $LOCAL in
  0) ;;
  1)
    if [ "$QUEUE" = 1 ]; then
      echo "box.sh: BLOOMERY_BOX_QUEUE=1 makes the command a job of the box's queue, and BLOOMERY_BOX_LOCAL=1 runs it here: name one" >&2
      exit 64
    fi
    if [ "$(uname -s)" != Linux ]; then
      echo "box.sh: BLOOMERY_BOX_LOCAL=1 runs the box's commands here, and they need Linux (this is $(uname -s)); a Mac runs the static tier, just mac-static" >&2
      exit 64
    fi
    # shellcheck source=tools/ref/lease-probe.sh
    . "$HERE/tools/ref/lease-probe.sh"
    if on_box; then
      echo "box.sh: BLOOMERY_BOX_LOCAL=1 on the machine whose lease is $BOX_LEASE (the box): local mode's locks under BLOOMERY_LOCK_DIR would not keep its gates off the box's own; run box commands from another machine. If this machine is not the box, a lock script run as root without BLOOMERY_LOCK_DIR made that file (flock creates the file it probes): remove it" >&2
      exit 64
    fi
    LOCAL_ENV=${BLOOMERY_ENV_FILE:-$HOME/bloomery-env.sh}
    if [ ! -f "$LOCAL_ENV" ]; then
      echo "box.sh: BLOOMERY_BOX_LOCAL=1 sources the environment file BLOOMERY_ENV_FILE (default ~/bloomery-env.sh), and '$LOCAL_ENV' is not there: write the toolchain block of docs/BUILD.md into it" >&2
      exit 69
    fi
    LOCAL_ENV=$(cd "$(dirname "$LOCAL_ENV")" && pwd)/${LOCAL_ENV##*/}
    LOCK_DIR=${BLOOMERY_LOCK_DIR:-$HOME/.cache/bloomery/locks}
    case $LOCK_DIR in
      /*) ;;
      *) echo "box.sh: BLOOMERY_LOCK_DIR '$LOCK_DIR' is relative, and every tree on this machine has to take its locks in one directory: name it from / (default ~/.cache/bloomery/locks)" >&2; exit 64 ;;
    esac
    if box_lock_dir "$LOCK_DIR"; then
      echo "box.sh: BLOOMERY_LOCK_DIR=$LOCK_DIR is the box's lock directory: local mode's guard would make $BOX_LEASE there, the file that marks the box, and refuse every later call; name another (default ~/.cache/bloomery/locks)" >&2
      exit 64
    fi
    mkdir -p "$LOCK_DIR" || { echo "box.sh: BLOOMERY_LOCK_DIR '$LOCK_DIR' cannot be made" >&2; exit 69; }
    DIR=$(printf %q "$HERE") ENVF=$(printf %q "$LOCAL_ENV")
    ;;
  *) echo "box.sh: BLOOMERY_BOX_LOCAL is 1 (run here) or 0/unset (run on the box), got '$LOCAL'" >&2; exit 64 ;;
esac
# The way to the box (the header): a read and a hold owner's call keep to ssh.
VIA=${BLOOMERY_BOX_VIA:-ssh}
case $VIA in
  ssh) ;;
  pumasi)
    if [ "$LOCAL" = 1 ] || [ "$QUEUE" = 1 ]; then
      echo "box.sh: BLOOMERY_BOX_VIA=pumasi sends the command to the box itself: not with BLOOMERY_BOX_LOCAL=1 or BLOOMERY_BOX_QUEUE=1" >&2
      exit 64
    fi
    via_ssh=
    if [ "${BLOOMERY_BOX_READONLY:-0}" != 0 ]; then
      via_ssh="a read"
    elif [ -n "$HOLD_OWNER" ]; then
      via_ssh="a call of the hold's owner"
    elif [[ $* == *tools/release/* ]]; then
      via_ssh="a release command"
    elif [[ $* == *setsid* ]]; then
      via_ssh="a command that outlives its call"
    fi
    if [ -n "$via_ssh" ]; then
      VIA=ssh
      echo "box.sh: $via_ssh goes over ssh to $REMOTE, although BLOOMERY_BOX_VIA=pumasi: that directory is not where commands through pumasi ran, and what is there may be older" >&2
    elif ! command -v pumasi > /dev/null; then
      echo "box.sh: BLOOMERY_BOX_VIA=pumasi, and there is no pumasi on PATH" >&2
      exit 69
    else
      DIR=.
    fi
    ;;
  *) echo "box.sh: BLOOMERY_BOX_VIA is ssh (or unset) or pumasi, got '$VIA'" >&2; exit 64 ;;
esac
READONLY=0
case ${BLOOMERY_BOX_READONLY:-0} in
  0) GUARD="( cd $DIR && . tools/ref/lease-probe.sh && lease_guard $BOX_WAIT $HOLD_OWNER ) && " ;;
  1)
    READONLY=1
    GUARD=
    ro_build='(^|[^A-Za-z0-9_])(cargo|just|make|cmake|ninja)([^A-Za-z0-9_]|$)'
    if [[ $* =~ $ro_build ]]; then
      echo "box.sh: BLOOMERY_BOX_READONLY=1 is for reads, and this command names '${BASH_REMATCH[2]}': run it without the opt-in, behind the guard" >&2
      exit 64
    fi
    case $* in
      *target/*) echo "box.sh: BLOOMERY_BOX_READONLY=1 is for reads, and this command names 'target/' (one of our binaries): run it without the opt-in, behind the guard" >&2; exit 64 ;;
    esac
    ;;
  *) echo "box.sh: BLOOMERY_BOX_READONLY is 1 (a read), or 0 or unset (behind the guard), got '$BLOOMERY_BOX_READONLY'" >&2; exit 64 ;;
esac
# A read never goes through the queue. The queue's settings (the header) are named before anything is synced: a refusal touches nothing.
[ "$READONLY" = 0 ] || QUEUE=0
QLOCK_DIR=/root/bloomery-queue
QKEY= QLOCK= QCLASS= QLANE= QPRED= SYNC_ID=
if [ "$QUEUE" = 1 ]; then
  # A queued job has no stdin (the header): a script piped or redirected in would never reach it, and the job would run an empty
  # one and end 0. Input on stdin (a non-empty file, or a pipe that yields a byte within 1 s) is refused before anything is
  # synced; an open, empty pipe costs that second and passes. The read's delimiter is NUL (`-d ''`), so a NUL counts: bash's
  # default read skips one. `read -t 0` is no poll on bash 3.2, and LC_ALL=C makes `-n 1` one byte.
  if { [ -f /dev/stdin ] && [ -s /dev/stdin ]; } || { [ -p /dev/stdin ] && LC_ALL=C IFS= read -r -d '' -t 1 -n 1 _ 2> /dev/null; }; then
    echo "box.sh: BLOOMERY_BOX_QUEUE=1 and input on stdin: a queued job has no stdin, so it would run without it; put the script in the tree or the command, or run with < /dev/null" >&2
    exit 64
  fi
  QKEY=$(basename "$REMOTE")
  case $QKEY in
    '' | *[!A-Za-z0-9._-]*) echo "box.sh: the remote directory's name is the dir lock's key, [A-Za-z0-9._-]+, got '$QKEY' (BLOOMERY_REMOTE=$REMOTE)" >&2; exit 64 ;;
  esac
  QLOCK=$QLOCK_DIR/dir-$QKEY.lock
  QCLASS=${BLOOMERY_Q_CLASS:-round}
  case $QCLASS in
    lead | round | sitting | fill) ;;
    *) echo "box.sh: BLOOMERY_Q_CLASS is lead, round, sitting or fill, got '$QCLASS'" >&2; exit 64 ;;
  esac
  QPRED=${BLOOMERY_Q_PRED_S:-}
  case $QPRED in
    '') ;;
    0* | *[!0-9]*) echo "box.sh: BLOOMERY_Q_PRED_S is whole seconds >= 1 (unset: predicted unknown), got '$QPRED'" >&2; exit 64 ;;
  esac
  case ${BLOOMERY_CARD:-3090} in
    3090 | a6000 | both) ;;
    *) echo "box.sh: BLOOMERY_CARD must be 3090, a6000 or both (BLOOMERY_Q_CARD also takes any and none)" >&2; exit 64 ;;
  esac
  if [ -n "${BLOOMERY_CARD:-}" ]; then
    QLANE=$BLOOMERY_CARD
  else
    QLANE=$(default_lane "$*")
  fi
  if [ -n "${BLOOMERY_Q_CARD:-}" ]; then
    case $BLOOMERY_Q_CARD in
      3090 | a6000 | both | any | none) ;;
      *) echo "box.sh: BLOOMERY_Q_CARD must be 3090, a6000, both, any or none, got '$BLOOMERY_Q_CARD'" >&2; exit 64 ;;
    esac
    if [ -n "${BLOOMERY_CARD:-}" ] && [ "$BLOOMERY_CARD" != "$BLOOMERY_Q_CARD" ]; then
      echo "box.sh: BLOOMERY_CARD is '$BLOOMERY_CARD' and BLOOMERY_Q_CARD is '$BLOOMERY_Q_CARD': name one lane" >&2
      exit 64
    fi
    QLANE=$BLOOMERY_Q_CARD
  fi
fi
# The hold on this side (the header): a read passes it, and a refused call has synced, queued and sent nothing.
if [ "$READONLY" = 0 ]; then
  hold_rc=0
  hold_check "$HOLD_OWNER" || hold_rc=$?
  [ "$hold_rc" = 0 ] || exit "$hold_rc"
fi
[ "$LOCAL" = 1 ] || [ "$VIA" = pumasi ] || ssh_share
if [ "$LOCAL" = 1 ] || [ "$VIA" = pumasi ]; then
  :
elif [ "$READONLY" = 1 ]; then
  # A read runs in the remote directory as it is. -n: this lookup leaves stdin to the command's ssh.
  rc=0
  pre_ssh "test -d $REMOTE" || rc=$?
  case $rc in
    0) ;;
    1) echo "box.sh: BLOOMERY_BOX_READONLY=1 runs the command in $REMOTE as it is and syncs nothing, and $HOST has no $REMOTE: nothing was synced there yet" >&2; exit 66 ;;
    *) echo "box.sh: ssh $HOST failed looking for $REMOTE (rc $rc)" >&2; exit "$rc" ;;
  esac
else
  # The remote tree's id is read in the ssh that makes the directory: this tree's id there means nothing to send (the header).
  # 시각은 싣지 않는다(-t 없음) — 바뀐 파일은 내용 체크섬(-c)으로 고르고, 박스에 닿은 파일의 mtime은 박스 시계의 "지금"이 된다.
  # 맥의 mtime을 그대로 실으면 cargo가 낡은 바이너리를 내준다: 박스 시계가 맥보다 앞서 있어(실측 4.1초) 복원 직후의 touch조차
  # 직전 빌드 산출물보다 과거로 찍힌다(변이 바이너리가 두 번 그대로 돌았다).
  # 원격 루트의 *.ptx·*.ll은 cargo oxide가 빌드 중에 쓰는 산출물이다(`bloomery_gpu_deepseek41.ptx`, `….linked.opt.ll`) — 같은
  # 원격 디렉터리에서 빌드가 도는 사이 다른 box.sh 호출의 --delete가 그것을 지우면 빌드가 rc 101로 죽는다(dspark-q3k와
  # ds41splitk 라운드에서 한 번씩). `.oxide-artifacts/`(`embed.o` 등)도 같은 부류다(q3fix 라운드에서 한 번). 맥 트리에는 없으니
  # 삭제 대상에서 뺀다.
  # A sync ships the tree's id with it, put in place only after rsync ends 0 (the header); a queued call syncs behind the remote
  # directory's lock, a direct one without.
  SYNC_ID=$(tree_id "$HERE") || { echo "box.sh: the tree's id (tree_id $HERE) could not be read" >&2; exit 70; }
  SYNC_TMP= SYNC_PATH=() SYNC_ID_SRC=() DROPS=0 SYNC_TRIES=0 PRE_OUT=
  while :; do
    pre_ssh "mkdir -p $REMOTE && { cat $REMOTE/.sync-id 2>/dev/null || true; }" || sync_bail $?
    HAVE_ID=$PRE_OUT
    if [ "$HAVE_ID" = "$SYNC_ID" ]; then
      echo "box.sh: $REMOTE already holds this tree (sync-id $SYNC_ID): not synced" >&2
      break
    fi
    if [ -z "$SYNC_TMP" ]; then
      SYNC_TMP=$(mktemp -d "${TMPDIR:-/tmp}/box-sync.XXXXXX")
      printf '%s\n' "$SYNC_ID" > "$SYNC_TMP/.sync-id.new"
    fi
    SYNC_ID_SRC=("$SYNC_TMP/.sync-id.new")
    if [ "$QUEUE" = 1 ]; then
      SYNC_PATH=(--rsync-path="mkdir -p $QLOCK_DIR && flock -n -x $QLOCK sh -c 'rm -f $REMOTE/.sync-id && rsync \"\$@\" && mv -f $REMOTE/.sync-id.new $REMOTE/.sync-id' rsync")
    else
      SYNC_PATH=(--rsync-path="sh -c 'rm -f $REMOTE/.sync-id && rsync \"\$@\" && mv -f $REMOTE/.sync-id.new $REMOTE/.sync-id' rsync")
    fi
    rc=0
    rsync -rlpgoDcz --delete --exclude target/ --exclude .git/ --exclude '/*.ptx' --exclude '/*.ll' --exclude '/.oxide-artifacts/' -e "$SSH_CMD" ${SYNC_PATH[@]+"${SYNC_PATH[@]}"} "$HERE"/ ${SYNC_ID_SRC[@]+"${SYNC_ID_SRC[@]}"} "$HOST:$REMOTE/" || rc=$?
    [ "$rc" != 0 ] || break
    # Two direct calls of one tree sync at once (the lanes of a batch after an edit): the first wrapper's mv takes
    # .sync-id.new and the other's mv fails. The box then holds this tree, put there by the other call: nothing to send.
    if [ "$QUEUE" = 0 ] && pre_ssh "cat $REMOTE/.sync-id 2>/dev/null || true" && [ "$PRE_OUT" = "$SYNC_ID" ]; then
      echo "box.sh: $REMOTE holds this tree (sync-id $SYNC_ID), put there by another call: not synced" >&2
      break
    fi
    # rsync's rc is 12 for a held lock and for a dead ssh alike: the lock and the remote tree's id decide (sync_refused).
    SYNC_NEXT=again
    [ "$QUEUE" = 0 ] || sync_refused "$rc"
    [ "$SYNC_NEXT" != done ] || break
    if [ "$SYNC_NEXT" = retry ] && [ "$SYNC_TRIES" -lt 5 ]; then
      SYNC_TRIES=$((SYNC_TRIES + 1))
      continue
    fi
    case $rc in
      12 | 255)
        if [ "$DROPS" = 0 ]; then
          DROPS=1
          drop_note "$rc"
          continue
        fi
        ;;
    esac
    sync_bail "$rc"
  done
  [ -z "$SYNC_TMP" ] || rm -rf "$SYNC_TMP"
fi
# 카드 선택. 기본은 env 파일의 3090 핀 그대로. BLOOMERY_CARD=a6000|both는 박스에서 이름으로 UUID를 찾아
# CUDA_VISIBLE_DEVICES를 덮어쓴다(both = 3090 먼저 → 디바이스 0이 3090). 두 카드 다 우리 것이다(야간 학습은
# 2026-09-21에 끝났고 llm.service는 꺼져 있다). A compute process on the A6000 with its gate lock and the timing
# lease both free is not one of ours: the command ends with rc 75 (below). llm.service 검사는 누가 다시 켰을 때의
# 안전장치다.
# 고른 값은 박스 쪽에 BLOOMERY_BOX_CARD로 넘어가고, tools/gpu-gate.sh가 그 카드의 게이트 락을 잡는다(both = 둘 다).
# card_pick <card>: the remote text that picks that card (3090, a6000 or both); a card of another name is refused (64).
# view_pick <card>: the remote text of a pick that names no card: the cards in view, and for `both` two or more of them.
view_pick() {
  if [ "$1" = both ]; then
    printf %s "BLOOMERY_BOX_CARD=local . $DIR/tools/ref/cards.sh && cards_view && [ \"\$CARDS_VIEW_N\" -ge 2 ] || { echo \"box.sh: BLOOMERY_CARD=both runs on two or more cards in view, and \${CARDS_VIEW_WHY:-this machine has \$CARDS_VIEW_N in view: \$CARDS_VIEW}\" >&2; exit 64; }"
  else
    printf %s ":"
  fi
}
card_pick() {
  case "$1" in
    3090) printf %s ":" ;;
    a6000|both) printf %s 'if [ "${BLOOMERY_BOX_CARD:-}" = local ]; then '"$(view_pick "$1")"'; else
    A=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | grep "A6000" | cut -d, -f1)
    T=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | grep "3090" | cut -d, -f1)
    # a6000 alone needs only its own UUID — the 3090 has fallen off the bus twice on 2026-09-22 and must not
    # take the healthy card down with it. both needs both.
    L=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader 2>&1) && [ -n "$L" ] || { echo "box.sh: nvidia-smi lists no card ($L): the card lookup failed" >&2; exit 75; }
    # nvidia-smi answers and has no such card: a lane that names a card the machine does not have never clears, so it is no contention
    # (75, which a caller retries): a machine with one card says so in its environment file and a lane name means the card in view
    M=; [ -n "$A" ] || M="the A6000"
    [ "'"$1"'" != both ] || [ -n "$T" ] || M="${M:+$M and }the 3090"
    [ -z "$M" ] || { echo "box.sh: BLOOMERY_CARD='"$1"' names $M and nvidia-smi lists no such card: $(printf %s "$L" | tr "\n" ";") — a machine with one card declares it in its environment file (BLOOMERY_BOX_CARD=local), and a lane name then means the card in view" >&2; exit 64; }
    if [ "$(systemctl is-active llm.service)" = active ]; then echo "box.sh: llm.service holds the A6000" >&2; exit 75; fi
    # A compute process on the A6000 while its gate lock or the timing lease is held is one of our runs: the
    # command goes on, and tools/gpu-gate.sh waits for the card lock inside its bound. One with both free is
    # a surprise (serving or training) and ends the command with 75. Shared probes: they never hold a lock.
    APPS=$(nvidia-smi -i "$A" --query-compute-apps=pid --format=csv,noheader) || { echo "box.sh: A6000 process query failed" >&2; exit 75; }
    if [ -n "$APPS" ] &&
       flock -s -n /root/bloomery-gate-a6000.lock true && flock -s -n /root/bloomery-cpu.lock true; then
      echo "box.sh: the A6000 has compute processes and neither its gate lock nor the timing lease is held (serving or training?) — not taking it" >&2; exit 75; fi
    '"$( [ "$1" = both ] && echo 'export CUDA_VISIBLE_DEVICES="$T,$A"' || echo 'export CUDA_VISIBLE_DEVICES="$A"' )"'
    fi' ;;
    *) echo "box.sh: BLOOMERY_CARD must be 3090, a6000 or both" >&2; exit 64 ;;
  esac
}
CARD=${BLOOMERY_CARD:-3090}
# A queue lane (BLOOMERY_Q_CARD) of `any` or `none` takes today's default pin here; `any` then picks its card when the job starts (below).
case "$QLANE" in
  '') ;;
  any | none) CARD=3090 ;;
  *) CARD=$QLANE ;;
esac
PICK=$(card_pick "$CARD")
BOXCARD=$CARD
if [ "$QLANE" = any ]; then
  PICK="case \"\${SIGNALBOX_CARD:-}\" in
  3090) : ;;
  a6000) $(card_pick a6000)
  ;;
  *) echo \"box.sh: a job of lane any starts with SIGNALBOX_CARD 3090 or a6000 (the daemon sets it), got '\${SIGNALBOX_CARD:-}'\" >&2; exit 70 ;;
esac"
  BOXCARD='"$SIGNALBOX_CARD"'
fi
# Local mode names no card: the command runs on the cards in view (tools/ref/cards.sh's cards_view, read after the environment
# file and BLOOMERY_BOX_ENV), and `both` asks that they be two or more. A box whose environment file declares
# BLOOMERY_BOX_CARD=local (one card: the lane names 3090 and a6000 then mean the card in view) runs the same pick, read on the box after
# the file is sourced, so no card's name is in this repository for it (view_pick, above).
if [ "$LOCAL" = 1 ]; then
  PICK=$(view_pick "$CARD") BOXCARD=local
fi
# The model the gates and GPU binaries open (BLOOMERY_REF_MODEL) is a property of the tool profile:
# every command runs with it exported from tools/ref/ref-paths.sh, and an unknown profile stops the
# command with that file's exit 64. The profile is picked on this side — BLOOMERY_MODEL here, or
# ref-paths.sh's default — and its name goes along as BLOOMERY_REF_MODEL_PROFILE, which the scripts
# inside take as their profile; one that picks another is refused (ref-paths.sh, exit 64), since
# the export would not follow it. BLOOMERY_MODEL itself is not exported: the model crate's test
# harnesses read that name as a model path. A caller's own BLOOMERY_REF_MODEL wins: one set on this
# side is carried over, one set inside the command overrides the export.
FWD=
if [ -n "${BLOOMERY_REF_MODEL:-}" ]; then
  FWD="export BLOOMERY_REF_MODEL=$(printf %q "$BLOOMERY_REF_MODEL") && "
fi
MODEL_PICK=
if [ -n "${BLOOMERY_MODEL:-}" ]; then
  MODEL_PICK="BLOOMERY_MODEL=$(printf %q "$BLOOMERY_MODEL") && "
fi
PROFILE="__p=\$(${MODEL_PICK}. tools/ref/ref-paths.sh && printf %s \"\$BLOOMERY_MODEL\") && export BLOOMERY_REF_MODEL_PROFILE=\"\$__p\" && __m=\$(. tools/ref/ref-paths.sh && printf %s \"\$MODEL\") && export BLOOMERY_REF_MODEL=\"\$__m\" && unset __p __m"
# The fixture tier also takes the fixture file's card budget and names the file, in one more read of ref-paths.sh each; a family
# whose real file stands (FIXTURE_FILE empty) exports neither, and a file that is not a whole fixture stops the command (65).
if [ "$TIER" = fixture ]; then
  PROFILE="$PROFILE && __f=\$(. tools/ref/ref-paths.sh && printf %s \"\$FIXTURE_FILE\") && __b=\$(. tools/ref/ref-paths.sh && fixture_budget) && { [ -z \"\$__f\" ] || export BLOOMERY_FIXTURE_MODEL=\"\$__f\" BLOOMERY_CARD_BUDGET=\"\$__b\"; } && unset __f __b"
fi
# The V4.1 file (BLOOMERY_V41_MODEL, and its directory as BLOOMERY_V41_DIR) is exported into every command
# whatever profile it picked: the deepseek41 profile owns the choice (its V41_MODEL), and the crates and
# scripts that open V4.1 under another profile (the tokenizer, engram, qdot and placement tests, the
# tokenizer and engram runners) read the export. A caller's own BLOOMERY_V41_MODEL is carried over and wins.
V41=
if [ -n "${BLOOMERY_V41_MODEL:-}" ]; then
  V41="export BLOOMERY_V41_MODEL=$(printf %q "$BLOOMERY_V41_MODEL") && "
fi
V41="${V41}__v=\$(. tools/ref/models/deepseek41.sh && printf %s \"\$V41_MODEL\") && export BLOOMERY_V41_MODEL=\"\$__v\" BLOOMERY_V41_DIR=\"\${__v%/*}\" && unset __v"
# The data directory (BLOOMERY_DATA) is exported into every command the same way: its default is
# ref-paths.sh's, read on the box from the synced tree, so no copy of it lives here. A caller's own
# BLOOMERY_DATA is carried over and wins.
DATA=
if [ -n "${BLOOMERY_DATA:-}" ]; then
  DATA="export BLOOMERY_DATA=$(printf %q "$BLOOMERY_DATA") && "
fi
DATA="${DATA}__d=\$(. tools/ref/ref-paths.sh && printf %s \"\$BLOOMERY_DATA\") && export BLOOMERY_DATA=\"\$__d\" && unset __d"
# BLOOMERY_BOX_ENV="NAME=value NAME2=value2" exports those variables into the command, so a lever arm
# reaches the binary through an unchanged recipe (tools/gpu-ab.py's env arms). Entries are split on
# spaces, tabs and newlines and quote nothing; each value is quoted for the remote shell. So a value with a space cannot
# cross: an entry that holds a quote, or one that is not an upper-case NAME=value (the second half of a
# spaced value), is refused by name — such a value goes in the command itself, or in an arm word (a
# server arm's +t<N>, +nopo<0|1>, +k<K>: tools/ref/lcpp-warm.sh).
ENVS=
prev=
spaced="BLOOMERY_BOX_ENV splits on white space and quotes nothing, so a value with a space does not cross it; put it in the command, or in an arm word (a server arm's +t<N>, +nopo<0|1>, +k<K>)"
for kv in ${box_env[@]+"${box_env[@]}"}; do
  name=${kv%%=*} after=
  [ -z "$prev" ] || after=" (after '$prev': the rest of a value with a space? $spaced)"
  case "$kv" in
    *[\"\']*) echo "box.sh: BLOOMERY_BOX_ENV entry '$kv' holds a quote: $spaced" >&2; exit 64 ;;
    *=*) ;;
    *) echo "box.sh: BLOOMERY_BOX_ENV entries are NAME=value, got '$kv'$after" >&2; exit 64 ;;
  esac
  case "$name" in
    '' | [0-9]* | *[![:upper:][:digit:]_]*) echo "box.sh: '$name' in BLOOMERY_BOX_ENV is not an upper-case variable name$after" >&2; exit 64 ;;
  esac
  ENVS="${ENVS}export $name=$(printf %q "${kv#*=}") && "
  prev=$kv
done
# 트랙 원격 디렉터리(BLOOMERY_REMOTE)의 빌드는 CARGO_BUILD_JOBS 기본 12: 파동의 4중 빌드가 32코어를 스래싱하지 않게.
# BLOOMERY_BOX_ENV로 주면 그 값이고, 메인 트리(BLOOMERY_REMOTE 없음)는 그대로다.
if [ "$LOCAL" = 0 ] && [ -n "${BLOOMERY_REMOTE:-}" ] && [[ " ${box_env[*]+${box_env[*]}} " != *" CARGO_BUILD_JOBS="* ]]; then
  ENVS="${ENVS}export CARGO_BUILD_JOBS=12 && "
fi
# One directory per pin rev, ~/.cargo/cuda-oxide-bloomery/<rev>/, holds what a `cargo oxide` build of that rev needs from the box:
# the codegen backend (librustc_codegen_cuda.so, source-rev.txt, PROVENANCE) and that rev's own cargo-oxide (bin/, installed with
# `cargo install --root` there). cargo-oxide's default cache (~/.cargo/cuda-oxide/) rebuilds in place when its source looks newer,
# and another track's rustc that has the .so mapped takes a SIGBUS; a file at a path fixed by the rev is written once. The cargo-oxide
# of a rev is put first on PATH here, so a tree on another pin keeps the one in ~/.cargo/bin and a pin move never swaps a shared
# install under a running build. The rev is the first cuda-device rev of Cargo.toml's [workspace.dependencies]. A command that runs
# cargo oxide stops by name (rc 70) when the backend file is missing or its source-rev.txt names another rev, or when the cargo-oxide
# cargo resolves is not at the rev. CUDA_OXIDE_BACKEND pins the backend, and cargo-oxide then does not compare it with the
# dependencies' commit, so that comparison is made here. A rev's backend is built by tools/oxide-backend.sh (the rev's checkout, built
# with cargo-oxide's own backend command plus --release, installed by temp file + mv with the rev in source-rev.txt), and
# tools/oxide-host.sh, which runs before every cargo oxide command here, refuses a backend of another rev. The generated
# .cargo/cuda-oxide.toml names the same file, so a cargo oxide run outside this script (local mode, a shell in the tree) takes
# the same backend too.
OXREV=$(sed -n 's/^cuda-device = .*rev = "\([0-9a-f]*\)".*/\1/p' "$HERE/Cargo.toml" | head -1)
[ -n "$OXREV" ] || { echo "box.sh: no cuda-oxide rev in $HERE/Cargo.toml" >&2; exit 70; }
OXIDE="export CUDA_OXIDE_BACKEND=\$HOME/.cargo/cuda-oxide-bloomery/$OXREV/librustc_codegen_cuda.so PATH=\$HOME/.cargo/cuda-oxide-bloomery/$OXREV/bin:\$PATH && "
# Cargo takes a subcommand from CARGO_HOME/bin first only when that directory is not on PATH, and otherwise in PATH order (which is
# why the rev's own bin is put first on PATH above). Read the resolved executable's install record, not CARGO_INSTALL_ROOT's: a
# cargo-oxide of another rev reads other settings and selects other tools without a word.
OXCLI='{ __h="${CARGO_HOME:-$HOME/.cargo}/bin"; __p="$__h/cargo-oxide"; case ":$PATH:" in *":$__h:"*) __p= ;; esac; { [ -f "$__p" ] && [ -x "$__p" ] || __p=$(type -P cargo-oxide); } && __p=$(readlink -f -- "$__p") || { echo "box.sh: cannot resolve cargo-oxide executable" >&2; exit 70; }; __r=$(dirname "$(dirname "$__p")"); __c=$(cargo install --list --root "$__r" 2>/dev/null) || { echo "box.sh: cannot read cargo-oxide install record at $__r" >&2; exit 70; }; __c=$(printf "%s\n" "$__c" | sed -n "s/^cargo-oxide v[^ ]* (.*#\([0-9a-f]\{7,\}\)).*/\1/p" | head -1); case OXREV in "$__c"*) [ -n "$__c" ] ;; *) false ;; esac || { echo "box.sh: the installed cargo-oxide at $__r is from rev ${__c:-none}, not the pin OXREV: install the pin into its own root, cargo install --locked --git https://github.com/NVIDIA/cuda-rust.git --rev OXREV --root ~/.cargo/cuda-oxide-bloomery/OXREV cargo-oxide (docs/BUILD.md)" >&2; exit 70; }; unset __h __p __r __c; } && '
OXCLI=${OXCLI//OXREV/$OXREV}
[ "$LOCAL" = 0 ] || OXIDE="unset CUDA_OXIDE_BACKEND && "
# The guard probed LOCK_DIR before the environment file and BLOOMERY_BOX_ENV ran; one of them moving it would put the command's
# locks where the guard did not look.
LOCALX=
if [ "$LOCAL" = 1 ]; then
  LOCALX="{ [ \"\${BLOOMERY_LOCK_DIR-}\" = $(printf %q "$LOCK_DIR") ] || { echo \"box.sh: the environment file or BLOOMERY_BOX_ENV set BLOOMERY_LOCK_DIR after local mode's guard probed the lock directory; set it before tools/box.sh\" >&2; exit 64; }; } && "
fi
# Script-internal cargo-oxide calls, including locked GPU lib tests, share the pin check.
# release/build.sh --check는 바이너리만 읽고 빌드하지 않으므로 거치지 않는다. 그 부분만 빼고 보므로,
# 같은 명령 안의 다른 release/build.sh 빌드는 여전히 확인을 거친다.
# 확인은 BLOOMERY_BOX_ENV 뒤에 돈다: 거기서 CARGO_HOME이나 PATH를 바꾸면 빌드가 쓰는 그 설치를 확인한다.
# After the pin check, tools/oxide-host.sh makes .cargo/cuda-oxide.toml for the host triple (the rsync removes it on every sync) and
# checks CUDA_OXIDE_LLC, so no PTX is made by an llc of another major and no oxide build takes no CPU flag without a word.
OXHOST='bash tools/oxide-host.sh && '
OXCHECK=
OXCMD=$*
case "${OXCMD//release\/build.sh --check/}" in
  *"cargo oxide"* | *"gate.sh --oxide"* | *"gate.sh --gpu --oxide"* | *"release/build.sh"*) OXCHECK=$OXCLI$OXHOST ;;
esac
# serve의 build.rs가 `/props`의 version에 새기는 커밋. 박스 사본에는 .git이 없어서(rsync가 뺀다) 여기서 넘긴다.
# 이 트리에 커밋에 없는 변경이 있으면 `-dirty`를 붙인다 — 그 바이너리는 그 커밋의 것이 아니다.
COMMIT=$(git -C "$HERE" rev-parse --short=8 HEAD 2>/dev/null || echo unknown)
# A queued job's card lane is its gate lock (the header): BLOOMERY_BOX_ENV, after it, may still name another.
GATEX=
case "$QLANE" in
  3090 | a6000 | both | any) GATEX="export BLOOMERY_GATE_CARD=$BOXCARD && " ;;
esac
# 상태를 실패 무시로 읽으면 손상된 인덱스에서도 '깨끗함'으로 읽혀 더러운 트리의 커밋이 -dirty 없이 export된다. HEAD를 읽은
# 트리에서만 검사한다(HEAD도 없는 트리는 앞에서 이미 unknown이므로 그 동작은 그대로 둔다): 상태를 치환으로 받되
# 실패면(보통 손상된 .git/index) 트리와 Git의 종료 코드를 이름 대고 rc 70으로 멈춘다 — REMOTE_CMD는 그 뒤에서 만들어진다.
if [ "$COMMIT" != unknown ]; then
  st=$(git -C "$HERE" status --porcelain 2>/dev/null) && st_rc=0 || st_rc=$?
  [ "$st_rc" = 0 ] || { echo "box.sh: git status in $HERE failed (git exit $st_rc): the tree's changes could not be read, so the version commit would export without its -dirty mark; repair the tree first" >&2; exit 70; }
  [ -z "$st" ] || COMMIT="$COMMIT-dirty"
fi
if [ "$LOCAL" = 1 ]; then
  ENVS="$ENVS{ $PICK
} && "
  PICK=:
fi
# A card pin that names no card this machine has is refused by name before the command runs (tools/ref/cards.sh's cards_pin_check), the
# way the box's first friction met it: an environment file that still pinned a card since sold gave the command an empty device list, and
# the server fell to the host engine without a word. The check runs after BLOOMERY_BOX_ENV, so it reads the pin the command gets, and it
# names what set it: BLOOMERY_BOX_ENV, the environment file (a second source of it in a subshell: the pin it leaves), or the login
# environment of the machine. A read (BLOOMERY_BOX_READONLY=1: nvidia-smi, box-gc, a cat of the file to fix) is not checked, and neither is a
# queued job of lane `none`, which holds no card and pins none.
PINCHK=
if [ "$READONLY" = 0 ] && [ "$QLANE" != none ]; then
  PINSRC="\$( ( unset CUDA_VISIBLE_DEVICES; . $ENVF > /dev/null 2>&1; [ -n \"\${CUDA_VISIBLE_DEVICES-}\" ] ) && echo 'the environment file $ENVF' || echo 'the login environment of the machine')"
  for kv in ${box_env[@]+"${box_env[@]}"}; do
    [ "${kv%%=*}" != CUDA_VISIBLE_DEVICES ] || PINSRC="BLOOMERY_BOX_ENV"
  done
  PINCHK="( BLOOMERY_BOX_CARD=local . $DIR/tools/ref/cards.sh && cards_pin_check box.sh \"$PINSRC\" ) && "
fi
# The environment file may declare the machine's cards as the cards in view (BLOOMERY_BOX_CARD=local): __cardmode reads that once the pick above
# has run on it (the pick of a lane names no card then), and the command sees BLOOMERY_BOX_CARD=local, as in local mode, with the box's own
# lock directory.
# The arch of a command that names $BLOOMERY_ARCH (a recipe's `{{arch}}`) or spells one is selected on the machine it runs on, after the
# environment file and BLOOMERY_BOX_ENV: tools/arch.sh's BLOOMERY_ARCH (the caller's, the environment file's or an entry's), else the
# capability of that machine's cards, exported for the command and every tool it starts. A command that names none reads no card here,
# so a driver that has fallen off the bus stops only the commands that build. A spelled arch that is not the selected one is refused
# by name before the command runs (the check above made the same of an arch that was named on this side). A read is not selected for.
ARCHR=
if [ "$READONLY" = 0 ] && { [[ $* == *BLOOMERY_ARCH* ]] || [ -n "$ARCH_LITS" ]; }; then
  ARCHR='{ . tools/arch.sh; bloomery_arch box.sh || exit $?; } && '
  for arch_lit in $ARCH_LITS; do
    ARCHR+="{ [ \"\$BLOOMERY_ARCH\" = $arch_lit ] || { echo \"box.sh: the command builds --arch $arch_lit, and the arch selected on this machine is \$BLOOMERY_ARCH (BLOOMERY_ARCH, the environment file's, else the capability of its cards): name BLOOMERY_ARCH=$arch_lit in the environment for a build for another arch, and write \\\$BLOOMERY_ARCH in the command\" >&2; exit 64; }; } && "
  done
fi
# The caller's command is one group, on lines of its own: a guard or a check that refuses skips all of it, also what stands behind a `;`,
# a `||` or a `&` in it, and the refusal's exit code is the call's.
REMOTE_CMD="source $ENVF && { $PICK
__cardmode=\${BLOOMERY_BOX_CARD-}
} && cd $DIR && $V41 && $TIERX$VARX$FWD$PROFILE && $DATA && export BLOOMERY_GIT_COMMIT=$COMMIT BLOOMERY_BOX_CARD=$BOXCARD && { [ \"\$__cardmode\" != local ] || export BLOOMERY_BOX_CARD=local; } && $GATEX$OXIDE$ARCHX$ENVS$ARCHR$PINCHK$OXCHECK$LOCALX{
$*
}"
if [ "$LOCAL" = 1 ]; then
  # ssh carries no environment to the box: the command runs without what this side read, BLOOMERY_MODEL above all (the model
  # crate's tests read that name as a model path), without box.sh's own outputs, which only the profile sets, and without
  # the lease's file names, which BLOOMERY_LOCK_DIR sets.
  exec env -u BLOOMERY_BOX -u BLOOMERY_REMOTE -u BLOOMERY_BOX_WAIT -u BLOOMERY_HOLD_OWNER -u BLOOMERY_BOX_ENV -u BLOOMERY_BOX_READONLY \
    -u BLOOMERY_BOX_LOCAL -u BLOOMERY_ENV_FILE -u BLOOMERY_CARD -u BLOOMERY_MODEL \
    -u BLOOMERY_BOX_QUEUE -u BLOOMERY_Q_CLASS -u BLOOMERY_Q_CARD -u BLOOMERY_Q_PRED_S \
    -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL -u BLOOMERY_REF_MODEL_PROFILE -u BLOOMERY_LEASE_LOCK -u BLOOMERY_LEASE_HOLDS \
    bash -c "export BLOOMERY_LOCK_DIR=$(printf %q "$LOCK_DIR") && ${GUARD}$REMOTE_CMD"
fi
if [ "$VIA" = pumasi ]; then
  # The command names one of our binaries and builds none: only what this very tree built may answer for it.
  BUILT=
  via_build='(^|[^A-Za-z0-9_])(cargo|just|make|cmake|ninja)([^A-Za-z0-9_]|$)'
  if [[ $* == *target/* ]] && ! [[ $* =~ $via_build ]]; then
    BUILT='{ [ "${PUMASI_CHECKOUT-}" = tree ] || { echo "box.sh: the command runs a binary of target/ and builds nothing, and this checkout holds the build of another tree (${PUMASI_CHECKOUT-}): run its build again first" >&2; exit 75; }; } && '
  fi
  [ -z "$BOX_PIDFILE" ] || rm -f "$BOX_PIDFILE" # exec leaves no trap to do it
  GETS=()
  read -r -d '' -a got < <(printf '%s\0' "${BLOOMERY_BOX_GET:-}") || true
  for f in ${got[@]+"${got[@]}"}; do GETS+=(--get "$f"); done
  cd "$HERE" && exec pumasi run ${GETS[@]+"${GETS[@]}"} --host "$HOST" --wait "${BOX_WAIT}s" --as "$*" -- bash -c "$BUILT$GUARD$REMOTE_CMD"
fi
if [ "$QUEUE" = 0 ]; then
  ssh ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$HOST" "${GUARD}$REMOTE_CMD"
  exit
fi
# The queued job (the header): the command as it runs directly, minus the guard, behind the stale-tree check and the dir lock.
# $REMOTE stays unquoted in `cat`: a quoted ~ would not expand.
STALE="[ \"\$(cat $REMOTE/.sync-id 2>/dev/null)\" = $SYNC_ID ] || { echo \"box.sh: $REMOTE was synced again after this job was queued (stale tree)\" >&2; exit 80; }"
INNER="$STALE
$REMOTE_CMD"
sq=\'\\\'\'
QUOTED=${INNER//\'/$sq}
JOB="flock -s -n -E 85 $QLOCK bash -c '$QUOTED'"
# <remote directory>-<the command's first word, as a name>-<the id's first 6>
first=${*%%[[:space:]]*}
first=$(printf %s "${first##*/}" | tr -c 'A-Za-z0-9._-' '_')
# A tree's id repeats across its jobs: the name's suffix is this call's own.
TAG=$(od -An -N3 -tx1 /dev/urandom | tr -d ' \n')
QNAME="$QKEY-${first:0:24}-$TAG"
[ -n "$first" ] || QNAME="$QKEY-cmd-$TAG"
qargs=(run --card "$QLANE" --class "$QCLASS" --name "$QNAME")
[ -z "$QPRED" ] || qargs+=(--expected-s "$QPRED")
PRED_TEXT=${QPRED:+$QPRED s}
echo "box.sh: queue $QCLASS card=$QLANE predicted ${PRED_TEXT:-unknown} remote=$REMOTE tree=$SYNC_ID" >&2
# the queue client's ssh joins the master too, unless the caller names its own
export BOXQ_SSH=${BOXQ_SSH:-$SSH_CMD}
exec python3 "$HERE/tools/boxq.py" ${qargs[@]+"${qargs[@]}"} -- "$JOB"
