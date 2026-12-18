#!/usr/bin/env bash
# Write a Mistral 5 checkpoint folder as one GGUF in /dev/shm, waiting for room: bash tools/ref/shm-split.sh <folder> <out file> [seconds]
#
# A recipe whose gate loads the model placed (a placed load cannot split a made stack) opens with `generate_mistral5 --write-split`
# into /dev/shm: 58.5 GB (54.5 GiB) of the box's RAM, written in about 90 s. Other rounds' copies sit there too, and a tmpfs that
# fills mid-write fails the write late ("No space left on device") with nothing to show for the build before it. This waits until
# 60 GiB are free, writes the file with ./target/release/generate_mistral5, and when the write fails (a peer filled the tmpfs in
# between) removes the partial file and waits again, within [seconds] (default 1800) in all. The file is the caller's to remove.
#
# Exit codes: 0 written, 75 no room or no complete write within the time (contention, as tools/box.sh), 64 usage; any other code
# is generate_mistral5's own on a failure that is not a lack of room.
set -uo pipefail
if [ $# -lt 2 ] || [ $# -gt 3 ]; then
  echo "shm-split.sh: usage: bash tools/ref/shm-split.sh <folder> <out file> [seconds]" >&2
  exit 64
fi
folder=$1
out=$2
total=${3:-1800}
need=60
deadline=$((SECONDS + total))
while :; do
  free=$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' G')
  if [ "$free" -ge "$need" ]; then
    echo "shm-split.sh: /dev/shm has $free GiB free: writing $out"
    log=$(mktemp)
    ./target/release/generate_mistral5 -m "$folder" --write-split "$out" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" = 0 ]; then
      rm -f "$log"
      exit 0
    fi
    full=0
    grep -q 'No space left on device' "$log" && full=1
    rm -f "$log" "$out"
    if [ "$full" = 0 ]; then
      echo "shm-split.sh: generate_mistral5 --write-split failed (exit $rc) for a reason other than room" >&2
      exit "$rc"
    fi
    echo "shm-split.sh: the tmpfs filled during the write; the partial file is removed"
  else
    echo "shm-split.sh: /dev/shm has $free GiB free, $need needed"
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "shm-split.sh: no complete split in ${total} s (exit 75: contention)" >&2
    exit 75
  fi
  sleep 30
done
