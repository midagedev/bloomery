#!/bin/sh
# Each bin of the server image (tools/release/Dockerfile puts this file at /usr/local/bin under the bin's name): run the
# copy of the release archive this machine takes. The amd64 image carries the sm_86 and the sm_120a archive, and
# install.sh's own rule picks between them (`install.sh --platform`: sm_120a only where every GPU nvidia-smi lists is
# compute capability 12.0), so the rule has one owner. An image holding one archive runs it and asks nothing.
set -eu
root=/opt/bloomery
name=${0##*/}
count=0
only=
for bin in "$root"/*/bin/"$name"; do
    [ -x "$bin" ] || continue
    count=$((count + 1))
    only=$bin
done
case $count in
    0) echo "bloomery image: no $name under $root" >&2; exit 70 ;;
    1) exec "$only" "$@" ;;
esac
# The rule answers without nvidia-smi (sm_86), so a container with no GPU runs too; say which of the two it was.
command -v nvidia-smi > /dev/null 2>&1 \
    || echo "bloomery image: no nvidia-smi in this container, so no GPU was asked about (a GPU needs docker run --gpus all)" >&2
pick=$(sh /usr/local/lib/bloomery/install.sh --platform)
[ -x "$root/$pick/bin/$name" ] || { echo "bloomery image: this machine takes $pick, which the image does not carry" >&2; exit 70; }
echo "bloomery image: the $pick build" >&2
exec "$root/$pick/bin/$name" "$@"
