#!/usr/bin/env python3
"""Hold a card's free memory until the process ends, so a server beside it meets a card that has no page left.

    tools/ref/hold-card.py [--card N] [--leave MIB]

Takes the free bytes of CUDA ordinal N (default 0, as CUDA_VISIBLE_DEVICES numbers them) down to `--leave` MiB (default
0: until the driver refuses 2 MiB more), prints one line with what it holds and what is free, and sleeps; SIGINT or
SIGTERM ends it and gives the memory back. Its own CUDA context takes some hundred MiB of the card first. Standard
library and libcuda alone. Exit 1: the driver refused a call, named.
"""

import argparse
import ctypes
import signal
import sys

PAGE = 2 << 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--leave", type=int, default=0, metavar="MIB")
    a = ap.parse_args()
    ends = {signal.SIGINT, signal.SIGTERM}
    signal.pthread_sigmask(signal.SIG_BLOCK, ends)
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        sys.exit(f"hold-card: {e}")

    def call(name: str, *args) -> None:
        rc = getattr(cuda, name)(*args)
        if rc != 0:
            sys.exit(f"hold-card: {name} on card {a.card}: CUDA error {rc}")

    device, context = ctypes.c_int(), ctypes.c_void_p()
    call("cuInit", 0)
    call("cuDeviceGet", ctypes.byref(device), a.card)
    call("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
    call("cuCtxSetCurrent", context)

    def free() -> int:
        left, total = ctypes.c_size_t(), ctypes.c_size_t()
        call("cuMemGetInfo_v2", ctypes.byref(left), ctypes.byref(total))
        return left.value

    held, chunk = 0, 1 << 30
    while chunk >= PAGE:
        at = ctypes.c_uint64()
        fits = free() - chunk >= a.leave << 20
        if fits and cuda.cuMemAlloc_v2(ctypes.byref(at), ctypes.c_size_t(chunk)) == 0:
            held += chunk
        else:
            chunk //= 2
    print(f"hold-card: card {a.card}: holds {held} B, {free()} B free", flush=True)
    signal.sigwait(ends)
    return 0


if __name__ == "__main__":
    sys.exit(main())
