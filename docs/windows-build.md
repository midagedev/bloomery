# Building on Windows (x86_64-pc-windows-msvc)

`docs/BUILD.md` is the main build page. This page lists what is different on native Windows.

What works: the pinned cuda-oxide rev builds kernels and launches them on Windows. Its own examples run (vecadd,
atomics, shared and dynamic shared memory, warp reductions, ldmatrix, CUDA graphs), and so do four of `crates/gpu`'s
kernel modules copied into a scratch crate: shared tiles, PTX `red.global` atomics, a cooperative launch with a grid
barrier, and the round-to-nearest float intrinsics, all bit-identical to the host. The host crates build and test,
and `bloomery-gpu` builds with its kernels: every OS call it makes goes through `crates/os`, and a call Windows does
not have (`SO_BUSY_POLL`, `/proc/net/route`, a parent-death signal, a thread's own fault counts) is refused by name.
RDMA (`crates/verbs`) stays Linux-only behind its named refusal.

Run every command below in Git Bash. Paths use drive letters with forward slashes (`C:/...`).

## Prerequisites

- Visual Studio Build Tools 2022 with the C++ tools workload, Git for Windows, rustup, Python 3, and an NVIDIA driver
  for the card.
- CUDA Toolkit 13.3. The network installer takes the subpackages by name, and `-n` means no reboot:

  ```sh
  cuda_13.3.1_windows_network.exe -s nvcc_13.3 crt_13.3 cudart_13.3 nvvm_13.3 nvjitlink_13.3 nvptxcompiler_13.3 \
    nvrtc_13.3 nvrtc_dev_13.3 curand_13.3 curand_dev_13.3 thrust_13.3 nvfatbin_13.3 cuobjdump_13.3 nvdisasm_13.3 \
    cuxxfilt_13.3 cuda_profiler_api_13.3 nvml_dev_13.3 nvtx_13.3 sanitizer_13.3 -n
  ```

  13.3 has no `cccl_13.3` subpackage: its headers come with `thrust_13.3`. If a subpackage name is unknown, the
  installer exits at once with -522190823 and writes no reason in its log.
- LLVM 21: the release tarball `clang+llvm-21.1.8-x86_64-pc-windows-msvc.tar.xz` from llvm/llvm-project. It has an
  `llc` with the NVPTX target, `libclang.dll` and `lld-link`. Unpack it with `tar -xf` (for example into
  `%USERPROFILE%\opt`).
- libffi, which the backend links. Install it with vcpkg:

  ```sh
  git clone https://github.com/microsoft/vcpkg C:/vcpkg
  C:/vcpkg/bootstrap-vcpkg.bat -disableMetrics
  C:/vcpkg/vcpkg.exe install libffi:x64-windows --disable-metrics
  ```

## Environment

Adjust these to your install:

```sh
cuda='C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3'
llvm=C:/Users/you/opt/clang+llvm-21.1.8-x86_64-pc-windows-msvc
export CUDA_TOOLKIT_PATH="$cuda"
export LIBCLANG_PATH="$llvm/bin"
export CUDA_OXIDE_LLC="$llvm/bin/llc.exe"
export VCPKG_ROOT=C:/vcpkg
export PYTHONUTF8=1             # see the list below
export PATH="$(cygpath -u "$cuda")/bin/x64:$(cygpath -u "$cuda")/bin:/c/vcpkg/installed/x64-windows/bin:$(cygpath -u "$llvm")/bin:$PATH"
```

- CUDA 13 keeps its DLLs in `bin/x64`.
- `ffi-8.dll` is in vcpkg's `installed/x64-windows/bin`.
- `PYTHONUTF8=1` lets a Python script run as `python3 file.py` print non-ASCII text when the console code page is not
  UTF-8. `python3 -I`, which many tools under `tools/` use, ignores it: such a tool that prints non-ASCII text passes
  `-X utf8` itself (`tools/check-rustflags.sh` does), and one that does not fails with `UnicodeEncodeError` on a console
  with another code page.
- On some hosts, `python3` is the Microsoft Store alias, which prints "Python was not found". If so, add
  `python3() { python "$@"; }; export -f python3`.

## The pin's cargo-oxide and backend

Keep one directory per rev, as on Linux: `%USERPROFILE%\.cargo\cuda-oxide-bloomery\<rev>\` holds `bin\cargo-oxide.exe`,
`rustc_codegen_cuda.dll`, `source-rev.txt` and `PROVENANCE`.

```sh
rev=$(sed -n 's/^cuda-device = .*rev = "\([0-9a-f]*\)".*/\1/p' Cargo.toml)
git clone https://github.com/NVIDIA/cuda-rust.git C:/src/cuda-rust && git -C C:/src/cuda-rust checkout "$rev"
cargo install --locked --path C:/src/cuda-rust/cuda-oxide/crates/cargo-oxide --root "$USERPROFILE/.cargo/cuda-oxide-bloomery/$rev"
export PATH="$(cygpath -u "$USERPROFILE")/.cargo/cuda-oxide-bloomery/$rev/bin:$PATH"
cargo oxide doctor          # every line passes, the card among them
cargo fetch
tools/oxide-backend.sh      # the pin's rustc_codegen_cuda.dll plus one patch, release profile, linked with lld-link; PROVENANCE records the patch and the wall
tools/oxide-host.sh         # writes .cargo/cuda-oxide.toml (the CPU flags and the backend) and checks the llc and the backend
```

The patch is `tools/oxide-backend/opt-api-file.patch`, applied to a copy of the pin's checkout (`patch` and `tar` come with Git
for Windows). Stock cuda-oxide passes `opt` every public symbol of a module as one argument. For a crate with hundreds of
kernels such as `bloomery-gpu` the command line is longer than the 32,767 characters Windows allows, the spawn fails (os
error 206), and the build goes on with unoptimized IR and no error. The patch writes the list to a file next to the module's
IR and passes `-internalize-public-api-file`, and it makes a build fail when `opt` cannot run. `tools/oxide-host.sh` refuses
by name a `rustc_codegen_cuda.dll` that was built without the patch: build it again with `tools/oxide-backend.sh`.

If you run `cargo oxide` inside the cuda-rust checkout, it uses that repository's own alias and builds the checkout's
cargo-oxide and backend instead.

## Build and test

```sh
arch=$(tools/arch.sh)       # sm_120a on an RTX 5090
cargo oxide build --arch "$arch" -- -p <crate> --release
cargo oxide test --arch "$arch" -- -p <crate> --release --lib
```

`bloomery-gpu`'s library gate is the same command with `-- --include-ignored --skip hw_held_`, then
`RUST_TEST_THREADS=1` with `-- --include-ignored hw_held_`, as `just gate-gpu-lib` runs it on Linux.

`just lab-windows-gpu` runs the one `bloomery-gpu` test the Windows port owns (the PE keeps its PTX as the bundle itself, so
after a refused cubin the load reads that PTX) through `tools/win-gate.sh --oxide`: the build first, then the run under the
card's lock. `WIN_GATE_CARD_LOCK` names a helper script that answers `take OWNER WAIT_S` and `release OWNER`; with it unset the
test runs on the card without a lock, which is right on a machine only you use.

## Run a model

`generate_inkling2` runs an Inkling 2 file that fits one card, with greedy decoding and no server:

```sh
cargo oxide build --arch "$arch" -- -p bloomery-gpu-gates --features gpu --release --bin generate_inkling2
BLOOMERY_REF_MODEL=C:/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  target/release/generate_inkling2.exe --prompt "The capital of France is" -n 32
```

Build only the library and this bin of `bloomery-gpu-gates` on Windows, not the `gate_*` bins.

## The CPU flag

`.cargo/config.toml` builds `x86_64-pc-windows-msvc` for the same CPU as the Linux table: `-C target-cpu=znver3 -C
target-feature=-sse4a` (Zen 3), plus `-C link-arg=/STACK:8388608`, which gives the main thread the 8 MiB it has on Linux
by default (the MSVC default is 1 MiB). Plain `cargo` reads that table; for `cargo oxide`, `tools/oxide-host.sh` writes it
into `.cargo/cuda-oxide.toml`. An x86_64 host that is not Zen 3 has not been tested; on an older AMD or an Intel CPU a
binary built for `znver3` may stop with an illegal instruction. To build for your own x86_64 CPU, change that triple's
list in `.cargo/config.toml`, for example to `target-cpu=native`, and keep the `/STACK` entry; the oxide file follows from
it. `tools/check-rustflags.sh` (`just check-rustflags`) checks that the list still names `znver3`, `-sse4a` and the stack
reserve, so it fails after that change; that check is the maintainers'. The kernels carry their own `#[target_feature]`
attributes and need AVX2 and FMA in any case. The table is in [BUILD.md](BUILD.md#the-cpu-flag) with the other triples.

## Known limits

- GeForce cards run under WDDM. They have no TCC mode (`nvidia-smi -q` shows `Driver Model: WDDM`). If a kernel runs
  longer than the TDR delay (2 s unless `TdrDelay` is set under
  `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`), Windows resets the card and logs System event 4101.
- Page-locked host memory is not capped by the process's working-set quota: `cuMemHostAlloc` and
  `cuMemHostRegister` with `PORTABLE | DEVICEMAP` take 128 GiB on a 256 GiB host. A raw `VirtualLock` fails with
  error 1453 above the default working set; `os::lock_pages` raises the quota first.
- These calls are refused by name on Windows: `SO_BUSY_POLL` (a TCP tier link reads without busy polling), the
  engram helper's own fault counts (reported as absent, as on macOS), the parent-death signal a gate gives its
  children (the gate stops by name), and `/proc/net/route`, which only the RDMA path reads.
- The backend is the pin's source plus the patch above, not the pin as published: it is the one place where a Windows
  build differs from a Linux build in what it compiles with (`docs/upstream/nvlabs-ledger.md`, row 60).
- The kernels are optimized, and they are the Linux kernels but one. The PTX of `bloomery-gpu` for `sm_120a` was compared
  entry by entry (`tools/ref/ptx-canon.py`) with a build of the same tree on aarch64 Linux: of 597 entries 588 are
  identical, 8 are value-equal and `gemm_q3k_bf16` differs. For that kernel the front end hands `opt` another IR on
  this host (`opt` itself gives the same output for the same input), and the PTX has `add` where Linux has `or` on
  the masked words. Linux gate evidence covers the other 596 entries; the Q3_K GEMM gates need a run on Windows.
- Under WDDM a device allocation past the free bytes the driver reports is not refused: with all but six pages of
  the free bytes held, a room still backs sixteen more pages. A plan sized from the free bytes is unaffected, but
  `room::tests::hw_held_a_fit_past_the_free_bytes_is_refused_by_name` fails.
- Under WDDM a new VMM mapping at an address (`cuMemUnmap`, then `cuMemMap` of another allocation and
  `cuMemSetAccess`) takes effect under the work still running on that address, and that work's access faults: CUDA
  error 700, with System event 13 from `nvlddmkm` ("MMU NACK"). The Linux driver completes that sequence when the new
  mapping follows at once, but faults the same way on an address left unmapped, and the CUDA documentation promises no
  order either way. So a room moves a page's mapping only when no work in flight reaches the page, and it waits for the
  zeroing of the device's spare page, which runs through the page a room's first fit maps next.
- An NVMe tier cannot give an evicted slot's pages back: `AnonMap::dontneed` (`crates/engram`) is refused by name,
  so the tier's release fails at its first eviction.
- The host's cost key reads `/proc/cpuinfo`, so a path that needs it (the cross-stream fallback copy) fails with
  "read /proc/cpuinfo".
- A release binary keeps its PTX in an ELF section that `objcopy --rename-section` makes. `llvm-objcopy` cannot
  rename a COFF section ("option is not supported for COFF"), so a Windows release has no such section yet, and
  `hw_a_refused_cubin_loads_its_ptx` fails without GNU `objcopy`.
- Windows long paths are off by default (`LongPathsEnabled` = 0). Keep the checkout short, for example `C:\src\<name>`.
- Defender's real-time scan covers the build directories unless they are excluded or on a Dev Drive. Make that choice
  for your own machine.
