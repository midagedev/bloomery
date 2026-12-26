# Building on Windows (x86_64-pc-windows-msvc)

`docs/BUILD.md` is the main build page. This page lists what is different on native Windows.

What works: the pinned cuda-oxide rev builds kernels and launches them on Windows. Its own examples run (vecadd,
atomics, shared and dynamic shared memory, warp reductions, ldmatrix, CUDA graphs). So do four of `crates/gpu`'s kernel
modules, copied into a scratch crate that is not in this repository: shared tiles, PTX `red.global` atomics, a
cooperative launch with a grid barrier, and the round-to-nearest float intrinsics. Their float outputs equalled the
host's bit for bit, and the grid-barrier kernels' own output checks passed. That was one RTX 5090 (compute capability
12.0, driver 621.24), Windows 11, CUDA 13.3, cuda-rust rev `ab2b673`, and `--arch sm_120a` for the kernel modules; it
reports a run, and this repository holds no command that repeats it. The host crates build and test, and
`bloomery-gpu` builds with its kernels: every OS call it makes goes through `crates/os`, and a call Windows does not
have (`SO_BUSY_POLL`, `/proc/net/route`, a parent-death signal, a thread's own fault counts) is refused by name. RDMA
(`crates/verbs`) stays Linux-only behind its named refusal.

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

Of the `gate_*` bins, only `gate_gemm` has been built and run on Windows (`--case bf16_store`, below).

## The server

`bloomery-serve` builds with the release features:

```sh
cargo oxide build --arch "$arch" -- -p bloomery-gpu-gates --release --bin bloomery-serve \
  --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,ergo,mistral5-chat,glimmer,glmloop,ling33
```

The server keeps its caches under `%USERPROFILE%` (`HOME` first where it is set; a desktop session sets only
`USERPROFILE`): the model cache in `.cache\bloomery\hf` (`BLOOMERY_CACHE` moves it), the scale and cost stores in
`.cache\bloomery\scales` and `.cache\bloomery\costs`, and it reads the hub token from `.cache\huggingface\token`.

`--slot-save-path` takes no file name that is a Windows device name (`CON`, `PRN`, `AUX`, `NUL`, `COM0` to `COM9`,
`LPT0` to `LPT9`, with or without an extension, in any letter case): a save or restore of one answers 400 `Invalid
filename`, as an empty name does. On Unix those are plain names.

What was run on one RTX 5090 (driver 621.24, Windows 11):

- `--recommend --json` and `--dry-run --model qwen3.8-flash-next` end with rc 0 once the header cache is sparse (see
  the limits below).
- Inkling 2 Mini by path, `-m <file> --port 0`: stdout carries `bound`, then `ready`; `GET /health` answers 503 with
  the phases `plan` and `load`, then 200; a chat request and a streamed one answer 200 at temperature 0. Ctrl-Break
  (the server started in its own process group) ends with `{"event":"stopped","cause":"signal","exit":0}` and exit
  code 0, and `POST /shutdown` with `"cause":"shutdown"` and exit code 0. No System event 4101 was logged.
- Qwen3.8-Flash-Next `UD-Q4_K_XL` by name (`--model qwen3.8-flash-next`, no `--place`, no lever set): the plan is
  place `a`, 5,683 experts on the card and 18,893 on the host, context 262,144, with the MTP draft. In a start whose
  load passes, a short request and one of 5,196 prompt tokens answer 200, with the server holding 29.3 GB of the
  card ("Dedicated Usage") and 13.5 GB of host memory mapped for it ("Shared Usage"), and no event 4101. That run
  read the CPU model from a file in place of `/proc/cpuinfo` (the limits below); the load fails in other starts.

## The Windows archive

`tools/release/build-windows.sh [--allow-dirty] <version> [<commit>]` (`just release-build-windows`) builds
`bloomery-serve.exe` and `bloomery-quantize.exe` for x86-64-v3 into `target/portable-windows-<arch>/`, checks them and
packs `target/release-dist/bloomery-<version>-windows-x86_64-cuda-<arch>.zip` with a `.sha256` beside it. The zip has
the Linux tarball's layout: `bin/`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `serving.md`, `README.md`
(`tools/release/README.release-windows.md`), `VERSION`, and a `SHA256SUMS` of the other files.

A run builds the archive of one CUDA arch, as `tools/release/build.sh` does on Linux, and `BLOOMERY_ARCH` picks it. A
release is two runs, one for each archive, each in a build directory of its own:

| Run | Archive | PTX it carries | Loads on |
|---|---|---|---|
| `BLOOMERY_ARCH=sm_120a just release-build-windows <version>` (unset is the same) | `bloomery-<version>-windows-x86_64-cuda-sm120a.zip` | `sm_120a` | compute capability 12.0 alone (the RTX 50 series, the RTX PRO Blackwell cards) |
| `BLOOMERY_ARCH=sm_86 just release-build-windows <version>` | `bloomery-<version>-windows-x86_64-cuda-sm86.zip` | `sm_86` | any card of compute capability 8.6 or newer, by the driver compiling the PTX on the first start (the RTX 30 series on) |

Any other `BLOOMERY_ARCH`, the empty one included, ends the script with 64 before anything is built. The sm_86 archive
was added without a Windows run: its script paths and checks are tested on stub tools (`--self-test`), and no sm_86
binary has been built or started on Windows.

- Before it builds, the script runs `tools/oxide-host.sh`, as every `cargo oxide` build here does. That writes
  `.cargo/cuda-oxide.toml` (the CPU flags, the `/STACK` link-arg and the backend) and refuses by name an llc of another
  major, a backend of another rev and a `rustc_codegen_cuda.dll` built without the patch; a refusal ends the script with
  the host check's own code before anything is built. It needs the environment above (`CUDA_OXIDE_LLC`, a `python3` that
  runs). Without that file `cargo oxide` takes its default backend, which never runs `opt` on `bloomery-gpu`'s device IR
  on Windows, finishes green and gives binaries with the linker's default 1 MiB stack: a look of one RTX 5090 (driver
  621.24, Inkling 2 Mini, draft off) read a plain decode step at 14.3 to 14.7 ms on such a build and 5.26 to 5.41 ms on
  a build with the patched backend.
- After the build, before anything is packed, three checks refuse the archive by name:
  - Every `*.linked.ll` in the device codegen's output (`target/portable-windows-<arch>/oxide-out`) has its
    `*.linked.opt.ll` beside it, which is the proof that `opt` ran, and `bloomery_gpu`'s is among them. The small crates'
    modules pass without the patch; the big one does not.
  - Each binary's embedded PTX holds at most 64 `.func` declarations. Optimized IR inlines its helpers and leaves a
    handful; unoptimized IR keeps thousands. This reads the shipped file, so a stale or foreign output directory cannot
    pass it.
  - Each binary's PE header has the stack reserve that the `/STACK` link-arg of `.cargo/config.toml`'s Windows rustflags
    asks for (read through `tools/oxide-host.sh --flags`, so the number has one owner).
- The commit is the tree's HEAD (`git rev-parse --short=12 HEAD`); a `<commit>` that names another is refused, and so is
  a tree with uncommitted changes to tracked files unless `--allow-dirty` is given. A tree with no `.git` (a synced
  copy) takes the commit from the command line. Each binary's `--version` must be exactly
  `<binary> <version> (commit <commit>)`.
- Host code past x86-64-v3 (EVEX, opmask registers, SHA, VAES and VPCLMULQDQ on ymm and the like) may sit only in the
  functions that run after a CPU check: the SHA, CRC and AVX-512 dot-product arms. A PE keeps no function names, so
  the check reads them from the PDB the linker wrote for each binary, and a function the PDB does not name counts
  as outside the set. The PDB names a function only where its crate carries debug info, so the build gives line
  tables to the four crates that hold those arms (`bloomery-qdot`, `sha1`, `sha2`, `crc32fast`). Debug info is the
  PDB's and moves no kernel.
- The binaries import Windows' own DLLs (the Universal CRT through `api-ms-win-crt-*`) and `VCRUNTIME140.dll`. The
  driver's `nvcuda.dll` is loaded at run time, and no CUDA toolkit DLL is needed. The script copies the imported VC
  runtime DLLs from the build host's VC redist folder into `bin/`, and refuses a binary that imports any other DLL.
- The GPU code stays PTX in the binary's `.oxart` section, the archive's arch alone (`sm_120a`, or `sm_86` under
  `BLOOMERY_ARCH=sm_86`; the binary check refuses a binary whose PTX is another target or both). The driver compiles it
  on the first start and caches it, as for the Linux sm_86 archive. The Linux sm_120a archive packs cubins with `objcopy`, which renames an ELF
  section; a PE file cannot take that step.
- `tools/release/build-windows.sh --self-test` runs the binary checks, the output checks, the argument rules and the
  whole script's order (host check, then `cargo oxide`, then the refusals) on stub tools and a scratch git tree, on any
  host. `--check <dir> [<oxide-out>]` runs the binary checks alone on `<dir>/<bin>.exe`, with the PDB each names, and the
  output check on `<oxide-out>` when it is given.
- Unpacked into a new directory and started with a `PATH` that holds no CUDA toolkit, LLVM or vcpkg directory, the
  server loads `VCRUNTIME140.dll` from the archive's `bin/` and the driver's `nvcuda.dll`, and Inkling 2 Mini starts,
  answers and stops as above (Ctrl-Break and `POST /shutdown`, exit code 0 each). The 0.3.19 zip was 32,694,647 bytes.

## Working set

A plan that pages routed experts through the model file's mapping (`arena=0`, a `BLOOMERY_HOST_ROOM` under what every
host expert takes) reads those pages in place, and on Windows a page the host leg touches joins the process's working
set. The set stands above the room (an outside user's Windows machine with a 10 GiB room read 12.6 to 14.6 GiB of working
set; no run here has seen it). It is not a leak. Two lines of the Win32 pages account for it:

- `SetProcessWorkingSetSizeEx`: "If memory is abundant, the system might allow an application to exceed its maximum
  working set limit. The QUOTA_LIMITS_HARDWS_MIN_ENABLE and QUOTA_LIMITS_HARDWS_MAX_ENABLE flags enable you to ensure
  that limits are enforced."
- Working Set: pages leave a working set when "the memory manager trims pages from the working set to create more
  available memory", and a page no process holds then "remain[s] cached in RAM until the page is either referenced
  again by some process or repurposed". Those cached pages are the standby list, and `PERFORMANCE_INFORMATION`'s
  `PhysicalAvailable` is "the amount of physical memory that can be immediately reused without having to write its
  contents to disk first. It is the sum of the size of the standby, free, and zero lists."

On Linux the same pages are the page cache's (`MemAvailable` counts them) and also sit in the process's resident
set; the working-set counter is the one that shows them on Windows.

What is already there at the call sites that give `posix_fadvise(DONTNEED)` on Linux (`drop_pages` in
`crates/model/src/placement/host_lock.rs`, the NVMe tier's `end_read`): `os::drop_mapped_pages` calls `VirtualUnlock`
on the range, which takes its unlocked pages off the working set ("Calling VirtualUnlock on a range of memory that is
not locked releases the pages from the process's working set"). The cache half of the advice has no ranged Windows
call, and none is needed: the released pages are standby pages, available to the system. The one line a Windows load
prints (`host pages: this platform has no posix_fadvise(DONTNEED)`) says so.

What is not done, and why. The paged-through pages of the arena-less plan have no release site on either OS: the host
leg reads them in place and the next token reads them again.

- A hard maximum (`SetProcessWorkingSetSizeEx` with `QUOTA_LIMITS_HARDWS_MAX_ENABLE`, sized from the room) is the one
  Win32 mechanism that holds the set at the room. The page says only that the set "will not exceed" the limit, and
  the Working Set page that the memory manager then removes a page "to make room for a new page". Pages `os::lock_pages`
  locked cannot be removed ("remain in physical memory until the process unlocks them"), the process's own anonymous
  memory (the arena, the heap, the KV) shares the limit, and the host leg's hot set past the room would be faulted back
  from the standby list at each token. No page says what a limit under that sum does to a process that holds locks, and the cost of the faults is
  not known. It is not set until a Windows run measures decode with and without it.
- `EmptyWorkingSet` ("removes as many pages as possible from the working set") is the whole process, the hot pages
  and the executable's own included; it is not a release of one range.
- Per-use `VirtualUnlock` of the paged range would turn each use into a soft fault per page; Linux takes no fault there.

So the load says what to set instead (`windows_paging_note`, printed by `nvme_tier` in `crates/gpu/src/model.rs`): with no
arena, a `BLOOMERY_HOST_ROOM` that holds every host expert pages none; with an arena, the tier's reads on Windows open
the shards with `FILE_FLAG_NO_BUFFERING` (the `BLOOMERY_NVTIER_READ=direct` default), so an expert the arena does not
hold is read from the drive again at every call, and `BLOOMERY_NVTIER_READ=buffered` reads through the cache. Whether
`buffered` cuts that read volume on Windows is a hypothesis; no Windows run has measured it.

To decide the hard maximum, on a Windows host booted with `bcdedit /set {current} truncatememory 0x800000000` (32 GiB)
and a room of 10 GiB with no arena: read `WorkingSet64` of the server after a long prompt, then the decode rate, then
again with the maximum set to the room plus the process's other resident bytes. A hard maximum that holds the decode
rate and the set at the room is sound; one that lowers the rate is not.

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
- The kernels are optimized, and they compute what the Linux kernels compute. The PTX of `bloomery-gpu` for `sm_120a`
  was compared entry by entry (`tools/ref/ptx-canon.py`) with a build of the same tree on aarch64 Linux: of 597
  entries 588 are identical, 8 are value-equal and `gemm_q3k_bf16` differs. For that kernel the front end hands `opt`
  another IR on this host (`opt` itself gives the same output for the same input), and the PTX has `add` where Linux
  has `or` on the masked words of `q3k_dequant` (`crates/gpu/src/cores.rs`). Each of those words is
  `x & 0x03030303` shifted, so every byte has bit 7 clear, and `x | 0x80808080` equals `x + 0x80808080` for every
  such `x`: the two programs give the same bits. `gate_gemm --case bf16_store`, which builds and runs on Windows,
  passes for Q3_K at m = 7 and m = 300: the BF16 store equals the F32 store rounded to nearest even.
- Under WDDM the driver does not refuse a device allocation past the free bytes it reports: it backs it with shared
  system memory. `cuMemGetInfo`'s free bytes are the process's video memory budget less its usage. A room refuses a
  card page past the free bytes by name, and a spill room backs it on the host.
- Nor is another process's allocation refused when the server holds the card: Windows moves part of the server's
  memory to host memory instead, as a browser, a game or an image tool holding the card would. A Qwen3.8-Flash-Next
  server planned its card bytes from the 32.5 GB free at its start; another process then took the card during the
  load. The `GPU Process Memory` counters showed the server's "Dedicated Usage" fall to about 1 GB while the card
  stayed full, and once it was ready, 10 to 21 GB on the card and 21.7 GB of "Shared Usage" (host memory). `/health`
  answered `ok` and no record named it. A short request then ran at a look of 1.5 tokens/s for the prompt and
  1.2 for decode, against 14 and 73 for the same request in a start that held the card alone. On Windows, give a
  large model the card alone.
- Under WDDM a new VMM mapping at an address (`cuMemUnmap`, then `cuMemMap` of another allocation and
  `cuMemSetAccess`) takes effect under the work still running on that address, and that work's access faults: CUDA
  error 700, with System event 13 from `nvlddmkm` ("MMU NACK"). The Linux driver completes that sequence when the new
  mapping follows at once, but faults the same way on an address left unmapped, and the CUDA documentation promises no
  order either way. So a room moves a page's mapping only when no work in flight reaches the page, and it waits for the
  zeroing of the device's spare page, which runs through the page a room's first fit maps next.
- An NVMe tier gives an evicted slot's pages back with `VirtualFree(MEM_DECOMMIT)` and a recommit; the next touch reads
  zeroes. The host's cost key names the CPU from CPUID's brand string.
- The hub header cache is sparse (`os::set_len_sparse`): one `--recommend` over the catalog writes 98 header files of
  1.43 TB logical size in 0.29 GiB on disk. NTFS allocates a plain `set_len` in full.
- With `CUDA_LAUNCH_BLOCKING=1` a Qwen3.8-Flash-Next server loads, but its first request stops the engine (the
  residency machine waits on staging copies that do not land). Do not set it for serving.
- The Linux sm_120a archive keeps its PTX in an ELF section that `objcopy --rename-section` makes. `llvm-objcopy`
  cannot rename a COFF section ("option is not supported for COFF"), so the Windows archive carries PTX alone (above).
  `hw_a_refused_cubin_loads_its_ptx`, which renames the section with GNU `objcopy` and reads the copy, is ELF only. On
  Windows `hw_a_refused_cubin_loads_the_bundles_ptx_on_windows` pins what is left: the PE has no `.oxart.ptx`, and the
  bundle's PTX loads after a refusal and resolves every kernel entry.
- Windows long paths are off by default (`LongPathsEnabled` = 0). Keep the checkout short, for example `C:\src\<name>`.
- Defender's real-time scan covers the build directories unless they are excluded or on a Dev Drive. Make that choice
  for your own machine.
