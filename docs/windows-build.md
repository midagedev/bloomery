# Building on Windows (x86_64-pc-windows-msvc)

`docs/BUILD.md` is the main build page. This page lists what is different on native Windows.

What works: the pinned cuda-oxide rev builds kernels and launches them on Windows. Its own examples run (vecadd,
atomics, shared and dynamic shared memory, warp reductions, ldmatrix, CUDA graphs), and so do four of `crates/gpu`'s
kernel modules copied into a scratch crate: shared tiles, PTX `red.global` atomics, a cooperative launch with a grid
barrier, and the round-to-nearest float intrinsics, all bit-identical to the host. What does not work yet:
`bloomery-gpu` stops before its kernels because three host crates use Unix-only calls (`crates/os`, `crates/verbs`,
`crates/gguf`).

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
export PYTHONUTF8=1
export PATH="$(cygpath -u "$cuda")/bin/x64:$(cygpath -u "$cuda")/bin:/c/vcpkg/installed/x64-windows/bin:$(cygpath -u "$llvm")/bin:$PATH"
```

- CUDA 13 keeps its DLLs in `bin/x64`.
- `ffi-8.dll` is in vcpkg's `installed/x64-windows/bin`.
- `PYTHONUTF8=1` lets the Python tools under `tools/` print non-ASCII text when the console code page is not UTF-8.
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
tools/oxide-backend.sh      # about a minute: the pin's rustc_codegen_cuda.dll, release profile, linked with lld-link
tools/oxide-host.sh         # writes .cargo/cuda-oxide.toml (the CPU flags and the backend) and checks the llc
```

If you run `cargo oxide` inside the cuda-rust checkout, it uses that repository's own alias and builds the checkout's
cargo-oxide and backend instead.

## Build and test

```sh
arch=$(tools/arch.sh)       # sm_120a on an RTX 5090
cargo oxide build --arch "$arch" -- -p <crate> --release
cargo oxide test --arch "$arch" -- -p <crate> --release --lib
```

## Known limits

- GeForce cards run under WDDM. If a kernel runs longer than the TDR delay (2 s unless `TdrDelay` is set), Windows
  resets the card.
- Windows long paths are off by default (`LongPathsEnabled` = 0). Keep the checkout short, for example `C:\src\<name>`.
- Defender's real-time scan covers the build directories unless they are excluded or on a Dev Drive. Make that choice
  for your own machine.
