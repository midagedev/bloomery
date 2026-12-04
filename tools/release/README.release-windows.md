# bloomery — prebuilt Windows release

bloomery is an LLM inference engine for one workstation: a Rust host, CUDA kernels written in Rust, and AVX2 kernels
for the experts that stay on the CPU. Source, measurements and the full README: https://github.com/midagedev/bloomery

This archive is a preview of the native Windows build. What has been run on it, and what is known not to work yet, is
in `docs/windows-build.md` in the repository
(https://github.com/midagedev/bloomery/blob/main/docs/windows-build.md). The Linux archives run under WSL2 as before.

## What is in this archive

| File | What it serves |
|---|---|
| `bin/bloomery-serve.exe` | every seat in one binary (the model file's architecture picks it; `--help` lists them): llama-server's HTTP API (`/v1/chat/completions`, `/completion`, streaming) |
| `bin/bloomery-quantize.exe` | quantization of a GGUF set's routed-expert stacks: `bin\bloomery-quantize.exe --help`, `--plan` first |
| `bin/vcruntime140*.dll` | Microsoft's Visual C++ runtime, which the binaries import, so no Visual C++ install is needed |
| `serving.md` | the server's reference: its routes, the request fields each reads or refuses, the error objects, each seat's flags |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | the licences |
| `VERSION` | the version and the commit it was built from |
| `SHA256SUMS` | the sha256 of every other file |

## Requirements

- Windows 10 or 11, x86-64. The CPU needs AVX2 and FMA (x86-64-v3).
- An NVIDIA GPU, of the kind the archive's name says. `-cuda-sm120a` carries sm_120a PTX, which loads on compute
  capability 12.0 only (the RTX 50 series, the RTX PRO Blackwell cards). `-cuda-sm86` carries sm_86 PTX, which the
  driver compiles for any card of compute capability 8.6 or newer (the RTX 30 series on); the maintainers have not run
  that archive on Windows yet.
- An NVIDIA driver for CUDA 13.1 or newer (`nvcuda.dll`). An older driver is refused by name at the start. No CUDA
  toolkit is needed.
- The first start compiles the GPU code for the card and caches it; later starts skip that. Do not set
  `CUDA_CACHE_DISABLE=1`: every start then compiles again.
- The card runs under the Windows display driver (WDDM). Windows resets a card whose work runs past its timeout (event
  4101 in the System log); bloomery's kernels are short, and a reset is a bug to report.

## Run

In PowerShell:

```powershell
Expand-Archive bloomery-*-windows-x86_64-cuda-*.zip -DestinationPath .
cd bloomery-*-windows-x86_64-cuda-*
bin\bloomery-serve.exe --recommend --json        # what this machine can serve
bin\bloomery-serve.exe -m C:\models\model.gguf --port 8080
```

The server prints one JSON event a line on stdout (`bound`, `ready`, `stopped`, or `error` with its exit code), and
`GET /health` answers 503 with the load's phase until it is ready. Stop it with Ctrl-Break or `POST /shutdown`.

To check the files after unpacking, in Git Bash: `sha256sum -c SHA256SUMS`.
