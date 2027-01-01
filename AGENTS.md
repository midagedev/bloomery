# AGENTS.md — bloomery

An LLM inference engine for one workstation: Rust host, CUDA-Rust kernels (cuda-oxide today, cutile-rs later), AVX2
kernels for the CPU expert tier, Metal backend on Apple Silicon. This file is the working contract for everyone who
changes the code, people and their agents alike.

To run or evaluate bloomery rather than develop it, read the README's "Status" section and `docs/evaluating.md`. How a
change is checked and merged is in `CONTRIBUTING.md`.

## Never

- **Never build a device crate with plain `cargo`.** `crates/gpu` and every crate that links it (`gpu-deepseek41`,
  `gpu-glm5next`, `gpu-vision`, `gpu-gates` with its `gpu` feature, etc.) hold `#[cuda_module]`/`#[kernel]` code that
  needs the CUDA codegen backend. Use `cargo oxide` (the recipes do). `crates/metal` links no cuda-oxide, so plain
  cargo builds it on macOS.
- **Never run a Linux/CUDA gate on a Mac.** On Apple Silicon run `just mac-static` (fast fmt + `check-recipes` +
  changed pure-crate tests), `just mac-check` / `just mac-lint` (x86_64-linux cross-check), or `just lab-metal` for the
  Metal backend.
- **Never time by hand.** Published performance numbers come from the runners in `tools/ref/` (`decode-measure.sh`,
  `ab-decode.sh`, `depth-gpu.sh`, `depth-ds41.sh`, `nsys-gpu.sh`, `ncu-gpu.sh`) under the timing lease, or carry
  `CONTRIBUTING.md`'s evidence list (card, driver, commits, model file, commands, output).
- **Never make a gate read a live reference tree.** `gate-*` recipes compare with frozen reference sets (`crates/refset`)
  or engine invariants; live reference comparisons stay in opt-in `lab-*` recipes.
- **Never write a number you did not measure.** If it is derived, say so.

## Fast Verification (Default Contract)

Verification is split strictly into a **fast synchronous loop (seconds to ~1 min)** and **opt-in / async deeper checks**:

- **Every commit / PR (blocking, ~15 s–2 min):**
  1. `just mac-static` (macOS) or `just contrib-check --tier t0 --base origin/main` (Linux/CI):
     `cargo fmt --all -- --check` + `<0.2 s` `just check-recipes` + `cargo test` for **changed pure crates only** (single
     `cargo` invocation).
  2. Scoped `cargo clippy` on **changed crates only** (`.github/workflows/pr.yml` skips cargo/CUDA entirely for non-Rust
     diffs).
  3. **If GPU/model code changed:** run **only** `just smoke` (single fixture smoke gate, ~15–30 s) or the **1–2 targeted
     `just gate-<name>` recipes** directly covering what you changed.
- **No merge train, no ledger, no PTX narrowing/canon-check, no automatic AI review wait.** Do not run multi-family
  batches or full real-model suites on every edit.
- **Full / real-model verification** (specific `just gate-*`, `just gate-ptx-spill`, `just release-sitting`, full
  workspace `just lint`) is opt-in before a release or when explicitly investigating a regression.

## Commands

    just mac-static [BASE]          # fast Mac check: fmt-check + check-recipes + changed pure-crate tests
    just contrib-check --tier t0    # off-box check: fmt + check-recipes + pure-crate tests (--base REF scopes to diff)
    just affected [BASE]            # <0.1 s diff-to-crate summary and suggested test command (tools/verify.py)
    just gate [BASE]                # fast pre-commit check (contrib-check --tier t0 --base BASE)
    just smoke                      # single fast GPU fixture smoke (BLOOMERY_TIER=fixture just gate-gpu-qwen35moe-e2e)
    just gate-<name>                # run one specific subsystem/model gate by name on the box
    just check / lint / fmt         # workspace check (refreshes Cargo.lock), clippy, pinned rustfmt
    just mac-check / mac-lint / mac-test  # Mac cross-check, cross-lint, native pure-crate tests
    just lab-metal / mac-metal-lint # Apple Silicon Metal gate and clippy
    just check-recipes              # <0.2 s justfile syntax and exit-code-swallowing guard
    just deny                       # cargo deny (checks cuda-oxide rev pin)

- **Bounds and exit codes.** `tools/gate.sh` bounds cargo builds and tests (`BLOOMERY_GATE_BOUND=900`,
  `BLOOMERY_GATE_BUILD_BOUND=2700`), and `tools/gpu-gate.sh` takes a card's gate lock and returns the binary's real exit
  code. Never append `||` to a test command in `justfile`.

## Performance first, accuracy opt-in

When a choice trades speed against closeness to the exact result, the default is the faster one, and the engine carries
only that path. More exact variants live on the verification side (`exact_ref`). Every performance number carries its
conditions — `tok/s @ n=N, depth D, card` — and changes touching hot dispatch paths are judged by same-lease A/B
(`just ab-decode`, `tools/ref/depth-decode.sh`).

Performance work follows `docs/perf-method.md`.
Before you start a speed idea, search `docs/perf-tried.md`: it lists what was built and measured without a gain,
dropped in review, or held on paper, each with the reason and what would reopen it. A round that does not merge its
speed claim adds its row there, in the same pull request as its card.

## Layout

    crates/gguf/        GGUF reader, dequant, per-weight-type activation format
    crates/threads/     resident pinned worker pool (spin, then park)
    crates/qdot/        fused quantized dot kernels, AVX2
    crates/model/       the CPU engine (ops, attn, ffn, moe, head, forward, kv, derived, profile)
    crates/model-hf/    HF checkpoint maps and fixture cutting
    crates/tokenizer/   byte-level BPE from GGUF header
    crates/sampler/     sampling chain
    crates/runtime/     host generation loop (plain and speculative)
    crates/app/         Session<B> over a GpuModel
    crates/serve/       OpenAI/Anthropic/llama-server-compatible HTTP API
    crates/record/      structured record core (pure)
    crates/refset/      frozen reference-set readers (pure)
    crates/gpu*/        CUDA engine and per-family crates; gpu-gates holds GPU bins and gates
    crates/device/      device contract: buffers, windows, streams, events, fault word, census (pure)
    crates/warp-sim/    a warp of 32 lanes on the host; its tests run kernel source files without a card (pure)
    crates/metal/       Metal backend (macOS only)
    crates/oxide-ice-unroll/  compiler-bug reproducer excluded from workspace
    docs/guarantees.md  what is proved, model checked or held by a gate, and how to run it: keep its rows true
    proof/              the proofs (tools/prove.py) and protocol models (tools/model-check.sh) it names
    tools/verify.py     <0.1 s pure-crate list, host-nightly list, and git-diff crate resolver
    tools/box.sh        rsync + ssh workstation runner
    tools/ref/          reference dump harnesses and lease-guarded timing runners
    tools/release/      release build, sitting, and publish scripts

## Conventions

- **No silent failure.** Undefined input gets a named panic or error, never a plausible fabricated output. Device kernels
  raise the fault word (`crates/gpu/src/fault.rs`); `Head::tokens` returns `GpuError::Fault` and the model stays
  `Poisoned` until `reset`.
- **Common code first.** Shared concepts (tier legs, prompt walks, seats, placement sizing, drafts) have one common
  owner; per-model code holds only what an architecture fact forces.
- **Code shape** follows `docs/rust-quality.md` (R1–R29). Keep comments about what is true now (`// SAFETY:`, non-obvious
  invariants, `PIN(YYYY-MM-DD):` on re-pinned constants).
- **Do not split a `#[target_feature]` kernel body into non-inlined helpers** (10–13 % loss).
- **The step does no load-time work.** Resolve token-independent metadata once into `Derived`.
- **Toolchain pins.** `rust-toolchain.toml` pins the stable channel matching `cuda-oxide`'s pinned `rev` in
  `[workspace.dependencies]`. Record upstream cuda-oxide / cutile-rs defects in `docs/upstream/nvlabs-ledger.md`.
- **Runtime levers** are registered in `crates/levers/src/registry.rs` (`<bin> --levers`).
- **Cards & public numbers.** Each card/machine has its own table; a release's headline numbers come from
  `just release-sitting` on the shipped binary.
