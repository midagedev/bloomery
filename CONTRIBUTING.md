# Contributing

Thank you for looking. Issues and pull requests are welcome. A plain statement of where the project stands first:
the gates need an NVIDIA card and the model files, and the full set runs on the maintainers' workstation. A run on your
own card counts. What you can check on your own machine, and what you cannot, is below. A Korean version:
[`CONTRIBUTING.ko.md`](CONTRIBUTING.ko.md).

## Build

[`docs/BUILD.md`](docs/BUILD.md) has the toolchain (a pinned stable toolchain, cuda-oxide pinned by rev, CUDA 13.3) and one
command block per model. Never build a device crate with plain `cargo`; use `cargo oxide` (`AGENTS.md`, "Never").
The `cargo-oxide` install on a clean host has not been run yet ([`docs/BUILD.md`](docs/BUILD.md#toolchain)).

## What you can do without our hardware

- **Pure crates, any OS.** `python3 tools/verify.py pure-crates --names` lists them (`bloomery-serve`, `-tokenizer`, `-jinja`,
  `-hf`, `-refset`, `-placement`, `-levers`, `-runtime`, `-sampler`, `-decision`, `-embed`, `-models`, `-vision`, etc.);
  `cargo test -p <crate>` runs one. `bloomery-serve` has a mock engine, so the HTTP API is testable with no model.
- **The host tier, x86_64 or aarch64 Linux, no card.** `python3 tools/verify.py host-nightly` prints the units the nightly runs
  (`tools/nightly/run.sh`).
- **On a Mac,** `just mac-static` runs the fast local check (format, `<0.2 s` `check-recipes`, and changed pure-crate tests).
- Starter rows that need none of our hardware: [`docs/contrib/good-first-issues.md`](docs/contrib/good-first-issues.md).
- **One command for all of this:** `just contrib-check --tier t0` (`tools/contrib-check.sh`) runs `cargo fmt --check`,
  `bash tools/check-recipes.sh`, and pure-crate tests in one `cargo test` invocation (`--base origin/main` scopes to
  changed pure crates). `--tier t1` adds Linux host crates. CI runs diff-scoped `contrib-check --tier t0` and
  diff-scoped `clippy` on every pull request (`.github/workflows/pr.yml`).

## How a pull request is verified and merged

- **CI.** Fast diff-scoped `contrib-check t0` (`fmt`, `check-recipes`, changed pure-crate tests) and diff-scoped
  `clippy` run on every pull request (`.github/workflows/pr.yml`).
- **Review.** Shingler (`.github/workflows/review.yml`) reviews every ready pull request on its own. It is advice: a
  merge waits on CI, not on the bot. `workflow_dispatch` with the PR number asks for another review.
- **Gates.** If your change touches GPU or model code, run `just smoke` (single fixture smoke) or the targeted
  `just gate-<name>` for what you changed (`BLOOMERY_BOX_LOCAL=1 just gate-<name>` on a Linux machine with a card).
- **Merge.** `main` takes changes through pull requests, by rebase (linear history), once CI is green.

## Two tracks we hope for

- **A new model architecture:** [`docs/contrib/new-model.md`](docs/contrib/new-model.md) (the steps, in order, from the
  last three attaches, and which of them you can verify alone).
- **NVIDIA DGX Spark (aarch64, GB10):** [`docs/contrib/dgx-spark.md`](docs/contrib/dgx-spark.md) (the port map).

Open an issue first for either (the "New model support" template for a model), so two people do not take the same one. MiMo-V2.6-Flash is in progress.

## Rules

**The gates are the contract.** Do not relax a band, a tolerance or a lint to make a gate pass. If a threshold must
move, move it with a dated `PIN(YYYY-MM-DD):` comment and the reason. A new gate should first be shown to fail on the
defect it guards.

**Numbers carry their conditions.** Write `tok/s @ n=96, depth 4096, RTX A6000`, not `29 tok/s`; a derived number says
[derived]. The lease runners in `tools/ref/` produce the maintainers' numbers. A number from your own NVIDIA card counts
when it carries: the `nvidia-smi` line (card and driver), both commit hashes, the model file, and the commands with
their output. For a small difference, running each side twice in turn helps. Such a number decides your PR on that
card, and it can be published (the README, the docs, a release note) in a table of its own for that card: a table never
mixes cards. Where two cards measure a change differently, both stand, and the change is gated by the card fact that
separates them. The Spark map has the plan for timing on another machine (`docs/contrib/dgx-spark.md`).

**Use AI freely, for the code and for talking with us.** Much of bloomery was written with AI help, and the
maintainers write every reply, review and issue with AI help too. Assume everything here is AI-assisted, on both sides;
you do not need to say so. Let an AI draft your issues, comments and pull requests in whatever language is easiest for
you, Korean included. Point your agent at `AGENTS.md` first. What we look at is the result: a simple design, code
quality, and that it works.

**Pull requests for your own hardware are especially welcome** (other cards, CPUs, memory sizes, native Windows). Name
the machine (`--version`, card, driver, CPU, RAM) and what you ran on it, and let the new path follow from what the
machine reports rather than a flag only you would set.

**A lab for hardware we do not have** (today: AMD GPUs, `labs/hip-native/`) lives under `labs/`, outside the workspace,
so the CUDA build, the gates and the release do not change. Your card is its gate. The lab carries a `verify.sh` that
runs its checks and writes a result JSON: the source tree hash, the binary hashes, the card, the runtime version, and
each case's result. Every PR to the lab attaches that JSON from its head commit. We check that the hash matches the
PR. `just contrib-check` (CI's t0) holds the lab's lock and format against the tree on every pull request, so a root
change that moves the lab's lock refreshes it in the same change. The lab's owner is the contributor who opened it.

## Code shape

Comments and anything that goes upstream are in English; a comment states what is true now, and history belongs in the
commit message. Code shape is judged by [`docs/rust-quality.md`](docs/rust-quality.md) (the rules are numbered
R1 to R29 and reviews cite the number). `AGENTS.md` is the working contract for everyone, people and agents: read its
"Never" list before your first change.
