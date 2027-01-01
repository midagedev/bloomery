# Evaluating bloomery

A checklist for a person or a coding agent (Claude Code, Codex) who wants to run it and judge it fairly:

1. **Check the machine.** `nvidia-smi` (card, driver, free memory), `ldd --version` (glibc 2.34+, 2.39+ on a GB10), `free -g` (host
   RAM). Find the model's row under [Models and hardware](models.md#what-each-model-needs): the card it needs, the
   host RAM, the file size.
2. **Use a release binary** ([Install](../README.md#install)). Building from source needs a pinned toolchain and a pinned
   cuda-oxide rev ([`BUILD.md`](BUILD.md)); a release binary is the same code. An RTX 5090 takes the
   `linux-x86_64-cuda-sm120a` archive (the installer picks it; Docker images after v0.4.12 pick it at start). Homebrew
   and the older images carry the sm_86 archive, which a 5090 runs as an Ampere card.
3. **Start it with `--hf`**, for example
   `bloomery-serve --hf unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL --port 8080`. The first start downloads the files
   (and the MTP draft where the repo has one). The first start also compiles the kernels for the card once (the GB10 archive carries them compiled). The plan
   line in the log names the cards and how the experts are split. Wait until `GET /health` answers 200.
4. **Pick the cards with `CUDA_VISIBLE_DEVICES`.** With `--place` unset the load takes the largest visible card and
   adds the host for the experts that do not fit it; on GLM-5.3 and Qwen3.8 it also adds the next card as an expert
   tier when the plan finds that pays. When the host RAM cannot hold the experts either, the
   plan pages them from NVMe through a RAM arena: the `nvtier` record names it, and a paged load is slower than an
   all-RAM one. Which models page and what a paged load changes are in
   [Serving](serving.md#54-when-the-host-cannot-hold-the-experts-either).
5. **Warm up first.** Send one request and discard its numbers. Adaptive residency then moves the experts the model
   calls most onto the card, so the first requests run slower than later ones. The default residency (`mid-p0-s1` on
   most models, `eager-p0-s1` on a Qwen3.8 or Qwen4 file with experts in host memory; the load prints the word)
   starts with one expert a layer off the card, the `s1`, so its bits differ from `BLOOMERY_RESIDENCY=off` before the
   first flip, and a repeated request can answer differently from its first send at a near-tie: the host and the card
   sum one expert in different orders. `BLOOMERY_RESIDENCY=off` gives repeatable tokens at some speed. The default runs
   on a paged plan too. The Qwen3.8 and GLM-5.3 prompt cache (`--cache-ram`) restores a repeated prefix, so
   a repeated prompt is faster than its first send: send a different prompt for each timed request, or `--cache-ram 0`,
   when you time prefill.
6. **Read the speed from the response's `timings`**, not from wall time that includes the download or the load:
   `predicted_per_second` (decode), `prompt_per_second` (prefill), `draft_n` and `draft_n_accepted` (the draft). A
   request the server ran in plain steps although it drafts (`ignore_eos`, a `logit_bias`, sampling on a draft that
   does not take sampled requests) carries `draft_off` naming why, and no draft counts.
7. **Compare with llama-server on equal terms**: the same GGUF file, the same `--ctx-size`, the same `--parallel`
   (`-np`), and the same request body (messages, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
   `chat_template_kwargs`). Time one request alone for single-stream speed, and two at once for the total.
8. **Use the model card's sampling.** Qwen3.8 without thinking: `"temperature": 0.7, "top_p": 0.8, "top_k": 20,
   "presence_penalty": 1.5, "chat_template_kwargs": {"enable_thinking": false}`. With thinking on, the answer carries
   `reasoning_content`.
9. **Images.** Send an image to Qwen3.6 (`--mmproj <file>`, or `--hf` fetches the projector beside the model),
   MiniCPM-V 4.7, Sage-A1.5, V4.1 (`--mmproj`) or Clef (`/v1/systemone`) as a base64 `data:` URL. A seat with no encoder
   answers with an error, not a guess.
10. **Agents.** Claude Code: `ANTHROPIC_BASE_URL=http://localhost:8080`. OpenAI clients: base URL
   `http://localhost:8080/v1`. Tool calls work on every generative model.
11. **When something fails**, the error names the cause (a plan that does not fit lists every term and the
    processes holding the card). Open an issue with `bloomery-serve --version`, `nvidia-smi`, the command and the log.

`AGENTS.md`, the `justfile`'s `gate-*` recipes and `tools/` are the development contract. They need a card, the
model files and the reference dumps, and they are not a test suite for an evaluator.

## Verify cost (`bench_verify_rows`)

How much one verify pass of `k` rows costs against one plain decode step on the dense Qwen3.8-27B (`qwen35`) at batch 1,
`c_v(k)` = the unit's median wall / the step's, at seeded depths 6 / 1024 / 4096. It decides how wide a block drafter may
verify on your card. `k` = 2..8 runs the captured `step_rows` pass, `k` = 9..16 the wide (GEMM) arm, eager; the wide unit
reads its last row's argmax only, so it leaves out the per-row heads of a real verify.

    BLOOMERY_REF_MODEL=<the Qwen3.8-27B .gguf> just bench-verify-rows                      # every k, three depths
    BLOOMERY_REF_MODEL=<...> just bench-verify-rows --depths 1024 --ks 2,4,8,16            # a subset

On a one-card machine run it under `tools/box.sh`'s local mode (`BLOOMERY_BOX_LOCAL=1`), which takes the lease in
`BLOOMERY_LOCK_DIR`; the recipe carries its prediction card (`docs/cards/dspine-verify-k.card`). The `verify rows`
records give the median, least and greatest wall, the spread and `c_v` for every cell, and the `verify witness`
records the card's name, SM clock and clock-event mask before and after each depth. A pull request or an issue that
quotes them adds `CONTRIBUTING.md`'s evidence list: the `nvidia-smi` line (card and driver), both commits, the model
file, and the command with its output.

## Help wanted: hardware we have not run

We test on Ampere cards (RTX 3090, RTX A6000, RTX 3060) and one AMD CPU. The maintainer's workstation is one RTX 5090
(Blackwell, compute capability 12.0), and another RTX 5090 has run
([#2](https://github.com/midagedev/bloomery/issues/2)). A contributor ran a DGX Spark (GB10, aarch64) from a source
build. If you have an Ada card (RTX 40xx, L40S), another Blackwell card, an Intel host, or a multi-card machine, please
run the checklist above and file a
[hardware report](https://github.com/midagedev/bloomery/issues/new?template=hardware-report.md). A report that it
worked helps as much as one that it failed.
