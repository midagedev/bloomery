# Models and hardware

## Models

| Model | Recommended file | How it runs |
|---|---|---|
| Amazon Ergo | [`Amazon-Ergo-mixed`](https://huggingface.co/midagedev/Amazon-Ergo-GGUF) (midagedev: our unofficial GGUF, 336.04 GB in 13 shards, written by `bloomery-quantize` from ggml-org's MXFP4 file with an importance matrix the engine collected on Ergo's own decode steps; the routed stacks Q3_K, IQ2_XXS and IQ1_S, the trunk Q8_0) | the trunk and part of the routed experts on the card, the host tier beside it, and the experts the host's RAM cannot hold paged from NVMe (`ergo` seat, by name `amazon-ergo`: one slot, a prompt read in passes of 512 rows, no prompt cache). One RTX 5090 with 251 GiB of RAM ran it. |
| DeepSeek-V4.1-Flash | [`bq3km`](https://huggingface.co/midagedev/DeepSeek-V4.1-Flash-1017-GGUF) (midagedev: a Q3_K_M layout made with bloomery's own imatrix, closer to the reference than vcruz305's `Q3_K_M` at the same speed); for a PC with 128 GB of RAM, [`GSQ-RCO IQ1_M`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (ISTA-DASLab, of the 1214 checkpoint) with the repo's Engram file beside its shards or named by `--ple` ([`serving.md`](serving.md#1-start-a-server)) | GPU + CPU experts; 256 GB of RAM, or less with the NVMe expert tier; 128 GB holds `IQ1_M` ([below](#deepseek-v41-flash-by-host-ram)) |
| GLM-5.4 | [`IQ2_XXS`/`Q3_K`](https://huggingface.co/midagedev/GLM-5.4-GGUF) (midagedev: our unofficial GGUF, 240 GB in 6 shards, written by `bloomery-quantize` from [zai-org's weights](https://huggingface.co/zai-org/GLM-5.4) with an importance matrix the engine collected ([quantize.md](quantize.md#glm-54)): the routed gates and ups IQ2_XXS, the downs Q3_K, the trunk Q4_K_M). It opens in bloomery 0.4.16 or later and in llama.cpp's main branch from 2026-12-24. Another publisher's GGUF in the same form (`glm-loop`) is read too, in the types [quantize.md](quantize.md#glm-54) names; none has been run | GPU + CPU experts, one slot (`glmloop` seat, by name `glm-5.4`); text only, no draft. One RTX 5090 with 251 GiB of RAM ran it |
| Ling-3.3-flash | [`IQ2_XXS`/`Q3_K`](https://huggingface.co/midagedev/Ling-3.3-flash-GGUF) (midagedev: our unofficial GGUF, 183.2 GB in 12 shards, written by `bloomery-quantize` from [inclusionAI's weights](https://huggingface.co/inclusionAI/Ling-3.3-flash) ([quantize.md](quantize.md#ling-33-flash-bailingmoe3)): the routed gates and ups IQ2_XXS, the downs Q3_K), with the publisher's DSpark draft `dspark-Ling-3.3-flash-Q4_K_M.gguf` (3.89 GB) beside it. It opens in bloomery 0.4.17 or later and in a llama.cpp fork (XylolabsInc/llama.cpp at `360f8500e`); llama.cpp's main does not open it | GPU + CPU experts, resident slots that decode together, four a pass (`ling33` seat; by name `ling-3.3-flash`, which downloads the draft too, or `--model ling33 -m <first shard>` for files you have) with a prompt cache and its files; text only, drafts on one slot where the draft file is beside the model. Run on one RTX 5090 (32 GB) with 256 GB of RAM |
| GLM-5.3-Flash | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) (unsloth) | GPU + CPU experts (the NVMe expert tier where RAM falls short; on an integrated GPU the card computes the tier's experts at decode); sparse attention past 2,051 positions |
| Qwen4-35B-A3B | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (unsloth, 36.2 GB in 2 shards) | whole on one 32 GB card (RTX 5090, `qwen38` seat, by name `qwen4-35b-a3b`); the MTP layer in the file drafts by default. A copy downloaded before Unsloth's update of 7 December ("Official Qwen4 MTP update") answers the same and drafts far worse: 2.6 ids a pass against 3.8, 472 tok/s against 610 on one structured text of 7,230 ids (RTX 5090, untimed). Download it again; `--hf` fetches the changed shard by itself when it can read the repo. NVIDIA's `NVFP4` safetensors folder (by `-m <folder>`) runs on the same seat without the MTP draft, which the start says by name |
| Qwen3.8-Flash-Next | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (unsloth) | GPU + CPU experts (the NVMe expert tier where RAM falls short) |
| Inkling 2 Mini | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (unsloth, 17.6 GB; `--model inkling-2-mini` pins the commit whose file the release is measured on, not the repo's head) | whole on one 32 GB card (RTX 5090), one slot (`inkling2` seat); with no `dspark-*.gguf` beside the GGUF the recall draft serves greedy requests, and a DSpark file beside it drafts thinking-on requests instead ([`serving.md`](serving.md#4-speculative-decoding)) |
| MiMo-V2.6-Flash | [`MXFP4`](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-MOPD-GGUF) (ggml-org); the RL release's [`MXFP4`](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-RL-GGUF) runs the same way | GPU + CPU experts; the hot routed experts sit on the card |
| Qwen3.6-35B-A3B | [`Q4_K_M`](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF) (lmstudio-community) | whole on one 24 GB card, or split onto the CPU on 12-16 GB (automatic); image input with `--mmproj` |
| Ornith-1.5-35B-A3B | [`Q4_K_M`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) (ornith-ai) | on the `qwen3` seat (a `qwen35moe` file with Qwen3.6-35B-A3B's shapes; the next-token layer it carries is not read); whole on one 24 GB card, or split onto the CPU on 12-16 GB (automatic); text only, its `mmproj` has not been run |
| Ornith-1.5-122B | [`Q4_K_M`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-GGUF) (ornith-ai) | on the `qwen3` seat (a `qwen35moe` file with Qwen3.5-122B-A10B's shapes; the next-token layer it carries is not read); 75.8 GB, so a placed load: the dense trunk and the routed experts the card has room for on the GPU, the rest on the CPU (automatic); text only. Its `mmproj` and MTP have not been run (a placed load refuses MTP by name) |
| Sage-A1.5 | [`Q4_K_M`](https://huggingface.co/InternScience/Sage-A1.5-Q4_K_M-GGUF) (InternScience) | on the `qwen3` seat (a `qwen35moe` fine-tune of Qwen3.6-35B-A3B with its shapes; the next-token layer it carries is not read); whole on one 24 GB card, or split onto the CPU on 12-16 GB (automatic); image input with its `mmproj` |
| Qwen3-30B-A3B-Instruct-2507 | [`Q4_K_M`](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF) (unsloth) | whole on one 24 GB card, or split onto the CPU on 12-16 GB (automatic) |
| MiniCPM-V 4.7 35B-A3B | [`Q4_K_M`](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) (openbmb) | on the `qwen3` seat (a `qwen35moe` file); image input with `--mmproj` since 0.3.3, a tile capped at 70 tokens |
| Hy4-Flash | [`Q4_K_M`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) (AngelSlim, Tencent's own) | GPU + CPU experts (`hy4` seat, by name `hy4-flash`). The n-gram table (63.4 GB of the file) is read a row at a time and needs no RAM of its own; image input with `--mmproj`. The built-in draft is not served |
| Hy4.1-Flash | bloomery's own [`FAST`](https://huggingface.co/midagedev/Hy4.1-flash-GGUF) (152.2 GB) from Tencent's BF16 weights ([quantize.md](quantize.md#bloomerys-own-hy41-flash-file)), [`Q4_K_M`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (Xylolabs, 133.5 GB, made by llama.cpp's converter), or [Tencent's own](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) (AngelSlim) | on the `hy4` seat, as Hy4-Flash. The name `hy4.1-flash` starts `FAST`. Xylolabs rebuilt its `Q4_K_M` on 2026-12-25: the runs recorded here are of the file before that, and `hy4.1-flash:Q4_K_M` names the new one. The converted file's n-gram table is 35.6 GB, and that file serves text only: its image positions are not the ones the seat places. bloomery's own file takes images with its `mmproj` file, at the sequence's own positions as llama.cpp places them; it keeps the model's rope sections, which no reader uses yet, under `bloomery.rope.dimension_sections`. Its DFly2.1 draft (the last file of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4.1-flash) and its `config.json`) is used where its folder is beside the model; the draft built into the files is not served |
| Mistral 5 Nano | Mistral's own [`MXFP4`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) folder (63.3 GB), no conversion | GPU + CPU experts on one 32 GB card, whole on a DGX Spark (`mistral5` seat, by name `mistral-5-nano`); the model's MTP block drafts by default on one slot |
| Muse Glimmer 1.5 30B | Meta's own [`NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) folder (17.4 GB) or [`Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) GGUF (15.7 GB) | whole on one card (`glimmer` seat, by name `muse-glimmer-1.5`, which takes the one that suits the card) |
| Clef-Flash | [`Q8_0` to `Q3_K_S`](https://huggingface.co/bartowski/Cloudflare_clef-flash-GGUF) (bartowski's upload of 2026-10-05; llama.cpp's `clef` layout carries the head, and the Q3_K files' Q3_K token embedding runs on the card; an older `qwen35`-layout file takes the release's [head file](BUILD.md#clef-flash)) | whole on one GPU, its head on the CPU; image input with an encoder |
| Nemotron 3.5 Super VL 120B-A12B | NVIDIA's [`NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) safetensors folder (88 shards, 75.0 GB of tensors, by `-m <folder>`), no conversion | in development, not released and not verified (no reference logits of the checkpoint yet; run once on the whole folder, untimed): text only (images and the next-token block are skipped by name and a request with an image is refused), on the `nemotron` seat, one slot; 512 experts an MoE layer at the top 22; the card runs what its room holds of the routed experts and the host the rest; the context is up to 262,144 positions by default |
| Nemotron 3.5 Bolt 74B-A9B | `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (by `-m`) | whole on one 24 GB GPU, one slot (`nemotron` seat); a prompt runs in batched passes |
| Nemotron-3.5-Lightning 30B-A3B | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf` (by `-m`) | on the `nemotron` seat, one slot. No latent: the experts act on the hidden (2,688), and the router keeps the top 6 of 128. The shared expert is Q8_0. The next-token block is carried and not loaded. Placed load: the card runs its routed Q5_0, Q5_1 and Q8_0 stacks (Q5_0 ups with Q5_1 and Q8_0 downs, the first layer's up Q5_1), so the plan holds as many experts on the card as its room allows and the rest on the host. Served on a 24 GB card and on an A6000. RTX A6000 at the serving defaults before the card ran these types (`--ctx-size 16384`, 2,944 experts on the host): 89.2 tok/s after a 25-token prompt, 79.9 tok/s after a 5,866-token prompt (0.3.8's release check) |
| Nemotron-Labs-Cascade-3-30B-A3B | `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf` (a plain `llama-quantize` Q4_K_M, by `-m`) | on the `nemotron` seat, one slot. Lightning's layout: no latent (the experts act on the hidden, 2,688), 52 layers (23 Mamba-2, 23 MoE of 128 experts with the top 6, 6 attention). The file's dense tensors run in their own types on the card: the Q5_0 token embedding, Q5_0 Mamba-2 input, attention q, k and v (two layers' v are Q8_0) and shared expert (its down is Q8_0 on 11 layers), the Q4_K Mamba-2 output and attention output, the Q8_0 head; the routed stacks are Q5_0 ups over Q5_0 or Q8_0 downs. Whole on one RTX 5090 at the serving defaults (context 262,144, all 2,944 routed experts, 22.8 GB, on the card): 366.6 tok/s decoding at depth 128 and 362.5 at depth 4,096 (256 generated tokens, greedy, mean of 3 rounds, sd 2.3 and 1.6), 17,700 tok/s on a 4,096-token prompt (RTX 5090 at 600 W, driver 615.71, bloomery-serve 0.4.10 at f8d42cde plus this change, the timing lease held, the plain file's sha256 6ad8fb100b4a1dc2). llama.cpp e922afc on the same file in the same window: 370.8 and 360.9 tok/s decoding (sd 12.4 and 11.9: the ratio is 0.99 and 1.00, each within its interval of 1) and 13,393 tok/s on the 4,096-token prompt (the same sitting and card, the lease held 56 s, 3 rounds, the same prompt ids in both engines, ratio 1.32 ± 0.02; llama.cpp's ubatch is its default and each engine's sd was not recorded). A smaller card takes the placed load (automatic), not run on this file. A plain `llama-quantize` Q4_K_M serves at a hidden width that is not a multiple of 256 (this file's 2,688), where llama-quantize writes Q5_0 and Q8_0 for the types it cannot (Q4_K, Q6_K); at a 256-multiple width (Bolt's 4,096) it writes a Q4_K token embedding (read through the common embedding lookup, gated at the lookup and not run on a file of that width) and a Q6_K attention value, which the body refuses by name, so such a file does not serve. A Q4_K tensor needs a width that is a multiple of 256 and a Q5_0 or Q8_0 one a multiple of 32: any other is refused by name at load |
| Nemotron 3 Nano 4B | `Q4_K_M` (`NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf`, by `-m`) | whole on one GPU, one slot (`--model nemotron`); a prompt runs in batched passes |
| MiniMax-M3.1-Flash | the vendor's NVFP4 safetensors folder (48 shards, by `-m <folder>`), no conversion | GPU + CPU experts in their own NVFP4 form (`minimaxm3` seat; `--parallel N` serves N slots that step in turn). On two cards the unset placement picks `bp` (the stage on the larger card, the other card an expert tier) |
| Muse Spark Open 816B-A42B | `UD-IQ2_XXS` (`Muse-Spark-Open-816B-A42B-UD-IQ2_XXS-00001-of-00006.gguf`, by `-m`) | GPU + CPU experts; one slot (`musespark` seat). On two cards the unset placement picks `bp`. Text only |
| MiniMax-M3 | [`UD-IQ4_XS`](https://huggingface.co/unsloth/MiniMax-M3-GGUF) (unsloth) | GPU + CPU experts (the plan sizes the share to the card); `--parallel N` serves N slots that step in turn (`minimaxm3` seat). Unverified: no gate runs on this file; MiniMax-M3.1-Flash is the MiniMax the gates hold |
| Raon-1-mini-preview | `raon-1-mini-preview-Q4_K_M.gguf` (by `-m`) | whole on one card, one slot (`raon1` seat); its DFlash2 draft (`dflash-raon-1-mini-preview-Q8_0.gguf`) beside it |
| Solar-Open2-250B | [`Q4_K_M`](https://huggingface.co/llamaraspberryrabbit/Solar-Open2-250B-GGUF) (llamaraspberryrabbit) | GPU + CPU experts; one slot (`solar2` seat); on two cards under `--place bp` (the stage card and an expert tier) |
| Kimi K3 | [`UD-IQ1_S`](https://huggingface.co/unsloth/Kimi-K3-GGUF) (unsloth, 594 GB) | does not load at this tag: its dense trunk (51.4 GB) is past one 48 GB card; the `kimik3` seat and its gates hold the architecture on a fixture cut from this file |
| Kimi K3.1 Pro | [`IQ1_S`](https://huggingface.co/midagedev/Kimi-K3.1-Pro-GGUF) (midagedev; 580 GB, written by `bloomery-quantize` from Moonshot's MXFP4 checkpoint, the chat template unsloth's Kimi-K3 one) | two cards, the host and the NVMe expert tier (`--place bp` only; the Q4_K trunk fits a 48 GB card); one slot (`kimik3` seat); the sparse attention past the indexer's top-k (2,048) attends the rows the indexer picks; the prompt run as passes (`--prefill steps` steps it); the think span served as plain text |
| K-EXAONE-2.0-750B-A37B | [`IQ2_XXS`](https://huggingface.co/midagedev/K-EXAONE-2.0-750B-A37B-GGUF) (midagedev; 280 GB in 29 shards, written by `bloomery-quantize` from LG's FP8 checkpoint with the engine's own importance matrix; by `-m` the first shard) | one 48 GB card and the host (`--model flint`, which reads the `exaone-moe` file): the dense trunk and the hottest routed experts on the card, the rest in host RAM; `--parallel N` serves N slots that step in turn; the file's MTP layer drafts by default on one slot (`--parallel 1`; `BLOOMERY_DRAFT=off` turns it off, and several slots run plain, saying so); the model thinks unless the request turns it off (`chat_template_kwargs.enable_thinking`) |
| lev | [`Q4_K_M`](https://huggingface.co/ggml-org/lev-GGUF) (ggml-org) | whole on one GPU; its label readout in the file |
| Nemotron 3.5 Decision 8B | NVIDIA's [`NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) safetensors folder (by `-m <folder>`, no conversion), or a GGUF of it | whole on one GPU (`decide` seat); text only, up to 131,072 tokens a question ([`serving.md`](serving.md) 9.5) |
| DeepSeek-V2-Lite-Chat | [`Q3_K_M`](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF) (mradermacher) | CPU or GPU; the first model, still gated |

A model starts by name (`bloomery-serve --model NAME`, [`agents.md`](agents.md)) from a row of `tools/catalog.tsv`.

Each file is the public upload as downloaded; the downloads are checked against the uploads' sha256. How close
each Clef quantization answers to the BF16 release, per question: [agreement table](https://huggingface.co/midagedev/clef-flash-bloomery).
The DSpark draft for V4.1 is converted from DeepSeek's checkpoint (the converter in llama.cpp's V4.1 pull
request). Qwen3.6-35B-A3B and MiniCPM-V 4.7 keep their HF DSpark draft directory beside the GGUF
(`BLOOMERY_DSPARK_MODEL`): RedHatAI's Qwen3.6 speculator for the former, and MiniCPM-V 4.7's own draft, whose
full vocabulary takes the target's head and embedding rows, for the latter.

## Hardware

What each platform needs (the GPU, its driver, the CPU, glibc, the OS) is in the README's [Install](../README.md#install)
section. NVMe is recommended: a load streams the file to the card, and V4.1 reads its engram table from disk as it runs.

### What each model needs

A 32 GB card (RTX 5090) has no column here: [One 32 GB card](#one-32-gb-card-rtx-5090) below.

| Model | GPU | Host RAM | Disk (the file) |
|---|---|---|---|
| Amazon Ergo mixed (our GGUF) | one RTX 5090: the trunk and 317 of the 16,128 routed experts on the card at a context of 32,768 (474 at 2,048) | 251 GiB ran it: 245.4 GB of experts in RAM and 60.8 GB paged from NVMe at that context. No run on a smaller host is recorded | 336.04 GB (13 shards) |
| Clef-Flash | 12 GB covers every quantization (the files run 4.80–9.68 GB) | any | 4.8–9.7 GB; a `qwen35`-layout file adds the release's head (243 MB, fetched) |
| lev `Q4_K_M` | 6.12 GB at its default 16,384 context (the server's fit line) | any | 3.0 GB |
| Nemotron 3.5 Decision 8B `NVFP4` | 11,096 MiB at its default 131,072 context, 7,008 MiB at `--ctx-size 16384` (nvidia-smi, RTX 5090) | any | 7.1 GB |
| Qwen3.6-35B `Q4_K_M` | 24 GB whole, or 12–16 GB split (automatic) | 32 GB whole; about 10 GB free beside a small card | 21.2 GB |
| Ornith-1.5-35B `Q4_K_M` | 24 GB whole, or 12–16 GB split (automatic) | 32 GB whole; about 10 GB free beside a small card | 21.7 GB |
| Ornith-1.5-122B `Q4_K_M` | one 48 GB card (RTX A6000: the dense trunk and 6,623 of the 12,288 routed experts at the default 262,144 context, 7,737 at ctx 8,192); a 24 GB card alone was not tried | the routed experts the card does not hold: 5,665 at the default context, a host need of 36.6 GB (32.4 GB of expert cache, 4.3 GB of checkpoint pins; `--plan --place a`). With an RTX 3090 as the expert tier (`--place bp`) the 3090 holds 4,112, the host 1,553 and the need is 13.3 GB | 75.8 GB (one file) |
| Sage-A1.5 `Q4_K_M` | 24 GB whole, or 12–16 GB split (automatic) | 32 GB whole; about 10 GB free beside a small card | 21.7 GB, plus the 0.90 GB `mmproj` |
| Qwen3-30B `Q4_K_M` | 24 GB whole, or 12–16 GB split (automatic) | 32 GB whole; about 8 GB free beside a small card | 18.6 GB |
| Qwen3.8-Flash-Next | 24 GB recommended (the expert share sizes to the card's free bytes); a 96 GB card holds every routed expert at a 4k context, and a second card adds none | 128 GB beside a 24 or 48 GB card, 64 GB beside a 96 GB card (about 101, 75 and 34 GB free, plus adaptive residency's pool where the host has it) | 111.3 GB, plus the 2.8 GB MTP draft |
| GLM-5.4 `IQ2_XXS`/`Q3_K` (our GGUF) | one RTX 5090: the trunk and about 1,500 of the 19,200 routed experts on the card at the start, whatever the context (1,518 at 4,096 and 1,509 at 262,144 by the server's `--plan` on the file); with `--ctx-size` unset it serves 262,144, and a conversation that grows takes experts' room: at least 1,284 are left at 65,536 positions, 1,059 at 131,072 and 684 at 262,144 [derived] | every routed expert, 228.4 GB at any context: the default residency keeps the card's in RAM too, to trade them as the text changes. With `BLOOMERY_RESIDENCY=off`, only those the card does not hold: 209.5 GB at a context of 4,096, 214.4 GB at 131,072 and 219.3 GB at 262,144. 251 GiB ran it with nothing paged; no run on a smaller host is recorded | 240 GB (6 shards) |
| GLM-5.3-Flash | 24 GB recommended | 256 GB to hold every routed expert; less pages the rest from NVMe | 199.7 GB |
| MiMo-V2.6-Flash | the dense layers, attention and KV cache, plus the routed experts the card has room for (the plan sizes the share to the card) | the routed experts the card does not hold; with none on the card, about 161 GB (the 0.2.10 figure) | the file on the repo page |
| DeepSeek-V4.1-Flash | 24 GB recommended | 256 GB to hold every routed expert; less pages the rest from NVMe | 347.4 GB (a source build can add a 155.7 GB r8 sidecar; the release does not use one) |
| MiniMax-M3.1-Flash (NVFP4 folder) | RTX A6000 + RTX 3090 at `bp`, ctx 16,384: 1,063 routed experts on the A6000 and 726 on the 3090 tier, beside the dense layers, attention and KV cache | the routed experts neither card holds (5,507 on that plan) | 250.1 GB (48 shards) |
| Muse Spark Open 816B-A42B `UD-IQ2_XXS` | RTX A6000 + RTX 3090 at `bp`, ctx 16,384: 1,900 routed experts on the A6000 plus the 3090 tier, beside the dense layers, attention and KV cache | the routed experts neither card holds (12,209 on that plan) | 210.1 GiB (six shards) |
| MiniMax-M3 `UD-IQ4_XS` | the dense layers, the attention and the KV cache, plus the routed experts the card has room for (662 of them on the RTX A6000 plan at ctx 131,072) | the routed experts the card does not hold (6,634 of them on that plan) | 208.5 GB (six shards) |
| Raon-1-mini-preview `Q4_K_M` | whole on one card (measured on a 24 GB RTX 3090) | any | 19.7 GB (one file) |
| Solar-Open2-250B `Q4_K_M` | one card, plus an expert tier card under `--place bp` | the routed experts the card does not hold | 151.8 GB (four shards) |
| K-EXAONE-2.0-750B-A37B `IQ2_XXS` | one 48 GB card (RTX A6000: the dense trunk and 2,319 of the 19,456 routed experts at ctx 8,192, 771 at the default 262,144); a 24 GB card was not tried | 256 GB (the load reads about 263 GB through the page cache, 233 GB of it the host's experts) | 280.2 GB (29 shards) |

Ornith-1.5-35B's `Q4_K_M` plans the same weight bytes as Qwen3.6-35B's (21,311,258,624 B at the allocator's granules, `--plan` on both files), so its GPU and host RAM cells are Qwen3.6's; the 0.55 GB its file holds beyond is the next-token layer, which the load does not read.
Ornith-1.5-122B's `Q4_K_M` is the same architecture at larger shapes (hidden 3,072, 48 layers of 256 experts of width 1,024, 64 delta-net value heads), so it passes the plan's shape checks the 35B's 512-wide experts did: the card's kernels take the expert width from the file, and a residual row wider than 2,048 takes the router norm as its own node. Its plan counts come from `bloomery-serve -m <file> --place a --plan` and `--place bp --plan` (`BLOOMERY_CARD=a6000` and `both` on the maintainer's box). It answered an English and a Korean chat on the A6000 at ctx 8,192; no speed was measured. The next-token layer its file holds is not read, so MTP and its draft are not run.
DeepSeek-V4.1-Flash-1017's Unsloth Dynamic V3.1 files (`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`) open as the V4.1-Flash architecture. `UD-IQ3_XXS`, `UD-IQ3_S` and `UD-Q4_K_XL` hold Q8_0 attention with BF16 compressor and indexer projections and F32 hyper-connection fns, all formats the prompt batch reads (the step's own launchers, a chunk a launch), so their prompt runs by batch. The other variants hold an `attn_output_a` block diagonal no card kernel reads yet, Q6_K in some layers of `UD-IQ2_XXS`, `UD-Q2_K_XL` and the `UD-IQ1_*` files and BF16 in `UD-Q3_K_XL` and `UD-Q8_K_XL` (from the files' headers), so the step refuses them by name (read from the code; these files were not run). The MXFP8 engram sidecar's type id 43, which upstream ggml gives F8_E4M3, is read by each tensor's byte extent and refused by name when it cannot tell. `UD-IQ3_XXS` served one English and one Korean request at `--place a` on the RTX A6000 at ctx 8,192. Speed at `--place a` on the RTX A6000 (`just depth-gpu-ds41`, three interleaved rounds against the 1017 `Q3_K_M` in one lease, default levers, prompt by batch): `UD-IQ3_XXS` pp 83.5 tok/s @ P = 512 and 121.7 @ P = 4096, decode 28.3 tok/s @ depth 512 and 27.5 @ depth 4096; the `Q3_K_M` pp 212.8 and 414.1, decode 45.6 and 36.9. Its prompt's host expert union takes 3.1 to 3.3 times the `Q3_K_M`'s and its card enqueue about 4 times at P = 4096 (the prefill stats), so its routed experts' types, not its bytes, set its rate. Its routed experts are not one type (its shards' headers): `ffn_down_exps` MXFP4 in 30 of 40 layers, Q3_K in 6, IQ3_S in 4; `ffn_gate_exps`/`ffn_up_exps` IQ3_XXS in 14, Q3_K in 11, IQ2_S in 10, IQ2_XXS in 3, IQ2_XS in 2; which of those types takes the time is not yet measured. Loss on wikitext-2 (ctx 2,048 × 4 chunks, 4,092 scored positions, the engine's own step as `ppl_ds41` walks it at `--place a` on the RTX A6000, `just ds41-kld`), against `UD-Q4_K_XL` (PPL 1.8365): `UD-IQ3_XXS` KLD 0.0472 ± 0.0025, same top 94.8 %, PPL 1.9121; the 1017 `Q3_K_M` KLD 0.2594 ± 0.0121, same top 87.9 %, PPL 2.2950. The same walk on the `Q3_K_M` against ik's base of that file reads KLD 0.0127 ± 0.0013, same top 97.2 %.

Qwen3.8-Flash-Next's Unsloth Dynamic V3.1 low-bit files (`UD-IQ2_XS` and the other `UD-IQ*`, `UD-Q2_*` variants of the repo since 2026-11-06) carry an IQ4_XS `token_embd` and Q2_0 routed downs; the card runs both (`embed_rows_iq4xs`, `q2_0_gemv_sel32` and `gemm_q2_0`). A Q5_0 routed down has no card kernel yet, so its layer's experts stay on the host (one layer of `UD-IQ2_XS`; the plan names it). `UD-IQ2_XS` was planned at `a` and `bp` and served one English and one Korean request on the RTX A6000 at ctx 8,192; its speed has not been measured.
Sage-A1.5's `Q4_K_M` plans the same weight bytes as Qwen3.6-35B's too (21,311,258,624 B, `--plan` on both files). It passes the `qwen3` serve gate, and it answers with thinking on and off, calls tools on `/v1/chat/completions` and reads an image through its `mmproj`. `BLOOMERY_DRAFT=mtp` drafts its next-token layer on a whole-card load of one sequence; a media load, a placed load and `--parallel` above 1 refuse it by name.
`nvidia/Qwen3.8-27B-NVFP4` opens as a checkpoint folder: NVFP4 feed-forward blocks and head, FP8 attention and gated-delta projections. On a GPU with FP8 units (RTX 50 series, DGX Spark) the projections keep their FP8 values and a prompt's products run on those units; any other GPU reads them as Q8_0, quantized at load. On one RTX 5090 (driver 615.71.09, 600 W, `--ctx-size 40000`) the FP8 projections against the same folder's read as Q8_0: a prompt of 3,914 tokens in 531 ms against 689 ms, one of 16,088 in 2.40 s against 3.05 s, decode at 74.0 against 73.2 tok/s, and 25,632 MiB of card memory against 25,880 MiB. Its next-token layer (`mtp.*`) is not read.

**ISTA-DASLab's GSQ-RCO builds** of three more models open from the published files, by `-m`, with nothing converted. What
follows is read from the files' headers. The Qwen4-35B-A3B ones have been served on an RTX 5090; the Hy4.1-Flash and
Inkling 2 Mini ones have not been run on a card.

- **Qwen4-35B-A3B** (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`). A build is file 1 of 2, and every build shares file 2, the
  n-gram table in the repository's `ngram/` folder (BF16, 40.96 GB, or Q8_0, 21.76 GB). Link the table beside the build
  as `<build>-00002-of-00002.gguf`, as the repository's page does for llama.cpp. The MTP layer in the file drafts by
  default. `IQ2_S` and `Q3_K_XXS` carry a Q5_K `output`: their draft scores the whole vocabulary, as
  [`serving.md`](serving.md#4-speculative-decoding) says.
- **Hy4.1-Flash** (`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`). The n-gram table is a file of its own,
  `Hy4.1-flash-Engram-BF16.gguf`: download it beside the build, or name it with `--ple`
  ([`serving.md`](serving.md#1-start-a-server)).
- **Inkling 2 Mini** (`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`). The files have the form llama.cpp's main branch writes
  (`inkling2_loop`), where unsloth's have an earlier one (`inkling2`). Both are the same model on the same seat.

**The NVMe expert tier** (Qwen3.8, GLM-5.3, V4.1, MiniMax-M3, Muse Spark, Solar-Open2, Flint, GLM-5.4, Ling-3.3-flash, Amazon Ergo and the Nemotron-H MoE models): when the host RAM cannot hold the experts the plan leaves on the
host, the plan pages the overflow through a RAM arena filled from the model file on NVMe (Amazon Ergo's mixed file on our workstation has no arena and pages its id tail through the file mapping). The tokens equal the
all-RAM load's where the host computes the arena's experts; where GLM-5.3's card computes them at decode, they can
part from it ([Serving](serving.md)). The plan line and the
`nvtier` record name the arena and the paged bytes. The limits of a paged load are in [Serving](serving.md#54-when-the-host-cannot-hold-the-experts-either).

Qwen3.8's 28.8 GB PLE table is read from host RAM whatever the cards, so no number of cards holds the whole
file. Its rows decode on the card as IQ4_NL, Q8_0, Q5_1 or BF16, or as bloomery's F8 or NVFP4 rows at the
table's scale (`crates/gpu/src/rows.rs`); the plan sizes it by the tensor's own bytes, so a Q8_0 or BF16 table
takes its type's room on the host or, past it, the NVMe tier. Qwen3.8's `UD-Q3_K_XL` (90.0 GB) runs: its IQ3_XXS,
IQ4_XS and IQ4_NL expert stacks are on the card, and the README's status rows name the types still not loaded.

**Quant types.** A card runs a routed expert stack of Q4_K, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q1_0, Q2_K, Q3_K and Q2_0 (a gate·up and a down), and the down of a Q5_0, Q5_1
or IQ4_NL stack. A layer with a stack in none of these runs its experts on the host. The types with no card kernel and no
host matmul are Q4_0, Q4_1, Q8_1, Q8_K, TQ1_0 and TQ2_0. A dense weight of Muse Glimmer (an attention projection, a
block's gate, up or down) may be of a type of its own, tensor by tensor: Q2_K to Q6_K, Q8_0, Q2_0, BF16, NVFP4, or IQ1_S,
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS. Its output head may be Q3_K to Q6_K, Q8_0, IQ3_S, IQ4_XS or
NVFP4, and its token embedding any of the head's types, IQ1_M, IQ2_S, IQ4_NL or BF16. Those are the types of
ISTA-DASLab's [`GSQ-RCO`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) files; what reading
a prompt of two of them through NVFP4 costs is in [`serving.md`](serving.md). Qwen3.8-27B takes the same low-bit types in every attention, gated-delta and feed-forward weight,
with BF16 β and α, an IQ1_M or IQ2_S token embedding and an IQ4_XS or Q4_K head. Qwen3.8-Flash-Next takes them in its
dense weights and its shared expert, whose Q2_0, Q4_0, Q5_0 or IQ4_NL down loads as Q8_0 planes of the same values.
Those are the types of the `GSQ-RCO` files
of the two models. A prompt of the Qwen3.8-27B ones is read through NVFP4 by default, what that costs is in
[`serving.md`](serving.md) too. GLM-5.3's token embedding may be q4_K, q5_K or q6_K. On GLM-5.3 a
layer whose down is Q6_K runs its experts on the card beside a card gate and up.

**Recommended** (the configuration the maintainers' numbers in the README ran on): a 32-core AVX2 CPU with 8 DDR4
channels, 256 GB of RAM and one RTX 5090 32 GB (the 0.3.15 table; through 0.3.14 an RTX A6000 48 GB with an RTX 3090 24 GB
beside it for `--place bp`, in [`numbers.md`](numbers.md)). Cards are found by device, not by name; a list word such as
`0+1` names cards by CUDA index (`CUDA_DEVICE_ORDER=PCI_BUS_ID` matches `nvidia-smi`'s numbering; the qwen38 seat takes
`a`, `gate` or `bp` only).

A DGX Spark (GB10, aarch64) installs the release's GB10 archive (`sm_121a`), and the plan treats its unified memory
as one pool. Serving on a Spark, Qwen3.8's checkpoint folders and the memory each start takes:
[`dgx-spark.md`](dgx-spark.md). Building and porting work: [`contrib/dgx-spark.md`](contrib/dgx-spark.md).

The machines that have run it are in the README's [Hardware](../README.md#hardware) section; an RTX 3060 12 GB under
WSL2 ran Clef-Flash, its download and its cache. Other cards and drivers are untested: please open an issue with
`--version` and the error text. Costs per part: [`HARDWARE.md`](HARDWARE.md).

### One 32 GB card (RTX 5090)

This is what the unset placement (`--place a`) does on one RTX 5090 with one slot. A figure marked [derived] is not a
measurement: it comes from the placement planner run on a Mac for the card's free bytes, or from one V4.1 plan line
printed on the maintainer's RTX 5090 (ctx 16,384). `bloomery-serve --recommend --json` names the file the model pick
takes on your machine, and `-m <file> --place a --plan` prints that file's plan. The maintainer's measured RTX 5090 speeds
are in the README's status table, and a contributor's in
[`numbers.md`](numbers.md#rtx-5090-qwen36-35b-a3b-with-its-mtp-draft-by-juliankang4) and the same section.

| Model | Where it runs | Host RAM |
|---|---|---|
| Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Sage-A1.5, Qwen3-30B-A3B (`Q4_K_M`), Raon-1-mini, Nemotron 3.5 Bolt, Nemotron 3 Nano 4B, Clef-Flash, lev | Whole on the card, as on a 24 GB card [derived: each runs whole on 24 GB or less, in the table above]. | As in the table above. |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` (111.3 GB) | The card holds the dense layers and part of the routed experts, the host the rest; the MTP draft takes part of the card's room [derived at the K/V floor of 8,192 positions]. | A room of about 86 GB keeps the 28.8 GB PLE table in host RAM; a smaller room moves it to the NVMe tier and the need falls to about 58 GB [derived]. Neither counts the host K/V pages a long sequence spills: 6.6 GB for one sequence of 262,144 positions [derived]. |
| Qwen3.8-Flash-Next `UD-Q3_K_XL` (90.0 GB) | As `UD-Q4_K_XL`, with more experts on the card [derived]. | A room of about 65 GB keeps the table in host RAM; a smaller room moves it to the NVMe tier and the need falls to about 37 GB [derived]. |
| DeepSeek-V4.1-Flash `bq3km` (347.4 GB) | At ctx 16,384 the card holds about 26.6 GB of the 258.8 GB of the 15,360 routed experts, and the host leg is about 232 GB [derived from the plan line]. Each position of context adds 40,960 bytes of host shadow per slot [derived]. | By room, in the next table. |
| GLM-5.3-Flash, MiniMax-M3, Muse Spark Open, Solar-Open2 | The card holds the dense layers, the attention, the KV cache and as many routed experts as fit; the host holds the rest, and the NVMe tier pages what the host's room cannot hold ([Serving](serving.md#54-when-the-host-cannot-hold-the-experts-either)). | No figure for 32 GB: `--plan` on the file gives it. |
| GLM-5.4 `IQ2_XXS`/`Q3_K` (240 GB, our GGUF) | The same split: the card holds 1,509 of the 19,200 routed experts at the start, a layer of the loop about twice the share of one outside it, and at least 684 once a conversation fills 262,144 positions [derived]. | 228.4 GB of experts in RAM at any context with the default residency, which keeps the card's there too; with `BLOOMERY_RESIDENCY=off`, 209.5 GB at a context of 4,096 and 219.3 GB at 262,144. Nothing paged on the 251 GiB workstation. A host with less room for them serves a smaller context by default (53,248 positions with 222 GB, 81,920 with 214 GB, by `--plan`); `--ctx-size 262144` still asks for the whole. No run on a smaller host. |
| MiMo-V2.6-Flash, MiniMax-M3.1-Flash | The same split, with no NVMe tier: a room that cannot hold the host leg is refused by name. | No figure for 32 GB: `--plan` on the file gives it. |
| Amazon Ergo mixed (336.04 GB, our GGUF) | `bloomery-serve --model ergo` at `--ctx 32768` (its one real-file run): the card holds the trunk and 317 of the 16,128 routed experts (4.42 GB); the host tier serves the other 15,811: 245.4 GB in RAM and 60.8 GB of the id tail paged from NVMe through the file mapping. `generate_ergo --plan --room read` at a context of 2,048 puts 474 on the card (6.62 GB; 243.0 GB in RAM, 60.96 GB paged; 443 at `--ctx 8192`). | 251 GiB on the workstation the plans were read on; no figure for a smaller host. |

The room is the host's `MemAvailable` less 512 MiB, at most 263.4 GB. A host of 64, 96, 128, 192 and 256 GiB reads a
room of about 60, 94, 128, 195 and 263 GB [assumed: `MemAvailable` is about 98 % of the RAM less 6.7 GB; read `free -b`
for yours]. V4.1 `bq3km` at ctx 16,384 [derived]:

| Host RAM | Room (GB) | Host leg held in RAM (GB) | Read from the drive (GB) |
|---|---|---|---|
| 256 GiB and up | 263 | 232 | 0 |
| 192 GiB | 195 | 177 | 55 |
| 128 GiB | 128 | 110 | 122 |
| 96 GiB | 94 | about 6, plus an arena of about 70 | about 226 |
| 64 GiB | 60 | about 6, plus an arena of about 36 | about 226 |

From a room of about 116 GB (half the host leg) to about 238 GB the plan pages about 250 GB less the room through the
file mapping. Below 116 GB it switches to the RAM arena, which caches the drive's reads, so decode runs at the drive's
pace on every expert the arena misses. A V4.1 start under about 24 GB of room is refused by name [derived]. The rows of
Kimi K3, Kimi K3.1 Pro, K-EXAONE-2.0 and DeepSeek-V2-Lite-Chat have no 32 GB figure.

#### DeepSeek-V4.1-Flash by host RAM

ISTA-DASLab's `GSQ-RCO IQ1_M` is 121 GB in five shards, and one Engram file of 110.6 GB (`IQ4_NL`) serves every build of
the repo. Its routed experts are 80 GB of IQ1_S, 22 GB of IQ2_XXS, 6 GB each of IQ1_M and IQ2_S and 1 GB of IQ2_XS, so a
host of 128 GB keeps in RAM what a `Q3_K_M` pages from the drive:

| Host RAM | File | Decode | An 8,302-token prompt |
|---|---|---|---|
| 252 GB | our `Q3_K_M` of the 1214 checkpoint | 70 tok/s | 1,270 tok/s |
| 252 GB | `GSQ-RCO IQ1_M` | 67 tok/s | 649 tok/s |
| limited to 118 GB | our `Q3_K_M` of the 1214 checkpoint | 23 to 43 tok/s, its experts paged from NVMe | 214 tok/s |
| limited to 118 GB | `GSQ-RCO IQ1_M` | 67 tok/s | 642 tok/s |

Measured on one RTX 5090 with a Threadripper PRO 5975WX and a build of 0.4.22, `--ctx-size 32768`, one slot; decode is the
mean over prose, code, Korean and the long prompt, or the range of their means. The limit is a memory cgroup on that
machine: a PC with 128 GB in two memory channels reads its experts more slowly.

The smaller file knows less. The same 1,034 questions to both files, thinking off, temperature 0:

| | KMMLU (450) | MMLU-Pro (420) | HumanEval (164) | HumanEval+ (164) |
|---|---|---|---|---|
| our `Q3_K_M` | 74.7 % | 75.0 % | 96.3 % | 92.1 % |
| `GSQ-RCO IQ1_M` | 70.2 % | 68.3 % | 96.3 % | 90.9 % |

On the 870 knowledge questions, 95 were right with the `Q3_K_M` alone and 47 with the `IQ1_M` alone; the code scores do not
tell the two apart. With RAM for every expert take the `Q3_K_M`. With 128 GB take the `IQ1_M`, for code above all.

The Engram tables are not in the host RAM a plan counts. The plan places them on the drive and sets 4 GiB of host RAM
aside for the rows in use, for a table a site and for one file of both alike.
