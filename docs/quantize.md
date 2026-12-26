# bloomery-quantize

`bloomery-quantize` is the quantizer: it writes the final quantized GGUF set from the source set in one pass, with no
intermediate set. The routed-expert stacks become IQ1_S or IQ2_XXS on the card (or the host's cores) or IQ3_XXS on the
host's cores alone (`--cpu`; a run on the card refuses it by name), every other tensor the type `llama-quantize` gives
it by the host's K-quant rules (Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, and the F32/F16 copies), and the metadata, the tensor
order, the alignment and the shard layout are the ones `llama-quantize` writes. The output is byte-identical to
`llama-quantize`'s for the same input, importance matrix, rules and options. `llama-quantize` stays as the oracle: the
labs compare against it ("How its bytes are proved"; no gate does).

It is in the Linux archives only. It links the CUDA backend, and cargo refuses to build it without the `gpu` feature,
so the Mac archive has no binary of it (`--cpu` included).

## Scope

The architectures are `kimi-k3`, `exaone-moe`, `deepseek41`, `ernie5_5`, `qwen4exp`, `ergo`, `hy_v4_flash`, `glm_loop`
and `bailingmoe3`; the file types are Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ2_XXS and IQ1_S. Any other architecture,
type, or a type resolution that lands on a type not ported (Q2_K, ...) is refused by name before anything is written.
IQ3_XXS is a rule type only, and needs an importance matrix. Q3_K is also a rule type: `--tensor-type-file` rules,
`--output-tensor-type` or `--token-embedding-type` may name it (ggml's `quantize_row_q3_K_ref` without an importance
matrix, `_impl` with one). A rule may also name a type the quantizer copies and does not write (F16, BF16, MXFP4,
FP8_B128, IQ4_NL): a tensor already in it is copied, any other is refused by name (the ERNIE 5.5 and Qwen4 sections,
below).

Q3_K_M is `llama_tensor_get_type_impl`'s Q3_K_M branches, and a rules file is not needed to reach them: the first two
`attn_v`-like tensors Q5_K and the rest Q4_K (Q8_0 at eight experts), `attn_output` Q4_K (Q5_K at eight experts),
`ffn_down` Q5_K for the first `n_layer / 16` blocks and Q4_K after, `output` Q6_K, every other quantizable tensor Q3_K.
`tests/resolve.rs` holds the branches, written from the same source. `lab-quantize-plan` and `lab-quantize-e2e` hold them
to llama-quantize's own plan and bytes on the K3 fixture (`general.file_type` 12 included), which has eight experts and
four blocks, so they reach the eight-expert branches (labs: they need the K3.1 quantization tree, see "How its bytes are
proved"). On a DeepSeek-V4.1 source the file type alone
types the tensors the way the `Q3_K_M` file has them (the routed and shared `ffn_down` of blocks 0 and 1 Q5_K and the
other blocks' Q4_K; the grouped `attn_output_a` and `attn_output_b` are not ggml's `attn_output` category and stay
Q3_K); a rules file only changes what the file type does not say.

    bloomery-quantize IN-00001-of-N.gguf OUT/prefix Q4_K_M --imatrix m.imatrix.gguf --tensor-type-file rules.txt \
        --output-tensor-type q6_k --token-embedding-type q4_k --keep-split --allow-requantize

## Usage

    bloomery-quantize [options] <in first shard> <out> <ftype> [nthreads]
    bloomery-quantize [options] --hf DIR <out> <ftype> [nthreads]

    --hf DIR                  the input is the Hugging Face checkpoint folder DIR, read as `prepare` reads it
                              (`model_hf::quantize_source`), and quantized without writing that GGUF set first; exactly
                              one of `<in first shard>` and `--hf`. Needs a build with the `hf` feature
    --hf-arch WORD / --hf-drop GLOB / --hf-shard-gib N   with `--hf`: `prepare`'s `--arch`, `--drop` (repeatable) and
                              `--shard-gib` (48), so the folder's tensors, header and shards are those of the split
                              `prepare` would write; `--keep-split` writes one output shard per such shard
    --imatrix FILE            the importance matrix
    --tensor-type-file FILE   llama-quantize's rules file
    --output-tensor-type T / --token-embedding-type T   the flag types, as llama-quantize's
    --allow-requantize        as llama-quantize's
    --keep-split              the output has the input's number of shards (`<out>-0000K-of-0000N.gguf`)
    --resume                  with `--keep-split`: a whole output shard an earlier run of this same plan wrote is kept
                              (not read, not quantized again), a stale `.partial` is removed and written again, and a
                              whole file that is not this plan's shard refuses the run by name
    --shards A-B              with `--keep-split`: write only the output shards A to B (1-based, inclusive; `N` alone is one
                              shard). The plan is the whole set's, so each shard is byte for byte the one a full run writes;
                              the others are neither read, written nor checked ("Splitting a write across two machines")
    --plan                    every tensor's source and target type, bytes in and out, the fate, the derived wall and
                              the room (per output shard, a header line for each); writes nothing
    --llama-plan TSV          llama-quantize's own `--dry-run` plan, cross-checked tensor for tensor
    --check N                 N rows of every IQ tensor through the host rule too; stops by name on the first byte
    --cpu                     the IQ rule on all cores; no card
    --card N                  the card, by CUDA ordinal
    --batch N                 experts per card call

`nthreads` is accepted for llama-quantize's command line and ignored: the host rules run on the resident pool.
`--help` and `--version` print the usage and `bloomery-quantize <version> (commit <hash>)`.

With `--hf` the bytes are the ones the `prepare` split would have given (`just gate-quantize-hf`: the header and the
output's sha256 per shard equal on a toy K3.1 folder and on a 2-layer cut of the real one). A folder with a shard its
index names missing, a `weight_scale` with no `weight`, or an E8M0 scale byte of 255 is refused by name before any
output remains. A folder `fixture cut` wrote carries its `bloomery.fixture.*` metadata into the GGUF's keys, as the
fixture readers take their types (the version a u32, the card budget a u64), so the fixture tier opens a cut's GGUF as
the fixture it is; a folder with no such keys writes none (`just gate-ernie55-quant`).

**The publisher's sampling defaults.** With `--hf` the temperature, `top_k` and `top_p` of the folder's
`generation_config.json` go into the first shard's `general.sampling.temp`, `.top_k` and `.top_p`, llama.cpp's names, and a
server starts every request from them. A file that says `do_sample: false`, and a folder without one, give none. Keys the
file does not carry are added to it afterwards, without another quantization, by

    tools/gguf-shards.py --edit --set general.sampling.temp=f32:1.0 --set general.sampling.top_k=i32:20 \
      --set general.sampling.top_p=f32:0.95 OUT-00001-of-00012.gguf

It writes the first shard again, the tensors' bytes as they are, and gives it its name when it is whole, so the disk needs
that shard's size free. The other shards are not touched. After it `--resume` no longer takes the shard for its own, a
published sha256 of it is another, and a server's cache files name the header they were made from and are refused.

`--resume` continues an interrupted run of the same plan. The plan is a pure function of the inputs and the command
line, so a shard an earlier run finished is exactly the shard this run would write, and before any tensor is read every
planned output shard is classified: an absent file is written, a stale `<name>.partial` is removed (the log names it)
and written, and a whole file is kept when its length equals the plan's and its header — every metadata pair and every
tensor's name, dims, type and offset, the bytes this plan's writer would write — equals it, a comparison that reads no
tensor data. A whole file that differs in any of that refuses the run naming the path and the first field that differs,
and removes nothing. A kept shard costs no read and no quantization; the shard line says `kept`, the bytes-done,
elapsed and time-left of the shard line run at the mean rate of the shards this run writes, and the summary line says
how many were kept. A failure under `--resume` removes only the `.partial` it was writing: the whole shards this run
finished and the ones it kept stay, so the next `--resume` goes on (the room check counts only what is left to write).
Without `--resume` any existing output, a stale `.partial` included, is refused and a failed run removes what it made.

Exit: 0 done; 1 a refusal, named; 64 a usage error (an `--shards` range past the plan's last shard included); 66 a
missing input file.

## Splitting a write across two machines

`--shards A-B` writes a range of the output shards, so two machines write the two halves of one set, each from its own
copy of the input, and the halves go into one directory afterwards. Both run the same command line (the same input,
imatrix, rules and flags, which is what makes the plan the same) and differ in the range and the output directory:

    bloomery-quantize --hf DIR /out-a/q Q3_K_M … --keep-split --shards 1-5     # machine A
    bloomery-quantize --hf DIR /out-b/q Q3_K_M … --keep-split --shards 6-10    # machine B
    cp /out-b/q-000*.gguf /out-a/                                              # the set, whole

The plan is computed whole on each machine (the same shard count, names and headers), and only the range's shards are
written: a shard written under `--shards` is the same bytes as that shard of a full run (the tests compare them,
`tests/resume.rs`), the tensors of the other shards are not read, an existing file or stale `.partial` of another shard
is not looked at, `--resume` classifies only the range, the room check counts only the range, and the summary line names
it (`2 shard(s) written, 0 kept (shards 6-10 of 10)`). A range past the plan's last shard is a usage error (64) naming
the shard count, and `--shards` without `--keep-split`, or beside `--fit` or `--fit-ladder`, is refused by name.
`--plan` with `--shards` prints the range's tensors, bytes and room, and with `--keep-split` a header line a shard
(`shard 3/10: 131 tensors, 33.21 GB: <path>`) to cut the set where the halves balance: a shard is not the same cost
throughout, as the Engram tables of a DeepSeek-V4.1 are a shard each. A `--resume` run over the joined directory, with
no `--shards`, keeps every whole shard and writes none.

With `--hf` only the input files the range's tensors live in (a source and its scale companions) are opened, so a
machine that holds only those files writes its range, where a full run opens the whole folder at its first read. The
index names every file, and the plan is made before the range is known: a folder missing a file plans only for a map
that derives the tensors of a folder from its config (`FolderMap::stored`: `kimi-k3`, `exaone-moe`, `ergo`,
`hy_v4_flash`, `glm_loop`, `bailingmoe3`; any other map, `deepseek41` included, needs the headers of every file, which a
download's placeholder of the right length gives), and a missing file the range's tensors live in is refused by its path
before anything is written. A GGUF input set (the first shard on the command line) is opened whole, every shard: the
plan reads every header.

## The type rules

`--tensor-type-file` is llama-quantize's file: whitespace-separated `regex=type` tokens. The first rule whose regex
matches the lowercased tensor name wins. The matcher here is a subset of ECMAScript regex (literals, escaped
punctuation, `.`, `[...]`, `\d \w \s`, groups with `|`, `* + ?`, `^ $`); a pattern outside it is refused by name, not
guessed at. Only `*_exps.weight` stacks of three or more dimensions are quantized here. With `--llama-plan` a tensor
the rules and llama-quantize type differently is a refusal in either direction.

The port writes no fallback type. llama-quantize's `convert_incompatible_tensor` swaps a type whose block does not
divide a tensor's columns for another (Q4_K to Q5_0, Q5_K to Q5_1, Q6_K to Q8_0, the IQ and Q2/Q3 kinds to IQ4_NL); here
a tensor whose columns are not a multiple of 256 under a K-quant type needs a rule naming a type the port writes
(Q8_0), or the run is refused by name with the tensor. K3.1's `tight` map names `attn_k_b` and `ssm_f_b` Q8_0 by rule
(`gen_rules` in `tools/ref/k31-quant.sh`), so those two never reach a K-quant type.

## ERNIE 5.5 Flash Preview (`ernie5_5`)

The input is the checkpoint folder (`--hf`), never a GGUF: projections stored FP8 e4m3 with one f32 scale a 128 by 128
square (FP8_B128 in the GGUF: 128 values a block, each row's block taking its square's scale), MXFP4 routed experts,
BF16 embedding, head, routers and compressor matrices, F32 the rest (the norms, the mHC mixers' tables, the VHA head
mix). No rules file is needed: the rows keyed to `ernie5_5` keep as converted what the conversion names
(`tensor_allows_quantization`: the mHC mixers, the VHA head mix, the compressor's table, the indexer) and what the
reader holds in its stored type alone (the embedding, the head and the routers BF16, the routed stacks MXFP4, the
compressor's matrices as the folder load keeps them), and the file type types the FP8 projections. `DIR` is the
profile's `MODEL` (`tools/ref/models/ernie5_5.sh`), the released folder, whose lossless GGUF is the profile's
`GGUF_MODEL`; `just quantize` runs the same command through the card's gate lock.

| | the command (`--cpu`: nothing needs the card) | the FP8 128-block projections | the MXFP4 routed experts | BF16 and F32 |
|---|---|---|---|---|
| the default | `bloomery-quantize --hf DIR OUT Q8_0 --allow-requantize --cpu` | Q8_0: ggml's reference rule over the FP8 values the loader makes, each value within its derived band | MXFP4, byte for byte the blocks the loader makes of the stored planes | as stored |
| the lossless file | `bloomery-quantize --hf DIR OUT Q8_0 --tensor-type-file RULES --cpu`, RULES the one line `\.weight$=fp8_b128` | FP8_B128, the loader's blocks unchanged: every tensor of the GGUF byte for byte the folder loader's made tensor, nothing converted (no `--allow-requantize`: every tensor is a copy) | MXFP4, byte for byte | as stored |

Both files carry the experts as runs of the file where a folder's are made at load, which is what a hosted load opens:
`gate_ernie55_e2e`'s hosted arms (`--hosted-gguf`, the fixture tier's file the profile's `GGUF_MODEL`) open the lossless
one, the folder's own dense bytes. A cut folder's GGUF is a fixture file (above). `just gate-ernie55-quant` holds the
two rows on the fixture cut: the types under the folder's names and dims, the experts the loader's bytes and the OCP
MXFP4 decode of the stored planes, the Q8_0 blocks the reference rule's, the description reading either GGUF as the
folder, and the lossless file's every tensor the loader's. The released folder's set was written once, with
`--allow-requantize --keep-split --resume --cpu` (`--keep-split`: one output shard a shard of the split `--hf-shard-gib`
plans; the box's NVMe): 4 shards, 155.08 GB, 0 tensors converted, the tool's summary `done in 384 s`; a later run of the
same plan keeps every whole shard (`--resume`).

## DeepSeek-V4.1 (`deepseek41`)

The input is the original checkpoint folder (`--hf`; `model_type` `deepseek_v41`, `model_hf::arch::deepseek41::Ds41Map`,
the map `prepare` and the loader read it by): the routed experts MXFP4 beside their E8M0 scale planes, the dense
projections MXFP8 (F8_E4M3 with 32 by 32 E8M0 scales), the Engram tables MXFP8 row tables whose blocks hold their scales (a
tensor of the split like any other; a row table that reads a tensor scale beside it, NVFP4 or F8E4M3 rows, is still refused
by name), the routers and compressors BF16, the rest F32; the DSpark draft (`mtp.*`) and the vision tower are skipped by
reason. The names are the engine's: `blk.N.engram_embd.weight` and `blk.N.engram_wkv.weight` for the two Engram sites,
`blk.N.engram_q.weight` and `engram_k`; a rules file written for another GGUF's names (`per_layer_token_embd`,
`engram_kv`) matches none of them. `--plan` of the DeepSeek-V4.1-Flash-1214 folder with `Q3_K_M` and a rules file that
types the trunk (planned on the box 2026-12-14, headers only, no tensor read): 96,085 folder tensors make 1,046 of the
split in 10 output shards at `--hf-shard-gib` 48, 501.43 GB in and 347.11 GB out (the Engram tables Q3_K,
42.2 GB each, a shard each), the derived wall 2,923 s on the host.

**The r8 sidecar.** The V4.1 host tier serves a prompt's routed experts faster from a repacked copy of the gate and up
stacks beside the file (`model::r8file`; the server prints `r8=on (<path>)` when it finds one). Write it once after the
quantize, then check it against the source:

    bloomery-quantize r8 convert <first shard>
    bloomery-quantize r8 verify <first shard>
    bloomery-quantize r8 path <first shard>     # where it goes

On DeepSeek-V4.1-Flash-1214 Q3_K_M-engram-Q8_0 (2026-12-14, the box's `/models` NVMe): 80 tensors, 155.7 GB, convert
124 s and verify 42 s. Measured on one RTX 5090 with 0.4.7 at the serving defaults, a 17,416-id prompt prefilled at
489 ids/s without it and 543 and 563 ids/s with it (two runs); decode is the same within run-to-run noise.

## Qwen4 (`qwen4exp`)

No line of `llama-quant.cpp` keys to the architecture (upstream 7bcbc04, the tree the port's lines are from, names it in
`llama-arch.h` alone), so a set of it takes the arch-free checks and the standard logic: the router (`ffn_gate_inp`), its
shared gate, the GDN conv and the indexer projections stay as converted; `attn_qkv_gate` is attn_v-like;
`hc_ffn_down_inject` and `hc_ffn_up` are `ffn_down` and `ffn_up` as the expert stacks and the shared expert are;
`ssm_out`, `ssm_beta_alpha`, `hc_attn_*`, `output_hc_*`, `nextn.*` and the PLE key and value are OTHER. Every other
quantizable tensor takes the file type, so a tensor the file holds in another type stays only behind a rule naming that
type: the IQ4_NL embeddings and the per-layer table (`iq4_nl`), the BF16 and F16 tensors, the head, the expert stacks by
layer class. A rule naming IQ4_NL for a tensor of another type is refused by name (the port writes none).
`tests/resolve.rs` holds a set shaped like the file under its rules: a stored-type rule's tensor is `Copy`, the writer's
bytes are the input's, `--allow-requantize` beside the rule or not.

Qwen4-35B-A3B (the UD-Q4_K_XL file) holds the trunk's dense projections Q8_0, and Q6_K on them does not pass a model
file's quality check (top-1 agreement and mean KL against the file over the same teacher-forced ids: 68 prompts of 512
tokens, and 16 x 512 tokens of prose and code; `generate_metal --ids --logits-dump` and `tools/logits-kld.py`):

| Q6_K on | tensors | MB less a token | prompts | prose and code |
|---|---|---|---|---|
| every dense projection | 262 | 392.7 | 96.4 %, 0.0174 | 91.3 %, 0.0338 |
| `ssm_out`, `attn_output`, `hc_*`, `output_hc_*` | 202 | 164.2 | 96.7 %, 0.0168 | 91.2 %, 0.0341 |
| `attn_qkv_gate`, `attn_q`, `attn_k`, `attn_v` | 60 | 228.6 | 97.3 %, 0.0111 | 92.6 %, 0.0236 |

(the cells: top-1 agreement, mean KL(variant ‖ file) in nats.) So no Q6_K variant of the file is a Mac file.

The bytes come back as little speed. `generate_metal --ctx 8192 -n 64 --repeat 6` on an M4 Pro (development-loop
numbers, no lease; the runs after the first of a process, whose per-layer table rows are resident): the file decodes at
50.5 tok/s on a Korean prompt and 51.1 on an English one. The last row's Q6_K reads 52.2 (1 to 6 % over a round) and
51.3 (2 % under to 3 % over), the middle row's 0.4 to 2.1 % under the file (less to read, more time), and all three rows
together 1 % and 2 % over in one round. A 512-token prompt is within 1.1 % for each.

Whatever the rules say, two tensors stay Q8_0: the shared expert, which the Metal engine's expert kernels read in a
type of its own only as Q8_0 beside the stacks (`crates/metal/src/kernels/experts.rs`, `APART_GATE_UP` and
`APART_DOWN`: a Q6_K one is refused at the open), and `ssm_beta_alpha`, whose 64 columns are no whole K-quant block.
A variant is one command (the file type is Q8_0 because a rule types every tensor the file type would move; the first
rule that matches wins, so the holds come first), here the last row's rules, one a line:

    bloomery-quantize --allow-requantize --tensor-type-file RULES --keep-split \
        Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf PREFIX Q8_0

    ^blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15)\.ffn_(gate|up)_exps\.weight$=q4_k
    ^blk\.(1[6-9]|2[0-3])\.ffn_(gate|up)_exps\.weight$=q4_k
    ^blk\.(2[4-9]|3[0-9])\.ffn_(gate|up)_exps\.weight$=q5_k
    ^blk\.40\.ffn_(gate|up)_exps\.weight$=q5_k
    ^blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15)\.ffn_down_exps\.weight$=q5_k
    ^blk\.(1[6-9]|2[0-9]|3[0-9])\.ffn_down_exps\.weight$=q6_k
    ^blk\.40\.ffn_down_exps\.weight$=q5_k
    ^output\.weight$=q6_k
    ^token_embd\.weight$=iq4_nl
    ^per_layer_token_embd\.weight$=iq4_nl
    ^blk\.\d+\.ple_(key|value)\.weight$=bf16
    ^blk\.\d+\.ple_conv1d\.weight$=f16
    ^blk\.40\.(attn_(q|k|v|output)|ffn_(gate|up|down)_shexp|hc_(attn|ffn)_(down_inject|up)|nextn\.(eh_proj|hc_head_(down|up)))\.weight$=q5_k
    ^blk\.\d+\.attn_qkv_gate\.weight$=q6_k
    ^blk\.\d+\.attn_(q|k|v)\.weight$=q6_k
## Amazon Ergo (`ergo`)

The input is the checkpoint folder (`--hf`, `--hf-arch ergo` or none: the map has the one word), never a GGUF. The
output is the GGUF mainline llama.cpp's `ergo` architecture reads (`ggml-org/Ergo-GGUF`): the same keys and tensor names,
so the reference runs on our file. What the folder stores and what the file holds:

| checkpoint | GGUF | type |
|---|---|---|
| `layers.L.feed_forward.up_proj`, `down_proj` (one 3-D U8 plane a projection, E2M1 pairs `[experts, rows, in/2]`, beside `*_scale` E8M0 `[experts, rows, in/32]`) | `blk.L.ffn_up_exps.weight`, `ffn_down_exps.weight` | MXFP4: the checkpoint's codes and scale bytes, expert after expert (a block is its scale, then 16 code bytes: the nibbles move, no bit changes) |
| `attention.wqkv.weight`, `attention.wo.weight`, the dense block's `feed_forward.up.weight`, `down.weight`, `output.weight` (BF16) | `attn_qkv` (q, k, v rows fused as stored), `attn_output`, `ffn_up`, `ffn_down`, `output` | the file type (Q8_0), or BF16 by rule |
| `shared_up_proj`, `shared_down_proj` (BF16, stored `[in, out]`) | `ffn_up_shexp`, `ffn_down_shexp` (`[out, in]`) | the file type, the values transposed |
| `tok_embeddings.weight` (F32) | `token_embd.weight` | the file type |
| `gate_kernel` (BF16 `[in, out]`), `router_bias`, the norms, `expert_output_norm.scale`, `shared_expert_output_norm.scale`, `q_norm`, `k_norm` | `ffn_gate_inp` (F32, widened), `exp_probs_b.bias`, `*_norm.weight`, `ffn_post_exp_norm`, `ffn_post_shexp_norm`, `attn_q_norm`, `attn_k_norm` | F32 |
| `post_attention_norm.weight` with `post_attention_residual.scale` `w` (the same pair for the feed-forward branch) | `post_attention_norm.weight` = the norm times `σ(w)`, and `attn_resid_scale.weight` = `sqrt(1 + σ(w))·exp(−½·softplus(w))` (`post_ffw_norm`, `ffn_resid_scale`) | F32, the converter's fold |

The vocabulary is `tokenizer.model` as the converter writes it (a `llama`-type vocabulary with scores and no merges), held
to `tokenizer.json`'s ids. One key is ours beside the ggml-org file's: `tokenizer.ggml.eog_token_ids`, the folder's generation
stop ids (`generation_config.json`: `<eos>`, `<ctrl100>`). Without it serving's loader, which follows the reference's names,
also ends generation at the two pieces it names as an end, `<end_of_turn>` (107) and `</s>` (213), which the file types NORMAL
and the folder never stops at. The same names make serving's loader split a text on them; HF splits on them as plain added
tokens of `tokenizer.json`, so the guard (`served_as_hf`) accepts a token serving splits on past HF's special added tokens
only when `tokenizer.json` lists it as an added token, and refuses any other by name. A tensor the map does not know, a half residual pair, a plane of another expert count, a scale
byte that is E8M0's NaN, a config of another shape (`global_attention_scale` set, `moe_latent_size` not 0) and a vocabulary the
two files disagree on are each refused by name. A folder whose shards are not all there yet (a download) is planned from its
config's table of what it stores, `--plan` says which shard it rests on, and a write is refused until every shard is whole.

The bootstrap set keeps the experts lossless and takes the rest at Q8_0; RULES is the one line
`ffn_(up|down)_exps\.weight$=mxfp4`:

    bloomery-quantize --hf DIR --hf-arch ergo OUT Q8_0 --tensor-type-file RULES --cpu [--plan]

The released folder planned on the box (2026-12-05, headers only): 1,149 tensors, the ggml-org file's count, 600.45 GB at Q8_0
(126 MXFP4 stacks copied at 574.99 GB, 258 Q8_0 matrices at 24.39 GB, 765 F32 vectors at 1.07 GB). With the 258 matrices at
BF16, as the ggml-org file keeps them, the tensors are 621,962,984,448 B, which is 6,495,392 B short of that file's seven
shards (621,969,479,840 B): their headers.

`just cut-ergo` cuts the fixture (`tools/fixture-cuts/ergo.json`: layers 0 to 3, dense width 1,024, expert width 512, on
whole 32-value blocks of the codes and the scale plane, `/models/fixtures/ergo`), and `just gate-ergo-quant` holds the
rows below.

The 1.8 bpw set is written from that bootstrap GGUF, not from the folder (`tools/ref/ergo-quant.sh plan|quantize|verify`):
the routed stacks IQ1_S, with IQ2_XXS on the up stacks of layers 1 to 31 and the down stacks of layers 1 to 30
(`tools/quant-rules/ergo-1p8bpw.rules`, the first matching rule wins), every other tensor as the input holds it, with
`--allow-requantize --keep-split`. The importance matrix is the engine's own: `generate_ergo --gguf FILE --imatrix OUT --text
TEXT --ctx 2048 --chunks 6` steps the body over the text one id a step with the collector attached
(`bloomery_gpu_ergo::collect`: no routed expert on the card, every pick on the host tier; `--save-every K` writes the collection
after every K chunks and `--resume` continues it), and `tools/ref/ergo-imatrix-check.py` reads the result by itself. The host
tier reads the I-quant stacks (`qdot`'s IQ1_S and IQ2_XXS dots); the relu² card leg does not, so a layer of such stacks keeps
every expert on the host (`placement::accepts::ergo_leg_card`). `tools/ref/ergo-iq-fixture.sh` retypes the fixture cut's three
routed layers as the file's three (up, down) pairs (`tools/quant-rules/ergo-fixture-iq.rules`), the file the `iq_*` arms of
`just gate-gpu-ergo-e2e` open.

## GLM-5.4

Our file is published: [`midagedev/GLM-5.4-GGUF`](https://huggingface.co/midagedev/GLM-5.4-GGUF), 240 GB in 6 shards, for bloomery
0.4.16 or later and for llama.cpp's main branch from 2026-12-24. Nobody needs the steps below to run the model; they are how it was
made.

The per-head latent matrices (`attn_k_b`, `attn_v_b`) take Q8_0 under every file type. `attn_k_b`'s 192-value rows hold no 256-value
super-block, so Q8_0 is its one type; a rule may name Q4_K, Q5_K, Q6_K, IQ1_S or IQ2_XXS for `attn_v_b`. A rule that names a type the
body does not read is refused by name, with `--plan` too. `tools/quant-rules/glm54-q3k.rules` puts the routed stacks at Q3_K over the
Q4_K_M trunk. A Q3_K gate or up has no card launch, so a load of that file holds every routed expert on the host and the NVMe tier. A
file of IQ2_XXS gates and ups beside Q3_K downs has both, and the plan puts experts of it on the card:
`tools/quant-rules/glm54-iq2q3.rules` writes it, 245 GB with the next-token layer (`glm54-cut-iq2q3.rules` is that mix over the
fixture cut, whose next-token layer is block 6).

The importance matrix is the engine's own: `generate_glmloop --imatrix OUT --text TEXT --ctx 2048 --chunks 6`, with
`BLOOMERY_REF_MODEL` at the first shard, feeds the text to the body in units of up to 512 rows with the collector attached
(`bloomery_gpu_glmloop::collect`: no routed expert on the card; `--save-every K` and `--resume` as above). A layer of the loop is
walked twice a token and both visits feed its one entry, so its dense weights count two rows a token and its experts sixteen
picks; the indexer's weights run on a layer's first visit only and count one row a token. The down matrices of the shared and the
dense blocks have no entry: the step holds no f32 row of their input. The next-token layer has none either: the engine does not
run it, so a rules file that puts the routed stacks under two bits keeps that block's at Q3_K by a rule before it (a low-bit type
with no entry is refused).

With `DIR` the folder of [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (safetensors, 780 GB), three commands write
the mix; the first file (327 GB) is only what the matrix is collected over, and `--resume` continues a write that stopped.
`generate_glmloop` is built from source, with `--features glmloop`:

    bloomery-quantize --cpu --hf DIR --keep-split --tensor-type-file tools/quant-rules/glm54-q3k.rules OUT/Q3_K q4_k_m
    BLOOMERY_REF_MODEL=OUT/Q3_K-00001-of-00033.gguf generate_glmloop --imatrix M.gguf --text TEXT --ctx 2048 --chunks 4
    bloomery-quantize --cpu --hf DIR --imatrix M.gguf --keep-split \
      --tensor-type-file tools/quant-rules/glm54-iq2q3.rules OUT/IQ2_XXS-Q3_K q4_k_m

**The two forms.** `bloomery-quantize` writes the architecture word `glm_loop`; llama.cpp's converter writes `glm-loop`, and the
published file is in that form. The tensors are the same. What differs is the keys' prefix, the damp gates' names and type (F32 here,
BF16 there), the order of the values inside an index head, and the next-token layer, which llama.cpp's form leaves out. `fixture`,
built from source, writes a file of either form as the other; given again, a stopped run goes on after its last whole shard:

    fixture other-form OUT/IQ2_XXS-Q3_K-00001-of-00033.gguf OUT/GLM-5.4 --shard-bytes 41G
    fixture next-token OUT/IQ2_XXS-Q3_K-00001-of-00033.gguf OUT/mtp-GLM-5.4.gguf

The seat reads both forms, another publisher's file too. The card takes a layer's experts when its routed gate and up are of one
type the card runs, or of one of three pairs, the gate first: IQ2_XXS with IQ1_M, IQ2_S with IQ2_XS, IQ1_M with IQ1_S. Any other
pair leaves that layer's experts on the host. `attn_k_b` must be Q8_0; `attn_v_b` may also be Q4_K, Q5_K, Q6_K or an i-quant.

## Hy4-flash and Hy4.1-flash (`hy_v4_flash`)

The input is a GGUF of the family or the checkpoint folder (`--hf`; the map is `bloomery_model_hf::arch::hy_v4_flash`).
No branch of `llama-quant.cpp` keys to the architecture, so a set of it takes the arch-free checks and the standard
logic, with two lists of its own:

- Kept as the input holds them (`ARCH_KEPT`): the hyper-connection mixes, an engram site's bias and scales, the
  n-gram table and the pooled compressor.
- Q8_0 alone (`ARCH_TYPED`): `attn_k_b`, whose rows hold no whole 256-value block, and `attn_v_b`. The body reads the
  two as Q8_0 planes and nothing else. A rule that names another type for either is refused by name.

What the engine reads the other matrices in is `gguf::arch::hy_v4_flash`'s table: the dense sites in Q8_0, Q6_K, Q5_K,
Q4_K or BF16, the head in the same five, the router in F32. A dense stem is `attn_gate`, `attn_output`, `attn_q_b`,
`attn_q_a`, `attn_kv_a_mqa`, the latent pair (`ffn_routed_down`, `ffn_routed_up`), the shared expert (`ffn_*_shexp`),
`engram_kv` and layer 0's own feed-forward.

A sparse layer's index (`indexer.*`) keeps 512 groups of 4 positions, so under 2,048 tokens it chooses nothing: a loss run
with shorter windows says nothing of its type. A rule for `attn_q_b` is anchored at the block (`^blk\.[0-9]+\.attn_q_b`), or
it takes `indexer.attn_q_b` with it.

A folder's tensors become the GGUF's by four moves: the fused gate and up stack is cut into its halves, `kv_b_proj` into
its key and value parts by head, an engram site's four key projections and its value projection are joined into
`engram_kv`, and its norms are paired into the site's gate. The n-gram rows, the draft (`model.dfly_layers.`) and the
vision tower (`vit.`) are skipped, each with its reason in the plan. The n-gram rows are one table of 660 million rows,
taken from a GGUF that holds it, as a shard of its own.

    bloomery-quantize --cpu --allow-requantize --keep-split --tensor-type-file RULES IN-00001-of-N.gguf OUT/prefix q8_0
    bloomery-quantize --cpu --hf DIR --imatrix M.imatrix.gguf --keep-split --tensor-type-file RULES OUT/prefix q4_k_m   # built with `hf`

The importance matrix is the engine's own: `generate_hy4 --imatrix OUT --ids FILE` runs each chunk of ids from an empty
model through the placed prompt pass with the collector attached (`bloomery_gpu_hy4::collect`), no routed expert on the
card. FILE holds ids and not text, because a chat turn's special tokens are never parsed out of a text. The loss tool is
`ppl_hy4`; `kld_diff --groups N,M,...` prints the loss of each group of chunks beside the whole. The base and the other
side of a comparison are both run with `--units` or both without it.

`just hy4-kld` and `just hy4-imatrix` build and run the two on the box; `just gate-gpu-hy4-imatrix` holds the collection on
the fixture.

### bloomery's own Hy4.1-flash file

`tools/quant-rules/hy41-flash-fast.rules` over Tencent's BF16 folder: `attn_gate` Q4_K, the other dense projections Q5_K,
the head Q6_K, every routed expert Q4_K, and Q8_0 for the token embedding, the two per-head latent matrices, `engram_kv`
and the index. A token reads every dense matrix whole and 16 experts of 512 a layer, so on a machine whose memory
bandwidth bounds the step the dense types set the speed and the expert type mostly sets the size. The n-gram table is
Tencent's own F8_E4M3 (63.4 GB): a token reads 64 rows of 96 bytes from the disk, so its width costs neither memory
nor bandwidth, and a narrower table would only lose.

With `DIR` the folder of [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) (safetensors, 440 GB):

1. The importance matrix. The published one is `Hy4.1-flash.imatrix.gguf` beside the published file: 40 chunks of 4,096
   ids, chat turns, code, mathematics and encyclopaedia text in English and Korean, collected over a `Q4_K_M` file with

        BLOOMERY_REF_MODEL=Q4_K_M-00001-of-00002.gguf generate_hy4 --imatrix M.gguf --ids FILE --ctx 4096

   where FILE holds one id a line. Other texts give another matrix, and so other bytes.
2. The set without the n-gram table (the map skips its rows and says so), in shards; `--plan` prints it and writes nothing:

        bloomery-quantize --cpu --hf DIR --imatrix M.gguf --keep-split \
          --tensor-type-file tools/quant-rules/hy41-flash-fast.rules OUT/part q8_0

3. The n-gram table's shard and the last keys. The table stands alone, as F8_E4M3, in
   `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` of [AngelSlim/Hy4.1-flash-GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)
   (63,360,616,128 bytes). 15 is `Q4_K_M`'s id in `general.file_type`; the sampling defaults are in the first shard
   already, step 2 having them from Tencent's `generation_config.json`:

        tools/gguf-shards.py --set general.file_type=u32:15 \
          OUT/Hy4.1-flash-bloomery-FAST OUT/part-*.gguf Hy4.1-flash-Q4_K_M-00002-of-00002.gguf

This gives the published file's weights, tensor by tensor. The published set differs in what is not a weight: it is cut
into four shards (the dense part, two of experts, the table), it carries name, licence and base-model keys, and it holds
the model's rope sections under `bloomery.rope.dimension_sections` and not under the converter's
`hy_v4_flash.rope.dimension_sections`, with which the seat serves text alone ([models.md](models.md)).

**The stricter form.** `tools/quant-rules/hy41-flash-strict.rules` in step 2's command: `attn_gate`, the attention output,
`attn_q_b` and the shared experts Q6_K, every other dense matrix and the head Q8_0, the experts Q4_K but for the down
stacks of twelve layers, Q6_K. The twelve are the layers whose down stacks lose most at Q4_K by the matrix's weights
(6.84 to 6.92 %; the least of the 41 is 4.86 %). Its cost, computed from the headers: 8.83 GB a token for 7.48, 93.8 GB
resident for 88.8. Its loss, measured with `ppl_hy4` over 12 windows of 512 of the model's own answers against a reference with
BF16 dense words and wider experts: KLD 0.0194 ± 0.0012, where the published file has 0.0336 ± 0.0020 and the converter's
`Q4_K_M` 0.0189 ± 0.0012 at 10.42 GB a token.

`just gate-gpu-hy41-fast` runs the types on the card over the fixture written again under the same rules.

**The disk.** The n-gram table is read at random rows, 64 a token, so its shard belongs on an SSD: with it on a hard
disk no 480-token answer finished in five minutes. The other shards are read whole at the load; from a disk that reads
slower than the card asks, the first prompt trips the 60 s progress check, so read them once before the run.

## Ling 3.3 flash (`bailingmoe3`)

The source stores its projections as FP8 with one scale a 128x128 block, so every quantized type needs `--allow-requantize`
(FP8 is itself a quantized form). The names, keys and row order are llama.cpp's own (`bailingmoe3`), and llama.cpp's Ling 3.3
branch opens the written file. The text model is written; the vision tower's tensors are skipped.

The per-head latent matrices of a sparse-attention layer (`attn_k_b`, `attn_v_b`) take Q8_0 where no rule types them; a rule may
name Q4_K, Q5_K or Q6_K for `attn_v_b`. The rules files put that layer's other matrices at Q8_0 too. The indexer, the router and the norms stay F32: the indexer in another type is refused by name. Three rules files give the
experts' types, all over the same trunk (`ling33-cut-*.rules` are the same for the six-layer cut):

| Rules | Gate and up | Down | File [derived, `--plan`] |
|---|---|---|---|
| `tools/quant-rules/ling33-q3k.rules` | Q3_K | Q3_K | 245 GB |
| `tools/quant-rules/ling33-iq3.rules` | IQ3_XXS | IQ3_XXS | 219 GB |
| `tools/quant-rules/ling33-iq2q3.rules` | IQ2_XXS | Q3_K | 182 GB |

The `IQ2_XXS`/`Q3_K` file as written is 183.2 GB in 12 shards.

The first needs no importance matrix, so the matrix is collected over it. With `DIR` the checkpoint's folder:

    bloomery-quantize --cpu --allow-requantize --hf DIR --keep-split \
      --tensor-type-file tools/quant-rules/ling33-q3k.rules OUT/Q3_K q4_k_m
    bloomery-quantize --cpu --allow-requantize --hf DIR --keep-split --imatrix M.gguf \
      --tensor-type-file tools/quant-rules/ling33-iq3.rules OUT/IQ3_XXS q4_k_m

**Behind a download.** `tools/quant-follow.sh` runs the same command while the folder fills: it writes each output shard as soon as
the input files that shard reads are there, prints what it waits for, and goes on after the last whole shard when it is started
again. The small files and the index must be there first, and a `.safetensors` name must mean a whole file. When the download puts
the index last, give it a folder of links instead: the small files copied, and one link a shard to where the shard will be.

    bash tools/quant-follow.sh bloomery-quantize --cpu --allow-requantize --hf DIR \
      --tensor-type-file tools/quant-rules/ling33-q3k.rules OUT/Q3_K q4_k_m

### Ling 3.3 flash's block draft

The publisher ships a DSpark draft in a folder of its own (`draft_model.safetensors`, 12.9 GB). The writer takes that folder as a
model and writes one file: the draft's experts Q4_K under the rules file, the routers, norms and confidence head F32, and every other
matrix in the type the preset gives it:

    bloomery-quantize --cpu --tensor-type-file tools/quant-rules/ling33-dspark.rules \
      --hf DRAFT_DIR OUT/dspark-Ling-3.3-flash-Q4_K_M.gguf q4_k_m

Take the folder at revision `5f452e1905d30e78829b2fb0b3bdd9ad461c80db`, with `config.json` from `main`. The file at `main`
(2026-12-25, SHA-256 `489e2d54…`) has holes: 21 % of its 4 KiB pages are zeros, and a draft made of it is right on 10 to 20 % of the
first ids. A server refuses such a file by the name of its first damaged norm.

About 3.9 GB [derived from the tensor table: 384 experts 3.40 GB, the rest 0.49 GB], all of it on the target's card; the file as written is 3.89 GB. The seat finds
the file by its name, `dspark-*.gguf` beside the model's first shard, or takes `--draft-model PATH`. A draft whose hidden size or
vocabulary is not the target's, or that reads a layer the target has not, is refused by what differs.

## The importance matrix's slabs

An entry of the importance matrix holds `ne0` values for each slab of the tensor's rows. For a stacked tensor
(`[ne0, rows, experts]`) a slab is an expert, `rows` rows each, as in llama-quantize (`nrows_per_expert`), and an entry
of any length but `ne0 x experts` is refused. A 2-D tensor is one slab: llama-quantize quantizes every row with the
entry's one `ne0` vector.

A block-diagonal tensor is the one case llama-quantize cannot take. DeepSeek-V4.1's `attn_output_a` is `[4096, 8192]`
with `deepseek41.attention.output_group_count` = 8: row group `g` (rows `g x 1024` on) reads input slice `g` of the
attention output, and the engine's collector writes one entry of `8 x 4096` values for it. llama-quantize needs 4096
there and aborts (`imatrix size 32768 is different from tensor size 4096`). Here the tensor's group count is a header
fact of its architecture (`gguf::arch::row_groups_fact`, the stem that names it and the key that counts it), a group is
a slab, and the plan accepts an entry of `ne0 x groups` values (group `g` quantizes with the `g`-th `ne0` vector) or of
one `ne0` vector (every group takes it, which is llama-quantize's 2-D rule); any other length is refused by name, and so
is a header with no group count, rows the groups do not divide equally, and a block-diagonal tensor of more than two
dimensions. `tests/resolve.rs` holds the bytes: the grouped tensor equals its groups quantized apart as separate 2-D
tensors with their slices, and an entry of one vector equals the plain 2-D tensor.

## What it refuses

Nothing is turned into a plausible value.

- A source row with an Inf or NaN value (F32, F16, BF16), or an MXFP4 block whose E8M0 scale byte is 255 (Inf): named
  with tensor, expert, row and value index.
- An imatrix entry that is Inf, NaN or negative, in the sums or in the counts: named with the tensor and entry.
- A source type the oracle does not cover (anything but F32, F16, BF16, MXFP4), a row that is not a multiple of 256, an
  importance entry of a length the tensor's slabs do not take (above).
- Too little room for the output (checked before anything is written; the output directory's free bytes against the
  bytes the plan writes).
- An output file that exists, or a stale `.partial`, without `--resume`. Shards are written as `.partial` and renamed
  when whole; a failed run removes what it made, and under `--resume` only the `.partial` it was writing.

## How its bytes are proved

- `just lab-quantize-oracle`: the host K-quant rules (`gguf::kquant`: Q3_K, Q4_K, Q5_K, Q6_K, Q8_0) against ggml's
  quantizer (`iq_quant_ref`, linked to the library llama-quantize calls), row for row, with and without an importance
  matrix, over seeded row families. The oracle's libggml-base has no FMA and no F16C instruction, so the host rules use
  none.
- `just lab-quantize-e2e`: the K3 fixture through the host writer (`--cpu`) against `llama-quantize`: whole-file
  sha256 equal, split and not, and with the trunk weights at Q3_K by rule.
- `just lab-quantize-plan`: the types and bytes of every tensor equal `llama-quantize --dry-run`'s, tensor for tensor
  (`--llama-plan`, and the writer cross-checks it on every run that has one).
- `just lab-iq-quant-ref`: the card's bytes against the oracle, the set's stacks and the K3 fixture's whole file against
  `llama-quantize`.
- These four are labs, not gates: each runs a binary of the K3.1 quantization tree (`just build-k3-quant-tree`) and the
  first two also `iq_quant_ref` (`just build-iq-quant-ref`), and no gate reads a live reference tree. No landing selects
  a lab, and each opens with one named refusal when the tree is missing. They are the only proof that the files we publish
  carry ggml's bytes: run them before a quantizer change ships a file. They become gates again when ggml's outputs are
  frozen as a stored set.
- `just gate-gpu-iq-quant`: `bloomery-quantize` as a process over seeded inputs: the set's shards (metadata, names, dims,
  order, the copied tensor's bytes, the stacks' types, the host K-quant rule's trunk bytes), `--cpu` equal to the card,
  `--check`, each refusal. No tree.
- `just gate-ernie55-quant` (ERNIE 5.5, the fixture cut and a toy folder, `--cpu`): each expert stack byte for byte the
  folder loader's made tensor and decoding to the OCP MXFP4 value of the stored planes; each Q8_0 block ggml's reference
  rule over the loader's FP8 values; the description reading the GGUF as the folder; under the lossless rule every tensor
  the loader's bytes, none Q8_0; a cut folder's `bloomery.fixture.*` keys in the GGUF.
- `just gate-ergo-quant` (Amazon Ergo, the fixture cut and a toy folder, `--cpu`): the ggml-org file's tensors under its
  names, dims and types; each routed plane the checkpoint's block for block and decoding to the OCP MXFP4 value of the stored
  planes; each Q8_0 block ggml's reference rule over the checkpoint's values (the shared matrices transposed); each F32 tensor
  the checkpoint's values and the residual gate's fold within eight units of the last place; the file's keys; `--plan`
  printing and writing nothing; each refusal by name; a cut folder's `bloomery.fixture.*` keys in the GGUF.

## Room and time: the resource timeline

Per unit of work, what each resource is busy for (K3.1, the A6000, one stack = 9.865e9 weights of MXFP4 in, IQ1_S out;
the drive rates are the plan's constants, 1.6 GB/s read and 1.5 GB/s write):

| unit | drive read | card | host rules | write |
|---|---|---|---|---|
| one expert stack (~1.75 GB in, ~0.66 GB out) | ~1.1 s | ~14 s | none (the search runs on the card) | ~0.44 s |
| one trunk tensor (2e8 weights BF16 in, Q4_K out) | ~0.25 s | none | ~0.4 s on ~62 threads at ~8e6 weights/s/thread | ~0.02 s |
| all 276 stacks (3 per block x 92; 2.72e12 weights, 1.45 TB in, ~548 GB out) | ~900 s | ~3 950 s | none | ~365 s |
| the trunk (0.114 TB in, ~31 GB out, ~5.7e10 weights) | ~70 s | none | ~115 s | ~20 s |

The measured one-thread host rates (with importance) are Q4_K 9.7e6, Q5_K 9.6e6, Q6_K 3.0e7, Q8_0 4.2e8 weights/s, so
8e6 weights/s/thread is the conservative mix for the plan.

The wall is the card's: the stacks are card-bound by about 12 times over the drive's, and the trunk's host time is 3 % of
the card's. The trunk therefore runs under the card's shadow: a prefetch thread converts the host tensors a few tensors
ahead of the writer on the resident pool while the card works on a stack (the host path of the IQ rule does not
overlap: with `--cpu` the same pool does both and the wall is their sum). The writer takes tensors in output order, so
the file is the same whichever order the conversions finish. The predicted wall for K3.1 on the A6000 is the card's
~3 950 s plus the first read and the last write, ~4 400 s (1 h 13 min, the figure `tools/ref/k31-quant.sh --dry-run` prints);
the trunk adds none of it. Run serially after the card it would add ~115 s. No intermediate set is
written.

A source tensor over 16 GiB (a DeepSeek-V4.1 Engram table is 101 GB of MXFP8, 98e9 weights) is not made whole: the host
path of a host-converted or copied tensor of that size goes through in chunks of about 1 GiB of source, whole rows (whole
experts for a stack). A reader thread reads and scans the next chunk, the converter converts the current one on the pool,
and the writer writes the one before, so the anonymous memory of such a tensor is a few chunks (about 8 to 10 GiB at Q8_0,
derived), where the whole tensor takes its source and its output together (about 206 GB at Q8_0, derived). The bytes are the
whole path's, row by row (`tests/stream.rs` compares them on both backends for chunks of one row, three rows, one expert
and two experts), and the wall of the tensor is the pool's: the read, scan, rule and write overlap, so the host rule's
time is the tensor's. A tensor under 16 GiB, an IQ tensor (its own batches of experts) and a source that cannot read a run
of rows alone (`Source::reads_rows`) go through as before. `--plan` says `streamed in N chunks of R rows` on each tensor that
streams, and `read whole` on a tensor over the size that cannot. The size and the chunk are `Args::stream`, not options.

`--plan` prints the room the output needs and the derived wall; the wall is derived, not measured. A measured rate comes
from `just quant-measure`, a leased timing runner (`tools/ref/quant-measure.sh`, its prediction card
`docs/cards/quant-measure.card`).
