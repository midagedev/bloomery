//! `--kernel-faults` runs only the model-less f16 cache and QSA score-sum faults.
//!
//! GPU gate for the card kernels of Qwen3.6-35B-A3B's full-attention layers,
//! model-less at the model's shapes: 16 query heads over 2 key/value heads
//! (group 8) of 256 values, a NEOX rope over the first 64 values at θ 1e7,
//! RMS eps 1e-6, and a sigmoid output gate carried beside each query head in
//! the q projection's rows (`[q 256 | gate 256]` a head). Inputs are seeded
//! ([`activations`]); only clause 6 reads a model file and ik's set.
//!
//! 1. Rope (`rope_neox::head_norm_neox_append_256`), against this binary's
//!    transcription of its rule: the norm (each thread's two squares added in
//!    f64, the warp butterfly, the four warp sums in warp order, `(sum / 256)
//!    as f32`), the turn of pairs `(i, i + 32)` for `i < 32` by the table's row
//!    at the token's position, the other 192 values `(scale · gain) · x`, the
//!    query read from the q+gate rows at head stride 512 and written to its own
//!    rows, the key turned in place, both planes' rows the f16 (nearest even)
//!    of the turned key and of the value — bit for bit, the planes' other rows
//!    untouched, and a rerun bit for bit. A position at the cache's height
//!    raises `cache_pos` with the launch's layer, leaves that token's heads NaN
//!    and appends nothing; every other token is the clean run's. At no query
//!    head (`n_head` 0, a store's append) the launch turns the keys and
//!    appends both planes' rows to the same bits and writes no query. Its q8_0
//!    append (`head_norm_neox_append_256_q8`) runs the same inputs: the heads
//!    the f16 entry's bit for bit, every appended row the two planes of
//!    `quantize_q8_0` (the engine's one Q8_0 quantizer) over the same f32
//!    values, packed by `weights::q8_0_planes`, a rerun bit for bit; and a
//!    value holding a NaN refuses its block — `kv_quant`, a NaN scale and zero
//!    codes, every other bit the clean run's.
//!    The f16 store-only append raises `cache_value` on a non-finite K/V
//!    value or f16 overflow, marking that value NaN; finite boundary inputs
//!    retain the host conversion bits.
//! 2. Decode flash (`flash_gqa::enqueue_pass_256`), both segment passes: each
//!    output within its first-order bound of the exact attention computed here
//!    in f64 on the same f16 keys and values (the model of
//!    `gate_qwen3moe_flash` at a head of 256: the scalar pass's score dot
//!    `γ(67)`, 64 fused multiply-adds per rotating partial; the tensor-core
//!    pass's `2^-11 + 2·γ(258)`; a segment's keys `flash_gqa::seg_span`'s,
//!    64 at every count up to 5,120, so at this clause's counts the segment
//!    count and the bound are the 64-key cut's value for value), a rerun bit
//!    for bit, NaN in the cache rows
//!    past the count changing no bit, eight rows in one launch each bit for bit
//!    its one-row launch, a count of zero or past the cache raising `key_count`
//!    with NaN in exactly those rows, the captured launch (two nodes) the eager
//!    bits. The segment grid at two heights — the clause's cache and a tall
//!    copy at 65,536 rows holding its live rows, NaN (the q8 sentinel bits)
//!    in the rest — for every decode launcher (the eight-head entries
//!    both passes, the pack-of-four at 24/2 both passes, the pack of two, the
//!    q8 tensor-core twin of the eight-head entry):
//!    `n_kv · packs · SEGMENTS` segment blocks and `n_head` merge blocks at
//!    both heights, the outputs the same bits.
//! 3. Score order: a query whose two 128-value halves are equal, over keys `a`
//!    and `b` whose halves are swapped (`b = [a_hi | a_lo]`), with values that
//!    are multiples of 1/256. Summing each half's k16 chain on its own and then
//!    adding the halves — the order both the decode tensor-core pass and the
//!    prefill flash use — gives `a` and `b` the same score bit for bit, so
//!    both weigh 1 and each output is `(v_a + v_b)/2` exactly, in both kernels;
//!    any other order (one chain over the 256 dims, one half alone) splits the
//!    tie. The scores themselves are not observable; this is the clause that
//!    holds the two kernels to one score order.
//! 4. Prefill flash (`flash_gqa_prefill::enqueue_256`): the prefill band of
//!    `gate_qwen3moe_flash` at a head of 256 on seeded launches, `T` ∈
//!    [`SEED_T`] × first position `p0` ∈ [`SEED_P0`] (counts `p0 + t + 1`,
//!    crossing the 64-key tile edges): every row within its bound, every row
//!    bit for bit the same row launched alone, NaN in the cache rows past the
//!    launch's largest count changing no bit, a rerun bit for bit; then a
//!    count of zero and one past the cache (`key_count`, NaN in those rows,
//!    the rest the clean run's), the captured launch (one node) the eager
//!    bits, a head count the kernel is not built for refused, and windows at
//!    aligned offsets accepted while `q` at 4 bytes past 8 and `kc`/`vc` at 8
//!    bytes past 16 are refused by name.
//! 5. Gated quantizer (`gated_quant`): at gates of 0 and ±100, where the
//!    device's and the host's `sigmoid` are both exactly 1/2, 1 and 0, the
//!    gated launch's q8_1 bytes (codes and scales) bit for bit the plain
//!    quantizer's on the host-computed `attn · sigmoid(g)`, through both the
//!    decode activation (`Q8Act`, 1, 5 and 8 columns) and the GEMM's
//!    (`GemmAct`, [`GEMM_COLS`] columns); elsewhere (gates in [−6, 6]) every
//!    code within one of the plain quantizer's and every scale within
//!    `γ(10)` relative (the two `exp`s, device and host, at most three ulp
//!    apart, then the same three roundings), the count that differs printed;
//!    a NaN gate and an infinite gate each refuse their block (NaN scale, zero
//!    codes) and raise `quant_column` with the launch's layer, every other
//!    block the clean run's.
//! 6. ik's taps, on layer 3 of the Q4_K_M file (the qwen35moe family's batch
//!    set, five tokens, read through `refset`; the gains from the file): the
//!    rope launch on ik's own `Qaux-3` (the q+gate rows), `Kcur-3` and
//!    `Vcur-3` at the set's positions, each turned value within [`ROPE_BAND`]
//!    of its head's largest against `Qcur_roped-3`/`Kcur_roped-3` and each
//!    passed-through value against `Qcur_normed-3`/`Kcur_normed-3` — the norm
//!    is the only term that can move (the turn and the table are ik's bit for
//!    bit on the same normed values), the count of equal values printed; and
//!    the gated quantizer on ik's `fa-3` with the gates of `Qaux-3` against
//!    the plain quantizer on ik's `qkv_gated-3`, codes within one and scales
//!    within `γ(10)` (ik's sigmoid is its CPU `expf`, ours the card's).
//! 7. Qwen3.8-Flash-Next's layout (24 query heads over 2, group 12, heads of
//!    256) through the pack-of-four entries (`flash_gqa::enqueue_pass_256_p4`,
//!    `flash_gqa_prefill::enqueue_256_p4`), head `h` reading key head `h /
//!    12`: clause 2 at the counts [`DEC_KEYS_Q38`] (one key, and 2,051 — 33
//!    segments, the last of three keys) with a group of 13 refused by name,
//!    and clause 4 with [`SEED_Q38`] added (a 14-row tail tile, its last row
//!    slice two positions short; counts 2,049–2,051), the lines tagged `p4
//!    24/2`.
//! 8. Cross geometry: Qwen3.6's layout through the pack-of-four entries (two
//!    packs a key head) bit for bit the eight-head entries' output — the
//!    decode passes on one-row launches and the eight-row launch, the prefill
//!    on [`SEED_CROSS`]. A row's arithmetic does not depend on the heads that
//!    share its block or tensor-core tile, so the two geometries agree to the
//!    bit; the clause pins the new block and row maps to the gated kernel.
//!    The window refusals of clause 4 (both layouts) run last.
//! 9. Qwen3.8's token-pool selector (`qsa`), model-less at its shape (4
//!    indexer heads of 128, pools of 4, 2,048 tokens kept: 512 pools and a
//!    tail of at most 3, lists of at most 2,051): the pool pass over counts
//!    1..=8,193 bit for bit this binary's transcription of its rule (the
//!    four rows' mean, the RMS gain norm, the turn of the first 64 values at
//!    the pool's first position, f16), within its band of the references'
//!    rule in f64, the incomplete pool untouched, a rerun and launches of
//!    seven rows and of one row the same plane (each launch reads its own
//!    rows from f32 projections between f16 values and rounds them to the
//!    reference keys, and reads the rows before it from the raw key
//!    ring); the same on a crafted input whose rows cancel across 24
//!    binades, where the transcription's pairwise and reversed sums move
//!    every key, so the bits see the mean's order; a NaN in one raw row
//!    raises `pool_select` with that pool alone not finite, and so does a
//!    launch whose counts are not consecutive (counts 4 and 13; counts 1, 9,
//!    3 and 4, whose completing row is consecutive with the first), which
//!    writes no pool of a row it reads; the raw key append
//!    (`qsa::qsa_key_append`) of positions 0 and 11 at ctx 12, which share
//!    ring slot 0, raises it too and writes row 0's key alone.
//! 10. Selection (score and top-k): the query heads bit for bit the
//!     transcription, each scored pool's score within its band of the f64
//!     score on the launch's own heads and keys, each list and length
//!     `runtime::qsa`'s rule on the launch's scores (the lower pool on a tie),
//!     a rerun, each row of a
//!     launch its one-row launch — at counts 2,051 (every token), 2,052 (the
//!     first dropped pool), 4,097 and 8,193 and on the eight rows of a verify
//!     at 8,186..=8,193; twenty rows in one launch (three groups of the score
//!     pass, the last of four) checked the same way, each group's heads,
//!     scored pools, lists and lengths its own launch's bits; a tie of +0
//!     scores across the cut, the lowest pools
//!     taken; counts 0 and past the cache an empty list;
//!     a NaN query, and a finite one whose square passes f32, raising
//!     `pool_select` with a defined list; nine rows over a scratch of eight,
//!     and a scratch whose bytes overflow, refused by name. The rule is the modeling code's (exllamav3
//!     `qsa_indexer.py`, transformers): exactly 512 pools and the tail. ik and
//!     mainline cut 2,051 cells instead, so past position 2,050, when `(p + 1)
//!     % 4 != 3`, they also take `3 − t` cells of the 513th pool in ggml's tie
//!     order (`t` the tail's cells); these kernels do not (`runtime::qsa`'s
//!     test of the two cuts).
//!     A finite gain whose four finite head dots sum past f32 raises
//!     `pool_select` and stores the overflowing sum as computed.
//!     The live form (`enqueue_select_live`) leaves the same heads, scores,
//!     lists and lengths at the same counts, over the live pools and over the
//!     whole cache, and raises `pool_select` for a NaN head and for a row that
//!     sees more pools than its launch takes.
//! 11. The selected flash (`flash_gqa::enqueue_pass_256_p12_sel`) at counts up
//!     to 2,051, over the lists the selection wrote (every token), bit for bit
//!     the dense pack-of-four tensor-core flash at those counts — one-row and
//!     eight-row launches. Two bodies are compared: the `_p12_sel` entry runs
//!     its own copy of the `_p4` segment pass (`seg_mma_ps`), which differs in
//!     the count bound, the staging load and the pack's twelve heads in one
//!     tile, so the clause holds the copy to the dense body's bits. Every
//!     launch of 11 to 13 runs the listed prefill flash as well
//!     (`flash_gqa_prefill::enqueue_256_p12_sel`: the dense prefill walk over
//!     each row's list, one block a row and key head, the ubatch walk's
//!     entry), here bit for bit the dense pack-of-four prefill flash
//!     (`enqueue_256_p4`) at the same counts: the same tiles, scores, softmax
//!     and value products, its work split over the block's warps.
//! 12. Past 2,051: each row within the dense clause's band of the exact
//!     attention over its listed keys (the listed prefill flash within the
//!     prefill band, `prefill_bound` over the list's tiles), NaN in every
//!     cache row no list names changing no bit, a rerun, each verify row and
//!     each of twenty rows its one-row launch, for both entries; the
//!     captured chain (pool, score, top-k, segment pass, merge: five nodes)
//!     the eager bits, the segment pass one block of 384 threads a (row, key
//!     head, segment); the ubatch walk's chain on the twenty rows (pool,
//!     score, top-k, listed prefill: four nodes) the eager bits, the listed
//!     prefill one block of 256 threads a (row, key head).
//! 13. A list entry at the cache's height raising `pool_select`, a length of
//!     zero or past the width raising `key_count`: that row NaN, the other bit
//!     for bit its clean output, in both entries, each raising the same word;
//!     a group that is not eight or twelve heads a key head refused by name by
//!     both entries.
//! 14. The selector's five entries, the two selected flashes, their q8
//!     entries (clause 21) and the gated f16 prompt entry's two forms (clause
//!     22) compile with no local depot.
//! 15. Deep: the selector and the selected flash at a cache of 262,144 rows
//!     (Qwen3.8's `context_length`, the most a load serves), synthetic keys,
//!     no model: one pool launch over every count bit for bit the
//!     transcription and within its band, pool 65,535 the last; the
//!     selection at counts 65,537, 131,074, 262,143 and 262,144 in one
//!     launch and on the eight rows of a verify at 262,137..=262,144 — the
//!     heads bit for bit, the scores within their band, each list
//!     `runtime::qsa`'s rule over the full span of 65,536 pools, every list
//!     holding rows past 65,535 and a tail ending at its position; the selected
//!     flash, both passes, within the band of the exact attention over the
//!     listed rows, with NaN in every unlisted cache row changing no bit, and
//!     the listed prefill flash within its band, the same NaN rows changing
//!     none of its bits.
//!     The counts reach the kernels as their `u32` arguments, the list
//!     entries as `u32` cache rows: a count or a row cut to 16 bits, or the
//!     context clamped at 65,535, reads other rows or refuses the count.
//!     The dense passes over the same cache — the Group pass (16/2) and the
//!     p4 pass (24/2) at counts 5,120, 5,121, 65,537 and 262,144 within
//!     their band, a rerun bit-identical, and the eight straddling rows of
//!     the 5,120-key floor and the tall counts each its one-row launch.
//! 16. The q8_0 read path (`flash_gqa::enqueue_pass_256_q8`, the eight-head
//!     tensor-core segment pass, and `flash_gqa_prefill::enqueue_256_q8`), the
//!     discipline of `gate_qwen3moe_flash`'s q8 section at a head of 256: the
//!     cache's Q8_0 form host-built by `quantize_q8_0` over the f16 cache's own
//!     values a row (the append's rule). Both entries stage the dequantized
//!     values (`code·d`, exact in f32: a code's 7 significant bits against the
//!     f16 scale's 11 leave 6 of f32's 24) rounded to f16 — the twin tiles' own
//!     bits — so each is held bit for bit to its f16 twin on the synthesized
//!     f16 cache of the dequantized values; a band would only re-derive the
//!     twin's own clause, and bit identity against a host oracle is not claimed
//!     (the exponential is the device's own). Asserted: the decode entry at
//!     [`DEC_KEYS_Q8`], and the pack-of-four entry the MTP draft's dense store
//!     reads (`enqueue_pass_256_p4_q8`, Qwen3.8's 24/2) at [`DEC_KEYS_Q38`] — the
//!     twin bit identity, a rerun bit-identical, every
//!     key head's cache rows at or past the count holding the q8 sentinel bits
//!     changing no bit; the eight-row launch each row bit for bit its one-row
//!     launch; the `key_count` fault with NaN in exactly the bad rows; the
//!     captured launch (two nodes) the eager bits. The prefill entry at
//!     [`SEED_Q8`]: bit for bit the f16 twin, a rerun, each row its one-row
//!     launch, the fault, the captured launch (one node), a head count
//!     refused.
//! 17. Nanbeige4.3-33B's layer (56 query heads over 8, group 7, heads of 128,
//!     a NORM rope over all 128 values at θ 1.2e8, no head norm), model-less.
//!     The NORM append (`rope_norm::enqueue_rope_norm_append`) on a decode row
//!     at position 5 and a seven-token chunk from position 3: q and k turned in
//!     place and the planes' rows the f16 (nearest even) of the turned key and
//!     of the value, bit for bit this binary's transcription of the rule
//!     (`y0 = x0·c − x1·s`, `y1 = x0·s + x1·c` on the adjacent pairs, each
//!     product and sum rounded on its own), a rerun bit for bit, and a position
//!     at the cache's height raising `cache_pos` with that token's heads NaN and
//!     nothing appended. Its q8_0 append (`enqueue_rope_norm_append_q8`): the
//!     heads the f16 entry's bit for bit, the planes the two planes of
//!     `quantize_q8_0` over the same values, a rerun, and a value holding a NaN
//!     refusing its block (`kv_quant`).
//! 18. The group-7 decode flash (`flash_gqa::enqueue_pass_g7`, the tensor-core
//!     pass only) at [`NB_DEC_KEYS`] (one key, a segment's end and the key past
//!     it, 1,025 and 4,096): each output within the tensor-core band of the
//!     exact attention in f64 on the same f16 keys and values (clause 2's model
//!     at a head of 128), a rerun, NaN in the rows past the count changing no
//!     bit, and a pad row's partial and output tails — one more head's row of
//!     sentinel bits past the launch's buffers — untouched; the q8 entry
//!     (`enqueue_pass_g7_q8`) bit for bit the f16 entry on the synthesized f16
//!     cache of the dequantized values and so within the same band; eight rows
//!     in one launch each its one-row launch, a count past the cache and a zero
//!     raising `key_count` with NaN in exactly those rows, the captured launch
//!     (two nodes) the eager bits, and the scalar pass refused by name.
//! 19. The group-7 prefill flash (`flash_gqa_prefill::enqueue_g7`) at
//!     [`NB_SEED_PREFILL`] `(p0, T)` — T = 1, 7, 8 and 512 from the first
//!     position with the causal counts `p0 + t + 1`, and launches crossing the
//!     64-key tile edges: each row within the prefill band, a rerun, NaN
//!     padding changing no bit, the output tail untouched, sampled rows each
//!     the row launched alone; the q8 entry (`enqueue_g7_q8`) bit for bit the
//!     f16 entry on the dequantized cache and within the band; then the fault
//!     (a count past the cache and a zero), the captured launch (one node) and a
//!     head count the kernel is not built for refused by name.
//! 20. The six new entries compile with no local depot.
//! 21. The q8_0 selected flashes (`flash_gqa::enqueue_pass_256_p12_sel` and
//!     `flash_gqa_prefill::enqueue_256_p12_sel` over a [`CachePlanes::Q8`]
//!     cache, `gqa_flash_seg_mma_256_p12_sel_q8` and
//!     `gqa_prefill_flash_256_p12_sel_q8`), clause 16's discipline over the
//!     selection's lists at counts 2,051, 2,052, 4,097 and 8,193 and on the
//!     eight rows of a verify at 8,186..=8,193: each entry bit for bit itself
//!     on the synthesized f16 cache of the dequantized values, every row
//!     finite, the q8 sentinel bits in every cache row past the largest count
//!     changing no bit; a list entry at the cache's height raising
//!     `pool_select` at the launch's layer with that row NaN and the other row
//!     its clean bits; a codes plane one row short refused by name. The
//!     gated prompt entries (`_p4_gated_q8`, `_p12_sel_gated_q8`) are held the
//!     same way by `flash_gqa_prefill`'s
//!     `hw_q8_gated_entries_are_the_f16_entries_on_the_dequantized_cache`.
//!     The four q8 entries compile with no local depot (clause 14's list).
//! 22. The gated listed prefill flash over an f16 cache, which every
//!     selecting layer of a long prompt runs
//!     (`flash_gqa_prefill::enqueue_256_p12_sel_gated`, the small block of
//!     `flash_gqa_ring`), and its form by whole tiles
//!     (`enqueue_256_p12_sel_gated_tiles`): the `[q | gate]` rows in, the
//!     query norm, the walk over each row's list and the output gate in one
//!     launch. The host rule is clause 12's with the query heads of clause
//!     1's transcription (`rounding::neox_head`): under gates whose sigmoid
//!     is exactly 1 every value is within the prefill band of the exact
//!     attention in f64 over the row's listed keys, clause 12's bound as it
//!     stands; under seeded gates every value is that value times the f64
//!     sigmoid of its own gate within `γ(7)` (`gate_holds`). The two forms
//!     bit for bit under both gates, NaN in every cache row no list names
//!     changing no bit, a row bit for bit its one-row launch, and nothing
//!     raised. The launches: the selector's lists at 2,051, 2,052, 4,097 and
//!     8,193 and on a verify's eight rows; lists out of order at lengths on
//!     and beside the edges of a sixteen-key part, of a tile (past it a
//!     part's place is filled again) and of a last tile of one and three
//!     keys; and short lists in more blocks than twice what the card holds
//!     at once, the last row's list a full one. An entry past a row's length
//!     lies past every cache and is never read. A list may name its rows in
//!     any order: the walk takes them as they come and raises nothing. Its
//!     refusals: an entry at the cache's height in a whole tile and one past
//!     it in a last tile of one key raise `pool_select`, a length of zero
//!     and one past the width `key_count`, each beside the gate's
//!     `f32_product` on the NaN, that row NaN and the others their clean bits.
//!
//! Tiers (`BLOOMERY_TIER`): the gate reads a model file and a set of ik's in clause 6 alone. Clauses 1–5 and 7–22 run
//! on synthetic inputs and are self-consistency clauses (`tier::sc`), run on either tier. Clause 6 is `Tag::Oracle` on
//! the real batch set and the Q4_K_M file in the real tier, which the fixture tier leaves to the real tier by name, and
//! `Tag::FixtureOracle` in the fixture tier, on the batch set of ik's dumped on the fixture file (refset's
//! `fx-ik-qwen35moe`, opened through `tier::fixture_set`) and the gains of that file, which the real tier leaves to the
//! fixture tier by name. [`MODEL_LAYER`] is an attention layer of both files. The bands are unchanged: they are derived
//! per value from ik's inputs and our rules, not from the weights. The gate declares the one fixture-oracle clause
//! (`tier::expect_fixture_oracle`).
//!
//! `--bench-kernels` runs no clause: it times a 4,096-position prompt's
//! selecting rows (counts up to 4,096 over a cache of [`BENCH_CTX`] rows) the
//! two ways a walk can run them, a selection and a segment pass with its merge
//! a run of eight rows (a pass's), or a selection and the listed prefill flash
//! a run of every row (the ubatch walk's) (`bench sel rows=`, wall
//! milliseconds of the enqueued chain to its synchronize, the least and the
//! median of seven rounds), over the first 8, 64, 256 and every selecting row,
//! and prints the largest difference of the two outputs. Nothing there
//! asserts on a result.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_qwen35moe_attn", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::fault::{Fault, FaultSink, FaultSite, LAYER_NONE};
    use bloomery_gpu::flash_gqa::{
        CachePlanes, FlashGqaKernels, GROUP, GROUP_7, GqaArgs, GqaListArgs, GqaQ8Args, GqaSelArgs,
        HEAD_256 as HEAD, KEY_TILE, PACK_2, PACK_4, PACK_12, SEG_KEYS, SEGMENTS,
        listed_partials_ms_len, listed_partials_v_len_256, listed_segments, partials_ms_len,
        partials_v_len, partials_v_len_256, seg_span,
    };
    use bloomery_gpu::flash_gqa_prefill::{
        FlashGqaPrefill, GqaPrefillArgs, GqaPrefillQ8Args, KEY_TILE as PREF_TILE, QueryNorm,
    };
    use bloomery_gpu::gated_quant::{GateLayout, GatedQuantKernels};
    use bloomery_gpu::gemm::GemmAct;
    use bloomery_gpu::qsa::{
        DIM as IDX_DIM, HEADS as IDX_HEADS, KeyAppendArgs, MAX_ROWS, POOL, PoolArgs, QsaKernels,
        QsaScratch, RING_ROWS, ROT as IDX_ROT, SelectArgs, list_width, pools_for,
    };
    use bloomery_gpu::rope_neox::{
        PartialNeoxArgs, ROT_256 as ROT, RopeNeoxKernels, q8_plane_lens,
    };
    use bloomery_gpu::rope_norm::{NormQ8Args, RopeNormKernels};
    use bloomery_gpu::rope_table::{Direction, RopeSpec, RopeTable};
    use bloomery_gpu::route_core::sigmoid;
    use bloomery_gpu::weights::q8_0_planes;
    use bloomery_gpu::{DeviceTensor, Gpu, GpuError, Q8Act};
    use bloomery_gpu_gates::flash_band::{ExactAttn, exact_attn, judge_prefill, prefill_bound};
    use bloomery_gpu_gates::prefill_gate::{
        HostCache, WindowCase, Windows, cache, window_refusals,
    };
    use bloomery_gpu_gates::qwen3moe::dev::{SENTINEL_Q8_CODE, SENTINEL_Q8_SCALE};
    use bloomery_gpu_gates::rope_gate::{self, RopeIn, RopeOut, RopeShape, SENTINEL};
    use bloomery_gpu_gates::rounding::{U, U_F32, butterfly, gamma, neox_head, norm_head};
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{
        GateError, Layout, NAN_F16 as NAN16, RefManifest, RowKind, activations, bits_equal,
        checks_failed, data_dir, no_local_depot, par_map, ref_ints, ref_model_path,
        ref_tensor_logical_in, split_f32, verdict,
    };
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::Split;
    use gguf::quant::{Q8Block, f32_to_f16_bits, half_to_f32};
    use model::arch::deepseek2::attn::quantize_q8_0;
    use model::arch::models::Mixer;
    use refset::arch::qwen35moe::fixture as fx;
    use refset::arch::qwen35moe::{BATCH, IK, MODEL};
    use runtime::qsa::{Qsa, select as qsa_select};

    /// The model's attention shape.
    const N_HEAD: usize = 16;
    const N_KV: usize = 2;
    const THETA: f32 = 1.0e7;
    const EPS: f32 = 1.0e-6;
    /// The width of a token's q+gate row, and of one head's pair in it.
    const QG_HEAD: usize = 2 * HEAD;
    const QG_ROW: usize = N_HEAD * QG_HEAD;

    /// The rope check's tokens and their first position, and the cache height.
    const ROPE_M: usize = 7;
    const ROPE_P0: usize = 3;
    const ROPE_CTX: usize = 40;

    /// Qwen3.8-Flash-Next's full-attention layers: 24 query heads over the
    /// same two key heads (group 12), heads of 256, served by the pack-of-four
    /// entries.
    const N_HEAD_Q38: usize = 24;

    /// Decode: the live counts of the one-row launches, and the rows of the
    /// multi-row launch. Qwen3.8's add one key (the first position) and 2,051,
    /// the first program's last: 33 segments, the last holding three keys.
    const DEC_KEYS: [usize; 4] = [5, 64, 1025, 4097];
    const DEC_KEYS_Q38: [usize; 5] = [1, 5, 512, 2051, 4097];
    const ROWS: usize = 8;
    /// Cache rows past a launch's largest count.
    const PAD: usize = 40;

    /// The prefill flash's seeded launches: row counts and first positions.
    const SEED_T: [usize; 5] = [1, 17, 64, 65, 512];
    const SEED_P0: [usize; 4] = [0, 63, 64, 1000];
    /// Qwen3.8's further `(p0, T)`: a tail tile of 14 of the pack-of-four
    /// kernel's 16 positions (its last row slice two positions short), and the
    /// first program's last three positions (counts 2,049–2,051).
    const SEED_Q38: [(usize, usize); 2] = [(0, 30), (2048, 3)];
    /// The cross-geometry clause's prefill launches, `(p0, T)`.
    const SEED_CROSS: [(usize, usize); 3] = [(0, 17), (63, 65), (1000, 30)];
    /// The q8 clauses' decode counts and prefill launches: the eight-head
    /// entries' own counts a subset of the f16 clauses'.
    const DEC_KEYS_Q8: [usize; 3] = [5, 1025, 4097];
    const SEED_Q8: [(usize, usize); 3] = [(0, 17), (63, 65), (1000, 512)];

    /// A head layout a flash clause runs at, and the entries that serve it:
    /// `n_head` query heads over [`N_KV`] key heads, through the eight-head
    /// entries (`enqueue_pass_256`, `enqueue_256`) or the pack-of-four ones
    /// (`enqueue_pass_256_p4`, `enqueue_256_p4`).
    #[derive(Clone, Copy)]
    struct Shape {
        n_head: usize,
        pack4: bool,
    }

    impl Shape {
        /// Query heads per key head: head `h` reads key head `h / group`.
        fn group(self) -> usize {
            self.n_head / N_KV
        }

        /// f32 of one row's query (or output) heads.
        fn width(self) -> usize {
            self.n_head * HEAD
        }

        /// The tag a clause's lines carry: none for Qwen3.6 through its own
        /// entries.
        fn tag(self) -> String {
            if self.pack4 {
                format!(" p4 {}/{N_KV}", self.n_head)
            } else {
                String::new()
            }
        }

        /// The prefill enqueue's name, as its refusals carry it.
        fn pref_what(self) -> &'static str {
            if self.pack4 {
                "flash_gqa_prefill::enqueue_256_p4"
            } else {
                "flash_gqa_prefill::enqueue_256"
            }
        }
    }

    /// Qwen3.6 through the eight-head entries.
    const Q36: Shape = Shape {
        n_head: N_HEAD,
        pack4: false,
    };
    /// Qwen3.8 (group 12) through the pack-of-four entries.
    const Q38: Shape = Shape {
        n_head: N_HEAD_Q38,
        pack4: true,
    };
    /// Qwen3.6's layout through the pack-of-four entries (two packs a key
    /// head): the cross-geometry clause's second arm.
    const Q36_P4: Shape = Shape {
        n_head: N_HEAD,
        pack4: true,
    };
    const _: () = assert!(GROUP == 8 && N_HEAD == N_KV * GROUP);
    const _: () = assert!(PACK_4 == 4 && N_HEAD_Q38 == N_KV * 3 * PACK_4);

    /// One decode pass through `sh`'s entry.
    fn enqueue_dec(
        k: &FlashGqaKernels,
        stream: &CudaStream,
        sh: Shape,
        args: GqaArgs<'_>,
        mma: bool,
    ) -> Result<(), GpuError> {
        if sh.pack4 {
            k.enqueue_pass_256_p4(stream, args, sh.n_head, mma)
        } else {
            k.enqueue_pass_256(stream, args, mma)
        }
    }

    /// One prefill launch through `sh`'s entry.
    fn enqueue_pref(
        kp: &FlashGqaPrefill,
        stream: &CudaStream,
        sh: Shape,
        args: GqaPrefillArgs<'_>,
    ) -> Result<(), GpuError> {
        if sh.pack4 {
            kp.enqueue_256_p4(stream, args)
        } else {
            kp.enqueue_256(stream, args)
        }
    }

    /// The seeded query's scale over [`activations`]' [-1, 1): scores of a
    /// few units, so the weights spread over several orders of magnitude.
    const SEED_Q_SCALE: f32 = 3.0;

    /// The GEMM activation's columns in the gated quantizer check.
    const GEMM_COLS: usize = 37;
    /// Values a column of the gated quantizer's input: the heads' outputs.
    const QK: usize = N_HEAD * HEAD;
    /// The layer the fault checks label their launches with.
    const LAYER: usize = 13;
    /// The full-attention layer the model clause reads: an attention layer of the real file (every
    /// fourth layer attends) and of the fixture (its layer 3 is source layer 39, and the fixture's
    /// interval of 2 makes its odd layers attend). [`model_check`] holds the file's header to it.
    const MODEL_LAYER: usize = 3;
    /// The fixture-oracle clauses the gate declares (`tier::expect_fixture_oracle`): clause 6.
    const FIXTURE_ORACLE: usize = 1;
    /// Clause 6, as the tier prints it: the real tier's `Oracle` clause adds " on ik's real set", the
    /// fixture tier's `FixtureOracle` clause " on ik's fixture set".
    const MODEL_CLAUSE: &str =
        "6 ik taps: the rope launch and the gated quantizer on ik's batch set";
    /// `gate_qwen3moe_rope`'s band on a turned value against ik's, of its
    /// head's largest value: the norm's scale may round one ulp apart (`2u`
    /// of the scale, `4u` with the gain), the inner products round on both
    /// sides, the fused add once: under `20u` of the head's largest.
    const ROPE_BAND: f32 = 20.0 * U_F32;

    /// The attention scale: one over the square root of the head width.
    fn scale() -> f32 {
        1.0f32 / (HEAD as f32).sqrt()
    }

    fn to16(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| f32_to_f16_bits(x)).collect()
    }

    fn from16(v: &[u16]) -> Vec<f32> {
        v.iter().map(|&h| half_to_f32(h)).collect()
    }

    // ------------------------------------------------------------ rope

    fn rope_run(
        kern: &RopeNeoxKernels,
        stream: &CudaStream,
        inp: &RopeIn,
        pos: &[u32],
        fault: FaultSink,
    ) -> Result<RopeOut, GateError> {
        rope_gate::run(
            stream,
            inp,
            pos,
            RopeShape {
                head: HEAD,
                n_head: N_HEAD,
                n_kv: N_KV,
                ctx: ROPE_CTX,
                eps: EPS,
            },
            fault,
            |s, args| {
                // SAFETY: rope_gate::run checks the host positions are distinct before enqueue.
                unsafe { kern.enqueue_head_norm_neox_append_256(s, args) }
            },
        )
    }

    /// The rope check's inputs ([`rope_check`]'s construction, shared with
    /// its q8_0 clause): the table, the rows, the gains and the positions.
    fn rope_inputs() -> Result<(RopeIn, Vec<u32>), GateError> {
        let table_rt = RopeTable::new(&RopeSpec::window(THETA, ROT))?;
        let mut table = Vec::with_capacity(ROPE_CTX * ROT);
        for p in 0..ROPE_CTX {
            table_rt.push(u32::try_from(p)?, Direction::Forward, &mut table);
        }
        // The gates are 1e6 in the q+gate rows: a query read at the wrong
        // stride meets them.
        let mut qg = activations(QG_HEAD, ROPE_M * N_HEAD, 3);
        for (i, v) in qg.iter_mut().enumerate() {
            if i % QG_HEAD >= HEAD {
                *v = 1.0e6;
            }
        }
        let gq: Vec<f32> = activations(HEAD, 1, 4)
            .iter()
            .map(|v| 1.25 + 0.5 * v)
            .collect();
        let gk: Vec<f32> = activations(HEAD, 1, 5)
            .iter()
            .map(|v| 1.3 + 0.5 * v)
            .collect();
        let inp = RopeIn {
            qg,
            k: activations(HEAD, ROPE_M * N_KV, 6)
                .iter()
                .map(|v| 4.0 * v)
                .collect(),
            v: activations(HEAD, ROPE_M * N_KV, 7),
            gq,
            gk,
            table,
        };
        let pos: Vec<u32> = (0..ROPE_M)
            .map(|t| u32::try_from(ROPE_P0 + t))
            .collect::<Result<_, _>>()?;
        Ok((inp, pos))
    }

    fn rope_check(gpu: &Gpu, kern: &RopeNeoxKernels) -> Result<bool, GateError> {
        let (inp, pos) = rope_inputs()?;
        let shape = RopeShape {
            head: HEAD,
            n_head: N_HEAD,
            n_kv: N_KV,
            ctx: ROPE_CTX,
            eps: EPS,
        };
        let exact =
            rope_gate::check::<HEAD, ROT, { 2 * HEAD }>(gpu, &inp, &pos, shape, LAYER, |p, f| {
                rope_run(kern, gpu.stream(), &inp, p, f)
            })?;
        let overflow =
            rope_gate::check_overflow::<HEAD>(gpu, &inp, &pos, shape, LAYER, |i, p, f| {
                rope_run(kern, gpu.stream(), i, p, f)
            })?;
        let keys = rope_keys_alone(gpu, kern, (&inp, &pos), shape)?;
        Ok(exact && overflow && keys && cache_value_check(gpu, kern)?)
    }

    /// Clause 1's launch at no query head (`n_head` 0, a store's append): over
    /// the same inputs it turns the keys in place and appends the key and
    /// value rows the launch with its query heads does, bit for bit, and writes
    /// no query (the query rows keep their zero fill). A refusal is the
    /// clause's red line.
    fn rope_keys_alone(
        gpu: &Gpu,
        kern: &RopeNeoxKernels,
        (inp, pos): (&RopeIn, &[u32]),
        shape: RopeShape,
    ) -> Result<bool, GateError> {
        let unl = gpu.unlabelled_sink();
        let full = rope_run(kern, gpu.stream(), inp, pos, unl)?;
        let keys = rope_gate::run(gpu.stream(), inp, pos, shape, unl, |s, args| {
            // SAFETY: rope_gate::run checks the host positions are distinct before enqueue.
            unsafe {
                kern.enqueue_head_norm_neox_append_256(s, PartialNeoxArgs { n_head: 0, ..args })
            }
        });
        let keys = match keys {
            Ok(keys) => keys,
            Err(e) => {
                println!("rope keys alone: the launch at no query head refused: {e} FAIL");
                return Ok(false);
            }
        };
        let same = bits_equal(&keys.k, &full.k) && keys.ck == full.ck && keys.cv == full.cv;
        let no_query = keys.q.iter().all(|v| v.to_bits() == 0);
        let pass = same && no_query && gpu.fault()?.is_none();
        println!(
            "rope keys alone: m={} at no query head, the keys in place and both planes the \
             launch's with {} query heads bit for bit {same}, no query written {no_query} {}",
            pos.len(),
            shape.n_head,
            verdict(pass)
        );
        Ok(pass)
    }

    /// A store-only append refuses non-finite and overflowing cache values,
    /// leaving every other cache bit equal to the finite boundary run.
    fn cache_value_check(gpu: &Gpu, kern: &RopeNeoxKernels) -> Result<bool, GateError> {
        let (mut inp, _) = rope_inputs()?;
        inp.k.fill(1.0);
        inp.gk.fill(1.0);
        let boundary = [
            0.0,
            -0.0,
            65504.0,
            -65504.0,
            65519.0,
            -65519.0,
            f32::from_bits(0x3380_0000),
            f32::from_bits(0x3300_0000),
        ];
        for (i, v) in inp.v.iter_mut().enumerate() {
            *v = boundary[i % boundary.len()];
        }
        let pos = vec![0];
        let shape = RopeShape {
            head: HEAD,
            n_head: N_HEAD,
            n_kv: N_KV,
            ctx: ROPE_CTX,
            eps: 0.0,
        };
        let run = |inp: &RopeIn, fault| {
            rope_gate::run(gpu.stream(), inp, &pos, shape, fault, |s, args| {
                // SAFETY: the single token owns its cache position.
                unsafe {
                    kern.enqueue_head_norm_neox_append_256(s, PartialNeoxArgs { n_head: 0, ..args })
                }
            })
        };
        let clean = run(&inp, gpu.unlabelled_sink())?;
        let want = rope_gate::expected::<HEAD, ROT, QG_HEAD>(&inp, &pos, shape);
        let exact = clean.ck == want.ck && clean.cv == want.cv && gpu.fault()?.is_none();
        println!(
            "rope f16 cache finite boundaries: store-only cache bit_exact_host={exact} {}",
            verdict(exact)
        );
        let mut ok = exact;
        for key in [false, true] {
            for dim in [64, 192] {
                for (name, bad) in [
                    ("NaN", f32::NAN),
                    ("Inf", f32::INFINITY),
                    ("65520", 65520.0),
                    ("-65520", -65520.0),
                ] {
                    let mut bad_in = inp.clone();
                    if key {
                        bad_in.gk[dim] = bad;
                    } else {
                        bad_in.v[dim] = bad;
                    }
                    let before = gpu.fault()?;
                    let out = run(&bad_in, gpu.layer_sink(LAYER)?)?;
                    let raised = gpu.take_fault()?;
                    let fault = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::CacheValue));
                    let mut ck = clean.ck.clone();
                    let mut cv = clean.cv.clone();
                    let mut marked = true;
                    if key {
                        for h in 0..N_KV {
                            let at = h * ROPE_CTX * HEAD + dim;
                            marked &= half_to_f32(out.ck[at]).is_nan();
                            ck[at] = out.ck[at];
                        }
                    } else {
                        marked = half_to_f32(out.cv[dim]).is_nan();
                        cv[dim] = out.cv[dim];
                    }
                    let others = out.ck == ck && out.cv == cv;
                    let pass = before.is_none() && raised == fault && marked && others;
                    println!(
                        "rope f16 cache fault: key={key} dim={dim} {name} word={raised:?} \
                        want={fault:?} NaN={marked} other_bits={others} {}",
                        verdict(pass)
                    );
                    ok &= pass;
                }
            }
        }
        Ok(generic_cache_value_check(gpu)? && ok)
    }

    /// The shared decode writer checks valid-position values without touching
    /// neighbouring lanes or rows, including a multi-block, two-row append.
    fn generic_cache_value_check(gpu: &Gpu) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let (rows, width, m, pos) = (5usize, 257usize, 2usize, 2usize);
        let pos_buf = DeviceBuffer::from_host(stream, &[u32::try_from(pos)?])?;
        let boundary = [0.0, -0.0, 65504.0, -65504.0, 65519.0, -65519.0];
        let clean: Vec<f32> = (0..m * width)
            .map(|i| boundary[i % boundary.len()])
            .collect();
        let sentinel = vec![SENTINEL; rows * width];
        let mut ok = true;
        for (name, bad) in [
            ("finite", None),
            ("NaN", Some(f32::NAN)),
            ("Inf", Some(f32::INFINITY)),
            ("-Inf", Some(f32::NEG_INFINITY)),
            ("65520", Some(65520.0)),
            ("-65520", Some(-65520.0)),
        ] {
            let mut input = clean.clone();
            let lane = width + 1;
            if let Some(value) = bad {
                input[lane] = value;
            }
            let src = DeviceBuffer::from_host(stream, &input)?;
            let mut cache = DeviceTensor::<u16>::zeroed(stream, rows, width)?;
            cache.buf_mut().copy_from_host(stream, &sentinel)?;
            let before = gpu.fault()?;
            gpu.flash().enqueue_kv_append_pos_buf(
                stream,
                &src,
                &pos_buf,
                &mut cache,
                m,
                gpu.layer_sink(LAYER)?,
            )?;
            stream.synchronize()?;
            let out = cache.buf().to_host_vec(stream)?;
            let raised = gpu.take_fault()?;
            let layer = u32::try_from(LAYER)?;
            let fault = bad.map(|_| Fault::at(layer, FaultSite::CacheValue));
            let at = pos * width + lane;
            let mut want = sentinel.clone();
            for (i, &value) in clean.iter().enumerate() {
                want[pos * width + i] = f32_to_f16_bits(value);
            }
            let marked = bad.is_none() || half_to_f32(out[at]).is_nan();
            if bad.is_some() {
                want[at] = out[at];
            }
            let others = out == want;
            let pass = before.is_none() && raised == fault && marked && others;
            println!(
                "generic f16 cache {name}: word={raised:?} want={fault:?} \
                 NaN={marked} other_bits={others} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// The q8_0 append's launch (`head_norm_neox_append_256_q8`) read back:
    /// [`RopeOut`]'s four planes in place of its two.
    struct RopeQ8Out {
        q: Vec<f32>,
        k: Vec<f32>,
        kq: Vec<u32>,
        kd: Vec<u16>,
        vq: Vec<u32>,
        vd: Vec<u16>,
    }

    fn rope_q8_run(
        kern: &RopeNeoxKernels,
        stream: &CudaStream,
        inp: &RopeIn,
        pos: &[u32],
        fault: FaultSink,
    ) -> Result<RopeQ8Out, GateError> {
        use bloomery_gpu::rope_neox::PartialNeoxQ8Args;
        rope_gate::check_cache_positions(pos, ROPE_CTX, ROPE_CTX)?;
        let m = pos.len();
        let qg = DeviceBuffer::from_host(stream, &inp.qg)?;
        let mut q = DeviceBuffer::from_host(stream, &vec![0.0f32; m * N_HEAD * HEAD])?;
        let mut k = DeviceBuffer::from_host(stream, &inp.k)?;
        let v = DeviceBuffer::from_host(stream, &inp.v)?;
        let gq = DeviceBuffer::from_host(stream, &inp.gq)?;
        let gk = DeviceBuffer::from_host(stream, &inp.gk)?;
        let table = DeviceBuffer::from_host(stream, &inp.table)?;
        let posd = DeviceBuffer::from_host(stream, pos)?;
        let (words, scales) = q8_plane_lens(HEAD, N_KV, ROPE_CTX);
        let codes = vec![SENTINEL_Q8_CODE; words];
        let sc = vec![SENTINEL_Q8_SCALE; scales];
        let mut kq = DeviceBuffer::from_host(stream, &codes)?;
        let mut kd = DeviceBuffer::from_host(stream, &sc)?;
        let mut vq = DeviceBuffer::from_host(stream, &codes)?;
        let mut vd = DeviceBuffer::from_host(stream, &sc)?;
        // SAFETY: check_cache_positions checked distinct cache-valid positions before upload.
        unsafe {
            kern.enqueue_head_norm_neox_append_256_q8(
                stream,
                PartialNeoxQ8Args {
                    qg: &qg,
                    q: &mut q,
                    k: &mut k,
                    v: &v,
                    gq: &gq,
                    gk: &gk,
                    table: &table,
                    pos: &posd,
                    eps: EPS,
                    n_head: N_HEAD,
                    n_kv: N_KV,
                    ctx: ROPE_CTX,
                    m,
                    fault,
                    kq: &mut kq,
                    kd: &mut kd,
                    vq: &mut vq,
                    vd: &mut vd,
                },
            )
        }?;
        stream.synchronize()?;
        Ok(RopeQ8Out {
            q: q.to_host_vec(stream)?,
            k: k.to_host_vec(stream)?,
            kq: kq.to_host_vec(stream)?,
            kd: kd.to_host_vec(stream)?,
            vq: vq.to_host_vec(stream)?,
            vd: vd.to_host_vec(stream)?,
        })
    }

    /// The q8_0 append's expected planes ([`rope_gate::expected`]'s rows through
    /// `quantize_q8_0` and `q8_0_planes`, every other slot the sentinel).
    fn rope_q8_host(inp: &RopeIn, pos: &[u32]) -> (Vec<u32>, Vec<u16>, Vec<u32>, Vec<u16>) {
        let (words, scales) = q8_plane_lens(HEAD, N_KV, ROPE_CTX);
        let mut kq = vec![SENTINEL_Q8_CODE; words];
        let mut kd = vec![SENTINEL_Q8_SCALE; scales];
        let mut vq = kq.clone();
        let mut vd = kd.clone();
        let pack = |vals: &[f32], q: &mut [u32], d: &mut [u16], row: usize| {
            let blocks: Vec<Q8Block> = vals.chunks(32).map(quantize_q8_0).collect();
            let (qs, ds) = q8_0_planes(&blocks);
            q[row * (HEAD / 4)..row * (HEAD / 4) + qs.len()].copy_from_slice(&qs);
            d[row * (HEAD / 32)..row * (HEAD / 32) + ds.len()].copy_from_slice(&ds);
        };
        for (t, &p) in pos.iter().enumerate() {
            let p = p as usize;
            let cs = &inp.table[p * ROT..(p + 1) * ROT];
            for j in 0..N_KV {
                let at = (t * N_KV + j) * HEAD;
                let y = neox_head::<HEAD, ROT>(&inp.k[at..at + HEAD], &inp.gk, cs, EPS);
                let row = j * ROPE_CTX + p;
                pack(&y, &mut kq, &mut kd, row);
                pack(&inp.v[at..at + HEAD], &mut vq, &mut vd, row);
            }
        }
        (kq, kd, vq, vd)
    }

    /// The q8_0 append clause (module doc): whether it held.
    fn rope_q8_check(gpu: &Gpu, kern: &RopeNeoxKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let (inp, pos) = rope_inputs()?;
        let unl = gpu.unlabelled_sink();
        let f16 = rope_run(kern, stream, &inp, &pos, unl)?;
        let a = rope_q8_run(kern, stream, &inp, &pos, unl)?;
        let b = rope_q8_run(kern, stream, &inp, &pos, unl)?;
        // The prefix the two entries share: the heads bit for bit.
        let heads = bits_equal(&a.q, &f16.q) && bits_equal(&a.k, &f16.k);
        let (wkq, wkd, wvq, wvd) = rope_q8_host(&inp, &pos);
        let planes = a.kq == wkq && a.kd == wkd && a.vq == wvq && a.vd == wvd;
        let rerun = bits_equal(&a.q, &b.q)
            && bits_equal(&a.k, &b.k)
            && a.kq == b.kq
            && a.kd == b.kd
            && a.vq == b.vq
            && a.vd == b.vd;
        let pass = heads && planes && rerun;
        println!(
            "rope q8 m={ROPE_M} positions {ROPE_P0}.. ctx={ROPE_CTX} head {HEAD} rot {ROT}: q/k \
             the f16 append's bits {heads} planes_exact={planes} rerun={rerun} {}",
            verdict(pass)
        );

        // A value row holding a NaN: the block that holds it refused.
        let (bad_t, bad_j, bad_val) = (2usize, 1usize, 200usize);
        let bad_block = bad_val / 32;
        let mut bad_inp = inp.clone();
        bad_inp.v[(bad_t * N_KV + bad_j) * HEAD + bad_val] = f32::NAN;
        let before = gpu.fault()?;
        let sink = gpu.layer_sink(LAYER)?;
        let bad = rope_q8_run(kern, stream, &bad_inp, &pos, sink)?;
        let raised = gpu.take_fault()?;
        let want_fault = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::KvQuant));
        let row = bad_j * ROPE_CTX + pos[bad_t] as usize;
        let (mut wvq, mut wvd) = (a.vq.clone(), a.vd.clone());
        wvq[row * (HEAD / 4) + 8 * bad_block..row * (HEAD / 4) + 8 * (bad_block + 1)].fill(0);
        wvd[row * (HEAD / 32) + bad_block] = f32_to_f16_bits(f32::NAN);
        let others = bad.kq == a.kq
            && bad.kd == a.kd
            && bits_equal(&bad.q, &a.q)
            && bits_equal(&bad.k, &a.k);
        let refused = bad.vq == wvq && bad.vd == wvd;
        let again = rope_q8_run(kern, stream, &inp, &pos, unl)?;
        let clean_after = gpu.fault()?.is_none() && bits_equal(&again.q, &a.q) && again.vd == a.vd;
        let fault_ok = before.is_none() && raised == want_fault && others && refused && clean_after;
        println!(
            "rope q8 fault: token {bad_t} head {bad_j} value {bad_val} NaN, layer {LAYER}: word \
             {raised:?} (want {want_fault:?}), the block a NaN scale and zero codes {refused}, \
             every other bit the clean run's {others}, clean rerun and word clean {clean_after} {}",
            verdict(fault_ok)
        );
        Ok(pass && fault_ok)
    }

    // ------------------------------------------------------- the band

    /// The exact attention of one head in f64, and each kernel's bound.
    struct Exact {
        o: Vec<f64>,
        bound_scalar: Vec<f64>,
        bound_mma: Vec<f64>,
        bound_pref: Vec<f64>,
    }

    /// `gate_qwen3moe_flash`'s model at a head of [`HEAD`] (module doc):
    /// `q` one head's query, `kh`/`vh` its key head's first `n` rows.
    fn exact(q: &[f32], kh: &[f32], vh: &[f32], n: usize, scale: f32) -> Exact {
        exact_at(HEAD, q, kh, vh, n, scale)
    }

    /// [`exact`] at a head of `head` values (128 for clauses 17–19).
    fn exact_at(head: usize, q: &[f32], kh: &[f32], vh: &[f32], n: usize, scale: f32) -> Exact {
        let ex = exact_attn(q, kh, vh, head, n, scale);
        let bound_pref = prefill_bound(&ex, vh, head, PREF_TILE, 0);
        let ExactAttn {
            o,
            a,
            a16,
            pb,
            x,
            xmax,
            ..
        } = ex;
        // The cut read through `seg_span`: at or below 5,120 keys (every
        // count but the deep clause's dense ones) span = SEG_KEYS and segs
        // = `n.div_ceil(SEG_KEYS)`, the 64-key cut's bound value for value.
        let span = seg_span(n, SEGMENTS, SEG_KEYS);
        let segs = n.div_ceil(span);
        let r_ours = (n.div_ceil(KEY_TILE) + segs) as f64;
        // The scalar dot: 64 fused multiply-adds per rotating partial, two
        // combine levels, the scale.
        let es_o = gamma(head / 4 + 3);
        // Each half's tensor-core chain, their sum, and the query's f16.
        let es_m = 2f64.powi(-11) + 2.0 * gamma(head + 2);
        let acc_o = gamma(span + segs + 8);
        let mut bo = vec![0.0f64; head];
        let mut bm = vec![0.0f64; head];
        for d in 0..head {
            let (mut t_o, mut t_m, mut pv) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..n {
                let v = f64::from(vh[j * head + d]);
                let dev = (v - o[d]).abs();
                let ee = 4.0 * U + 2.0 * U * x[j];
                t_o += pb[j] * (es_o * a[j] + ee + 4.0 * U * r_ours + 2.0 * U * xmax) * dev;
                t_m += pb[j] * (es_m * a16[j] + ee + 4.0 * U * r_ours + 2.0 * U * xmax) * dev;
                pv += pb[j] * v.abs();
            }
            bo[d] = t_o + acc_o * (pv + o[d].abs()) + 2.0 * U * o[d].abs();
            bm[d] = t_m + acc_o * (pv + o[d].abs()) + 2.0 * U * o[d].abs();
        }
        Exact {
            o,
            bound_scalar: bo,
            bound_mma: bm,
            bound_pref,
        }
    }

    /// Which bound a band check reads.
    #[derive(Clone, Copy)]
    enum Pass {
        Scalar,
        Mma,
        Prefill,
    }

    impl Pass {
        fn name(self) -> &'static str {
            match self {
                Pass::Scalar => "scalar",
                Pass::Mma => "mma",
                Pass::Prefill => "prefill",
            }
        }
    }

    /// The exact attention of every (row, head) of a launch, in the order the
    /// launch writes them: `q` holds the rows' `sh.n_head` query heads
    /// token-major, head `h` reading key head `h / sh.group()`, `counts[t]`
    /// row `t`'s keys. Computed once for every pass [`judge`] reads it under.
    fn exact_rows(sh: Shape, q: &[f32], counts: &[usize], cache: &HostCache) -> Vec<Exact> {
        par_map(counts.len() * sh.n_head, |i| {
            let (t, h) = (i / sh.n_head, i % sh.n_head);
            let n = counts[t];
            let plane = (h / sh.group()) * cache.ctx * HEAD;
            exact(
                &q[i * HEAD..(i + 1) * HEAD],
                &cache.kf[plane..plane + n * HEAD],
                &cache.vf[plane..plane + n * HEAD],
                n,
                scale(),
            )
        })
    }

    /// Every value of `y` against its exact value under `pass`'s bound,
    /// `exacts` the launch's (row, head) units in `y`'s order. Returns whether
    /// every value is within its bound and the largest measured over bound.
    fn judge(exacts: &[Exact], y: &[f32], pass: Pass) -> (bool, f64) {
        judge_at(HEAD, exacts, y, pass)
    }

    /// [`judge`] at a head of `head` values.
    fn judge_at(head: usize, exacts: &[Exact], y: &[f32], pass: Pass) -> (bool, f64) {
        let (mut ok, mut worst) = (true, 0.0f64);
        for (i, ex) in exacts.iter().enumerate() {
            let bound = match pass {
                Pass::Scalar => &ex.bound_scalar,
                Pass::Mma => &ex.bound_mma,
                Pass::Prefill => &ex.bound_pref,
            };
            for d in 0..head {
                let e = (f64::from(y[i * head + d]) - ex.o[d]).abs();
                worst = worst.max(e / bound[d]);
                ok &= e <= bound[d];
            }
        }
        (ok, worst)
    }

    // ---------------------------------------------------------- decode

    /// One decode launch of `n_keys.len()` rows through `sh`'s entry, into
    /// fresh scratch, read back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernels, the stream and sink, the layout, the rows, the cache and its height, the pass"
    )]
    fn run_dec(
        k: &FlashGqaKernels,
        stream: &CudaStream,
        fault: FaultSink,
        sh: Shape,
        q: &[f32],
        n_keys: &[u32],
        (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        ctx: usize,
        mma: bool,
    ) -> Result<Vec<f32>, GateError> {
        let m = n_keys.len();
        let qd = DeviceBuffer::from_host(stream, q)?;
        let nk = DeviceBuffer::from_host(stream, n_keys)?;
        let mut pv = DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(m, sh.n_head))?;
        let mut pms = DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(m, sh.n_head))?;
        let mut y = DeviceBuffer::<f32>::zeroed(stream, m * sh.width())?;
        enqueue_dec(
            k,
            stream,
            sh,
            GqaArgs {
                q: &qd,
                kc,
                vc,
                n_keys: &nk,
                scale: scale(),
                n_kv: N_KV,
                ctx,
                m,
                part_v: &mut pv,
                part_ms: &mut pms,
                fault,
                y: &mut y,
            },
            mma,
        )?;
        stream.synchronize()?;
        Ok(y.to_host_vec(stream)?)
    }

    /// The decode clause (module doc, 2) at `sh`: `keys` the one-row
    /// launches' counts.
    fn decode_check(
        gpu: &Gpu,
        k: &FlashGqaKernels,
        sh: Shape,
        keys: &[usize],
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let w = sh.width();
        let tag = sh.tag();
        let mut ok = true;
        for (i, &live) in keys.iter().enumerate() {
            let ctx = live + PAD;
            let seed = 100 + 10 * u32::try_from(i)?;
            let c = cache(stream, HEAD, N_KV, ctx, live, seed)?;
            let q: Vec<f32> = activations(HEAD, sh.n_head, seed + 5)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let nk = [u32::try_from(live)?];
            let exacts = exact_rows(sh, &q, &[live], &c.host);
            for (pass, mma) in [(Pass::Scalar, false), (Pass::Mma, true)] {
                let y = run_dec(k, stream, unl, sh, &q, &nk, (&c.kc, &c.vc), ctx, mma)?;
                let y2 = run_dec(k, stream, unl, sh, &q, &nk, (&c.kc, &c.vc), ctx, mma)?;
                let yn = run_dec(k, stream, unl, sh, &q, &nk, (&c.kn, &c.vn), ctx, mma)?;
                let (rerun, nan_same) = (bits_equal(&y, &y2), bits_equal(&y, &yn));
                let (band, worst) = judge(&exacts, &y, pass);
                let pass_ok = band && rerun && nan_same;
                println!(
                    "decode{tag} pass={} keys={live} ctx={ctx} segments={} span={} \
                     live_segments={}: measured/bound \
                     {worst:.3e} band={band} rerun={rerun} nan_padding_same={nan_same} {}",
                    pass.name(),
                    SEGMENTS,
                    seg_span(live, SEGMENTS, SEG_KEYS),
                    live.div_ceil(seg_span(live, SEGMENTS, SEG_KEYS)),
                    verdict(pass_ok)
                );
                ok &= pass_ok;
            }
        }

        // Eight rows in one launch at counts spread over a 1025-key cache,
        // row t the query with its heads rotated by t.
        let live = 1025usize;
        let ctx = live + PAD;
        let c = cache(stream, HEAD, N_KV, ctx, live, 300)?;
        let q1 = activations(HEAD, sh.n_head, 305);
        let rows: Vec<f32> = (0..ROWS)
            .flat_map(|t| {
                let q1 = &q1;
                (0..sh.n_head).flat_map(move |h| {
                    q1[((h + t) % sh.n_head) * HEAD..][..HEAD]
                        .iter()
                        .map(|v| v * SEED_Q_SCALE)
                })
            })
            .collect();
        let counts: Vec<u32> = (0..ROWS)
            .map(|t| u32::try_from(1 + t * (live - 1) / (ROWS - 1)))
            .collect::<Result<_, _>>()?;
        for mma in [false, true] {
            let name = if mma { "mma" } else { "scalar" };
            let all = run_dec(k, stream, unl, sh, &rows, &counts, (&c.kc, &c.vc), ctx, mma)?;
            let mut alone = true;
            for t in 0..ROWS {
                let one = run_dec(
                    k,
                    stream,
                    unl,
                    sh,
                    &rows[t * w..(t + 1) * w],
                    &counts[t..=t],
                    (&c.kc, &c.vc),
                    ctx,
                    mma,
                )?;
                alone &= bits_equal(&all[t * w..(t + 1) * w], &one);
            }
            println!(
                "decode{tag} rows pass={name} m={ROWS} keys={counts:?} ctx={ctx}: each row = its \
                 one-row launch bit for bit {}",
                verdict(alone)
            );
            ok &= alone;

            // Row 3's count past the cache and row 5's zero, labelled.
            let (bad_hi, bad_zero) = (3usize, 5usize);
            let mut bad = counts.clone();
            bad[bad_hi] = u32::try_from(ctx + 1)?;
            bad[bad_zero] = 0;
            let before = gpu.fault()?;
            let yb = run_dec(
                k,
                stream,
                gpu.layer_sink(LAYER)?,
                sh,
                &rows,
                &bad,
                (&c.kc, &c.vc),
                ctx,
                mma,
            )?;
            let raised = gpu.take_fault()?;
            let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::KeyCount));
            let mut others = true;
            let mut nan = true;
            for r in 0..ROWS {
                let (a, b) = (&all[r * w..(r + 1) * w], &yb[r * w..(r + 1) * w]);
                if r == bad_hi || r == bad_zero {
                    nan &= b.iter().all(|v| v.is_nan());
                } else {
                    others &= bits_equal(a, b);
                }
            }
            let fault_ok = before.is_none() && raised == want && nan && others;
            println!(
                "decode{tag} fault pass={name}: counts {} and 0 at rows {bad_hi}, {bad_zero}: word \
                 {raised:?} (want {want:?}), those rows NaN {nan}, other rows bit-identical {others} {}",
                ctx + 1,
                verdict(fault_ok)
            );
            ok &= fault_ok;

            // The captured launch: two nodes, the eager bits.
            let qd = DeviceBuffer::from_host(stream, &rows)?;
            let nk = DeviceBuffer::from_host(stream, &counts)?;
            let mut pv = DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(ROWS, sh.n_head))?;
            let mut pms = DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(ROWS, sh.n_head))?;
            let mut yg = DeviceBuffer::<f32>::zeroed(stream, ROWS * w)?;
            let graph = gpu.capture(|s| {
                enqueue_dec(
                    k,
                    s,
                    sh,
                    GqaArgs {
                        q: &qd,
                        kc: &c.kc,
                        vc: &c.vc,
                        n_keys: &nk,
                        scale: scale(),
                        n_kv: N_KV,
                        ctx,
                        m: ROWS,
                        part_v: &mut pv,
                        part_ms: &mut pms,
                        fault: gpu.unlabelled_sink(),
                        y: &mut yg,
                    },
                    mma,
                )
            })?;
            graph.launch(stream)?;
            stream.synchronize()?;
            let same = bits_equal(&yg.to_host_vec(stream)?, &all);
            let nodes = graph.node_count();
            let graph_ok = same && nodes == 2;
            println!(
                "decode{tag} graph pass={name} m={ROWS}: eager_vs_graph_bit_identical={same} \
                 graph_nodes={nodes} {}",
                verdict(graph_ok)
            );
            ok &= graph_ok;

            // A group the pack-of-four entry is not built for: 26 heads over
            // two key heads, refused by name before any launch.
            if sh.pack4 {
                let n_head = sh.n_head + 2;
                let r = k.enqueue_pass_256_p4(
                    stream,
                    GqaArgs {
                        q: &qd,
                        kc: &c.kc,
                        vc: &c.vc,
                        n_keys: &nk,
                        scale: scale(),
                        n_kv: N_KV,
                        ctx,
                        m: ROWS,
                        part_v: &mut pv,
                        part_ms: &mut pms,
                        fault: gpu.unlabelled_sink(),
                        y: &mut yg,
                    },
                    n_head,
                    mma,
                );
                let named = matches!(
                    r,
                    Err(GpuError::Shape {
                        what: "flash_gqa::enqueue_256_p4",
                        ..
                    })
                );
                println!(
                    "decode{tag} refusal pass={name} n_head={n_head} over n_kv={N_KV}: {} {}",
                    r.err().map_or("accepted".to_string(), |e| e.to_string()),
                    verdict(named)
                );
                ok &= named;
            }
        }
        Ok(ok)
    }

    // ----------------------------------------------------- score order

    /// The tie (module doc, 3): every head's query has equal halves, each key
    /// head's keys 0 and 1 have their halves swapped, the values are
    /// multiples of 1/256 below 8, and both rows see two keys. Returns whether
    /// the decode tensor-core pass and the prefill flash each give `(v_0 +
    /// v_1)/2` in every value.
    fn tie_check(gpu: &Gpu, k: &FlashGqaKernels, kp: &FlashGqaPrefill) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let ctx = 2 + PAD;
        let half = HEAD / 2;
        let q: Vec<f32> = activations(half, N_HEAD, 401)
            .chunks(half)
            .flat_map(|h| h.iter().chain(h.iter()).map(|v| v * SEED_Q_SCALE))
            .collect();
        let mut kb = to16(&activations(HEAD, N_KV * ctx, 402));
        let mut vb: Vec<u16> = activations(HEAD, N_KV * ctx, 403)
            .iter()
            .map(|v| f32_to_f16_bits((v * 2047.0).round() / 256.0))
            .collect();
        for j in 0..N_KV {
            let a = (j * ctx) * HEAD;
            let b = a + HEAD;
            let key_a: Vec<u16> = kb[a..a + HEAD].to_vec();
            kb[b..b + half].copy_from_slice(&key_a[half..]);
            kb[b + half..b + HEAD].copy_from_slice(&key_a[..half]);
            // Rows at or past the count are NaN: they must not be read.
            for r in 2..ctx {
                let at = (j * ctx + r) * HEAD;
                kb[at..at + HEAD].fill(NAN16);
                vb[at..at + HEAD].fill(NAN16);
            }
        }
        let want: Vec<f32> = (0..N_HEAD)
            .flat_map(|h| {
                let a = (h / GROUP) * ctx * HEAD;
                let vb = &vb;
                (0..HEAD)
                    .map(move |d| (half_to_f32(vb[a + d]) + half_to_f32(vb[a + HEAD + d])) * 0.5)
            })
            .collect();
        let kc = DeviceBuffer::from_host(stream, &kb)?;
        let vc = DeviceBuffer::from_host(stream, &vb)?;
        let unl = gpu.unlabelled_sink();
        let dec = run_dec(k, stream, unl, Q36, &q, &[2], (&kc, &vc), ctx, true)?;
        let pre = run_pref(kp, gpu, Q36, &q, &[2], (&kc, &vc), ctx)?;
        let (dec_ok, pre_ok) = (bits_equal(&dec, &want), bits_equal(&pre, &want));
        let pass = dec_ok && pre_ok;
        println!(
            "score order: {N_HEAD} heads, query halves equal, keys 0 and 1 with swapped halves, two \
             live keys: decode mma = (v0 + v1)/2 bit for bit {dec_ok}, prefill = (v0 + v1)/2 bit \
             for bit {pre_ok} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    // --------------------------------------------------------- prefill

    /// One prefill launch of `n_keys.len()` rows through `sh`'s entry, into
    /// fresh output, read back. The fault word is the caller's to read.
    fn run_pref(
        kp: &FlashGqaPrefill,
        gpu: &Gpu,
        sh: Shape,
        q: &[f32],
        n_keys: &[u32],
        (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        ctx: usize,
    ) -> Result<Vec<f32>, GateError> {
        let stream = gpu.stream();
        let qd = DeviceBuffer::from_host(stream, q)?;
        run_pref_dev(kp, gpu, sh, &qd, n_keys, (kc, vc), ctx)
    }

    fn run_pref_dev(
        kp: &FlashGqaPrefill,
        gpu: &Gpu,
        sh: Shape,
        q: &DeviceBuffer<f32>,
        n_keys: &[u32],
        (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        ctx: usize,
    ) -> Result<Vec<f32>, GateError> {
        let stream = gpu.stream();
        let t = n_keys.len();
        let nk = DeviceBuffer::from_host(stream, n_keys)?;
        let mut y = DeviceBuffer::<f32>::zeroed(stream, t * sh.width())?;
        enqueue_pref(
            kp,
            stream,
            sh,
            GqaPrefillArgs {
                q,
                kc,
                vc,
                n_keys: &nk,
                scale: scale(),
                n_head: sh.n_head,
                n_kv: N_KV,
                ctx,
                t,
                fault: gpu.unlabelled_sink(),
                y: &mut y,
            },
        )?;
        stream.synchronize()?;
        Ok(y.to_host_vec(stream)?)
    }

    /// Each row of `all` against the same row launched alone. Returns the
    /// rows that differ in any bit.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernels and card, the layout, the rows, the cache and its height, the launch"
    )]
    fn rows_alone(
        kp: &FlashGqaPrefill,
        gpu: &Gpu,
        sh: Shape,
        q: &[f32],
        counts: &[u32],
        cache: (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        ctx: usize,
        all: &[f32],
    ) -> Result<usize, GateError> {
        let w = sh.width();
        let mut differ = 0usize;
        for (t, &c) in counts.iter().enumerate() {
            let one = run_pref(kp, gpu, sh, &q[t * w..(t + 1) * w], &[c], cache, ctx)?;
            differ += usize::from(!bits_equal(&all[t * w..(t + 1) * w], &one));
        }
        Ok(differ)
    }

    /// The prefill clause (module doc, 4) at `sh`: the seeded launches
    /// `SEED_P0 × SEED_T` and then `extra` (`(p0, T)` pairs), the fault, graph
    /// and head-count refusal checks. Returns the verdict and what
    /// [`misaligned`] reads, which the caller runs last.
    fn prefill_check(
        gpu: &Gpu,
        kp: &FlashGqaPrefill,
        sh: Shape,
        extra: &[(usize, usize)],
    ) -> Result<(bool, Windows), GateError> {
        let stream = gpu.stream();
        let w = sh.width();
        let tag = sh.tag();
        let mut ok = true;
        let mut seed = 500u32;
        let seeded = SEED_P0
            .iter()
            .flat_map(|&p0| SEED_T.iter().map(move |&t| (p0, t)))
            .chain(extra.iter().copied());
        for (p0, t) in seeded {
            seed += 7;
            let ctx = p0 + t + PAD;
            let live = p0 + t;
            let c = cache(stream, HEAD, N_KV, ctx, live, seed)?;
            let q: Vec<f32> = activations(HEAD, t * sh.n_head, seed + 3)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let counts: Vec<u32> = (0..t)
                .map(|i| u32::try_from(p0 + i + 1))
                .collect::<Result<_, _>>()?;
            let y = run_pref(kp, gpu, sh, &q, &counts, (&c.kc, &c.vc), ctx)?;
            let y2 = run_pref(kp, gpu, sh, &q, &counts, (&c.kc, &c.vc), ctx)?;
            let yn = run_pref(kp, gpu, sh, &q, &counts, (&c.kn, &c.vn), ctx)?;
            let (rerun, nan_same) = (bits_equal(&y, &y2), bits_equal(&y, &yn));
            let cu: Vec<usize> = counts.iter().map(|&c| c as usize).collect();
            let (band, worst) = judge(&exact_rows(sh, &q, &cu, &c.host), &y, Pass::Prefill);
            let differ = rows_alone(kp, gpu, sh, &q, &counts, (&c.kc, &c.vc), ctx, &y)?;
            let pass = rerun && nan_same && band && differ == 0;
            println!(
                "prefill{tag} seeded T={t} p0={p0} ctx={ctx}: measured/bound {worst:.3e} \
                 band={band} rows_alone_differing={differ} rerun={rerun} \
                 nan_padding_same={nan_same} {}",
                verdict(pass)
            );
            ok &= pass;
        }

        // A count of zero and one past the cache, on a 17-row launch at 63.
        let (t, p0) = (17usize, 63usize);
        let ctx = p0 + t + PAD;
        let c = cache(stream, HEAD, N_KV, ctx, p0 + t, 91)?;
        let q = activations(HEAD, t * sh.n_head, 94);
        let clean: Vec<u32> = (0..t)
            .map(|i| u32::try_from(p0 + i + 1))
            .collect::<Result<_, _>>()?;
        let (bad_hi, bad_zero) = (3usize, 10usize);
        let mut bad = clean.clone();
        bad[bad_hi] = u32::try_from(ctx + 1)?;
        bad[bad_zero] = 0;
        let before = gpu.fault()?;
        let y = run_pref(kp, gpu, sh, &q, &clean, (&c.kc, &c.vc), ctx)?;
        let after_clean = gpu.fault()?;
        let yb = run_pref(kp, gpu, sh, &q, &bad, (&c.kc, &c.vc), ctx)?;
        let raised = gpu.take_fault()?;
        let mut others = true;
        let mut nan = true;
        for r in 0..t {
            let (a, b) = (&y[r * w..(r + 1) * w], &yb[r * w..(r + 1) * w]);
            if r == bad_hi || r == bad_zero {
                nan &= b.iter().all(|v| v.is_nan());
            } else {
                others &= bits_equal(a, b);
            }
        }
        let want = Fault::at(LAYER_NONE, FaultSite::KeyCount);
        let fault_ok =
            before.is_none() && after_clean.is_none() && raised == Some(want) && nan && others;
        println!(
            "prefill{tag} fault: counts {} (past ctx {ctx}) and 0 at rows {bad_hi}, {bad_zero}: \
             word {raised:?} (want {want:?}), those rows NaN {nan}, other rows bit-identical \
             {others} {}",
            ctx + 1,
            verdict(fault_ok)
        );
        ok &= fault_ok;

        // The captured launch: one node, the eager bits.
        let qd = DeviceBuffer::from_host(stream, &q)?;
        let nk = DeviceBuffer::from_host(stream, &clean)?;
        let mut yg = DeviceBuffer::<f32>::zeroed(stream, t * w)?;
        let graph = gpu.capture(|s| {
            enqueue_pref(
                kp,
                s,
                sh,
                GqaPrefillArgs {
                    q: &qd,
                    kc: &c.kc,
                    vc: &c.vc,
                    n_keys: &nk,
                    scale: scale(),
                    n_head: sh.n_head,
                    n_kv: N_KV,
                    ctx,
                    t,
                    fault: gpu.unlabelled_sink(),
                    y: &mut yg,
                },
            )
        })?;
        graph.launch(stream)?;
        stream.synchronize()?;
        let same = bits_equal(&yg.to_host_vec(stream)?, &y);
        let nodes = graph.node_count();
        let graph_ok = same && nodes == 1;
        println!(
            "prefill{tag} graph T={t} p0={p0}: eager_vs_graph_bit_identical={same} \
             graph_nodes={nodes} {}",
            verdict(graph_ok)
        );
        ok &= graph_ok;

        // A head count the kernel is not built for.
        let mut yr = DeviceBuffer::<f32>::zeroed(stream, t * w)?;
        let refused = enqueue_pref(
            kp,
            stream,
            sh,
            GqaPrefillArgs {
                q: &qd,
                kc: &c.kc,
                vc: &c.vc,
                n_keys: &nk,
                scale: scale(),
                n_head: sh.n_head - 1,
                n_kv: N_KV,
                ctx,
                t,
                fault: gpu.unlabelled_sink(),
                y: &mut yr,
            },
        );
        let refuse_ok =
            matches!(refused, Err(GpuError::Shape { what, .. }) if what == sh.pref_what());
        println!(
            "prefill{tag} refusal n_head={} over n_kv={N_KV}: {} {}",
            sh.n_head - 1,
            refused
                .err()
                .map_or("accepted".to_string(), |e| e.to_string()),
            verdict(refuse_ok)
        );
        ok &= refuse_ok;
        let win = Windows {
            q,
            kb: c.kb,
            vb: c.vb,
            clean,
            y,
            ctx,
        };
        Ok((ok, win))
    }

    /// The grid clause's tall height: past every count the decode clauses
    /// hold, under the 65,537-key count the deep clause walks.
    const GRID_TALL_CTX: usize = 65_536;

    /// `planes` — [`N_KV`] planes of `ctx` rows of `per_row` values — as
    /// planes of `tall` rows: each plane's first `live` rows its first rows,
    /// `fill` in the rest.
    fn tall_planes<T: Copy>(
        planes: &[T],
        per_row: usize,
        (ctx, live, tall): (usize, usize, usize),
        fill: T,
    ) -> Vec<T> {
        let mut out = vec![fill; N_KV * tall * per_row];
        for kh in 0..N_KV {
            let (from, to) = (kh * ctx * per_row, kh * tall * per_row);
            out[to..to + live * per_row].copy_from_slice(&planes[from..from + live * per_row]);
        }
        out
    }

    /// The grid clause (module doc, 2): every decode launcher's segment grid
    /// at its clause's height and at [`GRID_TALL_CTX`] — `n_kv · packs ·
    /// SEGMENTS` blocks, the merge's `n_head`, the outputs the same bits.
    /// The tall planes hold the clause cache's live rows in their first rows
    /// and NaN (the q8 sentinel bits) in the rest. The eight-head entries
    /// both passes, the pack-of-four entries at 24/2 both passes, the pack
    /// of two (24/2, its only pass) and the q8 tensor-core twin of the
    /// eight-head entry.
    fn grid_heights_check(gpu: &Gpu, k: &FlashGqaKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let (live, seed) = (1025usize, 500u32);
        let short = live + PAD;
        let rows = (short, live, GRID_TALL_CTX);
        let c = cache(stream, HEAD, N_KV, short, live, seed)?;
        let c8 = cache_q8(stream, short, live, seed)?;
        let (kt, vt) = (
            DeviceBuffer::from_host(stream, &tall_planes(&c.kb, HEAD, rows, NAN16))?,
            DeviceBuffer::from_host(stream, &tall_planes(&c.vb, HEAD, rows, NAN16))?,
        );
        let codes = |b: &DeviceBuffer<u32>| -> Result<DeviceBuffer<u32>, GateError> {
            let t = tall_planes(&b.to_host_vec(stream)?, HEAD / 4, rows, SENTINEL_Q8_CODE);
            Ok(DeviceBuffer::from_host(stream, &t)?)
        };
        let scales = |b: &DeviceBuffer<u16>| -> Result<DeviceBuffer<u16>, GateError> {
            let t = tall_planes(&b.to_host_vec(stream)?, HEAD / 32, rows, SENTINEL_Q8_SCALE);
            Ok(DeviceBuffer::from_host(stream, &t)?)
        };
        let (kqt, kdt, vqt, vdt) = (
            codes(&c8.kq)?,
            scales(&c8.kd)?,
            codes(&c8.vq)?,
            scales(&c8.vd)?,
        );
        let q: Vec<f32> = activations(HEAD, N_HEAD_Q38, seed + 5)
            .iter()
            .map(|v| v * SEED_Q_SCALE)
            .collect();
        let qd = DeviceBuffer::from_host(stream, &q)?;
        let q36 = DeviceBuffer::from_host(stream, &q[..N_HEAD * HEAD])?;
        let nk = DeviceBuffer::from_host(stream, &[u32::try_from(live)?])?;
        // (tag, n_head, entry, mma, q8): entry 0 the eight-head `_256` (the
        // q8 arm's only form), 1 the `_p4`, 2 the `_p2`.
        let arms: [(&str, usize, u8, bool, bool); 6] = [
            ("", N_HEAD, 0, false, false),
            ("", N_HEAD, 0, true, false),
            (" p4 24/2", N_HEAD_Q38, 1, false, false),
            (" p4 24/2", N_HEAD_Q38, 1, true, false),
            (" p2 24/2", N_HEAD_Q38, 2, false, false),
            (" q8", N_HEAD, 0, true, true),
        ];
        let mut ok = true;
        for &(tag, n_head, entry, mma, q8) in &arms {
            let pack = [GROUP, PACK_4, PACK_2][usize::from(entry)];
            let packs = n_head / (N_KV * pack);
            let want_seg = [u32::try_from(N_KV * packs * SEGMENTS)?, 1, 1];
            let want_merge = [u32::try_from(n_head)?, 1, 1];
            let mut outs = Vec::with_capacity(2);
            let mut grids = Vec::with_capacity(2);
            for ctx in [short, GRID_TALL_CTX] {
                let tall = ctx == GRID_TALL_CTX;
                let (mut pv, mut pms, mut y) = (
                    DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(1, n_head))?,
                    DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(1, n_head))?,
                    DeviceBuffer::<f32>::zeroed(stream, n_head * HEAD)?,
                );
                let graph = gpu.capture(|s| {
                    if q8 {
                        let (kq, kd, vq, vd) = if tall {
                            (&kqt, &kdt, &vqt, &vdt)
                        } else {
                            (&c8.kq, &c8.kd, &c8.vq, &c8.vd)
                        };
                        k.enqueue_pass_256_q8(
                            s,
                            GqaQ8Args {
                                q: &q36,
                                kq,
                                kd,
                                vq,
                                vd,
                                n_keys: &nk,
                                scale: scale(),
                                n_kv: N_KV,
                                ctx,
                                m: 1,
                                part_v: &mut pv,
                                part_ms: &mut pms,
                                fault: gpu.unlabelled_sink(),
                                y: &mut y,
                            },
                        )
                    } else {
                        let (kc, vc) = if tall { (&kt, &vt) } else { (&c.kc, &c.vc) };
                        let a = GqaArgs {
                            q: if n_head == N_HEAD { &q36 } else { &qd },
                            kc,
                            vc,
                            n_keys: &nk,
                            scale: scale(),
                            n_kv: N_KV,
                            ctx,
                            m: 1,
                            part_v: &mut pv,
                            part_ms: &mut pms,
                            fault: gpu.unlabelled_sink(),
                            y: &mut y,
                        };
                        match entry {
                            1 => k.enqueue_pass_256_p4(s, a, n_head, mma),
                            2 => k.enqueue_pass_256_p2(s, a, n_head),
                            _ => k.enqueue_pass_256(s, a, mma),
                        }
                    }
                })?;
                graph.launch(stream)?;
                stream.synchronize()?;
                let nodes = graph.nodes()?;
                let grid = |prefix: &str| {
                    nodes.iter().find_map(|n| {
                        n.kernel
                            .as_ref()
                            .filter(|kn| kn.name.starts_with(prefix))
                            .map(|kn| kn.grid)
                    })
                };
                let two = nodes.len() == 2 && nodes.iter().all(|n| n.kernel.is_some());
                grids.push((two, grid("gqa_flash_seg"), grid("gqa_flash_merge")));
                outs.push(y.to_host_vec(stream)?);
            }
            let name = if mma { "mma" } else { "scalar" };
            let same = bits_equal(&outs[0], &outs[1]);
            let pass_ok = same
                && grids.iter().all(|&(two, seg, merge)| {
                    two && seg == Some(want_seg) && merge == Some(want_merge)
                });
            println!(
                "flash grid{tag} pass={name} ctx={short},{GRID_TALL_CTX} seg_grid={:?},{:?} \
                 (want {want_seg:?}) merge_grid={:?},{:?} outputs_bit_identical={same} {}",
                grids[0].1,
                grids[1].1,
                grids[0].2,
                grids[1].2,
                verdict(pass_ok)
            );
            ok &= pass_ok;
        }
        Ok(ok)
    }

    /// The pack-of-four entries against the eight-head ones on Qwen3.6's
    /// layout (two packs a key head): a row's arithmetic does not depend on
    /// the rows or heads that share its block or its tensor-core tile, so both
    /// geometries give every output bit for bit — the decode passes on one-row
    /// launches and the eight-row launch, the prefill on [`SEED_CROSS`].
    fn cross_check(
        gpu: &Gpu,
        k: &FlashGqaKernels,
        kp: &FlashGqaPrefill,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let mut ok = true;
        for (i, &live) in [5usize, 64, 1025].iter().enumerate() {
            let ctx = live + PAD;
            let seed = 700 + 10 * u32::try_from(i)?;
            let c = cache(stream, HEAD, N_KV, ctx, live, seed)?;
            let q: Vec<f32> = activations(HEAD, N_HEAD, seed + 5)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let counts: Vec<u32> = if live == 1025 {
                (0..ROWS)
                    .map(|t| u32::try_from(1 + t * (live - 1) / (ROWS - 1)))
                    .collect::<Result<_, _>>()?
            } else {
                vec![u32::try_from(live)?]
            };
            let q: Vec<f32> = q
                .iter()
                .cycle()
                .take(counts.len() * q.len())
                .copied()
                .collect();
            for mma in [false, true] {
                let a = run_dec(k, stream, unl, Q36, &q, &counts, (&c.kc, &c.vc), ctx, mma)?;
                let b = run_dec(
                    k,
                    stream,
                    unl,
                    Q36_P4,
                    &q,
                    &counts,
                    (&c.kc, &c.vc),
                    ctx,
                    mma,
                )?;
                let same = bits_equal(&a, &b);
                println!(
                    "cross decode pass={} m={} keys={live}: p4 = group-8 entry bit for bit {same} {}",
                    if mma { "mma" } else { "scalar" },
                    counts.len(),
                    verdict(same)
                );
                ok &= same;
            }
        }
        for (i, &(p0, t)) in SEED_CROSS.iter().enumerate() {
            let ctx = p0 + t + PAD;
            let seed = 800 + 10 * u32::try_from(i)?;
            let c = cache(stream, HEAD, N_KV, ctx, p0 + t, seed)?;
            let q: Vec<f32> = activations(HEAD, t * N_HEAD, seed + 3)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let counts: Vec<u32> = (0..t)
                .map(|i| u32::try_from(p0 + i + 1))
                .collect::<Result<_, _>>()?;
            let a = run_pref(kp, gpu, Q36, &q, &counts, (&c.kc, &c.vc), ctx)?;
            let b = run_pref(kp, gpu, Q36_P4, &q, &counts, (&c.kc, &c.vc), ctx)?;
            let same = bits_equal(&a, &b);
            println!(
                "cross prefill T={t} p0={p0}: p4 = group-8 entry bit for bit {same} {}",
                verdict(same)
            );
            ok &= same;
        }
        Ok(ok)
    }

    // ------------------------------------------------ the q8_0 read path
    //
    // The `_q8` entries' clauses (module doc, 16), the discipline of
    // `gate_qwen3moe_flash`'s q8 section at a head of 256: the cache's Q8_0
    // form host-built by `quantize_q8_0` over the f16 cache's own values, the
    // tensor-core decode pass and the prefill bit for bit their f16 twins on
    // the synthesized f16 cache of the dequantized values.

    /// The q8_0 planes of a seeded cache (`cache`'s seeds, its f16 values
    /// quantized a row by the append's rule), their sentinel twins, and the
    /// synthesized f16 cache of the dequantized values (the bit anchors' twin
    /// launches).
    struct Q8Cache {
        kq: DeviceBuffer<u32>,
        kd: DeviceBuffer<u16>,
        vq: DeviceBuffer<u32>,
        vd: DeviceBuffer<u16>,
        knq: DeviceBuffer<u32>,
        knd: DeviceBuffer<u16>,
        vnq: DeviceBuffer<u32>,
        vnd: DeviceBuffer<u16>,
        k16: DeviceBuffer<u16>,
        v16: DeviceBuffer<u16>,
    }

    fn cache_q8(
        stream: &CudaStream,
        ctx: usize,
        live: usize,
        seed: u32,
    ) -> Result<Q8Cache, GateError> {
        cache_q8_at(stream, (HEAD, N_KV), ctx, live, seed)
    }

    /// [`cache_q8`] at `n_kv` key heads of `head` values.
    fn cache_q8_at(
        stream: &CudaStream,
        (head, n_kv): (usize, usize),
        ctx: usize,
        live: usize,
        seed: u32,
    ) -> Result<Q8Cache, GateError> {
        let build = |v: &[f32]| -> (Vec<u32>, Vec<u16>, Vec<u16>) {
            let n = v.len() / head;
            let mut codes = Vec::with_capacity(n * head / 4);
            let mut scales = Vec::with_capacity(n * head / 32);
            let mut f16 = Vec::with_capacity(v.len());
            for row in 0..n {
                let blocks: Vec<Q8Block> = v[row * head..(row + 1) * head]
                    .chunks(32)
                    .map(quantize_q8_0)
                    .collect();
                let (qs, ds) = q8_0_planes(&blocks);
                codes.extend_from_slice(&qs);
                scales.extend_from_slice(&ds);
                for b in &blocks {
                    let d = half_to_f32(b.d);
                    for &c in &b.q {
                        // `code·d`: exact in f32, the format's one product.
                        f16.push(f32_to_f16_bits(f32::from(c) * d));
                    }
                }
            }
            (codes, scales, f16)
        };
        let (kc, kd, k16) = build(&from16(&to16(&activations(head, n_kv * ctx, seed))));
        let (vc, vd, v16) = build(&from16(&to16(&activations(head, n_kv * ctx, seed + 1))));
        // Every key head's rows at or past `live` the sentinel bits: the
        // planes are `[n_kv][ctx][head]`, so a key head's dead rows are
        // `live..ctx` of its own plane.
        let pad = |codes: &[u32], scales: &[u16]| -> (Vec<u32>, Vec<u16>) {
            let mut q = codes.to_vec();
            let mut d = scales.to_vec();
            for kh in 0..n_kv {
                for row in kh * ctx + live..(kh + 1) * ctx {
                    q[row * head / 4..(row + 1) * head / 4].fill(SENTINEL_Q8_CODE);
                    d[row * head / 32..(row + 1) * head / 32].fill(SENTINEL_Q8_SCALE);
                }
            }
            (q, d)
        };
        let (knq, knd) = pad(&kc, &kd);
        let (vnq, vnd) = pad(&vc, &vd);
        Ok(Q8Cache {
            kq: DeviceBuffer::from_host(stream, &kc)?,
            kd: DeviceBuffer::from_host(stream, &kd)?,
            vq: DeviceBuffer::from_host(stream, &vc)?,
            vd: DeviceBuffer::from_host(stream, &vd)?,
            knq: DeviceBuffer::from_host(stream, &knq)?,
            knd: DeviceBuffer::from_host(stream, &knd)?,
            vnq: DeviceBuffer::from_host(stream, &vnq)?,
            vnd: DeviceBuffer::from_host(stream, &vnd)?,
            k16: DeviceBuffer::from_host(stream, &k16)?,
            v16: DeviceBuffer::from_host(stream, &v16)?,
        })
    }

    /// One q8 decode pass through `sh`'s entry (`enqueue_pass_256_q8`, or
    /// `enqueue_pass_256_p4_q8` for the pack-of-four layout).
    fn enqueue_dec_q8(
        k: &FlashGqaKernels,
        stream: &CudaStream,
        sh: Shape,
        args: GqaQ8Args<'_>,
    ) -> Result<(), GpuError> {
        if sh.pack4 {
            k.enqueue_pass_256_p4_q8(stream, args, sh.n_head)
        } else {
            k.enqueue_pass_256_q8(stream, args)
        }
    }

    /// One decode launch of `sh`'s q8 entry over the planes (`sentinel`:
    /// their sentinel twins), into fresh scratch, read back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernel, the stream and sink, the layout, the rows, the cache and its \
                  height, the planes"
    )]
    fn run_dec_q8(
        k: &FlashGqaKernels,
        stream: &CudaStream,
        fault: FaultSink,
        sh: Shape,
        q: &[f32],
        n_keys: &[u32],
        c: &Q8Cache,
        ctx: usize,
        sentinel: bool,
    ) -> Result<Vec<f32>, GateError> {
        let m = n_keys.len();
        let qd = DeviceBuffer::from_host(stream, q)?;
        let nk = DeviceBuffer::from_host(stream, n_keys)?;
        let mut pv = DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(m, sh.n_head))?;
        let mut pms = DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(m, sh.n_head))?;
        let mut y = DeviceBuffer::<f32>::zeroed(stream, m * sh.width())?;
        let (kq, kd, vq, vd) = if sentinel {
            (&c.knq, &c.knd, &c.vnq, &c.vnd)
        } else {
            (&c.kq, &c.kd, &c.vq, &c.vd)
        };
        enqueue_dec_q8(
            k,
            stream,
            sh,
            GqaQ8Args {
                q: &qd,
                kq,
                kd,
                vq,
                vd,
                n_keys: &nk,
                scale: scale(),
                n_kv: N_KV,
                ctx,
                m,
                part_v: &mut pv,
                part_ms: &mut pms,
                fault,
                y: &mut y,
            },
        )?;
        stream.synchronize()?;
        Ok(y.to_host_vec(stream)?)
    }

    /// One prefill launch of the q8 entry at Qwen3.6's layout.
    fn run_pref_q8(
        kp: &FlashGqaPrefill,
        gpu: &Gpu,
        q: &[f32],
        n_keys: &[u32],
        c: &Q8Cache,
        ctx: usize,
    ) -> Result<Vec<f32>, GateError> {
        let stream = gpu.stream();
        let t = n_keys.len();
        let qd = DeviceBuffer::from_host(stream, q)?;
        let nk = DeviceBuffer::from_host(stream, n_keys)?;
        let mut y = DeviceBuffer::<f32>::zeroed(stream, t * N_HEAD * HEAD)?;
        kp.enqueue_256_q8(
            stream,
            GqaPrefillQ8Args {
                q: &qd,
                kq: &c.kq,
                kd: &c.kd,
                vq: &c.vq,
                vd: &c.vd,
                n_keys: &nk,
                scale: scale(),
                n_head: N_HEAD,
                n_kv: N_KV,
                ctx,
                t,
                fault: gpu.unlabelled_sink(),
                y: &mut y,
            },
        )?;
        stream.synchronize()?;
        Ok(y.to_host_vec(stream)?)
    }

    /// The decode q8 clause (module doc, 16) at `sh`'s layout: per count the
    /// twin bit identity, a rerun and the sentinel padding; the rows, the
    /// fault and the graph.
    fn decode_q8_check(
        gpu: &Gpu,
        k: &FlashGqaKernels,
        sh: Shape,
        keys: &[usize],
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let (w, tag) = (sh.width(), sh.tag());
        let mut ok = true;
        for (i, &live) in keys.iter().enumerate() {
            let ctx = live + PAD;
            let seed = 900 + 10 * u32::try_from(i)?;
            let c = cache_q8(stream, ctx, live, seed)?;
            let q: Vec<f32> = activations(HEAD, sh.n_head, seed + 5)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let nk = [u32::try_from(live)?];
            // The tensor-core pass: bit for bit the f16 twin on the
            // synthesized cache, a rerun and the sentinel padding.
            let y = run_dec_q8(k, stream, unl, sh, &q, &nk, &c, ctx, false)?;
            let y2 = run_dec_q8(k, stream, unl, sh, &q, &nk, &c, ctx, false)?;
            let ys = run_dec_q8(k, stream, unl, sh, &q, &nk, &c, ctx, true)?;
            let (rerun, sentinel) = (bits_equal(&y, &y2), bits_equal(&y, &ys));
            let tw = run_dec(k, stream, unl, sh, &q, &nk, (&c.k16, &c.v16), ctx, true)?;
            let twin_same = bits_equal(&y, &tw);
            let pass_ok = rerun && sentinel && twin_same;
            println!(
                "decode q8{tag} pass=mma keys={live} ctx={ctx}: = the f16 mma twin on the \
                 synthesized f16 cache bit for bit {twin_same} rerun={rerun} \
                 sentinel_same={sentinel} {}",
                verdict(pass_ok)
            );
            ok &= pass_ok;
        }

        // Eight rows in one launch at counts over a 1025-key cache, row t the
        // query with its heads rotated by t: each row bit for bit its one-row
        // launch.
        let live = 1025usize;
        let ctx = live + PAD;
        let c = cache_q8(stream, ctx, live, 950)?;
        let q1 = activations(HEAD, sh.n_head, 955);
        let n_head = sh.n_head;
        let rows: Vec<f32> = (0..ROWS)
            .flat_map(|t| {
                let q1 = &q1;
                (0..n_head).flat_map(move |h| {
                    q1[((h + t) % n_head) * HEAD..][..HEAD]
                        .iter()
                        .map(|v| v * SEED_Q_SCALE)
                })
            })
            .collect();
        let counts: Vec<u32> = (0..ROWS)
            .map(|t| u32::try_from(1 + t * (live - 1) / (ROWS - 1)))
            .collect::<Result<_, _>>()?;
        let all = run_dec_q8(k, stream, unl, sh, &rows, &counts, &c, ctx, false)?;
        let mut alone = true;
        for t in 0..ROWS {
            let one = run_dec_q8(
                k,
                stream,
                unl,
                sh,
                &rows[t * w..(t + 1) * w],
                &counts[t..=t],
                &c,
                ctx,
                false,
            )?;
            alone &= bits_equal(&all[t * w..(t + 1) * w], &one);
        }
        println!(
            "decode q8{tag} rows pass=mma m={ROWS} keys={counts:?} ctx={ctx}: each row = its \
             one-row launch bit for bit {alone} {}",
            verdict(alone)
        );
        ok &= alone;

        // The refusal path: rows 3 and 5 of the eight-row launch, labelled.
        let (bad_hi, bad_zero) = (3usize, 5usize);
        let mut bad = counts.clone();
        bad[bad_hi] = u32::try_from(ctx + 1)?;
        bad[bad_zero] = 0;
        let before = gpu.fault()?;
        let yb = run_dec_q8(
            k,
            stream,
            gpu.layer_sink(LAYER)?,
            sh,
            &rows,
            &bad,
            &c,
            ctx,
            false,
        )?;
        let raised = gpu.take_fault()?;
        let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::KeyCount));
        let (mut others, mut nan) = (true, true);
        for r in 0..ROWS {
            let (a, b) = (&all[r * w..(r + 1) * w], &yb[r * w..(r + 1) * w]);
            if r == bad_hi || r == bad_zero {
                nan &= b.iter().all(|v| v.is_nan());
            } else {
                others &= bits_equal(a, b);
            }
        }
        let fault_ok = before.is_none() && raised == want && nan && others;
        println!(
            "decode q8{tag} fault pass=mma: counts {} (past ctx {ctx}) and 0 at rows {bad_hi}, \
             {bad_zero}: word {raised:?} (want {want:?}), those rows NaN {nan}, other rows \
             bit-identical {others} {}",
            ctx + 1,
            verdict(fault_ok)
        );
        ok &= fault_ok;

        // The captured launch: two nodes, the eager bits.
        let qd = DeviceBuffer::from_host(stream, &rows)?;
        let nkd = DeviceBuffer::from_host(stream, &counts)?;
        let (mut pv, mut pms, mut yg) = (
            DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(ROWS, sh.n_head))?,
            DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(ROWS, sh.n_head))?,
            DeviceBuffer::<f32>::zeroed(stream, ROWS * w)?,
        );
        let graph = gpu.capture(|s| {
            enqueue_dec_q8(
                k,
                s,
                sh,
                GqaQ8Args {
                    q: &qd,
                    kq: &c.kq,
                    kd: &c.kd,
                    vq: &c.vq,
                    vd: &c.vd,
                    n_keys: &nkd,
                    scale: scale(),
                    n_kv: N_KV,
                    ctx,
                    m: ROWS,
                    part_v: &mut pv,
                    part_ms: &mut pms,
                    fault: gpu.unlabelled_sink(),
                    y: &mut yg,
                },
            )
        })?;
        graph.launch(stream)?;
        stream.synchronize()?;
        let same = bits_equal(&yg.to_host_vec(stream)?, &all);
        let nodes = graph.node_count();
        let graph_ok = same && nodes == 2;
        println!(
            "decode q8{tag} graph pass=mma m={ROWS}: eager_vs_graph_bit_identical={same} \
             graph_nodes={nodes} {}",
            verdict(graph_ok)
        );
        ok &= graph_ok;
        Ok(ok)
    }

    /// The prefill q8 clause (module doc, 16) at Qwen3.6's layout: the seeded
    /// launches `(p0, T)` — each bit for bit the f16 twin on the synthesized
    /// cache, a rerun, each row its one-row launch — then the fault, the
    /// graph and a refusal.
    fn prefill_q8_check(
        gpu: &Gpu,
        kp: &FlashGqaPrefill,
        seeds: &[(usize, usize)],
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let w = N_HEAD * HEAD;
        let mut ok = true;
        for (i, &(p0, t)) in seeds.iter().enumerate() {
            let ctx = p0 + t + PAD;
            let seed = 1000 + 10 * u32::try_from(i)?;
            let c = cache_q8(stream, ctx, p0 + t, seed)?;
            let q: Vec<f32> = activations(HEAD, t * N_HEAD, seed + 3)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let counts: Vec<u32> = (0..t)
                .map(|j| u32::try_from(p0 + j + 1))
                .collect::<Result<_, _>>()?;
            let y = run_pref_q8(kp, gpu, &q, &counts, &c, ctx)?;
            let y2 = run_pref_q8(kp, gpu, &q, &counts, &c, ctx)?;
            let rerun = bits_equal(&y, &y2);
            let mut alone = true;
            for (r, &cnt) in counts.iter().enumerate() {
                let one = run_pref_q8(kp, gpu, &q[r * w..(r + 1) * w], &[cnt], &c, ctx)?;
                alone &= bits_equal(&y[r * w..(r + 1) * w], &one);
            }
            // The f16 twin on the synthesized cache.
            let qd = DeviceBuffer::from_host(stream, &q)?;
            let tw = run_pref_dev(kp, gpu, Q36, &qd, &counts, (&c.k16, &c.v16), ctx)?;
            let twin_same = bits_equal(&y, &tw);
            let pass_ok = rerun && alone && twin_same;
            println!(
                "prefill q8 T={t} p0={p0} ctx={ctx}: twin_f16_bit_identical={twin_same} \
                 rerun={rerun} rows_alone_differing={} {}",
                usize::from(!alone),
                verdict(pass_ok)
            );
            ok &= pass_ok;
        }

        // The fault: counts past the cache and zero, labelled, the other rows
        // the clean run's; the captured launch (one node) the eager bits.
        let (p0, t) = (63usize, 17usize);
        let ctx = p0 + t + PAD;
        let c = cache_q8(stream, ctx, p0 + t, 1100)?;
        let q: Vec<f32> = activations(HEAD, t * N_HEAD, 1101)
            .iter()
            .map(|v| v * SEED_Q_SCALE)
            .collect();
        let clean: Vec<u32> = (0..t)
            .map(|j| u32::try_from(p0 + j + 1))
            .collect::<Result<_, _>>()?;
        let (bad_hi, bad_zero) = (3usize, 10usize);
        let mut bad = clean.clone();
        bad[bad_hi] = u32::try_from(ctx + 1)?;
        bad[bad_zero] = 0;
        let before = gpu.fault()?;
        let y = run_pref_q8(kp, gpu, &q, &clean, &c, ctx)?;
        let after_clean = gpu.fault()?;
        // The bad launch needs its own sink read; the refusal is raised
        // through the labelled sink inside a fresh launch.
        let yb = {
            let stream = gpu.stream();
            let qd = DeviceBuffer::from_host(stream, &q)?;
            let nk = DeviceBuffer::from_host(stream, &bad)?;
            let mut out = DeviceBuffer::<f32>::zeroed(stream, t * w)?;
            kp.enqueue_256_q8(
                stream,
                GqaPrefillQ8Args {
                    q: &qd,
                    kq: &c.kq,
                    kd: &c.kd,
                    vq: &c.vq,
                    vd: &c.vd,
                    n_keys: &nk,
                    scale: scale(),
                    n_head: N_HEAD,
                    n_kv: N_KV,
                    ctx,
                    t,
                    fault: gpu.layer_sink(LAYER)?,
                    y: &mut out,
                },
            )?;
            stream.synchronize()?;
            out.to_host_vec(stream)?
        };
        let raised = gpu.take_fault()?;
        let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::KeyCount));
        let (mut others, mut nan) = (true, true);
        for r in 0..t {
            let (a, b) = (&y[r * w..(r + 1) * w], &yb[r * w..(r + 1) * w]);
            if r == bad_hi || r == bad_zero {
                nan &= b.iter().all(|v| v.is_nan());
            } else {
                others &= bits_equal(a, b);
            }
        }
        let fault_ok = before.is_none() && after_clean.is_none() && raised == want && nan && others;
        println!(
            "prefill q8 fault: counts {} (past ctx {ctx}) and 0 at rows {bad_hi}, {bad_zero}: \
             word {raised:?} (want {want:?}), those rows NaN {nan}, other rows bit-identical \
             {others} {}",
            ctx + 1,
            verdict(fault_ok)
        );
        ok &= fault_ok;

        let qd = DeviceBuffer::from_host(stream, &q)?;
        let nk = DeviceBuffer::from_host(stream, &clean)?;
        let mut yg = DeviceBuffer::<f32>::zeroed(stream, t * w)?;
        let graph = gpu.capture(|s| {
            kp.enqueue_256_q8(
                s,
                GqaPrefillQ8Args {
                    q: &qd,
                    kq: &c.kq,
                    kd: &c.kd,
                    vq: &c.vq,
                    vd: &c.vd,
                    n_keys: &nk,
                    scale: scale(),
                    n_head: N_HEAD,
                    n_kv: N_KV,
                    ctx,
                    t,
                    fault: gpu.unlabelled_sink(),
                    y: &mut yg,
                },
            )
        })?;
        graph.launch(stream)?;
        stream.synchronize()?;
        let same = bits_equal(&yg.to_host_vec(stream)?, &y);
        let nodes = graph.node_count();
        let graph_ok = same && nodes == 1;
        println!(
            "prefill q8 graph T={t} p0={p0}: eager_vs_graph_bit_identical={same} \
             graph_nodes={nodes} {}",
            verdict(graph_ok)
        );
        ok &= graph_ok;

        // A head count the entry is not built for, refused by name.
        let mut yr = DeviceBuffer::<f32>::zeroed(stream, t * w)?;
        let r = kp.enqueue_256_q8(
            stream,
            GqaPrefillQ8Args {
                q: &qd,
                kq: &c.kq,
                kd: &c.kd,
                vq: &c.vq,
                vd: &c.vd,
                n_keys: &nk,
                scale: scale(),
                n_head: N_HEAD - 1,
                n_kv: N_KV,
                ctx,
                t,
                fault: unl,
                y: &mut yr,
            },
        );
        let named = r.is_err();
        println!(
            "prefill q8 refusal: {} {}",
            r.err().map_or("accepted".to_string(), |e| e.to_string()),
            verdict(named)
        );
        ok &= named;
        Ok(ok)
    }

    fn misaligned(
        kp: &FlashGqaPrefill,
        gpu: &Gpu,
        sh: Shape,
        win: &Windows,
    ) -> Result<bool, GateError> {
        window_refusals(
            gpu,
            sh.pref_what(),
            &format!("prefill{}", sh.tag()),
            WindowCase {
                q: &win.q,
                planes: (&win.kb, &win.vb),
                counts: &win.clean,
                y: &win.y,
                heads: (sh.n_head, N_KV),
                ctx: win.ctx,
                scale: scale(),
            },
            |s, args| enqueue_pref(kp, s, sh, args),
        )
    }

    // ------------------------------------------------- gated quantizer

    /// Qwen3.6's q+gate rows: each head's gate the 256 values after its query.
    fn layout() -> GateLayout {
        GateLayout {
            head: HEAD,
            head_stride: QG_HEAD,
            offset: HEAD,
            col_stride: QG_ROW,
        }
    }

    /// `m` columns' q+gate rows whose gates are drawn by `gate(i)` (the
    /// value's index in the column's attention output) and whose query
    /// halves are 1e6 (the quantizer must not read them).
    fn gate_rows(m: usize, gate: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut g = vec![1.0e6f32; m * QG_ROW];
        for c in 0..m {
            for i in 0..QK {
                g[c * QG_ROW + (i / HEAD) * QG_HEAD + HEAD + i % HEAD] = gate(c, i);
            }
        }
        g
    }

    /// The products on the host: `attn · sigmoid(g)` per value.
    fn products(attn: &[f32], g: &[f32], m: usize) -> Vec<f32> {
        (0..m * QK)
            .map(|x| {
                let (c, i) = (x / QK, x % QK);
                attn[x] * sigmoid(g[c * QG_ROW + (i / HEAD) * QG_HEAD + HEAD + i % HEAD])
            })
            .collect()
    }

    /// A launch's q3 codes (as bytes) and scales.
    struct Q8 {
        codes: Vec<i8>,
        d: Vec<f32>,
    }

    fn q8_of(
        stream: &CudaStream,
        q3: &DeviceBuffer<u64>,
        d8: &DeviceBuffer<f32>,
    ) -> Result<Q8, GateError> {
        let codes = q3
            .to_host_vec(stream)?
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .map(|b| b as i8)
            .collect();
        Ok(Q8 {
            codes,
            d: d8.to_host_vec(stream)?,
        })
    }

    /// The gated launch into a fresh `Q8Act` of `m` columns, raising on
    /// `fault`.
    fn gated_q8act(
        gq: &GatedQuantKernels,
        stream: &CudaStream,
        attn: &[f32],
        g: &[f32],
        m: usize,
        fault: FaultSink,
    ) -> Result<Q8, GateError> {
        let x = DeviceBuffer::from_host(stream, attn)?;
        let gd = DeviceBuffer::from_host(stream, g)?;
        let mut act = Q8Act::with_k(stream, m, QK)?;
        gq.enqueue_q8act(stream, (&x, &gd), layout(), &mut act, m, fault)?;
        stream.synchronize()?;
        q8_of(stream, act.q3(), act.d8())
    }

    /// The plain quantizer on `x` into a fresh `Q8Act` of `m` columns.
    fn plain_q8act(gpu: &Gpu, x: &[f32], m: usize) -> Result<Q8, GateError> {
        let stream = gpu.stream();
        let xd = DeviceBuffer::from_host(stream, x)?;
        let mut act = Q8Act::with_k(stream, m, QK)?;
        gpu.enqueue_quantize_q8_1(&xd, &mut act)?;
        stream.synchronize()?;
        q8_of(stream, act.q3(), act.d8())
    }

    /// Codes and scales equal bit for bit.
    fn q8_same(a: &Q8, b: &Q8) -> bool {
        a.codes == b.codes && bits_equal(&a.d, &b.d)
    }

    fn gated_check(gpu: &Gpu, gq: &GatedQuantKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let mut ok = true;
        let exact_g = |c: usize, i: usize| -> f32 {
            match (i * 7 + c * 3) % 5 {
                0 | 3 => 0.0,
                1 => 100.0,
                2 => -100.0,
                _ => 0.0,
            }
        };
        let spread_g = |c: usize, i: usize| -> f32 {
            let s = ((i * 2_654_435_761usize + c * 40_503) >> 7) & 0xffff;
            (s as f32 / 32_768.0 - 1.0) * 6.0
        };
        for m in [1usize, 5, 8] {
            let attn = activations(QK, m, 700 + u32::try_from(m)?);
            let g = gate_rows(m, exact_g);
            let got = gated_q8act(gq, stream, &attn, &g, m, unl)?;
            let want = plain_q8act(gpu, &products(&attn, &g, m), m)?;
            let same = q8_same(&got, &want);
            println!(
                "gated quant q8act m={m} gates in {{0, 100, -100}}: codes and scales = the plain \
                 quantizer's on attn·sigmoid(g) bit for bit {same} {}",
                verdict(same)
            );
            ok &= same;

            let g = gate_rows(m, spread_g);
            let got = gated_q8act(gq, stream, &attn, &g, m, unl)?;
            let want = plain_q8act(gpu, &products(&attn, &g, m), m)?;
            let codes_differ = got
                .codes
                .iter()
                .zip(&want.codes)
                .filter(|(a, b)| a != b)
                .count();
            let codes_ok = got.codes.len() == want.codes.len()
                && got
                    .codes
                    .iter()
                    .zip(&want.codes)
                    .all(|(&a, &b)| (i16::from(a) - i16::from(b)).abs() <= 1);
            let d_worst = got
                .d
                .iter()
                .zip(&want.d)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / f64::from(b).abs())
                .fold(0.0f64, f64::max);
            let band = gamma(10);
            let pass = codes_ok && d_worst <= band;
            println!(
                "gated quant q8act m={m} gates in [-6, 6]: codes within 1 {codes_ok} \
                 ({codes_differ} of {} differ), scales rel {d_worst:.3e} <= {band:.3e} {}",
                got.codes.len(),
                verdict(pass)
            );
            ok &= pass;
        }

        // The GEMM activation: the same bytes as the plain GEMM quantizer
        // on the products, at the exact gates.
        let m = GEMM_COLS;
        let attn = activations(QK, m, 750);
        let g = gate_rows(m, exact_g);
        let (x, gd) = (
            DeviceBuffer::from_host(stream, &attn)?,
            DeviceBuffer::from_host(stream, &g)?,
        );
        let mut act = GemmAct::new(stream, m, QK)?;
        gq.enqueue_gemm(stream, (&x, &gd), layout(), &mut act, m, unl)?;
        let xp = DeviceBuffer::from_host(stream, &products(&attn, &g, m))?;
        let mut plain = GemmAct::new(stream, m, QK)?;
        gpu.enqueue_quantize_gemm(&xp, m, &mut plain, unl)?;
        stream.synchronize()?;
        let same = act.q3().to_host_vec(stream)? == plain.q3().to_host_vec(stream)?
            && act.q4().to_host_vec(stream)? == plain.q4().to_host_vec(stream)?
            && act.q6().to_host_vec(stream)? == plain.q6().to_host_vec(stream)?
            && act.s8().to_host_vec(stream)? == plain.s8().to_host_vec(stream)?
            && bits_equal(
                &act.d8().to_host_vec(stream)?,
                &plain.d8().to_host_vec(stream)?,
            );
        println!(
            "gated quant gemm cols={m} gates in {{0, 100, -100}}: the five planes = the plain GEMM \
             quantizer's on attn·sigmoid(g) bit for bit {same} {}",
            verdict(same)
        );
        ok &= same;

        // A NaN gate in column 0's block 3 and an infinite gate in column
        // 4's block 20: those blocks refused, the fault raised, the rest the
        // clean run's.
        let m = 5usize;
        let attn = activations(QK, m, 780);
        let clean_g = gate_rows(m, spread_g);
        let clean = gated_q8act(gq, stream, &attn, &clean_g, m, unl)?;
        let mut bad_g = clean_g;
        let (c0, b0, c1, b1) = (0usize, 3usize, 4usize, 20usize);
        let at = |c: usize, b: usize| {
            let i = 128 * b + 37;
            c * QG_ROW + (i / HEAD) * QG_HEAD + HEAD + i % HEAD
        };
        bad_g[at(c0, b0)] = f32::NAN;
        bad_g[at(c1, b1)] = f32::INFINITY;
        let before = gpu.fault()?;
        let got = gated_q8act(gq, stream, &attn, &bad_g, m, gpu.layer_sink(LAYER)?)?;
        let raised = gpu.take_fault()?;
        let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::QuantColumn));
        let n_blocks = QK / 128;
        let mut refused = true;
        let mut others = true;
        for c in 0..m {
            for b in 0..n_blocks {
                let di = c * n_blocks + b;
                let bad = (c, b) == (c0, b0) || (c, b) == (c1, b1);
                if bad {
                    refused &= got.d[di].is_nan();
                } else {
                    others &= got.d[di].to_bits() == clean.d[di].to_bits();
                }
            }
        }
        // The q3 codes of a column are permuted within groups of four blocks
        // (512 bytes): a group without a refused block holds the clean run's
        // bytes, and a group with one holds at least that block's 128 zero
        // codes.
        let group = 512usize;
        let mut codes_ok = got.codes.len() == clean.codes.len();
        for (gi, (a, b)) in got
            .codes
            .chunks(group)
            .zip(clean.codes.chunks(group))
            .enumerate()
        {
            let (c, g) = (gi / (n_blocks / 4), gi % (n_blocks / 4));
            let bad = (c == c0 && g == b0 / 4) || (c == c1 && g == b1 / 4);
            codes_ok &= if bad {
                a.iter().filter(|&&x| x == 0).count() >= 128
            } else {
                a == b
            };
        }
        let fault_ok = before.is_none() && raised == want && refused && others && codes_ok;
        println!(
            "gated quant fault: a NaN gate in column {c0} block {b0}, +inf in column {c1} block \
             {b1}, layer {LAYER}: word {raised:?} (want {want:?}), those blocks' scales NaN \
             {refused}, other blocks' scales bit-identical {others}, codes of the other groups \
             bit-identical and the refused blocks' zero {codes_ok} {}",
            verdict(fault_ok)
        );
        ok &= fault_ok;
        Ok(ok)
    }

    // ----------------------------------------------------------- ik

    /// The largest `|ours − ik| / max|ik head|` over heads of [`HEAD`] values
    /// (`ours` and `ik` token-major, head after head), and how many values
    /// are bit-identical. `dims` picks the values compared in each head.
    fn head_rel(ours: &[f32], ik: &[f32], dims: std::ops::Range<usize>) -> (f32, usize, usize) {
        let (mut worst, mut same, mut n) = (0.0f32, 0usize, 0usize);
        for (a, b) in ours.chunks(HEAD).zip(ik.chunks(HEAD)) {
            let m = b.iter().fold(0.0f32, |x, v| x.max(v.abs()));
            for d in dims.clone() {
                worst = worst.max((a[d] - b[d]).abs() / m);
                same += usize::from(a[d].to_bits() == b[d].to_bits());
                n += 1;
            }
        }
        (worst, same, n)
    }

    /// Clause 6 (module doc): the real tier's `Oracle` clause on the real batch set and the real file,
    /// the fixture tier's `FixtureOracle` clause on the fixture's batch set and file.
    fn model_check(
        gpu: &Gpu,
        rope: &RopeNeoxKernels,
        gq: &GatedQuantKernels,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        tier::run_clause(&format!("{MODEL_CLAUSE} on ik's real set"), Tag::Oracle)?;
        let fixture_clause = format!("{MODEL_CLAUSE} on ik's fixture set");
        let man = if tier::run_clause(&fixture_clause, Tag::FixtureOracle)? {
            let set = tier::fixture_set(&fixture_clause, &fx::IK, fx::BATCH)?;
            RefManifest::open(&set, &fx::IK)?
        } else {
            RefManifest::open(&data_dir().join(BATCH), &IK)?
        };
        let path = ref_model_path()?;
        let mut ok = tier::witness("model file", path.display().to_string(), MODEL.to_string());
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        if split.architecture() != Some("qwen35moe") {
            return Err(format!(
                "{} is {:?}, not qwen35moe",
                path.display(),
                split.architecture()
            )
            .into());
        }
        let spec = model::arch::spec(&split)?.spec;
        let mixer = spec.layers.get(MODEL_LAYER).map(|layer| &layer.mixer);
        if !matches!(mixer, Some(Mixer::Gqa(_))) {
            return Err(format!(
                "layer {MODEL_LAYER} of {} is {}, not an attention layer: the clause reads its \
                 Qaux, Kcur and fa taps",
                path.display(),
                mixer.map_or("absent", Mixer::what)
            )
            .into());
        }
        let l = MODEL_LAYER;
        let tensor = |name: String| -> Result<Vec<f32>, GateError> {
            Ok(ref_tensor_logical_in(&man.dir, man.tensor(&name, 0)?)?)
        };
        let qaux = tensor(format!("Qaux-{l}"))?;
        let m = qaux.len() / QG_ROW;
        if qaux.len() != m * QG_ROW || m == 0 {
            return Err(format!(
                "Qaux-{l} holds {} values, not whole rows of {QG_ROW}",
                qaux.len()
            )
            .into());
        }
        // ggml's multi-section positions: the first stream is the text position.
        let pos: Vec<u32> = ref_ints(&man, "inp_pos", 0, RowKind::Input, Layout::Flat)?[..m]
            .iter()
            .map(|&p| u32::try_from(p))
            .collect::<Result<_, _>>()?;
        let ctx = ROPE_CTX;
        let table_rt = RopeTable::new(&RopeSpec::window(THETA, ROT))?;
        let mut table = Vec::with_capacity(ctx * ROT);
        for p in 0..ctx {
            table_rt.push(u32::try_from(p)?, Direction::Forward, &mut table);
        }
        let inp = RopeIn {
            qg: qaux.clone(),
            k: tensor(format!("Kcur-{l}"))?,
            v: tensor(format!("Vcur-{l}"))?,
            gq: split_f32(&split, &format!("blk.{l}.attn_q_norm.weight"), HEAD)?,
            gk: split_f32(&split, &format!("blk.{l}.attn_k_norm.weight"), HEAD)?,
            table,
        };
        let out = rope_run(rope, stream, &inp, &pos, gpu.unlabelled_sink())?;
        let (q_roped, q_normed) = (
            tensor(format!("Qcur_roped-{l}"))?,
            tensor(format!("Qcur_normed-{l}"))?,
        );
        let (k_roped, k_normed) = (
            tensor(format!("Kcur_roped-{l}"))?,
            tensor(format!("Kcur_normed-{l}"))?,
        );
        let parts = [
            ("Qcur_roped", head_rel(&out.q, &q_roped, 0..ROT)),
            ("Qcur_normed", head_rel(&out.q, &q_normed, ROT..HEAD)),
            ("Kcur_roped", head_rel(&out.k, &k_roped, 0..ROT)),
            ("Kcur_normed", head_rel(&out.k, &k_normed, ROT..HEAD)),
        ];
        for (tap, (rel, same, n)) in parts {
            let pass = rel <= ROPE_BAND;
            println!(
                "ik layer={l} m={m} pos={pos:?} rope vs {tap}-{l}: rel {rel:.3e} (band \
                 {ROPE_BAND:.3e}) same={same}/{n} {}",
                verdict(pass)
            );
            ok &= pass;
        }

        // The gated quantizer on ik's attention output and gates against the
        // plain quantizer on ik's gated product.
        let fa = tensor(format!("fa-{l}"))?;
        let gated = tensor(format!("qkv_gated-{l}"))?;
        if fa.len() != m * QK || gated.len() != m * QK {
            return Err(format!("fa-{l} / qkv_gated-{l} are not {m} rows of {QK}").into());
        }
        let host = products(&fa, &qaux, m);
        let prod_rel = host
            .iter()
            .zip(&gated)
            .map(|(&a, &b)| {
                if b == 0.0 {
                    (a - b).abs()
                } else {
                    ((a - b) / b).abs()
                }
            })
            .fold(0.0f32, f32::max);
        let got = gated_q8act(gq, stream, &fa, &qaux, m, gpu.unlabelled_sink())?;
        let want = plain_q8act(gpu, &gated, m)?;
        let codes_differ = got
            .codes
            .iter()
            .zip(&want.codes)
            .filter(|(a, b)| a != b)
            .count();
        let codes_ok = got.codes.len() == want.codes.len()
            && got
                .codes
                .iter()
                .zip(&want.codes)
                .all(|(&a, &b)| (i16::from(a) - i16::from(b)).abs() <= 1);
        let d_worst = got
            .d
            .iter()
            .zip(&want.d)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / f64::from(b).abs())
            .fold(0.0f64, f64::max);
        let band = gamma(10);
        let pass = codes_ok && d_worst <= band;
        println!(
            "ik layer={l} m={m} gated quant on fa-{l} and Qaux-{l}'s gates vs the plain quantizer on \
             qkv_gated-{l}: codes within 1 {codes_ok} ({codes_differ} of {} differ), scales rel \
             {d_worst:.3e} <= {band:.3e}; host attn·sigmoid(g) vs qkv_gated rel {prod_rel:.3e} \
             (printed) {}",
            got.codes.len(),
            verdict(pass)
        );
        ok &= pass;
        Ok(ok)
    }

    // ------------------------------------- the token-pool selector (QSA)

    /// Qwen3.8's selector: `attention.indexer.top_k` 2,048 tokens in pools of
    /// four — 512 pools kept, lists of at most 2,051 tokens.
    const IDX_TOP_K: u32 = 2048;
    const KEPT: usize = IDX_TOP_K as usize / POOL;
    const WIDTH: usize = list_width(KEPT);
    const _: () = assert!(KEPT == 512 && WIDTH == 2051);
    /// The selection clauses' cache height and the largest count they run.
    const SEL_CTX: usize = 8200;
    const SEL_N: usize = 8193;
    /// One-row counts of the selection clauses: the last dense count, the
    /// first that drops a pool, two deep ones.
    const SEL_COUNTS: [usize; 4] = [2051, 2052, 4097, 8193];
    /// The eight rows of a draft's verify at the deepest count.
    const SEL_ROWS0: usize = SEL_N - 7;
    /// One-row counts of the dense-equality clause: one key, a tile edge, and
    /// the last dense count.
    const SEL_DENSE: [usize; 4] = [1, 5, 512, 2051];

    /// A launch past one group of the score pass: the one-row counts, the
    /// verify's eight and eight between, twenty rows in three groups of
    /// [`MAX_ROWS`] (the last of four).
    fn wide_counts() -> Vec<usize> {
        let mut c = SEL_COUNTS.to_vec();
        c.extend(SEL_ROWS0..=SEL_N);
        c.extend([2053, 2500, 3001, 3334, 4096, 4098, 6000, 7779]);
        c
    }
    /// The raw keys' and the indexer queries' scale over [`activations`].
    const IDX_SCALE: f32 = 2.0;
    /// The pools whose raw rows the tie clause zeroes: 600 pools, so at count
    /// 4,097 (1,024 pools) the 512 kept end inside their shared score +0.
    const TIE_POOLS: std::ops::Range<usize> = 100..700;
    const TIE_COUNT: usize = 4097;
    /// The cache height of the pool clause's crafted input: 128 pools, every
    /// one complete.
    const ORDER_CTX: usize = 512;

    fn qsa_shape() -> Qsa {
        Qsa::new(IDX_TOP_K, u32::try_from(POOL).unwrap_or(0)).expect("Qwen3.8's selector shape")
    }

    /// The rope table at the indexer's turned width (the main attention's):
    /// `ctx` rows of [`IDX_ROT`].
    fn idx_table(ctx: usize) -> Result<Vec<f32>, GateError> {
        let rt = RopeTable::new(&RopeSpec::window(THETA, IDX_ROT))?;
        let mut t = Vec::with_capacity(ctx * IDX_ROT);
        for p in 0..ctx {
            rt.push(u32::try_from(p)?, Direction::Forward, &mut t);
        }
        Ok(t)
    }

    /// One indexer head's norm and turn, the kernels' rule (`qsa` module
    /// doc): lane `l`'s four squares (`l, l + 32` then `l + 64, l + 96`)
    /// summed in f64 as two pairs, the butterfly, `(sum / 128) as f32`, the
    /// scale, `(scale · gain) · x`, and the NEOX turn of pairs `(i, i + 32)`
    /// by `cs`, the position's table row.
    fn idx_rule(x: &[f32], gain: &[f32], cs: &[f32]) -> Vec<f32> {
        let lanes: [f64; 32] = std::array::from_fn(|l| {
            let sq = |d: usize| f64::from(x[d] * x[d]);
            (sq(l) + sq(l + 32)) + (sq(l + 64) + sq(l + 96))
        });
        let mean = (butterfly(lanes) / IDX_DIM as f64) as f32;
        let scale = 1.0 / (mean + EPS).sqrt();
        let mut y: Vec<f32> = x.iter().zip(gain).map(|(&v, &g)| (scale * g) * v).collect();
        for i in 0..IDX_ROT / 2 {
            let (c, s) = (cs[2 * i], cs[2 * i + 1]);
            let (x0, x1) = (y[i], y[i + IDX_ROT / 2]);
            y[i] = x0.mul_add(c, -(x1 * s));
            y[i + IDX_ROT / 2] = x0.mul_add(s, x1 * c);
        }
        y
    }

    /// A pool's four raw values summed in the kernel's order, left to right.
    fn in_order(r: [f32; 4]) -> f32 {
        ((r[0] + r[1]) + r[2]) + r[3]
    }

    /// Two other orders, which [`order_inputs`] must tell from [`in_order`].
    fn pairwise(r: [f32; 4]) -> f32 {
        (r[0] + r[1]) + (r[2] + r[3])
    }

    fn reversed(r: [f32; 4]) -> f32 {
        ((r[3] + r[2]) + r[1]) + r[0]
    }

    /// Pool `j`'s key, the kernel's rule when `sum` is [`in_order`]: the sum
    /// of the four raw rows times 0.25 in f32, [`idx_rule`] at the pool's
    /// first position, rounded to f16.
    fn pool_rule(
        raw: &[u16],
        j: usize,
        gain: &[f32],
        table: &[f32],
        sum: fn([f32; 4]) -> f32,
    ) -> Vec<u16> {
        let r = |row: usize, d: usize| half_to_f32(raw[(POOL * j + row) * IDX_DIM + d]);
        let x: Vec<f32> = (0..IDX_DIM)
            .map(|d| sum([r(0, d), r(1, d), r(2, d), r(3, d)]) * 0.25)
            .collect();
        let p = POOL * j;
        to16(&idx_rule(&x, gain, &table[p * IDX_ROT..(p + 1) * IDX_ROT]))
    }

    /// Pool `j`'s key in f64 from the references' rule (ex `pool_keys_ref`,
    /// ik `qwen4exp_qsa_mask`): the mean, the RMS gain norm, the NEOX turn of
    /// the first 64 values at the pool's first position; and the norm's scale.
    fn pool_f64(raw: &[u16], j: usize, gain: &[f32], table: &[f32]) -> (Vec<f64>, f64) {
        let x: Vec<f64> = (0..IDX_DIM)
            .map(|d| {
                (0..POOL)
                    .map(|row| f64::from(half_to_f32(raw[(POOL * j + row) * IDX_DIM + d])))
                    .sum::<f64>()
                    / POOL as f64
            })
            .collect();
        let ms = x.iter().map(|v| v * v).sum::<f64>() / IDX_DIM as f64;
        let scale = 1.0 / (ms + f64::from(EPS)).sqrt();
        let mut y: Vec<f64> = x
            .iter()
            .zip(gain)
            .map(|(&v, &g)| scale * f64::from(g) * v)
            .collect();
        let cs = &table[POOL * j * IDX_ROT..][..IDX_ROT];
        for i in 0..IDX_ROT / 2 {
            let (c, s) = (f64::from(cs[2 * i]), f64::from(cs[2 * i + 1]));
            let (x0, x1) = (y[i], y[i + IDX_ROT / 2]);
            y[i] = x0 * c - x1 * s;
            y[i + IDX_ROT / 2] = x0 * s + x1 * c;
        }
        (y, scale)
    }

    /// The selector's inputs: raw indexer keys (`ctx` rows of 128 f16, the
    /// rows of [`TIE_POOLS`] zero when `tie`; a pool launch takes its rows
    /// through [`pool_rows`]), the key and query gains, the rope table, the
    /// last three on the host and on the device.
    struct Idx {
        raw: Vec<u16>,
        gk: Vec<f32>,
        gq: Vec<f32>,
        table: Vec<f32>,
        ctx: usize,
        gk_d: DeviceBuffer<f32>,
        gq_d: DeviceBuffer<f32>,
        table_d: DeviceBuffer<f32>,
    }

    fn idx_inputs(stream: &CudaStream, ctx: usize, seed: u32, tie: bool) -> Result<Idx, GateError> {
        let mut raw = to16(
            &activations(IDX_DIM, ctx, seed)
                .iter()
                .map(|v| v * IDX_SCALE)
                .collect::<Vec<_>>(),
        );
        if tie {
            raw[TIE_POOLS.start * POOL * IDX_DIM..TIE_POOLS.end * POOL * IDX_DIM].fill(0);
        }
        let gain = |s: u32| -> Vec<f32> {
            activations(IDX_DIM, 1, s)
                .iter()
                .map(|v| 1.2 + 0.4 * v)
                .collect()
        };
        let (gk, gq) = (gain(seed + 1), gain(seed + 2));
        let table = idx_table(ctx)?;
        Ok(Idx {
            gk_d: DeviceBuffer::from_host(stream, &gk)?,
            gq_d: DeviceBuffer::from_host(stream, &gq)?,
            table_d: DeviceBuffer::from_host(stream, &table)?,
            raw,
            gk,
            gq,
            table,
            ctx,
        })
    }

    /// The pool clause's crafted input: [`idx_inputs`]' at [`ORDER_CTX`] with,
    /// in every pool, each even unturned value holding `(s·2^k, s·2^(k−24),
    /// s·2^(k−24), −s·2^k)` over the four rows, `k` cycling 10..=15 and `s`
    /// alternating. [`idx_inputs`]' four-row sums are exact in f32 in any
    /// order; these are not: left to right the mean is 0, pairwise
    /// `s·2^(k−26)`, reversed `s·2^(k−25)`.
    fn order_inputs(stream: &CudaStream) -> Result<Idx, GateError> {
        let mut idx = idx_inputs(stream, ORDER_CTX, 501, false)?;
        for j in 0..ORDER_CTX / POOL {
            let dims = (IDX_ROT..IDX_DIM).step_by(2).zip((10..16).cycle());
            for (i, (d, k)) in dims.enumerate() {
                let s = if (i + j) % 2 == 0 { 1.0f32 } else { -1.0 };
                let (a, e) = (s * 2f32.powi(k), s * 2f32.powi(k - 24));
                for (row, v) in [a, e, e, -a].into_iter().enumerate() {
                    idx.raw[(POOL * j + row) * IDX_DIM + d] = f32_to_f16_bits(v);
                }
            }
        }
        Ok(idx)
    }

    /// The pool pass's inputs for a launch over the consecutive counts `c0
    /// ..= c1` of `idx`'s raw keys, on the device: the launch's rows (`[c1 −
    /// c0 + 1][IDX_DIM]` f32, perturbed between f16 values so rounding must
    /// recover the reference keys) and the raw key ring of the
    /// positions before it (slot `p mod RING_ROWS`, the slots of no position
    /// [`NAN16`]).
    fn pool_rows(
        stream: &CudaStream,
        idx: &Idx,
        (c0, c1): (usize, usize),
    ) -> Result<(DeviceBuffer<f32>, DeviceBuffer<u16>), GateError> {
        let start = c0 - 1;
        let kr: Vec<f32> = idx.raw[start * IDX_DIM..c1 * IDX_DIM]
            .iter()
            .map(|&h| {
                let x = half_to_f32(h);
                // At most a quarter f16 ULP away, so the reference key stays x.
                x + x * (1.0 / 8192.0)
            })
            .collect();
        let mut ring = vec![NAN16; RING_ROWS * IDX_DIM];
        for p in start.saturating_sub(RING_ROWS)..start {
            let at = p % RING_ROWS * IDX_DIM;
            ring[at..at + IDX_DIM].copy_from_slice(&idx.raw[p * IDX_DIM..(p + 1) * IDX_DIM]);
        }
        Ok((
            DeviceBuffer::from_host(stream, &kr)?,
            DeviceBuffer::from_host(stream, &ring)?,
        ))
    }

    /// The pooled plane after the pool pass over counts `1 ..= n` in
    /// launches of `chunk` rows, from a plane of [`SENTINEL`]: the device
    /// plane and its host copy.
    fn pool_plane(
        qk: &QsaKernels,
        stream: &CudaStream,
        idx: &Idx,
        n: usize,
        chunk: usize,
        fault: FaultSink,
    ) -> Result<(DeviceBuffer<u16>, Vec<u16>), GateError> {
        let mut pooled =
            DeviceBuffer::from_host(stream, &vec![SENTINEL; pools_for(idx.ctx) * IDX_DIM])?;
        let mut c0 = 1usize;
        while c0 <= n {
            let counts: Vec<u32> = (c0..=n.min(c0 + chunk - 1))
                .map(u32::try_from)
                .collect::<Result<_, _>>()?;
            let nk = DeviceBuffer::from_host(stream, &counts)?;
            let (kr, ring) = pool_rows(stream, idx, (c0, c0 + counts.len() - 1))?;
            qk.enqueue_pool(
                stream,
                PoolArgs {
                    kr: &kr,
                    ring: &ring,
                    gain: &idx.gk_d,
                    table: &idx.table_d,
                    n_keys: &nk,
                    eps: EPS,
                    ctx: idx.ctx,
                    m: counts.len(),
                    fault,
                    pooled: &mut pooled,
                },
            )?;
            stream.synchronize()?;
            c0 += chunk;
        }
        let host = pooled.to_host_vec(stream)?;
        Ok((pooled, host))
    }

    /// What one selection launch pair leaves, read back for its `m` rows.
    struct Sel {
        q_out: Vec<f32>,
        scores: Vec<f32>,
        list: Vec<u32>,
        n_sel: Vec<u32>,
    }

    /// One selection (score and top-k) of the rows `counts` with raw queries
    /// `q` (`[m][4][128]`) into `scratch`, read back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernels, the stream and sink, the inputs, the plane, the rows and the scratch"
    )]
    fn run_select(
        qk: &QsaKernels,
        stream: &CudaStream,
        fault: FaultSink,
        idx: &Idx,
        pooled: &DeviceBuffer<u16>,
        q: &[f32],
        counts: &[u32],
        scratch: &mut QsaScratch,
    ) -> Result<Sel, GateError> {
        select_form(qk, stream, fault, (idx, pooled), (q, counts), scratch, None)
    }

    /// The selection of `counts` rows in the form of [`QsaKernels::enqueue_select`], or for `live` cache rows
    /// in [`QsaKernels::enqueue_select_live`]'s.
    fn select_form(
        qk: &QsaKernels,
        stream: &CudaStream,
        fault: FaultSink,
        (idx, pooled): (&Idx, &DeviceBuffer<u16>),
        (q, counts): (&[f32], &[u32]),
        scratch: &mut QsaScratch,
        live: Option<usize>,
    ) -> Result<Sel, GateError> {
        let m = counts.len();
        let qd = DeviceBuffer::from_host(stream, q)?;
        let nk = DeviceBuffer::from_host(stream, counts)?;
        let a = SelectArgs {
            q: &qd,
            gain: &idx.gq_d,
            table: &idx.table_d,
            n_keys: &nk,
            pooled,
            eps: EPS,
            ctx: idx.ctx,
            kept: KEPT,
            m,
            fault,
            scratch,
        };
        match live {
            None => qk.enqueue_select(stream, a)?,
            Some(rows) => qk.enqueue_select_live(stream, a, rows)?,
        }
        stream.synchronize()?;
        let pools = pools_for(idx.ctx);
        let take = |v: Vec<f32>, n: usize| v[..n].to_vec();
        Ok(Sel {
            q_out: take(scratch.q_out.to_host_vec(stream)?, m * IDX_HEADS * IDX_DIM),
            scores: take(scratch.scores.to_host_vec(stream)?, m * pools),
            list: scratch.list.to_host_vec(stream)?[..m * WIDTH].to_vec(),
            n_sel: scratch.n_sel.to_host_vec(stream)?[..m].to_vec(),
        })
    }

    /// Row `t`'s list as the launch wrote it.
    fn row_list(s: &Sel, t: usize) -> &[u32] {
        &s.list[t * WIDTH..t * WIDTH + (s.n_sel[t] as usize).min(WIDTH)]
    }

    /// Row `t`'s list by `runtime::qsa`'s rule on the launch's own scores: the
    /// identity below the dense edge, else the kept pools (the lower on a tie)
    /// and the tail; empty for a count of zero or past the cache.
    fn want_list(s: &Sel, t: usize, count: usize, ctx: usize) -> Vec<u32> {
        if count == 0 || count > ctx {
            return Vec::new();
        }
        let pools = pools_for(ctx);
        let nb = count / POOL;
        qsa_select(qsa_shape(), count, &s.scores[t * pools..t * pools + nb])
    }

    /// The seeded raw indexer queries of `m` rows.
    fn idx_queries(m: usize, seed: u32) -> Vec<f32> {
        activations(IDX_DIM, m * IDX_HEADS, seed)
            .iter()
            .map(|v| v * IDX_SCALE)
            .collect()
    }

    /// Each head's dot is finite while the four-head score overflows f32.
    fn score_sum_check(gpu: &Gpu, qk: &QsaKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let ctx = (KEPT + 1) * POOL;
        let mut idx = idx_inputs(stream, ctx, 561, false)?;
        for cs in idx.table.as_chunks_mut::<2>().0 {
            *cs = [1.0, 0.0];
        }
        idx.table_d = DeviceBuffer::from_host(stream, &idx.table)?;
        let pooled = DeviceBuffer::from_host(
            stream,
            &vec![f32_to_f16_bits(1.0); pools_for(ctx) * IDX_DIM],
        )?;
        let q = vec![1.0; IDX_HEADS * IDX_DIM];
        let mut scratch = QsaScratch::new(stream, 1, ctx, KEPT)?;
        let mut ok = true;
        for (gain, overflow) in [(1.0e35, false), (1.0e36, true)] {
            idx.gq.fill(gain);
            idx.gq_d = DeviceBuffer::from_host(stream, &idx.gq)?;
            let before = gpu.fault()?;
            let out = run_select(
                qk,
                stream,
                gpu.layer_sink(LAYER)?,
                &idx,
                &pooled,
                &q,
                &[u32::try_from(ctx)?],
                &mut scratch,
            )?;
            let raised = gpu.take_fault()?;
            let dots: Vec<f32> = out
                .q_out
                .as_chunks::<IDX_DIM>()
                .0
                .iter()
                .map(|head| {
                    let mut a = [0.0f32; 4];
                    for wd in (0..IDX_DIM / 2).step_by(4) {
                        for p in 0..4 {
                            a[p] = head[2 * (wd + p)].mul_add(1.0, a[p]);
                            a[p] = head[2 * (wd + p) + 1].mul_add(1.0, a[p]);
                        }
                    }
                    (a[0] + a[1]) + (a[2] + a[3])
                })
                .collect();
            let finite = dots.iter().all(|d| d.is_finite() && *d > 0.0);
            let sum = in_order([dots[0], dots[1], dots[2], dots[3]]);
            let scores = out.scores.iter().all(|s| s.to_bits() == sum.to_bits());
            let want = overflow.then_some(Fault::at(u32::try_from(LAYER)?, FaultSite::PoolSelect));
            let pass = before.is_none()
                && raised == want
                && finite
                && scores
                && sum.is_infinite() == overflow;
            println!(
                "qsa score sum: gain={gain:e} dots={dots:?} sum={sum:e} \
                finite_heads={finite} stored_sum={scores} word={raised:?} want={want:?} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// Every row's selection checks against the host: the query heads bit for
    /// bit [`idx_rule`]'s (NaN for a refused count), each scored pool's score
    /// within its bound of the f64 score on the launch's own heads and pooled
    /// keys, and the list and its length the rule's on the launch's scores.
    /// Returns `(heads, scores, lists, largest measured/bound)`.
    fn select_rows_ok(
        idx: &Idx,
        pooled: &[u16],
        q: &[f32],
        counts: &[usize],
        s: &Sel,
    ) -> (bool, bool, bool, f64) {
        let pools = pools_for(idx.ctx);
        let (mut heads, mut sc, mut lists) = (true, true, true);
        let mut worst = 0.0f64;
        for (t, &c) in counts.iter().enumerate() {
            for h in 0..IDX_HEADS {
                let at = (t * IDX_HEADS + h) * IDX_DIM;
                let got = &s.q_out[at..at + IDX_DIM];
                if c == 0 || c > idx.ctx {
                    heads &= got.iter().all(|v| v.is_nan());
                } else {
                    let p = c - 1;
                    let want = idx_rule(
                        &q[at..at + IDX_DIM],
                        &idx.gq,
                        &idx.table[p * IDX_ROT..(p + 1) * IDX_ROT],
                    );
                    heads &= bits_equal(got, &want);
                }
            }
            if qsa_shape().scored(c, idx.ctx) {
                // PIN(2026-09-27): a head's dot is four rotating chains of 32 fused multiply-adds, then two adds: γ(34) of Σ|q·k|; relu moves no error; the heads' three adds γ(3).
                for j in 0..c / POOL {
                    let key = &pooled[j * IDX_DIM..(j + 1) * IDX_DIM];
                    let (mut s64, mut bound) = (0.0f64, 0.0f64);
                    for h in 0..IDX_HEADS {
                        let qh = &s.q_out[(t * IDX_HEADS + h) * IDX_DIM..][..IDX_DIM];
                        let (mut dot, mut abs) = (0.0f64, 0.0f64);
                        for (a, &b) in qh.iter().zip(key) {
                            let p = f64::from(*a) * f64::from(half_to_f32(b));
                            dot += p;
                            abs += p.abs();
                        }
                        s64 += dot.max(0.0);
                        bound += gamma(34) * abs;
                    }
                    bound += gamma(3) * (s64 + bound);
                    let e = (f64::from(s.scores[t * pools + j]) - s64).abs();
                    worst = worst.max(e / bound.max(f64::MIN_POSITIVE));
                    sc &= e <= bound;
                }
            }
            let want = want_list(s, t, c, idx.ctx);
            lists &= s.n_sel[t] as usize == want.len() && row_list(s, t) == want.as_slice();
        }
        (heads, sc, lists, worst)
    }

    /// Pools `0..complete` of the plane `plane` against [`pool_rule`] bit for
    /// bit and within their band of [`pool_f64`]: `(bit exact, largest
    /// measured/bound)`.
    fn pool_keys_ok(idx: &Idx, plane: &[u16], complete: usize) -> (bool, f64) {
        let mut exact = true;
        let mut worst = 0.0f64;
        for j in 0..complete {
            let got = &plane[j * IDX_DIM..(j + 1) * IDX_DIM];
            exact &= got == pool_rule(&idx.raw, j, &idx.gk, &idx.table, in_order).as_slice();
            let (y, scale64) = pool_f64(&idx.raw, j, &idx.gk, &idx.table);
            let ymax = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            // The mean's three adds err by γ(3) of the rows' absolute sum, which
            // the norm scales up where the rows cancel.
            let rsum = (0..IDX_DIM)
                .map(|d| {
                    (0..POOL)
                        .map(|r| {
                            f64::from(half_to_f32(idx.raw[(POOL * j + r) * IDX_DIM + d]).abs())
                        })
                        .sum::<f64>()
                        / POOL as f64
                })
                .fold(0.0f64, f64::max);
            let gmax = idx
                .gk
                .iter()
                .fold(0.0f64, |m, &g| m.max(f64::from(g).abs()));
            let mean_term = 2.0 * gamma(3) * scale64 * gmax * rsum;
            for (d, &g) in got.iter().enumerate() {
                // PIN(2026-09-27): the f16 rounding (2^-11 relative, 2^-25 below f16's normal range); the mean's adds (γ(3) of the rows' absolute sum, scaled by the norm, both values of a turned pair); the rest of the f32 path — the norm's scale, two products, the turn's two roundings — under 16u of the head's largest.
                let bound =
                    2f64.powi(-11) * y[d].abs() + 2f64.powi(-25) + mean_term + 16.0 * U * ymax;
                let e = (f64::from(half_to_f32(g)) - y[d]).abs();
                worst = worst.max(e / bound);
            }
        }
        (exact, worst)
    }

    /// The pool clause (module doc, 9).
    fn pool_check(gpu: &Gpu, qk: &QsaKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, SEL_CTX, 501, false)?;
        let complete = SEL_N / POOL;
        let (_, a) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let (_, b) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let (exact, worst) = pool_keys_ok(&idx, &a, complete);
        let band = worst <= 1.0;
        let untouched = a[complete * IDX_DIM..].iter().all(|&h| h == SENTINEL);
        let rerun = a == b;
        // Launches of seven rows: every pool is written by the one row that
        // completes it, whatever the launch it sits in.
        let small = 701usize;
        let (_, c) = pool_plane(qk, stream, &idx, small, 7, unl)?;
        let chunked = c[..small / POOL * IDX_DIM] == a[..small / POOL * IDX_DIM]
            && c[small / POOL * IDX_DIM..].iter().all(|&h| h == SENTINEL);
        // Launches of one row, a decode step's: every pool's first three rows
        // come from the ring.
        let (_, one) = pool_plane(qk, stream, &idx, small, 1, unl)?;
        let chunked = chunked && one == c;
        // The crafted input, where the order of the mean's adds moves bits.
        let ord = order_inputs(stream)?;
        let crafted = ORDER_CTX / POOL;
        let (_, o) = pool_plane(qk, stream, &ord, ORDER_CTX, ORDER_CTX, unl)?;
        let (o_exact, o_worst) = pool_keys_ok(&ord, &o, crafted);
        let o_band = o_worst <= 1.0;
        let key =
            |j: usize, sum: fn([f32; 4]) -> f32| pool_rule(&ord.raw, j, &ord.gk, &ord.table, sum);
        let seen = (0..crafted)
            .filter(|&j| {
                let k = key(j, in_order);
                k != key(j, pairwise) && k != key(j, reversed)
            })
            .count();
        let pass =
            exact && band && untouched && rerun && chunked && o_exact && o_band && seen == crafted;
        println!(
            "qsa pool counts 1..={SEL_N} ctx={SEL_CTX}: {complete} pools bit_exact_host={exact} \
             f64 measured/bound {worst:.3e} band={band} incomplete pools untouched={untouched} \
             rerun={rerun} seven-row and one-row launches the same plane={chunked}; crafted \
             ctx={ORDER_CTX}: {crafted} pools bit_exact_host={o_exact} f64 measured/bound \
             {o_worst:.3e} band={o_band}, pairwise and reversed sums move {seen} of {crafted} \
             keys {}",
            verdict(pass)
        );

        // A NaN in one raw row of pool 5.
        let mut bad = idx_inputs(stream, SEL_CTX, 501, false)?;
        bad.raw[(POOL * 5 + 2) * IDX_DIM + 17] = NAN16;
        let before = gpu.fault()?;
        let (_, r) = pool_plane(qk, stream, &bad, SEL_N, SEL_N, gpu.layer_sink(LAYER)?)?;
        let raised = gpu.take_fault()?;
        let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::PoolSelect));
        let nan = r[5 * IDX_DIM..6 * IDX_DIM]
            .iter()
            .any(|&h| !half_to_f32(h).is_finite());
        let others = r[..5 * IDX_DIM] == a[..5 * IDX_DIM] && r[6 * IDX_DIM..] == a[6 * IDX_DIM..];
        let fault_ok = before.is_none() && raised == want && nan && others;
        println!(
            "qsa pool fault: NaN in a raw row of pool 5, layer {LAYER}: word {raised:?} (want \
             {want:?}), pool 5 not finite {nan}, other pools bit-identical {others} {}",
            verdict(fault_ok)
        );

        // Counts 4 and 13 in one launch: row 0 is its own first row and
        // completes pool 0; row 1 is not position 4 + 1 and completes no
        // pool, so only the first-row check raises the fault.
        let mut pooled =
            DeviceBuffer::from_host(stream, &vec![SENTINEL; pools_for(idx.ctx) * IDX_DIM])?;
        let nk = DeviceBuffer::from_host(stream, &[4u32, 13])?;
        let (kr, ring) = pool_rows(stream, &idx, (4, 5))?;
        let before = gpu.fault()?;
        qk.enqueue_pool(
            stream,
            PoolArgs {
                kr: &kr,
                ring: &ring,
                gain: &idx.gk_d,
                table: &idx.table_d,
                n_keys: &nk,
                eps: EPS,
                ctx: idx.ctx,
                m: 2,
                fault: gpu.layer_sink(LAYER)?,
                pooled: &mut pooled,
            },
        )?;
        stream.synchronize()?;
        let raised = gpu.take_fault()?;
        let p = pooled.to_host_vec(stream)?;
        let first = p[..IDX_DIM] == a[..IDX_DIM];
        let unwritten = p[IDX_DIM..].iter().all(|&h| h == SENTINEL);
        let gap_ok = before.is_none() && raised == want && first && unwritten;
        println!(
            "qsa pool fault: counts 4 and 13 in one launch, layer {LAYER}: word {raised:?} (want \
             {want:?}), pool 0 written {first}, the other pools unwritten {unwritten} {}",
            verdict(gap_ok)
        );

        // Counts 1, 9, 3 and 4 in one launch: row 3 completes pool 0, but row
        // 1 of the call is not position 1, so no pool is written.
        let mut pooled =
            DeviceBuffer::from_host(stream, &vec![SENTINEL; pools_for(idx.ctx) * IDX_DIM])?;
        let nk = DeviceBuffer::from_host(stream, &[1u32, 9, 3, 4])?;
        let (kr, ring) = pool_rows(stream, &idx, (1, 4))?;
        let before = gpu.fault()?;
        qk.enqueue_pool(
            stream,
            PoolArgs {
                kr: &kr,
                ring: &ring,
                gain: &idx.gk_d,
                table: &idx.table_d,
                n_keys: &nk,
                eps: EPS,
                ctx: idx.ctx,
                m: 4,
                fault: gpu.layer_sink(LAYER)?,
                pooled: &mut pooled,
            },
        )?;
        stream.synchronize()?;
        let raised = gpu.take_fault()?;
        let none = pooled.to_host_vec(stream)?.iter().all(|&h| h == SENTINEL);
        let skip_ok = before.is_none() && raised == want && none;
        println!(
            "qsa pool fault: counts 1, 9, 3 and 4 in one launch, layer {LAYER}: word {raised:?} \
             (want {want:?}), every pool unwritten {none} {}",
            verdict(skip_ok)
        );

        // The key append of positions 0 and 11 at ctx 12: both map to ring
        // slot 0, so row 1, not position 0 + 1, writes nothing.
        let kr = DeviceBuffer::from_host(
            stream,
            &idx.raw[..2 * IDX_DIM]
                .iter()
                .map(|&h| half_to_f32(h))
                .collect::<Vec<_>>(),
        )?;
        let pos = DeviceBuffer::from_host(stream, &[0u32, 11])?;
        let mut ring = DeviceBuffer::from_host(stream, &vec![NAN16; RING_ROWS * IDX_DIM])?;
        let before = gpu.fault()?;
        qk.enqueue_key_append(
            stream,
            KeyAppendArgs {
                kr: &kr,
                pos: &pos,
                m: 2,
                ctx: 12,
                fault: gpu.layer_sink(LAYER)?,
                ring: &mut ring,
            },
        )?;
        stream.synchronize()?;
        let raised = gpu.take_fault()?;
        let r = ring.to_host_vec(stream)?;
        let row0 = r[..IDX_DIM] == idx.raw[..IDX_DIM];
        let rest = r[IDX_DIM..].iter().all(|&h| h == NAN16);
        let append_ok = before.is_none() && raised == want && row0 && rest;
        println!(
            "qsa key append fault: positions 0 and 11 at ctx 12, layer {LAYER}: word {raised:?} \
             (want {want:?}), slot 0 row 0's key {row0}, the other slots untouched {rest} {}",
            verdict(append_ok)
        );
        Ok(pass && fault_ok && gap_ok && skip_ok && append_ok)
    }

    /// The live form of the selection against the other (module doc, 10).
    fn select_live_check(gpu: &Gpu, qk: &QsaKernels) -> Result<bool, GateError> {
        let (stream, unl) = (gpu.stream(), gpu.unlabelled_sink());
        let idx = idx_inputs(stream, SEL_CTX, 501, false)?;
        let (pooled, _) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let pools = pools_for(SEL_CTX);
        let verify: Vec<usize> = (SEL_ROWS0..=SEL_N).collect();
        let refused = vec![0, SEL_CTX + 1, TIE_COUNT, 2051];
        let mut ok = true;
        for (name, counts, seed) in [
            ("rows", SEL_COUNTS.to_vec(), 561u32),
            ("verify", verify, 562),
            ("wide", wide_counts(), 563),
            ("refused", refused, 564),
            // The last block takes part of its pools: 1,944 are 30 tiles of 64 and 24.
            ("part tile", vec![3001, 2500, 7779], 565),
        ] {
            let most = (counts.iter().copied().filter(|&c| c <= SEL_CTX).max()).unwrap_or(1);
            let q = idx_queries(counts.len(), seed);
            let cu: Vec<u32> =
                (counts.iter().map(|&v| u32::try_from(v))).collect::<Result<_, _>>()?;
            // A scratch a form: what one leaves cannot stand in for the other's.
            let run = |live| -> Result<Sel, GateError> {
                let mut left = QsaScratch::new(stream, counts.len(), SEL_CTX, KEPT)?;
                select_form(qk, stream, unl, (&idx, &pooled), (&q, &cu), &mut left, live)
            };
            let grid = run(None)?;
            for live in [most, SEL_CTX] {
                let s = run(Some(live))?;
                let heads = bits_equal(&s.q_out, &grid.q_out);
                let scores = (counts.iter().enumerate()).all(|(t, &c)| {
                    let nb = if qsa_shape().scored(c, SEL_CTX) {
                        c / POOL
                    } else {
                        0
                    };
                    let at = t * pools..t * pools + nb;
                    bits_equal(&s.scores[at.clone()], &grid.scores[at])
                });
                let lists = s.n_sel == grid.n_sel
                    && (0..counts.len()).all(|t| row_list(&s, t) == row_list(&grid, t));
                let pass = heads && scores && lists && gpu.fault()?.is_none();
                println!(
                    "qsa select live {name} m={} live={live}: heads={heads} scores={scores} lists={lists} \
                     bit-equal to the whole cache's form {}",
                    counts.len(),
                    verdict(pass)
                );
                ok &= pass;
            }
        }

        // A head that is not finite, and a row that sees more pools than the launch's blocks take.
        let counts = [4097u32, u32::try_from(SEL_N)?];
        let q = idx_queries(2, 571);
        let mut bad = q.clone();
        bad[(IDX_HEADS + 2) * IDX_DIM + 40] = f32::NAN;
        let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::PoolSelect));
        for (what, q, live) in [
            ("a NaN head", &bad, SEL_N),
            ("a row past the live", &q, 4097),
        ] {
            let mut left = QsaScratch::new(stream, 2, SEL_CTX, KEPT)?;
            let sink = gpu.layer_sink(LAYER)?;
            select_form(
                qk,
                stream,
                sink,
                (&idx, &pooled),
                (q, &counts),
                &mut left,
                Some(live),
            )?;
            let raised = gpu.take_fault()?;
            let pass = raised == want;
            println!(
                "qsa select live fault: {what}, layer {LAYER}: word {raised:?} (want {want:?}) {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// The selection clause (module doc, 10).
    fn select_check(gpu: &Gpu, qk: &QsaKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, SEL_CTX, 501, false)?;
        let (pooled, ph) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let mut scratch = QsaScratch::new(stream, MAX_ROWS, SEL_CTX, KEPT)?;
        let mut ok = true;

        let to_u32 = |c: &[usize]| -> Result<Vec<u32>, GateError> {
            Ok(c.iter()
                .map(|&v| u32::try_from(v))
                .collect::<Result<_, _>>()?)
        };
        let verify: Vec<usize> = (SEL_ROWS0..=SEL_N).collect();
        for (name, counts, seed) in [
            ("rows", SEL_COUNTS.to_vec(), 511u32),
            ("verify", verify, 512u32),
        ] {
            let q = idx_queries(counts.len(), seed);
            let cu = to_u32(&counts)?;
            let s = run_select(qk, stream, unl, &idx, &pooled, &q, &cu, &mut scratch)?;
            let s2 = run_select(qk, stream, unl, &idx, &pooled, &q, &cu, &mut scratch)?;
            let (heads, sc, lists, worst) = select_rows_ok(&idx, &ph, &q, &counts, &s);
            let rerun =
                s.list == s2.list && s.n_sel == s2.n_sel && bits_equal(&s.scores, &s2.scores);
            let mut alone = true;
            for t in 0..counts.len() {
                let w = IDX_HEADS * IDX_DIM;
                let one = run_select(
                    qk,
                    stream,
                    unl,
                    &idx,
                    &pooled,
                    &q[t * w..(t + 1) * w],
                    &cu[t..=t],
                    &mut scratch,
                )?;
                alone &= row_list(&one, 0) == row_list(&s, t);
            }
            let lens: Vec<u32> = s.n_sel.clone();
            let pass = heads && sc && lists && rerun && alone;
            println!(
                "qsa select {name} counts={counts:?}: heads bit_exact_host={heads} scores \
                 measured/bound {worst:.3e} band={sc} lists = rule on the scores (lower pool on a \
                 tie)={lists} lengths={lens:?} rerun={rerun} each row \
                 = its one-row launch={alone} {}",
                verdict(pass)
            );
            ok &= pass;
        }

        // Past one score group: twenty rows in one launch check as the rows
        // above do, and each group's rows are its own launch's bits (heads,
        // scored pools, list and length).
        let counts = wide_counts();
        let m = counts.len();
        let mut wide = QsaScratch::new(stream, m, SEL_CTX, KEPT)?;
        let q = idx_queries(m, 513);
        let cu = to_u32(&counts)?;
        let s = run_select(qk, stream, unl, &idx, &pooled, &q, &cu, &mut wide)?;
        let (heads, sc, lists, worst) = select_rows_ok(&idx, &ph, &q, &counts, &s);
        let (pools, qw) = (pools_for(SEL_CTX), IDX_HEADS * IDX_DIM);
        let mut grouped = true;
        for g0 in (0..m).step_by(MAX_ROWS) {
            let g1 = (g0 + MAX_ROWS).min(m);
            let one = run_select(
                qk,
                stream,
                unl,
                &idx,
                &pooled,
                &q[g0 * qw..g1 * qw],
                &cu[g0..g1],
                &mut scratch,
            )?;
            grouped &= bits_equal(&one.q_out, &s.q_out[g0 * qw..g1 * qw]);
            for (t, &count) in counts.iter().enumerate().take(g1).skip(g0) {
                let r = t - g0;
                let nb = if qsa_shape().scored(count, SEL_CTX) {
                    count / POOL
                } else {
                    0
                };
                grouped &= bits_equal(
                    &one.scores[r * pools..r * pools + nb],
                    &s.scores[t * pools..t * pools + nb],
                ) && row_list(&one, r) == row_list(&s, t)
                    && one.n_sel[r] == s.n_sel[t];
            }
        }
        let pass = heads && sc && lists && grouped;
        println!(
            "qsa select wide m={m} ({} groups of {MAX_ROWS}): heads bit_exact_host={heads} \
             scores measured/bound {worst:.3e} band={sc} lists = rule={lists} each group = its \
             own launch={grouped} {}",
            m.div_ceil(MAX_ROWS),
            verdict(pass)
        );
        ok &= pass;

        // A tie across the cut: pools 100..700 have zero raw rows, so each
        // scores +0 exactly; at count 4,097 fewer than 512 pools score above
        // it, and the rest of the 512 are the lowest of the tied pools.
        let tie = idx_inputs(stream, SEL_CTX, 521, true)?;
        let (tp, tph) = pool_plane(qk, stream, &tie, TIE_COUNT, TIE_COUNT, unl)?;
        let q = idx_queries(1, 522);
        let s = run_select(
            qk,
            stream,
            unl,
            &tie,
            &tp,
            &q,
            &[u32::try_from(TIE_COUNT)?],
            &mut scratch,
        )?;
        let (_, _, lists, _) = select_rows_ok(&tie, &tph, &q, &[TIE_COUNT], &s);
        let nb = TIE_COUNT / POOL;
        let zeros: Vec<usize> = (0..nb).filter(|&j| s.scores[j] == 0.0).collect();
        let kept_zero = row_list(&s, 0)
            .chunks(POOL)
            .filter(|c| c.len() == POOL && s.scores[c[0] as usize / POOL] == 0.0)
            .count();
        let straddles = kept_zero > 0 && kept_zero < zeros.len();
        let tie_ok = lists && straddles;
        println!(
            "qsa select tie count={TIE_COUNT}: {} pools score +0, the cut keeps {kept_zero} of \
             them (the lowest wanted) lists = rule={lists} tie straddles the cut={straddles} {}",
            zeros.len(),
            verdict(tie_ok)
        );
        ok &= tie_ok;

        // Refused counts: zero and past the cache get empty lists; the row
        // beside them is its clean list.
        let counts = [0usize, SEL_CTX + 1, TIE_COUNT];
        let q = idx_queries(3, 531);
        let cu = to_u32(&counts)?;
        let s = run_select(qk, stream, unl, &idx, &pooled, &q, &cu, &mut scratch)?;
        let (heads, _, lists, _) = select_rows_ok(&idx, &ph, &q, &counts, &s);
        let refused_ok = heads && lists && s.n_sel[0] == 0 && s.n_sel[1] == 0;
        println!(
            "qsa select refused counts={counts:?}: lengths {:?}, refused heads NaN and the rest \
             bit_exact={heads} lists={lists} {}",
            s.n_sel,
            verdict(refused_ok)
        );
        ok &= refused_ok;

        // A NaN in row 1's head 2, and a finite 1e20 there whose square is
        // past f32 (the head's norm has no scale): the fault, a defined list
        // for that row, row 0's the clean list.
        let counts = [4097usize, SEL_N];
        let cu = to_u32(&counts)?;
        let q = idx_queries(2, 541);
        let clean = run_select(qk, stream, unl, &idx, &pooled, &q, &cu, &mut scratch)?;
        for (what, bad) in [("NaN", f32::NAN), ("1e20", 1.0e20)] {
            let mut qn = q.clone();
            qn[(IDX_HEADS + 2) * IDX_DIM + 40] = bad;
            let before = gpu.fault()?;
            let s = run_select(
                qk,
                stream,
                gpu.layer_sink(LAYER)?,
                &idx,
                &pooled,
                &qn,
                &cu,
                &mut scratch,
            )?;
            let raised = gpu.take_fault()?;
            let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::PoolSelect));
            let row1 = row_list(&s, 1);
            let defined = s.n_sel[1] as usize == qsa_shape().list_len(SEL_N)
                && row1.windows(2).all(|w| w[0] < w[1])
                && row1.iter().all(|&v| (v as usize) < SEL_N);
            let row0 = row_list(&s, 0) == row_list(&clean, 0);
            let fault_ok = before.is_none() && raised == want && defined && row0;
            println!(
                "qsa select fault: {what} in row 1's head 2, layer {LAYER}: word {raised:?} (want \
                 {want:?}), row 1's list defined {defined}, row 0 its clean list {row0} {}",
                verdict(fault_ok)
            );
            ok &= fault_ok;
        }

        // Nine rows are past the scratch: refused by name.
        let q9 = idx_queries(9, 551);
        let c9 = vec![TIE_COUNT as u32; 9];
        let (qd, nk) = (
            DeviceBuffer::from_host(stream, &q9)?,
            DeviceBuffer::from_host(stream, &c9)?,
        );
        let r = qk.enqueue_select(
            stream,
            SelectArgs {
                q: &qd,
                gain: &idx.gq_d,
                table: &idx.table_d,
                n_keys: &nk,
                pooled: &pooled,
                eps: EPS,
                ctx: SEL_CTX,
                kept: KEPT,
                m: 9,
                fault: unl,
                scratch: &mut scratch,
            },
        );
        let named = matches!(
            r,
            Err(GpuError::Shape {
                what: "qsa::enqueue_select",
                ..
            })
        );
        println!(
            "qsa select refusal m=9 over a scratch of {MAX_ROWS}: {} {}",
            r.err().map_or("accepted".to_string(), |e| e.to_string()),
            verdict(named)
        );
        // A scratch of more rows than a byte count holds: refused by name
        // before any allocation.
        let r = QsaScratch::new(stream, usize::MAX / 1024, SEL_CTX, KEPT);
        let overflow = matches!(
            r,
            Err(GpuError::Shape {
                what: "qsa::scratch",
                ..
            })
        );
        println!(
            "qsa scratch refusal rows={}: {} {}",
            usize::MAX / 1024,
            r.err().map_or("accepted".to_string(), |e| e.to_string()),
            verdict(overflow)
        );
        Ok(ok && named && overflow)
    }

    /// A selected-flash entry: the segment pass and its merge
    /// (`enqueue_pass_256_p12_sel`), or the prefill flash over each row's
    /// list (`flash_gqa_prefill::enqueue_256_p12_sel`).
    #[derive(Clone, Copy)]
    enum SelFlash {
        Pass,
        Listed,
    }

    /// One selected-flash launch of `m` rows through `entry` over the lists
    /// and lengths on the device, into fresh scratch, read back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernels, the stream and sink, the entry, the rows, the lists, the cache and its height"
    )]
    fn run_sel(
        ks: (&FlashGqaKernels, &FlashGqaPrefill),
        stream: &CudaStream,
        fault: FaultSink,
        entry: SelFlash,
        q: &[f32],
        lists: (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        m: usize,
        (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        ctx: usize,
    ) -> Result<Vec<f32>, GateError> {
        let kv = CachePlanes::F16 { kc, vc };
        run_sel_kv(ks, stream, fault, entry, q, lists, m, kv, ctx)
    }

    /// [`run_sel`] over planes of either cache format.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernels, the stream and sink, the entry, the rows, the lists, the cache and its height"
    )]
    fn run_sel_kv(
        (k, kp): (&FlashGqaKernels, &FlashGqaPrefill),
        stream: &CudaStream,
        fault: FaultSink,
        entry: SelFlash,
        q: &[f32],
        (list, n_sel): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        m: usize,
        kv: CachePlanes<'_>,
        ctx: usize,
    ) -> Result<Vec<f32>, GateError> {
        let qd = DeviceBuffer::from_host(stream, q)?;
        let mut y = DeviceBuffer::<f32>::zeroed(stream, m * Q38.width())?;
        let attn = GqaListArgs {
            q: &qd,
            kv,
            list,
            n_sel,
            width: WIDTH,
            scale: scale(),
            n_kv: N_KV,
            ctx,
            m,
            fault,
            y: &mut y,
        };
        match entry {
            SelFlash::Pass => {
                let mut pv = DeviceBuffer::<f32>::zeroed(
                    stream,
                    listed_partials_v_len_256(m, N_HEAD_Q38, WIDTH),
                )?;
                let mut pms = DeviceBuffer::<f32>::zeroed(
                    stream,
                    listed_partials_ms_len(m, N_HEAD_Q38, WIDTH),
                )?;
                k.enqueue_pass_256_p12_sel(
                    stream,
                    GqaSelArgs {
                        attn,
                        part_v: &mut pv,
                        part_ms: &mut pms,
                        gate: None,
                    },
                    N_HEAD_Q38,
                )?;
            }
            SelFlash::Listed => kp.enqueue_256_p12_sel(stream, attn, N_HEAD_Q38)?,
        }
        stream.synchronize()?;
        Ok(y.to_host_vec(stream)?)
    }

    /// The exact attention of every (row, head) of a selected launch over the
    /// row's listed keys ([`exact`] on the gathered rows), in the launch's
    /// order; [`judge`] reads a pass's band from them.
    fn exact_listed(q: &[f32], lists: &[Vec<u32>], cache: &HostCache) -> Vec<Exact> {
        par_map(lists.len() * N_HEAD_Q38, |i| {
            let (t, h) = (i / N_HEAD_Q38, i % N_HEAD_Q38);
            let list = &lists[t];
            let plane = (h / Q38.group()) * cache.ctx * HEAD;
            let gather = |src: &[f32]| -> Vec<f32> {
                list.iter()
                    .flat_map(|&r| src[plane + r as usize * HEAD..][..HEAD].iter().copied())
                    .collect()
            };
            let (kh, vh) = (gather(&cache.kf), gather(&cache.vf));
            exact(&q[i * HEAD..(i + 1) * HEAD], &kh, &vh, list.len(), scale())
        })
    }

    /// `bits`, a plane of [`SEL_CTX`] rows a key head, with every row that no
    /// list of `lists` names NaN.
    fn nan_unlisted(bits: &[u16], lists: &[Vec<u32>]) -> Vec<u16> {
        let mut named = vec![false; SEL_CTX];
        for &r in lists.iter().flatten() {
            named[r as usize] = true;
        }
        bits.iter()
            .enumerate()
            .map(|(i, &h)| {
                if named[(i / HEAD) % SEL_CTX] {
                    h
                } else {
                    NAN16
                }
            })
            .collect()
    }

    /// The selected flash's clauses (module doc, 11–13).
    fn sel_flash_check(
        gpu: &Gpu,
        ks: (&FlashGqaKernels, &FlashGqaPrefill),
        qk: &QsaKernels,
    ) -> Result<bool, GateError> {
        let (k, kp) = ks;
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, SEL_CTX, 601, false)?;
        let (pooled, _) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let mut scratch = QsaScratch::new(stream, wide_counts().len(), SEL_CTX, KEPT)?;
        let c = cache(stream, HEAD, N_KV, SEL_CTX, SEL_N, 610)?;
        let w = Q38.width();
        let mut ok = true;

        // 11. At counts up to 2,051 the list is every token; the selected
        // pass must give the dense pack-of-four pass's bits, and the listed
        // prefill flash the dense pack-of-four prefill flash's.
        let dense_rows: Vec<usize> = (WIDTH - 7..=WIDTH).collect();
        for (name, counts) in [("one-row", SEL_DENSE.to_vec()), ("rows", dense_rows)] {
            let one_row = name == "one-row";
            let launches: Vec<Vec<usize>> = if one_row {
                counts.iter().map(|&n| vec![n]).collect()
            } else {
                vec![counts.clone()]
            };
            for cs in launches {
                let m = cs.len();
                let cu: Vec<u32> = cs
                    .iter()
                    .map(|&v| u32::try_from(v))
                    .collect::<Result<_, _>>()?;
                run_select(
                    qk,
                    stream,
                    unl,
                    &idx,
                    &pooled,
                    &idx_queries(m, 611),
                    &cu,
                    &mut scratch,
                )?;
                let q: Vec<f32> = activations(HEAD, m * N_HEAD_Q38, 612)
                    .iter()
                    .map(|v| v * SEED_Q_SCALE)
                    .collect();
                let ys = run_sel(
                    ks,
                    stream,
                    unl,
                    SelFlash::Pass,
                    &q,
                    (&scratch.list, &scratch.n_sel),
                    m,
                    (&c.kc, &c.vc),
                    SEL_CTX,
                )?;
                let yl = run_sel(
                    ks,
                    stream,
                    unl,
                    SelFlash::Listed,
                    &q,
                    (&scratch.list, &scratch.n_sel),
                    m,
                    (&c.kc, &c.vc),
                    SEL_CTX,
                )?;
                let yd = run_dec(k, stream, unl, Q38, &q, &cu, (&c.kc, &c.vc), SEL_CTX, true)?;
                let yp = run_pref(kp, gpu, Q38, &q, &cu, (&c.kc, &c.vc), SEL_CTX)?;
                let (same, listed) = (bits_equal(&ys, &yd), bits_equal(&yl, &yp));
                println!(
                    "qsa flash dense edge pass=mma counts={cs:?}: selected = dense p4 bit for \
                     bit {same} listed = dense p4 prefill bit for bit {listed} {}",
                    verdict(same && listed)
                );
                ok &= same && listed;
            }
        }

        // 12. Past 2,051: each row within the band of the exact attention
        // over its listed keys; NaN in every cache row no list names changes
        // no bit; the eight rows each their one-row launch; a rerun.
        // PIN(2026-09-27): the band is `exact`'s at n = the list's length — the segments and tiles are cut over list positions as the dense flash cuts them over the cache, so its model holds term for term.
        let verify: Vec<usize> = (SEL_ROWS0..=SEL_N).collect();
        for (name, counts) in [
            ("one-row", SEL_COUNTS[1..].to_vec()),
            ("verify", verify),
            ("wide", wide_counts()),
        ] {
            let launches: Vec<Vec<usize>> = if name == "one-row" {
                counts.iter().map(|&n| vec![n]).collect()
            } else {
                vec![counts.clone()]
            };
            for cs in launches {
                let m = cs.len();
                let cu: Vec<u32> = cs
                    .iter()
                    .map(|&v| u32::try_from(v))
                    .collect::<Result<_, _>>()?;
                let qi = idx_queries(m, 621);
                let s = run_select(qk, stream, unl, &idx, &pooled, &qi, &cu, &mut scratch)?;
                let lists: Vec<Vec<u32>> = (0..m).map(|t| row_list(&s, t).to_vec()).collect();
                let q: Vec<f32> = activations(HEAD, m * N_HEAD_Q38, 622)
                    .iter()
                    .map(|v| v * SEED_Q_SCALE)
                    .collect();
                // The planes with every row outside the lists' union NaN.
                let kn = DeviceBuffer::from_host(stream, &nan_unlisted(&c.kb, &lists))?;
                let vn = DeviceBuffer::from_host(stream, &nan_unlisted(&c.vb, &lists))?;
                let exacts = exact_listed(&q, &lists, &c.host);
                let lsel = (&scratch.list, &scratch.n_sel);
                let y = run_sel(
                    ks,
                    stream,
                    unl,
                    SelFlash::Pass,
                    &q,
                    lsel,
                    m,
                    (&c.kc, &c.vc),
                    SEL_CTX,
                )?;
                let y2 = run_sel(
                    ks,
                    stream,
                    unl,
                    SelFlash::Pass,
                    &q,
                    lsel,
                    m,
                    (&c.kc, &c.vc),
                    SEL_CTX,
                )?;
                let yn = run_sel(
                    ks,
                    stream,
                    unl,
                    SelFlash::Pass,
                    &q,
                    lsel,
                    m,
                    (&kn, &vn),
                    SEL_CTX,
                )?;
                let mut yl = Vec::new();
                for kv in [(&c.kc, &c.vc), (&c.kc, &c.vc), (&kn, &vn)] {
                    yl.push(run_sel(
                        ks,
                        stream,
                        unl,
                        SelFlash::Listed,
                        &q,
                        lsel,
                        m,
                        kv,
                        SEL_CTX,
                    )?);
                }
                let (band, worst) = judge(&exacts, &y, Pass::Mma);
                let (rerun, nan_same) = (bits_equal(&y, &y2), bits_equal(&y, &yn));
                let (l_band, l_worst) = judge(&exacts, &yl[0], Pass::Prefill);
                let l_same = bits_equal(&yl[0], &yl[1]) && bits_equal(&yl[0], &yl[2]);
                let (mut alone, mut l_alone) = (true, true);
                if m > 1 {
                    let qw = IDX_HEADS * IDX_DIM;
                    for t in 0..m {
                        run_select(
                            qk,
                            stream,
                            unl,
                            &idx,
                            &pooled,
                            &qi[t * qw..(t + 1) * qw],
                            &cu[t..=t],
                            &mut scratch,
                        )?;
                        let yo = run_sel(
                            ks,
                            stream,
                            unl,
                            SelFlash::Pass,
                            &q[t * w..(t + 1) * w],
                            (&scratch.list, &scratch.n_sel),
                            1,
                            (&c.kc, &c.vc),
                            SEL_CTX,
                        )?;
                        alone &= bits_equal(&yo, &y[t * w..(t + 1) * w]);
                        let yo = run_sel(
                            ks,
                            stream,
                            unl,
                            SelFlash::Listed,
                            &q[t * w..(t + 1) * w],
                            (&scratch.list, &scratch.n_sel),
                            1,
                            (&c.kc, &c.vc),
                            SEL_CTX,
                        )?;
                        l_alone &= bits_equal(&yo, &yl[0][t * w..(t + 1) * w]);
                    }
                    // The m-row selection again, for the clause's later checks.
                    run_select(qk, stream, unl, &idx, &pooled, &qi, &cu, &mut scratch)?;
                }
                let pass_ok = band && rerun && nan_same && alone;
                let l_ok = l_band && l_same && l_alone;
                println!(
                    "qsa flash {name} pass=mma counts={cs:?} lengths={:?}: measured/bound \
                     {worst:.3e} band={band} rerun={rerun} nan_in_unlisted_rows_same={nan_same} \
                     rows = one-row launches={alone}; listed prefill measured/bound \
                     {l_worst:.3e} band={l_band} rerun and nan_in_unlisted_rows_same={l_same} \
                     rows = one-row launches={l_alone} {}",
                    s.n_sel,
                    verdict(pass_ok && l_ok)
                );
                ok &= pass_ok && l_ok;
            }
        }

        let mut pooled_g = DeviceBuffer::from_host(stream, &pooled.to_host_vec(stream)?)?;
        let mut pv = DeviceBuffer::<f32>::zeroed(
            stream,
            listed_partials_v_len_256(MAX_ROWS, N_HEAD_Q38, WIDTH),
        )?;
        let mut pms = DeviceBuffer::<f32>::zeroed(
            stream,
            listed_partials_ms_len(MAX_ROWS, N_HEAD_Q38, WIDTH),
        )?;
        for (entry, counts, seed) in [
            (SelFlash::Pass, (SEL_ROWS0..=SEL_N).collect::<Vec<_>>(), 631),
            (SelFlash::Listed, wide_counts(), 633),
        ] {
            let cs: Vec<u32> = counts
                .into_iter()
                .map(u32::try_from)
                .collect::<Result<_, _>>()?;
            let m = cs.len();
            let qi = DeviceBuffer::from_host(stream, &idx_queries(m, seed))?;
            let qa = DeviceBuffer::from_host(
                stream,
                &activations(HEAD, m * N_HEAD_Q38, seed + 1)
                    .iter()
                    .map(|v| v * SEED_Q_SCALE)
                    .collect::<Vec<_>>(),
            )?;
            let nk = DeviceBuffer::from_host(stream, &cs)?;
            // The pool pass takes a sequence's consecutive rows: the m counts
            // that end at the launch's highest.
            let hi = usize::try_from(cs.iter().copied().max().unwrap_or(0))?;
            let lo = hi + 1 - m;
            let pool_nk = DeviceBuffer::from_host(
                stream,
                &(lo..=hi)
                    .map(u32::try_from)
                    .collect::<Result<Vec<_>, _>>()?,
            )?;
            let (pool_kr, pool_ring) = pool_rows(stream, &idx, (lo, hi))?;
            let mut ya = DeviceBuffer::<f32>::zeroed(stream, m * w)?;
            let mut yg = DeviceBuffer::<f32>::zeroed(stream, m * w)?;
            let mut chain = |s: &CudaStream, y: &mut DeviceBuffer<f32>| -> Result<(), GpuError> {
                qk.enqueue_pool(
                    s,
                    PoolArgs {
                        kr: &pool_kr,
                        ring: &pool_ring,
                        gain: &idx.gk_d,
                        table: &idx.table_d,
                        n_keys: &pool_nk,
                        eps: EPS,
                        ctx: SEL_CTX,
                        m,
                        fault: unl,
                        pooled: &mut pooled_g,
                    },
                )?;
                qk.enqueue_select(
                    s,
                    SelectArgs {
                        q: &qi,
                        gain: &idx.gq_d,
                        table: &idx.table_d,
                        n_keys: &nk,
                        pooled: &pooled_g,
                        eps: EPS,
                        ctx: SEL_CTX,
                        kept: KEPT,
                        m,
                        fault: unl,
                        scratch: &mut scratch,
                    },
                )?;
                let attn = GqaListArgs {
                    q: &qa,
                    kv: CachePlanes::F16 {
                        kc: &c.kc,
                        vc: &c.vc,
                    },
                    list: &scratch.list,
                    n_sel: &scratch.n_sel,
                    width: WIDTH,
                    scale: scale(),
                    n_kv: N_KV,
                    ctx: SEL_CTX,
                    m,
                    fault: unl,
                    y,
                };
                match entry {
                    SelFlash::Pass => k.enqueue_pass_256_p12_sel(
                        s,
                        GqaSelArgs {
                            attn,
                            part_v: &mut pv,
                            part_ms: &mut pms,
                            gate: None,
                        },
                        N_HEAD_Q38,
                    ),
                    SelFlash::Listed => kp.enqueue_256_p12_sel(s, attn, N_HEAD_Q38),
                }
            };
            chain(stream, &mut ya)?;
            stream.synchronize()?;
            let eager = ya.to_host_vec(stream)?;
            let graph = gpu.capture(|s| chain(s, &mut yg))?;
            graph.launch(stream)?;
            stream.synchronize()?;
            let same = bits_equal(&yg.to_host_vec(stream)?, &eager);
            let (kernel, nodes, segments, threads) = match entry {
                SelFlash::Pass => (
                    "gqa_flash_seg_mma_256_p12_sel",
                    5,
                    listed_segments(WIDTH),
                    PACK_12 * 32,
                ),
                SelFlash::Listed => ("gqa_prefill_flash_256_p12_sel", 4, 1, 256),
            };
            let grid = [u32::try_from(m * N_KV * segments)?, 1, 1];
            let block = [u32::try_from(threads)?, 1, 1];
            let shape = graph
                .nodes()?
                .into_iter()
                .filter_map(|n| n.kernel)
                .find(|n| n.name.starts_with(kernel))
                .is_some_and(|n| n.grid == grid && n.block == block);
            let pass = same && graph.node_count() == nodes && shape;
            println!(
                "qsa chain {kernel} m={m}: eager={same} shape={shape} {}",
                verdict(pass)
            );
            ok &= pass;
        }

        // 13. Refusals: row 0's list naming the cache's height raises
        // pool_select, row 1's length zero and past the width raise key_count;
        // those rows NaN, the other row bit for bit its clean output.
        let cs = [u32::try_from(TIE_COUNT)?, u32::try_from(SEL_N)?];
        let s = run_select(
            qk,
            stream,
            unl,
            &idx,
            &pooled,
            &idx_queries(2, 641),
            &cs,
            &mut scratch,
        )?;
        let q: Vec<f32> = activations(HEAD, 2 * N_HEAD_Q38, 642)
            .iter()
            .map(|v| v * SEED_Q_SCALE)
            .collect();
        let clean_l = DeviceBuffer::from_host(stream, &s.list)?;
        let clean_n = DeviceBuffer::from_host(stream, &s.n_sel)?;
        let clean = run_sel(
            ks,
            stream,
            unl,
            SelFlash::Pass,
            &q,
            (&clean_l, &clean_n),
            2,
            (&c.kc, &c.vc),
            SEL_CTX,
        )?;
        let clean_ls = run_sel(
            ks,
            stream,
            unl,
            SelFlash::Listed,
            &q,
            (&clean_l, &clean_n),
            2,
            (&c.kc, &c.vc),
            SEL_CTX,
        )?;
        let mut bad_list = s.list.clone();
        bad_list[7] = u32::try_from(SEL_CTX)?;
        let cases = [
            (
                "list entry at the cache's height",
                bad_list,
                s.n_sel.clone(),
                0,
                FaultSite::PoolSelect,
            ),
            (
                "length 0",
                s.list.clone(),
                vec![s.n_sel[0], 0],
                1,
                FaultSite::KeyCount,
            ),
            (
                "length past the width",
                s.list.clone(),
                vec![s.n_sel[0], u32::try_from(WIDTH + 1)?],
                1,
                FaultSite::KeyCount,
            ),
        ];
        for (what, l, n, bad_row, site) in cases {
            let ld = DeviceBuffer::from_host(stream, &l)?;
            let nd = DeviceBuffer::from_host(stream, &n)?;
            let before = gpu.fault()?;
            let y = run_sel(
                ks,
                stream,
                gpu.layer_sink(LAYER)?,
                SelFlash::Pass,
                &q,
                (&ld, &nd),
                2,
                (&c.kc, &c.vc),
                SEL_CTX,
            )?;
            let raised = gpu.take_fault()?;
            let yl = run_sel(
                ks,
                stream,
                gpu.layer_sink(LAYER)?,
                SelFlash::Listed,
                &q,
                (&ld, &nd),
                2,
                (&c.kc, &c.vc),
                SEL_CTX,
            )?;
            let raised_l = gpu.take_fault()?;
            let want = Some(Fault::at(u32::try_from(LAYER)?, site));
            let other = 1 - bad_row;
            let nan = y[bad_row * w..(bad_row + 1) * w].iter().all(|v| v.is_nan());
            let others = bits_equal(
                &y[other * w..(other + 1) * w],
                &clean[other * w..(other + 1) * w],
            );
            let l_nan = yl[bad_row * w..(bad_row + 1) * w]
                .iter()
                .all(|v| v.is_nan());
            let l_others = bits_equal(
                &yl[other * w..(other + 1) * w],
                &clean_ls[other * w..(other + 1) * w],
            );
            let listed = raised_l == want && l_nan && l_others;
            let f_ok = before.is_none() && raised == want && nan && others && listed;
            println!(
                "qsa flash fault pass=mma: {what} at row {bad_row}, layer {LAYER}: word \
                 {raised:?} (want {want:?}), that row NaN {nan}, the other row bit-identical \
                 {others}; listed prefill word {raised_l:?}, that row NaN {l_nan}, the other \
                 row bit-identical {l_others} {}",
                verdict(f_ok)
            );
            ok &= f_ok;
        }

        // The entry takes a key head's eight or twelve heads in one block: a
        // group of sixteen (32 heads over 2, the 16-pack's own entry) and of
        // twenty-four (48 over 2, two packs) are refused by name.
        // PIN(2026-12-09): 942b71302 added the group of eight (Qwen4's PACK_8)
        // to this entry, so the 16-heads-over-2 case this loop refused is
        // admitted now, and the length check alone refuses its short buffers.
        for n_head in [N_KV * 16, N_HEAD_Q38 * 2] {
            let qd = DeviceBuffer::from_host(stream, &q)?;
            let mut pv = DeviceBuffer::<f32>::zeroed(stream, 1)?;
            let mut pms = DeviceBuffer::<f32>::zeroed(stream, 1)?;
            let mut y = DeviceBuffer::<f32>::zeroed(stream, 1)?;
            for entry in [SelFlash::Pass, SelFlash::Listed] {
                let attn = GqaListArgs {
                    q: &qd,
                    kv: CachePlanes::F16 {
                        kc: &c.kc,
                        vc: &c.vc,
                    },
                    list: &clean_l,
                    n_sel: &clean_n,
                    width: WIDTH,
                    scale: scale(),
                    n_kv: N_KV,
                    ctx: SEL_CTX,
                    m: 2,
                    fault: unl,
                    y: &mut y,
                };
                let (name, want, r) = match entry {
                    SelFlash::Pass => (
                        "flash",
                        "flash_gqa::enqueue_256_p12_sel",
                        k.enqueue_pass_256_p12_sel(
                            stream,
                            GqaSelArgs {
                                attn,
                                part_v: &mut pv,
                                part_ms: &mut pms,
                                gate: None,
                            },
                            n_head,
                        ),
                    ),
                    SelFlash::Listed => (
                        "listed prefill",
                        "flash_gqa_prefill::enqueue_256_p12_sel",
                        kp.enqueue_256_p12_sel(stream, attn, n_head),
                    ),
                };
                // The buffers are too short as well, so the group's own
                // refusal is told from the length check's by its words.
                let named = matches!(
                    &r,
                    Err(GpuError::Shape { what, detail })
                        if *what == want && detail.contains("query heads in groups of")
                );
                println!(
                    "qsa {name} group refusal {n_head} heads over {N_KV}: {} {}",
                    r.err().map_or("accepted".to_string(), |e| e.to_string()),
                    verdict(named)
                );
                ok &= named;
            }
        }
        ok &= window_refusals(
            gpu,
            "flash_gqa_prefill::enqueue_256_p12_sel",
            "qsa listed prefill",
            WindowCase {
                q: &q,
                planes: (&c.kb, &c.vb),
                counts: &s.n_sel,
                y: &clean_ls,
                heads: (N_HEAD_Q38, N_KV),
                ctx: SEL_CTX,
                scale: scale(),
            },
            |stream, args| {
                kp.enqueue_256_p12_sel(
                    stream,
                    GqaListArgs {
                        q: args.q,
                        kv: CachePlanes::F16 {
                            kc: args.kc,
                            vc: args.vc,
                        },
                        list: &clean_l,
                        n_sel: args.n_keys,
                        width: WIDTH,
                        scale: args.scale,
                        n_kv: args.n_kv,
                        ctx: args.ctx,
                        m: args.t,
                        fault: args.fault,
                        y: args.y,
                    },
                    args.n_head,
                )
            },
        )?;
        Ok(ok)
    }

    /// The q8_0 selected flashes' clause (module doc, 21).
    fn sel_flash_q8_check(
        gpu: &Gpu,
        ks: (&FlashGqaKernels, &FlashGqaPrefill),
        qk: &QsaKernels,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, SEL_CTX, 651, false)?;
        let (pooled, _) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let mut scratch = QsaScratch::new(stream, ROWS, SEL_CTX, KEPT)?;
        let c = cache_q8(stream, SEL_CTX, SEL_N, 652)?;
        let q8 = |sentinel: bool| {
            if sentinel {
                CachePlanes::Q8 {
                    kq: &c.knq,
                    kd: &c.knd,
                    vq: &c.vnq,
                    vd: &c.vnd,
                }
            } else {
                CachePlanes::Q8 {
                    kq: &c.kq,
                    kd: &c.kd,
                    vq: &c.vq,
                    vd: &c.vd,
                }
            }
        };
        let twin = CachePlanes::F16 {
            kc: &c.k16,
            vc: &c.v16,
        };
        let entries = [
            (SelFlash::Pass, "pass"),
            (SelFlash::Listed, "listed prefill"),
        ];
        let w = Q38.width();
        let mut ok = true;
        let verify: Vec<usize> = (SEL_ROWS0..=SEL_N).collect();
        let mut launches: Vec<Vec<usize>> = [WIDTH, SEL_COUNTS[1], SEL_COUNTS[2], SEL_N]
            .iter()
            .map(|&n| vec![n])
            .collect();
        launches.push(verify);
        for (i, cs) in launches.iter().enumerate() {
            let m = cs.len();
            let cu: Vec<u32> = cs
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<Result<_, _>>()?;
            let seed = 653 + 2 * u32::try_from(i)?;
            let s = run_select(
                qk,
                stream,
                unl,
                &idx,
                &pooled,
                &idx_queries(m, seed),
                &cu,
                &mut scratch,
            )?;
            let q: Vec<f32> = activations(HEAD, m * N_HEAD_Q38, seed + 1)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let lsel = (&scratch.list, &scratch.n_sel);
            for (entry, name) in entries {
                let run = |kv| run_sel_kv(ks, stream, unl, entry, &q, lsel, m, kv, SEL_CTX);
                let (y, ys, yt) = (run(q8(false))?, run(q8(true))?, run(twin)?);
                let finite = y.iter().all(|v| v.is_finite());
                let (same, sentinel) = (bits_equal(&y, &yt), bits_equal(&y, &ys));
                let pass = finite && same && sentinel;
                println!(
                    "qsa q8 {name} counts={cs:?} lengths={:?}: f16 twin bit for bit {same} \
                     sentinel rows changing no bit {sentinel} finite {finite} {}",
                    s.n_sel,
                    verdict(pass)
                );
                ok &= pass;
            }
        }

        // Row 0's list naming the cache's height raises pool_select at the
        // launch's layer, that row NaN and row 1 its clean bits.
        let cs = [u32::try_from(TIE_COUNT)?, u32::try_from(SEL_N)?];
        let s = run_select(
            qk,
            stream,
            unl,
            &idx,
            &pooled,
            &idx_queries(2, 671),
            &cs,
            &mut scratch,
        )?;
        let q: Vec<f32> = activations(HEAD, 2 * N_HEAD_Q38, 672)
            .iter()
            .map(|v| v * SEED_Q_SCALE)
            .collect();
        let clean_l = DeviceBuffer::from_host(stream, &s.list)?;
        let clean_n = DeviceBuffer::from_host(stream, &s.n_sel)?;
        let mut bad = s.list;
        bad[7] = u32::try_from(SEL_CTX)?;
        let bad_l = DeviceBuffer::from_host(stream, &bad)?;
        for (entry, name) in entries {
            let clean = run_sel_kv(
                ks,
                stream,
                unl,
                entry,
                &q,
                (&clean_l, &clean_n),
                2,
                q8(false),
                SEL_CTX,
            )?;
            let before = gpu.fault()?;
            let y = run_sel_kv(
                ks,
                stream,
                gpu.layer_sink(LAYER)?,
                entry,
                &q,
                (&bad_l, &clean_n),
                2,
                q8(false),
                SEL_CTX,
            )?;
            let raised = gpu.take_fault()?;
            let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::PoolSelect));
            let nan = y[..w].iter().all(|v| v.is_nan());
            let other = bits_equal(&y[w..2 * w], &clean[w..2 * w]);
            let pass = before.is_none() && raised == want && nan && other;
            println!(
                "qsa q8 {name} list entry at the cache's height: fault {raised:?} row NaN {nan} \
                 other row its clean bits {other} {}",
                verdict(pass)
            );
            ok &= pass;
        }

        // A codes plane one row short, refused by name before any launch.
        let (words, _) = q8_plane_lens(HEAD, N_KV, SEL_CTX);
        let short = DeviceBuffer::<u32>::zeroed(stream, words - HEAD / 4)?;
        let kv = CachePlanes::Q8 {
            kq: &short,
            kd: &c.kd,
            vq: &c.vq,
            vd: &c.vd,
        };
        for (entry, name) in entries {
            let r = run_sel_kv(
                ks,
                stream,
                unl,
                entry,
                &q,
                (&clean_l, &clean_n),
                2,
                kv,
                SEL_CTX,
            );
            let named = r
                .as_ref()
                .is_err_and(|e| e.to_string().contains("kq.len()"));
            println!(
                "qsa q8 {name} short codes plane: {} {}",
                r.err().map_or("accepted".to_string(), |e| e.to_string()),
                verdict(named)
            );
            ok &= named;
        }
        Ok(ok)
    }

    // ------------------------- the gated listed prefill flash (clause 22)

    /// A gate whose sigmoid is exactly 1 on the card and on the host: `e^-64`
    /// is far under half an ulp of 1.
    const GATE_OPEN: f32 = 64.0;
    /// List lengths on and beside the edges of the gated walk: of the sixteen
    /// keys a part holds, of a tile, and of the list's width, whose last tile
    /// holds three keys.
    const EDGE_LENS: [usize; 14] = [
        1, 5, 16, 17, 48, 63, 64, 65, 128, 129, 2000, 2048, 2049, WIDTH,
    ];
    /// The short lengths a launch of many blocks cycles through, so blocks
    /// that start together end apart.
    const WAVE_LENS: [usize; 8] = [1, 64, 65, 3, 130, 17, 200, 63];
    /// The most rows of a launch run again alone.
    const ALONE_ROWS: usize = 16;
    /// What an output holds before its launch: finite and far past every band.
    const UNWRITTEN: f32 = 1.0e30;
    // The gated launches read the selector's rope table as the main
    // attention's, and the lengths above stand around the prefill walk's tile.
    const _: () = assert!(IDX_ROT == ROT && PREF_TILE == 64);

    /// The gated listed entry's two forms over an f16 cache: the engine's, in
    /// `flash_gqa_ring`'s block, and the one by whole tiles.
    #[derive(Clone, Copy, Debug)]
    enum GatedForm {
        Ring,
        Tiles,
    }

    /// The rows of a gated launch on the host: the raw query heads and the
    /// seeded gates (a head's 256 values each, row by row), the heads the host
    /// rule makes of the raw ones, and the rows' positions.
    struct GatedRows {
        raw: Vec<f32>,
        gates: Vec<f32>,
        q: Vec<f32>,
        pos: Vec<u32>,
    }

    impl GatedRows {
        /// Seeded rows at `pos`. The gates are [`activations`] times four, so
        /// they span [-4, 4) with one in 61 up to ±32.
        fn new(pos: Vec<u32>, gain: &[f32], table: &[f32], seed: u32) -> GatedRows {
            let n = pos.len() * N_HEAD_Q38;
            let raw = activations(HEAD, n, seed);
            let q = par_map(n, |r| {
                let at = pos[r / N_HEAD_Q38] as usize * ROT;
                let x = &raw[r * HEAD..(r + 1) * HEAD];
                neox_head::<HEAD, ROT>(x, gain, &table[at..at + ROT], EPS)
            })
            .concat();
            GatedRows {
                gates: activations(HEAD, n, seed + 1)
                    .iter()
                    .map(|v| 4.0 * v)
                    .collect(),
                raw,
                q,
                pos,
            }
        }

        /// The `[q | gate]` rows under the seeded gates, or with every gate
        /// [`GATE_OPEN`].
        fn qg(&self, open: bool) -> Vec<f32> {
            let mut qg = vec![GATE_OPEN; 2 * self.raw.len()];
            for (r, row) in qg.chunks_mut(QG_HEAD).enumerate() {
                row[..HEAD].copy_from_slice(&self.raw[r * HEAD..(r + 1) * HEAD]);
                if !open {
                    row[HEAD..].copy_from_slice(&self.gates[r * HEAD..(r + 1) * HEAD]);
                }
            }
            qg
        }
    }

    /// What every launch of the gated clause shares: the kernels, the stream
    /// and the query norm's gain and rope table.
    struct GatedSel<'a> {
        kp: &'a FlashGqaPrefill,
        stream: &'a CudaStream,
        gain: &'a DeviceBuffer<f32>,
        table: &'a DeviceBuffer<f32>,
    }

    impl GatedSel<'_> {
        /// One launch of `form` for the rows `qg` at `pos` over their lists
        /// ([`list_table`]) and lengths, read back.
        fn run(
            &self,
            form: GatedForm,
            fault: FaultSink,
            (qg, pos): (&[f32], &[u32]),
            (list, n_sel): (&[u32], &[u32]),
            (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        ) -> Result<Vec<f32>, GateError> {
            let s = self.stream;
            let m = pos.len();
            let qg = DeviceBuffer::from_host(s, qg)?;
            let pos = DeviceBuffer::from_host(s, pos)?;
            let list = DeviceBuffer::from_host(s, list)?;
            let n_sel = DeviceBuffer::from_host(s, n_sel)?;
            let mut y = DeviceBuffer::from_host(s, &vec![UNWRITTEN; m * Q38.width()])?;
            let args = GqaListArgs {
                q: &qg,
                kv: CachePlanes::F16 { kc, vc },
                list: &list,
                n_sel: &n_sel,
                width: WIDTH,
                scale: scale(),
                n_kv: N_KV,
                ctx: SEL_CTX,
                m,
                fault,
                y: &mut y,
            };
            let query = QueryNorm {
                gain: self.gain,
                table: self.table,
                pos: &pos,
                eps: EPS,
            };
            match form {
                GatedForm::Ring => {
                    self.kp
                        .enqueue_256_p12_sel_gated(s, args, N_HEAD_Q38, query)?;
                }
                GatedForm::Tiles => {
                    self.kp
                        .enqueue_256_p12_sel_gated_tiles(s, args, N_HEAD_Q38, query)?;
                }
            }
            s.synchronize()?;
            Ok(y.to_host_vec(s)?)
        }
    }

    /// `lists` as a launch takes them, [`WIDTH`] entries a row; the entries
    /// past a row's length lie past every cache.
    fn list_table(lists: &[Vec<u32>]) -> Vec<u32> {
        let mut table = vec![u32::MAX; lists.len() * WIDTH];
        for (row, list) in table.chunks_mut(WIDTH).zip(lists) {
            row[..list.len()].copy_from_slice(list);
        }
        table
    }

    /// The lengths of `lists`.
    fn list_lens(lists: &[Vec<u32>]) -> Result<Vec<u32>, GateError> {
        Ok(lists
            .iter()
            .map(|l| u32::try_from(l.len()))
            .collect::<Result<_, _>>()?)
    }

    /// One list a length of `lens`, each of distinct rows scattered over the
    /// cache out of order, and the rows' positions. The lists draw from four
    /// rows of every five, so however many there are the fifth is in none (37
    /// shares no factor with the rows drawn from).
    fn scattered(lens: &[usize]) -> Result<(Vec<Vec<u32>>, Vec<u32>), GateError> {
        const DRAWN: usize = SEL_CTX / 5 * 4;
        const { assert!(DRAWN >= WIDTH && !DRAWN.is_multiple_of(37)) };
        let at = |v: usize| {
            let v = v % DRAWN;
            u32::try_from(v / 4 * 5 + v % 4)
        };
        let lists = lens
            .iter()
            .enumerate()
            .map(|(t, &n)| (0..n).map(|j| at(37 * j + 101 * t)).collect())
            .collect::<Result<_, _>>()?;
        let pos = (0..lens.len())
            .map(|t| u32::try_from((911 * t + 5) % SEL_CTX))
            .collect::<Result<_, _>>()?;
        Ok((lists, pos))
    }

    /// Every value of `y` against `open`, the same launch's under open gates,
    /// times the f64 sigmoid of its own gate. The card's `1 / (1 + e^-g)`
    /// takes an exponential within two ulps (`4u`), which the sum passes on at
    /// most whole, and the sum, the quotient and the product round once each:
    /// `γ(7)` of the product. Whether every value is within it, and the largest
    /// measured over bound.
    fn gate_holds(y: &[f32], open: &[f32], gates: &[f32]) -> (bool, f64) {
        let (mut ok, mut worst) = (y.len() == open.len() && y.len() == gates.len(), 0.0f64);
        for ((&y, &o), &g) in y.iter().zip(open).zip(gates) {
            let want = f64::from(o) / (1.0 + (-f64::from(g)).exp());
            let (e, bound) = ((f64::from(y) - want).abs(), gamma(7) * want.abs());
            ok &= e <= bound;
            worst = worst.max(e / bound);
        }
        (ok, worst)
    }

    /// The gated listed prefill flash's clause (module doc, 22).
    fn sel_flash_gated_check(
        gpu: &Gpu,
        kp: &FlashGqaPrefill,
        qk: &QsaKernels,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, SEL_CTX, 681, false)?;
        let (pooled, _) = pool_plane(qk, stream, &idx, SEL_N, SEL_N, unl)?;
        let mut scratch = QsaScratch::new(stream, ROWS, SEL_CTX, KEPT)?;
        let c = cache(stream, HEAD, N_KV, SEL_CTX, SEL_N, 685)?;
        // A normalized head times a gain about SEED_Q_SCALE: clause 12's
        // spread of scores.
        let gain: Vec<f32> = activations(HEAD, 1, 687)
            .iter()
            .map(|v| SEED_Q_SCALE + 0.25 * v)
            .collect();
        let gain_d = DeviceBuffer::from_host(stream, &gain)?;
        let sel = GatedSel {
            kp,
            stream,
            gain: &gain_d,
            table: &idx.table_d,
        };
        let live = (&c.kc, &c.vc);
        let w = Q38.width();
        let mut ok = true;

        // The selector's own lists, each row at its last key's position; the
        // edges; and more blocks than the card holds twice over.
        let mut launches = Vec::new();
        let mut counts: Vec<Vec<usize>> = SEL_COUNTS.iter().map(|&n| vec![n]).collect();
        counts.push((SEL_ROWS0..=SEL_N).collect());
        for (i, cs) in counts.iter().enumerate() {
            let cu: Vec<u32> = cs
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<Result<_, _>>()?;
            let qi = idx_queries(cs.len(), 690 + u32::try_from(i)?);
            let s = run_select(qk, stream, unl, &idx, &pooled, &qi, &cu, &mut scratch)?;
            let lists: Vec<Vec<u32>> = (0..cs.len()).map(|t| row_list(&s, t).to_vec()).collect();
            let pos = cu.iter().map(|&n| n - 1).collect();
            launches.push(("selected", (lists, pos)));
        }
        launches.push(("edges", scattered(&EDGE_LENS)?));
        let sms = usize::try_from(gpu.context().multiprocessor_count()?)?;
        let held = FlashGqaPrefill::listed_blocks(true) * sms;
        let m = (2 * held).div_ceil(N_KV) + 3;
        let mut lens: Vec<usize> = (0..m).map(|t| WAVE_LENS[t % WAVE_LENS.len()]).collect();
        lens[m - 1] = WIDTH;
        launches.push(("waves", scattered(&lens)?));

        for (i, (name, (lists, pos))) in launches.into_iter().enumerate() {
            let m = lists.len();
            let rows = GatedRows::new(pos, &gain, &idx.table, 700 + 2 * u32::try_from(i)?);
            let (open, gated) = (rows.qg(true), rows.qg(false));
            let (list, n_sel) = (list_table(&lists), list_lens(&lists)?);
            let kn = DeviceBuffer::from_host(stream, &nan_unlisted(&c.kb, &lists))?;
            let vn = DeviceBuffer::from_host(stream, &nan_unlisted(&c.vb, &lists))?;
            let run =
                |form, qg: &[f32], kv| sel.run(form, unl, (qg, &rows.pos[..]), (&list, &n_sel), kv);
            let y = run(GatedForm::Ring, &open, live)?;
            let yn = run(GatedForm::Ring, &open, (&kn, &vn))?;
            let g = run(GatedForm::Ring, &gated, live)?;
            let forms = bits_equal(&run(GatedForm::Tiles, &open, live)?, &y)
                && bits_equal(&run(GatedForm::Tiles, &gated, live)?, &g);
            let exacts = exact_listed(&rows.q, &lists, &c.host);
            let (band, worst) = judge(&exacts, &y, Pass::Prefill);
            let (gate, g_worst) = gate_holds(&g, &y, &rows.gates);
            let nan_same = bits_equal(&y, &yn);
            let mut alone = true;
            if m > 1 {
                for t in (0..m).step_by(m.div_ceil(ALONE_ROWS)).chain([m - 1]) {
                    let one = sel.run(
                        GatedForm::Ring,
                        unl,
                        (&gated[2 * t * w..2 * (t + 1) * w], &rows.pos[t..=t]),
                        (&list[t * WIDTH..(t + 1) * WIDTH], &n_sel[t..=t]),
                        live,
                    )?;
                    alone &= bits_equal(&one, &g[t * w..(t + 1) * w]);
                }
            }
            let raised = gpu.take_fault()?;
            let mut named = lists.concat();
            named.sort_unstable();
            named.dedup();
            let unlisted = SEL_CTX - named.len();
            let pass =
                band && gate && forms && nan_same && unlisted > 0 && alone && raised.is_none();
            let (shortest, longest) = (n_sel.iter().min(), n_sel.iter().max());
            println!(
                "qsa gated listed {name} rows={m} blocks={} held={held} lengths={shortest:?}..\
                 {longest:?} in_order={}: open gates measured/bound {worst:.3e} band={band}; seeded \
                 gates measured/bound {g_worst:.3e} gate={gate}; ring = tiles bit for bit {forms} \
                 nan_in_{unlisted}_unlisted_rows_same={nan_same} rows = one-row launches={alone} raised \
                 {raised:?} {}",
                m * N_KV,
                lists.iter().all(|l| l.is_sorted()),
                verdict(pass)
            );
            ok &= pass;
        }

        // The refusals, each in one row of three.
        let (lists, pos) = scattered(&[WIDTH, PREF_TILE + 1, 2 * PREF_TILE + 2])?;
        let rows = GatedRows::new(pos, &gain, &idx.table, 720);
        let qg = rows.qg(false);
        let (list, n_sel) = (list_table(&lists), list_lens(&lists)?);
        let entry = |t: usize, j: usize, v: u32| {
            let mut l = list.clone();
            l[t * WIDTH + j] = v;
            (l, n_sel.clone())
        };
        let length = |t: usize, v: u32| {
            let mut n = n_sel.clone();
            n[t] = v;
            (list.clone(), n)
        };
        let cases = [
            (
                "an entry at the cache's height in a whole tile",
                entry(0, 7, u32::try_from(SEL_CTX)?),
                0,
                FaultSite::PoolSelect,
            ),
            (
                "an entry past every cache, the last tile's one key",
                entry(1, PREF_TILE, u32::MAX),
                1,
                FaultSite::PoolSelect,
            ),
            ("length 0", length(2, 0), 2, FaultSite::KeyCount),
            (
                "length past the width",
                length(1, u32::try_from(WIDTH + 1)?),
                1,
                FaultSite::KeyCount,
            ),
        ];
        let layer = u32::try_from(LAYER)?;
        for form in [GatedForm::Ring, GatedForm::Tiles] {
            let run = |fault, (l, n): (&[u32], &[u32])| {
                sel.run(form, fault, (&qg, &rows.pos[..]), (l, n), live)
            };
            let clean = run(unl, (&list, &n_sel))?;
            for (what, (l, n), bad, site) in &cases {
                let before = gpu.take_fault()?;
                let y = run(gpu.layer_sink(LAYER)?, (l, n))?;
                let raised = gpu.take_fault()?;
                // The gate raises its own site on the row's NaN.
                let want = Some(Fault::of_sites(layer, &[*site, FaultSite::F32Product]));
                let (mut nan, mut others) = (true, true);
                for (t, (row, clean)) in y.chunks(w).zip(clean.chunks(w)).enumerate() {
                    if t == *bad {
                        nan = row.iter().all(|v| v.is_nan());
                    } else {
                        others &= bits_equal(row, clean);
                    }
                }
                let pass = before.is_none() && raised == want && nan && others;
                println!(
                    "qsa gated listed fault form={form:?}: {what} at row {bad}, layer {LAYER}: word \
                     {raised:?} (want {want:?}), that row NaN {nan}, the other rows bit-identical \
                     {others} {}",
                    verdict(pass)
                );
                ok &= pass;
            }
        }
        Ok(ok)
    }

    /// The deep clause's cache height and its largest count: Qwen3.8's
    /// `context_length`, the most a load serves (`place::serve_ctx`).
    const DEEP_CTX: usize = 262_144;
    /// One-row counts of the deep clause: the first past the u16 range, one
    /// past twice it with a tail of two, a tail of three, the cap.
    const DEEP_COUNTS: [usize; 4] = [65_537, 131_074, 262_143, 262_144];
    /// The first count of the eight rows of a verify at the cap.
    const DEEP_ROWS0: usize = DEEP_CTX - 7;

    /// The deep clause (module doc, 15): the selector and the selected flash
    /// at [`DEEP_CTX`] on synthetic keys, no model loaded.
    fn deep_check(
        gpu: &Gpu,
        ks: (&FlashGqaKernels, &FlashGqaPrefill),
        qk: &QsaKernels,
    ) -> Result<bool, GateError> {
        let k = ks.0;
        let t0 = std::time::Instant::now();
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, DEEP_CTX, 701, false)?;
        // One pool launch of every count: the row of count 262,144 completes
        // pool 65,535, the plane's last.
        let (pooled, ph) = pool_plane(qk, stream, &idx, DEEP_CTX, DEEP_CTX, unl)?;
        let complete = DEEP_CTX / POOL;
        let (exact, worst) = pool_keys_ok(&idx, &ph, complete);
        let pool_ok = exact && worst <= 1.0;
        println!(
            "qsa deep pool counts 1..={DEEP_CTX} ctx={DEEP_CTX}: {complete} pools \
             bit_exact_host={exact} f64 measured/bound {worst:.3e} {}",
            verdict(pool_ok)
        );
        let mut ok = pool_ok;
        let mut scratch = QsaScratch::new(stream, MAX_ROWS, DEEP_CTX, KEPT)?;
        let kb = to16(&activations(HEAD, N_KV * DEEP_CTX, 720));
        let vb = to16(&activations(HEAD, N_KV * DEEP_CTX, 721));
        let (kc, vc) = (
            DeviceBuffer::from_host(stream, &kb)?,
            DeviceBuffer::from_host(stream, &vb)?,
        );
        let host = HostCache {
            kf: from16(&kb),
            vf: from16(&vb),
            ctx: DEEP_CTX,
        };
        let verify: Vec<usize> = (DEEP_ROWS0..=DEEP_CTX).collect();
        for (name, counts, seed) in [
            ("one launch", DEEP_COUNTS.to_vec(), 711u32),
            ("verify", verify, 712u32),
        ] {
            let m = counts.len();
            let cu: Vec<u32> = counts
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<Result<_, _>>()?;
            let qi = idx_queries(m, seed);
            let sel = run_select(qk, stream, unl, &idx, &pooled, &qi, &cu, &mut scratch)?;
            let (heads, sc, lists, worst) = select_rows_ok(&idx, &ph, &qi, &counts, &sel);
            let rows: Vec<Vec<u32>> = (0..m).map(|t| row_list(&sel, t).to_vec()).collect();
            // Every list reaches past the u16 range, and a row with a tail
            // ends at its own position.
            let high = rows
                .iter()
                .all(|l| l.iter().any(|&r| r > u32::from(u16::MAX)));
            let last = counts.iter().zip(&rows).all(|(&c, l)| {
                c % POOL == 0 || l.last() == Some(&u32::try_from(c - 1).unwrap_or(u32::MAX))
            });
            let sel_ok = heads && sc && lists && high && last;
            println!(
                "qsa deep select {name} counts={counts:?}: heads bit_exact_host={heads} scores \
                 measured/bound {worst:.3e} band={sc} lists = rule on the scores={lists} \
                 lengths={:?} rows past 65,535 in every list={high} each tail ends at its \
                 position={last} {}",
                sel.n_sel,
                verdict(sel_ok)
            );
            ok &= sel_ok;
            // The planes with every row outside the lists' union NaN.
            let mut named = vec![false; DEEP_CTX];
            for &r in rows.iter().flatten() {
                named[r as usize] = true;
            }
            let nanify = |b: &[u16]| -> Vec<u16> {
                b.iter()
                    .enumerate()
                    .map(|(i, &h)| {
                        if named[(i / HEAD) % DEEP_CTX] {
                            h
                        } else {
                            NAN16
                        }
                    })
                    .collect()
            };
            let kn = DeviceBuffer::from_host(stream, &nanify(&kb))?;
            let vn = DeviceBuffer::from_host(stream, &nanify(&vb))?;
            let q: Vec<f32> = activations(HEAD, m * N_HEAD_Q38, seed + 10)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let exacts = exact_listed(&q, &rows, &host);
            let lsel = (&scratch.list, &scratch.n_sel);
            let y = run_sel(
                ks,
                stream,
                unl,
                SelFlash::Pass,
                &q,
                lsel,
                m,
                (&kc, &vc),
                DEEP_CTX,
            )?;
            let yn = run_sel(
                ks,
                stream,
                unl,
                SelFlash::Pass,
                &q,
                lsel,
                m,
                (&kn, &vn),
                DEEP_CTX,
            )?;
            let mut yl = Vec::new();
            for kv in [(&kc, &vc), (&kn, &vn)] {
                yl.push(run_sel(
                    ks,
                    stream,
                    unl,
                    SelFlash::Listed,
                    &q,
                    lsel,
                    m,
                    kv,
                    DEEP_CTX,
                )?);
            }
            let (band, worst) = judge(&exacts, &y, Pass::Mma);
            let (l_band, l_worst) = judge(&exacts, &yl[0], Pass::Prefill);
            let nan_same = bits_equal(&y, &yn);
            let l_nan_same = bits_equal(&yl[0], &yl[1]);
            let pass_ok = band && nan_same && l_band && l_nan_same;
            println!(
                "qsa deep flash {name} pass=mma counts={counts:?}: measured/bound \
                 {worst:.3e} band={band} nan_in_unlisted_rows_same={nan_same}; listed prefill \
                 measured/bound {l_worst:.3e} band={l_band} nan_in_unlisted_rows_same={l_nan_same} {}",
                verdict(pass_ok)
            );
            ok &= pass_ok;
        }
        ok &= deep_dense(k, stream, unl, (&kc, &vc), &host)?;
        println!(
            "qsa deep ctx={DEEP_CTX}: {:.1} s (runtime value)",
            t0.elapsed().as_secs_f64()
        );
        Ok(ok)
    }

    /// The deep clause's dense counts (module doc, 15): the Group pass
    /// (`enqueue_pass_256`, 16/2) and the p4 pass (`enqueue_pass_256_p4`,
    /// 24/2) at counts 5,120 (the last 64-key cut), 5,121 (the first past
    /// it), 65,537 and 262,144 over the deep clause's synthetic cache —
    /// within the band of the exact attention in f64, a rerun
    /// bit-identical — and one launch of [`ROWS`] rows at counts straddling
    /// the threshold each row bit for bit its one-row launch.
    fn deep_dense(
        k: &FlashGqaKernels,
        stream: &CudaStream,
        unl: FaultSink,
        (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        host: &HostCache,
    ) -> Result<bool, GateError> {
        let counts = [5_120, 5_121, 65_537, 262_144];
        let mut ok = true;
        for (sh, tag) in [(Q36, "group 16/2"), (Q38, "p4 24/2")] {
            let q: Vec<f32> = activations(HEAD, sh.n_head, 715)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            for &live in &counts {
                let nk = [u32::try_from(live)?];
                let span = seg_span(live, SEGMENTS, SEG_KEYS);
                let live_segs = live.div_ceil(span);
                let exacts = exact_rows(sh, &q, &[live], host);
                for (pass, mma) in [(Pass::Scalar, false), (Pass::Mma, true)] {
                    let y = run_dec(k, stream, unl, sh, &q, &nk, (kc, vc), DEEP_CTX, mma)?;
                    let y2 = run_dec(k, stream, unl, sh, &q, &nk, (kc, vc), DEEP_CTX, mma)?;
                    let rerun = bits_equal(&y, &y2);
                    let (band, worst) = judge(&exacts, &y, pass);
                    let pass_ok = band && rerun;
                    println!(
                        "deep dense {tag} pass={} keys={live} ctx={DEEP_CTX} \
                         segments={SEGMENTS} span={span} live_segments={live_segs}: \
                         measured/bound {worst:.3e} band={band} rerun={rerun} {}",
                        pass.name(),
                        verdict(pass_ok)
                    );
                    ok &= pass_ok;
                }
            }
            // The straddling rows: row `t` the query with its heads rotated
            // by `t`, at counts around the 5,120-key floor and the tall
            // counts, each its one-row launch.
            let straddle = [
                5_119, 5_120, 5_121, 5_122, 65_537, 261_119, 261_120, 262_144,
            ];
            let q1 = &q;
            let rows: Vec<f32> = (0..ROWS)
                .flat_map(|t| {
                    (0..sh.n_head)
                        .flat_map(move |h| q1[((h + t) % sh.n_head) * HEAD..][..HEAD].to_vec())
                })
                .collect();
            let counts_d: Vec<u32> = straddle
                .iter()
                .map(|&c| u32::try_from(c))
                .collect::<Result<_, _>>()?;
            for (pass, mma) in [(Pass::Scalar, false), (Pass::Mma, true)] {
                let all = run_dec(
                    k,
                    stream,
                    unl,
                    sh,
                    &rows,
                    &counts_d,
                    (kc, vc),
                    DEEP_CTX,
                    mma,
                )?;
                let w = sh.width();
                let mut same = true;
                for (t, &c) in straddle.iter().enumerate() {
                    let one = run_dec(
                        k,
                        stream,
                        unl,
                        sh,
                        &rows[t * w..(t + 1) * w],
                        &[u32::try_from(c)?],
                        (kc, vc),
                        DEEP_CTX,
                        mma,
                    )?;
                    same &= bits_equal(&all[t * w..(t + 1) * w], &one);
                }
                println!(
                    "deep dense {tag} straddling rows pass={} counts={straddle:?} \
                     each_row_its_one_row_launch={same} {}",
                    pass.name(),
                    verdict(same)
                );
                ok &= same;
            }
        }
        Ok(ok)
    }

    // ------------------------------------- Nanbeige4.3's layout (17-20)
    //
    // The dense Llama layer of Nanbeige4.3-33B, model-less: 56 query heads
    // over 8 key heads (group 7) of 128 values, a NORM rope over all 128
    // values at θ 1.2e8 and no head norm. The harness is clauses 2, 4 and
    // 16's at a head of 128 (`exact_at`, `judge_at`, `cache`, `cache_q8_at`,
    // `judge_prefill`); each launch's output buffers carry one more head's
    // row of sentinel bits past the launch's own, which no block of the
    // launch may touch — the form a block with a pad row would break.

    const NB_HEAD: usize = 128;
    const NB_N_HEAD: usize = 56;
    const NB_N_KV: usize = 8;
    const NB_THETA: f32 = 1.2e8;
    const _: () = assert!(NB_HEAD == bloomery_gpu::flash_gqa::HEAD);
    const _: () = assert!(NB_HEAD == bloomery_gpu::rope_neox::HEAD);
    const _: () = assert!(NB_N_HEAD == NB_N_KV * GROUP_7);

    /// The rope clause's cache height, and its launches `(first position,
    /// tokens)`: a decode row and a prompt chunk.
    const NB_ROPE_CTX: usize = 40;
    const NB_ROPE_LAUNCHES: [(usize, usize); 2] = [(5, 1), (3, 7)];
    /// Decode counts: one key, a segment's end and the key past it, and the
    /// depths the other clauses read.
    const NB_DEC_KEYS: [usize; 6] = [1, 5, 64, 65, 1025, 4096];
    /// Prefill launches `(p0, T)`: the prompt sizes 1, 7, 8 and 512 from the
    /// first position, then launches crossing the 64-key tile edges.
    const NB_SEED_PREFILL: [(usize, usize); 6] =
        [(0, 1), (0, 7), (0, 8), (0, 512), (63, 65), (1000, 8)];
    /// The bits the tail rows start from.
    const NB_TAIL: u32 = 0x7fc0_5a5a;

    fn nb_scale() -> f32 {
        1.0f32 / (NB_HEAD as f32).sqrt()
    }

    fn nb_rope_shape() -> RopeShape {
        RopeShape {
            head: NB_HEAD,
            n_head: NB_N_HEAD,
            n_kv: NB_N_KV,
            ctx: NB_ROPE_CTX,
            eps: 0.0,
        }
    }

    /// The rope launch's inputs for `m` tokens from position `p0`: the table
    /// of `NB_ROPE_CTX` rows at θ 1.2e8 over the whole head, seeded rows, and
    /// the positions.
    fn nb_rope_inputs(p0: usize, m: usize) -> Result<(rope_gate::NormIn, Vec<u32>), GateError> {
        let rt = RopeTable::new(&RopeSpec::window(NB_THETA, NB_HEAD))?;
        let mut table = Vec::with_capacity(NB_ROPE_CTX * NB_HEAD);
        for p in 0..NB_ROPE_CTX {
            rt.push(u32::try_from(p)?, Direction::Forward, &mut table);
        }
        let scaled = |v: Vec<f32>| v.into_iter().map(|x| 4.0 * x).collect::<Vec<_>>();
        let inp = rope_gate::NormIn {
            q: scaled(activations(NB_HEAD, m * NB_N_HEAD, 11)),
            k: scaled(activations(NB_HEAD, m * NB_N_KV, 12)),
            v: activations(NB_HEAD, m * NB_N_KV, 13),
            table,
        };
        let pos = (0..m)
            .map(|t| u32::try_from(p0 + t))
            .collect::<Result<_, _>>()?;
        Ok((inp, pos))
    }

    fn nb_rope_run(
        kern: &RopeNormKernels,
        stream: &CudaStream,
        inp: &rope_gate::NormIn,
        pos: &[u32],
        fault: FaultSink,
    ) -> Result<RopeOut, GateError> {
        rope_gate::run_norm(stream, inp, pos, nb_rope_shape(), fault, |s, args| {
            kern.enqueue_rope_norm_append(s, args)
        })
    }

    /// The NORM append clause (module doc, 17), f16 planes: per launch the
    /// heads turned in place and the planes' rows bit for bit the host rule,
    /// a rerun, and a position at the cache's height refused by name.
    fn nb_rope_check(gpu: &Gpu, kern: &RopeNormKernels) -> Result<bool, GateError> {
        let mut ok = true;
        for (p0, m) in NB_ROPE_LAUNCHES {
            let (inp, pos) = nb_rope_inputs(p0, m)?;
            ok &= rope_gate::check_norm::<NB_HEAD>(
                gpu,
                &inp,
                &pos,
                nb_rope_shape(),
                LAYER,
                |p, f| nb_rope_run(kern, gpu.stream(), &inp, p, f),
            )?;
        }
        Ok(ok)
    }

    fn nb_rope_q8_run(
        kern: &RopeNormKernels,
        stream: &CudaStream,
        inp: &rope_gate::NormIn,
        pos: &[u32],
        fault: FaultSink,
    ) -> Result<RopeQ8Out, GateError> {
        rope_gate::check_cache_positions(pos, NB_ROPE_CTX, NB_ROPE_CTX)?;
        let m = pos.len();
        let mut q = DeviceBuffer::from_host(stream, &inp.q)?;
        let mut k = DeviceBuffer::from_host(stream, &inp.k)?;
        let v = DeviceBuffer::from_host(stream, &inp.v)?;
        let table = DeviceBuffer::from_host(stream, &inp.table)?;
        let posd = DeviceBuffer::from_host(stream, pos)?;
        let (words, scales) = q8_plane_lens(NB_HEAD, NB_N_KV, NB_ROPE_CTX);
        let codes = vec![SENTINEL_Q8_CODE; words];
        let sc = vec![SENTINEL_Q8_SCALE; scales];
        let mut kq = DeviceBuffer::from_host(stream, &codes)?;
        let mut kd = DeviceBuffer::from_host(stream, &sc)?;
        let mut vq = DeviceBuffer::from_host(stream, &codes)?;
        let mut vd = DeviceBuffer::from_host(stream, &sc)?;
        kern.enqueue_rope_norm_append_q8(
            stream,
            NormQ8Args {
                q: &mut q,
                k: &mut k,
                v: &v,
                table: &table,
                pos: &posd,
                n_head: NB_N_HEAD,
                n_kv: NB_N_KV,
                ctx: NB_ROPE_CTX,
                m,
                fault,
                kq: &mut kq,
                kd: &mut kd,
                vq: &mut vq,
                vd: &mut vd,
            },
        )?;
        stream.synchronize()?;
        Ok(RopeQ8Out {
            q: q.to_host_vec(stream)?,
            k: k.to_host_vec(stream)?,
            kq: kq.to_host_vec(stream)?,
            kd: kd.to_host_vec(stream)?,
            vq: vq.to_host_vec(stream)?,
            vd: vd.to_host_vec(stream)?,
        })
    }

    /// The q8_0 append's expected planes: the host rule's turned keys and the
    /// values through `quantize_q8_0` and `q8_0_planes`, every other slot the
    /// sentinel.
    fn nb_rope_q8_host(
        inp: &rope_gate::NormIn,
        pos: &[u32],
    ) -> (Vec<u32>, Vec<u16>, Vec<u32>, Vec<u16>) {
        let (words, scales) = q8_plane_lens(NB_HEAD, NB_N_KV, NB_ROPE_CTX);
        let mut kq = vec![SENTINEL_Q8_CODE; words];
        let mut kd = vec![SENTINEL_Q8_SCALE; scales];
        let mut vq = kq.clone();
        let mut vd = kd.clone();
        let pack = |vals: &[f32], q: &mut [u32], d: &mut [u16], row: usize| {
            let blocks: Vec<Q8Block> = vals.chunks(32).map(quantize_q8_0).collect();
            let (qs, ds) = q8_0_planes(&blocks);
            q[row * (NB_HEAD / 4)..row * (NB_HEAD / 4) + qs.len()].copy_from_slice(&qs);
            d[row * (NB_HEAD / 32)..row * (NB_HEAD / 32) + ds.len()].copy_from_slice(&ds);
        };
        for (t, &p) in pos.iter().enumerate() {
            let p = p as usize;
            let cs = &inp.table[p * NB_HEAD..(p + 1) * NB_HEAD];
            for j in 0..NB_N_KV {
                let at = (t * NB_N_KV + j) * NB_HEAD;
                let y = norm_head::<NB_HEAD>(&inp.k[at..at + NB_HEAD], cs);
                let row = j * NB_ROPE_CTX + p;
                pack(&y, &mut kq, &mut kd, row);
                pack(&inp.v[at..at + NB_HEAD], &mut vq, &mut vd, row);
            }
        }
        (kq, kd, vq, vd)
    }

    /// The q8_0 NORM append clause (module doc, 17): per launch the heads the
    /// f16 entry's bit for bit, the planes the host rule's through the
    /// engine's one Q8_0 quantizer, a rerun, and a value holding a NaN
    /// refusing its block.
    fn nb_rope_q8_check(gpu: &Gpu, kern: &RopeNormKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let mut ok = true;
        for (p0, m) in NB_ROPE_LAUNCHES {
            let (inp, pos) = nb_rope_inputs(p0, m)?;
            let f16 = nb_rope_run(kern, stream, &inp, &pos, unl)?;
            let a = nb_rope_q8_run(kern, stream, &inp, &pos, unl)?;
            let b = nb_rope_q8_run(kern, stream, &inp, &pos, unl)?;
            let heads = bits_equal(&a.q, &f16.q) && bits_equal(&a.k, &f16.k);
            let (wkq, wkd, wvq, wvd) = nb_rope_q8_host(&inp, &pos);
            let planes = a.kq == wkq && a.kd == wkd && a.vq == wvq && a.vd == wvd;
            let rerun = bits_equal(&a.q, &b.q)
                && bits_equal(&a.k, &b.k)
                && a.kq == b.kq
                && a.kd == b.kd
                && a.vq == b.vq
                && a.vd == b.vd;
            let pass = heads && planes && rerun;
            println!(
                "rope norm q8 m={m} positions {p0}.. ctx={NB_ROPE_CTX} head {NB_HEAD}: q/k the f16 \
                 append's bits {heads} planes_exact={planes} rerun={rerun} {}",
                verdict(pass)
            );
            ok &= pass;

            // A value row holding a NaN: the block that holds it refused.
            let (bad_t, bad_j, bad_val) = (m / 2, 5usize, 70usize);
            let bad_block = bad_val / 32;
            let mut bad_inp = inp.clone();
            bad_inp.v[(bad_t * NB_N_KV + bad_j) * NB_HEAD + bad_val] = f32::NAN;
            let before = gpu.fault()?;
            let bad = nb_rope_q8_run(kern, stream, &bad_inp, &pos, gpu.layer_sink(LAYER)?)?;
            let raised = gpu.take_fault()?;
            let want_fault = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::KvQuant));
            let row = bad_j * NB_ROPE_CTX + pos[bad_t] as usize;
            let (mut wvq, mut wvd) = (a.vq.clone(), a.vd.clone());
            let w0 = row * (NB_HEAD / 4) + 8 * bad_block;
            wvq[w0..w0 + 8].fill(0);
            wvd[row * (NB_HEAD / 32) + bad_block] = f32_to_f16_bits(f32::NAN);
            let others = bad.kq == a.kq
                && bad.kd == a.kd
                && bits_equal(&bad.q, &a.q)
                && bits_equal(&bad.k, &a.k);
            let refused = bad.vq == wvq && bad.vd == wvd;
            let again = nb_rope_q8_run(kern, stream, &inp, &pos, unl)?;
            let clean_after =
                gpu.fault()?.is_none() && bits_equal(&again.q, &a.q) && again.vd == a.vd;
            let fault_ok =
                before.is_none() && raised == want_fault && others && refused && clean_after;
            println!(
                "rope norm q8 fault: token {bad_t} head {bad_j} value {bad_val} NaN, layer \
                 {LAYER}: word {raised:?} (want {want_fault:?}), the block a NaN scale and zero \
                 codes {refused}, every other bit the clean run's {others}, clean rerun and word \
                 clean {clean_after} {}",
                verdict(fault_ok)
            );
            ok &= fault_ok;
        }
        Ok(ok)
    }

    /// Which cache a group-7 launch reads: the f16 planes, or the q8_0
    /// planes (`true`: their sentinel twins, the dead rows holding the q8
    /// sentinel bits).
    #[derive(Clone, Copy)]
    enum NbKv<'a> {
        F16(&'a DeviceBuffer<u16>, &'a DeviceBuffer<u16>),
        Q8(&'a Q8Cache, bool),
    }

    /// `body` zeros followed by `extra` sentinel words: an output buffer with
    /// a tail the launch must leave alone.
    fn nb_with_tail(body: usize, extra: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; body];
        v.resize(body + extra, f32::from_bits(NB_TAIL));
        v
    }

    fn nb_tail_untouched(tail: &[f32]) -> bool {
        tail.iter().all(|v| v.to_bits() == NB_TAIL)
    }

    /// The exact attention of every (row, head) of a group-7 launch.
    fn nb_exact_rows(q: &[f32], counts: &[usize], cache: &HostCache) -> Vec<Exact> {
        par_map(counts.len() * NB_N_HEAD, |i| {
            let (t, h) = (i / NB_N_HEAD, i % NB_N_HEAD);
            let n = counts[t];
            let plane = (h / GROUP_7) * cache.ctx * NB_HEAD;
            exact_at(
                NB_HEAD,
                &q[i * NB_HEAD..(i + 1) * NB_HEAD],
                &cache.kf[plane..plane + n * NB_HEAD],
                &cache.vf[plane..plane + n * NB_HEAD],
                n,
                nb_scale(),
            )
        })
    }

    /// A q8 cache's synthesized f16 planes as host values.
    fn nb_host_of(stream: &CudaStream, c: &Q8Cache, ctx: usize) -> Result<HostCache, GateError> {
        Ok(HostCache {
            kf: from16(&c.k16.to_host_vec(stream)?),
            vf: from16(&c.v16.to_host_vec(stream)?),
            ctx,
        })
    }

    /// One group-7 decode launch of `n_keys.len()` rows, read back, with
    /// whether the tails of `y` and both partials kept their sentinel bits.
    #[allow(
        clippy::too_many_arguments,
        reason = "the kernels, the stream and sink, the rows, the cache and its height, the pass"
    )]
    fn nb_run_dec(
        k: &FlashGqaKernels,
        stream: &CudaStream,
        fault: FaultSink,
        q: &[f32],
        n_keys: &[u32],
        kv: NbKv<'_>,
        ctx: usize,
        mma: bool,
    ) -> Result<(Vec<f32>, bool), GateError> {
        let m = n_keys.len();
        let qd = DeviceBuffer::from_host(stream, q)?;
        let nk = DeviceBuffer::from_host(stream, n_keys)?;
        let (lv, lms, ly) = (
            partials_v_len(m, NB_N_HEAD),
            partials_ms_len(m, NB_N_HEAD),
            m * NB_N_HEAD * NB_HEAD,
        );
        let mut pv = DeviceBuffer::from_host(stream, &nb_with_tail(lv, SEGMENTS * NB_HEAD))?;
        let mut pms = DeviceBuffer::from_host(stream, &nb_with_tail(lms, 2 * SEGMENTS))?;
        let mut y = DeviceBuffer::from_host(stream, &nb_with_tail(ly, NB_HEAD))?;
        match kv {
            NbKv::F16(kc, vc) => k.enqueue_pass_g7(
                stream,
                GqaArgs {
                    q: &qd,
                    kc,
                    vc,
                    n_keys: &nk,
                    scale: nb_scale(),
                    n_kv: NB_N_KV,
                    ctx,
                    m,
                    part_v: &mut pv,
                    part_ms: &mut pms,
                    fault,
                    y: &mut y,
                },
                mma,
            )?,
            NbKv::Q8(c, sentinel) => {
                let (kq, kd, vq, vd) = if sentinel {
                    (&c.knq, &c.knd, &c.vnq, &c.vnd)
                } else {
                    (&c.kq, &c.kd, &c.vq, &c.vd)
                };
                k.enqueue_pass_g7_q8(
                    stream,
                    GqaQ8Args {
                        q: &qd,
                        kq,
                        kd,
                        vq,
                        vd,
                        n_keys: &nk,
                        scale: nb_scale(),
                        n_kv: NB_N_KV,
                        ctx,
                        m,
                        part_v: &mut pv,
                        part_ms: &mut pms,
                        fault,
                        y: &mut y,
                    },
                )?;
            }
        }
        stream.synchronize()?;
        let (yh, pvh, pmsh) = (
            y.to_host_vec(stream)?,
            pv.to_host_vec(stream)?,
            pms.to_host_vec(stream)?,
        );
        let tails = nb_tail_untouched(&yh[ly..])
            && nb_tail_untouched(&pvh[lv..])
            && nb_tail_untouched(&pmsh[lms..]);
        Ok((yh[..ly].to_vec(), tails))
    }

    /// The eight-row launch through `kv` and each of its rows launched alone
    /// (`name` labels the line): whether each row is its one-row launch bit
    /// for bit and every tail stayed untouched, with the eight-row output.
    fn nb_rows_alone(
        k: &FlashGqaKernels,
        (stream, unl): (&CudaStream, FaultSink),
        name: &str,
        (rows, counts): (&[f32], &[u32]),
        kv: NbKv<'_>,
        ctx: usize,
    ) -> Result<(Vec<f32>, bool), GateError> {
        let w = NB_N_HEAD * NB_HEAD;
        let (all, mut tails) = nb_run_dec(k, stream, unl, rows, counts, kv, ctx, true)?;
        let mut alone = true;
        for t in 0..counts.len() {
            let (one, t1) = nb_run_dec(
                k,
                stream,
                unl,
                &rows[t * w..(t + 1) * w],
                &counts[t..=t],
                kv,
                ctx,
                true,
            )?;
            alone &= bits_equal(&all[t * w..(t + 1) * w], &one);
            tails &= t1;
        }
        println!(
            "decode g7 rows {name} m={} keys={counts:?} ctx={ctx}: each row = its one-row launch \
             bit for bit {alone} tails_untouched={tails} {}",
            counts.len(),
            verdict(alone && tails)
        );
        Ok((all, alone && tails))
    }

    /// The group-7 decode clause (module doc, 18): per count the f16 entry
    /// within the tensor-core band of the exact attention, a rerun, NaN
    /// padding changing no bit and the tails untouched, the q8 entry bit for
    /// bit the f16 entry on the dequantized cache (and so within the same
    /// band); then the eight-row launch, the fault, the graph and the
    /// refusal of the scalar pass.
    fn nb_decode_check(gpu: &Gpu, k: &FlashGqaKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let w = NB_N_HEAD * NB_HEAD;
        let mut ok = true;
        for (i, &live) in NB_DEC_KEYS.iter().enumerate() {
            let ctx = live + PAD;
            let seed = 1200 + 10 * u32::try_from(i)?;
            let c = cache(stream, NB_HEAD, NB_N_KV, ctx, live, seed)?;
            let c8 = cache_q8_at(stream, (NB_HEAD, NB_N_KV), ctx, live, seed)?;
            let q: Vec<f32> = activations(NB_HEAD, NB_N_HEAD, seed + 5)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let nk = [u32::try_from(live)?];
            let f16 = NbKv::F16(&c.kc, &c.vc);
            let (y, t0) = nb_run_dec(k, stream, unl, &q, &nk, f16, ctx, true)?;
            let (y2, t1) = nb_run_dec(k, stream, unl, &q, &nk, f16, ctx, true)?;
            let (yn, t2) = nb_run_dec(k, stream, unl, &q, &nk, NbKv::F16(&c.kn, &c.vn), ctx, true)?;
            let (rerun, nan_same) = (bits_equal(&y, &y2), bits_equal(&y, &yn));
            let tails = t0 && t1 && t2;
            let (band, worst) =
                judge_at(NB_HEAD, &nb_exact_rows(&q, &[live], &c.host), &y, Pass::Mma);
            let pass_ok = band && rerun && nan_same && tails;
            println!(
                "decode g7 pass=mma keys={live} ctx={ctx} segments={SEGMENTS} span={}: \
                 measured/bound {worst:.3e} band={band} rerun={rerun} nan_padding_same={nan_same} \
                 tails_untouched={tails} {}",
                seg_span(live, SEGMENTS, SEG_KEYS),
                verdict(pass_ok)
            );
            ok &= pass_ok;

            let (yq, q0) = nb_run_dec(k, stream, unl, &q, &nk, NbKv::Q8(&c8, false), ctx, true)?;
            let (yqs, q1) = nb_run_dec(k, stream, unl, &q, &nk, NbKv::Q8(&c8, true), ctx, true)?;
            let (tw, _) = nb_run_dec(
                k,
                stream,
                unl,
                &q,
                &nk,
                NbKv::F16(&c8.k16, &c8.v16),
                ctx,
                true,
            )?;
            let host8 = nb_host_of(stream, &c8, ctx)?;
            let (band8, worst8) =
                judge_at(NB_HEAD, &nb_exact_rows(&q, &[live], &host8), &yq, Pass::Mma);
            let (twin, sentinel) = (bits_equal(&yq, &tw), bits_equal(&yq, &yqs));
            let q8_ok = twin && sentinel && band8 && q0 && q1;
            println!(
                "decode g7 q8 pass=mma keys={live} ctx={ctx}: = the f16 g7 entry on the \
                 synthesized f16 cache bit for bit {twin} sentinel_same={sentinel} \
                 measured/bound {worst8:.3e} band={band8} tails_untouched={} {}",
                q0 && q1,
                verdict(q8_ok)
            );
            ok &= q8_ok;
        }

        // Eight rows in one launch at counts spread over a 1025-key cache,
        // row t the query with its heads rotated by t.
        let live = 1025usize;
        let ctx = live + PAD;
        let c = cache(stream, NB_HEAD, NB_N_KV, ctx, live, 1300)?;
        let c8 = cache_q8_at(stream, (NB_HEAD, NB_N_KV), ctx, live, 1300)?;
        let q1 = activations(NB_HEAD, NB_N_HEAD, 1305);
        let rows: Vec<f32> = (0..ROWS)
            .flat_map(|t| {
                let q1 = &q1;
                (0..NB_N_HEAD).flat_map(move |h| {
                    q1[((h + t) % NB_N_HEAD) * NB_HEAD..][..NB_HEAD]
                        .iter()
                        .map(|v| v * SEED_Q_SCALE)
                })
            })
            .collect();
        let counts: Vec<u32> = (0..ROWS)
            .map(|t| u32::try_from(1 + t * (live - 1) / (ROWS - 1)))
            .collect::<Result<_, _>>()?;
        let f16 = NbKv::F16(&c.kc, &c.vc);
        let (eager, pass) = nb_rows_alone(k, (stream, unl), "f16", (&rows, &counts), f16, ctx)?;
        ok &= pass;
        let q8 = NbKv::Q8(&c8, false);
        let (_, pass) = nb_rows_alone(k, (stream, unl), "q8", (&rows, &counts), q8, ctx)?;
        ok &= pass;

        // Row 3's count past the cache and row 5's zero, labelled.
        let (bad_hi, bad_zero) = (3usize, 5usize);
        let mut bad = counts.clone();
        bad[bad_hi] = u32::try_from(ctx + 1)?;
        bad[bad_zero] = 0;
        let before = gpu.fault()?;
        let (yb, _) = nb_run_dec(
            k,
            stream,
            gpu.layer_sink(LAYER)?,
            &rows,
            &bad,
            f16,
            ctx,
            true,
        )?;
        let raised = gpu.take_fault()?;
        let want = Some(Fault::at(u32::try_from(LAYER)?, FaultSite::KeyCount));
        let (mut others, mut nan) = (true, true);
        for r in 0..ROWS {
            let (a, b) = (&eager[r * w..(r + 1) * w], &yb[r * w..(r + 1) * w]);
            if r == bad_hi || r == bad_zero {
                nan &= b.iter().all(|v| v.is_nan());
            } else {
                others &= bits_equal(a, b);
            }
        }
        let fault_ok = before.is_none() && raised == want && nan && others;
        println!(
            "decode g7 fault: counts {} and 0 at rows {bad_hi}, {bad_zero}: word {raised:?} (want \
             {want:?}), those rows NaN {nan}, other rows bit-identical {others} {}",
            ctx + 1,
            verdict(fault_ok)
        );
        ok &= fault_ok;

        // The captured launch: two nodes, the eager bits; the scalar pass
        // refused by name.
        let qd = DeviceBuffer::from_host(stream, &rows)?;
        let nkd = DeviceBuffer::from_host(stream, &counts)?;
        let mut pv = DeviceBuffer::<f32>::zeroed(stream, partials_v_len(ROWS, NB_N_HEAD))?;
        let mut pms = DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(ROWS, NB_N_HEAD))?;
        let mut yg = DeviceBuffer::<f32>::zeroed(stream, ROWS * w)?;
        let graph = gpu.capture(|s| {
            k.enqueue_pass_g7(
                s,
                GqaArgs {
                    q: &qd,
                    kc: &c.kc,
                    vc: &c.vc,
                    n_keys: &nkd,
                    scale: nb_scale(),
                    n_kv: NB_N_KV,
                    ctx,
                    m: ROWS,
                    part_v: &mut pv,
                    part_ms: &mut pms,
                    fault: gpu.unlabelled_sink(),
                    y: &mut yg,
                },
                true,
            )
        })?;
        graph.launch(stream)?;
        stream.synchronize()?;
        let same = bits_equal(&yg.to_host_vec(stream)?, &eager);
        let nodes = graph.node_count();
        let graph_ok = same && nodes == 2;
        println!(
            "decode g7 graph m={ROWS}: eager_vs_graph_bit_identical={same} graph_nodes={nodes} {}",
            verdict(graph_ok)
        );
        ok &= graph_ok;
        let r = k.enqueue_pass_g7(
            stream,
            GqaArgs {
                q: &qd,
                kc: &c.kc,
                vc: &c.vc,
                n_keys: &nkd,
                scale: nb_scale(),
                n_kv: NB_N_KV,
                ctx,
                m: ROWS,
                part_v: &mut pv,
                part_ms: &mut pms,
                fault: gpu.unlabelled_sink(),
                y: &mut yg,
            },
            false,
        );
        let named = matches!(
            r,
            Err(GpuError::Shape {
                what: "flash_gqa::enqueue_g7",
                ..
            })
        );
        println!(
            "decode g7 refusal pass=scalar: {} {}",
            r.err().map_or("accepted".to_string(), |e| e.to_string()),
            verdict(named)
        );
        ok &= named;
        Ok(ok)
    }

    /// One group-7 prefill launch of `n_keys.len()` rows, read back, with
    /// whether the tail of `y` kept its sentinel bits.
    fn nb_run_pref(
        kp: &FlashGqaPrefill,
        gpu: &Gpu,
        fault: FaultSink,
        q: &[f32],
        n_keys: &[u32],
        kv: NbKv<'_>,
        ctx: usize,
    ) -> Result<(Vec<f32>, bool), GateError> {
        let stream = gpu.stream();
        let t = n_keys.len();
        let qd = DeviceBuffer::from_host(stream, q)?;
        let nk = DeviceBuffer::from_host(stream, n_keys)?;
        let ly = t * NB_N_HEAD * NB_HEAD;
        let mut y = DeviceBuffer::from_host(stream, &nb_with_tail(ly, NB_HEAD))?;
        match kv {
            NbKv::F16(kc, vc) => kp.enqueue_g7(
                stream,
                GqaPrefillArgs {
                    q: &qd,
                    kc,
                    vc,
                    n_keys: &nk,
                    scale: nb_scale(),
                    n_head: NB_N_HEAD,
                    n_kv: NB_N_KV,
                    ctx,
                    t,
                    fault,
                    y: &mut y,
                },
            )?,
            NbKv::Q8(c, _) => kp.enqueue_g7_q8(
                stream,
                GqaPrefillQ8Args {
                    q: &qd,
                    kq: &c.kq,
                    kd: &c.kd,
                    vq: &c.vq,
                    vd: &c.vd,
                    n_keys: &nk,
                    scale: nb_scale(),
                    n_head: NB_N_HEAD,
                    n_kv: NB_N_KV,
                    ctx,
                    t,
                    fault,
                    y: &mut y,
                },
            )?,
        }
        stream.synchronize()?;
        let yh = y.to_host_vec(stream)?;
        Ok((yh[..ly].to_vec(), nb_tail_untouched(&yh[ly..])))
    }

    /// The group-7 prefill clause (module doc, 19): per launch `(p0, T)` the
    /// f16 entry within the prefill band of the exact attention under the
    /// causal counts `p0 + t + 1`, a rerun, NaN padding changing no bit, the
    /// tail untouched, sampled rows each the row launched alone, and the q8
    /// entry bit for bit the f16 entry on the dequantized cache within the
    /// same band; then the fault, the graph and a head count refused.
    fn nb_prefill_check(gpu: &Gpu, kp: &FlashGqaPrefill) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let w = NB_N_HEAD * NB_HEAD;
        let mut ok = true;
        for (i, &(p0, t)) in NB_SEED_PREFILL.iter().enumerate() {
            let ctx = p0 + t + PAD;
            let live = p0 + t;
            let seed = 1500 + 10 * u32::try_from(i)?;
            let c = cache(stream, NB_HEAD, NB_N_KV, ctx, live, seed)?;
            let c8 = cache_q8_at(stream, (NB_HEAD, NB_N_KV), ctx, live, seed)?;
            let q: Vec<f32> = activations(NB_HEAD, t * NB_N_HEAD, seed + 3)
                .iter()
                .map(|v| v * SEED_Q_SCALE)
                .collect();
            let counts: Vec<u32> = (0..t)
                .map(|j| u32::try_from(p0 + j + 1))
                .collect::<Result<_, _>>()?;
            let cu: Vec<usize> = counts.iter().map(|&n| n as usize).collect();
            let f16 = NbKv::F16(&c.kc, &c.vc);
            let (y, t0) = nb_run_pref(kp, gpu, unl, &q, &counts, f16, ctx)?;
            let (y2, t1) = nb_run_pref(kp, gpu, unl, &q, &counts, f16, ctx)?;
            let (yn, t2) = nb_run_pref(kp, gpu, unl, &q, &counts, NbKv::F16(&c.kn, &c.vn), ctx)?;
            let (rerun, nan_same) = (bits_equal(&y, &y2), bits_equal(&y, &yn));
            let (band, worst) = judge_prefill::<NB_HEAD, PREF_TILE>(
                &q,
                &cu,
                &c.host,
                &y,
                nb_scale(),
                (NB_N_HEAD, NB_N_KV),
                0,
            );
            // Rows spread over the launch, each launched alone.
            let sample = [0, 1, t / 3, t / 2, t.saturating_sub(2), t - 1];
            let mut differ = 0usize;
            let mut seen = Vec::new();
            for &r in &sample {
                if r >= t || seen.contains(&r) {
                    continue;
                }
                seen.push(r);
                let (one, t3) = nb_run_pref(
                    kp,
                    gpu,
                    unl,
                    &q[r * w..(r + 1) * w],
                    &counts[r..=r],
                    f16,
                    ctx,
                )?;
                differ += usize::from(!bits_equal(&y[r * w..(r + 1) * w], &one) || !t3);
            }
            let tails = t0 && t1 && t2;
            let pass_ok = band && rerun && nan_same && tails && differ == 0;
            println!(
                "prefill g7 seeded T={t} p0={p0} ctx={ctx}: measured/bound {worst:.3e} band={band} \
                 sampled_rows_alone_differing={differ} rerun={rerun} nan_padding_same={nan_same} \
                 tails_untouched={tails} {}",
                verdict(pass_ok)
            );
            ok &= pass_ok;

            let (yq, q0) = nb_run_pref(kp, gpu, unl, &q, &counts, NbKv::Q8(&c8, false), ctx)?;
            let (tw, _) = nb_run_pref(kp, gpu, unl, &q, &counts, NbKv::F16(&c8.k16, &c8.v16), ctx)?;
            let host8 = nb_host_of(stream, &c8, ctx)?;
            let (band8, worst8) = judge_prefill::<NB_HEAD, PREF_TILE>(
                &q,
                &cu,
                &host8,
                &yq,
                nb_scale(),
                (NB_N_HEAD, NB_N_KV),
                0,
            );
            let twin = bits_equal(&yq, &tw);
            let q8_ok = twin && band8 && q0;
            println!(
                "prefill g7 q8 T={t} p0={p0} ctx={ctx}: twin_f16_bit_identical={twin} \
                 measured/bound {worst8:.3e} band={band8} tails_untouched={q0} {}",
                verdict(q8_ok)
            );
            ok &= q8_ok;
        }

        // A count of zero and one past the cache, on a 17-row launch at 63.
        let (t, p0) = (17usize, 63usize);
        let ctx = p0 + t + PAD;
        let c = cache(stream, NB_HEAD, NB_N_KV, ctx, p0 + t, 91)?;
        let q = activations(NB_HEAD, t * NB_N_HEAD, 94);
        let clean: Vec<u32> = (0..t)
            .map(|i| u32::try_from(p0 + i + 1))
            .collect::<Result<_, _>>()?;
        let (bad_hi, bad_zero) = (3usize, 10usize);
        let mut bad = clean.clone();
        bad[bad_hi] = u32::try_from(ctx + 1)?;
        bad[bad_zero] = 0;
        let f16 = NbKv::F16(&c.kc, &c.vc);
        let before = gpu.fault()?;
        let (y, _) = nb_run_pref(kp, gpu, unl, &q, &clean, f16, ctx)?;
        let after_clean = gpu.fault()?;
        let (yb, _) = nb_run_pref(kp, gpu, unl, &q, &bad, f16, ctx)?;
        let raised = gpu.take_fault()?;
        let (mut others, mut nan) = (true, true);
        for r in 0..t {
            let (a, b) = (&y[r * w..(r + 1) * w], &yb[r * w..(r + 1) * w]);
            if r == bad_hi || r == bad_zero {
                nan &= b.iter().all(|v| v.is_nan());
            } else {
                others &= bits_equal(a, b);
            }
        }
        let want = Fault::at(LAYER_NONE, FaultSite::KeyCount);
        let fault_ok =
            before.is_none() && after_clean.is_none() && raised == Some(want) && nan && others;
        println!(
            "prefill g7 fault: counts {} (past ctx {ctx}) and 0 at rows {bad_hi}, {bad_zero}: \
             word {raised:?} (want {want:?}), those rows NaN {nan}, other rows bit-identical \
             {others} {}",
            ctx + 1,
            verdict(fault_ok)
        );
        ok &= fault_ok;

        // The captured launch: one node, the eager bits; a head count the
        // kernel is not built for, refused by name.
        let qd = DeviceBuffer::from_host(stream, &q)?;
        let nk = DeviceBuffer::from_host(stream, &clean)?;
        let mut yg = DeviceBuffer::<f32>::zeroed(stream, t * w)?;
        let graph = gpu.capture(|s| {
            kp.enqueue_g7(
                s,
                GqaPrefillArgs {
                    q: &qd,
                    kc: &c.kc,
                    vc: &c.vc,
                    n_keys: &nk,
                    scale: nb_scale(),
                    n_head: NB_N_HEAD,
                    n_kv: NB_N_KV,
                    ctx,
                    t,
                    fault: gpu.unlabelled_sink(),
                    y: &mut yg,
                },
            )
        })?;
        graph.launch(stream)?;
        stream.synchronize()?;
        let same = bits_equal(&yg.to_host_vec(stream)?, &y);
        let nodes = graph.node_count();
        let graph_ok = same && nodes == 1;
        println!(
            "prefill g7 graph T={t} p0={p0}: eager_vs_graph_bit_identical={same} \
             graph_nodes={nodes} {}",
            verdict(graph_ok)
        );
        ok &= graph_ok;
        let refused = kp.enqueue_g7(
            stream,
            GqaPrefillArgs {
                q: &qd,
                kc: &c.kc,
                vc: &c.vc,
                n_keys: &nk,
                scale: nb_scale(),
                n_head: NB_N_HEAD - 1,
                n_kv: NB_N_KV,
                ctx,
                t,
                fault: gpu.unlabelled_sink(),
                y: &mut yg,
            },
        );
        let refuse_ok = matches!(
            refused,
            Err(GpuError::Shape {
                what: "flash_gqa_prefill::enqueue_g7",
                ..
            })
        );
        println!(
            "prefill g7 refusal n_head={} over n_kv={NB_N_KV}: {} {}",
            NB_N_HEAD - 1,
            refused
                .err()
                .map_or("accepted".to_string(), |e| e.to_string()),
            verdict(refuse_ok)
        );
        ok &= refuse_ok;
        Ok(ok)
    }

    /// The new entries compile with no local depot (module doc, 20).
    fn nb_shapes() -> Result<bool, GateError> {
        no_local_depot(&[
            "rope_norm_append",
            "rope_norm_append_q8",
            "gqa_flash_seg_mma_g7",
            "gqa_flash_seg_mma_g7_q8",
            "gqa_prefill_flash_g7",
            "gqa_prefill_flash_g7_q8",
        ])
    }

    /// The bench's cache height: a 4,096-position prompt and 128 more, one of
    /// four sequences of a 16,896-position load.
    const BENCH_CTX: usize = 4224;

    /// One run of a bench arm: its rows' indexer queries, counts, attention
    /// queries and output.
    struct BenchRun {
        qi: DeviceBuffer<f32>,
        nk: DeviceBuffer<u32>,
        q: DeviceBuffer<f32>,
        y: DeviceBuffer<f32>,
        m: usize,
    }

    /// `--bench-kernels` (module doc).
    fn bench_select(
        gpu: &Gpu,
        k: &FlashGqaKernels,
        kp: &FlashGqaPrefill,
        qk: &QsaKernels,
    ) -> Result<(), GateError> {
        const N: usize = 4096;
        const ROUNDS: usize = 7;
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let idx = idx_inputs(stream, BENCH_CTX, 801, false)?;
        let (pooled, _) = pool_plane(qk, stream, &idx, N, N, unl)?;
        let c = cache(stream, HEAD, N_KV, BENCH_CTX, N, 810)?;
        let first = (1..=N)
            .find(|&n| qsa_shape().scored(n, BENCH_CTX))
            .unwrap_or(N);
        let counts: Vec<u32> = (first..=N).map(u32::try_from).collect::<Result<_, _>>()?;
        let (w, qw) = (Q38.width(), IDX_HEADS * IDX_DIM);
        let qi = idx_queries(counts.len(), 811);
        let qa: Vec<f32> = activations(HEAD, counts.len() * N_HEAD_Q38, 812)
            .iter()
            .map(|v| v * SEED_Q_SCALE)
            .collect();
        let mut pv = DeviceBuffer::<f32>::zeroed(
            stream,
            listed_partials_v_len_256(MAX_ROWS, N_HEAD_Q38, WIDTH),
        )?;
        let mut pms = DeviceBuffer::<f32>::zeroed(
            stream,
            listed_partials_ms_len(MAX_ROWS, N_HEAD_Q38, WIDTH),
        )?;
        for rows in [8, 64, 256, counts.len()] {
            let mut outs = Vec::new();
            for (arm, run, listed) in [("pass8", MAX_ROWS, false), ("listed", rows, true)] {
                let mut runs = Vec::new();
                for t0 in (0..rows).step_by(run) {
                    let m = run.min(rows - t0);
                    runs.push(BenchRun {
                        qi: DeviceBuffer::from_host(stream, &qi[t0 * qw..(t0 + m) * qw])?,
                        nk: DeviceBuffer::from_host(stream, &counts[t0..t0 + m])?,
                        q: DeviceBuffer::from_host(stream, &qa[t0 * w..(t0 + m) * w])?,
                        y: DeviceBuffer::zeroed(stream, m * w)?,
                        m,
                    });
                }
                let mut scratch = QsaScratch::new(stream, run, BENCH_CTX, KEPT)?;
                let mut ms = Vec::new();
                for round in 0..=ROUNDS {
                    let t = std::time::Instant::now();
                    for r in &mut runs {
                        qk.enqueue_select(
                            stream,
                            SelectArgs {
                                q: &r.qi,
                                gain: &idx.gq_d,
                                table: &idx.table_d,
                                n_keys: &r.nk,
                                pooled: &pooled,
                                eps: EPS,
                                ctx: BENCH_CTX,
                                kept: KEPT,
                                m: r.m,
                                fault: unl,
                                scratch: &mut scratch,
                            },
                        )?;
                        let attn = GqaListArgs {
                            q: &r.q,
                            kv: CachePlanes::F16 {
                                kc: &c.kc,
                                vc: &c.vc,
                            },
                            list: &scratch.list,
                            n_sel: &scratch.n_sel,
                            width: WIDTH,
                            scale: scale(),
                            n_kv: N_KV,
                            ctx: BENCH_CTX,
                            m: r.m,
                            fault: unl,
                            y: &mut r.y,
                        };
                        if listed {
                            kp.enqueue_256_p12_sel(stream, attn, N_HEAD_Q38)?;
                        } else {
                            k.enqueue_pass_256_p12_sel(
                                stream,
                                GqaSelArgs {
                                    attn,
                                    part_v: &mut pv,
                                    part_ms: &mut pms,
                                    gate: None,
                                },
                                N_HEAD_Q38,
                            )?;
                        }
                    }
                    stream.synchronize()?;
                    if round > 0 {
                        ms.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                ms.sort_by(f64::total_cmp);
                println!(
                    "bench sel rows={rows} arm={arm} runs={} ms least={:.3} median={:.3}",
                    runs.len(),
                    ms[0],
                    ms[ROUNDS / 2]
                );
                let mut y = Vec::new();
                for r in &runs {
                    y.extend(r.y.to_host_vec(stream)?);
                }
                outs.push(y);
            }
            let big = outs[0].iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let diff = outs[0]
                .iter()
                .zip(&outs[1])
                .fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
            println!(
                "bench sel rows={rows}: listed against pass8 max abs difference {diff:.3e} of \
                 max {big:.3e}, every value finite {}",
                outs[1].iter().all(|v| v.is_finite())
            );
        }
        Ok(())
    }

    /// The new entries compile with no local depot (module doc, 14).
    // PIN(2026-10-24): gqa_flash_fold_mma_256_p12_sel left the list with its
    // kernel; the ubatch walk's selected rows run gqa_prefill_flash_256_p12_sel,
    // which every clause that ran the fold now runs.
    fn sel_shapes() -> Result<bool, GateError> {
        no_local_depot(&[
            "qsa_pool",
            "qsa_score",
            "qsa_heads",
            "qsa_score_live",
            "qsa_topk",
            "gqa_flash_seg_mma_256_p12_sel",
            "gqa_prefill_flash_256_p12_sel",
            "gqa_flash_seg_mma_256_p12_sel_q8",
            "gqa_prefill_flash_256_p12_sel_q8",
            "gqa_prefill_flash_256_p12_sel_gated_q8",
            "gqa_prefill_flash_256_p4_gated_q8",
            "gqa_prefill_flash_256_p12_sel_gated",
            "gqa_prefill_flash_256_p12_sel_gated_tiles",
        ])
    }

    pub fn run() -> Result<(), GateError> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mode =
            match args.as_slice() {
                [] => "",
                [flag] if matches!(flag.as_str(), "--kernel-faults" | "--bench-kernels") => {
                    flag.as_str()
                }
                _ => return Err(format!(
                    "usage: gate_qwen35moe_attn [--kernel-faults | --bench-kernels]; got {args:?}"
                )
                .into()),
            };
        let gpu = Gpu::new()?;
        let ctx = gpu.context();
        let rope = RopeNeoxKernels::load(ctx)?;
        if mode == "--kernel-faults" {
            println!(
                "gate_qwen35moe_attn: PARTIAL run, the kernel-fault clauses only, not the gate"
            );
            let qk = QsaKernels::load(ctx)?;
            let cache = cache_value_check(&gpu, &rope)?;
            let score = score_sum_check(&gpu, &qk)?;
            return if cache && score {
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        let rope_norm = RopeNormKernels::load(ctx)?;
        let k = FlashGqaKernels::load(ctx)?;
        let kp = FlashGqaPrefill::load(ctx)?;
        let gq = GatedQuantKernels::load(ctx)?;
        let qk = QsaKernels::load(ctx)?;
        if mode == "--bench-kernels" {
            return bench_select(&gpu, &k, &kp, &qk);
        }
        println!(
            "gate_qwen35moe_attn: device {} — {N_HEAD}/{N_KV} heads of {HEAD}, rope over {ROT} at \
             θ {THETA:e}, scale {:e}",
            gpu.device_name()?,
            scale()
        );
        let mut ok = true;
        tier::sc("1 rope-256: the rope launch against the host rule")?;
        let r = rope_check(&gpu, &rope)?;
        println!("rope-256 {}", verdict(r));
        ok &= r;
        tier::sc("1 rope-256 q8: the q8_0 append against the f16 entry")?;
        let r = rope_q8_check(&gpu, &rope)?;
        println!("rope-256 q8 {}", verdict(r));
        ok &= r;
        tier::sc("2 decode flash 256: both passes against the exact attention")?;
        let d = decode_check(&gpu, &k, Q36, &DEC_KEYS)?;
        println!("decode flash 256 {}", verdict(d));
        ok &= d;
        tier::sc("7 decode flash 256 p4: Qwen3.8's layout through the pack-of-four entries")?;
        let d = decode_check(&gpu, &k, Q38, &DEC_KEYS_Q38)?;
        println!("decode flash 256 p4 {}", verdict(d));
        ok &= d;
        tier::sc("2 decode flash grid: the segment grid at two heights")?;
        let g = grid_heights_check(&gpu, &k)?;
        println!("decode flash grid at two heights {}", verdict(g));
        ok &= g;
        tier::sc("8 cross geometry: the pack-of-four entries against the eight-head entries")?;
        let x = cross_check(&gpu, &k, &kp)?;
        println!("cross geometry {}", verdict(x));
        ok &= x;
        tier::sc("16 decode flash 256 q8: the q8_0 read path against its f16 twin")?;
        let q = decode_q8_check(&gpu, &k, Q36, &DEC_KEYS_Q8)?;
        println!("decode flash 256 q8 {}", verdict(q));
        ok &= q;
        tier::sc("16 decode flash 256 p4 q8: the MTP draft's q8_0 pass against its f16 twin")?;
        let q = decode_q8_check(&gpu, &k, Q38, &DEC_KEYS_Q38)?;
        println!("decode flash 256 p4 q8 {}", verdict(q));
        ok &= q;
        tier::sc("17 rope-norm: the NORM append against the host rule")?;
        let r = nb_rope_check(&gpu, &rope_norm)?;
        println!("rope-norm {}", verdict(r));
        ok &= r;
        tier::sc("17 rope-norm q8: the q8_0 append against the f16 entry and the host rule")?;
        let r = nb_rope_q8_check(&gpu, &rope_norm)?;
        println!("rope-norm q8 {}", verdict(r));
        ok &= r;
        tier::sc("18 decode flash g7: 56/8 heads of 128 against the exact attention")?;
        let d = nb_decode_check(&gpu, &k)?;
        println!("decode flash g7 {}", verdict(d));
        ok &= d;
        tier::sc("3 score order: the two kernels' one score order")?;
        let t = tie_check(&gpu, &k, &kp)?;
        println!("score order {}", verdict(t));
        ok &= t;
        tier::sc("5 gated quantizer: against the plain quantizer")?;
        let g = gated_check(&gpu, &gq)?;
        println!("gated quantizer {}", verdict(g));
        ok &= g;
        let i = model_check(&gpu, &rope, &gq)?;
        println!("ik taps, layer {MODEL_LAYER} {}", verdict(i));
        ok &= i;
        tier::sc("14 qsa shapes: the new entries compile with no local depot")?;
        let s = sel_shapes()?;
        println!("qsa shapes {}", verdict(s));
        ok &= s;
        tier::sc("9 qsa pool: the pool pass against its transcription")?;
        let s = pool_check(&gpu, &qk)?;
        println!("qsa pool {}", verdict(s));
        ok &= s;
        tier::sc("10 qsa select: the score pass and the top-k")?;
        let s = select_check(&gpu, &qk)?
            && select_live_check(&gpu, &qk)?
            && score_sum_check(&gpu, &qk)?;
        println!("qsa select {}", verdict(s));
        ok &= s;
        tier::sc("11-13 qsa selected flash: against the dense flash and the exact attention")?;
        let s = sel_flash_check(&gpu, (&k, &kp), &qk)?;
        println!("qsa selected flash {}", verdict(s));
        ok &= s;
        tier::sc("21 qsa selected flash q8: the q8_0 entries against their f16 twins")?;
        let s = sel_flash_q8_check(&gpu, (&k, &kp), &qk)?;
        println!("qsa selected flash q8 {}", verdict(s));
        ok &= s;
        tier::sc("22 qsa gated listed flash: the long prompt's two forms against the host rule")?;
        let s = sel_flash_gated_check(&gpu, &kp, &qk)?;
        println!("qsa gated listed flash {}", verdict(s));
        ok &= s;
        tier::sc("15 qsa deep: the selector and the flashes at a cache of 262,144 rows")?;
        let s = deep_check(&gpu, (&k, &kp), &qk)?;
        println!("qsa deep {}", verdict(s));
        ok &= s;
        tier::sc("4 prefill flash 256: against the exact attention")?;
        let (p, win36) = prefill_check(&gpu, &kp, Q36, &[])?;
        println!("prefill flash 256 {}", verdict(p));
        ok &= p;
        tier::sc("7 prefill flash 256 p4: Qwen3.8's layout through the pack-of-four entry")?;
        let (p, win38) = prefill_check(&gpu, &kp, Q38, &SEED_Q38)?;
        println!("prefill flash 256 p4 {}", verdict(p));
        ok &= p;
        tier::sc("16 prefill flash 256 q8: the q8_0 read path against its f16 twin")?;
        let q = prefill_q8_check(&gpu, &kp, &SEED_Q8)?;
        println!("prefill flash 256 q8 {}", verdict(q));
        ok &= q;
        tier::sc("19 prefill flash g7: 56/8 heads of 128 against the exact attention")?;
        let p = nb_prefill_check(&gpu, &kp)?;
        println!("prefill flash g7 {}", verdict(p));
        ok &= p;
        tier::sc("20 g7 and NORM shapes: the new entries compile with no local depot")?;
        let s = nb_shapes()?;
        println!("g7 and NORM shapes {}", verdict(s));
        ok &= s;
        // Last: the window refusals, whose failure would be a sticky error.
        for (sh, win) in [(Q36, &win36), (Q38, &win38)] {
            tier::sc(&format!(
                "4 prefill windows{}: misaligned windows refused by name",
                sh.tag()
            ))?;
            let m = misaligned(&kp, &gpu, sh, win)?;
            println!("prefill windows{} {}", sh.tag(), verdict(m));
            ok &= m;
        }
        println!("gate_qwen35moe_attn: {}", verdict(ok));
        println!("gate_qwen35moe_attn: {}", tier::tally_line());
        tier::expect_fixture_oracle("gate_qwen35moe_attn", FIXTURE_ORACLE)?;
        if !ok {
            return Err(checks_failed());
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        #[ignore = "needs a CUDA card"]
        fn hw_q8_rope_rejects_duplicate_writers() -> Result<(), GateError> {
            let gpu = Gpu::new()?;
            let kern = RopeNeoxKernels::load(gpu.context())?;
            let (inp, mut pos) = rope_inputs()?;
            pos[1] = pos[0];
            let result = rope_q8_run(&kern, gpu.stream(), &inp, &pos, gpu.unlabelled_sink());
            assert!(result.is_err_and(|e| e.to_string().contains("distinct rows")));
            Ok(())
        }
    }
}
