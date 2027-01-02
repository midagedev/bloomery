//! The Qwen3.8-Flash-Next (`qwen4exp`) end-to-end gate: the whole program —
//! 36 sigmoid-gated delta-rule layers and 12 selecting attention layers, every
//! block in the four gated-residual streams, the PLE site on layer 1, 48
//! MoE blocks whose 512 routed experts run on the host tier (under (k)'s
//! card plan each eligible layer's id prefix on the card) beside a
//! sigmoid-gated shared expert on the card, the head's mix, the q8_0 head and
//! the argmax — loaded by its placement on the gate card, against ik's
//! CPU oracle sets (`refset::arch::qwen4exp`: the 5-token batch set, the step
//! after a fused 4-token prefill, the same after a prefill run node by node,
//! the steps at positions 1,024 and 3,000 of the prose), every set read
//! through its family.
//!
//! The file opens through `PlanInputs::describe` and `Body38::open_placed`,
//! which refuses by name every coverage item past the two the program
//! allows (`bloomery_gpu::arch::qwen3moe::ALLOWED`, the chat surface's; the
//! plain `PlanInputs::read` refuses those two as well). The coverage check
//! holds qwen4exp to `Body38`'s own rows (`crates/model/src/arch/coverage.rs`,
//! not this gate's to change).
//!
//! Tiers (`BLOOMERY_TIER`, `crates/gpu-gates/src/tier.rs`): the real tier
//! runs every clause on the real file. The fixture tier opens the small file
//! `fixture generate` wrote (`ref_model_path`: a whole fixture or a named
//! error), plans with `a` (the largest visible card) under the card budget
//! its header records, and runs the self-consistency clauses — two arms of the
//! engine under one plan agree, a count against the plan's own derivation —
//! and the fixture-oracle clauses, ik's sets dumped on that fixture
//! (`refset::arch::qwen4exp::fixture`, each opened by `tier::fixture_set`):
//! `ik_argmax_fx` at the three places the last argmax is compared, (cfx), (crx)
//! and the five (tfx) step sets, each held to the bands [`ik_bands`] counts
//! over every projection site the file's types name. Every comparison with the
//! real file's ik sets (the free arm's layer outputs, flips and last argmax,
//! the step sets, each ubatch arm's last argmax) is an oracle clause and prints
//! a `deferred(real)` line; the real tier prints a `fixture-only(oracle)` line
//! for each fixture-oracle clause. The ids every clause feeds are read from
//! this tier's sets (`tier::input_set`): the real sets in the real tier, and
//! in the fixture tier their mirrors, dumped on the fixture for the same ids
//! (the fixture copies the real file's vocabulary). Every layer count, node count
//! and store byte is derived from the header (`q38_fixture::Shape`); the real
//! tier prints each beside the literal it replaced and requires them equal
//! (`move proof` lines). The gate's end holds the fixture-oracle clauses that
//! ran to the ones it declares ([`FX_ORACLE`]).
//!
//! The fixture's weights are random, so its logits are near flat and its router
//! margins as small as the real file's: the fixture-oracle clauses never ask
//! for ik's argmax (a rounding change moves it) but for a tie band, and hold a
//! layer's output only off every flip's path.
//!
//! What is asserted:
//! - (s) structure: the captured decode step holds the header's node count
//!   (the embedding row, each layer's launches by its kind, the PLE site and the
//!   head, less what the file's one-launch forms save: 1,057 on the real file),
//!   one pair of memory-operation batches a layer of them stream (each layer's go and
//!   wait) and the rest kernels, and the program's own count
//!   (`Body38::step_launches`) is the same; the selecting layers are every
//!   fourth ([`qsa_layers`]); the stores' bytes equal their derivation from
//!   the header ([`store_bytes`]). The step and the verifies run the PLE site's
//!   key and value products at the site, in the one chain, as the header's Q8_0
//!   weights say ([`PleSite::holds`]; `gate_qwen4exp_narrow`'s are BF16 and run
//!   ahead of it).
//! - (p) one program: the batch set's five tokens as five graph steps, as
//!   five eager steps (the taps armed) and as one eager pass of five rows
//!   through the batch port (`Prompt38::Pass`), each from a reset with every
//!   selecting store's planes set to [`PLANE_FILL`] (`reset` leaves them, so
//!   a row a path reads without writing reads the pattern, not the previous
//!   run's value), leave the same last token, the same last logits and every
//!   store — the delta states and conv rings, the K/V planes, the raw key
//!   rings and the pooled indexer keys, the PLE ring — bit for bit; the graph and eager
//!   steps also every position's token and logits. Then five graph steps
//!   from `reset` after the pass's state leave the first run's everything:
//!   `reset` clears the recurrent state.
//! - (c) free-running on the batch set, each layer's picks read from the
//!   eager run's route taps (our own chain's routing, which is what a
//!   layer-by-layer run would read, so this gate has no layered clause),
//!   each tap's ids the top ten of its own logits ([`flip::picks_its_top`]): a
//!   token whose chosen set differs from ik's `ffn_moe_topk-L` is a flip,
//!   allowed only when every exchanged pair's gap in ik's logits
//!   (`ffn_moe_logits`, whose softmax order is the pick's) lies within our
//!   two logits' error there and that error within [`FLIP_ERR_CAP`], a
//!   measured frontier ([`Flip::allowed`]), named and counted. A flip
//!   at layer `L'` and position `t'` lies on the path of every layer output
//!   from `L'` on at `t'` and at every later position; each layer output off
//!   every flip's path against ik's `l_out-L` within [`FREE_BAND`], the
//!   outputs past a flip printed and counted; the last position's argmax
//!   equal to ik's `result_output` argmax.
//! - (t) each step set: its prefill fed by our own steps from a reset (D3K's,
//!   3,000 positions, by ubatches under (g); the same positions by steps are
//!   (q)'s windows), then the step; its argmax equal to ik's, or — named and
//!   counted — our argmax ik's runner-up, ik's own margin between the two
//!   inside twice the distance between our logits and ik's at those ids, and
//!   our whole logits row within [`FREE_BAND`] of ik's. The logits row is
//!   printed and bounds only a tie, as in the GLM gate: [`FREE_BAND`] bounds a layer
//!   output off every flip's path, and every step set's last position lies
//!   on a flip's path from its first layers (the router's top-10 margins
//!   over 512 sit under ik's q8_2 spacing). The step's layer outputs
//!   against ik's `l_out-L` are printed, and held to [`FREE_BAND`] on the two
//!   4-token sets only, below the first layer a flip lies on the path of the
//!   batch set's last position as (c) names them. D1K's step reads every
//!   pool (1,024 positions, 256 pools, under the 512 the selector keeps), so
//!   its selection list is the identity; D3K's reads a selection (751 pools
//!   past 512).
//! - (q) the pass against the step, in both tiers (self-consistency; ik's bits
//!   are not read). (q1) the dense region: D1K's prefill as eager passes of
//!   up to eight positions (`Prompt38::Pass`) from a reset with the planes
//!   filled, then the same step, leaves (t)'s step-fed run's step token,
//!   logits, layer outputs and every store bit for bit. (q2) the selector
//!   region: windows over D3K's prefill, in ascending order ([`windows`]),
//!   each placed where a pass does different work from a step on the rows
//!   that select ([`Edge`]: a row's work depends on the rows it shares a
//!   launch with, and on where the pass's chunk edges fall). Each arm walks once
//!   from a reset: the gaps between the windows by ubatches
//!   (`Prompt38::Gemm`), each window by graph steps in one arm and by passes
//!   in the other. At each window's end, and after the eager step the
//!   prefill's length names (taps armed), the two arms' last token, logits and
//!   every store equal bit for bit, the first window that differs named. Both
//!   arms cut the ubatches at the same positions, so a window starts from the
//!   same bits in both, and what differs is the window's rows. D3K's ik compare
//!   is (g)'s ubatch-fed one.
//! - (v) the verify: after a prefix of two steps, a verify of the first T
//!   of four rows ([`verify_rows`]; T = 2, 3, 4, `step_rows`, captured) — one
//!   row completing pool 0 — returns every row's argmax and logits bit for
//!   bit the steps' of those rows; for every k in 1..=T the commit of k rows
//!   (`rollback` to the first position not kept) leaves the lane word on
//!   the one lane it read (the commit replays the kept rows into it), and
//!   the live stores bit for bit the k steps' — each delta layer's committed
//!   lane, the conv ring's slots of the eight positions before the count,
//!   the K/V planes below it, the raw key ring's slots of the count's pool
//!   not yet complete, the pooled plane's pools complete at the count, the PLE ring's slots of the fourteen positions before the
//!   count (a rejected row wrote position-indexed rows past the count —
//!   among them the pool it completed — which nothing reads until the row
//!   at that position rewrites them first) — and the step after the commit
//!   its token and logits; a second verify (4 rows after a commit of 3) the
//!   same against its steps; an eager
//!   verify bit for bit the replay; and a deep verify in the selector
//!   region, after [`DEEP`] positions of D3K's prefill by one ubatch, its row
//!   completing pool 513 rejected, the same against its steps — with every
//!   pooled row past the count set to NaN after the commit ([`POOL_POISON`]),
//!   the step after and the one after it (which completes pool 513 again)
//!   bit for bit the steps', raising nothing. Structure: each verify's graph holds
//!   the header's verify node count (1,235 on the real file), two a layer of them batch mem ops, one argmax,
//!   one `ds41_ffn_handoff_10_cols` a layer and no one-column handoff; a
//!   replay's host tier serves each layer once with one call into the host
//!   experts (48 services, 48 calls, 48 `Cols` services). Refusals: a step
//!   while a verify waits for its commit, and a commit with no verify
//!   waiting, by name. PIN(2026-10-30): the planted-lane refusal
//!   (`delta_stamp` on a lane no call wrote) is removed: a delta store has
//!   one lane, a verify's rows go to its record, and the commit moves no
//!   lane word (`scratch38::LANES`).
//! - (h) the head of m rows: from the prefix, a head of two rows over the
//!   loaded lm_head, its input written from the host, reads back two
//!   equal tokens for two equal finite rows, and with a NaN in row 0's
//!   input, then in row 1's, reads back the head's fault each time (`logit`
//!   for a head over the f32 rows, `quant_column` for a K-quant head, whose
//!   quantizer refuses the NaN first), never a token (built here because the model's own head mix raises
//!   `hc_mix` on a row that is not finite first, so no call of the model
//!   plants one row alone); the word left raised, a verify of two
//!   rows is that fault and poisons the model.
//! - (kp) prefix restore: a state of [`KP_FIRST`] + [`KP_REST`] positions
//!   taken after two prompt calls (a point at the first call's end, inside a
//!   pool), put back whole and cut to the point (`seq_resume`, `rollback`) and
//!   as the point's prefix alone (`seq_resume_prefix` asked past the point),
//!   from a model whose planes hold [`PLANE_FILL`] (`fresh`: a row the
//!   restore did not move reads the pattern), and the prefix once more from
//!   a state whose copy ran on a save lane (`seq_save_async`); the state's
//!   bytes equal their derivation (the positional rows and two checkpoint
//!   copies: the current state and the first call's end) and fit the planned
//!   bound ([`seq38_bytes`]); each way's model stands
//!   at the point, and after the rest's call every live row of every store
//!   (the delta states and rings, the K/V planes, the raw key rings and the
//!   pooled keys)
//!   and [`KP_STEPS`] steps' ids and logits are bit for bit the same, and
//!   the unbroken run's.
//! - (nw) the narrow arm (`GpuModel::set_narrow`): its node counts from the
//!   header ([`Narrow`]); each of its launches the f64 product of the BF16 operands it read,
//!   within its F32 sums ([`narrow38::launches_hold`]), which tells a defect from rounding; its
//!   graph steps, eager steps, passes and verifies one program's bits; its steps within
//!   [`narrow_band`] of the f32 arm's and not its bits; turned off, the f32 arm's bits again.
//! - (pw) alone under `--pass-weights WORD...` (`just gate-gpu-qwen4exp-pass-weights`, on the
//!   fixture variants with such matrices: q38gsq, q38dense and q38v31): the prompt's long units
//!   under each named `BLOOMERY_PASS_WEIGHTS`
//!   ([`pass_planes`]): a walk writes each matrix's 8-bit planes once, in one
//!   unit or two, with the same bits; a unit of 127 rows is the file's; the
//!   stores that move are those the word's matrices reach. A word named for a file with no
//!   matrix of its, and one the file has matrices of and the run does not name, are red. So is
//!   `connections` behind the words: q38gsq's hyper-connections are BF16, which `int8` reads as
//!   planes too, and no other file's are.
//! - (nwk) the narrow arm on the card plan, after (k): a verify of eight rows and one pass
//!   of two slots' four rows each, bit for bit the steps' ([`narrow_card`]); then the same two
//!   under the resident bonus ([`BONUS`]) on the f32 arm.
//! - (kb) the resident bonus (`BLOOMERY_ROUTE_RESIDENT_BONUS`) on the card plan, (k)'s load
//!   last ([`bonus_rows`]): one launch more in each layer with experts on the card and on the
//!   host, in the captured step and verifies alike; each step's routed set the top ten of its own
//!   logits with [`BONUS`] added to the experts the plan puts on the card, and at every verified
//!   position some layer's set not the router's own top ten, so a row that picked without the
//!   bonus shows; verifies of 2, 3 and 4 rows kept whole, and of 4 kept to 2, every row's token
//!   and logits, the stores and the step after bit for bit the steps'; and off again, the bits
//!   of the steps before it.
//! - (o) one owner of the position: after the prefix, a graph step, an eager
//!   pass of three rows and a graph verify of two rows (kept whole), each
//!   with a failure planted before its launch (`Body38::plant_before_launch`)
//!   fail by name with the model at the prefix and not poisoned, and the
//!   same call again gives the clean call's token, logits, PLE rows
//!   (`Body38::ple_rows`) and every store bit for bit; each with a failure
//!   planted after its launch (`Body38::plant_after_launch`) fails by name
//!   with the model at the prefix, `Body38::kept` keeps less than the
//!   prefix (no delta state holds it any more), a step there is refused by
//!   name (the recurrent stores hold it already), and after `reset` the
//!   prefix and the same call give the clean bits.
//! - (g) the ubatch walk (`Prompt38::Gemm`), whose Q8_0 projections read q8
//!   activations and so are not the pass's bits, on the batch set from a
//!   reset in two arms. The free arm routes by its own router: its last
//!   argmax equal to ik's; its route taps each the top ten of their own
//!   logits; each flip against the pass's routing (the eager steps' taps)
//!   excused only while every pair's gap lies within our error and that
//!   error within six deviations of the error model's router error
//!   ([`flip::flip_cap`]), and — where no earlier flip lies on its path — only at
//!   a gap within six deviations of the router's error over the logits'
//!   spread ([`flip::margin_cap`]); past an earlier flip the cap holds the
//!   pair's error in the forced arm's router row instead, our rounding
//!   without that flip's cascade ([`flip::Flip::allowed_past`]); its logits
//!   and stores printed. The forced arm
//!   takes the pass's routes (`Body38::plant_ubatch_routes`), so no flip
//!   can happen: every id the pass's, its last argmax equal to ik's, the
//!   last logits and every layer's live store and the PLE ring within the
//!   error model's band ([`gemm_band`]: the q8 step per 32 values at the
//!   largest crest a block can have, `rounding::q8_32_rel`, four
//!   projections a layer, √(l + 1) over the layers), no layer excused; the
//!   router's own logits against the pass's printed; `auto` at five
//!   positions the pass's bits. Around the free arm:
//!   a read of the route taps past the walk's positions refused by name; a
//!   reset leaves no split; a walk past the armed taps' rows refused by name
//!   before it moves anything, the same call with the taps off then the
//!   free walk's bits. On D3K's prefill: one ubatch and two cut at
//!   [`SPLIT`] (inside the selecting rows, mid-pool, off the eight-row
//!   runs, past the router's first run) leave the last logits and every
//!   store bit for bit — a token's bits do not depend on the ubatch it
//!   lands in; the walk's cut of the selecting layers' rows between the
//!   prefill flash and the selection is the rule's (2,051 and 949, from
//!   KEPT and POOL — a record, checked against the gate's own derivation);
//!   the one ubatch again with the walk's timing armed
//!   (`GpuModel::set_prompt38_stats`) writes the same bits, and its record
//!   holds one ubatch and a row for every layer with every card span read;
//!   the one ubatch by the split walk (`SplitWalk::Every`: two units of
//!   half its rows, each layer's fronts in unit order) leaves the same bits
//!   and the same cut of the selecting rows, as does the split walk of its
//!   first ids at an odd count (`⌈m/2⌉` and `⌊m/2⌋` rows) against one unit
//!   of them, and with its timing
//!   armed the same bits again, a record of one walk of two batches, a row
//!   per layer and unit (the unit's half of the columns, its slots every
//!   column's), and on every layer the second unit's front and download
//!   between the first unit's download and its shadow (every other clause
//!   loads with the split walk off);
//!   the step after the ubatch as (t) holds a step set. A slot map with a
//!   routed expert on a tier card (planted, `Body38::plant_slot_map`) is
//!   refused by name — the walk, the layer and the count — by each of the
//!   four walks (a graph step, an eager pass, a ubatch, a graph verify),
//!   before anything moves, the position kept and the model not poisoned,
//!   and the same call with the plant taken back runs; `auto` is the pass
//!   below `Prompt38::GEMM_FROM` positions and the ubatch from it.
//! - (k) the card leg: after every clause above, the host plan's model
//!   dropped, the card rule's plan (`place::Experts::Card`: each eligible
//!   layer's id prefix on the card) loaded on the same card. Its step graph
//!   holds the header's decode nodes plus the leg's five a card layer (1,391 over
//!   the real file's 48), over the plan's card layers, the
//!   program's count. The pass's places entry, on synthetic ids at the
//!   router's pitch, writes each slot's place, [`HOST`] and `expert_id` for
//!   an id past the experts, and reads no shared expert's word
//!   ([`places_rule`]). (i) The batch set's five eager steps against the
//!   host plan's eager steps of (p): each flip of the routing excused as
//!   (g)'s free arm excuses one, a flip past an earlier one capped on its own
//!   error (the leg runs no undone walk); off every flip's path each layer output
//!   within [`card_band`] and each position's logits within the last
//!   layer's band, its argmax the host plan's or a named tie; on a flip's
//!   path printed. (ii) Its
//!   eager steps the graph steps' bits, one pass of the five rows the steps'
//!   last token, logits and every store bit for bit, and verifies of 2, 3
//!   and 4 rows kept whole every row bit for bit the steps' (each graph
//!   holds the verify's nodes plus the same five a card layer). (iii) The ubatch walk — the card route's
//!   — with the pass's routes planted against the pass of the same plan
//!   within [`gemm_band`] (the forced arm's shape: the card route
//!   quantizes the same blocks the pass's card leg quantizes), and the
//!   batch set and D3K's prefill each as two cut ubatches against one, bit
//!   for bit — a token's bits depend neither on the ubatch it lands in nor
//!   on the route's run (D3K's 3,001 tokens run two at the load's ubatch
//!   of 4,096).
//! - (dt) the block draft's taps (`set_draft_taps`): at a layer's attention input they are ik's
//!   `hc_mixed` rows, by the captured step and by the ubatch walk, and the stream mean, the other
//!   point (`set_draft_tap_point`), is not: that one is bit for bit the mean of the streams the
//!   layer below left. A ubatch cut into two units leaves every tapped row of one unit's walk bit
//!   for bit, and the rows a second stream copies on the card (`ChainBody::prompt_on_card`) are the host path's.
//!   The captured step holds the nodes and the copies the program counts at either point.
//! - (kv) the q8_0 cache (`BLOOMERY_QWEN3_KV=q8_0`, the seat's `--cache-type-k q8_0`): the
//!   model loaded again with its K/V planes and the MTP-less load's every selecting store in
//!   q8_0's two-plane layout. Its store bytes equal their derivation (each selecting layer's
//!   K and V at 17/16 B a value, the rest as (s) derives them); (p) on it, graph = eager = pass
//!   with every store bit for bit; and D3K's step after its prefill by ubatches (the gated
//!   prompt flashes over the cache's q8 tiles, below and past the selection's onset, then the
//!   selected decode flash) judged against ik's by (t)'s rule and bands: the cache's
//!   quantization must not move the argmax past a named tie nor a layer output past
//!   [`FREE_BAND`].
//! - (kvh) the K/V planes on the host (`BLOOMERY_KV_HOST=all`): the model loaded
//!   again with every selecting store's planes backed on the host, the same
//!   512-id prose prompt and 16 greedy steps — the prompt's last logits row
//!   and every step's id the card-backed load's bit for bit (the pages read
//!   through the same pointer whatever backs them), and the planes holding no
//!   card bytes and host bytes (the pooled keys, which stay on the card,
//!   apart). The fixture tier runs it on the small file; the clause needs no
//!   oracle, being the engine against itself.
//! - (kvst) the card copy a ubatch reads host K/V from (`Body38::kv_stage`), over
//!   the two slots of six loads: the planes on the card; on the host; on the card
//!   until slot 0's second call, which outgrows it; on the host with no room on
//!   the card for the copy; and slot 0's on the card with slot 1's past it, once
//!   with that room taken by slot 0 and once with it free. Each runs the same
//!   calls, every one as two units: slot 0's first below the selection's onset,
//!   one over it, one past it, slot 1's, slot 0's from a cut at the first's end,
//!   and slot 0's after a reset. Every call's logits row and id are the card
//!   load's bit for bit, and each call read host K/V from where its arm says
//!   ([`KvStage38::since`]): from the copy at every selecting layer that reads for
//!   more than the call's last row, in place without the copy's room, not at all
//!   where the slot's planes lie on the card. The copy keeps its pages over a
//!   reset of slot 0 while slot 1 has rows on the host, gives them back at the
//!   reset that leaves neither any, and takes none for a call of one id. That
//!   reset gives back slot 1's host pages too where the card may hold them, and
//!   none where the lever keeps every plane on the host. A call of two ids with
//!   host rows takes the copy only where that costs the link less than its reads.
//!   A load whose card memory is held down runs the calls twice: the driver takes
//!   pages of its own at a load's first launches, so the first round's planes lie on
//!   the sides its arm names, and the second's, from slots given back whole, hold
//!   every page the hold left past the margin, the pooled keys and the copy.
//! - (kvg) a slot whose caches the card has no page for (`GpuModel::grow`), on two
//!   slots of a load with its K/V on the card and no machine to free expert bytes,
//!   the card's memory held to under one page: the growth of slot 1's next row,
//!   asked for both slots at once, alone and by a prompt call from an empty slot,
//!   is refused as slot 1's (`GpuError::SlotRoom`) with the position kept and
//!   nothing poisoned; slot 0's step launches none ahead over the same page edge
//!   and answers; slot 1's reset gives every page of its planes back, which slot 0
//!   then grows into. Slot 0's ids and last logits row, and slot 1's once the card
//!   has its memory again, are the bits of the same calls with the memory free.
//! - (kvy) what a slot with no page is given before its request ends, on two slots,
//!   the card's memory held to under one page, for K/V on the card and under
//!   `BLOOMERY_KV_HOST=spill` (the load's default): slot 1 idle over a finished
//!   prompt keeps its pages at a plain reset, says what it holds
//!   (`GpuModel::yield_room`) with its position kept, covers what the refused call
//!   lacks where no slot does not (`GpuModel::idle_covers`), and gives every page of its
//!   planes back at the reset after that. On the card's arm slot 0's step over its
//!   page is refused, then made again as it stands; on the spill arm slot 0's
//!   prompt takes its planes on the host, is refused for its pooled keys' first
//!   page, holds no page on either side after its reset, and is made again from
//!   position 0. Both answer the ids and the last logits row of the calls with the
//!   memory free. A prompt refused with planes on the host and asked again with
//!   the card free, no reset between, has every plane on the card and the same
//!   id. Then a pass of both slots captured on its first use goes back
//!   for a growth, the rounds after it run without a capture, a reset lets one be
//!   made again, and every round's ids and logits are the captured ones.
//! - (kvi) what a prompt is told of the host before it runs (`GpuModel::host_reads38`), on two
//!   slots of a load whose K/V may spill, slot 1 idle over a finished prompt of three pages of
//!   its planes and slot 0 about to run one as long. With the card free it reads nothing there,
//!   beside slot 1 or not. With the card held down to its margin and what the pooled keys may
//!   still take, each of its ids reads the planes' rows of the positions up to its own, 2,048 of
//!   them at most, all on the host as the call then lays them, and nothing once slot 1 is reset,
//!   whose state is told at the bytes it is saved at; with one layer's room more, which their
//!   copy takes, a tenth of that at most. Slot 0's prompt lies on the host beside slot 1 and on
//!   the card after slot 1 gave, and its last logits row and id are the same bits. Every question
//!   leaves the selection and every page where they were.
//! - (bk) a long prompt that reads whole layers (`Body38::arm_bulk`), fixture tier only: 6,000 ids
//!   over four layers, as one walk and as two, on a load with half of its experts on the host and on one
//!   that lends its own experts' slots with every K/V plane on the host. The id, the last logits, every
//!   store, the stores behind a cut to the checkpoint inside the call and a draft's tapped rows are those
//!   of the ubatches of a load whose card holds every expert, bit for bit; the lent slots hold their
//!   experts' bytes again; and a loan, a copy or a card that falls short is told by name. On a load whose
//!   experts make way for the planes (`BLOOMERY_KV_HOST=experts`) the walk runs over the slots they left,
//!   its id, last logits and rows the same. And 18,432 ids as one walk, whose experts take more slots a run
//!   than 131,072, and as five (`shared/whole_layers38.rs`, where the clause's parts are listed).
//! - (bk-mtp) the same prompt on two loads that draft by the shared MTP file, one whose card holds every
//!   expert and one that lends its slots: behind two walks the target's final rows after every unit, the
//!   draft's store and its first window are the whole card's ubatches', bit for bit, and the rounds behind
//!   them say a plain run's ids (`shared/whole_draft38.rs`).
//! - (bk2) alone under `--two-segments FILE`, a file of eight layers (`tools/ref/synth-qwen4.py --deep`): the
//!   walks a load arms by itself, two segments ahead in its experts' own slots, which four layers cannot lend.
//! - (r) refusals: `Prompt38::parse` takes `step`, `pass`, `gemm` and `auto`
//!   and refuses any other name by name; the image placeholder
//!   the header's image placeholder (`ple.image_token_id`) as a step, as a pass and as a ubatch is refused by name
//!   with the position kept and the model not poisoned; a prompt past the
//!   stores is refused by name before any launch, on every path, the
//!   position kept.
//! - (y) resident slots: a load made with a plan of two sequences
//!   (`PlanInputs::plan_with_slots` — its per-load sequence terms counted
//!   twice, and at one slot the plan every other clause loads by) answers
//!   the slot harness's contracts (`slots_gate`: H1 interleave, H2 one pass,
//!   H3 bytes, H4 reset, H6 refusals, H7 captures), stream 0 window A (four
//!   ids) by the
//!   pass path and stream 1 window B (D1K's prefill) by the ubatch path, its
//!   state hash every per-sequence store, the PLE ring and the lane word,
//!   `seq_bytes`' derivation the stores, the replay table, the lane word
//!   and the two arena-row buffers; and between the harness's halves the
//!   body's own: a third `add_slots` past the plan is refused by name; a
//!   select with a verify waiting for its commit is refused by name, moving
//!   nothing; and a rollback of slot 1 (a verify's commit) leaves slot 0's
//!   continuation its solo run's. A prefix shared between slots
//!   (`GpuModel::seq_share_prefix`), on a load of three slots at a context
//!   whose K/V rows lie on whole pages: slot 1 takes slot 0's point at 8,192,
//!   the rows below it mapped onto slot 0's pages (derived bytes); slot 0 is
//!   cut back to 4,096 and writes other ids on the shared pages, which first
//!   take memory of their own; slot 1's rest call and steps are slot 0's
//!   before the cut bit for bit, every live row of every store with them;
//!   slot 2 has no share point while its verify waits for its commit, and
//!   while slot 1's waits a share onto slot 0 is refused by name, slot 0
//!   standing as it stood and the pass still committing; a share onto its
//!   own slot and one below every point are refused by name.
//! - (z) the PLE table on the NVMe tier: the host plan made with the host's
//!   room given ([`PlanInputs::room`]) as the host arm's need less one byte,
//!   so the placement leaves the table on the NVMe tier with its row room
//!   set aside, against the same plan at the reading's room, the table on
//!   the host, both loaded at a ubatch of [`ZUB`]: each plan line names its
//!   tier, and the NVMe arm's batch set as graph steps and as one eager
//!   pass, and D3K's prefill as one call of three ubatches (its later two
//!   read ahead) with the step after it, are the host arm's bit for bit —
//!   every token, logit and store: the same rows decoded, only where they
//!   are read from moves. The step thread's faults across each arm's graph
//!   steps are printed.
//! - The fixture tier's clauses against ik (fixture-oracle, run only there; bands by
//!   [`ik_bands`], at the worst crest of each site's two roundings, the dense projections read
//!   on the arm the clause ran, the routed experts as the card's expert launches):
//!   `ik_argmax_fx` — the last argmax of (g)'s free arm and forced arm and of (k)(iii) ik's
//!   or within the head's tie cap of ik's top ([`flip::head_tie`]); (cfx) — (c) free: each layer's
//!   output off every flip's path within its band, each flip with no earlier flip on its path
//!   within the pair cap and margin bound of its layer's router band, the last argmax a tie (where
//!   no output is off a flip's path, `unexercised`, which is not a pass or a fail);
//!   (crx) — the ubatch walk with ik's picks and final weights planted at every layer
//!   (`Body38::plant_ubatch_routes` plants router logits, [`planted_route`] makes them from ik's
//!   picks and weights), so no flip can happen: every pick taken, each layer's router logits
//!   (which read the stream after the layer's mixer) within the layer's router band, the last
//!   layer's output, the logits and the argmax; (tfx) — five step sets: the two 4-token sets fed
//!   by steps, D1K and D3K fed by ubatches with ik's prefill routes planted, D3K fed by steps, the
//!   step's layer outputs below the first flip's layer within their bands and the argmax a tie.
//!
//! Named differences, not banded away: ik combines the block as
//! `routed + σ(g)·shared`, ours as `hsum + shared·w` with the sigmoid weight
//! the router's eleventh slot — one f32 rounding of the update; ik's CPU
//! projections quantize their input to q8_2 per 32 values, ours read the f32
//! row; at D3K's position (3,001 keys, 751 pools, the last one of one key)
//! ik cuts the selection by cells and keeps up to three keys of the 513th
//! pool that ours, which keeps 512 whole pools and the tail, does not (the
//! difference q38sel measured), its logits printed.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_qwen4exp_e2e", gate::run())
}

#[cfg(feature = "gpu")]
#[path = "shared/e2e.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the compare, tap, layer-table and flip-accounting helpers; the clause reporting, the refusal helpers, the selector reader and the forced arm's accumulators serve the other gates"
)]
mod e2e;

#[cfg(feature = "gpu")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "gpu")]
#[path = "shared/narrow38.rs"]
mod narrow38;

#[cfg(feature = "gpu")]
#[path = "shared/ple_site.rs"]
mod ple_site;

#[cfg(feature = "gpu")]
#[path = "shared/q38_arch.rs"]
mod q38_arch;

#[cfg(feature = "gpu")]
#[path = "shared/q38_oracle.rs"]
mod q38_oracle;

#[cfg(feature = "gpu")]
#[path = "shared/qwen38_open.rs"]
mod qwen38_open;

#[cfg(feature = "gpu")]
#[path = "shared/quiet.rs"]
mod quiet;

#[cfg(feature = "gpu")]
#[path = "shared/whole_layers38.rs"]
mod whole_layers38;

#[cfg(feature = "gpu")]
mod gate {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use crate::e2e::{
        argmax, first_flip_layers, flips_report, ik_last, layer_rels, layer_table, on_path,
        print_layers, rel, same_bits, second, set_open, tap, tap_at, tie_numbers, worst_off_path,
    };
    use crate::narrow38::{self, Narrow};
    use crate::ple_site::PleSite;
    use crate::q38_oracle::{FLIP_ERR_CAP, FREE_BAND, IkRoute, route_flips};
    use crate::qwen38_open::{Open38, Opened38, PlanFacts, Planned38};

    use bloomery_gpu::arch::qwen3moe::{
        Body38, KvStage38, LayerKind38, Prompt38, Qwen38Model, RouteTap, Seq38, SplitWalk,
        Store38Host, TargetRows, checkpoint_bytes, seq_positional_bytes, seq38_bytes,
    };
    use bloomery_gpu::draft_taps::CardTaps;
    use bloomery_gpu::head::Head;
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::batch::HOT_COLS;
    use bloomery_gpu::host::handoff::{HandoffKernels, Places};
    use bloomery_gpu::host::route_trace::{RouteTrace, TraceHeader};
    use bloomery_gpu::host::swap::{MachineCfg, Piece, Residency, SwapSource};
    use bloomery_gpu::hybrid::{HOST, Slot, SlotMap};
    use bloomery_gpu::kv_format::KvQ8;
    use bloomery_gpu::model::{ChainBody, StepMode};
    use bloomery_gpu::qsa::POOL_TILE;
    use bloomery_gpu::route_dial::RouteDials;
    use bloomery_gpu::{DeviceTensor, Fault, FaultSite, GpuError, LAYER_HEAD};
    use bloomery_gpu_gates::act_rule::{Arm, site_rel};
    use bloomery_gpu_gates::flip::{self, Flip};
    use bloomery_gpu_gates::nodes::count_kinds;
    use bloomery_gpu_gates::q38_fixture::{Shape, key_ring_live};
    use bloomery_gpu_gates::rounding::{U_BF16, q8_32_rel};
    use bloomery_gpu_gates::slots_gate::{self, Derived, Launches, PassAdapter, SlotsAdapter};
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{
        Fnv1a64, GateError, RefManifest, checks_failed, prose_ids, ref_model_path, verdict,
    };
    use bloomery_levers::{CARD_BUDGET, HostCfg, KvHost, PassWeights};
    use cuda_core::{DeviceBuffer, sys};
    use gguf::Split;
    use gguf::quant::{GgmlType, half_to_f32};
    use model::arch::dflash2::FeatureTap;
    use model::arch::qwen35moe::names;
    use model::arch::qwen35moe::place::{Experts, PlanInputs, PromptTwin, machine_for_experts};
    use model::placement::{Device, ModelTensor, PlanLevers};
    use refset::arch::qwen4exp::fixture;
    use refset::arch::qwen4exp::{BATCH, D1K, D3K, IK, MODEL, STEP4, STEP4_EVERY_NODE};
    use runtime::swaprule::KeptRows;
    use runtime::swaprule::SwapParams;

    /// Cache rows: D3K's step at position 3,000, with room.
    const CTX: usize = 3072;

    /// The file's widths, as the header states them (<https://github.com/midagedev/rig-log/blob/main/docs/bloomery/research/qwen4arch-design.md> §1) and
    /// the engine's kernels fix them (`plan38.rs` refuses a file that differs,
    /// the fixture keeps them): what the derivations below are written
    /// against. The layer counts are not here: they come from the header
    /// ([`shape`]).
    const HIDDEN: usize = 2560;
    const STREAMS: usize = 4;
    const N_EXPERT: usize = 512;
    const N_USED: usize = 10;
    /// Delta layers: 48 value heads and 16 key heads of 128, a conv of 4
    /// taps; selecting layers: 2 K/V heads of 256, indexer keys of 128, pools
    /// of 4; the PLE conv: 4 taps at dilation 3 over the four streams.
    const V_HEADS: usize = 48;
    const K_HEADS: usize = 16;
    const HEAD_V: usize = 128;
    const CONV: usize = 4;
    const N_KV: usize = 2;
    const HEAD: usize = 256;
    const IDX_DIM: usize = 128;
    const POOL: usize = 4;
    const PLE_TAPS: usize = 4;
    const PLE_DILATION: usize = 3;
    /// The most positions an eager pass or a ring's tail takes.
    const PASS_ROWS: usize = 8;
    /// The real file's image placeholder, `ple.image_token_id`: the token its
    /// PLE hash refuses as an input.
    const REAL_IMAGE_TOKEN: u32 = 248_056;

    /// The f16 pattern every selecting store's planes hold before a run
    /// (100.0): `reset` leaves those rows as they were, and a path that reads
    /// a row it did not write must read this, not a previous run's value — a
    /// finite value, so a correct path's masked reads stay finite, and far
    /// from any key, value or indexer key the model writes.
    const PLANE_FILL: u16 = 0x5640;

    /// The real file's layer counts and the captured graphs' node counts: the
    /// literals the gate carried before it derived them from the header
    /// ([`shape`], `q38_fixture::Shape`), kept as the witnesses the real tier
    /// prints each derived value beside ([`witnesses`]) and requires equal.
    /// Each node count is the pin's derivation, one launch at a time:
    ///
    /// PIN(2026-09-27): the captured decode step's node count, derived before
    /// the chain was built: the embedding row; each layer's two mixes, three
    /// launches each (the grouped norm with the down projection, the up, the
    /// gated mean — the combine folded into the next mix); a delta layer's
    /// 7 mixer launches (q·k·v, z, β·α, the conv, the delta step, the gated
    /// norm, the output projection) and a selecting layer's 14 (q, k, v, the
    /// indexer key's projection, its append and the pool, the indexer query,
    /// the selection's two, the q/k norm, turn and append, the selected
    /// flash's two, the out gate, the output projection); each block's 9 (the
    /// router, the handoff, the go, the shared expert's four, the wait, the
    /// gated sum); the PLE site's 5 on layer 1 (the combine, key and value,
    /// gate, conv); the head's 5 (its mix's three, the q8_0 gemv, the argmax):
    /// 1 + 36·22 + 12·29 + 5 + 5.
    /// PIN(2026-10-30): the selected flash's merge writes under the out gate,
    /// so a selecting layer's mixer is 13 launches: 1 + 36·22 + 12·28 + 5 + 5.
    /// PIN(2026-11-01): the step's PLE rows arrive at its PLE site after its
    /// launch, as a verify's do: the wait on the host's flag and the rows'
    /// copy, two nodes more: 1139 + 2.
    /// PIN(2026-12-23): a delta layer's conv and delta step are one launch in
    /// the step (`linear::conv_step`), a verify's still two: 1141 − 36.
    /// PIN(2026-12-30): a selecting layer's five input sites are one launch in
    /// the step (`site::join_fits`: q, k and v of Q8_0 and the indexer's key
    /// and query of BF16, all over rows of 2,560 values, a multiple of 256), a
    /// verify's still five: 1105 − 12·4. The other one-launch forms
    /// (`Shape::folds`) ask for streams of 2,048 values or experts of 512; the
    /// file's are 2,560 and 640, so it has none of them.
    const REAL_N_LAYER: usize = 48;
    const REAL_PLE_LAYER: usize = 1;
    const REAL_N_QSA: usize = 12;
    const REAL_N_GDN: usize = 36;
    const REAL_NODES_DECODE: usize = 1057;

    /// PIN(2026-09-27): each layer's go and wait.
    const REAL_MEMOPS: usize = 2 * REAL_N_LAYER;

    /// PIN(2026-09-28): the captured verify's node count at 2, 3 and 4 rows,
    /// derived before the chain was built: the step's [`REAL_NODES_DECODE`],
    /// plus at more than one row each delta layer's two token-major copies (β
    /// and α out of the joined projection) and each selecting layer's one (the
    /// indexer queries); the handoff (one launch writing every row's image),
    /// the go, the wait and the head (its mix's three, one q8_0 gemv over
    /// every row, one argmax) are one each whatever the rows:
    /// 1151 + 36·2 + 12·1.
    /// PIN(2026-10-22): the site writes every dense projection token-major, so
    /// no copy is left: at more than one row each delta layer adds one launch
    /// (the joined β·α projection as β's rows and α's rows) and a selecting
    /// layer none: 1151 + 36·1.
    /// PIN(2026-10-27): the verify's PLE rows arrive at its PLE site after
    /// its launch: the wait on the host's flag and the rows' copy, two nodes
    /// more: 1151 + 36·1 + 2.
    /// PIN(2026-10-30): the step's 1139 (the gated merge): 1139 + 36·1 + 2.
    /// PIN(2026-10-31): the joined β·α projection is one launch at every
    /// row count, so a delta layer adds none: 1139 + 2.
    /// PIN(2026-11-01): the step's [`REAL_NODES_DECODE`] carries the
    /// arrival: 1141.
    /// PIN(2026-12-23): unmoved: the step's joined conv and delta step is its
    /// own, a verify runs the two.
    /// PIN(2026-12-31): the indexer's key and query (BF16 over rows of 2,560
    /// values) are one launch at every row count (`site::join_wide_fits`), one
    /// less a selecting layer: 1141 − 12. The step's [`REAL_NODES_DECODE`] is
    /// unmoved: its five joined sites hold the two.
    const REAL_NODES_VERIFY: usize = 1129;

    /// PIN(2026-11-01): the nodes one more busy slot adds to a captured pass
    /// of several slots' rows: the launches bound to one sequence that run
    /// once a sequence — the embedding row and the PLE site's conv on layer
    /// 1 — and the copy of a parked slot's rows into its own: 1 + 1 + 1.
    /// Each delta layer's conv and delta step and each selecting layer's 8
    /// (the indexer key's projection, its append and the pool, the
    /// selection's two, the q/k norm, turn and append, the selected flash's
    /// two) run once over every slot's rows (171 before, 1 + 1 + 36·2 + 12·8
    /// + 1).
    const REAL_NODES_SLOT: usize = 3;

    /// PIN(2026-09-29): the layers the gate card's card plan puts routed
    /// experts on, derived before the leg was built: the 48 less the five
    /// whose routed stacks the card experts do not read (`place::host_only`:
    /// layer 2's q5_K stacks, the q8_0 downs of 640-value rows of layers 4,
    /// 30, 46 and 47), each of the 43 holding over a hundred experts on the
    /// 3090 at this cache (the card rule's plans, `qwen4exp_meta`'s
    /// `CARD_PLANS`: 105/104 at 4,096 positions and a ubatch of 4,096, the
    /// ubatch walk's card route in the budget).
    /// PIN(2026-10-01): all 48: the card experts read layer 2's q5_K gate and
    /// up and the q8_0 downs (`kq_gate_up_act_q5k`, `q8_0_gemv_sel32`), so
    /// `place::host_only` is empty and every layer holds its prefix (93/92 on
    /// the 3090 at 4,096 positions and a ubatch of 4,096, `CARD_PLANS`).
    const REAL_CARD_LAYERS: usize = 48;

    /// PIN(2026-09-29): the captured step's and verify's node counts under
    /// the card plan, derived before the leg was built: each card layer's
    /// shadow adds the leg's five launches (the normed rows' q8_1, the
    /// gate·up, the q8_1 of the card slots' columns, the down, the card sum),
    /// and its back combines the card sum in the gated sum's launch:
    /// 1151 + 5·43 and 1235 + 5·43.
    /// PIN(2026-10-01): over the 48 card layers, the same five launches on
    /// each whatever its types: 1151 + 5·48 and 1235 + 5·48.
    /// PIN(2026-10-22): the verify's [`REAL_NODES_VERIFY`]: 1187 + 5·48.
    /// PIN(2026-10-27): the verify's [`REAL_NODES_VERIFY`]: 1189 + 5·48.
    /// PIN(2026-10-30): the gated merge: 1139 + 5·48 and 1177 + 5·48.
    /// PIN(2026-10-31): the verify's [`REAL_NODES_VERIFY`]: 1141 + 5·48.
    /// PIN(2026-11-01): the step's [`REAL_NODES_DECODE`]: 1141 + 5·48.
    /// PIN(2026-12-23): the step's [`REAL_NODES_DECODE`]: 1105 + 5·48.
    /// PIN(2026-12-30): the step's [`REAL_NODES_DECODE`]: 1057 + 5·48.
    const REAL_NODES_DECODE_CARD: usize = 1297;
    /// PIN(2026-12-31): the verify's [`REAL_NODES_VERIFY`]: 1129 + 5·48.
    const REAL_NODES_VERIFY_CARD: usize = 1369;

    // PIN(2026-10-11): the split prompt walk moves none of the counts
    // above: it orders the eager ubatch walk's parts (`GROUP_WALK_ORDER`), and
    // the captured decode and verify run no ubatch. No gate counts the
    // eager walk's launches; a second unit adds, per layer, the parts'
    // launches that do not run by `ROUTE_ROWS` (the router, the card
    // route and the select runs split the same rows into the same runs at
    // 4,096 positions): a delta layer's 32 kernels (the attention mix 8,
    // the mixer 10, the feed-forward mix 8, the shared expert 5, the gated
    // sum 1) and 4 stream copies (the download's x, ids and weights, the
    // upload's sum); a selecting layer's 35 (its mixer 13) and 4, one more
    // for a unit with dense rows (the prefill flash); layer 1's PLE site 6
    // more, layer 0's embedding 1 more; and on a card route its plan gave
    // the run of a whole unit (`place::card_route_run`), one more run of
    // the route's launches on a layer with card experts.

    /// The gate's one reading of what the run is made from: the model file
    /// (`ref_model_path`, a whole fixture under the fixture tier), the host
    /// load config and the plan's levers (the budget the header records in
    /// the fixture tier, [`tier::plan_levers`]), and the layer kinds the
    /// header names. Set once, first thing in `run`, before any load.
    struct Cfg {
        path: std::path::PathBuf,
        host: HostCfg,
        plan_levers: PlanLevers,
        shape: Shape,
        narrow: Narrow,
        ple: PleSite,
        n_expert: usize,
    }

    static CFG: std::sync::OnceLock<Cfg> = std::sync::OnceLock::new();

    fn cfg() -> &'static Cfg {
        CFG.get().expect("init runs before any clause")
    }

    /// The layer kinds the header names ([`q38_fixture::Shape`]): never read off the
    /// loaded body, which the structure clause holds against them.
    fn shape() -> &'static Shape {
        &cfg().shape
    }

    fn n_layer() -> usize {
        shape().n_layer
    }

    fn n_qsa() -> usize {
        shape().n_qsa()
    }

    fn n_gdn() -> usize {
        shape().n_gdn()
    }

    fn nodes_decode() -> usize {
        shape().nodes_decode()
    }

    fn memops() -> usize {
        shape().memops()
    }

    /// The layers `plan` puts every routed expert of on the card: the
    /// gate's load (no residency machine, no route trace) runs them without
    /// the host leg ([`Shape::memops_card`]).
    fn hostless_layers(plan: &PlanFacts) -> Vec<usize> {
        let whole = |&(_, &n): &(usize, &u64)| n == cfg().n_expert as u64;
        plan.n_l
            .iter()
            .enumerate()
            .filter(whole)
            .map(|(l, _)| l)
            .collect()
    }

    /// How many ([`hostless_layers`]).
    fn hostless(plan: &PlanFacts) -> usize {
        hostless_layers(plan).len()
    }

    /// The launches the layers without the host leg go without: the card sum
    /// (PIN(2026-10-29): it is the shared add's launch), and where the down's
    /// format has the form the shared add as well (PIN(2026-12-23): the down
    /// runs both, `kquant::down_join`).
    fn hostless_saves(plan: &PlanFacts) -> usize {
        let layers = hostless_layers(plan);
        layers.len() + shape().folded_downs(&layers)
    }

    /// [`Shape::nodes_verify`] on `m`'s device, at two to four rows.
    fn nodes_verify(m: &Qwen38Model) -> usize {
        shape().nodes_verify() + shape().by_name_copies(2, m.gpu().beside())
    }

    /// The PLE site's layer: the band of the PLE ring is the error model's
    /// at the layer that writes it.
    fn ple_layer() -> Result<usize, GateError> {
        shape()
            .ple_layer
            .ok_or_else(|| "the header lists no PLE site (ple.layers)".into())
    }

    /// The model file this gate runs on, opened as a split of architecture
    /// `qwen4exp`.
    fn open_split() -> Result<Split, GateError> {
        crate::qwen38_open::open_split(&cfg().path)
    }

    /// Read the file's header once: the path the tier names, the levers, the
    /// plan's budget and the layer kinds; print each derived value beside
    /// the real file's literal it replaced ([`witnesses`]).
    fn init() -> Result<bool, GateError> {
        let levers = bloomery_levers::at_main(&[
            CARD_BUDGET,
            bloomery_gpu::arch::qwen3moe::ubatch::UBATCH_ENV,
        ])?;
        let path = ref_model_path()?;
        let file = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = PlanInputs::describe(&file)?;
        let shape = crate::q38_arch::shape_of(&inputs.spec, &file)?;
        let narrow = Narrow::of(&shape, &file);
        let ple = PleSite::of(&shape, &file)?;
        // The load reserves its stores' page rounding out of the card budget
        // (`Open38::plan`); the header's budget was planned without it.
        let page = bloomery_gpu_gates::generate::stage_page(card()?)?;
        let rounding =
            inputs.room_padding(CTX as u64, 1, false, page, bloomery_levers::KvHost::Off)?;
        let plan_levers = tier::plan_levers(&file, &levers, rounding)?;
        let n_expert = inputs.spec.routed().map_or(0, |m| m.experts as usize);
        let cfg = Cfg {
            path,
            host: levers.host(),
            plan_levers,
            shape,
            narrow,
            ple,
            n_expert,
        };
        if CFG.set(cfg).is_err() {
            return Err("the gate's configuration was read twice".into());
        }
        witnesses()
    }

    /// The move proof: each value the header gives, beside the literal the
    /// real file's gate carried. In the real tier they are equal; the
    /// fixture tier prints the fixture's own.
    fn witnesses() -> Result<bool, GateError> {
        let s = shape();
        let model = cfg().path.to_string_lossy().into_owned();
        let mut ok = tier::witness("model file", model, MODEL.to_string());
        ok &= tier::witness("N_LAYER", s.n_layer, REAL_N_LAYER);
        ok &= tier::witness("PLE_LAYER", s.ple_layer.unwrap_or(0), REAL_PLE_LAYER);
        ok &= tier::witness("N_QSA", s.n_qsa(), REAL_N_QSA);
        ok &= tier::witness("N_GDN", s.n_gdn(), REAL_N_GDN);
        ok &= tier::witness("NODES_DECODE", s.nodes_decode(), REAL_NODES_DECODE);
        ok &= tier::witness("MEMOPS", s.memops(), REAL_MEMOPS);
        ok &= tier::witness("NODES_VERIFY", s.nodes_verify(), REAL_NODES_VERIFY);
        ok &= tier::witness("NODES_SLOT", s.nodes_slot(), REAL_NODES_SLOT);
        ok &= tier::witness("IMAGE_TOKEN", s.image_token.unwrap_or(0), REAL_IMAGE_TOKEN);
        ok &= tier::witness(
            "plan levers' card budget",
            cfg().plan_levers.card_budget_bytes.clone(),
            PlanLevers::default().card_budget_bytes,
        );
        ok &= tier::witness_card(&card()?);
        Ok(ok)
    }

    /// The move proof of the card plan's counts, printed when the card plan
    /// is loaded: the card layers the plan holds routed experts on, and the
    /// node counts under them.
    fn card_witnesses(card_layers: usize) -> bool {
        let s = shape();
        let mut ok = tier::witness("CARD_LAYERS", card_layers, REAL_CARD_LAYERS);
        ok &= tier::witness(
            "NODES_DECODE_CARD",
            s.nodes_decode_card(card_layers),
            REAL_NODES_DECODE_CARD,
        );
        ok &= tier::witness(
            "NODES_VERIFY_CARD",
            s.nodes_verify_card(card_layers),
            REAL_NODES_VERIFY_CARD,
        );
        ok
    }

    /// Lanes of a delta layer's state: one, a verify's rows recorded beside
    /// it.
    const LANES: usize = 1;

    /// A verify's rows at most, which a delta layer's record holds
    /// (`runtime::stores::DELTA_VERIFY_ROWS`).
    const ROWS: usize = 4;
    const _: () = assert!(ROWS == runtime::stores::DELTA_VERIFY_ROWS);

    /// Rows of the conv ring and of the PLE ring: the reach of the conv and
    /// a pass.
    const CONV_RING: usize = CONV - 1 + PASS_ROWS;
    const PLE_RING: usize = (PLE_TAPS - 1) * PLE_DILATION + PASS_ROWS;
    const KEY_RING: usize = POOL - 1 + PASS_ROWS;
    // The windows are derived from these copies: they are the engine's.
    const _: () = assert!(
        CONV_RING == bloomery_gpu::linear::RING_ROWS
            && PLE_RING == bloomery_gpu::ple::RING_ROWS
            && KEY_RING == bloomery_gpu::qsa::RING_ROWS
            && PASS_ROWS == bloomery_gpu::linear::PASS_ROWS
            && POOL == bloomery_gpu::qsa::POOL
    );

    /// Positions of the verify's prefix: the verify starts at position 2,
    /// so its row 1 (position 3, count 4) completes pool 0.
    const PREFIX: usize = 2;

    /// Positions of the deep verify's prefix: its rows (counts 2,053 to
    /// 2,056) select, each seeing more complete pools than the 512 a select
    /// keeps, and its row 3 completes pool 513; kept to [`DEEP_KEPT`] rows,
    /// the step after (count 2,055) selects among pools 0 to 512 only, and
    /// the step after that (count 2,056) completes pool 513 again before its
    /// select reads it.
    const DEEP: usize = 2052;
    const DEEP_KEPT: usize = 2;

    /// The resident bonus of the clauses that set one, on a router's logits: an expert on the card
    /// is picked over one off it whose logit leads by less.
    const BONUS: f32 = 1.0;

    /// An f16 NaN: the deep verify's pooled rows past the count after its
    /// commit, so a select that scores one raises `pool_select` by name.
    const POOL_POISON: u16 = 0x7e00;

    /// The selecting layers the description names: every fourth on the real
    /// file, every second on the fixture.
    fn qsa_layers() -> Vec<usize> {
        shape().qsa.clone()
    }

    /// The stores' bytes at [`CTX`] rows, derived from the header: each
    /// delta layer's state, 48 heads of 128 × 128 f32, and conv ring,
    /// `CONV − 1 + PASS_ROWS` rows of the conv's `2·16·128 + 48·128`
    /// channels in f32; each selecting layer's K and V rows, `2 · 2 · 256`
    /// f16 a position, its pooled key, 128 f16 a pool of 4 (the last pool
    /// counted whole), and its raw indexer key ring, `POOL − 1 + PASS_ROWS`
    /// rows of 128 f16 whatever the context; the
    /// PLE ring, `(taps − 1)·dilation + PASS_ROWS` rows of the four streams
    /// in f32. PIN(2026-09-28): a delta layer's state is [`LANES`] lanes, a
    /// verify's rows each keeping its own, with a u32 stamp a lane.
    /// PIN(2026-10-24): a delta layer keeps a carry beside them, four words
    /// and 15 rows of the `16 + 48` key and value heads of 128 and a β and a
    /// decay a value head, in f32.
    /// PIN(2026-10-30): a delta layer's state is [`LANES`] lane with its
    /// stamp, and a verify's [`ROWS`] rows go into a record beside it, a key,
    /// an update and a decay word of 128 f32 each a row and value head.
    /// PIN(2026-10-30): the carry holds 16 rows, a chunk, where it held 15: a
    /// prompt's closing call keeps the chunk its last id completes
    /// (`runtime::stores::DELTA_CARRY_ROWS`).
    fn store_bytes() -> usize {
        let conv_ch = 2 * K_HEADS * HEAD_V + V_HEADS * HEAD_V;
        let carry = (4 + 16 * ((K_HEADS + V_HEADS) * HEAD_V + 2 * V_HEADS)) * 4;
        let record = ROWS * V_HEADS * 3 * HEAD_V * 4;
        let rec =
            LANES * (V_HEADS * HEAD_V * HEAD_V * 4 + 4) + record + CONV_RING * conv_ch * 4 + carry;
        let sel =
            CTX * 2 * N_KV * HEAD * 2 + CTX.div_ceil(POOL) * IDX_DIM * 2 + KEY_RING * IDX_DIM * 2;
        let ple = ((PLE_TAPS - 1) * PLE_DILATION + PASS_ROWS) * STREAMS * HIDDEN * 4;
        n_gdn() * rec + n_qsa() * sel + ple
    }

    /// The set this tier reads `name`'s ids from ([`tier::input_set`]): `name` of [`IK`] in the
    /// real tier, its mirror on the fixture ([`fixture::mirror`]) in the fixture tier.
    fn input_set(name: &str) -> Result<tier::InputSet<'_>, GateError> {
        tier::input_set(
            &format!("the ids of {name}"),
            (name, &IK),
            fixture::mirror(name),
        )
    }

    /// [`input_set`]'s manifest, and the set's name as the lines print it.
    fn input_manifest(name: &str) -> Result<(RefManifest, &str), GateError> {
        let set = input_set(name)?;
        let man = RefManifest::open(&set.path, set.family)?;
        refset::arch::qwen4exp::check_inputs(&man, set.name)?;
        Ok((man, set.name))
    }

    /// Whether our last argmax `top` is ik's `result_output` argmax, and
    /// ik's as the line prints it: an oracle clause, which the fixture tier
    /// leaves to the real one (true, and `not compared`).
    fn ik_argmax(
        man: &RefManifest,
        vocab: usize,
        clause: &str,
        top: u32,
    ) -> Result<(bool, String), GateError> {
        if !tier::run_clause(&format!("{clause} against ik's"), Tag::Oracle)? {
            return Ok((true, "not compared in this tier".to_string()));
        }
        let ik_top = argmax(&ik_last(man, vocab)?);
        Ok((top == ik_top, ik_top.to_string()))
    }

    /// The card a plan is made on: the real tier's the gate runner's
    /// (the 3090's bytes on the card in view), the fixture tier's `a`
    /// (`tier::card`).
    fn card() -> Result<model::placement::workstation::CardSpec, GateError> {
        tier::card(crate::gate_card::card)
    }

    /// The model placed on the gate card by its plan, the routed experts
    /// where `experts` says under the placement's levers ([`Cfg`]).
    fn open(experts: Experts) -> Result<Qwen38Model, GateError> {
        open_slots(experts, 1)
    }

    /// [`open`] for a load that serves `slots` resident sequences
    /// ([`Body38::open_placed_slots`]): the plan counts them
    /// ([`PlanInputs::plan_with_slots`]).
    fn open_slots(experts: Experts, slots: usize) -> Result<Qwen38Model, GateError> {
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        Ok(open_at(experts, slots, ub, None, (KvQ8::F16, KvHost::Off))?.model)
    }

    /// [`open_slots`] at a ubatch of `ub`, the host's room the reading's or
    /// `room` given ([`PlanInputs::room`]), the K/V planes in `kv` and backed
    /// where `kv.1` says (`BLOOMERY_KV_HOST`); with the plan's facts, which the
    /// plan line prints and the structure clause holds the body to (each
    /// layer's card experts are the plan's own, read before the body is
    /// built), among them the tier the plan reads the PLE table from.
    fn open_at(
        experts: Experts,
        slots: usize,
        ub: usize,
        room: Option<u64>,
        kv: (KvQ8, KvHost),
    ) -> Result<Opened38, GateError> {
        let (kv, kv_host) = kv;
        open_ctx(
            experts,
            slots,
            CTX,
            ub,
            room,
            (kv, kv_host),
            Planned38::open,
        )
    }

    /// [`open_at`] at a slot context of `ctx` rows, loaded by `load`: [`Planned38::open`], or
    /// [`Planned38::open_dflash2`] for a verify of a DFlash 2 window's rows.
    fn open_ctx(
        experts: Experts,
        slots: usize,
        ctx: usize,
        ub: usize,
        room: Option<u64>,
        kv: (KvQ8, KvHost),
        load: fn(Planned38<'static>) -> Result<Opened38, GateError>,
    ) -> Result<Opened38, GateError> {
        let (kv, kv_host) = kv;
        let file = open_split()?;
        let t = Instant::now();
        let card = card()?;
        let planned = Open38 {
            card,
            ctx,
            ub,
            experts,
            slots,
            plan_levers: &cfg().plan_levers,
            host: cfg().host,
            room,
            residency: Residency::Off,
            kv,
            kv_host,
            mtp: None,
        }
        .plan(file)?;
        let p = planned.facts();
        println!(
            "plan card={} experts={experts:?} slots={slots} ctx_max={} ubatch={ub} host_experts={} \
             card_experts={} card_bytes={} card_layers={} ple={} room={} read={} row_reserve={} \
             card_budget={}",
            card.name,
            p.ctx_max,
            p.host_experts,
            p.card_experts,
            p.card_bytes,
            p.card_layers,
            tier_word(p.ple_tier),
            p.room.0,
            p.room.1.word(),
            p.row_reserve_bytes,
            cfg().plan_levers.card_budget_bytes
        );
        let mut o = load(planned)?;
        // Every clause walks its ubatches as one unit, the split walk's own
        // clauses ([`gemm_split`]) aside, which set it and set it back.
        o.model
            .body_parts("open_at")?
            .2
            .set_split_walk(SplitWalk::Off)?;
        println!(
            "load resident_bytes={} ctx={ctx} layers={} in {:.1} s (runtime value)",
            o.model.resident_bytes(),
            o.model.layers().len(),
            t.elapsed().as_secs_f64()
        );
        Ok(o)
    }

    /// A plan's PLE tier as the plan line prints it.
    fn tier_word(tier: Option<Device>) -> &'static str {
        match tier {
            Some(Device::Host) => "host",
            Some(Device::Nvme) => "nvme",
            Some(Device::Card(_)) => "card",
            Some(Device::Unused) => "unused",
            None => "none",
        }
    }

    // ------------------------------------------------------ (s) structure

    fn structure(m: &mut Qwen38Model, want_nodes: usize) -> Result<bool, GateError> {
        let nodes = m.capture_step()?;
        let body = m.body("structure")?;
        let kinds = body.kinds();
        let qsa: Vec<usize> = (0..kinds.len())
            .filter(|&l| kinds[l] == LayerKind38::Qsa)
            .collect();
        let (stores, want_stores) = (body.store_bytes(), store_bytes());
        let mut ok = kinds.len() == n_layer() && qsa == qsa_layers() && stores == want_stores;
        println!(
            "structure layers={} selecting at {qsa:?}; store bytes {stores} (want {want_stores}, \
             derived) {}",
            kinds.len(),
            verdict(ok)
        );
        let (counted, memops_counted, copies_counted) = body.step_launches();
        let kernel = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL;
        let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
        let memcpy = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY;
        let list = m.step_graph_nodes()?;
        let ([k, b, c], other) = count_kinds(&list, [kernel, memop, memcpy]);
        let arrivals = shape().arrivals();
        let want_memops = memops() + arrivals;
        let pass = nodes == want_nodes
            && counted == want_nodes
            && memops_counted == want_memops
            && copies_counted == arrivals
            && b == want_memops
            && c == arrivals
            && k == want_nodes - want_memops - arrivals
            && other == 0;
        println!(
            "structure decode graph_nodes={nodes} (want {want_nodes}; the program counts \
             {counted}, {memops_counted} of them batch_mem_op, {copies_counted} memcpy) kernel={k} \
             batch_mem_op={b} (want {want_memops}) memcpy={c} (want {arrivals}: the PLE rows' \
             copy) other={other} {}",
            verdict(pass)
        );
        ok &= pass;
        ok &= cfg()
            .ple
            .holds("step", m, (&list, &m.step_graph_waits()?))?;
        Ok(ok)
    }

    // ------------------------------------------ (p) one program, (c) free

    /// What a run of tokens left: each position's argmax and logits (only
    /// the last of each for a pass), with the taps armed each position's
    /// layer outputs and route, and every store with the PLE ring.
    struct Run {
        tokens: Vec<u32>,
        logits: Vec<Vec<f32>>,
        taps: Vec<Vec<f32>>,
        routes: Vec<Vec<RouteTap>>,
        stores: Vec<Store38Host>,
        ple_ring: Vec<f32>,
    }

    impl Run {
        /// A run that holds nothing.
        fn empty() -> Run {
            Run {
                tokens: Vec::new(),
                logits: Vec::new(),
                taps: Vec::new(),
                routes: Vec::new(),
                stores: Vec::new(),
                ple_ring: Vec::new(),
            }
        }
    }

    /// Arm or disarm the layer and route taps.
    fn set_taps(m: &mut Qwen38Model, on: bool) -> Result<(), GateError> {
        m.set_layer_taps(on)?;
        Ok(())
    }

    /// [`store_bytes`] on a q8_0 cache: each selecting layer's K and V at
    /// 17/16 B a value (`2 · 2 · 256` values a position) in place of f16's 2.
    fn store_bytes_q8() -> usize {
        let kv = |bytes_x16: usize| CTX * 2 * N_KV * HEAD * bytes_x16 / 16;
        store_bytes() - n_qsa() * (kv(32) - kv(17))
    }

    /// (kv): the model loaded with a q8_0 cache (module doc).
    /// The `kvhost` clause's prompt: ids of the qwen4exp prose corpus as one
    /// ubatch call, growing every selecting store past its first pages.
    const KV_HOST_PROMPT: usize = 512;
    /// The `kvhost` clause's greedy steps after the prompt.
    const KV_HOST_STEPS: usize = 16;

    /// What one `kvhost` arm read: the prompt's last logits row, every id,
    /// and the selecting stores' K/V planes' (card, host) bytes at the end.
    type KvHostRun = (Vec<f32>, Vec<u32>, (usize, usize));

    /// One arm of the `kvhost` clause: the load under `kv_host` (the plan's
    /// levers `levers`), the prompt call of `ids` and [`KV_HOST_STEPS`]
    /// greedy steps — the prompt's last logits row and every step's id — and
    /// the selecting stores' K/V planes' card and host bytes at the end.
    fn kv_host_arm(
        levers: &PlanLevers,
        kv_host: KvHost,
        ids: &[u32],
    ) -> Result<KvHostRun, GateError> {
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        let mut m = Open38 {
            card: card()?,
            ctx: CTX,
            ub,
            experts: Experts::Host,
            slots: 1,
            plan_levers: levers,
            host: cfg().host,
            room: None,
            residency: Residency::Off,
            kv: KvQ8::F16,
            kv_host,
            mtp: None,
        }
        .plan(open_split()?)?
        .open()?
        .model;
        m.set_mode(StepMode::Graph);
        m.body_parts("kv_host_arm")?
            .2
            .set_split_walk(SplitWalk::Off)?;
        let mut next = m.prompt38(ids, Prompt38::Gemm)?;
        let logits = m.logits()?;
        let mut tokens = vec![next];
        for _ in 0..KV_HOST_STEPS {
            next = m.step(&[next])?;
            tokens.push(next);
        }
        let room = m.body("kv_host_arm")?.kv_planes_room();
        Ok((logits, tokens, room))
    }

    /// `BLOOMERY_KV_HOST=all`: the same load with its selecting stores' K/V
    /// planes backed on the host is the card-backed one bit for bit — the
    /// prompt's last logits row and every greedy step's id — and the planes
    /// hold no card bytes and host bytes, the pages reading through the same
    /// pointer whatever backs them.
    fn kv_host() -> Result<bool, GateError> {
        let ids = prose_ids("qwen4exp", KV_HOST_PROMPT)?;
        let off = kv_host_arm(&cfg().plan_levers, KvHost::Off, &ids)?;
        let all_levers = PlanLevers {
            kv_host: KvHost::All,
            ..cfg().plan_levers.clone()
        };
        let (logits, tokens, room) = kv_host_arm(&all_levers, KvHost::All, &ids)?;
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (logits_ok, ids_ok) = (bits(&logits) == bits(&off.0), tokens == off.1);
        let room_ok = room.0 == 0 && room.1 > 0;
        println!(
            "kvhost: {KV_HOST_PROMPT} ids and {KV_HOST_STEPS} greedy steps, the planes on the \
             host: the prompt's logits row and every id the card-backed load's ({logits_ok}, \
             {ids_ok}), the planes' card bytes {} and host bytes {} (0 and > 0: {room_ok}): {}",
            room.0,
            room.1,
            verdict(logits_ok && ids_ok && room_ok)
        );
        Ok(logits_ok && ids_ok && room_ok)
    }

    /// The end of the `kvstage` clause's first call, which the cut goes back to (a slot of [`CTX`]
    /// keeps two checkpoints, its first and its last): the rows of each plane buffer to here lie
    /// on its first page, and those of the second call go on to its other.
    const STAGE_CUT: usize = 1_000;
    /// The first position whose rows lie on a plane buffer's other page, a second head's.
    const STAGE_SIDE: usize = 1_024;
    /// The `kvstage` clause's prompt calls ([`stage_calls`]).
    const STAGE_CALLS: usize = 6;

    /// Where a `kvstage` arm's planes lie, and whether the card has room for their copy.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum StageArm {
        Card,
        Host,
        /// The card held down to what slot 0's first call takes of it and half the copy past its
        /// margin: the second call finds the room under the copy's bytes and sends the first's
        /// pages to the host for it, so a key head's rows cross from the host to the card.
        Both,
        /// The planes on the host, the card held down to half the copy past its margin until the
        /// reset.
        HostNoRoom,
        /// The card held down to slot 0's planes and half the copy past its margin: slot 0 holds
        /// the room, slot 1's planes lie on the host past that half.
        OtherSlot,
        /// The card held down to slot 0's planes, the copy and half of it past its margin: slot 1's
        /// call takes the copy, and slot 0 never reads one.
        Beside,
    }

    impl StageArm {
        fn word(self) -> KvHost {
            match self {
                StageArm::Card => KvHost::Off,
                StageArm::Host | StageArm::HostNoRoom => KvHost::All,
                StageArm::Both | StageArm::OtherSlot | StageArm::Beside => KvHost::Spill,
            }
        }

        /// The bytes past the margin the arm leaves the card, `whole` one layer's planes, four pages,
        /// which the copy takes too. Slot 0's first call takes half of a slot's ([`STAGE_CUT`]).
        ///
        /// Past its first terms an arm's layout holds over a range of pages. Where the copy is to
        /// find no room, any number under the copy's four does. Where it is to be taken, the planes
        /// need one to keep beside it, and with four those of a file of two selecting layers all fit,
        /// and nothing spills. [`hold_card_to`] leaves up to a page more than it is asked, so each
        /// arm asks for two: a page the driver takes after the hold leaves the layout as it is.
        fn room(self, whole: usize) -> Option<usize> {
            let slot = n_qsa() * whole;
            let first = match self {
                StageArm::Card | StageArm::Host => return None,
                StageArm::Both => slot / 2,
                StageArm::HostNoRoom => 0,
                StageArm::OtherSlot => slot,
                StageArm::Beside => slot + whole,
            };
            Some(first + whole / 2)
        }

        /// The card bytes of each slot's planes where the card had `have` bytes of whole pages past
        /// its margin and the pooled keys and nothing but the calls' stores took any: all of them but
        /// the copy's, which the planes never count as theirs.
        fn card(self, whole: usize, have: usize) -> [usize; 2] {
            let slot = n_qsa() * whole;
            match self {
                StageArm::Card => [slot; 2],
                StageArm::Host | StageArm::HostNoRoom => [0; 2],
                StageArm::Both => [have.saturating_sub(whole), 0],
                StageArm::OtherSlot => [slot, have.saturating_sub(slot)],
                StageArm::Beside => [slot, have.saturating_sub(slot + whole)],
            }
        }

        /// What each call of [`stage_calls`] reads host K/V from ([`KvStage38::since`]): slot 1's
        /// is the fourth, and the sixth runs with the card's memory no longer held.
        fn reads(self) -> [Option<&'static str>; STAGE_CALLS] {
            let but = |rest: &'static str, at: usize, word: &'static str| {
                let mut reads = [Some(rest); STAGE_CALLS];
                reads[at] = Some(word);
                reads
            };
            match self {
                StageArm::Card => [None; STAGE_CALLS],
                StageArm::Host => [Some("copied"); STAGE_CALLS],
                StageArm::Both => but("copied", 0, "unused"),
                StageArm::HostNoRoom => but("no-room", 5, "copied"),
                StageArm::OtherSlot => but("unused", 3, "no-room"),
                StageArm::Beside => but("unused", 3, "copied"),
            }
        }

        /// Whether the two slots' planes, their (card, host) bytes, lie where the arm puts them.
        fn placed(self, [zero, one]: [(usize, usize); 2]) -> bool {
            let sides = |(card, host): (usize, usize)| (card > 0, host > 0);
            match self {
                StageArm::Card => (sides(zero), sides(one)) == ((true, false), (true, false)),
                StageArm::Host | StageArm::HostNoRoom => {
                    (sides(zero), sides(one)) == ((false, true), (false, true))
                }
                StageArm::Both => sides(zero) == (true, true) && one.1 > 0,
                StageArm::OtherSlot => sides(zero) == (true, false) && one.1 > 0,
                StageArm::Beside => (sides(zero), sides(one)) == ((true, false), (true, true)),
            }
        }
    }

    /// What one `kvstage` arm read: each call's logits row, as bits, and id; what each read host
    /// K/V from; the two slots' planes' (card, host) bytes, each after its last call before the
    /// cut, and slot 1's after both slots' resets; the copy after slot 0's reset, after the calls
    /// and after a reset of both slots and a call of one id, whose row reads the planes once, its
    /// counts the round's own; the copy's card bytes after a call of two ids, where the arm makes it
    /// ([`short_turn`]).
    struct StageRun {
        calls: Vec<(Vec<u32>, u32)>,
        reads: Vec<Option<&'static str>>,
        planes: [(usize, usize); 2],
        rest: (usize, usize),
        stage: [Option<KvStage38>; 3],
        turn: Option<usize>,
        /// The card's free bytes as the round begins, its memory held as the arm says.
        free: usize,
        /// The bytes of whole pages among them past the margin and the pooled keys' promise, in a
        /// round whose arm holds the card's memory down.
        have: Option<usize>,
        /// The card's free bytes as each call asks for its pages, and the bytes the call took of
        /// them that no store of the model holds: the driver's own, or a leak.
        card: Vec<(usize, i64)>,
    }

    /// Card memory held until about `leave` bytes are free, a page more at most.
    fn hold_card_to(
        gpu: &bloomery_gpu::Gpu,
        leave: usize,
    ) -> Result<Vec<DeviceBuffer<u32>>, GateError> {
        const CHUNK: usize = 1 << 30;
        gpu.settle_frees()?;
        let page = gpu.allocation_granularity()?;
        let mut held = Vec::new();
        loop {
            let over = gpu.mem_info()?.0.saturating_sub(leave) / page * page;
            if over == 0 {
                return Ok(held);
            }
            held.push(DeviceBuffer::zeroed(gpu.stream(), over.min(CHUNK) / 4)?);
        }
    }

    /// The clause's calls on `m`: `ids` to [`STAGE_CUT`], past [`ONSET`] and 400 more on slot 0,
    /// `other` on slot 1, `other` from the cut on slot 0, and `other` on slot 0 after a reset,
    /// before which the card memory in `held` is given back: a copy the card had no room for
    /// finds it then. Every other call's pages are asked for ahead of it, which changes nothing.
    /// After them both slots are reset, and slot 1 runs one id. The slots begin with no page.
    fn stage_calls(
        m: &mut Qwen38Model,
        held: Vec<DeviceBuffer<u32>>,
        ids: &[u32],
        other: &[u32],
    ) -> Result<StageRun, GateError> {
        let free = m.gpu().mem_info()?.0;
        let base = m.body("kvstage")?.kv_stage();
        // The round's own counts: the body's run from its load.
        let stage = |m: &Qwen38Model| -> Result<Option<KvStage38>, GateError> {
            let now = m.body("kvstage")?.kv_stage();
            Ok(now.zip(base).map(|(now, b)| KvStage38 {
                visits: now.visits - b.visits,
                in_place: now.in_place - b.in_place,
                calls: now.calls - b.calls,
                ..now
            }))
        };
        // The card's free bytes once every buffer let go is freed, and a count that stands still
        // while the live slot's stores and the copy alone take pages: each page is counted here
        // when it is no longer free, a pooled key's by the promise it leaves.
        let card_of = |m: &Qwen38Model| -> Result<(usize, i64), GateError> {
            m.gpu().settle_frees()?;
            let free = m.gpu().mem_info()?.0;
            let body = m.body("kvstage")?;
            let copy = body.kv_stage().map_or(0, |s| s.mapped);
            let counted = i64::try_from(free + body.kv_planes_room().0 + copy)?;
            let to_come = i64::try_from(body.held_growth().unwrap_or(0))?;
            Ok((free, counted - to_come))
        };
        let mut calls: Vec<(Vec<u32>, u32)> = Vec::new();
        let mut reads = Vec::new();
        let mut card = Vec::new();
        let mut call = |m: &mut Qwen38Model, ids: &[u32]| -> Result<(usize, usize), GateError> {
            let (free, counted) = card_of(m)?;
            let before = m.body("kvstage")?.kv_stage();
            if calls.len() % 2 == 1 {
                // As the server asks, ahead of the call.
                m.grow_prompt38(Prompt38::Gemm, ids.len())?;
            }
            let id = m.prompt38(ids, Prompt38::Gemm)?;
            calls.push((m.logits()?.iter().map(|v| v.to_bits()).collect(), id));
            card.push((free, counted - card_of(m)?.1));
            let body = m.body("kvstage")?;
            reads.push(body.kv_stage().zip(before).map(|(now, b)| now.since(b)));
            Ok(body.kv_planes_room())
        };
        m.select_slot(0)?;
        call(m, &ids[..STAGE_CUT])?;
        call(m, &ids[STAGE_CUT..2_304])?;
        let zero = call(m, &ids[2_304..2_704])?;
        m.select_slot(1)?;
        let one = call(m, &other[..2_200])?;
        m.select_slot(0)?;
        m.rollback(u32::try_from(STAGE_CUT)?)?;
        call(m, &other[..1_704])?;
        drop(held);
        m.gpu().settle_frees()?;
        m.reset()?;
        let reset = stage(m)?;
        call(m, &other[..2_500])?;
        let after = stage(m)?;
        for slot in [0, 1] {
            m.select_slot(slot)?;
            m.reset()?;
        }
        let rest = m.body("kvstage")?.kv_planes_room();
        let _id = m.prompt38(&other[..1], Prompt38::Gemm)?;
        Ok(StageRun {
            calls,
            reads,
            planes: [zero, one],
            rest,
            stage: [reset, after, stage(m)?],
            turn: None,
            free,
            have: None,
            card,
        })
    }

    /// The copy's card bytes after a call of two ids on slot 1, the card held down to `leave` bytes
    /// past what the pooled keys may still take, `keys` at the load: the call's rows are the last of
    /// each plane buffer's first page, which lie on the card, and the first of the other.
    fn short_turn(
        m: &mut Qwen38Model,
        (leave, keys): (usize, usize),
        ids: &[u32],
    ) -> Result<usize, GateError> {
        // What the slot's own keys have taken of `keys`.
        let taken = |m: &Qwen38Model| -> Result<usize, GateError> {
            Ok(keys - m.body("kvstage")?.held_growth().unwrap_or(0))
        };
        m.select_slot(0)?;
        let zero = taken(m)?;
        m.select_slot(1)?;
        m.reset()?;
        let _id = m.prompt38(&ids[..STAGE_SIDE - 1], Prompt38::Gemm)?;
        let to_come = keys - zero - taken(m)?;
        let _held = hold_card_to(m.gpu(), leave + to_come)?;
        let _id = m.prompt38(&ids[STAGE_SIDE - 1..=STAGE_SIDE], Prompt38::Gemm)?;
        Ok(m.body("kvstage")?.kv_stage().map_or(0, |s| s.mapped))
    }

    /// One arm of the `kvstage` clause: a load of two slots with checkpoints on, planned with no
    /// card budget, which would count the card's room for it, its experts where `experts` says, its
    /// planes and the card's room as `arm` says, and its rounds of calls ([`stage_calls`]): one, or
    /// two where the card's memory is held down. What the driver takes of the card at a load's first
    /// launches, a page here or none there by what the process ran before, is taken by the second.
    fn stage_arm(
        arm: StageArm,
        experts: Experts,
        ids: &[u32],
        other: &[u32],
    ) -> Result<Vec<StageRun>, GateError> {
        let card = card()?;
        let kv_host = arm.word();
        let levers = PlanLevers {
            kv_host,
            ..PlanLevers::default()
        };
        let mut m = Open38 {
            card,
            ctx: CTX,
            ub: bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?,
            experts,
            slots: 2,
            plan_levers: &levers,
            host: cfg().host,
            room: None,
            residency: Residency::Off,
            kv: KvQ8::F16,
            kv_host,
            mtp: None,
        }
        .plan(open_split()?)?
        .open()?
        .model;
        m.add_slots(2)?;
        let body = m.body_parts("kvstage")?.2;
        body.set_split_walk(SplitWalk::Every)?;
        body.set_checkpoints(true);
        let (whole, keys) = (
            body.kv_stage().map_or(0, |s| s.whole),
            body.held_growth().unwrap_or(0),
        );
        let margin = usize::try_from(card.margin())?;
        let Some(room) = arm.room(whole) else {
            return Ok(vec![stage_calls(&mut m, Vec::new(), ids, other)?]);
        };
        let page = bloomery_gpu::host_page(m.gpu().context().ordinal())?;
        let round = |m: &mut Qwen38Model| -> Result<StageRun, GateError> {
            let keep = margin + m.body("kvstage")?.held_growth().unwrap_or(0);
            let held = hold_card_to(m.gpu(), keep + room)?;
            let mut run = stage_calls(m, held, ids, other)?;
            run.have = Some(run.free.saturating_sub(keep) / page * page);
            Ok(run)
        };
        let first = round(&mut m)?;
        for slot in [0, 1] {
            emptied(&mut m, slot)?;
            let body = m.body("kvstage")?;
            let left = (body.kv_planes_room(), body.held_growth().unwrap_or(0));
            if left.0 != (0, 0) || left.1 < keys {
                return Err(format!(
                    "kvstage {arm:?}: slot {slot} given back whole holds {left:?} (want no page of \
                     its planes, and the load's {keys} B of pooled keys to come or more)"
                )
                .into());
            }
        }
        let mut again = round(&mut m)?;
        if arm == StageArm::Both {
            again.turn = Some(short_turn(&mut m, (margin + whole / 4, keys), other)?);
        }
        Ok(vec![first, again])
    }

    /// The `kvgrow` clause's steps a slot, the first over the last row of the planes' first page.
    const GROW_STEPS: u32 = 12;

    /// Card memory held until the card refuses one page more.
    fn hold_every_page(gpu: &bloomery_gpu::Gpu) -> Result<Vec<DeviceBuffer<u32>>, GateError> {
        gpu.settle_frees()?;
        let page = gpu.allocation_granularity()?;
        let mut held = Vec::new();
        let mut chunk = page << 9;
        while chunk >= page {
            match DeviceBuffer::zeroed(gpu.stream(), chunk / 4) {
                Ok(b) => held.push(b),
                Err(_) => chunk /= 2,
            }
        }
        Ok(held)
    }

    /// What one ask of a slot's growth left: the slot refused, whether the model was sound after,
    /// the slot selected and its position.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct GrowAsk {
        refused: Option<usize>,
        sound: bool,
        slot: usize,
        pos: u32,
    }

    /// What one run of the `kvgrow` clause's calls read ([`grow_calls`]).
    struct GrowRun {
        /// Slot 1's next row asked with slot 0's ahead of a round, by a step of its own, and by a
        /// prompt call after a reset.
        asks: Vec<GrowAsk>,
        /// The card bytes of slot 1's planes before and after the reset that follows the step.
        planes: [usize; 2],
        /// Whether slot 0's first step launched the next one ahead.
        ahead: bool,
        /// Each slot's ids and its last logits row, as bits.
        slots: [(Vec<u32>, Vec<u32>); 2],
    }

    /// One ask of [`GrowRun::asks`] that answered `r`.
    fn asked<T>(m: &Qwen38Model, r: Result<T, GpuError>) -> Result<GrowAsk, GateError> {
        let refused = match r {
            Ok(_) => None,
            Err(GpuError::SlotRoom { slot, .. }) => Some(slot),
            Err(e) => return Err(e.into()),
        };
        Ok(GrowAsk {
            refused,
            sound: m.poisoned().is_none(),
            slot: m.selected(),
            pos: m.pos(),
        })
    }

    /// The clause's calls on `m`, two slots: slot 0's prompt to the last row of its planes' first
    /// page and slot 1's over that row, the asks ([`GrowRun::asks`]), [`GROW_STEPS`] steps of slot
    /// 0, and slot 1's prompt and steps after a reset. With `full` the card's memory is held from
    /// the prompts to slot 0's last step, and slot 1 asks for itself behind slot 0's first step,
    /// which finds the card as the round did; without it before, so no slot is selected over a
    /// step launched ahead.
    fn grow_calls(
        m: &mut Qwen38Model,
        ids: &[u32],
        other: &[u32],
        full: bool,
    ) -> Result<GrowRun, GateError> {
        // The steps from `feed` until the model stands at `end`, every launched one read.
        let steps = |m: &mut Qwen38Model, mut feed: u32, end: u32| {
            let mut ids = Vec::new();
            loop {
                let (id, ahead) = m.step_ahead(feed, end)?;
                ids.push(id);
                feed = id;
                if !ahead.launched && m.pos() >= end {
                    let row: Vec<u32> = m.logits()?.iter().map(|v| v.to_bits()).collect();
                    return Ok::<_, GateError>((ids, row));
                }
            }
        };
        let (edge, over) = (&ids[..STAGE_SIDE - 1], &other[..STAGE_SIDE]);
        let mut fed = [0u32; 2];
        for (slot, prompt) in [(0, edge), (1, over)] {
            m.select_slot(slot)?;
            // A reset keeps the pages its sequence reached: one id between two resets leaves the
            // first row's.
            m.reset()?;
            let _id = m.prompt38(&prompt[..1], Prompt38::Gemm)?;
            m.reset()?;
            fed[slot] = m.prompt38(prompt, Prompt38::Gemm)?;
        }
        m.select_slot(0)?;
        let end = m.pos() + GROW_STEPS;
        let held = match full {
            true => hold_every_page(m.gpu())?,
            false => Vec::new(),
        };
        let round = m.grow_slots(&[(0, 1), (1, 1)]);
        let mut asks = vec![asked(m, round)?];
        let mut alone = |m: &mut Qwen38Model| -> Result<[usize; 2], GateError> {
            m.select_slot(1)?;
            let before = m.body("kvgrow")?.kv_planes_room().0;
            let step = m.step(&[fed[1]]);
            asks.push(asked(m, step)?);
            m.reset()?;
            let after = m.body("kvgrow")?.kv_planes_room().0;
            let prompt = m.prompt38(&other[..2 * STAGE_SIDE + 1], Prompt38::Gemm);
            asks.push(asked(m, prompt)?);
            m.reset()?;
            m.select_slot(0)?;
            Ok([before, after])
        };
        let (planes, ahead, zero) = if full {
            let (first, ahead) = m.step_ahead(fed[0], end)?;
            let planes = alone(m)?;
            let (rest, row) = steps(m, first, end)?;
            let ids = std::iter::once(first).chain(rest).collect();
            (planes, ahead.launched, (ids, row))
        } else {
            let planes = alone(m)?;
            let (first, ahead) = m.step_ahead(fed[0], end)?;
            let (rest, row) = steps(m, first, end)?;
            let ids = std::iter::once(first).chain(rest).collect();
            (planes, ahead.launched, (ids, row))
        };
        drop(held);
        m.gpu().settle_frees()?;
        m.select_slot(1)?;
        m.reset()?;
        let first = m.prompt38(over, Prompt38::Gemm)?;
        let end = m.pos() + GROW_STEPS;
        let one = steps(m, first, end)?;
        Ok(GrowRun {
            asks,
            planes,
            ahead,
            slots: [zero, one],
        })
    }

    /// (kvg): a slot the card has no page for (module doc). An integrated card's memory is the
    /// host's, which the clause does not hold, so it does not run there. Mutants: `GpuModel::grow`
    /// handing the rooms' `NoRoom` on as it is; `grow_slots` leaving the refused slot selected; a
    /// step ahead that fails on the page its next row lacks; `KvGiveback::keeps` keeping what the
    /// refused sequence reached.
    fn kv_grow() -> Result<bool, GateError> {
        if card()?.integrated {
            println!("kvgrow: not run, the card's memory is the host's");
            return Ok(true);
        }
        let ids = prose_ids("qwen4exp", CTX)?;
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        let experts = match Tier::from_env()? {
            Tier::Fixture => Experts::Card,
            Tier::Real => Experts::Host,
        };
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        let kv = (KvQ8::F16, KvHost::Off);
        let mut m = open_ctx(experts, 2, CTX, ub, None, kv, Planned38::open)?.model;
        m.add_slots(2)?;
        m.set_mode(StepMode::Graph);
        // The free run captures every graph the full one replays.
        let free = grow_calls(&mut m, &ids, &other, false)?;
        let full = grow_calls(&mut m, &ids, &other, true)?;
        let side = u32::try_from(STAGE_SIDE)?;
        let long = 2 * side + 1;
        let asks = |refused: Option<usize>, stood: [(usize, u32); 3]| {
            let sound = true;
            let one = |(slot, pos)| GrowAsk {
                refused,
                sound,
                slot,
                pos,
            };
            stood.map(one).to_vec()
        };
        let taken = free.asks == asks(None, [(0, side - 1), (1, side + 1), (1, long)]);
        let refused = full.asks == asks(Some(1), [(0, side - 1), (1, side), (1, 0)]);
        let gave = full.planes[0] > 0 && full.planes[1] == 0;
        let ahead = (free.ahead, full.ahead) == (true, false);
        let same = [0, 1].map(|s| free.slots[s] == full.slots[s]);
        let ok = taken && refused && gave && ahead && same == [true; 2];
        println!(
            "kvgrow: slot 1's next row asked with slot 0's, by a step and by a prompt call: on a \
             full card {:?} (want slot 1 refused each time), with the memory free {:?} (want \
             none), slot 1's planes {:?} card B before and after its reset (want none after), slot \
             0's step launched the next ahead {} (want not; with the memory free {}), the ids and \
             last rows of slots 0 and 1 those of the free run {same:?} {}",
            full.asks,
            free.asks,
            full.planes,
            full.ahead,
            free.ahead,
            verdict(ok)
        );
        Ok(ok)
    }

    /// The live slot with no page of its stores: its own given back whatever it reached.
    fn emptied(m: &mut Qwen38Model, slot: usize) -> Result<(), GateError> {
        m.select_slot(slot)?;
        m.yield_room();
        Ok(m.reset()?)
    }

    /// What one run of the `kvyield` clause's calls read ([`yield_calls`]).
    #[derive(Debug, PartialEq, Eq)]
    struct YieldRun {
        /// Slot 0's pages asked for ahead of its call, as the server asks.
        early: GrowAsk,
        /// Slot 0's call the full card has no page for, and the same call made again.
        asks: [GrowAsk; 2],
        /// Slot 0's planes on the host after the refusal, and all it has of them after the reset
        /// the spill arm makes.
        refused: [usize; 2],
        /// Whether slot 1's pages, then none, cover what the refused call lacks
        /// (`GpuModel::idle_covers`).
        covers: [bool; 2],
        /// The bytes slot 1 says it gives, its position after it said so, and its planes on the
        /// card before and after its reset.
        gave: (u64, u32, [usize; 2]),
        /// Slot 0's ids and last logits row, as bits.
        slot: (Vec<u32>, Vec<u32>),
    }

    /// The clause's calls on `m`: slot 1's prompt over three pages of its planes, then slot 0's
    /// request, whose prompt ends on its planes' first page (a load with its K/V on the card) or
    /// is made from a slot with no page (`spill`). With `full` the card's memory is held from
    /// before the call slot 0 has no page for to its last step, and slot 1 says what it gives
    /// before it is reset; without it slot 1's reset is a plain one.
    fn yield_calls(
        m: &mut Qwen38Model,
        (ids, other): (&[u32], &[u32]),
        spill: bool,
        full: bool,
    ) -> Result<YieldRun, GateError> {
        let long = 2 * STAGE_SIDE + 1;
        emptied(m, 0)?;
        emptied(m, 1)?;
        m.prompt38(&other[..long], Prompt38::Gemm)?;
        m.select_slot(0)?;
        let mut fed = match spill {
            true => 0,
            false => m.prompt38(&ids[..STAGE_SIDE], Prompt38::Gemm)?,
        };
        let held = match full {
            true => hold_every_page(m.gpu())?,
            false => Vec::new(),
        };
        let mut call = |m: &mut Qwen38Model| -> Result<GrowAsk, GateError> {
            let r = match spill {
                true => m.prompt38(&ids[..long], Prompt38::Gemm),
                false => m.step(&[fed]),
            };
            if let Ok(id) = &r {
                fed = *id;
            }
            asked(m, r)
        };
        let ahead = match spill {
            true => m.grow_prompt38(Prompt38::Gemm, long),
            false => m.grow_slots(&[(0, 1)]),
        };
        let early = asked(m, ahead)?;
        let first = call(m)?;
        let host = m.body("kvyield")?.kv_planes_room().1;
        let rows = if spill { long } else { 1 };
        let covers = match first.refused {
            Some(slot) => [
                m.idle_covers(slot, rows, false, &[1])?,
                m.idle_covers(slot, rows, false, &[])?,
            ],
            None => [false; 2],
        };
        let mut left = 0;
        if first.refused.is_some() && spill {
            m.reset()?;
            let (card, host) = m.body("kvyield")?.kv_planes_room();
            left = card + host;
        }
        m.select_slot(1)?;
        let before = m.body("kvyield")?.kv_planes_room().0;
        let bytes = if full { m.yield_room() } else { 0 };
        let pos = m.pos();
        m.reset()?;
        let after = m.body("kvyield")?.kv_planes_room().0;
        m.select_slot(0)?;
        let again = match first.refused {
            Some(_) => call(m)?,
            None => first,
        };
        let mut got = vec![fed];
        for _ in 0..GROW_STEPS {
            fed = m.step(&[fed])?;
            got.push(fed);
        }
        let row = m.logits()?.iter().map(|v| v.to_bits()).collect();
        drop(held);
        m.gpu().settle_frees()?;
        Ok(YieldRun {
            early,
            asks: [first, again],
            refused: [host, left],
            covers,
            gave: (bytes, pos, [before, after]),
            slot: (got, row),
        })
    }

    /// Slot 0's prompt asked for on a full card, then again with the card free and run, with no
    /// reset between: the host bytes of its planes after each ask, and the prompt's id.
    fn again_calls(m: &mut Qwen38Model, ids: &[u32]) -> Result<([usize; 2], u32), GateError> {
        let ids = &ids[..2 * STAGE_SIDE + 1];
        emptied(m, 1)?;
        emptied(m, 0)?;
        let mut host = [0; 2];
        let held = hold_every_page(m.gpu())?;
        let full = m.grow_prompt38(Prompt38::Gemm, ids.len());
        if asked(m, full)?.refused != Some(0) {
            return Err("kvyield again: a full card gave slot 0's prompt its pages".into());
        }
        host[0] = m.body("kvyield")?.kv_planes_room().1;
        drop(held);
        m.gpu().settle_frees()?;
        m.grow_prompt38(Prompt38::Gemm, ids.len())?;
        host[1] = m.body("kvyield")?.kv_planes_room().1;
        let next = m.prompt38(ids, Prompt38::Gemm)?;
        m.reset()?;
        Ok((host, next))
    }

    /// What three rounds of both slots read ([`round_calls`]): the captured passes held at the
    /// start and after each round, each round's ids, and its logits as bits.
    type Rounds = ([usize; 4], Vec<Vec<u32>>, Vec<Vec<u32>>);

    /// Three rounds of a step of each slot of `m`, both from a prompt of eight ids, and slot 0's
    /// reset after them. With `full` the card's memory is held from the first round to the end of
    /// the second, and slot 0 asks between them for every row its context has left.
    fn round_calls(
        m: &mut Qwen38Model,
        (ids, other): (&[u32], &[u32]),
        full: bool,
    ) -> Result<Rounds, GateError> {
        let mut last = [0u32; 2];
        for (slot, prompt) in [(0, ids), (1, other)] {
            emptied(m, slot)?;
            last[slot] = m.prompt38(&prompt[..8], Prompt38::Gemm)?;
        }
        let mut passes = [m.slot_graphs_held(); 4];
        let (mut took, mut rows) = (Vec::new(), Vec::new());
        let mut held = Vec::new();
        for round in 0..3 {
            if full && round == 1 {
                held = hold_every_page(m.gpu())?;
                m.select_slot(0)?;
                let left = CTX - usize::try_from(m.pos())?;
                let grown = m.grow(left);
                asked(m, grown)?;
            }
            let got = m.step_slots(&[(0, &last[..1]), (1, &last[1..])])?.ids;
            last = [got[0], got[1]];
            took.push(got);
            let bits = m.slots_logits()?;
            rows.push(bits.concat().iter().map(|v| v.to_bits()).collect());
            passes[round + 1] = m.slot_graphs_held();
            if round == 1 {
                held.clear();
                m.gpu().settle_frees()?;
            }
        }
        m.select_slot(0)?;
        m.reset()?;
        Ok((passes, took, rows))
    }

    /// (kvy): what a slot with no page is given before its request ends (module doc). Not on an
    /// integrated card, as [`kv_grow`]. Mutants: `Body38::yield_room` that marks nothing (slot 1
    /// keeps its pages and slot 0 is refused again), or that answers 0; `Store38::card_past`
    /// without the pooled keys; `KvGiveback::keeps` keeping what a refused sequence reached (the
    /// spill arm's host pages stay); `run_slots` ending the round it has no capture for;
    /// `GpuModel::grow` keeping the first-use pass; `reset` without its lift; `grow_prompt38` that
    /// asks for nothing; `Room::lacks` or `Room::give_past` that counts nothing;
    /// `prompt_room` without its `host_pages_back`.
    fn kv_yield() -> Result<bool, GateError> {
        let card = card()?;
        if card.integrated {
            println!("kvyield: not run, the card's memory is the host's");
            return Ok(true);
        }
        let ids = prose_ids("qwen4exp", CTX)?;
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        let prompts = (&ids[..], &other[..]);
        let experts = match Tier::from_env()? {
            Tier::Fixture => Experts::Card,
            Tier::Real => Experts::Host,
        };
        let (side, long) = (
            u32::try_from(STAGE_SIDE)?,
            u32::try_from(2 * STAGE_SIDE + 1)?,
        );
        let mut ok = true;
        for word in [KvHost::Off, KvHost::Spill] {
            let spill = word == KvHost::Spill;
            let levers = PlanLevers {
                kv_host: word,
                ..PlanLevers::default()
            };
            let mut m = Open38 {
                card,
                ctx: CTX,
                ub: bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?,
                experts,
                slots: 2,
                plan_levers: &levers,
                host: cfg().host,
                room: None,
                residency: Residency::Off,
                kv: KvQ8::F16,
                kv_host: word,
                mtp: None,
            }
            .plan(open_split()?)?
            .open()?
            .model;
            m.add_slots(2)?;
            m.set_mode(StepMode::Graph);
            let free = yield_calls(&mut m, prompts, spill, false)?;
            let full = yield_calls(&mut m, prompts, spill, true)?;
            let ask = |refused, pos| GrowAsk {
                refused,
                sound: true,
                slot: 0,
                pos,
            };
            let (from, to) = match spill {
                true => (0, long),
                false => (side, side + 1),
            };
            let asks = (free.early, free.asks) == (ask(None, from), [ask(None, to); 2])
                && full.early == ask(Some(0), from)
                && full.asks == [ask(Some(0), from), ask(None, to)];
            let hosted = (full.refused[0] > 0) == spill && full.refused[1] == 0;
            let kept = free.gave.2[0] > 0 && free.gave.2[1] == free.gave.2[0];
            let (bytes, pos, [before, after]) = full.gave;
            let gave = bytes > before as u64 && pos == long && before > 0 && after == 0;
            let same = free.slot == full.slot;
            let covers = full.covers == [true, false];
            let one = asks && hosted && covers && kept && gave && same;
            println!(
                "kvyield {word:?}: slot 0's pages asked for on a full card {:?}, its call, then the \
                 call made again {:?} (want refused at {from} twice, then at {to}; with the memory \
                 free {:?}), its planes on the \
                 host after the refusal and at all after a reset {:?} B (want {}, 0), slot 1's \
                 pages then none cover the call {:?} (want [true, false]), slot 1 gives \
                 {bytes} B standing at {pos}, its planes {before} card B then {after} (want 0; \
                 after a plain reset {:?}), slot 0's ids and last row those of the free run {same} \
                 {}",
                full.early,
                full.asks,
                (free.early, free.asks),
                full.refused,
                if spill { "some" } else { "0" },
                full.covers,
                free.gave.2,
                verdict(one)
            );
            ok &= one;
            if spill {
                let (host, next) = again_calls(&mut m, &ids)?;
                let want = free.slot.0[0];
                let one = host[0] > 0 && host[1] == 0 && next == want;
                println!(
                    "kvyield again: slot 0's prompt refused on a full card, then asked again with \
                     the card free and no reset between: its planes' host bytes {host:?} (want \
                     some, then 0), its id {next} (want {want}) {}",
                    verdict(one)
                );
                ok &= one;
                continue;
            }
            let (squeezed, ids, rows) = round_calls(&mut m, prompts, true)?;
            let (again, free_ids, free_rows) = round_calls(&mut m, prompts, false)?;
            let base = squeezed[0];
            let passes = squeezed == [base, base + 1, base, base]
                && again == [base, base + 1, base + 1, base + 1];
            let same = (ids == free_ids, rows == free_rows);
            let one = passes && same == (true, true);
            println!(
                "kvyield rounds: captured passes held before and after each round, a growth past \
                 the card between the first two {squeezed:?} (want the first round's gone and none \
                 made after), again after a reset {again:?} (want one made and kept), ids and \
                 logits those of the captured rounds {same:?} {}",
                verdict(one)
            );
            ok &= one;
        }
        Ok(ok)
    }

    /// (kvi): what a prompt is told of the host before it runs (module doc). Not on an integrated
    /// card, as [`kv_grow`]. Mutants: `Body38::prompt_reads` with nothing given for the idle slots
    /// (slot 1's reset saves nothing), without the card's margin or the pooled keys' promise (the
    /// full card reads nothing), whose copy never opens (the third question reads as the first),
    /// or whose rows fill their pages (the full card reads twice as much);
    /// `GpuModel::host_reads38` leaving another slot selected.
    fn kv_idle() -> Result<bool, GateError> {
        let card = card()?;
        if card.integrated {
            println!("kvidle: not run, the card's memory is the host's");
            return Ok(true);
        }
        let ids = prose_ids("qwen4exp", CTX)?;
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        let long = 2 * STAGE_SIDE + 1;
        let experts = match Tier::from_env()? {
            Tier::Fixture => Experts::Card,
            Tier::Real => Experts::Host,
        };
        let levers = PlanLevers {
            kv_host: KvHost::Spill,
            ..PlanLevers::default()
        };
        let mut m = Open38 {
            card,
            ctx: CTX,
            ub: bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?,
            experts,
            slots: 2,
            plan_levers: &levers,
            host: cfg().host,
            room: None,
            residency: Residency::Off,
            kv: KvQ8::F16,
            kv_host: KvHost::Spill,
            mtp: None,
        }
        .plan(open_split()?)?
        .open()?
        .model;
        m.add_slots(2)?;
        m.body_parts("kvidle")?.2.set_checkpoints(true);
        let whole = m.body("kvidle")?.kv_stage().map_or(0, |s| s.whole);
        let growth = |m: &Qwen38Model| -> Result<usize, GateError> {
            Ok(m.body("kvidle")?.held_growth().unwrap_or(0))
        };
        let keys = growth(&m)?;

        m.select_slot(1)?;
        m.prompt38(&other[..long], Prompt38::Gemm)?;
        let state = m.seq_save_bytes()?;
        // What the pooled keys of both slots may still take, slot 0's holding none yet.
        let to_come = growth(&m)?;
        m.select_slot(0)?;
        let ask = |m: &mut Qwen38Model, idle: &[usize]| -> Result<(u64, u64), GateError> {
            let of = m.host_reads38(Prompt38::Gemm, (0, long), idle)?;
            Ok((of.reads, of.held))
        };
        // The planes' (card, host) bytes after slot 0's prompt, and its last row's bits, then its id.
        let run = |m: &mut Qwen38Model| -> Result<((usize, usize), Vec<u32>), GateError> {
            let id = m.prompt38(&ids[..long], Prompt38::Gemm)?;
            let row = m.logits()?.into_iter().map(f32::to_bits);
            let bits = row.chain([id]).collect();
            Ok((m.body("kvidle")?.kv_planes_room(), bits))
        };
        let free = [ask(&mut m, &[])?, ask(&mut m, &[1])?];

        let margin = usize::try_from(card.margin())?;
        let copy = hold_card_to(m.gpu(), margin + to_come + whole)?;
        let copied = ask(&mut m, &[])?.0;
        let held = hold_card_to(m.gpu(), margin + to_come)?;
        let full = [ask(&mut m, &[])?, ask(&mut m, &[1])?];
        let stood = (m.selected(), m.pos());
        let (on_host, host_bits) = run(&mut m)?;

        emptied(&mut m, 1)?;
        emptied(&mut m, 0)?;
        m.gpu().settle_frees()?;
        let gave = ask(&mut m, &[])?;
        let (on_card, card_bits) = run(&mut m)?;
        drop((copy, held));
        m.gpu().settle_frees()?;

        // Id `i` of the prompt reads the rows of the `i` positions up to its own, the 2,048 the
        // selector keeps past as many: a key and a value row a head and selecting layer, all of
        // them on the host. Their pages hold the rows of positions past the prompt too.
        let picked: usize = (1..=long).map(|live| live.min(2_048)).sum();
        let row = n_qsa() * 2 * N_KV * HEAD * size_of::<u16>();
        let in_place = (picked * row) as u64;
        let told = free == [(0, 0), (0, state)]
            && full == [(in_place, 0), (0, state)]
            && copied > 0
            && copied <= in_place / 10
            && gave == (0, 0);
        let placed = on_host.0 == 0 && on_host.1 > 0 && on_card == (on_host.1, 0);
        let same = host_bits == card_bits;
        let ok = told && placed && same && stood == (0, 0) && keys > 0;
        println!(
            "kvidle: slot 0's prompt of {long} ids reads of the host, and slot 1's state, with the \
             card free {free:?} (want 0 twice, {state} B), on a full card {full:?} (want \
             {in_place} B, then 0 once slot 1 gave), with room for a copy alone {copied} B (want a \
             tenth at most), after slot 1 gave {gave:?}; slot 0 selected at 0 after the questions \
             {stood:?}, its planes (card, host) beside slot 1 {on_host:?}, after it gave \
             {on_card:?}, the same id and last row {same} {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// (kvst): the copy a ubatch reads host K/V from (module doc). The fixture's experts all lie on
    /// the card, so its last layer, a selecting one, reads for a call's last row alone, fewer rows
    /// than there are: it reads in place, uncounted, and the one other selecting layer's visit is
    /// the copy's last of a call and its first of the next, which a copy left open over a cut, a
    /// slot or a reset answers with rows no longer there. The real file's experts lie on the host,
    /// and every selecting layer is a visit. An integrated card reads its planes in place wherever
    /// they lie, so its load holds no copy, and the arms that hold the card's memory down, which is
    /// the host's there, do not run. Mutants: the copy taken before the unit's own rows, a second
    /// unit's rows left out of it, the copy left open over a call, no pages taken for it, its
    /// pages taken without reading the card's room, no page sent to the host for it, a copy that
    /// ends where a head's rows change sides, its pages given back while the other slot has rows
    /// on the host, kept when no slot has, taken for a call that reads its rows once, or for one
    /// whose reads do not pay for the pages it sends to the host, the planes' host pages kept over
    /// the reset that leaves no slot rows there, a page of the card taken by every prompt from
    /// position 0 and kept (the second round's planes lack it), and planes that count the copy's
    /// bytes as free (`CardKeep::floor` less the copy: more of them on the card than the hold left,
    /// on the sides the arm names all the same).
    fn kv_stage() -> Result<bool, GateError> {
        let ids = prose_ids("qwen4exp", CTX)?;
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        let (experts, in_place) = match Tier::from_env()? {
            Tier::Fixture => (
                Experts::Card,
                usize::from(qsa_layers().last() == Some(&(n_layer() - 1))),
            ),
            Tier::Real => (Experts::Host, 0),
        };
        let integrated = card()?.integrated;
        let arms: &[StageArm] = match integrated {
            true => &[StageArm::Card, StageArm::Host],
            false => &[
                StageArm::Card,
                StageArm::Host,
                StageArm::Both,
                StageArm::HostNoRoom,
                StageArm::OtherSlot,
                StageArm::Beside,
            ],
        };
        let every = (STAGE_CALLS * (n_qsa() - in_place)) as u64;
        let mut want: Option<Vec<(Vec<u32>, u32)>> = None;
        let mut ok = true;
        for &arm in arms {
            let runs = stage_arm(arm, experts, &ids, &other)?;
            let last = runs.len() - 1;
            for (i, run) in runs.iter().enumerate() {
                let want = want.get_or_insert_with(|| run.calls.clone());
                let parted: Vec<usize> = (0..STAGE_CALLS)
                    .filter(|&i| run.calls.get(i) != want.get(i))
                    .collect();
                let reads = match integrated {
                    true => [None; STAGE_CALLS],
                    false => arm.reads(),
                };
                let copied = Some("copied");
                let copy = match run.stage {
                    [None, None, None] => integrated || arm == StageArm::Card,
                    [Some(reset), Some(s), Some(end)] => {
                        let holds = |read: bool| if read { s.whole } else { 0 };
                        let visited = arm != StageArm::Host || s.visits >= every;
                        // Slot 1's rows, read from the copy by the fourth call, still stand there.
                        reset.mapped == holds(reads[3] == copied)
                            && s.mapped == holds(reads.contains(&copied))
                            && end.mapped == 0
                            && visited
                    }
                    _ => false,
                };
                // Slot 1's rows are over and the card has room for its pages.
                let hosted = match arm.word() {
                    KvHost::All => run.planes[1].1,
                    KvHost::Off | KvHost::Spill | KvHost::Experts => 0,
                };
                let whole = run.stage[1].map_or(0, |s| s.whole);
                // Two ids read their rows twice, so the copy pays where the host holds over twice
                // the bytes it takes of the planes' on the card, a quarter of it free.
                let turn = run.turn.map(|_| {
                    let (host, short) = (n_qsa() * whole / 2 - whole / 4, whole - whole / 4);
                    if host > 2 * short { whole } else { 0 }
                });
                // The planes' card bytes the hold left room for: the first round may find fewer,
                // the driver's pages taken from under it, and the last finds every one.
                let most = run.have.map(|have| arm.card(whole, have));
                let filled = most.is_none_or(|most| {
                    run.planes.iter().zip(most).all(|(&(card, host), most)| {
                        let fits = if i == last {
                            card == most
                        } else {
                            card <= most
                        };
                        fits && card + host == n_qsa() * whole
                    })
                });
                let one = parted.is_empty()
                    && run.turn == turn
                    && arm.placed(run.planes)
                    && filled
                    && run.reads[..] == reads
                    && copy
                    && run.rest.1 == hosted;
                if let (Some(have), Some(most)) = (run.have, most) {
                    println!(
                        "kvstage {arm:?} card, round {} of {}: {} B free at the hold, {have} B in \
                         whole pages past the margin and the pooled keys, the slots' planes' card \
                         bytes of them {most:?} ({}); free as each call asked for its pages, and \
                         what the call took that no store holds: {:?}",
                        i + 1,
                        runs.len(),
                        run.free,
                        if i == last { "want" } else { "want at most" },
                        run.card
                    );
                }
                println!(
                    "kvstage {arm:?}: calls apart from the card load's {parted:?} of \
                     {STAGE_CALLS}, the slots' planes (card, host) {:?}, slot 1's after both \
                     resets {:?} (want {hosted} B on the host), host K/V read by call {:?} (want \
                     {reads:?}), the copy after slot 0's reset, after the calls (at least {every} \
                     visits on the host arm) and after both slots' and a call of one id {:?}, its \
                     card bytes after a call of two ids {:?} (want {turn:?}) {}",
                    run.planes,
                    run.rest,
                    run.reads,
                    run.stage,
                    run.turn,
                    verdict(one)
                );
                ok &= one;
            }
        }
        Ok(ok)
    }

    fn kv_q8(toks: &[u32], ties: &mut usize) -> Result<bool, GateError> {
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        let mut m = open_at(Experts::Host, 1, ub, None, (KvQ8::Q8, KvHost::Off))?.model;
        let (got, want) = (m.body("kv_q8")?.store_bytes(), store_bytes_q8());
        let mut ok = got == want;
        println!(
            "kv q8_0: store bytes {got} (want {want}, derived; f16's {}) {}",
            store_bytes(),
            verdict(ok)
        );
        ok &= paths(&mut m, toks)?.0;
        ok &= step_set(&mut m, D3K, Prompt38::Gemm, (None, false), ties)?.0;
        println!("kv q8_0 {}", verdict(ok));
        Ok(ok)
    }

    /// `reset`, then every selecting store's planes set to [`PLANE_FILL`].
    fn fresh(m: &mut Qwen38Model) -> Result<(), GateError> {
        m.reset()?;
        let (gpu, _, b) = m.body_parts("fresh")?;
        b.fill_planes(gpu, PLANE_FILL)?;
        Ok(())
    }

    /// Every store and the PLE ring, read back.
    fn stores(m: &mut Qwen38Model) -> Result<(Vec<Store38Host>, Vec<f32>), GateError> {
        let (gpu, _, b) = m.body_parts("stores")?;
        Ok(b.stores_host(gpu)?)
    }

    /// `toks` as steps from [`fresh`] (without `reset`: from where the
    /// model stands), eager steps with the taps armed.
    fn run_steps(
        m: &mut Qwen38Model,
        toks: &[u32],
        mode: StepMode,
        reset: bool,
    ) -> Result<Run, GateError> {
        if reset {
            fresh(m)?;
        }
        m.set_mode(mode);
        let taps_on = mode == StepMode::Eager;
        set_taps(m, taps_on)?;
        let mut r = Run {
            tokens: Vec::new(),
            logits: Vec::new(),
            taps: Vec::new(),
            routes: Vec::new(),
            stores: Vec::new(),
            ple_ring: Vec::new(),
        };
        for &t in toks {
            r.tokens.push(m.step(&[t])?);
            r.logits.push(m.logits()?);
            if taps_on {
                let (gpu, _, b) = m.body_parts("run_steps")?;
                r.taps.push(b.taps(gpu)?);
                r.routes.push(b.route_taps(gpu)?);
            }
        }
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        (r.stores, r.ple_ring) = stores(m)?;
        Ok(r)
    }

    /// `toks` as one prompt call by eager passes from [`fresh`]: the last
    /// token and logits, and every store.
    fn run_pass(m: &mut Qwen38Model, toks: &[u32]) -> Result<Run, GateError> {
        fresh(m)?;
        let last = m.prompt38(toks, Prompt38::Pass)?;
        let logits = m.logits()?;
        let (stores, ple_ring) = stores(m)?;
        Ok(Run {
            tokens: vec![last],
            logits: vec![logits],
            taps: Vec::new(),
            routes: Vec::new(),
            stores,
            ple_ring,
        })
    }

    /// The layers whose stores differ, and whether the PLE rings do.
    fn store_diff(a: &Run, b: &Run) -> (Vec<usize>, bool) {
        let n = a.stores.len().max(b.stores.len());
        let layers = (0..n)
            .filter(|&l| match (a.stores.get(l), b.stores.get(l)) {
                (Some(x), Some(y)) => !x.same_bits(y),
                _ => true,
            })
            .collect();
        (layers, !same_bits(&a.ple_ring, &b.ple_ring))
    }

    /// `got` against `want`: the tokens and logits (every position, or the
    /// last only) and every store, bit for bit.
    fn same_run(label: &str, got: &Run, want: &Run, last_only: bool) -> bool {
        let (tokens, logits) = if last_only {
            (
                got.tokens.last() == want.tokens.last() && !got.tokens.is_empty(),
                matches!((got.logits.last(), want.logits.last()), (Some(a), Some(b)) if same_bits(a, b)),
            )
        } else {
            (
                got.tokens == want.tokens,
                got.logits.len() == want.logits.len()
                    && got
                        .logits
                        .iter()
                        .zip(&want.logits)
                        .all(|(a, b)| same_bits(a, b)),
            )
        };
        let (layers, ring) = store_diff(got, want);
        let ok = tokens && logits && layers.is_empty() && !ring;
        println!(
            "paths {label}: tokens {:?} vs {:?}; {} logits bit for bit: {logits}; stores \
             differing at layers {layers:?}, PLE ring differing: {ring} {}",
            got.tokens,
            want.tokens,
            if last_only {
                "the last"
            } else {
                "every position's"
            },
            verdict(ok)
        );
        ok
    }

    /// (p): the graph steps, the eager steps (returned, taps armed), the
    /// pass, and the steps again from `reset` alone.
    fn paths(m: &mut Qwen38Model, toks: &[u32]) -> Result<(bool, Run), GateError> {
        let token = *toks.first().ok_or("the reset clause has no token")?;
        m.reset()?;
        m.reset()?;
        let empty_room = m.body("reset room")?.store_room().0 == 0;
        m.step(&[token])?;
        m.reset()?;
        let fresh_short = m.body("reset room")?.store_room().0;
        let graph = run_steps(m, toks, StepMode::Graph, true)?;
        let eager = run_steps(m, toks, StepMode::Eager, true)?;
        let mut ok = same_run(
            "five eager steps vs five graph replays",
            &eager,
            &graph,
            false,
        );
        let pass = run_pass(m, toks)?;
        ok &= same_run(
            "one pass of five rows vs five graph steps",
            &pass,
            &graph,
            true,
        );
        fresh(m)?;
        m.prompt38(toks, Prompt38::Gemm)?;
        m.reset()?;
        let (reset_stores, ring) = stores(m)?;
        let mut recs = 0;
        let zero = reset_stores.iter().all(|s| match s {
            Store38Host::Rec { state, ring, carry } => {
                recs += 1;
                state
                    .iter()
                    .chain(ring)
                    .chain(carry)
                    .all(|v| v.to_bits() == 0)
            }
            Store38Host::Qsa { .. } => true,
        });
        let cleared = recs > 0 && zero && ring.iter().all(|v| v.to_bits() == 0);
        println!(
            "reset: {recs} recurrent stores and PLE ring zero {}",
            verdict(cleared)
        );
        ok &= cleared;
        let again = run_steps(m, toks, StepMode::Graph, false)?;
        ok &= same_run(
            "after the pass's state and a reset, the same five steps",
            &again,
            &graph,
            false,
        );
        let (&last, prompt) = toks.split_last().ok_or("reset clause has no tokens")?;
        run_pass(m, prompt)?;
        let decode = run_steps(m, &[last], StepMode::Graph, false)?;
        ok &= same_run("prompt then graph decode vs steps", &decode, &graph, true);
        m.reset()?;
        m.step(&[token])?;
        m.reset()?;
        let after_short = m.body("reset room")?.store_room().0;
        let room_ok = empty_room && fresh_short > 0 && after_short == fresh_short;
        println!(
            "reset room: empty {empty_room}, fresh short {fresh_short} B, after filled planes \
             and a short request {after_short} B {}",
            verdict(room_ok)
        );
        ok &= room_ok;
        Ok((ok, eager))
    }

    /// The free clause's verdict, and by position the first layer a flip
    /// lies on the path of ([`n_layer`] where none does). Every route tap
    /// the top ten of its own logits is a self-consistency clause; the
    /// layer outputs against ik's, the flips against ik's routing and the
    /// last argmax against ik's are the oracle's, and the fixture tier
    /// leaves them to the real one (no flip is then on any path).
    fn free(man: &RefManifest, eager: &Run, vocab: usize) -> Result<(bool, Vec<usize>), GateError> {
        let mut inconsistent = Vec::new();
        for (t, routes) in eager.routes.iter().enumerate() {
            for (l, r) in routes.iter().enumerate() {
                if r.logits.len() != N_EXPERT || !flip::picks_its_top(&r.ids, &r.logits, N_USED) {
                    inconsistent.push((l, t));
                }
            }
        }
        println!(
            "free: route taps whose ids are not the top {N_USED} of their own logits (distinct, \
             under {N_EXPERT}): {} {:?} {}",
            inconsistent.len(),
            &inconsistent[..inconsistent.len().min(8)],
            verdict(inconsistent.is_empty())
        );
        if !tier::run_clause(
            "(c) free: each layer's output, each route and the last argmax against ik's",
            Tag::Oracle,
        )? {
            return Ok((inconsistent.is_empty(), vec![n_layer(); eager.taps.len()]));
        }
        let table = layer_table(man, &eager.taps, STREAMS * HIDDEN, n_layer())?;
        for (l, row) in table.iter().enumerate() {
            let cells: Vec<String> = row
                .iter()
                .map(|e| e.map_or("-".to_string(), |e| format!("{e:.3e}")))
                .collect();
            println!("free table layer={l} l_out_rel by tap {}", cells.join(" "));
        }
        let ik_routes = (0..n_layer())
            .map(|l| IkRoute::read(man, l, N_EXPERT, N_USED))
            .collect::<Result<Vec<_>, _>>()?;
        for (l, ik) in ik_routes.iter().enumerate() {
            let margins: Vec<String> = (0..ik.tokens())
                .map(|t| format!("{:.2e}", ik.margin(t)))
                .collect();
            println!("ik margin layer={l} by token {}", margins.join(" "));
        }
        let flips = route_flips(&eager.routes, &ik_routes)?;
        let flips_ok = flips_report(&flips, "free", FLIP_ERR_CAP);
        let (held, hl, ht, exempt) = worst_off_path(&table, &flips, false);
        let firsts = first_flip_layers(&flips, eager.taps.len(), n_layer());
        println!(
            "free: first layer a flip lies on the path of, by position {}; {exempt} (layer, \
             position) outputs past a flip, printed and counted",
            firsts
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        );
        let ik = ik_last(man, vocab)?;
        let ours = eager.logits.last().ok_or("no logits")?;
        let (top, ik_top) = (argmax(ours), argmax(&ik));
        let ok = held <= FREE_BAND && flips_ok && top == ik_top && inconsistent.is_empty();
        println!(
            "free: {} tokens, {} flips ({} allowed), worst l_out_rel off every flip's path \
             {held:.3e} at layer {hl} position {ht} (band {FREE_BAND:.2}); last position argmax \
             ours={top} ik={ik_top} logits_rel={:.3e} (printed) {}",
            eager.tokens.len(),
            flips.len(),
            flips.iter().filter(|f| f.allowed(FLIP_ERR_CAP)).count(),
            rel(ours, &ik),
            verdict(ok)
        );
        Ok((ok, firsts))
    }

    // --------------------------------------------------- (t) step sets

    /// The last token eagerly with the taps armed from where the model
    /// stands: its layer outputs, its logits and argmax, then every store.
    fn run_last(m: &mut Qwen38Model, tok: u32) -> Result<Run, GateError> {
        run_steps(m, &[tok], StepMode::Eager, false)
    }

    /// A step set opened for [`step_after`]: its oracle set, the step's
    /// position and token, the prefill and the layers its band holds.
    struct StepSet<'a> {
        name: &'a str,
        path: Prompt38,
        /// Whether the step is compared with ik's (the real tier).
        vs_ik: bool,
        man: RefManifest,
        pos: u32,
        tok: u32,
        prefill: Vec<u32>,
        held: usize,
    }

    /// Step set `name`, its prefill to be fed by `path`, opened with `band` —
    /// the batch set's tokens and the first layer a flip lies on the path of
    /// its last position. The comparison with ik's is an oracle clause: the
    /// fixture tier leaves it to the real one, and keeps the step only when
    /// another clause reads its run (`feeds`: (q1) reads D1K's step-fed run);
    /// `None` when neither asks for it.
    fn open_step_set<'a>(
        name: &'a str,
        path: Prompt38,
        (band, feeds): (Option<(&[u32], usize)>, bool),
    ) -> Result<Option<StepSet<'a>>, GateError> {
        let vs_ik = tier::run_clause(
            &format!(
                "(t) step set {name} fed by {}: argmax, layer outputs and logits against ik's",
                path.name()
            ),
            Tag::Oracle,
        )?;
        if !vs_ik && !feeds {
            return Ok(None);
        }
        let input = input_set(name)?;
        let (man, pos, tok, prefill, held) = set_open((input.name, input.family), band)?;
        refset::arch::qwen4exp::check_inputs(&man, input.name)?;
        Ok(Some(StepSet {
            name: input.name,
            path,
            vs_ik,
            man,
            pos,
            tok,
            prefill,
            held,
        }))
    }

    /// The step of set `name` after its prefill fed by `path`: [`fresh`],
    /// the prefill, then [`step_after`]. The empty run when the set is not
    /// opened ([`open_step_set`]).
    fn step_set(
        m: &mut Qwen38Model,
        name: &str,
        path: Prompt38,
        flags: (Option<(&[u32], usize)>, bool),
        ties: &mut usize,
    ) -> Result<(bool, Run), GateError> {
        let Some(set) = open_step_set(name, path, flags)? else {
            return Ok((true, Run::empty()));
        };
        fresh(m)?;
        let t = Instant::now();
        if !set.prefill.is_empty() {
            m.prompt38(&set.prefill, path)?;
        }
        step_after(m, &set, t, ties)
    }

    /// The step of `set` from where its prefill, fed since `t`, left the
    /// model; its argmax against ik's, a tie named and counted, its layer
    /// outputs below the band's layer held to it, and the run the step left.
    fn step_after(
        m: &mut Qwen38Model,
        set: &StepSet<'_>,
        t: Instant,
        ties: &mut usize,
    ) -> Result<(bool, Run), GateError> {
        let StepSet {
            name,
            path,
            vs_ik,
            man,
            pos,
            tok,
            prefill,
            held,
        } = set;
        let r = run_last(m, *tok)?;
        if !vs_ik {
            println!(
                "step {name}: position {pos} after {} fed by {} ({:.1} s, runtime value); \
                 compared with ik's in the real tier only",
                prefill.len(),
                path.name(),
                t.elapsed().as_secs_f64()
            );
            return Ok((true, r));
        }
        let vocab = m.body("step_set")?.vocab();
        let ik = ik_last(man, vocab)?;
        let ours = r.logits.last().ok_or("no logits")?;
        let (top, ik_top, ik_2, margin, dist, logits_rel) = tie_numbers(ours, &ik);
        let tie = top != ik_top && top == ik_2 && margin <= 2.0 * dist && logits_rel <= FREE_BAND;
        *ties += usize::from(tie);
        let rels = layer_rels(man, &r.taps, STREAMS * HIDDEN, n_layer())?;
        let inside = print_layers(name, &rels, *held, FREE_BAND);
        let ok = (top == ik_top || tie) && inside;
        println!(
            "step {name}: position {pos} after {} fed by {} ({:.1} s, runtime value); argmax \
             ours={top} ik={ik_top} (ik's runner-up {ik_2}, margin {margin:.4}, our distance at \
             the two {dist:.4}{}); logits_rel {logits_rel:.3e} (printed; bounds a tie at \
             {FREE_BAND:.2}); worst \
             l_out_rel={:.3e} (band on layers 0..{held}, off every flip's path; the rest \
             printed) {}",
            prefill.len(),
            path.name(),
            t.elapsed().as_secs_f64(),
            if tie { ", a named tie" } else { "" },
            rels.iter().map(|r| r.0).fold(0.0, f64::max),
            verdict(ok)
        );
        Ok((ok, r))
    }

    // ------------------------------------------- (q) the pass against the step

    /// Whether two runs' layer outputs (the taps) are equal bit for bit.
    fn same_taps(a: &Run, b: &Run) -> bool {
        a.taps.len() == b.taps.len() && a.taps.iter().zip(&b.taps).all(|(x, y)| same_bits(x, y))
    }

    /// (q1): set `name`'s prefill by passes against `steps`, its step-fed
    /// run: the step's token, logits, layer outputs and every store bit for
    /// bit.
    fn pass_selects(m: &mut Qwen38Model, name: &str, steps: &Run) -> Result<bool, GateError> {
        let input = input_set(name)?;
        let name = input.name;
        let (_, _, tok, prefill, _) = set_open((name, input.family), None)?;
        fresh(m)?;
        let t = Instant::now();
        m.prompt38(&prefill, Prompt38::Pass)?;
        let fed = t.elapsed().as_secs_f64();
        let r = run_last(m, tok)?;
        let taps = same_taps(&r, steps);
        let mut ok = taps;
        println!(
            "pass {name}: {} ids by passes of up to {} ({fed:.1} s, runtime value), then the \
             step: layer outputs bit for bit the step-fed run's: {taps}",
            prefill.len(),
            Prompt38::PASS_ROWS
        );
        ok &= same_run(
            &format!("{name} fed by passes vs fed by steps, the step after"),
            &r,
            steps,
            false,
        );
        Ok(ok)
    }

    /// A window of D3K's prefill, positions `lo .. hi`: (q2) runs it by passes
    /// and by steps.
    #[derive(Clone, Copy)]
    struct Window {
        lo: usize,
        hi: usize,
    }

    /// What a pass does differently from a step where a row selects: each is
    /// a place where one row's work depends on the rows it shares a launch
    /// with, or where the pass's chunk edges (`Prompt38::Pass` cuts a call in
    /// chunks of [`PASS_ROWS`] from its first position) fall against the
    /// rule's.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Edge {
        /// A chunk in the dense region past the rows (q1) walks, every row's
        /// list the identity of 1,025 to 2,048 keys (the selected flash's
        /// segments past the 16 (q1)'s lists reach), that completes a pool in
        /// the middle of the chunk and wraps a ring there.
        Dense,
        /// A chunk holding rows on both sides of [`ONSET`]: the first selecting
        /// row's list is a selection beside the rows before it, whose list is
        /// the identity (`qsa_score`'s per-row `scored` over one tile loop,
        /// `qsa_topk`'s block a row, one selected flash over lists of
        /// different lengths).
        Onset,
        /// A selecting row completing a pool inside a chunk, read by the rows
        /// after it in the same chunk (`qsa_pool` before `qsa_score`, one
        /// launch of the chunk's rows).
        PoolMid,
        /// A selecting row completing a pool as a chunk's last row, read by
        /// the next launch.
        PoolLast,
        /// A chunk whose selecting rows see `POOL_TILE · k` and `POOL_TILE · k
        /// + 1` complete pools beside each other: the score tile that starts
        /// at pool `POOL_TILE · k` is live for the later row alone
        /// (`qsa_score`'s `live_max` over the launch's rows and each row's
        /// `p0 < nb`).
        Tile,
        /// A chunk whose slot writes wrap the PLE ring ([`PLE_RING`] rows).
        PleRing,
        /// The same for the delta layers' conv ring ([`CONV_RING`] rows).
        ConvRing,
        /// A chunk of fewer than [`PASS_ROWS`] rows, the rows' `m` another
        /// than the full pass's.
        ShortPass,
        /// The window that ends at the prefill's end, whose last row completes
        /// the last pool, then the step reads a tail of one key.
        Tail,
    }

    const EDGES: [Edge; 9] = [
        Edge::Dense,
        Edge::Onset,
        Edge::PoolMid,
        Edge::PoolLast,
        Edge::Tile,
        Edge::PleRing,
        Edge::ConvRing,
        Edge::ShortPass,
        Edge::Tail,
    ];

    impl Edge {
        fn name(self) -> &'static str {
            match self {
                Edge::Dense => "dense",
                Edge::Onset => "onset",
                Edge::PoolMid => "pool-mid",
                Edge::PoolLast => "pool-last",
                Edge::Tile => "tile",
                Edge::PleRing => "ple-ring",
                Edge::ConvRing => "conv-ring",
                Edge::ShortPass => "short-pass",
                Edge::Tail => "tail",
            }
        }
    }

    /// (q2)'s windows over a prefill of `n` ids, ascending:
    /// - [1,680, 1,696): the dense region past (q1)'s rows; position 1,683,
    ///   a multiple of both ring sizes (17 · 11 · 9), is row 3 of the first
    ///   chunk and completes pool 420 there;
    /// - [2,048, 2,075): the chunk [2,048, 2,056) holds [`ONSET`] with three
    ///   rows before it, the onset row completes pool 512 and sees the 17th
    ///   tile with one live pool, the chunk's last row completes pool 513
    ///   for the next chunk, a multiple of both ring sizes (2,057) falls in the
    ///   second chunk, and the last chunk is three rows;
    /// - [2,178, 2,194): chunks start two off a pool edge (pools complete at
    ///   their rows 1 and 5), and row 2,179 is the first to see 545 pools, the
    ///   18th tile live for it alone beside 2,178's 544;
    /// - the last three chunks: the last row completes pool 749 and the step
    ///   at the prefill's length reads a tail of one key.
    fn windows(n: usize) -> [Window; 4] {
        [
            Window {
                lo: DENSE_AT,
                hi: DENSE_AT + 2 * PASS_ROWS,
            },
            Window {
                lo: ONSET - 3,
                hi: ONSET + 24,
            },
            Window {
                lo: TILE_AT - 1,
                hi: TILE_AT - 1 + 2 * PASS_ROWS,
            },
            Window {
                lo: n.saturating_sub(3 * PASS_ROWS),
                hi: n,
            },
        ]
    }

    /// The edges window `w` of a prefill of `n` ids covers, derived from the
    /// chunks `Prompt38::Pass` cuts it into; `dense_from`, the first position
    /// (q1)'s passes do not reach.
    fn edges(w: Window, (n, dense_from): (usize, usize)) -> Vec<Edge> {
        let completes = |p: usize| (p + 1).is_multiple_of(POOL);
        let wraps = |p: usize| p.is_multiple_of(PLE_RING) || p.is_multiple_of(CONV_RING);
        let mut found = Vec::new();
        let mut add = |e: Edge, hit: bool| {
            if hit && !found.contains(&e) {
                found.push(e);
            }
        };
        for p0 in (w.lo..w.hi).step_by(PASS_ROWS) {
            let m = PASS_ROWS.min(w.hi - p0);
            let last = p0 + m - 1;
            add(
                Edge::Dense,
                p0 >= dense_from
                    && last < ONSET
                    && (p0..last).any(completes)
                    && (p0 + 1..=last).any(wraps),
            );
            add(Edge::Onset, p0 < ONSET && ONSET <= last);
            add(
                Edge::PoolMid,
                (p0..last).any(|p| p >= ONSET && completes(p)),
            );
            add(Edge::PoolLast, last >= ONSET && completes(last));
            add(
                Edge::Tile,
                (p0 + 1..=last).any(|p| (p + 1) % (POOL * POOL_TILE) == POOL && p / POOL > KEPT),
            );
            add(
                Edge::PleRing,
                (p0 + 1..=last).any(|p| p.is_multiple_of(PLE_RING)),
            );
            add(
                Edge::ConvRing,
                (p0 + 1..=last).any(|p| p.is_multiple_of(CONV_RING)),
            );
            add(Edge::ShortPass, m > 1 && m < PASS_ROWS && p0 >= ONSET);
        }
        add(Edge::Tail, w.hi == n && (n + 1) % POOL == 1);
        found
    }

    /// One arm of (q2): from [`fresh`], `ids` (D3K's prefill) by ubatches over
    /// each gap between the windows `ws` and by `path` over each window, `end` taking
    /// the run left at each window's end (its last token and logits and every
    /// store), then, last, the eager step of `tok` with the taps armed.
    fn walk_windows(
        m: &mut Qwen38Model,
        (ids, tok): (&[u32], u32),
        ws: &[Window],
        path: Prompt38,
        mut end: impl FnMut(usize, Run) -> Result<(), GateError>,
    ) -> Result<(), GateError> {
        fresh(m)?;
        m.set_mode(StepMode::Graph);
        let mut at = 0;
        for (i, w) in ws.iter().enumerate() {
            if w.lo < at || w.hi <= w.lo || ids.len() < w.hi {
                return Err(format!(
                    "(q2) window {i} [{}, {}) after position {at}, in {} ids: windows ascend, \
                     each of a row or more",
                    w.lo,
                    w.hi,
                    ids.len()
                )
                .into());
            }
            let t = Instant::now();
            if w.lo > at {
                m.prompt38(&ids[at..w.lo], Prompt38::Gemm)?;
            }
            let gap = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let last = m.prompt38(&ids[w.lo..w.hi], path)?;
            let rows = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let logits = m.logits()?;
            let (stores, ple_ring) = stores(m)?;
            println!(
                "(q2) by {} window {i} [{}, {}): the gap of {} ids by ubatches {gap:.1} s, the \
                 window {rows:.1} s, the readback {:.2} s (runtime values)",
                path.name(),
                w.lo,
                w.hi,
                w.lo - at,
                t.elapsed().as_secs_f64()
            );
            at = w.hi;
            end(
                i,
                Run {
                    tokens: vec![last],
                    logits: vec![logits],
                    taps: Vec::new(),
                    routes: Vec::new(),
                    stores,
                    ple_ring,
                },
            )?;
        }
        let r = run_last(m, tok)?;
        end(ws.len(), r)
    }

    /// (q2): D3K's prefill in the selector region, the windows ([`windows`])
    /// by passes against by steps, each arm's gaps by ubatches; the last
    /// token, logits and every store at each window's end, and the step after
    /// the last, bit for bit. A window the two arms differ at is named, the
    /// first.
    fn pass_windows(m: &mut Qwen38Model) -> Result<bool, GateError> {
        let d3k = input_set(D3K)?;
        let (_, _, tok, prefill, _) = set_open((d3k.name, d3k.family), None)?;
        let n = prefill.len();
        let d1k = input_set(D1K)?;
        let dense_from = set_open((d1k.name, d1k.family), None)?.3.len();
        let ws = windows(n);
        let mut covered = Vec::new();
        for (i, w) in ws.iter().enumerate() {
            let here = edges(*w, (n, dense_from));
            println!(
                "(q2) window {i} [{}, {}): {} rows in {} passes; covers {}",
                w.lo,
                w.hi,
                w.hi - w.lo,
                (w.hi - w.lo).div_ceil(PASS_ROWS),
                here.iter().map(|e| e.name()).collect::<Vec<_>>().join(", ")
            );
            covered.extend(here);
        }
        if let Some(e) = EDGES.iter().find(|e| !covered.contains(e)) {
            return Err(format!(
                "(q2): no window covers the {} edge ({} ids, windows {:?})",
                e.name(),
                n,
                ws.map(|w| (w.lo, w.hi))
            )
            .into());
        }
        let mut steps = Vec::new();
        walk_windows(m, (&prefill, tok), &ws, Prompt38::Step, |_, r| {
            steps.push(r);
            Ok(())
        })?;
        let (mut ok, mut first) = (true, None);
        walk_windows(m, (&prefill, tok), &ws, Prompt38::Pass, |i, r| {
            let want = &steps[i];
            let (label, taps) = match ws.get(i) {
                Some(w) => (
                    format!("window {i} [{}, {}) by passes vs by steps", w.lo, w.hi),
                    true,
                ),
                None => (
                    format!("the step at {n} after the windows, passes vs steps"),
                    same_taps(&r, want),
                ),
            };
            let same = same_run(&label, &r, want, true) && taps;
            if !same {
                first.get_or_insert(i);
            }
            ok &= same;
            Ok(())
        })?;
        println!(
            "(q2) {} windows and the step after, passes vs steps: first differing {} {}",
            ws.len(),
            first.map_or("none".to_string(), |i| ws.get(i).map_or(
                "the step after the windows".to_string(),
                |w| format!("window {i} [{}, {})", w.lo, w.hi)
            )),
            verdict(ok)
        );
        Ok(ok)
    }

    // ------------------------------------------------------- (v) verify

    /// The rows the verifies feed, the first T of them a verify's, and the
    /// token of the step after a commit: the batch set's tokens, rotated
    /// past the prefix.
    fn verify_rows(toks: &[u32]) -> Result<([u32; ROWS], u32), GateError> {
        let t = |i: usize| -> Result<u32, GateError> {
            Ok(*toks
                .get(i % toks.len())
                .ok_or("the batch set holds no token")?)
        };
        Ok((
            [t(PREFIX)?, t(PREFIX + 1)?, t(PREFIX + 2)?, t(PREFIX + 3)?],
            t(PREFIX + 4)?,
        ))
    }

    /// A step's token and logits, or the error it failed with.
    type Stepped = Result<(u32, Vec<f32>), String>;

    /// What a run left after its last kept row: each row's token and logits
    /// (a verify's every row, a step run's every step), the stores and the
    /// PLE ring, the lane word, and the step after it.
    struct VRun {
        tokens: Vec<u32>,
        logits: Vec<Vec<f32>>,
        stores: Vec<Store38Host>,
        ple_ring: Vec<f32>,
        lane: u32,
        next: Stepped,
    }

    /// The step of `next` from where the model stands: its token and logits,
    /// or the error it failed with (the model reset behind it).
    fn next_step(m: &mut Qwen38Model, next: u32) -> Stepped {
        let r = m.step(&[next]).and_then(|t| Ok((t, m.logits()?)));
        r.map_err(|e| {
            let text = e.to_string();
            let _ = m.reset();
            text
        })
    }

    /// Where a (v) run stands before its rows: [`fresh`], then the prefix
    /// as graph steps or as one prompt by ubatches.
    #[derive(Clone, Copy)]
    enum Prefix<'a> {
        Steps(&'a [u32]),
        Gemm(&'a [u32]),
    }

    impl Prefix<'_> {
        fn feed(self, m: &mut Qwen38Model) -> Result<(), GateError> {
            fresh(m)?;
            m.set_mode(StepMode::Graph);
            match self {
                Prefix::Steps(t) => m.step(t)?,
                Prefix::Gemm(t) => m.prompt38(t, Prompt38::Gemm)?,
            };
            Ok(())
        }
    }

    /// Steps of `feeds` (each a run of rows), every row a step, after the
    /// prefix: the rows' tokens and logits, the stores, then the step of
    /// `next`.
    fn ref_run(
        m: &mut Qwen38Model,
        prefix: Prefix<'_>,
        feeds: &[&[u32]],
        next: u32,
    ) -> Result<VRun, GateError> {
        prefix.feed(m)?;
        let (mut tokens, mut logits) = (Vec::new(), Vec::new());
        for &t in feeds.iter().flat_map(|f| f.iter()) {
            tokens.push(m.step(&[t])?);
            logits.push(m.logits()?);
        }
        let (stores, ple_ring) = stores(m)?;
        let lane = m.body("ref_run")?.lane();
        Ok(VRun {
            tokens,
            logits,
            stores,
            ple_ring,
            lane,
            next: next_step(m, next),
        })
    }

    /// A verify of `rows` in `mode` from where the model stands, kept to its
    /// first `k` rows: its rows' tokens and logits, the host tier's services,
    /// host calls and `Cols` services during it, the stores after the
    /// commit, the lane word, then the step of `next` (when given).
    fn verify<const T: usize>(
        m: &mut Qwen38Model,
        rows: [u32; T],
        k: usize,
        mode: StepMode,
        next: Option<u32>,
    ) -> Result<(VRun, [u64; 3]), GateError> {
        m.set_mode(mode);
        let before = m.body("verify")?.hybrid().stats();
        let pos0 = m.pos();
        let tokens = m.step_rows::<T>(rows)?.to_vec();
        let logits = m.rows_logits::<T>()?.to_vec();
        let after = m.body("verify")?.hybrid().stats();
        let served = [
            after.served - before.served,
            after.host_calls - before.host_calls,
            after.cols_served - before.cols_served,
        ];
        m.rollback(pos0 + k as u32)?;
        m.keep_rows(KeptRows::prefix(k), PassKind::Pair)?;
        m.set_mode(StepMode::Graph);
        let (stores, ple_ring) = stores(m)?;
        let lane = m.body("verify")?.lane();
        let next = match next {
            Some(t) => next_step(m, t),
            None => Err("no step after".to_string()),
        };
        Ok((
            VRun {
                tokens,
                logits,
                stores,
                ple_ring,
                lane,
                next,
            },
            served,
        ))
    }

    /// The layers whose live stores differ at count `pos`, and whether the
    /// PLE rings' live slots do ((v)'s rule: the committed lane and the
    /// carry, the conv ring's eight positions before the count, the K/V
    /// planes' rows below it, the raw key ring's slots of the positions of the
    /// count's pool not yet complete, the pools complete at the count, the PLE
    /// ring's fourteen positions before the count).
    fn live_diff(a: &VRun, b: &VRun, pos: usize) -> (Vec<usize>, bool) {
        let conv_ch = 2 * K_HEADS * HEAD_V + V_HEADS * HEAD_V;
        let slots =
            |ring: usize, back: usize| (pos.saturating_sub(back)..pos).map(move |p| p % ring);
        let ring_same = |x: &[f32], y: &[f32], ring: usize, width: usize, back: usize| {
            x.len() == ring * width
                && y.len() == ring * width
                && slots(ring, back).all(|s| {
                    same_bits(
                        &x[s * width..(s + 1) * width],
                        &y[s * width..(s + 1) * width],
                    )
                })
        };
        // A plane of `heads` heads of `ctx` rows of `width` (`ctx` read off
        // its length), compared on the rows below the count.
        let rows_same = |x: &[u16], y: &[u16], heads: usize, width: usize| {
            let ctx = x.len() / (heads * width);
            x.len() == y.len()
                && x.len() == heads * ctx * width
                && pos <= ctx
                && (0..heads).all(|h| {
                    let at = h * ctx * width;
                    x[at..at + pos * width] == y[at..at + pos * width]
                })
        };
        let n = a.stores.len().max(b.stores.len());
        let layers = (0..n)
            .filter(|&l| match (a.stores.get(l), b.stores.get(l)) {
                (
                    Some(Store38Host::Rec {
                        state: s,
                        ring: r,
                        carry: c,
                    }),
                    Some(Store38Host::Rec {
                        state: s2,
                        ring: r2,
                        carry: c2,
                    }),
                ) => {
                    !(same_bits(s, s2)
                        && ring_same(r, r2, CONV_RING, conv_ch, 8)
                        && same_bits(c, c2))
                }
                (
                    Some(Store38Host::Qsa { k, v, ring, pooled }),
                    Some(Store38Host::Qsa {
                        k: k2,
                        v: v2,
                        ring: ring2,
                        pooled: pooled2,
                    }),
                ) => {
                    // A pool past the count is read only at a count that
                    // completes it, and that row writes it before its select.
                    let live = pos / POOL * IDX_DIM;
                    !(rows_same(k, k2, N_KV, HEAD)
                        && rows_same(v, v2, N_KV, HEAD)
                        && key_ring_live(ring, pos)
                            .is_some_and(|x| Some(x) == key_ring_live(ring2, pos))
                        && pooled.len() == pooled2.len()
                        && live <= pooled.len()
                        && pooled[..live] == pooled2[..live])
                }
                _ => true,
            })
            .collect();
        let ple = !ring_same(&a.ple_ring, &b.ple_ring, PLE_RING, STREAMS * HIDDEN, 14);
        (layers, ple)
    }

    /// `got` — a verify kept to `k` rows — against `want`, the steps of those
    /// rows: every row's token and logits `got` ran that `want` holds, the
    /// live stores, the lane word the gate computes (`want_lane`), and the
    /// step after.
    fn same_vrun(label: &str, got: &VRun, want: &VRun, pos: usize, want_lane: u32) -> bool {
        let n = got.tokens.len().min(want.tokens.len());
        let tokens = got.tokens[..n] == want.tokens[..n];
        let logits = (0..n).all(|r| same_bits(&got.logits[r], &want.logits[r]));
        let (layers, ple) = live_diff(got, want, pos);
        let lane = got.lane == want_lane;
        let next = match (&got.next, &want.next) {
            (Ok((t, l)), Ok((t2, l2))) => t == t2 && same_bits(l, l2),
            _ => false,
        };
        let ok = tokens && logits && layers.is_empty() && !ple && lane && next;
        println!(
            "verify {label}: rows {:?} vs steps {:?} ({n} compared), logits bit for bit: \
             {logits}; live stores differing at layers {layers:?}, PLE ring: {ple}; lane {} \
             (want {want_lane}, computed here); the step after: {} {}",
            got.tokens,
            want.tokens,
            got.lane,
            match (&got.next, &want.next) {
                (Ok((t, _)), Ok((t2, _))) => format!("{t} vs {t2}, logits bit for bit {next}"),
                (Err(e), _) => format!("FAILED: {e}"),
                (_, Err(e)) => format!("the reference FAILED: {e}"),
            },
            verdict(ok)
        );
        ok
    }

    /// The structure of the captured verify of `T` rows: the node count, its
    /// batch mem ops (the layers' `want_memops` and each PLE rows' arrival's
    /// wait), its copies (each arrival's), its argmax and handoff launches: one
    /// of the routed slots' count a layer, but for the `fused` layers whose
    /// gate·up reads the router's ids; and where its PLE products run.
    fn verify_structure<const T: usize>(
        m: &mut Qwen38Model,
        (want, want_memops): (usize, usize),
        fused: usize,
    ) -> Result<bool, GateError> {
        let nodes = m.capture_rows::<T>()?;
        let counted = m.body("verify_structure")?.verify_launches(T);
        let list = m.rows_graph_nodes::<T>()?;
        let kernel = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL;
        let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
        let ([_, b], other) = count_kinds(&list, [kernel, memop]);
        let named = |f: &dyn Fn(&str) -> bool| {
            list.iter()
                .filter(|n| n.kernel.as_ref().is_some_and(|k| f(&k.name)))
                .count()
        };
        let argmax = named(&|n| n.contains("argmax"));
        let cols = named(&|n| matches!(n, "ds41_ffn_handoff_10_cols" | "ds41_ffn_handoff_8_cols"));
        let one = named(&|n| n == "ds41_ffn_handoff_10");
        let layers = n_layer() - fused;
        let arrivals = shape().arrivals();
        let want_memops = want_memops + arrivals;
        let ok = nodes == want
            && counted == want
            && b == want_memops
            && other == arrivals
            && argmax == 1
            && cols == layers
            && one == 0;
        println!(
            "verify structure T={T}: graph_nodes={nodes} (want {want}; the program counts \
             {counted}) batch_mem_op={b} (want {want_memops}) other={other} (want {arrivals}: \
             the PLE rows' copy); argmax launches {argmax} (want 1: one head of {T} rows); \
             ds41_ffn_handoff_*_cols {cols} (want {layers}), ds41_ffn_handoff_10 {one} (want 0) \
             {}",
            verdict(ok)
        );
        let waits = m.rows_graph_waits::<T>()?;
        let ple = cfg()
            .ple
            .holds(&format!("verify T={T}"), m, (&list, &waits))?;
        Ok(ok & ple)
    }

    /// One verify of `T` rows kept to `k`, against `refs[k − 1]`: the case,
    /// its structure of services (`served` each, one a layer with a host
    /// leg), and a failed call named, not aborting.
    fn verify_case<const T: usize>(
        m: &mut Qwen38Model,
        toks: &[u32],
        rows: [u32; ROWS],
        next: u32,
        k: usize,
        refs: &[VRun],
        served_want: usize,
    ) -> Result<bool, GateError> {
        let label = format!("T={T} k={k}");
        let run = (|| -> Result<(VRun, [u64; 3], u32), GateError> {
            Prefix::Steps(&toks[..PREFIX]).feed(m)?;
            let c = m.body("verify_case")?.lane();
            let r: [u32; T] = std::array::from_fn(|i| rows[i]);
            let (v, served) = verify::<T>(m, r, k, StepMode::Graph, Some(next))?;
            Ok((v, served, c))
        })();
        let (v, served, c) = match run {
            Ok(x) => x,
            Err(e) => {
                println!("verify {label}: FAILED: {e} {}", verdict(false));
                m.reset()?;
                return Ok(false);
            }
        };
        let want = refs.get(k - 1).ok_or("a reference for every kept count")?;
        let mut ok = same_vrun(&label, &v, want, PREFIX + k, c);
        // Rows past k: the verify's own, against the steps of all four.
        let all = refs.last().ok_or("the reference of four rows")?;
        let rows_ok = v.tokens[..] == all.tokens[..T]
            && (0..T).all(|r| same_bits(&v.logits[r], &all.logits[r]));
        let services = served == [served_want as u64; 3];
        ok &= rows_ok && services;
        println!(
            "verify {label}: every row's token and logits bit for bit the steps' {rows_ok}; the \
             replay's services, host calls and Cols services {served:?} (want {served_want} \
             each: one go, one union call and one wait a layer with a host leg) {}",
            verdict(rows_ok && services)
        );
        Ok(ok)
    }

    fn verify_clause(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        let (rows, next) = verify_rows(toks)?;
        let mut ok = true;
        let want = (nodes_verify(m), memops());
        ok &= verify_structure::<2>(m, want, 0)?;
        ok &= verify_structure::<3>(m, want, 0)?;
        ok &= verify_structure::<4>(m, want, 0)?;
        let refs = (1..=ROWS)
            .map(|k| ref_run(m, Prefix::Steps(&toks[..PREFIX]), &[&rows[..k]], next))
            .collect::<Result<Vec<_>, _>>()?;
        for k in 1..=2 {
            ok &= verify_case::<2>(m, toks, rows, next, k, &refs, n_layer())?;
        }
        for k in 1..=3 {
            ok &= verify_case::<3>(m, toks, rows, next, k, &refs, n_layer())?;
        }
        for k in 1..=4 {
            ok &= verify_case::<4>(m, toks, rows, next, k, &refs, n_layer())?;
        }
        // A second verify after a commit: four rows kept to three, then four
        // more kept whole, the word on its one lane throughout.
        let want = ref_run(
            m,
            Prefix::Steps(&toks[..PREFIX]),
            &[&rows[..3], &rows[..]],
            next,
        )?;
        let chained = (|| -> Result<VRun, GateError> {
            Prefix::Steps(&toks[..PREFIX]).feed(m)?;
            verify::<4>(m, rows, 3, StepMode::Graph, None)?;
            Ok(verify::<4>(m, rows, 4, StepMode::Graph, Some(next))?.0)
        })();
        match chained {
            Ok(v) => {
                // The second verify's rows are the reference's last four.
                let (t, l) = (want.tokens[3..].to_vec(), want.logits[3..].to_vec());
                let tail = VRun {
                    tokens: t,
                    logits: l,
                    stores: want.stores,
                    ple_ring: want.ple_ring,
                    lane: want.lane,
                    next: want.next,
                };
                ok &= same_vrun("after a commit of 3, T=4 k=4", &v, &tail, PREFIX + 7, 0);
            }
            Err(e) => {
                println!("verify chained: FAILED: {e} {}", verdict(false));
                m.reset()?;
                ok = false;
            }
        }
        // Eager verify against the replay.
        let eager = (|| -> Result<(VRun, VRun), GateError> {
            fresh(m)?;
            m.step(&toks[..PREFIX])?;
            let g = verify::<4>(m, rows, 4, StepMode::Graph, Some(next))?.0;
            fresh(m)?;
            m.step(&toks[..PREFIX])?;
            let e = verify::<4>(m, rows, 4, StepMode::Eager, Some(next))?.0;
            Ok((e, g))
        })();
        match eager {
            Ok((e, g)) => {
                ok &= same_vrun("eager T=4 k=4 vs its replay", &e, &g, PREFIX + 4, g.lane);
            }
            Err(e) => {
                println!("verify eager: FAILED: {e} {}", verdict(false));
                m.reset()?;
                ok = false;
            }
        }
        ok &= verify_deep(m)?;
        ok &= verify_refusals(m, toks, rows)?;
        Ok(ok)
    }

    // ------------------------------------------------ (nw) the narrow arm

    /// [derived] Layer `l`'s band between the narrow arm and the f32 arm of a
    /// file whose mixes stay on f32 rows. `u` = [`U_BF16`]`/√7` is the RMS of
    /// a BF16 rounding over an octave, relative to the value.
    ///
    /// - A tensor-core product rounds its activation and its weight, `2u²` an
    ///   output (relative variance), one value's roundings independent of the
    ///   next's. A mixer's output takes five of them: v, q, k, the gate
    ///   (through the SiLU, slope [`SILU_WHITE`] at most) and the output
    ///   projection's own.
    /// - It rounds each block's scale as well. That is one draw a block, and
    ///   a tensor of one scale takes it as a gain of up to [`U_BF16`] on every
    ///   output, which no sum averages out: a block's gains add linearly. The
    ///   mixer's are v's (the RMS norm behind it takes it out but for its
    ///   epsilon, and position 0's rows are near that), the gate's (slope
    ///   [`SILU_GAIN`] at most) and the output's; the shared expert's are its
    ///   gate's, up's and down's; the next mix's norm takes them out of what
    ///   its block reads.
    /// - The routed experts read their rows as q8 of 32 values on either arm.
    ///   A distance `e` moves a code across its boundary with probability
    ///   `|Δ|/step`, by a whole step: variance `E|Δ|·step`, far above `e²`
    ///   for a small `e` ([`requant`]). They read the feed-forward row, then
    ///   the SwiGLU's, whose gate and up each pass the row's distance on:
    ///   `180u²`. The shared expert, narrow over the pairs of the same row,
    ///   comes to `27u²`, so the routed sum's is the block's bound at any
    ///   share of it.
    ///
    /// Layers add independently, `√(l + 1)`, as [`gemm_band`]'s and
    /// [`card_band`]'s do: 2.34e-2 at layer 0. The band holds the walk's sum;
    /// what one launch may owe is [`narrow38::launches_hold`]'s.
    fn narrow_band(l: usize) -> f64 {
        let u2 = U_BF16 * U_BF16 / 7.0;
        let white = SILU_WHITE * SILU_WHITE;
        let row = 2.0 * u2 * (3.0 + white + 1.0);
        let h = (white + 1.0) * (row + requant(row));
        let gains = (1.0 + SILU_GAIN + 1.0) * U_BF16;
        ((l + 1) as f64 * (h + requant(h) + gains * gains)).sqrt()
    }

    /// The largest factor by which a SiLU passes on a relative error of a
    /// gaussian input, over the input's scale: errors independent from value
    /// to value (`σ√E[silu'²]/√E[silu²]`), and one gain on every value
    /// (`√E[(x·silu')²]/√E[silu²]`). [derived: the two integrals, their
    /// maxima at a scale of 1.5 and 1]
    const SILU_WHITE: f64 = 1.033;
    const SILU_GAIN: f64 = 1.206;

    /// The variance a q8 activation of 32 values adds where its input moved by
    /// the relative variance `e2`: `E|Δ|·step` over gaussian rows, `E|Δ|` =
    /// √(2/π)·√e2 and the step the block's largest magnitude over 127, 2.347
    /// of its RMS in the mean of 32 values.
    fn requant(e2: f64) -> f64 {
        (2.0 / std::f64::consts::PI * e2).sqrt() * 2.347 / 127.0
    }

    /// (nw): with the narrow arm on, the step's and the verifies' node counts
    /// are the header's with the arm's packings, and the step's narrow launches
    /// the header's; every narrow launch of the batch set's steps is the f64
    /// product of its own BF16 operands ([`narrow38::launches_hold`]); eager
    /// steps are the graph steps' and a pass's bits, and a verify of 2, 3 and 4
    /// rows the steps'; the steps lie within [`narrow_band`] of the f32 arm's
    /// and are not its bits (the arm ran); off again, the steps are the f32
    /// arm's bits.
    fn narrow_arm(m: &mut Qwen38Model, toks: &[u32], wide: &Run) -> Result<bool, GateError> {
        m.set_narrow(true)?;
        let n = cfg().narrow;
        println!("narrow arm: {} packings (from the header)", n.packs);
        if n.mixes > 0 {
            return Err(format!(
                "the file holds {} narrow mixes, whose roundings narrow_band does not count \
                 (gate_qwen4exp_narrow runs such a file)",
                n.mixes
            )
            .into());
        }
        let mut ok = structure(m, n.nodes(shape().nodes_decode_narrow()))?;
        ok &= n.ran("step", &m.step_graph_nodes()?);
        ok &= narrow_launches(m, toks)?;
        let verify = (n.nodes(nodes_verify(m)), memops());
        ok &= verify_structure::<2>(m, verify, 0)?;
        ok &= verify_structure::<3>(m, verify, 0)?;
        ok &= verify_structure::<4>(m, verify, 0)?;
        let (one, eager) = paths(m, toks)?;
        ok &= one;
        let (rows, next) = verify_rows(toks)?;
        let refs = (1..=ROWS)
            .map(|k| ref_run(m, Prefix::Steps(&toks[..PREFIX]), &[&rows[..k]], next))
            .collect::<Result<Vec<_>, _>>()?;
        ok &= verify_case::<2>(m, toks, rows, next, 2, &refs, n_layer())?;
        ok &= verify_case::<3>(m, toks, rows, next, 3, &refs, n_layer())?;
        ok &= verify_case::<4>(m, toks, rows, next, 2, &refs, n_layer())?;
        ok &= verify_case::<4>(m, toks, rows, next, 4, &refs, n_layer())?;
        ok &= runs_within((&eager, wide), ("narrow arm", "f32 arm"), narrow_band);
        let ran = !same_bits(
            eager.logits.last().ok_or("no logits")?,
            wide.logits.last().ok_or("no logits")?,
        );
        m.set_narrow(false)?;
        let back = run_steps(m, toks, StepMode::Eager, true)?;
        let off = same_run("the f32 arm again", &back, wide, false);
        println!(
            "narrow arm: its last logits differ from the f32 arm's={ran}, off again the f32 arm's \
             bits={off} {}",
            verdict(ran && off)
        );
        Ok(ok && ran && off)
    }

    /// The narrow launches of each of `toks`' steps from [`fresh`], position 0
    /// first: it has no history, so what is off there is off in the walk
    /// itself. Position 0's are printed one by one.
    fn narrow_launches(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        let file = open_split()?;
        fresh(m)?;
        m.set_mode(StepMode::Eager);
        m.set_narrow_taps(true)?;
        let mut ok = true;
        for (t, &tok) in toks.iter().enumerate() {
            m.step(&[tok])?;
            let (gpu, _, b) = m.body_parts("narrow_launches")?;
            let sites = b.narrow_taps(gpu)?;
            let label = format!("position {t}");
            ok &= narrow38::launches_hold(&file, (&label, &sites), t == 0)?;
        }
        m.set_narrow_taps(false)?;
        m.set_mode(StepMode::Graph);
        Ok(ok)
    }

    /// (nwk): the narrow arm on the card plan, where a drafting server runs it,
    /// on a DFlash 2 server's load of two slots (its records hold a window's
    /// rows, [`Planned38::open_dflash2`]). A verify of [`PASS_ROWS`] rows, a DFlash 2
    /// window's, kept whole leaves every row's token and logits, every store
    /// and the step after it bit for bit the steps' of those rows on the same
    /// arm; one pass of the two slots' verify rows, half as many each after
    /// different prefixes, each row's token and logits and each slot's next
    /// step bit for bit the slot's own steps' ([`pass_rows`]). The steps are not
    /// the f32 arm's bits: the arm ran. The same two on the f32 arm under the
    /// resident bonus ([`BONUS`]), whose steps are not the bits without it.
    fn narrow_card(toks: &[u32]) -> Result<bool, GateError> {
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        let kv = (KvQ8::F16, KvHost::Off);
        let load = Planned38::open_dflash2;
        let Opened38 { model: mut m, plan } = open_ctx(Experts::Card, 2, CTX, ub, None, kv, load)?;
        m.add_slots(2)?;
        let (rows, next) = pass_ids(toks);
        let prefix = Prefix::Steps(&toks[..PREFIX]);
        m.set_narrow(true)?;
        let (mut ok, narrow) = pass_rows(&mut m, toks, "narrow card")?;
        m.set_narrow(false)?;
        m.select_slot(0)?;
        let wide = ref_run(&mut m, prefix, &[&rows], next)?;
        let apart = |arm: &VRun| -> Result<bool, GateError> {
            Ok(!same_bits(
                arm.logits.last().ok_or("no logits")?,
                wide.logits.last().ok_or("no logits")?,
            ))
        };
        let ran = apart(&narrow)?;
        println!(
            "narrow card: its last logits differ from the f32 arm's={ran} {}",
            verdict(ran)
        );
        ok &= ran;

        let (_, steered) = m.set_route_dials(&RouteDials::of(Some(BONUS), None))?;
        let want = steered_layers(&plan);
        let (held, bonus) = pass_rows(&mut m, toks, "bonus card")?;
        let ran = want == 0 || apart(&bonus)?;
        println!(
            "bonus card: {steered} layers steered (want {want}, the plan's with experts on both \
             sides), its last logits differ from those without the bonus={ran} {}",
            verdict(ran && steered == want)
        );
        Ok(ok && held && ran && steered == want)
    }

    /// The [`PASS_ROWS`] ids after the prefix, `toks` over again, and the one after them.
    fn pass_ids(toks: &[u32]) -> ([u32; PASS_ROWS], u32) {
        let t = |i: usize| toks[i % toks.len()];
        (
            std::array::from_fn(|i| t(PREFIX + i)),
            t(PREFIX + PASS_ROWS),
        )
    }

    /// [`narrow_card`]'s verify of [`PASS_ROWS`] rows and pass of two slots, on the arm the model
    /// stands on, against that arm's steps: whether they hold, and slot 0's steps.
    fn pass_rows(m: &mut Qwen38Model, toks: &[u32], what: &str) -> Result<(bool, VRun), GateError> {
        const HALF: usize = PASS_ROWS / 2;
        let t = |i: usize| toks[i % toks.len()];
        let (rows, next) = pass_ids(toks);
        let prefix = Prefix::Steps(&toks[..PREFIX]);
        m.select_slot(0)?;
        let want = ref_run(m, prefix, &[&rows], next)?;
        prefix.feed(m)?;
        let lane = m.body("pass_rows")?.lane();
        m.capture_rows::<PASS_ROWS>()?;
        let (got, _) = verify::<PASS_ROWS>(m, rows, PASS_ROWS, StepMode::Graph, Some(next))?;
        let label = format!("{what} T={PASS_ROWS}");
        let mut ok = same_vrun(&label, &got, &want, PREFIX + PASS_ROWS, lane);

        // The two slots: slot 1 stands one id further, on other rows.
        let feeds = [&toks[..PREFIX], &toks[..=PREFIX]];
        let of = |s: usize| -> [u32; HALF] { std::array::from_fn(|i| t(PREFIX + s + i)) };
        let mut solo = Vec::new();
        for (s, feed) in feeds.iter().enumerate() {
            m.select_slot(s)?;
            solo.push(ref_run(m, Prefix::Steps(feed), &[&of(s)], next)?);
        }
        for (s, feed) in feeds.iter().enumerate() {
            m.select_slot(s)?;
            Prefix::Steps(feed).feed(m)?;
        }
        let (a, b) = (of(0), of(1));
        let out = m.verify_slots(&[(0, &a), (1, &b)])?;
        let logits = m.slots_logits()?;
        m.commit_slots(&[HALF, HALF])?;
        for (s, want) in solo.iter().enumerate() {
            let at = s * HALF..(s + 1) * HALF;
            let ids = out.ids.get(at.clone()) == Some(&want.tokens[..]);
            let bits = logits.get(at).is_some_and(|r| {
                r.len() == HALF && r.iter().zip(&want.logits).all(|(x, y)| same_bits(x, y))
            });
            m.select_slot(s)?;
            let after = match (next_step(m, next), &want.next) {
                (Ok((x, l)), Ok((y, k))) => x == *y && same_bits(&l, k),
                _ => false,
            };
            println!(
                "{what}, one pass of two slots' {HALF} rows, slot {s}: ids={ids} \
                 logits={bits} next step={after}, bit for bit its own steps' {}",
                verdict(ids && bits && after)
            );
            ok &= ids && bits && after;
        }
        Ok((ok, want))
    }

    /// The deep verify: D3K's first [`DEEP`] prefill ids by one ubatch, then a
    /// verify of the next four kept to [`DEEP_KEPT`], against the steps of
    /// those rows; the pooled rows past the count poisoned, then the two
    /// steps after, the prefill's next ids.
    fn verify_deep(m: &mut Qwen38Model) -> Result<bool, GateError> {
        let (man, d3k) = input_manifest(D3K)?;
        let (_, _, prefill) = man.step()?;
        let ids = prefill
            .get(..DEEP + ROWS)
            .ok_or_else(|| format!("{d3k}: a prefill of {} ids", prefill.len()))?
            .to_vec();
        let (prefix, rows) = (Prefix::Gemm(&ids[..DEEP]), &ids[DEEP..]);
        let rows: [u32; ROWS] = std::array::from_fn(|i| rows[i]);
        let (next, then) = (rows[DEEP_KEPT], rows[DEEP_KEPT + 1]);
        let want = ref_run(m, prefix, &[&rows[..DEEP_KEPT]], next)?;
        let want_then = next_step(m, then);
        let run = (|| -> Result<(VRun, u32, Stepped), GateError> {
            prefix.feed(m)?;
            let c = m.body("verify_deep")?.lane();
            let mut v = verify::<4>(m, rows, DEEP_KEPT, StepMode::Graph, None)?.0;
            {
                let (gpu, _, b) = m.body_parts("verify_deep")?;
                b.poison_pools_from(gpu, (DEEP + DEEP_KEPT) / POOL, POOL_POISON)?;
            }
            v.next = next_step(m, next);
            let got_then = next_step(m, then);
            Ok((v, c, got_then))
        })();
        match run {
            Ok((v, c, got_then)) => {
                let mut ok = same_vrun(
                    &format!(
                        "deep at {DEEP}, T=4 k={DEEP_KEPT}, pool 513's row rejected, the pools \
                         past the count poisoned"
                    ),
                    &v,
                    &want,
                    DEEP + DEEP_KEPT,
                    c,
                );
                let then_ok = matches!(
                    (&got_then, &want_then),
                    (Ok((t, l)), Ok((t2, l2))) if t == t2 && same_bits(l, l2)
                );
                ok &= then_ok;
                println!(
                    "verify deep: the step after that (count {}, completing pool 513 again \
                     before its select): {} {}",
                    DEEP + DEEP_KEPT + 2,
                    match (&got_then, &want_then) {
                        (Ok((t, _)), Ok((t2, _))) => {
                            format!("{t} vs {t2}, logits bit for bit {then_ok}")
                        }
                        (Err(e), _) => format!("FAILED: {e}"),
                        (_, Err(e)) => format!("the reference FAILED: {e}"),
                    },
                    verdict(then_ok)
                );
                Ok(ok)
            }
            Err(e) => {
                println!("verify deep: FAILED: {e} {}", verdict(false));
                m.reset()?;
                Ok(false)
            }
        }
    }

    /// (v)'s refusals: a step while a verify waits, and a commit with no
    /// verify.
    fn verify_refusals(
        m: &mut Qwen38Model,
        toks: &[u32],
        rows: [u32; ROWS],
    ) -> Result<bool, GateError> {
        let mut ok = true;
        fresh(m)?;
        m.step(&toks[..PREFIX])?;
        m.step_rows::<2>([rows[0], rows[1]])?;
        let got = m.step(&[rows[2]]);
        let named = matches!(&got, Err(e) if e.to_string().contains("waits for its commit"));
        ok &= named;
        println!(
            "verify refusal: a step while the verify waits -> {} {}",
            match &got {
                Ok(t) => format!("accepted, next {t}"),
                Err(e) => e.to_string(),
            },
            verdict(named)
        );
        m.rollback(PREFIX as u32 + 2)?;
        m.keep_rows(KeptRows::prefix(2), PassKind::Pair)?;
        let got = m.rollback(PREFIX as u32);
        let named = matches!(&got, Err(e) if e.to_string().contains("with no verify waiting"));
        ok &= named;
        println!(
            "verify refusal: a commit back to {PREFIX} with no verify waiting -> {} {}",
            match &got {
                Ok(()) => "accepted".to_string(),
                Err(e) => e.to_string(),
            },
            verdict(named)
        );
        m.reset()?;
        Ok(ok)
    }

    // ------------------------------------------------- (h) the head of m rows

    /// (h): from the prefix, a head of two rows over the loaded lm_head,
    /// its input written from the host: two equal finite rows read back two
    /// equal tokens; then a NaN in row 0's input, then (the word cleared) in
    /// row 1's, and each readback is the head's fault, never a token: the
    /// [`FaultSite::Logit`] of a head that reads the f32 rows (the NaN makes
    /// that row's every logit NaN), the [`FaultSite::QuantColumn`] of a head
    /// that quantizes them to q8_1 first (a K-quant lm_head, whose quantizer
    /// refuses the NaN before any logit exists) — each launch after one
    /// that must have put its argmax's ticket count back. The head is built
    /// here, not reached through a verify, because the model path cannot
    /// plant one row alone: the head's mix checks every value it writes into
    /// the head's input and raises [`FaultSite::HcMix`] first, so a NaN
    /// upstream never reaches the logits as a Logit fault. Then, the word left
    /// raised, a verify of two rows: its head's readback carries the raised
    /// word, so the call is that fault and the model poisoned.
    fn head_rows(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        // The site the header's `output` type raises ([`Shape::head`]), never read off the loaded head.
        let site = if shape().head.quantizes {
            FaultSite::QuantColumn
        } else {
            FaultSite::Logit
        };
        let want = Fault::at(LAYER_HEAD, site);
        let (rows, _) = verify_rows(toks)?;
        fresh(m)?;
        m.step(&toks[..PREFIX])?;
        let mut ok = true;
        {
            let (gpu, w, b) = m.body_parts("head_rows")?;
            let mut head = Head::with_norm(gpu, w, b.head_eps(), 2, b.head_norm())?;
            let k = head.hidden();
            let row: Vec<f32> = (0..k)
                .map(|j| ((j * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            gpu.clear_fault()?;
            head.set_input(gpu, &[&row[..], &row[..]].concat())?;
            head.enqueue(gpu, w)?;
            let clean = head.tokens(gpu);
            let equal = matches!(&clean, Ok(t) if t.len() == 2 && t[0] == t[1]);
            ok &= equal;
            println!(
                "head rows: a head of 2 rows over the loaded lm_head, two equal finite rows -> {} \
                 (want two equal tokens) {}",
                match &clean {
                    Ok(t) => format!("tokens {t:?}"),
                    Err(e) => format!("error \"{e}\""),
                },
                verdict(equal)
            );
            for r in 0..2 {
                gpu.clear_fault()?;
                let mut x = [&row[..], &row[..]].concat();
                x[r * k] = f32::NAN;
                head.set_input(gpu, &x)?;
                head.enqueue(gpu, w)?;
                let got = head.tokens(gpu);
                let named = matches!(&got, Err(GpuError::Fault { fault, .. }) if *fault == want);
                ok &= named;
                println!(
                    "head rows: a head of 2 rows over the loaded lm_head, a NaN in row {r}'s input \
                     -> {} (want the output head's fault at site {}) {}",
                    match &got {
                        Ok(t) => format!("tokens {t:?}"),
                        Err(e) => format!("error \"{e}\""),
                    },
                    site.name(),
                    verdict(named)
                );
            }
        }
        let got = m.step_rows::<2>([rows[0], rows[1]]);
        let poisoned = m.poisoned();
        let carried = matches!(&got, Err(GpuError::Fault { fault, .. }) if *fault == want)
            && poisoned == Some(want);
        ok &= carried;
        println!(
            "head rows: the word left raised, a verify of 2 rows at {PREFIX} -> {}, poisoned {} \
             (want the output head's fault, and poisoned by it) {}",
            match &got {
                Ok(t) => format!("tokens {t:?}"),
                Err(e) => format!("error \"{e}\""),
            },
            poisoned.map_or_else(|| "none".to_string(), |f| f.to_string()),
            verdict(carried)
        );
        m.reset()?;
        Ok(ok)
    }

    /// A step `step_ahead` launched ahead, left unread when the generation
    /// stops on its answer. Clean, a save leaves it to the next `step_ahead`
    /// of that answer, which takes it. With a fault planted behind it
    /// (`GpuModel::plant_fault`), each call that hands the sequence on
    /// or moves it without a readback of its own (a save, a save on a lane,
    /// a rollback, a reset) fails with that fault and is poisoned by it
    /// before it saves or rewinds anything; the reset after it clears the
    /// model.
    fn ahead_fault(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        type Handoff = fn(
            &mut Qwen38Model,
            &bloomery_gpu::checkpoint::saved::SaveLane,
        ) -> Result<(), GpuError>;
        let want = Fault::at(LAYER_HEAD, FaultSite::Logit);
        let input = *toks.first().ok_or("ahead fault: no input token")?;
        m.set_mode(StepMode::Graph);
        fresh(m)?;
        let (answer, ahead) = m.step_ahead(input, 2)?;
        let saved = m.seq_save().map(drop);
        let bytes = m.seq_save_bytes()?;
        let lane = m.seq_lane(bytes)?;
        let (_, next) = m.step_ahead(answer, 2)?;
        let mut ok = ahead.launched && saved.is_ok() && next.took;
        println!(
            "ahead fault: the step of {answer} launched ahead ({}), a save -> {}, then the \
             step_ahead of {answer} took it ({}) (want launched, saved, taken) {}",
            ahead.launched,
            if saved.is_ok() { "saved" } else { "refused" },
            next.took,
            verdict(ok)
        );
        let handoffs: [(&str, Handoff); 4] = [
            ("a save", |m, _| m.seq_save().map(drop)),
            ("a save on a lane", |m, lane| {
                match m.seq_save_async(lane)? {
                    Ok((_, copy)) => copy.land().map(drop),
                    Err(room) => Err(GpuError::shape("ahead fault", format!("{room:?}"))),
                }
            }),
            ("a rollback", |m, _| m.rollback(1)),
            ("a reset", |m, _| m.reset()),
        ];
        for (name, handoff) in handoffs {
            fresh(m)?;
            let (_, ahead) = m.step_ahead(input, 2)?;
            m.plant_fault(want)?;
            let got = handoff(m, &lane);
            let named = matches!(&got, Err(GpuError::Fault { fault, .. }) if *fault == want)
                && m.poisoned() == Some(want);
            fresh(m)?;
            let cleared = m.poisoned().is_none() && m.gpu().fault()?.is_none();
            let pass = ahead.launched && named && cleared;
            ok &= pass;
            println!(
                "ahead fault: a fault behind the step launched ahead ({}), then {name} -> {}, \
                 then a reset clears it ({cleared}) (want the fault, poisoned by it) {}",
                ahead.launched,
                match &got {
                    Ok(()) => "done".to_string(),
                    Err(e) => format!("error \"{e}\""),
                },
                verdict(pass)
            );
        }
        Ok(ok)
    }

    // ------------------------------------------- (o) one owner of the position

    /// The calls (o) plants its failures on, each from position [`PREFIX`].
    #[derive(Clone, Copy)]
    enum Call {
        Step,
        Pass,
        Verify,
    }

    impl Call {
        fn name(self) -> &'static str {
            match self {
                Call::Step => "a graph step",
                Call::Pass => "an eager pass of 3 rows",
                Call::Verify => "a graph verify of 2 rows",
            }
        }

        /// The call at [`PREFIX`]: its last row's token.
        fn run(self, m: &mut Qwen38Model, toks: &[u32], rows: [u32; 2]) -> Result<u32, GpuError> {
            match self {
                Call::Step => m.step(&toks[PREFIX..PREFIX + 1]),
                Call::Pass => m.prompt38(&toks[PREFIX..PREFIX + 3], Prompt38::Pass),
                Call::Verify => m.step_rows::<2>(rows).map(|t| t[1]),
            }
        }
    }

    /// What a clean call left: its last row's token and logits, the PLE
    /// rows its fill named, and every store with the PLE ring after it (a
    /// verify's after its commit of both rows).
    struct Owned {
        token: u32,
        logits: Vec<f32>,
        rows: Vec<u32>,
        stores: Vec<Store38Host>,
        ple_ring: Vec<f32>,
    }

    /// The call `c` that just returned `token`, read back.
    fn owned(m: &mut Qwen38Model, c: Call, token: u32) -> Result<Owned, GateError> {
        let rows = m.body("owned")?.ple_rows().to_vec();
        let logits = match c {
            Call::Verify => {
                let [_, last] = m.rows_logits::<2>()?;
                m.rollback(PREFIX as u32 + 2)?;
                m.keep_rows(KeptRows::prefix(2), PassKind::Pair)?;
                last
            }
            Call::Step | Call::Pass => m.logits()?,
        };
        let (stores, ple_ring) = stores(m)?;
        Ok(Owned {
            token,
            logits,
            rows,
            stores,
            ple_ring,
        })
    }

    /// [`fresh`], the prefix as graph steps, then the call `c`.
    fn clean_call(
        m: &mut Qwen38Model,
        c: Call,
        toks: &[u32],
        rows: [u32; 2],
    ) -> Result<Owned, GateError> {
        Prefix::Steps(&toks[..PREFIX]).feed(m)?;
        let token = c.run(m, toks, rows)?;
        owned(m, c, token)
    }

    /// `got` against the clean call `want`, bit for bit: a line's tail.
    fn same_owned(got: &Owned, want: &Owned) -> (bool, String) {
        let logits = same_bits(&got.logits, &want.logits);
        let rows = got.rows == want.rows && !got.rows.is_empty();
        let layers: Vec<usize> = (0..got.stores.len().max(want.stores.len()))
            .filter(|&l| match (got.stores.get(l), want.stores.get(l)) {
                (Some(x), Some(y)) => !x.same_bits(y),
                _ => true,
            })
            .collect();
        let ring = same_bits(&got.ple_ring, &want.ple_ring);
        let ok = got.token == want.token && logits && rows && layers.is_empty() && ring;
        (
            ok,
            format!(
                "token {} (clean {}), logits bit for bit: {logits}, PLE rows equal: {rows}, \
                 stores differing at layers {layers:?}, PLE ring equal: {ring}",
                got.token, want.token
            ),
        )
    }

    fn text<T: std::fmt::Display>(r: &Result<T, GpuError>) -> String {
        match r {
            Ok(t) => format!("accepted ({t})"),
            Err(e) => format!("error \"{e}\""),
        }
    }

    /// (o) for the call `c`: a failure before its launch, then one after.
    fn owner_call(
        m: &mut Qwen38Model,
        c: Call,
        toks: &[u32],
        rows: [u32; 2],
    ) -> Result<bool, GateError> {
        let clean = clean_call(m, c, toks, rows)?;
        let at = PREFIX as u32;

        Prefix::Steps(&toks[..PREFIX]).feed(m)?;
        let lane = m.body("owner")?.lane();
        m.body_parts("owner")?.2.plant_before_launch();
        let first = c.run(m, toks, rows);
        let (pos, lane_after) = (m.pos(), m.body("owner")?.lane());
        let failed = matches!(&first, Err(e)
            if e.to_string().contains("the planted failure before the launch"));
        let again = c.run(m, toks, rows);
        let (rerun_ok, rerun) = match &again {
            Ok(t) => same_owned(&owned(m, c, *t)?, &clean),
            Err(_) => (false, String::new()),
        };
        let before_ok = failed
            && pos == at
            && lane_after == lane
            && m.poisoned().is_none()
            && again.is_ok()
            && rerun_ok;
        println!(
            "position owner, {}: a failure before the launch at {at}: {} at position {pos} (want \
             {at}), lane {lane_after} (want {lane}); the call again: {} {rerun} {}",
            c.name(),
            text(&first),
            text(&again),
            verdict(before_ok)
        );

        Prefix::Steps(&toks[..PREFIX]).feed(m)?;
        m.body_parts("owner")?.2.plant_after_launch();
        let first = c.run(m, toks, rows);
        let pos = m.pos();
        let failed = matches!(&first, Err(e)
            if e.to_string().contains("the planted failure after the launch"));
        let kept = m.body("owner")?.kept(at, pos);
        let step = m.step(&toks[PREFIX..PREFIX + 1]);
        let refused = matches!(&step, Err(e)
            if e.to_string().contains("failed after its chain was launched"));
        let (pos_step, poisoned) = (m.pos(), m.poisoned());
        let back = clean_call(m, c, toks, rows)?;
        let (back_ok, back_line) = same_owned(&back, &clean);
        let after_ok = failed
            && pos == at
            && kept.at < at
            && refused
            && pos_step == at
            && poisoned.is_none()
            && back_ok;
        println!(
            "position owner, {}: a failure after the launch at {at}: {} at position {pos} (want \
             {at}); a cut keeps {} ({kept}, want under {at}); a step at {at}: {} (want refused \
             by name), position {pos_step}; after reset the call again: {back_line} {}",
            c.name(),
            text(&first),
            kept.at,
            text(&step),
            verdict(after_ok)
        );
        m.reset()?;
        Ok(before_ok && after_ok)
    }

    /// (o): each call's failures, before and after its launch.
    fn position_owner(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        let (rows, _) = verify_rows(toks)?;
        let rows = [rows[0], rows[1]];
        let mut ok = true;
        for c in [Call::Step, Call::Pass, Call::Verify] {
            ok &= owner_call(m, c, toks, rows)?;
        }
        Ok(ok)
    }

    // ------------------------------------------------ (g) the ubatch walk

    /// Route tap rows the batch set's walks arm: more than its five, so a
    /// read of more positions than a walk ran finds rows to read.
    const TAP_ROWS: usize = 128;

    /// Positions the free arm asks its taps for, past the five it walked.
    const TAP_ASK: usize = 100;

    /// PIN(2026-09-28): the ubatch walk's distance from the pass per layer, as
    /// the error model gives it: a q8 activation of 32 values moves a
    /// block's RMS by at most `rounding::q8_32_rel` = 1.2858e-2 of it (the
    /// largest crest, √32); a projection passes that relative error to its
    /// output. A layer's stream gains it from four projections in series
    /// whose outputs join the stream — the mixer's input and output
    /// projections, the shared expert's gate·up and down — √4 of it
    /// independent, 2.572e-2 a layer (the mixes' down and up reach the
    /// stream through σ, whose slope is at most ¼, and add under 4 %); layers
    /// add independently, so layer `l`'s output and store sit within
    /// √(l + 1) · 2.572e-2 of the pass's where both take the same experts;
    /// the head reads the last layer's, √48 · 2.572e-2 = 0.178.
    fn gemm_band(l: usize) -> f64 {
        let q = q8_32_rel();
        ((l + 1) as f64).sqrt() * 2.0 * q
    }

    /// The deviation of `v` about its mean: the spread a ranking reads (a
    /// common offset moves no rank).
    fn spread(v: &[f32]) -> f64 {
        let n = v.len().max(1) as f64;
        let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        (v.iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    }

    /// Each layer's relative distance between two runs' live stores at count
    /// `pos` — the committed lane with the rows its carry holds taken in
    /// ([`Store38Host::live_lane`]: a ubatch walk leaves the lane at its last
    /// chunk's start and the rows past it in the carry, where the pass takes
    /// every row into the lane) and the conv ring, the K/V planes' rows below
    /// the count, the raw key ring's live slots ([`key_ring_live`]) and the
    /// pools complete at it — and the PLE
    /// rings'. Rows past the count hold [`PLANE_FILL`] in both and would only
    /// dilute the distance.
    fn live_rel(a: &Run, b: &Run, pos: usize) -> Result<(Vec<f64>, f64), GateError> {
        let at = u32::try_from(pos)?;
        let f = |v: &[u16]| -> Vec<f32> { v.iter().map(|&h| half_to_f32(h)).collect() };
        let rows = |x: &[u16], heads: usize, width: usize| -> Vec<f32> {
            let ctx = x.len() / (heads * width).max(1);
            (0..heads)
                .flat_map(|h| {
                    let at = h * ctx * width;
                    f(&x[at..at + pos.min(ctx) * width])
                })
                .collect()
        };
        let layers = a
            .stores
            .iter()
            .zip(&b.stores)
            .map(|pair| match pair {
                (Store38Host::Rec { ring: r, .. }, Store38Host::Rec { ring: r2, .. }) => {
                    let live = |s: &Store38Host, ring: &[f32]| -> Vec<f32> {
                        let lane = s.live_lane(at).unwrap_or_default();
                        lane.into_iter().chain(ring.iter().copied()).collect()
                    };
                    rel(&live(pair.0, r), &live(pair.1, r2))
                }
                (
                    Store38Host::Qsa { k, v, ring, pooled },
                    Store38Host::Qsa {
                        k: k2,
                        v: v2,
                        ring: ring2,
                        pooled: pooled2,
                    },
                ) => {
                    let (Some(kr), Some(kr2)) =
                        (key_ring_live(ring, pos), key_ring_live(ring2, pos))
                    else {
                        return f64::INFINITY;
                    };
                    let live = (pos / POOL * IDX_DIM).min(pooled.len()).min(pooled2.len());
                    let x: Vec<f32> = [
                        rows(k, N_KV, HEAD),
                        rows(v, N_KV, HEAD),
                        f(&kr),
                        f(&pooled[..live]),
                    ]
                    .concat();
                    let y: Vec<f32> = [
                        rows(k2, N_KV, HEAD),
                        rows(v2, N_KV, HEAD),
                        f(&kr2),
                        f(&pooled2[..live]),
                    ]
                    .concat();
                    rel(&x, &y)
                }
                _ => f64::INFINITY,
            })
            .collect();
        Ok((layers, rel(&a.ple_ring, &b.ple_ring)))
    }

    /// The ubatch walk of `toks` from [`fresh`] with its route taps armed
    /// at [`TAP_ROWS`] and, when `plant` is given, the routes of its
    /// positions planted (`Body38::plant_ubatch_routes`): the run and the
    /// taps of its positions. The taps and the plant stay as they are.
    fn gemm_walk(
        m: &mut Qwen38Model,
        toks: &[u32],
        plant: Option<&[Vec<RouteTap>]>,
    ) -> Result<(Run, Vec<Vec<RouteTap>>), GateError> {
        fresh(m)?;
        {
            let (gpu, _, b) = m.body_parts("gemm_walk")?;
            b.set_ubatch_route_taps(gpu, TAP_ROWS)?;
            b.plant_ubatch_routes(gpu, plant.map(|r| (0, r)))?;
        }
        let last = m.prompt38(toks, Prompt38::Gemm)?;
        let logits = m.logits()?;
        let routes = {
            let (gpu, _, b) = m.body_parts("gemm_walk")?;
            b.ubatch_route_taps(gpu, 0, toks.len())?
        };
        let (stores, ple_ring) = stores(m)?;
        let run = Run {
            tokens: vec![last],
            logits: vec![logits],
            taps: Vec::new(),
            routes: Vec::new(),
            stores,
            ple_ring,
        };
        Ok((run, routes))
    }

    /// The route taps off and no route planted.
    fn gemm_taps_off(m: &mut Qwen38Model) -> Result<(), GateError> {
        let (gpu, _, b) = m.body_parts("gemm_taps_off")?;
        b.set_ubatch_route_taps(gpu, 0)?;
        b.plant_ubatch_routes(gpu, None)?;
        Ok(())
    }

    /// Two runs' last tokens and logits and every store bit for bit.
    fn same_last(a: &Run, b: &Run) -> bool {
        a.tokens.last() == b.tokens.last()
            && same_bits(
                a.logits.last().map_or(&[][..], |v| &v[..]),
                b.logits.last().map_or(&[][..], |v| &v[..]),
            )
            && store_diff(a, b) == (Vec::new(), false)
    }

    /// Each flip of one run's routes (`ours`, `[token][layer]`) against
    /// another's (`theirs`, the reference), judged as (g)'s free arm judges
    /// them, and the tally.
    struct FlipTally {
        /// Each flip, its pair cap ([`flip::flip_cap`]) and its margin bound
        /// ([`flip::margin_cap`]).
        flips: Vec<(Flip, f64, f64)>,
        refused: usize,
        first: usize,
        wide: usize,
        smallest: f64,
    }

    impl FlipTally {
        /// Every flip allowed by the pair rule, none first on its path at a
        /// wide margin.
        fn ok(&self) -> bool {
            self.refused == 0 && self.wide == 0
        }

        /// Whether a flip lies on the path of position `t`'s last layer: at
        /// any layer, at `t` or before.
        fn on_path(&self, t: usize) -> bool {
            self.flips.iter().any(|(f, _, _)| f.token <= t)
        }
    }

    /// The flips of `ours` against `theirs` (each `[token][layer]`), each
    /// printed with `arm`: excused by the pair rule under [`flip::flip_cap`] and,
    /// where no earlier flip lies on its path, only at a gap within
    /// [`flip::margin_cap`], both at the layer's `band`. Past an earlier flip,
    /// when `undone` is given (`ours`' run with `theirs`' routes taken), the
    /// cap holds each pair's error in `undone`'s row ([`Flip::allowed_past`]);
    /// without it, the pair's own error.
    fn judge_flips(
        arm: &str,
        ours: &[Vec<RouteTap>],
        theirs: &[Vec<RouteTap>],
        undone: Option<&[Vec<RouteTap>]>,
        band: fn(usize) -> f64,
    ) -> FlipTally {
        fn row(r: &[Vec<RouteTap>], t: usize, l: usize) -> &[f32] {
            r.get(t)
                .and_then(|ls| ls.get(l))
                .map_or(&[][..], |x| &x.logits[..])
        }
        let mut flips = Vec::new();
        for (t, (ours, theirs)) in ours.iter().zip(theirs).enumerate() {
            for (l, (o, p)) in ours.iter().zip(theirs).enumerate() {
                let ids: Vec<i32> = p.ids.iter().map(|&e| e as i32).collect();
                let margin = flip::margin(&p.logits, &ids);
                if let Some(f) =
                    Flip::between((l, t), (&o.ids, &o.logits), (&ids, &p.logits), margin)
                {
                    let b = band(l);
                    flips.push((
                        f,
                        flip::flip_cap(b, &p.logits),
                        flip::margin_cap(b, &p.logits),
                    ));
                }
            }
        }
        let (mut refused, mut first, mut wide) = (0usize, 0usize, 0usize);
        for (f, cap, bound) in &flips {
            let prior = flips
                .iter()
                .any(|(g, _, _)| g.layer < f.layer && g.token <= f.token);
            let widest = f
                .pairs
                .iter()
                .map(|p| p.2)
                .fold(f64::NEG_INFINITY, f64::max);
            let at_wide = !prior && (widest > *bound || widest.is_nan());
            let past = undone
                .filter(|_| prior)
                .map(|u| (row(u, f.token, f.layer), row(theirs, f.token, f.layer)));
            let (allowed, line) = match past {
                Some(rows) => (f.allowed_past(*cap, rows), f.line_past(arm, *cap, rows)),
                None => (f.allowed(*cap), f.line(arm, *cap)),
            };
            refused += usize::from(!allowed);
            first += usize::from(!prior);
            wide += usize::from(at_wide);
            println!(
                "{line}; {}",
                if past.is_some() {
                    "past an earlier flip on its path: the cap holds the error with the flips \
                     undone (margin rule not applied)"
                        .to_owned()
                } else if prior {
                    "past an earlier flip on its path (margin rule not applied)".to_owned()
                } else {
                    format!(
                        "first on its path: widest gap {widest:.3e} (margin bound {bound:.3e}) {}",
                        if at_wide {
                            "FAIL: a flip at a wide margin"
                        } else {
                            "within"
                        }
                    )
                }
            );
        }
        let smallest = flips
            .iter()
            .map(|(f, _, _)| f.margin)
            .fold(f64::INFINITY, f64::min);
        FlipTally {
            flips,
            refused,
            first,
            wide,
            smallest,
        }
    }

    /// (g) on the batch set, the free arm: the ubatch walk ([`gemm_walk`],
    /// its own routing), then the pass (by passes from [`fresh`]), the walk
    /// against the pass and ik — the last argmax equal to ik's; every route
    /// tap the top ten of its own logits; its logits and stores printed (its
    /// flips are judged after the forced arm, [`gemm_free_flips`]). Around
    /// it: a read of the taps past the walk's positions refused by name; the
    /// reset before the pass leaving no split behind; a walk of more rows
    /// than the armed taps refused before it moves anything. Returns the
    /// pass's run and the walk's route taps.
    fn gemm_free(
        m: &mut Qwen38Model,
        man: &RefManifest,
        toks: &[u32],
    ) -> Result<(bool, Run, Vec<Vec<RouteTap>>), GateError> {
        let n = toks.len();
        let (free, routes) = gemm_walk(m, toks, None)?;
        let (ask, split) = {
            let (gpu, _, b) = m.body_parts("gemm_free")?;
            (b.ubatch_route_taps(gpu, 0, TAP_ASK), b.ubatch_split())
        };
        gemm_taps_off(m)?;
        let pass_run = run_pass(m, toks)?;
        let after = m.body("gemm_free")?.ubatch_split();
        let pass = &pass_run;
        let vocab = m.body("gemm_free")?.vocab();
        let (last, top) = (free.tokens[0], argmax(&free.logits[0]));
        let (ik_ok, ik_text) = ik_argmax(man, vocab, "(g) free: the last argmax", top)?;
        let mut ok = ik_ok && last == top;
        println!(
            "gemm free: last argmax ours={top} (returned {last}) ik={ik_text} (the pass's {:?}) {}",
            pass.tokens,
            verdict(ik_ok && last == top)
        );
        ok &= ik_argmax_fx(vocab, "(g) free: the last argmax", top)?;
        let want = format!("the last ubatch walk ran 0..{n}");
        let named = matches!(&ask, Err(e) if e.to_string().contains(&want));
        ok &= named;
        println!(
            "gemm taps: taps armed at {TAP_ROWS} rows, a walk of {n}, a read of {TAP_ASK} \
             positions -> {} (want an error naming {want:?}) {}",
            match &ask {
                Ok(r) => format!("accepted, {} rows", r.len()),
                Err(e) => e.to_string(),
            },
            verdict(named)
        );
        let inconsistent: Vec<(usize, usize)> = routes
            .iter()
            .enumerate()
            .flat_map(|(t, ls)| {
                ls.iter()
                    .enumerate()
                    .filter(|(_, r)| {
                        r.logits.len() != N_EXPERT
                            || !flip::picks_its_top(&r.ids, &r.logits, N_USED)
                    })
                    .map(move |(l, _)| (l, t))
            })
            .collect();
        let taps_ok = routes.len() == n
            && routes.iter().all(|ls| ls.len() == n_layer())
            && inconsistent.is_empty();
        ok &= taps_ok;
        println!(
            "gemm free: route taps of {} tokens, those not the top {N_USED} of their own logits: \
             {} {:?} {}",
            routes.len(),
            inconsistent.len(),
            &inconsistent[..inconsistent.len().min(8)],
            verdict(taps_ok)
        );
        let (layers, ple) = live_rel(&free, pass, n)?;
        let shown: Vec<usize> = (0..layers.len())
            .filter(|l| l % 8 == 0 || l + 1 == n_layer())
            .collect();
        println!(
            "gemm free: last logits' distance from the pass's {:.3e}, stores' at layers {shown:?} \
             {:?}, PLE ring {ple:.3e} (printed: the flips move them; the forced arm holds the \
             bands)",
            rel(&free.logits[0], pass.logits.last().ok_or("no pass logits")?),
            shown
                .iter()
                .map(|&l| format!("{:.3e}", layers[l]))
                .collect::<Vec<_>>()
        );
        let split_ok = split.is_some() && after.is_none();
        ok &= split_ok;
        println!(
            "gemm split: the walk's {split:?}, after reset and a pass {after:?} (want Some, then \
             None) {}",
            verdict(split_ok)
        );
        ok &= gemm_taps_first(m, toks, &free)?;
        Ok((ok, pass_run, routes))
    }

    /// (g) on the batch set, the free arm's flips (`free`, its route taps)
    /// against the pass's routing (`eager`, the eager steps' taps, bit for
    /// bit the pass's): each excused by the pair rule under
    /// [`flip::flip_cap`]; where no earlier flip lies on its path, only at a
    /// gap within [`flip::margin_cap`]; past one, the cap holding each pair's
    /// error in the forced arm's router row (`forced`: the same walk on the
    /// pass's routes, so our rounding without the earlier flip's cascade,
    /// [`Flip::allowed_past`]).
    fn gemm_free_flips(free: &[Vec<RouteTap>], forced: &[Vec<RouteTap>], eager: &Run) -> bool {
        let tally = judge_flips("gemm", free, &eager.routes, Some(forced), gemm_band);
        let ok = tally.ok();
        println!(
            "gemm free: {} flip(s) against the pass's routing, {} allowed by the pair rule; {} \
             first on their path, {} of them at a wide margin; the smallest pass margin that \
             flipped {:.3e} {}",
            tally.flips.len(),
            tally.flips.len() - tally.refused,
            tally.first,
            tally.wide,
            tally.smallest,
            verdict(ok)
        );
        ok
    }

    /// (g): with the route taps armed at fewer rows than the batch set's,
    /// its ubatch walk is refused by name before it moves anything — the
    /// position kept, the model not poisoned — and the same call with the
    /// taps off leaves the free walk's (`free`, from [`fresh`]) last token,
    /// logits and every store bit for bit.
    fn gemm_taps_first(m: &mut Qwen38Model, toks: &[u32], free: &Run) -> Result<bool, GateError> {
        let short = toks.len() - 2;
        fresh(m)?;
        {
            let (gpu, _, b) = m.body_parts("gemm_taps_first")?;
            b.set_ubatch_route_taps(gpu, short)?;
        }
        let got = m.prompt38(toks, Prompt38::Gemm);
        let named = matches!(&got, Err(e) if e.to_string().contains("armed route tap rows"));
        let pos = m.pos();
        let kept = pos == 0 && m.poisoned().is_none();
        gemm_taps_off(m)?;
        let (same, again_text) = match m.prompt38(toks, Prompt38::Gemm) {
            Ok(last) => {
                let logits = m.logits()?;
                let (stores, ple_ring) = stores(m)?;
                let r = Run {
                    tokens: vec![last],
                    logits: vec![logits],
                    taps: Vec::new(),
                    routes: Vec::new(),
                    stores,
                    ple_ring,
                };
                (same_last(&r, free), format!("token {last}"))
            }
            Err(e) => (false, format!("error \"{e}\"")),
        };
        let p = named && kept && same;
        println!(
            "gemm taps first: taps armed at {short} rows, a ubatch of {} -> {}; position {pos}, \
             not poisoned (kept: {kept}); the same call with the taps off: {again_text}, the \
             free walk's last token, logits and every store bit for bit: {same} {}",
            toks.len(),
            match &got {
                Ok(t) => format!("accepted, next {t}"),
                Err(e) => e.to_string(),
            },
            verdict(p)
        );
        Ok(p)
    }

    /// (g) on the batch set, the forced arm: the ubatch walk with the pass's
    /// own routes planted (`eager`'s taps, `Body38::plant_ubatch_routes`), so
    /// no token's experts can differ from the pass's and the error model
    /// alone separates the two: every tapped id the pass's; the last argmax
    /// equal to ik's; the last logits within [`gemm_band`] of the head, and
    /// every layer's live store and the PLE ring within [`gemm_band`] of the
    /// pass's, with no layer excused; the router's own logits against the
    /// pass's printed per layer (the input [`flip::margin_cap`] is derived from).
    /// Returns its route taps, the free arm's flips undone ([`gemm_free_flips`]).
    fn gemm_forced(
        m: &mut Qwen38Model,
        man: &RefManifest,
        toks: &[u32],
        (eager, pass): (&Run, &Run),
    ) -> Result<(bool, Vec<Vec<RouteTap>>), GateError> {
        let n = toks.len();
        let walk = gemm_walk(m, toks, Some(&eager.routes));
        gemm_taps_off(m)?;
        let (forced, routes) = walk?;
        let mut taken = 0usize;
        let mut other = Vec::new();
        for (t, (ours, theirs)) in routes.iter().zip(&eager.routes).enumerate() {
            for (l, (o, p)) in ours.iter().zip(theirs).enumerate() {
                if o.ids == p.ids {
                    taken += 1;
                } else {
                    other.push((l, t));
                }
            }
        }
        let cells = n * n_layer();
        let ids_ok = routes.len() == n && taken == cells;
        let mut ok = ids_ok;
        println!(
            "gemm forced: the planted routes' ids taken at {taken} of {cells} (layer, position) \
             cells, others {:?} {}",
            &other[..other.len().min(8)],
            verdict(ids_ok)
        );
        let vocab = m.body("gemm_forced")?.vocab();
        let (last, top) = (forced.tokens[0], argmax(&forced.logits[0]));
        let (ik_ok, ik_text) = ik_argmax(man, vocab, "(g) forced: the last argmax", top)?;
        let argmax_ok = ik_ok && last == top;
        ok &= argmax_ok;
        ok &= ik_argmax_fx(vocab, "(g) forced: the last argmax", top)?;
        let logits_rel = rel(
            &forced.logits[0],
            pass.logits.last().ok_or("no pass logits")?,
        );
        let head_band = gemm_band(n_layer() - 1);
        let logits_ok = logits_rel <= head_band;
        ok &= logits_ok;
        println!(
            "gemm forced: last argmax ours={top} (returned {last}) ik={ik_text}; last logits' \
             distance from the pass's {logits_rel:.3e} (band {head_band:.3e}) {}",
            verdict(argmax_ok && logits_ok)
        );
        let (layers, ple) = live_rel(&forced, pass, n)?;
        let mut past = Vec::new();
        for (l, &e) in layers.iter().enumerate() {
            let over = e > gemm_band(l) || e.is_nan();
            if over {
                past.push(l);
            }
            if l % 8 == 0 || l + 1 == layers.len() || over {
                println!(
                    "gemm forced: layer {l} store distance {e:.3e} (band {:.3e})",
                    gemm_band(l)
                );
            }
        }
        let ple_band = gemm_band(ple_layer()?);
        let ple_ok = ple <= ple_band;
        let stores_ok = layers.len() == n_layer() && past.is_empty() && ple_ok;
        ok &= stores_ok;
        println!(
            "gemm forced: every layer's store within its band, past it at {past:?}; PLE ring \
             {ple:.3e} (band {:.3e}) {}",
            ple_band,
            verdict(stores_ok)
        );
        let (mut worst, mut wl, mut peak) = (0.0f64, 0usize, 0.0f64);
        for l in 0..n_layer() {
            let (mut rel_l, mut peak_l) = (0.0f64, 0.0f64);
            for (ours, theirs) in routes.iter().zip(&eager.routes) {
                let (Some(o), Some(p)) = (ours.get(l), theirs.get(l)) else {
                    continue;
                };
                let d: Vec<f32> = o.logits.iter().zip(&p.logits).map(|(a, b)| a - b).collect();
                let s = spread(&p.logits).max(f64::MIN_POSITIVE);
                rel_l = rel_l.max(spread(&d) / s);
                let dm = d.iter().map(|&x| f64::from(x)).sum::<f64>() / d.len().max(1) as f64;
                let pk = d
                    .iter()
                    .map(|&x| (f64::from(x) - dm).abs())
                    .fold(0.0, f64::max);
                peak_l = peak_l.max(pk / s);
            }
            if rel_l / gemm_band(l) > worst {
                (worst, wl) = (rel_l / gemm_band(l), l);
            }
            peak = peak.max(peak_l / (3.0 * gemm_band(l)));
            if l % 8 == 0 || l + 1 == n_layer() {
                println!(
                    "gemm forced: layer {l} router logits' error over their spread, worst over \
                     positions {rel_l:.3e} (the input's band {:.3e}); peak {peak_l:.3e} (the margin \
                     rule's three deviations {:.3e})",
                    gemm_band(l),
                    3.0 * gemm_band(l)
                );
            }
        }
        println!(
            "gemm forced: router logits' error over [`gemm_band`], worst {worst:.3} at layer \
             {wl}; peak error over three deviations, worst {peak:.3} (printed: [`margin_cap`]'s \
             premise, 1 or under where it holds)"
        );
        Ok((ok, routes))
    }

    /// (g) `auto` on the batch set's five positions — below
    /// `Prompt38::GEMM_FROM`, so the pass — from [`fresh`]: the pass's last
    /// token, logits and every store bit for bit (`prompt38` runs the path
    /// `Prompt38::resolve` names; an `auto` it returned would be refused by
    /// name).
    fn gemm_auto_call(m: &mut Qwen38Model, toks: &[u32], pass: &Run) -> Result<bool, GateError> {
        fresh(m)?;
        let (same, text) = match m.prompt38(toks, Prompt38::Auto) {
            Ok(last) => {
                let logits = m.logits()?;
                let (stores, ple_ring) = stores(m)?;
                let r = Run {
                    tokens: vec![last],
                    logits: vec![logits],
                    taps: Vec::new(),
                    routes: Vec::new(),
                    stores,
                    ple_ring,
                };
                (same_last(&r, pass), format!("token {last}"))
            }
            Err(e) => (false, format!("error \"{e}\"")),
        };
        println!(
            "gemm auto call: {} positions by `auto` -> {text}; the pass's last token, logits and \
             every store bit for bit: {same} {}",
            toks.len(),
            verdict(same)
        );
        Ok(same)
    }

    /// (g) on the batch set: the free arm and the pass, `auto`, then the
    /// forced arm, the free arm's flips with the forced arm's rows as their
    /// undone rows, then (crx), the walk with ik's routes planted.
    fn gemm_batch(
        m: &mut Qwen38Model,
        man: &RefManifest,
        toks: &[u32],
        eager: &Run,
    ) -> Result<bool, GateError> {
        let (mut ok, pass, free) = gemm_free(m, man, toks)?;
        ok &= gemm_auto_call(m, toks, &pass)?;
        let (forced_ok, forced) = gemm_forced(m, man, toks, (eager, &pass))?;
        ok &= forced_ok;
        ok &= gemm_free_flips(&free, &forced, eager);
        ok &= forced_fx(m, toks)?;
        Ok(ok)
    }

    /// (g) on D3K's prefill: one ubatch against two cut inside the selecting
    /// rows ([`SPLIT`], mid-pool, off the eight-row runs), the last logits and
    /// every store bit for bit; the walk's cut of the selecting layers' rows
    /// against the rule's; and the step after the one ubatch against ik's,
    /// taken before the cut walk starts from a reset.
    fn gemm_d3k(m: &mut Qwen38Model, ties: &mut usize) -> Result<bool, GateError> {
        let (man, d3k) = input_manifest(D3K)?;
        let (_, _, prefill) = man.step()?;
        let prefill = prefill.to_vec();
        let rows = m.body("gemm_d3k")?.ubatch_rows();
        fresh(m)?;
        let t = Instant::now();
        let one_tok = m.prompt38(&prefill, Prompt38::Gemm)?;
        let fed = t.elapsed().as_secs_f64();
        let split = m.body("gemm_d3k")?.ubatch_split();
        let one = Run {
            tokens: vec![one_tok],
            logits: vec![m.logits()?],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: Vec::new(),
            ple_ring: Vec::new(),
        };
        let (one_stores, one_ring) = stores(m)?;
        let one = Run {
            stores: one_stores,
            ple_ring: one_ring,
            ..one
        };
        // A row selects once it sees more complete pools than the 512 a
        // select keeps (TOP_K 2,048 over pools of 4): at a count of
        // 4 · 513 = 2,052, position 2,051. From position 0 the prefill
        // flash takes the 2,051 rows before it.
        let dense = ONSET.min(prefill.len());
        let want = (dense, prefill.len() - dense);
        let split_ok = rows >= prefill.len() && split == Some(want);
        println!(
            "gemm {d3k}: {} ids in one ubatch (the load's size {rows}; {fed:.1} s, runtime \
             value); the selecting layers' rows by the prefill flash and by the selection {split:?} \
             (want {want:?}, from KEPT and POOL) {}",
            prefill.len(),
            verdict(split_ok)
        );
        let mut ok = split_ok;
        // The step after the one-ubatch walk, against ik's: the model stands
        // where the walk left it (the readbacks above move nothing), and the
        // cut walk below starts from a reset.
        if let Some(set) = open_step_set(D3K, Prompt38::Gemm, (None, false))? {
            ok &= step_after(m, &set, t, ties)?.0;
        }
        println!(
            "{d3k}: ik cuts its selection by cells and keeps up to three keys of the 513th pool \
             ours does not read (a named difference, its logits printed)"
        );
        fresh(m)?;
        m.prompt38(&prefill[..SPLIT], Prompt38::Gemm)?;
        let cut_tok = m.prompt38(&prefill[SPLIT..], Prompt38::Gemm)?;
        let (cut_stores, cut_ring) = stores(m)?;
        let cut = Run {
            tokens: vec![cut_tok],
            logits: vec![m.logits()?],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: cut_stores,
            ple_ring: cut_ring,
        };
        ok &= same_run(
            &format!("D3K by ubatches cut at {SPLIT} vs one ubatch"),
            &cut,
            &one,
            true,
        );
        ok &= gemm_timed(m, (d3k, &prefill), &one)?;
        ok &= gemm_split(m, (d3k, &prefill), &one, split)?;
        Ok(ok)
    }

    /// The split walk ([`SplitWalk::Every`]) on D3K's prefill: one ubatch
    /// walked as two units of half its rows leaves the one unit's last
    /// token, logits and every store bit for bit (a token's bits do not
    /// depend on the unit it lands in, and a layer's fronts run in unit
    /// order); the units' cut of the selecting layers' rows adds up to the
    /// one unit's `one_split`. Then [`gemm_split_odd`] and
    /// [`gemm_split_timed`]. The cut set back to one unit either way.
    fn gemm_split(
        m: &mut Qwen38Model,
        (d3k, prefill): (&str, &[u32]),
        one: &Run,
        one_split: Option<(usize, usize)>,
    ) -> Result<bool, GateError> {
        let set = |m: &mut Qwen38Model, w| -> Result<(), GateError> {
            Ok(m.body_parts("gemm_split")?.2.set_split_walk(w)?)
        };
        set(m, SplitWalk::Every)?;
        let r = (|| -> Result<bool, GateError> {
            fresh(m)?;
            let tok = m.prompt38(prefill, Prompt38::Gemm)?;
            let b = m.body("gemm_split")?;
            let (units, split) = (b.ubatch_units(), b.ubatch_split());
            let logits = m.logits()?;
            let (st, ring) = stores(m)?;
            let two = Run {
                tokens: vec![tok],
                logits: vec![logits],
                taps: Vec::new(),
                routes: Vec::new(),
                stores: st,
                ple_ring: ring,
            };
            let shape_ok = units == 2 && split.is_some() && split == one_split;
            println!(
                "gemm {d3k}: the split walk of {} ids: {units} units (want 2), the selecting \
                 layers' rows by the prefill flash and by the selection {split:?} (the one \
                 unit's {one_split:?}) {}",
                prefill.len(),
                verdict(shape_ok)
            );
            let bits_ok = same_run(
                &format!("D3K by a split walk of two units vs one unit ({d3k})"),
                &two,
                one,
                true,
            );
            let odd_ok = gemm_split_odd(m, (d3k, prefill))?;
            Ok(shape_ok && bits_ok && odd_ok && gemm_split_timed(m, (d3k, prefill), &two)?)
        })();
        set(m, SplitWalk::Off)?;
        r
    }

    /// The split walk at an odd count — D3K's prefill less its last id when
    /// the prefill's count is even — against one unit of the same ids: two
    /// units of `⌈m/2⌉` and `⌊m/2⌋` rows (the second unit's one-expert table
    /// filled for a row fewer than the first's), the last token, logits and
    /// every store bit for bit. Leaves the split walk set.
    fn gemm_split_odd(
        m: &mut Qwen38Model,
        (d3k, prefill): (&str, &[u32]),
    ) -> Result<bool, GateError> {
        let odd = &prefill[..prefill.len() - usize::from(prefill.len().is_multiple_of(2))];
        let run = |m: &mut Qwen38Model, w| -> Result<(Run, usize), GateError> {
            m.body_parts("gemm_split_odd")?.2.set_split_walk(w)?;
            fresh(m)?;
            let tok = m.prompt38(odd, Prompt38::Gemm)?;
            let units = m.body("gemm_split_odd")?.ubatch_units();
            let logits = m.logits()?;
            let (stores, ple_ring) = stores(m)?;
            let run = Run {
                tokens: vec![tok],
                logits: vec![logits],
                taps: Vec::new(),
                routes: Vec::new(),
                stores,
                ple_ring,
            };
            Ok((run, units))
        };
        let (one, one_units) = run(m, SplitWalk::Off)?;
        let (two, two_units) = run(m, SplitWalk::Every)?;
        let units_ok = one_units == 1 && two_units == 2;
        println!(
            "gemm {d3k}: its first {} ids, an odd count: {two_units} units by the split walk, \
             {one_units} by one unit (want 2 and 1) {}",
            odd.len(),
            verdict(units_ok)
        );
        let bits_ok = same_run(
            &format!(
                "D3K's first {} ids by a split walk of two units vs one unit",
                odd.len()
            ),
            &two,
            &one,
            true,
        );
        Ok(units_ok && bits_ok)
    }

    /// The split walk with its timing armed: the same bits as unarmed, and
    /// its record one walk of two batches with a row per layer and unit —
    /// each unit's columns its half, its slots every column's [`N_USED`] —
    /// in the fronts order: on every layer the stream ran the second unit's
    /// front and download between the first unit's download and its shadow
    /// (the first unit's `card_gap_ms` holds the second's `card_front_ms`
    /// and `card_down_ms`), so the second unit's front never waits behind
    /// the first's card route.
    fn gemm_split_timed(
        m: &mut Qwen38Model,
        (d3k, prefill): (&str, &[u32]),
        two: &Run,
    ) -> Result<bool, GateError> {
        m.set_prompt38_stats(true)?;
        let r = (|| -> Result<_, GateError> {
            fresh(m)?;
            let tok = m.prompt38(prefill, Prompt38::Gemm)?;
            let logits = m.logits()?;
            let (st, ring) = stores(m)?;
            Ok((tok, logits, st, ring, m.take_prompt38_stats()?))
        })();
        m.set_prompt38_stats(false)?;
        let (tok, logits, st, ring, stats) = r?;
        let timed = Run {
            tokens: vec![tok],
            logits: vec![logits],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: st,
            ple_ring: ring,
        };
        let mut ok = same_run(
            "D3K by a split walk, timing armed vs unarmed",
            &timed,
            two,
            true,
        );
        let stats = stats.ok_or("the timed split walk kept no record")?;
        let layers = n_layer();
        let widths = [prefill.len().div_ceil(2), prefill.len() / 2];
        let rows_ok = stats.ubatches == 2
            && stats.walks == 1
            && stats.rows.len() == 2 * layers
            && stats.rows.iter().all(|r| {
                r.unit < 2
                    && r.cols == widths[r.unit]
                    && r.slots == r.cols as u64 * N_USED as u64
                    && r.excluded == 0
            });
        // The first unit's gap holds the second's front and download, to the
        // events' resolution.
        const EVENT_MS: f64 = 0.002;
        let mut out_of_order = Vec::new();
        for l in 0..layers {
            let row = |u: usize| stats.rows.iter().find(|r| r.layer == l && r.unit == u);
            let (Some(a), Some(b)) = (row(0), row(1)) else {
                out_of_order.push(l);
                continue;
            };
            let gap = a.gap_ms.unwrap_or(0.0);
            if gap + EVENT_MS < b.front_ms + b.down_ms || b.gap_ms.is_none() {
                out_of_order.push(l);
            }
        }
        let order_ok = out_of_order.is_empty();
        println!(
            "gemm {d3k}: the timed split walk's record: {} batch(es) (want 2) in {} walk(s) (want \
             1), {} rows (want {}), each a unit's half of the columns, every column's slots on the \
             host {rows_ok}; layers whose first unit's gap does not hold the second unit's front \
             and download {out_of_order:?} (want none) {order_ok}: {}",
            stats.ubatches,
            stats.walks,
            stats.rows.len(),
            2 * layers,
            verdict(rows_ok && order_ok)
        );
        ok &= rows_ok && order_ok;
        Ok(ok)
    }

    /// (g) with the walk's timing armed (`BLOOMERY_STEP_STATS`): the same
    /// ubatch writes `one`'s bits, and its record holds one ubatch and a row
    /// for every layer with every card span read, finite and not negative,
    /// whose routing counts hold: each row's slots are every position's
    /// [`N_USED`] (D3K's experts all host, none left out), its widest expert
    /// at least the mean (`m_max · experts ≥ slots`), its hot experts'
    /// columns a sub-sum of consistent shape (`cols_hot ≤ slots`, none hot
    /// exactly when none summed, each hot expert past [`HOT_COLS`]), and
    /// `Σ m² ≥ slots²/experts` (Cauchy–Schwarz).
    fn gemm_timed(
        m: &mut Qwen38Model,
        (d3k, prefill): (&str, &[u32]),
        one: &Run,
    ) -> Result<bool, GateError> {
        m.set_prompt38_stats(true)?;
        fresh(m)?;
        let tok = m.prompt38(prefill, Prompt38::Gemm)?;
        let logits = m.logits()?;
        let (st, ring) = stores(m)?;
        let stats = m.take_prompt38_stats()?;
        m.set_prompt38_stats(false)?;
        let timed = Run {
            tokens: vec![tok],
            logits: vec![logits],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: st,
            ple_ring: ring,
        };
        let mut ok = same_run(
            "D3K by one ubatch, timing armed vs unarmed",
            &timed,
            one,
            true,
        );
        let (ubatches, rows, spans) = match &stats {
            Some(s) => (
                s.ubatches,
                s.rows.len(),
                s.rows
                    .iter()
                    .filter(|r| {
                        [r.front_ms, r.down_ms, r.shadow_ms, r.upload_ms, r.back_ms]
                            .iter()
                            .all(|v| v.is_finite() && *v >= 0.0)
                            && r.front_ms > 0.0
                    })
                    .count(),
            ),
            None => (0, 0, 0),
        };
        let layers = n_layer();
        let rec_ok = ubatches == 1 && rows == layers && spans == layers;
        println!(
            "gemm {d3k}: the timed walk's record: {ubatches} ubatch(es) (want 1), {rows} layer rows \
             (want {layers}), {spans} with every card span read (want {layers}) {}",
            verdict(rec_ok)
        );
        ok &= rec_ok;
        // Σ slots over the rows against every position's ten host slots, and
        // each row's counts against the sums they claim to come from.
        let (mut sum, mut bad, mut m_max) = (0u64, 0usize, 0usize);
        if let Some(s) = &stats {
            for r in &s.rows {
                let e = r.experts as u64;
                sum += r.slots;
                m_max = m_max.max(r.m_max);
                bad += usize::from(
                    r.cols != prefill.len()
                        || r.slots != r.cols as u64 * N_USED as u64
                        || r.m_max as u64 * e < r.slots
                        || r.cols_hot as u64 > r.slots
                        || (r.m_hot == 0) != (r.cols_hot == 0)
                        || (r.m_hot > 0
                            && (r.cols_hot as u64) < r.m_hot as u64 * (HOT_COLS as u64 + 1))
                        || r.m_sq * e < r.slots * r.slots,
                );
            }
        }
        let want = rows as u64 * prefill.len() as u64 * N_USED as u64;
        let counts_ok = rec_ok && bad == 0 && sum == want;
        println!(
            "gemm {d3k}: the timed walk's routing counts: {bad} layer row(s) off of {rows} (Σ slots \
             {sum}, want rows·P·N_USED {want}; m_max {m_max}) {}",
            verdict(counts_ok)
        );
        ok &= counts_ok;
        Ok(ok)
    }

    /// Where (g) cuts D3K's prefill in two: inside the selecting rows, in
    /// the middle of pool 650 (positions 2,600 to 2,603), 550 rows past the
    /// first selecting row (not a multiple of the eight-row runs), and past
    /// the router's first 2,048-token run.
    const SPLIT: usize = 2601;
    const KEPT: usize = 512;
    /// The first position whose row selects: its count, `POOL · (KEPT + 1)`,
    /// is the first to see more complete pools than the [`KEPT`] a select
    /// keeps.
    const ONSET: usize = POOL * (KEPT + 1) - 1;
    /// The first position whose row sees `KEPT + POOL_TILE + 1` complete
    /// pools: the score tile that starts at pool `KEPT + POOL_TILE` is live
    /// for that row alone, beside the row before it.
    const TILE_AT: usize = POOL * (KEPT + POOL_TILE + 1) - 1;
    /// The first position of (q2)'s dense-region window: a multiple of the
    /// pass's rows whose row 3 is 1,683, a multiple of both rings' sizes.
    const DENSE_AT: usize = 1680;
    const _: () = assert!(!SPLIT.is_multiple_of(POOL) && !(SPLIT - ONSET).is_multiple_of(8));
    const _: () = assert!(
        DENSE_AT.is_multiple_of(PASS_ROWS)
            && (DENSE_AT + 3).is_multiple_of(PLE_RING * CONV_RING)
            && (DENSE_AT + 4).is_multiple_of(POOL)
    );

    /// The walks (g)'s map refusals plant their maps on, each from
    /// position [`PREFIX`].
    #[derive(Clone, Copy)]
    enum Walk {
        Step,
        Pass,
        Gemm,
        Verify,
    }

    impl Walk {
        /// The walk as its refusal names it.
        fn name(self) -> &'static str {
            match self {
                Walk::Step => "step",
                Walk::Pass => "pass",
                Walk::Gemm => "ubatch",
                Walk::Verify => "verify",
            }
        }

        /// The call at [`PREFIX`]: a graph step, an eager pass of three
        /// rows, a ubatch of the rest of `toks`, a graph verify of two rows;
        /// its last row's token.
        fn run(self, m: &mut Qwen38Model, toks: &[u32], rows: [u32; 2]) -> Result<u32, GpuError> {
            match self {
                Walk::Step => m.step(&toks[PREFIX..PREFIX + 1]),
                Walk::Pass => m.prompt38(&toks[PREFIX..PREFIX + 3], Prompt38::Pass),
                Walk::Gemm => m.prompt38(&toks[PREFIX..], Prompt38::Gemm),
                Walk::Verify => m.step_rows::<2>(rows).map(|t| t[1]),
            }
        }
    }

    /// The layer (g)'s map refusals plant their map on: the real file's layer
    /// 7, or the file's last layer where it has fewer.
    const PLANT_LAYER: usize = 7;

    /// (g) the map refusals: with a slot map planted (`Body38::plant_slot_map`)
    /// that holds expert 3 of the planted layer on the tier card, each walk's call after
    /// the prefix is refused by name — the walk, the layer and the count —
    /// before anything moves, the position kept and the model not poisoned.
    /// With the plant taken back the same call runs. The plant is taken back
    /// before anything else can fail, so no line leaves it armed.
    fn map_refusals(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        let mode = m.mode();
        let (rows, _) = verify_rows(toks)?;
        let rows = [rows[0], rows[1]];
        let at = PLANT_LAYER.min(n_layer() - 1);
        let planted = |entry: u32| -> Result<SlotMap, GateError> {
            let mut entries = vec![HOST; n_layer() * N_EXPERT];
            entries[at * N_EXPERT + 3] = entry;
            Ok(SlotMap::from_rows(0..n_layer(), N_EXPERT, entries)?)
        };
        let tier = planted(Slot::Tier { tier: 0, slot: 0 }.entry()?)?;
        let cases = [
            (Walk::Step, &tier, "tier card", "tier leg"),
            (Walk::Pass, &tier, "tier card", "tier leg"),
            (Walk::Gemm, &tier, "tier card", "tier leg"),
            (Walk::Verify, &tier, "tier card", "tier leg"),
        ];
        let mut ok = true;
        for (w, map, device, leg) in cases {
            Prefix::Steps(&toks[..PREFIX]).feed(m)?;
            let before = m.pos();
            m.body_parts("map_refusals")?
                .2
                .plant_slot_map(Some(map.clone()))?;
            let got = w.run(m, toks, rows);
            m.body_parts("map_refusals")?.2.plant_slot_map(None)?;
            let want = format!(
                "the {} walk has no {leg}: layer {at} holds 1 routed experts on the {device}",
                w.name()
            );
            let named = matches!(&got, Err(e) if e.to_string().contains(&want));
            let pos = m.pos();
            let kept = pos == before && m.poisoned().is_none();
            let again = w.run(m, toks, rows);
            let line_ok = named && kept && again.is_ok();
            ok &= line_ok;
            println!(
                "map refusal, {}: a slot map with expert 3 of layer {at} on the {device} at \
                 position {before} -> {}; position {pos} (kept, not poisoned: {kept}); the same \
                 call with the plant taken back: {} {}",
                w.name(),
                text(&got),
                text(&again),
                verdict(line_ok)
            );
        }
        m.reset()?;
        m.set_mode(mode);
        Ok(ok)
    }

    /// (g) `auto`: the pass below [`Prompt38::GEMM_FROM`] positions and the
    /// ubatch from it.
    fn gemm_auto() -> bool {
        let at = Prompt38::GEMM_FROM;
        let ok = Prompt38::Auto.resolve(at - 1) == Prompt38::Pass
            && Prompt38::Auto.resolve(at) == Prompt38::Gemm
            && Prompt38::Gemm.resolve(1) == Prompt38::Gemm;
        println!(
            "gemm auto: {} positions -> {}, {at} -> {} {}",
            at - 1,
            Prompt38::Auto.resolve(at - 1).name(),
            Prompt38::Auto.resolve(at).name(),
            verdict(ok)
        );
        ok
    }

    // --------------------------------------------------- (k) the card leg

    /// `f` on `m`, its error a named FAIL line (the model reset behind it)
    /// rather than the gate's end: a clause that failed does not stop the
    /// ones after it.
    fn guarded(
        label: &str,
        m: &mut Qwen38Model,
        f: impl FnOnce(&mut Qwen38Model) -> Result<bool, GateError>,
    ) -> Result<bool, GateError> {
        match f(m) {
            Ok(ok) => Ok(ok),
            Err(e) => {
                println!("card leg {label}: FAILED: {e} {}", verdict(false));
                m.reset()?;
                Ok(false)
            }
        }
    }

    /// (k) structure under the card plan, against the plan's own counts: the
    /// body runs the leg on exactly the layers the plan holds routed experts
    /// on, the captured step holds the header's node count plus the leg's
    /// five launches on each of them, less the go, the wait and [`hostless_saves`]' of the layers
    /// the load runs without the host leg ([`hostless`]), and the rest of the
    /// layers' goes and waits as batch mem ops, as the program counts. In the
    /// fixture tier the plan is also held to its contract: the header's
    /// budget puts half the experts
    /// (`n_expert / 2`) on the card of every layer the card expert rule does
    /// not keep on the host (`PlanFacts::host_only`, whose layers hold none) —
    /// a budget one granule off leaves a layer one expert short.
    fn card_structure(m: &mut Qwen38Model, plan: &PlanFacts) -> Result<bool, GateError> {
        let nodes = m.capture_step()?;
        let body = m.body("card_structure")?;
        let (layers, (counted, memops_counted, copies_counted)) =
            (body.card_layers(), body.step_launches());
        let kernel = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL;
        let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
        let memcpy = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY;
        let ([k, b, c], other) = count_kinds(&m.step_graph_nodes()?, [kernel, memop, memcpy]);
        let layer_memops = shape().memops_card(hostless(plan));
        let arrivals = shape().arrivals();
        let want_memops = layer_memops + arrivals;
        let want_nodes = shape().nodes_decode_card(plan.card_layers)
            - (memops() - layer_memops)
            - hostless_saves(plan)
            - shape().folded_routes(&hostless_layers(plan));
        let ok = layers == plan.card_layers
            && nodes == want_nodes
            && counted == want_nodes
            && memops_counted == want_memops
            && copies_counted == arrivals
            && b == want_memops
            && c == arrivals
            && k == want_nodes - want_memops - arrivals
            && other == 0;
        println!(
            "card leg structure: card layers {layers} (want {}, the plan's); decode graph_nodes=\
             {nodes} (want {want_nodes}; the program counts {counted}, {memops_counted} of them \
             batch_mem_op, {copies_counted} memcpy) kernel={k} batch_mem_op={b} (want \
             {want_memops}) memcpy={c} (want {arrivals}) other={other} {}",
            plan.card_layers,
            verdict(ok)
        );
        let held = |on: &dyn Fn(u64) -> bool| plan.n_l.iter().filter(|&&n| on(n)).count();
        let fixture = Tier::from_env()? == bloomery_gpu_gates::tier::Tier::Fixture;
        let want_each = (cfg().n_expert / 2) as u64;
        let contract = !fixture
            || plan.n_l.iter().enumerate().all(|(l, &n)| {
                n == if plan.host_only.contains(&l) {
                    0
                } else {
                    want_each
                }
            });
        println!(
            "card leg plan: {} of {} layers hold routed experts on the card, a layer's count \
             {:?}..{:?}{} {}",
            held(&|n| n > 0),
            plan.n_l.len(),
            plan.n_l.iter().min(),
            plan.n_l.iter().max(),
            if fixture {
                format!(
                    " (want {want_each} on every layer but the host-only {:?}: half the experts, \
                     the header's budget)",
                    plan.host_only
                )
            } else {
                " (the real file's counts are `qwen4exp_meta`'s CARD_PLANS)".to_string()
            },
            verdict(contract)
        );
        let witnessed = card_witnesses(plan.card_layers);
        Ok(ok && contract && witnessed)
    }

    /// PIN(2026-09-29): the card plan's layer outputs against the host
    /// plan's where both take the same experts, derived before the leg was
    /// built. The two differ only in the card experts' activations: the
    /// card's gate·up reads its input as q8_1 of 128 values a scale (the
    /// q8_1 quantizer's block), the host's as q8_2 of 32 (`block_q8_2_x4`);
    /// both read the SwiGLU output as 32-value q8 blocks. A q8 block of `n`
    /// values errs by at most `crest/(127·√12)` relative, the crest at most
    /// √n: [`q8_32_rel`] = q at 32 values, 2q at 128. The two sides' errors
    /// are independent, so an expert's output differs by at most
    /// `√((2q)² + q² + q² + q²) = √7·q` relative, the card slots' share of
    /// the routed sum at most all of it, 3.402e-2 a layer; layers add
    /// independently, √(l + 1) of it at layer `l`, and the head reads the
    /// last layer's, √48 · 3.402e-2 = 0.236.
    fn card_band(l: usize) -> f64 {
        ((l + 1) as f64).sqrt() * 7f64.sqrt() * q8_32_rel()
    }

    /// A place the places rule's map holds for expert `e` of its read row:
    /// [`HOST`] for every third expert, a card slot for the rest.
    fn place_of(e: usize) -> u32 {
        if e.is_multiple_of(3) {
            HOST
        } else {
            (e as u32 * 7) % 300
        }
    }

    /// (k) the places entry's own rule (`HandoffKernels::enqueue_places_cols`,
    /// the pass's places), at layer 9's sink: two columns of routed ids at the
    /// router's pitch of eleven, each column's eleventh word the shared
    /// expert's id [`N_EXPERT`], column 1's slot 3 an id past the experts, a
    /// map of two rows read at row 1, a guard word past the twenty places.
    /// Every place is the map's at its id, the bad id's [`HOST`], the guard
    /// untouched, and `expert_id` alone raised at layer 9 — once the pitch's
    /// eleventh word were read it would raise too and move a place.
    fn places_rule(m: &mut Qwen38Model) -> Result<bool, GateError> {
        const PITCH: usize = N_USED + 1;
        const GUARD: u32 = 0xdead_beef;
        let gpu = m.gpu();
        let stream = gpu.stream();
        let k = HandoffKernels::load(gpu.context())?;
        let mut ids = vec![0u32; 2 * PITCH];
        for c in 0..2 {
            for e in 0..N_USED {
                ids[c * PITCH + e] = ((37 * (c * N_USED + e) + 11) % N_EXPERT) as u32;
            }
            ids[c * PITCH + N_USED] = N_EXPERT as u32;
        }
        ids[PITCH + 3] = N_EXPERT as u32 + 88;
        let mut map = vec![7u32; 2 * N_EXPERT];
        for (e, p) in map[N_EXPERT..].iter_mut().enumerate() {
            *p = place_of(e);
        }
        let ids_d = DeviceBuffer::from_host(stream, &ids)?;
        let map_d = DeviceBuffer::from_host(stream, &map)?;
        let mut sel = DeviceBuffer::from_host(stream, &[GUARD; 2 * N_USED + 1])?;
        k.enqueue_places_cols(
            stream,
            &Places {
                ids: &ids_d,
                map: &map_d,
                row_off: N_EXPERT,
                n_expert: N_EXPERT,
            },
            PITCH,
            2,
            gpu.layer_sink(9)?,
            &mut sel,
        )?;
        stream.synchronize()?;
        let got = sel.to_host_vec(stream)?;
        let want: Vec<u32> = (0..2 * N_USED)
            .map(|k| {
                let id = ids[k / N_USED * PITCH + k % N_USED] as usize;
                if id < N_EXPERT { place_of(id) } else { HOST }
            })
            .chain([GUARD])
            .collect();
        let fault = gpu.take_fault()?;
        let raised = fault.is_some_and(|f| {
            f.layer == 9
                && f.site() == Some(FaultSite::ExpertId)
                && f.sites == 1 << FaultSite::ExpertId as u32
        });
        let places_ok = got == want;
        let ok = places_ok && raised;
        println!(
            "card leg places rule: two columns at a pitch of {PITCH}, column 1's slot 3 id {}: \
             places the map's, the bad id's HOST, the guard untouched: {places_ok} (got {got:?}); \
             the fault word {fault:?} (want expert_id alone at layer 9) {}",
            N_EXPERT + 88,
            verdict(ok)
        );
        Ok(ok)
    }

    /// Two runs of the same ids whose arms round otherwise, `got` and `want`,
    /// named `who` and `than`: each flip of a layer's picks excused by the pair
    /// rule under `band` ([`judge_flips`]); each layer output off every flip's
    /// path within `band(l)`; each position's argmax the same or a named tie,
    /// and its logits within the last layer's band.
    fn runs_within(
        (got, want): (&Run, &Run),
        (who, than): (&str, &str),
        band: fn(usize) -> f64,
    ) -> bool {
        let tally = judge_flips(who, &got.routes, &want.routes, None, band);
        let mut ok = tally.ok() && got.routes.len() == want.routes.len();
        println!(
            "{who} vs {than}: {} flip(s) of the first's routing against the second's, {} \
             allowed by the pair rule; {} first on their path, {} of them at a wide margin {}",
            tally.flips.len(),
            tally.flips.len() - tally.refused,
            tally.first,
            tally.wide,
            verdict(tally.ok())
        );
        let row = STREAMS * HIDDEN;
        let path = |l: usize, t: usize| {
            tally
                .flips
                .iter()
                .any(|(f, _, _)| f.layer <= l && f.token <= t)
        };
        let (mut held, mut past, mut worst) = (0usize, Vec::new(), 0.0f64);
        for (t, (a, b)) in got.taps.iter().zip(&want.taps).enumerate() {
            for l in 0..n_layer() {
                let e = match (a.get(l * row..(l + 1) * row), b.get(l * row..(l + 1) * row)) {
                    (Some(x), Some(y)) => rel(x, y),
                    _ => f64::INFINITY,
                };
                if path(l, t) {
                    continue;
                }
                held += 1;
                worst = worst.max(e / band(l));
                if e > band(l) {
                    past.push((l, t, e));
                }
            }
        }
        let layers_ok = past.is_empty() && got.taps.len() == want.taps.len();
        ok &= layers_ok;
        println!(
            "{who} vs {than}: {held} layer outputs off every flip's path, their worst distance \
             {worst:.3} of the band (band(l)); past it {:?} {}",
            &past[..past.len().min(8)],
            verdict(layers_ok)
        );
        let last = band(n_layer() - 1);
        let mut ties = 0usize;
        for (t, (a, b)) in got.logits.iter().zip(&want.logits).enumerate() {
            let (top, wants) = (argmax(a), argmax(b));
            let runner = second(b, wants);
            let margin = f64::from(b[wants as usize]) - f64::from(b[runner as usize]);
            let dist = [wants, runner]
                .iter()
                .map(|&i| (f64::from(a[i as usize]) - f64::from(b[i as usize])).abs())
                .fold(0.0, f64::max);
            let tie = top != wants && top == runner && margin <= 2.0 * dist;
            let d = rel(a, b);
            let on = tally.on_path(t);
            ties += usize::from(tie && !on);
            let pos_ok = on || ((top == wants || tie) && d <= last);
            ok &= pos_ok;
            println!(
                "{who} vs {than} position {t}: argmax {top}, want {wants} (its \
                 runner-up {runner}, margin {margin:.4}, the runs' distance at the two \
                 {dist:.4}{}), logits_rel {d:.3e} (band {last:.3e}){} {}",
                if tie { ", a named tie" } else { "" },
                if on {
                    " on a flip's path (printed)"
                } else {
                    ""
                },
                verdict(pos_ok)
            );
        }
        println!("{who} vs {than}: {ties} named tie(s)");
        ok && got.logits.len() == want.logits.len()
    }

    /// (k) (i): the batch set's tokens as eager steps under the card plan
    /// against the host plan's (`host`, the eager run of (p)): layer 0's
    /// routes bit for bit the host run's (its router reads what the same
    /// launches wrote from the same inputs); each flip of
    /// the card run's routing against the host run's excused as (g)'s free
    /// arm excuses one, at [`card_band`], save that a flip past an earlier one
    /// is capped on its own error (the leg runs no undone walk); off every
    /// flip's path each layer output within [`card_band`] of the host run's,
    /// and each position's
    /// logits within the last layer's band with its argmax the host run's —
    /// or, named and counted, the host run's runner-up with the host run's
    /// margin between the two within twice the two runs' distance at those
    /// ids, as (t) excuses a tie; on a flip's path printed.
    fn card_vs_host(m: &mut Qwen38Model, toks: &[u32], host: &Run) -> Result<bool, GateError> {
        let card = run_steps(m, toks, StepMode::Eager, true)?;
        // Layer 0's router reads what the same launches wrote from the same
        // inputs in both plans: its route cannot differ.
        let first_same = card.routes.len() == host.routes.len()
            && card.routes.iter().zip(&host.routes).all(|(a, b)| {
                matches!((a.first(), b.first()), (Some(x), Some(y))
                    if x.ids == y.ids && same_bits(&x.logits, &y.logits))
            });
        println!(
            "card leg vs host: layer 0's routes bit for bit the host plan's at every position: \
             {first_same} {}",
            verdict(first_same)
        );
        let ok = first_same && card.routes.len() == host.routes.len();
        let within = runs_within((&card, host), ("card leg", "host"), card_band);
        Ok(ok && within && card.logits.len() == toks.len())
    }

    /// (k) (ii): under the card plan the eager steps are the graph steps'
    /// bits, a pass of the batch set's five rows leaves the steps' last token,
    /// logits and every store bit for bit, and a verify of 2, 3 and 4 rows
    /// kept whole returns every row's token and logits bit for bit the
    /// steps' — the leg's kernels are independent per slot and column; each
    /// verify's graph holds the header's verify nodes plus the leg's five
    /// launches on each of the plan's card layers, less the go, the wait and [`hostless_saves`]'
    /// of the layers it runs without the host leg ([`hostless`]) and the two of
    /// each of those whose gate·up is fused (`Folds::fused`), and its
    /// replay serves each other layer on the host once.
    fn card_rows(m: &mut Qwen38Model, toks: &[u32], plan: &PlanFacts) -> Result<bool, GateError> {
        let (mut ok, _) = paths(m, toks)?;
        let (want, fused) = verify_want(m, plan);
        ok &= verify_structure::<2>(m, want, fused)?;
        ok &= verify_structure::<3>(m, want, fused)?;
        ok &= verify_structure::<4>(m, want, fused)?;
        let (rows, next) = verify_rows(toks)?;
        let refs = (1..=ROWS)
            .map(|k| ref_run(m, Prefix::Steps(&toks[..PREFIX]), &[&rows[..k]], next))
            .collect::<Result<Vec<_>, _>>()?;
        let served = n_layer() - hostless(plan);
        ok &= verify_case::<2>(m, toks, rows, next, 2, &refs, served)?;
        ok &= verify_case::<3>(m, toks, rows, next, 3, &refs, served)?;
        ok &= verify_case::<4>(m, toks, rows, next, 4, &refs, served)?;
        Ok(ok)
    }

    /// The captured verify's nodes under `plan` and the batch mem ops of its layers, and how many of
    /// its gate·ups are fused.
    fn verify_want(m: &Qwen38Model, plan: &PlanFacts) -> ((usize, usize), usize) {
        let want_memops = shape().memops_card(hostless(plan));
        let integrated = m.gpu().row_prefetch();
        let fused = shape().fused_gate_ups(&hostless_layers(plan), integrated);
        let nodes = shape().nodes_verify_card(plan.card_layers)
            + shape().by_name_copies(2, m.gpu().beside())
            - (memops() - want_memops)
            - hostless_saves(plan)
            - 2 * fused;
        ((nodes, want_memops), fused)
    }

    /// The experts of a layer the plan puts on the card, where it puts some and not all: the layers
    /// the resident bonus steers.
    fn split_layer(n: u64) -> Option<usize> {
        (n > 0 && n < cfg().n_expert as u64).then_some(n as usize)
    }

    /// How many the plan has ([`split_layer`]).
    fn steered_layers(plan: &PlanFacts) -> usize {
        plan.n_l.iter().filter_map(|&n| split_layer(n)).count()
    }

    /// (kb): the resident bonus on the card plan's load, off again behind it.
    fn bonus_rows(m: &mut Qwen38Model, toks: &[u32], plan: &PlanFacts) -> Result<bool, GateError> {
        let want = steered_layers(plan);
        if want == 0 {
            println!("bonus: no layer of the plan has experts on both sides, no pick to steer");
            return Ok(true);
        }
        let (rows, next) = verify_rows(toks)?;
        let prefix = Prefix::Steps(&toks[..PREFIX]);
        let before = ref_run(m, prefix, &[&rows], next)?;
        let nodes = m.capture_step()?;
        let (_, steered) = m.set_route_dials(&RouteDials::of(Some(BONUS), None))?;
        let under = m.capture_step()?;
        let structure = steered == want && under == nodes + want;
        println!(
            "bonus {BONUS}: {steered} layers steered (want {want}, the plan's with experts on both \
             sides), decode graph_nodes={under} (want {nodes} and one a steered layer) {}",
            verdict(structure)
        );
        let mut ok = structure & bonus_held(m, toks, plan)?;
        m.set_route_dials(&RouteDials::OFF)?;
        let after = ref_run(m, prefix, &[&rows], next)?;
        let lane = before.lane;
        ok &= same_vrun(
            "bonus off again vs before it",
            &after,
            &before,
            PREFIX + ROWS,
            lane,
        );
        Ok(ok)
    }

    /// [`bonus_rows`]' clauses with the bonus set.
    fn bonus_held(m: &mut Qwen38Model, toks: &[u32], plan: &PlanFacts) -> Result<bool, GateError> {
        let ((nodes, want_memops), fused) = verify_want(m, plan);
        let want = (nodes + steered_layers(plan), want_memops);
        let mut ok = verify_structure::<2>(m, want, fused)?;
        ok &= verify_structure::<3>(m, want, fused)?;
        ok &= verify_structure::<4>(m, want, fused)?;
        let (rows, next) = verify_rows(toks)?;
        let refs = (1..=ROWS)
            .map(|k| ref_run(m, Prefix::Steps(&toks[..PREFIX]), &[&rows[..k]], next))
            .collect::<Result<Vec<_>, _>>()?;
        ok &= bonus_picks(m, &[&toks[..PREFIX], &rows].concat(), plan, &refs[ROWS - 1])?;
        let served = n_layer() - hostless(plan);
        ok &= verify_case::<2>(m, toks, rows, next, 2, &refs, served)?;
        ok &= verify_case::<3>(m, toks, rows, next, 3, &refs, served)?;
        ok &= verify_case::<4>(m, toks, rows, next, 4, &refs, served)?;
        ok &= verify_case::<4>(m, toks, rows, next, 2, &refs, served)?;
        Ok(ok)
    }

    /// The routed sets of eager steps of `ids` under the bonus, the steps `want` holds past the
    /// prefix: each the top of its own logits with [`BONUS`] on the experts the plan puts on the
    /// card, and at each position past the prefix some layer's not the top without it.
    fn bonus_picks(
        m: &mut Qwen38Model,
        ids: &[u32],
        plan: &PlanFacts,
        want: &VRun,
    ) -> Result<bool, GateError> {
        let eager = run_steps(m, ids, StepMode::Eager, true)?;
        let bits = eager.logits.len() == ids.len()
            && eager.logits[PREFIX..]
                .iter()
                .zip(&want.logits)
                .all(|(a, b)| same_bits(a, b));
        let mut wrong = Vec::new();
        let mut moved = vec![0usize; ids.len()];
        for (t, routes) in eager.routes.iter().enumerate() {
            for (l, r) in routes.iter().enumerate() {
                let held = split_layer(plan.n_l[l]).unwrap_or(0);
                let mut biased = r.logits.clone();
                biased.iter_mut().take(held).for_each(|v| *v += BONUS);
                if !flip::picks_its_top(&r.ids, &biased, N_USED) {
                    wrong.push((l, t));
                }
                moved[t] += usize::from(!flip::picks_its_top(&r.ids, &r.logits, N_USED));
            }
        }
        let each = moved[PREFIX..].iter().all(|&n| n > 0);
        let ok = bits && wrong.is_empty() && each;
        println!(
            "bonus picks: eager steps' logits bit for bit the graph steps' {bits}; (layer, position) \
             whose {N_USED} are not the top of their logits with {BONUS} on the card's experts: \
             {wrong:?}; layers a position whose picks the bonus moved {moved:?} (want one or more at \
             each past {PREFIX}) {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// (k) (iii): under the card plan the ubatch walk — the card route's —
    /// against the pass of the same plan, (g)'s forced arm: the pass's own
    /// routes planted (`eager`'s taps), so no flip can separate the two and
    /// the error model alone does — every tapped id the pass's, the last
    /// argmax equal to ik's, the last logits and every layer's live store
    /// and the PLE ring within [`gemm_band`] of the pass's (the card route
    /// quantizes the same blocks the pass's card leg quantizes — a q8_1 of
    /// 128 values for the gate·up's input, a 32-value q8_1 of the SwiGLU —
    /// so the two card legs differ only in their sums' order). Then the
    /// batch set cut in two, and D3K's prefill cut at [`SPLIT`], against
    /// one ubatch of each, bit for bit: a token's bits depend neither on
    /// the ubatch it lands in nor on the route's run (D3K's 3,001 tokens
    /// run two) — the routing free, as (g)'s D3K clause runs it.
    fn card_gemm(m: &mut Qwen38Model, man: &RefManifest, toks: &[u32]) -> Result<bool, GateError> {
        let eager = run_steps(m, toks, StepMode::Eager, true)?;
        let pass = run_pass(m, toks)?;
        let n = toks.len();
        let (forced, routes) = gemm_walk(m, toks, Some(&eager.routes))?;
        gemm_taps_off(m)?;
        let mut taken = 0usize;
        for (ours, theirs) in routes.iter().zip(&eager.routes) {
            for (o, p) in ours.iter().zip(theirs) {
                taken += usize::from(o.ids == p.ids);
            }
        }
        let cells = n * n_layer();
        let ids_ok = routes.len() == n && taken == cells;
        let mut ok = ids_ok;
        println!(
            "card leg gemm: the planted routes' ids taken at {taken} of {cells} (layer, position) \
             cells {}",
            verdict(ids_ok)
        );
        let vocab = m.body("card_gemm")?.vocab();
        let (last, top) = (forced.tokens[0], argmax(&forced.logits[0]));
        let (ik_ok, ik_text) = ik_argmax(man, vocab, "(k)(iii) card gemm: the last argmax", top)?;
        let argmax_ok = ik_ok && last == top;
        ok &= argmax_ok;
        ok &= ik_argmax_fx(vocab, "(k)(iii) card gemm: the last argmax", top)?;
        let logits_rel = rel(
            &forced.logits[0],
            pass.logits.last().ok_or("no pass logits")?,
        );
        let head_band = gemm_band(n_layer() - 1);
        let logits_ok = logits_rel <= head_band;
        ok &= logits_ok;
        println!(
            "card leg gemm: last argmax ours={top} (returned {last}) ik={ik_text}; last logits' \
             distance from the pass's {logits_rel:.3e} (band {head_band:.3e}) {}",
            verdict(argmax_ok && logits_ok)
        );
        let (layers, ple) = live_rel(&forced, &pass, n)?;
        let past: Vec<usize> = layers
            .iter()
            .enumerate()
            .filter(|&(l, &e)| e > gemm_band(l) || e.is_nan())
            .map(|(l, _)| l)
            .collect();
        let ple_band = gemm_band(ple_layer()?);
        let ple_ok = ple <= ple_band;
        let stores_ok = layers.len() == n_layer() && past.is_empty() && ple_ok;
        ok &= stores_ok;
        println!(
            "card leg gemm: every layer's store within its band, past it at {past:?}; PLE ring \
             {ple:.3e} (band {:.3e}) {}",
            ple_band,
            verdict(stores_ok)
        );
        // The batch set, one free walk and two cut, bit for bit.
        let one = gemm_walk(m, toks, None)?.0;
        gemm_taps_off(m)?;
        fresh(m)?;
        m.prompt38(&toks[..2], Prompt38::Gemm)?;
        let last = m.prompt38(&toks[2..], Prompt38::Gemm)?;
        let logits = m.logits()?;
        let (two_stores, two_ring) = stores(m)?;
        let cut = Run {
            tokens: vec![last],
            logits: vec![logits],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: two_stores,
            ple_ring: two_ring,
        };
        ok &= same_run(
            "card plan: the batch set by two ubatches vs one ubatch",
            &cut,
            &one,
            true,
        );
        // D3K's prefill, one walk and two cut inside the selecting rows, bit
        // for bit — the only walk that crosses the route's run boundary.
        ok &= d3k_cut(m, "card plan")?;
        m.reset()?;
        Ok(ok)
    }

    /// D3K's prefill by ubatches cut at [`SPLIT`] against one ubatch of it,
    /// bit for bit, under `what` the plan's name: a token's bits depend
    /// neither on the ubatch it lands in nor on the card route's run (its
    /// 3,001 tokens run two of 2,048, or one of the whole ubatch).
    fn d3k_cut(m: &mut Qwen38Model, what: &str) -> Result<bool, GateError> {
        let (man, d3k) = input_manifest(D3K)?;
        let (_, _, prefill) = man.step()?;
        let prefill = prefill.to_vec();
        fresh(m)?;
        let last = m.prompt38(&prefill, Prompt38::Gemm)?;
        let (one_stores, one_ring) = stores(m)?;
        let one = Run {
            tokens: vec![last],
            logits: vec![m.logits()?],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: one_stores,
            ple_ring: one_ring,
        };
        fresh(m)?;
        m.prompt38(&prefill[..SPLIT], Prompt38::Gemm)?;
        let last = m.prompt38(&prefill[SPLIT..], Prompt38::Gemm)?;
        let (cut_stores, cut_ring) = stores(m)?;
        let cut = Run {
            tokens: vec![last],
            logits: vec![m.logits()?],
            taps: Vec::new(),
            routes: Vec::new(),
            stores: cut_stores,
            ple_ring: cut_ring,
        };
        Ok(same_run(
            &format!("{what}: {d3k} by ubatches cut at {SPLIT} vs one ubatch"),
            &cut,
            &one,
            true,
        ))
    }

    /// (k): the card plan loaded on the gate card (the host plan's model
    /// dropped first), then its structure, the places entry's rule, (i)
    /// against `host`, (ii) and (iii).
    fn card_leg(toks: &[u32], host: &Run, man: &RefManifest) -> Result<bool, GateError> {
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        let Opened38 { model: mut m, plan } =
            match open_at(Experts::Card, 1, ub, None, (KvQ8::F16, KvHost::Off)) {
                Ok(o) => o,
                Err(e) => {
                    println!(
                        "card leg: the card plan's load FAILED: {e} {}",
                        verdict(false)
                    );
                    return Ok(false);
                }
            };
        let mut ok = guarded("structure", &mut m, |m| card_structure(m, &plan))?;
        ok &= guarded("places rule", &mut m, places_rule)?;
        ok &= guarded("vs host", &mut m, |m| card_vs_host(m, toks, host))?;
        ok &= guarded("rows", &mut m, |m| card_rows(m, toks, &plan))?;
        ok &= guarded("gemm", &mut m, |m| card_gemm(m, man, toks))?;
        ok &= guarded("bonus", &mut m, |m| bonus_rows(m, toks, &plan))?;
        Ok(ok)
    }

    /// (k) (iv): the plan with no card budget. In the fixture tier it puts
    /// every routed expert on the card, so the gate's load runs every layer
    /// without the host leg ([`hostless`]); in the real tier the card's memory
    /// decides how many layers it puts whole, which the clause prints and does
    /// not require (on a card the file does not fit, both loads below keep
    /// every host leg). Its captured step holds the batch mem ops of the
    /// layers with a host leg, and (ii) holds under its counts
    /// ([`card_rows`]). Against the same plan loaded keeping every host leg
    /// (`HostCfg::route_trace` set: the load is made for a route trace),
    /// whose step holds every layer's go and wait and whose verify replay
    /// serves every layer on the host, while its host run holds a view of
    /// the layers with an expert off the card alone (no host kernel need read
    /// a card-resident stack): five graph and five eager steps and a
    /// verify of four rows kept whole, every token, logits row and store bit
    /// for bit. A load that runs a layer without the host leg refuses a route
    /// trace and a residency machine by name ([`whole_refusals`]), and its
    /// card route runs the whole ubatch in one run ([`whole_run`]). A load
    /// that fails is a named FAIL.
    fn card_whole(toks: &[u32]) -> Result<bool, GateError> {
        let fixture = Tier::from_env()? == Tier::Fixture;
        let levers = PlanLevers {
            card_budget_bytes: bloomery_levers::CardBudget::default(),
            ..PlanLevers::default()
        };
        let (rows, next) = verify_rows(toks)?;
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        // One load of the plan: its step's batch mem ops, then the runs, and
        // on the load without every host leg its refusals and its card
        // route's run; `None` after a load's named failure.
        let arm = |route_trace: bool| -> Result<Option<_>, GateError> {
            let opened = (|| -> Result<Opened38, GateError> {
                Open38 {
                    card: card()?,
                    ctx: CTX,
                    ub,
                    experts: Experts::Card,
                    slots: 1,
                    plan_levers: &levers,
                    host: HostCfg {
                        route_trace,
                        ..cfg().host
                    },
                    room: None,
                    residency: Residency::Off,
                    kv: KvQ8::F16,
                    kv_host: bloomery_levers::KvHost::Off,
                    mtp: None,
                }
                .plan(open_split()?)?
                .open()
            })();
            let Opened38 { model: mut m, plan } = match opened {
                Ok(o) => o,
                Err(e) => {
                    println!(
                        "card leg whole plan: the load{} FAILED: {e} {}",
                        if route_trace {
                            " keeping every host leg"
                        } else {
                            ""
                        },
                        verdict(false)
                    );
                    return Ok(None);
                }
            };
            m.capture_step()?;
            let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
            let ([b], _) = count_kinds(&m.step_graph_nodes()?, [memop]);
            let whole = hostless(&plan);
            let views = m
                .body_parts("card leg whole plan")?
                .2
                .hybrid_mut()
                .host_mut()
                .len();
            let rows_ok = route_trace || card_rows(&mut m, toks, &plan)?;
            let graph = run_steps(&mut m, toks, StepMode::Graph, true)?;
            let eager = run_steps(&mut m, toks, StepMode::Eager, true)?;
            Prefix::Steps(&toks[..PREFIX]).feed(&mut m)?;
            let verified = verify::<ROWS>(&mut m, rows, ROWS, StepMode::Graph, Some(next))?;
            let refused = if route_trace {
                true
            } else if whole == 0 {
                println!(
                    "card leg whole plan: no layer runs without the host leg, no refusal to hold"
                );
                true
            } else {
                whole_refusals(&mut m)? & whole_run(&mut m, &plan, ub, fixture)?
            };
            Ok(Some((
                (whole, views, plan.host_only.len()),
                b,
                rows_ok && refused,
                [graph, eager],
                verified,
            )))
        };
        let Some(((whole, views, host_only), b, own_ok, runs, (v, served))) = arm(false)? else {
            return Ok(false);
        };
        let Some(((_, kviews, _), kb, _, kept, (kv, kserved))) = arm(true)? else {
            return Ok(false);
        };
        // The fixture fits the card, so every layer the card expert rule does not keep on the host
        // runs without the host leg.
        let want_whole = n_layer() - host_only;
        let premise = !fixture || whole == want_whole;
        let counts = premise
            && b == shape().memops_card(whole) + shape().arrivals()
            && kb == memops() + shape().arrivals()
            && served == [(n_layer() - whole) as u64; 3]
            && kserved == [n_layer() as u64; 3]
            && [views, kviews] == [n_layer() - whole; 2];
        println!(
            "card leg whole plan: {whole} of {} layers without the host leg{}; batch_mem_op {b} \
             (want {}), with every host leg kept {kb} (want {}); the verify replay's services, \
             host calls and Cols services {served:?} (want {} each), with every host leg kept \
             {kserved:?} (want {} each); host views {views}, with every host leg kept {kviews} \
             (want {} each) {}",
            n_layer(),
            if fixture {
                format!(
                    " (want {want_whole}: the fixture fits the card, less the {host_only} the card \
                     expert rule keeps on the host)"
                )
            } else {
                " (the real tier does not require it: the card's memory decides)".to_string()
            },
            shape().memops_card(whole) + shape().arrivals(),
            memops() + shape().arrivals(),
            n_layer() - whole,
            n_layer(),
            n_layer() - whole,
            verdict(counts)
        );
        let mut ok = counts && own_ok;
        for (mode, (a, k)) in ["graph", "eager"].iter().zip(runs.iter().zip(&kept)) {
            let label = format!("whole plan: {mode} steps vs host legs kept");
            ok &= same_run(&label, a, k, false);
        }
        let pos = PREFIX + ROWS;
        ok &= same_vrun("whole plan vs host legs kept", &v, &kv, pos, kv.lane);
        Ok(ok)
    }

    /// (k) (iv)'s card route on a load that runs a layer without the host
    /// leg: in the fixture tier the card holds every routed expert, so the
    /// plan gives the route the run of the whole ubatch of `ub`
    /// (`place::widen_card_route`; the real tier prints its run and does not
    /// require it), the loaded route runs the plan's run
    /// (`Body38::card_route_run`), and D3K's prefill in one run of it is its
    /// cut walk bit for bit ([`d3k_cut`]) and its walk with every row through
    /// the last layer ([`d3k_read`]).
    fn whole_run(
        m: &mut Qwen38Model,
        plan: &PlanFacts,
        ub: usize,
        fixture: bool,
    ) -> Result<bool, GateError> {
        let widened = plan.route_run == u64::try_from(ub)?;
        let loaded = m.body("card leg whole plan")?.card_route_run();
        let ran = loaded.map(u64::try_from).transpose()? == Some(plan.route_run);
        let premise = ran && (!fixture || widened);
        println!(
            "card leg whole plan: the card route runs {} tokens a run (the ubatch's {ub}{}), \
             the loaded route {loaded:?} (want the plan's) {}",
            plan.route_run,
            if fixture {
                ": the fixture fits the card"
            } else {
                ", not required in the real tier"
            },
            verdict(premise)
        );
        Ok(premise && d3k_cut(m, "whole plan")? & d3k_read(m, plan, "whole plan")?)
    }

    /// D3K's prefill by ubatches under `what` the plan's name: where `plan`
    /// runs the last layer without the host leg ([`hostless`]), the last
    /// walk's last layer runs the head's row alone past its store writes
    /// (`Body38::ubatch_last_rows` 1; every row of the walk otherwise), and
    /// the last token, logits row and every store are, bit for bit, those of
    /// the same call with the route taps armed, which record every row and so
    /// keep every row of the last layer (the last walk's rows).
    fn d3k_read(
        m: &mut Qwen38Model,
        plan: &PlanFacts,
        what: &'static str,
    ) -> Result<bool, GateError> {
        let (man, d3k) = input_manifest(D3K)?;
        let (_, _, prefill) = man.step()?;
        let prefill = prefill.to_vec();
        let walk = |m: &mut Qwen38Model, taps: usize| -> Result<(Run, usize), GateError> {
            fresh(m)?;
            let (gpu, _, b) = m.body_parts(what)?;
            b.set_ubatch_route_taps(gpu, taps)?;
            let last = m.prompt38(&prefill, Prompt38::Gemm);
            gemm_taps_off(m)?;
            let last = last?;
            let rows = m.body(what)?.ubatch_last_rows();
            let (stores, ple_ring) = stores(m)?;
            let run = Run {
                tokens: vec![last],
                logits: vec![m.logits()?],
                taps: Vec::new(),
                routes: Vec::new(),
                stores,
                ple_ring,
            };
            Ok((run, rows))
        };
        let cut: Vec<usize> = m.body(what)?.ubatch_cut(prefill.len()).collect();
        let (widest, walked) = (cut.iter().copied().max(), cut.last().copied());
        let cuts = plan.n_l.last() == Some(&(cfg().n_expert as u64));
        let want = if cuts { Some(1) } else { walked };
        let (read, read_rows) = walk(m, 0)?;
        let (every, every_rows) = walk(m, widest.ok_or("D3K's prefill of no ids")?)?;
        let rows_ok = Some(read_rows) == want && Some(every_rows) == walked;
        println!(
            "{what}: {d3k}'s prefill: the last walk's last layer ran {read_rows} row(s) (want \
             {want:?}: {}), with the route taps armed {every_rows} (want the walk's {walked:?}) {}",
            if cuts {
                "the head's, the layer has no host leg"
            } else {
                "every row, the layer keeps its host leg"
            },
            verdict(rows_ok)
        );
        let bits_ok = same_run(
            &format!("{what}: {d3k} with the last layer over the head's row vs every row"),
            &read,
            &every,
            true,
        );
        Ok(rows_ok && bits_ok)
    }

    /// (k) (iv)'s refusals on a load that runs a layer without the host leg:
    /// a route trace attached after the load (`HostTier::attach_route_trace`)
    /// and a residency machine started after it (`HostTier::start_swap`),
    /// each refused by name, its line printing the refusal. The machine's
    /// source holds no part of any layer ([`NoParts`]).
    fn whole_refusals(m: &mut Qwen38Model) -> Result<bool, GateError> {
        const WHAT: &str = "card leg whole plan";
        let (gpu, _, body) = m.body_parts(WHAT)?;
        let tier = body.hybrid_mut();
        let (layers, n_expert) = (tier.slots().layers(), tier.slots().n_expert());
        let dir =
            std::env::temp_dir().join(format!("gate_qwen4exp_e2e-whole-{}", std::process::id()));
        let trace = RouteTrace::create(
            &dir,
            TraceHeader {
                model: cfg().path.clone(),
                arch: "qwen4exp".to_owned(),
                build: "gate_qwen4exp_e2e".to_owned(),
                n_expert,
                n_used: N_USED,
                first_layer: layers.start,
                n_layer: layers.len(),
                extra: Vec::new(),
            },
        )?;
        let traced = tier.attach_route_trace(trace);
        drop(tier.take_route_trace());
        std::fs::remove_dir_all(&dir)?;
        let view = Arc::new(DeviceTensor::upload(
            gpu.stream(),
            &tier.slots().stage_view(),
            layers.len(),
            n_expert,
        )?);
        let machine = MachineCfg {
            params: SwapParams::mid(1),
            pinned: vec![0; layers.len()],
            top_k: N_USED,
            max_rows: ROWS,
            unrouted: Vec::new(),
            deadline: Duration::from_secs(10),
            lend: Some(false),
        };
        let swapped = tier.start_swap(
            gpu.context(),
            gpu.stream(),
            view,
            Arc::new(NoParts),
            machine,
        );
        tier.stop_swap();
        let mut ok = true;
        for (asked, entry, got) in [
            ("a route trace", "HostTier::attach_route_trace", traced),
            ("a residency machine", "HostTier::start_swap", swapped),
        ] {
            let named = matches!(&got, Err(GpuError::Shape { what, detail })
                if *what == entry && detail.contains("without the host service"));
            ok &= named;
            println!(
                "{WHAT}: {asked} after the load -> {} {}",
                match &got {
                    Ok(()) => "taken".to_string(),
                    Err(e) => e.to_string(),
                },
                verdict(named)
            );
        }
        Ok(ok)
    }

    /// The source [`whole_refusals`] hands a residency machine: no part of any
    /// layer, so the machine stages nothing; any read is refused by name.
    struct NoParts;

    impl NoParts {
        fn refused(what: &'static str) -> GpuError {
            GpuError::Shape {
                what,
                detail: "a source with no part of any layer".to_owned(),
            }
        }
    }

    impl SwapSource for NoParts {
        fn union_tag(&self) -> Result<String, GpuError> {
            Err(Self::refused("NoParts::union_tag"))
        }

        fn part_bytes(&self, _layer: usize) -> &[usize] {
            &[]
        }

        fn source(&self, _layer: usize, _id: u32, _part: usize) -> Result<Piece<'_>, GpuError> {
            Err(Self::refused("NoParts::source"))
        }

        fn dest(
            &self,
            _layer: usize,
            _part: usize,
            _slot: u32,
        ) -> Result<sys::CUdeviceptr, GpuError> {
            Err(Self::refused("NoParts::dest"))
        }

        fn prepare_victim(&self, _layer: usize, _id: u32) -> Result<(), GpuError> {
            Err(Self::refused("NoParts::prepare_victim"))
        }

        fn host_resident(&self, _layer: usize, _id: u32) -> Result<bool, GpuError> {
            Err(Self::refused("NoParts::host_resident"))
        }

        fn release_host(&self, _layer: usize, _id: u32) -> Result<u64, GpuError> {
            Err(Self::refused("NoParts::release_host"))
        }
    }

    // ---------------------------------------------------- (r) refusals

    /// Positions of (kp)'s first prompt call: the point's, not a multiple of
    /// [`POOL`], so the pool it ends in is partial.
    const KP_FIRST: usize = 22;
    /// Positions of (kp)'s second prompt call.
    const KP_REST: usize = 19;
    /// Steps (kp) takes after the rest's call, each reading its logits.
    const KP_STEPS: usize = 3;

    /// The ids and every step's logits as bits of [`KP_STEPS`] greedy steps.
    type KpSteps = (Vec<u32>, Vec<Vec<u32>>);

    /// One way a state is put back in (kp): the positions the restore
    /// returned (none for a whole resume), the position the model stands at
    /// after it, the stores after the rest's call and the steps after those.
    type KpWay = (Option<u32>, u32, VRun, KpSteps);

    /// [`KP_STEPS`] steps from `last`, each greedy.
    fn kp_steps(m: &mut Qwen38Model, last: u32) -> Result<KpSteps, GateError> {
        let (mut ids, mut rows) = (Vec::new(), Vec::new());
        let mut feed = last;
        for _ in 0..KP_STEPS {
            feed = m.step(&[feed])?;
            ids.push(feed);
            rows.push(m.logits()?.iter().map(|v| v.to_bits()).collect());
        }
        Ok((ids, rows))
    }

    /// Every store and the PLE ring as a [`VRun`]'s, for [`live_diff`].
    fn kp_stores(m: &mut Qwen38Model) -> Result<VRun, GateError> {
        let (stores, ple_ring) = stores(m)?;
        Ok(VRun {
            tokens: Vec::new(),
            logits: Vec::new(),
            stores,
            ple_ring,
            lane: 0,
            next: Err(String::new()),
        })
    }

    /// (kp) (module header): a state of `ids[..KP_FIRST + KP_REST]` prompted
    /// in two calls, so a point stands at the first call's end; saved on the
    /// engine stream and on a lane, then put back three ways onto a model
    /// `fresh` from a reset, each followed by the rest's call and
    /// [`KP_STEPS`] steps from `ids`' next id. A way's refusal is its FAIL,
    /// named.
    fn snapshot_prefix(m: &mut Qwen38Model, ids: &[u32]) -> Result<bool, GateError> {
        let (k, n) = (KP_FIRST, KP_FIRST + KP_REST);
        let last = *ids.get(n).ok_or("(kp): the prefill holds too few ids")?;
        let at = u32::try_from(k)?;
        let ask = u32::try_from(k + 3)?;
        m.body_parts("(kp)")?.2.set_checkpoints(true);
        fresh(m)?;
        m.prompt38(&ids[..k], Prompt38::Pass)?;
        m.prompt38(&ids[k..n], Prompt38::Pass)?;
        let state = m.seq_save()?;
        // PIN(2026-10-30): the bound allows two inner points; this split save keeps one.
        let bound = seq38_bytes(n_gdn(), n_qsa(), n, false, KvQ8::F16);
        let derived =
            seq_positional_bytes(n_qsa(), n, KvQ8::F16) + 2 * checkpoint_bytes(n_gdn(), n_qsa());
        let lane = m.seq_lane(2 * derived)?;
        let (on_lane, pending) = m.seq_save_async(&lane)?.map_err(GateError::from)?;
        pending.land()?;
        let unbroken_stores = kp_stores(m)?;
        let unbroken = kp_steps(m, last)?;
        // The rest's call from the restored point, then the stores and the
        // steps: each way's cut has been applied by then, so every store
        // stands where the unbroken run's does, the rows below the position
        // live.
        let landed = |m: &mut Qwen38Model, put: Option<u32>| -> Result<KpWay, GateError> {
            let pos = m.pos();
            m.prompt38(&ids[k..n], Prompt38::Pass)?;
            Ok((put, pos, kp_stores(m)?, kp_steps(m, last)?))
        };
        let whole = (|| -> Result<KpWay, GateError> {
            fresh(m)?;
            m.seq_resume(&state)?;
            m.rollback(at)?;
            landed(m, None)
        })();
        let prefix_of = |m: &mut Qwen38Model, s: &Seq38| -> Result<KpWay, GateError> {
            fresh(m)?;
            let put = m.seq_resume_prefix(s, ask)?;
            landed(m, Some(put))
        };
        let prefix = prefix_of(m, &state);
        let from_lane = prefix_of(m, &on_lane);
        m.body_parts("(kp)")?.2.set_checkpoints(false);
        m.reset()?;
        let keep = state.keep_point(ask);
        let mut ok = state.bytes() as u64 == derived
            && derived <= bound
            && state.positions() as usize == n
            && keep == at;
        let mut said = format!(
            "a state of {} positions, {} bytes (derived {derived}), kept {keep} of {ask} asked",
            state.positions(),
            state.bytes()
        );
        for (name, way) in [
            ("whole and cut", &whole),
            ("prefix", &prefix),
            ("prefix of a lane's state", &from_lane),
        ] {
            match way {
                Err(e) => {
                    ok = false;
                    said += &format!("; {name} refused: {e}");
                }
                Ok((put, pos, stores, steps)) => {
                    let (layers, ple) = live_diff(stores, &unbroken_stores, n);
                    let good = *pos == at
                        && put.is_none_or(|p| p == at)
                        && steps == &unbroken
                        && layers.is_empty()
                        && !ple;
                    ok &= good;
                    said += &format!(
                        "; {name} at {pos}{}: ids {:?} and logits the unbroken run's {}, stores \
                         differing from it {layers:?} (PLE ring {ple}) {}",
                        put.map_or(String::new(), |p| format!(" (returned {p})")),
                        steps.0,
                        steps == &unbroken,
                        verdict(good)
                    );
                }
            }
        }
        println!(
            "(kp) prefix restore: {said}; every live row of every store bit for bit the \
             unbroken run's {}",
            verdict(ok)
        );
        Ok(ok)
    }

    fn refusals(m: &mut Qwen38Model) -> Result<bool, GateError> {
        let mut ok = true;
        // The four paths parse; the refusal is a name none of them is,
        // which the parser answers by naming the four.
        for s in ["step", "pass", "gemm", "auto"] {
            let got = Prompt38::parse(s);
            let named = matches!(&got, Ok(p) if p.name() == s);
            ok &= named;
            println!(
                "refusal: --prefill {s} -> {} {}",
                match &got {
                    Ok(p) => format!("accepted as {}", p.name()),
                    Err(e) => e.to_string(),
                },
                verdict(named)
            );
        }
        let got = Prompt38::parse("wide");
        let named = matches!(&got, Err(e) if e.to_string().contains("`gemm` or `auto`"));
        ok &= named;
        println!(
            "refusal: --prefill wide -> {} {}",
            match &got {
                Ok(p) => format!("accepted as {}", p.name()),
                Err(e) => e.to_string(),
            },
            verdict(named)
        );
        m.reset()?;
        m.step(&[0])?;
        // The placeholder is the header's (`ple.image_token_id`).
        let image = shape()
            .image_token
            .ok_or("the header lists no image placeholder (ple.image_token_id)")?;
        // A step refuses its one token; a pass refuses the whole pass before
        // any row of it runs.
        for (path, ids) in [
            (Prompt38::Step, &[image][..]),
            (Prompt38::Pass, &[1, image][..]),
            (Prompt38::Gemm, &[1, image][..]),
        ] {
            let before = m.pos();
            let got = m.prompt38(ids, path);
            let named =
                matches!(&got, Err(e) if e.to_string().contains("is the image placeholder"));
            let kept = m.pos() == before && m.poisoned().is_none();
            ok &= named && kept;
            println!(
                "refusal: the image placeholder {image} by {} at position {before} -> {}; \
                 position {} (kept: {kept}) {}",
                path.name(),
                match &got {
                    Ok(t) => format!("accepted, next {t}"),
                    Err(e) => e.to_string(),
                },
                m.pos(),
                verdict(named && kept)
            );
        }
        let before = m.pos();
        let past = vec![0u32; CTX + 1 - before as usize];
        for path in [Prompt38::Step, Prompt38::Pass, Prompt38::Gemm] {
            let got = m.prompt38(&past, path);
            let named = matches!(&got, Err(e) if e.to_string().contains("passes the stores"));
            let kept = m.pos() == before;
            ok &= named && kept;
            println!(
                "refusal: {} ids by {} from position {before} past {CTX} -> {}; position {} \
                 (kept: {kept}) {}",
                past.len(),
                path.name(),
                match &got {
                    Ok(t) => format!("accepted, next {t}"),
                    Err(e) => e.to_string(),
                },
                m.pos(),
                verdict(named && kept)
            );
        }
        Ok(ok)
    }

    // ------------------------------------------------- (y) resident slots

    /// Set `name`'s prefill ids.
    fn prefill_of(name: &str) -> Result<Vec<u32>, GateError> {
        let (man, _) = input_manifest(name)?;
        let (_, _, prefill) = man.step()?;
        Ok(prefill.to_vec())
    }

    /// A walk of `ids` by ubatches, cut as `split` says, from [`fresh`]: its run, its units, and the
    /// writes the slots of the long units' 8-bit planes took in it.
    fn planes_walk(
        m: &mut Qwen38Model,
        ids: &[u32],
        split: SplitWalk,
    ) -> Result<(Run, usize, u64), GateError> {
        const WHAT: &str = "pass_planes";
        m.body_parts(WHAT)?.2.set_split_walk(split)?;
        fresh(m)?;
        let written = |m: &Qwen38Model| -> Result<u64, GateError> {
            Ok(m.body(WHAT)?.prompt_planes().map_or(0, |(_, n)| n))
        };
        let before = written(m)?;
        let last = m.prompt38(ids, Prompt38::Gemm)?;
        let (units, writes) = (m.body(WHAT)?.ubatch_units(), written(m)? - before);
        let logits = m.logits()?;
        let (stores, ple_ring) = stores(m)?;
        let run = Run {
            tokens: vec![last],
            logits: vec![logits],
            taps: Vec::new(),
            routes: Vec::new(),
            stores,
            ple_ring,
        };
        Ok((run, units, writes))
    }

    /// The ids of [`pass_planes`]' prompt: one unit, and no whole number of 128-row tiles.
    const PLANE_IDS: u32 = 3_001;

    /// (pw) What the prompt's long units read of the file's low-bit dense matrices under each
    /// named `BLOOMERY_PASS_WEIGHTS`, on loads whose every layer keeps its host leg and so every row
    /// of its units. `file` holds no planes. Under each of `named`, on a prompt of [`PLANE_IDS`]:
    /// - the load holds the planes of the plan's list (`PlanInputs::prompt_twin_slots`), under `int8`
    ///   the downs of both connections of every layer among them where `mixes` says so, and none else;
    /// - a unit of 127 rows writes none and is `file`'s, bit for bit;
    /// - a walk of one unit writes each matrix once, and the same rows as two units
    ///   ([`SplitWalk::Every`]) write again only the matrices that take turns in a slot, each once,
    ///   and leave the one unit's last token, logits and every store bit for bit;
    /// - under `int8` alone the walks count int8 blocks ([`bloomery_gpu::gemm::Outliers`]): none in
    ///   127 rows, and in one unit every 256 values of each matrix once and of the rows at least
    ///   those its matrices read ([`row_blocks`]), no more outliers than blocks;
    /// - the stores that differ from `file`'s are those of every layer from the first a matrix of
    ///   the word reaches: its own for one that feeds its layer's store (the recurrent qkv, an
    ///   attention layer's k and v, the attention connection's down), the next layer's for any other.
    ///
    /// `named` is every word the file holds a matrix of, no more and no fewer: one that would run on
    /// nothing is red, and so is one left out. `mixes` is whether every down and up of the file's
    /// connections is BF16 ([`bf16_connections`]), and a run told otherwise than the file is red too: no run is green
    /// for connections it did not read. A build without the native FP8 and int8 products is a
    /// named error.
    ///
    /// FAIL-first: the variant `q38v31`, whose shared expert is Q8_0, run with `fp8-shared` named, or
    /// the fixture itself with `int8`, says that no matrix of the word's sites has 8-bit planes;
    /// `Twin8Sites::stand` writing whatever the slot holds writes each matrix twice in
    /// two units; `Reads::of_unit` without its row count gives the 127 rows the planes, refused as
    /// not written; `wide38::mix` keeping the int8 form of the rows its buffer held before makes too
    /// few row blocks; `place::prompt_twin_roles` listing every role for `fp8-shared` moves its first
    /// layer to 0. On `q38gsq` alone, whose connections run as int8: `Int8Twin::counting` adding no
    /// blocks leaves the norms' out of the count, which the other two files cannot show
    /// (`gate_hc_gated`'s clause 13 does, `wide[int8:outlier]`); `connections` left out of its words,
    /// or named for a file whose connections are Q8_0.
    fn pass_planes((named, mixes): (&[PassWeights], bool)) -> Result<bool, GateError> {
        const WHAT: &str = "pass weights";
        if !bloomery_gpu::NATIVE_FP4 {
            return Err(
                format!("{WHAT}: this build has no native FP8 and int8 products to run").into(),
            );
        }
        let inputs = PlanInputs::describe(&open_split()?)?;
        let words = PLANE_WORDS.map(|word| (word, inputs.prompt_twin_slots(word)));
        let mut whole = true;
        for (word, slots) in &words {
            let (asked, holds) = (named.contains(word), !slots.is_empty());
            let said = match (asked, holds) {
                (true, true) => "run",
                (false, false) => "not named, and no matrix of its sites has 8-bit planes",
                (true, false) => "named, and no matrix of its sites has 8-bit planes",
                (false, true) => "not named, and the file holds matrices of it",
            };
            println!(
                "{WHAT} {}: {said} {}",
                word.as_str(),
                verdict(asked == holds)
            );
            whole &= asked == holds;
        }
        let bf16 = bf16_connections(&inputs);
        let said = match (mixes, bf16) {
            (true, true) => "run as int8 planes",
            (false, false) => "NOT RUN here: not named, and the file's are not BF16",
            (true, false) => {
                "named, and the file's are not BF16, so it runs none as int8 planes: a variant cut before its map held them"
            }
            (false, true) => "not named, and every down and up of the file's is BF16",
        };
        println!("{WHAT} connections: {said} {}", verdict(mixes == bf16));
        whole &= mixes == bf16;
        if !whole {
            return Ok(false);
        }
        let levers = PlanLevers::default();
        let open = |read: PassWeights| -> Result<Qwen38Model, GateError> {
            let planned = Open38 {
                card: card()?,
                ctx: CTX,
                ub: bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?,
                experts: Experts::Host,
                slots: 1,
                plan_levers: &levers,
                host: cfg().host,
                room: None,
                residency: Residency::Off,
                kv: KvQ8::F16,
                kv_host: KvHost::Off,
                mtp: None,
            }
            .plan_reading(open_split()?, read)?;
            Ok(planned.open()?.model)
        };
        // The clause holds the words against `file` on one prompt and reads no oracle, so its ids are
        // made here: a variant needs no reference set of its own to run it.
        let prefill: Vec<u32> = (0..PLANE_IDS).map(|i| (i * 7_919 + 13) % 200_003).collect();
        let short = prefill.get(..127).ok_or("a prompt of 127 ids")?;
        let mut m = open(PassWeights::File)?;
        let held = m.body(WHAT)?.prompt_planes();
        let (file, ..) = planes_walk(&mut m, &prefill, SplitWalk::Off)?;
        let (file_short, ..) = planes_walk(&mut m, short, SplitWalk::Off)?;
        drop(m);
        println!(
            "{WHAT} file: planes {held:?} (want None) {}",
            verdict(held.is_none())
        );
        let mut ok = held.is_none();
        for (word, slots) in words {
            let name = word.as_str();
            let Some(first) = first_store(&slots)? else {
                continue;
            };
            let sites: usize = slots.iter().map(Vec::len).sum();
            let turns: usize = slots.iter().map(Vec::len).filter(|&n| n > 1).sum();
            let mut m = open(word)?;
            let (read, held) = (
                m.body(WHAT)?.pass_weights().0,
                m.body(WHAT)?.prompt_planes(),
            );
            let blocks = |m: &Qwen38Model| -> Result<_, GateError> {
                Ok(m.body(WHAT)?.take_prompt_outliers(m.gpu())?)
            };
            let (few, _, few_writes) = planes_walk(&mut m, short, SplitWalk::Off)?;
            let few_blocks = blocks(&m)?;
            let (one, units, writes) = planes_walk(&mut m, &prefill, SplitWalk::Off)?;
            let one_blocks = blocks(&m)?;
            let (two, two_units, two_writes) = planes_walk(&mut m, &prefill, SplitWalk::Every)?;
            drop(m);
            let want = (sites as u64, turns as u64);
            let counts = read == word
                && held == Some((sites, 0))
                && few_writes == 0
                && (units, two_units) == (1, 2)
                && (writes, two_writes) == want;
            println!(
                "{WHAT} {name}: the load reads {} with planes {held:?} (want ({sites}, 0)); writes: \
                 127 rows {few_writes} (want 0), {} rows in {units} unit {writes} (want {}), in \
                 {two_units} units {two_writes} (want {}) {}",
                read.as_str(),
                prefill.len(),
                want.0,
                want.1,
                verdict(counts)
            );
            let values: u64 = slots.iter().flatten().map(|m| m.rows * m.k).sum();
            let rows = row_blocks(&slots, prefill.len() as u64)?;
            let counted = match (word, few_blocks, one_blocks) {
                (PassWeights::Int8, None, Some(o)) => {
                    o.weights[1] == values / 256
                        && o.rows[1] >= rows
                        && o.weights[0] <= o.weights[1]
                        && o.rows[0] <= o.rows[1]
                }
                (PassWeights::Int8, ..) => false,
                (_, few, one) => few.is_none() && one.is_none(),
            };
            println!(
                "{WHAT} {name}: int8 blocks: 127 rows {few_blocks:?} (want None), one unit \
                 {one_blocks:?} (want {} of the matrices and {rows} or more of the rows under int8, None \
                 else) {}",
                values / 256,
                verdict(counted)
            );
            // A file of BF16 connections gives `int8` their downs, two a layer, and no other word any.
            let downs = slots.iter().flatten().filter(|m| m.mix).count();
            let want = if word == PassWeights::Int8 && mixes {
                2 * n_layer()
            } else {
                0
            };
            println!(
                "{WHAT} {name}: {downs} connections' downs among the planes (want {want}) {}",
                verdict(downs == want)
            );
            ok &= downs == want;
            let (layers, ring) = store_diff(&one, &file);
            let reach = layers.iter().copied().eq(first..n_layer()) && !same_last(&one, &file);
            println!(
                "{WHAT} {name}: stores differing from file's at layers {layers:?} (want {first}..{}), \
                 PLE ring {ring} {}",
                n_layer(),
                verdict(reach)
            );
            ok &= counts && counted && reach;
            ok &= same_run(
                &format!("{name}: 127 rows vs file"),
                &few,
                &file_short,
                true,
            );
            ok &= same_run(&format!("{name}: two units vs one"), &two, &one, true);
        }
        Ok(ok)
    }

    /// Whether the file holds every down and up of its hyper-connections, the output's too, as BF16: read off its
    /// types, not off the plan whose list the clause checks.
    fn bf16_connections(inputs: &PlanInputs) -> bool {
        let of = |t: &&ModelTensor| {
            let stem = t.name.strip_prefix("output_").or_else(|| {
                let (_, rest) = t.name.strip_prefix("blk.")?.split_once('.')?;
                Some(rest)
            });
            stem.is_some_and(|s| {
                s.starts_with("hc_") && (s.contains("_down") || s.ends_with("_up.weight"))
            })
        };
        let mut types = inputs.model.tensors.iter().filter(of).map(|t| t.ty);
        types.clone().next().is_some() && types.all(|ty| ty == GgmlType::BF16)
    }

    /// The first layer whose store the 8-bit planes of `slots` move: a matrix's own layer where its
    /// product is stored, the next layer otherwise; `None` for no matrix.
    fn first_store(slots: &[Vec<PromptTwin>]) -> Result<Option<usize>, GateError> {
        let mut first = None;
        for m in slots.iter().flatten() {
            let mut parts = m.name.split('.').skip(1);
            let (Some(layer), Some(site)) = (parts.next(), parts.next()) else {
                return Err(format!("{}: not a layer's matrix", m.name).into());
            };
            let stored = matches!(site, "attn_qkv" | "attn_k" | "attn_v" | "hc_attn_down");
            let at = layer.parse::<usize>()? + usize::from(!stored);
            first = Some(first.map_or(at, |f: usize| f.min(at)));
        }
        Ok(first)
    }

    /// The int8 blocks one unit of `m` rows makes of the rows the matrices of `slots` multiply, of every
    /// layer but the last, whose rows a walk may cut: a layer's shared expert reads one input, its
    /// mixer's projections one and its output projection one, and each of its connections its own.
    fn row_blocks(slots: &[Vec<PromptTwin>], m: u64) -> Result<u64, GateError> {
        let mut inputs = std::collections::BTreeMap::new();
        for w in slots.iter().flatten() {
            let mut parts = w.name.split('.').skip(1);
            let (Some(layer), Some(site)) = (parts.next(), parts.next()) else {
                return Err(format!("{}: not a layer's matrix", w.name).into());
            };
            let input = match site {
                "ffn_gate_shexp" | "ffn_up_shexp" => 0,
                "ssm_out" | "attn_output" => 2,
                "hc_attn_down" => 3,
                "hc_ffn_down" => 4,
                _ => 1,
            };
            if layer.parse::<usize>()? + 1 < n_layer() {
                inputs.insert((layer.to_string(), input), w.k);
            }
        }
        Ok(inputs.into_values().map(|k| m * k / 256).sum())
    }

    /// The digest of the selected slot's whole resident state: every store
    /// and the PLE ring ([`stores`]) and the lane word — the state hash a
    /// slot's solo run and its interleaved run are read against each other
    /// by ([`SlotsAdapter::state_hash`]).
    fn slot_digest(m: &mut Qwen38Model) -> Result<u64, GateError> {
        let (stores, ring) = stores(m)?;
        let lane = m.body("slots")?.lane();
        let mut h = Fnv1a64::default();
        let u16s = |h: Fnv1a64, v: &[u16]| v.iter().fold(h, |h, &w| h.bytes(&w.to_le_bytes()));
        for s in &stores {
            match s {
                Store38Host::Rec { state, ring, carry } => {
                    h = h.f32s(state).f32s(ring).f32s(carry);
                }
                Store38Host::Qsa { k, v, ring, pooled } => {
                    h = u16s(u16s(u16s(u16s(h, k), v), ring), pooled);
                }
            }
        }
        Ok(h.f32s(&ring).bytes(&lane.to_le_bytes()).value())
    }

    /// (y)'s body for the slot harness ([`slots_gate`]): the load of
    /// [`open_slots`], stream 0 window A by the pass path and stream 1
    /// window B by the ubatch path, each from [`fresh`] (the selecting
    /// planes filled, which [`slot_digest`] reads whole).
    struct Slots38 {
        experts: Experts,
        a: Vec<u32>,
        b: Vec<u32>,
    }

    impl SlotsAdapter for Slots38 {
        type Body = Body38;

        const STEPS: usize = 8;
        const TAIL: usize = 4;

        fn open(&self, slots: usize) -> Result<Qwen38Model, GateError> {
            open_slots(self.experts, slots)
        }

        fn rewind(&self, m: &mut Qwen38Model) -> Result<(), GateError> {
            fresh(m)
        }

        fn prompt(&self, m: &mut Qwen38Model, stream: usize) -> Result<u32, GateError> {
            Ok(match stream {
                0 => m.prompt38(&self.a, Prompt38::Pass)?,
                1 => m.prompt38(&self.b, Prompt38::Gemm)?,
                _ => return Err(format!("(y) runs streams 0 and 1, not {stream}").into()),
            })
        }

        fn state_hash(&self, m: &mut Qwen38Model) -> Result<u64, GateError> {
            slot_digest(m)
        }

        /// The stores ([`Body38::store_bytes`], held to the header's
        /// derivation by (s)), the commit's replay table (five u64 words a
        /// delta layer), the lane word (one device word) and the two
        /// arena-row buffers (`(1 + PASS_ROWS) · STREAMS · HIDDEN` f32).
        fn seq_bytes_derived(&self, m: &Qwen38Model) -> Result<Derived, GateError> {
            let stores = m.body("slots")?.store_bytes();
            let table = n_gdn() * runtime::stores::DELTA_REPLAY_WORDS * 8;
            let rows = (1 + PASS_ROWS) * STREAMS * HIDDEN * 4;
            Ok(Derived {
                bytes: stores + table + 4 + rows,
                terms: format!(
                    "store_bytes {stores} + the replay table {table} + the lane word 4 + the \
                     arena rows {rows}"
                ),
            })
        }

        fn seq_terms_bytes(&self, _m: &Qwen38Model) -> Result<Option<usize>, GateError> {
            let file = open_split()?;
            let inputs = PlanInputs::describe(&file)?;
            Ok(Some(usize::try_from(
                inputs.seq_terms(None).bytes(CTX as u64, 1),
            )?))
        }

        /// H5's planter ([`SlotsAdapter::plant_refusal`]): the tier through
        /// the body's own mut path.
        fn plant_refusal(&self, m: &mut Qwen38Model) -> Result<bool, GateError> {
            m.body_parts("gate_qwen4exp_e2e slots")?
                .2
                .hybrid_mut()
                .plant_refusal("a planted refusal (the slots harness's seam)");
            Ok(true)
        }

        /// H5's round of several slots: the body's one pass
        /// ([`GpuModel::step_slots`], this body's [`SlotRows`]).
        fn step_all(&self, m: &mut Qwen38Model, last: &[u32]) -> Result<Vec<u32>, GpuError> {
            let ones: Vec<[u32; 1]> = last.iter().map(|&t| [t]).collect();
            let rows: Vec<(usize, &[u32])> = ones.iter().map(|t| &t[..]).enumerate().collect();
            Ok(m.step_slots(&rows)?.ids)
        }

        /// H5's window: the tier's own refusal, read through the body's
        /// tier.
        fn tier_poisoned(&self, m: &mut Qwen38Model) -> Result<bool, GateError> {
            Ok(m.body_parts("gate_qwen4exp_e2e slots")?
                .2
                .hybrid()
                .refuse_if_poisoned("slots H5")
                .is_err())
        }
    }

    impl PassAdapter for Slots38 {
        /// The header's slot nodes ([`Shape::nodes_slot`]).
        fn added_slot_launches(&self, _m: &Qwen38Model) -> Result<Launches, GateError> {
            Ok(Launches {
                n: shape().nodes_slot(),
                terms: "the embedding 1 + the PLE conv 1 + the parked rows' copy 1".to_owned(),
            })
        }

        fn slots_launches(
            &self,
            m: &Qwen38Model,
            key: &[(usize, usize)],
        ) -> Result<usize, GateError> {
            Ok(m.body("slots")?.slots_launches(key))
        }
    }

    /// (y) the plan's slot count against the owners of the per-sequence
    /// bytes (module doc): the plan of two grows the card's kv class by
    /// exactly the bytes one sequence holds — its stores (a delta layer's
    /// lane, record, conv ring and carry) and PLE ring (`runtime::stores`'s own
    /// terms, the ones the load holds the allocations to), the lane word
    /// (one device word) and the two arena-row buffers (`(1 + PASS_ROWS) ·
    /// STREAMS · HIDDEN` f32, `seq38_bytes`' rows term), and the replay
    /// table (five u64 words per delta layer) — and at one slot is
    /// the plan every other clause loads by.
    fn slots_plan(experts: Experts) -> Result<bool, GateError> {
        let seq = {
            use runtime::stores as st;
            let rec = st::recurrent_bytes(V_HEADS, K_HEADS, HEAD_V, CONV)
                + st::delta_lane_bytes(V_HEADS, HEAD_V, LANES)
                + st::delta_record_bytes(V_HEADS, HEAD_V, ROWS)
                + st::delta_carry_bytes(V_HEADS, K_HEADS, HEAD_V);
            let sel = st::selecting_bytes(N_KV, HEAD, false, IDX_DIM, POOL, CTX);
            let ple = st::ple_ring_bytes(PLE_TAPS, PLE_DILATION, STREAMS, HIDDEN);
            let rows = (1 + PASS_ROWS) * STREAMS * HIDDEN * 4;
            u64::try_from(n_gdn())? * (rec + st::DELTA_REPLAY_BYTES)
                + u64::try_from(n_qsa())? * sel
                + ple
                + 4
                + rows as u64
        };
        let file = open_split()?;
        let inputs = PlanInputs::describe(&file)?;
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?;
        let machine = machine_for_experts(card()?, inputs.stack(), u64::try_from(ub)?, experts);
        let ctx = CTX as u64;
        let shape = (ctx, u64::try_from(ub)?);
        let plan_levers = &cfg().plan_levers;
        let plain = inputs.plan_with(&machine, shape, plan_levers, experts)?;
        let one = inputs.plan_with_slots(&machine, shape, plan_levers, experts, 1)?;
        let two = inputs.plan_with_slots(&machine, shape, plan_levers, experts, 2)?;
        let totals = |p: &model::placement::Plan| {
            let c = &p.cards[0];
            (
                c.dense_bytes,
                c.expert_bytes,
                c.rounding_bytes,
                c.kv_bytes,
                c.scratch_bytes,
                c.context_bytes,
            )
        };
        let same_at_one = totals(&plain) == totals(&one);
        let grown = two.cards[0].kv_bytes - one.cards[0].kv_bytes;
        let ok = same_at_one && grown == seq;
        println!(
            "slots plan: the plan of 2 grows the card's kv class by {grown} (one sequence's \
             stores, ring, replay table, lane word and arena rows: {seq}), and at 1 slot {} \
             the plan the load always makes {}",
            if same_at_one { "is" } else { "is not" },
            verdict(ok)
        );
        Ok(ok)
    }

    /// (y) (module doc): the harness's contracts over the plan of two and,
    /// between its halves, the body's own clauses. The clause's model is
    /// dropped with its second sequence.
    fn slots_two(experts: Experts) -> Result<bool, GateError> {
        let body = Slots38 {
            experts,
            a: prefill_of(STEP4)?,
            b: prefill_of(D1K)?,
        };
        // PIN(2026-10-05): (y)'s interleave and bytes clauses moved to
        // slots_gate H1/H3; H4/H6/H7 (reset, select, captures) are new to (y),
        // the harness's for every body.
        let mut s = slots_gate::interleave(&body)?;
        s.one_pass();
        // A third sequence past the plan is refused by name.
        let past = match s.model().add_slots(3) {
            Err(e) => e.to_string().contains("of a plan that counts 2 slots"),
            Ok(()) => false,
        };
        println!(
            "slots past the plan: add_slots(3) on a plan of 2 named the plan and the ask {past} {}",
            verdict(past)
        );
        // A verify waiting for its commit refuses a select by name, moving
        // nothing; its commit (a rollback of slot 1) then stands.
        let t = s.last(1)?;
        let m = s.model();
        m.select_slot(1)?;
        let at = m.pos();
        m.step_rows::<4>([t, t, t, t])?;
        let before = (m.pos(), m.body("slots")?.lane());
        let named = match m.select_slot(0) {
            Err(e) => e.to_string().contains("waits for its commit"),
            Ok(()) => false,
        };
        let kept = (m.pos(), m.body("slots")?.lane()) == before;
        let pending_ok = named && kept;
        println!(
            "slots pending: a select with slot 1's verify waiting named it {named}, the position \
             and lane kept {kept} {}",
            verdict(pending_ok)
        );
        m.rollback(at + 2)?;
        m.keep_rows(KeptRows::prefix(2), PassKind::Pair)?;
        // The rollback of slot 1 leaves slot 0's continuation its solo run's.
        let iso_ok = s.continues(0)?;
        println!(
            "slots rollback isolation: slot 1's verify committed 2 of its 4 rows; slot 0's next \
             {} ids {} its solo run's continuation {}",
            Slots38::TAIL,
            if iso_ok { "equal" } else { "differ from" },
            verdict(iso_ok)
        );
        let harness_ok = s.finish()?;
        Ok(past && pending_ok && iso_ok && harness_ok)
    }

    /// The slot context of (y)'s share clause: whole pages of K/V rows below
    /// [`SHARE_AT`] ([`slots_share`]).
    const SHARE_CTX: usize = 12_288;
    /// (y)'s share point: the end of slot 0's second prompt call.
    const SHARE_AT: usize = 8_192;
    /// The point slot 0 is cut back to after the share: the end of its first
    /// prompt call, inside the shared pages.
    const SHARE_CUT: usize = 4_096;

    /// (y) a prefix shared between slots (module doc), on a load of three
    /// slots at [`SHARE_CTX`] with checkpoints on. Slot 0 prompts `ids` in
    /// calls ending at [`SHARE_CUT`], [`SHARE_AT`] and [`KP_REST`] past it,
    /// its stores read and [`KP_STEPS`] steps taken; slot 1 takes slot 0's
    /// first `SHARE_AT + 3` asked (`GpuModel::seq_share_prefix`) and stands
    /// at the point, which the share returns and the share point named. A
    /// K/V plane's head holds `SHARE_CTX` rows of `HEAD` f16 values on whole
    /// pages, so its rows below the point lie on whole pages mapped, none
    /// copied; the pooled keys map their whole pages below the point and
    /// copy the one where its rows end (derived from the card's page, every
    /// selecting layer). Slot 0 is then cut back to [`SHARE_CUT`] and
    /// prompts other ids there, writing rows on the shared pages from it on,
    /// which first take memory of their own (`Store38::own_from`): half the
    /// shared pages are slot 1's alone after. Slot 1's rest call leaves every
    /// live row of every store slot 0's before the cut and its steps are
    /// slot 0's ids and logits bit for bit: the cut slot's writes never
    /// reached them. Slot 2 then prompts `ids` to [`SHARE_CUT`] and a pass of
    /// its verify rows waits for its commit: slot 2 has no share point while
    /// it waits and the one at the cut once its commit keeps a row. With a
    /// verify of slot 1's rows waiting, a share of slot 2's point onto slot
    /// 0 (the slot a verify leaves selected) is refused by name before the
    /// reset, slot 0 standing as it stood and the pass still committing. A
    /// share onto the slot it comes from, and one asked below every point,
    /// are refused by name.
    fn slots_share(experts: Experts, src: &[u32]) -> Result<bool, GateError> {
        let n = SHARE_AT + KP_REST;
        let ids: Vec<u32> = src.iter().copied().cycle().take(n + 1 + KP_REST).collect();
        let other: Vec<u32> = ids[n + 1..].to_vec();
        let last = ids[n];
        let ub = bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(SHARE_CTX)?;
        let kv = (KvQ8::F16, KvHost::Off);
        let mut m = open_ctx(experts, 3, SHARE_CTX, ub, None, kv, Planned38::open)?.model;
        let (at, ask) = (u32::try_from(SHARE_AT)?, u32::try_from(SHARE_AT + 3)?);
        let cut = u32::try_from(SHARE_CUT)?;
        m.body_parts("(y) share")?.2.set_checkpoints(true);
        m.add_slots(3)?;
        m.select_slot(0)?;
        for call in [0..SHARE_CUT, SHARE_CUT..SHARE_AT, SHARE_AT..n] {
            m.prompt38(&ids[call], Prompt38::Pass)?;
        }
        let solo_stores = kp_stores(&mut m)?;
        let solo = kp_steps(&mut m, last)?;
        m.select_slot(1)?;
        let point = m.seq_share_point(0, ask);
        let (put, moved) = m.seq_share_prefix(0, ask)?;
        let (pos, shared) = (m.pos(), m.body("(y) share")?.store_shared());
        m.select_slot(0)?;
        m.rollback(cut)?;
        m.prompt38(&other, Prompt38::Pass)?;
        m.select_slot(1)?;
        let kept = m.body("(y) share")?.store_shared();
        m.prompt38(&ids[SHARE_AT..n], Prompt38::Pass)?;
        let (layers, ple) = live_diff(&kp_stores(&mut m)?, &solo_stores, n);
        let after = kp_steps(&mut m, last)?;
        // A verify leaves slot 0 selected and holds every select until its
        // commit (`GpuModel::verify_slots`).
        m.select_slot(2)?;
        m.prompt38(&ids[..SHARE_CUT], Prompt38::Pass)?;
        m.verify_slots(&[(2, &ids[SHARE_CUT..SHARE_CUT + 2])])?;
        let waiting_point = m.seq_share_point(2, cut);
        m.commit_slots(&[1])?;
        let committed_point = m.seq_share_point(2, cut);
        let point_ok = waiting_point == 0 && committed_point == cut;
        println!(
            "slots share point while a verify waits: slot 2's {waiting_point} with its verify \
             waiting, {committed_point} once committed (want 0 and {cut}) {}",
            verdict(point_ok)
        );
        let stood = (m.pos(), m.body("(y) share")?.store_shared());
        m.verify_slots(&[(1, &other[..2])])?;
        let waits = m.seq_share_prefix(2, cut).err().map(|e| e.to_string());
        let now = (m.pos(), m.body("(y) share")?.store_shared());
        let committed = m.commit_slots(&[1]).map_err(|e| e.to_string());
        let waits_named = waits
            .as_deref()
            .is_some_and(|e| e.contains("waits for its commit"));
        let wait_ok = waits_named && now == stood && committed.is_ok();
        println!(
            "slots share while a pass waits: slot 1's verify waiting, a share of slot 2's point \
             onto slot 0 refused by name {waits_named} ({waits:?}), slot 0 at (position, shared \
             bytes) {now:?} (want {stood:?}), the pass committed {committed:?} {}",
            verdict(wait_ok)
        );
        m.select_slot(1)?;
        let below = m.seq_share_prefix(0, cut - 1).err().map(|e| e.to_string());
        m.select_slot(0)?;
        let onto_itself = m.seq_share_prefix(0, ask).err().map(|e| e.to_string());
        // Whole pages of a head's rows: a plane's head run, the point and the
        // cut all end on a page boundary, so a head's rows below the point
        // are mapped page by page. The pooled keys (a row of IDX_DIM f16
        // values every POOL positions) map their whole pages below the point,
        // and the page where the point's rows end, if any, is copied.
        let page = m.gpu().allocation_granularity()?;
        let head_row = HEAD * size_of::<u16>();
        let whole = [SHARE_CTX, SHARE_AT, SHARE_CUT]
            .iter()
            .all(|&rows| (rows * head_row).is_multiple_of(page));
        let pooled_row = IDX_DIM * size_of::<u16>();
        let pooled_at = SHARE_AT / POOL * pooled_row;
        let pooled_cut = SHARE_CUT / POOL * pooled_row;
        let mapped = n_qsa() * (2 * N_KV * SHARE_AT * head_row + pooled_at / page * page);
        let copied = n_qsa() * usize::from(!pooled_at.is_multiple_of(page)) * page;
        // The cut writes from SHARE_CUT on: in every head, and in the pooled
        // keys, the shared pages from it to the point become slot 0's own.
        let kept_want = n_qsa() * (2 * N_KV * SHARE_CUT * head_row + pooled_cut / page * page);
        let named = |e: &Option<String>| e.as_deref().is_some_and(|e| e.contains("holds no point"));
        let ok = point_ok
            && wait_ok
            && whole
            && point == at
            && put == at
            && pos == at
            && moved.mapped == mapped
            && moved.copied == copied
            && shared == mapped
            && kept == kept_want
            && layers.is_empty()
            && !ple
            && after == solo
            && named(&onto_itself)
            && named(&below);
        println!(
            "slots share: slot 1 took slot 0's first {put} of {ask} asked (share point {point}), \
             standing at {pos}, {} B mapped and {} B copied (derived {mapped} and {copied}, whole \
             pages {whole}), {shared} B shared; slot 0 cut back to {SHARE_CUT} and prompted other \
             ids, leaving {kept} B shared (derived {kept_want}); after the rest slot 1's stores \
             differ from slot 0's before the cut at {layers:?} (PLE ring {ple}), its steps {:?} \
             slot 0's {:?} {}; a share onto the slot it comes from refused by name {}, one below \
             every point {} {}",
            moved.mapped,
            moved.copied,
            after.0,
            solo.0,
            after == solo,
            named(&onto_itself),
            named(&below),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The (z) arms' ubatch: D3K's 3,001-position prefill runs as one call of
    /// three ubatches (1,024, 1,024, 953), so the NVMe arm's first ubatch
    /// reads its own rows and the two after it are read ahead.
    const ZUB: usize = 1024;

    /// One (z) arm's runs: the batch set as graph steps from a reset (with the
    /// step thread's faults across them) and as one eager pass, and D3K's
    /// prefill as one ubatch call with the graph step after it.
    fn z_runs(
        m: &mut Qwen38Model,
        toks: &[u32],
        prefill: &[u32],
    ) -> Result<([Run; 3], engram::Faults), GateError> {
        let before = engram::faults_thread();
        let steps = run_steps(m, toks, StepMode::Graph, true)?;
        let after = engram::faults_thread();
        let faults = engram::Faults {
            major: after.major - before.major,
            minor: after.minor - before.minor,
        };
        let pass = run_pass(m, toks)?;
        fresh(m)?;
        let last = m.prompt38(prefill, Prompt38::Gemm)?;
        let first = m.logits()?;
        let next = m.step(&[last])?;
        let logits = vec![first, m.logits()?];
        let (stores, ple_ring) = stores(m)?;
        let gemm = Run {
            tokens: vec![last, next],
            logits,
            taps: Vec::new(),
            routes: Vec::new(),
            stores,
            ple_ring,
        };
        Ok(([steps, pass, gemm], faults))
    }

    /// (z) The PLE table read from the NVMe tier: the host plan with the
    /// host's room given as the host arm's need less one byte, so the rule
    /// leaves the table on the NVMe tier, against the same plan at the
    /// reading's room, the table on the host; both at a ubatch of [`ZUB`].
    /// Each plan line names its tier; the NVMe arm's every token, logit and
    /// store is the host arm's bit for bit — the same rows decoded, only
    /// where they are read from moves — on the graph steps, the eager pass
    /// and the ubatch call whose later ubatches are read ahead. The step
    /// thread's faults across each arm's graph steps are printed.
    fn ple_nvme(toks: &[u32]) -> Result<bool, GateError> {
        let (man, _) = input_manifest(D3K)?;
        let (_, _, prefill) = man.step()?;
        let prefill = prefill.to_vec();
        // The host arm's need is read off the plan the loads below make: the
        // same card ([`card`], not a card by name), the same levers.
        let host_need = Open38 {
            card: card()?,
            ctx: CTX,
            ub: ZUB,
            experts: Experts::Host,
            slots: 1,
            plan_levers: &cfg().plan_levers,
            host: cfg().host,
            room: None,
            residency: Residency::Off,
            kv: KvQ8::F16,
            kv_host: bloomery_levers::KvHost::Off,
            mtp: None,
        }
        .plan(open_split()?)?
        .facts()
        .host_need
        .bytes();
        let Opened38 {
            model: mut m,
            plan: host_plan,
        } = open_at(Experts::Host, 1, ZUB, None, (KvQ8::F16, KvHost::Off))?;
        let (want, host_faults) = z_runs(&mut m, toks, &prefill)?;
        drop(m);
        let Opened38 {
            model: mut m,
            plan: nvme_plan,
        } = open_at(
            Experts::Host,
            1,
            ZUB,
            Some(host_need - 1),
            (KvQ8::F16, KvHost::Off),
        )?;
        let (got, nvme_faults) = z_runs(&mut m, toks, &prefill)?;
        drop(m);
        let (host_tier, nvme_tier) = (host_plan.ple_tier, nvme_plan.ple_tier);
        let tiers = host_tier == Some(Device::Host) && nvme_tier == Some(Device::Nvme);
        println!(
            "ple tiers: the reading's room puts the table on the {} tier, a room of the host \
             arm's need {host_need} B less one byte on the {} tier {}",
            tier_word(host_tier),
            tier_word(nvme_tier),
            verdict(tiers)
        );
        println!(
            "ple step thread faults across the batch set's graph steps: host arm {} major {} \
             minor, NVMe arm {} major {} minor (runtime values)",
            host_faults.major, host_faults.minor, nvme_faults.major, nvme_faults.minor
        );
        let mut ok = tiers;
        for ((label, last_only), (g, w)) in [
            ("ple nvme vs host: five graph steps", false),
            ("ple nvme vs host: one eager pass", true),
            (
                "ple nvme vs host: D3K by one call of three ubatches, and its step",
                false,
            ),
        ]
        .into_iter()
        .zip(got.iter().zip(&want))
        {
            ok &= same_run(label, g, w, last_only);
        }
        Ok(ok)
    }

    // ------------------------------- the fixture tier's clauses against ik

    /// The fixture-oracle clauses a run declares, held by `tier::expect_fixture_oracle` at the
    /// gate's end in both tiers: `ik_argmax_fx` at the three places the last argmax is compared
    /// ((g)'s free arm, (g)'s forced arm and (k)(iii)), (cfx) and (crx) on the batch set, and one
    /// (tfx) per (step set, feed) the run takes ([`FX_STEP_SETS`]: the two 4-token sets fed by
    /// steps, D1K and D3K fed by ubatches with ik's prefill routes planted, D3K fed by steps):
    /// 11 = 3 + (cfx) + (crx) + 5 + (dt). The real tier decides the same eleven and leaves them to the
    /// fixture tier, so its count is 11 too; D3K fed by steps is fixture-only by construction (the
    /// real tier's D3K is ubatch-fed, [`MOVED_D3K`]) and is decided all the same.
    const FX_ARGMAX: usize = 3;
    const FX_FREE: usize = 2;
    const FX_STEP_SETS: usize = 5;
    /// (dt), the draft taps' rows.
    const FX_TAPS: usize = 1;
    const FX_ORACLE: usize = FX_ARGMAX + FX_FREE + FX_STEP_SETS + FX_TAPS;

    /// A site that reaches the stream through a sigmoid: its slope is at most ¼, squared.
    const MULT_SIGMOID: f64 = 1.0 / 16.0;

    /// A gate through silu: the relative error of silu(g) is at most `1 + g(1 − σ(g))` times the
    /// gate's own, 1.28 at g = 1.28, squared.
    const MULT_SILU: f64 = 1.64;

    /// The gated-residual mixes' down and up (`hc_*_down` and `hc_*_up`, Q8_0 sites) reach the
    /// stream through σ, whose slope is at most ¼: they add under 4 % to a band
    /// ([`gemm_band`]'s derivation).
    const HC_SHARE: f64 = 1.04;

    /// One projection's term in a band: the site's tensor and file type, its two engines' joint
    /// worst-crest rounding `q` (`act_rule::site_rel(ty, arm).joint()`: ik's activation form and
    /// ours, independent) and the multiplicity of `q²` in the stream the site joins.
    struct Term {
        site: String,
        ty: GgmlType,
        q: f64,
        mult: f64,
    }

    impl Term {
        /// The site `tensor` of `file`, read under our launch `arm`. A type no launch reads is
        /// refused by name.
        fn of(file: &Split, tensor: String, arm: Arm, mult: f64) -> Result<Term, GateError> {
            let ty = file
                .find(&tensor)
                .map(|(_, t)| t.ty)
                .ok_or_else(|| format!("ik_bands: {tensor} is not in the file"))?;
            let rel = site_rel(ty, arm).ok_or_else(|| {
                format!(
                    "ik_bands: {tensor} is {ty:?}, which no launch of this program reads as \
                     {arm:?} (act_rule::site_rel)"
                )
            })?;
            Ok(Term {
                site: tensor,
                ty,
                q: rel.joint(),
                mult,
            })
        }

        /// The variance this site adds, in units of a relative error squared.
        fn var(&self) -> f64 {
            self.mult * self.q * self.q
        }

        fn text(&self) -> String {
            format!(
                "{} {:?} q {:.3e} x{:.4}",
                self.site.trim_start_matches("blk."),
                self.ty,
                self.q,
                self.mult
            )
        }
    }

    /// The bands of a fixture clause against ik's sets, per layer and at the head: the relative
    /// distance our value may sit from ik's where both engines took the same experts. Counted as
    /// the GLM gate's `gemm_bands` counts, over every projection site, since against ik every
    /// site differs (each engine rounds its activation, each its own way): a site's `q` is its
    /// two roundings' `√(q_ik² + q_ours²)` at the worst crest ([`site_rel`]); a site's variance is
    /// `mult · q²`; the variances of every site a stream has gained add
    /// (outputs of one input through different weights' rows are independent); a band is
    /// [`HC_SHARE`] times the root of the sum. `router[l]` is the stream the layer's router reads
    /// (the stream before the layer, the PLE site's terms on its layer and the layer's mixer);
    /// `stream[l]` the layer's output; `head` the logits.
    struct IkBands {
        router: Vec<f64>,
        stream: Vec<f64>,
        head: f64,
    }

    /// [`IkBands`] with our dense projections read as `arm` (`Gemv` for the steps, `Gemm` for the
    /// ubatch walk), the routed experts as `Arm::Expert` on both (the host tier's experts round
    /// as ik's do and the card's as the q8_1 forms do; the joint is the conservative of the two),
    /// from the types the file names. Every term is printed.
    ///
    /// Sites per layer, with the multiplicity of each in units of its own `q²` (the GLM gate's
    /// counts: a projection once, a sigmoid's ¼ slope squared, silu's 1.28 log-slope squared):
    /// - a delta layer: `attn_qkv` 3 (q, k and v enter the state bilinearly), `attn_gate` (the
    ///   gated norm's silu gate) 1.64, β and α 1/16 each (a sigmoid or softplus decay, slope at most
    ///   ¼), `ssm_out` 1;
    /// - a selecting layer: `attn_q` 1 + 1/16 (its rows beside each head's sigmoid gate), `attn_k`
    ///   1, `attn_v` 1, `attn_output` 1; the indexer's projections 0 (they reach the output only
    ///   by which pools are read, a selection, never a distance);
    /// - the block: the shared expert's gate 1.64, up 1 and down 1, and the routed experts' the
    ///   same (`ffn_gate_exps` through silu 1.64, `ffn_up_exps` 1, `ffn_down_exps` 1); the router
    ///   and the shared gate's `ffn_gate_inp*` are F32, which neither engine rounds;
    /// - the PLE site's `ple_key` and `ple_value`, 1 each, on its layer;
    /// - the head's `output`, 1.
    fn ik_bands(arm: Arm) -> Result<IkBands, GateError> {
        let file = open_split()?;
        let s = shape();
        println!(
            "ik_bands {arm:?}: band = {HC_SHARE} · √(Σ mult · q²), q = site_rel(ty, arm).joint() \
             at the worst crest (ik's activation form and ours, independent); the head adds \
             `output`"
        );
        let (mut c, mut router, mut stream) = (0.0f64, Vec::new(), Vec::new());
        for l in 0..n_layer() {
            let qsa = s.qsa.contains(&l);
            let mut terms = Vec::new();
            if s.ple_layer == Some(l) {
                for name in [names::ple_key(l), names::ple_value(l)] {
                    terms.push(Term::of(&file, name, arm, 1.0)?);
                }
            }
            let ple_var: f64 = terms.iter().map(Term::var).sum();
            let mixer: Vec<Term> = if qsa {
                vec![
                    Term::of(&file, names::attn_q(l), arm, 1.0 + MULT_SIGMOID)?,
                    Term::of(&file, names::attn_k(l), arm, 1.0)?,
                    Term::of(&file, names::attn_v(l), arm, 1.0)?,
                    Term::of(&file, names::attn_output(l), arm, 1.0)?,
                ]
            } else {
                vec![
                    Term::of(&file, names::attn_qkv(l), arm, 3.0)?,
                    Term::of(&file, names::attn_gate(l), arm, MULT_SILU)?,
                    Term::of(&file, names::ssm_beta(l), arm, MULT_SIGMOID)?,
                    Term::of(&file, names::ssm_alpha(l), arm, MULT_SIGMOID)?,
                    Term::of(&file, names::ssm_out(l), arm, 1.0)?,
                ]
            };
            let block = vec![
                Term::of(&file, names::ffn_gate_inp(l), arm, 1.0)?,
                Term::of(&file, names::ffn_gate_inp_shexp(l), arm, MULT_SIGMOID)?,
                Term::of(&file, names::ffn_gate_shexp(l), arm, MULT_SILU)?,
                Term::of(&file, names::ffn_up_shexp(l), arm, 1.0)?,
                Term::of(&file, names::ffn_down_shexp(l), arm, 1.0)?,
                Term::of(&file, names::ffn_gate_exps(l), Arm::Expert, MULT_SILU)?,
                Term::of(&file, names::ffn_up_exps(l), Arm::Expert, 1.0)?,
                Term::of(&file, names::ffn_down_exps(l), Arm::Expert, 1.0)?,
            ];
            let (mixer_var, block_var): (f64, f64) = (
                mixer.iter().map(Term::var).sum(),
                block.iter().map(Term::var).sum(),
            );
            c += ple_var;
            router.push(HC_SHARE * (c + mixer_var).sqrt());
            c += mixer_var + block_var;
            stream.push(HC_SHARE * c.sqrt());
            println!(
                "ik_bands {arm:?} layer {l} ({}): router {:.4e} stream {:.4e}; {}",
                if qsa { "selecting" } else { "delta" },
                router[l],
                stream[l],
                terms
                    .iter()
                    .chain(&mixer)
                    .chain(&block)
                    .map(Term::text)
                    .collect::<Vec<_>>()
                    .join("; ")
            );
        }
        let head = Term::of(&file, names::output(), arm, 1.0)?;
        let head_band = HC_SHARE * (c + head.var()).sqrt();
        println!(
            "ik_bands {arm:?} head {head_band:.4e} = {HC_SHARE} · √({c:.4e} the layers + {:.4e} {})",
            head.var(),
            head.text()
        );
        Ok(IkBands {
            router,
            stream,
            head: head_band,
        })
    }

    /// [`ik_bands`] of `arm` (`Gemv` or `Gemm`), computed and printed on the first call.
    fn fx_bands(arm: Arm) -> Result<&'static IkBands, GateError> {
        static GEMV: std::sync::OnceLock<IkBands> = std::sync::OnceLock::new();
        static GEMM: std::sync::OnceLock<IkBands> = std::sync::OnceLock::new();
        let cell = match arm {
            Arm::Gemv => &GEMV,
            Arm::Gemm => &GEMM,
            Arm::Expert => return Err("ik_bands: a dense arm is Gemv or Gemm".into()),
        };
        if let Some(b) = cell.get() {
            return Ok(b);
        }
        let b = ik_bands(arm)?;
        Ok(cell.get_or_init(|| b))
    }

    /// The fixture set `set` of a fixture-oracle clause, opened through the fixture family's
    /// check (`tier::fixture_set`: missing, stale, foreign or unfinished ends the gate by name)
    /// and then its reader.
    fn fx_set(clause: &str, set: &str) -> Result<RefManifest, GateError> {
        let path = tier::fixture_set(clause, &fixture::IK, set)?;
        let man = RefManifest::open(&path, &fixture::IK)?;
        refset::arch::qwen4exp::check_inputs(&man, set)?;
        Ok(man)
    }

    /// The fixture's `ik_argmax`: our last argmax `top` is ik's, or ik's own logit at it lies
    /// within the head's tie cap of ik's top (`flip::head_tie` at the ubatch walk's head band) —
    /// never the strict equality, which on the fixture's near-flat logits changes on any rounding
    /// change. Runs only in the fixture tier; prints its line and returns its verdict (true where
    /// the tier leaves the clause).
    fn ik_argmax_fx(vocab: usize, clause: &str, top: u32) -> Result<bool, GateError> {
        let name = format!("{clause} against ik's fixture set, as a tie band");
        if !tier::run_clause(&name, Tag::FixtureOracle)? {
            return Ok(true);
        }
        let ik = ik_last(&fx_set(&name, fixture::BATCH)?, vocab)?;
        let band = fx_bands(Arm::Gemm)?.head;
        let ok = flip::head_tie(&ik, top, band);
        println!(
            "{name}: ours {top}, ik's {}; ik's logit at ours {:.3e} below its top (tie cap {:.3e} \
             at head band {band:.3e}) {}",
            argmax(&ik),
            flip::head_gap(&ik, top),
            flip::head_cap(band, &ik),
            verdict(ok)
        );
        Ok(ok)
    }

    /// ik's picks of token `t` as the plant takes them.
    fn ik_picks(ik: &IkRoute, t: usize) -> Vec<u32> {
        ik.at(t).1.iter().map(|&e| e as u32).collect()
    }

    /// Whether a distance is inside its band; NaN is not (`d <= band` is false for it).
    fn within(d: f64, band: f64) -> bool {
        d <= band
    }

    /// The word a fixture clause prints for its outcome where it holds the cells off every flip's
    /// path: `unexercised` when none was (which cells a flip leaves off its path moves with the
    /// engine's rounding, so none is neither a pass nor a fail), else [`verdict`].
    fn outcome(ok: bool, held: usize) -> &'static str {
        if ok && held == 0 {
            "unexercised"
        } else {
            verdict(ok)
        }
    }

    /// How far below the lowest picked logit the plant puts every other expert: `e^-30` of the
    /// picks' probabilities, which the routing launch's renormalization over the picks does not
    /// see.
    const PLANT_FILLER: f32 = 30.0;

    /// The route one position and layer is planted with. `plant_ubatch_routes` plants router
    /// logits (the routing launch re-derives the ids and weights from them), and a dump of ik's
    /// prefill routes holds the picks and the final weights, so the logits are made from those:
    /// a pick's is `ln` of its final weight — the launch's softmax over the picks, renormalized,
    /// then gives the weight back (the weights sum to 1, to f32 rounding) — and every other
    /// expert's is [`PLANT_FILLER`] below the lowest pick's, so the launch picks exactly ik's set.
    /// The picks are distinct experts of the model, and every weight finite and positive: a
    /// route that is not is a named error. `at` is the (layer, position) it names.
    fn planted_route(
        picks: &[u32],
        weights: &[f32],
        at: (usize, usize),
    ) -> Result<RouteTap, GateError> {
        let bad = |what: &str| -> GateError {
            format!("plant: layer {} position {}: {what}", at.0, at.1).into()
        };
        if picks.len() != N_USED || weights.len() != N_USED {
            return Err(bad(&format!(
                "{} picks and {} weights, a position takes {N_USED}",
                picks.len(),
                weights.len()
            )));
        }
        let mut logits = vec![f32::NAN; N_EXPERT];
        let mut lowest = f32::INFINITY;
        for (&e, &w) in picks.iter().zip(weights) {
            if e as usize >= N_EXPERT {
                return Err(bad(&format!("expert {e}, the model has {N_EXPERT}")));
            }
            if !(w.is_finite() && w > 0.0) {
                return Err(bad(&format!("expert {e} has weight {w}")));
            }
            if !logits[e as usize].is_nan() {
                return Err(bad(&format!("expert {e} picked twice")));
            }
            logits[e as usize] = w.ln();
            lowest = lowest.min(logits[e as usize]);
        }
        for x in &mut logits {
            if x.is_nan() {
                *x = lowest - PLANT_FILLER;
            }
        }
        Ok(RouteTap {
            logits,
            ids: picks.to_vec(),
        })
    }

    /// The routing launch's own roundings on a planted weight, in f32 epsilons: `exp` at 2 ulp
    /// (CUDA's `expf` bound), the probability's divide by the summed exps, the chosen
    /// probabilities' f64 sum rounded once, and the weight's divide, half an epsilon each.
    const ROUTE_EPS: f64 = 3.5;

    /// The weight error of the plant's round trip, derived: a pick's logit is `ln` of ik's weight
    /// to one ulp of the logit, which the launch's `exp` returns as that relative error in the
    /// weight, and [`ROUTE_EPS`] f32 epsilons of the launch's own roundings add; the worst over
    /// the plant, in f32 epsilons and as a fraction of the head band the compare reads. No engine
    /// output shows the weights (the taps carry ids and logits), so this line is their proof.
    fn round_trip_line(plant: &[Vec<RouteTap>], head_band: f64) -> String {
        let eps = f64::from(f32::EPSILON);
        let ulp_of = |z: f32| f64::from(f32::from_bits(z.to_bits() & 0x7F80_0000)) * eps;
        let logit_ulp = plant
            .iter()
            .flatten()
            .flat_map(|t| t.ids.iter().map(|&e| ulp_of(t.logits[e as usize])))
            .fold(0.0f64, f64::max);
        let total = logit_ulp + ROUTE_EPS * eps;
        format!(
            "fx plant: weight round trip at most {total:.2e} relative ({:.1} f32 epsilons: the \
             picks' ln to one ulp of the logit {logit_ulp:.2e}, the launch's roundings \
             {ROUTE_EPS} epsilons) [derived], {:.1e} of the head band {head_band:.3e}",
            total / eps,
            total / head_band
        )
    }

    /// ik's prefill routes of a set dumped with `--prefill-routes`, as the plant takes them,
    /// `[position][layer]`: read through `RefManifest::prefill_routes` (the picks, the gathered
    /// weights and the final weights, `ffn_moe_weights_norm`, as dumped), bounded by the model's
    /// expert count.
    fn prefill_plant(man: &RefManifest, positions: usize) -> Result<Vec<Vec<RouteTap>>, GateError> {
        let routes =
            man.prefill_routes("ffn_moe_topk", "ffn_moe_weights", "ffn_moe_weights_norm")?;
        routes.check_experts(u32::try_from(cfg().n_expert)?)?;
        let layers_ok = routes.layers.len() == n_layer()
            && routes
                .layers
                .iter()
                .enumerate()
                .all(|(i, l)| l.layer as usize == i);
        if routes.n_used != N_USED || routes.positions != positions || !layers_ok {
            return Err(format!(
                "plant: the set's prefill routes hold {} layers of {} picks over {} positions, \
                 the run's prefill is {positions} positions of {} layers of {N_USED}",
                routes.layers.len(),
                routes.n_used,
                routes.positions,
                n_layer()
            )
            .into());
        }
        (0..positions)
            .map(|p| {
                routes
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(l, r)| {
                        let at = p * N_USED..(p + 1) * N_USED;
                        planted_route(&r.picks[at.clone()], &r.last[at], (l, p))
                    })
                    .collect()
            })
            .collect()
    }

    /// Whether a flip lies on an earlier flip's path: a flip at an earlier layer at this token or
    /// before.
    fn after_flip(f: &Flip, flips: &[Flip]) -> bool {
        flips
            .iter()
            .any(|g| g.layer < f.layer && g.token <= f.token)
    }

    /// The line of a flip no rule holds: its pairs, the cap at its layer and why it is not
    /// held.
    fn unheld_flip_line(arm: &str, f: &Flip, ik_routes: &[IkRoute], bands: &IkBands) -> String {
        let (row, _) = ik_routes[f.layer].at(f.token);
        let cap = flip::flip_cap(bands.router[f.layer], row);
        let pairs: Vec<String> = f
            .pairs
            .iter()
            .map(|(a, b, gap, err)| format!("{a}<-{b} gap {gap:.3e} err {err:.3e}"))
            .collect();
        format!(
            "{arm} flip layer={} token={}: ik margin {:.3e}; {} (cap {cap:.3e}): on a path no \
             band covers, not held",
            f.layer,
            f.token,
            f.margin,
            pairs.join(", ")
        )
    }

    /// Each flip, printed, and how many are held and not allowed. A flip with no earlier flip on
    /// its path reads a router input that carries rounding alone, so it is allowed only within
    /// the pair cap ([`flip::flip_cap`]) and, at its gap, the margin bound ([`flip::margin_cap`]),
    /// both at its layer's router band; past an earlier flip the input also carries that flip's
    /// other experts, which no band covers, so it is printed and counted.
    fn judge_fx_flips(
        arm: &str,
        flips: &[Flip],
        ik_routes: &[IkRoute],
        bands: &IkBands,
    ) -> (usize, usize) {
        let (mut first, mut refused) = (0usize, 0usize);
        for f in flips {
            if after_flip(f, flips) {
                println!("{}", unheld_flip_line(arm, f, ik_routes, bands));
                continue;
            }
            let (row, _) = ik_routes[f.layer].at(f.token);
            let band = bands.router[f.layer];
            let (cap, bound) = (flip::flip_cap(band, row), flip::margin_cap(band, row));
            let widest = f
                .pairs
                .iter()
                .map(|p| p.2)
                .fold(f64::NEG_INFINITY, f64::max);
            let bad = !f.allowed(cap) || widest > bound || widest.is_nan();
            first += 1;
            refused += usize::from(bad);
            println!(
                "{}; first on its path: widest gap {widest:.3e} (margin bound {bound:.3e}) {}",
                f.line(arm, cap),
                if bad {
                    "FAIL: not allowed at its layer's band"
                } else {
                    "within"
                }
            );
        }
        (first, refused)
    }

    /// (cfx): (c) free on the fixture, against ik's batch set dumped on it. Each layer's output
    /// off every flip's path within [`IkBands::stream`] of the layer ([`ik_bands`] with our
    /// dense projections on the gemv: the eager steps), the outputs past a flip printed and
    /// counted; each flip with no earlier flip on its path allowed under the pair cap and the
    /// margin bound at its layer's router band ([`judge_fx_flips`]); the last argmax a tie
    /// ([`flip::head_tie`]). Where no output lies off every flip's path the clause holds what it
    /// can (the flips, the argmax) and prints `unexercised` in place of its verdict ([`outcome`]):
    /// which cells are off a flip's path is a rounding event, not a premise. Returns the verdict
    /// and by position the first layer a flip lies on the path of (`n_layer` where none does; empty where the tier leaves the clause), which
    /// (tfx)'s 4-token sets read as their band's layer.
    fn free_fx(eager: &Run, vocab: usize) -> Result<(bool, Vec<usize>), GateError> {
        const CLAUSE: &str = "(cfx) free: each layer's output off every flip's path, each flip and \
                              the last argmax against ik's fixture set";
        if !tier::run_clause(CLAUSE, Tag::FixtureOracle)? {
            return Ok((true, Vec::new()));
        }
        let man = fx_set(CLAUSE, fixture::BATCH)?;
        let bands = fx_bands(Arm::Gemv)?;
        let table = layer_table(&man, &eager.taps, STREAMS * HIDDEN, n_layer())?;
        let ik_routes = (0..n_layer())
            .map(|l| IkRoute::read(&man, l, N_EXPERT, N_USED))
            .collect::<Result<Vec<_>, _>>()?;
        let flips = route_flips(&eager.routes, &ik_routes)?;
        let (first, refused) = judge_fx_flips("fx free", &flips, &ik_routes, bands);
        let firsts = first_flip_layers(&flips, eager.taps.len(), n_layer());
        let (mut worst, mut past, mut held) = ((0.0f64, 0usize, 0usize), Vec::new(), 0usize);
        let mut exempt = 0usize;
        for (l, row) in table.iter().enumerate() {
            let mut cells = Vec::new();
            for (t, e) in row.iter().enumerate() {
                let Some(e) = *e else {
                    cells.push("-".to_string());
                    continue;
                };
                let frac = e / bands.stream[l];
                if on_path(&flips, l, t, false) {
                    exempt += 1;
                    cells.push(format!("{frac:.3}*"));
                    continue;
                }
                held += 1;
                if frac > worst.0 {
                    worst = (frac, l, t);
                }
                if !within(e, bands.stream[l]) {
                    past.push((l, t));
                }
                cells.push(format!("{frac:.3}"));
            }
            println!(
                "fx free table layer={l} l_out_rel over its band {:.3e} by position {} (* past a \
                 flip: printed)",
                bands.stream[l],
                cells.join(" ")
            );
        }
        let layers_ok = past.is_empty();
        if held == 0 {
            println!(
                "cfx: unexercised past the first flip's layer (held 0 of {} cells)",
                held + exempt
            );
        }
        let ik = ik_last(&man, vocab)?;
        let ours = eager.logits.last().ok_or("no logits")?;
        let top = argmax(ours);
        let tie = flip::head_tie(&ik, top, bands.head);
        let ok = layers_ok && refused == 0 && tie;
        println!(
            "fx free: {} tokens, {} flips ({first} first on their path, {refused} of those not \
             allowed); {held} (layer, position) outputs off every flip's path, worst {:.3} of its \
             band at layer {} position {}, past it at {past:?}, {exempt} past a flip printed; \
             first layer a flip lies on the path of, by position {firsts:?}; last argmax ours={top} \
             ik={}, ik's logit at ours {:.3e} below its top (tie cap {:.3e} at head band \
             {:.3e}); logits_rel {:.3e} (printed) {}",
            eager.tokens.len(),
            flips.len(),
            worst.0,
            worst.1,
            worst.2,
            argmax(&ik),
            flip::head_gap(&ik, top),
            flip::head_cap(bands.head, &ik),
            bands.head,
            rel(ours, &ik),
            outcome(ok, held)
        );
        Ok((ok, firsts))
    }

    /// (crx): the ubatch walk of the batch set with ik's own routing planted at every layer and
    /// position — ik's `ffn_moe_topk-L` and final weights `ffn_moe_weights_norm-L`
    /// ([`planted_route`]) — so no flip can happen and the error model alone separates us from
    /// ik. Held, against ik's batch set dumped on the fixture, at [`ik_bands`] with our dense
    /// projections on the GEMM: every planted id taken (as sets, ik's order is not the launch's);
    /// at every layer our router's logits, which read the stream after that layer's mixer and so
    /// carry every layer before it, within the layer's router band ([`IkBands::router`], the
    /// ubatch walk taps no layer's output); the last layer's output within its band; the last
    /// logits within the head band; the last argmax a tie ([`flip::head_tie`]). The picks are
    /// held exactly (our walk's ids against ik's); the weights by no engine output (the taps carry
    /// ids and logits): [`round_trip_line`] prints their error bound beside the head band.
    fn forced_fx(m: &mut Qwen38Model, toks: &[u32]) -> Result<bool, GateError> {
        const CLAUSE: &str = "(crx) ik-routed: ik's picks and final weights planted, each layer's \
                              router logits, the last layer's output, the logits and the argmax \
                              against ik's fixture set";
        if !tier::run_clause(CLAUSE, Tag::FixtureOracle)? {
            return Ok(true);
        }
        let man = fx_set(CLAUSE, fixture::BATCH)?;
        let bands = fx_bands(Arm::Gemm)?;
        let n = toks.len();
        let mut ik_routes = Vec::with_capacity(n_layer());
        let mut plant: Vec<Vec<RouteTap>> = (0..n).map(|_| Vec::with_capacity(n_layer())).collect();
        for l in 0..n_layer() {
            let ik = IkRoute::read(&man, l, N_EXPERT, N_USED)?;
            let w = tap(&man, &format!("ffn_moe_weights_norm-{l}"))?;
            if ik.tokens() != n || w.len() != n * N_USED {
                return Err(format!(
                    "layer {l}: ik routes {} tokens and {} final weights, the run {n} tokens of \
                     {N_USED}",
                    ik.tokens(),
                    w.len()
                )
                .into());
            }
            for (t, row) in plant.iter_mut().enumerate() {
                row.push(planted_route(
                    &ik_picks(&ik, t),
                    &w[t * N_USED..(t + 1) * N_USED],
                    (l, t),
                )?);
            }
            ik_routes.push(ik);
        }
        println!("{}", round_trip_line(&plant, bands.head));
        let walk = gemm_walk(m, toks, Some(&plant));
        gemm_taps_off(m)?;
        let (run, routes) = walk?;
        let streams = m.target_streams(TargetRows::Ubatch, n)?;
        let mut taken = 0usize;
        let mut other = Vec::new();
        for (t, ours) in routes.iter().enumerate() {
            for (l, o) in ours.iter().enumerate() {
                let (mut got, mut want) = (o.ids.clone(), ik_picks(&ik_routes[l], t));
                got.sort_unstable();
                want.sort_unstable();
                if got == want {
                    taken += 1;
                } else {
                    other.push((l, t));
                }
            }
        }
        let cells = n * n_layer();
        let ids_ok = routes.len() == n && taken == cells;
        println!(
            "fx ik-routed: ik's picks taken at {taken} of {cells} (layer, position) cells, others \
             {:?} {}",
            &other[..other.len().min(8)],
            verdict(ids_ok)
        );
        let mut ok = ids_ok;
        let mut past = Vec::new();
        for (l, ik_route) in ik_routes.iter().enumerate().take(n_layer()) {
            let worst = (0..n)
                .map(|t| {
                    routes
                        .get(t)
                        .and_then(|r| r.get(l))
                        .map_or(f64::INFINITY, |o| rel(&o.logits, ik_route.at(t).0))
                })
                .fold(0.0f64, f64::max);
            let band = bands.router[l];
            if !within(worst, band) {
                past.push(l);
            }
            println!(
                "fx ik-routed: layer {l} router logits' distance from ik's, worst over positions \
                 {worst:.3e} (band {band:.3e}, {:.3} of it)",
                worst / band
            );
        }
        let routers_ok = past.is_empty();
        ok &= routers_ok;
        println!(
            "fx ik-routed: every layer's router logits within its band, past it at {past:?} {}",
            verdict(routers_ok)
        );
        let last = n_layer() - 1;
        let width = STREAMS * HIDDEN;
        let ik_out = tap(&man, &format!("l_out-{last}"))?;
        let out = (0..n)
            .map(|t| {
                match (
                    streams.get(t * width..(t + 1) * width),
                    ik_out.get(t * width..(t + 1) * width),
                ) {
                    (Some(a), Some(b)) => rel(a, b),
                    _ => f64::INFINITY,
                }
            })
            .fold(0.0f64, f64::max);
        let out_ok = out <= bands.stream[last];
        ok &= out_ok;
        println!(
            "fx ik-routed: layer {last} output's distance from ik's, worst over positions \
             {out:.3e} (band {:.3e}, {:.3} of it) {}",
            bands.stream[last],
            out / bands.stream[last],
            verdict(out_ok)
        );
        let vocab = m.body("forced_fx")?.vocab();
        let ik = ik_last(&man, vocab)?;
        let ours = run.logits.first().ok_or("no logits")?;
        let top = argmax(ours);
        let logits_rel = rel(ours, &ik);
        let logits_ok = logits_rel <= bands.head;
        let tie = flip::head_tie(&ik, top, bands.head);
        ok &= logits_ok && tie;
        println!(
            "fx ik-routed: last logits' distance from ik's {logits_rel:.3e} (head band {:.3e}, \
             {:.3} of it); last argmax ours={top} (returned {}) ik={}, ik's logit at ours {:.3e} \
             below its top (tie cap {:.3e}) {}",
            bands.head,
            logits_rel / bands.head,
            run.tokens[0],
            argmax(&ik),
            flip::head_gap(&ik, top),
            flip::head_cap(bands.head, &ik),
            verdict(logits_ok && tie && run.tokens[0] == top)
        );
        ok &= run.tokens[0] == top;
        Ok(ok)
    }

    /// How a (tfx) step set's prefill is fed.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FxFeed {
        /// One captured step a position, from a reset: our routing.
        Steps,
        /// Ubatches from a reset with ik's prefill routes planted ([`prefill_plant`]).
        PlantedUbatches,
    }

    impl FxFeed {
        fn name(self) -> &'static str {
            match self {
                FxFeed::Steps => "steps",
                FxFeed::PlantedUbatches => "ubatches with ik's prefill routes planted",
            }
        }

        /// Our dense projections' launch arm: the ubatch walk's stores carry the GEMM's rounding.
        fn arm(self) -> Arm {
            match self {
                FxFeed::Steps => Arm::Gemv,
                FxFeed::PlantedUbatches => Arm::Gemm,
            }
        }
    }

    /// (dt): the block draft's taps at a layer's attention input ([`FeatureTap::AttnInput`]) are
    /// ik's `hc_mixed` rows, the streams mixed by each layer's first hyper-connection, at the
    /// last position of the 4-token node-by-node set: tapped by the captured step after the
    /// prefill by steps, and by the ubatch walk over the whole prompt. Held within
    /// [`IkBands::stream`] of the layer (the mix's own sites are in it) up to the first layer a
    /// flip of the batch set lies on the path of, `first`: a layer's mix reads the layers below
    /// it alone. The stream mean, the other point, must lie past that band at every held layer
    /// but the first, whose four streams are the one embedding: a tap that ignored its point
    /// would pass nothing else here.
    fn draft_taps(m: &mut Qwen38Model, toks: &[u32], first: usize) -> Result<bool, GateError> {
        let set = fixture::STEP4_EVERY_NODE;
        let clause = "(dt) the draft taps: each layer's attention input against ik's hc_mixed";
        if !tier::run_clause(clause, Tag::FixtureOracle)? {
            return Ok(true);
        }
        tier::fixture_set(clause, &fixture::IK, set)?;
        let (man, _, tok, prefill, _) = set_open((set, &fixture::IK), Some((toks, first)))?;
        let want = (0..n_layer())
            .map(|l| tap_at(&man, &format!("hc_mixed-{l}"), 0))
            .collect::<Result<Vec<_>, _>>()?;
        let layers: Vec<usize> = (0..n_layer()).collect();
        let held = (first + 1).min(n_layer());
        let mut ok = true;
        for point in [FeatureTap::AttnInput, FeatureTap::LayerInput] {
            m.set_draft_tap_point(Some(point))?;
            m.set_draft_taps(&layers)?;
            ok &= tapped_structure(m, point)?;
            for feed in [FxFeed::Steps, FxFeed::PlantedUbatches] {
                fresh(m)?;
                let got = match feed {
                    FxFeed::Steps => {
                        m.prompt38(&prefill, Prompt38::Step)?;
                        m.step(&[tok])?;
                        m.draft_taps(1)?.to_vec()
                    }
                    FxFeed::PlantedUbatches => {
                        let mut row = Vec::new();
                        m.prefill_tapped(toks, Prompt38::Gemm, 1, &mut |_, rows| {
                            row = rows.to_vec();
                            Ok(())
                        })?;
                        row
                    }
                };
                if got.len() != n_layer() * HIDDEN {
                    return Err(
                        format!("(dt): {} tapped values, not a row a layer", got.len()).into(),
                    );
                }
                let bands = fx_bands(feed.arm())?;
                let rels: Vec<f64> = (0..n_layer())
                    .map(|l| rel(&got[l * HIDDEN..(l + 1) * HIDDEN], &want[l]))
                    .collect();
                let good = (0..held).all(|l| match point {
                    FeatureTap::AttnInput => within(rels[l], bands.stream[l]),
                    FeatureTap::LayerInput => l == 0 || !within(rels[l], bands.stream[l]),
                });
                let cells: Vec<String> = rels
                    .iter()
                    .zip(&bands.stream)
                    .map(|(r, b)| format!("{r:.3e}/{b:.3e}"))
                    .collect();
                println!(
                    "(dt) {point:?} fed by {}: rel to hc_mixed / band by layer {}; layers 0..{held} \
                     {} {}",
                    match feed {
                        FxFeed::Steps => "steps",
                        FxFeed::PlantedUbatches => "one ubatch",
                    },
                    cells.join(" "),
                    match point {
                        FeatureTap::AttnInput => "within",
                        FeatureTap::LayerInput => "past it from layer 1",
                    },
                    verdict(good)
                );
                ok &= good;
            }
            ok &= tapped_units(m, toks, point)?;
            ok &= tapped_on_card(m, toks, point)?;
        }
        // The stream mean (the load's own point) against the streams themselves.
        set_taps(m, true)?;
        fresh(m)?;
        m.prompt38(&prefill, Prompt38::Step)?;
        m.set_mode(StepMode::Eager);
        m.step(&[tok])?;
        let mean = m.draft_taps(1)?.to_vec();
        let (gpu, _, body) = m.body_parts("draft_taps")?;
        let streams = body.taps(gpu)?;
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        let wrong: Vec<usize> = (1..n_layer())
            .filter(|l| {
                let below = &streams[(l - 1) * STREAMS * HIDDEN..l * STREAMS * HIDDEN];
                let s = |i: usize, c: usize| below[i * HIDDEN + c];
                let want: Vec<f32> = (0..HIDDEN)
                    .map(|c| (((s(0, c) + s(1, c)) + s(2, c)) + s(3, c)) * 0.25)
                    .collect();
                !same_bits(&mean[l * HIDDEN..(l + 1) * HIDDEN], &want)
            })
            .collect();
        println!(
            "(dt) LayerInput fed by an eager step: the mean of the streams the layer below left, \
             bit for bit, at layers 1..{}; differing at {wrong:?} {}",
            n_layer(),
            verdict(wrong.is_empty())
        );
        ok &= wrong.is_empty();
        m.set_draft_taps(&[])?;
        m.set_draft_tap_point(Some(FeatureTap::LayerInput))?;
        fresh(m)?;
        m.capture_step()?;
        Ok(ok)
    }

    /// Every tapped row of the prompt's ubatch at `point`, the walk cut into two units
    /// ([`SplitWalk::Every`]) against one: bit for bit. Every row, since a second unit that wrote
    /// its rows from the walk's first row leaves the last one as the walk before left it. Leaves
    /// the split walk off.
    fn tapped_units(
        m: &mut Qwen38Model,
        toks: &[u32],
        point: FeatureTap,
    ) -> Result<bool, GateError> {
        let mut run = |w: SplitWalk| -> Result<(Vec<f32>, usize), GateError> {
            m.body_parts("tapped_units")?.2.set_split_walk(w)?;
            fresh(m)?;
            let mut all = Vec::new();
            m.prefill_tapped(toks, Prompt38::Gemm, toks.len(), &mut |_, rows| {
                all.extend_from_slice(rows);
                Ok(())
            })?;
            Ok((all, m.body("tapped_units")?.ubatch_units()))
        };
        let one = run(SplitWalk::Off)?;
        let two = run(SplitWalk::Every);
        m.body_parts("tapped_units")?
            .2
            .set_split_walk(SplitWalk::Off)?;
        let two = two?;
        let want = toks.len() * n_layer() * HIDDEN;
        let ok = (one.1, two.1) == (1, 2)
            && one.0.len() == want
            && two.0.len() == want
            && same_bits(&two.0, &one.0);
        println!(
            "(dt) {point:?} of {} rows by {} units and by {} (want 2 and 1), {} and {} values \
             (want {want}), bit for bit {}",
            toks.len(),
            two.1,
            one.1,
            two.0.len(),
            one.0.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The rows of all the prompt's positions but the first as a second stream copies them on the card
    /// ([`ChainBody::prompt_on_card`]) against the host path's ([`GpuModel::prefill_tapped`]), by ubatches, by passes and by
    /// the path the call picks: the same sink calls, rows and argmax. The window opens inside the first unit, so a
    /// hand-over that ignored the rows before it shows in the calls' first rows.
    fn tapped_on_card(
        m: &mut Qwen38Model,
        toks: &[u32],
        point: FeatureTap,
    ) -> Result<bool, GateError> {
        let window = toks.len() - 1;
        let width = m.draft_tap_width();
        let mut ok = true;
        for path in [Prompt38::Gemm, Prompt38::Pass, Prompt38::Auto] {
            fresh(m)?;
            let (mut calls, mut rows) = (Vec::new(), Vec::new());
            let next = m.prefill_tapped(toks, path, window, &mut |first, got| {
                calls.push((first, got.len() / width));
                rows.extend_from_slice(got);
                Ok(())
            })?;
            fresh(m)?;
            let to = m.body_parts("tapped_on_card")?.0.context().new_stream()?;
            let mut laid = DeviceBuffer::<u32>::zeroed(&to, toks.len() * width)?;
            let (mut card_calls, mut card_rows) = (Vec::new(), Vec::new());
            let mut sink = |first: u32, taps: CardTaps<'_>| {
                let (n, _) = taps.shape();
                taps.lay(&to, &mut laid)?;
                card_calls.push((first, n));
                let got = laid.to_host_vec(&to)?;
                card_rows.extend(got[..n * width].iter().map(|&v| f32::from_bits(v)));
                Ok(())
            };
            let card_next = match path {
                Prompt38::Auto => Body38::prompt_on_card(m, toks, window, &mut sink)?,
                path => Some(m.prefill_tapped_on_card(toks, path, window, &mut sink)?),
            };
            let good = card_next == Some(next)
                && card_calls == calls
                && rows.len() == window * width
                && same_bits(&card_rows, &rows);
            println!(
                "(dt) {point:?} of the last {window} rows by {path:?} on the card: {} sink calls (the host path's {}), {} \
                 values (want {}), bit for bit with the host path's, argmax {card_next:?} (want {next}) {}",
                card_calls.len(),
                calls.len(),
                card_rows.len(),
                window * width,
                verdict(good)
            );
            ok &= good;
        }
        Ok(ok)
    }

    /// The captured step with every layer tapped at `point`: the nodes and the copies the program
    /// counts, an attention input's tap one copy a layer, the stream mean's one launch a layer
    /// past the first and the embedding's copy.
    fn tapped_structure(m: &mut Qwen38Model, point: FeatureTap) -> Result<bool, GateError> {
        let nodes = m.capture_step()?;
        let (counted, _, copies) = m.body("tapped_structure")?.step_launches();
        let memcpy = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY;
        let ([c], _) = count_kinds(&m.step_graph_nodes()?, [memcpy]);
        let taps = match point {
            FeatureTap::AttnInput => n_layer(),
            FeatureTap::LayerInput => 1,
        };
        let want = shape().arrivals() + taps;
        let ok = nodes == counted && c == want && copies == want;
        println!(
            "(dt) {point:?}: the captured step holds {nodes} nodes (the program counts {counted}), \
             {c} copies (want {want}; the program counts {copies}) {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// (tfx): step set `set` of the fixture, its prefill fed by `feed` from a reset, then the
    /// step eagerly with the taps armed, against ik's set dumped on the fixture. Held:
    /// - each layer's output below the first layer a flip lies on the path of
    ///   ([`IkBands::stream`] of the layer): the step's own flips, found against ik's step
    ///   routes in the set, and the prefill's. The prefill carries none where ik's routes are
    ///   planted; for the 4-token sets fed by steps (`band`: the batch set's tokens and the first
    ///   flip layer of its last position, (cfx)'s) it carries the batch set's; for a long set fed
    ///   by steps it carries a flip at every layer from 1 on at some position (a layer-0 flip
    ///   alters only layer 0's output at its position: layer 0's stores read the embeddings),
    ///   so layer 0, whose delta state is a long recurrence over the embeddings, is the one
    ///   held;
    /// - the last argmax a tie ([`flip::head_tie`]), always: its cap is wide against a flip's
    ///   distance;
    /// - the last logits within the head band where no flip lies on the path of the last layer;
    ///   printed otherwise.
    ///
    /// Where no layer is held the step holds the argmax alone and prints `unexercised` in place of
    /// its verdict ([`outcome`]).
    ///
    /// D3K's step reads a selection (751 pools past 512): ik keeps up to three keys of the 513th
    /// pool that ours does not (the difference q38sel measured), a few keys among 2,051 in one
    /// softmax, far inside the band.
    fn step_fx(
        m: &mut Qwen38Model,
        set: &str,
        feed: FxFeed,
        band: Option<(&[u32], usize)>,
    ) -> Result<bool, GateError> {
        let clause = format!(
            "(tfx) step set {set} fed by {}: layer outputs below the first flip, logits and argmax \
             against ik's fixture set",
            feed.name()
        );
        if !tier::run_clause(&clause, Tag::FixtureOracle)? {
            return Ok(true);
        }
        tier::fixture_set(&clause, &fixture::IK, set)?;
        let (man, pos, tok, prefill, first_batch) = set_open((set, &fixture::IK), band)?;
        refset::arch::qwen4exp::check_inputs(&man, set)?;
        let bands = fx_bands(feed.arm())?;
        fresh(m)?;
        let t = Instant::now();
        match feed {
            FxFeed::Steps => {
                if !prefill.is_empty() {
                    m.prompt38(&prefill, Prompt38::Step)?;
                }
            }
            FxFeed::PlantedUbatches => {
                let plant = prefill_plant(&man, prefill.len())?;
                println!("{}", round_trip_line(&plant, bands.head));
                {
                    let (gpu, _, b) = m.body_parts("step_fx")?;
                    b.plant_ubatch_routes(gpu, Some((0, &plant)))?;
                }
                let walked = m.prompt38(&prefill, Prompt38::Gemm);
                gemm_taps_off(m)?;
                walked?;
            }
        }
        let fed = t.elapsed().as_secs_f64();
        let r = run_last(m, tok)?;
        let ik_routes = (0..n_layer())
            .map(|l| IkRoute::read(&man, l, N_EXPERT, N_USED))
            .collect::<Result<Vec<_>, _>>()?;
        let flips = route_flips(&r.routes, &ik_routes)?;
        let step_first = flips.iter().map(|f| f.layer).min().unwrap_or(n_layer());
        let prefill_first = match (feed, band) {
            (FxFeed::PlantedUbatches, _) => n_layer(),
            (FxFeed::Steps, Some(_)) => first_batch,
            (FxFeed::Steps, None) => 1.min(n_layer()),
        };
        let held = prefill_first.min(step_first);
        let arm = format!("step {set}");
        let refused = if feed == FxFeed::PlantedUbatches {
            judge_fx_flips(&arm, &flips, &ik_routes, bands).1
        } else {
            for f in &flips {
                println!("{}", unheld_flip_line(&arm, f, &ik_routes, bands));
            }
            0
        };
        let rels = layer_rels(&man, &r.taps, STREAMS * HIDDEN, n_layer())?;
        let mut past = Vec::new();
        for (l, &(e, _)) in rels.iter().enumerate() {
            let on = l < held;
            if on && !within(e, bands.stream[l]) {
                past.push(l);
            }
            println!(
                "step {set} layer={l} l_out_rel={e:.3e} (band {:.3e}, {:.3} of it{})",
                bands.stream[l],
                e / bands.stream[l],
                if on {
                    ", held"
                } else {
                    ", on a flip's path: printed"
                }
            );
        }
        let layers_ok = past.is_empty() && refused == 0;
        if held == 0 {
            println!(
                "tfx {set}: unexercised past the first flip's layer (held 0 of {} layers)",
                n_layer()
            );
        }
        let vocab = m.body("step_fx")?.vocab();
        let ik = ik_last(&man, vocab)?;
        let ours = r.logits.last().ok_or("no logits")?;
        let top = argmax(ours);
        let tie = flip::head_tie(&ik, top, bands.head);
        let logits_rel = rel(ours, &ik);
        let logits_ok = held < n_layer() || logits_rel <= bands.head;
        let ok = layers_ok && tie && logits_ok;
        println!(
            "step {set}: position {pos} after {} fed by {} ({fed:.1} s, runtime value); {} flips at \
             the step, first on its path at layer {step_first} (the prefill's {prefill_first}), \
             layers 0..{held} held, past the band at {past:?}; argmax ours={top} ik={}, ik's logit at \
             ours {:.3e} below its top (tie cap {:.3e} at head band {:.3e}); logits_rel \
             {logits_rel:.3e} ({}) {}",
            prefill.len(),
            feed.name(),
            flips.len(),
            argmax(&ik),
            flip::head_gap(&ik, top),
            flip::head_cap(bands.head, &ik),
            bands.head,
            if held < n_layer() {
                "printed: a flip lies on the path"
            } else {
                "held"
            },
            outcome(ok, held)
        );
        Ok(ok)
    }

    /// The reason D3K has no step-fed walk of 3,000 steps, printed where its
    /// clauses stand.
    const MOVED_D3K: &str = "(q2) MOVED(2026-10-08, gatecensus R8): D3K's step-fed walk (3,000 \
        steps) is replaced by D1K's passes = steps and windows over the selector region's \
        boundaries from a shared GEMM prefix; D3K's ik compare is the GEMM-fed one.";

    /// (kv)'s clause line.
    const KV_CLAUSE: &str = "(kv) the q8_0 cache: store bytes, graph = eager = pass, D3K's step";
    const KV_HOST_CLAUSE: &str =
        "(kvh) BLOOMERY_KV_HOST=all: the planes on the host, the same bits";
    /// (kvi)'s clause line.
    const KV_IDLE_CLAUSE: &str = "(kvi) a prompt's reads of the host, told ahead: none once an idle slot gave, the same bits";
    /// (kvst)'s clause line.
    const KV_STAGE_CLAUSE: &str =
        "(kvst) a ubatch's card copy of host K/V: the same bits, and in place with no room for it";
    /// (kvg)'s clause line.
    const KV_GROW_CLAUSE: &str =
        "(kvg) a slot the card has no page for: refused alone, its pages given back, the same bits";

    /// (kvy)'s clause line.
    const KV_YIELD_CLAUSE: &str =
        "(kvy) an idle slot's pages, a spilled slot's reset and a round with no capture: same bits";

    /// The words of `BLOOMERY_PASS_WEIGHTS` that read 8-bit planes on this family, (pw)'s.
    const PLANE_WORDS: [PassWeights; 3] =
        [PassWeights::Fp8Shared, PassWeights::Fp8, PassWeights::Int8];
    /// (pw)'s clause line.
    const PLANES_CLAUSE: &str =
        "(pw) the long units' 8-bit planes: written once a walk, which layers they reach";
    /// Where the whole run's (pw) went.
    const MOVED_PW: &str = "(pw) MOVED(2027-01-02): the long units' 8-bit planes run on the fixture \
                            variants with such matrices, by gate-gpu-qwen4exp-pass-weights";

    /// A run of one clause alone.
    enum Alone {
        /// (bk2), on the file named.
        TwoSegments(std::path::PathBuf),
        /// (pw), under the words named, and whether the run is to read the file's hyper-connections as int8 planes.
        PassWeights(Vec<PassWeights>, bool),
    }

    /// The clause the arguments name for a run alone; `None` with no argument.
    fn alone() -> Result<Option<Alone>, GateError> {
        let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
        let word = |w: &std::ffi::OsString| PLANE_WORDS.into_iter().find(|p| w == p.as_str());
        let named = match args.as_slice() {
            [] => return Ok(None),
            [flag, file] if flag == "--two-segments" => Some(Alone::TwoSegments(file.into())),
            [flag, words @ ..] if flag == "--pass-weights" => {
                let (words, mixes) = match words {
                    [words @ .., last] if last == "connections" => (words, true),
                    words => (words, false),
                };
                let words: Option<Vec<PassWeights>> = words.iter().map(word).collect();
                (words.filter(|words| !words.is_empty()))
                    .map(|words| Alone::PassWeights(words, mixes))
            }
            _ => None,
        };
        let said = "usage: gate_qwen4exp_e2e [--two-segments FILE | --pass-weights WORD... [connections]] \
                    (fp8-shared, fp8, int8)";
        (named.map(Some)).ok_or_else(|| format!("{said}, not {args:?}").into())
    }

    /// One clause alone, and the tally of it.
    fn run_alone(clause: Alone) -> Result<(), GateError> {
        let ok = match clause {
            Alone::TwoSegments(file) => {
                let host = bloomery_levers::at_main(&[])?.host();
                crate::whole_layers38::two_segments(&file, host)?
            }
            Alone::PassWeights(words, mixes) => {
                let ok = init()?;
                bloomery_gpu_gates::pin_step_thread("gate_qwen4exp_e2e")?;
                tier::sc(PLANES_CLAUSE)?;
                pass_planes((&words, mixes))? && ok
            }
        };
        println!("{}", tier::tally_line());
        if ok { Ok(()) } else { Err(checks_failed()) }
    }

    pub fn run() -> Result<(), GateError> {
        if let Some(clause) = alone()? {
            return run_alone(clause);
        }
        let mut ok = init()?;
        bloomery_gpu_gates::pin_step_thread("gate_qwen4exp_e2e")?;
        let mut m = open(Experts::Host)?;
        tier::sc("(s) structure: the header's layer kinds, store bytes and node counts")?;
        ok &= structure(&mut m, nodes_decode())?;
        let (man, _) = input_manifest(BATCH)?;
        let (_, toks, _) = man.step()?;
        let toks = toks.to_vec();
        tier::sc("(h) the head of m rows: finite rows, NaN faults")?;
        ok &= head_rows(&mut m, &toks)?;
        tier::sc("(ha) a step launched ahead: read before a save, rollback or reset")?;
        ok &= ahead_fault(&mut m, &toks)?;
        tier::sc("(p) one program: graph = eager = pass, reset clears")?;
        let (paths_ok, eager) = paths(&mut m, &toks)?;
        ok &= paths_ok;
        ok &= bloomery_gpu_gates::launches_as_served(m.gpu());
        let vocab = m.body("run")?.vocab();
        tier::sc("(c) free: every route tap the top ten of its own logits")?;
        let (free_ok, firsts) = free(&man, &eager, vocab)?;
        ok &= free_ok;
        let (free_fx_ok, firsts_fx) = free_fx(&eager, vocab)?;
        ok &= free_fx_ok;
        tier::sc("(g) the ubatch walk on the batch set: taps, flips, forced arm, auto")?;
        ok &= gemm_batch(&mut m, &man, &toks, &eager)?;
        let last = *firsts.last().ok_or("no positions")?;
        let mut ties = 0usize;
        let band = Some((&toks[..], last));
        for (name, band) in [(STEP4, band), (STEP4_EVERY_NODE, band)] {
            ok &= step_set(&mut m, name, Prompt38::Step, (band, false), &mut ties)?.0;
        }
        let (d1k_ok, d1k) = step_set(&mut m, D1K, Prompt38::Step, (None, true), &mut ties)?;
        ok &= d1k_ok;
        println!("step sets: {ties} named tie(s)");
        tier::sc("(q1) D1K's prefill by passes = by steps: the dense region")?;
        ok &= pass_selects(&mut m, D1K, &d1k)?;
        drop(d1k);
        println!("{MOVED_D3K}");
        tier::sc(MOVED_D3K)?;
        ok &= pass_windows(&mut m)?;
        tier::sc("(g) D3K by ubatches: the cut, the walk's split, the timed record")?;
        ok &= gemm_d3k(&mut m, &mut ties)?;
        tier::sc("(g) the map refusals and auto")?;
        ok &= map_refusals(&mut m, &toks)?;
        ok &= gemm_auto();
        println!("step sets and the ubatch's D3K step: {ties} named tie(s)");
        let fx_last = firsts_fx.last().copied().unwrap_or(n_layer());
        for set in [fixture::STEP4, fixture::STEP4_EVERY_NODE] {
            ok &= step_fx(&mut m, set, FxFeed::Steps, Some((&toks[..], fx_last)))?;
        }
        ok &= draft_taps(&mut m, &toks, fx_last)?;
        ok &= step_fx(&mut m, fixture::D1K, FxFeed::PlantedUbatches, None)?;
        ok &= step_fx(&mut m, fixture::D3K, FxFeed::Steps, None)?;
        ok &= step_fx(&mut m, fixture::D3K, FxFeed::PlantedUbatches, None)?;
        tier::sc("(v) the verify: rows = steps, commits, structure, refusals")?;
        ok &= verify_clause(&mut m, &toks)?;
        tier::sc("(nw) the narrow arm: structure, rows = steps, its band of the f32 arm")?;
        ok &= narrow_arm(&mut m, &toks, &eager)?;
        tier::sc("(o) one owner of the position")?;
        ok &= position_owner(&mut m, &toks)?;
        tier::sc("(kp) prefix restore = whole resume then rollback, a state from a save lane too")?;
        ok &= snapshot_prefix(&mut m, &prefill_of(D1K)?)?;
        tier::sc("(r) refusals")?;
        ok &= refusals(&mut m)?;
        // Every replay of the load, the steps launched ahead among them.
        ok &= bloomery_gpu_gates::launches_as_served(m.gpu());
        drop(m);
        tier::sc(KV_CLAUSE)?;
        ok &= kv_q8(&toks, &mut ties)?;
        tier::sc(KV_HOST_CLAUSE)?;
        ok &= kv_host()?;
        tier::sc(KV_STAGE_CLAUSE)?;
        ok &= kv_stage()?;
        tier::sc(KV_GROW_CLAUSE)?;
        ok &= kv_grow()?;
        tier::sc(KV_YIELD_CLAUSE)?;
        ok &= kv_yield()?;
        tier::sc(KV_IDLE_CLAUSE)?;
        ok &= kv_idle()?;
        ok &= crate::whole_layers38::clause(&cfg().path, cfg().host)?;
        tier::sc("(z) the PLE table on the NVMe tier = on the host")?;
        ok &= ple_nvme(&toks)?;
        tier::sc("(y) resident slots: the plan's bytes and the harness's contracts")?;
        ok &= slots_plan(Experts::Host)?;
        ok &= slots_two(Experts::Host)?;
        ok &= slots_share(Experts::Host, &prefill_of(D3K)?)?;
        tier::sc(
            "(k) (kb) the card leg: structure, places rule, vs the host plan, rows, ubatch walk, \
             the resident bonus",
        )?;
        ok &= card_leg(&toks, &eager, &man)?;
        ok &= card_whole(&toks)?;
        println!("{MOVED_PW}");
        tier::sc(
            "(nwk) the narrow arm on the card plan, then the resident bonus: a verify of eight rows, a \
             pass of two slots",
        )?;
        ok &= narrow_card(&toks)?;
        println!("{}", tier::tally_line());
        tier::expect_fixture_oracle("gate_qwen4exp_e2e", FX_ORACLE)?;
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
}
