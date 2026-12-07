//! The GLM-5.3-Flash end-to-end gate: the whole program — 34 KDA layers and
//! 11 latent-attention layers, every block in the four hyper-connection
//! streams, three dense blocks and 42 routed blocks whose experts run on the
//! card where the plan puts them (each layer's id prefix) and on the host
//! tier otherwise, the streams' mean, the q8_0 head
//! and the argmax — loaded
//! once by its placement on the gate card (`crate::gate_card::plan_gate`), against
//! ik's CPU oracle sets (`refset::arch::glm5next`: the 5-token batch set, the
//! step after a fused 4-token prefill, the same after a prefill run node by
//! node, the step after a fused 1,024-token prefill of the prose, and the
//! step after 3,070 of it with ik's k-pool indexer on, past the 2,051
//! positions a latent layer keeps whole), every set read through its family.
//!
//! What is asserted:
//! The load at [`CTX`] is the verify's (`app::arch::glm5next::open_pair`:
//! two KDA lanes, since (v) verifies on it); the prompt batch's load below
//! is the plain session's, one lane.
//! - (card) right after the load at [`CTX`], the card experts' slot map,
//!   slots and card copy, checks (i)–(iii) of `shared/glm5next_card.rs`.
//! - (s) structure: the captured decode step holds [`NODES_DECODE`] nodes
//!   plus the launches a K-quant dense block or shared expert adds
//!   (`BlockPlan::extra_launches`, read from the header and held equal to the
//!   loaded body's plans) plus [`CARD_NODES`] for each routed layer the plan
//!   gives card experts
//!   (its `n_l`, which the host tier's slot map must hold layer for layer),
//!   [`MEMOPS`] of them stream memory-operation batches (each routed layer's
//!   go and wait) and the rest kernels, and the program's own count
//!   (`step_launches` over the body's layer programs) is the same; the
//!   layers with card experts are routed layers whose three stacks the card
//!   reads — none of [`Q6K_DOWN`], whose downs are Q6_K — and, without a
//!   card budget (`BLOOMERY_CARD_BUDGET`), every one of those; the
//!   latent layers are the ones the file's description names, the dense
//!   blocks the first three; the load holds two KDA lanes, and the stores'
//!   bytes equal their derivation from the header at two ([`store_bytes`]).
//! - (p) one chain: the batch set's five tokens as five graph steps and as
//!   five eager steps (the per-layer taps armed), each from a reset, leave
//!   the same per-position tokens and logits bit for bit.
//! - (l) layer by layer: the batch set's five positions run through one
//!   layer at a time (`Body::forced_row`), each layer on our own previous
//!   layer's streams from the embedding, leave every layer output bit for
//!   bit the eager chain's tap: the forced arm runs what the chain runs.
//! - (c) free-running on the batch set, each routed layer's picks read from
//!   the layered run: a token whose chosen set differs from ik's
//!   `ffn_moe_topk-L` is a flip, allowed only when every exchanged pair's
//!   gap in ik's ranked values (`ffn_moe_probs_biased`) lies within our two
//!   values' error there and that error within [`FLIP_ERR_CAP`], a measured
//!   frontier ([`Flip::allowed`]), named and counted; void — a named FAIL —
//!   when (l) is red, since the picks are the layered run's. A flip at
//!   layer `L'` and position `t'` lies on the path of every layer output from
//!   `L'` on at `t'` and at every later position (the mixers' stores carry
//!   it), and no band here derives how far it moves them: each layer output
//!   off every flip's path against ik's `l_out-L` within [`FREE_BAND`], the
//!   outputs past a flip printed and counted; the last position's argmax
//!   equal to ik's `result_output` argmax. ik's margins, every routed layer
//!   by token, and the worst output off a same-position path are printed.
//! - (f) teacher-forced, per layer, on the batch set: the mixer sub-layer
//!   on ik's layer input (`hc_init`, then `l_out-(L−1)`), the feed-forward
//!   sub-layer on ik's streams after the mixer (`attn_out-L`), from a reset;
//!   the folds, the mixer's output, the streams' updates, the normed block
//!   input, the router's logits and ranked values, the weights matched by
//!   id and the block's output, each tap's error over its input's gap within
//!   [`RATIO_BAND`]; a flip allowed as in (c), its position's block output
//!   and layer output left out. Each layer's error on the streams is
//!   printed: [`FREE_BAND`]'s derivation input.
//! - (t) each step set: its prefill fed by our own steps from a reset, then
//!   the step; its argmax equal to ik's, or — named and counted, never
//!   silently — our argmax ik's runner-up, ik's own margin between the two
//!   inside twice the distance between our logits and ik's at those ids,
//!   and our whole logits row within [`HEAD_RATIO`] times the last layer's
//!   own distance from ik's ([`tie_allowed`]: the head carries its input's
//!   distance). The step's layer
//!   outputs against ik's `l_out-L` are printed, and held to [`FREE_BAND`]
//!   on the two 4-token sets only, below the first layer a flip lies on the
//!   path of the batch set's last position as (c) names them (those sets'
//!   prefill and step are the batch set's tokens, and our steps route them
//!   as (c)'s): ik's prefill is its own fused graph, not our steps, and
//!   after 1,024 positions the two states have drifted by an amount no band
//!   here derives. Each step set's logits print their FNV-1a digest: below
//!   2,051 positions the selector lists every position in order, so a tree
//!   that changes only the selector leaves the three short sets' digests
//!   where its base left them. The 3,070-position set (`--dsa`) is the only
//!   end-to-end run past the dense limit; ik's prefill lists position 0 in
//!   the empty tail slots of its rows past 2,051 whose tail is short, and
//!   ours does not (a named difference, `crate::mla`'s cut), so that set's
//!   drift carries it.
//!
//! - (h) the q8_0 head's fault: `output_norm.weight[0]` set to NaN, a step
//!   is the fault [`FaultSite::Logit`] at the head, not a token; the weight
//!   put back, a reset steps clean.
//! - (a) taps armed after a capture ([`set_taps`]): a graph step, then the
//!   taps armed, then a step, whose taps are the eager run's bit for bit —
//!   arming drops the capture, whose replays would copy nothing.
//! - (o) one owner of the position: a failure planted before a step's launch
//!   ([`Plant::BeforeLaunch`]) leaves the model at that position and the
//!   step then runs it, its logits the plain run's bit for bit; one planted
//!   after the launch leaves the model there too, the next step there
//!   refused by name (the recurrent stores hold it already) and nothing a
//!   cut keeps past the model's position.
//! - (v) the verify of two rows (`Rows`, `bloomery_gpu_glm5next`'s verify):
//!   its capture holds twice the step's nodes (each row the step's
//!   launches, the head included); on the batch set's tokens, in graph mode
//!   and in eager: from a reset
//!   and a step of token 0, a verify of tokens 1 and 2 gives the plain
//!   graph run's tokens and logits at positions 1 and 2 bit for bit; a step
//!   while it waits for its commit is refused by name and moves nothing;
//!   keeping both rows, the stores (each KDA layer's committed lane and
//!   ring, every latent layer's rows and pool plane) digest as three plain
//!   steps', and the step of token 3 gives the plain run's position 3. Then
//!   the draft rejected: a verify of token 1 and a wrong draft, row 0 kept
//!   alone, then the steps of tokens 2 and 3 give the plain run's positions
//!   2 and 3 and the stores after token 2 digest as the plain steps'. A
//!   verify whose row 1 wrote the committed lane in place fails the
//!   reject's step at 2 by its stamp, and one that left row 1's lane
//!   uncommitted fails the accept's step at 3. It runs last on the load
//!   ((pb-long) before it), and an error in it is its FAIL, not the gate's
//!   end.
//! - (k) checkpoints, on the prose set's ids through the session: a prompt
//!   of [`A`] ids takes its checkpoints at 512 and [`A`]; a cut keeps 512 for
//!   600 and nothing for 500, each with its reason's code, and a cut to 600
//!   is refused by name; a cut to 512 and a branch of [`KEEP_BRANCH`] ids
//!   ([`KEEP_BRANCH_STEPS`] on the steps feed) leave the points at 512 and
//!   the branch's end (the abandoned 640 dropped); a cut to that end (a
//!   point the restored branch took, then a step: the copy back runs in the
//!   step) and a cut to 512 (below the abandoned point, then a prompt call:
//!   the copy back runs in its first take) then a tail of [`KEEP_TAIL`] ids
//!   ([`KEEP_TAIL_STEPS`]) each give
//!   the logits plain steps of the same ids from a reset give, bit for bit;
//!   and a prompt call's takes leave those logits as they are. All of it
//!   twice: on the steps feed, then on the batch feed in groups of two
//!   batches (`set_prefill_group`), where the prompt of [`A`] ids is one
//!   group whose take at 512 is opened before it and filled layer by layer
//!   inside it: the same points, and the logits the same calls give from a
//!   reset with no cut (a batch past a chunk runs the GEMM, whose bits are
//!   not the steps'; the same calls cut the same batches).
//! - (pb-long) the prompt batch past the positions the latent layers attend
//!   whole, on the same load: [`LONG`] lcg ids as one batch call from a
//!   reset, then as two batch calls from a reset, the first of [`LONG_CUT`]
//!   ids so that the second starts inside a pool, the prompt itself ending
//!   inside one, every batch of either past a chunk; every store, the latent
//!   layers' pool planes included, the last logits and the argmax bit for bit
//!   the one call's after the prompt, then [`GREEDY`] greedy steps from there
//!   each giving the one call's token and logits bit for bit, and every store
//!   bit for bit again after them (a greedy step completes the prompt's last
//!   pool). Then after a call of [`LONG_TAIL`] ids, the rest to [`LONG`] — the
//!   selector's positions — by graph steps, and again from the call's
//!   checkpoint in calls of a chunk: every store, the logits and the argmax
//!   bit for bit the steps'.
//!
//! The prompt batch, on a second load at [`CTX_PP`] positions — every
//! position the latent layers attend whole — in its own session fed in
//! batches (`bloomery_gpu_glm5next::prefill`), the clauses above having run
//! on the steps feed:
//! - (l1) the plain load holds one KDA lane and the stores' bytes are their
//!   derivation at one ([`store_bytes`]); after a step, a verify of two rows
//!   is refused by name, eager and in its capture, the model standing where
//!   it stood with every store as it was, and the step after it the plain
//!   run's.
//! - (pb) one run of plain steps over [`CTX_PP`] lcg ids from a reset, every
//!   store digested and the logits and argmax kept after each of [`PP`]
//!   positions; then the reference: the same ids from a reset in batch calls
//!   of at most [`CHUNK`] positions, each ending at the next count of [`PP`],
//!   with the route taps armed (`set_prompt_route_taps`) — every KDA layer's
//!   state and conv ring, every latent layer's latent and index rows and pool
//!   plane, the last logits and the argmax bit for bit the steps' at each
//!   count (a batch of at most a chunk runs the step's gemvs), its stores'
//!   live values and every routed layer's scores and picks kept. At groups
//!   of one, a batch call of each count from a reset: under [`GEMM_FROM`]
//!   the steps' bits as above; from it (the GEMM's projections, int8
//!   activations) against the reference: every routed pick at every position
//!   with no earlier flip on its path judged by the pair rule under
//!   [`route_cap`] and a gap within [`route_margin_cap`], those past an
//!   earlier flip counted against the cap and printed with no margin rule
//!   (the forced arm below holds that case); every layer's live stores within its
//!   stores' band ([`gemm_bands`]) at the layers no flip's path reaches (no flip at a
//!   lower layer), the rest printed; the last logits within the head's band
//!   when no flip lies anywhere, printed otherwise; the argmax the
//!   reference's, or one whose logit in the reference's row lies within six
//!   head bands of the row's RMS below its top, held under the logits'
//!   condition: past a flip no band covers the head's input, so the tie's
//!   cap bounds nothing there (the forced arm below holds that case). Then
//!   the forced arm: the same
//!   calls with the reference's picks and weights planted at every position
//!   (`plant_prompt_routes`), so no flip can happen: every layer's live
//!   stores within its band, no layer excused, the last logits within the
//!   head's band, the argmax as above. At groups of two and four ([`GROUPS`],
//!   `set_prefill_group` on the one load) each call against the call at
//!   groups of one, bit for bit. Every call's checkpoints at the multiples of
//!   512 inside it and its end — the steps feed's marks, as (k) holds them.
//! - (pr) a call one position past the stores is refused by name before any
//!   launch, on either feed: the model stands at 0 and every store digests
//!   as the reset's.
//! - (pf) `blk.0.attn_norm.weight[0]` set to NaN, at groups of one and of
//!   two batches: a step and a batch call of nine ids each end in a fault at
//!   layer 0 — the batch's the step's with the GEMM quantizer's site added —
//!   the model poisoned and the next call refused as such; a call of 513 ids (two batches) ends in it after the group that
//!   holds its first batch (that batch alone at a group of one), no
//!   checkpoint taken or sealed of the faulted state — also with the NaN in
//!   the last KDA layer's norm instead, where the first batch's every store
//!   has reached its take before the fault is read; the weight put back, a
//!   reset and the call give (pb)'s argmax at groups of one.
//!   PIN(2026-10-02): the fault point moved from the first batch to the
//!   group that holds it, as a group reads the fault word once.
//! - (pg) a failure that is no fault, planted in a group's walk at its
//!   second unit (`Plant::Group(1)`), at groups of two: after a call of 513
//!   ids, a call of the next 517 ids (one group of two batches, the mark at
//!   1024 inside it) fails by name; the model stands at 513, the points from
//!   before the call (512, 513) stand, and the call again gives the stores,
//!   logits and argmax of the same two calls unplanted from a reset, its
//!   points 512, 513, 1024, 1030.
//!
//! The resident sequence slots (`bloomery_gpu::model::Slots` over the body):
//! the slot harness's contracts (`slots_gate`: H1 interleave, H3 bytes, H4
//! reset, H6 refusals, H7 captures) over the NextN load at [`SLOT_CTX`]
//! positions a slot on the gate placement, its plan counting the harness's
//! two slots (`PlanInputs::plan_nextn_slots`), two prompts of the prose
//! set's ids fed as the server feeds them (every id but the last in one
//! batch call, the last a step). H3's plan descriptor is one sequence of
//! `PlanInputs::seq_terms` (`SeqTerms::bytes`: 327,090,452 B at 256
//! positions, two lanes and the NextN layer [derived]). Between the
//! interleave and H4, the body's own clauses, moving slot 1 alone and
//! reading slot 0 through the harness:
//! - (sp) plan: a third slot on a plan of two refused by name; the plan of
//!   two counts one sequence's bytes past the plan of one (its stage card's
//!   KV term and the layer's store), the descriptor's.
//! - (sc) cut: slot 1 cut back to its prompt call's checkpoint, slot 0
//!   selected and stepped on its solo run's continuation before slot 1 takes
//!   the step that copies the cut back, then slot 1 stepped again to where it
//!   stood: its last id, position and stores bit for bit as before the cut —
//!   the pending cut travels with its slot.
//!
//! Then, on the harness's own load once its H4 and H5 have run (the MTP draft
//! drives a session, which owns its model: the harness hands its model over,
//! and each clause resets every slot it uses before it reads it), three
//! prompts, then a prompt that holds an image:
//! - (sd) drafted: under the MTP draft (each slot's side of it parked and put
//!   back around a select, as the seat's table does), the two prompts on
//!   slots 0 and 1, a select between every pass, [`SLOT_PASSES`] passes and
//!   a step each: each slot's ids, every pass's proposal and kept rows, and
//!   the last logits bit for bit its solo run's (slot 0 from a reset); the
//!   solo runs both accept and reject a proposal.
//! - (s3) park/resume: slot 1's state saved with its draft's side
//!   (`seq_save`), the slot reset and run on the third prompt, slot 0 run on
//!   between, then slot 1 put back (`seq_resume`): both slots'
//!   [`SLOT_RESUMED`] passes and a step bit for bit, counts included, their
//!   solo runs'.
//! - (kp) prefix restore: a state of `a` taken after two prompt calls (a
//!   point at the first call's end), put back whole and cut to the point
//!   (`seq_resume`, `rollback`) and as the point's prefix alone
//!   (`seq_resume_prefix` asked for more positions than the point holds), on
//!   the NextN load with the draft idle: the stores' rows of the first `k`
//!   positions (latent, index and pool keys) bit for bit the same both ways, `a`'s rest prompted and
//!   [`KP_STEPS`] steps from there, the ids and every step's logits bit for
//!   bit the same both ways and the unbroken run's, the prefix restore
//!   returning the point.
//! - (sdm) drafted media, last (the load set for media, then set back): a
//!   head of `a`'s ids, a span of image-token positions whose rows are seeded
//!   values (no tower: the clause holds the draft's walk over the media call),
//!   and a tail. At a span's position the draft reads the span's row, the
//!   row the target consumed (feed B: the reference's, llama.cpp's MTP draft
//!   adds the target's vision row at an image position), not the image
//!   token's embedding. (sdm-a) the draft's store after the drafted media
//!   call is the text call's (the same ids, no span) bit for bit below the
//!   span and differs from it from the span's first position on (there the
//!   span's row against the token's embedding beside the same hidden row),
//!   every position held; (sdm-b) the head as a text call, then the media
//!   call of the rest, joins the draft with one row and no skip, and the
//!   store row at the span's first position, which the join walks, differs
//!   between two seeds of the span's rows while every row below it is equal;
//!   (sdm-c) the drafted greedy ids are the plain run's, with a proposal
//!   accepted and one rejected on the real tier; the acceptance of the media
//!   and text runs is printed.
//!
//! The harness's last clause, H5's one-slot case, runs after them on a load
//! of one sequence of its own, the card holding one load at a time.
//!
//! A pass of two slots (`GpuModel::step_slots`: the pair's walk, each row a
//! plain step of its own slot), residency off, the first two prompts. On the
//! NextN load, between (sc) and H4, (g5)'s first refusal: a pass of both
//! slots refused by name, no position moved. Then on the plain load of one
//! KDA lane, its plan counting [`G_SLOTS`] slots, against each slot's solo run from
//! a reset (slot 0; the stores digested as (slots) digests them):
//! - (g1) bits: both slots prompted, [`G_ROUNDS`] passes of both (row order
//!   0, 1 and 1, 0 in turn), one of slot 1 alone, then a plain step of each
//!   (its own chain over the buffers the passes bound and gave back): every
//!   row's id and logits hash, each slot's last logits bit for bit, stores
//!   and position its solo run's — in graph mode and again in eager mode.
//! - (g1b) parked, after (g1) in each mode: slots 1 and 2 prompted with the
//!   same two prompts, [`G1B_ROUNDS`] passes of both while slot 0, the live
//!   one, stays idle (both rows a parked sequence's): each slot its solo
//!   run's as in (g1), slot 0's position and stores as they stood.
//! - (g2) cut: after (g1) in graph mode, slot 1 cut back to its prompt
//!   call's checkpoint, then [`G_AFTER_CUT`] passes of both: slot 1 its solo
//!   run from its prompt's step, slot 0 its solo run's continuation — the
//!   parked slot's cut carried out from its own checkpoints by the pass.
//!   Slot 1's stores compare up to its position: the cut leaves its rows
//!   past it as they were, which a run from a reset holds zeroed.
//! - (g3) fault: a NaN in the head's gain under a pass of both slots ends it
//!   in the head's fault and poisons both, each slot's step and the pass
//!   refused naming the set; slot 0's reset leaves slot 1 in it, slot 1's
//!   lifts it; prompted again, the next pass both solo runs' first step.
//! - (g5) refusals by name, no position moved, each from both slots
//!   prompted afresh: three rows in one pass, a row a slot, naming the
//!   points the body's walk lays, the taps armed, a slot whose step failed
//!   past its launch, a slot of two rows, a route trace attached.
//!
//! Then on a plain load of two KDA lanes:
//! - (g4) walk: the captured pass of both slots holds the captured verify's
//!   nodes; the verify replayed after the pass's capture (which re-records
//!   the pair's go order) and the pass replayed after the verify's capture
//!   each bit for bit their solo runs; between them, a pass refused by name
//!   while slot 0's verify waits for its commit.
//!
//! The drafted pass of both slots' verify rows (`GpuModel::verify_slots` and
//! `commit_slots` over `SlotRows`: each slot's two rows — the token at its
//! position and its draft's proposal — in flight at once, a pass of four),
//! only under `--only stagger-draft`, on a load of (sd)'s plan of its own,
//! against each slot's solo run from a reset (slot 0, the same prompt
//! through the session's verify of one sequence, its draft told the same
//! kept rows):
//! - (h1) interleave: both slots started under their own drafts as (sd)'s
//!   are, [`SLOT_PASSES`] rounds of both slots as one pass a round (row
//!   order 0, 1 and 1, 0 in turn), each slot's kept rows by the rule, then a
//!   drafted step each: each slot's ids, its kept rows, committed lane and
//!   position after each round, its last logits bit for bit, its stores up
//!   to its position, position and committed lane its solo run's — in graph
//!   mode and again in eager mode.
//! - (h2) forced keeps, in graph mode: kept rows (slot 0, slot 1) forced to
//!   (2, 1), (1, 2), (1, 1) and (2, 2) over four rounds, then a round by the
//!   rule: each slot after every round at its first position plus its kept
//!   rows, and every part (h1) holds its solo run's of the same counts.
//! - (h3) refusals: while a pass of both slots waits for its commit, a step,
//!   a select, a prompt call and a cut each refused by name, slot 0 still
//!   selected past its rows, the commit standing each slot past its rows;
//!   then, from both slots prompted afresh, each refused by the body by name
//!   with no position moved: a slot of one row beside one of two and a slot
//!   of three rows (a NextN load's slot runs its verify's rows), a pass of
//!   both slots' two rows that keeps every row (`GpuModel::step_slots`: a
//!   NextN load's pass is a verify; refused before anything is planned, so
//!   each slot is selected after it, its draft store as it stood too), the
//!   taps armed, a route trace attached; last, slot 1 cut back to its prompt
//!   call's checkpoint and left waiting, the next pass of both carries the
//!   cut out from slot 1's own checkpoints: both slots' rows, stores up to
//!   their positions and positions their solo verifies' from the same
//!   states.
//! - (h4) walk: the captured four-row pass holds twice the captured verify
//!   pair's nodes; the pair replayed after the pass's capture (which
//!   re-records the go order) and the pass replayed after the pair's
//!   re-capture each bit for bit their solo runs, ids and logits.
//!
//! On a plain load of one lane at [`SLOT_CTX`], planned as the serve seat
//! plans at its defaults (the card in view with its own room, no card budget,
//! not the fixture header's: the fixture's every routed expert on the card),
//! of the residency the serve
//! seat runs with `BLOOMERY_RESIDENCY` unset (`serve_seats/glm.rs`
//! `residency_at`: `glm_unset` on a serving placement, then
//! `glm_residency_at_plan` on the plan):
//! - (rr) repeat after a reset: on a plan that holds no routed expert on the
//!   host (the fixture's, on one card) the seat's rule resolves `off`, why
//!   `no_host_experts`, and the load runs as it resolves; on a plan with host
//!   experts the rule runs the machine by design (`docs/serving.md`,
//!   "Repeatable tokens": the placement follows the history of passes) and
//!   the load runs off, the residency's own repeat from its seed being
//!   `gate_glm5next_residency`'s. A greedy history — [`RR_PROMPT`], the
//!   served request's ids, as one prompt call, then [`RR_STEPS`] greedy graph
//!   steps — run
//!   [`RR_RUNS`] times, each after the server's reset ([`Target::reset`],
//!   which keeps a residency where use has taken it), gives the prompt's
//!   argmax, every step's id and every step's logits row bit for bit the
//!   first run's (mutant: the no-host-expert clause removed from
//!   `glm_residency_at_plan` — the machine's spare then takes an expert a
//!   layer off the card for the host and its flips move experts between
//!   the two as the runs route, so the runs' rows differ).
//!
//! An error inside a clause body of (sp), (sc), (sd), (s3), (g1)-(g5) or
//! (h1)-(h4) is that clause's FAIL, not the gate's end; one in a load, a
//! solo run or the draft's open ends the gate, but (sd) and (s3), which run
//! on the harness's load, take theirs as a FAIL too: a harness that left that
//! model unusable does not end the gate before H5's one-slot case and the
//! stagger.
//!
//! `--only hostless` opens a fixture with nonzero NVFP4 routed stacks fully on the card,
//! checks that it holds no host views, compares eager, graph and batch generation, and
//! compares its logits with a load for a route trace, which keeps the host leg.
//! `--only main` runs the clauses on the load at [`CTX`] alone, `--only pp`
//! the prompt batch's load alone, `--only pplong` (pb-long) alone on a load
//! at [`CTX`] of one lane, `--only verify` (s) and (v) alone on a load at
//! [`CTX`] of two (the plain graph run of the batch set they compare against
//! included), `--only keep` (k) alone on a load at [`CTX`] of two, `--only
//! slots` the resident slots' clauses and the stagger's on their four loads
//! (the NextN load of two slots, H5's load of one sequence, the stagger's two
//! plain loads), `--only stagger` (g1)-(g5) alone on their two plain loads,
//! `--only stagger-draft` (h1)-(h4), which no other run takes, on the drafted
//! slots' NextN load, `--only repeat` (rr) alone on its load.
//! `--step-sets short` takes (t)'s two 4-token sets only,
//! `--step-sets long` the 1,024- and 3,070-position sets only, `--step-sets
//! all` (the default) all four; it names the sets of the load at [`CTX`], so
//! beside `--only pp` or `--only pplong` it is refused by name.
//!
//! Every clause prints one elapsed line when it ends — `clause (c) free in
//! 3.2 s (runtime value)`, the load line's own shape — the header's code for
//! it, the set's name in (t), the `--only` arm's name for a load's whole
//! group of clauses.
//!
//! Named differences, not banded away: ik clamps each KDA state to ±1e6
//! after every token, ours raises its fault site where the state stops being
//! finite and clamps nothing; ik renormalizes the router's eight weights by
//! their bare sum, ours adds `1e-20` (under half an ulp of every sum from
//! 2^-42 up); ik's CPU head quantizes the normed row to q8_0 per 32 values
//! for its q8_0 lm_head, ours multiplies the f32 row.
//!
//! Tiers (`BLOOMERY_TIER`): the real tier holds every clause against the real file and ik's sets. The fixture tier
//! runs the self-consistency clauses on the GLM fixture file (`tier::sc`) and leaves the clauses that read ik's
//! sets (free, forced, the step sets) to the real tier by name (`Tag::Oracle`), as it does a premise the fixture's
//! random weights cannot meet (`Tag::FileBound`: the solo run's proposals). The layer, node and memory-operation
//! counts and the Q6_K layers are read from the opened file (`shared/glm5next_tier.rs`); the real tier prints a
//! witness line that each equals the literal it replaced.
//!
//! The fixture tier holds the model against ik's sets dumped on the fixture file too
//! (`Tag::FixtureOracle`, each set opened through `tier::fixture_set`; the real tier leaves each such clause to the
//! fixture tier by name). Random weights leave a near-flat head and a router whose margins are the real file's, so
//! these clauses take bands derived for the fixture ([`FxBands`]: every projection site of the file, counted by how
//! both engines round its activation) in place of the real file's measured ones, and an argmax is held as a tie band
//! ([`flip::head_tie`]), not as equality or as ik's runner-up:
//! - (cfx) the free run of the batch set: the layer outputs off every flip's path within each layer's band, the flips
//!   first on their path under the pair rule at `route_cap`'s form, the last argmax as a tie band.
//! - (crx) the batch set as one batch call with ik's picks and weights planted (`plant_prompt_routes`), so no route
//!   differs: the last logits within the head's band, the argmax as a tie band. A batch call exposes no layer's
//!   output, so the head's band holds the chain.
//! - (ffx) the forced arm on the fixture's set: each tap's ratio within [`RATIO_BAND`], and the head's ratio, the
//!   quantities (t) feeds [`HEAD_RATIO`] with, within `√(1 + (q_head / input)²)` widened by 6 deviations of the
//!   ratio's own spread, on the free chain's last position.
//! - (tfx) each step set: the two 4-token sets as (t) runs them, their layer outputs within the bands below the first
//!   flip's layer of (cfx) and the argmax as a tie band; the long sets with ik's routes of the prefill planted (and
//!   the step's own, in a second run), the logits and the argmax held, the layers before the first routed one held.
//!
//! A run that takes the load at [`CTX`]'s clauses declares one fixture-oracle clause for each of (cfx), (crx) and
//! (ffx) and one for each step set it takes (`tier::expect_fixture_oracle`, [`declared_fixture_oracle`], which reads
//! the same step-set table and selection the clauses do); `--only media` declares its one; every other arm
//! declares none.
//!
//! `--only media` is (im), the image-row clause of the prompt batch (`shared/glm5next_media.rs`): a media call
//! (`prefill_media`) fed mainline's own tower rows of the fixture's image sets, held on the last position's
//! `result_norm` against the CUDA run within the CPU twin's distance, and the refusals by name. The real tier
//! leaves it to the fixture tier before any load.
//!
//! `--only media-seat` is (sm), the serve seat's media call (`shared/glm5next_media.rs`'s `seat`, behind the
//! `vision` feature, which the bin's `required-features` leave out): our tower's rows of two procedural
//! images (the fixture's encoder file, seated as `bloomery-serve --mmproj` seats it), through the seat's own
//! steps (`Resident::encode`, `Encoded::prompt`), held to `prefill_media` called with spans put
//! together from the images' sizes — the same argmax and a bit-identical last hidden row — with a control
//! that lies away from the media call and the tower's refusal of a grid past its cap by name. It declares
//! no fixture-oracle clause, and the real tier fails it by name before any load (0 clauses).

#[cfg(feature = "glm5next")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glm5next_e2e", gate::run())
}

#[cfg(feature = "glm5next")]
#[path = "shared/glm5next_card.rs"]
mod card;

#[cfg(feature = "glm5next")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glm5next")]
#[path = "shared/e2e.rs"]
#[allow(
    dead_code,
    reason = "the shared runner serves several gates; each takes the helpers it reads"
)]
mod e2e;

#[cfg(feature = "glm5next")]
#[path = "shared/glm5next_tier.rs"]
mod glm5next_tier;

#[cfg(feature = "glm5next")]
#[path = "shared/glm5next_media.rs"]
mod glm5next_media;

#[cfg(feature = "glm5next")]
#[path = "shared/quiet.rs"]
mod quiet;

#[cfg(feature = "glm5next")]
mod gate {
    use crate::card;
    use crate::e2e::{
        Worst, argmax, clause, clause_timed, elapsed, first_flip_layers, flips_report, ik_last,
        layer_rels, layer_table, minus, normed, on_path, outcome, pick, print_layers, quant_gap,
        refused_by, refused_saying, rel, same_bits, second, set_open, tap, tap_at, tie_numbers,
        word_after, worst_off_path,
    };
    use crate::glm5next_tier::{self, FxBands, IkRoute, fx_route_cap, ik_bands};
    use crate::quiet::Quiet;
    use std::path::PathBuf;
    use std::time::Instant;

    use app::arch::glm5next::{GlmCfg, open_pair};
    use app::mtp::{MtpBody, MtpDraft, Parked, open_draft, prompt_media};
    use app::{Loaded, OpenArgs, OpenLog, Session, SessionError};
    use bloomery_gpu::GpuError;
    use bloomery_gpu::fault::{Fault, FaultSite, LAYER_HEAD};
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::route_trace::{RouteTrace, TraceHeader, TraceSet};
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::latent::{INDEX_HEAD, INDEX_ROW, LATENT, POOL, pools_for};
    use bloomery_gpu::linear::RING_ROWS;
    use bloomery_gpu::media::MediaSpan;
    use bloomery_gpu::model::{SlotsOut, StepMode};
    use bloomery_gpu::site::{Form, SiteTy};
    use bloomery_gpu::weights::DevWeight;
    use bloomery_gpu_gates::act_rule::Arm;
    use bloomery_gpu_gates::beside::{self, Beside};
    use bloomery_gpu_gates::flip::{self, Flip, tie_allowed};
    use bloomery_gpu_gates::nodes::count_kinds;
    use bloomery_gpu_gates::residency38::{Seqs, reserve_checkpoints};
    use bloomery_gpu_gates::rounding::q8_32_rel;
    use bloomery_gpu_gates::slots_gate::{self, Derived, Interleaved, SlotsAdapter};
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{
        Fnv1a64, GateError, RefManifest, checks_failed, patch_bytes, split_f32,
        topk_ids_logical_within, verdict,
    };
    use bloomery_gpu_glm5next::forced::{ForcedRoute, ForcedRow};
    use bloomery_gpu_glm5next::{
        Body, CHECKPOINT_EVERY, CHUNK, FfnTapRows, GEMM_FROM, Glm5nextModel, GlmArena, Plant,
        PrefillMode, RouteTapRows, StoreDigest, StoreRows, checkpoint_price, feed, nextn_store,
        plant_prompt_routes, prefill, prefill_mode, prompt_ffn_taps, prompt_route_taps, seq_resume,
        seq_resume_prefix, seq_save, set_prefill, set_prefill_group, set_prefill_media,
        set_prompt_ffn_taps, set_prompt_route_taps, set_taps, step_launches, store_digests,
        store_rows, trunk_blocks, trunk_mixer_extras,
    };
    use bloomery_levers::CARD_BUDGET;
    use cuda_core::sys;
    use gguf::quant::dequant_row;
    use gguf::{GgmlType, Split};
    use model::arch::glm5next::names;
    use model::arch::glm5next::place::{KdaLanes, NextnInputs, NextnPlan, PlanInputs};
    use model::placement::{Machine, Plan, PlanLevers};
    use refset::arch::glm5next::fixture as fx;
    use refset::arch::glm5next::{BATCH, D1K, D3K_DSA, IK, IK_DSA, STEP4, STEP4_EVERY_NODE};
    use refset::family::Family;
    use runtime::layer::{FfnKind, Layer, MixerKind};
    use runtime::swaprule::KeptRows;
    use runtime::{Out, Target, Verify, Want, accepted_rows};

    /// The router's experts and picks a token.
    const N_EXPERT: usize = 288;
    const N_USED: usize = 8;

    /// Cache rows: the `--dsa` set's step at position 3,070, with room.
    const CTX: usize = 3136;

    /// (im): the media call against mainline's image-input sets of the fixture (`--only media`).
    const IM: &str = "(im) image rows in the prompt batch against mainline's sets";

    /// (sm): the serve seat's media call against the body's, on our tower's rows
    /// (`--only media-seat`).
    #[cfg(feature = "vision")]
    const SM: &str = "(sm) the serve seat's media call against the body's on the same rows";
    /// (rr)'s clause name.
    const RR: &str = "(rr) a greedy history repeated after the server's reset";

    /// The prompt batch's load: every position the latent layers attend whole
    /// (`place::dense_positions`: the indexer's top-k in whole pools of 512,
    /// plus a pool's tail).
    const CTX_PP: usize = 2051;

    /// The prompt batch's calls, in positions: one; a chunk short, whole and
    /// one past it; a batch whole and one past it; a mark with a short tail
    /// after it; every position the stores hold.
    const PP: [usize; 8] = [1, 7, 8, 9, 512, 513, 1030, CTX_PP];

    /// (pb)'s prompt groups, in batches: each alone, then two and four
    /// batches a group (513, 1030 and [`CTX_PP`] are two, three and five
    /// batches: a group of two, one of three, a group of four and its lone
    /// last batch joined).
    const GROUPS: [usize; 3] = [1, 2, 4];

    /// (pb-long)'s prompt: past [`CTX_PP`] by more than a batch's chunk, and
    /// not a whole number of pools of four, so it ends inside one.
    const LONG: usize = 2222;
    /// (pb-long)'s first call: not a whole number of pools either, so the
    /// second call's first positions complete a pool the first began; its
    /// last batch, after the mark at 1024, past a chunk, so every batch of
    /// both calls runs the GEMM as the one call's do.
    const LONG_CUT: usize = 1042;
    /// (pb-long)'s tail: from the last mark below [`LONG`], past the
    /// positions the latent layers attend whole, fed by steps and in calls
    /// of a chunk.
    const LONG_TAIL: usize = 2048;
    /// (pb-long)'s greedy steps after the prompt: the second completes the
    /// prompt's last pool.
    const GREEDY: usize = 4;
    const _: () = assert!(
        LONG > CTX_PP + 8
            && LONG + GREEDY <= CTX
            && !LONG.is_multiple_of(4)
            && !LONG_CUT.is_multiple_of(4)
            && (LONG / 4 + 1) * 4 <= LONG + GREEDY
            && LONG_CUT % 512 > 8
            && LONG % 512 > 8
            && LONG_TAIL.is_multiple_of(512)
            && LONG_TAIL < CTX_PP
            && LONG_TAIL + 512 > LONG
    );

    /// The file's shape the kernels fix, as the header states it (<https://github.com/midagedev/rig-log/blob/main/docs/bloomery/research/glmops-design.md> §1): what the
    /// derivations below are written against. The counts of layers by kind are the file's
    /// ([`glm5next_tier::Shape`], read from its header).
    const HIDDEN: usize = 4096;
    const STREAMS: usize = 4;
    const N_VOCAB: usize = 154_880;

    /// PIN(2026-11-01): the shadow's launches more on a routed layer with card
    /// experts: the norm's q8_1, the gate·up `_sel`, the q8_1 of its card
    /// columns, the down `_sel`, and the card slots' sum joined with the
    /// shared expert's output in one launch (`card_sum_join`; 6 before, a
    /// sum and an add).
    const CARD_NODES: usize = 5;

    /// The trunk's layers, from the header.
    fn n_layer() -> usize {
        glm5next_tier::shape().n_layer
    }

    /// PIN(2026-09-27): the teacher-forced bound on a tap's error ratio — its
    /// relative error over the relative distance between ik's 8-bit
    /// activation of the input that reaches it and that input ([`quant_gap`]:
    /// ik quantizes a q8_0 projection's input to q8_2, 32 values a bf16
    /// scale; our q8_0 gemvs read it in f32, so the gap is ik's alone; inputs
    /// in quadrature). Derivation, the qwen35moe gate's for this model: a
    /// linear map carries its input's relative perturbation unchanged, so the
    /// folds, the projections, the router's f32 logits and its sigmoid scores
    /// read about 1 (a sigmoid's slope is at most 1/4 of its value's scale,
    /// the Sinkhorn mix a normalization, neither amplifies); the KDA output,
    /// a sum over the call's positions the decay and β (both at most 1) do not
    /// amplify, at most √5 times a position's, so at most 5; the latent
    /// attention's softmax over at most 5 positions at most 3; a block's
    /// output at most 6 (qwen3moe measured 6.1 on a layer with one dominant
    /// channel). A wiring fault — another layer's input or weight, a position
    /// or a stream off by one — reads an error of order one over a gap of
    /// order 1e-2, a ratio above 40.
    const RATIO_BAND: f64 = 10.0;

    /// PIN(2026-09-27): the free-running bound on a layer output's relative
    /// distance from ik's, off every flip's path. Derivation, the qwen3moe
    /// and qwen35moe gates' form with this gate's own forced arm as its
    /// input: each layer's error on the streams on ik's inputs, the mixer's
    /// and the block's in quadrature, at most 1.415e-2 (layer 0, whose input
    /// is the bare embedding), added in quadrature over 45 layers,
    /// independent: √45 · 1.415e-2 ≈ 0.095, rounded up.
    const FREE_BAND: f64 = 0.10;

    /// PIN(2026-09-28): [잠정 — 백로그] the most error our two ranked values
    /// (a sigmoid score plus the selection bias, so a pair's error is below
    /// about 2) may carry at an excused flip — a measured frontier, not a
    /// derivation, in the rule the Qwen3.8 gate's cap takes. The clean
    /// chain's largest, over the batch set's 56 free flips, is 0.157 (layer
    /// 27, position 0; 0.140 over 42 with the card experts ranked by a
    /// router-frequency list learned from the test corpora); with one layer's delta-rule mixer skipped (layer 5,
    /// its output zeroed) the largest is 0.301 (layer 5, position 4) and the
    /// next 0.170. 0.2 is their geometric mean rounded, 1.27x above clean,
    /// and only that one flip past it: a thin frontier. The forced arm's
    /// ratio and the node count are what catch a skipped sub-layer; a
    /// flip-aware bound replaces this cap.
    const FLIP_ERR_CAP: f64 = 0.2;

    /// PIN(2026-09-28): a named tie's logits row against the head input's
    /// own distance: the row's relative distance from ik's within this many
    /// times the last layer's. The head is the streams' mean, a norm and a
    /// linear map, which carries its input's relative perturbation about
    /// unchanged (the heuristic [`RATIO_BAND`] takes for a linear map, not a
    /// bound); the three step sets read 0.75, 0.67 and 0.83 of it.
    const HEAD_RATIO: f64 = 1.5;

    /// The stores' bytes at `ctx` rows and `lanes` KDA lanes, derived from
    /// the header: each KDA layer's state, `lanes` lanes of 64 heads of 128 ×
    /// 128 f32, a u32 stamp a lane, and conv ring, 11 rows of 3 · 64 · 128
    /// f32; each latent layer's latent and index rows, 512 + 256 f16 a
    /// position, and its pool plane, 128 f16 a pool of four.
    fn store_bytes(ctx: usize, lanes: usize) -> usize {
        let shape = glm5next_tier::shape();
        shape.n_kda() * ((lanes * 64 * 128 * 128 + 11 * 3 * 64 * 128) * 4 + lanes * 4)
            + shape.n_latent() * (ctx * (512 + 256) + ctx.div_ceil(4) * 128) * 2
    }

    /// The open's records, as the gate prints them.
    struct Log {
        t: Instant,
        ctx: usize,
        nodes: Option<usize>,
        /// The plan's card experts a layer.
        n_l: Vec<u64>,
        /// The routed experts a layer.
        experts: u64,
    }

    impl OpenLog<Body> for Log {
        fn plan(
            &mut self,
            place: &'static str,
            _inputs: &PlanInputs,
            _machine: &Machine,
            plan: &Plan<'_>,
        ) -> Result<bool, SessionError> {
            println!(
                "plan place={place} ctx_max={} host_experts={} card_experts={}",
                plan.ctx_max, plan.host.experts, plan.cards[0].experts
            );
            self.n_l = plan.n_l.clone();
            self.experts = plan.model.experts;
            Ok(true)
        }

        fn load(&mut self, m: &Glm5nextModel) -> Result<(), SessionError> {
            println!(
                "load resident_bytes={} ctx={} layers={} in {:.1} s (runtime value)",
                m.resident_bytes(),
                self.ctx,
                m.layers().len(),
                self.t.elapsed().as_secs_f64()
            );
            Ok(())
        }

        fn capture(&mut self, nodes: usize) -> Result<(), SessionError> {
            self.nodes = Some(nodes);
            Ok(())
        }

        /// The card-byte invariant's readings, printed and refused as this process's
        /// card hold says ([`bloomery_gpu_gates::card_bytes::watch`]).
        fn card_watch(&mut self) -> Result<Box<dyn app::CardWatch>, SessionError> {
            bloomery_gpu_gates::card_bytes::watch()
        }
    }

    /// What the open decided besides the session: the step's captured nodes,
    /// the plan's card experts a layer and routed experts a layer, and whether
    /// it ran under a card budget.
    struct Opened {
        nodes: usize,
        n_l: Vec<u64>,
        experts: u64,
        budgeted: bool,
    }

    /// The session at `ctx` positions on the gate placement, its prompts fed
    /// by `prefill`, each KDA layer's state `lanes` lanes: two opens the
    /// verify's load (`app::arch::glm5next::open_pair`), one the plain
    /// session's.
    fn open(
        levers: &bloomery_levers::Levers,
        ctx: usize,
        prefill: PrefillMode,
        lanes: KdaLanes,
    ) -> Result<(Session<Body>, Opened), GateError> {
        open_beside(levers, ctx, prefill, lanes, Beside::default())
    }

    /// [`open`] with `beside`'s reserves on the stage card ([`beside::reserve_on`]) and, in the
    /// fixture tier, the same bytes added to the header's budget so the experts stay the
    /// fixture's: a model the gate loads on the card after the open (the image encoder's tower)
    /// is a named term of the plan the reading counts.
    fn open_beside(
        levers: &bloomery_levers::Levers,
        ctx: usize,
        prefill: PrefillMode,
        lanes: KdaLanes,
        beside: Beside,
    ) -> Result<(Session<Body>, Opened), GateError> {
        let file = glm5next_tier::open()?;
        let held: u64 = beside.named().map(|(_, bytes)| bytes).sum();
        let cfg = GlmCfg {
            place: glm5next_tier::plan_levers(levers, held)?,
            host: levers.host(),
            prefill,
            group: 1,
        };
        let budgeted = cfg.place.card_budget_bytes.is_set();
        let mut log = Log {
            t: Instant::now(),
            ctx,
            nodes: None,
            n_l: Vec::new(),
            experts: 0,
        };
        let args = OpenArgs {
            place: "gate",
            machine: beside::with_reserve(crate::gate_card::plan_gate, beside),
            ctx,
            mode: StepMode::Graph,
            cfg,
        };
        let s = match lanes {
            KdaLanes::One => Loaded::<Body>::open(file, args, &mut log)?
                .ok_or("the open stopped at its plan")?
                .ready(&mut log)?,
            KdaLanes::Two => {
                open_pair(file, args, &mut log)?.ok_or("the open stopped at its plan")?
            }
        };
        let nodes = log.nodes.ok_or("graph mode captured no step")?;
        let n_l = log.n_l;
        Ok((
            s,
            Opened {
                nodes,
                n_l,
                experts: log.experts,
                budgeted,
            },
        ))
    }

    // ------------------------------------------------------ (s) structure

    fn structure(m: &Glm5nextModel, o: &Opened) -> Result<bool, GateError> {
        let (nodes, budgeted) = (o.nodes, o.budgeted);
        let body = m.body("structure")?;
        let kinds = body.kinds();
        let at = |f: &dyn Fn(usize) -> bool| -> Vec<usize> {
            (0..kinds.len()).filter(|&l| f(l)).collect()
        };
        let latent = at(&|l| kinds[l].mixer == MixerKind::Latent);
        let dense = at(&|l| kinds[l].ffn == FfnKind::Dense);
        let shape = glm5next_tier::shape();
        let lanes = body.lanes();
        let (stores, want_stores) = (body.store_bytes(), store_bytes(CTX, lanes.count()));
        let mut ok = kinds.len() == shape.n_layer
            && latent == shape.latent
            && dense == (0..shape.n_dense).collect::<Vec<_>>()
            && body.host_run() == (shape.n_dense..shape.n_layer)
            && lanes == KdaLanes::Two
            && stores == want_stores;
        println!(
            "structure layers={} latent at {latent:?} dense at {dense:?} host run {:?}; {} KDA \
             lanes (want 2: the verify's load); store bytes {stores} (want {want_stores}, derived) \
             {}",
            kinds.len(),
            body.host_run(),
            lanes.count(),
            verdict(ok)
        );
        let mixers: Vec<MixerKind> = kinds.iter().map(|k| k.mixer).collect();
        let ffns: Vec<FfnKind> = kinds.iter().map(|k| k.ffn).collect();
        // The card layers are the plan's: its n_l, which the slot map must hold.
        let slots = body.hybrid().slots();
        let planned = |l: usize| o.n_l.get(l).copied().unwrap_or(0);
        let cards: Vec<bool> = (0..kinds.len()).map(|l| planned(l) > 0).collect();
        let card_layers = at(&|l| cards[l]);
        let mut map_is_plan = o.n_l.len() == kinds.len();
        for (l, k) in kinds.iter().enumerate() {
            // A dense layer has no slot-map row: no card experts, as planned.
            // A routed layer the map has no row for fails the gate by name.
            let on_card = match k.ffn {
                FfnKind::Dense => 0,
                FfnKind::Moe => slots.on_card(l)?,
            };
            map_is_plan &= on_card as u64 == planned(l);
        }
        // PIN(2026-10-23): the card leg runs a Q6_K down
        // (`kernels::card_down_runs`), so every routed layer of this file is
        // card-readable; the Q6_K-down exclusion held while the host tier
        // kept those downs.
        let readable = at(&|l| kinds[l].ffn == FfnKind::Moe);
        let card_ok = map_is_plan
            && card_layers.iter().all(|l| readable.contains(l))
            && (budgeted || card_layers == readable);
        let per_layer: Vec<u64> = card_layers.iter().map(|&l| planned(l)).collect();
        println!(
            "structure the plan's card experts on {} routed layers {card_layers:?}, per layer \
             {per_layer:?}, the slot map the same ({map_is_plan}); none on a dense layer, and \
             {} {}",
            card_layers.len(),
            if budgeted {
                "a card budget set".to_string()
            } else {
                format!("with no card budget on all {} others", readable.len())
            },
            verdict(card_ok)
        );
        ok &= card_ok;
        // PIN(2026-10-22): a hostless layer omits go/wait and copies its card sum instead of adding a host sum.
        let hostless = (0..kinds.len())
            .filter(|&l| planned(l) == o.experts)
            .count();
        let (decode, memops) = (
            shape.nodes_decode() - 2 * hostless,
            shape.memops() - 2 * hostless,
        );
        // The blocks' plans from the header, and the loaded body's: the launches a K-quant block
        // adds are the plan's, and both sides count them.
        let header = glm5next_tier::open()?;
        let header_blocks = trunk_blocks(&header)?;
        let block_extra: usize = header_blocks.iter().map(|b| b.extra_launches()).sum();
        // The mixers' by-name projections' launches beyond the Q8_0 file's: each part of a projection
        // the load left apart, and the quantization of a K-quant site's input.
        let header_mixer = trunk_mixer_extras(&header)?;
        let mixer_extra: usize = header_mixer.iter().sum();
        let want = decode + block_extra + mixer_extra + CARD_NODES * card_layers.len();
        let blocks_ok = header_blocks == body.blocks() && header_mixer == body.mixer_extras();
        let plans: Vec<_> = body.blocks().into_iter().zip(body.mixer_extras()).collect();
        let counted = step_launches(&mixers, &ffns, &cards, &plans) - 2 * hostless;
        let kernel = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL;
        let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
        let copy = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY;
        let ([k, b, c], other) = count_kinds(&m.step_graph_nodes()?, [kernel, memop, copy]);
        let pass = blocks_ok
            && nodes == want
            && counted == want
            && b == memops
            && k == want - memops - hostless
            && c == hostless
            && other == 0;
        println!(
            "structure decode graph_nodes={nodes} (want {want} = {decode} + {block_extra} block \
             launches + {mixer_extra} mixer launches + {CARD_NODES} x {} card layers; the program \
             counts {counted}; the header's block plans and mixer launches are the body's \
             {blocks_ok}) kernel={k} batch_mem_op={b} (want {memops}) \
             memcpy={c} (want {hostless}) other={other} {}",
            card_layers.len(),
            verdict(pass)
        );
        ok &= pass;
        Ok(ok)
    }

    // ------------------------------------------ (p) one chain, (c) free

    /// One run of `toks` from a reset: each position's argmax and logits,
    /// and, with the taps armed, each position's layer outputs.
    struct Run {
        tokens: Vec<u32>,
        logits: Vec<Vec<f32>>,
        taps: Vec<Vec<f32>>,
    }

    fn run_steps(m: &mut Glm5nextModel, toks: &[u32], mode: StepMode) -> Result<Run, GateError> {
        m.reset()?;
        let taps_on = mode == StepMode::Eager;
        set_taps(m, taps_on)?;
        m.set_mode(mode);
        let mut r = Run {
            tokens: Vec::new(),
            logits: Vec::new(),
            taps: Vec::new(),
        };
        for &t in toks {
            r.tokens.push(m.step(&[t])?);
            r.logits.push(m.logits()?);
            if taps_on {
                let (gpu, _, b) = m.body_parts("run_steps")?;
                r.taps.push(b.taps(gpu)?);
            }
        }
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        Ok(r)
    }

    fn one_chain(graph: &Run, eager: &Run) -> bool {
        let tokens = graph.tokens == eager.tokens;
        let logits = graph.logits.len() == eager.logits.len()
            && graph
                .logits
                .iter()
                .zip(&eager.logits)
                .all(|(a, b)| same_bits(a, b));
        let ok = tokens && logits;
        println!(
            "one chain: graph tokens {:?}, eager tokens {:?}; logits bit for bit: {logits} {}",
            graph.tokens,
            eager.tokens,
            verdict(ok)
        );
        ok
    }

    // ------------------------------------------------ routing and flips

    /// Our ranked values: the scores plus the selection bias, the f32 add
    /// the router's pick makes.
    fn ours_ranked(r: &ForcedRoute) -> Vec<f32> {
        r.probs.iter().zip(&r.bias).map(|(&p, &b)| p + b).collect()
    }

    /// The flip at layer `l`, token `t`, if our chosen set is not ik's, in
    /// the ranked values ([`Flip::between`]).
    fn flip_at(l: usize, t: usize, ours: &ForcedRoute, ik: &IkRoute) -> Option<Flip> {
        let (iv, ids) = ik.at(t);
        let ov = ours_ranked(ours);
        Flip::between((l, t), (&ours.ids, &ov), (ids, iv), ik.margin(t))
    }

    /// Every routed layer's ik routing, by layer (`None` for a dense one).
    fn ik_routes(man: &RefManifest) -> Result<Vec<Option<IkRoute>>, GateError> {
        (0..n_layer())
            .map(|l| {
                if l < glm5next_tier::shape().n_dense {
                    Ok(None)
                } else {
                    IkRoute::read(man, l).map(Some)
                }
            })
            .collect()
    }

    /// ik's margins, every routed layer by token: printed, the numbers a
    /// free table's jumps are read against.
    fn print_margins(routes: &[Option<IkRoute>]) {
        for (l, r) in routes.iter().enumerate() {
            if let Some(r) = r {
                let cells: Vec<String> = (0..r.tokens())
                    .map(|t| format!("{:.2e}", r.margin(t)))
                    .collect();
                println!("ik margin layer={l} by token {}", cells.join(" "));
            }
        }
    }

    // ---------------------------------------------- (l) layer by layer

    /// Token `t`'s embedding row from the file, dequantized as the body
    /// reads it, in each of the four streams.
    fn embedding(file: &Split, t: u32) -> Result<Vec<f32>, GateError> {
        let name = names::token_embd();
        let (s, info) = file
            .find(&name)
            .ok_or_else(|| format!("{name}: not in the file"))?;
        if info.ty != GgmlType::Q8_0 {
            return Err(format!("{name} is {:?}, not q8_0", info.ty).into());
        }
        let rb = HIDDEN / 32 * 34;
        let data = file.shard(s).ok_or("the embedding's shard")?.data(info)?;
        let src = data
            .get(t as usize * rb..(t as usize + 1) * rb)
            .ok_or_else(|| format!("token {t} past the embedding"))?;
        let mut row = vec![0.0f32; HIDDEN];
        dequant_row(GgmlType::Q8_0, src, &mut row)?;
        Ok(row.repeat(STREAMS))
    }

    /// Layer `l` alone at positions `0..inputs.len()` from a reset, one
    /// forced row each: input `t` its streams, `ffn[t]` the feed-forward
    /// sub-layer's when given.
    fn layer_rows(
        m: &mut Glm5nextModel,
        l: usize,
        inputs: &[&[f32]],
        ffn: Option<&[&[f32]]>,
    ) -> Result<Vec<ForcedRow>, GateError> {
        m.reset()?;
        let rows = {
            let (gpu, w, b) = m.body_parts("layer_rows")?;
            inputs
                .iter()
                .enumerate()
                .map(|(t, x)| b.forced_row(gpu, w, l, t as u32, x, ffn.map(|f| f[t])))
                .collect::<Result<Vec<_>, _>>()?
        };
        m.reset()?;
        Ok(rows)
    }

    /// The batch tokens through every layer, one layer at a time, each on
    /// our own previous layer's streams, from the embedding.
    fn layered(m: &mut Glm5nextModel, toks: &[u32]) -> Result<Vec<Vec<ForcedRow>>, GateError> {
        let file = glm5next_tier::open()?;
        let mut x: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| embedding(&file, t))
            .collect::<Result<_, _>>()?;
        let mut all = Vec::with_capacity(n_layer());
        for l in 0..n_layer() {
            let inputs: Vec<&[f32]> = x.iter().map(Vec::as_slice).collect();
            let rows = layer_rows(m, l, &inputs, None)?;
            x = rows.iter().map(|r| r.out.clone()).collect();
            all.push(rows);
        }
        Ok(all)
    }

    /// Every layer output of the layered run against the eager chain's tap,
    /// bit for bit.
    fn layered_is_chain(layered: &[Vec<ForcedRow>], eager: &Run) -> bool {
        let row = STREAMS * HIDDEN;
        let differ: Vec<(usize, usize)> = layered
            .iter()
            .enumerate()
            .flat_map(|(l, rows)| rows.iter().enumerate().map(move |(t, r)| (l, t, r)))
            .filter(|&(l, t, r)| {
                eager
                    .taps
                    .get(t)
                    .and_then(|tap| tap.get(l * row..(l + 1) * row))
                    .is_none_or(|want| !same_bits(&r.out, want))
            })
            .map(|(l, t, _)| (l, t))
            .collect();
        let ok = layered.len() == n_layer()
            && layered.iter().all(|r| r.len() == eager.taps.len())
            && differ.is_empty();
        println!(
            "layered: {} layers x {} positions one layer at a time on our own streams against the \
             eager chain's taps, bit for bit; (layer, position) differing: {} {:?} {}",
            layered.len(),
            eager.taps.len(),
            differ.len(),
            &differ[..differ.len().min(8)],
            verdict(ok)
        );
        ok
    }

    // --------------------------------------------------- (c) free

    /// The free clause's verdict, and by position the first layer a flip
    /// lies on the path of ([`n_layer`] where none does). The picks come
    /// from the layered run, so the clause is void — a named FAIL — when
    /// `layered_ok` says that run is not the chain's: its flips would excuse
    /// what another chain did.
    fn free(
        man: &RefManifest,
        eager: &Run,
        (layered, layered_ok): (&[Vec<ForcedRow>], bool),
        routes: &[Option<IkRoute>],
    ) -> Result<(bool, Vec<usize>), GateError> {
        let table = layer_table(man, &eager.taps, STREAMS * HIDDEN, n_layer())?;
        for (l, row) in table.iter().enumerate() {
            let cells: Vec<String> = row
                .iter()
                .map(|e| e.map_or("-".to_string(), |e| format!("{e:.3e}")))
                .collect();
            println!("free table layer={l} l_out_rel by tap {}", cells.join(" "));
        }
        print_margins(routes);
        let mut flips = Vec::new();
        for (l, (rows, ik)) in layered.iter().zip(routes).enumerate() {
            let Some(ik) = ik else { continue };
            for (t, r) in rows.iter().enumerate() {
                let route = r
                    .route
                    .as_ref()
                    .ok_or_else(|| format!("layer {l}: a routed layer with no route"))?;
                flips.extend(flip_at(l, t, route, ik));
            }
        }
        let flips_ok = flips_report(&flips, "free", FLIP_ERR_CAP);
        let (held, hl, ht, exempt) = worst_off_path(&table, &flips, false);
        let (same, sl, st, same_exempt) = worst_off_path(&table, &flips, true);
        let firsts = first_flip_layers(&flips, eager.taps.len(), n_layer());
        println!(
            "free: the band holds before the first flip on a position's path (any flip at an \
             earlier or equal layer and position); first such layer by position {}; {exempt} \
             (layer, position) outputs past a flip, printed and counted",
            firsts
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!(
            "free (same-position path, printed): worst l_out_rel={same:.3e} at layer {sl} \
             position {st}; {same_exempt} outputs past a flip at their own position"
        );
        let ik_last = ik_last(man, N_VOCAB)?;
        let ours = eager.logits.last().ok_or("no logits")?;
        let (top, ik_top) = (argmax(ours), argmax(&ik_last));
        if !layered_ok {
            println!(
                "free: FAIL: void — the layered run is not the chain's ((l) is red), so the \
                 picks it read and the flips they excuse are another chain's"
            );
        }
        let ok = layered_ok && held <= FREE_BAND && flips_ok && top == ik_top;
        println!(
            "free: {} tokens, {} flips ({} allowed), worst l_out_rel off every flip's path \
             {held:.3e} at layer {hl} position {ht} (band {FREE_BAND:.2}); last position argmax \
             ours={top} ik={ik_top} logits_rel={:.3e} (printed) {}",
            eager.tokens.len(),
            flips.len(),
            flips.iter().filter(|f| f.allowed(FLIP_ERR_CAP)).count(),
            rel(ours, &ik_last),
            verdict(ok)
        );
        Ok((ok, firsts))
    }

    // ------------------------------------------------ (f) teacher-forced

    /// One field of every row, concatenated.
    fn cat(rows: &[ForcedRow], f: impl Fn(&ForcedRow) -> &[f32]) -> Vec<f32> {
        rows.iter().flat_map(|r| f(r).to_vec()).collect()
    }

    /// Every layer alone on ik's own inputs at the batch set's positions:
    /// the mixer sub-layer on ik's layer input (`hc_init`, then `l_out-(L−1)`),
    /// the feed-forward sub-layer on ik's streams after the mixer
    /// (`attn_out-L`); each tap's error over its input's gap within
    /// [`RATIO_BAND`], every flip allowed ([`Flip::allowed`]) under [`FLIP_ERR_CAP`], or, on the
    /// fixture (`fx`), under `route_cap`'s form on ik's router logits at the cell at the band the
    /// ratio test holds the router's logits to: [`RATIO_BAND`] times the fold's own gap. Returns
    /// the verdict and each layer's error on the streams (the mixer's and the block's in
    /// quadrature), the input [`FREE_BAND`] is derived from.
    fn forced(
        m: &mut Glm5nextModel,
        man: &RefManifest,
        routes: &[Option<IkRoute>],
        fx: bool,
    ) -> Result<(bool, Vec<f64>), GateError> {
        let file = glm5next_tier::open()?;
        let kinds = m.body("forced")?.kinds();
        let row = STREAMS * HIDDEN;
        let (mut ok, mut worst, mut flips_all) = (true, 0.0f64, 0usize);
        let mut errs = Vec::with_capacity(n_layer());
        for (l, kind) in kinds.iter().enumerate() {
            let x = if l == 0 {
                tap(man, "hc_init")?
            } else {
                tap(man, &format!("l_out-{}", l - 1))?
            };
            let f = tap(man, &format!("attn_out-{l}"))?;
            let out = tap(man, &format!("l_out-{l}"))?;
            let t_n = x.len() / row;
            if t_n == 0 || x.len() != t_n * row || f.len() != x.len() || out.len() != x.len() {
                return Err(format!(
                    "layer {l}: streams of {}, {} and {} values",
                    x.len(),
                    f.len(),
                    out.len()
                )
                .into());
            }
            let xs: Vec<&[f32]> = x.chunks(row).collect();
            let fs: Vec<&[f32]> = f.chunks(row).collect();
            let rows = layer_rows(m, l, &xs, Some(&fs))?;
            let mut w = Worst::default();
            // The mixer sub-layer.
            let gap_hca = quant_gap(&tap_at(man, &format!("hc_pre-{l}"), 0)?);
            let fold_a = tap(man, &format!("hc_attn_pre-{l}"))?;
            let gain = split_f32(&file, &names::attn_norm(l), HIDDEN)?;
            let gap_a = quant_gap(&normed(&fold_a, &gain, HIDDEN));
            let (y_name, out_name) = match kind.mixer {
                MixerKind::DeltaRule => ("final_output", "linear_attn_out"),
                MixerKind::Latent => ("kqv_2d", "kqv_out"),
                MixerKind::Gqa => return Err(format!("layer {l}: a GQA mixer").into()),
                MixerKind::Mamba2 => return Err(format!("layer {l}: a Mamba-2 mixer").into()),
                MixerKind::ShortConv => return Err(format!("layer {l}: a short-conv mixer").into()),
                MixerKind::None => return Err(format!("layer {l}: no token mixer").into()),
            };
            let gap_y = quant_gap(&tap(man, &format!("{y_name}-{l}"))?);
            let gap_mix = gap_hca.hypot(gap_a).hypot(gap_y);
            w.add(
                "hc_attn_pre (fold)",
                rel(&cat(&rows, |r| &r.mix_in), &fold_a),
                gap_hca,
            );
            w.add(
                &format!("{out_name} (mixer out)"),
                rel(
                    &cat(&rows, |r| &r.mix_out),
                    &tap(man, &format!("{out_name}-{l}"))?,
                ),
                gap_mix,
            );
            let mixed = cat(&rows, |r| &r.mixed);
            w.add(
                "attn_out (update)",
                rel(&minus(&mixed, &x), &minus(&f, &x)),
                gap_mix,
            );
            let e_mix = rel(&mixed, &f);
            // The feed-forward sub-layer on ik's streams.
            let gap_hcf = quant_gap(&tap_at(man, &format!("hc_pre-{l}"), 1)?);
            let ik_normed = tap(man, &format!("ffn_norm-{l}"))?;
            let gap_ffn = gap_hcf.hypot(quant_gap(&ik_normed));
            w.add(
                "hc_ffn_pre (fold)",
                rel(
                    &cat(&rows, |r| &r.ffn_in),
                    &tap(man, &format!("hc_ffn_pre-{l}"))?,
                ),
                gap_hcf,
            );
            w.add(
                "ffn_norm",
                rel(&cat(&rows, |r| &r.ffn_normed), &ik_normed),
                gap_hcf,
            );
            let mut kept: Vec<usize> = (0..t_n).collect();
            let mut flips_ok = true;
            if let Some(ik) = &routes[l] {
                let rs: Vec<&ForcedRoute> = rows
                    .iter()
                    .map(|r| r.route.as_ref().ok_or("a routed layer with no route"))
                    .collect::<Result<_, _>>()?;
                if ik.tokens() != t_n {
                    return Err(format!("layer {l}: ik routes {} tokens", ik.tokens()).into());
                }
                let logits: Vec<f32> = rs.iter().flat_map(|r| r.logits.clone()).collect();
                let ik_logits = tap(man, &format!("ffn_moe_logits-{l}"))?;
                w.add("ffn_moe_logits", rel(&logits, &ik_logits), gap_hcf);
                let ranked: Vec<f32> = rs.iter().flat_map(|r| ours_ranked(r)).collect();
                w.add("ffn_moe_probs_biased", rel(&ranked, &ik.biased), gap_hcf);
                let ik_w = tap(man, &format!("ffn_moe_weights_scaled-{l}"))?;
                let (mut w_ours, mut w_ik) = (Vec::new(), Vec::new());
                for (t, r) in rs.iter().enumerate() {
                    if let Some(fl) = flip_at(l, t, r, ik) {
                        let cap = if fx {
                            let z = ik_logits
                                .get(t * N_EXPERT..(t + 1) * N_EXPERT)
                                .ok_or_else(|| format!("layer {l}: no router logits row at {t}"))?;
                            fx_route_cap(RATIO_BAND * gap_hcf, z)
                        } else {
                            FLIP_ERR_CAP
                        };
                        println!("{}", fl.line("forced", cap));
                        flips_ok &= fl.allowed(cap);
                        flips_all += 1;
                        kept.retain(|&k| k != t);
                        continue;
                    }
                    let (_, ids) = ik.at(t);
                    for (s, &e) in r.ids.iter().enumerate() {
                        let j = ids
                            .iter()
                            .position(|&x| x == e as i32)
                            .ok_or("an id the set test found")?;
                        w_ours.push(r.weights[s]);
                        w_ik.push(ik_w[t * N_USED + j]);
                    }
                }
                if !w_ik.is_empty() {
                    w.add("ffn_moe_weights_scaled", rel(&w_ours, &w_ik), gap_hcf);
                }
            }
            let e_ffn = if kept.is_empty() {
                0.0
            } else {
                let ours_out = cat(&rows, |r| &r.ffn_out);
                w.add(
                    "ffn_out",
                    rel(
                        &pick(&ours_out, HIDDEN, &kept),
                        &pick(&tap(man, &format!("ffn_out-{l}"))?, HIDDEN, &kept),
                    ),
                    gap_ffn,
                );
                let got = pick(&cat(&rows, |r| &r.out), row, &kept);
                let (want, base) = (pick(&out, row, &kept), pick(&f, row, &kept));
                w.add(
                    "l_out (update)",
                    rel(&minus(&got, &base), &minus(&want, &base)),
                    gap_ffn,
                );
                rel(&got, &want)
            };
            let e = e_mix.hypot(e_ffn);
            errs.push(e);
            let pass = flips_ok && w.ratio <= RATIO_BAND;
            println!(
                "forced layer={l} {:?}/{:?}: worst ratio {:.2} at {} (band {RATIO_BAND}); \
                 stream error {e:.3e} (mixer {e_mix:.3e}, block {e_ffn:.3e}); {} of {t_n} \
                 positions past a flip {}",
                kind.mixer,
                kind.ffn,
                w.ratio,
                w.tap,
                t_n - kept.len(),
                verdict(pass)
            );
            if !pass || l % 8 == 0 || l == n_layer() - 1 {
                for line in &w.lines {
                    println!("  forced layer={l} {line}");
                }
            }
            worst = worst.max(w.ratio);
            ok &= pass;
        }
        let e_max = errs.iter().copied().fold(0.0, f64::max);
        let quad = errs.iter().map(|e| e * e).sum::<f64>().sqrt();
        println!(
            "forced: {} layers on ik's inputs; worst ratio {worst:.2} (band {RATIO_BAND}); \
             {flips_all} flips; worst stream error a layer {e_max:.3e}, sqrt(layers)·it {:.3e}, \
             the errors in quadrature {quad:.3e} (FREE_BAND's derivation input) {}",
            n_layer(),
            (n_layer() as f64).sqrt() * e_max,
            verdict(ok)
        );
        Ok((ok, errs))
    }

    // ------------------------------------------ the fixture's oracle clauses

    /// The fixture-oracle clauses of the load at [`CTX`] besides the step sets', which the run
    /// decides when it takes that load's clauses.
    const FX_CLAUSES: usize = FX_BATCH_CLAUSES.len();
    const FX_BATCH_CLAUSES: &[&str] = &[CFX, CRX, FFX];

    const CFX: &str = "(cfx) free: layer outputs, routes and the last argmax against ik's batch set on the fixture";
    const CRX: &str = "(crx) ik-routed: ik's picks and weights planted, the logits and the argmax \
                       against ik's batch set on the fixture";
    const FFX: &str = "(ffx) forced: each sub-layer teacher-forced on ik's taps of the fixture's \
                       batch set";

    /// One step set of (t) and (tfx): the real file's name and family, the fixture's, and whether
    /// it is a 4-token set, whose band reads (cfx)'s first flip.
    type StepSetRow = (
        (&'static str, &'static Family),
        (&'static str, &'static Family),
        bool,
    );

    /// The four step sets: the one list (t), (tfx), the selection [`StepSets::takes`] makes and
    /// the declared count read.
    fn step_set_table() -> [StepSetRow; 4] {
        [
            ((STEP4, &IK), (fx::STEP4, &fx::IK), true),
            (
                (STEP4_EVERY_NODE, &IK),
                (fx::STEP4_EVERY_NODE, &fx::IK),
                true,
            ),
            ((D1K, &IK), (fx::D1K, &fx::IK), false),
            ((D3K_DSA, &IK_DSA), (fx::D3K_DSA, &fx::IK_DSA), false),
        ]
    }

    /// The fixture-oracle clauses a run decides: [`FX_CLAUSES`] and one a step set the run takes,
    /// when it takes the load at [`CTX`]'s clauses, none otherwise.
    fn declared_fixture_oracle(only: Only, sets: StepSets) -> usize {
        if only == Only::Media {
            return 1;
        }
        if !only.runs_main() {
            return 0;
        }
        FX_CLAUSES
            + step_set_table()
                .iter()
                .filter(|row| sets.takes(row.0.0))
                .count()
    }

    /// The error a fixture-oracle clause ended in, printed as its FAIL, never the gate's end: a set
    /// the tier refused is that clause's named failure and the other clauses still run.
    fn fx_clause<T>(what: &str, r: Result<T, GateError>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                println!("e2e {what}: ended in error \"{e}\" {}", verdict(false));
                None
            }
        }
    }

    // ------------------------------------------------ (cfx) free, on the fixture

    /// (cfx), the free-running clause on the fixture's batch set: [`free`]'s arms under bands
    /// derived for the fixture. A flip first on its path (no flip at a lower layer at the same or
    /// an earlier position) is held to the pair rule under `route_cap`'s form at the layer's
    /// router band ([`FxBands::router`]); a flip past an earlier one reads an input no band
    /// covers, and is counted against its cap and printed. Each layer output off every flip's path
    /// is held within the layer's stream band, those past a flip printed and counted; the last
    /// position's argmax is held as a tie band ([`flip::head_tie`]) at the head's band, which
    /// excuses the rounding of two engines on a near-flat row, not a run that picks another
    /// token. Void, a named FAIL, when (l) is red: the picks are the layered run's. Returns the
    /// verdict and, by position, the first layer a flip lies on the path of.
    fn free_fx(
        man: &RefManifest,
        eager: &Run,
        (layered, layered_ok): (&[Vec<ForcedRow>], bool),
        routes: &[Option<IkRoute>],
        bands: &FxBands,
    ) -> Result<(bool, Vec<usize>), GateError> {
        bands.print("cfx");
        let table = layer_table(man, &eager.taps, STREAMS * HIDDEN, n_layer())?;
        for (l, row) in table.iter().enumerate() {
            let cells: Vec<String> = row
                .iter()
                .map(|e| e.map_or("-".to_string(), |e| format!("{e:.3e}")))
                .collect();
            println!(
                "cfx table layer={l} l_out_rel by tap {} (stream band {:.3e})",
                cells.join(" "),
                bands.stream[l]
            );
        }
        print_margins(routes);
        let logits: Vec<Option<Vec<f32>>> = routes
            .iter()
            .enumerate()
            .map(|(l, r)| {
                r.as_ref()
                    .map(|_| tap(man, &format!("ffn_moe_logits-{l}")))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        let mut flips = Vec::new();
        for (l, (rows, ik)) in layered.iter().zip(routes).enumerate() {
            let Some(ik) = ik else { continue };
            for (t, r) in rows.iter().enumerate() {
                let route = r
                    .route
                    .as_ref()
                    .ok_or_else(|| format!("layer {l}: a routed layer with no route"))?;
                flips.extend(flip_at(l, t, route, ik));
            }
        }
        // The earliest position a flip lies at below each layer.
        let mut below = vec![usize::MAX; n_layer() + 1];
        for f in &flips {
            for e in below.iter_mut().skip(f.layer + 1) {
                *e = (*e).min(f.token);
            }
        }
        let (mut first, mut refused, mut past, mut past_over) = (0usize, 0usize, 0usize, 0usize);
        let mut first_worst = 0.0f64;
        for f in &flips {
            let z = logits
                .get(f.layer)
                .and_then(Option::as_deref)
                .and_then(|z| z.get(f.token * N_EXPERT..(f.token + 1) * N_EXPERT))
                .ok_or_else(|| format!("layer {}: no router logits at {}", f.layer, f.token))?;
            let cap = fx_route_cap(bands.router[f.layer], z);
            let prior = below[f.layer] <= f.token;
            let err = f.pairs.iter().map(|p| p.3).fold(0.0f64, f64::max);
            let allowed = f.allowed(cap);
            println!(
                "{} ({})",
                f.line("cfx", cap),
                if prior {
                    "past an earlier flip on its path: printed, not held"
                } else {
                    "first on its path: held"
                }
            );
            if prior {
                past += 1;
                past_over += usize::from(!allowed);
            } else {
                first += 1;
                refused += usize::from(!allowed);
                first_worst = first_worst.max(err / cap);
            }
        }
        let cells: usize = routes.iter().flatten().map(IkRoute::tokens).sum();
        println!(
            "cfx flips: {} of {cells} routed cells, {first} first on their path ({refused} past the \
             pair rule or its cap; worst error {first_worst:.3} of its cap), {past} past an earlier \
             flip ({past_over} past their cap, printed)",
            flips.len()
        );
        let (mut worst, mut wl, mut wt, mut exempt) = (0.0f64, 0usize, 0usize, 0usize);
        for (l, row) in table.iter().enumerate() {
            for (t, e) in row.iter().enumerate() {
                let Some(e) = *e else { continue };
                if on_path(&flips, l, t, false) {
                    exempt += 1;
                    continue;
                }
                let r = e / bands.stream[l];
                if r > worst || r.is_nan() {
                    (worst, wl, wt) = (r, l, t);
                }
            }
        }
        let firsts = first_flip_layers(&flips, eager.taps.len(), n_layer());
        println!(
            "cfx: the bands hold before the first flip on a position's path; first such layer by \
             position {}; {exempt} (layer, position) outputs past a flip, printed and counted",
            firsts
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        );
        let ik_last = ik_last(man, N_VOCAB)?;
        let ours = eager.logits.last().ok_or("no logits")?;
        let top = argmax(ours);
        let tie = flip::head_tie(&ik_last, top, bands.head);
        if !layered_ok {
            println!(
                "cfx: FAIL: void — the layered run is not the chain's ((l) is red), so the picks it \
                 read and the flips they excuse are another chain's"
            );
        }
        let ok = layered_ok && worst <= 1.0 && refused == 0 && tie;
        println!(
            "cfx: {} tokens, {} flips, worst l_out_rel off every flip's path {:.3} of its band at \
             layer {wl} position {wt}; last position argmax ours={top} ik={} ({:.3e} below ik's top, \
             tie cap {:.3e} at the head band {:.3e}) {}; logits_rel={:.3e} (printed) {}",
            eager.tokens.len(),
            flips.len(),
            worst,
            argmax(&ik_last),
            flip::head_gap(&ik_last, top),
            flip::head_cap(bands.head, &ik_last),
            bands.head,
            if tie { "held" } else { "past the tie band" },
            rel(ours, &ik_last),
            verdict(ok)
        );
        Ok((ok, firsts))
    }

    // ------------------------------------------------ (crx) ik-routed

    /// ik's picks and weights of the batch set, laid as the batch walk's plant takes them: each
    /// routed layer's picks (`ffn_moe_topk-L`) and the weights its experts' outputs are summed
    /// with (`ffn_moe_weights_scaled-L`), [`N_USED`] a position, `None` for a dense layer. The
    /// weights are ik's, as dumped.
    fn planted_rows(
        man: &RefManifest,
        routes: &[Option<IkRoute>],
        positions: usize,
    ) -> Result<Vec<Option<RouteTapRows>>, GateError> {
        routes
            .iter()
            .enumerate()
            .map(|(l, r)| {
                let Some(r) = r else { return Ok(None) };
                let weights = tap(man, &format!("ffn_moe_weights_scaled-{l}"))?;
                if r.ids.len() != positions * N_USED || weights.len() != positions * N_USED {
                    return Err(format!(
                        "layer {l}: {} picks and {} weights for {positions} positions",
                        r.ids.len(),
                        weights.len()
                    )
                    .into());
                }
                let ids = r
                    .ids
                    .iter()
                    .map(|&e| {
                        u32::try_from(e)
                            .map_err(|_| GateError::from(format!("layer {l}: pick {e}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Some(RouteTapRows {
                    probs: Vec::new(),
                    ids,
                    weights,
                }))
            })
            .collect()
    }

    /// (crx), the ik-routed clause on the fixture's batch set: the set's tokens as one batch call
    /// from a reset (at most a chunk, so the step's gemvs) with ik's picks and weights planted at
    /// every routed layer and position ([`plant_prompt_routes`], as [`gemm_forced`] plants), so no
    /// route can differ from ik's. The last logits are held within the head's band
    /// ([`FxBands::head`], both engines' rounding at every site of the chain) and the argmax as a
    /// tie band. The picks the router made before the plant wrote over them are read back
    /// ([`prompt_route_taps`]) and the cells where they differ from ik's counted: what the
    /// plant held the run to. A batch call exposes no layer's output, so the layers are held
    /// through the head's.
    fn ik_routed(
        m: &mut Glm5nextModel,
        man: &RefManifest,
        routes: &[Option<IkRoute>],
        toks: &[u32],
        bands: &FxBands,
    ) -> Result<bool, GateError> {
        let n = toks.len();
        let planted = planted_rows(man, routes, n)?;
        m.reset()?;
        set_prompt_route_taps(m, n)?;
        plant_prompt_routes(m, Some((&planted, n)))?;
        let run = prefill(m, toks);
        let unplanted = plant_prompt_routes(m, None);
        let natural = prompt_route_taps(m, n);
        let disarmed = set_prompt_route_taps(m, 0);
        let tok = run?;
        unplanted?;
        let natural = natural?;
        disarmed?;
        let logits = m.logits()?;
        m.reset()?;
        let mut differ = 0usize;
        for (nat, plan) in natural.iter().zip(&planted) {
            let (Some(nat), Some(plan)) = (nat, plan) else {
                continue;
            };
            for t in 0..n {
                let (a, b) = (
                    &nat.ids[t * N_USED..(t + 1) * N_USED],
                    &plan.ids[t * N_USED..(t + 1) * N_USED],
                );
                differ += usize::from(!a.iter().all(|e| b.contains(e)));
            }
        }
        let cells: usize = routes.iter().flatten().map(IkRoute::tokens).sum();
        let ik_last = ik_last(man, N_VOCAB)?;
        let logits_rel = rel(&logits, &ik_last);
        let logits_ok = logits_rel <= bands.head;
        let tie = flip::head_tie(&ik_last, tok, bands.head);
        let ok = logits_ok && tie;
        println!(
            "crx: ik's picks and weights planted at {cells} routed cells ({differ} of them where \
             our router's own picks differed); logits_rel {logits_rel:.3e} of the head band {:.3e} \
             ({:.3} of it {}); argmax ours={tok} ik={} ({:.3e} below ik's top, tie cap {:.3e}) {} {}",
            bands.head,
            logits_rel / bands.head,
            if logits_ok { "held" } else { "past it" },
            argmax(&ik_last),
            flip::head_gap(&ik_last, tok),
            flip::head_cap(bands.head, &ik_last),
            if tie { "held" } else { "past the tie band" },
            verdict(ok)
        );
        Ok(ok)
    }

    // ------------------------------------------------ (ffx) forced, on the fixture

    /// The deviations the head ratio's bound sits above its expectation by: the count
    /// [`flip::head_cap`] and [`flip::margin_cap`] hold their caps at.
    const RATIO_SIGMAS: f64 = 6.0;

    /// The relative sd of the head ratio's estimate. A norm over `n` independent entries has
    /// relative sd `1/√(2n)`: the sum of squares of `n` Gaussian entries has relative sd `√(2/n)`,
    /// its root half of it. The ratio's two numerators, the logits' error over `n_logits` entries
    /// and the streams' over `n_in`, are counted as independent, which over-states the spread, as
    /// both read the same stream error: `√(1/(2·n_in) + 1/(2·n_logits))`.
    fn ratio_spread(n_in: usize, n_logits: usize) -> f64 {
        (0.5 / n_in as f64 + 0.5 / n_logits as f64).sqrt()
    }

    /// The head's ratio on the free chain's last position, from the quantities (t)'s [`step_set`]
    /// feeds [`HEAD_RATIO`] with: the logits row's relative distance from ik's (`tie_numbers`'
    /// last value) over the last layer's own streams' (`layer_rels`' last row), here read at the
    /// batch set's last position off the free run's eager taps and logits. The head is the
    /// streams' mean, a norm and a linear map; on a random head its output carries its input's
    /// relative error, scaled by `ρ ≤ 1` (the mean's error over the four streams' own), and ik's
    /// rounding of the head's own input adds `q_head` in quadrature:
    /// `ratio² = ρ² + (q_head / input_rel)²`. At `ρ = 1` that is the expectation, which a
    /// measured ratio sits on and so exceeds about half the time; the ratio is held to it widened
    /// by [`RATIO_SIGMAS`] of its own spread ([`ratio_spread`], over `STREAMS · HIDDEN` stream
    /// and `N_VOCAB` logit entries). The distance of ik's head input from its 8-bit form is
    /// printed beside the bound's `q_head`, and the ratio's reading against [`HEAD_RATIO`], which
    /// (t) holds a named tie to.
    fn head_ratio(man: &RefManifest, eager: &Run, bands: &FxBands) -> Result<bool, GateError> {
        let ik_last = ik_last(man, N_VOCAB)?;
        let ours = eager.logits.last().ok_or("no logits")?;
        let table = layer_table(man, &eager.taps, STREAMS * HIDDEN, n_layer())?;
        let input_rel = table
            .last()
            .and_then(|row| row.last().copied().flatten())
            .ok_or("no last layer output at the last position")?;
        let logits_rel = rel(ours, &ik_last);
        let ratio = logits_rel / input_rel;
        let expected = (1.0 + (bands.q_head / input_rel).powi(2)).sqrt();
        let spread = ratio_spread(STREAMS * HIDDEN, N_VOCAB);
        let bound = expected * (1.0 + RATIO_SIGMAS * spread);
        let ok = ratio <= bound;
        let crest = tap(man, "result_norm").map_or_else(
            |_| "no result_norm row".to_string(),
            |x| format!("{:.3e}", quant_gap(&x)),
        );
        println!(
            "ffx head: logits_rel {logits_rel:.3e} over the last layer's {input_rel:.3e} = ratio \
             {ratio:.3}; expectation {expected:.3} = sqrt(1 + (q_head {:.3e} / input)^2) at rho = \
             1, spread {:.3e} of the ratio over {} stream and {N_VOCAB} logit entries [derived], \
             bound {bound:.3} = expectation x (1 + {RATIO_SIGMAS:.0} spread); ik's head input at its \
             actual crest {crest}; {:.3} of (t)'s tie bound {HEAD_RATIO:.1}x {}",
            bands.q_head,
            spread,
            STREAMS * HIDDEN,
            ratio / HEAD_RATIO,
            verdict(ok)
        );
        Ok(ok)
    }

    /// (ffx): [`forced`] on the fixture's batch set, flips allowed under `route_cap`'s form at the
    /// band the ratio test holds the router to, and the head's ratio ([`head_ratio`]).
    fn forced_fixture(m: &mut Glm5nextModel, eager: &Run) -> Result<bool, GateError> {
        let bands = fx_bands(m, Arm::Gemv)?;
        let man = glm5next_tier::fx_set(FFX, &fx::IK, fx::BATCH)?;
        let routes = ik_routes(&man)?;
        let (forced_ok, _) = forced(m, &man, &routes, true)?;
        let head_ok = head_ratio(&man, eager, &bands)?;
        Ok(forced_ok && head_ok)
    }

    /// The fixture's bands of the model `m` has loaded, its dense projections on `arm`.
    fn fx_bands(m: &mut Glm5nextModel, arm: Arm) -> Result<FxBands, GateError> {
        let kinds = m.body("fixture bands")?.kinds();
        ik_bands(&glm5next_tier::open()?, &kinds, arm)
    }

    /// (cfx) on the fixture's batch set, its bands printed with their terms.
    fn free_fixture(
        m: &mut Glm5nextModel,
        eager: &Run,
        layered: (&[Vec<ForcedRow>], bool),
    ) -> Result<(bool, Vec<usize>), GateError> {
        let bands = fx_bands(m, Arm::Gemv)?;
        let man = glm5next_tier::fx_set(CFX, &fx::IK, fx::BATCH)?;
        let routes = ik_routes(&man)?;
        free_fx(&man, eager, layered, &routes, &bands)
    }

    /// (crx) on the fixture's batch set, `toks` its tokens.
    fn routed_fixture(m: &mut Glm5nextModel, toks: &[u32]) -> Result<bool, GateError> {
        let bands = fx_bands(m, Arm::Gemv)?;
        let man = glm5next_tier::fx_set(CRX, &fx::IK, fx::BATCH)?;
        let routes = ik_routes(&man)?;
        ik_routed(m, &man, &routes, toks, &bands)
    }

    /// (tfx) on one fixture step set, opened for `clause` through the tier: the 4-token sets with
    /// `band` the batch set's tokens and the first layer a flip lies on the path of at its last
    /// position (cfx's), the long sets with none.
    fn step_fixture(
        m: &mut Glm5nextModel,
        clause: &str,
        (name, family): (&str, &Family),
        band: Option<(&[u32], Option<usize>)>,
    ) -> Result<bool, GateError> {
        tier::fixture_set(clause, family, name)?;
        match band {
            Some((toks, last)) => {
                let last = last
                    .ok_or("(tfx)'s band reads the first flip of (cfx), which did not complete")?;
                let bands = fx_bands(m, Arm::Gemv)?;
                step_set_fx(m, (name, family), (toks, last), &bands)
            }
            None => {
                let bands = fx_bands(m, Arm::Gemm)?;
                bands.print(&format!("tfx {name}"));
                step_long_fx(m, (name, family), &bands)
            }
        }
    }

    // --------------------------------------------------- (t) step sets

    /// The step of set `name` after its prefill fed by our steps; its
    /// argmax against ik's, a tie named and counted; with `band` — the batch
    /// set's tokens and the first layer a flip lies on the path of its last
    /// position — its layer outputs below that layer held to the band. The
    /// set's prefill and step must then be those tokens, which our steps
    /// route as the batch set's free arm did.
    fn step_set(
        m: &mut Glm5nextModel,
        (name, family): (&str, &Family),
        band: Option<(&[u32], usize)>,
        ties: &mut usize,
    ) -> Result<bool, GateError> {
        let (man, pos, tok, prefill, held) = set_open((name, family), band)?;
        m.reset()?;
        let t = Instant::now();
        if !prefill.is_empty() {
            m.step(&prefill)?;
        }
        let r = run_last(m, tok)?;
        let ik_last = ik_last(&man, N_VOCAB)?;
        let (top, ik_top, ik_2, margin, dist, logits_rel) = tie_numbers(&r.1, &ik_last);
        let rels = layer_rels(
            &man,
            std::slice::from_ref(&r.0),
            STREAMS * HIDDEN,
            n_layer(),
        )?;
        let input_rel = rels.last().map_or(f64::INFINITY, |r| r.0);
        let tie = tie_allowed(
            (top, ik_top, ik_2),
            (margin, dist),
            (logits_rel, input_rel),
            HEAD_RATIO,
        );
        *ties += usize::from(tie);
        let inside = print_layers(name, &rels, held, FREE_BAND);
        let ok = (top == ik_top || tie) && inside;
        println!(
            "step {name}: logits digest {:016x} (FNV-1a over the f32 bits)",
            Fnv1a64::default().f32s(&r.1).value()
        );
        println!(
            "step {name}: position {pos} after {} fed ({:.1} s, runtime value); argmax ours={top} \
             ik={ik_top} (ik's runner-up {ik_2}, margin {margin:.4}, our distance at the two \
             {dist:.4}, logits_rel {logits_rel:.3e} against the last layer's {input_rel:.3e}, a \
             tie's bound {HEAD_RATIO:.1}x it{}); worst l_out_rel={:.3e} (band on layers 0..{held}, \
             off every flip's path; the rest printed) {}",
            prefill.len(),
            t.elapsed().as_secs_f64(),
            if tie { ", a named tie" } else { "" },
            rels.iter().map(|r| r.0).fold(0.0, f64::max),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The last token eagerly with the taps armed: its layer outputs and
    /// its logits.
    fn run_last(m: &mut Glm5nextModel, tok: u32) -> Result<(Vec<f32>, Vec<f32>), GateError> {
        set_taps(m, true)?;
        m.step(&[tok])?;
        let logits = m.logits()?;
        let taps = {
            let (gpu, _, b) = m.body_parts("run_last")?;
            b.taps(gpu)?
        };
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        Ok((taps, logits))
    }

    /// A step's layer outputs against their stream bands ([`FxBands::stream`]): every layer's
    /// printed, the layers `0..held` held.
    fn held_layers(what: &str, rels: &[(f64, usize)], held: usize, bands: &FxBands) -> bool {
        let mut ok = true;
        for (l, &(e, t)) in rels.iter().enumerate() {
            let band = bands.stream[l];
            let past = e > band || e.is_nan();
            let on = l < held;
            ok &= !(on && past);
            println!(
                "{what} layer={l} l_out_rel={e:.3e} at tap {t}, {:.3} of the stream band {band:.3e} \
                 ({})",
                e / band,
                if on { "held" } else { "printed" }
            );
        }
        ok
    }

    /// (tfx) on one of the two 4-token sets, which the batch set's tokens are the prefill and the
    /// step of: [`step_set`]'s run — the prefill fed by our steps, then the step — with the step's
    /// layer outputs held within their stream bands below the first layer a flip lies on the
    /// path of at the batch set's last position (cfx's, as our steps route them as the free arm
    /// did), and the step's argmax as a tie band at the head's band.
    fn step_set_fx(
        m: &mut Glm5nextModel,
        (name, family): (&str, &Family),
        (toks, last): (&[u32], usize),
        bands: &FxBands,
    ) -> Result<bool, GateError> {
        let (man, pos, tok, ids, held) = set_open((name, family), Some((toks, last)))?;
        m.reset()?;
        let t = Instant::now();
        if !ids.is_empty() {
            m.step(&ids)?;
        }
        let r = run_last(m, tok)?;
        let ik_last = ik_last(&man, N_VOCAB)?;
        let rels = layer_rels(
            &man,
            std::slice::from_ref(&r.0),
            STREAMS * HIDDEN,
            n_layer(),
        )?;
        let inside = held_layers(&format!("tfx {name}"), &rels, held, bands);
        let top = argmax(&r.1);
        let tie = flip::head_tie(&ik_last, top, bands.head);
        let ok = tie && inside;
        println!(
            "step {name}: logits digest {:016x} (FNV-1a over the f32 bits)",
            Fnv1a64::default().f32s(&r.1).value()
        );
        println!(
            "step {name}: position {pos} after {} fed ({:.1} s, runtime value); argmax ours={top} \
             ik={} ({:.3e} below ik's top, tie cap {:.3e} at the head band {:.3e}) {}; logits_rel \
             {:.3e} (printed); layers 0..{held} held within their stream bands, the rest printed {}",
            ids.len(),
            t.elapsed().as_secs_f64(),
            argmax(&ik_last),
            flip::head_gap(&ik_last, top),
            flip::head_cap(bands.head, &ik_last),
            bands.head,
            if tie { "held" } else { "past the tie band" },
            rel(&r.1, &ik_last),
            verdict(ok)
        );
        Ok(ok)
    }

    /// (tfx) on one of the long sets (1,024 positions, and the 3,070-position `--dsa` set): ik's
    /// routes of the prefill (`--prefill-routes`: [`RefManifest::prefill_routes`]) planted into
    /// our batch prefill of the set's ids from a reset, so no route of the prefill can differ, and
    /// the bands at the GEMM's arm (`bands`, from `Arm::Gemm`: the state the prefill carries was
    /// written by batches past a chunk). Two runs, each from a reset:
    /// - the prefill, then the step eagerly with the taps armed, as [`step_set`] runs it: its
    ///   layer outputs against ik's `l_out-L`, the layers before the first routed one held within
    ///   their stream bands (the step's own router is free, and its flips lie on the path of
    ///   every layer after it), the rest printed;
    /// - the prefill and then the step's id as a call of one, with the step's own picks and
    ///   weights (the set's `ffn_moe_topk-L`, `ffn_moe_weights_scaled-L`) planted at its position
    ///   too, a call of at most a chunk that is the step's bits: no route differs anywhere, so
    ///   the last logits are held within the head's band and the argmax as a tie band.
    ///
    /// The plant is taken back on every exit.
    fn step_long_fx(
        m: &mut Glm5nextModel,
        (name, family): (&str, &Family),
        bands: &FxBands,
    ) -> Result<bool, GateError> {
        let (man, pos, tok, ids, _) = set_open((name, family), None)?;
        let n = ids.len();
        if pos as usize != n {
            return Err(format!("{name}: the step at position {pos} after {n} prefill ids").into());
        }
        let routes =
            man.prefill_routes("ffn_moe_topk", "ffn_moe_weights", "ffn_moe_weights_scaled")?;
        routes.check_experts(u32::try_from(glm5next_tier::n_expert())?)?;
        let n_dense = glm5next_tier::shape().n_dense;
        let want: Vec<usize> = (n_dense..n_layer()).collect();
        let got: Vec<usize> = routes.layers.iter().map(|r| r.layer as usize).collect();
        if routes.positions != n || got != want {
            return Err(format!(
                "{name}: prefill routes of layers {got:?} over {} positions, want {want:?} over {n}",
                routes.positions
            )
            .into());
        }
        // The plant's rows: ik's prefill routes, the step's own after them when asked.
        let planted = |with_step: bool| -> Result<Vec<Option<RouteTapRows>>, GateError> {
            let mut out: Vec<Option<RouteTapRows>> = vec![None; n_layer()];
            for r in &routes.layers {
                let l = r.layer as usize;
                let (mut picks, mut weights) = (r.picks.clone(), r.last.clone());
                if with_step {
                    let row = man.tensor(&format!("ffn_moe_topk-{l}"), 0)?;
                    let step = topk_ids_logical_within(&man, row, N_EXPERT as u32)?;
                    let w = tap(&man, &format!("ffn_moe_weights_scaled-{l}"))?;
                    if step.len() != N_USED || w.len() != N_USED {
                        return Err(format!(
                            "{name} layer {l}: the step's {} picks and {} weights, want {N_USED}",
                            step.len(),
                            w.len()
                        )
                        .into());
                    }
                    for e in step {
                        picks.push(u32::try_from(e).map_err(|_| {
                            GateError::from(format!("{name} layer {l}: the step's pick {e}"))
                        })?);
                    }
                    weights.extend(w);
                }
                out[l] = Some(RouteTapRows {
                    probs: Vec::new(),
                    ids: picks,
                    weights,
                });
            }
            Ok(out)
        };
        let ik_last = ik_last(&man, N_VOCAB)?;
        // The prefill planted, the step free.
        m.reset()?;
        plant_prompt_routes(m, Some((&planted(false)?, n)))?;
        let fed = prefill(m, &ids);
        plant_prompt_routes(m, None)?;
        fed?;
        let t = Instant::now();
        let r = run_last(m, tok)?;
        let rels = layer_rels(
            &man,
            std::slice::from_ref(&r.0),
            STREAMS * HIDDEN,
            n_layer(),
        )?;
        let inside = held_layers(&format!("tfx {name}"), &rels, n_dense, bands);
        println!(
            "step {name}: logits digest {:016x} (FNV-1a over the f32 bits); the prefill planted, \
             the step free: argmax ours={} ik={} (printed), logits_rel {:.3e} (printed), {:.1} s \
             (runtime value)",
            Fnv1a64::default().f32s(&r.1).value(),
            argmax(&r.1),
            argmax(&ik_last),
            rel(&r.1, &ik_last),
            t.elapsed().as_secs_f64()
        );
        // The prefill and the step both planted.
        m.reset()?;
        plant_prompt_routes(m, Some((&planted(true)?, n + 1)))?;
        let fed = prefill(m, &ids).and_then(|_| prefill(m, &[tok]));
        let unplanted = plant_prompt_routes(m, None);
        let ours = fed?;
        unplanted?;
        let logits = m.logits()?;
        m.reset()?;
        let logits_rel = rel(&logits, &ik_last);
        let logits_ok = logits_rel <= bands.head;
        let tie = flip::head_tie(&ik_last, ours, bands.head);
        let ok = inside && logits_ok && tie;
        println!(
            "step {name}: ik's routes planted at {} positions, the step's included: logits_rel \
             {logits_rel:.3e} of the head band {:.3e} ({:.3} of it {}); argmax ours={ours} ik={} \
             ({:.3e} below ik's top, tie cap {:.3e}) {}; layers 0..{n_dense} of the free step held \
             {}",
            n + 1,
            bands.head,
            logits_rel / bands.head,
            if logits_ok { "held" } else { "past it" },
            argmax(&ik_last),
            flip::head_gap(&ik_last, ours),
            flip::head_cap(bands.head, &ik_last),
            if tie { "held" } else { "past the tie band" },
            verdict(ok)
        );
        Ok(ok)
    }

    // ------------------------------------- (h) head fault, (a) taps, (o) owner

    /// The final norm's gain, whose first value the head clause sets to NaN
    /// and puts back.
    const HEAD_GAIN: &str = "output_norm.weight";

    /// Write `bytes` over the first value of [`HEAD_GAIN`] and return the
    /// bytes it replaced.
    fn patch_head_gain(m: &mut Glm5nextModel, bytes: [u8; 4]) -> Result<[u8; 4], GateError> {
        let (gpu, w, _) = m.body_parts("gate_glm5next_e2e patch_head_gain")?;
        let Some(DevWeight::F32 { w: gain, .. }) = w.get(HEAD_GAIN) else {
            return Err(format!("{HEAD_GAIN} is not resident as F32").into());
        };
        patch_bytes(gpu.stream(), gain.buf(), 0, bytes)
    }

    /// (h): a NaN gain makes every logit NaN; the step is the head's
    /// [`FaultSite::Logit`], the model poisoned, and with the gain put back a
    /// reset steps to the clean token.
    fn head_fault(m: &mut Glm5nextModel, tok: u32, clean: u32) -> Result<bool, GateError> {
        let want = Fault::at(LAYER_HEAD, FaultSite::Logit);
        m.reset()?;
        let old = patch_head_gain(m, f32::NAN.to_le_bytes())?;
        let first = m.step(&[tok]);
        let poisoned = m.poisoned();
        patch_head_gain(m, old)?;
        m.reset()?;
        let again = m.step(&[tok]);
        m.reset()?;
        let named = matches!(&first, Err(GpuError::Fault { fault, .. }) if *fault == want);
        let ok = named && poisoned == Some(want) && matches!(again, Ok(t) if t == clean);
        println!(
            "head fault: NaN in {HEAD_GAIN}[0], a step: {} (want the output head's fault at site {}), poisoned {}; \
             the gain put back and a reset: {} (want token {clean}) {}",
            match &first {
                Ok(t) => format!("token {t}"),
                Err(e) => format!("error \"{e}\""),
            },
            FaultSite::Logit.name(),
            poisoned.map_or_else(|| "none".to_string(), |f| f.to_string()),
            match &again {
                Ok(t) => format!("token {t}"),
                Err(e) => format!("error \"{e}\""),
            },
            verdict(ok)
        );
        Ok(ok)
    }

    /// (a): a graph step captures the chain; taps armed after it, the next
    /// step's taps are the eager run's at that position, bit for bit.
    fn taps_after_capture(
        m: &mut Glm5nextModel,
        toks: &[u32],
        eager: &Run,
    ) -> Result<bool, GateError> {
        m.reset()?;
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        m.step(&toks[..1])?;
        let captured = m.has_capture();
        set_taps(m, true)?;
        let mode = m.mode();
        m.step(&toks[1..2])?;
        let taps = {
            let (gpu, _, b) = m.body_parts("taps_after_capture")?;
            b.taps(gpu)?
        };
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        m.reset()?;
        let same = eager.taps.get(1).is_some_and(|e| same_bits(&taps, e));
        let ok = captured && mode == StepMode::Eager && same;
        println!(
            "taps after a capture: captured {captured}, then armed: mode {mode:?} (want Eager); the \
             next step's taps are the eager run's bit for bit: {same} {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// (o): a failure planted on either side of a step's launch, graph
    /// mode, against the plain graph run's logits.
    fn position_owner(m: &mut Glm5nextModel, toks: &[u32], graph: &Run) -> Result<bool, GateError> {
        m.reset()?;
        m.set_mode(StepMode::Graph);
        m.step(&toks[..2])?;
        let plant = |m: &mut Glm5nextModel, p: Plant| -> Result<(), GateError> {
            m.body_parts("position_owner")?.2.plant(p);
            Ok(())
        };
        let text = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        plant(m, Plant::BeforeLaunch)?;
        let before = m.step(&toks[2..3]);
        let at_before = m.pos();
        let rerun = m.step(&toks[2..3]);
        let rerun_bits = rerun.is_ok()
            && graph
                .logits
                .get(2)
                .is_some_and(|g| m.logits().is_ok_and(|l| same_bits(&l, g)));
        let before_ok = matches!(&before, Err(GpuError::State { .. }))
            && m.poisoned().is_none()
            && at_before == 2
            && rerun_bits;
        println!(
            "position owner: a failure before the launch at 2: {} at position {at_before} (want \
             2); the step again: {}, its logits the plain run's bit for bit: {rerun_bits} {}",
            text(&before),
            text(&rerun),
            verdict(before_ok)
        );
        plant(m, Plant::AfterLaunch)?;
        let after = m.step(&toks[3..4]);
        let at_after = m.pos();
        let kept = m.body("position_owner")?.kept(u32::MAX, at_after);
        let again = m.step(&toks[3..4]);
        let refused = matches!(&again, Err(e)
            if e.to_string().contains("failed after its chain was launched"));
        let after_ok = matches!(&after, Err(GpuError::State { .. }))
            && m.poisoned().is_none()
            && at_after == 3
            && kept.at <= at_after
            && refused;
        println!(
            "position owner: a failure after the launch at 3: {} at position {at_after} (want 3); \
             a cut keeps {kept} (want at most 3); the step again: {} (want refused by name) {}",
            text(&after),
            text(&again),
            verdict(after_ok)
        );
        m.reset()?;
        Ok(before_ok && after_ok)
    }

    // ------------------------------------------------ (v) the verify

    /// `m` from a reset, the plain steps of `toks` in graph mode: every
    /// store's digest after them.
    fn digests_after(m: &mut Glm5nextModel, toks: &[u32]) -> Result<Vec<StoreDigest>, GateError> {
        m.reset()?;
        m.set_mode(StepMode::Graph);
        m.step(toks)?;
        Ok(store_digests(m)?)
    }

    /// The first store whose digest differs, by layer and name.
    fn same_stores(got: &[StoreDigest], want: &[StoreDigest]) -> Result<(), String> {
        match first_store_diff(got, want) {
            None => Ok(()),
            Some(d) => Err(d),
        }
    }

    /// Whether the last step's logits are `want`'s bit for bit.
    fn logits_are(m: &Glm5nextModel, want: Option<&Vec<f32>>) -> bool {
        want.is_some_and(|w| m.logits().is_ok_and(|l| same_bits(&l, w)))
    }

    /// (v) in `mode`: the accepted verify, then the rejected one, against
    /// the plain graph run of `toks` and the digests of its first three and
    /// two steps.
    fn verify_mode(
        m: &mut Glm5nextModel,
        mode: StepMode,
        toks: &[u32],
        graph: &Run,
        d3: &[StoreDigest],
    ) -> Result<bool, GateError> {
        let text = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        m.reset()?;
        m.set_mode(mode);
        m.step(&toks[..1])?;
        let rows = m.step_rows::<2>([toks[1], toks[2]])?;
        let logits = m.rows_logits::<2>()?;
        let rows_ok = rows == [graph.tokens[1], graph.tokens[2]]
            && same_bits(&logits[0], &graph.logits[1])
            && same_bits(&logits[1], &graph.logits[2]);
        let at = m.pos();
        let waiting = m.step(&toks[3..4]);
        let refused = matches!(&waiting, Err(e) if e.to_string().contains("waits for its commit"))
            && m.pos() == at;
        m.rollback(3)?;
        m.keep_rows(KeptRows::prefix(2), PassKind::Pair)?;
        let accept_stores = same_stores(&store_digests(m)?, d3);
        let next = m.step(&toks[3..4]);
        let accept_ok = matches!(next, Ok(t) if t == graph.tokens[3])
            && logits_are(m, graph.logits.get(3))
            && accept_stores.is_ok();
        println!(
            "verify ({mode:?}): rows 1, 2 {rows:?} (want {:?}), logits bit for bit: {rows_ok}; a \
             step while it waits: {} (want refused by name, the model left at {at}): {refused}; \
             both kept: stores {} (want three steps'), the step at 3 {} (want token {}, the plain \
             logits) {}",
            [graph.tokens[1], graph.tokens[2]],
            text(&waiting),
            accept_stores
                .as_ref()
                .map_or_else(|d| format!("differ at {d}"), |()| "equal".to_string()),
            text(&next),
            graph.tokens[3],
            verdict(rows_ok && refused && accept_ok)
        );
        m.reset()?;
        m.step(&toks[..1])?;
        let wrong = (toks[2] + 1) % N_VOCAB as u32;
        let rows = m.step_rows::<2>([toks[1], wrong])?;
        let row0 = m.rows_logits::<2>()?;
        let row0_ok = rows[0] == graph.tokens[1] && same_bits(&row0[0], &graph.logits[1]);
        m.rollback(2)?;
        m.keep_rows(KeptRows::prefix(1), PassKind::Pair)?;
        let at2 = m.step(&toks[2..3]);
        let at2_ok =
            matches!(at2, Ok(t) if t == graph.tokens[2]) && logits_are(m, graph.logits.get(2));
        // After the step at 2 the stores are three steps': the state grew from
        // the kept row's lane, and the step wrote over the rejected row's ring
        // slot.
        let reject_stores = if at2.is_ok() {
            same_stores(&store_digests(m)?, d3)
        } else {
            Err("the step at 2 failed".to_string())
        };
        let at3 = m.step(&toks[3..4]);
        let at3_ok =
            matches!(at3, Ok(t) if t == graph.tokens[3]) && logits_are(m, graph.logits.get(3));
        let reject_ok = row0_ok && at2_ok && reject_stores.is_ok() && at3_ok;
        println!(
            "verify ({mode:?}): a wrong draft {wrong} rejected, row 0 kept: row 0 token {} (want \
             {}), logits bit for bit {row0_ok}; the step at 2 {} (want token {}), stores {} (want \
             three steps'); the step at 3 {} (want token {}) {}",
            rows[0],
            graph.tokens[1],
            text(&at2),
            graph.tokens[2],
            reject_stores
                .as_ref()
                .map_or_else(|d| format!("differ at {d}"), |()| "equal".to_string()),
            text(&at3),
            graph.tokens[3],
            verdict(reject_ok)
        );
        m.reset()?;
        m.set_mode(StepMode::Graph);
        Ok(rows_ok && refused && accept_ok && reject_ok)
    }

    /// (v): the captured verify holds the step's nodes twice (each row the
    /// step's launches), then [`verify_mode`] in graph mode and in eager.
    fn verify_rows(
        m: &mut Glm5nextModel,
        toks: &[u32],
        graph: &Run,
        step_nodes: usize,
    ) -> Result<bool, GateError> {
        if toks.len() < 4 || graph.tokens.len() < 4 {
            return Err(format!(
                "the verify clause reads 4 tokens, the set has {}",
                toks.len()
            )
            .into());
        }
        m.reset()?;
        m.set_mode(StepMode::Graph);
        let pair_nodes = m.capture_rows::<2>()?;
        let mut ok = pair_nodes == 2 * step_nodes;
        println!(
            "verify: the captured verify of 2 rows holds {pair_nodes} nodes (want twice the \
             step's {step_nodes}) {}",
            verdict(ok)
        );
        let d3 = digests_after(m, &toks[..3])?;
        for mode in [StepMode::Graph, StepMode::Eager] {
            ok &= verify_mode(m, mode, toks, graph, &d3)?;
        }
        Ok(ok)
    }

    // ------------------------------------------------ (k) checkpoints

    /// The first prompt's ids: past one inner mark (512) and short of the
    /// next.
    const A: usize = 640;
    /// (k)'s branch from the mark at 512 (ids 700..) and its tail (ids 900..) on the batch feed.
    const KEEP_BRANCH: usize = 200;
    const KEEP_TAIL: usize = 64;
    // PIN(2026-10-10): the steps feed's branch 200 → 16 and tail 64 → 16: the user approved it for
    // train wall; what still reads a restore replayed past 16 positions is (sc)'s slot cut (slot 1
    // back to its prompt call's checkpoint and stepped on to where it stood, its state hash and last
    // id as before the cut) and (pb-long)'s tail (a call's checkpoint restored and 174 positions
    // replayed as chunk calls); the batch feed keeps 200 and 64, and 16 still wraps the conv ring
    // and completes whole pools ([`RING_ROWS`] 11, [`POOL`] 4, asserted below).
    const KEEP_BRANCH_STEPS: usize = 16;
    const KEEP_TAIL_STEPS: usize = 16;
    const _: () = assert!(
        KEEP_BRANCH_STEPS > RING_ROWS
            && KEEP_TAIL_STEPS > RING_ROWS
            && KEEP_BRANCH_STEPS.is_multiple_of(POOL)
            && KEEP_TAIL_STEPS.is_multiple_of(POOL)
            && KEEP_BRANCH.is_multiple_of(POOL)
            && KEEP_TAIL.is_multiple_of(POOL)
    );

    /// The logits row a session call read back.
    fn row(out: Out<'_>) -> Result<Vec<f32>, GateError> {
        match out {
            Out::Logits { row, .. } => Ok(row.to_vec()),
            Out::Argmax(_) => Err("a call asked for logits read back none".into()),
        }
    }

    /// (k) on the steps feed, then on the batch feed at groups of two
    /// batches; the session left on the steps feed at groups of one.
    fn keep_groups(s: &mut Session<Body>) -> Result<bool, GateError> {
        let mut ok = keep(s, "steps")?;
        let m = s.model_mut();
        set_prefill(m, PrefillMode::Batch)?;
        set_prefill_group(m, 2)?;
        ok &= keep(s, "batches, groups of 2")?;
        let m = s.model_mut();
        set_prefill_group(m, 1)?;
        set_prefill(m, PrefillMode::Steps)?;
        s.reset()?;
        Ok(ok)
    }

    fn keep(s: &mut Session<Body>, feed: &str) -> Result<bool, GateError> {
        let ids = glm5next_tier::d1k_prefill()?;
        if ids.len() < 964 {
            return Err(format!("{D1K}: {} prefill ids, the clause reads 964", ids.len()).into());
        }
        let batch = prefill_mode(s.model())? == PrefillMode::Batch;
        let (nd, ne) = if batch {
            (KEEP_BRANCH, KEEP_TAIL)
        } else {
            (KEEP_BRANCH_STEPS, KEEP_TAIL_STEPS)
        };
        let (a, d, e) = (&ids[..A], &ids[700..700 + nd], &ids[900..900 + ne]);
        // The branch's end, where its call takes a checkpoint, and a position inside it.
        let end = u32::try_from(512 + nd)?;
        let inside = end - 12;
        let points = |s: &Session<Body>| -> Result<Vec<u32>, GateError> {
            Ok(s.model().body("keep")?.checkpoints().positions())
        };
        let mut ok = true;
        // One take into a slot made for it, then one into a reused slot:
        // the copy alone, and the copy with the slot's pinned allocation.
        let mut take_ms = [0.0f64; 2];
        for ms in &mut take_ms {
            s.reset()?;
            s.step(ids[0], Want::Argmax)?;
            let pos = s.model().pos();
            let (gpu, _, b) = s.model_mut().body_parts("keep")?;
            let t = Instant::now();
            b.checkpoint(gpu, pos)?;
            *ms = t.elapsed().as_secs_f64() * 1e3;
        }
        println!(
            "keep ({feed}): a checkpoint's take {:.2} ms with its slot made, {:.2} ms into a reused slot \
             (runtime values)",
            take_ms[0], take_ms[1]
        );
        let t = Instant::now();
        s.reset()?;
        s.prompt(a, Want::Argmax)?;
        let first = t.elapsed().as_secs_f64();
        s.step(ids[A], Want::Argmax)?;
        s.step(ids[A + 1], Want::Argmax)?;
        let p1 = points(s)?;
        let (k600, k500) = (s.kept(600), s.kept(500));
        let refused = match s.cut(600) {
            Err(SessionError::Refused(t)) => t,
            other => format!("not refused: {other:?}"),
        };
        let first_ok = p1 == [512, A as u32]
            && (k600.at, k600.why.code()) == (512, "checkpoint")
            && (k500.at, k500.why.code()) == (0, "no-checkpoint")
            && refused.contains("checkpoint: the recurrent state copied back at 512");
        println!(
            "keep ({feed}): prompt of {A} ({first:.1} s, runtime value) and 2 steps; points {p1:?} (want \
             [512, {A}]); kept(600) = {k600}; kept(500) = {k500}; cut(600): {refused} {}",
            verdict(first_ok)
        );
        ok &= first_ok;
        s.cut(512)?;
        s.prompt(d, Want::Argmax)?;
        let p2 = points(s)?;
        s.step(ids[A], Want::Argmax)?;
        s.step(ids[A + 1], Want::Argmax)?;
        s.cut(end)?;
        // A step first: the restore runs in the step's refresh, not in a
        // prompt call's first take.
        s.step(e[0], Want::Argmax)?;
        let l_end = row(s.prompt(&e[1..], Want::Logits)?)?;
        let k_in = s.kept(inside);
        s.cut(k_in.at)?;
        let l512 = row(s.prompt(e, Want::Logits)?)?;
        let branch_ok = p2 == [512, end] && k_in.at == 512;
        println!(
            "keep ({feed}): cut to 512, branch of {}: points {p2:?} (want [512, {end}]); \
             kept({inside}) = {k_in} {}",
            d.len(),
            verdict(branch_ok)
        );
        ok &= branch_ok;
        let stats = s.model().body("keep")?.checkpoints().stats();
        // The references, from a reset with no cut. On the steps feed plain
        // steps: no mark, no take. On the batch feed the same calls the
        // branches made, so each token runs in a batch of the size it ran in
        // there — a batch's bits depend on its side of GEMM_FROM — and the
        // calls' takes are the references' too.
        let (f512, f_end) = if batch {
            s.reset()?;
            s.prompt(&a[..512], Want::Argmax)?;
            let f512 = row(s.prompt(e, Want::Logits)?)?;
            s.reset()?;
            s.prompt(&a[..512], Want::Argmax)?;
            s.prompt(d, Want::Argmax)?;
            s.step(e[0], Want::Argmax)?;
            (f512, row(s.prompt(&e[1..], Want::Logits)?)?)
        } else {
            let plain = |s: &mut Session<Body>, ids: &[u32]| -> Result<Vec<f32>, GateError> {
                s.reset()?;
                let m = s.model_mut();
                m.step(ids)?;
                Ok(m.logits()?)
            };
            (
                plain(s, &[&a[..512], e].concat())?,
                plain(s, &[&a[..512], d, e].concat())?,
            )
        };
        let reference = if batch {
            "the same calls from a reset with no cut"
        } else {
            "plain steps of the same ids from a reset"
        };
        s.reset()?;
        let t512 = row(s.prompt(&[&a[..512], e].concat(), Want::Logits)?)?;
        let read_only = same_bits(&t512, &f512);
        println!(
            "keep ({feed}): a prompt call's takes leave the logits of {}, bit for bit: \
             {read_only} {}",
            if batch {
                "a call of 512 then one of the tail"
            } else {
                "plain steps"
            },
            verdict(read_only)
        );
        ok &= read_only;
        let bits = same_bits(&l_end, &f_end) && same_bits(&l512, &f512);
        let c = s.model().body("keep")?.checkpoints();
        println!(
            "keep ({feed}): restored at {end} and at 512, a tail of {} each, against {reference}: \
             logits bit for bit {bits} (argmax {} / {} and {} / {}); {} \
             taken, {} restored, {} dropped, {} evicted before the references; {} slots made of \
             {}, {} bytes a checkpoint {}",
            e.len(),
            argmax(&l_end),
            argmax(&f_end),
            argmax(&l512),
            argmax(&f512),
            stats.taken,
            stats.restored,
            stats.dropped,
            stats.evicted,
            c.slots(),
            c.capacity(),
            c.bytes(),
            verdict(bits)
        );
        ok &= bits;
        // The load's sequence holds the points one prompt call over its
        // context takes, the multiples of the spacing below it and its end,
        // and the previous call's end.
        // PIN(2026-10-11): one more than the whole call's points, so a second
        // call keeps the first call's end, the point clause (kp) restores.
        let want = CTX.div_ceil(CHECKPOINT_EVERY as usize) + 1;
        let held = c.capacity() == want;
        println!(
            "keep ({feed}): the load's sequence holds {} checkpoints at {CTX} positions (want \
             {want}, the points one prompt call over them takes and the call before's end) {}",
            c.capacity(),
            verdict(held)
        );
        ok &= held;
        Ok(ok)
    }

    // ------------------------------------------------- (slots) resident slots

    /// The resident slots' load: a slot's context, and the slots its plan
    /// counts — the harness's streams, one a slot.
    const SLOT_CTX: usize = 256;
    const SLOTS: usize = slots_gate::STREAMS;

    /// The gate placement's machine of a load of `slots` sequences at
    /// [`SLOT_CTX`] positions, their checkpoints reserved at the body's
    /// budget for it.
    fn slot_machine(inputs: &PlanInputs, slots: usize) -> Result<Machine, GateError> {
        let mut machine = crate::gate_card::plan_gate(inputs.model.layers);
        reserve_checkpoints(
            &mut machine,
            Seqs::priced(slots, checkpoint_price(inputs)?),
            u64::try_from(SLOT_CTX)?,
        )?;
        Ok(machine)
    }
    /// The drafted passes each slot runs after its prompt's step, and (s3)'s
    /// after the resume.
    const SLOT_PASSES: usize = 8;
    const SLOT_RESUMED: usize = 6;
    /// The rows a verify runs: the target's next token and the proposal.
    const PAIR: usize = <Body as MtpBody>::VERIFY_ROWS;

    /// What one slot's drafted run left at a point: its ids from the
    /// prompt's step on, each pass's proposal and kept rows, and the logits
    /// of its last step.
    #[derive(Clone)]
    struct SlotRun {
        ids: Vec<u32>,
        passes: Vec<(bool, usize)>,
        logits: Vec<f32>,
    }

    impl SlotRun {
        fn same(&self, other: &SlotRun) -> bool {
            self.ids == other.ids
                && self.passes == other.passes
                && same_bits(&self.logits, &other.logits)
        }

        fn last(&self) -> Result<u32, GateError> {
            Ok(*self.ids.last().ok_or("a slot run with no id")?)
        }
    }

    /// The window a drafted slot run drives, `PAIR` rows a verify.
    type Spec = runtime::Speculative<MtpDraft<Body>, PAIR>;

    /// The (slots) body for the slot harness ([`slots_gate`]): the NextN load
    /// at [`SLOT_CTX`] positions on the gate placement, its plan counting the
    /// slots it serves (`PlanInputs::plan_nextn_slots`), stream `i`'s prompt
    /// `prompts[i]` fed as the server feeds it ([`server_start`]); and the
    /// inputs it is planned from.
    struct GlmSlots<'a> {
        levers: &'a bloomery_levers::Levers,
        inputs: PlanInputs,
        nextn: NextnInputs,
        prompts: [&'a [u32]; SLOTS],
    }

    impl GlmSlots<'_> {
        /// The plan of `slots` sequences on `machine` the load runs by.
        fn plan<'p>(
            &'p self,
            machine: &'p Machine,
            slots: usize,
        ) -> Result<NextnPlan<'p>, GateError> {
            let place = glm5next_tier::plan_levers(self.levers, 0)?;
            let ctx = u64::try_from(SLOT_CTX)?;
            Ok(self
                .inputs
                .plan_nextn_slots(machine, ctx, &place, &self.nextn, slots)?)
        }

        /// One sequence's card bytes as the plan's descriptor counts them
        /// (`PlanInputs::seq_terms`, `SeqTerms::bytes` of one).
        fn seq_terms_one(&self) -> Result<u64, GateError> {
            let kv = self.inputs.kv.with_lanes(KdaLanes::Two);
            let terms = self.inputs.seq_terms(&kv, Some(&self.nextn));
            Ok(terms.bytes(u64::try_from(SLOT_CTX)?, 1))
        }
    }

    impl SlotsAdapter for GlmSlots<'_> {
        type Body = Body;

        const STEPS: usize = 12;
        const TAIL: usize = 6;

        fn open(&self, slots: usize) -> Result<Glm5nextModel, GateError> {
            let file = glm5next_tier::open()?;
            let machine = slot_machine(&self.inputs, slots)?;
            let np = self.plan(&machine, slots)?;
            let t = Instant::now();
            let mut m = Body::open_placed_nextn_slots(
                file,
                &np,
                &self.inputs,
                &self.nextn,
                0,
                self.levers.host(),
                Residency::Off,
                slots,
            )?;
            set_prefill(&mut m, PrefillMode::Batch)?;
            println!(
                "slots load resident_bytes={} ctx={SLOT_CTX} slots={slots} in {:.1} s (runtime \
                 value)",
                m.resident_bytes(),
                t.elapsed().as_secs_f64()
            );
            Ok(m)
        }

        /// The reset: it zeroes every store whole and the lane word, so the
        /// stores [`SlotsAdapter::state_hash`] reads hold no other stream's
        /// rows past the position.
        fn rewind(&self, m: &mut Glm5nextModel) -> Result<(), GateError> {
            Ok(m.reset()?)
        }

        fn prompt(&self, m: &mut Glm5nextModel, stream: usize) -> Result<u32, GateError> {
            let p = self
                .prompts
                .get(stream)
                .ok_or_else(|| format!("(slots) runs streams 0 and 1, not {stream}"))?;
            server_start(m, p)
        }

        /// Every trunk layer's stores digested ([`store_digests`]: a KDA
        /// layer's committed lane and its conv ring, a latent layer's rows
        /// and pools, every row of them).
        fn state_hash(&self, m: &mut Glm5nextModel) -> Result<u64, GateError> {
            stores_hash(m)
        }

        /// The stores (`Body::store_bytes`, the allocations the load holds to
        /// its plan), the lane word (one device word), each row's final
        /// streams and the verify's row-0 copy (`(lanes + 1) · streams ·
        /// n_embd` f32), and the next-token layer's store ([`SLOT_CTX`]
        /// latent and index rows and the pools over them in f16, at
        /// `bloomery_gpu::latent`'s widths).
        fn seq_bytes_derived(&self, m: &Glm5nextModel) -> Result<Derived, GateError> {
            let body = m.body("slots")?;
            let stores = body.store_bytes();
            let hp = &self.inputs.hp;
            let rows = (body.lanes().count() + 1) * hp.hc.streams * hp.n_embd * 4;
            let layer = (SLOT_CTX * (LATENT + INDEX_ROW) + pools_for(SLOT_CTX) * INDEX_HEAD) * 2;
            Ok(Derived {
                bytes: stores + 4 + rows + layer,
                terms: format!(
                    "store_bytes {stores} + the lane word 4 + the rows' final streams and the \
                     row-0 copy {rows} + the next-token layer's store {layer}"
                ),
            })
        }

        fn seq_terms_bytes(&self, _m: &Glm5nextModel) -> Result<Option<usize>, GateError> {
            Ok(Some(usize::try_from(self.seq_terms_one()?)?))
        }

        /// H5's planter ([`SlotsAdapter::plant_refusal`]): the tier through
        /// the body's own mut path.
        fn plant_refusal(&self, m: &mut Glm5nextModel) -> Result<bool, GateError> {
            m.body_parts("gate_glm5next_e2e slots")?
                .2
                .hybrid_mut()
                .plant_refusal("a planted refusal (the slots harness's seam)");
            Ok(true)
        }

        /// H5's round of several slots: the way a NextN load serves them,
        /// one pass of each slot's verify rows ([`GpuModel::verify_slots`];
        /// a kept pass of several slots is refused there, (g5)) — its last
        /// id and the same id as the drafted token, each row's next token
        /// back. H5 plants a failure in every round, so none reaches a
        /// commit.
        fn step_all(&self, m: &mut Glm5nextModel, last: &[u32]) -> Result<Vec<u32>, GpuError> {
            let pairs: Vec<[u32; PAIR]> = last.iter().map(|&t| [t; PAIR]).collect();
            let rows: Vec<(usize, &[u32])> = pairs.iter().map(|t| &t[..]).enumerate().collect();
            Ok(m.verify_slots(&rows)?.ids)
        }

        /// H5's window: the tier's own refusal, read through the body's
        /// tier.
        fn tier_poisoned(&self, m: &mut Glm5nextModel) -> Result<bool, GateError> {
            Ok(m.body_parts("gate_glm5next_e2e slots")?
                .2
                .hybrid()
                .refuse_if_poisoned("slots H5")
                .is_err())
        }
    }

    /// The prompt as the server feeds it: every id but the last in one call
    /// by the load's feed ([`feed`]), then the last one step; the step's
    /// argmax.
    fn server_start(m: &mut Glm5nextModel, p: &[u32]) -> Result<u32, GateError> {
        let (&last, head) = p.split_last().ok_or("an empty prompt")?;
        feed(m, head)?;
        Ok(m.step(&[last])?)
    }

    /// (sp) the plan's count (module header): a slot past it refused by name,
    /// and the plan of [`SLOTS`] counting one sequence's bytes past the plan
    /// of one for each slot past the first. Moves no slot.
    fn slots_plan(a: &GlmSlots<'_>, m: &mut Glm5nextModel) -> Result<bool, GateError> {
        let past = m.add_slots(SLOTS + 1);
        let named = matches!(&past, Err(e) if e.to_string().contains(&format!(
            "of a load whose plan counted {SLOTS} resident sequences"
        )));
        let counted = |n: usize| -> Result<u64, GateError> {
            let machine = slot_machine(&a.inputs, n)?;
            let np = a.plan(&machine, n)?;
            Ok(np.plan.cards[0].kv_bytes + np.nextn.cards[0].kv_bytes)
        };
        let grown = counted(SLOTS)? - counted(1)?;
        let one = a.seq_terms_one()?;
        let counts = grown == one * u64::try_from(SLOTS - 1)?;
        println!(
            "slots (sp) plan: add_slots({}) on a plan of {SLOTS} -> {}; the plan of {SLOTS} counts \
             {grown} B past the plan of one (its stage card's KV term and the layer's store), one \
             sequence {one} B a slot past the first {}",
            SLOTS + 1,
            match &past {
                Ok(()) => "accepted".to_string(),
                Err(e) => e.to_string(),
            },
            verdict(named && counts)
        );
        Ok(named && counts)
    }

    /// (sc) after the interleave (module header): slot 1 cut back to its
    /// prompt call's checkpoint, slot 0 selected and stepped on its solo
    /// run's continuation ([`Interleaved::continues`]) before slot 1 takes
    /// the step that copies the cut back, then slot 1 stepped again to where
    /// it stood: its last id, position and state hash as before the cut.
    fn slots_cut(
        s: &mut Interleaved<'_, GlmSlots<'_>>,
        a: &GlmSlots<'_>,
    ) -> Result<bool, GateError> {
        let b = a.prompts[1];
        let (&b_last, _) = b.split_last().ok_or("an empty prompt")?;
        let last = s.last(1)?;
        let m = s.model();
        m.select_slot(1)?;
        let (pos, hash) = (m.pos(), a.state_hash(m)?);
        let at = u32::try_from(b.len() - 1)?;
        let kept = m.body("slots")?.kept(at, pos);
        m.rollback(at)?;
        let on = s.continues(0)?;
        let m = s.model();
        m.select_slot(1)?;
        let mut id = m.step(&[b_last])?;
        while m.pos() < pos {
            id = m.step(&[id])?;
        }
        let again = (id, m.pos(), a.state_hash(m)?) == (last, pos, hash);
        let pass = kept.at == at && on && again;
        println!(
            "slots (sc) cut: slot 1 at {pos} cut to {at} (kept({at}) = {kept}), slot 0's next {} \
             ids its solo run's {on}; slot 1 stepped again to {}: last id {id} (before {last}), \
             stores as before the cut {again} {}",
            GlmSlots::TAIL,
            m.pos(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Make `slot` live with its draft's side: the live slot's parked into
    /// `parked`, the target's put back — the seat's table, by hand.
    fn select_drafted(
        s: &mut Session<Body>,
        spec: &mut Spec,
        parked: &mut [Parked<GlmArena>],
        slot: usize,
    ) -> Result<(), GateError> {
        let was = s.selected();
        if was == slot {
            return Ok(());
        }
        let live = spec.draft().park();
        s.select_slot(slot)?;
        let back = parked
            .get(slot)
            .ok_or("a slot past the draft table")?
            .clone();
        *parked.get_mut(was).ok_or("a slot past the draft table")? = live;
        spec.draft_mut().unpark(&back);
        Ok(())
    }

    /// The live slot and its draft from empty.
    fn reset_drafted(s: &mut Session<Body>, spec: &mut Spec) -> Result<(), GateError> {
        s.reset()?;
        spec.draft_mut().restart();
        Ok(())
    }

    /// One step of `last` under the draft, as the seat steps
    /// (`DraftedSeat::step`): the draft's waiting rows walked, the step, the
    /// step told to the draft; its argmax, and its logits when asked.
    fn drafted_step(
        s: &mut Session<Body>,
        spec: &mut Spec,
        last: u32,
        logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), GateError> {
        spec.draft_mut().before_step(s, last)?;
        let next = s.step(last, Want::Argmax)?.argmax();
        let row = if logits {
            Some(s.model().logits()?)
        } else {
            None
        };
        runtime::Draft::stepped(spec.draft_mut(), s, last, next)?;
        Ok((next, row))
    }

    /// The prompt as the server feeds it under the draft: every id but the
    /// last through the draft's prompt call, then the last one step.
    fn drafted_start(
        s: &mut Session<Body>,
        spec: &mut Spec,
        p: &[u32],
    ) -> Result<SlotRun, GateError> {
        let (&last, head) = p.split_last().ok_or("an empty prompt")?;
        runtime::Advance::prompt(spec, s, head)?;
        let (first, _) = drafted_step(s, spec, last, false)?;
        Ok(SlotRun {
            ids: vec![first],
            passes: Vec::new(),
            logits: Vec::new(),
        })
    }

    /// `n` drafted passes from `r`'s last id, then one step that reads its
    /// logits.
    fn drafted_passes(
        s: &mut Session<Body>,
        spec: &mut Spec,
        r: &mut SlotRun,
        n: usize,
    ) -> Result<(), GateError> {
        let mut out = Vec::new();
        for _ in 0..n {
            out.clear();
            let c = runtime::Advance::pass(spec, s, r.last()?, &mut out)?;
            r.passes.push((c.proposed, c.kept));
            r.ids.extend_from_slice(&out);
        }
        let (next, row) = drafted_step(s, spec, r.last()?, true)?;
        r.ids.push(next);
        r.logits = row.ok_or("a step that read no logits")?;
        Ok(())
    }

    /// `p`'s drafted run on `slot` from a reset: [`SLOT_PASSES`] passes and a
    /// step, then [`SLOT_RESUMED`] passes and a step.
    fn drafted_solo(
        s: &mut Session<Body>,
        spec: &mut Spec,
        parked: &mut [Parked<GlmArena>],
        slot: usize,
        p: &[u32],
    ) -> Result<[SlotRun; 2], GateError> {
        select_drafted(s, spec, parked, slot)?;
        reset_drafted(s, spec)?;
        let mut r = drafted_start(s, spec, p)?;
        drafted_passes(s, spec, &mut r, SLOT_PASSES)?;
        let at = r.clone();
        drafted_passes(s, spec, &mut r, SLOT_RESUMED)?;
        Ok([at, r])
    }

    /// (sd) drafted: `a` on slot 0 and `b` on slot 1 under the draft, a
    /// select between every pass, each slot's ids, passes and last logits
    /// its solo run's; both slots' runs, for (s3).
    fn slots_drafted(
        s: &mut Session<Body>,
        spec: &mut Spec,
        parked: &mut [Parked<GlmArena>],
        (a, b): (&[u32], &[u32]),
        (solo_a, solo_b): (&SlotRun, &SlotRun),
    ) -> Result<(bool, [SlotRun; 2]), GateError> {
        for slot in [1, 0] {
            select_drafted(s, spec, parked, slot)?;
            reset_drafted(s, spec)?;
        }
        let mut ra = drafted_start(s, spec, a)?;
        select_drafted(s, spec, parked, 1)?;
        let mut rb = drafted_start(s, spec, b)?;
        let mut out = Vec::new();
        for _ in 0..SLOT_PASSES {
            for (slot, r) in [(0, &mut ra), (1, &mut rb)] {
                select_drafted(s, spec, parked, slot)?;
                out.clear();
                let c = runtime::Advance::pass(spec, s, r.last()?, &mut out)?;
                r.passes.push((c.proposed, c.kept));
                r.ids.extend_from_slice(&out);
            }
        }
        for (slot, r) in [(0, &mut ra), (1, &mut rb)] {
            select_drafted(s, spec, parked, slot)?;
            drafted_passes(s, spec, r, 0)?;
        }
        let (a_ok, b_ok) = (ra.same(solo_a), rb.same(solo_b));
        let accepts = |r: &SlotRun| r.passes.iter().filter(|&&(p, k)| p && k == PAIR).count();
        println!(
            "slots (sd) drafted: {SLOT_PASSES} passes a slot, a select between every one: slot 0 \
             ids {:?} passes {:?} (solo {:?} {:?}) logits bit for bit {a_ok}; slot 1 ids {:?} \
             passes {:?} (solo {:?} {:?}) bit for bit {b_ok}; accepted windows {} and {} {}",
            ra.ids,
            ra.passes,
            solo_a.ids,
            solo_a.passes,
            rb.ids,
            rb.passes,
            solo_b.ids,
            solo_b.passes,
            accepts(&ra),
            accepts(&rb),
            verdict(a_ok && b_ok)
        );
        Ok((a_ok && b_ok, [ra, rb]))
    }

    /// (s3) after (sd) drafted: slot 1's state saved with its draft's side
    /// (`seq_save`), the slot reset and run on `c`, then put back
    /// (`seq_resume`) and run on, slot 0 running on between: both slots'
    /// continuations their solo runs'.
    fn slots_resume(
        s: &mut Session<Body>,
        spec: &mut Spec,
        parked: &mut [Parked<GlmArena>],
        c: &[u32],
        [mut ra, mut rb]: [SlotRun; 2],
        (solo_a, solo_b): (&SlotRun, &SlotRun),
    ) -> Result<bool, GateError> {
        select_drafted(s, spec, parked, 1)?;
        let state = seq_save(s.model_mut())?;
        let side = spec.draft().park();
        reset_drafted(s, spec)?;
        let mut rc = drafted_start(s, spec, c)?;
        drafted_passes(s, spec, &mut rc, 2)?;
        select_drafted(s, spec, parked, 0)?;
        drafted_passes(s, spec, &mut ra, SLOT_RESUMED)?;
        select_drafted(s, spec, parked, 1)?;
        reset_drafted(s, spec)?;
        seq_resume(s.model_mut(), &state)?;
        spec.draft_mut().unpark(&side);
        drafted_passes(s, spec, &mut rb, SLOT_RESUMED)?;
        let (a_on, b_back) = (ra.same(solo_a), rb.same(solo_b));
        println!(
            "slots (s3) park/resume: slot 1's state of {} positions saved ({} host bytes) with its \
             draft's side, the slot run on {} other ids and put back, then {SLOT_RESUMED} passes: \
             ids {:?} passes {:?} (solo {:?} {:?}) logits bit for bit {b_back}; slot 0 on \
             between, bit for bit its solo run's {a_on} {}",
            state.positions(),
            state.bytes(),
            c.len(),
            rb.ids,
            rb.passes,
            solo_b.ids,
            solo_b.passes,
            verdict(b_back && a_on)
        );
        Ok(b_back && a_on)
    }

    /// One store's layer, name and values as bits ([`kp_rows`]).
    type KpRow = (usize, &'static str, Vec<u32>);
    type KpSteps = (Vec<u32>, Vec<Vec<u32>>);

    /// Steps (kp) takes after the prompt's rest, each reading its logits.
    const KP_STEPS: usize = 4;

    /// (kp) after (s3) (module header): `a` prompted in two calls, so a
    /// point stands at the first call's end `k`; its state saved, then put
    /// back two ways, each followed by `a`'s rest and [`KP_STEPS`] steps:
    /// whole and cut to `k` (`seq_resume`, `rollback`), and as the prefix
    /// alone asked past `k` (`seq_resume_prefix`), which only the first `k`
    /// positions' rows reach the card for. Both ways' ids and logits are the
    /// unbroken run's, bit for bit.
    fn slots_prefix(s: &mut Session<Body>, a: &[u32]) -> Result<bool, GateError> {
        let (&last, rest) = a.split_last().ok_or("an empty prompt")?;
        let k = rest.len() / 2;
        let ask = u32::try_from(k + 3)?;
        s.reset()?;
        s.prompt(&rest[..k], Want::Argmax)?;
        s.prompt(&rest[k..], Want::Argmax)?;
        let state = seq_save(s.model_mut())?;
        let at = u32::try_from(k)?;
        let points = state.points();
        let unbroken = kp_steps(s, last)?;
        // The stores are read after the rest's call: each way's cut has been
        // applied by then, so every store (a KDA layer's state and ring
        // included) stands where the unbroken run's does.
        let landed = |s: &mut Session<Body>| -> Result<(Vec<KpRow>, KpSteps), GateError> {
            s.prompt(&rest[k..], Want::Argmax)?;
            let rows = kp_rows(s, k + 1)?;
            Ok((rows, kp_steps(s, last)?))
        };
        s.reset()?;
        seq_resume(s.model_mut(), &state)?;
        s.model_mut().rollback(at)?;
        let whole_pos = s.model().pos();
        let (whole_rows, whole_steps) = landed(s)?;
        let whole = (whole_pos, whole_steps);
        s.reset()?;
        let put = seq_resume_prefix(s.model_mut(), &state, ask)?;
        let prefix_pos = s.model().pos();
        let (prefix_rows, prefix_steps) = landed(s)?;
        let prefix = (prefix_pos, prefix_steps);
        let stores = whole_rows == prefix_rows;
        let same = |x: &(u32, KpSteps)| x.1 == unbroken;
        let pass = points == [at]
            && state.keep_point(ask) == at
            && put == at
            && whole.0 == at
            && prefix.0 == at
            && same(&whole)
            && same(&prefix)
            && stores;
        println!(
            "slots (kp) prefix restore: a state of {} positions with its point at {points:?}, asked \
             {ask}: the prefix restore put back {put} (kept {}), the model at {} (whole and cut: {}); \
             the rest prompted and {KP_STEPS} steps, ids {:?}: logits bit for bit the unbroken \
             run's, whole and cut {}, prefix {}; every store after the rest's call (latent, index and pool \
             rows of the first {} positions, KDA state and ring) bit for bit both ways {stores} {}",
            state.positions(),
            state.keep_point(ask),
            prefix.0,
            whole.0,
            unbroken.0,
            same(&whole),
            same(&prefix),
            k + 1,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Every store as bits ([`store_rows`]): a KDA layer's state and ring
    /// whole, a latent layer's latent and index rows and pool keys of the
    /// first `live` positions.
    fn kp_rows(s: &mut Session<Body>, live: usize) -> Result<Vec<KpRow>, GateError> {
        Ok(store_rows(s.model_mut(), live)?
            .into_iter()
            .map(|r| {
                (
                    r.layer,
                    r.what,
                    r.values.iter().map(|v| v.to_bits()).collect(),
                )
            })
            .collect())
    }

    /// [`KP_STEPS`] steps from `last`, each greedy: the ids and every step's
    /// logits as bits.
    fn kp_steps(s: &mut Session<Body>, last: u32) -> Result<KpSteps, GateError> {
        let (mut ids, mut rows) = (Vec::new(), Vec::new());
        let mut feed = last;
        for _ in 0..KP_STEPS {
            feed = s.step(feed, Want::Argmax)?.argmax();
            ids.push(feed);
            rows.push(s.model().logits()?.iter().map(|v| v.to_bits()).collect());
        }
        Ok((ids, rows))
    }

    /// The (slots) clauses (the module header): the harness's contracts and
    /// the body's own between them on one load, then (sd) and (s3) on a load
    /// of their own.
    fn slots(levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let prefill = slot_prefill()?;
        // Three prompts of distinct ids and lengths: (sc)'s cut restores
        // slot 1's prompt call's checkpoint, which a ledger the slots shared
        // would hold slot 0's in place of.
        let (a, b, c) = slot_prompts(&prefill);
        let file = glm5next_tier::open()?;
        let inputs = PlanInputs::read(&file)?;
        let nextn = NextnInputs::read(&inputs)?;
        drop(file);
        let body = GlmSlots {
            levers,
            inputs,
            nextn,
            prompts: [a, b],
        };
        let t = Instant::now();
        tier::sc("(slots) harness open: H1 interleave, H3 bytes, H6 refusals, H7 captures")?;
        let mut s = slots_gate::interleave(&body)?;
        elapsed("(slots) harness open (H1, H3, H6, H7)", &t);
        let mut ok = clause_timed("slots", "(sp) plan", || slots_plan(&body, s.model()));
        ok &= clause_timed("slots", "(sc) cut", || slots_cut(&mut s, &body));
        ok &= clause_timed("slots", "(g5) on the NextN load", || g5_nextn(s.model()));
        let t = Instant::now();
        tier::sc("(slots) harness finish: H4 reset, H5 refusals")?;
        let (finished, model, one_slot) = s.finish_keep();
        ok &= finished;
        elapsed("(slots) harness finish (H4, H5)", &t);
        // (sd) and (s3) drive the MTP draft through a session, which owns its
        // model: the harness's, handed over whole. Their error is their FAIL,
        // so a harness that left the model unusable still reaches H5's
        // one-slot case and the stagger.
        let mut s = Session::from_model(model, u32::try_from(SLOT_CTX)?);
        ok &= clause(
            "slots",
            "(sd) and (s3) on the harness's load",
            drafted_clauses(&mut s, (a, b, c)),
        );
        // H5's one-slot case opens a load of its own, and so do the stagger's:
        // each takes the card with the one before it dropped.
        let t = Instant::now();
        ok &= one_slot.run(s.into_model());
        elapsed("(slots) H5 one-slot", &t);
        let t = Instant::now();
        ok &= stagger(levers, &body.inputs, (a, b))?;
        elapsed("arm stagger", &t);
        Ok(ok)
    }

    /// (sd) and (s3) on `s`, which holds the harness's model after its H4 and
    /// H5: slot 0 selected as a load leaves it, every slot reset before its
    /// first step in them, the draft opened over the model and each slot's
    /// side of it parked fresh.
    fn drafted_clauses(
        s: &mut Session<Body>,
        (a, b, c): (&[u32], &[u32], &[u32]),
    ) -> Result<bool, GateError> {
        s.select_slot(0)?;
        s.model_mut().set_mode(StepMode::Graph);
        s.add_slots(SLOTS)?;
        let draft = open_draft(s.model(), PrefillMode::Batch, StepMode::Eager)?;
        let mut spec = s.with_draft::<MtpDraft<Body>, PAIR>(draft, &mut Quiet)?;
        let mut parked = vec![spec.draft().park(); SLOTS];
        let t = Instant::now();
        let solo_a = drafted_solo(s, &mut spec, &mut parked, 0, a)?;
        let solo_b = drafted_solo(s, &mut spec, &mut parked, 0, b)?;
        let solo_passes = || solo_a[1].passes.iter().chain(&solo_b[1].passes);
        // The runs' coverage is the file's draft: the NextN layer of a fixture is random, whose
        // proposals the target refuses, so the coverage premise is the real tier's.
        let proposed = solo_passes().any(|&(p, k)| p && k == PAIR)
            && solo_passes().any(|&(p, k)| p && k < PAIR);
        let held = tier::premise(
            "(sd) the solo drafted runs accept and reject a proposal",
            Tag::FileBound,
            proposed,
        )?;
        println!(
            "slots: the solo drafted runs accept and reject a proposal: {proposed} {}",
            verdict(held)
        );
        let mut ok = held;
        elapsed("(sd) solo runs", &t);
        let solos = (&solo_a[0], &solo_b[0]);
        let t = Instant::now();
        tier::sc("(sd) drafted: two slots under the draft, each its solo run")?;
        let sd = slots_drafted(s, &mut spec, &mut parked, (a, b), solos);
        elapsed("(sd) drafted", &t);
        match sd {
            Ok((sd, runs)) => {
                ok &= sd;
                ok &= clause_timed("slots", "(s3) park/resume", || {
                    slots_resume(s, &mut spec, &mut parked, c, runs, (&solo_a[1], &solo_b[1]))
                });
            }
            Err(e) => {
                ok &= clause("slots", "(sd) drafted", Err(e));
                ok &= clause(
                    "slots",
                    "(s3) park/resume",
                    Err("(sd) drafted ended first".into()),
                );
            }
        }
        ok &= clause_timed("slots", "(kp) prefix restore", || slots_prefix(s, a));
        // Last: (sdm) sets the load for media and sets it back.
        ok &= clause_timed("slots", "(sdm) drafted media", || {
            slots_media(s, &mut spec, &mut parked, (a, c))
        });
        Ok(ok)
    }

    // ------------------------------------------ (sdm) drafted media

    /// (sdm)'s prompt on the NextN load ([`SLOT_CTX`] positions, so one batch a call: the batch is
    /// at most `T_MAX` positions and the load's checkpoint spacing is past the context, hence one
    /// sink unit): a text head of two chunks, one span of one chunk of image-token positions, a
    /// text tail. The span starts on a chunk boundary, so the head's chunks are the text call's
    /// chunks and its rows stay the text call's bit for bit.
    const SDM_HEAD: usize = 2 * CHUNK;
    const SDM_SPAN: usize = CHUNK;
    const SDM_TAIL: usize = 9;
    /// The drafted passes (sdm-c) compares with the plain run.
    const SDM_PASSES: usize = 16;
    const _: () = assert!(SDM_HEAD + SDM_SPAN + SDM_TAIL + 1 < SLOT_CTX);

    /// The draft's store after a prompt call: the positions it holds and its latent and index
    /// rows of them.
    type Store = (usize, Vec<u16>, Vec<u16>);

    fn sdm_store(s: &mut Session<Body>) -> Result<Store, GateError> {
        let m = s.model_mut();
        let held = m
            .body("sdm")?
            .nextn()
            .ok_or("the drafted slots' load holds no NextN layer")?
            .held();
        let (lat, idx) = nextn_store(m, held)?;
        Ok((held, lat, idx))
    }

    /// The positions below `n` whose store row (latent or index) differs between two stores.
    fn differing_rows(a: &Store, b: &Store, n: usize) -> Vec<usize> {
        let row = |s: &Store, q: usize| {
            (
                s.1[q * LATENT..(q + 1) * LATENT].to_vec(),
                s.2[q * INDEX_ROW..(q + 1) * INDEX_ROW].to_vec(),
            )
        };
        (0..n).filter(|&q| row(a, q) != row(b, q)).collect()
    }

    /// The two seeds of the span's rows: the first is the clauses' own, the second the other run
    /// of (sdm-b)'s continuing call.
    const SDM_SEEDS: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xD1B5_4A32_D192_ED03];

    /// `n` bf16 values of the xorshift64 stream of `seed`: uniform in ±0.05 (an embedding row's
    /// magnitude), the f32 truncated to bf16. They are not any token's embedding row, so a draft
    /// that read the span's rows instead of the image token's differs from a draft that does not,
    /// and two seeds are two spans a draft that reads them tells apart.
    fn sdm_rows(seed: u64, n: usize) -> Vec<u16> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 40) as f32 / (1u64 << 24) as f32;
                (((u - 0.5) * 0.1).to_bits() >> 16) as u16
            })
            .collect()
    }

    /// A drafted run past a prompt call that returned `first`: the draft told, then
    /// [`SDM_PASSES`] passes; the ids from `first` on, the windows that proposed and those among
    /// them that kept both rows.
    fn sdm_passes(
        s: &mut Session<Body>,
        spec: &mut Spec,
        ids: &[u32],
        first: u32,
    ) -> Result<(Vec<u32>, usize, usize), GateError> {
        runtime::Draft::begin(spec.draft_mut(), s, ids, first)?;
        let mut run = vec![first];
        let (mut proposed, mut accepted) = (0, 0);
        let mut out = Vec::new();
        for _ in 0..SDM_PASSES {
            out.clear();
            let last = *run.last().ok_or("a run with no id")?;
            let c = runtime::Advance::pass(spec, s, last, &mut out)?;
            proposed += usize::from(c.proposed);
            accepted += usize::from(c.proposed && c.kept == PAIR);
            run.extend_from_slice(&out);
        }
        Ok((run, proposed, accepted))
    }

    /// (sdm) drafted media: a prompt that holds an image, under the MTP draft, on slot 0 of the
    /// NextN harness load set for media (`set_prefill_media`, set back after).
    /// The ids are a head of [`SDM_HEAD`] text ids, [`SDM_SPAN`] image-token positions and a tail
    /// of [`SDM_TAIL`]; the span's rows are [`sdm_rows`]. The text call is the same ids with no
    /// span. The draft's row at position `q` pairs the token at `q` with the target's hidden row
    /// at `q - 1`, and at a span's positions it reads the span's row (feed B, the reference's:
    /// llama.cpp's MTP draft adds the target's vision row at an image position) in place of the
    /// image token's embedding, so a position whose paired hidden row is a span position or
    /// later (`q > SDM_HEAD`) differs from the text call's, the rows below `SDM_HEAD` are the
    /// text call's bit for bit, and the row at `SDM_HEAD` (the first span position: the span's
    /// row against the image token's embedding, beside the last head row's hidden row) differs
    /// from it too. The call walks the draft over one unit (this load's whole call): position 0
    /// with a zero hidden row, then every position after it, so the store holds every position
    /// of the call (the last hidden row waits for the generation's first token), and a call from
    /// position 0 records no join.
    /// - (sdm-a) the rows below `SDM_HEAD` equal, every row from `SDM_HEAD` on differing, no
    ///   skipped join, the whole call's store held;
    /// - (sdm-b) a media call that continues a held sequence (a multi-turn chat whose later turn
    ///   holds the image): the head as a drafted text call, then the drafted media call of the
    ///   rest from `SDM_HEAD`, which joins the draft with the one row the head call left waiting
    ///   and no skip, holds every position but the last, and gives the plain run's ids; run
    ///   again with another seed of the span's rows, the store row at `SDM_HEAD` (the join's
    ///   walk of the span's first row) differs between the two and every row below it is equal;
    /// - (sdm-c) the drafted greedy ids equal a plain run's (the session's media call, then
    ///   steps), a proposal accepted and a proposal rejected among the windows; the acceptance of
    ///   the media run and of the text run print.
    fn slots_media(
        s: &mut Session<Body>,
        spec: &mut Spec,
        parked: &mut [Parked<GlmArena>],
        (a, c): (&[u32], &[u32]),
    ) -> Result<bool, GateError> {
        let head = a
            .get(..SDM_HEAD)
            .ok_or("(sdm): the head is past the first prompt")?;
        let tail = a
            .get(SDM_HEAD..SDM_HEAD + SDM_TAIL)
            .ok_or("(sdm): the tail is past the first prompt")?;
        let image = *c
            .iter()
            .find(|id| !head.contains(id) && !tail.contains(id))
            .ok_or("(sdm): no image token distinct from the head and tail ids")?;
        let ids: Vec<u32> = head
            .iter()
            .copied()
            .chain([image; SDM_SPAN])
            .chain(tail.iter().copied())
            .collect();
        let width = s.model().body("sdm")?.nextn_hidden_width() * SDM_SPAN;
        let (rows, other) = (sdm_rows(SDM_SEEDS[0], width), sdm_rows(SDM_SEEDS[1], width));
        let spans = [MediaSpan {
            at: SDM_HEAD..SDM_HEAD + SDM_SPAN,
            rows: &rows,
        }];
        select_drafted(s, spec, parked, 0)?;
        set_prefill_media(s.model_mut(), Some(image))?;
        let run = sdm_clauses(s, spec, &ids, &spans, &other);
        let off = set_prefill_media(s.model_mut(), None);
        let ok = run?;
        off?;
        Ok(ok)
    }

    /// What a continuing drafted call leaves ([`sdm_continue`]).
    struct Continued {
        /// The join of the head's text call, and of the media call of the rest.
        joined_h: Option<app::mtp::Join>,
        joined_k: Option<app::mtp::Join>,
        /// The draft's store after the media call.
        store: Store,
        /// The media call's argmax.
        first: u32,
    }

    /// A continuing drafted call: `head` as a drafted text call from a reset, then the drafted
    /// media call of the rest `ids` from where it stopped, `spans` placed in that call.
    fn sdm_continue(
        s: &mut Session<Body>,
        spec: &mut Spec,
        head: &[u32],
        ids: &[u32],
        spans: &[MediaSpan<'_>],
    ) -> Result<Continued, GateError> {
        reset_drafted(s, spec)?;
        runtime::Draft::prompt(spec.draft_mut(), s, head)?;
        let joined_h = spec.draft_mut().take_joined();
        let first = prompt_media(spec.draft_mut(), s, ids, spans)?;
        let store = sdm_store(s)?;
        let joined_k = spec.draft_mut().take_joined();
        Ok(Continued {
            joined_h,
            joined_k,
            store,
            first,
        })
    }

    /// [`slots_media`]'s runs on a load set for media; `other` is the second seed's rows of the
    /// span ([`SDM_SEEDS`]).
    fn sdm_clauses(
        s: &mut Session<Body>,
        spec: &mut Spec,
        ids: &[u32],
        spans: &[MediaSpan<'_>],
        other: &[u16],
    ) -> Result<bool, GateError> {
        let n = ids.len();
        // The text call: the same ids, no span.
        reset_drafted(s, spec)?;
        let first_t = runtime::Draft::prompt(spec.draft_mut(), s, ids)?;
        let text = sdm_store(s)?;
        let joined_t = spec.draft_mut().take_joined();
        let (_, prop_t, acc_t) = sdm_passes(s, spec, ids, first_t)?;
        // The drafted media call at groups of one batch.
        reset_drafted(s, spec)?;
        let first_m = prompt_media(spec.draft_mut(), s, ids, spans)?;
        let media = sdm_store(s)?;
        let joined_m = spec.draft_mut().take_joined();
        let (run_m, prop_m, acc_m) = sdm_passes(s, spec, ids, first_m)?;
        // The continuing call: the head as a drafted text call of its own, then the drafted
        // media call of the rest from where it stopped, the span's place in that call.
        let (head, rest) = ids.split_at(SDM_HEAD);
        let rest_spans = [MediaSpan {
            at: 0..SDM_SPAN,
            rows: spans.first().ok_or("(sdm) no span")?.rows,
        }];
        let Continued {
            joined_h,
            joined_k,
            store: cont,
            first: first_k,
        } = sdm_continue(s, spec, head, rest, &rest_spans)?;
        let (run_k, _, _) = sdm_passes(s, spec, rest, first_k)?;
        // The same call with the other seed's rows: the join walks the span's first row at
        // `SDM_HEAD`, so that store row follows the seed and the head's rows below it do not.
        let other_spans = [MediaSpan {
            at: 0..SDM_SPAN,
            rows: other,
        }];
        let cont_o = sdm_continue(s, spec, head, rest, &other_spans)?.store;
        s.reset()?;
        s.prompt(head, Want::Argmax)?;
        let mut plain_k = vec![s.prompt_media(rest, &rest_spans, Want::Argmax)?.argmax()];
        while plain_k.len() < run_k.len() {
            let last = *plain_k.last().ok_or("a run with no id")?;
            plain_k.push(s.step(last, Want::Argmax)?.argmax());
        }
        // The plain run: the session's media call, then steps, as many as the drafted run took.
        s.reset()?;
        let mut plain = vec![s.prompt_media(ids, spans, Want::Argmax)?.argmax()];
        while plain.len() < run_m.len() {
            let last = *plain.last().ok_or("a run with no id")?;
            plain.push(s.step(last, Want::Argmax)?.argmax());
        }

        let diff = differing_rows(&text, &media, text.0.min(media.0));
        let below_same = diff.iter().all(|&q| q >= SDM_HEAD);
        let from_differ = (SDM_HEAD..n).all(|q| diff.contains(&q));
        let held = [text.0, media.0] == [n; 2];
        let no_skip = joined_t.is_none() && joined_m.is_none_or(|j| j.skipped.is_none());
        let a_ok = below_same && from_differ && held && no_skip;
        let want_join = app::mtp::Join {
            start: SDM_HEAD as u32,
            caught_up: 1,
            skipped: None,
        };
        let by_seed = differing_rows(&cont, &cont_o, cont.0.min(cont_o.0));
        let seed_below_same = by_seed.iter().all(|&q| q >= SDM_HEAD);
        let seed_head_differs = by_seed.contains(&SDM_HEAD);
        let b_ok = joined_h.is_none()
            && joined_k == Some(want_join)
            && [cont.0, cont_o.0] == [n; 2]
            && run_k == plain_k
            && seed_below_same
            && seed_head_differs;
        let ids_ok = run_m == plain;
        let covered = acc_m > 0 && acc_m < prop_m;
        let covered = tier::premise(
            "(sdm) the drafted media run accepts and rejects a proposal",
            Tag::FileBound,
            covered,
        )?;
        let tier_name = tier::Tier::from_env()?.name();
        println!(
            "slots (sdm-a) drafted media: head {SDM_HEAD} + span {SDM_SPAN} + tail {SDM_TAIL} = {n} \
             ids (feed B, the reference's: llama.cpp's MTP draft adds the target's vision row at \
             an image position; the span's row, not the image token's embedding), the draft's \
             store {} rows (text {}): rows below {SDM_HEAD} the text call's bit for bit \
             {below_same}; every row from {SDM_HEAD} on differs {from_differ} (the row at \
             {SDM_HEAD}: the span's row against the token's embedding beside the same hidden \
             row); join records text {joined_t:?}, media {joined_m:?}; whole call's store held \
             {held} {}",
            media.0,
            text.0,
            verdict(a_ok)
        );
        println!(
            "slots (sdm-b) drafted media continuing a held sequence: the head's text call (join \
             {joined_h:?}), then the media call of the rest from {SDM_HEAD}: join {joined_k:?} \
             (want {want_join:?}), the store {} rows (want {}), {} ids from its argmax bit for \
             bit the plain run's (the same two calls, then steps) {}; the same call with \
             another seed of the span's rows: rows below {SDM_HEAD} equal {seed_below_same}, the \
             row at {SDM_HEAD} (the join's walk of the span's first row) differs \
             {seed_head_differs} {}",
            cont.0,
            n,
            run_k.len(),
            run_k == plain_k,
            verdict(b_ok)
        );
        println!(
            "slots (sdm-c) drafted media: {} ids from the prompt's argmax bit for bit the plain \
             run's {ids_ok}; windows that proposed and kept both rows: media {acc_m}/{prop_m}, \
             text {acc_t}/{prop_t} ({SDM_PASSES} passes, k = {SDM_SPAN}, {tier_name} tier, NextN \
             harness load at {SLOT_CTX} positions); a proposal accepted and one rejected {covered} {}",
            run_m.len(),
            verdict(ids_ok && covered)
        );
        Ok(a_ok && b_ok && ids_ok && covered)
    }

    /// The prose set's prefill ids the slot clauses cut their prompts from.
    fn slot_prefill() -> Result<Vec<u32>, GateError> {
        let prefill = glm5next_tier::d1k_prefill()?;
        if prefill.len() < 700 {
            return Err(
                format!("{D1K}: {} prefill ids, the clause reads 700", prefill.len()).into(),
            );
        }
        Ok(prefill)
    }

    /// The slot clauses' three prompts out of `prefill` ([`slot_prefill`]):
    /// distinct ids, lengths 33, 40 and 30.
    fn slot_prompts(prefill: &[u32]) -> (&[u32], &[u32], &[u32]) {
        (&prefill[..33], &prefill[300..340], &prefill[600..630])
    }

    /// Every trunk layer's stores on the selected slot digested into one
    /// hash ([`store_digests`]: a KDA layer's committed lane and its conv
    /// ring, a latent layer's rows and pools, every row of them).
    fn stores_hash(m: &mut Glm5nextModel) -> Result<u64, GateError> {
        let h = store_digests(m)?
            .iter()
            .fold(Fnv1a64::default(), |h, d| h.bytes(&d.fnv.to_le_bytes()));
        Ok(h.value())
    }

    // ------------------------------------------ (g) a pass of two slots

    /// (g1)'s passes of both slots, and (g2)'s after slot 1's cut.
    const G_ROUNDS: usize = 16;
    const G_AFTER_CUT: usize = 4;

    /// Slot 0's and slot 1's steps past their prompts at the end of (g1):
    /// the passes of both, slot 1's pass alone, a plain step of each.
    const G1_STEPS: [usize; 2] = [G_ROUNDS + 1, G_ROUNDS + 2];

    /// (g1b)'s passes of slots 1 and 2.
    const G1B_ROUNDS: usize = 4;

    /// The one-lane load's slots: (g1b)'s pass of slots 1 and 2 leaves slot
    /// 0, the live one, idle.
    const G_SLOTS: usize = 3;

    /// What `GpuModel::step_slots` names its refusals and its poisoned slot
    /// set by, and the body's refusals.
    const STEP_SLOTS: &str = "GpuModel::step_slots";
    const GLM_BODY: &str = "glm5next Body";

    /// The selected slot's stores digested two ways: every row they hold
    /// ([`stores_hash`]), and only what a step reads ([`live_hash`]).
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct GStores {
        whole: u64,
        live: u64,
    }

    impl GStores {
        fn of(m: &mut Glm5nextModel) -> Result<GStores, GateError> {
            Ok(GStores {
                whole: stores_hash(m)?,
                live: live_hash(m)?,
            })
        }
    }

    /// Which digest of a slot's stores [`g_off`] holds to its solo run's:
    /// every row, or, for a slot cut back since its reset, the live ones. A
    /// cut copies the recurrent state back ([`Body::kept`]) and leaves the
    /// latent rows past its position as they were, which no later step reads
    /// and a run from a reset holds zeroed.
    #[derive(Clone, Copy)]
    enum GCompare {
        Whole,
        Live,
    }

    /// The selected slot's stores up to its position ([`store_rows`]): each
    /// KDA layer's committed lane and conv ring, each latent layer's rows
    /// below the position and the pools they complete, digested in order.
    fn live_hash(m: &mut Glm5nextModel) -> Result<u64, GateError> {
        let live = usize::try_from(m.pos())?;
        let h = store_rows(m, live)?
            .iter()
            .fold(Fnv1a64::default(), |h, r| {
                h.bytes(&r.layer.to_le_bytes())
                    .bytes(r.what.as_bytes())
                    .f32s(&r.values)
            });
        Ok(h.value())
    }

    /// One slot's solo run on the load from a reset, slot 0 selected: its
    /// prompt as the server feeds it ([`server_start`]), then greedy steps.
    /// `ids[0]` is the prompt's argmax and `logits[0]` its last step's
    /// logits hash; `ids[t + 1]` and `logits[t + 1]` the step that fed
    /// `ids[t]`. At each step count of the marks, the stores' digests and
    /// the logits.
    struct GSolo {
        ids: Vec<u32>,
        logits: Vec<u64>,
        marks: Vec<(usize, GStores, Vec<f32>)>,
    }

    impl GSolo {
        /// The stores' digests and the logits after `steps` steps past the
        /// prompt.
        fn at(&self, steps: usize) -> Result<(GStores, &[f32]), GateError> {
            self.marks
                .iter()
                .find(|(t, _, _)| *t == steps)
                .map(|(_, h, l)| (*h, l.as_slice()))
                .ok_or_else(|| format!("no solo mark at {steps} steps").into())
        }
    }

    fn g_solo(
        m: &mut Glm5nextModel,
        p: &[u32],
        steps: usize,
        marks: &[usize],
    ) -> Result<GSolo, GateError> {
        m.select_slot(0)?;
        m.reset()?;
        let mut run = GSolo {
            ids: vec![server_start(m, p)?],
            logits: vec![Fnv1a64::default().f32s(&m.logits()?).value()],
            marks: Vec::new(),
        };
        for t in 0..=steps {
            if marks.contains(&t) {
                run.marks.push((t, GStores::of(m)?, m.logits()?));
            }
            if t < steps {
                run.ids.push(m.step(&[run.ids[t]])?);
                run.logits
                    .push(Fnv1a64::default().f32s(&m.logits()?).value());
            }
        }
        Ok(run)
    }

    /// One slot's ids and per-call logits hashes in passes of both slots,
    /// laid as its [`GSolo`]'s.
    #[derive(Default)]
    struct GRun {
        ids: Vec<u32>,
        logits: Vec<u64>,
    }

    /// One pass of the slots of `order`, in that row order, each fed its
    /// run's last id; each row's id and logits hash appended to its slot's
    /// run. Each row's logits, in `order`.
    fn g_pass(
        m: &mut Glm5nextModel,
        runs: &mut [GRun],
        order: &[usize],
    ) -> Result<Vec<Vec<f32>>, GateError> {
        let lasts = order
            .iter()
            .map(|&s| runs[s].ids.last().copied().ok_or("a slot run with no id"))
            .collect::<Result<Vec<u32>, _>>()?;
        let rows: Vec<(usize, &[u32])> = order
            .iter()
            .zip(&lasts)
            .map(|(&s, t)| (s, std::slice::from_ref(t)))
            .collect();
        let out = m.step_slots(&rows)?;
        let logits = m.slots_logits()?;
        if out.ids.len() != order.len() || logits.len() != order.len() {
            return Err(format!(
                "a pass of slots {order:?} gave {} ids and {} logits rows",
                out.ids.len(),
                logits.len()
            )
            .into());
        }
        for ((&s, &id), row) in order.iter().zip(&out.ids).zip(&logits) {
            runs[s].ids.push(id);
            runs[s].logits.push(Fnv1a64::default().f32s(row).value());
        }
        Ok(logits)
    }

    /// One plain step of `slot`, fed its run's last id; its id and logits
    /// hash appended to its run. Its logits.
    fn g_plain(
        m: &mut Glm5nextModel,
        runs: &mut [GRun],
        slot: usize,
    ) -> Result<Vec<f32>, GateError> {
        let run = &mut runs[slot];
        let last = run.ids.last().copied().ok_or("a slot run with no id")?;
        m.select_slot(slot)?;
        run.ids.push(m.step(&[last])?);
        let logits = m.logits()?;
        run.logits.push(Fnv1a64::default().f32s(&logits).value());
        Ok(logits)
    }

    /// Slots 0 and 1 each reset, both before either is prompted (a fault
    /// that poisoned both refuses every call until both are reset), then
    /// prompted ([`server_start`]): their runs.
    fn g_prompted(m: &mut Glm5nextModel, (a, b): (&[u32], &[u32])) -> Result<[GRun; 2], GateError> {
        for slot in [0, 1] {
            m.select_slot(slot)?;
            m.reset()?;
        }
        let mut runs = [GRun::default(), GRun::default()];
        for (slot, p) in [(0, a), (1, b)] {
            m.select_slot(slot)?;
            runs[slot] = GRun {
                ids: vec![server_start(m, p)?],
                logits: vec![Fnv1a64::default().f32s(&m.logits()?).value()],
            };
        }
        Ok(runs)
    }

    /// The parts of slot `slot`'s state that differ from its solo run `solo`
    /// after `steps` steps past its prompt `p`: its ids and logits hashes
    /// from the prompt on (`run`), its last row's logits bit for bit
    /// (`last`), its stores' digest as `cmp` names it and its position.
    fn g_off(
        m: &mut Glm5nextModel,
        (slot, cmp): (usize, GCompare),
        (run, last): (&GRun, &[f32]),
        (solo, p, steps): (&GSolo, &[u32], usize),
    ) -> Result<Vec<String>, GateError> {
        let (want, logits) = solo.at(steps)?;
        m.select_slot(slot)?;
        let pos = u32::try_from(p.len() + steps)?;
        let (part, stores) = match cmp {
            GCompare::Whole => ("stores", stores_hash(m)? == want.whole),
            GCompare::Live => ("live stores", live_hash(m)? == want.live),
        };
        let parts = [
            ("ids", solo.ids.get(..=steps) == Some(&run.ids[..])),
            ("logits", solo.logits.get(..=steps) == Some(&run.logits[..])),
            ("last logits", same_bits(last, logits)),
            (part, stores),
            ("position", m.pos() == pos),
        ];
        Ok(parts
            .into_iter()
            .filter(|&(_, same)| !same)
            .map(|(part, _)| format!("slot {slot} {part}"))
            .collect())
    }

    // ------------------------------------------------ (rr) repeat after a reset

    /// The prompt (rr) feeds as one prompt call: the GLM tokenizer's ids of
    /// "The three primary colours are" (no special token), the request whose
    /// repeat on the serve seat first showed the residency's moves
    /// (2026-12-07, `/tokenize` on the fixture's server).
    const RR_PROMPT: [u32; 5] = [785, 2326, 6028, 26057, 525];
    /// The greedy steps of one (rr) history.
    const RR_STEPS: usize = 64;
    /// The histories (rr) runs, each after the server's reset.
    const RR_RUNS: usize = 3;

    /// One (rr) history: the prompt call's argmax, then each greedy step's id
    /// and the FNV-1a 64 of its logits row.
    #[derive(PartialEq, Eq)]
    struct RrHistory {
        first: u32,
        ids: Vec<u32>,
        fnvs: Vec<u64>,
    }

    /// The first index at which `a` and `b` differ, `None` where they are
    /// equal.
    fn rr_first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
        a.iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .or_else(|| (a.len() != b.len()).then_some(a.len().min(b.len())))
    }

    /// (rr), the module doc's: the seat's unset residency on the plan, the
    /// load at it (or off where the plan holds host experts), and
    /// [`RR_RUNS`] greedy histories after the server's reset, equal bit for
    /// bit. An error inside the clause body is its FAIL.
    fn repeat(levers: &bloomery_levers::Levers, inputs: &PlanInputs) -> Result<bool, GateError> {
        use bloomery_gpu::model::ChainBody;
        use bloomery_gpu_gates::residency::PlanRoom;
        use bloomery_gpu_gates::residency38::GLM_CARD;
        use bloomery_levers::{GlmAt, GlmWhy, glm_residency_at_plan, glm_unset};

        tier::sc(RR)?;
        // The serve seat's machine and default levers in both tiers: the card in view with its
        // own room (`gate_card::room`, not the gate plan's 3090 bytes) and no card budget — not
        // the fixture header's, which the fixture tier's box profile sets as
        // `BLOOMERY_CARD_BUDGET` for the gate's other loads — so the fixture plans as the seat
        // plans it (every routed expert on one card), and the real file as it is.
        let mut machine =
            model::placement::workstation::plan_on(crate::gate_card::room()?, inputs.model.layers);
        reserve_checkpoints(
            &mut machine,
            Seqs::priced(1, checkpoint_price(inputs)?),
            u64::try_from(SLOT_CTX)?,
        )?;
        let place = PlanLevers::default();
        let plan =
            inputs.plan_slots(&machine, u64::try_from(SLOT_CTX)?, &place, KdaLanes::One, 1)?;
        // The seat's own two calls on a serving placement and a prompt fed in
        // batches; the draft's fields decide only the draft's word.
        let unset = glm_unset(GlmAt {
            serving_place: true,
            nextn_layers: 0,
            need: 0,
            ctx: 0,
            prefill_steps: false,
        })
        .residency;
        let room = PlanRoom::new(&plan, GLM_CARD, 0);
        let host_experts = room.host_experts();
        let card_experts: u64 = room.card_experts().sum();
        let pick = glm_residency_at_plan(
            <Body as ChainBody>::UNHOSTED_POOL,
            unset,
            room.card_experts(),
            host_experts,
            |pinned| room.pool_bytes(pinned),
            room.headroom(),
            room.mem_left()?,
        )
        .map_err(|e| format!("{RR}: the churn pool: {e}"))?;
        let whole = host_experts == 0 && card_experts > 0;
        let rule_ok = !whole || (pick.word == "off" && pick.why == GlmWhy::NoHostExperts);
        println!(
            "e2e {RR}: plan card_experts={card_experts} host_experts={host_experts}, the seat's \
             unset residency {} ({}) {}",
            pick.word,
            pick.why,
            verdict(rule_ok)
        );
        let residency = if whole {
            Residency::parse(pick.word)?
        } else {
            Residency::Off
        };
        let file = glm5next_tier::open()?;
        let t = Instant::now();
        let m = Body::open_placed_with(file, &plan, inputs, 0, levers.host(), residency)?;
        let cfg = GlmCfg {
            place,
            host: levers.host(),
            prefill: PrefillMode::Batch,
            group: 1,
        };
        let mut s =
            Loaded::<Body>::from_model(m, cfg, u32::try_from(SLOT_CTX)?).ready(&mut Quiet)?;
        println!(
            "e2e {RR}: load residency={} ctx={SLOT_CTX} in {:.1} s (runtime value)",
            if residency == Residency::Off {
                "off"
            } else {
                pick.word
            },
            t.elapsed().as_secs_f64()
        );
        let runs = (0..RR_RUNS)
            .map(|_| -> Result<RrHistory, GateError> {
                Target::reset(&mut s)?;
                let mut next = s.prompt(&RR_PROMPT, Want::Argmax)?.argmax();
                let mut h = RrHistory {
                    first: next,
                    ids: Vec::with_capacity(RR_STEPS),
                    fnvs: Vec::with_capacity(RR_STEPS),
                };
                for _ in 0..RR_STEPS {
                    let out = s.step(next, Want::Logits)?;
                    if let Out::Logits { row, .. } = out {
                        h.fnvs.push(Fnv1a64::default().f32s(row).value());
                    }
                    next = out.argmax();
                    h.ids.push(next);
                }
                Ok(h)
            })
            .collect::<Result<Vec<_>, _>>();
        let runs = match runs {
            Ok(r) => r,
            Err(e) => {
                println!("e2e {RR}: ended in error \"{e}\" {}", verdict(false));
                return Ok(false);
            }
        };
        let mut ok = rule_ok;
        for (k, h) in runs.iter().enumerate().skip(1) {
            let same = h == &runs[0];
            ok &= same;
            println!(
                "e2e {RR}: run {} against run 1: prompt argmax {} {}, first differing id at step \
                 {:?}, first differing logits row at step {:?} {}",
                k + 1,
                runs[0].first,
                h.first,
                rr_first_diff(&runs[0].ids, &h.ids),
                rr_first_diff(&runs[0].fnvs, &h.fnvs),
                verdict(same)
            );
        }
        if runs.first().is_some_and(|h| h.fnvs.len() != RR_STEPS) {
            println!("e2e {RR}: a step returned no logits row {}", verdict(false));
            ok = false;
        }
        drop(s);
        Ok(ok)
    }

    /// The stagger's load: the plain load (no next-token layer) of `lanes`
    /// KDA lanes at [`SLOT_CTX`] positions on the gate placement, residency
    /// off, its plan counting `slots` sequences, every slot made, graph
    /// steps, the prompt fed in batches.
    fn g_open(
        levers: &bloomery_levers::Levers,
        inputs: &PlanInputs,
        lanes: KdaLanes,
        slots: usize,
    ) -> Result<Glm5nextModel, GateError> {
        let file = glm5next_tier::open()?;
        let machine = slot_machine(inputs, slots)?;
        let place = glm5next_tier::plan_levers(levers, 0)?;
        let plan = inputs.plan_slots(&machine, u64::try_from(SLOT_CTX)?, &place, lanes, slots)?;
        let term = plan.machine.cards[0].scratch_bytes;
        let t = Instant::now();
        let mut m = Body::open_placed_slots(
            file,
            &plan,
            inputs,
            0,
            levers.host(),
            Residency::Off,
            lanes,
            slots,
        )?;
        set_prefill(&mut m, PrefillMode::Batch)?;
        m.set_mode(StepMode::Graph);
        m.add_slots(slots)?;
        let body = m.body("stagger")?;
        println!(
            "stagger load lanes={} resident_bytes={} scratch_bytes={} (the plan's card scratch \
             term {term}) ctx={SLOT_CTX} slots={slots} in {:.1} s (runtime value)",
            body.lanes().count(),
            m.resident_bytes(),
            body.scratch_bytes(),
            t.elapsed().as_secs_f64()
        );
        Ok(m)
    }

    /// (g1)-(g5) on their two loads (module doc): the one-lane load's, then
    /// the two-lane load's (g4).
    fn stagger(
        levers: &bloomery_levers::Levers,
        inputs: &PlanInputs,
        (a, b): (&[u32], &[u32]),
    ) -> Result<bool, GateError> {
        let mut m = g_open(levers, inputs, KdaLanes::One, G_SLOTS)?;
        let [s0, s1] = G1_STEPS;
        let t = Instant::now();
        let sa = g_solo(
            &mut m,
            a,
            s0 + G_AFTER_CUT,
            &[s0, s0 + G_AFTER_CUT, G1B_ROUNDS],
        )?;
        let sb = g_solo(&mut m, b, s1, &[s1, G_AFTER_CUT - 1, G1B_ROUNDS])?;
        elapsed("(g) solo runs", &t);
        let mut ok = true;
        for mode in [StepMode::Graph, StepMode::Eager] {
            m.set_mode(mode);
            let t = Instant::now();
            tier::sc(&format!("(g1) bits {mode:?}"))?;
            let g1 = g1_bits(&mut m, (a, b), (&sa, &sb), mode);
            elapsed(&format!("(g1) bits {mode:?}"), &t);
            match g1 {
                Ok((bits, runs)) => {
                    ok &= bits;
                    if mode == StepMode::Graph {
                        ok &= clause_timed("slots", "(g2) cut", || {
                            g2_cut(&mut m, (a, b), runs, (&sa, &sb))
                        });
                    }
                }
                Err(e) => {
                    ok &= clause("slots", &format!("(g1) bits {mode:?}"), Err(e));
                    if mode == StepMode::Graph {
                        ok &= clause("slots", "(g2) cut", Err("(g1) ended first".into()));
                    }
                }
            }
            ok &= clause_timed("slots", &format!("(g1b) parked {mode:?}"), || {
                g1b_parked(&mut m, (a, b), (&sa, &sb), mode)
            });
        }
        m.set_mode(StepMode::Graph);
        ok &= clause_timed("slots", "(g3) fault", || {
            g3_fault(&mut m, (a, b), (&sa, &sb))
        });
        ok &= clause_timed("slots", "(g5) refusals", || {
            g5_refusals(&mut m, inputs, (a, b))
        });
        drop(m);
        ok &= clause_timed("slots", "(g4) walk", || g4_walk(levers, inputs, (a, b)));
        Ok(ok)
    }

    /// (g1) in `mode`: both slots prompted, [`G_ROUNDS`] passes of both
    /// (slot 0's row first, then slot 1's, in turn), one of slot 1 alone,
    /// then a plain step of each; each slot's ids, logits hashes, last
    /// logits bit for bit, stores and position its solo run's. The runs,
    /// for (g2).
    fn g1_bits(
        m: &mut Glm5nextModel,
        (a, b): (&[u32], &[u32]),
        (sa, sb): (&GSolo, &GSolo),
        mode: StepMode,
    ) -> Result<(bool, [GRun; 2]), GateError> {
        let mut runs = g_prompted(m, (a, b))?;
        let mut last = [Vec::new(), Vec::new()];
        for r in 0..G_ROUNDS {
            let order: &[usize] = if r % 2 == 0 { &[0, 1] } else { &[1, 0] };
            for (&s, row) in order.iter().zip(g_pass(m, &mut runs, order)?) {
                last[s] = row;
            }
        }
        for row in g_pass(m, &mut runs, &[1])? {
            last[1] = row;
        }
        // Each slot's plain step replays its own chain over the buffers the
        // passes bound and gave back.
        for (s, l) in last.iter_mut().enumerate() {
            *l = g_plain(m, &mut runs, s)?;
        }
        let mut off = g_off(
            m,
            (0, GCompare::Whole),
            (&runs[0], &last[0]),
            (sa, a, G1_STEPS[0]),
        )?;
        off.extend(g_off(
            m,
            (1, GCompare::Whole),
            (&runs[1], &last[1]),
            (sb, b, G1_STEPS[1]),
        )?);
        let pass = off.is_empty();
        println!(
            "stagger (g1) bits {mode:?}: one lane, {G_ROUNDS} passes of slots 0 and 1 from \
             positions {} and {} (row order 0,1 then 1,0 in turn), one of slot 1 alone, then a \
             plain step of each: {} {}",
            a.len(),
            b.len(),
            if pass {
                "every row's id and logits, each slot's last logits, stores and position bit for \
                 bit its solo run's"
                    .to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            verdict(pass)
        );
        Ok((pass, runs))
    }

    /// (g1b) in `mode` after (g1): slots 1 and 2 reset and prompted with
    /// (g1)'s two prompts, then [`G1B_ROUNDS`] passes of both (row order 1,
    /// 2 and 2, 1 in turn) while slot 0, the live one, stays idle: both rows
    /// a parked sequence's. Each slot its solo run's as in (g1); slot 0's
    /// position and stores as before.
    fn g1b_parked(
        m: &mut Glm5nextModel,
        (a, b): (&[u32], &[u32]),
        (sa, sb): (&GSolo, &GSolo),
        mode: StepMode,
    ) -> Result<bool, GateError> {
        m.select_slot(0)?;
        let idle = (m.pos(), stores_hash(m)?);
        let mut runs = [GRun::default(), GRun::default(), GRun::default()];
        for (slot, p) in [(1, a), (2, b)] {
            m.select_slot(slot)?;
            m.reset()?;
            runs[slot] = GRun {
                ids: vec![server_start(m, p)?],
                logits: vec![Fnv1a64::default().f32s(&m.logits()?).value()],
            };
        }
        let mut last = [Vec::new(), Vec::new(), Vec::new()];
        for r in 0..G1B_ROUNDS {
            let order: &[usize] = if r % 2 == 0 { &[1, 2] } else { &[2, 1] };
            for (&s, row) in order.iter().zip(g_pass(m, &mut runs, order)?) {
                last[s] = row;
            }
        }
        let mut off = g_off(
            m,
            (1, GCompare::Whole),
            (&runs[1], &last[1]),
            (sa, a, G1B_ROUNDS),
        )?;
        off.extend(g_off(
            m,
            (2, GCompare::Whole),
            (&runs[2], &last[2]),
            (sb, b, G1B_ROUNDS),
        )?);
        m.select_slot(0)?;
        if (m.pos(), stores_hash(m)?) != idle {
            off.push("idle slot 0's position or stores".to_string());
        }
        let pass = off.is_empty();
        println!(
            "stagger (g1b) parked {mode:?}: {G1B_ROUNDS} passes of slots 1 and 2 from positions \
             {} and {} (row order 1,2 then 2,1 in turn), slot 0 idle: {} {}",
            a.len(),
            b.len(),
            if pass {
                "every row's id and logits, each slot's last logits, stores and position bit for \
                 bit its solo run's; slot 0 as it stood"
                    .to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            verdict(pass)
        );
        Ok(pass)
    }

    /// (g2) after (g1) in graph mode: slot 1 cut back to its prompt call's
    /// checkpoint, then [`G_AFTER_CUT`] passes of both slots, slot 1 fed its
    /// prompt's last id first: slot 1 its solo run from its prompt's step,
    /// slot 0 its solo run's continuation — the cut carried out from slot
    /// 1's own checkpoints by the pass that plans it, slot 1 parked.
    fn g2_cut(
        m: &mut Glm5nextModel,
        (a, b): (&[u32], &[u32]),
        mut runs: [GRun; 2],
        (sa, sb): (&GSolo, &GSolo),
    ) -> Result<bool, GateError> {
        let (&b_last, _) = b.split_last().ok_or("an empty prompt")?;
        let at = u32::try_from(b.len() - 1)?;
        m.select_slot(1)?;
        let kept = m.body("stagger")?.kept(at, m.pos());
        m.rollback(at)?;
        runs[1] = GRun {
            ids: vec![b_last],
            logits: Vec::new(),
        };
        let mut last = [Vec::new(), Vec::new()];
        for r in 0..G_AFTER_CUT {
            let order: &[usize] = if r % 2 == 0 { &[0, 1] } else { &[1, 0] };
            for (&s, row) in order.iter().zip(g_pass(m, &mut runs, order)?) {
                last[s] = row;
            }
        }
        // Slot 1 restarted at its prompt's last id: past it, its run is the
        // solo run's from the prompt's step.
        let restarted = GRun {
            ids: runs[1].ids.get(1..).unwrap_or_default().to_vec(),
            logits: runs[1].logits.clone(),
        };
        let mut off = g_off(
            m,
            (0, GCompare::Whole),
            (&runs[0], &last[0]),
            (sa, a, G1_STEPS[0] + G_AFTER_CUT),
        )?;
        // Slot 1's rows past its position still hold its run before the cut.
        off.extend(g_off(
            m,
            (1, GCompare::Live),
            (&restarted, &last[1]),
            (sb, b, G_AFTER_CUT - 1),
        )?);
        let pass = kept.at == at && off.is_empty();
        // Not a verdict: whether slot 1's rows past its position still hold
        // its run before the cut, as the cut leaves them.
        m.select_slot(1)?;
        let whole = stores_hash(m)? == sb.at(G_AFTER_CUT - 1)?.0.whole;
        println!(
            "stagger (g2) cut: slot 1 cut back to {at} (kept({at}) = {kept}), then {G_AFTER_CUT} \
             passes of both slots (slot 1's whole stores, rows past its position included, \
             equal its solo run's: {whole}): {} {}",
            if off.is_empty() {
                "slot 1 its solo run from its prompt's step and slot 0 its solo run's \
                 continuation, ids, logits, last logits, stores (slot 1's up to its position) \
                 and positions bit for bit"
                    .to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            verdict(pass)
        );
        Ok(pass)
    }

    /// (g3) after (g2): a NaN in the head's gain under a pass of both
    /// slots ends it in the head's fault and poisons both: each slot's step
    /// and the pass refused naming the set; the gain put back, slot 0's reset
    /// leaves slot 1 standing in the set, slot 1's lifts it; both slots
    /// prompted again, the next pass their solo runs' first steps bit for
    /// bit.
    fn g3_fault(
        m: &mut Glm5nextModel,
        (a, b): (&[u32], &[u32]),
        (sa, sb): (&GSolo, &GSolo),
    ) -> Result<bool, GateError> {
        let want = Fault::at(LAYER_HEAD, FaultSite::Logit);
        let set = "slots 0 and 1 are poisoned";
        let old = patch_head_gain(m, f32::NAN.to_le_bytes())?;
        let read = m.step_slots(&[(0, &[1]), (1, &[1])]);
        patch_head_gain(m, old)?;
        let raised = matches!(&read, Err(GpuError::Fault { fault, .. }) if *fault == want)
            && m.poisoned() == Some(want);
        m.select_slot(0)?;
        let named0 = refused_by(&m.step(&[1]), "GpuModel::step", set);
        m.select_slot(1)?;
        let named1 = refused_by(&m.step(&[1]), "GpuModel::step", set);
        let named_pass = refused_by(&m.step_slots(&[(0, &[1]), (1, &[1])]), STEP_SLOTS, set);
        m.select_slot(0)?;
        m.reset()?;
        let stands = refused_by(&m.step(&[1]), "GpuModel::step", "slot 1 is poisoned");
        m.select_slot(1)?;
        m.reset()?;
        let lifted = m.poisoned().is_none();
        let mut runs = g_prompted(m, (a, b))?;
        g_pass(m, &mut runs, &[0, 1])?;
        let again = (0..2).all(|s| {
            let solo = if s == 0 { sa } else { sb };
            solo.ids.get(..2) == Some(&runs[s].ids[..])
                && solo.logits.get(..2) == Some(&runs[s].logits[..])
        });
        let pass = raised && named0 && named1 && named_pass && stands && lifted && again;
        println!(
            "stagger (g3) fault: NaN in {HEAD_GAIN}[0] under a pass of slots 0 and 1: {}, \
             poisoned {}; both slots and the pass refused naming the set ({named0}, {named1}, \
             {named_pass}); after slot 0's reset still refused naming slot 1 {stands}; after \
             both resets lifted {lifted}; prompted again, the next pass both solo runs' first \
             step bit for bit {again} {}",
            match &read {
                Ok(o) => format!("ids {:?}", o.ids),
                Err(e) => format!("\"{e}\""),
            },
            m.poisoned()
                .map_or_else(|| "none now".to_string(), |f| f.to_string()),
            verdict(pass)
        );
        Ok(pass)
    }

    /// (g5)'s cases on the one-lane load, in the order they run: the ones
    /// whose missing refusal would move a slot last.
    #[derive(Clone, Copy, Debug)]
    enum G5 {
        /// Three rows in one pass, a row a slot: the common owner's sequence
        /// limit refuses it before the body runs.
        Bound,
        /// The taps armed.
        Taps,
        /// Slot 1's step failed past its launch: its stores hold one more
        /// position than it stands at.
        Held,
        /// Slot 0 with two rows.
        Two,
        /// A route trace attached.
        Traced,
    }

    impl G5 {
        fn says(self) -> &'static str {
            match self {
                G5::Bound => "a pass of three slots' rows (naming the sequence limit)",
                G5::Taps => "a pass with the taps armed",
                G5::Held => "a pass beside slot 1's step failed past its launch",
                G5::Two => "a pass of slot 0's two rows",
                G5::Traced => "a pass with a route trace attached",
            }
        }
    }

    /// Slot 0's and slot 1's positions, slot 0 selected after.
    fn slot_positions(m: &mut Glm5nextModel) -> Result<[u32; 2], GateError> {
        m.select_slot(1)?;
        let p1 = m.pos();
        m.select_slot(0)?;
        Ok([m.pos(), p1])
    }

    /// (g5) on the one-lane load after (g3), its last clause: each case
    /// ([`G5`]) from both slots prompted afresh, refused by name with no
    /// slot's position moved, a line a case as it ends.
    fn g5_refusals(
        m: &mut Glm5nextModel,
        inputs: &PlanInputs,
        (a, b): (&[u32], &[u32]),
    ) -> Result<bool, GateError> {
        let mut pass = true;
        for case in [G5::Bound, G5::Taps, G5::Held, G5::Two, G5::Traced] {
            let runs = g_prompted(m, (a, b))?;
            let (named, stood) = g5_case(m, inputs, case, [runs[0].ids[0], runs[1].ids[0]])?;
            println!(
                "stagger (g5) {}: refused by name {named}, both positions unmoved {stood} {}",
                case.says(),
                verdict(named && stood)
            );
            pass &= named && stood;
        }
        Ok(pass)
    }

    /// A route trace into `dir` of the GLM load of `model`, attached to `m`'s host tier (its body
    /// named `what`), its header over the host run and `inputs`' counts.
    fn attach_trace(
        m: &mut Glm5nextModel,
        what: &'static str,
        (dir, model): (&std::path::Path, PathBuf),
        inputs: &PlanInputs,
    ) -> Result<(), GateError> {
        let run = m.body(what)?.host_run();
        let trace = RouteTrace::create(
            dir,
            TraceHeader {
                model,
                arch: "glm5next".to_owned(),
                build: "gate_glm5next_e2e".to_owned(),
                n_expert: inputs.hp.n_expert,
                n_used: inputs.hp.n_used,
                first_layer: run.start,
                n_layer: run.len(),
                extra: Vec::new(),
            },
        )?;
        Ok(m.body_parts(what)?
            .2
            .hybrid_mut()
            .attach_route_trace(trace)?)
    }

    /// One (g5) case on both slots prompted, `t` their prompts' argmaxes:
    /// whether the pass was refused by its name, and whether both slots'
    /// positions stood (for [`G5::Held`], as the failed step left them).
    fn g5_case(
        m: &mut Glm5nextModel,
        inputs: &PlanInputs,
        case: G5,
        [t0, t1]: [u32; 2],
    ) -> Result<(bool, bool), GateError> {
        let both: [(usize, &[u32]); 2] = [(0, &[t0]), (1, &[t1])];
        let mut before = slot_positions(m)?;
        let named = match case {
            G5::Bound => refused_by(
                &m.step_slots(&[(0, &[t0]), (1, &[t1]), (2, &[t1])]),
                "GpuModel::step_slots",
                "SlotRows::MAX_SLOTS",
            ),
            G5::Taps => {
                set_taps(m, true)?;
                let r = m.step_slots(&both);
                set_taps(m, false)?;
                m.set_mode(StepMode::Graph);
                refused_by(&r, GLM_BODY, "a pass of several slots with the taps armed")
            }
            G5::Held => {
                m.select_slot(1)?;
                m.body_parts("stagger")?.2.plant(Plant::AfterLaunch);
                if m.step(&[t1]).is_ok() {
                    return Err("slot 1's planted step ran".into());
                }
                before = slot_positions(m)?;
                let p1 = before[1];
                refused_by(
                    &m.step_slots(&both),
                    GLM_BODY,
                    &format!(
                        "slot 1: position {p1}: the step there failed after its chain was launched"
                    ),
                )
            }
            G5::Two => refused_by(
                &m.step_slots(&[(0, &[t0, t0])]),
                GLM_BODY,
                "slot 0's 2 rows in a pass of several slots",
            ),
            G5::Traced => {
                let dir = std::env::temp_dir()
                    .join(format!("gate_glm5next_e2e-g5-{}", std::process::id()));
                let model = PathBuf::from(glm5next_tier::model_path()?);
                attach_trace(m, "stagger", (&dir, model), inputs)?;
                let r = m.step_slots(&both);
                drop(m.body_parts("stagger")?.2.hybrid_mut().take_route_trace());
                std::fs::remove_dir_all(&dir)?;
                refused_by(
                    &r,
                    GLM_BODY,
                    "a pass of several slots with a route trace attached",
                )
            }
        };
        Ok((named, slot_positions(m)? == before))
    }

    /// (g5) on the NextN load, between (sc) and H4: a pass of both slots
    /// refused by name, every slot's position as it stood.
    fn g5_nextn(m: &mut Glm5nextModel) -> Result<bool, GateError> {
        let at = |m: &mut Glm5nextModel| -> Result<[u32; 2], GateError> {
            m.select_slot(1)?;
            let p1 = m.pos();
            m.select_slot(0)?;
            Ok([m.pos(), p1])
        };
        let before = at(m)?;
        let r = m.step_slots(&[(0, &[1]), (1, &[1])]);
        let named = refused_by(&r, GLM_BODY, "a pass of several slots on a NextN load");
        let stood = at(m)? == before;
        println!(
            "stagger (g5) NextN: a pass of slots 0 and 1 on the NextN load: {}; positions \
             unmoved {stood} {}",
            match &r {
                Ok(o) => format!("ids {:?}", o.ids),
                Err(e) => format!("\"{e}\""),
            },
            verdict(named && stood)
        );
        Ok(named && stood)
    }

    /// (g4) on a load of two KDA lanes: the captured pass of both slots
    /// holds the captured verify's nodes; the verify replayed after the
    /// pass's capture re-recorded the pair's go order, and the pass replayed
    /// after the verify's capture re-recorded it again, each bit for bit
    /// its solo runs (the verify on slot 0 its solo run's next two ids and
    /// logits, the pass each slot's solo step) — the two walks raise their
    /// goes in one order. Between them, (g5)'s refusal of a pass while slot
    /// 0's verify waits for its commit. The pass runs after the verify kept
    /// both rows, so slot 0's committed lane is the second, slot 1's the
    /// first.
    fn g4_walk(
        levers: &bloomery_levers::Levers,
        inputs: &PlanInputs,
        (a, b): (&[u32], &[u32]),
    ) -> Result<bool, GateError> {
        let mut m = g_open(levers, inputs, KdaLanes::Two, SLOTS)?;
        let sa = g_solo(&mut m, a, 3, &[])?;
        let sb = g_solo(&mut m, b, 1, &[])?;
        let runs = g_prompted(&mut m, (a, b))?;
        m.select_slot(0)?;
        let pos = m.pos();
        let verify_nodes = m.capture_rows::<2>()?;
        let pass_nodes = m.capture_slots(&[(0, 1), (1, 1)])?;
        m.select_slot(0)?;
        let verify = m.step_rows([runs[0].ids[0], sa.ids[1]]);
        if let Err(e) = &verify {
            println!(
                "stagger (g4) walk: two lanes; the captured pass of slots 0 and 1 holds \
                 {pass_nodes} nodes, the verify {verify_nodes}; the verify replayed after the \
                 pass's capture ended in \"{e}\" FAIL"
            );
            return Ok(false);
        }
        let verify_logits: Vec<u64> = m
            .rows_logits::<2>()?
            .iter()
            .map(|l| Fnv1a64::default().f32s(l).value())
            .collect();
        let waits = refused_by(
            &m.step_slots(&[(0, &[sa.ids[2]]), (1, &[runs[1].ids[0]])]),
            GLM_BODY,
            "a pass of several slots: a call at position",
        );
        m.rollback(pos + 2)?;
        m.keep_rows(KeptRows::prefix(2), PassKind::Pair)?;
        let recaptured = m.capture_rows::<2>()?;
        let out = m.step_slots(&[(0, &[sa.ids[2]]), (1, &[runs[1].ids[0]])])?;
        let pass_logits: Vec<u64> = m
            .slots_logits()?
            .iter()
            .map(|l| Fnv1a64::default().f32s(l).value())
            .collect();
        let nodes = verify_nodes == pass_nodes && recaptured == verify_nodes;
        let verify_ok = matches!(&verify, Ok(ids) if ids[..] == sa.ids[1..3])
            && verify_logits[..] == sa.logits[1..3];
        let pass_ok =
            out.ids == [sa.ids[3], sb.ids[1]] && pass_logits == [sa.logits[3], sb.logits[1]];
        let ok = nodes && verify_ok && waits && pass_ok;
        println!(
            "stagger (g4) walk: two lanes; the captured pass of slots 0 and 1 holds \
             {pass_nodes} nodes, the verify {verify_nodes} (again {recaptured}); the verify \
             replayed after the pass's capture: {} (solo {:?}), logits {verify_ok}; while it \
             waits, a pass refused by name {waits}; the pass replayed after the verify's \
             capture: ids {:?} (solo {:?}), logits {pass_ok} {}",
            match &verify {
                Ok(ids) => format!("ids {ids:?}"),
                Err(e) => format!("\"{e}\""),
            },
            &sa.ids[1..3],
            out.ids,
            [sa.ids[3], sb.ids[1]],
            verdict(ok)
        );
        Ok(ok)
    }

    // ------------------------------------ (h) the drafted slots pass

    /// (h1)'s drafted rounds a slot: (sd)'s first group's passes.
    const H_ROUNDS: usize = SLOT_PASSES;
    const H_SLOTS: usize = 4;

    /// (h2)'s forced kept rows a round, slot 0's and slot 1's: every pair of
    /// one and two rows.
    const H_FORCED: [[usize; 2]; 4] = [[2, 1], [1, 2], [1, 1], [2, 2]];

    /// One slot's drafted run: its ids (the prompt's step's, each round's
    /// kept ids, the last step's), each round's proposal and kept rows, its
    /// committed lane and position after each round's commit, its last
    /// step's logits; at its end its stores' digests (the rows its position
    /// holds, and every row), position and committed lane.
    #[derive(Default)]
    struct DRun {
        ids: Vec<u32>,
        rounds: Vec<(bool, usize)>,
        lanes: Vec<u32>,
        positions: Vec<u32>,
        logits: Vec<f32>,
        live: u64,
        whole: u64,
        pos: u32,
        lane: u32,
    }

    impl DRun {
        fn last(&self) -> Result<u32, GateError> {
            Ok(*self.ids.last().ok_or("a drafted run with no id")?)
        }

        /// Slot `slot`'s parts that differ from its solo run `solo`, by
        /// name; every part but the whole stores.
        fn off(&self, slot: usize, solo: &DRun) -> Vec<String> {
            let parts = [
                ("ids", self.ids == solo.ids),
                ("kept rounds", self.rounds == solo.rounds),
                ("committed lanes", self.lanes == solo.lanes),
                ("positions", self.positions == solo.positions),
                ("last logits", same_bits(&self.logits, &solo.logits)),
                ("live stores", self.live == solo.live),
                ("position", self.pos == solo.pos),
                ("committed lane", self.lane == solo.lane),
            ];
            parts
                .into_iter()
                .filter(|&(_, same)| !same)
                .map(|(part, _)| format!("slot {slot} {part}"))
                .collect()
        }
    }

    /// A draft of the load's NextN layer for one slot's run, opened as (sd)'s
    /// is: each slot of a pass holds its own, as `app::mtp::pass_slots` takes
    /// them.
    fn d_open(s: &Session<Body>) -> Result<MtpDraft<Body>, GateError> {
        Ok(open_draft(s.model(), PrefillMode::Batch, StepMode::Eager)?)
    }

    /// `slot`'s drafted run from its reset, as (sd)'s starts: every id of
    /// `p` but the last through the draft's prompt call, then the last one
    /// drafted step ([`d_step`]).
    fn d_start(
        s: &mut Session<Body>,
        d: &mut MtpDraft<Body>,
        slot: usize,
        p: &[u32],
    ) -> Result<DRun, GateError> {
        s.select_slot(slot)?;
        s.reset()?;
        d.restart();
        let (&last, head) = p.split_last().ok_or("an empty prompt")?;
        runtime::Draft::prompt(d, s, head)?;
        let mut r = DRun::default();
        d_step(s, d, &mut r, last, false)?;
        Ok(r)
    }

    /// One drafted step of `last` on the selected slot, as the seat steps
    /// ([`drafted_step`]): its id appended, its logits kept when `logits`.
    fn d_step(
        s: &mut Session<Body>,
        d: &mut MtpDraft<Body>,
        r: &mut DRun,
        last: u32,
        logits: bool,
    ) -> Result<(), GateError> {
        d.before_step(s, last)?;
        let next = s.step(last, Want::Argmax)?.argmax();
        if logits {
            r.logits = s.model().logits()?;
        }
        runtime::Draft::stepped(d, s, last, next)?;
        r.ids.push(next);
        Ok(())
    }

    /// `slot` selected: its committed lane and position appended to `r`, a
    /// round's commit's.
    fn d_mark(s: &mut Session<Body>, slot: usize, r: &mut DRun) -> Result<(), GateError> {
        s.select_slot(slot)?;
        let m = s.model();
        r.lanes.push(m.body("stagger-draft")?.lane());
        r.positions.push(m.pos());
        Ok(())
    }

    /// `slot`'s run ended: a drafted step that reads its logits, then its
    /// stores' digests, position and committed lane.
    fn d_end(
        s: &mut Session<Body>,
        d: &mut MtpDraft<Body>,
        slot: usize,
        r: &mut DRun,
    ) -> Result<(), GateError> {
        s.select_slot(slot)?;
        let last = r.last()?;
        d_step(s, d, r, last, true)?;
        let m = s.model_mut();
        r.live = live_hash(m)?;
        r.whole = stores_hash(m)?;
        r.pos = m.pos();
        r.lane = m.body("stagger-draft")?.lane();
        Ok(())
    }

    /// The draft's proposal behind `last` on the selected slot: one id, as a
    /// verify of two rows reads.
    fn d_propose(
        s: &mut Session<Body>,
        d: &mut MtpDraft<Body>,
        last: u32,
    ) -> Result<[u32; PAIR], GateError> {
        let mut rows = [last; PAIR];
        let n = runtime::Draft::propose(d, s, last, &mut rows[1..])?;
        if n != PAIR - 1 {
            return Err(format!(
                "slot {}'s draft proposed {n} ids; a verify of {PAIR} rows reads {}",
                s.selected(),
                PAIR - 1
            )
            .into());
        }
        Ok(rows)
    }

    /// `p`'s solo drafted run on slot 0, a round a `forced` entry through the
    /// session's verify of one sequence — (sd)'s pass of one window written
    /// out ([`runtime::Speculative`]: the proposal, the verify of its two
    /// rows, the draft told the kept rows, the commit) — each round's kept
    /// rows the rule's ([`accepted_rows`]) or the entry's; then [`d_end`].
    fn h_solo(
        s: &mut Session<Body>,
        p: &[u32],
        forced: &[Option<usize>],
    ) -> Result<DRun, GateError> {
        let mut d = d_open(s)?;
        let mut r = d_start(s, &mut d, 0, p)?;
        for &f in forced {
            let pos = s.model().pos();
            let rows = d_propose(s, &mut d, r.last()?)?;
            let out = s.verify(rows)?;
            let kept = f.unwrap_or_else(|| accepted_rows(&rows, &out));
            d.record(pos, &rows, &out, kept)?;
            s.commit(kept)?;
            r.ids.extend_from_slice(&out[..kept]);
            r.rounds.push((true, kept));
            d_mark(s, 0, &mut r)?;
        }
        d_end(s, &mut d, 0, &mut r)?;
        Ok(r)
    }

    /// `a` on slot 0 and `b` on slot 1, each started under its own draft,
    /// then a round a `rounds` entry `(order, forced)`: both slots' proposals
    /// (each slot selected in `order`), their two rows each as one pass in
    /// `order` ([`Session::verify_slots`]), each slot's kept rows the rule's
    /// or `forced[slot]`, each draft told its own, the commit of both
    /// ([`Session::commit_slots`]); then [`d_end`] on each slot.
    fn h_pass(
        s: &mut Session<Body>,
        (a, b): (&[u32], &[u32]),
        rounds: &[([usize; 2], Option<[usize; 2]>)],
    ) -> Result<[DRun; 2], GateError> {
        let mut drafts = [d_open(s)?, d_open(s)?];
        let mut runs = [
            d_start(s, &mut drafts[0], 0, a)?,
            d_start(s, &mut drafts[1], 1, b)?,
        ];
        for &(order, forced) in rounds {
            let mut rows = [[0; PAIR]; 2];
            let mut pos0 = [0; 2];
            for slot in order {
                s.select_slot(slot)?;
                pos0[slot] = s.model().pos();
                rows[slot] = d_propose(s, &mut drafts[slot], runs[slot].last()?)?;
            }
            let pass = order.map(|slot| (slot, &rows[slot][..]));
            let out = s.verify_slots(&pass)?.ids;
            if out.len() != 2 * PAIR {
                return Err(
                    format!("a pass of {} rows read back {} ids", 2 * PAIR, out.len()).into(),
                );
            }
            let mut kept = [0; 2];
            for (i, slot) in order.into_iter().enumerate() {
                let got = &out[i * PAIR..(i + 1) * PAIR];
                let k = forced.map_or_else(|| accepted_rows(&rows[slot], got), |f| f[slot]);
                drafts[slot].record(pos0[slot], &rows[slot], got, k)?;
                runs[slot].ids.extend_from_slice(&got[..k]);
                runs[slot].rounds.push((true, k));
                kept[i] = k;
            }
            s.commit_slots(&kept)?;
            for slot in order {
                d_mark(s, slot, &mut runs[slot])?;
            }
        }
        for (slot, (d, r)) in drafts.iter_mut().zip(&mut runs).enumerate() {
            d_end(s, d, slot, r)?;
        }
        Ok(runs)
    }

    /// Row order 0,1 on even rounds and 1,0 on odd ones.
    fn h_order(round: usize) -> [usize; 2] {
        if round.is_multiple_of(2) {
            [0, 1]
        } else {
            [1, 0]
        }
    }

    /// Each slot's kept rows a round, "slot 0 [..], slot 1 [..]".
    fn h_kept(runs: &[DRun; 2]) -> String {
        let kept = |r: &DRun| r.rounds.iter().map(|&(_, k)| k).collect::<Vec<_>>();
        format!("slot 0 {:?}, slot 1 {:?}", kept(&runs[0]), kept(&runs[1]))
    }

    /// (h1) in `mode` (module doc): [`H_ROUNDS`] rounds of both slots as one
    /// pass, each slot against its solo run `solos[slot]`.
    fn h1_bits(
        s: &mut Session<Body>,
        (a, b): (&[u32], &[u32]),
        solos: &[DRun; 2],
        mode: StepMode,
    ) -> Result<bool, GateError> {
        s.model_mut().set_mode(mode);
        let rounds: Vec<_> = (0..H_ROUNDS).map(|r| (h_order(r), None)).collect();
        let runs = h_pass(s, (a, b), &rounds)?;
        let mut off = runs[0].off(0, &solos[0]);
        off.extend(runs[1].off(1, &solos[1]));
        let whole = runs.iter().zip(solos).all(|(r, w)| r.whole == w.whole);
        let pass = off.is_empty();
        println!(
            "stagger-draft (h1) interleave {mode:?}: {H_ROUNDS} rounds of both slots' {PAIR} rows \
             as one pass (row order 0,1 then 1,0 in turn), kept {}, then a drafted step each: {}; \
             the whole stores the solo runs' {whole} {}",
            h_kept(&runs),
            if pass {
                "each slot's ids, kept rows, committed lanes and positions a round, last logits, \
                 live stores, position and lane its solo run's"
                    .to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            verdict(pass)
        );
        Ok(pass)
    }

    /// (h2) (module doc): the forced rounds [`H_FORCED`], then one by the
    /// rule, against each slot's solo run of the same counts.
    fn h2_kept(s: &mut Session<Body>, (a, b): (&[u32], &[u32])) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let forced = |slot: usize| -> Vec<Option<usize>> {
            H_FORCED
                .iter()
                .map(|f| Some(f[slot]))
                .chain([None])
                .collect()
        };
        let solos = [h_solo(s, a, &forced(0))?, h_solo(s, b, &forced(1))?];
        let rounds: Vec<_> = H_FORCED
            .iter()
            .enumerate()
            .map(|(r, &f)| (h_order(r), Some(f)))
            .chain([(h_order(H_FORCED.len()), None)])
            .collect();
        let runs = h_pass(s, (a, b), &rounds)?;
        let mut off = Vec::new();
        for (slot, (run, p)) in runs.iter().zip([a, b]).enumerate() {
            let mut at = u32::try_from(p.len())?;
            for (r, &(_, kept)) in run.rounds.iter().enumerate() {
                at += u32::try_from(kept)?;
                if run.positions.get(r) != Some(&at) {
                    off.push(format!(
                        "slot {slot} at {:?} after round {r}, want {at}",
                        run.positions.get(r)
                    ));
                }
            }
            off.extend(run.off(slot, &solos[slot]));
        }
        let whole = runs.iter().zip(&solos).all(|(r, w)| r.whole == w.whole);
        let pass = off.is_empty();
        println!(
            "stagger-draft (h2) forced keeps: (slot 0, slot 1) kept {H_FORCED:?} forced, then a \
             round by the rule, kept {}: {}; the whole stores the solo runs' {whole} {}",
            h_kept(&runs),
            if pass {
                "each slot after every round at its first position plus its kept rows, and its \
                 ids, kept rows, committed lanes and positions a round, last logits, live stores, \
                 position and lane its solo run's of the same counts"
                    .to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            verdict(pass)
        );
        Ok(pass)
    }

    /// An (h3) arm's pass: the model's outcome, inside the arm's own setup's.
    type HPass = Result<Result<SlotsOut, GpuError>, GateError>;

    /// One (h3) pass that must be refused, both slots prompted afresh and
    /// their prompts' argmaxes given to `rows`: the pass `run` makes of the
    /// rows refused by the body with every one of `says` in its words, no
    /// position moved. A pass that ran is committed whole before the line
    /// prints, so the arms after it start from no pass waiting.
    fn h3_case(
        s: &mut Session<Body>,
        (a, b): (&[u32], &[u32]),
        what: &str,
        rows: impl Fn([u32; 2]) -> Vec<(usize, Vec<u32>)>,
        run: impl FnOnce(&mut Glm5nextModel, &[(usize, &[u32])]) -> HPass,
        says: &[&str],
    ) -> Result<bool, GateError> {
        let g = g_prompted(s.model_mut(), (a, b))?;
        let rows = rows([g[0].ids[0], g[1].ids[0]]);
        let pass: Vec<(usize, &[u32])> = rows.iter().map(|(slot, r)| (*slot, &r[..])).collect();
        let before = slot_positions(s.model_mut())?;
        let r = run(s.model_mut(), &pass)?;
        if r.is_ok() {
            let whole: Vec<usize> = rows.iter().map(|(_, r)| r.len()).collect();
            s.model_mut().commit_slots(&whole)?;
        }
        let named = refused_saying(&r, GLM_BODY, says);
        let stood = r.is_err() && slot_positions(s.model_mut())? == before;
        println!(
            "stagger-draft (h3) {what}: {}; refused by name {named}, both positions unmoved \
             {stood} {}",
            outcome(&r),
            verdict(named && stood)
        );
        Ok(named && stood)
    }

    /// (h3) (module doc): the drafted pass's refusals, a line an arm.
    fn h3_refusals(
        s: &mut Session<Body>,
        inputs: &PlanInputs,
        (a, b): (&[u32], &[u32]),
    ) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let both = |t: [u32; 2]| vec![(0, vec![t[0]; PAIR]), (1, vec![t[1]; PAIR])];
        let verify =
            |m: &mut Glm5nextModel, p: &[(usize, &[u32])]| -> HPass { Ok(m.verify_slots(p)) };
        let mut ok = h3_waiting(s, (a, b))?;
        ok &= h3_case(
            s,
            (a, b),
            "a pass of slot 0's two rows and slot 1's one",
            |t| vec![(0, vec![t[0]; PAIR]), (1, vec![t[1]])],
            verify,
            &["slot 1's 1 rows in a pass of several slots", "its verify's"],
        )?;
        ok &= h3_case(
            s,
            (a, b),
            "a pass of slot 0's three rows and slot 1's one",
            |t| vec![(0, vec![t[0]; PAIR + 1]), (1, vec![t[1]])],
            verify,
            &["slot 0's 3 rows in a pass of several slots", "its verify's"],
        )?;
        ok &= h3_kept(s, (a, b))?;
        ok &= h3_case(
            s,
            (a, b),
            "a pass with the taps armed",
            both,
            |m, p| {
                set_taps(m, true)?;
                let r = m.verify_slots(p);
                set_taps(m, false)?;
                m.set_mode(StepMode::Graph);
                Ok(r)
            },
            &["a pass of several slots with the taps armed"],
        )?;
        let dir = std::env::temp_dir().join(format!("gate_glm5next_e2e-h3-{}", std::process::id()));
        ok &= h3_case(
            s,
            (a, b),
            "a pass with a route trace attached",
            both,
            |m, p| {
                let model = PathBuf::from(glm5next_tier::model_path()?);
                attach_trace(m, "stagger-draft", (&dir, model), inputs)?;
                let r = m.verify_slots(p);
                drop(
                    m.body_parts("stagger-draft")?
                        .2
                        .hybrid_mut()
                        .take_route_trace(),
                );
                std::fs::remove_dir_all(&dir)?;
                Ok(r)
            },
            &["a pass of several slots with a route trace attached"],
        )?;
        ok &= h3_cut(s, (a, b))?;
        Ok(ok)
    }

    /// (h3)'s first arm: while a pass of both slots' two rows waits for its
    /// commit, a step, a select, a prompt call and a cut each refused by
    /// name, the live slot standing past its rows; the commit of both then
    /// standing each slot past its rows.
    fn h3_waiting(s: &mut Session<Body>, (a, b): (&[u32], &[u32])) -> Result<bool, GateError> {
        let g = g_prompted(s.model_mut(), (a, b))?;
        let t = [g[0].ids[0], g[1].ids[0]];
        let before = slot_positions(s.model_mut())?;
        let ran = s
            .model_mut()
            .verify_slots(&[(0, &[t[0]; PAIR][..]), (1, &[t[1]; PAIR][..])]);
        if let Err(e) = &ran {
            println!(
                "stagger-draft (h3) a pass of both slots waiting for its commit: the pass \
                 itself: \"{e}\" FAIL"
            );
            return Ok(false);
        }
        let m = s.model_mut();
        let rows = u32::try_from(PAIR)?;
        let waits = "waits for its commit";
        let step = m.step(&[t[0]]);
        let select = m.select_slot(1);
        let prompt = feed(m, &[t[0]]);
        let cut = m.rollback(before[0]);
        let arms = [
            (
                "a step",
                refused_by(&step, "GpuModel::step", waits),
                outcome(&step),
            ),
            (
                "a select",
                refused_by(&select, "GpuModel::select_slot", waits),
                outcome(&select),
            ),
            (
                "a prompt call",
                // A prompt call opens its residency pass first, and the
                // model's boundary refuses it while the slots wait.
                refused_by(&prompt, "GpuModel::pass_boundary", waits),
                outcome(&prompt),
            ),
            (
                "a cut",
                refused_by(&cut, "GpuModel::rollback", waits),
                outcome(&cut),
            ),
        ];
        let live = (m.selected(), m.pos()) == (0, before[0] + rows);
        m.commit_slots(&[PAIR, PAIR])?;
        let after = slot_positions(m)? == [before[0] + rows, before[1] + rows];
        let named = arms.iter().all(|&(_, n, _)| n);
        let pass = named && live && after;
        println!(
            "stagger-draft (h3) a pass of both slots waiting for its commit: {}; slot 0 still \
             selected, past its rows {live}; the commit of both rows stands each slot past them \
             {after} {}",
            arms.iter()
                .map(|(what, n, o)| format!("{what} {o} refused by name {n}"))
                .collect::<Vec<_>>()
                .join(", "),
            verdict(pass)
        );
        Ok(pass)
    }

    /// A slot's side a pass could move: its position, and its draft store's
    /// held rows and the store read back at them.
    type DSide = (u32, usize, (Vec<u16>, Vec<u16>));

    /// Slot 0's and slot 1's [`DSide`], slot 1 selected after.
    fn d_sides(s: &mut Session<Body>) -> Result<[DSide; 2], GateError> {
        let mut side = |slot: usize| -> Result<DSide, GateError> {
            s.select_slot(slot)?;
            let m = s.model_mut();
            let held = m
                .body("stagger-draft")?
                .nextn()
                .ok_or("the drafted slots' load holds no NextN layer")?
                .held();
            Ok((m.pos(), held, nextn_store(m, held)?))
        };
        Ok([side(0)?, side(1)?])
    }

    /// (h3)'s kept-pass arm: both slots started under their own drafts, then
    /// a pass of both slots' two rows that keeps every row
    /// (`GpuModel::step_slots`) refused by name — a NextN load's pass is a
    /// verify, its kept rows the drafts' to name — before anything is
    /// planned: each slot then selected without a refusal (no lanes left
    /// waiting), its position and draft store as they stood.
    fn h3_kept(s: &mut Session<Body>, (a, b): (&[u32], &[u32])) -> Result<bool, GateError> {
        let mut drafts = [d_open(s)?, d_open(s)?];
        let t = [
            d_start(s, &mut drafts[0], 0, a)?.last()?,
            d_start(s, &mut drafts[1], 1, b)?.last()?,
        ];
        let before = d_sides(s)?;
        s.select_slot(0)?;
        let m = s.model_mut();
        let r = m.step_slots(&[(0, &[t[0]; PAIR][..]), (1, &[t[1]; PAIR][..])]);
        let named = refused_by(&r, GLM_BODY, "a pass of several slots on a NextN load");
        // From slot 0, selecting 1 then 0 runs two exchanges, each refused
        // while the live sequence's lanes wait.
        let selects = [m.select_slot(1), m.select_slot(0)];
        let selected = selects.iter().all(Result::is_ok);
        let said = selects.map(|r| r.map_or_else(|e| format!("\"{e}\""), |()| "ok".to_string()));
        let stood = selected && d_sides(s)? == before;
        println!(
            "stagger-draft (h3) a pass of both slots' {PAIR} rows keeping every row \
             (GpuModel::step_slots): {}; refused by name {named}; slot 1 then slot 0 selected: \
             {}; both positions and draft stores as they stood {stood} {}",
            outcome(&r),
            said.join(", "),
            verdict(named && selected && stood)
        );
        Ok(named && selected && stood)
    }

    /// (h3)'s last arm: slot 1 cut back to its prompt call's checkpoint and
    /// left waiting, then a pass of both slots' two rows: the pass carries
    /// the cut out from slot 1's own checkpoints — both slots' rows, live
    /// stores and positions after the commit their solo verifies' from the
    /// same states, slot 1's from the same cut.
    fn h3_cut(s: &mut Session<Body>, (a, b): (&[u32], &[u32])) -> Result<bool, GateError> {
        let (&b_last, _) = b.split_last().ok_or("an empty prompt")?;
        let at = u32::try_from(b.len() - 1)?;
        let solo = |s: &mut Session<Body>, rows: [u32; PAIR]| -> Result<_, GateError> {
            let out = s.verify(rows)?;
            s.commit(accepted_rows(&rows, &out))?;
            let m = s.model_mut();
            Ok((out, live_hash(m)?, m.pos()))
        };
        s.select_slot(0)?;
        s.reset()?;
        let t0 = server_start(s.model_mut(), a)?;
        let rows = [[t0; PAIR], [b_last; PAIR]];
        let want0 = solo(s, rows[0])?;
        s.select_slot(1)?;
        s.reset()?;
        server_start(s.model_mut(), b)?;
        s.model_mut().rollback(at)?;
        let want1 = solo(s, rows[1])?;
        let g = g_prompted(s.model_mut(), (a, b))?;
        s.select_slot(1)?;
        let kept = s.model().body("stagger-draft")?.kept(at, s.model().pos());
        s.model_mut().rollback(at)?;
        let out = s.verify_slots(&[(0, &rows[0][..]), (1, &rows[1][..])])?.ids;
        let got = |slot: usize| out.get(slot * PAIR..(slot + 1) * PAIR).unwrap_or_default();
        s.commit_slots(&[
            accepted_rows(&rows[0], got(0)),
            accepted_rows(&rows[1], got(1)),
        ])?;
        let mut off = Vec::new();
        for (slot, want) in [want0, want1].iter().enumerate() {
            s.select_slot(slot)?;
            let m = s.model_mut();
            if got(slot) != want.0 {
                off.push(format!(
                    "slot {slot}'s rows {:?} (solo {:?})",
                    got(slot),
                    want.0
                ));
            }
            if (live_hash(m)?, m.pos()) != (want.1, want.2) {
                off.push(format!("slot {slot}'s live stores or position"));
            }
        }
        if g[0].ids[0] != t0 {
            off.push(format!(
                "slot 0's prompt argmax {} (solo {t0})",
                g[0].ids[0]
            ));
        }
        let pass = kept.at == at && off.is_empty();
        println!(
            "stagger-draft (h3) a cut left waiting on slot 1 alone: cut to {at} (kept({at}) = \
             {kept}), then a pass of both slots' {PAIR} rows: {} {}",
            if off.is_empty() {
                "it carries the cut out from slot 1's own checkpoints: both slots' rows, live \
                 stores and positions after the commit their solo verifies' from the same states"
                    .to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            verdict(pass)
        );
        Ok(pass)
    }

    /// (h4) (module doc): the four-row pass's capture against the verify
    /// pair's, each replayed after the other's capture.
    fn h4_walk(s: &mut Session<Body>, (a, b): (&[u32], &[u32])) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let m = s.model_mut();
        let sa = g_solo(m, a, 4, &[])?;
        let sb = g_solo(m, b, 2, &[])?;
        let g = g_prompted(m, (a, b))?;
        m.select_slot(0)?;
        let pos = m.pos();
        let pair_nodes = m.capture_rows::<PAIR>()?;
        let pass_nodes = m.capture_slots(&[(0, PAIR), (1, PAIR)])?;
        let verify = match m.step_rows([g[0].ids[0], sa.ids[1]]) {
            Ok(ids) => ids,
            Err(e) => {
                println!(
                    "stagger-draft (h4) walk: the captured four-row pass holds {pass_nodes} \
                     nodes, the verify pair {pair_nodes}; the pair replayed after the pass's \
                     capture: \"{e}\" FAIL"
                );
                return Ok(false);
            }
        };
        let verify_logits: Vec<u64> = m
            .rows_logits::<PAIR>()?
            .iter()
            .map(|l| Fnv1a64::default().f32s(l).value())
            .collect();
        m.rollback(pos + u32::try_from(PAIR)?)?;
        m.keep_rows(KeptRows::prefix(PAIR), PassKind::Pair)?;
        let recaptured = m.capture_rows::<PAIR>()?;
        let rows = [[sa.ids[2], sa.ids[3]], [g[1].ids[0], sb.ids[1]]];
        let replay = match m.verify_slots(&[(0, &rows[0][..]), (1, &rows[1][..])]) {
            Ok(out) => out,
            Err(e) => {
                println!(
                    "stagger-draft (h4) walk: the pass replayed after the pair's re-capture: \
                     \"{e}\" FAIL"
                );
                return Ok(false);
            }
        };
        let pass_logits: Vec<u64> = m
            .slots_logits()?
            .iter()
            .map(|l| Fnv1a64::default().f32s(l).value())
            .collect();
        m.commit_slots(&[PAIR, PAIR])?;
        let nodes = pass_nodes == 2 * pair_nodes && recaptured == pair_nodes;
        let verify_ok = verify[..] == sa.ids[1..3] && verify_logits[..] == sa.logits[1..3];
        let want = [sa.ids[3], sa.ids[4], sb.ids[1], sb.ids[2]];
        let pass_ok = replay.ids == want
            && pass_logits[..] == [sa.logits[3], sa.logits[4], sb.logits[1], sb.logits[2]];
        let ok = nodes && verify_ok && pass_ok;
        println!(
            "stagger-draft (h4) walk: the captured four-row pass holds {pass_nodes} nodes (want \
             twice the verify pair's {pair_nodes}; the pair again {recaptured}); the pair \
             replayed after the pass's capture: ids {verify:?} (solo {:?}), logits {verify_ok}; \
             the pass replayed after the pair's re-capture: ids {:?} (solo {want:?}), logits \
             {pass_ok} {}",
            &sa.ids[1..3],
            replay.ids,
            verdict(ok)
        );
        Ok(ok)
    }

    /// (h1)-(h4) on a load of (sd)'s plan (module doc): each slot's solo run
    /// first, then the clauses, each from fresh resets of the slots it runs.
    fn stagger_draft(
        s: &mut Session<Body>,
        inputs: &PlanInputs,
        (a, b): (&[u32], &[u32]),
    ) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let t = Instant::now();
        let solos = [
            h_solo(s, a, &[None; H_ROUNDS])?,
            h_solo(s, b, &[None; H_ROUNDS])?,
        ];
        elapsed("(h) solo runs", &t);
        let mut ok = true;
        for mode in [StepMode::Graph, StepMode::Eager] {
            ok &= clause_timed("slots", &format!("(h1) interleave {mode:?}"), || {
                h1_bits(s, (a, b), &solos, mode)
            });
        }
        ok &= clause_timed("slots", "(h2) forced keeps", || h2_kept(s, (a, b)));
        ok &= clause_timed("slots", "(h3) refusals", || h3_refusals(s, inputs, (a, b)));
        ok &= clause_timed("slots", "(h4) walk", || h4_walk(s, (a, b)));
        ok &= clause_timed("slots", "(h5) round limits", || h5_round_limits(s, [a, b]));
        Ok(ok)
    }

    /// Four drafted windows use legal passes and return the same ids as
    /// each window run independently.
    fn h5_round_limits(s: &mut Session<Body>, prompts: [&[u32]; 2]) -> Result<bool, GateError> {
        s.add_slots(H_SLOTS)?;
        let mut ok = true;
        for mode in [StepMode::Eager, StepMode::Graph] {
            s.model_mut().set_mode(mode);
            let mut expected = Vec::new();
            for slot in 0..H_SLOTS {
                let r = h_solo(s, prompts[slot % prompts.len()], &[None])?;
                expected.push(r.ids[1..r.ids.len() - 1].to_vec());
            }
            let mut drafts = Vec::new();
            let mut lasts = Vec::new();
            for slot in 0..H_SLOTS {
                let mut d = d_open(s)?;
                let r = d_start(s, &mut d, slot, prompts[slot % prompts.len()])?;
                lasts.push(r.last()?);
                drafts.push(d);
            }
            let mut outs = vec![Vec::new(); drafts.len()];
            let mut windows: Vec<_> = drafts
                .iter_mut()
                .zip(&mut outs)
                .enumerate()
                .map(|(slot, (draft, out))| app::mtp::SlotWindow {
                    slot,
                    last: lasts[slot],
                    depth: 1,
                    draft,
                    out,
                    draw: None,
                })
                .collect();
            let (commits, passes) = app::mtp::pass_slots(s, &mut windows)?;
            let same = outs == expected
                && passes == 2
                && s.selected() == 0
                && commits.len() == drafts.len();
            println!(
                "stagger-draft (h5) {mode:?} four windows passes={passes} solo_ids={} {}",
                outs == expected,
                verdict(same)
            );
            ok &= same;
        }
        Ok(ok)
    }

    /// Which clauses a run takes.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Only {
        /// Every clause but (h1)-(h4), on both loads.
        All,
        /// The load at [`CTX`], (pb-long) included.
        Main,
        /// The prompt batch's load at [`CTX_PP`].
        Pp,
        /// (pb-long) alone, on a load at [`CTX`].
        PpLong,
        /// (s) and (v) alone, on a load at [`CTX`].
        Verify,
        /// (k) alone, on a load at [`CTX`].
        Keep,
        /// (slots) alone, on their loads at [`SLOT_CTX`].
        Slots,
        /// (g1)-(g5) alone, on their two loads at [`SLOT_CTX`] (the NextN
        /// load's (g5) runs with (slots)).
        Stagger,
        /// (h1)-(h4), on the NextN load at [`SLOT_CTX`]: no other run takes
        /// them.
        StaggerDraft,
        /// (im) alone, on a load at [`CTX`] on the batch feed: the fixture's media rows against
        /// mainline's sets.
        Media,
        /// (sm) alone, on a load at [`CTX`] on the batch feed: the serve seat's media call on our
        /// tower's rows against the body's own (the `vision` feature).
        MediaSeat,
        /// Fully resident NVFP4 routed stacks, without host views.
        Hostless,
        /// (rr) alone, on its load at [`SLOT_CTX`].
        Repeat,
    }

    impl Only {
        /// Whether the run takes the load at [`CTX`]'s clauses.
        fn runs_main(self) -> bool {
            matches!(self, Only::All | Only::Main)
        }
    }

    /// Which of (t)'s step sets the load at [`CTX`] runs.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum StepSets {
        /// All four.
        All,
        /// [`STEP4`] and [`STEP4_EVERY_NODE`].
        Short,
        /// [`D1K`] and [`D3K_DSA`].
        Long,
    }

    impl StepSets {
        fn name(self) -> &'static str {
            match self {
                StepSets::All => "all",
                StepSets::Short => "short",
                StepSets::Long => "long",
            }
        }

        /// Whether the set is taken: the 4-token sets are the short ones.
        fn takes(self, name: &str) -> bool {
            let short = step_set_table().iter().any(|row| row.2 && row.0.0 == name);
            match self {
                StepSets::All => true,
                StepSets::Short => short,
                StepSets::Long => !short,
            }
        }
    }

    /// `--step-sets short|long|all`, `all` when absent; refused beside an
    /// `--only` that runs no load at [`CTX`]'s clauses.
    fn step_sets(only: Only) -> Result<StepSets, GateError> {
        let sets = match word_after("--step-sets") {
            None => return Ok(StepSets::All),
            Some(w) => match w.as_deref() {
                Some("all") => StepSets::All,
                Some("short") => StepSets::Short,
                Some("long") => StepSets::Long,
                other => {
                    return Err(format!("--step-sets is short, long or all, not {other:?}").into());
                }
            },
        };
        if !only.runs_main() {
            return Err(
                "--step-sets names the step sets of the load at CTX: it goes with \
                        --only main or no --only"
                    .into(),
            );
        }
        Ok(sets)
    }

    /// `--only main`, `--only pp`, `--only pplong`, `--only verify`, `--only
    /// keep`, `--only slots`, `--only stagger`, `--only stagger-draft`,
    /// `--only media`, `--only media-seat`, `--only hostless`, `--only repeat`, or every clause.
    fn only() -> Result<Only, GateError> {
        match word_after("--only") {
            None => Ok(Only::All),
            Some(w) => match w.as_deref() {
                Some("hostless") => Ok(Only::Hostless),
                Some("main") => Ok(Only::Main),
                Some("pp") => Ok(Only::Pp),
                Some("pplong") => Ok(Only::PpLong),
                Some("verify") => Ok(Only::Verify),
                Some("keep") => Ok(Only::Keep),
                Some("slots") => Ok(Only::Slots),
                Some("stagger") => Ok(Only::Stagger),
                Some("stagger-draft") => Ok(Only::StaggerDraft),
                Some("media") => Ok(Only::Media),
                Some("media-seat") => Ok(Only::MediaSeat),
                Some("repeat") => Ok(Only::Repeat),
                other => Err(format!(
                    "--only is main, pp, pplong, verify, keep, slots, stagger, stagger-draft, \
                     media, media-seat, hostless or repeat, not {other:?}"
                )
                .into()),
            },
        }
    }

    /// A synthetic one-layer KDA trunk whose routed stacks are `routed` blocks,
    /// every expert on the card.
    fn hostless_fixture(routed: GgmlType) -> Result<PathBuf, GateError> {
        use gguf::Value;
        let mut kvs = vec![
            (
                gguf::GENERAL_ARCHITECTURE.into(),
                Value::String("glm5next".into()),
            ),
            ("tokenizer.ggml.pre".into(), Value::String("glm4".into())),
        ];
        for (key, value) in [
            ("block_count", 1),
            ("nextn_predict_layers", 0),
            ("embedding_length", 256),
            ("vocab_size", 32),
            ("context_length", 1024),
            ("feed_forward_length", 256),
            ("leading_dense_block_count", 0),
            ("attention.head_count", 2),
            ("attention.q_lora_rank", 128),
            ("attention.kv_lora_rank", 512),
            ("attention.key_length", 512),
            ("attention.value_length", 512),
            ("attention.key_length_mla", 128),
            ("attention.value_length_mla", 128),
            ("rope.dimension_count", 0),
            ("ssm.conv_kernel", 4),
            ("kda.head_dim", 128),
            ("attention.indexer.head_count", 32),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 16),
            ("attention.indexer.kpool", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.sinkhorn_iterations", 20),
            ("expert_count", 288),
            ("expert_used_count", 8),
            ("expert_group_count", 1),
            ("expert_group_used_count", 1),
            ("expert_gating_func", 2),
            ("expert_feed_forward_length", 256),
            ("expert_shared_feed_forward_length", 256),
            ("expert_shared_count", 1),
        ] {
            kvs.push((format!("glm5next.{key}"), Value::U32(value)));
        }
        kvs.push((
            "glm5next.attention.head_count_kv".into(),
            Value::Array(vec![Value::I32(0)]),
        ));
        kvs.push(("glm5next.expert_weights_norm".into(), Value::Bool(true)));
        for (key, value) in [
            ("attention.layer_norm_rms_epsilon", 1e-5),
            ("attention.layer_norm_epsilon", 1e-6),
            ("kda.gate_lower_bound", -5.0),
            ("hyper_connection.epsilon", 1e-6),
            ("expert_weights_scale", 2.5),
            ("swiglu_clamp_exp", 10.0),
            ("swiglu_clamp_shexp", 10.0),
        ] {
            kvs.push((format!("glm5next.{key}"), Value::F32(value)));
        }
        let mut decls = Vec::new();
        let mut add =
            |name: String, dims: Vec<u64>, ty: GgmlType, value: f32| -> Result<(), GateError> {
                let (_, block, size) =
                    gguf::ggml_type_info(ty.as_u32()).ok_or("hostless: no type info")?;
                let len = usize::try_from(
                    gguf::tensor_bytes(block, size, &dims)
                        .ok_or("hostless: tensor size overflow")?,
                )?;
                // A nonzero quantized tensor holds finite blocks: Q8_0 with a small scale
                // and varied quants, NVFP4 with one finite scale and value byte throughout.
                let bytes = match ty {
                    GgmlType::F32 => (0..len / 4).flat_map(|_| value.to_le_bytes()).collect(),
                    _ if value == 0.0 => vec![0; len],
                    GgmlType::Q8_0 => (0..len / 34)
                        .flat_map(|b| {
                            let mut blk = [0u8; 34];
                            blk[..2].copy_from_slice(&0x2400u16.to_le_bytes());
                            for (k, q) in blk[2..].iter_mut().enumerate() {
                                *q = ((((b * 31 + k * 7) % 61) as i8) - 30) as u8;
                            }
                            blk
                        })
                        .collect(),
                    _ => vec![0x22; len],
                };
                decls.push((name, dims, ty, bytes));
                Ok(())
            };
        for (name, dims) in [
            ("blk.0.attn_q.weight", vec![256, 256]),
            ("blk.0.attn_k.weight", vec![256, 256]),
            ("blk.0.attn_v.weight", vec![256, 256]),
            ("blk.0.attn_output.weight", vec![256, 256]),
            ("blk.0.ssm_f_a.weight", vec![256, 128]),
            ("blk.0.ssm_g_a.weight", vec![256, 128]),
            ("blk.0.ssm_f_b.weight", vec![128, 256]),
            ("blk.0.ssm_g_b.weight", vec![128, 256]),
            ("blk.0.ffn_gate_shexp.weight", vec![256, 256]),
            ("blk.0.ffn_up_shexp.weight", vec![256, 256]),
            ("blk.0.ffn_down_shexp.weight", vec![256, 256]),
            ("blk.0.ssm_beta.weight", vec![256, 2]),
            ("blk.0.hc_attn_fn.weight", vec![1024, 24]),
            ("blk.0.hc_ffn_fn.weight", vec![1024, 24]),
        ] {
            add(name.into(), dims, GgmlType::Q8_0, 0.0)?;
        }
        for name in ["token_embd.weight", "output.weight"] {
            add(name.into(), vec![256, 32], GgmlType::Q8_0, 1.0)?;
        }
        for (name, dims, value) in [
            ("output_norm.weight", vec![256], 1.0),
            ("blk.0.attn_norm.weight", vec![256], 1.0),
            ("blk.0.ffn_norm.weight", vec![256], 1.0),
            ("blk.0.ssm_norm.weight", vec![128], 1.0),
            ("blk.0.ssm_conv1d_q.weight", vec![4, 1, 256], 0.0),
            ("blk.0.ssm_conv1d_k.weight", vec![4, 1, 256], 0.0),
            ("blk.0.ssm_conv1d_v.weight", vec![4, 1, 256], 0.0),
            ("blk.0.ssm_a", vec![2], -5.0),
            ("blk.0.ssm_dt.bias", vec![256], -1.0),
            ("blk.0.ffn_gate_inp.weight", vec![256, 288], 0.0),
            ("blk.0.exp_probs_b.bias", vec![288], 0.0),
            ("blk.0.hc_attn_scale.weight", vec![3], 1.0),
            ("blk.0.hc_ffn_scale.weight", vec![3], 1.0),
            ("blk.0.hc_attn_base.weight", vec![24], 0.0),
            ("blk.0.hc_ffn_base.weight", vec![24], 0.0),
        ] {
            add(name.into(), dims, GgmlType::F32, value)?;
        }
        for name in model::arch::names::routed_stacks(0) {
            add(name.clone(), vec![256, 256, 288], routed, 1.0)?;
            if routed != GgmlType::NVFP4 {
                continue;
            }
            add(
                format!(
                    "{}.scale",
                    name.strip_suffix(".weight")
                        .ok_or("hostless: stack suffix")?
                ),
                vec![288],
                GgmlType::F32,
                1.0,
            )?;
        }
        let dir = std::env::temp_dir().join(format!("gate-glm-hostless-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("hostless-{routed:?}.gguf"));
        bloomery_gpu_gates::write_gguf(&path, &kvs, &decls)?;
        println!("hostless: model={}", path.display());
        Ok(path)
    }

    /// Opens `path` on one card under `host`: whether the load holds no host view,
    /// the model, stepped through `ids` in `mode` when one is given, and its inputs.
    fn hostless_open(
        path: &std::path::Path,
        host: bloomery_levers::HostCfg,
        slots: usize,
        ids: &[u32],
        mode: Option<StepMode>,
    ) -> Result<(bool, Glm5nextModel, PlanInputs), GateError> {
        let file = Split::open(path)?;
        let inputs = PlanInputs::read(&file)?;
        let machine = slot_machine(&inputs, slots)?;
        let plan = inputs.plan_slots(
            &machine,
            SLOT_CTX as u64,
            &PlanLevers::default(),
            KdaLanes::One,
            slots,
        )?;
        if plan.host.experts != 0 || plan.n_l != [288] {
            return Err("hostless: the fixture must hold every routed expert on the card".into());
        }
        let mut m = Body::open_placed_slots(
            file,
            &plan,
            &inputs,
            0,
            host,
            Residency::Off,
            KdaLanes::One,
            slots,
        )?;
        let no_views = {
            let (_, _, body) = m.body_parts("hostless")?;
            body.hybrid_mut().host_mut().is_empty()
        };
        if let Some(mode) = mode {
            m.set_mode(mode);
            for &id in ids {
                m.step(&[id])?;
            }
        }
        Ok((no_views, m, inputs))
    }

    /// A route trace's load of `path` ([`hostless_open`] under `host` with `route_trace` set):
    /// the trace attached, `ids` run by eager steps as one prompt call, then the trace finished
    /// and read back. Whether the load holds no host view, the model and the set on disk.
    fn traced_open(
        path: &std::path::Path,
        host: bloomery_levers::HostCfg,
        ids: &[u32],
    ) -> Result<(bool, Glm5nextModel, TraceSet), GateError> {
        let (no_views, mut m, inputs) = hostless_open(
            path,
            bloomery_levers::HostCfg {
                route_trace: true,
                ..host
            },
            1,
            ids,
            None,
        )?;
        let dir =
            std::env::temp_dir().join(format!("gate-glm-hostless-trace-{}", std::process::id()));
        attach_trace(&mut m, "hostless", (&dir, path.to_path_buf()), &inputs)?;
        m.body_parts("hostless")?
            .2
            .hybrid_mut()
            .route_prompt(0, ids.len())?;
        m.set_mode(StepMode::Eager);
        for &id in ids {
            m.step(&[id])?;
        }
        m.body_parts("hostless")?
            .2
            .hybrid_mut()
            .take_route_trace()
            .ok_or("hostless: the route trace left the tier")?
            .finish()?;
        let set = TraceSet::read(&dir)?;
        std::fs::remove_dir_all(&dir)?;
        Ok((no_views, m, set))
    }

    /// Fully card-resident routed layers: an NVFP4 trunk opens without a host view
    /// and its eager, graph and batched prompt paths agree; a K-quant trunk opens
    /// without one too; and a load for a route trace keeps its host leg, which
    /// writes the trace, without a host view, so an NVFP4 and a K-quant trunk both
    /// open for one, record every step's routing on the card and give the same
    /// logits.
    fn hostless(levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        tier::sc("hostless NVFP4 placed load and generation")?;
        let path = hostless_fixture(GgmlType::NVFP4)?;
        let ids = [1, 2, 3, 4];
        let (no_views, mut m, inputs) = hostless_open(&path, levers.host(), 3, &ids, None)?;
        let mut outputs = Vec::new();
        for mode in [StepMode::Eager, StepMode::Graph] {
            m.reset()?;
            m.set_mode(mode);
            for &id in &ids {
                m.step(&[id])?;
            }
            outputs.push(m.logits()?);
        }
        let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
        let ([host_ops], _) = count_kinds(&m.step_graph_nodes()?, [memop]);
        m.reset()?;
        let token = prefill(&mut m, &ids)?;
        let logits = m.logits()?;
        let ok = no_views
            && host_ops == 0
            && same_bits(&outputs[0], &outputs[1])
            && same_bits(&outputs[0], &logits)
            && logits.iter().all(|v| v.is_finite())
            && token < inputs.hp.n_vocab as u32;
        let next = m.step(&[token])?;
        let generated =
            next < inputs.hp.n_vocab as u32 && m.logits()?.iter().all(|v| v.is_finite());
        println!(
            "hostless: nvfp4 no_host_views={no_views} host_memops={host_ops} eager=graph=batch finite logits tokens={token},{next} {}",
            verdict(ok && generated)
        );
        m.add_slots(3)?;
        let rows = [(0, &ids[..1]), (1, &ids[..1]), (2, &ids[..1])];
        let captures = m.capture_slots(&[(0, 1), (1, 1), (2, 1)]);
        let steps = m.step_slots(&rows);
        let verifies = m.verify_slots(&rows);
        let limits_ok = [
            captures.map(|_| ()),
            steps.map(|_| ()),
            verifies.map(|_| ()),
        ]
        .iter()
        .all(|r| matches!(r, Err(e) if e.to_string().contains("SlotRows::MAX_SLOTS")));
        println!(
            "hostless: three sequences refused before capture, step and verify {}",
            verdict(limits_ok)
        );
        // A forced row of the hostless layer serves no host row: no host sum, and the
        // block's output is the card sum plus the shared expert's.
        let streams = inputs.hp.hc.streams * inputs.hp.n_embd;
        let x: Vec<f32> = (0..streams).map(|i| (i % 7) as f32 * 0.01).collect();
        let row = layer_rows(&mut m, 0, &[&x], None)?.remove(0);
        let route = row
            .route
            .as_ref()
            .ok_or("hostless: layer 0 forced row has no route")?;
        let sum: Vec<f32> = route
            .card
            .iter()
            .zip(&route.shared)
            .map(|(c, s)| c + s)
            .collect();
        let host_zero = route.routed.iter().all(|&v| v == 0.0);
        let forced_rel = rel(&row.ffn_out, &sum);
        let forced_ok = host_zero && route.card.iter().any(|&v| v != 0.0) && forced_rel <= 1e-6;
        println!(
            "hostless: nvfp4 forced_row host_sum_zero={host_zero} ffn_out_vs_card_plus_shared_rel={forced_rel:.3e} {}",
            verdict(forced_ok)
        );
        // A route trace is written by the host service, so its load keeps the host leg
        // of a fully resident layer, and holds no host view of it: no host kernel reads
        // an NVFP4 stack. The trace records each step's routing, every slot on the card,
        // and both loads give the same logits.
        drop(m);
        let q4k = hostless_fixture(GgmlType::Q4_K)?;
        let eager = Some(StepMode::Eager);
        let mut trace_ok = true;
        for (routed, path) in [(GgmlType::NVFP4, &path), (GgmlType::Q4_K, &q4k)] {
            let (bare, m, _) = hostless_open(path, levers.host(), 1, &ids, eager)?;
            let want = m.logits()?;
            drop(m);
            let (viewless, m, set) = match traced_open(path, levers.host(), &ids) {
                Ok(traced) => traced,
                Err(e) => {
                    println!(
                        "hostless: {routed:?} the route trace's load FAILED: {e} {}",
                        verdict(false)
                    );
                    trace_ok = false;
                    continue;
                }
            };
            let hosted = rel(&m.logits()?, &want);
            let on_card = set.kinds.iter().flatten().all(|&k| k == b'C');
            // PIN(2026-10-23): was !kept; the base NVFP4 trace load failed while building its CPU view.
            let ok = bare
                && viewless
                && set.complete == Some(ids.len() as u64)
                && on_card
                && want.iter().all(|v| v.is_finite())
                && hosted <= 1e-6;
            println!(
                "hostless: {routed:?} no_host_views={bare} traced_no_host_views={viewless} \
                 trace_positions={:?} trace_on_card={on_card} traced_rel={hosted:.3e} {}",
                set.complete,
                verdict(ok)
            );
            trace_ok &= ok;
        }
        Ok(ok && generated && limits_ok && forced_ok && trace_ok)
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&tier::acts_on(&[CARD_BUDGET])?)?;
        crate::gate_card::init()?;
        let only = only()?;
        if only == Only::Hostless {
            return if hostless(&levers)? {
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        glm5next_tier::init_file()?;
        glm5next_tier::dense_ctx(CTX_PP)?;
        let sets = step_sets(only)?;
        let mut ok = true;
        let fixture = tier::Tier::from_env()? == tier::Tier::Fixture;
        if fixture && only == Only::All {
            ok &= hostless(&levers)?;
        }
        if only.runs_main() {
            let t = Instant::now();
            ok &= main_clauses(&levers, sets)?;
            elapsed("arm main", &t);
        }
        if only == Only::Verify {
            let t = Instant::now();
            ok &= verify_only(&levers)?;
            elapsed("arm verify", &t);
        }
        if only == Only::Keep {
            let t = Instant::now();
            let (mut s, _) = open(&levers, CTX, PrefillMode::Steps, KdaLanes::Two)?;
            tier::sc("(k) checkpoints and cuts")?;
            ok &= keep_groups(&mut s)?;
            elapsed("arm keep", &t);
        }
        if only == Only::PpLong {
            let t = Instant::now();
            let (mut s, _) = open(&levers, CTX, PrefillMode::Steps, KdaLanes::One)?;
            tier::sc("(pb-long) the prompt batch past the dense limit")?;
            ok &= prompt_long(s.model_mut())?;
            elapsed("arm pplong", &t);
        }
        if matches!(only, Only::All | Only::Pp) {
            let t = Instant::now();
            ok &= prompt_batch(&levers)?;
            elapsed("arm pp", &t);
        }
        if only == Only::Media {
            if tier::run_clause(IM, Tag::FixtureOracle)? {
                let t = Instant::now();
                let (mut s, _) = open(&levers, CTX, PrefillMode::Batch, KdaLanes::One)?;
                ok &= crate::glm5next_media::media_clause(s.model_mut())?;
                elapsed("(im)", &t);
            } else {
                // `--only media` runs no other clause: a tier that leaves (im) would end green on
                // nothing, so it is a named failure instead.
                println!(
                    "glm5next-media: 0 clauses on the {} tier: (im) reads mainline's image sets of \
                     the fixture only",
                    tier::Tier::from_env()?.name()
                );
                ok = false;
            }
        }
        if only == Only::MediaSeat {
            let t = Instant::now();
            ok &= media_seat(&levers)?;
            elapsed("arm media-seat", &t);
        }
        if matches!(only, Only::All | Only::Slots) {
            let t = Instant::now();
            ok &= slots(&levers)?;
            elapsed("arm slots", &t);
        }
        if matches!(only, Only::All | Only::Repeat) {
            let file = glm5next_tier::open()?;
            let inputs = PlanInputs::read(&file)?;
            drop(file);
            let t = Instant::now();
            ok &= repeat(&levers, &inputs)?;
            elapsed("arm repeat", &t);
        }
        if only == Only::Stagger {
            let prefill = slot_prefill()?;
            let (a, b, _) = slot_prompts(&prefill);
            let file = glm5next_tier::open()?;
            let inputs = PlanInputs::read(&file)?;
            drop(file);
            let t = Instant::now();
            ok &= stagger(&levers, &inputs, (a, b))?;
            elapsed("arm stagger", &t);
        }
        if only == Only::StaggerDraft {
            let prefill = slot_prefill()?;
            let (a, b, _) = slot_prompts(&prefill);
            let file = glm5next_tier::open()?;
            let inputs = PlanInputs::read(&file)?;
            let nextn = NextnInputs::read(&inputs)?;
            drop(file);
            let body = GlmSlots {
                levers: &levers,
                inputs,
                nextn,
                prompts: [a, b],
            };
            let mut s = Session::from_model(body.open(H_SLOTS)?, u32::try_from(SLOT_CTX)?);
            s.model_mut().set_mode(StepMode::Graph);
            s.add_slots(SLOTS)?;
            let t = Instant::now();
            ok &= stagger_draft(&mut s, &body.inputs, (a, b))?;
            elapsed("arm stagger-draft", &t);
        }
        println!("gate_glm5next_e2e: {}", tier::tally_line());
        tier::expect_fixture_oracle("gate_glm5next_e2e", declared_fixture_oracle(only, sets))?;
        if ok { Ok(()) } else { Err(checks_failed()) }
    }

    /// (sm), the `--only media-seat` arm: the serve seat's media call on the fixture's load at
    /// [`CTX`] on the batch feed, its tower the encoder file the fixture's image sets were dumped
    /// with, held to the body's call on the same rows. Fixture tier only: on the real tier it fails
    /// by name before any load, as `--only media` does (0 clauses).
    #[cfg(feature = "vision")]
    fn media_seat(levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let tier = tier::Tier::from_env()?;
        if tier != tier::Tier::Fixture {
            println!(
                "glm5next-media-seat: 0 clauses on the {} tier: (sm) pairs the fixture's text model \
                 with the encoder file of the fixture's image sets",
                tier.name()
            );
            return Ok(false);
        }
        if !tier::run_clause(SM, Tag::SelfConsistency)? {
            return Ok(false);
        }
        let path = glm5next_tier::model_path()?;
        let file = glm5next_tier::open()?;
        let n_embd = PlanInputs::read(&file)?.hp.n_embd;
        drop(file);
        let tok = tokenizer::Tokenizer::from_gguf(&path)?;
        let vocab = |id| tok.text(id).map(str::to_owned);
        let t = Instant::now();
        let mmproj = PathBuf::from(refset::arch::glm5next::vis::PROFILE.mmproj);
        // The tower's card figure is read before the load: the plan reserves it on the stage card
        // as the image encoder, so the first prompt's reading counts the tower the clause loads.
        let tower = crate::glm5next_media::seat::tower(&mmproj, n_embd, &vocab)?;
        let beside = Beside {
            image: Some(tower.card.total()),
            embedding: None,
        };
        let (mut s, _) = open_beside(levers, CTX, PrefillMode::Batch, KdaLanes::One, beside)?;
        let ok = crate::glm5next_media::seat::clauses(&mut s, &mmproj, n_embd, &vocab, &tower)?;
        elapsed("(sm)", &t);
        Ok(ok)
    }

    /// Built without the `vision` feature, the arm is refused by name.
    #[cfg(not(feature = "vision"))]
    fn media_seat(_: &bloomery_levers::Levers) -> Result<bool, GateError> {
        Err("--only media-seat: built without the vision feature \
             (just gate-gpu-glm5next-media-seat)"
            .into())
    }

    /// The batch set's manifest and ik's routing of every routed layer, opened by the clause that
    /// reads them: an Oracle clause's, so never in the fixture tier.
    fn batch_oracle() -> Result<(RefManifest, Vec<Option<IkRoute>>), GateError> {
        let man = glm5next_tier::ik_set(BATCH, &IK)?;
        let routes = ik_routes(&man)?;
        Ok((man, routes))
    }

    /// Every clause on the steps feed, on the load at [`CTX`] of two KDA
    /// lanes: (v) verifies on it. The clauses that read ik's sets — (c), (f)
    /// and (t) — are Oracle clauses: the fixture tier leaves them to the real
    /// tier, by name.
    fn main_clauses(levers: &bloomery_levers::Levers, sets: StepSets) -> Result<bool, GateError> {
        let (mut s, opened) = open(levers, CTX, PrefillMode::Steps, KdaLanes::Two)?;
        let t = Instant::now();
        let mut ok = card::clauses(&mut s, &opened.n_l, opened.experts, opened.budgeted)?;
        elapsed("(card)", &t);
        let m = s.model_mut();
        let t = Instant::now();
        tier::sc("(s) structure")?;
        ok &= structure(m, &opened)?;
        elapsed("(s)", &t);
        let toks = glm5next_tier::batch_tokens()?;
        let t = Instant::now();
        tier::sc("(p) one chain: graph steps = eager steps")?;
        let graph = run_steps(m, &toks, StepMode::Graph)?;
        let eager = run_steps(m, &toks, StepMode::Eager)?;
        ok &= one_chain(&graph, &eager);
        elapsed("(p)", &t);
        let t = Instant::now();
        tier::sc("(a) taps armed after a capture")?;
        ok &= taps_after_capture(m, &toks, &eager)?;
        elapsed("(a)", &t);
        let t = Instant::now();
        tier::sc("(o) one owner of the position")?;
        ok &= position_owner(m, &toks, &graph)?;
        elapsed("(o)", &t);
        let t = Instant::now();
        tier::sc("(h) the head's fault")?;
        ok &= head_fault(m, toks[0], graph.tokens[0])?;
        elapsed("(h)", &t);
        let t = Instant::now();
        tier::sc("(l) layer by layer: the forced arm runs what the chain runs")?;
        let layered = layered(m, &toks)?;
        let layered_ok = layered_is_chain(&layered, &eager);
        ok &= layered_ok;
        elapsed("(l)", &t);
        // The first layer a flip lies on the path of, at the last position: what (t)'s and
        // (tfx)'s bands read.
        let mut last = None;
        if tier::run_clause(
            "(c) free: layer outputs, routes and the last argmax against ik's batch set",
            Tag::Oracle,
        )? {
            let t = Instant::now();
            let (man, routes) = batch_oracle()?;
            let (free_ok, firsts) = free(&man, &eager, (&layered, layered_ok), &routes)?;
            ok &= free_ok;
            last = Some(*firsts.last().ok_or("no positions")?);
            elapsed("(c)", &t);
        }
        if tier::run_clause(CFX, Tag::FixtureOracle)? {
            let t = Instant::now();
            let got = fx_clause("(cfx)", free_fixture(m, &eager, (&layered, layered_ok)));
            ok &= got.as_ref().is_some_and(|(free_ok, _)| *free_ok);
            if let Some((_, firsts)) = got {
                last = firsts.last().copied();
            }
            elapsed("(cfx)", &t);
        }
        if tier::run_clause(CRX, Tag::FixtureOracle)? {
            let t = Instant::now();
            ok &= fx_clause("(crx)", routed_fixture(m, &toks)).unwrap_or(false);
            elapsed("(crx)", &t);
        }
        drop(layered);
        if tier::run_clause(
            "(f) forced: each sub-layer teacher-forced on ik's taps",
            Tag::Oracle,
        )? {
            let t = Instant::now();
            let (man, routes) = batch_oracle()?;
            let (forced_ok, _) = forced(m, &man, &routes, false)?;
            ok &= forced_ok;
            elapsed("(f)", &t);
        }
        if tier::run_clause(FFX, Tag::FixtureOracle)? {
            let t = Instant::now();
            ok &= fx_clause("(ffx)", forced_fixture(m, &eager)).unwrap_or(false);
            elapsed("(ffx)", &t);
        }
        let mut ties = 0usize;
        let mut ran = Vec::new();
        let mut ran_fixture = Vec::new();
        for (set, fx_set, banded) in step_set_table() {
            if !sets.takes(set.0) {
                continue;
            }
            if tier::run_clause(
                &format!(
                    "(t) {}: the step's argmax and layer outputs against ik's",
                    set.0
                ),
                Tag::Oracle,
            )? {
                let band = if banded {
                    let last =
                        last.ok_or("(t)'s band reads the first flip of (c), which did not run")?;
                    Some((&toks[..], last))
                } else {
                    None
                };
                let t = Instant::now();
                ok &= step_set(m, set, band, &mut ties)?;
                elapsed(&format!("(t) {}", set.0), &t);
                ran.push(set.0);
            }
            let clause_name = format!(
                "(tfx) {}: the step's argmax and layer outputs against ik's on the fixture",
                fx_set.0
            );
            if tier::run_clause(&clause_name, Tag::FixtureOracle)? {
                let t = Instant::now();
                let band = banded.then_some((&toks[..], last));
                ok &= fx_clause(
                    &format!("(tfx) {}", fx_set.0),
                    step_fixture(m, &clause_name, fx_set, band),
                )
                .unwrap_or(false);
                elapsed(&format!("(tfx) {}", fx_set.0), &t);
                ran_fixture.push(fx_set.0);
            }
        }
        println!(
            "step sets ({}): {} ran, {ties} named tie(s)",
            sets.name(),
            ran.join(" ")
        );
        if !ran_fixture.is_empty() {
            println!(
                "step sets on the fixture ({}): {} ran",
                sets.name(),
                ran_fixture.join(" ")
            );
        }
        let t = Instant::now();
        tier::sc("(k) checkpoints and cuts")?;
        ok &= keep_groups(&mut s)?;
        elapsed("(k)", &t);
        let t = Instant::now();
        tier::sc("(pb-long) the prompt batch past the dense limit")?;
        ok &= prompt_long(s.model_mut())?;
        elapsed("(pb-long)", &t);
        let t = Instant::now();
        tier::sc("(v) the verify of two rows")?;
        ok &= verify_clause(s.model_mut(), &toks, &graph, opened.nodes);
        elapsed("(v)", &t);
        Ok(ok)
    }

    /// (s) and (v) alone on the load at [`CTX`] (`--only verify`), against
    /// the plain graph run of the batch set.
    fn verify_only(levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let (mut s, opened) = open(levers, CTX, PrefillMode::Steps, KdaLanes::Two)?;
        let m = s.model_mut();
        let t = Instant::now();
        tier::sc("(s) structure")?;
        let mut ok = structure(m, &opened)?;
        elapsed("(s)", &t);
        let toks = glm5next_tier::batch_tokens()?;
        let t = Instant::now();
        let graph = run_steps(m, &toks, StepMode::Graph)?;
        elapsed("(v) the plain graph run", &t);
        let t = Instant::now();
        tier::sc("(v) the verify of two rows")?;
        ok &= verify_clause(m, &toks, &graph, opened.nodes);
        elapsed("(v)", &t);
        Ok(ok)
    }

    /// [`verify_rows`], an error it ends in printed as the clause's FAIL
    /// rather than ending the gate; the gate's last clause, so nothing runs
    /// on the model it leaves.
    fn verify_clause(m: &mut Glm5nextModel, toks: &[u32], graph: &Run, nodes: usize) -> bool {
        match verify_rows(m, toks, graph, nodes) {
            Ok(ok) => ok,
            Err(e) => {
                println!("verify: ended in error \"{e}\" {}", verdict(false));
                false
            }
        }
    }

    // ------------------------------------------- (pb) (pr) (pf) prompt batch

    /// `n` ids of an lcg over the vocabulary: every id a row of the
    /// embedding, the routing spread over the experts.
    fn lcg_ids(n: usize) -> Vec<u32> {
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((x >> 33) % N_VOCAB as u64) as u32
            })
            .collect()
    }

    /// What the plain steps leave after `p` positions.
    struct After {
        p: usize,
        stores: Vec<StoreDigest>,
        logits: u64,
        argmax: u32,
    }

    /// The first store of `got` whose digest differs from `want`'s, named.
    fn first_store_diff(got: &[StoreDigest], want: &[StoreDigest]) -> Option<String> {
        if got.len() != want.len() {
            return Some(format!("{} stores against {}", got.len(), want.len()));
        }
        got.iter()
            .zip(want)
            .find(|(g, w)| g != w)
            .map(|(g, _)| format!("layer {} {}", g.layer, g.what))
    }

    /// The checkpoints a call of `p` positions from 0 leaves: the multiples of
    /// 512 inside it and its end.
    fn marks(p: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (1..)
            .map(|k| 512 * k)
            .take_while(|&k| k < p)
            .map(|k| k as u32)
            .collect();
        v.push(p as u32);
        v
    }

    /// What a feed leaves: every store and the last logits and argmax after
    /// the prompt, each greedy step's token and logits, every store after
    /// them.
    #[derive(PartialEq, Eq)]
    struct Long {
        prompt: Vec<StoreDigest>,
        logits: u64,
        argmax: u32,
        greedy: Vec<(u32, u64)>,
        after: Vec<StoreDigest>,
    }

    /// What a feed that ended at `argmax` leaves: every store, the last
    /// logits, then [`GREEDY`] greedy steps from `argmax`, each its token and
    /// its logits' digest, then every store again.
    fn after_prompt(m: &mut Glm5nextModel, argmax: u32) -> Result<Long, GateError> {
        let prompt = store_digests(m)?;
        let logits = Fnv1a64::default().f32s(&m.logits()?).value();
        let mut tok = argmax;
        let mut greedy = Vec::with_capacity(GREEDY);
        for _ in 0..GREEDY {
            tok = m.step(&[tok])?;
            greedy.push((tok, Fnv1a64::default().f32s(&m.logits()?).value()));
        }
        Ok(Long {
            prompt,
            logits,
            argmax,
            greedy,
            after: store_digests(m)?,
        })
    }

    /// (pb-long) on `m`, a load at [`CTX`]; the model left reset. The taps
    /// disarmed (a batch refuses them) and graph steps, whatever the clauses
    /// before it left. Two references, each the same tokens in batches of the
    /// same side of `GEMM_FROM` (a batch's bits depend on nothing else): one
    /// call of [`LONG`] ids against two cut at [`LONG_CUT`]; and after a call
    /// of [`LONG_TAIL`] ids, the tail to [`LONG`] — past the positions the
    /// latent layers attend whole, through the selector — by steps against
    /// calls of a chunk, from the checkpoint at [`LONG_TAIL`].
    fn prompt_long(m: &mut Glm5nextModel) -> Result<bool, GateError> {
        let ids = lcg_ids(LONG);
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        m.reset()?;
        let t = Instant::now();
        let one = prefill(m, &ids)?;
        let one_s = t.elapsed().as_secs_f64();
        let want = after_prompt(m, one)?;
        m.reset()?;
        let t = Instant::now();
        let fed = prefill(m, &ids[..LONG_CUT]).and_then(|_| prefill(m, &ids[LONG_CUT..]));
        let batch_s = t.elapsed().as_secs_f64();
        let argmax = match fed {
            Ok(tok) => tok,
            Err(e) => {
                println!(
                    "prompt batch long: {LONG} ids as {LONG_CUT} + {}: error \"{e}\" {}",
                    LONG - LONG_CUT,
                    verdict(false)
                );
                m.reset()?;
                return Ok(false);
            }
        };
        let pos = m.pos() as usize;
        let points = m.body("prompt batch long")?.checkpoints().positions();
        let got = after_prompt(m, argmax)?;
        m.reset()?;
        let pass = got == want && pos == LONG;
        let tokens = |l: &Long| l.greedy.iter().map(|g| g.0).collect::<Vec<_>>();
        println!(
            "prompt batch long: {LONG} ids as {LONG_CUT} + {} in {batch_s:.2} s against one call \
             in {one_s:.2} s (runtime values), pos {pos}, checkpoints {points:?}: stores after the \
             prompt {} ({} stores), logits {} argmax {} (one call {}); {GREEDY} greedy steps: \
             tokens {:?} (one call {:?}), logits {}; stores after them {} {}",
            LONG - LONG_CUT,
            first_store_diff(&got.prompt, &want.prompt)
                .map_or("bit for bit".to_string(), |d| format!("differ at {d}")),
            want.prompt.len(),
            if got.logits == want.logits {
                "bit for bit"
            } else {
                "differ"
            },
            got.argmax,
            want.argmax,
            tokens(&got),
            tokens(&want),
            if got.greedy == want.greedy {
                "bit for bit"
            } else {
                "differ"
            },
            first_store_diff(&got.after, &want.after)
                .map_or("bit for bit".to_string(), |d| format!("differ at {d}")),
            verdict(pass)
        );
        Ok(pass & long_tail(m, &ids)?)
    }

    /// (pb-long)'s tail: a call of [`LONG_TAIL`] ids, then the rest to
    /// [`LONG`] by graph steps; back to the call's checkpoint at
    /// [`LONG_TAIL`] and the rest in calls of at most a chunk: every store,
    /// the logits and the argmax bit for bit the steps'. The model left
    /// reset.
    fn long_tail(m: &mut Glm5nextModel, ids: &[u32]) -> Result<bool, GateError> {
        m.reset()?;
        prefill(m, &ids[..LONG_TAIL])?;
        let mut tok = 0;
        for &id in &ids[LONG_TAIL..] {
            tok = m.step(&[id])?;
        }
        let (stores, logits) = (
            store_digests(m)?,
            Fnv1a64::default().f32s(&m.logits()?).value(),
        );
        m.rollback(LONG_TAIL as u32)?;
        let mut at = LONG_TAIL;
        let mut chunked = 0;
        while at < LONG {
            let to = (at + CHUNK).min(LONG);
            chunked = prefill(m, &ids[at..to])?;
            at = to;
        }
        let diff = first_store_diff(&store_digests(m)?, &stores);
        let same_logits = Fnv1a64::default().f32s(&m.logits()?).value() == logits;
        m.reset()?;
        let pass = diff.is_none() && same_logits && chunked == tok;
        println!(
            "prompt batch long tail: after a call of {LONG_TAIL}, positions {LONG_TAIL}..{LONG} in \
             calls of at most {CHUNK} against steps: stores {} logits {} argmax {chunked} (steps \
             {tok}) {}",
            diff.as_deref()
                .map_or("bit for bit".to_string(), |d| format!("differ at {d}")),
            if same_logits { "bit for bit" } else { "differ" },
            verdict(pass)
        );
        Ok(pass)
    }

    /// The GEMM batch's bands per layer ([`gemm_bands`]): each layer's
    /// stores', and its stream's after the layer's mixer and block — what
    /// the next layer, the layer's router and, at the last layer, the head
    /// read.
    struct Bands {
        stores: Vec<f64>,
        stream: Vec<f64>,
    }

    /// PIN(2026-10-02): the GEMM batch's distance from the steps per layer,
    /// as the error model gives it: q = `rounding::q8_32_rel` = 1.2858e-2 per
    /// quantized input, passed to the projection's output; outputs of one
    /// input through different weights' rows are independent, so their
    /// variances add. Each site is counted at the first store or stream that
    /// reads it. A KDA layer's stores (the conv ring of q, k and v, the delta
    /// rule's state) read q, k and v (3) and, through σ, slope <= 1/4, β
    /// (1/16): 3.0625; its stream reads beside them the gated rows through
    /// `out` (1) and, through σ, z twice (2/16): 4.1875 in all. Its decay pair
    /// stays on the one-column gemv (0). A latent layer's stores (its latent
    /// and index rows) read its stack's one input (1); its stream reads beside
    /// it the query's low rank through `q_b` (1) and the heads' outputs
    /// through `out` (1): 3 in all — the query's error reaches the scores
    /// `q·k` as the stack's error in the latent keys does, through the same
    /// softmax, so it is counted as that one is; the absorbed pair `k_b`,
    /// `v_b` stays on the gemv (0). A dense block reaches only the stream:
    /// through the up (1) and the gate, whose relative error reaches
    /// `silu(g)` times its log-slope `1 + g·(1 − σ(g))`, at most 1.28 (at
    /// g = 1.28; the clamp only lowers it): 1.28² = 1.64, and its SwiGLU rows
    /// through the down (1): 3.64. A routed layer's shared expert stays on
    /// the gemv (0). Layers add independently, where both feeds take the same
    /// experts and pools: layer l's stores within q·√(Σ_{j<l} c_j + s_l) (s_l
    /// its stores' part), its stream within q·√(Σ_{j<=l} c_j) — the router
    /// reads the stream after the layer's mixer, a routed block adding 0; the
    /// head reads all 45: q·√(34·4.1875 + 3·3.64 + 11·3) = 0.1755. From
    /// `kinds` (each layer's mixer and feed-forward block).
    ///
    /// PIN(2026-10-12): a block whose gate·up or down reads q8_1 blocks of
    /// 128 values (`SiteTy::reads`, a K-quant; [`wide_q8`]) quantizes that
    /// input on both arms, from inputs that already differ by the stream's
    /// error `e`, each arm at its own scale. Over a uniform position in the
    /// step `d`, the two roundings differ by `e` plus whole steps with an
    /// excess of `d²·f(1 − f)` over `e²`, `f` the fractional part of the
    /// shift in steps: at most `d²/4`. Over an input's blocks `b`, relative to
    /// its values' mean square, that is `A/4` with `A = 128·Σ d_b² / Σ x²`
    /// ([`Crest`]), `d_b` the block's q8_1 scale `amax/127`; `A` is at most
    /// `128/127²`, which is 12 in q² (`d²/12` = (2q)² at the largest crest
    /// √128 = 2·√32). Both inputs' `A` are read off the run's own rows
    /// (`set_prompt_ffn_taps`, the reference's calls): the normed input the
    /// gate·up reads and the SwiGLU rows the down reads. Such a block's input reaches the
    /// stream through the gate and up (2.64 · x) and its SwiGLU rows through
    /// the down (x), for a dense block in place of its 3.64 and for a routed
    /// layer's shared expert in place of its 0. The routed experts' stacks
    /// (K-quants in every GLM file, the fixture's included) read q8_1 blocks
    /// of 128 on both arms too and are not counted: a routed block stays at
    /// its 0 above, so a file whose dense blocks and shared experts are q8_0
    /// keeps the bands above. From `terms`: per layer, the gate·up and the
    /// down input's term in q², `None` where the input is not q8_1 of 128.
    fn gemm_bands(kinds: &[Layer], terms: &[[Option<f64>; 2]]) -> Bands {
        let q = q8_32_rel();
        let mut c = 0.0f64;
        let (mut stores, mut stream) = (Vec::new(), Vec::new());
        for (k, &[gate_up, down]) in kinds.iter().zip(terms) {
            let (store, mixer) = if k.mixer == MixerKind::Latent {
                (1.0, 3.0)
            } else {
                (3.0625, 4.1875)
            };
            stores.push(q * (c + store).sqrt());
            c += mixer;
            let dense = k.ffn == FfnKind::Dense;
            c += match (gate_up, dense) {
                (Some(x), _) => 2.64 * x,
                (None, true) => 2.64,
                (None, false) => 0.0,
            };
            c += match (down, dense) {
                (Some(x), _) => x,
                (None, true) => 1.0,
                (None, false) => 0.0,
            };
            stream.push(q * c.sqrt());
        }
        Bands { stores, stream }
    }

    /// [`gemm_bands`]' term for one input both arms quantize to q8_1 blocks
    /// of 128 values at the largest crest, in q²: `d²/4` with `d²/12` = (2q)².
    const WIDE_Q8: f64 = 12.0;

    /// The least down-input term [`wide_terms`] takes, in q². A block's term
    /// is `12·c²/128` for its crest `c` (largest magnitude over RMS): a flat
    /// block (`c = 1`) gives 12/128 = 0.094, one nonzero value (`c² = 128`)
    /// gives [`WIDE_Q8`]. The down's input is a SwiGLU product, whose least
    /// layer term on the real file's every-node set (the routed experts'
    /// product, the same SwiGLU of the same normed input) is 2.58; the floor
    /// is a tenth of it, above a flat block's, so a tap that reads a constant
    /// or near-constant buffer is refused by name instead of narrowing the
    /// band toward the K-quant terms alone.
    const DOWN_FLOOR: f64 = 0.258;

    /// One layer's tapped rows for [`Crest::of`]: their width and values.
    type TapRows<'a> = Option<(usize, &'a [f32])>;

    /// The tapped feed-forward inputs' crest ([`gemm_bands`]' `A`), per
    /// layer as running sums over positions: `Σ_b d_b²` and `Σ x²` of each
    /// position's row, `None` for a layer not tapped.
    struct Crest {
        layers: Vec<Option<(Vec<f64>, Vec<f64>)>>,
    }

    impl Crest {
        /// From [`prompt_ffn_taps`]' rows (`what` of them), each layer's of
        /// its width: a width that is no whole q8_1 blocks of 128, or a row
        /// whose squares sum to 0 or are not finite, is refused by name.
        fn of(what: &str, taps: &[TapRows<'_>]) -> Result<Crest, GateError> {
            let layers = taps
                .iter()
                .enumerate()
                .map(|(l, t)| {
                    let Some((n, t)) = *t else {
                        return Ok(None);
                    };
                    if n == 0 || !n.is_multiple_of(128) {
                        return Err(format!(
                            "layer {l}: {what} rows of {n} values are no whole q8_1 blocks of 128"
                        )
                        .into());
                    }
                    let (mut d2, mut x2) = (vec![0.0f64], vec![0.0f64]);
                    for (p, row) in t.chunks_exact(n).enumerate() {
                        let mut row_d2 = 0.0f64;
                        for b in row.as_chunks::<128>().0 {
                            let amax = b.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                            row_d2 += (f64::from(amax) / 127.0).powi(2);
                        }
                        let row_x2: f64 = row.iter().map(|&v| f64::from(v).powi(2)).sum();
                        if !(row_x2 > 0.0 && row_x2.is_finite() && row_d2.is_finite()) {
                            return Err(format!(
                                "layer {l}: the {what} at position {p} squares to {row_x2}"
                            )
                            .into());
                        }
                        d2.push(d2[p] + row_d2);
                        x2.push(x2[p] + row_x2);
                    }
                    Ok(Some((d2, x2)))
                })
                .collect::<Result<_, GateError>>()?;
            Ok(Crest { layers })
        }

        /// Per layer, `A/4` in q² over positions `0 .. p`; `None` for a layer
        /// not tapped. Refused by name past the tapped positions.
        fn at(&self, p: usize) -> Result<Vec<Option<f64>>, GateError> {
            let q = q8_32_rel();
            self.layers
                .iter()
                .enumerate()
                .map(|(l, s)| {
                    let Some((d2, x2)) = s else {
                        return Ok(None);
                    };
                    let (Some(d), Some(x)) = (d2.get(p), x2.get(p)) else {
                        return Err(format!(
                            "layer {l}: crest at {p} positions, {} tapped",
                            d2.len() - 1
                        )
                        .into());
                    };
                    Ok(Some(128.0 * d / x / 4.0 / (q * q)))
                })
                .collect()
        }
    }

    /// [`gemm_bands`]' terms: per layer, the gate·up and the down input's
    /// term the run's crest gives (`gate_up[l]`, `down[l]`, [`Crest::at`])
    /// where they read q8_1 blocks of 128 (`wide[l]`); an input of q8_1
    /// blocks of 128 with no tap, and a down input whose term is under
    /// [`DOWN_FLOOR`], are refused by name.
    fn wide_terms(
        wide: &[[bool; 2]],
        (gate_up, down): (&[Option<f64>], &[Option<f64>]),
    ) -> Result<Vec<[Option<f64>; 2]>, GateError> {
        let pick = |l: usize, what: &str, wide: bool, x: Option<f64>| match (wide, x) {
            (true, Some(x)) if what == "down" && (x.is_nan() || x < DOWN_FLOOR) => {
                Err(GateError::from(format!(
                    "layer {l}: the down input's crest term {x:.3} q² is under its floor \
                     {DOWN_FLOOR} q² (a SwiGLU product's blocks are far from flat): the tap \
                     reads no SwiGLU rows"
                )))
            }
            (true, Some(x)) => Ok(Some(x)),
            (true, None) => Err(GateError::from(format!(
                "layer {l}: a {what} of q8_1 blocks of 128 with no feed-forward tap"
            ))),
            (false, _) => Ok(None),
        };
        wide.iter()
            .zip(gate_up.iter().zip(down))
            .enumerate()
            .map(|(l, (&[g, d], (&xg, &xd)))| {
                Ok([pick(l, "gate·up", g, xg)?, pick(l, "down", d, xd)?])
            })
            .collect()
    }

    /// Per layer, whether its dense block's (a dense layer) or shared
    /// expert's (a routed layer) gate·up and down read q8_1 blocks of 128
    /// values on both arms ([`SiteTy::reads`]), from the file's types. A
    /// dense tensor not in the file is refused by name; a routed layer with
    /// no shared expert reads none.
    fn wide_q8(file: &Split, kinds: &[Layer]) -> Result<Vec<[bool; 2]>, GateError> {
        let reads = |name: String, need: bool| -> Result<bool, GateError> {
            match file.find(&name) {
                Some((_, info)) => {
                    Ok(SiteTy::of_ggml(info.ty).is_some_and(|t| t.reads() == Form::Q8x128))
                }
                None if need => Err(format!("{name}: not in the file").into()),
                None => Ok(false),
            }
        };
        kinds
            .iter()
            .enumerate()
            .map(|(l, k)| {
                if k.ffn == FfnKind::Dense {
                    Ok([
                        reads(names::ffn_gate(l), true)?,
                        reads(names::ffn_down(l), true)?,
                    ])
                } else {
                    Ok([
                        reads(names::ffn_gate_shexp(l), false)?,
                        reads(names::ffn_down_shexp(l), false)?,
                    ])
                }
            })
            .collect()
    }

    /// PIN(2026-10-02): a flip between the GEMM batch's routing and the
    /// reference's with no earlier flip on its path is excused while each
    /// exchanged pair's gap in the reference's ranked values lies within our
    /// two values' distance there ([`Flip::allowed`]), and that distance
    /// within six deviations of the router's error at the layer: a logit `z`
    /// is a dot of the layer's normed input, which carries `band`
    /// ([`gemm_bands`]' stream at the layer) of relative error, so `z` moves by about
    /// that times the logits' RMS; the ranked value σ(z) + bias moves by at
    /// most ¼ of it; two values, three deviations each: 6 · ¼ · band ·
    /// RMS(z). The logits are the scores' own, `ln(p / (1 − p))` of the
    /// reference's. Such a flip's reference margin — its eighth pick's ranked
    /// value less the best it left, the least gap any exchange crosses —
    /// lies within the cap too (a margin is at most the pair's distance). Past an earlier flip the layer's input also carries that
    /// flip's other experts' output, which no band covers: the distance is
    /// counted and printed against the cap, not held, and no margin rule
    /// applies there (the clean run at 2051 positions has 322 of 47148 such
    /// flips past the cap, the worst at 3.20 of it). That case is held by the
    /// forced arm ([`gemm_forced`]): with the reference's routes planted at
    /// every layer, every layer's stores and the logits lie within their
    /// bands ([`gemm_bands`]).
    fn route_cap(band: f64, probs: &[f32]) -> f64 {
        1.5 * band * logit_moments(probs).0
    }

    /// The widest gap in the reference's ranked values a flip may exchange
    /// where no earlier flip lies on its path: [`route_cap`]'s derivation on
    /// the logits' deviation about their mean (a common offset moves no
    /// rank). A flip at a wider gap is a pick the error model does not
    /// explain.
    fn route_margin_cap(band: f64, probs: &[f32]) -> f64 {
        1.5 * band * logit_moments(probs).1
    }

    /// The RMS and the deviation about the mean of the logits a row of
    /// sigmoid scores was made from; NaN when a score is 0 or 1 (its logit
    /// not finite), so no cap made from it passes.
    fn logit_moments(probs: &[f32]) -> (f64, f64) {
        let z: Vec<f64> = probs
            .iter()
            .map(|&p| {
                let p = f64::from(p);
                (p / (1.0 - p)).ln()
            })
            .collect();
        if z.iter().any(|v| !v.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        let n = z.len().max(1) as f64;
        let rms = (z.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
        let mean = z.iter().sum::<f64>() / n;
        let dev = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        (rms, dev)
    }

    /// The RMS of a row.
    fn rms(v: &[f32]) -> f64 {
        (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
    }

    /// What a feed leaves after `p` positions with the values a band reads:
    /// the record, the last logits, and from [`GEMM_FROM`] positions every
    /// store's live values ([`store_rows`]).
    struct Held {
        after: After,
        logits: Vec<f32>,
        stores: Vec<StoreRows>,
    }

    /// Each layer's live store values joined, in layer order.
    fn by_layer(rows: &[StoreRows]) -> Vec<Vec<f32>> {
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); n_layer()];
        for r in rows {
            if let Some(v) = out.get_mut(r.layer) {
                v.extend_from_slice(&r.values);
            }
        }
        out
    }

    /// Each routed layer's selection bias, the ranked value of expert `e`
    /// being its score plus `bias[e]`; `None` for a dense layer. A routed
    /// layer without its F32 bias resident is refused by name.
    fn biases(m: &mut Glm5nextModel) -> Result<Vec<Option<Vec<f32>>>, GateError> {
        let kinds = m.body("biases")?.kinds();
        let (gpu, w, _) = m.body_parts("biases")?;
        kinds
            .iter()
            .enumerate()
            .map(|(l, k)| {
                if k.ffn != FfnKind::Moe {
                    return Ok(None);
                }
                let name = names::exp_probs_b(l);
                let Some(DevWeight::F32 { w: b, .. }) = w.get(&name) else {
                    return Err(format!("{name} is not resident as F32").into());
                };
                Ok(Some(b.buf().to_host_vec(gpu.stream())?))
            })
            .collect()
    }

    /// The (pb) reference ([`chunk_calls`]): whether it held the steps' bits,
    /// its record at each count, and every routed layer's route taps.
    struct Reference {
        ok: bool,
        held: Vec<Held>,
        routes: Vec<Option<RouteTapRows>>,
    }

    /// The (pb) reference: `ids` fed from a reset in calls of at most
    /// [`CHUNK`] positions, each ending at the next of `after`'s counts — a
    /// batch of at most a chunk runs the step's gemvs, so it writes the
    /// steps' bits — with the route taps armed: at each count its stores,
    /// logits and argmax held to the steps' (`after`) bit for bit, and its
    /// record kept; then every routed layer's taps over the positions fed.
    fn chunk_calls(
        m: &mut Glm5nextModel,
        ids: &[u32],
        after: &[After],
    ) -> Result<Reference, GateError> {
        m.reset()?;
        let t = Instant::now();
        let (mut at, mut argmax, mut ok) = (0usize, 0u32, true);
        let mut held = Vec::with_capacity(after.len());
        let mut calls = 0usize;
        for a in after {
            while at < a.p {
                let to = (at + CHUNK).min(a.p);
                argmax = prefill(m, &ids[at..to])?;
                at = to;
                calls += 1;
            }
            let (digests, logits) = (store_digests(m)?, m.logits()?);
            let diff = first_store_diff(&digests, &a.stores);
            let pass = diff.is_none()
                && Fnv1a64::default().f32s(&logits).value() == a.logits
                && argmax == a.argmax;
            println!(
                "prompt batch chunks P={}: calls of at most {CHUNK} positions against the steps: \
                 stores {} logits {} argmax {argmax} (steps {}) {}",
                a.p,
                diff.as_deref()
                    .map_or("bit for bit".to_string(), |d| format!("differ at {d}")),
                if Fnv1a64::default().f32s(&logits).value() == a.logits {
                    "bit for bit"
                } else {
                    "differ"
                },
                a.argmax,
                verdict(pass)
            );
            ok &= pass;
            held.push(Held {
                after: After {
                    p: a.p,
                    stores: digests,
                    logits: Fnv1a64::default().f32s(&logits).value(),
                    argmax,
                },
                stores: if a.p >= GEMM_FROM {
                    store_rows(m, a.p)?
                } else {
                    Vec::new()
                },
                logits,
            });
        }
        let routes = prompt_route_taps(m, at)?;
        println!(
            "prompt batch chunks: {at} positions in {calls} calls in {:.1} s (runtime value), \
             every routed layer's route taps read",
            t.elapsed().as_secs_f64()
        );
        Ok(Reference { ok, held, routes })
    }

    /// The flips of one run's routing (`ours`) against another's (`theirs`,
    /// the reference) over positions `0 .. p`, and their tally: the flips
    /// first on their path, those past [`route_cap`] and those at a wide
    /// margin (held), and those past an earlier flip, the ones of them past
    /// the cap and the largest distance over it (printed).
    struct Tally {
        flips: usize,
        first: usize,
        refused: usize,
        wide: usize,
        past_over: usize,
        past_worst: f64,
        /// Of the flips first on their path, the largest pair error over the
        /// cap and the widest gap over the margin bound: how near the held
        /// ones sit to their rules.
        first_worst: f64,
        first_widest: f64,
        /// Flips whose reference margin (its eighth pick's ranked value less
        /// the best it left) lies past [`route_cap`], on any path (printed).
        margin_over: usize,
        /// Of them, the flips first on their path (held).
        margin_first: usize,
        /// The flips' reference margins over their caps, sorted.
        margins: Vec<f64>,
        /// The lowest layer a flip lies at: every store past it lies on a
        /// flip's path.
        low: Option<usize>,
    }

    impl Tally {
        /// Every flip first on its path allowed by the pair rule, at a gap
        /// within the margin bound and at a reference margin within the cap.
        fn ok(&self) -> bool {
            self.refused == 0 && self.wide == 0 && self.margin_first == 0
        }

        /// The flips' margin over cap at the quantile `q` (0 to 1).
        fn margin_at(&self, q: f64) -> f64 {
            if self.margins.is_empty() {
                return 0.0;
            }
            let i = ((self.margins.len() - 1) as f64 * q).round() as usize;
            self.margins[i]
        }
    }

    /// The flips of `ours` against `theirs` (each routed layer's taps, `None`
    /// a dense one) over positions `0 .. p`: each with no earlier flip on its
    /// path (a flip at a lower layer and at the same or an earlier position)
    /// excused by the pair rule under [`route_cap`] and only at a gap within
    /// [`route_margin_cap`], both at the layer's band; each past one counted
    /// against the cap, printed. The first few, every refused one and the
    /// first few past ones over the cap printed with `arm`.
    fn judge_routes(
        arm: &str,
        p: usize,
        (ours, theirs): (&[Option<RouteTapRows>], &[Option<RouteTapRows>]),
        bias: &[Option<Vec<f32>>],
        bands: &[f64],
    ) -> Tally {
        let mut flips: Vec<(Flip, f64, f64)> = Vec::new();
        for (l, ((o, r), b)) in ours.iter().zip(theirs).zip(bias).enumerate() {
            let (Some(o), Some(r), Some(b)) = (o, r, b) else {
                continue;
            };
            for t in 0..p {
                let (oi, ri) = (
                    &o.ids[t * N_USED..(t + 1) * N_USED],
                    &r.ids[t * N_USED..(t + 1) * N_USED],
                );
                if oi.iter().all(|e| ri.contains(e)) {
                    continue;
                }
                let ranked = |x: &[f32]| -> Vec<f32> {
                    x[t * N_EXPERT..(t + 1) * N_EXPERT]
                        .iter()
                        .zip(b)
                        .map(|(&s, &c)| s + c)
                        .collect()
                };
                let (ov, rv) = (ranked(&o.probs), ranked(&r.probs));
                let rids: Vec<i32> = ri.iter().map(|&e| e as i32).collect();
                let margin = flip::margin(&rv, &rids);
                if let Some(f) = Flip::between((l, t), (oi, &ov), (&rids, &rv), margin) {
                    let probs = &r.probs[t * N_EXPERT..(t + 1) * N_EXPERT];
                    let band = bands[l];
                    flips.push((f, route_cap(band, probs), route_margin_cap(band, probs)));
                }
            }
        }
        // The earliest position a flip lies at below each layer.
        let mut below = vec![usize::MAX; n_layer() + 1];
        for (f, _, _) in &flips {
            for e in below.iter_mut().skip(f.layer + 1) {
                *e = (*e).min(f.token);
            }
        }
        let (mut refused, mut first, mut wide, mut shown) = (0usize, 0usize, 0usize, 0usize);
        let (mut past_over, mut past_worst, mut past_shown) = (0usize, 0.0f64, 0usize);
        let (mut first_worst, mut first_widest) = (0.0f64, 0.0f64);
        let (mut margin_over, mut margin_first) = (0usize, 0usize);
        let mut margins = Vec::with_capacity(flips.len());
        for (f, cap, bound) in &flips {
            let wide_margin = f.margin > *cap || f.margin.is_nan() || cap.is_nan();
            margin_over += usize::from(wide_margin);
            margins.push(f.margin / cap);
            let prior = below[f.layer] <= f.token;
            let widest = f
                .pairs
                .iter()
                .map(|p| p.2)
                .fold(f64::NEG_INFINITY, f64::max);
            let over = !f.allowed(*cap);
            let at_wide = !prior && (widest > *bound || widest.is_nan());
            let bad = !prior && (over || at_wide || wide_margin);
            let err = f.pairs.iter().map(|p| p.3).fold(0.0f64, f64::max);
            if prior {
                past_over += usize::from(over);
                past_worst = past_worst.max(err / cap);
            } else {
                first += 1;
                first_worst = first_worst.max(err / cap);
                first_widest = first_widest.max(widest / bound);
                margin_first += usize::from(wide_margin);
                refused += usize::from(over);
                wide += usize::from(at_wide);
            }
            let show_past = prior && over && past_shown < 4;
            if shown < 8 || (bad && shown < 40) || show_past {
                shown += 1;
                past_shown += usize::from(show_past);
                println!(
                    "{}; {}",
                    f.line(arm, *cap),
                    if prior {
                        "past an earlier flip on its path (printed: no band covers its input; \
                         margin rule not applied)"
                            .to_owned()
                    } else if wide_margin {
                        format!(
                            "first on its path: FAIL: the reference's margin {:.3e} past the cap",
                            f.margin
                        )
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
        }
        Tally {
            flips: flips.len(),
            first,
            refused,
            wide,
            past_over,
            past_worst,
            first_worst,
            first_widest,
            margin_over,
            margin_first,
            margins: {
                margins.sort_by(f64::total_cmp);
                margins
            },
            low: flips.iter().map(|(f, _, _)| f.layer).min(),
        }
    }

    /// (pb) at groups of one, a call of `want.after.p` ids from a reset from
    /// [`GEMM_FROM`] on, against the chunk calls' `want` (the steps' bits):
    /// every routed layer's picks judged ([`judge_routes`]); each layer's live
    /// stores within its band ([`gemm_bands`]) at every layer no flip's path
    /// reaches (no flip at a lower layer), the rest printed; the last logits
    /// within the head's band when no flip lies anywhere, printed otherwise;
    /// the argmax the reference's, or one whose logit in the reference's row
    /// lies within six head bands of the row's RMS below its top, held under
    /// the logits' condition (past a flip no band covers the head's input;
    /// [`gemm_forced`] holds that case); the position and the checkpoints the
    /// call's. Returns the call's record.
    fn gemm_against(
        m: &mut Glm5nextModel,
        ids: &[u32],
        want: &Held,
        routes: &[Option<RouteTapRows>],
        (bias, bands): (&[Option<Vec<f32>>], &Bands),
    ) -> Result<(bool, Option<After>), GateError> {
        let p = want.after.p;
        m.reset()?;
        let t = Instant::now();
        let tok = match prefill(m, &ids[..p]) {
            Ok(tok) => tok,
            Err(e) => {
                println!("prompt batch G=1 P={p}: error \"{e}\" {}", verdict(false));
                return Ok((false, None));
            }
        };
        let secs = t.elapsed().as_secs_f64();
        let points = m.body("prompt batch")?.checkpoints().positions();
        let (digests, logits) = (store_digests(m)?, m.logits()?);
        let ours = by_layer(&store_rows(m, p)?);
        let theirs = by_layer(&want.stores);
        let taps = prompt_route_taps(m, p)?;
        let tally = judge_routes("gemm", p, (&taps, routes), bias, &bands.stream);
        let reach = tally.low.unwrap_or(n_layer() - 1);
        let (mut held_ok, mut worst, mut worst_l, mut past, mut past_l) =
            (true, 0.0f64, 0usize, 0.0f64, 0usize);
        for (l, (o, w)) in ours.iter().zip(&theirs).enumerate() {
            let r = rel(o, w) / bands.stores[l];
            if l <= reach {
                held_ok &= r <= 1.0;
                if r > worst || r.is_nan() {
                    (worst, worst_l) = (r, l);
                }
                if r > 1.0 || r.is_nan() {
                    println!(
                        "prompt batch G=1 P={p}: layer {l}'s stores {:.3e} from the reference's, \
                         past its band {:.3e} FAIL",
                        r * bands.stores[l],
                        bands.stores[l]
                    );
                }
            } else if r > past {
                (past, past_l) = (r, l);
            }
        }
        let head = bands.stream[n_layer() - 1];
        let logits_rel = rel(&logits, &want.logits);
        let logits_ok = tally.low.is_some() || logits_rel <= head;
        // The argmax reads the same row the logits do, so it takes their
        // excuse: past a flip no band covers the head's input, and the tie's
        // cap bounds nothing there ([`gemm_forced`] holds that case).
        let printed = if tally.low.is_some() {
            "printed: a flip lies on its path"
        } else {
            "held"
        };
        let top = argmax(&want.logits);
        let runner = second(&want.logits, top);
        let gap = f64::from(want.logits[top as usize]) - f64::from(want.logits[runner as usize]);
        let head_cap = 6.0 * head * rms(&want.logits);
        let tok_gap = f64::from(want.logits[top as usize])
            - want
                .logits
                .get(tok as usize)
                .map_or(f64::NAN, |&v| f64::from(v));
        let argmax_ok = tally.low.is_some() || tok == want.after.argmax || tok_gap <= head_cap;
        let pass = tally.ok()
            && held_ok
            && logits_ok
            && argmax_ok
            && m.pos() as usize == p
            && points == marks(p);
        println!(
            "prompt batch G=1 P={p}: against calls of {CHUNK}: {} flip(s); {} first on their path, \
             {} of them past the pair rule's cap (the worst at {:.3} of it), {} at a wide margin \
             (the widest at {:.3} of the bound); {} past an earlier flip, {} \
             of them past the cap, the worst at {:.2} of it (printed); the reference's margins \
             over the cap at the flips: median {:.3}, 99th percentile {:.3}, largest {:.3}, {} \
             past it, {} of them first on their path (held); the stores of layers 0..={reach} (no flip's path) held to their bands, \
             worst {worst:.3} of it at layer \
             {worst_l}; past them (printed) worst {past:.3} at layer {past_l}; logits {logits_rel:.3e} \
             from the reference's (band {head:.3e}, {printed}); argmax {tok} (reference {}, \
             {tok_gap:.3e} below its top, cap {head_cap:.3e}, {printed}; its runner-up {runner} at \
             {gap:.3e}{}); pos {} \
             checkpoints {points:?} (want {:?}), \
             {secs:.2} s (runtime value) {}",
            tally.flips,
            tally.first,
            tally.refused,
            tally.first_worst,
            tally.wide,
            tally.first_widest,
            tally.flips - tally.first,
            tally.past_over,
            tally.past_worst,
            tally.margin_at(0.5),
            tally.margin_at(0.99),
            tally.margin_at(1.0),
            tally.margin_over,
            tally.margin_first,
            want.after.argmax,
            if tok == runner && tok != want.after.argmax {
                ", ours"
            } else {
                ""
            },
            m.pos(),
            marks(p),
            verdict(pass)
        );
        Ok((
            pass,
            Some(After {
                p,
                stores: digests,
                logits: Fnv1a64::default().f32s(&logits).value(),
                argmax: tok,
            }),
        ))
    }

    /// (pb)'s forced arm at groups of one: a call of `want.after.p` ids from a
    /// reset with the reference's routes planted (`plant_prompt_routes`:
    /// every pick and weight the chunk calls' at every position), so both
    /// take the same experts and weights and no flip can happen: every
    /// layer's live stores within its band ([`gemm_bands`]), no layer
    /// excused; the last logits within the head's band; the argmax the
    /// reference's, or one whose logit in the reference's row lies within six
    /// head bands of the row's RMS below its top.
    fn gemm_forced(
        m: &mut Glm5nextModel,
        ids: &[u32],
        want: &Held,
        bands: &Bands,
    ) -> Result<bool, GateError> {
        let p = want.after.p;
        m.reset()?;
        let tok = match prefill(m, &ids[..p]) {
            Ok(tok) => tok,
            Err(e) => {
                println!(
                    "prompt batch forced P={p}: error \"{e}\" {}",
                    verdict(false)
                );
                return Ok(false);
            }
        };
        let logits = m.logits()?;
        let ours = by_layer(&store_rows(m, p)?);
        let theirs = by_layer(&want.stores);
        let (mut held_ok, mut worst, mut worst_l) = (true, 0.0f64, 0usize);
        for (l, (o, w)) in ours.iter().zip(&theirs).enumerate() {
            let r = rel(o, w) / bands.stores[l];
            held_ok &= r <= 1.0;
            if r > worst || r.is_nan() {
                (worst, worst_l) = (r, l);
            }
            if r > 1.0 || r.is_nan() {
                println!(
                    "prompt batch forced P={p}: layer {l}'s stores {:.3e} from the reference's, \
                     past its band {:.3e} FAIL",
                    r * bands.stores[l],
                    bands.stores[l]
                );
            }
        }
        let head = bands.stream[n_layer() - 1];
        let logits_rel = rel(&logits, &want.logits);
        let top = argmax(&want.logits);
        let tok_gap = f64::from(want.logits[top as usize])
            - want
                .logits
                .get(tok as usize)
                .map_or(f64::NAN, |&v| f64::from(v));
        let head_cap = 6.0 * head * rms(&want.logits);
        let argmax_ok = tok == want.after.argmax || tok_gap <= head_cap;
        let pass = held_ok && logits_rel <= head && argmax_ok;
        println!(
            "prompt batch forced P={p}: the reference's routes planted: every layer's stores held \
             to its band, worst {worst:.3} of it at layer {worst_l}; logits {logits_rel:.3e} from \
             the reference's (band {head:.3e}); argmax {tok} (reference {}, {tok_gap:.3e} below its \
             top, cap {head_cap:.3e}) {}",
            want.after.argmax,
            verdict(pass)
        );
        Ok(pass)
    }

    /// One batch call of `a.p` ids from a reset at the load's group against
    /// `a`, bit for bit: the stores, the logits, the argmax, the position and
    /// the checkpoints. `what` names the reference.
    fn batch_bits(
        m: &mut Glm5nextModel,
        ids: &[u32],
        a: &After,
        g: usize,
        what: &str,
    ) -> Result<bool, GateError> {
        m.reset()?;
        let t = Instant::now();
        let got = prefill(m, &ids[..a.p]);
        let secs = t.elapsed().as_secs_f64();
        let (argmax, stores, logits) = match got {
            Ok(tok) => (
                tok,
                store_digests(m)?,
                Fnv1a64::default().f32s(&m.logits()?).value(),
            ),
            Err(e) => {
                println!(
                    "prompt batch G={g} P={}: error \"{e}\" {}",
                    a.p,
                    verdict(false)
                );
                return Ok(false);
            }
        };
        let points = m.body("prompt batch")?.checkpoints().positions();
        let diff = first_store_diff(&stores, &a.stores);
        let pass = diff.is_none()
            && logits == a.logits
            && argmax == a.argmax
            && m.pos() as usize == a.p
            && points == marks(a.p);
        println!(
            "prompt batch G={g} P={}: against {what}: stores {} logits {} argmax {argmax} ({what} \
             {}) pos {} checkpoints {points:?} (want {:?}), {secs:.2} s (runtime value) {}",
            a.p,
            diff.as_deref()
                .map_or("bit for bit".to_string(), |d| format!("differ at {d}")),
            if logits == a.logits {
                "bit for bit"
            } else {
                "differ"
            },
            a.argmax,
            m.pos(),
            marks(a.p),
            verdict(pass)
        );
        Ok(pass)
    }

    /// (l1), (pb), (pr), (pf), (pg) on a load at [`CTX_PP`] of one KDA lane
    /// whose session feeds in batches.
    fn prompt_batch(levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let (mut s, _) = open(levers, CTX_PP, PrefillMode::Batch, KdaLanes::One)?;
        let m = s.model_mut();
        let ids = lcg_ids(CTX_PP + 1);
        let t = Instant::now();
        tier::sc("(l1) the plain load holds one KDA lane")?;
        let mut ok = one_lane(m, &ids[..3])?;
        elapsed("(l1)", &t);
        // (pb): the steps' record, then the chunk calls' against it.
        m.reset()?;
        let t = Instant::now();
        tier::sc("(pb) steps: the plain steps' record at each count")?;
        let mut after = Vec::new();
        for (i, &id) in ids[..CTX_PP].iter().enumerate() {
            let argmax = m.step(&[id])?;
            if PP.contains(&(i + 1)) {
                after.push(After {
                    p: i + 1,
                    stores: store_digests(m)?,
                    logits: Fnv1a64::default().f32s(&m.logits()?).value(),
                    argmax,
                });
            }
        }
        println!(
            "prompt batch: {CTX_PP} plain steps in {:.1} s (runtime value), {} stores digested \
             at each of {PP:?}",
            t.elapsed().as_secs_f64(),
            after.first().map_or(0, |a| a.stores.len())
        );
        elapsed("(pb) steps", &t);
        set_prefill_group(m, 1)?;
        set_prompt_route_taps(m, CTX_PP)?;
        set_prompt_ffn_taps(m, CTX_PP)?;
        let t = Instant::now();
        tier::sc("(pb) chunk calls: a batch of at most a chunk is the steps")?;
        let Reference {
            ok: chunks_ok,
            held: reference,
            routes,
        } = chunk_calls(m, &ids, &after)?;
        elapsed("(pb) chunk calls", &t);
        ok &= chunks_ok;
        let kinds = m.body("prompt batch")?.kinds();
        let wide = wide_q8(&glm5next_tier::open()?, &kinds)?;
        let taps = prompt_ffn_taps(m, CTX_PP)?;
        set_prompt_ffn_taps(m, 0)?;
        let rows = |f: fn(&FfnTapRows) -> TapRows<'_>| -> Vec<TapRows<'_>> {
            taps.iter().map(|t| t.as_ref().and_then(f)).collect()
        };
        let crest = (
            Crest::of(
                "feed-forward input",
                &rows(|t| t.input.as_deref().map(|r| (HIDDEN, r))),
            )?,
            Crest::of(
                "down input",
                &rows(|t| t.hidden.as_deref().map(|r| (t.ff, r))),
            )?,
        );
        drop(taps);
        let bands_at = |p: usize| -> Result<Bands, GateError> {
            let terms = wide_terms(&wide, (&crest.0.at(p)?, &crest.1.at(p)?))?;
            Ok(gemm_bands(&kinds, &terms))
        };
        let bands = bands_at(CTX_PP)?;
        let cells = |c: &Crest| -> Result<String, GateError> {
            Ok(c.at(CTX_PP)?
                .iter()
                .enumerate()
                .filter_map(|(l, x)| x.map(|x| format!("{l}:{x:.2}")))
                .collect::<Vec<_>>()
                .join(" "))
        };
        println!(
            "prompt batch: the crest term A/4 in q² over {CTX_PP} positions by layer, the gate·up \
             inputs [{}], the down inputs [{}] (at most {WIDE_Q8})",
            cells(&crest.0)?,
            cells(&crest.1)?
        );
        let bias = biases(m)?;
        println!(
            "prompt batch: the GEMM bands: stores at layers 0..=4 {:.3e} {:.3e} {:.3e} {:.3e} \
             {:.3e}; the stream at layers 0, 3, 44 {:.3e} {:.3e} {:.3e}",
            bands.stores[0],
            bands.stores[1],
            bands.stores[2],
            bands.stores[3],
            bands.stores[4],
            bands.stream[0],
            bands.stream[3],
            bands.stream[n_layer() - 1]
        );
        // Groups of one: a call of at most a chunk the steps' bits, one past
        // it against the chunk calls.
        let t = Instant::now();
        tier::sc("(pb) groups of one: the GEMM's calls against the reference, within the bands")?;
        let mut ones = Vec::with_capacity(after.len());
        for (a, r) in after.iter().zip(&reference) {
            if a.p < GEMM_FROM {
                ok &= batch_bits(m, &ids, a, 1, "steps")?;
                ones.push(Some(After {
                    p: a.p,
                    stores: a.stores.clone(),
                    logits: a.logits,
                    argmax: a.argmax,
                }));
            } else {
                let (pass, got) =
                    gemm_against(m, &ids, r, &routes, (&bias, &bands_at(r.after.p)?))?;
                ok &= pass;
                ones.push(got);
            }
        }
        elapsed("(pb) groups of one", &t);
        // The forced arm: the reference's routes planted.
        set_prompt_route_taps(m, 0)?;
        let t = Instant::now();
        tier::sc("(pb) forced: the reference's routes planted, every layer within its band")?;
        plant_prompt_routes(m, Some((&routes, CTX_PP)))?;
        for r in reference.iter().filter(|r| r.after.p >= GEMM_FROM) {
            ok &= gemm_forced(m, &ids, r, &bands_at(r.after.p)?)?;
        }
        elapsed("(pb) forced", &t);
        plant_prompt_routes(m, None)?;
        drop(reference);
        // Groups of two and four: the calls at groups of one, bit for bit.
        for g in GROUPS.into_iter().filter(|&g| g > 1) {
            set_prefill_group(m, g)?;
            let t = Instant::now();
            tier::sc(&format!(
                "(pb) groups of {g}: each call the call at groups of one"
            ))?;
            for one in &ones {
                let Some(one) = one else {
                    println!("prompt batch G={g}: no call at groups of one to hold it to FAIL");
                    ok = false;
                    continue;
                };
                ok &= batch_bits(m, &ids, one, g, "groups of one")?;
            }
            elapsed(&format!("(pb) groups of {g}"), &t);
        }
        set_prefill_group(m, 1)?;
        let t = Instant::now();
        tier::sc("(pr) a call one position past the stores is refused by name")?;
        ok &= refused_past(m, &ids)?;
        elapsed("(pr)", &t);
        set_prefill_group(m, 2)?;
        let t = Instant::now();
        tier::sc("(pg) a failure planted in a group's walk")?;
        ok &= planted_group(m, &ids)?;
        elapsed("(pg)", &t);
        let clean = ones.iter().flatten().find(|a| a.p == 9).map(|a| a.argmax);
        let t = Instant::now();
        tier::sc("(pf) a NaN in the first layer's norm: the step's and the batch's fault")?;
        for g in [1, 2] {
            set_prefill_group(m, g)?;
            ok &= batch_fault(m, &ids[..9], &ids[..513], clean, g)?;
        }
        elapsed("(pf)", &t);
        set_prefill_group(m, 1)?;
        Ok(ok)
    }

    /// (pg) at the load's group of two: the calls of 513 ids and of the next
    /// 517 from a reset, unplanted — the reference, every token in the batch
    /// it lands in below (a batch's bits depend on its side of [`GEMM_FROM`],
    /// so the reference makes the same cut); then after the call of 513, the
    /// call of the next 517 — one group of two batches, the mark at 1024
    /// inside it — with [`Plant::Group`]`(1)` planted fails by name, the model
    /// standing at 513 and the points from before it (512, 513) standing; the
    /// call again gives the reference's stores, logits and argmax, its points
    /// 512, 513, 1024 and 1030. The model left reset.
    fn planted_group(m: &mut Glm5nextModel, ids: &[u32]) -> Result<bool, GateError> {
        m.reset()?;
        prefill(m, &ids[..513])?;
        let want_tok = prefill(m, &ids[513..1030])?;
        let (want_stores, want_logits) = (
            store_digests(m)?,
            Fnv1a64::default().f32s(&m.logits()?).value(),
        );
        m.reset()?;
        prefill(m, &ids[..513])?;
        let before = m.body("planted group")?.checkpoints().positions();
        m.body_parts("planted group")?.2.plant(Plant::Group(1));
        let failed = prefill(m, &ids[513..1030]);
        let named = matches!(&failed, Err(GpuError::State { missing, .. })
            if missing.contains("the planted failure in a prompt group's walk"));
        let (pos, points) = (m.pos(), m.body("planted group")?.checkpoints().positions());
        let again = prefill(m, &ids[513..1030]);
        let (stores, logits) = (
            store_digests(m)?,
            Fnv1a64::default().f32s(&m.logits()?).value(),
        );
        let after_points = m.body("planted group")?.checkpoints().positions();
        m.reset()?;
        let diff = first_store_diff(&stores, &want_stores);
        let ok = named
            && before == [512, 513]
            && pos == 513
            && points == before
            && matches!(again, Ok(t) if t == want_tok)
            && diff.is_none()
            && logits == want_logits
            && after_points == [512, 513, 1024, 1030];
        println!(
            "planted group: after 513 ids (points {before:?}) a call of 517 at groups of 2 with \
             a failure planted at unit 1: {}; the model at {pos} (want 513), points {points:?} \
             (want {before:?}); the call again: {}, stores {}, logits {}, points \
             {after_points:?} (want [512, 513, 1024, 1030]), against the same two calls unplanted {}",
            match &failed {
                Ok(t) => format!("token {t}"),
                Err(e) => format!("error \"{e}\""),
            },
            match &again {
                Ok(t) => format!("token {t} (unplanted {want_tok})"),
                Err(e) => format!("error \"{e}\""),
            },
            diff.as_deref()
                .map_or("bit for bit".to_string(), |d| format!("differ at {d}")),
            if logits == want_logits {
                "bit for bit"
            } else {
                "differ"
            },
            verdict(ok)
        );
        Ok(ok)
    }

    /// (l1) on the plain session's load: one KDA lane, the stores the header's
    /// bytes at that lane; a verify of two rows refused by name in eager
    /// mode and in its capture, the model standing where it stood with the
    /// stores as they were, and the step after it the plain step. The model
    /// left reset, in the step mode it came in.
    fn one_lane(m: &mut Glm5nextModel, toks: &[u32]) -> Result<bool, GateError> {
        const WANT: &str = "on a load of one KDA lane";
        let mode = m.mode();
        m.reset()?;
        m.set_mode(StepMode::Eager);
        let body = m.body("one lane")?;
        let lanes = body.lanes();
        let (stores, want) = (body.store_bytes(), store_bytes(CTX_PP, 1));
        let t0 = m.step(&toks[..1])?;
        let before = store_digests(m)?;
        let pos = m.pos();
        let rows = m.step_rows::<2>([toks[1], toks[2]]);
        let captured = m.capture_rows::<2>();
        let after = store_digests(m)?;
        let stood = m.pos() == pos && after == before;
        fn named<T>(r: &Result<T, GpuError>) -> bool {
            matches!(r, Err(GpuError::Shape { detail, .. }) if detail.contains(WANT))
        }
        let t1 = m.step(&toks[1..2]);
        let reset_ok = m.reset().is_ok();
        let plain = m.step(&toks[..1]).and_then(|_| m.step(&toks[1..2]));
        m.reset()?;
        m.set_mode(mode);
        let ok = lanes == KdaLanes::One
            && stores == want
            && named(&rows)
            && named(&captured)
            && stood
            && reset_ok
            && matches!((&t1, &plain), (Ok(a), Ok(b)) if a == b);
        let text = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        println!(
            "(l1) the plain load: {} KDA lanes, store bytes {stores} (want {want}, derived at one \
             lane); after a step ({t0}) a verify of two rows: {}; its capture: {}; the model at \
             {pos} with its stores as they were ({stood}); the next step {} (plain {}) {}",
            lanes.count(),
            match &rows {
                Ok(r) => format!("tokens {r:?}"),
                Err(e) => format!("error \"{e}\""),
            },
            match &captured {
                Ok(n) => format!("{n} nodes"),
                Err(e) => format!("error \"{e}\""),
            },
            text(&t1),
            text(&plain),
            verdict(ok)
        );
        Ok(ok)
    }

    /// (pr): a call one position past the stores, on each feed.
    fn refused_past(m: &mut Glm5nextModel, ids: &[u32]) -> Result<bool, GateError> {
        m.reset()?;
        let zero = store_digests(m)?;
        let mut ok = true;
        for mode in [PrefillMode::Batch, PrefillMode::Steps] {
            set_prefill(m, mode)?;
            let r = feed(m, &ids[..CTX_PP + 1]);
            let named = matches!(&r, Err(GpuError::Shape { detail, .. })
                if detail.contains(&format!("past the {CTX_PP} positions")));
            let same = store_digests(m)? == zero;
            let pass = named && m.pos() == 0 && same;
            println!(
                "prompt past the stores ({} feed): {} ids: {}; pos {} stores as the reset's {same} {}",
                mode.name(),
                CTX_PP + 1,
                match &r {
                    Ok(t) => format!("token {t}"),
                    Err(e) => format!("error \"{e}\""),
                },
                m.pos(),
                verdict(pass)
            );
            ok &= pass;
        }
        set_prefill(m, PrefillMode::Batch)?;
        Ok(ok)
    }

    /// Layer `l`'s attention norm, whose first value (pf) sets to NaN.
    fn patch_attn_norm(
        m: &mut Glm5nextModel,
        l: usize,
        bytes: [u8; 4],
    ) -> Result<[u8; 4], GateError> {
        let name = names::attn_norm(l);
        let (gpu, w, _) = m.body_parts("gate_glm5next_e2e patch_attn_norm")?;
        let Some(DevWeight::F32 { w: gain, .. }) = w.get(&name) else {
            return Err(format!("{name} is not resident as F32").into());
        };
        patch_bytes(gpu.stream(), gain.buf(), 0, bytes)
    }

    /// (pf) at groups of `g`: a NaN in layer 0's norm; a step and a batch
    /// call end in a fault at layer 0, the model poisoned — the batch's the
    /// step's with the GEMM's quantizer's site added ([`FaultSite::QuantColumn`],
    /// the smallest code: a batch of nine runs its projections on the GEMM,
    /// whose quantizer refuses the normed input's NaN block, and the NaN it
    /// leaves in every output row meets the step's sites after it); a call of
    /// two batches ends in the batch's after the group that holds its first,
    /// with no checkpoint taken or sealed of the faulted state, and so does
    /// that call with the NaN in the last KDA layer's norm instead (the fault
    /// at that layer, after every store of the first batch reached its take);
    /// the weight put back, a reset and the batch call give `clean`, (pb)'s
    /// argmax at nine positions at groups of one.
    fn batch_fault(
        m: &mut Glm5nextModel,
        ids: &[u32],
        two: &[u32],
        clean: Option<u32>,
        g: usize,
    ) -> Result<bool, GateError> {
        m.reset()?;
        let old = patch_attn_norm(m, 0, f32::NAN.to_le_bytes())?;
        let step = m.step(&ids[..1]);
        let step_poison = m.poisoned();
        m.reset()?;
        let batch = prefill(m, ids);
        let batch_poison = m.poisoned();
        let again = prefill(m, ids);
        m.reset()?;
        let zero_points = m.body("batch fault")?.checkpoints().positions();
        let long = prefill(m, two);
        let long_points = m.body("batch fault")?.checkpoints().positions();
        patch_attn_norm(m, 0, old)?;
        // The same call with the NaN in the last KDA layer's norm: the fault
        // comes after the first batch's every store reached its take.
        let last_kda = m
            .body("batch fault")?
            .kinds()
            .iter()
            .rposition(|k| k.mixer == MixerKind::DeltaRule)
            .ok_or("no KDA layer")?;
        m.reset()?;
        let old_late = patch_attn_norm(m, last_kda, f32::NAN.to_le_bytes())?;
        let late = prefill(m, two);
        let late_points = m.body("batch fault")?.checkpoints().positions();
        patch_attn_norm(m, last_kda, old_late)?;
        m.reset()?;
        let restored = prefill(m, ids);
        m.reset()?;
        let fault_of = |r: &Result<u32, GpuError>| match r {
            Err(GpuError::Fault { fault, .. }) => Some(*fault),
            _ => None,
        };
        let (fs, fb) = (fault_of(&step), fault_of(&batch));
        let quant = FaultSite::QuantColumn as u32;
        let with_quant = |f: Fault| (f.layer, f.code.min(quant), f.sites | (1 << quant));
        let fb_is_gemm = fs
            .zip(fb)
            .is_some_and(|(s, b)| (b.layer, b.code, b.sites) == with_quant(s));
        let early = fault_of(&long) == fb && long_points == zero_points;
        let late_ok = fault_of(&late).is_some_and(|f| f.layer as usize == last_kda)
            && late_points == zero_points;
        let named = fs.is_some()
            && fb_is_gemm
            && fs.is_some_and(|f| f.layer == 0)
            && step_poison == fs
            && batch_poison == fb;
        let refused = matches!(again, Err(GpuError::Poisoned { .. }));
        let back = clean.is_some() && matches!(restored, Ok(t) if Some(t) == clean);
        let ok = named && early && late_ok && refused && back;
        let show = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        println!(
            "batch fault (groups of {g}): NaN in blk.0.attn_norm.weight[0]: a step: {}; a batch \
             of {}: {}; \
             poisoned {} / {}; the next call: {}; a call of {}: {}, checkpoints {long_points:?} \
             (the reset's {zero_points:?}); with the NaN in layer {last_kda}'s norm instead, a \
             call of {}: {}, checkpoints {late_points:?}; the weight put back and a reset: {} \
             (want token {}) {}",
            show(&step),
            ids.len(),
            show(&batch),
            step_poison.map_or_else(|| "none".to_string(), |f| f.to_string()),
            batch_poison.map_or_else(|| "none".to_string(), |f| f.to_string()),
            show(&again),
            two.len(),
            show(&long),
            two.len(),
            show(&late),
            show(&restored),
            clean.map_or_else(|| "none".to_string(), |t| t.to_string()),
            verdict(ok)
        );
        Ok(ok)
    }
}
