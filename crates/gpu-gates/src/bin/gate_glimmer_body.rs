//! The Muse Glimmer body gate: `bloomery_gpu_glimmer`'s step (one token a launch chain) and prompt pass (units of up to 512 rows)
//! on the two routes the body serves. The folder route runs the cut of the vendor's NVFP4 folder
//! (`tools/fixture-cuts/glimmer-nvfp4.json`, layers 0 to 3) against the frozen f32 forward of that cut
//! (`refset::arch::glimmer::nvfp4::FX`, sets a to e, the W4A16 arm: every activation f32 in the oracle, the body's sites quantize
//! theirs to 8 bits). The GGUF route runs the cut of Meta's Q4_K file (`tools/ref/glimmer-q4k-cut.py`, layers 0 to 3 in the
//! file's stored bytes, in `<fixture root>/glimmer-q4k/`) against mainline llama.cpp's frozen node dumps of the whole
//! file (`refset::arch::glimmer::LCPP`, sets a to d): layer l of the cut is layer l of the file, so the dumps' taps of layers 0 to 3
//! are the cut's. Each sequence is fed whole, teacher-forced on its ids, so a tap row is the oracle's row of the same position.
//!
//! The clauses (each line ends in PASS or FAIL):
//!
//! - `taps_<set>_<walk>`: every tap the body keeps (the embedding norm and each layer's output at every position from the set's
//!   first tapped one; the attention's pre-norm rows, its output projection, the join's output, the block's pre-norm rows and its
//!   down rows at layers 0 to 3) within a band of the oracle's row, relative L2 over the row. The walks on the folder route are
//!   `steps` (a one-row step's attention projections on the gemv, within [`TAP_BAND_NARROW`]), `steps_wide` (the same steps with
//!   the wide arm), `pass_seat` (the prompt as units of 512 rows, then the tail by steps on the gemv: the mix the seat serves,
//!   within [`TAP_BAND_NARROW`]) and `pass_wide` (the same pass with the tail on the wide arm: the wide arm's walk end to end),
//!   the wide-arm walks within [`TAP_BAND`]. A row with a value that is not finite is at distance infinity.
//! - `logits_<set>_<walk>`: `result_output` at every row from the prompt's last position within [`LOGITS_BAND_NARROW`] (`steps`,
//!   `pass_seat`) or [`LOGITS_BAND`] (`steps_wide`, `pass_wide`); the pass
//!   walk's first row is the pass tail's (`Head::enqueue_softcapped`, the softcap of 20 in its epilogue). Every
//!   row whose oracle top-1 margin is past [`ARGMAX_MARGIN`] has the body's argmax equal to the oracle's: the relative distance
//!   spreads over 202,048 values and does not bound the top-1.
//! - `join_<set>`: each sandwich join recomputed on the host from the body's own taps (the post norm at the description's epsilon
//!   over the output projection's rows, times the resident gain, added to the layer's input) agrees with the body's join output
//!   within [`JOIN_BAND`]. The post norm's epsilon moves a tap by 4.9e-3 of a row at most on the cut (set e, layer 2), below the
//!   body's own quantization noise against an f32 oracle, so the oracle's taps cannot hold it; this clause does.
//! - `pass_is_steps_<set>`: the `pass_wide` walk's taps and logits against the `steps_wide` walk's, within [`WALK_BAND`], bit
//!   counts printed, and at least one tap row compared.
//! - `wrap_pass_is_steps`: [`WRAP_IDS`] ids (set d's, repeated) past the window ring's physical rows (the cut's `ring_rows(2048,
//!   ctx)`), the pass's last row against the steps' within [`WALK_BAND`]. It compares the two walks and nothing else: the
//!   oracle's rows end at position 2,207, inside the ring's 2,560.
//! - `rollback_reach`: a turn of [`WRAP_IDS`] ids, rolled back [`REACH`] positions (the ring's whole reach), continued by steps and
//!   by a pass on ids other than the ones it wrote there, against a fresh run of the same ids within [`WALK_BAND`]; one position
//!   deeper is refused by name, the body standing where it did.
//! - `fused_is_split_<set>`: the served pass with its dense blocks through the one gate and up launch (`BLOOMERY_PASS_MLP`)
//!   against the served pass on the split launches within [`FUSED_BAND`], the launch's two block orders bit for bit, its
//!   launches counted.
//! - `wide_unit_<set>_<arm>`, `wide_unit_bytes_<arm>`: units of 2,048 rows (`BLOOMERY_PASS_ROWS`) against units of 512 bit for
//!   bit on each served arm, over a prompt of one unit and a tail and one whose second unit wraps the window ring; the wide
//!   pass's bytes within its plan.
//! - `joined_norm_<set>_<arm>`: the served prompt's joins, norms and FP4 roundings one launch each (`BLOOMERY_PASS_JOIN`) against
//!   three, its logits rows and the steps' after it bit for bit, the launches counted.
//! - `short_tail_verify`: on the fused units of 2,048, a prompt of one unit and 5 rows, three steps and a verify of
//!   [`VERIFY_ROWS`] rows, against units of 512: every logits row, id and verify row bit for bit.
//! - `tail_517`: a prompt of 517 ids, one unit of 517 rows against one of 512 and one of 5: the first 512 positions' rows bit
//!   for bit, the last five and the logits within [`TAIL_BAND`].
//! - `tapped_chunks`: a tapped prompt on units of 2,048 hands its sink at most [`PASS_ROWS`] rows a call, contiguous, the rows
//!   of the units of 512 bit for bit.
//! - `tapped_card`: the same prompt with its rows taken on the card by a second stream, on units of 512 and of 2,048: a call a
//!   unit, contiguous, the host path's rows and argmax bit for bit.
//! - `cut_to_context`: the served fused shape on a load of 512 positions starts, its pass within the reserve, and serves a
//!   prompt and the steps after it bit for bit with the load of [`CTX`] positions.
//! - `narrow_is_wide_<set>`: the steps walk (the attention projections of a one-row step on the gemv) against the steps walk with
//!   the wide arm, within [`NARROW_BAND`], with the gemv arm held by the scratch, and with no row bit for bit the same past the
//!   first attention site: the rows the two arms may hold identical are the embedding norm's and layer 0's attention pre-norm
//!   rows, which no projection has touched. `pass_is_steps_<set>` and the wrap clause hold the wide pass to the wide-arm steps. The
//!   clause measures how far the arms are apart, and not that every site ran the gemv: a route that takes the q site alone moves
//!   every row past the first site as well (the mutants below), which is what `arm_sites_<set>` is for.
//! - `arm_sites_<set>`: the attention projection launches of the step's scratch counted by arm at enqueue
//!   (`Scratch::take_arm_sites`): the seat's steps are all gemv (some, and no wide launch), the wide-arm steps all wide,
//!   `pass_seat`'s and `rows`'s tail steps all gemv (none when the set has no tail) and `pass_wide`'s tail steps no gemv. The
//!   units of a pass run on the pass's own scratch, which this count does not read (`rows_are_steps_<set>` holds those of a
//!   verify's width to the gemv steps bit for bit). The quad launches (`ArmSites::quad`, one launch for a layer's q, output
//!   gate, k and v at one column, each counted in `gemv` too) are exact: `steps` holds one per layer whose four are NVFP4 (the
//!   description's tensor types) at every position, `pass_seat` and `rows` one per such layer at every tail step, the
//!   wide-arm walks none.
//! - `rows_quad_<set>`: the attention launches of the `rows` and `rows_served` walks' prompt passes of [`VERIFY_ROWS`] rows
//!   (the pass's own scratch, `pass_take_arm_sites`): `rows` one quad an eight rows and quad layer and none on the wide arm
//!   or the W4A16 arm; `rows_served` the W4A16 arm's five projections a unit of two rows or more and layer whose five are NVFP4
//!   (`Scratch::set_served`), the quad at a one-row unit, none on the wide arm; and the dense block's W4A16 arm
//!   (`pass_take_ffn_w4a16`) a layer of every `rows_served` unit of two rows or more where every layer's three dense sites
//!   are NVFP4 at whole 128-value widths, never in `rows`. The quad at a verify's columns is the gemv's bit for bit and
//!   the W4A16 arms move the rows within the served bands, so a route that stops firing moves no clause but this count.
//! - `rows_are_steps_<set>`: the prompt as passes of [`VERIFY_ROWS`] rows, a verify's width (each attention projection
//!   columns of the gemv, as the step's), against the steps walk: every tap row bit for bit, the logits within [`WALK_BAND`].
//!   Every walk clause runs on the twin (`set_rows_exact` on, the dense block's sites the step's gemv).
//! - `taps_<set>_rows_served`, `logits_<set>_rows_served`, `served_rows_are_steps_<set>` (and `gguf_served_rows_are_steps_<set>`):
//!   the same passes as served (`set_rows_exact` off), the dense block on its wide arm where `rows_wide` takes it (the
//!   folder's NVFP4 sites on a native FP4 build): held to the oracle within [`SERVED_TAP_BAND`] and [`SERVED_LOGITS_BAND`],
//!   and to the steps within [`SERVED_BAND`] with every row of the last layer's output moved; where the arm is not taken
//!   (the GGUF cut's Q4_K at a verify's width), to the steps bit for bit. The argmax agreement with the steps is printed.
//! - `taps_<set>_pass_served`, `logits_<set>_pass_served`, `served_pass_is_steps_<set>`: the prompt as a load serves it with both
//!   levers unset, whole units with `set_rows_exact` off, the attention projections on FP4 rows (`BLOOMERY_PROJ_ACT=fp4`) and the
//!   attention on the tensor cores (`BLOOMERY_PASS_ATTN=tiles`), then the tail by steps: a unit past a verify's rows runs every site on the
//!   native FP4 product and one of 48 rows or more (set d) the tensor-core walk; held to the oracle and to the steps in the
//!   served rows' bands. `pass_served_arms_<set>` counts both at enqueue.
//! - `taps_<set>_pass_served_q8`, `logits_<set>_pass_served_q8`, `served_pass_q8_is_steps_<set>`, `pass_served_q8_arms_<set>`: the
//!   same walk under both levers' other word (`q8`, `rows`): the attention projections on 8-bit rows, none on the FP4 product, the
//!   attention a row at a time, the dense block on its wide arm; the same bands.
//! - `tiles_is_steps_<set>`, `wrap_tiles_is_steps`: `pass_wide`'s walk and the wrap's with the tensor-core attention alone
//!   (`set_attention_tiles` on, the projections and the dense block exact) against the wide-arm steps: within [`TILE_BAND`] where
//!   a unit holds 48 rows, else bit for bit. The served bands cannot see a dropped window; this one is below it. The launches
//!   of the walk are counted: every unit of 48 rows or more at every layer, and no other. Mutants: the kernel handed the
//!   store's rows for its window; `enqueue_attention_tiles` refusing a windowed layer (the count alone sees it).
//!   `gguf_tiles_is_steps_d` is the same clause on the GGUF cut's set d.
//! - `unset_arms`, `gguf_unset_arms`: what a load serves with the pass's levers unset (`set_prompt_arms`, `PassShape::served`): on
//!   the folder FP4 rows, the joined norm launch and units of [`PASS_ROWS_MAX`] rows through the fused gate and up launch where the
//!   build has the product and the card is not an integrated one (else 512 rows on the split launches), and the tensor-core
//!   attention; on the GGUF cut 8-bit rows and split joins, each with its reason, over the file's values, and the tensor-core
//!   attention, the shape of an unset load being NVFP4 made of its Q4_K matrices with the fused launch and units of
//!   [`PASS_ROWS_MAX`] rows on such a build and card, and units of 512 rows on the split launches over the file's values
//!   elsewhere and on a load with no room (`PassShape::settled`).
//!   A body with no prompt pass yet takes neither and refuses a named one, or the load stops.
//! - `gguf_fp4_refused`: `set_attention_fp4(true)` on the GGUF cut, whose Q4_K projections have no FP4 rows, is refused by name.
//! - `graph_is_eager`: the captured step (the graph the seat and the timed row replay, taps off) from position 0 over set a's ids,
//!   each position's logits row against the eager walk's within [`WALK_BAND`], the graph's node count printed.
//! - `graph_census`: that graph's launches counted by entry against what the description's tensor types give a one-row step:
//!   `nvfp4_gemv1_quad` one per layer whose q, output gate, k and v are NVFP4, `nvfp4_gate_up_silu` one per layer whose gate and
//!   up are NVFP4 of one shape, `nvfp4_gemv1` one per other NVFP4 product (the attention's output and the dense block's down of
//!   every layer, the head), `rms_norm_narrow` two a layer and the embedding's and the head's, `gated_join_narrow` two a layer,
//!   and none of the entries they replace (`rms_norm`, `gated_join`, `nvfp4_gemv`, `swiglu`): a condition that stops a route from
//!   firing leaves every value and every other clause as it was and is read here.
//! - `gguf_taps_<set>_<walk>`, `gguf_pass_is_steps_<set>`, `gguf_rows_are_steps_<set>`: the GGUF cut's taps of layers 0 to 3
//!   (set a: the embedding norm and every tap of the six the body keeps; sets b, c and d: each layer's output; d at its one
//!   step, position 2,199, past the window's reach of the BOS) within [`GGUF_TAP_BAND`] of the node dumps' rows, the wide-arm
//!   pass against the wide-arm steps, and passes of [`VERIFY_ROWS`] rows against the steps, each bit for bit. As on the folder,
//!   `gguf_narrow_is_wide_<set>` holds the seat's steps to the wide-arm steps within [`GGUF_NARROW_BAND`] on the same terms as
//!   the folder's clause (gemv arm held, no row the same past the first attention site), and `gguf_arm_sites_<set>` the launches
//!   by arm as `arm_sites_<set>` reads them, with no quad launch on any walk (the quad entry is NVFP4's, the cut's sites are
//!   Q4_K). The cut's `result_output` is the four-layer head's: no frozen set holds it.
//! - `mixed_*`: the GGUF cut requantized to a type a site (the variant `glimgsq` of `tools/fixture-variants.tsv`: IQ1_S, IQ1_M,
//!   IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K and Q2_0 each at an attention projection and at a block matrix, a BF16
//!   embedding and an IQ3_S head), over set a's ids. `mixed_types`: the file holds them. `mixed_block_is_dequant`: every layer's
//!   down rows, of the steps and of the wide pass, against the f64 products of `dequant_row`'s rows with the block's own input
//!   rows, within [`MIXED_BAND`]. `mixed_host_layers`: the steps' rows after layers 2 and 3 against a load whose first
//!   [`MIXED_HOST`] layers the host runs, within [`MIXED_HOST_BAND`]: the attention's sites and the embedding.
//!   `mixed_graph_is_eager`, `mixed_pass_is_steps_a`, `mixed_rows_are_steps_a`, `mixed_narrow_is_wide_a`, `mixed_arm_sites_a`
//!   and `mixed_served_rows_are_steps_a` are the clauses of those names above on this file.
//! - `gguf_served_sites_<set>`, `mixed_served_sites_a`: the attention projections and dense blocks that ran on BF16 rows
//!   (`pass_take_arm_sites`, `pass_take_ffn_w4a16`): all five and the one a layer of every served unit of two rows or more,
//!   whatever the layer's types, and none in the walks held to the steps.
//! - `mixed_twin_*`: the variant on a load whose long units read their low-bit matrices as NVFP4 made on the card
//!   (`BLOOMERY_PASS_WEIGHTS=fp4`), over set d's ids as one unit. `mixed_twin_block_is_dequant`: every layer's down rows of that
//!   unit as `mixed_block_is_dequant` holds them, within [`TWIN_BAND`]. `mixed_twin_arms`: a fused launch a layer, and the q,
//!   output gate and O of every layer on FP4 rows beside its Q8_0 k and v. `mixed_twin_joined_norm`: the unit's logits with its
//!   joins fused bit for bit those of the split joins, one joined launch a sub-layer but the last. `mixed_twin_short_is_file`: a
//!   prompt of fewer rows than a twin is made for, and the steps after it, bit for bit the load on the file's values.
//!   `mixed_twin_apart`: the two words that round one side alone (`fp4-weights`, `fp4-rows`), each on a load of its own,
//!   between `ROUNDED_LEAST` and [`TWIN_BAND`] on the split launches with no projection on FP4 rows; a word whose rounding never
//!   ran (`WideActs::read_as_fp4` without its call) is under the first.
//!   `mixed_twin_bytes`: the pass holds no more than its plan. On a build with no native FP4 product the word is refused by name
//!   (`mixed_twin_refused`). Mutants: the down's planes never written (`gated_twin` without its second `write_held`: refused by
//!   name, the load's first prompt stops); the up's site in the gate's slot (`over_twin` zipping `[0, 0, 0]`: the same); the
//!   attention's O projection given the query's planes (`enqueue_out` without its write: the same).
//! - `refusals`: an id past the vocabulary refused by name before any unit or step, an empty prompt, and the model steps after them.
//! - `slots_together_<load>_<arm>`: the next rows of several resident sequences as one pass (`GpuModel::step_slots`,
//!   `bloomery_gpu_glimmer::slots`), [`ROUNDS`] rounds of [`TOGETHER`]'s passes: two, four and eight slots, slot 0 first and not
//!   first, and two slots of several rows each. The sequences are of different lengths ([`SLOT_PROMPTS`]), one of them past the
//!   window ring's physical rows. Every row's logits against the same sequence stepped alone after the same prompt, every id the
//!   argmax of its own row, and each slot's plain step after the passes against its next step alone. The loads are the folder's
//!   cut with f16 keys and values and the GGUF cut with the full-attention layer's in [`SLOTS_KV`]. The arm `exact`
//!   (`set_slots_exact` on, `BLOOMERY_SLOT_ROWS=exact`) is held to [`WALK_BAND`]; `served` (off, under the unset levers) to
//!   [`SERVED_BAND`], the attention's W4A16 launches counted on both loads.
//! - `slots_subset_<load>_<arm>`: passes of three slots and two without slot 0 ([`SUBSET`]), their rows as above; the next step of
//!   every slot outside them is its next step alone bit for bit.
//! - `slots_one_row_<load>_<arm>`: passes of one row ([`SINGLE`]): each row the step's bit for bit.
//! - `slots_beside_any_<load>_<arm>`: a slot's rows in a pass of two ([`BESIDE`]) are bit for bit the same beside another
//!   sequence at another position: on the arm `served`, whose band is wide, what a neighbour's row or words would move.
//! - `slots_graphs_held_<load>_<arm>`: captured passes of every pair of slots ([`PAIRS`]), then of the first again, whose capture
//!   is gone: every row as above, no more graphs held than `SlotRows::HELD_PASSES`, and the 8-slot pass's nodes within what the
//!   plan counts (`pass_graphs`) on the default arms.
//! - `slots_graph_is_eager_<load>_<arm>`: `slots_together`'s passes captured and replayed, every row the eager pass's bit for bit;
//!   a slot more adds [`SEQ_LAUNCHES`] launches a layer to a captured pass and nothing else but, past the slots a device reads side by side of a file with
//!   Q4_K or Q6_K sites, their token-major copies ([`TOKEN_MAJOR`]). The launches of a step are printed.
//! - `slots_refused_<load>`: refused by name, with every sequence's next step then its next step alone bit for bit: an id past the
//!   vocabulary, armed taps, armed draft taps, a sequence that stands elsewhere, the second range of a pass whose first is sound,
//!   and rows past the context; and before the load made its prompt pass, a pass of two slots.
//! - `slots_saved_on_a_lane_<load>`: a slot past its ring's rows saved at its prompt's end on a save lane (`seq_save_async`) and
//!   stepped on as soon as the front of the copy has landed: the state's rows are bit for bit those of the save the model waits for
//!   (`seq_save`), taken before it; the front fills the bytes of every ring and of the full-attention rows a call that goes on
//!   from the prompt's end may write; and the state put back on another slot steps as the first did, bit for bit. Mutant: the
//!   rings laid in the rest of the copy (`gpu-glimmer/src/seq.rs`, `LayerCopy::rows`, the two parts swapped).
//! - `slots_marked_beside_a_state_<load>`: a save lane (`seq_lane`) has room for every slot's mark of its prompt's end
//!   (`seq_mark`) beside the bytes it was asked for: with all the marks on it, what is left is those bytes, and a slot's state
//!   fits them. Mutant: the lane sized to the asked bytes alone: the marks take the state's room, and the save finds none.
//! - `slots_host_refused`: a load whose first layer the host runs refuses a pass of several slots by name.
//! - `finite_and_fault_clean`: every row read (taps and logits, both models) is finite and the fault words clean; the slot clauses
//!   read their own loads' fault words.
//!
//! Fixture-only here (`tools/ref/fixture-only.sh`): the sets are the cuts'.
//!
//! Mutants, each applied to the tree on the box, run, and reverted (2026-12-19); the clauses that went red, the reading that
//! decides, and what stayed green:
//! - a NaN in the first row of every `l_out-1` tap read (`body.rs`): `taps_*` (`worst l_out-1 inf`), `join_*`, `pass_is_steps_*`,
//!   `wrap_pass_is_steps`, `gguf_taps_*` red and `finite_and_fault_clean` (`417 not finite (first: tap l_out-1 at position 0)`);
//!   this gate's predecessor on the same body: 34 of 34 clauses PASS, exit 0.
//! - the absent `rope.pairing`'s default changed from NORM to NEOX (`hparams.rs`): `gguf_taps_{a,b,c,d}_*` red, worst 1.158e0 (a),
//!   7.284e-1 (b), 9.019e-1 (c), 6.638e-1 (d) against 5e-2; the folder route, whose file names its pairing, green.
//! - gate and up swapped at the dense sites (`body.rs`): `taps_*` red on every set (worst 3.4e1 to 4.2e1), `logits_*` red, and
//!   `gguf_taps_*` red (worst 3.706e1 at set a).
//! - the window dropped on every sliding layer (`muse.rs`): `taps_d_*` red (worst 7.939e-2 at ffn_norm-1, position 2,201) and
//!   `logits_d_*` (4.444e-2); sets a, b, c and e green (their positions stay inside the window). `gguf_taps_d_*` stays green at
//!   2.134e-2: the file's set d holds one row, the window is held by the folder's set d. `rollback_reach` goes red as well: a
//!   body with no ring accepts the cut one past the ring's reach.
//! - rope on the full layers too (`muse.rs`): `taps_{a,b,c,d}_*` red (worst 3.683e-1 at ffn_norm-3, set a; 2.290e-1 b, 2.636e-1
//!   c, 3.455e-1 d), `logits_{a,b,c,d}_*` red (worst 2.990e-1) and `gguf_taps_*` red (9.150e-2 at set d to 1.555e-1 at set c);
//!   set e green (it holds positions 0 and 1 only, where the rotation is the identity or nearly), the walk clauses green.
//! - the post norm's epsilon 1e-5 in the body alone (`body.rs`): `join_*` red, 2.661e-4 (set c) to 1.809e-3 (set e) against
//!   1e-4; every `taps_*` green. (The gate reads the epsilon from the description it loaded, so a change in the description moves
//!   body and host together and shows nothing here.)
//! - the ring's reach one deeper (`cut_keeps`): `rollback_reach` red (`514 deep refused by name false, body stands at 3000 false`);
//!   with this clause's `REACH` at 514 as well, so the cut is accepted and continued, the comparison itself is red: `9 continued
//!   rows, 0 bit for bit, worst 9.827e-2` against 1e-6 (the first row reads ring row 439, which position 2,999 overwrote, and
//!   the rows after it read the key that row wrote), the 515-deep cut refused by name.
//! - the vocabulary check of `prompt_steps` removed: `refusals` red (`by steps named false with the model at position 0 false`)
//!   and `finite_and_fault_clean` red (the stray id faulted the model).
//! - the verify-width route off (`attention_h128.rs`, `Scratch::narrow_takes` true at one row only, the rule before it): every
//!   `rows_are_steps_*` red, 80/1000 (a) to 4/50 (e) tap rows bit for bit, worst 2.426e-2 to 2.800e-2 against 1e-6, and every
//!   `gguf_rows_are_steps_*` red, 32/400 (a) to 2/25 (d), worst 1.047e-2 to 1.769e-2; every other clause green.
//! - the pass walk's rows scaled by 1 + 3e-6 in this gate: `pass_is_steps_*`, `gguf_pass_is_steps_*`, `wrap_pass_is_steps` red
//!   (worst 3.016e-6 against 1e-6; the band before the re-pin, 1e-5, passed it); scaled in `walk_distance`, every walk
//!   comparison: those and every `rows_are_steps_*` and `gguf_rows_are_steps_*` red, 19 clauses, every other one green.
//! - the top logit of every row lowered by 1.2 in this gate: `logits_*` red (`worst max-abs 1.250e0`, on the rows the margin
//!   decides; the argmax of those rows itself stays equal at that size) and `graph_is_eager` (the graph's rows are not lowered).
//! - the narrow arm (`attention_h128.rs`; one temporary build of the gate, the variant picked by an environment variable and the hook
//!   removed after; folder sets a to e, GGUF sets a to d, each distance a [measured] worst over the sets):
//!   - the O site's gemv quantizing the attended rows where the gated rows belong: `taps_*_steps` red (2.056e1 to 3.081e1),
//!     `logits_*_steps` red (0.996 to 1.183), `narrow_is_wide_*` red (5.17 to 13.4), `gguf_taps_*_steps` red (0.584 to 19.2) and
//!     `gguf_narrow_is_wide_*` red (0.960 to 5.60); `arm_sites_*` green [derived: every site still launches the gemv; this
//!     mutant ran before the clause existed].
//!   - the q, k, v and gate gemvs reading layer 0's normed column in every layer: `taps_*_steps` red (3.07 to 5.51),
//!     `logits_*_steps` red (0.659 to 1.57), `narrow_is_wide_*` red (4.49 to 21.5), `gguf_taps_*_steps` red (1.05 to 2.38) and
//!     `gguf_narrow_is_wide_*` red (2.99 to 8.60); `arm_sites_*` green [derived, as above].
//!   - the switch never on: `narrow_is_wide_*` red (`1000/1000 tap rows bit for bit, 920 of them past the first attention site` at
//!     set a, GGUF set a `400/400 ... 368`) and `arm_sites_*` red (`steps 0 gemv 800 wide`); the taps and logits clauses stay green,
//!     the seat's steps then being the wide arm's.
//!   - the q projection alone on the gemv (k, v, gate and output wide): `narrow_is_wide_*` and every taps and logits clause stay green
//!     (worst 1.09e-2 to 2.33e-2 on the folder, 9.26e-3 to 1.64e-2 on the GGUF cut; no row is bit for bit the same past the first
//!     site, the rows at position 0 moving by 1.4e-8 of a row); `arm_sites_*` red (`steps 160 gemv 640 wide` at set a,
//!     `gguf_arm_sites_a` `64 gemv 256 wide`).
//!
//! Host tests: the part-way guard's test in `crates/gpu-glimmer/src/body.rs` is red with the `u32::MAX` test removed
//! (`unwrap_err() on an Ok value: 0`); the template pin in `crates/serve/tests/dsml.rs` is red with `to=commentary` changed.
//! Not rerun this round, so not listed with red lines: the tail without the softcap, `checked_sub` and the NaN gain of the G2b
//! header.

#[cfg(feature = "glimmer")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(feature = "glimmer")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glimmer")]
mod gate {
    use crate::gate_card;
    use bloomery_gpu::GpuError;
    use bloomery_gpu::folder::{Folder, Model};
    use bloomery_gpu::gemm::BlockOrder;
    use bloomery_gpu::model::{SlotRange, SlotRows, StepMode};
    use bloomery_gpu_gates::{GateError, RefManifest, data_dir, ref_tensor_logical_in, verdict};
    use bloomery_gpu_glimmer::{
        DenseArm, GlimmerBody, GlimmerModel, HostHead, PASS_ROWS, PASS_ROWS_MAX, PassShape, Tap,
        TapKind, VERIFY_ROWS, attach_host, attach_pass_shaped, attention_narrow_held,
        attention_take_arm_sites, draft_tap_width, pass_graphs, pass_take_arm_sites,
        pass_take_ffn_fused, pass_take_ffn_w4a16, pass_take_joins, prefill_inputs_shaped,
        price_slots, prompt, prompt_on_card, prompt_steps, prompt_tapped, rows_wide, seq_bytes,
        seq_lane, seq_mark, seq_prompt_end, seq_resume, seq_save, seq_save_async, seq_save_bytes,
        set_attention_fp4, set_attention_narrow, set_attention_tiles, set_draft_taps,
        set_pass_dense, set_pass_join, set_prompt_arms, set_rows_exact, set_slots_exact, set_taps,
        take_taps,
    };
    use bloomery_levers::PassWeights;
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use gguf::quant::{GgmlType, dequant_row};
    use model::arch::glimmer::place::{PlanInputs, plan_inputs};
    use model::arch::kv_quant::{KvPair, KvSideFmt};
    use model::arch::models::Residual;
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use refset::arch::glimmer::nvfp4::{self, FX, FX_SETS, Seq};
    use refset::arch::glimmer::{self as lcpp_sets, LCPP};
    use refset::arch::prompt_tables;
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};

    pub const NAME: &str = "gate_glimmer_body";

    /// The relative L2 distance of a tap row from the oracle's the body may keep.
    // PIN(2026-12-19): kept at 3e-2, now from readings. The body's sites quantize their activations to 8 bits in blocks of 128
    // (dp4a), the oracle's are f32: per tap [derived] 6e-3 to 2e-2 over the four layers, which under-reads. [measured, the
    // round's fixture run on the box, 25 taps x 5 sets x 2 walks] the worst row is 2.765e-2 (set d, ffn_out-2, position 2,099),
    // the other sets' worst 2.702e-2 (a), 2.609e-2 (b), 2.628e-2 (c), 1.811e-2 (e): the band is 1.08 times over the worst. Above
    // it, the effect of the mutants the taps cover: the window dropped 7.939e-2 at ffn_norm-1 (set d, position 2,201, 2.6 times
    // the band) [measured on the body, the round's run] and 5.20e-2 at l_out-1 there [the oracle's mutant]; rope on the full
    // layers 3.683e-1 at ffn_norm-3 (set a) [measured on the body, the round's run] and 2.96e-1 at l_out-3 (set a, w4a16) [the
    // oracle's mutant, tools/ref/glimmer-mutants.py]. The unmutated runs of the round read the same bits (2.765e-2 each time):
    // the headroom prices a compiler or card change.
    const TAP_BAND: f64 = 3.0e-2;

    /// The relative L2 distance of a logits row from the oracle's. PIN(2026-12-19): kept at 3e-2 [measured] worst 2.575e-2
    /// (set c, position 34, 1.17 times under the band; the head adds one more quantized site and a norm to the taps' noise);
    /// rope on the full layers moves `result_output` 2.96e-1 on set a, the window dropped 4.444e-2 on set d.
    const LOGITS_BAND: f64 = 3.0e-2;

    /// The seat's step reads the q8_1 blocks of 128 at the attention projections (the wide arm, and the pass, read q8 blocks of 32
    /// there), so the rows of the walks that run gemv steps are the oracle's by a wider band than [`TAP_BAND`] and
    /// [`LOGITS_BAND`], which the wide-arm walks (`steps_wide`, `pass_wide`) keep. Those are `steps` and `pass_seat`, the wide
    /// pass then its tail on the gemv: the mix the seat serves, kept under the oracle on purpose. Its rows from the pass's last
    /// on carry the gemv steps' noise, the noise these bands are derived from, so `pass_seat` is held to them by that
    /// derivation [derived], not by a relaxation. PIN(2026-12-19): from the readings of the two walks on the cut [measured, the
    /// 2026-12-19 run, five sets]: worst tap 3.599e-2 (`pass_seat`, set a, ffn_norm-3, position 33; `steps` reads 3.508e-2 at the
    /// same tap), worst logits row 2.979e-2 (`steps`, set b, position 15; `pass_seat` 2.815e-2), against the wide-arm walks'
    /// 2.765e-2 (set d) and 2.575e-2 (set c); the bands are 1.39 and 1.34 times the readings, and the activation's second
    /// rounding is the whole difference. A defect of the route (a stale or another site's column, an unscaled output) moves the
    /// rows by order one: the mutants' distance from the oracle on the `steps` walk [measured, FAIL-first 2026-12-19]: the O
    /// site's gemv reading the attended rows 20.6 to 30.8 at the taps and 0.996 to 1.18 at the logits rows, a layer-0 column in
    /// every layer 3.07 to 5.51 and 0.659 to 1.57, so at least 61 and 16 times the bands. The window-dropped mutant (7.939e-2 at
    /// ffn_norm-1 and 4.444e-2 at the logits, set d, the first run of this body) is over the original bands the wide-arm walks
    /// keep (2.6 and 1.5 times) and only 1.6 and 1.11 times these: on the gemv walks it is held thinly, and by the wide-arm
    /// walks beside them [derived from that run's readings, not rerun with the narrow arm].
    const TAP_BAND_NARROW: f64 = 5.0e-2;
    const LOGITS_BAND_NARROW: f64 = 4.0e-2;

    /// The distance of the host's recomputed join from the body's. PIN(2026-12-19): f32 arithmetic of a norm over 6,656 values and
    /// one add [derived: 1e-6 of a row]; [measured] worst 2.047e-7 (set d, layer 0 attention join, position 2,060), five times
    /// under that; the post norm at 1e-5 where the graph reads 1e-8 moves the join by 4.9e-3 of a row of the delta (set e,
    /// layer 2, [measured] by the oracle's mutant), 49 times the band, and by 2.661e-4 (set c) to 1.809e-3 (set e) of the join
    /// as this gate reads it when the body alone takes it [measured, the round's run], 2.7 to 18 times the band.
    const JOIN_BAND: f64 = 1.0e-4;

    /// The distance of the pass walk from the steps walk. PIN(2026-12-19): tightened from 1e-5 to 1e-6. [derived] a wide launch
    /// computes a row as the one-row launch does (the Ergo pass held that bit for bit on the same binding), f32 reorderings
    /// would give 1e-6 over four layers; [measured] 0.000e0 on every row of every walk clause (pass against steps on the five
    /// folder sets and the four file sets, the wrap, the rollback's continuations, the graph), so the band prices the
    /// reordering a later kernel may bring, not a reading. A pass walk nudged by 3e-6 passes the old band and is red now.
    const WALK_BAND: f64 = 1.0e-6;

    /// The relative L2 distance of a GGUF cut's tap row from mainline llama.cpp's node dump of the whole file.
    // PIN(2026-12-19): 5e-2, from the first readings. The two sides quantize their activations independently, the body's sites to
    // 8 bits in blocks of 128 and llama.cpp's Q4_K dot to 8 bits in blocks of 256 (`Q8_K`), so a tap differs by the two noises
    // added in quadrature [derived: 1.4 times the folder route's]. [measured] the worst row is 3.360e-2 (set a, ffn_norm-3,
    // position 12), the other sets' worst 2.417e-2 (b), 2.176e-2 (c), 1.187e-2 (d): 1.5 times under the band. Above it the
    // mutants the clauses cover [measured, this header's list]: the NORM/NEOX swap at 6.638e-1 (set d) to 1.158e0 (set a), a
    // mispaired site at 9.046e-1 (d) to 3.706e1 (a), rope on the full layers at 9.150e-2 (d) to 1.555e-1 (c): the smallest is
    // 1.8 times the band, 2.7 times the healthy worst.
    const GGUF_TAP_BAND: f64 = 5.0e-2;

    /// How far apart the oracle's two largest logits of a row must be for the body's argmax to be held to the oracle's.
    // PIN(2026-12-19): 0.8, from the readings. [measured] the largest max-abs logit difference of a decided row against the f32
    // oracle is 3.388e-1 (set a, the run at a margin of 0.5, 8 rows; 2.984e-1 at 0.8, 2 rows), so a row whose top-1 margin passes
    // twice that (0.678) cannot flip; the margin is that rounded up to 0.8 [derived]. Rows decided: 2 of 25 (a), 4 of 25 (b), 5
    // of 25 (c), 0 of 9 (d), 0 of 1 (e): the rows under the margin are counted and not held, since the body's noise can order
    // two near-equal logits either way.
    const ARGMAX_MARGIN: f64 = 0.8;

    /// The distance of the seat's steps from the wide-arm steps on the folder cut: the attention projections of a one-row step read
    /// the q8_1 blocks of 128 (the gemv's) where the wide arm reads q8 blocks of 32, so the walks differ by the activation's 8-bit
    /// rounding at five sites a layer, and by nothing else. PIN(2026-12-19): from the readings [measured, the 2026-12-19 run]: worst
    /// distance 3.109e-2 (set a, ffn_norm-3), 2.733e-2 (b), 2.646e-2 (c), 2.800e-2 (d), 2.426e-2 (e). The two roundings are
    /// independent noise on the same exact rows, which estimates the distance by the quadrature of the walks' distances from the
    /// oracle at the worst tap, sqrt(3.508e-2^2 + 2.702e-2^2) = 4.4e-2 [measured inputs]; neither that nor the triangle inequality
    /// (6.2e-2) is a bound, and the readings lie under both because the roundings of the other sites, which both walks share, are
    /// part of each distance. The band is 5e-2, 1.6 times the worst reading and 90 times under the distance of a route defect
    /// [measured, FAIL-first 2026-12-19, the walk distance of the mutants: the O site's gemv reading the attended rows 5.17 to 13.4,
    /// a layer-0 column in every layer 4.49 to 21.5; the switch never on leaves rows identical, which the clause refuses]. The
    /// distance does not tell a route that took some of the five sites (the q site alone reads 1.09e-2 to 2.33e-2 here, inside the
    /// band): `arm_sites_<set>` does.
    const NARROW_BAND: f64 = 5.0e-2;

    /// The distance of the seat's steps from the wide-arm steps on the GGUF cut (Q4_K attention projections). PIN(2026-12-19): from the
    /// readings, [measured, the 2026-12-19 run] worst 1.508e-2 (set a), 1.210e-2 (b), 1.769e-2 (c), 1.047e-2 (d); the band is 2.5e-2,
    /// 1.41 times the worst. Not derived: on a Q4_K site the wide GEMM and the gemv read the same activation bytes (`GemmAct` holds
    /// what the gemv's `Q8Act` quantizes from the same rows, `gemm/act.rs`), so the NVFP4 route's 32-to-128 block rounding does not
    /// apply, and the source of the 1.0 to 1.8e-2 (the two kernels' own arithmetic is the candidate) is not isolated. The band is a
    /// measured pin, held to its floor by the defects' distance [measured, FAIL-first 2026-12-19]: the O site's gemv reading the
    /// attended rows 0.960 (set d) to 5.60, a layer-0 column in every layer 2.99 to 8.60, so at least 38 times the band. A tighter
    /// band is a re-pin on a fresh reading with those numbers.
    const GGUF_NARROW_BAND: f64 = 2.5e-2;

    /// The distance of the mixed variant's block rows from the f64 products of the same input rows, and of its narrow arm from its
    /// wide one. [derived, no reading yet] Both sides hold the same weights, so what is left is the card's rounding of a site's
    /// activation to 8 bits, whatever the weight's type: [`GGUF_TAP_BAND`]'s noise over fewer sites, under its band.
    const MIXED_BAND: f64 = GGUF_TAP_BAND;

    /// The distance of a dense block's rows from the f64 products of the same input rows where both weights and rows are rounded to
    /// NVFP4. [derived, no reading yet] A simulation of a block of random low-bit matrices with E2M1 values under a UE4M3 scale a
    /// sixteen on both sides gives 0.23 to 0.28; a block that reads another matrix is past 1.
    const TWIN_BAND: f64 = 0.4;
    /// What the worst block of an arm that rounds one side to four bits is past, and one on 8-bit rows over the file's
    /// values is not: a q8_1 row's rounding is under 0.01 relative and a block's two products and gate carry it to under
    /// 0.02, where four bits of either side alone are 0.06 to 0.1. [derived, no reading yet]
    const ROUNDED_LEAST: f64 = 0.03;

    /// The distance of the variant's rows from a load whose first [`MIXED_HOST`] layers the host's kernels run. [derived, no
    /// reading yet] The card rounds an activation in blocks of 128 and the host's kernels of these types in blocks of 256
    /// (`Q8_K`): the two noises [`GGUF_TAP_BAND`] is over, its worst reading 3.360e-2; the band is 1.8 times that.
    const MIXED_HOST_BAND: f64 = 6.0e-2;

    /// The distance of the served rows (the prompt as passes of a verify's rows, `set_rows_exact` off: the dense block on its
    /// wide arm where `rows_wide` takes it) from the seat's steps, taps and logits. PIN(2026-12-19): [measured, the round's
    /// run, the folder's NVFP4 sites on the native FP4 product] worst 8.425e-2 (set a), 1.064e-1 (b), 9.489e-2 (c), 1.209e-1
    /// (d), 1.031e-1 (e); the band is 1.8e-1, 1.49 times the worst. [derived] The served block reads its activation as NVFP4
    /// (e2m1 under one e4m3 scale a 16): a block's relative rounding is about 1e-1 of its norm, so each layer's MLP output
    /// moves by about that much and the taps past it read 1e-1. The rows' defects the band does not see (a dropped window
    /// reads 4.444e-2) lie in the code the twin shares, and the twin is held to the oracle and to the steps bit for bit
    /// (`rows_are_steps_<set>`); the band holds the served block's own defects, [measured, FAIL-first 2026-12-19] gate and
    /// up swapped in the wide arm read 2.337e1 (set b) to 4.124e1 (set d), 130 times the band at least, and every served
    /// clause red with the twin's green; the arm never taken leaves the rows the steps' bit for bit, which the clause
    /// refuses. A load whose dense sites all have an entry that reads BF16 rows (the GGUF cut's Q4_K, the mixed variant's
    /// types) runs it at a verify's rows and is held to this band; one that takes the gemv there is held to the steps bit for
    /// bit.
    ///
    /// The whole-unit passes share the bands of the served rows. [measured 2026-12-22, `pass_served_q8`'s walk] against the
    /// steps 8.423e-2 (a), 8.348e-2 (b), 9.462e-2 (c), 1.270e-1 (d), 2.472e-2 (e); against the oracle at most 1.250e-1 at a tap
    /// (d) and 6.004e-2 at the logits (c).
    const SERVED_BAND: f64 = 1.8e-1;

    /// The served rows' tap distance from the oracle (folder). PIN(2026-12-19): [measured] worst 8.216e-2 (a), 8.881e-2 (b),
    /// 9.462e-2 (c), 1.217e-1 (d), 1.003e-1 (e), the band 1.8e-1 as [`SERVED_BAND`] (the served rows' own rounding, which
    /// the steps' bands do not hold).
    const SERVED_TAP_BAND: f64 = 1.8e-1;

    /// The served rows' logits distance from the oracle (folder). PIN(2026-12-19): [measured] worst 5.030e-2 (a), 4.099e-2
    /// (b), 5.753e-2 (c), 3.057e-2 (d), 4.307e-2 (e); the band 8.5e-2, 1.48 times the worst. The rows the oracle decides by
    /// more than [`ARGMAX_MARGIN`] keep their argmax (2, 4, 5, 0, 0 of them [measured]), held as for every walk; the bound
    /// `2 · max-abs < margin` that proves it for the steps is not one the served rounding keeps (max-abs 3.558e-1 to
    /// 5.366e-1 [measured]), so it is not held here.
    const SERVED_LOGITS_BAND: f64 = 8.5e-2;

    /// The ids of the wrap clause: set d's 2,208 repeated to this many, past a 2,048-key window ring's physical rows.
    const WRAP_IDS: usize = 3000;

    /// The least rows of a unit whose attention runs the tensor-core walk (`attention_h128::PREFILL_ROWS`).
    const TILE_ROWS: usize = 48;

    /// The distance of a pass whose attention alone runs on the tensor cores from the wide-arm steps, taps and logits.
    /// PIN(2026-12-23): [measured] worst 1.633e-2 (set d, a tap), 1.669e-2 (the wrap, its logits) and 1.190e-2 (the GGUF cut's
    /// set d); the band 2.5e-2, 1.5 times the worst. The walk rounds the query rows and the weights to f16, about 1e-3 of an
    /// attended row, which flips 8-bit codes at the sites after it. A walk that drops its window is past the band on all three,
    /// 4.722e-2, 4.991e-2 and 3.314e-2 [measured].
    const TILE_BAND: f64 = 2.5e-2;
    /// The fused gate and up launch's walk against the split launches' ([`fused_clause`]): both round one set of 8-bit SwiGLU
    /// rows to FP4, under scales on other grids, so two served walks differ by two FP4 roundings of the down's rows and no
    /// more, within the served walk's own distance from the steps ([`SERVED_BAND`]): 1.037e-1, 9.120e-2, 1.145e-1 and
    /// 1.406e-1 on sets a to d [measured].
    const FUSED_BAND: f64 = SERVED_BAND;

    /// The attention launches on the tensor cores of a prompt of `rows` ids fed as units of `unit` over `layers` layers: one a
    /// layer and unit of at least [`TILE_ROWS`].
    fn tile_launches(rows: usize, unit: usize, layers: usize) -> u64 {
        let units =
            usize::from(unit >= TILE_ROWS) * (rows / unit) + usize::from(rows % unit >= TILE_ROWS);
        (units * layers) as u64
    }

    /// The tensor-core walk's clause: `tiles` the walk with [`set_attention_tiles`] on, `steps` the wide-arm steps, `(ran,
    /// want)` its launches and the ones the prompt's units ask for. Within [`TILE_BAND`] and moved where any ran, else bit for
    /// bit.
    fn tiles_clause(
        ok: &mut bool,
        name: &str,
        (steps, tiles): (&Fed, &Fed),
        (ran, want): (u64, u64),
    ) {
        let (worst, same, total) = walk_distance(steps, tiles);
        for (n, t) in &tap_walk(steps, tiles) {
            println!(
                "  {name} {n}: worst row distance {:.3e}, {}/{} rows bit for bit",
                t.worst, t.same, t.rows
            );
        }
        check(
            ok,
            name,
            &format!(
                "{same}/{total} tap rows bit for bit, {} logits rows, worst {worst:.3e} (band {TILE_BAND:.1e}), {ran}/{want} \
                 tensor-core attention launches",
                steps.logits.len()
            ),
            total > 0
                && steps.taps.len() == tiles.taps.len()
                && ran == want
                && if want > 0 {
                    worst > 0.0 && worst < TILE_BAND
                } else {
                    same == total && worst < WALK_BAND
                },
        );
    }

    /// The positions a load holds: [`WRAP_IDS`] and the steps after.
    const CTX: usize = 3072;

    /// The positions a window layer's ring takes back below its written end on a load of [`CTX`] positions: the ring is
    /// `ring_rows(2048, 3072)` = ceil((2048 + 511) / 256) * 256 = 2,560 rows, and `ring_cut_reach` is rows - window + 1 [derived,
    /// `runtime::stores`]. A cut of that depth keeps every key the next position reads, the oldest at position `end - REACH -
    /// 2,047`; one deeper has a stale row where that key lies.
    const REACH: u32 = 513;

    /// The ids a continuation after a rollback runs.
    const CONT: usize = 8;

    /// The GGUF cut's place under the fixture root and its name (`tools/ref/glimmer-q4k-cut.py`), and its layers.
    const GGUF_CUT_DIR: &str = "glimmer-q4k";
    const GGUF_CUT_FILE: &str = "Muse-Glimmer-1.5-30B-INT4-Q4_K-cut4.gguf";
    const GGUF_LAYERS: usize = 4;

    /// The GGUF cut's variant of mixed types (`tools/fixture-variants.tsv`), `<parent of the fixture root>/fixture-variants/<tag>/`.
    const MIXED_TAG: &str = "glimgsq";

    /// The types the variant holds at an attention's sites and at a block's.
    const MIXED_TYPES: [GgmlType; 9] = [
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::Q2_K,
        GgmlType::Q2_0,
    ];

    /// The variant's layers the host runs in `mixed_host_layers`: every one but the last, which a split leaves the card.
    const MIXED_HOST: usize = GGUF_LAYERS - 1;

    /// The rows a run reads and how many of them hold a value that is not finite.
    #[derive(Default)]
    struct Health {
        rows: usize,
        bad: usize,
        first: Option<String>,
    }

    impl Health {
        /// Count `row`, named by `what` if it is the first not finite.
        fn note(&mut self, what: impl FnOnce() -> String, row: &[f32]) {
            self.rows += 1;
            if row.iter().any(|v| !v.is_finite()) {
                self.bad += 1;
                self.first.get_or_insert_with(what);
            }
        }
    }

    fn check(ok: &mut bool, name: &str, detail: &str, pass: bool) {
        println!("{name} {detail} {}", verdict(pass));
        *ok &= pass;
    }

    /// The relative L2 distance of `ours` from `want`: infinity for rows of two lengths, a row with a value that is not
    /// finite on either side (a NaN would otherwise fall out of every `max` and `>`), and an oracle row of no norm.
    fn rel(ours: &[f32], want: &[f32]) -> f64 {
        if ours.len() != want.len() || ours.iter().chain(want).any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        let (mut d, mut n) = (0.0f64, 0.0f64);
        for (&a, &b) in ours.iter().zip(want) {
            d += (f64::from(a) - f64::from(b)).powi(2);
            n += f64::from(b).powi(2);
        }
        if n == 0.0 {
            return f64::INFINITY;
        }
        (d / n).sqrt()
    }

    fn ids_of(text: &str) -> Vec<u32> {
        text.split_whitespace()
            .map(|t| t.parse().expect("an id of a sequence file"))
            .collect()
    }

    /// The tap rows of a walk by tap name and position.
    type Rows = std::collections::BTreeMap<String, std::collections::BTreeMap<usize, Vec<f32>>>;

    /// The fed rows of one walk: every tap row by name and position, and the logits rows from the prompt's last position.
    struct Fed {
        taps: Rows,
        logits: Vec<Vec<f32>>,
    }

    fn rows_of(taps: &[Tap], hidden: usize) -> Rows {
        let mut rows = Rows::new();
        for t in taps {
            let at = rows.entry(tap_name(t.kind, t.layer)).or_default();
            for (i, row) in t.values.chunks_exact(hidden).enumerate() {
                at.insert(t.pos as usize + i, row.to_vec());
            }
        }
        rows
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Walk {
        Steps,
        Pass,
        /// The prompt as passes of [`VERIFY_ROWS`] rows, a verify's width, then steps.
        Rows,
    }

    impl Walk {
        fn word(self) -> &'static str {
            match self {
                Walk::Steps => "steps",
                Walk::Pass => "pass",
                Walk::Rows => "rows",
            }
        }
    }

    /// The file types of the attention projections (q, k, v, gate and output of every layer) the description holds, as `Q4_K x20`:
    /// the sites the gemv arm reads.
    fn attention_types(inputs: &PlanInputs) -> String {
        let mut by_type = BTreeMap::<String, usize>::new();
        for t in &inputs.model.tensors {
            let stem = t.name.rsplit('.').nth(1).unwrap_or("");
            if t.layer.is_some()
                && t.name.ends_with(".weight")
                && matches!(
                    stem,
                    "attn_q" | "attn_k" | "attn_v" | "attn_gate" | "attn_output"
                )
            {
                *by_type.entry(format!("{:?}", t.ty)).or_default() += 1;
            }
        }
        by_type
            .iter()
            .map(|(ty, n)| format!("{ty} x{n}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Whether tensor `stem` (`attn_q`, `ffn_down`, ...) of layer `layer` is NVFP4; a model-level tensor (`output`) for `None`.
    fn nvfp4_at(inputs: &PlanInputs, layer: Option<usize>, stem: &str) -> bool {
        let want = match layer {
            Some(_) => format!(".{stem}.weight"),
            None => format!("{stem}.weight"),
        };
        inputs
            .model
            .tensors
            .iter()
            .any(|t| t.layer == layer && t.name.ends_with(&want) && t.ty == gguf::GgmlType::NVFP4)
    }

    /// The layers all of whose `stems` tensors are NVFP4: the layers a one-column launch over those sites runs.
    fn nvfp4_layers(inputs: &PlanInputs, stems: &[&str]) -> usize {
        (0..inputs.model.layers)
            .filter(|&l| stems.iter().all(|s| nvfp4_at(inputs, Some(l), s)))
            .count()
    }

    /// Whether every layer's gate, up and down are NVFP4 at input widths of whole 128-value steps: the dense block's W4A16
    /// arm then holds its stage and a served unit of 2..=8 rows runs it at every layer.
    fn ffn_w4a16(inputs: &PlanInputs) -> bool {
        let stems = ["ffn_gate", "ffn_up", "ffn_down"];
        nvfp4_layers(inputs, &stems) == inputs.model.layers
            && inputs.model.tensors.iter().all(|t| {
                !stems
                    .iter()
                    .any(|s| t.name.ends_with(&format!(".{s}.weight")))
                    || t.dims.first().is_some_and(|k| k % 128 == 0)
            })
    }

    /// The one-column launches a one-row step of the folder cut makes, derived from the description's tensor types: the
    /// attention's q, output gate, k and v as one quad launch a layer where all four are NVFP4; the dense block's gate and up
    /// as one fused launch a layer where both are NVFP4 of one shape; every other NVFP4 product (the attention's output and
    /// the dense block's down a layer, the head) one `nvfp4_gemv1`; the norms and joins on their narrow entries: the
    /// embedding's, every layer's two and the head's of the norms, every layer's two joins. `(entry, launches)`.
    fn step_launches(inputs: &PlanInputs) -> Vec<(&'static str, usize)> {
        let layers = inputs.model.layers;
        let shape = |l: usize, stem: &str| {
            inputs
                .model
                .tensors
                .iter()
                .find(|t| t.layer == Some(l) && t.name.ends_with(&format!(".{stem}.weight")))
                .map(|t| t.dims.clone())
        };
        let fused = (0..layers)
            .filter(|&l| {
                nvfp4_at(inputs, Some(l), "ffn_gate")
                    && nvfp4_at(inputs, Some(l), "ffn_up")
                    && shape(l, "ffn_gate") == shape(l, "ffn_up")
            })
            .count();
        let quad = nvfp4_layers(inputs, &["attn_q", "attn_gate", "attn_k", "attn_v"]);
        let ones = nvfp4_layers(inputs, &["attn_output"])
            + nvfp4_layers(inputs, &["ffn_down"])
            + usize::from(nvfp4_at(inputs, None, "output"));
        vec![
            ("nvfp4_gemv1_quad", quad),
            ("nvfp4_gate_up_silu", fused),
            ("nvfp4_gemv1", ones),
            ("rms_norm_narrow", 2 * layers + 2),
            ("gated_join_narrow", 2 * layers),
        ]
    }

    /// The plan's inputs of a file's header: the room, and the pass's bytes as the prompt reserve.
    fn plan_of(header: &Split, shape: PassShape) -> Result<PlanInputs, GateError> {
        let mut inputs = plan_inputs(header)?;
        inputs.room = (PLAN_ROOM, HostRead::Given);
        Ok(prefill_inputs_shaped(inputs, shape)?)
    }

    /// `file` placed on the gate's card at `ctx` positions under `inputs`, the pass made as `shape` says.
    fn load(
        inputs: PlanInputs,
        file: impl Into<Model>,
        at: (PassShape, usize),
    ) -> Result<(GlimmerModel, PlanInputs), GateError> {
        load_behind(inputs, file, None, at)
    }

    /// [`load`] behind `host`'s layers where there are any.
    fn load_behind(
        inputs: PlanInputs,
        file: impl Into<Model>,
        host: Option<HostHead>,
        (shape, ctx): (PassShape, usize),
    ) -> Result<(GlimmerModel, PlanInputs), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        gate_card::init()?;
        let mut machine = gate_card::plan_gate(inputs.model.layers);
        workstation::token_on_stage(&mut machine);
        let place = PlanLevers::from_levers(&levers)?;
        let plan = inputs.plan(&machine, ctx as u64, &place)?;
        let mut m = GlimmerBody::open_placed(file, &plan, &inputs, 0, levers.host())?;
        if let Some(host) = host {
            attach_host(&mut m, host)?;
        }
        // No pass yet: unset, the steps' arms; a named one is refused.
        let bare = set_prompt_arms(&mut m, None, None, None)?;
        let on = Some(true);
        let taken = [(on, None, None), (None, on, None), (None, None, on)]
            .into_iter()
            .any(|(fp4, tiles, join)| set_prompt_arms(&mut m, fp4, tiles, join).is_ok());
        if bare.fp4 || bare.tiles || bare.join || taken {
            return Err(format!(
                "a body with no prompt pass took a pass's arms: unset {bare:?}, a named one taken {taken}"
            )
            .into());
        }
        attach_pass_shaped(&mut m, &inputs, shape)?;
        // Every walk clause holds a unit's rows to the step's arms; the served walk turns the wide arms on for itself.
        set_rows_exact(&mut m, true)?;
        Ok((m, inputs))
    }

    fn open(folder_path: &Path, shape: PassShape) -> Result<(GlimmerModel, PlanInputs), GateError> {
        open_at(folder_path, shape, CTX)
    }

    fn open_at(
        folder_path: &Path,
        shape: PassShape,
        ctx: usize,
    ) -> Result<(GlimmerModel, PlanInputs), GateError> {
        let opened = bloomery_gpu_gates::model_file::open_folder(folder_path)?;
        let inputs = plan_of(&opened.header, shape)?;
        load(
            inputs,
            Folder::new(opened.header, opened.source),
            (shape, ctx),
        )
    }

    /// Meta's Q4_K file's cut under the fixture root ([`GGUF_CUT_DIR`]), or a named refusal where it is not there.
    fn gguf_cut() -> Result<PathBuf, GateError> {
        let path = Path::new(&refset::fixture::root()?)
            .join(GGUF_CUT_DIR)
            .join(GGUF_CUT_FILE);
        if !path.is_file() {
            return Err(format!(
                "{}: no cut of Meta's Q4_K file; write it with `PYTHONPATH=<llama.cpp>/gguf-py python3 \
                 tools/ref/glimmer-q4k-cut.py <the GGUF> <fixture root>/{GGUF_CUT_DIR}`",
                path.display()
            )
            .into());
        }
        Ok(path)
    }

    fn open_gguf(path: &Path) -> Result<(GlimmerModel, PlanInputs), GateError> {
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = plan_of(&split, PassShape::SPLIT)?;
        load(inputs, split, (PassShape::SPLIT, CTX))
    }

    /// Feed `ids` from position 0 on a reset model: the steps one id each, or the pass over the first `prompt` ids then steps;
    /// the taps from position `from` at the layers `layers`, the logits row of each position from `prompt - 1`.
    fn feed(
        m: &mut GlimmerModel,
        health: &mut Health,
        ids: &[u32],
        (prompt_len, from, layers): (usize, u32, &[usize]),
        walk: Walk,
        (vocab, hidden): (usize, usize),
    ) -> Result<Fed, GateError> {
        m.reset()?;
        set_taps(m, true, (layers, from))?;
        take_taps(m)?;
        let mut logits = Vec::new();
        let mut row = |m: &mut GlimmerModel| -> Result<(), GateError> {
            let mut r = vec![0.0f32; vocab];
            m.logits_into(&mut r)?;
            logits.push(r);
            Ok(())
        };
        match walk {
            Walk::Steps => {
                for (i, &id) in ids.iter().enumerate() {
                    m.step(&[id])?;
                    if i + 1 >= prompt_len {
                        row(m)?;
                    }
                }
            }
            Walk::Pass => {
                prompt(m, &ids[..prompt_len])?;
                row(m)?;
                for &id in &ids[prompt_len..] {
                    m.step(&[id])?;
                    row(m)?;
                }
            }
            Walk::Rows => {
                for chunk in ids[..prompt_len].chunks(VERIFY_ROWS) {
                    prompt(m, chunk)?;
                }
                row(m)?;
                for &id in &ids[prompt_len..] {
                    m.step(&[id])?;
                    row(m)?;
                }
            }
        }
        let taps = rows_of(&take_taps(m)?, hidden);
        for (name, rows) in &taps {
            for (pos, row) in rows {
                health.note(|| format!("tap {name} at position {pos}"), row);
            }
        }
        for (i, row) in logits.iter().enumerate() {
            health.note(|| format!("logits row {i}"), row);
        }
        Ok(Fed { taps, logits })
    }

    fn oracle(man: &RefManifest, name: &str, width: usize) -> Result<Vec<Vec<f32>>, GateError> {
        let all = ref_tensor_logical_in(&man.dir, man.tensor(name, 0)?)?;
        Ok(all.chunks_exact(width).map(<[f32]>::to_vec).collect())
    }

    fn tap_name(kind: TapKind, layer: usize) -> String {
        match kind {
            TapKind::EmbdNorm => "embd_norm".into(),
            TapKind::AttnNorm => format!("attn_norm-{layer}"),
            TapKind::AttnOProj => format!("attn_o_proj-{layer}"),
            TapKind::FfnInp => format!("ffn_inp-{layer}"),
            TapKind::FfnNorm => format!("ffn_norm-{layer}"),
            TapKind::FfnOut => format!("ffn_out-{layer}"),
            TapKind::LOut => format!("l_out-{layer}"),
        }
    }

    /// The worst row distance of `taps` from the oracle's, by tap name: (distance, position). `row_of` is the oracle's row of a
    /// position. A tap the oracle's set does not hold is an error where `strict`, and left out where not.
    fn tap_distances(
        taps: &Rows,
        man: &RefManifest,
        row_of: &dyn Fn(usize) -> Option<usize>,
        hidden: usize,
        strict: bool,
    ) -> Result<BTreeMap<String, (f64, usize)>, GateError> {
        let mut worst = BTreeMap::new();
        for (name, rows) in taps {
            if !strict && man.tensor(name, 0).is_err() {
                continue;
            }
            let want = oracle(man, name, hidden)?;
            for (&pos, row) in rows {
                let w = row_of(pos)
                    .and_then(|r| want.get(r))
                    .ok_or_else(|| format!("{name}: no oracle row at position {pos}"))?;
                let d = rel(row, w);
                let e = worst.entry(name.clone()).or_insert((0.0f64, pos));
                if d > e.0 {
                    *e = (d, pos);
                }
            }
        }
        Ok(worst)
    }

    /// The logits rows against the oracle's: the worst relative distance and where, and the argmax counts.
    struct Logits {
        worst: f64,
        at: usize,
        rows: usize,
        agree: usize,
        /// The rows whose oracle top-1 margin is past [`ARGMAX_MARGIN`], and how many of those the body's argmax equals.
        decided: usize,
        decided_agree: usize,
        /// The largest max-abs difference of a decided row.
        decided_maxabs: f64,
    }

    fn logits_distance(
        fed: &Fed,
        man: &RefManifest,
        seq: &Seq,
        vocab: usize,
    ) -> Result<Logits, GateError> {
        let rows = oracle(man, "result_output", vocab)?;
        let mut l = Logits {
            worst: 0.0,
            at: 0,
            rows: fed.logits.len(),
            agree: 0,
            decided: 0,
            decided_agree: 0,
            decided_maxabs: 0.0,
        };
        for (i, got) in fed.logits.iter().enumerate() {
            let want = rows
                .get(i)
                .ok_or_else(|| format!("result_output: no oracle row {i}"))?;
            let d = rel(got, want);
            if d > l.worst {
                (l.worst, l.at) = (d, seq.prompt - 1 + i);
            }
            let same = argmax(got) == argmax(want);
            l.agree += usize::from(same);
            if margin(want) > ARGMAX_MARGIN {
                l.decided += 1;
                l.decided_agree += usize::from(same);
                let maxabs = got
                    .iter()
                    .zip(want)
                    .map(|(&a, &b)| f64::from((a - b).abs()))
                    .fold(
                        0.0f64,
                        |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v) },
                    );
                l.decided_maxabs = l.decided_maxabs.max(maxabs);
            }
        }
        Ok(l)
    }

    /// The oracle's largest logit less its second largest.
    fn margin(row: &[f32]) -> f64 {
        let (mut first, mut second) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &v in row {
            let v = f64::from(v);
            if v > first {
                (first, second) = (v, first);
            } else if v > second {
                second = v;
            }
        }
        first - second
    }

    fn argmax(row: &[f32]) -> usize {
        let mut best = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        best
    }

    /// The host's recomputed joins of `fed`'s taps, the worst distance from the body's join output: layer `l`'s attention join
    /// is `input + gain * rms_norm(o_proj)` at the description's epsilon, the block's `ffn_inp + gain * rms_norm(down)`.
    fn join_distance(
        m: &mut GlimmerModel,
        inputs: &PlanInputs,
        fed: &Fed,
        layers: &[usize],
        hidden: usize,
    ) -> Result<(f64, String), GateError> {
        let (gpu, w, _) = m.body_parts(NAME)?;
        let mut worst = (0.0f64, String::new());
        for &l in layers {
            let Residual::Sandwich { eps, .. } = inputs.spec.layers[l].residual else {
                return Err(format!("layer {l}: not a sandwich").into());
            };
            let gain = |name: &str| -> Result<Vec<f32>, GateError> {
                Ok(w.f32_buf(NAME, name)?.to_host_vec(gpu.stream())?)
            };
            let attn_gain = gain(&format!("blk.{l}.post_attention_norm.weight"))?;
            let ffn_gain = gain(&format!("blk.{l}.post_ffw_norm.weight"))?;
            let input = if l == 0 {
                "embd_norm".to_string()
            } else {
                format!("l_out-{}", l - 1)
            };
            let get = |name: &str| {
                fed.taps
                    .get(name)
                    .ok_or_else(|| format!("layer {l}: tap {name} is not kept"))
            };
            let join = |branch: &[f32], resid: &[f32], gain: &[f32]| -> Vec<f32> {
                let ms = branch
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / hidden as f64;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                (0..hidden)
                    .map(|i| {
                        (f64::from(branch[i]) * inv * f64::from(gain[i]) + f64::from(resid[i]))
                            as f32
                    })
                    .collect()
            };
            for (what, branch, resid, out, g) in [
                (
                    "attn",
                    format!("attn_o_proj-{l}"),
                    input,
                    format!("ffn_inp-{l}"),
                    &attn_gain,
                ),
                (
                    "ffn",
                    format!("ffn_out-{l}"),
                    format!("ffn_inp-{l}"),
                    format!("l_out-{l}"),
                    &ffn_gain,
                ),
            ] {
                let (branch, resid, out) = (get(&branch)?, get(&resid)?, get(&out)?);
                for (&pos, b) in branch {
                    let (Some(r), Some(o)) = (resid.get(&pos), out.get(&pos)) else {
                        continue;
                    };
                    let d = rel(&join(b, r, g), o);
                    if d > worst.0 {
                        worst = (d, format!("layer {l} {what} join, position {pos}"));
                    }
                }
            }
        }
        Ok(worst)
    }

    /// The worst distance of `pass`'s tap rows and logits rows from `steps`', and how many tap rows are bit for bit the steps'.
    fn walk_distance(steps: &Fed, pass: &Fed) -> (f64, usize, usize) {
        let (mut worst, mut same, mut total) = (0.0f64, 0usize, 0usize);
        for (name, rows) in &steps.taps {
            for (pos, a) in rows {
                let Some(b) = pass.taps.get(name).and_then(|r| r.get(pos)) else {
                    return (f64::INFINITY, same, total);
                };
                worst = worst.max(rel(b, a));
                total += 1;
                same += usize::from(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
        for (a, b) in steps.logits.iter().zip(&pass.logits) {
            worst = worst.max(rel(b, a));
        }
        (worst, same, total)
    }

    /// The taps the first attention site reads or precedes: the embedding norm's rows and layer 0's attention pre-norm rows (the
    /// input of the first projection). Both walks hold these bit for bit; every other tap lies past a projection.
    fn before_first_site(name: &str) -> bool {
        name == tap_name(TapKind::EmbdNorm, 0) || name == tap_name(TapKind::AttnNorm, 0)
    }

    /// One tap's rows in two walks: the worst relative distance, how many rows are bit for bit the same, how many rows the first
    /// walk holds, and the distance at its first position.
    struct TapMove {
        worst: f64,
        same: usize,
        rows: usize,
        first: f64,
    }

    /// Each tap's rows in two walks, by tap name. A row `b` lacks puts the tap's distance at infinity.
    fn tap_walk(a: &Fed, b: &Fed) -> BTreeMap<String, TapMove> {
        let mut by_tap = BTreeMap::new();
        for (name, rows) in &a.taps {
            let e = by_tap.entry(name.clone()).or_insert(TapMove {
                worst: 0.0,
                same: 0,
                rows: 0,
                first: 0.0,
            });
            for (pos, ra) in rows {
                e.rows += 1;
                let Some(rb) = b.taps.get(name).and_then(|r| r.get(pos)) else {
                    e.worst = f64::INFINITY;
                    continue;
                };
                let d = rel(rb, ra);
                if e.rows == 1 {
                    e.first = d;
                }
                e.worst = e.worst.max(d);
                e.same += usize::from(
                    ra.len() == rb.len()
                        && ra.iter().zip(rb).all(|(x, y)| x.to_bits() == y.to_bits()),
                );
            }
        }
        by_tap
    }

    /// The rows of `by_tap` (a [`tap_walk`]) that are bit for bit the same past the first attention site: 0 where every row
    /// after the first site's input moved between the arms. A walk that never took the gemv leaves them all the same.
    fn unmoved_after_first_site(by_tap: &BTreeMap<String, TapMove>) -> usize {
        by_tap
            .iter()
            .filter(|(name, _)| !before_first_site(name))
            .map(|(_, e)| e.same)
            .sum()
    }

    /// The logits row the head holds, counted for the health clause.
    fn read_row(
        m: &GlimmerModel,
        health: &mut Health,
        vocab: usize,
        what: &str,
    ) -> Result<Vec<f32>, GateError> {
        let mut row = vec![0.0f32; vocab];
        m.logits_into(&mut row)?;
        health.note(|| what.to_string(), &row);
        Ok(row)
    }

    /// The worst distance of `got`'s rows from `want`'s and how many are bit for bit.
    fn rows_distance(got: &[Vec<f32>], want: &[Vec<f32>]) -> (f64, usize) {
        let mut worst = if got.len() == want.len() {
            0.0f64
        } else {
            f64::INFINITY
        };
        let mut same = 0usize;
        for (a, b) in got.iter().zip(want) {
            worst = worst.max(rel(a, b));
            same += usize::from(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        (worst, same)
    }

    /// The model's logits rows after `cont` fed by steps, or (`by_pass`) as one prompt call: one row.
    fn continued(
        m: &mut GlimmerModel,
        health: &mut Health,
        cont: &[u32],
        (by_pass, vocab): (bool, usize),
    ) -> Result<Vec<Vec<f32>>, GateError> {
        let mut rows = Vec::new();
        if by_pass {
            prompt(m, cont)?;
            rows.push(read_row(m, health, vocab, "continued pass row")?);
        } else {
            for &id in cont {
                m.step(&[id])?;
                rows.push(read_row(m, health, vocab, "continued step row")?);
            }
        }
        Ok(rows)
    }

    /// The rollback clause: a turn of `ids`, taken back [`REACH`] positions and continued on ids other than the ones it wrote
    /// there, against a fresh run of the ids below the cut; one position deeper refused by name, the body standing where it did.
    fn rollback_reach(
        m: &mut GlimmerModel,
        health: &mut Health,
        ids: &[u32],
        vocab: usize,
    ) -> Result<(bool, String), GateError> {
        set_taps(m, false, (&[], 0))?;
        let end = u32::try_from(ids.len())?;
        let at = (end - REACH) as usize;
        let from = at / 2;
        let cont = ids[from..from + CONT].to_vec();
        if cont == ids[at..at + CONT] {
            return Err("the continuation is the ids the turn wrote at its cut".into());
        }
        let (mut worst, mut same, mut rows) = (0.0f64, 0usize, 0usize);
        for by_pass in [false, true] {
            m.reset()?;
            prompt(m, ids)?;
            m.rollback(at as u32)?;
            let rolled = continued(m, health, &cont, (by_pass, vocab))?;
            m.reset()?;
            prompt(m, &ids[..at])?;
            let fresh = continued(m, health, &cont, (by_pass, vocab))?;
            let (w, s) = rows_distance(&rolled, &fresh);
            worst = worst.max(w);
            same += s;
            rows += rolled.len();
        }
        m.reset()?;
        prompt(m, ids)?;
        let refused = m.rollback(end - REACH - 1).err().map(|e| e.to_string());
        let named = refused
            .as_deref()
            .is_some_and(|s| s.contains("loses ring keys"));
        let stands = m.pos() == end;
        m.step(&cont[..1])?;
        let after = read_row(m, health, vocab, "row after a refused rollback")?;
        m.reset()?;
        prompt(m, ids)?;
        m.step(&cont[..1])?;
        let want = read_row(m, health, vocab, "row of the run with no refused rollback")?;
        let (refused_worst, refused_same) = rows_distance(&[after], &[want]);
        let pass = worst < WALK_BAND && named && stands && refused_worst < WALK_BAND;
        Ok((
            pass,
            format!(
                "{} ids rolled back {REACH}: {rows} continued rows, {same} bit for bit, worst {worst:.3e} (band {WALK_BAND:.0e}); \
                 {} deep refused by name {named}, body stands at {end} {stands}, its next row bit for bit {refused_same}/1 worst \
                 {refused_worst:.3e}",
                ids.len(),
                REACH + 1
            ),
        ))
    }

    /// The GGUF cut's clauses: the taps of its layers against mainline llama.cpp's node dump of each prompt, the pass against the
    /// steps. Sets a to d of [`lcpp_sets`].
    fn gguf_clauses(
        g: &mut GlimmerModel,
        inputs: &PlanInputs,
        health: &mut Health,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let hidden = inputs.spec.hidden as usize;
        let vocab = inputs.spec.vocab as usize;
        let layers: Vec<usize> = (0..inputs.spec.layers.len()).collect();
        if layers.len() != GGUF_LAYERS {
            return Err(format!(
                "the GGUF cut has {} layers, the clauses are written for {GGUF_LAYERS}",
                layers.len()
            )
            .into());
        }
        // A request for FP4 rows no projection of the file has: refused by name, never the q8 walk under fp4's word.
        let refused = set_attention_fp4(g, true).err().map(|e| e.to_string());
        check(
            ok,
            "gguf_fp4_refused",
            refused.as_deref().unwrap_or("fp4 was taken"),
            refused
                .as_ref()
                .is_some_and(|e| e.contains("BLOOMERY_PROJ_ACT=fp4")),
        );
        // The arms of this load, whose pass reads the file's values; and the shape a load with nothing set makes: NVFP4 of the
        // Q4_K matrices where the build has the product and the card its own memory, else this one.
        let arms = set_prompt_arms(g, None, None, None)?;
        let served = PassShape::served(inputs, None, None)?;
        let integrated = bloomery_gpu::device_integrated(g.gpu().context().ordinal())?;
        let want = if bloomery_gpu::NATIVE_FP4 && !integrated {
            PassShape {
                rows: PASS_ROWS_MAX,
                dense: DenseArm::Fused(BlockOrder::Rows),
                weights: PassWeights::Fp4,
            }
        } else {
            PassShape::SPLIT
        };
        let (held, why) = PassShape::settled(inputs, None, (None, None), Some("no-room"))?;
        check(
            ok,
            "gguf_unset_arms",
            &format!("{arms:?}, {served:?}, held {held:?} {why:?}"),
            !arms.fp4
                && arms.fp4_fallback.is_some()
                && arms.tiles
                && arms.tiles_fallback.is_none()
                && !arms.join
                && arms.join_fallback.is_some()
                && served == want
                && held == PassShape::SPLIT
                && why.is_some(),
        );
        set_prompt_arms(g, Some(false), Some(false), Some(false))?;
        for set in lcpp_sets::SETS {
            let dir = data_dir().join(set);
            LCPP.check_set(&dir)?;
            let man = RefManifest::open(&dir, &LCPP)?;
            let ids = prompt_tables::tokens(&man)?.to_vec();
            // Set d is a decode-step set: its taps are the one step at the last position; the others hold every position.
            let first = if *set == lcpp_sets::D {
                ids.len() - 1
            } else {
                0
            };
            // Set a holds every tap of the six the body keeps per layer and the embedding norm; the others each layer's output.
            let held = if *set == lcpp_sets::A {
                1 + 6 * layers.len()
            } else {
                layers.len()
            };
            let name = set.strip_prefix("ref_glimmer_").unwrap_or(set);
            gguf_walks(
                g,
                (&layers, vocab, hidden),
                health,
                ok,
                GgufCase {
                    route: "gguf",
                    name,
                    ids: &ids,
                    first,
                    oracle: Some((&man, held)),
                    narrow_band: GGUF_NARROW_BAND,
                },
            )?;
        }
        Ok(())
    }

    /// One prompt of [`gguf_walks`]: the clause names' first word and the prompt's, its ids, the first tapped position, the node
    /// dump that holds the taps and how many of them (none for a file no dump is of), and the narrow arm's distance from the wide.
    struct GgufCase<'a> {
        route: &'a str,
        name: &'a str,
        ids: &'a [u32],
        first: usize,
        oracle: Option<(&'a RefManifest, usize)>,
        narrow_band: f64,
    }

    /// The walks of one prompt over a GGUF load and the clauses that compare them. Returns the walks in the order they ran: the
    /// steps, the pass, the wide-arm steps and pass, the passes of a verify's rows, exact and as served.
    fn gguf_walks(
        g: &mut GlimmerModel,
        (layers, vocab, hidden): (&[usize], usize, usize),
        health: &mut Health,
        ok: &mut bool,
        case: GgufCase<'_>,
    ) -> Result<Vec<Fed>, GateError> {
        let GgufCase {
            route,
            name,
            ids,
            first,
            oracle,
            narrow_band,
        } = case;
        // Five walks: the seat's steps (the one-row attention projections on the gemv) and pass, the wide-arm steps and
        // pass, and the seat's passes of a verify's rows. The seat's steps and pass are held to the oracle; the wide pass to
        // the wide steps bit for bit, as on the folder; the verify-width passes to the seat's steps bit for bit.
        // A sixth, the seat's passes of a verify's rows as served (`set_rows_exact` off), held to the steps.
        let mut walks = Vec::new();
        let mut arms = Vec::new();
        // The W4A16 arm's attention projections and dense blocks of each walk's units.
        let mut bf16 = Vec::new();
        let mut served_wide = false;
        for (walk, narrow, exact) in [
            (Walk::Steps, true, true),
            (Walk::Pass, true, true),
            (Walk::Steps, false, true),
            (Walk::Pass, false, true),
            (Walk::Rows, true, true),
            (Walk::Rows, true, false),
        ] {
            g.set_mode(StepMode::Eager);
            set_attention_narrow(g, narrow)?;
            set_rows_exact(g, exact)?;
            if !exact {
                served_wide = rows_wide(g, VERIFY_ROWS)? && ids.len() > 1;
            }
            attention_take_arm_sites(g)?;
            pass_take_arm_sites(g)?;
            pass_take_ffn_w4a16(g)?;
            let fed = feed(
                g,
                health,
                ids,
                (ids.len(), first as u32, layers),
                walk,
                (vocab, hidden),
            )?;
            arms.push(attention_take_arm_sites(g)?);
            bf16.push((pass_take_arm_sites(g)?.w4a16, pass_take_ffn_w4a16(g)?));
            let Some((man, held)) = oracle.filter(|_| narrow && walk != Walk::Rows) else {
                walks.push(fed);
                continue;
            };
            let worst =
                tap_distances(&fed.taps, man, &|pos| pos.checked_sub(first), hidden, false)?;
            let (tap, (dist, pos)) = worst
                .iter()
                .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
                .map(|(n, d)| (n.clone(), *d))
                .ok_or("no tap compared")?;
            for (n, (d, p)) in &worst {
                println!(
                    "  {route} {name} {} {n}: worst row distance {d:.3e} at position {p}",
                    walk.word()
                );
            }
            check(
                ok,
                &format!("{route}_taps_{name}_{}", walk.word()),
                &format!(
                    "{} of {held} taps compared, worst {tap} {dist:.3e} at position {pos} (band {GGUF_TAP_BAND:.0e})",
                    worst.len()
                ),
                worst.len() == held && dist < GGUF_TAP_BAND,
            );
            walks.push(fed);
        }
        set_rows_exact(g, true)?;
        // The tensor-core attention alone: the wide pass's walk with that switch on, held to the wide steps.
        let unit = g.body(NAME)?.pass().map_or(1, |p| p.rows());
        let want = tile_launches(ids.len(), unit, layers.len());
        if want > 0 {
            set_attention_narrow(g, false)?;
            set_attention_tiles(g, true)?;
            pass_take_arm_sites(g)?;
            let tiles = feed(
                g,
                health,
                ids,
                (ids.len(), first as u32, layers),
                Walk::Pass,
                (vocab, hidden),
            )?;
            let ran = pass_take_arm_sites(g)?.tiles;
            set_attention_tiles(g, false)?;
            tiles_clause(
                ok,
                &format!("{route}_tiles_is_steps_{name}"),
                (&walks[2], &tiles),
                (ran, want),
            );
        }
        set_attention_narrow(g, true)?;
        let held = attention_narrow_held(g)?;
        let (on, pass_arms, off, wide_pass_arms) = (arms[0], arms[1], arms[2], arms[3]);
        let quad: u64 = arms.iter().map(|a| a.quad).sum();
        check(
            ok,
            &format!("{route}_arm_sites_{name}"),
            &format!(
                "steps {} gemv {} wide, pass {} gemv {} wide, steps_wide {} gemv {} wide, pass_wide {} gemv {} wide, \
                 quad launches {} over the six walks (want 0: the quad launch is NVFP4's)",
                on.gemv,
                on.wide,
                pass_arms.gemv,
                pass_arms.wide,
                off.gemv,
                off.wide,
                wide_pass_arms.gemv,
                wide_pass_arms.wide,
                quad,
            ),
            on.gemv > 0
                && on.wide == 0
                && pass_arms.gemv == 0
                && off.gemv == 0
                && off.wide > 0
                && wide_pass_arms.gemv == 0
                && quad == 0,
        );
        let (steps, wide_steps, wide_pass, rows) = (&walks[0], &walks[2], &walks[3], &walks[4]);
        // The seat's pass runs a unit of up to a verify's rows on the gemv, so it is held to the oracle and the wide pass,
        // the wide arm end to end, to the wide steps.
        let (worst, same, total) = walk_distance(wide_steps, wide_pass);
        check(
            ok,
            &format!("{route}_pass_is_steps_{name}"),
            &format!(
                "{same}/{total} tap rows bit for bit (both walks the wide arm), worst distance {worst:.3e} (band \
                 {WALK_BAND:.0e})"
            ),
            total > 0 && wide_steps.taps.len() == wide_pass.taps.len() && worst < WALK_BAND,
        );
        let (worst, same, total) = walk_distance(steps, wide_steps);
        let by_tap = tap_walk(steps, wide_steps);
        let unmoved = unmoved_after_first_site(&by_tap);
        for (n, t) in &by_tap {
            println!(
                "  {route} {name} narrow_vs_wide {n}: worst row distance {:.3e}, at the first position {:.3e}, {}/{} rows bit for bit",
                t.worst, t.first, t.same, t.rows
            );
        }
        check(
            ok,
            &format!("{route}_narrow_is_wide_{name}"),
            &format!(
                "{same}/{total} tap rows bit for bit, {unmoved} of them past the first attention site, worst distance \
                 {worst:.3e} (band {narrow_band:.1e}), gemv arm held {held}"
            ),
            held && total > 0
                && steps.taps.len() == wide_steps.taps.len()
                && unmoved == 0
                && worst > 0.0
                && worst < narrow_band,
        );
        let (worst, same, total) = walk_distance(steps, rows);
        check(
            ok,
            &format!("{route}_rows_are_steps_{name}"),
            &format!(
                "{same}/{total} tap rows bit for bit, worst distance {worst:.3e} with the logits (band \
                 {WALK_BAND:.0e})"
            ),
            total > 0 && steps.taps.len() == rows.taps.len() && same == total && worst < WALK_BAND,
        );
        served_clause(
            ok,
            &format!("{route}_served_rows_are_steps_{name}"),
            (steps, &walks[5]),
            served_wide,
        );
        // Every dense site of both files has an entry that reads BF16 rows, so every layer of a served unit of two rows or
        // more runs them; the rows stay within the served band whichever arm ran, so only this count sees one skipped.
        let units = ids.len() / VERIFY_ROWS + usize::from(ids.len() % VERIFY_ROWS > 1);
        let blocks = (units * layers.len()) as u64;
        let (exact, served) = (&bf16[..5], bf16[5]);
        check(
            ok,
            &format!("{route}_served_sites_{name}"),
            &format!(
                "{} projections and {} dense blocks on BF16 rows (want {} and {blocks}: {units} units of 2 to {VERIFY_ROWS} \
                 rows), the exact walks {exact:?}",
                served.0,
                served.1,
                5 * blocks
            ),
            blocks > 0 && served == (5 * blocks, blocks) && exact.iter().all(|&n| n == (0, 0)),
        );
        Ok(walks)
    }

    /// The units of a prompt of `prompt` ids, `unit` rows a unit, that run past a verify's rows: those whose dense block
    /// takes the wide arm's GEMMs.
    fn dense_units(prompt: usize, unit: usize) -> u64 {
        (prompt / unit + usize::from(prompt % unit > VERIFY_ROWS)) as u64
    }

    /// The fused gate and up launch: one a layer of every unit past a verify's rows (`want`) in the two fused walks and none
    /// in the others; its rows against the split launches' within [`FUSED_BAND`], moved where it ran (the two round the
    /// SwiGLU under other scales); and its two block orders bit for bit.
    fn fused_clause(
        ok: &mut bool,
        set: &str,
        (split, rows, tiles): (&Fed, &Fed, &Fed),
        runs: &[u64],
        want: u64,
    ) {
        let want = if bloomery_gpu::NATIVE_FP4 { want } else { 0 };
        let (worst, same, total) = walk_distance(split, rows);
        let (order_worst, order_same, order_total) = walk_distance(rows, tiles);
        check(
            ok,
            &format!("fused_is_split_{set}"),
            &format!(
                "{same}/{total} tap rows bit for bit, worst distance {worst:.3e} with the logits (band {FUSED_BAND:.1e}); \
                 the two block orders {order_same}/{order_total} rows bit for bit; fused launches {runs:?}, {want} a fused walk"
            ),
            total > 0
                && worst < FUSED_BAND
                && (worst > 0.0) == (want > 0)
                && order_same == order_total
                && order_worst == 0.0
                && runs[..8].iter().all(|&n| n == 0)
                && runs[8..] == [want, want],
        );
    }

    /// A served prompt the unit-width clause runs on loads of two widths: its ids, the prompt's length and the first tapped
    /// position.
    struct ServedCase<'a> {
        name: &'a str,
        ids: &'a [u32],
        prompt: usize,
        from: u32,
    }

    /// `case` as a prompt served with `fast` (FP4 rows and the tensor-core attention; off, 8-bit rows and the attention a row at
    /// a time) and `dense`, then its tail by steps.
    fn feed_served(
        m: &mut GlimmerModel,
        health: &mut Health,
        case: &ServedCase<'_>,
        (fast, dense): (bool, DenseArm),
        dims: (usize, usize),
    ) -> Result<Fed, GateError> {
        m.set_mode(StepMode::Eager);
        set_attention_narrow(m, true)?;
        set_rows_exact(m, false)?;
        set_attention_fp4(m, fast && bloomery_gpu::NATIVE_FP4)?;
        set_attention_tiles(m, fast)?;
        set_pass_dense(m, dense)?;
        pass_take_ffn_fused(m)?;
        feed(
            m,
            health,
            case.ids,
            (case.prompt, case.from, &[0, 1, 2, 3]),
            Walk::Pass,
            dims,
        )
    }

    /// `case`'s logits rows from the prompt's last position on with no tap armed, which is how a prompt is served: an armed tap
    /// reads the normed rows a joined norm launch never writes.
    fn served_logits(
        m: &mut GlimmerModel,
        case: &ServedCase<'_>,
        vocab: usize,
    ) -> Result<Vec<Vec<f32>>, GateError> {
        m.reset()?;
        set_taps(m, false, (&[], 0))?;
        let mut rows = Vec::new();
        let mut row = |m: &mut GlimmerModel| -> Result<(), GateError> {
            let mut r = vec![0.0f32; vocab];
            m.logits_into(&mut r)?;
            rows.push(r);
            Ok(())
        };
        prompt(m, &case.ids[..case.prompt])?;
        row(m)?;
        for &id in &case.ids[case.prompt..] {
            m.step(&[id])?;
            row(m)?;
        }
        Ok(rows)
    }

    /// `joined_norm_<set>_<arm>`: the served prompt with each join, norm and FP4 rounding one launch (`BLOOMERY_PASS_JOIN`)
    /// against the three launches: every logits row from the prompt's last on bit for bit (the steps after the prompt read
    /// every key the pass left), and the launches counted, one a sub-layer of every unit past a verify's rows but the last
    /// layer's block, whose join feeds the head.
    fn joined_norms(
        ok: &mut bool,
        m: &mut GlimmerModel,
        cases: &[ServedCase<'_>],
        (vocab, layers): (usize, usize),
    ) -> Result<(), GateError> {
        if !bloomery_gpu::NATIVE_FP4 {
            let refused = set_pass_join(m, true).is_err();
            check(
                ok,
                "joined_norm_refused",
                "a build without the native FP4 product",
                refused,
            );
            return Ok(());
        }
        let unit = m.body(NAME)?.pass().map_or(1, |p| p.rows());
        m.set_mode(StepMode::Eager);
        set_attention_narrow(m, true)?;
        set_rows_exact(m, false)?;
        set_attention_tiles(m, true)?;
        for (word, fp4, dense) in [
            ("split", true, DenseArm::Split),
            ("fused", true, DenseArm::Fused(BlockOrder::Rows)),
            ("q8", false, DenseArm::Split),
        ] {
            set_attention_fp4(m, fp4)?;
            set_pass_dense(m, dense)?;
            for case in cases {
                set_pass_join(m, false)?;
                pass_take_joins(m)?;
                let apart = served_logits(m, case, vocab)?;
                let none = pass_take_joins(m)?;
                set_pass_join(m, true)?;
                let joined = served_logits(m, case, vocab)?;
                let runs = pass_take_joins(m)?;
                let a_unit = if fp4 { 2 * layers - 1 } else { layers };
                let want = dense_units(case.prompt, unit) * a_unit as u64;
                let same = apart
                    .iter()
                    .zip(&joined)
                    .filter(|(a, b)| a.iter().zip(*b).all(|(x, y)| x.to_bits() == y.to_bits()))
                    .count();
                check(
                    ok,
                    &format!("joined_norm_{}_{word}", case.name),
                    &format!(
                        "{} prompt ids, {same}/{} logits rows bit for bit with the split launches, joined launches {runs}/{want}, \
                         {none} split",
                        case.prompt,
                        apart.len()
                    ),
                    same == apart.len() && same == joined.len() && runs == want && none == 0,
                );
            }
        }
        set_pass_join(m, false)?;
        set_rows_exact(m, true)?;
        set_attention_fp4(m, false)?;
        set_attention_tiles(m, false)?;
        set_pass_dense(m, DenseArm::Split)?;
        Ok(())
    }

    /// `wide_unit_<set>_<arm>`: units of [`PASS_ROWS_MAX`] rows against units of [`PASS_ROWS`], each served arm on both. A
    /// column of a GEMM is its own, and a wide unit's attention is appended and attended in the narrow units' chunks (a
    /// layer without a window, in one of whole key tiles), so every tap row and logits row is the same bit for bit. The fused
    /// walk's launches are one a layer of each wide unit past a verify's rows. A pass made for the fused launch holds no gate
    /// and up rows of a unit, so it takes less than the served pass and refuses `split` by name.
    fn wide_units(
        ok: &mut bool,
        health: &mut Health,
        folder_path: &Path,
        m: &mut GlimmerModel,
        cases: &[ServedCase<'_>],
        dims: (usize, usize),
    ) -> Result<(), GateError> {
        let fused = DenseArm::Fused(BlockOrder::Rows);
        let mut arms = vec![
            ("split", (true, DenseArm::Split)),
            ("split_q8", (false, DenseArm::Split)),
        ];
        if bloomery_gpu::NATIVE_FP4 {
            arms.push(("fused", (true, fused)));
        }
        let mut narrow = Vec::new();
        for (_, arm) in &arms {
            for case in cases {
                narrow.push(feed_served(m, health, case, *arm, dims)?);
            }
        }
        let served = m.body(NAME)?.pass().map_or(0, |p| p.planned());
        // The walks after this one hold their rows to the step's arms.
        set_rows_exact(m, true)?;
        set_attention_fp4(m, false)?;
        set_attention_tiles(m, false)?;
        set_pass_dense(m, DenseArm::Split)?;
        for dense in [DenseArm::Split, fused] {
            if !arms.iter().any(|(_, (_, d))| *d == dense) {
                continue;
            }
            let shape = PassShape {
                rows: PASS_ROWS_MAX,
                dense,
                ..PassShape::SPLIT
            };
            let (mut wide, inputs) = open(folder_path, shape)?;
            let (held, planned, unit) = wide
                .body(NAME)?
                .pass()
                .map_or((0, 0, 0), |p| (p.bytes() as u64, p.planned(), p.rows()));
            let split_refused = set_pass_dense(&mut wide, DenseArm::Split)
                .is_err_and(|e| e.to_string().contains("BLOOMERY_PASS_MLP=split"));
            check(
                ok,
                &format!("wide_unit_bytes_{}", dense.word()),
                &format!(
                    "a pass of {unit} rows a unit holds {held} bytes, planned {planned}, the served pass's plan {served}; split \
                     refused {split_refused}"
                ),
                unit == PASS_ROWS_MAX
                    && held <= planned
                    && split_refused == (dense == fused)
                    && (dense != fused || planned < served),
            );
            for (a, (word, arm)) in arms.iter().enumerate() {
                if arm.1 != dense {
                    continue;
                }
                for (c, case) in cases.iter().enumerate() {
                    let fed = feed_served(&mut wide, health, case, *arm, dims)?;
                    let runs = pass_take_ffn_fused(&mut wide)?;
                    let want = if dense == fused {
                        dense_units(case.prompt, unit) * inputs.model.layers as u64
                    } else {
                        0
                    };
                    let (worst, same, total) = walk_distance(&narrow[a * cases.len() + c], &fed);
                    check(
                        ok,
                        &format!("wide_unit_{}_{word}", case.name),
                        &format!(
                            "{} prompt ids, {same}/{total} tap rows bit for bit with units of {PASS_ROWS}, worst {worst:.3e} \
                             with the logits, fused launches {runs}/{want}",
                            case.prompt
                        ),
                        total > 0 && same == total && worst == 0.0 && runs == want,
                    );
                }
            }
            if dense == fused {
                let d = cases
                    .get(1)
                    .ok_or("the unit-width cases hold no set d")?
                    .ids;
                short_tail_verify(ok, (&mut *m, &mut wide), d, dims.0)?;
                tail_517(ok, health, (&mut *m, &mut wide), d, dims)?;
                tapped_chunks(ok, (&mut *m, &mut wide), d)?;
                cut_to_context(ok, folder_path, m, d, dims.0)?;
            }
        }
        Ok(())
    }

    /// The served arms of the fused launch: the FP4 rows, the tensor-core attention and the joined launch, on every wide arm.
    fn served_fused(m: &mut GlimmerModel) -> Result<(), GateError> {
        m.set_mode(StepMode::Eager);
        set_attention_narrow(m, true)?;
        set_rows_exact(m, false)?;
        set_attention_fp4(m, true)?;
        set_attention_tiles(m, true)?;
        set_pass_dense(m, DenseArm::Fused(BlockOrder::Rows))?;
        set_pass_join(m, true)?;
        Ok(())
    }

    /// [`served_fused`]'s arms back off, as the clauses after this one take them; a load made for the fused launch alone, whose
    /// gate and up rows hold no unit, keeps its dense arm.
    fn exact_again(m: &mut GlimmerModel) -> Result<(), GateError> {
        set_pass_join(m, false)?;
        set_rows_exact(m, true)?;
        set_attention_fp4(m, false)?;
        set_attention_tiles(m, false)?;
        let split_held = m
            .body(NAME)?
            .pass()
            .is_some_and(|p| p.shape().dense == DenseArm::Split);
        if split_held {
            set_pass_dense(m, DenseArm::Split)?;
        }
        Ok(())
    }

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// `short_tail_verify`: set d's first 2,053 ids (a unit of 2,048 rows and one of 5), three steps, then a verify of
    /// [`VERIFY_ROWS`] rows, on the two loads.
    fn short_tail_verify(
        ok: &mut bool,
        (narrow, wide): (&mut GlimmerModel, &mut GlimmerModel),
        d: &[u32],
        vocab: usize,
    ) -> Result<(), GateError> {
        const PROMPT: usize = PASS_ROWS_MAX + 5;
        const STEPS: usize = 3;
        let case = ServedCase {
            name: "tail5",
            ids: d.get(..PROMPT + STEPS).ok_or("set d is short")?,
            prompt: PROMPT,
            from: 0,
        };
        let next: [u32; VERIFY_ROWS] = d
            .get(PROMPT + STEPS..PROMPT + STEPS + VERIFY_ROWS)
            .ok_or("set d is short")?
            .try_into()?;
        let run = |m: &mut GlimmerModel| -> Result<_, GateError> {
            served_fused(m)?;
            let mut rows = served_logits(m, &case, vocab)?;
            let ids = m.step_rows::<VERIFY_ROWS>(next)?;
            rows.extend(m.rows_logits::<VERIFY_ROWS>()?);
            exact_again(m)?;
            Ok((rows, ids))
        };
        let (want, want_ids) = run(narrow)?;
        let (got, got_ids) = run(wide)?;
        let same = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| same_bits(a, b))
            .count();
        check(
            ok,
            "short_tail_verify",
            &format!(
                "{PROMPT} prompt ids, {STEPS} steps and a verify of {VERIFY_ROWS}: {same}/{} logits rows bit for bit with units \
                 of {PASS_ROWS}, the verify's ids {}",
                want.len(),
                if want_ids == got_ids {
                    "equal"
                } else {
                    "differ"
                }
            ),
            same == want.len() && got.len() == want.len() && want_ids == got_ids,
        );
        Ok(())
    }

    /// The relative L2 distance the last five rows of [`tail_517`] may keep from the run that fed them as a unit of their own.
    // PIN(2026-12-24): [measured, RTX 5090, the fixture cut] 1.112e-1 the worst of the five rows past 512 (116 of their 126
    // tap and logits rows moved), the rows below 512 bit for bit; the band is 1.35 times over it. What moves them: the 8-bit
    // activations of the W4A16 BF16 stage against FP4, and the row-at-a-time attention against the tiled one.
    const TAIL_BAND: f64 = 1.5e-1;

    /// `tail_517`: set d's first 517 ids, a unit of 517 rows against one of 512 and one of 5 whose rows run the W4A16 BF16
    /// stage and the attention a row at a time. Rows below position 512 bit for bit, the rows past within [`TAIL_BAND`].
    fn tail_517(
        ok: &mut bool,
        health: &mut Health,
        (narrow, wide): (&mut GlimmerModel, &mut GlimmerModel),
        d: &[u32],
        dims: (usize, usize),
    ) -> Result<(), GateError> {
        const PROMPT: usize = PASS_ROWS + 5;
        let case = ServedCase {
            name: "t517",
            ids: d.get(..PROMPT).ok_or("set d is short")?,
            prompt: PROMPT,
            from: (PASS_ROWS - 12) as u32,
        };
        let arm = (true, DenseArm::Fused(BlockOrder::Rows));
        let want = feed_served(narrow, health, &case, arm, dims)?;
        let got = feed_served(wide, health, &case, arm, dims)?;
        let (mut head, mut head_same) = (0usize, 0usize);
        let (mut tail, mut tail_moved, mut worst) = (0usize, 0usize, 0.0f64);
        for (name, rows) in &want.taps {
            for (&pos, a) in rows {
                let Some(b) = got.taps.get(name).and_then(|r| r.get(&pos)) else {
                    return Err(format!("tail_517: no {name} row at position {pos}").into());
                };
                if pos < PASS_ROWS {
                    head += 1;
                    head_same += usize::from(same_bits(a, b));
                } else {
                    tail += 1;
                    tail_moved += usize::from(!same_bits(a, b));
                    worst = worst.max(rel(b, a));
                }
            }
        }
        for (a, b) in want.logits.iter().zip(&got.logits) {
            tail += 1;
            tail_moved += usize::from(!same_bits(a, b));
            worst = worst.max(rel(b, a));
        }
        check(
            ok,
            "tail_517",
            &format!(
                "{PROMPT} prompt ids: {head_same}/{head} rows below position {PASS_ROWS} bit for bit with units of {PASS_ROWS}, \
                 {tail_moved}/{tail} rows past it moved, worst {worst:.3e} (band {TAIL_BAND:.1e})"
            ),
            head > 0 && head_same == head && tail > 0 && worst < TAIL_BAND,
        );
        exact_again(wide)?;
        exact_again(narrow)?;
        Ok(())
    }

    /// A tapped prompt's sink calls, `(first position, rows)` each, and their rows one after another.
    type Sunk = (Vec<(u32, usize)>, Vec<f32>);

    /// `tapped_chunks`: a tapped prompt of set d's ids, the rows of the last 1,000 positions to the sink: on units of 2,048
    /// every call holds at most [`PASS_ROWS`] rows, the calls are contiguous, and the rows are those of the units of 512.
    /// `tapped_card`: on either width the rows a second stream copies on the card ([`prompt_on_card`]) are the same, a call a
    /// unit that holds any of them, and so is the argmax.
    fn tapped_chunks(
        ok: &mut bool,
        (narrow, wide): (&mut GlimmerModel, &mut GlimmerModel),
        d: &[u32],
    ) -> Result<(), GateError> {
        const WINDOW: usize = 1000;
        const PROMPT: usize = 2200;
        let ids = d.get(..PROMPT).ok_or("set d is short")?;
        // The host path's calls, the card path's, and whether their argmaxes agree.
        let tapped = |m: &mut GlimmerModel| -> Result<(Sunk, Sunk, bool), GateError> {
            served_fused(m)?;
            set_draft_taps(m, &[1, 2, 3])?;
            m.reset()?;
            let width = draft_tap_width(m);
            let (mut calls, mut rows) = (Vec::new(), Vec::new());
            let next = prompt_tapped(m, ids, WINDOW, &mut |first, got: &[f32]| {
                calls.push((first, got.len() / width));
                rows.extend_from_slice(got);
                Ok(())
            })?;
            m.reset()?;
            let to = m.body_parts(NAME)?.0.context().new_stream()?;
            // A buffer a unit, made before the call, and no wait inside it: a unit whose rows the walk writes over before
            // the second stream has copied them shows here.
            let mut laid = (0..=WINDOW.div_ceil(PASS_ROWS))
                .map(|_| DeviceBuffer::<u32>::zeroed(&to, WINDOW * width))
                .collect::<Result<Vec<_>, _>>()?;
            let mut card_calls = Vec::new();
            let card_next = prompt_on_card(m, ids, WINDOW, &mut |first, taps| {
                let (n, _) = taps.shape();
                let unit = laid.get_mut(card_calls.len()).ok_or_else(|| {
                    GpuError::shape(NAME, format!("the unit at position {first} is one more than the {WINDOW} tapped rows span"))
                })?;
                taps.lay(&to, unit)?;
                card_calls.push((first, n));
                Ok(())
            })?;
            let mut card_rows = Vec::new();
            for (unit, &(_, n)) in laid.iter().zip(&card_calls) {
                let got = unit.to_host_vec(&to)?;
                card_rows.extend(got[..n * width].iter().map(|&v| f32::from_bits(v)));
            }
            set_draft_taps(m, &[])?;
            exact_again(m)?;
            Ok((
                (calls, rows),
                (card_calls, card_rows),
                card_next == Some(next),
            ))
        };
        let contiguous = |calls: &[(u32, usize)]| {
            calls.iter().try_fold(PROMPT - WINDOW, |at, &(first, n)| {
                (first as usize == at).then(|| at + n)
            }) == Some(PROMPT)
        };
        let ((_, want), narrow_card, narrow_ids) = tapped(narrow)?;
        let ((calls, got), wide_card, wide_ids) = tapped(wide)?;
        for (unit, (calls, rows), ids_same) in [
            (PASS_ROWS, &narrow_card, narrow_ids),
            (PASS_ROWS_MAX, &wide_card, wide_ids),
        ] {
            // The units holding a position of the window: from the first tapped one's on.
            let units = PROMPT.div_ceil(unit) - (PROMPT - WINDOW) / unit;
            let (whole, same) = (contiguous(calls), same_bits(&want, rows));
            check(
                ok,
                "tapped_card",
                &format!(
                    "{PROMPT} ids on units of {unit}, the last {WINDOW} tapped on the card: {} sink calls of {units}, contiguous \
                     {whole}, the host path's rows bit for bit {same}, its argmax {ids_same}",
                    calls.len()
                ),
                calls.len() == units && whole && same && ids_same,
            );
        }
        let contiguous = contiguous(&calls);
        let widest = calls.iter().map(|&(_, n)| n).max().unwrap_or(0);
        check(
            ok,
            "tapped_chunks",
            &format!(
                "{PROMPT} ids, the last {WINDOW} tapped: {} sink calls, widest {widest} rows, contiguous {contiguous}, rows \
                 bit for bit with units of {PASS_ROWS} {}",
                calls.len(),
                same_bits(&want, &got)
            ),
            widest > 0 && widest <= PASS_ROWS && contiguous && same_bits(&want, &got),
        );
        Ok(())
    }

    /// `cut_to_context`: the served fused shape on a load of 512 positions a slot, whose unit is cut to them.
    fn cut_to_context(
        ok: &mut bool,
        folder_path: &Path,
        narrow: &mut GlimmerModel,
        d: &[u32],
        vocab: usize,
    ) -> Result<(), GateError> {
        const CUT: usize = PASS_ROWS;
        let shape = PassShape {
            rows: PASS_ROWS_MAX,
            dense: DenseArm::Fused(BlockOrder::Rows),
            ..PassShape::SPLIT
        };
        let mut cut = match open_at(folder_path, shape, CUT) {
            Ok((cut, _)) => cut,
            Err(e) => {
                check(
                    ok,
                    "cut_to_context",
                    &format!("{CUT} positions: {e}"),
                    false,
                );
                return Ok(());
            }
        };
        let (unit, held, planned) = cut
            .body(NAME)?
            .pass()
            .map_or((0, 0, 0), |p| (p.rows(), p.bytes() as u64, p.planned()));
        let case = ServedCase {
            name: "cut",
            ids: d.get(..CUT - 8).ok_or("set d is short")?,
            prompt: CUT - 12,
            from: 0,
        };
        let run = |m: &mut GlimmerModel| -> Result<_, GateError> {
            served_fused(m)?;
            let rows = served_logits(m, &case, vocab)?;
            exact_again(m)?;
            Ok(rows)
        };
        let want = run(narrow)?;
        let got = run(&mut cut)?;
        let same = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| same_bits(a, b))
            .count();
        check(
            ok,
            "cut_to_context",
            &format!(
                "{CUT} positions: a unit of {unit} rows holds {held} bytes, planned {planned}; {same}/{} logits rows of a \
                 prompt and its steps bit for bit with the load of {CTX} positions",
                want.len()
            ),
            unit == CUT && held <= planned && same == want.len() && got.len() == want.len(),
        );
        Ok(())
    }

    /// The served rows against the seat's steps: where a unit took the wide arm (`wide`), within [`SERVED_BAND`] (taps and
    /// logits, relative L2 of a row) with no row of the last layer's output bit for bit, the proof the arm ran (every row's
    /// last layer reads a moved row); else bit for bit. The logits rows' argmax agreement is printed.
    fn served_clause(ok: &mut bool, name: &str, (steps, served): (&Fed, &Fed), wide: bool) {
        let (worst, same, total) = walk_distance(steps, served);
        let by_tap = tap_walk(steps, served);
        let last = by_tap
            .iter()
            .filter_map(|(n, t)| Some((n.strip_prefix("l_out-")?.parse::<usize>().ok()?, t)))
            .max_by_key(|(l, _)| *l)
            .map(|(_, t)| t);
        let unmoved = last.map_or(usize::MAX, |t| t.same);
        let agree = steps
            .logits
            .iter()
            .zip(&served.logits)
            .filter(|(a, b)| argmax(a) == argmax(b))
            .count();
        check(
            ok,
            name,
            &format!(
                "{same}/{total} tap rows bit for bit, {unmoved} of them the last layer's output, worst distance {worst:.3e} \
                 with the logits (band {SERVED_BAND:.1e}), argmax agrees {agree}/{} rows, the wide arm taken {wide}",
                steps.logits.len()
            ),
            total > 0
                && steps.taps.len() == served.taps.len()
                && if wide {
                    unmoved == 0 && worst > 0.0 && worst < SERVED_BAND
                } else {
                    same == total && worst < WALK_BAND
                },
        );
    }

    /// The resident sequences of the slot clauses: a pass's most.
    const SLOTS: usize = <GlimmerBody as SlotRows>::MAX_ROWS;

    /// Each slot's prompt: slot 1's has wrapped the window ring's rows ([`WRAP_IDS`]), slot 3's is past the window, and no two are
    /// of one length.
    const SLOT_PROMPTS: [usize; SLOTS] = [700, WRAP_IDS, 3, 2_100, 57, 1, 130, 513];

    /// The ids each slot is fed after its prompt: past what [`ROUNDS`] rounds of [`TOGETHER`] feed the busiest slot.
    const SLOT_FED: usize = 16;

    /// The slots of a pass and the rows each brings, in the pass's order.
    type SlotPass = &'static [(usize, usize)];

    /// A round of the `slots_together` clauses.
    const TOGETHER: [SlotPass; 4] = [
        &[(0, 1), (1, 1)],
        &[(2, 1), (0, 1), (3, 1), (1, 1)],
        &[
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
        ],
        &[(4, 3), (1, 2)],
    ];
    const ROUNDS: usize = 3;

    /// Two passes of slot 0 beside another slot, and two of slot 1 in the second row, which differ in the neighbour alone.
    const BESIDE: [(SlotPass, SlotPass, usize); 2] = [
        (&[(0, 1), (1, 1)], &[(0, 1), (2, 1)], 0),
        (&[(0, 1), (1, 1)], &[(3, 1), (1, 1)], 1),
    ];

    /// Every pair of the [`SLOTS`] slots: more passes than a load holds captured.
    const PAIRS: [[(usize, usize); 2]; SLOTS * (SLOTS - 1) / 2] = {
        let mut pairs = [[(0, 1); 2]; SLOTS * (SLOTS - 1) / 2];
        let (mut i, mut a) = (0, 0);
        while a < SLOTS {
            let mut b = a + 1;
            while b < SLOTS {
                pairs[i] = [(a, 1), (b, 1)];
                i += 1;
                b += 1;
            }
            a += 1;
        }
        pairs
    };

    /// Passes that leave slot 0 and others out.
    const SUBSET: [SlotPass; 2] = [&[(3, 1), (1, 1), (6, 1)], &[(6, 1), (3, 1)]];

    /// Passes of one row.
    const SINGLE: [SlotPass; 3] = [&[(5, 1)], &[(0, 1)], &[(5, 1)]];

    /// The launches a slot adds to each layer of a pass: its append, its attention's segments and their merge.
    const SEQ_LAUNCHES: usize = 3;

    /// The entry that copies a row-major product token-major: a Q4_K or Q6_K site's launch goes without it at the columns the
    /// device reads side by side and needs it at more (`bloomery_gpu::site::by_name_extra`).
    const TOKEN_MAJOR: &str = "token_major";

    /// The full-attention layer's keys and values on the GGUF cut's slot load.
    const SLOTS_KV: KvPair = KvPair {
        k: KvSideFmt::Hq4,
        v: KvSideFmt::Hq4,
    };

    /// A slot's prompt and the ids fed after it.
    type SlotSeq = (Vec<u32>, Vec<u32>);

    /// Each slot's sequence, cut from `ids` at a start of its own.
    fn slot_seqs(ids: &[u32]) -> Vec<SlotSeq> {
        SLOT_PROMPTS
            .iter()
            .enumerate()
            .map(|(s, &n)| {
                let at = |i: usize| ids[(s * 211 + i) % ids.len()];
                (
                    (0..n).map(at).collect(),
                    (n..n + SLOT_FED).map(at).collect(),
                )
            })
            .collect()
    }

    /// `file` on the gate's card with [`SLOTS`] resident sequences of [`CTX`] positions and their pass priced, the
    /// full-attention layers' keys and values as `kv`, behind `host`'s layers where there are any; no prompt pass yet.
    fn load_slots(
        mut inputs: PlanInputs,
        file: impl Into<Model>,
        kv: KvPair,
        host: Option<HostHead>,
    ) -> Result<(GlimmerModel, PlanInputs), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        gate_card::init()?;
        let mut machine = gate_card::plan_gate(inputs.model.layers);
        workstation::token_on_stage(&mut machine);
        let place = PlanLevers::from_levers(&levers)?;
        price_slots(&mut inputs)?;
        if !kv.is_f16() {
            inputs = inputs.with_full_kv(kv)?;
        }
        let slots = NonZeroUsize::new(SLOTS).ok_or("a load of no slot")?;
        let plan = inputs.plan_with_slots(&machine, CTX as u64, &place, slots)?;
        let mut m = GlimmerBody::open_placed_slots(file, &plan, &inputs, 0, levers.host(), slots)?;
        if let Some(host) = host {
            attach_host(&mut m, host)?;
        }
        m.add_slots(SLOTS)?;
        Ok((m, inputs))
    }

    /// Every slot reset and fed its prompt.
    fn slots_prompted(m: &mut GlimmerModel, seqs: &[SlotSeq]) -> Result<(), GateError> {
        for (s, (ids, _)) in seqs.iter().enumerate() {
            m.select_slot(s)?;
            m.reset()?;
            prompt(m, ids)?;
        }
        Ok(())
    }

    /// Each slot's logits row after each id fed to it, its sequence stepped alone after its prompt.
    fn slots_alone(
        m: &mut GlimmerModel,
        health: &mut Health,
        seqs: &[SlotSeq],
        vocab: usize,
    ) -> Result<Vec<Vec<Vec<f32>>>, GateError> {
        slots_prompted(m, seqs)?;
        let mut all = Vec::with_capacity(seqs.len());
        for (s, (_, fed)) in seqs.iter().enumerate() {
            m.select_slot(s)?;
            let mut rows = Vec::with_capacity(fed.len());
            for &id in fed {
                m.step(&[id])?;
                rows.push(read_row(m, health, vocab, "a slot's row alone")?);
            }
            all.push(rows);
        }
        Ok(all)
    }

    /// What passes of several slots left, against each slot alone.
    #[derive(Default)]
    struct Together {
        /// Every pass's rows, in order.
        rows: Vec<Vec<f32>>,
        /// The worst row's distance and the rows bit for bit.
        worst: f64,
        same: usize,
        /// The ids that are not the argmax of their own row.
        ids_off: usize,
        /// The plain step after the passes of each slot they ran: the worst distance.
        after: f64,
        /// The same step of each slot they left out: how many, and how many bit for bit.
        idle: (usize, usize),
        /// The attention projections the passes ran on the W4A16 arm.
        w4a16: u64,
    }

    /// Every slot prompted, then `passes`, then a plain step a slot.
    fn slots_together(
        m: &mut GlimmerModel,
        health: &mut Health,
        (seqs, alone): (&[SlotSeq], &[Vec<Vec<f32>>]),
        passes: impl IntoIterator<Item = SlotPass>,
        vocab: usize,
    ) -> Result<Together, GateError> {
        slots_prompted(m, seqs)?;
        // The prompts' own short units leave the count.
        pass_take_arm_sites(m)?;
        let mut out = Together::default();
        let mut fed = [0usize; SLOTS];
        for pass in passes {
            let rows: Vec<(usize, &[u32])> = pass
                .iter()
                .map(|&(s, n)| (s, &seqs[s].1[fed[s]..fed[s] + n]))
                .collect();
            let ids = m.step_slots(&rows)?.ids;
            let got = m.slots_logits()?;
            let want: Vec<&Vec<f32>> = pass
                .iter()
                .flat_map(|&(s, n)| &alone[s][fed[s]..fed[s] + n])
                .collect();
            if got.len() != want.len() || ids.len() != want.len() {
                return Err(format!(
                    "a pass of {} rows answered {} rows and {} ids",
                    want.len(),
                    got.len(),
                    ids.len()
                )
                .into());
            }
            for ((got, want), &id) in got.iter().zip(want).zip(&ids) {
                health.note(|| format!("a row of the pass {pass:?}"), got);
                out.worst = out.worst.max(rel(got, want));
                out.same += usize::from(same_bits(got, want));
                out.ids_off += usize::from(argmax(got) != id as usize);
            }
            out.rows.extend(got);
            for &(s, n) in pass {
                fed[s] += n;
            }
        }
        out.w4a16 = pass_take_arm_sites(m)?.w4a16;
        for (s, &at) in fed.iter().enumerate() {
            m.select_slot(s)?;
            m.step(&[seqs[s].1[at]])?;
            let got = read_row(m, health, vocab, "a slot's step after the passes")?;
            let want = &alone[s][at];
            if at == 0 {
                out.idle.0 += 1;
                out.idle.1 += usize::from(same_bits(&got, want));
            } else {
                out.after = out.after.max(rel(&got, want));
            }
        }
        Ok(out)
    }

    /// The slot clauses of one load under one arm, `name` the two: the rows within `band` of each slot alone, `w4a16` the
    /// attention projections a pass runs on the W4A16 arm.
    fn slots_arm(
        ok: &mut bool,
        (m, health): (&mut GlimmerModel, &mut Health),
        name: &str,
        seqs: &[SlotSeq],
        (band, w4a16): (f64, u64),
        (vocab, layers, by_row): (usize, usize, bool),
    ) -> Result<(), GateError> {
        m.set_mode(StepMode::Eager);
        let alone = slots_alone(m, health, seqs, vocab)?;
        let case = (seqs, alone.as_slice());
        let rounds = || (0..ROUNDS).flat_map(|_| TOGETHER);
        let eager = slots_together(m, health, case, rounds(), vocab)?;
        let want_w4a16 = w4a16 * (ROUNDS * TOGETHER.len()) as u64;
        check(
            ok,
            &format!("slots_together_{name}"),
            &format!(
                "{} rows of {} passes, {} bit for bit, worst {:.3e}, the slots' next steps worst {:.3e} (band {band:.1e}); ids off \
                 their row's argmax {}; W4A16 projections {}/{want_w4a16}",
                eager.rows.len(),
                ROUNDS * TOGETHER.len(),
                eager.same,
                eager.worst,
                eager.after,
                eager.ids_off,
                eager.w4a16
            ),
            !eager.rows.is_empty()
                && eager.worst < band
                && eager.after < band
                && eager.ids_off == 0
                && eager.w4a16 == want_w4a16,
        );
        let subset = slots_together(m, health, case, SUBSET, vocab)?;
        check(
            ok,
            &format!("slots_subset_{name}"),
            &format!(
                "{} rows, worst {:.3e}, their next steps worst {:.3e} (band {band:.1e}); {}/{} slots left out step bit for bit as \
                 alone",
                subset.rows.len(),
                subset.worst,
                subset.after,
                subset.idle.1,
                subset.idle.0
            ),
            subset.worst < band
                && subset.after < band
                && subset.ids_off == 0
                && subset.idle.0 > 0
                && subset.idle.1 == subset.idle.0,
        );
        let single = slots_together(m, health, case, SINGLE, vocab)?;
        check(
            ok,
            &format!("slots_one_row_{name}"),
            &format!(
                "{}/{} rows of one-row passes the step's bit for bit, worst {:.3e}, their next steps worst {:.3e}",
                single.same,
                single.rows.len(),
                single.worst,
                single.after
            ),
            single.rows.len() == SINGLE.len()
                && single.same == single.rows.len()
                && single.after == 0.0
                && single.idle.0 == single.idle.1,
        );
        let mut beside = (0usize, 0usize);
        for (one, other, row) in BESIDE {
            let [a, b] = [one, other].map(|pass| {
                slots_together(m, health, case, std::iter::repeat_n(pass, ROUNDS), vocab)
            });
            let (a, b) = (a?.rows, b?.rows);
            for round in 0..ROUNDS {
                let at = 2 * round + row;
                beside.0 += usize::from(same_bits(&a[at], &b[at]));
                beside.1 += 1;
            }
        }
        check(
            ok,
            &format!("slots_beside_any_{name}"),
            &format!(
                "{}/{} rows bit for bit the same beside another slot",
                beside.0, beside.1
            ),
            beside.0 == beside.1 && beside.1 == BESIDE.len() * ROUNDS,
        );
        m.set_mode(StepMode::Graph);
        let graph = slots_together(m, health, case, rounds(), vocab)?;
        let same = graph
            .rows
            .iter()
            .zip(&eager.rows)
            .filter(|(a, b)| same_bits(a, b))
            .count();
        // A pass's launches, and the token-major copies among them, which the site's rule gives by the columns.
        let mut launches = [0usize; 3];
        let mut copies = [0usize; 3];
        for ((n, c), pass) in launches.iter_mut().zip(&mut copies).zip(TOGETHER) {
            for kernel in m
                .slots_graph_nodes(pass)?
                .iter()
                .filter_map(|n| n.kernel.as_ref())
            {
                *n += 1;
                *c += usize::from(kernel.name == TOKEN_MAJOR);
            }
        }
        let others = std::array::from_fn::<_, 3, _>(|i| launches[i] - copies[i]);
        let step = m
            .step_graph_nodes()?
            .iter()
            .filter(|n| n.kernel.is_some())
            .count();
        let [two, four, eight] = others;
        let a_slot = SEQ_LAUNCHES * layers;
        check(
            ok,
            &format!("slots_graph_is_eager_{name}"),
            &format!(
                "{same}/{} rows bit for bit the eager passes'; launches at 2, 4 and 8 slots {launches:?}, {copies:?} of them \
                 token-major copies, the others {two}, {four} and {eight} ({a_slot} a slot), a step's {step}",
                eager.rows.len()
            ),
            same == eager.rows.len()
                && graph.rows.len() == eager.rows.len()
                && two > 2 * a_slot
                && four == two + 2 * a_slot
                && eight == two + 6 * a_slot
                && copies[0] == copies[1]
                && copies[2] >= copies[1]
                && (by_row || copies[2] == copies[1]),
        );
        let nodes = m.slots_graph_nodes(TOGETHER[2])?.len();
        let bound = pass_graphs(layers).most_nodes(NonZeroUsize::new(SLOTS).ok_or("no slot")?);
        // Every pair, then the first again, whose capture the later ones dropped.
        let pairs = PAIRS
            .iter()
            .chain(&PAIRS[..1])
            .map(|p| -> SlotPass { p.as_slice() });
        let held = slots_together(m, health, case, pairs, vocab)?;
        let graphs = m.slot_graphs_held();
        let most = <GlimmerBody as SlotRows>::HELD_PASSES.map_or(usize::MAX, NonZeroUsize::get);
        check(
            ok,
            &format!("slots_graphs_held_{name}"),
            &format!(
                "{graphs} graphs held after {} sets of slots (at most {most}); {} rows, worst {:.3e}, their next steps worst {:.3e} \
                 (band {band:.1e}); {nodes} nodes at 8 slots, the plan's {bound} on the default arms",
                PAIRS.len(),
                held.rows.len(),
                held.worst,
                held.after
            ),
            most < PAIRS.len()
                && graphs == most
                && held.rows.len() == 2 * (PAIRS.len() + 1)
                && held.worst < band
                && held.after < band
                && held.ids_off == 0
                && (w4a16 == 0 || nodes as u64 <= bound),
        );
        m.set_mode(StepMode::Eager);
        Ok(())
    }

    /// `slots_refused_<load>`: each refusal names its reason, and leaves every sequence where it stood. `bare` is the refusal of
    /// a pass before the load made its prompt pass.
    fn slots_refused(
        ok: &mut bool,
        (m, health): (&mut GlimmerModel, &mut Health),
        name: &str,
        seqs: &[SlotSeq],
        bare: Option<String>,
        vocab: usize,
    ) -> Result<(), GateError> {
        let alone = slots_alone(m, health, seqs, vocab)?;
        slots_prompted(m, seqs)?;
        let pair: [(usize, &[u32]); 2] = [(2, &[1]), (0, &[1])];
        let mut said = vec![("no prompt pass", bare, "prompt pass")];
        let past = [u32::try_from(vocab)?];
        let id = m.step_slots(&[(1, &[1]), (2, &past)]).err();
        said.push(("id", id.map(|e| e.to_string()), "past vocabulary"));
        set_taps(m, true, (&[0], 0))?;
        let taps = m.step_slots(&pair).err();
        said.push(("taps", taps.map(|e| e.to_string()), "armed taps"));
        set_taps(m, false, (&[], 0))?;
        set_draft_taps(m, &[1])?;
        let taps = m.step_slots(&pair).err();
        said.push(("draft taps", taps.map(|e| e.to_string()), "armed taps"));
        set_draft_taps(m, &[])?;
        // The model's own rules keep these from the body: a slot's rows start where it stands and end in the context.
        m.select_slot(0)?;
        let at = m.pos();
        let end = u32::try_from(CTX)?;
        let row = |rows, pos0| SlotRange {
            slot: 0,
            rows,
            pos0,
        };
        let (gpu, _, body) = m.body_parts(NAME)?;
        for (what, rows, named) in [
            ("elsewhere", vec![row(0..2, at + 1)], "stand at"),
            (
                "second range",
                vec![row(0..1, at), row(1..2, at + 1)],
                "stand at",
            ),
            ("context", vec![row(0..2, end - 1)], "past the"),
        ] {
            let e = body.plan_slots(gpu.stream(), &mut [], &rows, &[1, 1]).err();
            said.push((what, e.map(|e| e.to_string()), named));
        }
        let unnamed: Vec<String> = said
            .iter()
            .filter(|(_, e, named)| !e.as_deref().is_some_and(|e| e.contains(named)))
            .map(|(what, e, _)| format!("{what}: {}", e.as_deref().unwrap_or("not refused")))
            .collect();
        let mut same = 0usize;
        for (s, (_, fed)) in seqs.iter().enumerate() {
            m.select_slot(s)?;
            m.step(&fed[..1])?;
            let got = read_row(m, health, vocab, "a slot's step after the refusals")?;
            same += usize::from(same_bits(&got, &alone[s][0]));
        }
        check(
            ok,
            &format!("slots_refused_{name}"),
            &format!(
                "{}/{} refused by name{}{}; {same}/{SLOTS} slots step bit for bit as alone after them",
                said.len() - unnamed.len(),
                said.len(),
                if unnamed.is_empty() { "" } else { ", not: " },
                unnamed.join("; ")
            ),
            unnamed.is_empty() && same == SLOTS,
        );
        Ok(())
    }

    /// The captured step from position 0 over `ids`, each position's logits row against the eager walk's.
    fn graph_is_eager(
        m: &mut GlimmerModel,
        (ok, health): (&mut bool, &mut Health),
        name: &str,
        ids: &[u32],
        (vocab, hidden): (usize, usize),
    ) -> Result<(), GateError> {
        let eager = feed(
            m,
            health,
            ids,
            (1, u32::try_from(ids.len())?, &[]),
            Walk::Steps,
            (vocab, hidden),
        )?;
        set_taps(m, false, (&[], 0))?;
        // The seat captures at load, before any token is held: reset first, so the capture meets the same state.
        m.reset()?;
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        let (mut worst, mut same) = (0.0f64, 0usize);
        for (i, &id) in ids.iter().enumerate() {
            m.step(&[id])?;
            let got = read_row(m, health, vocab, "graph logits row")?;
            let want = eager
                .logits
                .get(i)
                .ok_or_else(|| format!("no eager row {i}"))?;
            worst = worst.max(rel(&got, want));
            same += usize::from(got == *want);
        }
        check(
            ok,
            name,
            &format!(
                "{} positions, {same} logits rows bit for bit, worst {worst:.3e} (band {WALK_BAND:.0e}), {nodes} graph nodes",
                ids.len()
            ),
            nodes > 0 && worst < WALK_BAND,
        );
        Ok(())
    }

    /// The variant's cut beside the fixture root ([`MIXED_TAG`]), or a named refusal where it is not there.
    fn mixed_cut() -> Result<PathBuf, GateError> {
        let stem = GGUF_CUT_FILE.trim_end_matches(".gguf");
        let path = Path::new(&refset::fixture::variant_dir(MIXED_TAG)?)
            .join(GGUF_CUT_DIR)
            .join(format!("{stem}-{MIXED_TAG}.gguf"));
        if !path.is_file() {
            return Err(format!(
                "{}: no {MIXED_TAG} variant of the GGUF cut; write it with `just fixture-requant muse-glimmer {MIXED_TAG}` \
                 (tools/ref/fixture-requant.sh, REQUANT_SRC the cut)",
                path.display()
            )
            .into());
        }
        Ok(path)
    }

    /// `W · x` in f64 of the file's matrix `name` with each of `xs`, its rows by `dequant_row`, over the machine's threads.
    fn host_product(
        split: &Split,
        name: &str,
        xs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, GateError> {
        let (_, t) = split.find(name).ok_or_else(|| format!("no {name}"))?;
        let bytes = split.data(name)?;
        let &[k, rows] = t.dims.as_slice() else {
            return Err(format!("{name} is no matrix: {:?}", t.dims).into());
        };
        let (k, rows) = (usize::try_from(k)?, usize::try_from(rows)?);
        if xs.iter().any(|x| x.len() != k) || !bytes.len().is_multiple_of(rows) {
            return Err(format!("{name}: {rows} rows of {k} over {} bytes", bytes.len()).into());
        }
        let (rb, ty) = (bytes.len() / rows, t.ty);
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(32));
        let per = rows.div_ceil(threads);
        let parts: Vec<Result<Vec<f64>, String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = bytes
                .chunks(per * rb)
                .map(|part| {
                    sc.spawn(move || {
                        let mut w = vec![0.0f32; k];
                        let mut out = Vec::with_capacity(part.len() / rb * xs.len());
                        for row in part.chunks_exact(rb) {
                            dequant_row(ty, row, &mut w).map_err(|e| e.to_string())?;
                            out.extend(xs.iter().map(|x| {
                                w.iter()
                                    .zip(x)
                                    .map(|(&a, &b)| f64::from(a) * b)
                                    .sum::<f64>()
                            }));
                        }
                        Ok(out)
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("a reference thread panicked".into()))
                })
                .collect()
        });
        let mut out = vec![Vec::with_capacity(rows); xs.len()];
        for part in parts {
            for row in part?.chunks_exact(xs.len()) {
                for (y, &v) in out.iter_mut().zip(row) {
                    y.push(v);
                }
            }
        }
        Ok(out)
    }

    /// The dense block's rows of the layers `layers` in each walk of `feds` at the positions `at`, against the f64 products of the
    /// file's matrices with the block's own input rows: the worst distance and where, and the rows compared.
    fn blocks_distance(
        split: &Split,
        layers: &[usize],
        feds: &[(&str, &Fed)],
        at: &[usize],
    ) -> Result<((f64, String), usize), GateError> {
        let (mut worst, mut rows) = ((0.0f64, String::new()), 0usize);
        for &l in layers {
            let (mut xs, mut ours, mut named) = (Vec::new(), Vec::new(), Vec::new());
            for (word, fed) in feds {
                for pos in at {
                    let row = |kind| {
                        let name = tap_name(kind, l);
                        let row = fed.taps.get(&name).and_then(|r| r.get(pos));
                        row.ok_or_else(|| format!("{word}: no {name} at position {pos}"))
                    };
                    xs.push(
                        row(TapKind::FfnNorm)?
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect(),
                    );
                    ours.push(row(TapKind::FfnOut)?);
                    named.push(format!("{word} layer {l} position {pos}"));
                }
            }
            let gate = host_product(split, &format!("blk.{l}.ffn_gate.weight"), &xs)?;
            let up = host_product(split, &format!("blk.{l}.ffn_up.weight"), &xs)?;
            let h: Vec<Vec<f64>> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| {
                    let silu = |g: f64| g / (1.0 + (-g).exp());
                    g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect()
                })
                .collect();
            let down = host_product(split, &format!("blk.{l}.ffn_down.weight"), &h)?;
            for ((want, ours), name) in down.iter().zip(&ours).zip(named) {
                let want: Vec<f32> = want.iter().map(|&v| v as f32).collect();
                let d = rel(ours, &want);
                println!("  mixed block {name}: row distance {d:.3e}");
                rows += 1;
                if d >= worst.0 {
                    worst = (d, name);
                }
            }
        }
        Ok((worst, rows))
    }

    /// `mixed_twin_*` (module doc) on a second load of the variant beside `g`, the one on the file's values.
    fn mixed_twin(
        health: &mut Health,
        ok: &mut bool,
        (path, split): (&Path, &Split),
        g: &mut GlimmerModel,
        (vocab, hidden): (usize, usize),
    ) -> Result<(), GateError> {
        /// The prompt of one unit, a multiple of no block or tile, and one under a twin's least rows; steps after each.
        const LONG: usize = 1_333;
        const SHORT: usize = 100;
        const STEPS: usize = 3;
        let file = || Split::open(path).map_err(|e| format!("open {}: {e}", path.display()));
        let header = file()?;
        let served =
            PassShape::served_over(&plan_inputs(&header)?, Some(PassWeights::Fp4), None, None);
        if !bloomery_gpu::NATIVE_FP4 {
            let said = served.err().map(|e| e.to_string()).unwrap_or_default();
            check(
                ok,
                "mixed_twin_refused",
                &format!("a build without the native FP4 product: {said:?}"),
                said.contains("BLOOMERY_PASS_WEIGHTS=fp4")
                    && said.contains("no native FP4 product"),
            );
            return Ok(());
        }
        let shape = PassShape {
            rows: PASS_ROWS_MAX,
            ..served?
        };
        let (mut m, inputs) = load(plan_of(&header, shape)?, header, (shape, CTX))?;
        let layers: Vec<usize> = (0..inputs.model.layers).collect();
        let (held, planned) =
            (m.body(NAME)?.pass()).map_or((0, 0), |p| (p.bytes() as u64, p.planned()));
        check(
            ok,
            "mixed_twin_bytes",
            &format!("the pass holds {held} bytes, planned {planned}"),
            held > 0 && held <= planned,
        );
        let ids = ids_of(nvfp4::SEQS[3].ids);
        let case = |name, prompt: usize| ServedCase {
            name,
            ids: &ids[..prompt + STEPS],
            prompt,
            from: 0,
        };
        let arm = (true, shape.dense);
        let long = case("d", LONG);
        pass_take_arm_sites(&mut m)?;
        let fed = feed_served(&mut m, health, &long, arm, (vocab, hidden))?;
        let (fused, sites) = (pass_take_ffn_fused(&mut m)?, pass_take_arm_sites(&mut m)?);
        let n = layers.len() as u64;
        check(
            ok,
            "mixed_twin_arms",
            &format!("a unit of {LONG} rows: fused launches {fused}/{n}, {sites:?}"),
            fused == n && sites.wide == 5 * n && sites.fp4 == 3 * n && sites.gemv == 0,
        );
        let at = [0, LONG / 2, LONG - 1];
        let (worst, rows) = blocks_distance(split, &layers, &[("twin", &fed)], &at)?;
        check(
            ok,
            "mixed_twin_block_is_dequant",
            &format!(
                "{rows} rows against dequant_row's products, worst {:.3e} at {} (band {TWIN_BAND:.1e})",
                worst.0, worst.1
            ),
            rows == at.len() * layers.len() && worst.0 < TWIN_BAND,
        );
        let join = |m: &mut GlimmerModel, on| -> Result<_, GateError> {
            set_pass_join(m, on)?;
            pass_take_joins(m)?;
            let rows = served_logits(m, &long, vocab)?;
            Ok((rows, pass_take_joins(m)?))
        };
        let ((apart, none), (joined, runs)) = (join(&mut m, false)?, join(&mut m, true)?);
        let same = (apart.iter().zip(&joined))
            .filter(|(a, b)| same_bits(a, b))
            .count();
        check(
            ok,
            "mixed_twin_joined_norm",
            &format!(
                "{same}/{} logits rows bit for bit with the split joins, joined launches {runs}/{}, {none} split",
                apart.len(),
                2 * n - 1
            ),
            same == apart.len() && same == joined.len() && runs == 2 * n - 1 && none == 0,
        );
        let short = case("d", SHORT);
        let walk = |m: &mut GlimmerModel, health: &mut Health, fp4, dense| {
            m.set_mode(StepMode::Eager);
            set_attention_narrow(m, true)?;
            set_rows_exact(m, false)?;
            set_attention_fp4(m, fp4)?;
            set_attention_tiles(m, true)?;
            set_pass_dense(m, dense)?;
            feed(
                m,
                health,
                short.ids,
                (short.prompt, short.from, &layers),
                Walk::Pass,
                (vocab, hidden),
            )
        };
        let on_file = walk(g, health, false, DenseArm::Split)?;
        // The count is of this walk alone: `mixed_twin_joined_norm`'s two long units each ran a fused launch a layer.
        pass_take_ffn_fused(&mut m)?;
        let on_twin = walk(&mut m, health, true, shape.dense)?;
        let fused = pass_take_ffn_fused(&mut m)?;
        let (worst, same, total) = walk_distance(&on_file, &on_twin);
        check(
            ok,
            "mixed_twin_short_is_file",
            &format!(
                "a unit of {SHORT} rows and {STEPS} steps: {same}/{total} tap rows bit for bit, worst {worst:.3e} with the \
                 logits, fused launches {fused}"
            ),
            total > 0 && same == total && worst == 0.0 && fused == 0,
        );
        set_prompt_arms(g, Some(false), Some(false), Some(false))?;
        set_rows_exact(g, true)?;
        let clean = m.poisoned().is_none() && m.body_parts(NAME)?.0.fault()?.is_none();
        check(ok, "mixed_twin_clean", &format!("clean {clean}"), clean);
        drop(m);
        for word in [PassWeights::Fp4Weights, PassWeights::Fp4Rows] {
            let header = file()?;
            let shape =
                PassShape::served_over(&plan_inputs(&header)?, Some(word), Some(LONG), None)?;
            let (mut m, _) = load(plan_of(&header, shape)?, header, (shape, CTX))?;
            let (held, planned) =
                (m.body(NAME)?.pass()).map_or((0, 0), |p| (p.bytes() as u64, p.planned()));
            pass_take_arm_sites(&mut m)?;
            let fed = feed_served(&mut m, health, &long, (false, shape.dense), (vocab, hidden))?;
            let (fused, sites) = (pass_take_ffn_fused(&mut m)?, pass_take_arm_sites(&mut m)?);
            let (worst, rows) = blocks_distance(split, &layers, &[(word.as_str(), &fed)], &at)?;
            check(
                ok,
                "mixed_twin_apart",
                &format!(
                    "{}: {rows} rows against dequant_row's products, worst {:.3e} at {} (above {ROUNDED_LEAST:.1e}, band \
                     {TWIN_BAND:.1e}), fused launches {fused}, {sites:?}, {held} bytes of {planned} planned",
                    word.as_str(),
                    worst.0,
                    worst.1
                ),
                rows == at.len() * layers.len()
                    && worst.0 > ROUNDED_LEAST
                    && worst.0 < TWIN_BAND
                    && fused == 0
                    && sites.wide == 5 * n
                    && sites.fp4 == 0
                    && held <= planned,
            );
        }
        Ok(())
    }

    /// The mixed variant's clauses (module doc, `mixed_*`).
    fn mixed_clauses(health: &mut Health, ok: &mut bool, path: &Path) -> Result<(), GateError> {
        let open = || Split::open(path).map_err(|e| format!("open {}: {e}", path.display()));
        let split = open()?;
        // The file is the variant the clauses are written for: each type at one site of an attention and one of a block.
        let held = |stems: &[&str], ty: GgmlType| {
            (0..GGUF_LAYERS).any(|l| {
                stems.iter().any(|stem| {
                    let found = split.find(&format!("blk.{l}.{stem}.weight"));
                    found.is_some_and(|(_, t)| t.ty == ty)
                })
            })
        };
        let missing: Vec<String> = MIXED_TYPES
            .iter()
            .flat_map(|&ty| {
                [
                    ("attention", ["attn_q", "attn_gate", "attn_output"]),
                    ("block", ["ffn_gate", "ffn_up", "ffn_down"]),
                ]
                .into_iter()
                .filter(move |(_, stems)| !held(stems, ty))
                .map(move |(part, _)| format!("{ty} in the {part}"))
            })
            .collect();
        let of = |name: &str| split.find(name).map(|(_, t)| t.ty);
        let ends = (of("token_embd.weight"), of("output.weight"));
        check(
            ok,
            "mixed_types",
            &format!("absent {missing:?}, embedding and head {ends:?}"),
            missing.is_empty() && ends == (Some(GgmlType::BF16), Some(GgmlType::IQ3_S)),
        );
        let (mut g, inputs) = open_gguf(path)?;
        let (vocab, hidden) = (inputs.spec.vocab as usize, inputs.spec.hidden as usize);
        println!(
            "{NAME}: {} loaded, resident {} bytes, attention projections {}, gemv arm held {}",
            path.display(),
            g.resident_bytes(),
            attention_types(&inputs),
            attention_narrow_held(&g)?
        );
        set_prompt_arms(&mut g, Some(false), Some(false), Some(false))?;
        let layers: Vec<usize> = (0..GGUF_LAYERS).collect();
        let ids = ids_of(nvfp4::SEQS[0].ids);
        let walks = gguf_walks(
            &mut g,
            (&layers, vocab, hidden),
            health,
            ok,
            GgufCase {
                route: "mixed",
                name: nvfp4::SEQS[0].name,
                ids: &ids,
                first: 0,
                oracle: None,
                narrow_band: MIXED_BAND,
            },
        )?;
        // The dense block of every layer from its own input rows: the first, a middle and the last position of the steps (the
        // one-expert gemvs) and of the wide pass (the grouped GEMM).
        let at = [0, ids.len() / 2, ids.len() - 1];
        let feds = [("steps", &walks[0]), ("pass_wide", &walks[3])];
        let (worst, rows) = blocks_distance(&split, &layers, &feds, &at)?;
        check(
            ok,
            "mixed_block_is_dequant",
            &format!(
                "{rows} rows against dequant_row's products, worst {:.3e} at {} (band {MIXED_BAND:.1e})",
                worst.0, worst.1
            ),
            rows == 2 * at.len() * layers.len() && worst.0 < MIXED_BAND,
        );
        mixed_twin(health, ok, (path, &split), &mut g, (vocab, hidden))?;
        graph_is_eager(
            &mut g,
            (ok, health),
            "mixed_graph_is_eager",
            &ids,
            (vocab, hidden),
        )?;
        let clean = g.poisoned().is_none() && g.body_parts(NAME)?.0.fault()?.is_none();
        drop(g);
        // The same file with its first layers on the host's kernels, which share no code with the card's: the rows that enter the
        // card's layer and the ones it leaves.
        let tail = open()?.tail(MIXED_HOST as u64)?;
        let inputs = plan_of(&tail, PassShape::SPLIT)?;
        let (mut m, _) = load_behind(
            inputs,
            tail,
            Some(HostHead::open(open()?, MIXED_HOST)?),
            (PassShape::SPLIT, CTX),
        )?;
        m.set_mode(StepMode::Eager);
        m.reset()?;
        set_taps(&mut m, true, (&[], 0))?;
        take_taps(&mut m)?;
        for &id in &ids {
            m.step(&[id])?;
        }
        let split_rows = rows_of(&take_taps(&mut m)?, hidden);
        set_taps(&mut m, false, (&[], 0))?;
        let (mut worst, mut rows) = ((0.0f64, 0usize, 0usize), 0usize);
        for (theirs, enters) in [
            (tap_name(TapKind::EmbdNorm, 0), MIXED_HOST - 1),
            (tap_name(TapKind::LOut, 0), GGUF_LAYERS - 1),
        ] {
            let ours = walks[0].taps.get(&tap_name(TapKind::LOut, enters));
            let (Some(ours), Some(theirs)) = (ours, split_rows.get(&theirs)) else {
                return Err(format!("no rows of layer {enters}'s output on both loads").into());
            };
            for (pos, row) in theirs {
                let d = ours.get(pos).map_or(f64::INFINITY, |o| rel(o, row));
                rows += 1;
                if d >= worst.0 {
                    worst = (d, enters, *pos);
                }
            }
        }
        let clean = clean && m.poisoned().is_none() && m.body_parts(NAME)?.0.fault()?.is_none();
        check(
            ok,
            "mixed_host_layers",
            &format!(
                "{rows} rows with {MIXED_HOST} layers on the host, worst {:.3e} at l_out-{} position {} (band \
                 {MIXED_HOST_BAND:.1e}), no load poisoned or faulted {clean}",
                worst.0, worst.1, worst.2
            ),
            rows == 2 * ids.len() && worst.0 < MIXED_HOST_BAND && clean,
        );
        Ok(())
    }

    /// Clause `slots_saved_on_a_lane_<load>` (the module doc), on the slot whose prompt is past its ring's rows.
    fn slots_saved_on_a_lane(
        ok: &mut bool,
        (m, health): (&mut GlimmerModel, &mut Health),
        name: &str,
        (ids, fed): &SlotSeq,
        (inputs, vocab): (&PlanInputs, usize),
    ) -> Result<(), GateError> {
        let mut steps = |m: &mut GlimmerModel| -> Result<Vec<Vec<f32>>, GateError> {
            let mut rows = Vec::with_capacity(fed.len());
            for &id in fed {
                m.step(&[id])?;
                rows.push(read_row(m, health, vocab, "a step beside a saved state")?);
            }
            Ok(rows)
        };
        m.select_slot(1)?;
        m.reset()?;
        prompt(m, ids)?;
        seq_prompt_end(m)?;
        let pos = m.pos();
        let bytes = seq_save_bytes(m, None)?;
        let (want, _) = seq_save(m, None)?;
        let lane = seq_lane(m, 2 * bytes, None)?;
        let ((got, _), copy) = seq_save_async(m, &lane, None)?.map_err(GateError::from)?;
        let front = copy.front().ok_or("a copy with no front")?.clone();
        front.wait()?;
        let live = steps(m)?;
        let cost = copy.land()?;
        let apart = got.first_apart(&want)?;
        let written = seq_bytes(inputs, CTX, (pos - front.keeps()) as usize);
        m.select_slot(0)?;
        m.reset()?;
        seq_resume(m, &got)?;
        let back = steps(m)?;
        let same = live.iter().zip(&back).filter(|(a, b)| same_bits(a, b));
        let same = same.count();
        check(
            ok,
            &format!("slots_saved_on_a_lane_{name}"),
            &format!(
                "{pos} positions, {} bytes in {:.3} ms under {} steps, the first layer apart from the waited save {apart:?}; \
                 the front keeps {} positions and fills {} bytes (derived {written}); {same} steps bit for bit from the state",
                cost.bytes,
                cost.copy_ms,
                fed.len(),
                front.keeps(),
                front.bytes()
            ),
            apart.is_none()
                && cost.bytes == bytes
                && front.keeps() < pos
                && front.bytes() == written
                && same == fed.len(),
        );
        Ok(())
    }

    /// Clause `slots_marked_beside_a_state_<load>` (the module doc).
    fn slots_marked_beside_a_state(
        ok: &mut bool,
        m: &mut GlimmerModel,
        name: &str,
        seqs: &[SlotSeq],
    ) -> Result<(), GateError> {
        /// What a pool's extents are whole numbers of.
        const GRAIN: u64 = 2 << 20;
        let past = 1;
        m.select_slot(past)?;
        m.reset()?;
        prompt(m, &seqs[past].0)?;
        // One grain for the last in part, one for the planes' cache lines.
        let asked = (seq_save_bytes(m, None)? / GRAIN + 2) * GRAIN;
        let lane = seq_lane(m, asked, None)?;
        for (slot, (ids, _)) in seqs.iter().enumerate() {
            m.select_slot(slot)?;
            m.reset()?;
            prompt(m, ids)?;
            seq_prompt_end(m)?;
            seq_mark(m, Some(&lane))?;
        }
        let pool = lane.staging().stats();
        let left = pool.held - pool.lent;
        m.select_slot(past)?;
        let short = match seq_save_async(m, &lane, None)? {
            Ok((_, copy)) => {
                copy.land()?;
                None
            }
            Err(short) => Some(short.to_string()),
        };
        check(
            ok,
            &format!("slots_marked_beside_a_state_{name}"),
            &format!(
                "{} slots' marks hold {} bytes of a lane of {}, {left} left of the {asked} asked for; the state's save: {}",
                seqs.len(),
                pool.lent,
                pool.held,
                short.as_deref().unwrap_or("on the lane")
            ),
            seqs.len() == m.slots() && pool.lent > 0 && left == asked && short.is_none(),
        );
        Ok(())
    }

    /// The clauses of a pass of several slots, on loads of their own: the folder's cut, then the GGUF cut with its
    /// full-attention layer's keys and values quantized, then the GGUF cut behind a host layer.
    fn slots_clauses(
        ok: &mut bool,
        health: &mut Health,
        (folder_path, cut): (&Path, &Path),
        vocab: usize,
    ) -> Result<(), GateError> {
        let seqs = slot_seqs(&ids_of(nvfp4::SEQS[3].ids));
        let split_of = || Split::open(cut).map_err(|e| format!("open {}: {e}", cut.display()));
        for name in ["folder", "gguf"] {
            let (mut m, inputs) = if name == "folder" {
                let opened = bloomery_gpu_gates::model_file::open_folder(folder_path)?;
                let inputs = plan_of(&opened.header, PassShape::SPLIT)?;
                let file = Folder::new(opened.header, opened.source);
                load_slots(inputs, file, KvPair::F16, None)?
            } else {
                let split = split_of()?;
                let inputs = plan_of(&split, PassShape::SPLIT)?;
                load_slots(inputs, split, SLOTS_KV, None)?
            };
            let bare = m.step_slots(&[(0, &[1]), (1, &[1])]).err();
            attach_pass_shaped(&mut m, &inputs, PassShape::SPLIT)?;
            println!(
                "{NAME}: the {name} cut with {SLOTS} slots, resident {} bytes, the words of their pass {}, full-attention keys and \
                 values {}",
                m.resident_bytes(),
                m.body(NAME)?.pass().map_or(0, |p| p.slot_words_bytes()),
                m.body(NAME)?.full_kv()
            );
            let by_row = inputs
                .model
                .tensors
                .iter()
                .any(|t| matches!(t.ty, GgmlType::Q4_K | GgmlType::Q6_K));
            let dims = (vocab, inputs.model.layers, by_row);
            // The five projections of a pass of several served rows run the W4A16 arm on both loads: the folder's NVFP4 sites and
            // the file's Q4_K ones.
            let w4a16 = 5 * inputs.model.layers as u64;
            set_slots_exact(&mut m, true)?;
            let exact = format!("{name}_exact");
            slots_arm(
                ok,
                (&mut m, &mut *health),
                &exact,
                &seqs,
                (WALK_BAND, 0),
                dims,
            )?;
            let bare = bare.map(|e| e.to_string());
            slots_refused(ok, (&mut m, &mut *health), name, &seqs, bare, vocab)?;
            // As the seat serves it: the pass's levers unset, the rows on the served arms.
            set_prompt_arms(&mut m, None, None, None)?;
            set_slots_exact(&mut m, false)?;
            let served = format!("{name}_served");
            slots_arm(
                ok,
                (&mut m, &mut *health),
                &served,
                &seqs,
                (SERVED_BAND, w4a16),
                dims,
            )?;
            slots_saved_on_a_lane(ok, (&mut m, &mut *health), name, &seqs[1], (&inputs, vocab))?;
            slots_marked_beside_a_state(ok, &mut m, name, &seqs)?;
            let poisoned = m.poisoned();
            let fault = m.body_parts(NAME)?.0.fault()?;
            check(
                ok,
                &format!("slots_fault_clean_{name}"),
                &format!("poisoned {poisoned:?}, fault word {fault:?}"),
                poisoned.is_none() && fault.is_none(),
            );
        }
        let tail = split_of()?.tail(1).map_err(|e| e.to_string())?;
        let inputs = plan_of(&tail, PassShape::SPLIT)?;
        let head = HostHead::open(split_of()?, 1)?;
        let (mut m, _) = load_slots(inputs, tail, KvPair::F16, Some(head))?;
        let said = m
            .step_slots(&[(0, &[1]), (1, &[1])])
            .err()
            .map_or_else(|| "not refused".to_owned(), |e| e.to_string());
        check(
            ok,
            "slots_host_refused",
            &said,
            said.contains("1 layers on the host"),
        );
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let folder_path = match std::env::args().nth(1) {
            Some(p) => PathBuf::from(p),
            None => {
                let shard = refset::fixture::first_shard(nvfp4::PROFILE)?;
                Path::new(&shard)
                    .parent()
                    .ok_or_else(|| format!("{shard}: no folder"))?
                    .to_path_buf()
            }
        };
        // The other two files the run reads, named before the first load where one is not there.
        let (cut, mixed) = (gguf_cut()?, mixed_cut()?);
        let (mut m, inputs) = open(&folder_path, PassShape::SPLIT)?;
        let hidden = inputs.spec.hidden as usize;
        let vocab = inputs.spec.vocab as usize;
        let layers: Vec<usize> = (0..4).collect();
        let quad_layers = nvfp4_layers(&inputs, &["attn_q", "attn_gate", "attn_k", "attn_v"]);
        let w4a16_layers = nvfp4_layers(
            &inputs,
            &["attn_q", "attn_gate", "attn_k", "attn_v", "attn_output"],
        );
        let mut ok = true;
        let mut health = Health::default();
        println!(
            "{NAME}: {} loaded, resident {} bytes, ctx {CTX}, pass rows {}",
            folder_path.display(),
            m.resident_bytes(),
            m.body(NAME)?.pass().map_or(0, |p| p.rows())
        );
        println!(
            "{NAME}: attention projections {}, gemv arm held {}",
            attention_types(&inputs),
            attention_narrow_held(&m)?
        );
        let arms = set_prompt_arms(&mut m, None, None, None)?;
        let served = PassShape::served(&inputs, None, None)?;
        let native = bloomery_gpu::NATIVE_FP4;
        // The joined launch and the fused one are the unset word on a card that is not an integrated one.
        let integrated = bloomery_gpu::device_integrated(m.gpu().context().ordinal())?;
        let fused_served = native && !integrated;
        check(
            &mut ok,
            "unset_arms",
            &format!(
                "{arms:?}, {served:?}, the native FP4 product in the build {native}, an integrated card {integrated}"
            ),
            arms.fp4 == native
                && arms.fp4_fallback.is_none() == native
                && arms.tiles
                && arms.tiles_fallback.is_none()
                && arms.join == fused_served
                && arms.join_fallback.is_none() == fused_served
                && served
                    == if fused_served {
                        PassShape {
                            rows: PASS_ROWS_MAX,
                            dense: DenseArm::Fused(BlockOrder::Rows),
                            ..PassShape::SPLIT
                        }
                    } else {
                        PassShape::SPLIT
                    },
        );
        set_prompt_arms(&mut m, Some(false), Some(false), Some(false))?;
        for set in FX_SETS.iter().filter(|s| s.ends_with("_w4a16")) {
            let Some((_, seq, _)) = nvfp4::parse(set) else {
                return Err(format!("{set}: not a set of the family").into());
            };
            let man = RefManifest::open(&data_dir().join(set), &FX)?;
            let ids = ids_of(seq.ids);
            if ids.len() != seq.tokens {
                return Err(
                    format!("{set}: {} ids, the sequence has {}", ids.len(), seq.tokens).into(),
                );
            }
            // Five walks: `steps` (the one-row attention projections on the gemv), `steps_wide` (the same steps on the wide arm),
            // `pass_seat` (the prompt as units, a unit of up to a verify's rows on the gemv, then the tail by steps on the gemv:
            // the mix the seat serves), `pass_wide` (the same pass with every unit and the tail on the wide arm: the wide arm's
            // walk end to end, the exact twin of `steps_wide`) and `rows` (the prompt as passes of a verify's rows, every unit
            // on the gemv, then the tail by steps on the gemv). The walks that run the gemv are held to the oracle within the
            // narrow bands (`pass_seat` is the same noise as `steps` from the pass's last row on, which the narrow bands'
            // derivation covers), the two wide-arm walks within the original ones, `pass_wide` to `steps_wide` bit for bit,
            // `steps` to `steps_wide` within NARROW_BAND, `rows` to `steps` bit for bit.
            // A sixth, `rows_served`: `rows` as served (`set_rows_exact` off), held to the oracle by its own bands and to the
            // steps ([`served_clause`]). A seventh, `pass_served`: `pass_seat` as served, the prompt a user's request runs: its
            // units past a verify's rows take the native FP4 products at every site (`BLOOMERY_PROJ_ACT=fp4`), its units of
            // [`TILE_ROWS`] the tensor-core attention (`BLOOMERY_PASS_ATTN=tiles`), as a load serves them. An eighth,
            // `pass_served_q8`: the same under both levers' other word, the integer product and the attention a row at a time.
            // The last two, `pass_served_fused` and `pass_served_fused_tiles`: `pass_served` with the dense block's gate, up and
            // SwiGLU in one launch (`BLOOMERY_PASS_MLP`), its blocks in either order; the first is what a load runs, in wider units
            // ([`wide_units`]) and with its joins fused ([`joined_norms`]), both bit for bit this walk.
            let mut walks = Vec::new();
            let mut arms = Vec::new();
            let mut unit_arms = Vec::new();
            let mut ffn_runs = Vec::new();
            let mut fused_runs = Vec::new();
            let fused_on = |order| {
                if bloomery_gpu::NATIVE_FP4 {
                    DenseArm::Fused(order)
                } else {
                    DenseArm::Split
                }
            };
            let split = DenseArm::Split;
            let mut served_wide = false;
            for (walk, narrow, exact, fp4, dense) in [
                (Walk::Steps, true, true, false, split),
                (Walk::Steps, false, true, false, split),
                (Walk::Pass, true, true, false, split),
                (Walk::Pass, false, true, false, split),
                (Walk::Rows, true, true, false, split),
                (Walk::Rows, true, false, false, split),
                (Walk::Pass, true, false, true, split),
                (Walk::Pass, true, false, false, split),
                (Walk::Pass, true, false, true, fused_on(BlockOrder::Rows)),
                (Walk::Pass, true, false, true, fused_on(BlockOrder::Tiles)),
            ] {
                m.set_mode(StepMode::Eager);
                set_attention_narrow(&mut m, narrow)?;
                set_rows_exact(&mut m, exact)?;
                // A build without the product holds no FP4 rows and refuses them: the walk is then the q8 one, and the arms
                // clause below asks for no FP4 launch there and for every one elsewhere.
                set_attention_fp4(&mut m, fp4 && bloomery_gpu::NATIVE_FP4)?;
                set_attention_tiles(&mut m, fp4)?;
                set_pass_dense(&mut m, dense)?;
                pass_take_ffn_fused(&mut m)?;
                attention_take_arm_sites(&mut m)?;
                pass_take_arm_sites(&mut m)?;
                pass_take_ffn_w4a16(&mut m)?;
                let fed = feed(
                    &mut m,
                    &mut health,
                    &ids,
                    (seq.prompt, seq.tap_from as u32, &layers),
                    walk,
                    (vocab, hidden),
                )?;
                arms.push(attention_take_arm_sites(&mut m)?);
                unit_arms.push(pass_take_arm_sites(&mut m)?);
                ffn_runs.push(pass_take_ffn_w4a16(&mut m)?);
                fused_runs.push(pass_take_ffn_fused(&mut m)?);
                let at = walks.len();
                let (tap_band, logits_band) = match (narrow, exact) {
                    (_, false) => (SERVED_TAP_BAND, SERVED_LOGITS_BAND),
                    (true, true) => (TAP_BAND_NARROW, LOGITS_BAND_NARROW),
                    (false, true) => (TAP_BAND, LOGITS_BAND),
                };
                if !exact {
                    served_wide = rows_wide(&m, VERIFY_ROWS)? && seq.prompt > 1;
                }
                let word = match (walk, narrow, exact) {
                    (Walk::Rows, _, false) => "rows_served",
                    (Walk::Pass, _, false) if at == 8 => "pass_served_fused",
                    (Walk::Pass, _, false) if at == 9 => "pass_served_fused_tiles",
                    (Walk::Pass, _, false) if fp4 => "pass_served",
                    (Walk::Pass, _, false) => "pass_served_q8",
                    (Walk::Steps, true, _) => "steps",
                    (Walk::Steps, false, _) => "steps_wide",
                    (Walk::Pass, true, _) => "pass_seat",
                    (Walk::Pass, false, _) => "pass_wide",
                    (Walk::Rows, true, _) => "rows",
                    (Walk::Rows, false, _) => "rows_wide",
                };
                let worst = tap_distances(&fed.taps, &man, &|pos| seq.tap_row(pos), hidden, true)?;
                let (name, (dist, pos)) = worst
                    .iter()
                    .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
                    .map(|(n, d)| (n.clone(), *d))
                    .ok_or("no tap kept")?;
                for (n, (d, p)) in &worst {
                    println!(
                        "  {} {word} {n}: worst row distance {d:.3e} at position {p}",
                        seq.name
                    );
                }
                check(
                    &mut ok,
                    &format!("taps_{}_{word}", seq.name),
                    &format!(
                        "{} taps, worst {name} {dist:.3e} at position {pos} (band {tap_band:.1e})",
                        worst.len()
                    ),
                    dist < tap_band,
                );
                let l = logits_distance(&fed, &man, seq, vocab)?;
                check(
                    &mut ok,
                    &format!("logits_{}_{word}", seq.name),
                    &format!(
                        "{} rows, worst {:.3e} at position {} (band {logits_band:.1e}), argmax agrees {}/{}, {} rows with an \
                         oracle margin past {ARGMAX_MARGIN}: argmax agrees {}, worst max-abs {:.3e}",
                        l.rows,
                        l.worst,
                        l.at,
                        l.agree,
                        l.rows,
                        l.decided,
                        l.decided_agree,
                        l.decided_maxabs
                    ),
                    l.worst < logits_band
                        && l.decided_agree == l.decided
                        && (!exact || 2.0 * l.decided_maxabs < ARGMAX_MARGIN),
                );
                if walk == Walk::Steps && narrow {
                    let (jd, at) = join_distance(&mut m, &inputs, &fed, &layers, hidden)?;
                    check(
                        &mut ok,
                        &format!("join_{}", seq.name),
                        &format!("worst {jd:.3e} ({at}) (band {JOIN_BAND:.0e})"),
                        jd < JOIN_BAND,
                    );
                }
                walks.push(fed);
            }
            set_attention_narrow(&mut m, true)?;
            set_rows_exact(&mut m, true)?;
            set_attention_fp4(&mut m, false)?;
            // The tensor-core attention alone: `pass_wide`'s walk with that one switch on, held to `steps_wide`.
            let layer_count = inputs.model.layers;
            let unit = m.body(NAME)?.pass().map_or(0, |p| p.rows());
            if unit == 0 {
                return Err("no prompt pass on the load".into());
            }
            let want_tiles = tile_launches(seq.prompt, unit, layer_count);
            m.set_mode(StepMode::Eager);
            set_attention_narrow(&mut m, false)?;
            set_attention_tiles(&mut m, true)?;
            pass_take_arm_sites(&mut m)?;
            let tiles = feed(
                &mut m,
                &mut health,
                &ids,
                (seq.prompt, seq.tap_from as u32, &layers),
                Walk::Pass,
                (vocab, hidden),
            )?;
            let ran = pass_take_arm_sites(&mut m)?.tiles;
            set_attention_tiles(&mut m, false)?;
            set_attention_narrow(&mut m, true)?;
            tiles_clause(
                &mut ok,
                &format!("tiles_is_steps_{}", seq.name),
                (&walks[1], &tiles),
                (ran, want_tiles),
            );
            drop(tiles);
            let (on, off, seat, twin, verify) = (arms[0], arms[1], arms[2], arms[3], arms[4]);
            let tail = ids.len() - seq.prompt;
            // The quad launch reads q, the output gate, k and v of a layer whose four are NVFP4 in one launch a one-row
            // step: `quad_layers` of them a step, the steps of each walk as many as its walk makes (every id of `steps`,
            // the tail of `pass_seat` and of `rows`), none on the wide arm.
            let (steps_quad, seat_quad) = (
                (ids.len() * quad_layers) as u64,
                (tail * quad_layers) as u64,
            );
            check(
                &mut ok,
                &format!("arm_sites_{}", seq.name),
                &format!(
                    "steps {} gemv {} wide {}/{steps_quad} quad, steps_wide {} gemv {} wide {} quad, pass_seat {} gemv {} wide \
                     {}/{seat_quad} quad ({tail} tail steps), pass_wide {} gemv {} wide {} quad, rows {} gemv {} wide \
                     {}/{seat_quad} quad ({quad_layers} quad layers)",
                    on.gemv,
                    on.wide,
                    on.quad,
                    off.gemv,
                    off.wide,
                    off.quad,
                    seat.gemv,
                    seat.wide,
                    seat.quad,
                    twin.gemv,
                    twin.wide,
                    twin.quad,
                    verify.gemv,
                    verify.wide,
                    verify.quad,
                ),
                on.gemv > 0
                    && on.wide == 0
                    && off.gemv == 0
                    && off.wide > 0
                    && seat.wide == 0
                    && (seat.gemv > 0) == (tail > 0)
                    && twin.gemv == 0
                    && verify.wide == 0
                    && (verify.gemv > 0) == (tail > 0)
                    && quad_layers > 0
                    && on.quad == steps_quad
                    && seat.quad == seat_quad
                    && verify.quad == seat_quad
                    && off.quad == 0
                    && twin.quad == 0,
            );
            // The quad launch at the gemv's columns is the gemv's bit for bit, so no distance sees it skipped: the `rows`
            // walk's prompt passes of a verify's rows (on the pass's scratch) are counted instead, one quad launch for each
            // eight of a unit's rows and quad layer, none on the wide arm. The `rows_served` walk's units of two rows or more
            // take the served W4A16 arm at each layer whose five projections are NVFP4 (`Scratch::set_served`: five projections a layer, the quad
            // none), a one-row unit the quad; the arm moves the rows within the served bands, so only this count sees it
            // skipped. The same walk's units of two rows or more run the dense block's W4A16 arm at every layer where every
            // layer's three dense sites are NVFP4 at whole 128-value widths (`pass_take_ffn_w4a16`), the `rows` walk never.
            let units = seq.prompt.div_ceil(VERIFY_ROWS);
            let units_quad =
                (seq.prompt.div_ceil(bloomery_gpu::site::BY_NAME_COLS) * quad_layers) as u64;
            let one_row = usize::from(seq.prompt % VERIFY_ROWS == 1);
            let served_quad = (one_row * quad_layers) as u64;
            let served_w4a16 = (5 * (units - one_row) * w4a16_layers) as u64;
            let (rows_pass, served_pass) = (unit_arms[4], unit_arms[5]);
            let served_ffn = if ffn_w4a16(&inputs) {
                ((units - one_row) * inputs.model.layers) as u64
            } else {
                0
            };
            let (rows_ffn, served_ffn_runs) = (ffn_runs[4], ffn_runs[5]);
            check(
                &mut ok,
                &format!("rows_quad_{}", seq.name),
                &format!(
                    "rows {} gemv {} wide {}/{units_quad} quad {} w4a16, rows_served {} gemv {} wide {}/{served_quad} quad \
                     {}/{served_w4a16} w4a16, dense W4A16 rows {rows_ffn} rows_served {served_ffn_runs}/{served_ffn} \
                     ({units} prompt units of up to {VERIFY_ROWS} rows, {w4a16_layers} W4A16 attention layers)",
                    rows_pass.gemv,
                    rows_pass.wide,
                    rows_pass.quad,
                    rows_pass.w4a16,
                    served_pass.gemv,
                    served_pass.wide,
                    served_pass.quad,
                    served_pass.w4a16,
                ),
                units_quad > 0
                    && w4a16_layers > 0
                    && rows_pass.wide == 0
                    && served_pass.wide == 0
                    && rows_pass.quad == units_quad
                    && rows_pass.w4a16 == 0
                    && served_pass.quad == served_quad
                    && served_pass.w4a16 == served_w4a16
                    && rows_ffn == 0
                    && served_ffn_runs == served_ffn,
            );
            let (steps, wide, pass) = (&walks[0], &walks[1], &walks[3]);
            let (worst, same, total) = walk_distance(wide, pass);
            check(
                &mut ok,
                &format!("pass_is_steps_{}", seq.name),
                &format!(
                    "{same}/{total} tap rows bit for bit, worst distance {worst:.3e} (band {WALK_BAND:.0e})"
                ),
                total > 0 && wide.taps.len() == pass.taps.len() && worst < WALK_BAND,
            );
            let held = attention_narrow_held(&m)?;
            let (worst, same, total) = walk_distance(steps, wide);
            let by_tap = tap_walk(steps, wide);
            let unmoved = unmoved_after_first_site(&by_tap);
            for (n, t) in &by_tap {
                println!(
                    "  {} narrow_vs_wide {n}: worst row distance {:.3e}, at the first position {:.3e}, {}/{} rows bit for bit",
                    seq.name, t.worst, t.first, t.same, t.rows
                );
            }
            check(
                &mut ok,
                &format!("narrow_is_wide_{}", seq.name),
                &format!(
                    "{same}/{total} tap rows bit for bit, {unmoved} of them past the first attention site, worst distance \
                     {worst:.3e} (band {NARROW_BAND:.1e}), gemv arm held {held}"
                ),
                held && total > 0
                    && steps.taps.len() == wide.taps.len()
                    && unmoved == 0
                    && worst > 0.0
                    && worst < NARROW_BAND,
            );
            let rows = &walks[4];
            let (worst, same, total) = walk_distance(steps, rows);
            check(
                &mut ok,
                &format!("rows_are_steps_{}", seq.name),
                &format!(
                    "{same}/{total} tap rows bit for bit, worst distance {worst:.3e} with the logits (band \
                     {WALK_BAND:.0e})"
                ),
                total > 0
                    && steps.taps.len() == rows.taps.len()
                    && same == total
                    && worst < WALK_BAND,
            );
            served_clause(
                &mut ok,
                &format!("served_rows_are_steps_{}", seq.name),
                (steps, &walks[5]),
                served_wide,
            );
            served_clause(
                &mut ok,
                &format!("served_pass_is_steps_{}", seq.name),
                (steps, &walks[6]),
                served_wide,
            );
            served_clause(
                &mut ok,
                &format!("served_pass_q8_is_steps_{}", seq.name),
                (steps, &walks[7]),
                served_wide,
            );
            served_clause(
                &mut ok,
                &format!("served_pass_fused_is_steps_{}", seq.name),
                (steps, &walks[8]),
                served_wide,
            );
            fused_clause(
                &mut ok,
                seq.name,
                (&walks[6], &walks[8], &walks[9]),
                &fused_runs,
                dense_units(seq.prompt, unit) * layer_count as u64,
            );
            // The served passes' arm, counted at enqueue: no distance tells the FP4 product from the integer one. A unit past a
            // verify's rows runs five wide projections a layer: under `fp4` every one on the FP4 product where the build has it,
            // under `q8` none. The tensor-core attention: every unit of [`TILE_ROWS`] at every layer under `tiles`, none under
            // `rows`.
            let past = seq.prompt > VERIFY_ROWS;
            for (word, pass, fp4, want) in [
                (
                    "pass_served",
                    unit_arms[6],
                    bloomery_gpu::NATIVE_FP4,
                    want_tiles,
                ),
                ("pass_served_q8", unit_arms[7], false, 0),
            ] {
                check(
                    &mut ok,
                    &format!("{word}_arms_{}", seq.name),
                    &format!(
                        "{} prompt rows: {} wide projections, {} on the FP4 product, {}/{want} tensor-core attention launches \
                         over {layer_count} layers",
                        seq.prompt, pass.wide, pass.fp4, pass.tiles
                    ),
                    (pass.wide >= (5 * layer_count) as u64) == past
                        && pass.fp4 == if fp4 { pass.wide } else { 0 }
                        && pass.tiles == want,
                );
            }
        }
        // The wrap clause: ids past the ring's physical rows, the pass against the steps at the last row. It compares the two
        // walks: the oracle's rows end at position 2,207, inside the ring's 2,560.
        let wrap_ids: Vec<u32> = {
            let base = ids_of(nvfp4::SEQS[3].ids);
            base.iter().copied().cycle().take(WRAP_IDS).collect()
        };
        {
            let ids = &wrap_ids;
            let prompt_len = WRAP_IDS - 8;
            let from = (WRAP_IDS - 1) as u32;
            set_attention_narrow(&mut m, false)?;
            let steps = feed(
                &mut m,
                &mut health,
                ids,
                (prompt_len, from, &[]),
                Walk::Steps,
                (vocab, hidden),
            )?;
            let pass = feed(
                &mut m,
                &mut health,
                ids,
                (prompt_len, from, &[]),
                Walk::Pass,
                (vocab, hidden),
            )?;
            // The same ids with the tensor-core attention: its windows cross the ring's end.
            let unit = m.body(NAME)?.pass().map_or(1, |p| p.rows());
            set_attention_tiles(&mut m, true)?;
            pass_take_arm_sites(&mut m)?;
            let tiles = feed(
                &mut m,
                &mut health,
                ids,
                (prompt_len, from, &[]),
                Walk::Pass,
                (vocab, hidden),
            )?;
            let ran = pass_take_arm_sites(&mut m)?.tiles;
            set_attention_tiles(&mut m, false)?;
            set_attention_narrow(&mut m, true)?;
            tiles_clause(
                &mut ok,
                "wrap_tiles_is_steps",
                (&steps, &tiles),
                (ran, tile_launches(prompt_len, unit, inputs.model.layers)),
            );
            let (worst, same, total) = walk_distance(&steps, &pass);
            check(
                &mut ok,
                "wrap_pass_is_steps",
                &format!(
                    "{WRAP_IDS} ids, walks only, {same}/{total} tap rows bit for bit, {} logits rows, worst {worst:.3e} (band {WALK_BAND:.0e})",
                    steps.logits.len()
                ),
                total > 0 && steps.taps.len() == pass.taps.len() && worst < WALK_BAND,
            );
        }
        // The unit-width clause: set a's few ids, set d's (a unit of 2,048 rows, then its tail) and the wrap ids, whose second
        // wide unit appends past the ring's end.
        {
            let (a, d) = (&nvfp4::SEQS[0], &nvfp4::SEQS[3]);
            let (a_ids, d_ids) = (ids_of(a.ids), ids_of(d.ids));
            let cases = [
                (a.name, &a_ids, a.prompt, a.tap_from),
                (d.name, &d_ids, d.prompt, d.tap_from),
                ("wrap", &wrap_ids, WRAP_IDS - 8, WRAP_IDS - 500),
            ]
            .map(|(name, ids, prompt, from)| ServedCase {
                name,
                ids,
                prompt,
                from: from as u32,
            });
            joined_norms(&mut ok, &mut m, &cases, (vocab, inputs.model.layers))?;
            wide_units(
                &mut ok,
                &mut health,
                &folder_path,
                &mut m,
                &cases,
                (vocab, hidden),
            )?;
        }
        // The rollback clause.
        {
            let (pass, detail) = rollback_reach(&mut m, &mut health, &wrap_ids, vocab)?;
            check(&mut ok, "rollback_reach", &detail, pass);
        }
        // The captured step: the seat and the timed row replay a graph of the chain, which the tapped eager walks above never
        // run. Capture it with the taps off, step set a's ids from position 0, and hold each position's logits row to the eager
        // walk's at the same position.
        {
            graph_is_eager(
                &mut m,
                (&mut ok, &mut health),
                "graph_is_eager",
                &ids_of(nvfp4::SEQS[0].ids),
                (vocab, hidden),
            )?;
            // The same graph's launches: what a one-row step runs as one launch and on its narrow entries, the counts the
            // description's tensor types give (`step_launches`), and no launch of the entries they replace.
            let list = m.step_graph_nodes()?;
            let census = bloomery_gpu::variant_census(&list);
            let want = step_launches(&inputs);
            let got = |entry: &str| {
                list.iter()
                    .filter_map(|n| n.kernel.as_ref())
                    .filter(|k| k.name == entry)
                    .count()
            };
            let listed: Vec<String> = want
                .iter()
                .map(|(entry, n)| format!("{entry} {}/{n}", got(entry)))
                .collect();
            let wide = ["rms_norm", "gated_join", "nvfp4_gemv", "swiglu"]
                .iter()
                .map(|e| (*e, got(e)))
                .collect::<Vec<_>>();
            check(
                &mut ok,
                "graph_census",
                &format!(
                    "{} (got/want), the entries they replace {} (want 0 each), variants {census}",
                    listed.join(" "),
                    wide.iter()
                        .map(|(e, n)| format!("{e} {n}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
                want.iter().all(|(entry, n)| got(entry) == *n) && wide.iter().all(|(_, n)| *n == 0),
            );
        }
        // Refusals.
        {
            m.reset()?;
            let past = vocab as u32;
            let e = prompt(&mut m, &[1, 2, past]).err().map(|e| e.to_string());
            let named = e
                .as_deref()
                .is_some_and(|s| s.contains("past vocabulary") && s.contains("no unit ran"));
            let e = prompt_steps(&mut m, &[1, 2, past])
                .err()
                .map(|e| e.to_string());
            let steps_named = e
                .as_deref()
                .is_some_and(|s| s.contains("past vocabulary") && s.contains("no step ran"));
            let unmoved = m.pos() == 0;
            let empty = prompt(&mut m, &[]).is_err();
            let steps_empty = prompt_steps(&mut m, &[]).is_err();
            let steps_after = m.step(&[1]).is_ok();
            check(
                &mut ok,
                "refusals",
                &format!(
                    "id past vocabulary named {named}, by steps named {steps_named} with the model at position 0 {unmoved}, empty \
                     prompt refused {empty}, empty steps refused {steps_empty}, step after {steps_after}"
                ),
                named && steps_named && unmoved && empty && steps_empty && steps_after,
            );
        }
        // The GGUF route: its cut on a second load beside the folder's.
        let (mut g, ginputs) = open_gguf(&cut)?;
        println!(
            "{NAME}: {} loaded, resident {} bytes, ctx {CTX}, pass rows {}",
            cut.display(),
            g.resident_bytes(),
            g.body(NAME)?.pass().map_or(0, |p| p.rows())
        );
        println!(
            "{NAME}: attention projections {}, gemv arm held {}",
            attention_types(&ginputs),
            attention_narrow_held(&g)?
        );
        gguf_clauses(&mut g, &ginputs, &mut health, &mut ok)?;
        mixed_clauses(&mut health, &mut ok, &mixed)?;
        slots_clauses(&mut ok, &mut health, (&folder_path, &cut), vocab)?;
        // Health.
        {
            let (poisoned, gpoisoned) = (m.poisoned(), g.poisoned());
            let (fault, gfault) = (
                m.body_parts(NAME)?.0.fault()?,
                g.body_parts(NAME)?.0.fault()?,
            );
            let first = health.first.as_deref().unwrap_or("none");
            check(
                &mut ok,
                "finite_and_fault_clean",
                &format!(
                    "{} rows read, {} not finite (first: {first}), poisoned {poisoned:?} and {gpoisoned:?}, fault word {fault:?} and {gfault:?}",
                    health.rows, health.bad
                ),
                health.rows > 0
                    && health.bad == 0
                    && poisoned.is_none()
                    && gpoisoned.is_none()
                    && fault.is_none()
                    && gfault.is_none(),
            );
        }
        if ok {
            Ok(())
        } else {
            Err("the body gate is red".into())
        }
    }
}

#[cfg(not(feature = "glimmer"))]
fn main() {
    eprintln!("gate_glimmer_body: build with --features glimmer");
    std::process::exit(2);
}
