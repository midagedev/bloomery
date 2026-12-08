//! The gate's kernel mutants: `--mutant NAME` compiles the kernels' source
//! with one defect edited in, through `Library::from_source_text`, opens the
//! session on those kernels and runs the clause that must catch it (a kept
//! mutant, below, has none and runs over every clause). A find
//! text that occurs a number of times other than the one named is an error
//! by name, so a kernel edit cannot silently turn a mutant into a no-op.
//!
//! `d_count`'s defects are the host's (a barrier too many, an allocation in
//! the step, a second wait a step), as are `b_chain`'s (an embed reading
//! another record slot) and `c_resume`'s host half (a lane parity from a
//! count of calls, not from the position): source edits of the session, not
//! of a kernel, so they have no row here. The ahead embed, the headless last
//! row and the mark's dirty lane are the same kind of host defect, and the
//! rows below stand in for them on the kernel side, where each defect's
//! observable lives: the embed reading one word past its id window (the
//! adjacent record slot for a device-fed token), the head storing no pick
//! (the last row's stale slot), and the delta step writing the lane it read
//! (the token a mark's take drops leaving its update in the lane the point
//! copies). `q_layers`'s defects — a pass that
//! commits a command buffer an op, one buffer for the whole pass, and a layer's
//! buffer that skips the token boundary's wait — are the host's too and have
//! no kernel side. `v_forced`'s host defects, a commit that keeps one row too many,
//! one that leaves the position at the verify's end, a rows launch whose `from` is one
//! position early and the picks read back in the other order, are source edits of the
//! session too; the `verify_*` rows of [`DENSE`] are the kernel side of the same
//! observables. `v_count`'s host defects, a verify that commits a command buffer a
//! layer again and one that waits a buffer, are source edits of the session too. The host
//! edits themselves are one-off edits recorded in the round that proves the clause.
//!
//! A row names which tables its program takes (`row::Mutants`): the routed
//! rows' are [`MUTANTS`], [`KEPT`] and [`TENSOR_MUTANTS`]; the dense row's
//! are [`DENSE`], edits of the pair and fold kernels at the dense FFN's one
//! slot, and of the dense prompt's SwiGLU; LFM3's are [`LFM3`], edits of the
//! windowed flash's first key and of the short conv's step ring, which only its
//! deep pin (`m_logits_deep`) reads; Llama's is [`LLAMA`], an edit of the NORM-pairs
//! prologue that `m_logits` reads; the dense Qwen3's are [`QWEN3`], edits of the head
//! norm and of the NEOX pairs, which a first step reads none of; Qwen2's is [`QWEN2`], an edit of the
//! bias add after P1, which the Llama row's layers have none of; Inkling 2's are [`INKLING2`],
//! edits of the router's selection bias (`k_routes`), of the loop controllers' forget gate, the
//! residual convs' taps and the MXFP8 coda's scale (`k_logits`) and of the head's pick
//! (`k_greedy`), and of the prompt pass's own kernels: the grouped NVFP4 rows' decode, the SITU
//! epilogue, the router over rows, the attention's sink (`k_pass`) and its window (`k_carry`);
//! `k_visits`', `k_room`'s and `k_count`'s defects are
//! the host's (a walk of other visits, a buffer the plan does not count), as are the pass's own
//! (a conv ring reset at a pass boundary, a route reused across visits, a ring of the window
//! only), one-off edits like the others above. The edits compile into
//! the row's own instance's source (`program::source_at`), so they land in the
//! program the row runs.

#[path = "../shared/mutants.rs"]
mod program;

use super::row::Mutants;

pub use program::{Mutant, Program, source_at};

/// Every mutant of `set`'s tables, with the program it edits.
pub fn all(set: Mutants) -> impl Iterator<Item = (&'static Mutant, Program)> {
    let (main, tensor): (&'static [Mutant], &'static [Mutant]) = match set {
        Mutants::Routed => (MUTANTS, TENSOR_MUTANTS),
        Mutants::Dense | Mutants::Dense8 => (DENSE, &[]),
        Mutants::Lfm3 => (LFM3, &[]),
        Mutants::Llama => (LLAMA, &[]),
        Mutants::Qwen3 => (QWEN3, &[]),
        Mutants::Qwen2 => (QWEN2, &[]),
        Mutants::Inkling2 => (INKLING2, &[]),
        Mutants::None => (&[], &[]),
    };
    let a8: &'static [Mutant] = if set == Mutants::Dense8 {
        DENSE_A8
    } else {
        &[]
    };
    program::all(main, tensor).chain(a8.iter().map(|m| (m, Program::Main)))
}

/// The mutants of `set` no staying clause is expected to turn red.
pub fn kept_of(set: Mutants) -> &'static [Mutant] {
    match set {
        Mutants::Routed => KEPT,
        Mutants::Dense
        | Mutants::Dense8
        | Mutants::Lfm3
        | Mutants::Llama
        | Mutants::Qwen3
        | Mutants::Qwen2
        | Mutants::Inkling2
        | Mutants::None => &[],
    }
}

/// The mutant of this name in `set`, and the program it edits.
pub fn find(set: Mutants, name: &str) -> Option<(&'static Mutant, Program)> {
    all(set).find(|(m, _)| m.name == name).or_else(|| {
        kept_of(set)
            .iter()
            .find(|m| m.name == name)
            .map(|m| (m, Program::Main))
    })
}

/// Whether `name` is in `set`'s kept mutants: no staying clause is expected
/// to turn red, which `--mutant` runs over every clause.
pub fn kept(set: Mutants, name: &str) -> bool {
    kept_of(set).iter().any(|m| m.name == name)
}

pub const MUTANTS: &[Mutant] = &[
    Mutant {
        name: "embed_no_raise",
        clause: "e_token_id",
        why: "an id past the table embeds NaN and raises no token-id site (both embeddings')",
        edits: &[(
            "raise(faults, args.layer, BLOOMERY_FAULT_SITE_TOKEN_ID);",
            "",
            2,
        )],
    },
    Mutant {
        name: "delta_lane_in_place",
        clause: "c_resume",
        why: "the delta step writes the lane it read, so a dropped token ahead leaves its \
              update in the lane its replacement reads",
        edits: &[(
            "uint word_to = lane_buf[args.lane_to];",
            "uint word_to = lane_buf[args.lane_at];",
            1,
        )],
    },
    // ahead_other_slot's catcher was h_prompt. b_chain turns red.
    // PIN(2026-10-28): removed, user decision, Metal verifies MLX only; the GGUF path runs unverified
    Mutant {
        name: "ahead_other_slot",
        clause: "b_chain",
        why: "the embed reads one word past its id window: the token ahead takes the other \
              record slot's id, and a host-fed token reads past its slot",
        edits: &[("const uint id = ids[t];", "const uint id = ids[t + 1u];", 2)],
    },
    // ahead_mark_dirty_lane's catcher was h_prompt.
    // PIN(2026-10-28): removed, user decision, Metal verifies MLX only; the GGUF path runs unverified
    Mutant {
        name: "ahead_mark_dirty_lane",
        clause: "c_resume",
        why: "the delta step writes the lane it read, so the token a checkpoint discards at \
              a mark leaves its update in the lane the point copies",
        edits: &[(
            "uint word_to = lane_buf[args.lane_to];",
            "uint word_to = lane_buf[args.lane_at];",
            1,
        )],
    },
    Mutant {
        name: "mark_row_late",
        clause: "q_mark",
        why: "a pass copies a delta layer's state lane one row after the row its copy names",
        edits: &[(
            "if (copy < copies && r == snaps->after[copy]) {",
            "if (copy < copies && r == snaps->after[copy] + 1u) {",
            1,
        )],
    },
    Mutant {
        name: "mark_ring_dropped",
        clause: "q_mark",
        why: "a pass leaves a copy's conv ring unwritten",
        edits: &[(
            "    snap[(ulong)k * snaps.ring_len + s * args.ch + c] = v;",
            "    (void)v;",
            1,
        )],
    },
    Mutant {
        name: "prefill_ring_last_row",
        clause: "q_state",
        why: "the ring commit of a pass writes the rows before the last: the last row's \
              conv input is missing from its slot",
        edits: &[(
            "uint r = args.rows - kept + i;",
            "uint r = args.rows - kept + i - 1u;",
            1,
        )],
    },
    // The next three read nothing at position 0: one key makes the softmax 1, the rope
    // angle is 0 and the delta state is zero. `m_logits` sees them at the pin's later steps.
    Mutant {
        name: "attn_score_unscaled",
        clause: "m_logits",
        why: "the attention score is the raw dot: the softmax over two or more keys is \
              sharper than the model's",
        edits: &[
            ("float score = dot * args.scale;", "float score = dot;", 1),
            (
                "float score = (sixteen + simd_shuffle_xor(sixteen, ushort(16))) * args.scale;",
                "float score = sixteen + simd_shuffle_xor(sixteen, ushort(16));",
                1,
            ),
        ],
    },
    Mutant {
        name: "rope_key_row_zero",
        clause: "m_logits",
        why: "a key is roped with position 0's row whatever its position: the query-key \
              angle past position 0 is the query's alone",
        edits: &[(
            "device float const *rope_row = rope + args.pos * BLOOMERY_ATTN_ROT;",
            "device float const *rope_row = rope;",
            2,
        )],
    },
    Mutant {
        name: "delta_decay_one",
        clause: "m_logits",
        why: "the delta state never decays: a step above 0 reads the full state the step \
              before left",
        edits: &[("*decay = exp(sa * softplus(aa + dt));", "*decay = 1.0f;", 1)],
    },
    Mutant {
        name: "conv_tap",
        clause: "m_logits",
        why: "the delta conv's oldest tap reads this token's input",
        edits: &[(
            "tap_x(c, pos0, r, 3u, ch, x_stride, x, ring)",
            "tap_x(c, pos0, r, 0u, ch, x_stride, x, ring)",
            1,
        )],
    },
];

/// Mutants no staying clause is expected to turn red. `--mutant NAME` runs one over every
/// clause, and `--mutants-all` runs each like the others and prints the clauses that turned
/// red and `m_logits`' distance. A kept mutant that turns a clause red is no longer kept: the
/// run fails and says the list is stale, and the mutant moves to `MUTANTS` with that clause.
/// A row's `clause` here is the staying clause nearest its defect.
///
/// The healthy session is green on `m_logits` (worst step 1.92e-3). Observed in the last
/// `--mutants-all`, each red on none of the clauses, `m_logits` unmoved:
/// `merge_first_segment` (`f_deep`) merges a pass's segments; the session holds one segment
/// of keys.
/// `ahead_headless_last_row` (`h_prompt`) stores no pick, and `m_logits` feeds the pin's ids.
/// `prefill_kv_offset` (`q_ref`) shifts the batched pass's append, and `m_logits` steps one
/// token at a time.
/// PIN(2026-10-28): removed, user decision, Metal verifies MLX only; the GGUF path runs unverified
pub const KEPT: &[Mutant] = &[
    Mutant {
        name: "merge_first_segment",
        clause: "q_chunk",
        why: "the fold folds the first segment's values alone, so every live key \
              past one segment misses from the output",
        edits: &[(
            "            if (slot < args.segments) {",
            "            if (slot < 1u) {",
            1,
        )],
    },
    Mutant {
        name: "ahead_headless_last_row",
        clause: "b_chain",
        why: "the head stores no pick: the prompt's last row, the one whose pick is read, \
              reports its record slot's stale word",
        edits: &[("step_id[0] = ~uint(best_key);", "", 1)],
    },
    Mutant {
        name: "prefill_kv_offset",
        clause: "q_state",
        why: "a pass appends and attends its rows one position after their own: the cache \
              holds the prompt shifted by a row",
        edits: &[(
            "a.pos = args.from + row;",
            "a.pos = args.from + row + 1u;",
            1,
        )],
    },
];

/// The tensor-op GEMMs' defects `q_tensor` must catch: the program it forces
/// is the one its pass runs.
pub const TENSOR_MUTANTS: &[Mutant] = &[Mutant {
    name: "tensor_pass_pair_swapped",
    clause: "q_tensor",
    why: "the routed pair's gate and up accumulators swap places in the tensor-op SwiGLU",
    edits: &[("pair_swiglu(cg[i], cu[i])", "pair_swiglu(cu[i], cg[i])", 1)],
}];

/// The dense FFN's defects. A dense layer is expert 0 of a one-expert stack
/// run at one slot with weight 1, so a defect in the slot's id or weight
/// reaches every layer, and `m_logits` (every layer's FFN, one token a step)
/// sees it. The prompt's dense GEMM sites are the pass's: `q_free` holds the
/// pass to the stepped run, which runs the pair and fold kernels.
pub const DENSE: &[Mutant] = &[
    Mutant {
        name: "dense_slot_one",
        clause: "m_logits",
        why: "the dense FFN's pair reads id 1 where its stack holds one expert: the pair \
              raises the expert-id site and the step is refused",
        edits: &[("int id = ids[slot];", "int id = ids[slot] + 1;", 1)],
    },
    Mutant {
        name: "dense_weight_half",
        clause: "m_logits",
        why: "the dense FFN's down, a residual mat-vec under a plain residual, adds half its \
              sum: every layer adds half its FFN output (the edit halves every residual \
              mat-vec's add, the attention's out projection's too)",
        edits: &[(
            "y[first_row + row] += sum_all;",
            "y[first_row + row] += 0.5f * sum_all;",
            1,
        )],
    },
    Mutant {
        name: "dense_pass_swiglu_swapped",
        clause: "q_free",
        why: "the dense prompt's SwiGLU takes the up rows through the activation and scales \
              them by the gate: the pass's layer outputs part from the stepped run's",
        edits: &[(
            "gate[at] = pair_swiglu(gate[at], up[at]);",
            "gate[at] = pair_swiglu(up[at], gate[at]);",
            1,
        )],
    },
    Mutant {
        name: "verify_rope_row_minus_one",
        clause: "v_forced",
        why: "the rows launch's row r runs at position from + r - 1, one before its own: the \
              keys and values of a verify's rows land one row early and each row ropes and \
              attends as the position before (the edit is the line the prompt pass's flash \
              shares, so the pass's clauses turn red with it)",
        edits: &[(
            "a.pos = args.from + row;",
            "a.pos = args.from + row - 1u;",
            1,
        )],
    },
    Mutant {
        name: "verify_lane_ring_off_by_one",
        clause: "v_forced",
        why: "the delta rows launch writes row j's end state to the lane of position pos + j, one \
              lane before the lane of the position after the row: a commit stands on a lane that \
              holds another position's state",
        edits: &[(
            "uint at_row = (word + r + 1u) % args.step.lanes;",
            "uint at_row = (word + r) % args.step.lanes;",
            1,
        )],
    },
    Mutant {
        name: "verify_rows_read_first",
        clause: "v_forced",
        why: "every activation row of the M-row mat-vecs reads the first row's input: the verify's \
              row 1 is row 0 again",
        edits: &[(
            "                const float4 xq = act4(block + (long)m * row_span + base + 4 * l);",
            "                const float4 xq = act4(block + base + 4 * l);",
            1,
        )],
    },
    Mutant {
        name: "verify_head_rows_swapped",
        clause: "v_forced",
        why: "the M-row head stores activation row m's logits in row M - 1 - m's place (the \
              head's launch alone: the logits take no row raise), so each row's argmax is the \
              other row's",
        edits: &[(
            "                    y[(ulong)m * out_stride + (uint)(first_row + row)] = sum_all;",
            "                    y[(ulong)(ROW_RAISE ? m : (M - 1 - m)) * out_stride + (uint)(first_row + row)] = sum_all;",
            1,
        )],
    },
];

/// The defect of a dense row over MLX 8-bit weights that `m_logits` must catch and no 4-bit row can:
/// the affine 8-bit decode drops its bias fold, so every group reads its codes at the scale alone. The
/// edit is the one line of `quant.metal`'s `A8T::partial`; the 4-bit decode is another function.
pub const DENSE_A8: &[Mutant] = &[Mutant {
    name: "a8_bias_dropped",
    clause: "m_logits",
    why: "the affine 8-bit group's dot returns the scale on its code dot and leaves out the bias on the \
          lane's input sum: every 8-bit projection reads its weights shifted by the group's bias",
    edits: &[(
        "return s * code_dot + b * lane.sumy;",
        "return s * code_dot;",
        1,
    )],
}];

/// Llama's defect `m_logits` must catch: an edit of the NORM-pairs prologue, the branch of
/// `attn_norm_rope` only the dense Llama instance compiles (the other rows' flashes norm each head
/// and turn NEOX halves). Position 0 reads none of it (the rope angle is 0), so the pin's steps 1
/// to 3 are the reach.
pub const LLAMA: &[Mutant] = &[Mutant {
    name: "rope_pair_reversed",
    clause: "m_logits",
    why: "a neighbour pair turns the other way: the sine of the rope's angle is reversed on the \
          queries and the keys alike, so a key's angle to the query past position 0 flips",
    edits: &[(
        "float s = rope_row[i + 1u];",
        "float s = -rope_row[i + 1u];",
        1,
    )],
}];

/// Qwen2's defect `m_logits` must catch: the layer's q, k and v biases not added. The kernel adds
/// a bias to every row of the P1 output, the step's and the pass's, so a layer that runs without
/// one reads the projections alone.
pub const QWEN2: &[Mutant] = &[Mutant {
    name: "bias_skipped",
    clause: "m_logits",
    why: "the launch adds a zero where the layer's bias is, so a biased layer runs as an unbiased one",
    edits: &[(
        "y[gid.y * args.stride4 + gid.x] += bias[gid.x];",
        "y[gid.y * args.stride4 + gid.x] += float4(0.f) * bias[gid.x];",
        1,
    )],
}];

/// LFM3's defects the deep pin must catch, edits of the windowed flash and the short conv's
/// step kernel. The first steps cannot: a window of 255 or 257 keys cuts nothing before
/// position 255, and the conv ring (14 rows) reads nothing it wrapped before position 15.
/// `m_logits` at steps 0 to 3 is green on each of them. The rope factors ignored is a host
/// edit and has no row here (`m_logits_deep`'s doc names it).
pub const LFM3: &[Mutant] = &[
    Mutant {
        name: "swa_window_short",
        clause: "m_logits_deep",
        why: "a sliding layer attends the last 255 keys, not 256: from the step at which 256 \
              keys are live its first key is one early",
        edits: &[(
            "return (args.window != 0u && live > args.window) ? live - args.window : 0u;",
            "return (args.window != 0u && live > args.window - 1u) ? live - (args.window - 1u) : 0u;",
            1,
        )],
    },
    Mutant {
        name: "swa_window_long",
        clause: "m_logits_deep",
        why: "a sliding layer attends the last 257 keys, not 256: from the step at which 257 \
              keys are live its first key is one late",
        edits: &[(
            "return (args.window != 0u && live > args.window) ? live - args.window : 0u;",
            "return (args.window != 0u && live > args.window + 1u) ? live - (args.window + 1u) : 0u;",
            1,
        )],
    },
    Mutant {
        name: "shortconv_ring_no_wrap",
        clause: "m_logits_deep",
        why: "the step writes its u at row min(position, last row), not at the position's \
              slot: from position 14 every u lands in the last row, and from position 15 a \
              tap reads a u that is stale or overwritten",
        edits: &[(
            "slot_ring[sc_slot(p, args.ring_rows) * args.hidden + c] = sc_u(row, 0u, c, args);",
            "slot_ring[min(p, args.ring_rows - 1u) * args.hidden + c] = sc_u(row, 0u, c, args);",
            1,
        )],
    },
];

/// The dense Qwen3's defects, edits of the flash prologue its group-of-four attention runs
/// (`attn_norm_rope`, the one function that norms and ropes every query and key head). The first
/// position reads neither: one key makes the softmax 1 and the rope angle is 0, so `m_logits`
/// sees them at the pin's later steps.
pub const QWEN3: &[Mutant] = &[
    Mutant {
        name: "qk_norm_skipped",
        clause: "m_logits",
        why: "a query and a key head go to the rope as the projection left them, with no RMS \
              scale and no gain: the scores of two or more keys are another query's and key's",
        edits: &[(
            "nloc[d] = (scale * gain[i]) * scratch[i];",
            "nloc[d] = scratch[i];",
            1,
        )],
    },
    Mutant {
        name: "rope_pair_neighbour",
        clause: "m_logits",
        why: "the first half of a head pairs with its neighbour, not with the value half a \
              head on (the NORM pairing, a Llama file's, read on a NEOX file): the rotated \
              pair is no pair of the model's",
        edits: &[(
            "float n1 = scratch[i + pairs];",
            "float n1 = scratch[i + 1u];",
            1,
        )],
    },
];

pub const INKLING2: &[Mutant] = &[
    Mutant {
        name: "ink2_forget_sign",
        clause: "k_logits",
        why: "the loop controllers' forget gate adds to the stream instead of removing from it, \
              which only a message visit reads",
        edits: &[(
            "(1.0f - tanh(f)) * c + tanh(g) * m;",
            "(1.0f + tanh(f)) * c + tanh(g) * m;",
            1,
        )],
    },
    Mutant {
        name: "ink2_conv_taps_reversed",
        clause: "k_logits",
        why: "the residual convs' later static taps read their window in the opposite order, so \
              the current input takes another tap's weight from the first step on",
        edits: &[(
            "conv_res_tap(x, ring, d, args.ch, args.base, args.rows, t, args.pos, reach - k, c),",
            "conv_res_tap(x, ring, d, args.ch, args.base, args.rows, t, args.pos, k - 1u, c),",
            1,
        )],
    },
    Mutant {
        name: "ink2_pick_shifted",
        clause: "k_greedy",
        why: "the head stores the id after its argmax's, which the logits row does not show",
        edits: &[(
            "step_id[0] = ~uint(best_key);",
            "step_id[0] = ~uint(best_key) + 1u;",
            1,
        )],
    },
    Mutant {
        name: "ink2_router_bias_dropped",
        clause: "k_routes",
        why: "the router selects by the sigmoid score alone, the correction bias dropped, so it \
              keeps another set wherever the bias reorders the 8th and 9th",
        edits: &[(
            "const float sel = score + bias[row];",
            "const float sel = score;",
            1,
        )],
    },
    Mutant {
        name: "ink2_mxfp8_scale_exp",
        clause: "k_logits",
        why: "an MXFP8 group's E8M0 scale reads its exponent one too high, so the MXFP8 coda's \
              every expert weight is doubled, which only an MLX folder's coda layer holds",
        edits: &[(
            "const uint sbits = sb == 0xffu ? 0x7fc00000u : (sb == 0u ? 0x00400000u : (sb << 23));",
            "const uint sbits = sb == 0xffu ? 0x7fc00000u : (sb == 0u ? 0x00400000u : ((sb + 1u) << 23));",
            1,
        )],
    },
    Mutant {
        name: "ink2_pass_mxfp8_scale_exp",
        clause: "k_pass",
        why: "the grouped tile's MXFP8 scale reads its exponent one too high, so the pass's coda \
              experts are doubled while the step's mat-vec reads them right",
        edits: &[
            (
                "exp2(float(sb) + (-127.0f))",
                "exp2(float(sb) + (-126.0f))",
                1,
            ),
            (
                "return as_type<float>(sb == 0xffu ? 0x7fc00000u : (sb == 0u ? 0x00400000u : (sb << 23)));",
                "return as_type<float>(sb == 0xffu ? 0x7fc00000u : (sb == 0u ? 0x00400000u : ((sb + 1u) << 23)));",
                1,
            ),
        ],
    },
    Mutant {
        name: "ink2_pass_nv4p_one_nibble",
        clause: "k_pass",
        why: "the grouped GEMM's NVFP4 planes decode both values of a code byte from its high \
              nibble, so every expert weight of the pass's layers 0-19 is another",
        edits: &[("RT_E2M1[byte & 0x0fu] * s", "RT_E2M1[byte >> 4u] * s", 1)],
    },
    Mutant {
        name: "ink2_pass_situ_betas_swapped",
        clause: "k_pass",
        why: "the grouped pair's SITU epilogue takes the value softcap for the gate and the gate's \
              for the value",
        edits: &[(
            "iargs.gate_beta, iargs.value_beta);",
            "iargs.value_beta, iargs.gate_beta);",
            2,
        )],
    },
    Mutant {
        name: "ink2_pass_pin_situ_betas_swapped",
        clause: "k_pass_pin",
        why: "the grouped pair's SITU epilogue takes the value softcap for the gate and the gate's \
              for the value, which the passes' logits against the pin show at 2.26 on a band of \
              0.018 (the re-pinned band keeps catching a defect of the pass's own kernels)",
        edits: &[(
            "iargs.gate_beta, iargs.value_beta);",
            "iargs.value_beta, iargs.gate_beta);",
            2,
        )],
    },
    Mutant {
        name: "ink2_pass_router_bias_dropped",
        clause: "k_pass",
        why: "the router over rows selects by the sigmoid score alone, so the pass keeps other \
              sets than mlx-lm's past the near-tie floor",
        edits: &[(
            "const float sel = score + bias[e];",
            "const float sel = score;",
            1,
        )],
    },
    Mutant {
        name: "ink2_pass_sink_dropped",
        clause: "k_pass",
        why: "the attention over rows leaves each head's sink out of the softmax's denominator",
        edits: &[(
            "const float l = running_l * rescale + (sink > -INFINITY ? exp(sink - m) : 0.0f);",
            "const float l = running_l * rescale;",
            1,
        )],
    },
    Mutant {
        name: "ink2_pass_window_wide",
        clause: "k_carry",
        why: "a windowed visit's rows attend one key past the window, which only a row a window \
              past the first key reads",
        edits: &[(
            "return args.window != 0u && live > args.window ? live - args.window : 0u;",
            "return args.window != 0u && live > args.window + 1u ? live - args.window - 1u : 0u;",
            1,
        )],
    },
];
