//! qwen4exp MTP metadata gate: what `arch::qwen35moe::mtp::mtp_of` reads from
//! unsloth's two Qwen3.8-Flash-Next MTP draft files against the target's
//! header. One contract, one test; it prints what it compared, then fails
//! with the whole list of what differs.
//!
//! `hw_`: needs the target's shards and both draft files on the box
//! (`just gate-qwen4exp-meta`). Headers only: seconds.

#[allow(
    dead_code,
    reason = "this gate renders one layer; the rest serve the other meta gates"
)]
#[path = "common/spec_view.rs"]
mod spec_view;

use std::fmt::Write as _;

use gguf::Split;
use model::arch::models::{DraftSpec, MtpDraft, MtpSource};
use model::arch::qwen35moe::place::UBATCH_PLANNED;

/// The target: unsloth's `UD-Q4_K_XL`.
const Q38: &str =
    "/data/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf";
/// The draft that uses the target's embedding and output matrix.
const SHARED: &str = "/data/models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
/// The draft that carries its own, at the hub's revision 38bb39ee (sha256 cd87e5d1…). From
/// revision efc50b7c on, the file (sha256 58a47d6a…) sets `compress_ratios[48]` to 4, a selecting
/// MTP layer, which `mtp_of` refuses; the load refuses either by its own matrices.
const OWN: &str = "/data/models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf";

// PIN(2026-09-28): the draft's description, both files alike but for the source line [the header
// dump: block_count 49, nextn_predict_layers 1, compress_ratios[48] = 0 of 49 values, blk.48 GQA
// 24/2 x 256 with the gate in attn_q, 512/10 experts of 640 with a gated shared expert of 640].
// PIN(2026-10-20): `out_gate true` -> `out_gate Packed`: `Gqa.out_gate` became the `OutGate` enum, which the view renders with Debug; the values are the same.
const VIEW: &[&str] = &[
    "index 48 hidden 2560 vocab 248320 rms_eps bits 0x358637bd",
    "hc Some(HcSpec { streams: 4, kind: Gated { rank: 320 } }) input Streams head_norm HcHead head_rows Full",
    "gqa 24/2 x 256 rope Imrope { sections: [11, 11, 10, 0] } 64 base 10000000 yarn - qk_norm true out_gate Packed || moe 512/10 ff 640 swiglu None Softmax bias false norm true x1 hash false shared 640 swiglu None gate true || hc",
];

// PIN(2026-09-28): each file's tensor bytes, the header excluded [the header dump's TOTAL lines:
// 32 tensors and 34]; the difference is the unshared file's token_embd and output, each Q8_0
// [2560, 248320] of 675,430,400 B.
const SHARED_BYTES: u64 = 2_775_621_632;
const OWN_BYTES: u64 = 4_126_482_432;
const MATRIX_BYTES: u64 = 675_430_400;

/// The description's lines, the source's apart.
fn view(m: &MtpDraft) -> Vec<String> {
    vec![
        format!(
            "index {} hidden {} vocab {} rms_eps bits {:#010x}",
            m.index,
            m.hidden,
            m.vocab,
            m.rms_eps.to_bits()
        ),
        format!(
            "hc {:?} input {:?} head_norm {:?} head_rows {:?}",
            m.hc, m.input, m.head_norm, m.head_rows
        ),
        spec_view::layer_line(&m.layer),
    ]
}

/// The two drafts read against the Qwen3.8 target: index 48, dense; the
/// shared file borrows both matrices and the other neither; each file's
/// tensor bytes, and their difference the unshared file's own two matrices.
#[test]
#[ignore = "needs the Qwen3.8-Flash-Next shards and MTP files on the box (just gate-qwen4exp-meta)"]
fn hw_qwen4exp_mtp_spec() {
    let mut o = String::new();
    let mut b: Vec<String> = Vec::new();
    let target = Split::open(Q38).unwrap_or_else(|e| panic!("open {Q38}: {e}"));
    let spec = model::arch::spec(&target)
        .unwrap_or_else(|e| panic!("spec of {Q38}: {e}"))
        .spec;
    let mut read = |path: &str| -> (Split, MtpDraft) {
        let draft = Split::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        let d = model::arch::qwen35moe::mtp::mtp_of(&draft, &target, &spec)
            .unwrap_or_else(|e| panic!("mtp_of {path}: {e}"));
        let DraftSpec::Mtp(m) = d else {
            panic!("{path}: not an MTP draft")
        };
        let m = *m;
        let _ = writeln!(o, "file {path}: {:?}", m.source);
        spec_view::compare(&mut o, &mut b, path, &view(&m), VIEW);
        (draft, m)
    };
    let (_, shared) = read(SHARED);
    let (own_file, own) = read(OWN);
    let mut check = |what: String, ok: bool| {
        let _ = writeln!(o, "{what}: {}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            b.push(what);
        }
    };
    let source = |m: &MtpDraft| match &m.source {
        MtpSource::File {
            first_shard,
            bytes,
            borrows,
        } => (first_shard.clone(), *bytes, *borrows),
        MtpSource::InFile { layer } => {
            panic!("a draft file read as in the target's, layer {layer}")
        }
    };
    let (s_path, s_bytes, s_borrows) = source(&shared);
    let (o_path, o_bytes, o_borrows) = source(&own);
    check(
        format!("shared first shard {} is {SHARED}", s_path.display()),
        s_path.as_os_str() == SHARED,
    );
    check(
        format!("unshared first shard {} is {OWN}", o_path.display()),
        o_path.as_os_str() == OWN,
    );
    check(
        format!("shared borrows {s_borrows:?}: both"),
        s_borrows.embedding && s_borrows.head,
    );
    check(
        format!("unshared borrows {o_borrows:?}: neither"),
        !o_borrows.embedding && !o_borrows.head,
    );
    check(
        format!("shared tensor bytes {s_bytes} = {SHARED_BYTES}"),
        s_bytes == SHARED_BYTES,
    );
    check(
        format!("unshared tensor bytes {o_bytes} = {OWN_BYTES}"),
        o_bytes == OWN_BYTES,
    );
    check(
        format!(
            "difference {} = 2 x {MATRIX_BYTES}",
            o_bytes.wrapping_sub(s_bytes)
        ),
        o_bytes.checked_sub(s_bytes) == Some(2 * MATRIX_BYTES),
    );
    let matrices: Vec<u64> = ["token_embd.weight", "output.weight"]
        .iter()
        .map(|n| own_file.find(n).map_or(0, |(_, t)| t.nbytes))
        .collect();
    check(
        format!("the unshared file's token_embd and output {matrices:?} = the difference"),
        matrices == [MATRIX_BYTES, MATRIX_BYTES]
            && o_bytes.checked_sub(s_bytes) == Some(matrices.iter().sum()),
    );
    println!("{o}");
    assert!(
        b.is_empty(),
        "{} pin(s) differ:\n  {}",
        b.len(),
        b.join("\n  ")
    );
}

// PIN(2026-10-01): the shared draft's card terms [derived from the header dump's table: the Q8_0
// tensors but the injects in two planes of their file bytes, the F32 ones but the indexer's norms,
// the two injects widened to F32 [10240, 4]; 98,715,648 B dense, 2,673,868,800 B of routed experts,
// 2,772,584,448 resident; the uploads in the file's order, then the injects, through a 2 MiB-granule
// heap of their own: 2,785,017,856 B, rounding 12,433,408. The store 2 x 2 x 256 f16 = 2,048 B a
// position. The head's map 248,320 x 4 = 993,280 B, with the full head and with a list of 40,960
// rows alike: a list's rows are the target's `output`, read in place].
const DRAFT_DENSE: u64 = 98_715_648;
const DRAFT_EXPERTS: u64 = 2_673_868_800;
const DRAFT_ROUNDING: u64 = 12_433_408;
const DRAFT_KV_ROW: u64 = 2048;
const DRAFT_MAP: u64 = 993_280;
const LIST_ROWS: u32 = 40_960;
// The largest context each card holds with the draft (full head), as predicted [derived: the plan
// test's room after its fixed terms, less the draft granules 2,785,017,856 B, the map 993,280 B
// and the arena 48,849,324 B, over 30,720 B a position (the cache's 28,416, the draft store's
// 2,048 and the stage rope table's 256), the last pool counted whole, then one fewer]. The clause
// holds the boundary to this prediction plus one, as well as checking both sides of the boundary.
// PIN(2026-10-15): the arena stays one fixed addend (mtp_arena_bytes at vocab 248,320). Room
// 37,251,097,876 (A6000) and 11,649,066,260 (3090) over 30,720 is 1,212,600 and 379,201; the pin
// is one fewer.
// PIN(2026-10-21): the dense and rounding bytes fall 37,748,736 B (qwen4exp_meta's CARD_DENSE), so the
// room is 37,288,846,612 (A6000) and 11,686,814,996 (3090) over 30,720: 1,213,829 and 380,430; the
// pin is one fewer.
// PIN(2026-10-24): the arena falls 4,718,592 B (the store walk's query rows and turned queries),
// so the room is 37,293,565,204 (A6000) and 11,691,533,588 (3090) over 30,720: 1,213,983 and
// 380,583; the pin is one fewer.
// PIN(2026-10-24): HC's BF16 bottleneck adds (4,096 + 64) · 644 = 2,679,040 B to the target
// scratch and draft arena. Rooms 37,290,886,164 and 11,688,854,548 over 30,720 give these boundaries.
// PIN(2026-10-24): the GDN layers' carries take 17,902,656 B (qwen4exp_meta's KV_AT), so the room is
// 37,275,662,548 (A6000) and 11,673,630,932 (3090) over 30,720: 1,213,400 and 380,001; the pin is one
// fewer.
// PIN(2026-10-25): HC and carry terms leave 37,272,983,508 and 11,670,951,892 B over 30,720 B.
// PIN(2026-10-25): the ubatch arena's flash rows leave the target scratch, 100,663,296 B at 4,096
// positions: rooms 37,373,646,804 and 11,771,615,188 over 30,720 give 1,216,590 and 383,190; the pin
// is one fewer.
// PIN(2026-10-28): the ubatch arena's query, β·α and one-row indexer rows leave the target scratch,
// 110,624,768 B at 4,096 positions: rooms 37,484,271,572 and 11,882,239,956 over 30,720 give
// 1,220,191 and 386,791; the pin is one fewer.
// PIN(2026-10-29): a selecting layer's raw index keys leave the per-position bytes for a ring of 11
// rows (qwen4exp_meta's KV_AT): 27,648 B a position, and the 12 rings' 33,792 B join the fixed terms.
// Rooms 37,484,237,780 and 11,882,206,164 over 27,648 give 1,355,766 and 429,767; the pin is one
// fewer.
// PIN(2026-10-29): the PLE site's NVFP4 planes add 5,898,240 B to the target scratch at 4,096
// positions: the planner on this tree holds 1,355,553 and 429,553; the pin is one fewer.
// PIN(2026-10-30): the delta layers' one state lane and record (qwen4exp_meta's KV_AT, 329,122,224
// B) and the ubatch arena's BF16 stream buffer (83,886,080 B at 4,096) leave the room: the planner
// on this tree holds 1,370,491 and 444,492; the pin is one fewer.
// PIN(2026-10-30): the GDN layers' carries of 16 rows (qwen4exp_meta's KV_AT, 1,193,472 B more)
// leave the room: the planner on this tree holds 1,370,448 and 444,448; the pin is one fewer.
// PIN(2026-11-10): none moved: the pin is still the room before the drafted plan's passes' heads
// (`placement::heads`: its verify passes of 2 to 4 rows at the target's Q8_0 head of 248,320 rows,
// 10,485,760 B in the card's 2 MiB granules, the plan's prompt term). The clause counts that term by
// the card's own sum and holds the boundary with it to the planner on both sides, and the room
// without it to this pin [derived: the box's landing batch read 1,370,448 and 444,448
// from the room before the term, as the pin's last line did].
// PIN(2027-01-01): the target's dense part is one allocation (qwen4exp_meta's CARD_ROUNDING),
// 398,458,880 B less, 14,411.8 positions at 27,648 B: the room before the passes' heads holds
// 1,384,860 and 458,860; the pin is one fewer.
// PIN(2027-01-01): a plan whose card the token embedding does not fit reads it on the host,
// CARD_TABLE_GRANULES, 24,424.3 positions at 27,648 B: the room before the passes' heads holds
// 1,409,284 and 483,284; the pin is one fewer.
// PIN(2027-01-01): the target walk's shared room leaves its scratch (qwen4exp_meta's CARD_SCRATCH),
// 1,208,172,544 B at 4,096 positions, 43,698.4 positions at 27,648 B: the room before the passes'
// heads holds 1,452,982 and 526,983; the pin is one fewer.
const CARD_MAX_CTX_MTP: [(&str, u64); 2] = [("A6000", 1_452_981), ("3090", 526_982)];
// PIN(2027-01-01): what the card gives up by reading the target's token embedding on the host, in
// granules [derived: qwen4exp_meta's CARD_DENSE + CARD_ROUNDING less the same without the table,
// 5,507,121,152 − 4,831,838,208 B].
const CARD_TABLE_GRANULES: u64 = 675_282_944;

/// The plan with the shared draft (`place::PlanInputs::plan_mtp`): on each
/// card at 4,096 and 32,768 positions the target's plan is `plan`'s field
/// for field but the passes' heads in its prompt term (the owner's bytes,
/// `PlanInputs::pass_heads_bytes`), the draft's holds its 512 experts on the
/// card with the bytes derived above, and the headroom is the target's less
/// those heads and the draft's; the boundary context with the draft (the
/// room before the heads pinned, the room with them found by the card's own
/// sum) breaks with `CardOver`; a list of 40,960
/// rows over the target's tokenizer plans as the full head does: under
/// either expert rule (`plan_mtp_with`, `Experts::Host` and `Experts::Card`)
/// at 4,096, 4,352 and 32,768 positions, the two plans' rows, cards, host
/// and expert counts, the draft's, the map, the arena and the headroom are
/// equal; the unshared file and a list of another tokenizer are refused by
/// name.
#[test]
#[ignore = "needs the Qwen3.8-Flash-Next shards and MTP files on the box (just gate-qwen4exp-meta)"]
fn hw_qwen4exp_mtp_plan() {
    use model::arch::models::headpick::{HeadSet, vocab_sha256};
    use model::arch::qwen35moe::place::{
        self, KERNEL_POSITIONS, MtpInputs, PlaceError, PlanInputs,
    };
    use model::placement::workstation::{A6000, RTX_3090};
    use model::placement::{PlanLevers, STEP_PORT_COLUMNS, Violation};
    use runtime::stores::DELTA_VERIFY_ROWS;

    let mut o = String::new();
    let mut b: Vec<String> = Vec::new();
    let mut check = |o: &mut String, what: String, ok: bool| {
        let _ = writeln!(o, "{what}: {}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            b.push(what);
        }
    };
    let target = Split::open(Q38).unwrap_or_else(|e| panic!("open {Q38}: {e}"));
    let draft = Split::open(SHARED).unwrap_or_else(|e| panic!("open {SHARED}: {e}"));
    let mut inputs = PlanInputs::describe(&target).unwrap_or_else(|e| panic!("describe: {e}"));
    // The plans here hold the PLE table on the host whatever this machine's
    // memory reads: a room no host need passes, given, not read.
    inputs.room = (u64::MAX, model::placement::workstation::HostRead::Given);
    let full = MtpInputs::read(&draft, &target, &inputs, HeadSet::Full)
        .unwrap_or_else(|e| panic!("MtpInputs::read {SHARED}: {e}"));
    let digest = vocab_sha256(&target).unwrap_or_else(|e| panic!("vocab_sha256: {e}"));
    let ids: Vec<u32> = (0..LIST_ROWS).map(|i| i * 6).collect();
    let list = MtpInputs::read(
        &draft,
        &target,
        &inputs,
        HeadSet::List {
            ids: ids.into(),
            digest,
            lead: None,
        },
    )
    .unwrap_or_else(|e| panic!("MtpInputs::read with a list: {e}"));
    let levers = PlanLevers::default();
    // A drafted plan steps `DELTA_VERIFY_ROWS` columns a slot through the arena's floor
    // (its verify rows), plan() one: the host terms compare without that field,
    // which is pinned apart below.
    let view = |p: &model::placement::Plan<'_>| {
        let mut host = p.host.clone();
        host.arena_columns = 0;
        format!(
            "{:?}",
            (&p.rows, &p.cards, &host, p.nvme_bytes, &p.n_l, p.ctx_max)
        )
    };
    // PIN(2026-11-01): the q8 blocks of 32 of every row, the rule these pins were recorded under
    // (qwen4exp_meta.rs, beside CARD_SCRATCH).
    for card in [A6000, RTX_3090] {
        let machine = place::machine(
            card,
            place::Stack::q8_blocks32(inputs.spec.layers.len()),
            place::UBATCH_PLANNED,
        );
        for ctx in [4096u64, 32_768] {
            let mut plain = inputs
                .plan(&machine, (ctx, UBATCH_PLANNED.min(ctx)), &levers)
                .unwrap_or_else(|e| panic!("{} ctx {ctx}: plan: {e}", card.name));
            // The drafted load makes the heads of its verify passes past its own, which its plan
            // counts in the card's prompt term out of the headroom (`placement::heads`, the
            // owner's bytes); plan() is one plain slot and counts none. The target's plan beside
            // them is plan()'s plus that term.
            let heads = inputs
                .pass_heads_bytes(&machine, 1, true)
                .unwrap_or_else(|e| panic!("{} ctx {ctx}: the passes' heads: {e}", card.name));
            let plain_headroom = plain.cards[0].headroom_bytes;
            plain.cards[0].grow_prompt(heads);
            for (label, m) in [("full", &full), ("list", &list)] {
                let with =
                    match inputs.plan_mtp(&machine, (ctx, UBATCH_PLANNED.min(ctx)), &levers, m) {
                        Ok(p) => p,
                        Err(e) => {
                            check(
                                &mut o,
                                format!("{} ctx {ctx} {label}: plan_mtp refused: {e}", card.name),
                                false,
                            );
                            continue;
                        }
                    };
                let d = &with.draft.cards[0];
                let got = (
                    d.dense_bytes,
                    d.expert_bytes,
                    d.rounding_bytes,
                    d.kv_bytes,
                    with.map_bytes,
                );
                let want = (
                    DRAFT_DENSE,
                    DRAFT_EXPERTS,
                    DRAFT_ROUNDING,
                    ctx * DRAFT_KV_ROW,
                    DRAFT_MAP,
                );
                let headroom = plain.cards[0].headroom_bytes
                    - i128::from(with.draft_card_bytes() + with.arena_bytes);
                // PIN(2026-10-25): the drafted plan counts its verify rows in the
                // paged arena's floor (`DELTA_VERIFY_ROWS` columns a slot, capped at the
                // step port), plan() one column; before that the whole host terms
                // were equal. The rest of the target's plan is still plan()'s.
                let columns = (with.plan.host.arena_columns, plain.host.arena_columns);
                let columns_want = (DELTA_VERIFY_ROWS.min(STEP_PORT_COLUMNS) as u64, 1);
                check(
                    &mut o,
                    format!(
                        "{} ctx {ctx} {label}: the target's plan is plan()'s but for the arena's \
                         columns and the passes' heads {heads} B in its prompt term ({}); \
                         columns {columns:?} (want {columns_want:?}); draft \
                         (dense, experts, rounding, kv, map) {got:?} (want {want:?}); n_l {:?}; \
                         headroom {} = the target's {plain_headroom} less the heads and {}",
                        card.name,
                        view(&with.plan) == view(&plain),
                        with.draft.n_l,
                        with.headroom_bytes,
                        with.draft_card_bytes() + with.arena_bytes
                    ),
                    view(&with.plan) == view(&plain)
                        && columns == columns_want
                        && got == want
                        && with.draft.n_l == [512]
                        && with.headroom_bytes == headroom,
                );
            }
        }
        for experts in [place::Experts::Host, place::Experts::Card] {
            for ctx in [4096u64, 4352, 32_768] {
                let machine = place::machine_for_experts(
                    card,
                    place::Stack::q8_blocks32(inputs.spec.layers.len()),
                    place::UBATCH_PLANNED.min(ctx),
                    experts,
                );
                let plans = [&full, &list].map(|m| {
                    inputs.plan_mtp_with(
                        &machine,
                        (ctx, UBATCH_PLANNED.min(ctx)),
                        &levers,
                        m,
                        experts,
                    )
                });
                let [Ok(f), Ok(l)] = &plans else {
                    let why: Vec<String> = plans
                        .iter()
                        .filter_map(|p| p.as_ref().err().map(ToString::to_string))
                        .collect();
                    check(
                        &mut o,
                        format!(
                            "{} ctx {ctx} {experts:?}: plan_mtp_with refused: {why:?}",
                            card.name
                        ),
                        false,
                    );
                    continue;
                };
                let terms = |p: &place::MtpPlan<'_>| {
                    (
                        view(&p.plan),
                        view(&p.draft),
                        p.map_bytes,
                        p.arena_bytes,
                        p.headroom_bytes,
                    )
                };
                let same = terms(f) == terms(l);
                let card_experts = |p: &place::MtpPlan<'_>| p.plan.n_l.iter().sum::<u64>();
                check(
                    &mut o,
                    format!(
                        "{} ctx {ctx} {experts:?}: the list's plan is the full head's, rows, cards, \
                         host, expert counts, draft, map, arena and headroom ({same}; card \
                         experts {} and {}, map {} and {}, headroom {} and {})",
                        card.name,
                        card_experts(f),
                        card_experts(l),
                        f.map_bytes,
                        l.map_bytes,
                        f.headroom_bytes,
                        l.headroom_bytes
                    ),
                    same,
                );
            }
        }
        let predicted = CARD_MAX_CTX_MTP
            .iter()
            .find(|(n, _)| *n == card.name)
            .map_or(0, |&(_, c)| c);
        let Ok(at) = inputs.plan_mtp(&machine, (4096, UBATCH_PLANNED), &levers, &full) else {
            check(
                &mut o,
                format!("{}: no draft plan to find the boundary from", card.name),
                false,
            );
            continue;
        };
        let (c, spec) = (&at.plan.cards[0], &machine.cards[0]);
        // Every term the plan counts on the card but the cache's and the stage rows' (`kv` below
        // grows them with the context), by the card's own sum (`CardTotals::bytes`), and the
        // draft's card bytes beside them: the passes' prompt term (`placement::heads`) is in it.
        // `pinned` leaves that term out: the room CARD_MAX_CTX_MTP was derived from.
        // The token embedding is on the card at this context and read on the host at the boundary.
        let fixed = c.bytes() - c.kv_bytes - c.stage_rows_bytes + at.draft_card_bytes()
            - at.draft.cards[0].kv_bytes
            - CARD_TABLE_GRANULES;
        let pinned = fixed - c.prompt_bytes;
        let limit = at.plan.usable_bytes(spec) - spec.margin_bytes;
        let kv = |ctx: u64| -> u64 {
            (0..inputs.spec.layers.len())
                .map(|l| model::placement::KvBytes::layer_bytes(&inputs.kv, l, ctx))
                .sum::<u64>()
                + ctx * DRAFT_KV_ROW
                + model::arch::qwen35moe::place::mtp_arena_bytes(
                    u64::from(full.draft.vocab),
                    model::arch::qwen35moe::place::StoreRows::Least.rows(),
                )
                + model::placement::KvBytes::stage_position_bytes(&inputs.kv, ctx)
        };
        let boundary = |terms: u64| {
            let (mut lo, mut hi) = (1u64, KERNEL_POSITIONS);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if terms + kv(mid) <= limit {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        let (lo_pinned, lo) = (boundary(pinned), boundary(fixed));
        let at_max = inputs
            .plan_mtp(&machine, (lo, UBATCH_PLANNED.min(lo)), &levers, &full)
            .is_ok();
        let past = matches!(
            inputs.plan_mtp(&machine, (lo + 1, UBATCH_PLANNED.min(lo + 1)), &levers, &full),
            Err(PlaceError::Broken(v)) if v.iter().any(|x| matches!(x, Violation::CardOver { .. }))
        );
        check(
            &mut o,
            format!(
                "{} with the draft holds ctx {lo} ({at_max}) and breaks with CardOver at {} \
                 ({past}); the room before the passes' {} B prompt term holds ctx {lo_pinned} \
                 (predicted {predicted} + 1)",
                card.name,
                lo + 1,
                c.prompt_bytes
            ),
            lo_pinned == predicted + 1 && lo < lo_pinned && at_max && past,
        );
    }
    let own = Split::open(OWN).unwrap_or_else(|e| panic!("open {OWN}: {e}"));
    // The file with both matrices of its own reads too, and borrows neither (#1283).
    let own = MtpInputs::read(&own, &target, &inputs, HeadSet::Full);
    let (own_ok, own_is) = match &own {
        Ok(m) => match &m.draft.source {
            MtpSource::File { borrows, .. } => {
                (!borrows.embedding && !borrows.head, format!("{borrows:?}"))
            }
            s @ MtpSource::InFile { .. } => (false, format!("{s:?}")),
        },
        Err(e) => (false, e.to_string()),
    };
    check(
        &mut o,
        format!("the unshared file reads and borrows neither matrix: {own_is}"),
        own_ok,
    );
    let other = MtpInputs::read(
        &draft,
        &target,
        &inputs,
        HeadSet::List {
            ids: vec![0u32, 1].into(),
            digest: [0; 32],
            lead: None,
        },
    )
    .err()
    .map_or("read".to_string(), |e| e.to_string());
    check(
        &mut o,
        format!("a list of another tokenizer is refused by name: {other}"),
        other.contains("vocab_sha256 0000"),
    );
    println!("{o}");
    assert!(
        b.is_empty(),
        "{} pin(s) differ:\n  {}",
        b.len(),
        b.join("\n  ")
    );
}

// PIN(2026-10-02): plan (b′) (`place::machine_bp`, `--place bp`) with the shared draft (full head)
// at 4,096 positions and U 4,096: the A6000 keeps plan (a)'s drafted row at its budget less the tier
// join's card rows (`place::card_tier_join_bytes`) byte for byte — 242 on the first 42 layers, 241
// on the rest, 11,610 experts, 72 fewer than the row before the join's 244/18/243 — the draft's card
// bytes the A6000's "MTP draft" reserve, which the tier's budget does not see; the split's
// derivation is qwen4exp_meta's BP_PLAIN [derived: the tier's budget is BP_PLAIN's, 22,826,941,416
// B; the same spread beside 242/241: both cards 393 on the first 30 layers and 392 on the rest, so
// the tier holds 151 on layers 0-29 and 42-47 and 150 on 30-41, 7,236 experts, 22,676,889,600 B of
// experts and 146,415,616 B of rounding; the host 119 or 120 a layer, 5,730 experts]. Row: the
// A6000's (high, at_high, low), both cards' (high, at_high), the tier's experts, expert bytes,
// rounding.
// PIN(2026-10-04): re-pinned for the decode flash's fixed segment count (`flash_gqa::SEGMENTS`, 80
// at every cache height): the draft program's arena (`place::mtp_arena_bytes`) grows 3,170,304 B at
// ctx 4,096 (64 -> 80 segments of 49,536 f32), so the A6000's "MTP draft" reserve grows by it and
// plan (a)'s drafted row, qwen4exp_meta's CARD_PLANS A6000 4k U 4,096 row, loses one expert
// (244/17/243): the A6000 242 on the first 41 layers, 241 on the rest, 11,609 experts; both cards'
// spread keeps the tier's 7,236 experts, bytes and rounding, now 393 on the first 29: the tier holds
// 151 on layers 0-28 and 41-47 and 150 on 29-40, the host 5,731 [predicted: one expert off the
// A6000 (3,170,304 B against 3,072,000 B an expert and the granules' slack) and the tier's terms
// unchanged; the box's planner on this tree: as predicted, the old pins red on exactly the A6000's
// split and the tier's].
// PIN(2026-10-21): the A6000 243 on the first 3 layers and 242 on the rest, 11,619 experts (was 242
// on the first 41, 11,609), both cards 393 on the first 39 layers (was 29), the tier's 22,675,456,000
// B of experts (was 22,676,889,600) and 147,849,216 B of rounding (was 146,415,616); the host 5,721
// experts (was 5,731). The indexer projections' words (qwen4exp_meta's CARD_DENSE) take 18 dense
// granules (37,748,736 B) off the A6000 under an unmoved budget: plan (a)'s drafted row gains 10
// experts, and both cards' totals gain the same 10: the tier keeps its 7,236 experts, on other
// layers [derived: the planner on the file's tensor table over the A6000 and tier machines of this
// row with the draft's reserve of 2,847,926,444 B, the old row exactly under the old rule; the box's
// planner on this tree printed this one].
// PIN(2026-10-24): the A6000 243 on the first 5 layers (was 3), both cards 393 on the first 41
// (was 39), the tier's 22,674,944,000 B of experts (was 22,675,456,000) and 148,361,216 B of
// rounding (was 147,849,216). The store walk's arena holds no query rows or turned queries
// (`place::mtp_arena_bytes`, 4,718,592 B less): plan (a)'s drafted row gains 2 experts, both cards'
// totals the same 2, and the tier keeps its 7,236 experts on other layers [the box's planner on
// this tree printed this row].
// PIN(2026-10-24): HC's BF16 bottleneck and refusal narrow the A6000's split by one layer;
// the tier keeps 7,236 experts, with their types and granules moving with the split.
// PIN(2026-10-24): the A6000 242 on the first 47 layers and 241 on the rest, 11,615 experts (was 243
// on the first 5, 11,621), both cards 393 on the first 35 layers (was 41), the tier's 22,676,889,600 B
// of experts (was 22,674,944,000) and 146,415,616 B of rounding (was 148,361,216); the host 5,725
// experts (was 5,719). The GDN layers' carries (17,902,656 B of kv) take 6 experts off plan (a)'s
// drafted row and both cards' totals lose the same 6: the tier keeps its 7,236 experts, on other
// layers [derived: the planner on this tree over the file's tensor table (its headers) printed this
// row].
// PIN(2026-10-25): the combined HC and carry reserves move one expert off each card's prefix;
// the tier still holds 7,236 experts, with 22,677,401,600 B and 145,903,616 B of rounding.
// PIN(2026-10-25): the A6000 243 on the first 43 layers and 242 on the rest (was 242 on the first
// 46), both cards 394 on the first 31 layers (was 393 on the first 34). The ubatch arena's flash rows
// leave the stage's scratch, 100,663,296 B at 4,096 positions; the tier keeps its 7,236 experts, its
// bytes and rounding [derived: the planner on this tree over the pinned headers printed this row].
// PIN(2026-10-28): the A6000 244 on the first 23 layers and 243 on the rest (was 243 on the first
// 43), both cards 395 on the first 11 layers and 394 on the rest (was 394 on the first 31). The
// ubatch arena's query, β·α and one-row indexer rows leave the stage's scratch, 110,624,768 B at
// 4,096 positions; the tier keeps its 7,236 experts, its bytes and rounding [derived: the planner on
// this tree over the pinned headers printed this row].
// PIN(2026-10-29): the A6000 244 on the first 26 layers (was 23), both cards 395 on the first 14
// layers (was 11). The selecting layers' raw key rings leave the card's kv 12,549,120 B at 4,096
// (qwen4exp_meta's KV_AT); the tier keeps its 7,236 experts, its bytes and rounding [derived: the
// planner on this tree over the pinned headers printed this row].
// PIN(2026-10-29): the A6000 244 on the first 24 layers (was 26), both cards 395 on the first 12
// layers (was 14). The PLE site's NVFP4 planes add 5,898,240 B to the stage's scratch at 4,096
// positions; the tier keeps its 7,236 experts, its bytes and rounding [derived: the planner on this
// tree over the pinned headers printed this row].
// PIN(2026-10-30): the A6000 246 on the first 33 layers and 245 on the rest (was 244 on the first
// 24 and 243), both cards 397 on the first 21 layers and 396 on the rest (was 395 on the first 12),
// the tier's 22,676,889,600 B of experts and 146,415,616 B of rounding, as BP_PLAIN. The delta
// layers' one state lane and record and the BF16 stream buffer leave the room as in
// qwen4exp_meta's BP_PLAIN; the tier keeps its 7,236 experts [derived: the planner on this tree over
// the pinned headers printed this row].
// PIN(2026-10-30): the A6000 246 on the first 32 layers (was 33), both cards 397 on the first 20
// layers (was 21). The GDN layers' carries of 16 rows leave the card's kv 1,193,472 B
// (qwen4exp_meta's KV_AT); the tier keeps its 7,236 experts, its bytes and rounding [derived: the
// planner on this tree over the pinned headers printed this row].
// PIN(2026-11-10): the A6000 246 on the first 31 layers (was 32), both cards 397 on the first 17
// layers (was 20), the tier's 7,234 experts (was 7,236), 22,670,745,600 B of experts and
// 139,976,704 B of rounding. The drafted plan reserves its passes' heads before the experts
// (`placement::heads`: heads of 2 to 4 rows at the Q8_0 head of 248,320 rows, 10,485,760 B, five
// granules) out of every card's budget (`plan_routed_reserving` keeps a reserve on each card), the
// tier's too: the stage gives up one expert (3,072,000 B), the tier two (6,144,000 B of experts and
// 6,438,912 B of rounding: 12,582,912 B, six granules, the term's five and the slack of its last
// expert's granules) [derived: the planner on this tree printed this row, as the box's log
// did].
// PIN(2027-01-01): the A6000 249 on the first 44 layers and 248 on the rest (was 246 on the first
// 31), both cards 400 on the first 30 and 399 on the rest (was 397 on the first 17). The stage's
// dense part is one allocation (qwen4exp_meta's CARD_ROUNDING), 398,458,880 B less of its budget;
// the tier keeps its 7,234 experts, its bytes and rounding, on other layers [derived: as BP_PLAIN].
// PIN(2027-01-01): the A6000 253 on the first 38 layers and 252 on the rest, both cards
// 404 on the first 24 layers and 403 on the rest: the stage reads the target's token embedding on the
// host (qwen4exp_meta's CARD_TABLE); the tier keeps its 7,234 experts on other layers [derived: as
// BP_PLAIN].
// PIN(2027-01-01): the A6000 262 on the first 40 layers and 261 on the rest, both cards
// 413 on the first 26 layers and 412 on the rest: the stage's walk cuts its sets from one room; the tier
// keeps its 7,234 experts on other layers [derived: as BP_PLAIN].
const BP_DRAFTED: (u64, usize, u64, u64, usize, u64, u64, u64) =
    (262, 40, 261, 413, 26, 7_234, 22_670_745_600, 139_976_704);

/// Plan (b′) of the Qwen3.8 file with the shared draft (`place::machine_bp`
/// with `MtpInputs::card_bytes` as the A6000's reserve, `plan_mtp_with`
/// under `Experts::Card`): the A6000's counts, card bytes and headroom plan
/// (a)'s drafted plan's, its reserve the draft's card bytes, the draft's
/// plan (a)'s; the 3090 tier's per layer both cards' totals less the
/// A6000's, its expert and rounding bytes as predicted; a plan with the
/// draft on a machine that reserves nothing for it, or another amount, is
/// refused by name.
#[test]
#[ignore = "needs the Qwen3.8-Flash-Next shards and MTP files on the box (just gate-qwen4exp-meta)"]
fn hw_qwen4exp_bp_mtp_plan() {
    use model::arch::models::headpick::HeadSet;
    use model::arch::qwen35moe::place::{
        self, Experts, MtpInputs, PlaceError, PlanInputs, machine_bp, tier_batch,
    };
    use model::placement::PlanLevers;
    use model::placement::workstation::A6000;

    let mut o = String::new();
    let mut b: Vec<String> = Vec::new();
    let mut check = |o: &mut String, what: String, ok: bool| {
        let _ = writeln!(o, "{what}: {}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            b.push(what);
        }
    };
    let target = Split::open(Q38).unwrap_or_else(|e| panic!("open {Q38}: {e}"));
    let draft = Split::open(SHARED).unwrap_or_else(|e| panic!("open {SHARED}: {e}"));
    let mut inputs = PlanInputs::describe(&target).unwrap_or_else(|e| panic!("describe: {e}"));
    // The plans here hold the PLE table on the host whatever this machine's
    // memory reads: a room no host need passes, given, not read.
    inputs.room = (u64::MAX, model::placement::workstation::HostRead::Given);
    let mtp = MtpInputs::read(&draft, &target, &inputs, HeadSet::Full)
        .unwrap_or_else(|e| panic!("MtpInputs::read {SHARED}: {e}"));
    let (ctx, u) = (4096u64, 4096u64);
    let n = inputs.spec.layers.len();
    let stack = place::Stack::q8_blocks32(n);
    let levers = PlanLevers::default();
    let batch = tier_batch(&inputs.spec, u);
    let bytes = mtp
        .card_bytes(ctx)
        .unwrap_or_else(|e| panic!("card_bytes: {e}"));
    let machine = machine_bp(stack, u, Some(bytes), batch);
    // Plan (a)'s rule at the A6000's budget less the tier join's scratch
    // (`place::card_tier_join_bytes`), which plan (b′) adds to its scratch.
    let mut a_machine = place::machine_for_experts(A6000, stack, u, Experts::Card);
    a_machine.cards[0].scratch_bytes += place::card_tier_join_bytes(u);
    let a = inputs
        .plan_mtp_with(
            &a_machine,
            (ctx, UBATCH_PLANNED.min(ctx)),
            &levers,
            &mtp,
            Experts::Card,
        )
        .unwrap_or_else(|e| panic!("plan (a) with the draft: {e}"));
    let view = |p: &model::placement::Plan<'_>| {
        format!(
            "{:?}",
            (&p.rows, &p.cards, &p.host, p.nvme_bytes, &p.n_l, p.ctx_max)
        )
    };
    let (high, at_high, low, t_high, t_at_high, t_experts, t_bytes, t_rounding) = BP_DRAFTED;
    match inputs.plan_mtp_with(
        &machine,
        (ctx, UBATCH_PLANNED.min(ctx)),
        &levers,
        &mtp,
        Experts::Card,
    ) {
        Err(e) => check(
            &mut o,
            format!("plan (b′) with the draft refused: {e}"),
            false,
        ),
        Ok(m) => {
            let plan = &m.plan;
            let stage: Vec<u64> = (0..n)
                .map(|l| if l < at_high { high } else { low })
                .collect();
            let total: Vec<u64> = (0..n)
                .map(|l| if l < t_at_high { t_high } else { t_high - 1 })
                .collect();
            let tier_want: Vec<u64> = total.iter().zip(&stage).map(|(t, s)| t - s).collect();
            let tier = plan.tier_n_l.first().cloned().unwrap_or_default();
            let (s, sa, t) = (&plan.cards[0], &a.plan.cards[0], &plan.cards[1]);
            let stage_same = (s.dense_bytes, s.expert_bytes, s.rounding_bytes, s.kv_bytes)
                == (
                    sa.dense_bytes,
                    sa.expert_bytes,
                    sa.rounding_bytes,
                    sa.kv_bytes,
                )
                && plan.n_l == a.plan.n_l
                && m.headroom_bytes == a.headroom_bytes
                && view(&m.draft) == view(&a.draft)
                && s.reserve_bytes == m.draft_card_bytes() + m.arena_bytes
                && s.reserve_bytes == bytes;
            check(
                &mut o,
                format!(
                    "the A6000 {high} on the first {at_high}, {low} on the rest ({}: {:?}), plan \
                     (a)'s drafted counts, card bytes, headroom and draft plan, its reserve {} the \
                     draft's {bytes} ({stage_same}); headroom {} ((a) {})",
                    plan.n_l == stage,
                    plan.n_l,
                    s.reserve_bytes,
                    m.headroom_bytes,
                    a.headroom_bytes
                ),
                plan.n_l == stage && stage_same,
            );
            let held: u64 = tier.iter().sum();
            check(
                &mut o,
                format!(
                    "the 3090 tier: both cards {t_high} on the first {t_at_high}, {} on the rest, \
                     so the tier {tier:?} (want {tier_want:?}); {held} experts (want {t_experts}), \
                     expert bytes {} (want {t_bytes}), rounding {} (want {t_rounding}); host {} \
                     experts; tier headroom {}",
                    t_high - 1,
                    t.expert_bytes,
                    t.rounding_bytes,
                    plan.host.experts,
                    t.headroom_bytes
                ),
                tier == tier_want
                    && held == t_experts
                    && (t.expert_bytes, t.rounding_bytes) == (t_bytes, t_rounding)
                    && plan.host.experts
                        == n as u64 * inputs.model.experts - plan.n_l.iter().sum::<u64>() - held,
            );
        }
    }
    for (label, reserve) in [("none", None), ("one byte more", Some(bytes + 1))] {
        let wrong = machine_bp(stack, u, reserve, batch);
        let got = inputs.plan_mtp_with(
            &wrong,
            (ctx, UBATCH_PLANNED.min(ctx)),
            &levers,
            &mtp,
            Experts::Card,
        );
        check(
            &mut o,
            format!(
                "the draft on a tier machine reserving {label}: {:?}",
                got.as_ref().err().map(ToString::to_string)
            ),
            matches!(got, Err(PlaceError::DraftReserve { .. })),
        );
    }
    println!("{o}");
    assert!(
        b.is_empty(),
        "{} clause(s) failed:\n  {}",
        b.len(),
        b.join("\n  ")
    );
}

/// Real-file Qwen4-35B-A3B MTP check: both the standalone Q8_0 sidecar
/// (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, carrying its own global matrices and
/// `compress_ratios[40] == 4`) and the target's built-in in-file `blk.40.*`
/// (Q5_K requantized to Q8_0 in the plan, with `IQ4_NL` `token_embd` and
/// `Q6_K` `output`) read and plan with zero violations.
///
/// Set `QWEN4_TARGET` (e.g. `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`) and
/// optionally `QWEN4_MTP` (e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
#[test]
#[ignore = "needs real Qwen4-35B-A3B GGUF files (set QWEN4_TARGET and optionally QWEN4_MTP)"]
fn hw_qwen4_35b_mtp_plan() {
    use model::arch::models::headpick::HeadSet;
    use model::arch::qwen35moe::mtp::{BorrowedHead, mtp_in_file};
    use model::arch::qwen35moe::place::{MtpInputs, MtpLoad, PlanInputs};
    use model::placement::workstation::HostRead;

    let target_path = std::env::var("QWEN4_TARGET").expect("set QWEN4_TARGET");
    let target = Split::open(&target_path).unwrap_or_else(|e| panic!("open {target_path}: {e}"));
    let inputs = PlanInputs::describe_in(&target, (256u64 << 30, HostRead::Given))
        .expect("Qwen4-35B-A3B target describes");

    // 1. In-file `blk.40.*` inside the target GGUF.
    let in_spec = mtp_in_file(&target, &inputs.spec)
        .expect("mtp_in_file reads")
        .expect("Qwen4-35B-A3B target carries blk.40.*");
    let DraftSpec::Mtp(in_draft) = in_spec else {
        panic!("expected Mtp draft");
    };
    assert_eq!(in_draft.index, 40);
    assert_eq!(in_draft.hidden, 2048);
    assert!(matches!(in_draft.source, MtpSource::InFile { layer: 40 }));
    let in_mtp = MtpInputs::read(&target, &target, &inputs, HeadSet::Full)
        .expect("in-file Qwen4 MTP inputs read");
    assert_eq!(in_mtp.borrowed_head, BorrowedHead::Q6K);
    let in_requant = in_mtp
        .tensors
        .iter()
        .filter(|t| matches!(t.load, MtpLoad::RequantQ8(_)))
        .count();
    let in_bytes = in_mtp
        .card_bytes(8192)
        .expect("in-file Qwen4 MTP plans at ctx 8192");
    println!(
        "Qwen4 in-file blk.40: requant_tensors={in_requant} card_bytes@8k={in_bytes} ({:.2} GiB)",
        in_bytes as f64 / (1u64 << 30) as f64
    );
    assert!(in_bytes > 0);

    // 2. Standalone self-contained sidecar (`mtp-Qwen4-35B-A3B-Q8_0.gguf`).
    if let Ok(mtp_path) = std::env::var("QWEN4_MTP") {
        let draft = Split::open(&mtp_path).unwrap_or_else(|e| panic!("open {mtp_path}: {e}"));
        let sc_mtp = MtpInputs::read(&draft, &target, &inputs, HeadSet::Full)
            .expect("standalone Qwen4 MTP sidecar reads");
        assert_eq!(sc_mtp.draft.index, 40);
        assert_eq!(sc_mtp.draft.hidden, 2048);
        assert!(
            !sc_mtp
                .model
                .tensors
                .iter()
                .any(|t| t.name == "token_embd.weight" || t.name == "output.weight"),
            "sidecar global matrices must stay off card"
        );
        let sc_bytes = sc_mtp
            .card_bytes(8192)
            .expect("standalone Qwen4 MTP sidecar plans at ctx 8192");
        println!(
            "Qwen4 sidecar {mtp_path}: card_bytes@8k={sc_bytes} ({:.2} GiB)",
            sc_bytes as f64 / (1u64 << 30) as f64
        );
        assert!(sc_bytes > 0);
        // Requantized in-file Q5_K->Q8_0 and native Q8_0 sidecar have identical card footprint!
        assert_eq!(in_bytes, sc_bytes);
    }
}
