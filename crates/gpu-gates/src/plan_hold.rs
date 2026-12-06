//! A load held to its plan's card bytes: the one owner of the clauses that a plan counts what its
//! load allocates, for every serve gate whose seat prints a `load` record with `resident_bytes` and
//! a `need` record with its plan card's bytes.
//!
//! A serve gate reads a seat's default, its largest context and its refusal from one plan
//! function, so a term dropped from that plan moves all three together and the gate stays green:
//! round ctxladder, mutant B (the nemotron plan counting half its attention planes, 2026-12-06). A
//! plan that counts less than the load allocates is an out-of-memory at the edge on a user's card.
//! The one reading that does not come from the plan is the load's: `resident_bytes`, the model's own
//! tally of the device buffers it holds (`GpuModel::resident_bytes`: the weights, the body's stores,
//! scratch and prompt-pass rows, the heads' scratch and every parked slot). This module holds that
//! tally to the plan's terms (`CardTotals::terms`) for the same card at the context the load took,
//! in two clauses.
//!
//! **The band** ([`judge`]). The plan's terms are of two kinds. [`counted`] sums the four that are
//! formulas of what the load uploads and allocates: `dense`, `experts`, `kv` and `stage_rows`. The
//! rest are figures the plan sets aside rather than readings of the load: `rounding` (the
//! allocator's granules, which a tally of requested sizes does not include), `context` (512 MiB
//! [assumed]: module images and the driver's growth), `scratch` (64 MiB [assumed]: every buffer the
//! formulas do not price), and `reserves`, `prompt`, `ring` and `graphs` (what later phases make). So
//!
//! ```text
//! counted <= resident <= the plan's card bytes (every term) - context
//! ```
//!
//! The upper side is the plan's own count, the `need` record's card bytes, less its `context` term
//! ([`Judged::ceiling`]): a load that holds more than its plan counts is an out-of-memory at the
//! edge. The `context` term (512 MiB [assumed]) is the module images and the driver's growth,
//! which are no buffer of the load's tally, so no tally can hold it: leaving it in the upper side
//! a table of 282,591,232 B (Nemotron Nano) and one of 492,106,752 B (Inkling 2), which the
//! whole-card loads put on the card and the plan then left on the host, pass unseen inside it
//! (round tokplan, 2026-12-06; the plan counts them on the card since, `Place::machine_whole`). The lower side is the plan counting formula bytes the load does not hold,
//! which costs context the card could carry. The slack between the two is the other set-aside
//! terms, a figure the plan prints and this module never sets: the band is loose by what the plan
//! sets aside beyond what the load holds beside its formulas, and the second clause carries what
//! the band cannot.
//!
//! **The slope** ([`grows`]). A band cannot see a formula wrong by less than the set-aside terms.
//! The bytes a load makes by position are the plan's `kv` and `stage_rows` formulas' by contract
//! (`KvBytes::layer_bytes`: every byte the body makes by position is in them), so two loads of the
//! same seat at two contexts differ by exactly what the plan's formulas differ by: a position's
//! cost halved in the plan reads as a slope off by half the cache, whatever the constant parts
//! hold. No slack: the two sides are equal or the clause is red.
//!
//! **A pass the card's room sets** ([`with_pass`]). A load whose prompt pass takes the card's room
//! (the `nemotron_h_moe` whole-card load: the largest pass of at most `PASS_ROWS_MAX` rows whose
//! buffers fit what the weights and stores leave) holds more than the plan's `prompt` term, which
//! keeps only the least rows (`place::pass_reserve_bytes`), and by a figure that moves with the
//! context until the rows reach their cap. Such a gate replaces the plan's `prompt` term by the
//! bytes of the pass it computes from the kernels' widths (`place::pass_bytes`, which `Prompt::new`
//! holds the allocated buffers to) before it judges, and puts the slope's lesser load at a context
//! whose pass has the rows of the greater one's, so the pass cancels in the difference.
//!
//! What neither reads: the device's own free bytes (`card_made::CardMade`, which the seats that
//! print `card bytes` records are held to by `serve_client::card_bytes_hold_at_max_ctx`); a seat
//! that prints them takes that arm in one call, and a gate that attaches there needs no clause of
//! this module's.

use model::placement::CardTotals;

/// The bytes of `totals` that are formulas of what a load uploads and allocates: the dense
/// weights, the card's routed experts, the cache's stores and the stage's rows beside them. A sum
/// past u64 reads `u64::MAX`.
#[must_use]
pub fn counted(totals: &CardTotals) -> u64 {
    [
        totals.dense_bytes,
        totals.expert_bytes,
        totals.kv_bytes,
        totals.stage_rows_bytes,
    ]
    .iter()
    .fold(0u64, |a, &b| a.saturating_add(b))
}

/// One load against its plan card: the tally the load printed, the plan's four formulas
/// ([`counted`]) and the plan's whole count for the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Judged {
    /// The load record's `resident_bytes`.
    pub resident: u64,
    /// [`counted`] of the plan card's totals.
    pub counted: u64,
    /// The plan card's bytes, every term (`CardTotals::bytes`): the `need` record's.
    pub total: u64,
    /// The plan's `context` term: bytes of the card no tally of buffers holds ([`Judged::ceiling`]).
    pub context: u64,
    /// The four formulas [`counted`] sums, as the plan counts them: `dense`, `experts`, `kv`,
    /// `stage_rows`.
    pub formulas: [u64; 4],
    /// Every term of the plan card by name (`CardTotals::terms`), the formulas among them: the
    /// line prints the ones the plan sets aside, so a gap names the term it is in.
    pub terms: [(&'static str, u64); 11],
}

/// `resident` (a load record's `resident_bytes`) against the plan card `totals` it loaded by.
#[must_use]
pub fn judge(resident: u64, totals: &CardTotals) -> Judged {
    Judged {
        resident,
        counted: counted(totals),
        total: totals.bytes(),
        context: totals.context_bytes,
        formulas: [
            totals.dense_bytes,
            totals.expert_bytes,
            totals.kv_bytes,
            totals.stage_rows_bytes,
        ],
        terms: totals.terms(),
    }
}

/// `totals` with its `prompt` term replaced by `made` bytes: the plan card as it reads when the
/// load's prompt pass is the figure a gate computes (a pass the card's room sets) rather than the
/// plan's reserve. Every other term is the plan's, so [`counted`] is unchanged and `bytes()` moves
/// by `made - prompt`.
#[must_use]
pub fn with_pass(totals: &CardTotals, made: u64) -> CardTotals {
    CardTotals {
        prompt_bytes: made,
        ..totals.clone()
    }
}

impl Judged {
    /// The most a tally of the load's buffers can hold inside the plan's count: its card bytes
    /// less the `context` term, which is no buffer.
    #[must_use]
    pub fn ceiling(&self) -> u64 {
        self.total.saturating_sub(self.context)
    }

    /// The bytes the load holds past what the plan counts on the card ([`Judged::ceiling`]);
    /// `None` within.
    #[must_use]
    pub fn past(&self) -> Option<u64> {
        let ceiling = self.ceiling();
        (self.resident > ceiling).then(|| self.resident - ceiling)
    }

    /// The formula bytes the plan counts that the load does not hold; `None` where the load holds
    /// them.
    #[must_use]
    pub fn short(&self) -> Option<u64> {
        (self.counted > self.resident).then(|| self.counted - self.resident)
    }

    /// The bytes the plan sets aside beside its four formulas (every other term).
    #[must_use]
    pub fn set_aside(&self) -> u64 {
        self.total.saturating_sub(self.counted)
    }

    /// The bytes the load holds beside the plan's four formulas; negative where the plan counts
    /// more formula bytes than the load holds.
    #[must_use]
    pub fn beside(&self) -> i128 {
        i128::from(self.resident) - i128::from(self.counted)
    }

    /// Whether the load is inside `counted <= resident <= total - context`.
    #[must_use]
    pub fn holds(&self) -> bool {
        self.past().is_none() && self.short().is_none()
    }

    /// The terms the plan sets aside beside its four formulas, the nonzero ones, as
    /// `name bytes` each.
    #[must_use]
    pub fn set_aside_terms(&self) -> String {
        const FORMULAS: [&str; 4] = ["dense", "experts", "kv", "stage_rows"];
        self.terms
            .iter()
            .filter(|(name, bytes)| *bytes > 0 && !FORMULAS.contains(name))
            .map(|(name, bytes)| format!("{name} {bytes}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The reading as one line, for the gate's output.
    #[must_use]
    pub fn line(&self) -> String {
        let [dense, experts, kv, rows] = self.formulas;
        format!(
            "the load holds {} B; the plan counts {} B on the card ({} B of them the context \
             term, which no tally holds), {} B of them the formulas \
             (dense {dense}, experts {experts}, kv {kv}, stage_rows {rows}) and {} B set aside \
             ({}): the load holds {} B beside the formulas, {}",
            self.resident,
            self.total,
            self.context,
            self.counted,
            self.set_aside(),
            self.set_aside_terms(),
            self.beside(),
            match (self.past(), self.short()) {
                (Some(p), _) => format!("{p} B PAST the plan"),
                (_, Some(s)) => format!("{s} B of the plan's formulas the load does not hold"),
                _ => format!(
                    "{} B of the plan's count unspent",
                    self.ceiling() - self.resident
                ),
            }
        )
    }
}

/// Two loads of one seat at two contexts against the plan's formulas at each: what the load grew
/// by, and what the formulas grew by, between the contexts (`lo` the lesser).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slope {
    /// The two contexts, lesser first.
    pub ctx: (u64, u64),
    /// The loads' tallies' difference, `resident(hi) - resident(lo)`.
    pub grew: i128,
    /// The plan formulas' difference, `counted(hi) - counted(lo)`.
    pub counted: i128,
}

/// The slope of the loads `lo` and `hi`, each `(ctx, resident bytes, plan card at that ctx)`.
#[must_use]
pub fn grows(lo: (u64, u64, &CardTotals), hi: (u64, u64, &CardTotals)) -> Slope {
    let diff = |a: u64, b: u64| i128::from(b) - i128::from(a);
    Slope {
        ctx: (lo.0, hi.0),
        grew: diff(lo.1, hi.1),
        counted: diff(counted(lo.2), counted(hi.2)),
    }
}

impl Slope {
    /// Whether the load grew as the plan's formulas count.
    #[must_use]
    pub fn holds(&self) -> bool {
        self.grew == self.counted
    }

    /// The reading as one line, for the gate's output.
    #[must_use]
    pub fn line(&self) -> String {
        let positions = i128::from(self.ctx.1) - i128::from(self.ctx.0);
        format!(
            "from {} to {} positions the load grew by {} B and the plan's formulas by {} B: {}",
            self.ctx.0,
            self.ctx.1,
            self.grew,
            self.counted,
            if self.holds() {
                "the same".to_owned()
            } else {
                format!(
                    "{} B apart over {positions} positions (the load {} the plan)",
                    (self.grew - self.counted).abs(),
                    if self.grew > self.counted {
                        "grows faster than"
                    } else {
                        "grows slower than"
                    }
                )
            }
        )
    }
}

/// The bytes the plan put on card `index` in a `need` record's `cards` list (`name:bytes` each,
/// stage cards then tiers; `crate::need::of_with`), refused by name where the list has no such
/// card or its entry names no bytes. A card's name may hold a colon, so the bytes are what follows
/// the last one.
pub fn need_card_bytes(cards: &[&str], index: usize) -> Result<u64, String> {
    let entry = cards.get(index).ok_or_else(|| {
        format!(
            "the need record's cards {cards:?} name no card {index}: the plan card the load is held to"
        )
    })?;
    let (_, bytes) = entry
        .rsplit_once(':')
        .ok_or_else(|| format!("the need record's card {entry:?} is not name:bytes"))?;
    bytes
        .parse()
        .map_err(|e| format!("the need record's card {entry:?} names no bytes: {e}"))
}

/// Whether the gate's own plan is the one the server printed: the gate recomputes the plan at
/// the load's context to read its terms, so its card bytes must be the `need` record's before its
/// terms are a reading of that server's plan. The line says which of the two a mismatch is.
#[must_use]
pub fn same_plan(totals: &CardTotals, need_bytes: u64) -> (bool, String) {
    let mine = totals.bytes();
    (
        mine == need_bytes,
        format!(
            "the gate's plan puts {mine} B on the card, the server's need record {need_bytes} B"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card whose four formulas and scratch are the arguments and whose six other terms
    /// (rounding, context, reserves, prompt, ring, graphs) are each `others`.
    fn totals(
        dense: u64,
        experts: u64,
        kv: u64,
        rows: u64,
        scratch: u64,
        others: u64,
    ) -> CardTotals {
        CardTotals {
            dense_bytes: dense,
            expert_bytes: experts,
            rounding_bytes: others,
            experts: 0,
            kv_bytes: kv,
            stage_rows_bytes: rows,
            scratch_bytes: scratch,
            context_bytes: others,
            reserve_bytes: others,
            prompt_bytes: others,
            ring_bytes: others,
            ring_half: 0,
            graph_bytes: others,
            headroom_bytes: 0,
        }
    }

    /// The four formulas are summed and nothing else: the terms that are figures, not formulas,
    /// do not move the count.
    #[test]
    fn counted_is_the_four_formulas() {
        let t = totals(1000, 400, 300, 20, 64, 7_000_000);
        assert_eq!(counted(&t), 1720);
        assert_eq!(counted(&totals(0, 0, 0, 0, 0, 5)), 0);
        assert_eq!(counted(&totals(u64::MAX, 1, 0, 0, 0, 0)), u64::MAX);
    }

    /// The band is `counted <= resident <= the plan's card bytes - context`, both edges inside it.
    #[test]
    fn the_band_is_counted_to_the_plans_bytes_less_context() {
        // counted 1720, scratch 64 and six other terms of 10: the plan's bytes 1844, its context
        // term 10 of them, so the most a tally can hold is 1834.
        let t = totals(1000, 400, 300, 20, 64, 10);
        assert_eq!(t.bytes(), 1844);
        assert_eq!(judge(1750, &t).ceiling(), 1834);
        for (resident, holds) in [
            (1719, false),
            (1720, true),
            (1800, true),
            (1834, true),
            (1835, false),
            (1844, false),
        ] {
            assert_eq!(judge(resident, &t).holds(), holds, "resident {resident}");
        }
        let past = judge(1860, &t);
        assert_eq!((past.past(), past.short()), (Some(26), None));
        let short = judge(1700, &t);
        assert_eq!((short.past(), short.short()), (None, Some(20)));
        assert_eq!(judge(1750, &t).beside(), 30);
        assert_eq!(judge(1700, &t).beside(), -20);
        assert_eq!(judge(1750, &t).set_aside(), 124);
    }

    /// A plan term halved (the KV planes) moves a load past its plan when the halved bytes are
    /// more than the set-aside terms leave, and not when they are fewer: the band sees an error
    /// as large as its slack, and the slope sees the rest.
    #[test]
    fn a_halved_term_is_past_when_it_is_more_than_the_slack() {
        // The plan sets 100 B aside (64 scratch and six others of 6), 6 of them the context term
        // no tally holds; the load holds 20 B beside the formulas, so 74 B are unspent.
        let make = |kv: u64| totals(10_000, 0, kv, 0, 64, 6);
        let planes = 4_000;
        let resident = 10_000 + planes + 20;
        let healthy = judge(resident, &make(planes));
        assert!(healthy.holds(), "{}", healthy.line());
        assert_eq!(healthy.set_aside(), 100);
        let seen = judge(resident, &make(planes / 2));
        assert_eq!(seen.past(), Some(planes / 2 - 74));
        assert!(seen.line().contains("PAST the plan"), "{}", seen.line());
        // A halved term of 50 B is inside the 74 B the plan leaves unspent.
        let small = 100;
        let resident = 10_000 + small + 20;
        assert!(judge(resident, &make(small)).holds());
        assert!(
            judge(resident, &make(small / 2)).holds(),
            "a 50 B error is inside the band's slack"
        );
    }

    /// A table the whole-card load puts on the card and the plan leaves on the host (round tokplan,
    /// 2026-12-06: Nemotron Nano's 282,591,232 B, measured on the box's RTX 5090 at ctx 262,144) is
    /// no formula of the plan, and the plan's assumed context term (536,870,912 B) is larger than the
    /// table: under an upper edge of the plan's whole count the load stood inside it, with the
    /// context term hiding the table. The upper edge less the context term sees it. Nano's real
    /// terms: formulas 6,933,183,744 B (dense 2,546,652,416, kv 4,386,531,328), rounding 74,787,584,
    /// scratch 67,108,864, context 536,870,912, prompt 235,526,260; the load 7,453,893,112 B.
    #[test]
    fn a_table_the_plan_leaves_on_the_host_is_not_hidden_by_the_context_term() {
        let nano = CardTotals {
            dense_bytes: 2_546_652_416,
            expert_bytes: 0,
            rounding_bytes: 74_787_584,
            experts: 0,
            kv_bytes: 4_386_531_328,
            stage_rows_bytes: 0,
            scratch_bytes: 67_108_864,
            context_bytes: 536_870_912,
            reserve_bytes: 0,
            prompt_bytes: 235_526_260,
            ring_bytes: 0,
            ring_half: 0,
            graph_bytes: 0,
            headroom_bytes: 0,
        };
        assert_eq!(nano.bytes(), 7_847_477_364);
        let with_table = judge(7_453_893_112, &nano);
        assert!(
            nano.bytes() >= with_table.resident,
            "inside the plan's whole count, which is the band this module held until round tokplan"
        );
        assert_eq!(with_table.past(), Some(143_286_660));
        assert!(!with_table.holds(), "{}", with_table.line());
        assert!(
            with_table.line().contains("143286660 B PAST the plan"),
            "{}",
            with_table.line()
        );
        // The load without the table (the plan's own dense formula) is inside it, 139,304,572 B
        // of the plan's count unspent: the rounding and scratch less 2,591,876 B of step scratch.
        let without = judge(7_453_893_112 - 282_591_232, &nano);
        assert!(without.holds(), "{}", without.line());
        assert_eq!(without.ceiling() - without.resident, 139_304_572);
        // The plan counting the table on the card (dense 2,829,243,648 B, rounding as before)
        // holds the load with the same unspent bytes.
        let counted = CardTotals {
            dense_bytes: 2_546_652_416 + 282_591_232,
            ..nano
        };
        let plan_b = judge(7_453_893_112, &counted);
        assert!(plan_b.holds(), "{}", plan_b.line());
        assert_eq!(plan_b.ceiling() - plan_b.resident, 139_304_572);
    }

    /// The line names the terms the plan sets aside beside its formulas, the nonzero ones, in the
    /// order of `CardTotals::terms`, so a gap reads as the term it is in: the four formulas and
    /// the zero terms are not among them.
    #[test]
    fn the_line_names_the_terms_set_aside() {
        let t = totals(1000, 400, 300, 20, 64, 10);
        let j = judge(1750, &t);
        assert_eq!(
            j.set_aside_terms(),
            "rounding 10, scratch 64, context 10, reserves 10, prompt 10, ring 10, graphs 10"
        );
        assert!(
            j.line().contains(&format!(
                "{} B set aside ({})",
                j.set_aside(),
                j.set_aside_terms()
            )),
            "{}",
            j.line()
        );
        // A card that sets only scratch aside names only scratch.
        let only = judge(1750, &totals(1000, 400, 300, 20, 64, 0));
        assert_eq!(only.set_aside_terms(), "scratch 64");
        assert_eq!(judge(1750, &totals(1, 1, 1, 1, 0, 0)).set_aside_terms(), "");
    }

    /// The slope is exact: loads at two contexts differ by what the plan's formulas differ by,
    /// whatever constant parts the load and the plan hold; a position's cost off by one byte is
    /// red, in either direction.
    #[test]
    fn the_slope_is_exact() {
        // 8 B a position in the formulas, 3 B of constants in the load the plan does not count.
        let at = |ctx: u64, per_pos: u64| totals(1_000, 0, 100 + per_pos * ctx, 0, 64, 6);
        let load = |ctx: u64| 1_000 + 100 + 8 * ctx + 3;
        let (lo, hi) = (at(1024, 8), at(98_304, 8));
        let healthy = grows((1024, load(1024), &lo), (98_304, load(98_304), &hi));
        assert!(healthy.holds(), "{}", healthy.line());
        assert_eq!(healthy.grew, 8 * 97_280);
        assert!(healthy.line().contains("the same"), "{}", healthy.line());
        // The plan counts 4 B a position: half the cache.
        let (lo, hi) = (at(1024, 4), at(98_304, 4));
        let halved = grows((1024, load(1024), &lo), (98_304, load(98_304), &hi));
        assert!(!halved.holds());
        assert_eq!(halved.grew - halved.counted, 4 * 97_280);
        assert!(
            halved
                .line()
                .contains("the load grows faster than the plan"),
            "{}",
            halved.line()
        );
        // The plan counts 9 B a position: one byte over, still red.
        let (lo, hi) = (at(1024, 9), at(98_304, 9));
        let over = grows((1024, load(1024), &lo), (98_304, load(98_304), &hi));
        assert!(!over.holds());
        assert!(
            over.line().contains("the load grows slower than the plan"),
            "{}",
            over.line()
        );
    }

    /// The pass the load makes replaces the plan's `prompt` term and nothing else: the formulas
    /// are unchanged, the plan's bytes move by the difference, and a load that many bytes past
    /// the plan's reserve holds.
    #[test]
    fn a_pass_the_room_sets_replaces_the_prompt_term() {
        // counted 1720, scratch 64, six others of 10 (prompt among them): 1844.
        let t = totals(1000, 400, 300, 20, 64, 10);
        let elastic = with_pass(&t, 510);
        assert_eq!(counted(&elastic), counted(&t));
        assert_eq!(elastic.prompt_bytes, 510);
        assert_eq!(elastic.bytes(), 1844 - 10 + 510);
        assert_eq!(elastic.context_bytes, t.context_bytes);
        // 400 B of pass past the plan's reserve: the plan's own count refuses the load, the
        // elastic one holds it, and one byte past its edge (the count less the context term's 10
        // B, 1844 + 490) is past.
        assert!(judge(1844 + 400, &t).past().is_some());
        assert!(judge(1844 + 400, &elastic).holds());
        assert!(judge(1844 + 490, &elastic).holds());
        assert_eq!(judge(1844 + 491, &elastic).past(), Some(1));
    }

    /// The need record's card list: the bytes after the last colon, a name with a colon whole,
    /// and a missing card or entry named.
    #[test]
    fn need_card_bytes_reads_the_entry() {
        assert_eq!(need_card_bytes(&["A6000:123", "tier0:9"], 0), Ok(123));
        assert_eq!(need_card_bytes(&["A6000:123", "tier0:9"], 1), Ok(9));
        assert_eq!(need_card_bytes(&["RTX:5090:77"], 0), Ok(77));
        assert!(
            need_card_bytes(&["A6000:123"], 1)
                .unwrap_err()
                .contains("no card 1")
        );
        assert!(
            need_card_bytes(&["A6000"], 0)
                .unwrap_err()
                .contains("not name:bytes")
        );
        assert!(
            need_card_bytes(&["A6000:x"], 0)
                .unwrap_err()
                .contains("no bytes")
        );
    }

    /// The gate's plan is the server's only where the card bytes are equal.
    #[test]
    fn same_plan_compares_the_card_bytes() {
        let t = totals(1000, 0, 0, 0, 0, 0);
        assert_eq!(t.bytes(), 1000);
        assert!(same_plan(&t, 1000).0);
        let (same, line) = same_plan(&t, 1001);
        assert!(!same);
        assert!(line.contains("1000") && line.contains("1001"), "{line}");
    }
}
