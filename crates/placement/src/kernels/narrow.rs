//! The launches of a dense site over at most [`COLS`] rows of its input, and the quantized form of
//! those rows each launch reads.
//!
//! Two launches run such a site: its type's own gemv ([`by_name`], `bloomery_gpu::site::ByName`), and
//! one over the rows of several weights at once ([`one_launch`], `bloomery_gpu::joined_gemv`), which
//! past one row also runs a whole weight. They read the same rows in different forms ([`Act`]), and a
//! load makes the forms before its first launch.
//!
//! One rule a launch, here: the launch picks by it, and [`Forms`] is what the rules read over a load's
//! sites, so a launch reads no form the load did not make. A launch added to a site's choices states
//! what it reads here, and [`Forms`] holds it.

use gguf::GgmlType;

use super::{SiteAct, dense, q8_act_bytes};

/// The most rows of these launches.
pub const COLS: usize = 8;

/// The columns a place of the interleaved form holds, a bank of places; a second bank holds the columns
/// past them, up to [`COLS`].
pub const INTERLEAVED_COLS: usize = 4;

const _: () = assert!(COLS == 2 * INTERLEAVED_COLS);

/// The most weights one launch walks.
pub const RUNS: usize = 5;

/// The types whose gemv past one row reads the interleaved form (`bloomery_gpu::cols4`, whose entries the
/// build holds to this list), from the count [`beside_from`] says.
pub const INTERLEAVED: [GgmlType; 13] = [
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_XS,
    GgmlType::Q2_K,
    GgmlType::Q2_0,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
];

/// The block-quantized types whose rows the one launch over several weights walks
/// (`bloomery_gpu::joined_gemv`, whose forms the build holds to this list). It walks BF16 rows beside
/// them.
pub const WALKED: [GgmlType; 10] = [
    GgmlType::Q4_K,
    GgmlType::Q2_K,
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_XS,
];

/// The values of a super-block, whose multiples the block-quantized walks take.
const SUPER_BLOCK: u64 = 256;

/// Whether `ty` is one of `list`.
#[must_use]
pub const fn among(ty: GgmlType, list: &[GgmlType]) -> bool {
    let mut i = 0;
    while i < list.len() {
        if list[i].as_u32() == ty.as_u32() {
            return true;
        }
        i += 1;
    }
    false
}

/// The fewest rows a weight of type `ty` reads side by side; `None` for a type that reads none so. Two,
/// but for IQ2_XS: side by side it takes 3 to 8 % longer than its own columns at two rows and 17 to 20 %
/// less at four (17,408 rows of 5,120 values and 5,120 of 17,408, RTX 5090, `bench_picks`' `kcal dense`
/// rows). Three, which no run has timed, goes with four: the columns' time grows by the row, the other's
/// hardly.
#[must_use]
pub const fn beside_from(ty: GgmlType) -> Option<usize> {
    if !among(ty, &INTERLEAVED) {
        return None;
    }
    Some(match ty {
        GgmlType::IQ2_XS => 3,
        _ => 2,
    })
}

/// A quantized form of a launch's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// The q8_1 columns one after another (`Q8Act`), made for this many of them and no other count.
    Columns(usize),
    /// Up to this many q8_1 columns side by side (`Q8Cols`), [`INTERLEAVED_COLS`] in each bank.
    Interleaved(usize),
}

impl Act {
    /// Card bytes of the form for rows of `k` values.
    #[must_use]
    pub const fn bytes(self, k: u64) -> u64 {
        match self {
            Act::Columns(m) => q8_act_bytes(m as u64, k),
            Act::Interleaved(cols) => {
                let n_sb = k / SUPER_BLOCK;
                let n_grp = n_sb.div_ceil(4);
                let banks = (cols / INTERLEAVED_COLS) as u64;
                // A bank begins whole groups of four super-blocks behind the one before.
                let blocks = 4 * n_grp * (banks - 1) + n_sb;
                4 * INTERLEAVED_COLS as u64 * (256 * n_grp * banks + (8 + 2) * blocks)
            }
        }
    }
}

/// How far past one row a device's launches read the interleaved form (`Gpu::beside`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Beside {
    /// At no row count: a device that asks its memory for each row ahead (an integrated one), whose
    /// entries read the columns one after another.
    Never,
    /// Over the columns of one bank.
    OneBank,
    /// Over those of one bank or two.
    TwoBanks,
}

impl Beside {
    /// The most rows such a launch takes.
    #[must_use]
    pub const fn rows(self) -> usize {
        match self {
            Beside::Never => 1,
            Beside::OneBank => INTERLEAVED_COLS,
            Beside::TwoBanks => COLS,
        }
    }

    /// This, over the columns of one bank at most.
    #[must_use]
    pub const fn one_bank(self) -> Beside {
        match self {
            Beside::Never => Beside::Never,
            Beside::OneBank | Beside::TwoBanks => Beside::OneBank,
        }
    }
}

/// The form a weight of type `ty`'s own gemv reads over `m` (1..=[`COLS`]) rows on a device of
/// `beside`; `None` for one that reads no q8_1 rows. The interleaved one has the device's room at
/// every `m`, so a width holds one.
#[must_use]
pub fn by_name(ty: GgmlType, m: usize, beside: Beside) -> Option<Act> {
    if dense(ty)?.reads() != SiteAct::Q8x128 {
        return None;
    }
    let side_by_side = beside_from(ty).is_some_and(|from| (from..=beside.rows()).contains(&m));
    Some(if side_by_side {
        Act::Interleaved(beside.rows())
    } else {
        Act::Columns(m)
    })
}

/// What a site's launch reads on a load that may hold its rows as BF16 pairs too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    /// A quantized form, by the weight's own gemv.
    Act(Act),
    /// The BF16 pairs, by the tensor-core tile.
    Pairs,
}

/// What a weight of type `ty` reads over `m` (1..=[`COLS`]) rows on a device of `beside` and a load
/// whose tile takes it from `tile` rows on (`None`: at no count); `None` for one that reads neither.
/// Side by side a weight is read and decoded once for a bank of rows, as the tile reads it once for
/// all of a pass's, and a row keeps its step's bits, which the tile rounds: so the rows of one bank
/// stand side by side from the type's count on ([`beside_from`]), and the tile has the counts past the
/// bank, and those before the type's where `tile` is as low.
#[must_use]
pub fn by_name_or_tile(
    ty: GgmlType,
    m: usize,
    beside: Beside,
    tile: Option<usize>,
) -> Option<Reads> {
    match by_name(ty, m, beside.one_bank()) {
        Some(act @ Act::Interleaved(_)) => Some(Reads::Act(act)),
        _ if tile.is_some_and(|from| m >= from) => Some(Reads::Pairs),
        act => act.map(Reads::Act),
    }
}

/// Whether one launch over every weight of a site runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OneLaunch {
    /// Each weight runs its own gemv.
    Never,
    /// Where the BF16 words among them and the rows lie on the vector walk's alignment, which the
    /// addresses decide at the launch: a load holds the forms of both.
    Aligned,
    Always,
}

/// Whether one launch runs `m` rows over the weights `runs` of a site, each its type and the values
/// of its rows: weights of one width, every one of which it walks, a quantized one among them, no more
/// than [`RUNS`]. One row over one weight is that weight's own gemv's.
#[must_use]
pub fn one_launch(runs: impl IntoIterator<Item = (GgmlType, u64)>, m: usize) -> OneLaunch {
    let (mut n, mut width, mut quantized, mut words) = (0, 0, false, false);
    for (ty, k) in runs {
        if n == 0 {
            width = k;
        }
        n += 1;
        let walked = among(ty, &WALKED);
        let whole = k > 0 && k.is_multiple_of(SUPER_BLOCK) && k == width;
        if n > RUNS || !whole || !(walked || ty == GgmlType::BF16) {
            return OneLaunch::Never;
        }
        quantized |= walked;
        words |= !walked;
    }
    match (quantized && (n > 1 || m > 1), words) {
        (false, _) => OneLaunch::Never,
        (true, true) => OneLaunch::Aligned,
        (true, false) => OneLaunch::Always,
    }
}

/// The forms written over one input so far, for launches that share them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Written {
    columns: Option<usize>,
    interleaved: Option<usize>,
}

impl Written {
    /// These and `act`.
    #[must_use]
    pub const fn with(self, act: Act) -> Written {
        match act {
            Act::Columns(m) => Written {
                columns: Some(m),
                ..self
            },
            Act::Interleaved(cols) => Written {
                interleaved: Some(cols),
                ..self
            },
        }
    }

    /// Whether `act` is among them.
    #[must_use]
    pub fn holds(self, act: Act) -> bool {
        match act {
            Act::Columns(m) => self.columns == Some(m),
            Act::Interleaved(cols) => self.interleaved == Some(cols),
        }
    }
}

/// The form a launch before a weight's own gemv writes in the quantizer's place, and the word to that
/// gemv that it is written: the form [`by_name`] says the gemv reads, and no other. `None` where the
/// gemv reads no q8_1 rows.
#[must_use]
pub fn filled(ty: GgmlType, m: usize, beside: Beside) -> Option<(Act, Written)> {
    let act = by_name(ty, m, beside)?;
    Some((act, Written::default().with(act)))
}

/// The quantized forms a load's launches of up to so many rows read, each with the values of its rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Forms(Vec<(Act, u64)>);

impl Forms {
    /// What the own gemvs of weights of these types and widths read over 1 to `cols` rows.
    #[must_use]
    pub fn by_name(
        weights: impl IntoIterator<Item = (GgmlType, u64)>,
        cols: usize,
        beside: Beside,
    ) -> Forms {
        let mut forms = Forms::default();
        for w in weights {
            forms.wants_by_name(w, 1..=cols, beside);
        }
        forms
    }

    /// What the launches of sites joined or whole (`bloomery_gpu::joined::JoinedSites`), each its
    /// weights in row order, read over 1 to `cols` rows: the one launch's where one runs the site, the
    /// weights' own where none may.
    #[must_use]
    pub fn joined<'s>(
        sites: impl IntoIterator<Item = &'s [(GgmlType, u64)]>,
        cols: usize,
        beside: Beside,
    ) -> Forms {
        let mut forms = Forms::default();
        for site in sites {
            for m in 1..=cols {
                let one = one_launch(site.iter().copied(), m);
                if one != OneLaunch::Never {
                    forms.wants(Act::Columns(m), site[0].1);
                }
                if one != OneLaunch::Always {
                    for &w in site {
                        forms.wants_by_name(w, m..=m, beside);
                    }
                }
            }
        }
        forms
    }

    fn wants_by_name(
        &mut self,
        (ty, k): (GgmlType, u64),
        rows: std::ops::RangeInclusive<usize>,
        beside: Beside,
    ) {
        for m in rows {
            if let Some(act) = by_name(ty, m, beside) {
                self.wants(act, k);
            }
        }
    }

    fn wants(&mut self, act: Act, k: u64) {
        if !self.holds(act, k) {
            self.0.push((act, k));
        }
    }

    /// Whether the load makes `act` for rows of `k` values.
    #[must_use]
    pub fn holds(&self, act: Act, k: u64) -> bool {
        self.0.contains(&(act, k))
    }

    /// The forms, each with the values of its rows.
    pub fn iter(&self) -> impl Iterator<Item = (Act, u64)> {
        self.0.iter().copied()
    }

    /// Card bytes of the forms.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.iter().map(|(act, k)| act.bytes(k)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: u64 = 3072;

    const BESIDE: [Beside; 3] = [Beside::Never, Beside::OneBank, Beside::TwoBanks];

    /// Every type a dense site runs in, and one no launch reads.
    fn types() -> impl Iterator<Item = GgmlType> {
        (gguf::QROWS.iter().map(|r| r.ty)).filter(|&ty| dense(ty).is_some())
    }

    /// An interleaved type's rows past the first stand side by side as far as the device reads them so, in
    /// one form, but IQ2_XS's two, which its own columns read; no other type's do. Mutants:
    /// [`Beside::rows`] of two banks [`INTERLEAVED_COLS`]: IQ1_S at 2 rows has room for four;
    /// [`beside_from`] 2 for every type: IQ2_XS at 2 rows; 3 for every type: Q2_K at 2; 4 for IQ2_XS:
    /// at 3.
    #[test]
    fn rows_stand_side_by_side_up_to_the_devices_count() {
        for ty in types() {
            for beside in BESIDE {
                for m in 1..=COLS {
                    let want = match (m, beside) {
                        (2..=4, Beside::OneBank) => Some(Act::Interleaved(4)),
                        (2..=8, Beside::TwoBanks) => Some(Act::Interleaved(8)),
                        _ => None,
                    };
                    let plain = (ty, m) == (GgmlType::IQ2_XS, 2);
                    let want = want.filter(|_| among(ty, &INTERLEAVED) && !plain);
                    let case = format!("{ty}, {m} rows, {beside:?}");
                    let act = by_name(ty, m, beside);
                    let got = act.filter(|a| matches!(a, Act::Interleaved(_)));
                    assert_eq!(got, want, "{case}");
                    assert!(!plain || act == Some(Act::Columns(2)), "{case}: {act:?}");
                }
            }
        }
    }

    /// Beside a tile from three rows on, an interleaved type's rows stand side by side at two to four
    /// (IQ2_XS's at three and four, its own columns at two) and go to the tile at five to eight, whichever
    /// banks the device reads; where it reads none side by side the tile has them from its own count. A
    /// type with no interleaved entry goes by the tile's count alone, and with no tile every type reads
    /// what its own gemv does over one bank. A tile from two rows on has IQ2_XS's two. Mutant: the tile's
    /// arm first: IQ3_XXS at 3 rows reads the pairs.
    #[test]
    fn a_bank_of_rows_stands_before_the_tile() {
        for ty in types() {
            for beside in BESIDE {
                for m in 1..=COLS {
                    let case = format!("{ty}, {m} rows, {beside:?}");
                    let own = by_name(ty, m, beside.one_bank()).map(Reads::Act);
                    assert_eq!(by_name_or_tile(ty, m, beside, None), own, "{case}");
                    let from = if ty == GgmlType::IQ2_XS { 3 } else { 2 };
                    let stands = beside != Beside::Never
                        && among(ty, &INTERLEAVED)
                        && (from..=4).contains(&m);
                    let want = match (stands, m >= 3) {
                        (true, _) => Some(Reads::Act(Act::Interleaved(4))),
                        (false, true) => Some(Reads::Pairs),
                        (false, false) => own,
                    };
                    assert_eq!(by_name_or_tile(ty, m, beside, Some(3)), want, "{case}");
                }
            }
        }
        let at_two = |ty| by_name_or_tile(ty, 2, Beside::OneBank, Some(2));
        assert_eq!(at_two(GgmlType::IQ2_XS), Some(Reads::Pairs));
        let side = Some(Reads::Act(Act::Interleaved(4)));
        assert_eq!(at_two(GgmlType::IQ3_XXS), side);
    }

    /// The bytes of the form's two sizes, a place counted by hand: at 12 super-blocks (three whole groups)
    /// two banks take twice one's, at 9 the second's sums and scales begin behind 12. Mutant: `blocks`
    /// of `n_sb` a bank (9 super-blocks at two banks).
    #[test]
    fn a_second_bank_begins_behind_whole_groups() {
        let of = |cols, n_sb: u64| Act::Interleaved(cols).bytes(256 * n_sb);
        // 16 B a place: 256 of codes a group, 8 of sums and 2 of scales a super-block.
        assert_eq!(of(4, 12), 16 * (768 + 120));
        assert_eq!(of(8, 12), 2 * 16 * (768 + 120));
        assert_eq!(of(4, 9), 16 * (768 + 90));
        assert_eq!(of(8, 9), 16 * (2 * 768 + 120 + 90));
    }

    /// The lists name dense types whose gemv reads q8_1 rows, each once.
    #[test]
    fn the_lists_are_types_that_read_q8_1_rows() {
        for list in [&INTERLEAVED[..], &WALKED[..]] {
            for (i, &ty) in list.iter().enumerate() {
                assert!(!among(ty, &list[..i]), "{ty} twice");
                assert!(by_name(ty, 1, Beside::TwoBanks).is_some(), "{ty}");
            }
        }
    }

    /// A load of one site in one type holds what its launches read, at every row count and on either
    /// kind of device: the site whole (one launch past one row where the type is walked), and joined
    /// with one of another type.
    ///
    /// Mutant: [`Forms::joined`] by the weights' own gemvs alone: a site of IQ1_S at 2 rows has no
    /// `Columns(2)`.
    #[test]
    fn a_load_of_one_type_holds_what_its_launches_read() {
        for beside in BESIDE {
            for ty in types() {
                for other in types().map(Some).chain([None]) {
                    let site: Vec<_> = [Some(ty), other]
                        .into_iter()
                        .flatten()
                        .map(|t| (t, K))
                        .collect();
                    let made = Forms::joined([&site[..]], COLS, beside);
                    for m in 1..=COLS {
                        let one = one_launch(site.iter().copied(), m);
                        let case = format!("{ty} beside {other:?}, {m} rows, {beside:?}: {one:?}");
                        if one != OneLaunch::Never {
                            assert!(made.holds(Act::Columns(m), K), "{case}");
                        }
                        if one != OneLaunch::Always {
                            for &(ty, k) in &site {
                                let act = by_name(ty, m, beside);
                                assert!(act.is_none_or(|a| made.holds(a, k)), "{case}: {act:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The form a launch writes for the gemv behind it is the one that gemv reads and its load made, for
    /// every type at every row count and on either kind of device, and the gemv takes no other form for
    /// written.
    ///
    /// Mutant: [`filled`] by the interleaved list and the row count alone, whatever the device: Q2_K at 2
    /// rows on one that asks for each row ahead.
    #[test]
    fn a_form_written_for_a_gemv_is_the_one_it_reads() {
        let forms = || {
            (1..=COLS)
                .map(Act::Columns)
                .chain([INTERLEAVED_COLS, COLS].map(Act::Interleaved))
        };
        for beside in BESIDE {
            for ty in types() {
                let made = Forms::by_name([(ty, K)], COLS, beside);
                for m in 1..=COLS {
                    let case = format!("{ty}, {m} rows, {beside:?}");
                    let (reads, filled) = (by_name(ty, m, beside), filled(ty, m, beside));
                    assert_eq!(filled.map(|f| f.0), reads, "{case}");
                    for form in forms() {
                        let written = filled.is_some_and(|f| f.1.holds(form));
                        assert_eq!(written, reads == Some(form), "{case}: {form:?}");
                        assert!(!written || made.holds(form, K), "{case}: {form:?}");
                    }
                }
            }
        }
    }

    /// One launch runs a site of walked weights of one width, five at most, and one weight past one row.
    #[test]
    fn one_launch_runs_walked_weights_of_one_width() {
        use GgmlType::{BF16, IQ2_XS, IQ3_S, Q3_K, Q4_K, Q8_0};
        let of = |tys: &[GgmlType], m| one_launch(tys.iter().map(|&t| (t, K)), m);
        assert_eq!(of(&[IQ3_S], 1), OneLaunch::Never);
        assert_eq!(of(&[IQ3_S], 2), OneLaunch::Always);
        assert_eq!(of(&[BF16], 2), OneLaunch::Never);
        assert_eq!(of(&[IQ3_S, BF16], 1), OneLaunch::Aligned);
        assert_eq!(
            of(&[IQ3_S, IQ2_XS, Q4_K, IQ3_S, IQ2_XS], 1),
            OneLaunch::Always
        );
        assert_eq!(of(&[IQ3_S; RUNS + 1], 1), OneLaunch::Never);
        for odd in [Q3_K, Q8_0] {
            assert_eq!(of(&[IQ3_S, odd], 4), OneLaunch::Never, "{odd}");
        }
        assert_eq!(one_launch([(IQ3_S, K), (IQ3_S, 512)], 2), OneLaunch::Never);
        assert_eq!(one_launch([(BF16, 640), (BF16, 640)], 2), OneLaunch::Never);
        assert_eq!(one_launch([], 2), OneLaunch::Never);
    }

    /// Of the parts of one matrix, in order, each reads a form a part before it wrote or writes its own,
    /// and no form is written twice over one input.
    ///
    /// Mutant: one word for both forms ([`Written::holds`] true after any part): Q3_K behind IQ4_XS at
    /// 2 rows reads columns no part wrote.
    #[test]
    fn a_part_reads_rows_of_its_own_input() {
        for first in types() {
            for second in types() {
                for m in 1..=COLS {
                    let mut written = Written::default();
                    let mut wrote: Vec<Act> = Vec::new();
                    for act in [first, second]
                        .map(|t| by_name(t, m, Beside::TwoBanks))
                        .into_iter()
                        .flatten()
                    {
                        if !written.holds(act) {
                            assert!(!wrote.contains(&act), "{first} {second} {m}: {act:?} twice");
                            wrote.push(act);
                        }
                        written = written.with(act);
                        assert!(
                            wrote.contains(&act),
                            "{first} then {second}, {m} rows: {act:?}"
                        );
                    }
                }
            }
        }
    }
}
