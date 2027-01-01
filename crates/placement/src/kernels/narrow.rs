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

/// The columns a place of the interleaved form holds, and the most a launch over it takes.
pub const INTERLEAVED_COLS: usize = 4;

/// The most weights one launch walks.
pub const RUNS: usize = 5;

/// The types whose gemv over two to [`INTERLEAVED_COLS`] rows reads the interleaved form
/// (`bloomery_gpu::cols4`, whose entries the build holds to this list).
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

/// A quantized form of a launch's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// The q8_1 columns one after another (`Q8Act`), made for this many of them and no other count.
    Columns(usize),
    /// Up to [`INTERLEAVED_COLS`] q8_1 columns side by side (`Q8Cols`).
    Interleaved,
}

impl Act {
    /// Card bytes of the form for rows of `k` values.
    #[must_use]
    pub const fn bytes(self, k: u64) -> u64 {
        match self {
            Act::Columns(m) => q8_act_bytes(m as u64, k),
            Act::Interleaved => {
                let n_sb = k / SUPER_BLOCK;
                4 * INTERLEAVED_COLS as u64 * (256 * n_sb.div_ceil(4) + 8 * n_sb + 2 * n_sb)
            }
        }
    }
}

/// The form a weight of type `ty`'s own gemv reads over `m` (1..=[`COLS`]) rows; `None` for one that
/// reads no q8_1 rows. `row_ahead` says the device asks its memory for each row ahead (an integrated
/// one, `Gpu::row_prefetch`), whose entries read the columns one after another.
#[must_use]
pub fn by_name(ty: GgmlType, m: usize, row_ahead: bool) -> Option<Act> {
    if dense(ty)?.reads() != SiteAct::Q8x128 {
        return None;
    }
    let side_by_side = (2..=INTERLEAVED_COLS).contains(&m) && among(ty, &INTERLEAVED) && !row_ahead;
    Some(if side_by_side {
        Act::Interleaved
    } else {
        Act::Columns(m)
    })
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
    interleaved: bool,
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
            Act::Interleaved => Written {
                interleaved: true,
                ..self
            },
        }
    }

    /// Whether `act` is among them.
    #[must_use]
    pub fn holds(self, act: Act) -> bool {
        match act {
            Act::Columns(m) => self.columns == Some(m),
            Act::Interleaved => self.interleaved,
        }
    }
}

/// The form a launch before a weight's own gemv writes in the quantizer's place, and the word to that
/// gemv that it is written: the form [`by_name`] says the gemv reads, and no other. `None` where the
/// gemv reads no q8_1 rows.
#[must_use]
pub fn filled(ty: GgmlType, m: usize, row_ahead: bool) -> Option<(Act, Written)> {
    let act = by_name(ty, m, row_ahead)?;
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
        row_ahead: bool,
    ) -> Forms {
        let mut forms = Forms::default();
        for w in weights {
            forms.wants_by_name(w, 1..=cols, row_ahead);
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
        row_ahead: bool,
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
                        forms.wants_by_name(w, m..=m, row_ahead);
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
        row_ahead: bool,
    ) {
        for m in rows {
            if let Some(act) = by_name(ty, m, row_ahead) {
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

    /// Every type a dense site runs in, and one no launch reads.
    fn types() -> impl Iterator<Item = GgmlType> {
        (gguf::QROWS.iter().map(|r| r.ty)).filter(|&ty| dense(ty).is_some())
    }

    /// The lists name dense types whose gemv reads q8_1 rows, each once.
    #[test]
    fn the_lists_are_types_that_read_q8_1_rows() {
        for list in [&INTERLEAVED[..], &WALKED[..]] {
            for (i, &ty) in list.iter().enumerate() {
                assert!(!among(ty, &list[..i]), "{ty} twice");
                assert!(by_name(ty, 1, false).is_some(), "{ty}");
            }
        }
    }

    /// A load of one site in one type holds what its launches read, at every row count and on either
    /// kind of device: the site whole (one launch past one row where the type is walked), and joined
    /// with one of another type.
    ///
    /// Mutant: [`Forms::joined`] by the weights' own gemvs alone, the rule before 2026-12-31: a site of
    /// IQ1_S at 2 rows has no `Columns(2)`.
    #[test]
    fn a_load_of_one_type_holds_what_its_launches_read() {
        for row_ahead in [false, true] {
            for ty in types() {
                for other in types().map(Some).chain([None]) {
                    let site: Vec<_> = [Some(ty), other]
                        .into_iter()
                        .flatten()
                        .map(|t| (t, K))
                        .collect();
                    let made = Forms::joined([&site[..]], COLS, row_ahead);
                    for m in 1..=COLS {
                        let one = one_launch(site.iter().copied(), m);
                        let case = format!("{ty} beside {other:?}, {m} rows, {row_ahead}: {one:?}");
                        if one != OneLaunch::Never {
                            assert!(made.holds(Act::Columns(m), K), "{case}");
                        }
                        if one != OneLaunch::Always {
                            for &(ty, k) in &site {
                                let act = by_name(ty, m, row_ahead);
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
        let forms = || (1..=COLS).map(Act::Columns).chain([Act::Interleaved]);
        for row_ahead in [false, true] {
            for ty in types() {
                let made = Forms::by_name([(ty, K)], COLS, row_ahead);
                for m in 1..=COLS {
                    let case = format!("{ty}, {m} rows, {row_ahead}");
                    let (reads, filled) = (by_name(ty, m, row_ahead), filled(ty, m, row_ahead));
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
                        .map(|t| by_name(t, m, false))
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
