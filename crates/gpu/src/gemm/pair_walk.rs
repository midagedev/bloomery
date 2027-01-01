//! What the launches over pairs of the route table's tiles share, a routed gate and up (`pair.rs`) and its down
//! (`pair_down.rs`): the block's shape and a thread's place in it ([`Cut`]), the walk of its K steps
//! ([`walks`]) over what a launch says of one step ([`PairSteps`]), and the rule that takes them
//! ([`RoutedForm`]).
//!
//! A block is [`PAIR_THREADS`] threads over up to [`PAIR_COLS`] of one expert's slots, two tiles of the table
//! (`tile_pair`), and [`PAIR_ROWS`] staged rows: eight warps of sixteen rows by two side by side. A step is 128
//! values of K with one barrier: before it every thread asks for its share of the next step's weights and waits
//! for this step's copies; after it the next step's columns are copied, the warps multiply this step's stages,
//! and the weights, by then in registers, are decoded into the stage the step before used. So a weight is decoded
//! once for all of a block's columns, behind the products.

use super::grouped::GEMM_NT;
use super::{GEMM_BN, GemmKernels, GemmWeight};
use crate::GpuError;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{thread, warp};

/// Rows a block stages.
pub(super) const PAIR_ROWS: usize = 128;
/// Columns a block takes at most, two tiles of the route table.
pub(super) const PAIR_COLS: usize = 2 * GEMM_BN;
/// Warps side by side over the same rows, [`GEMM_NT`] n-tiles each at most.
pub(super) const WARPS_WIDE: usize = PAIR_COLS / (8 * GEMM_NT);
pub(super) const PAIR_THREADS: usize = 512;
pub(super) const PAIR_THREADS_U32: u32 = PAIR_THREADS as u32;
/// Shared words of the block's range vote, one a warp (`exact_vote!` takes the name from here).
pub(super) const VOTE_WORDS: usize = PAIR_THREADS / 32;

// A thread has a quarter of a row's step and a quarter of a column's.
const _: () = assert!(PAIR_THREADS == 4 * PAIR_ROWS && PAIR_THREADS == 4 * PAIR_COLS);
const _: () = assert!(PAIR_THREADS == 32 * WARPS_WIDE * (PAIR_ROWS / 16));
// The entries' attributes spell the block as a literal.
const _: () = assert!(PAIR_THREADS == 512 && GEMM_NT == 8);

/// The mean columns an expert of the layer from which [`RoutedForm::Rule`] takes the pairs for a gate and up of
/// `ty`, `None` for a type that has no such entry: the fewest at which they took at most 0.94 of the tiles' time on
/// an RTX 5090, of 32 (half a tile), 160 and 640 (`gate_gemm --bench-arm gate_up_pair_<type>_<columns>`). At
/// every one of them Q4_K's pairs took 1.16 to 1.40 times the tiles' time and Q5_K's 1.01 to 1.27. The other cards with
/// native FP4 products (GB10) take the same numbers, which are not measured there.
#[must_use]
pub const fn pair_mean_cols(ty: GemmWeight) -> Option<usize> {
    match ty {
        GemmWeight::Iq1S
        | GemmWeight::Iq2Xxs
        | GemmWeight::Iq2Xs
        | GemmWeight::Iq2S
        | GemmWeight::Iq3Xxs
        | GemmWeight::Iq3S
        | GemmWeight::Q3K
        | GemmWeight::Q1_0 => Some(GEMM_BN / 2),
        GemmWeight::Iq1M | GemmWeight::Iq4Xs | GemmWeight::Q2K => Some(160),
        GemmWeight::Q6K => Some(640),
        GemmWeight::Q4K | GemmWeight::Q5K => None,
    }
}

/// [`pair_mean_cols`] for a down, whose tile launch has less to save: on an RTX 5090 the pairs take 1.20 to 1.35
/// times the tiles' time at 32 columns an expert, the same or a little less at 160 and 0.81 to 0.85 of it at 400
/// and 640 (`gate_gemm --bench-arm down_pair_<type>_<columns>`).
pub(super) const DOWN_PAIR_MEAN_COLS: usize = 160;

/// The cells a lane holds: four an n-tile.
pub(super) type Cells = [f32; 4 * GEMM_NT];

/// A thread's place in its block, and what of the pair's columns and the matrix's rows that place has.
#[derive(Clone, Copy)]
pub(super) struct Cut {
    /// The thread's column of the block, its quarter of that column's step, and whether an n-tile of the pair
    /// has the column. The last n-tile's columns past the pair's length are staged and not stored.
    pub(super) col: usize,
    pub(super) quarter: usize,
    pub(super) col_live: bool,
    /// The warp's group of sixteen staged rows, and its first column.
    pub(super) rg: usize,
    pub(super) c0: usize,
    /// The n-tiles of the first of the warps side by side, the most of any, and this warp's.
    nts: usize,
    pub(super) nt_live: usize,
    /// Whether the warp multiplies. One past the matrix's rows or the pair's columns decodes and copies with the
    /// block alone.
    pub(super) active: bool,
}

impl Cut {
    /// Thread `tid`'s place over a pair of `len` slots, in the block of slab `slab` of a matrix of `rows` rows
    /// where a group of a block's staged rows holds `per` of them. `rows` is a multiple of `per`.
    #[inline(always)]
    pub(super) fn of(tid: usize, len: usize, (slab, per, rows): (usize, usize, usize)) -> Cut {
        let wid = tid / 32;
        let (rg, cg) = (wid / WARPS_WIDE, wid % WARPS_WIDE);
        // The block's n-tiles, half to each of the warps side by side.
        let nt_all = len.div_ceil(8);
        let nts = nt_all.div_ceil(WARPS_WIDE);
        let nt_live = nt_all.saturating_sub(cg * nts).min(nts);
        let row0 = slab * (PAIR_ROWS / 16 * per) + per * rg;
        let col = tid / 4;
        Cut {
            col,
            quarter: tid & 3,
            col_live: col < 8 * nt_all,
            rg,
            c0: 8 * cg * nts,
            nts,
            nt_live,
            active: row0 < rows && nt_live > 0,
        }
    }
}

/// The table's live tiles and the slots the route refused, the two counts of `n_tiles`.
///
/// # Safety
/// `n_tiles` holds two words.
#[inline(always)]
pub(super) unsafe fn table_counts(n_tiles: &[u32]) -> (usize, usize) {
    // SAFETY: this fn's contract.
    unsafe {
        (
            *n_tiles.get_unchecked(0) as usize,
            *n_tiles.get_unchecked(1) as usize,
        )
    }
}

/// One launch's step: what its threads read, stage and multiply of 128 values of K. Every function is called by
/// the whole block, converged, but [`PairSteps::rows`] and [`PairSteps::fold`], which an active warp calls
/// whole. Stage `st` is `h & 1` of the step `h` it holds. A step's number is 32 bits for the lane's registers
/// (`pair.rs`, `Words`); a row of a stack that [`offsets_fit`] has fewer steps than bytes.
pub(super) trait PairSteps {
    /// What a thread reads of a step one step ahead.
    type Asked: Copy;
    /// What a lane holds of its warp's sixteen rows over one part of a step.
    type Rows: Copy;
    /// The parts of a step's K, folded in order.
    const PARTS: usize;

    fn cut(&self) -> Cut;
    /// The steps of K.
    fn steps(&self) -> u32;
    /// Whether step `h` has all of its 128 values.
    fn whole(&self, h: u32) -> bool;
    /// Start the thread's copies of step `h` of its column.
    ///
    /// # Safety
    /// `h < steps()`, and no thread reads stage `st` before the copies are waited for and a barrier.
    unsafe fn copy(&self, h: u32, st: usize);
    /// The thread's share of step `h`'s weights.
    ///
    /// # Safety
    /// `h < steps()`.
    unsafe fn ask(&self, h: u32) -> Self::Asked;
    /// What [`PairSteps::ask`] read of step `h` decoded into stage `st`.
    ///
    /// # Safety
    /// `asked` is this thread's of step `h`, and no thread reads the stage before the next barrier.
    unsafe fn land(&self, asked: Self::Asked, h: u32, st: usize);
    /// Whether a scale the thread copied of step `h` is one the F32 walk does not take (`grouped.rs`, "Range").
    ///
    /// # Safety
    /// Stage `st` is published.
    unsafe fn marks(&self, h: u32, st: usize) -> bool;
    /// The lane's share of its warp's rows over part `part` of the step in stage `st`.
    ///
    /// # Safety
    /// Stage `st` is published.
    unsafe fn rows(&self, st: usize, part: usize) -> Self::Rows;
    /// Part `part` of step `h` of n-tile `nt` of the warp into its four cells `acc[j0 ..]`, by `scaled_sum` where
    /// `EXACT`. `WHOLE` is a step known to be [`PairSteps::whole`].
    ///
    /// # Safety
    /// `nt < cut().nt_live`, `rows` this part's, over a published stage.
    unsafe fn fold<const EXACT: bool, const WHOLE: bool>(
        &self,
        rows: Self::Rows,
        at: (u32, usize, usize),
        nt: usize,
        acc: &mut Cells,
        j0: usize,
    );
}

/// One walk of the K steps: every n-tile of the warp folded into `acc` in F32, or where `EXACT` n-tile `nx`
/// alone into `acc[0..4]`. Returns whether the F32 walk met a scale it does not take, on the thread that copied
/// it.
///
/// # Safety
/// Every thread of the block calls it, converged, and no thread still reads a stage.
#[inline(always)]
unsafe fn walk<S: PairSteps, const EXACT: bool>(s: &S, nx: usize, acc: &mut Cells) -> bool {
    let cut = s.cut();
    let steps = s.steps();
    let mut off = false;
    // SAFETY: step 0 into stage 0, which this fn's contract leaves free; one group commits its copies.
    unsafe {
        s.copy(0, 0);
        cp_async_commit_group();
        s.land(s.ask(0), 0, 0);
    }
    let mut h = 0u32;
    while h < steps {
        let st = (h & 1) as usize;
        let more = h + 1 < steps;
        // The last step reads itself again and drops it, so that a step's read has no branch (`pair.rs`, `ask`).
        let next = if more { h + 1 } else { h };
        // SAFETY: next < steps. One group of copies a step and none newer, so waiting for
        // all leaves step h's complete; the barrier publishes them and step h's rows, and tells that every warp
        // is done with the stage of step h - 1, which step h + 1's copies fill.
        let asked = unsafe {
            let asked = s.ask(next);
            cp_async_wait_group(0);
            thread::sync_threads();
            if more {
                s.copy(h + 1, st ^ 1);
            }
            cp_async_commit_group();
            asked
        };
        if !EXACT {
            // SAFETY: published by the barrier.
            off |= unsafe { s.marks(h, st) };
        }
        if cut.active {
            let mut part = 0usize;
            while part < S::PARTS {
                thread::__unroll_config::<0>();
                // SAFETY: the warp's sixteen rows of stage `st`, published by the barrier; every branch here is on
                // the warp's rows and columns and on the step.
                let rows = unsafe { s.rows(st, part) };
                let at = (h, st, part);
                if EXACT {
                    if nx < cut.nt_live {
                        // SAFETY: as the rows'; nx is one of the warp's n-tiles.
                        unsafe { s.fold::<EXACT, false>(rows, at, nx, acc, 0) };
                    }
                } else if cut.nt_live == GEMM_NT && s.whole(h) {
                    let mut nt = 0usize;
                    while nt < GEMM_NT {
                        thread::__unroll_config::<0>();
                        // SAFETY: as the rows', every n-tile of the warp live and every value of the step there.
                        unsafe { s.fold::<EXACT, true>(rows, at, nt, acc, 4 * nt) };
                        nt += 1;
                    }
                } else {
                    let mut nt = 0usize;
                    while nt < GEMM_NT {
                        thread::__unroll_config::<0>();
                        if nt < cut.nt_live {
                            // SAFETY: as the rows', a live n-tile.
                            unsafe { s.fold::<EXACT, false>(rows, at, nt, acc, 4 * nt) };
                        }
                        nt += 1;
                    }
                }
                part += 1;
            }
        }
        if more {
            // SAFETY: asked of step h + 1, and stage st ^ 1's rows are read after the next step's barrier.
            unsafe { s.land(asked, h + 1, st ^ 1) };
        }
        h += 1;
    }
    off
}

/// A block's walks into `acc`, the warp's cells: in F32, then, where a warp marked a scale or ended a cell
/// non-finite, exactly for each n-tile in turn (`grouped.rs`, "Range"). The stages may still be read when it
/// returns.
///
/// # Safety
/// Every thread of the block calls it, converged, `acc` zeros; no thread reads a stage, and `votes` is
/// [`VOTE_WORDS`] of the block's shared memory no stage has.
#[inline(always)]
pub(super) unsafe fn walks<S: PairSteps>(s: &S, votes: *mut u32, acc: &mut Cells) {
    // SAFETY: this fn's contract.
    let off = unsafe { walk::<S, false>(s, 0, acc) };
    let cut = s.cut();
    let active = cut.active;
    if exact_vote!(active, acc, off, votes) {
        let mut nx = 0usize;
        while nx < cut.nts {
            // Every warp is done with the walk before, whose last steps read the stages this walk's first
            // steps fill.
            thread::sync_threads();
            let mut one: Cells = [0.0; 4 * GEMM_NT];
            // SAFETY: as above, after the barrier.
            unsafe { walk::<S, true>(s, nx, &mut one) };
            if active && nx < cut.nt_live {
                let mut j = 0usize;
                while j < 4 * GEMM_NT {
                    thread::__unroll_config::<0>();
                    if j / 4 == nx {
                        acc[j] = one[j % 4];
                    }
                    j += 1;
                }
            }
            nx += 1;
        }
    }
}

/// The entries a routed layer's gate, up and down take. Every form gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedForm {
    /// The launches over pairs of tiles where they can run ([`RoutedForm::Pairs`]), the card's tensor cores are a
    /// native FP4 build's ([`crate::NATIVE_FP4`]) and the slots make the type's columns an expert ([`pair_mean_cols`]) of the
    /// layer, [`DOWN_PAIR_MEAN_COLS`] for a down; the tiles otherwise.
    Rule,
    /// The launches over pairs of tiles, refused by name where there is no entry. A gate and up: two types, a
    /// type the tiles take less time for ([`pair_mean_cols`]), a
    /// stack a 32-bit offset does not address, every slot's SwiGLU, or a down that reads the native FP4 form. A
    /// down: weights that are neither Q2_0 nor IQ4_NL file blocks, or such a stack.
    Pairs,
    /// The launches over single tiles: the gate's, the up's and the SwiGLU's
    /// ([`GemmKernels::enqueue_up_swiglu32`]), and the down's (`Gemm32Kernels::enqueue_gemm32_bf16`).
    Tiles,
}

/// Whether [`RoutedForm::Rule`] takes the pairs for `n_slots` slots routed over `picks` experts, `mean` columns an
/// expert or more.
fn fills_pairs(native_fp4: bool, mean: Option<usize>, n_slots: usize, picks: usize) -> bool {
    native_fp4 && mean.is_some_and(|mean| n_slots >= mean * picks)
}

/// Whether a 32-bit byte offset addresses all of a stack of `words` words.
pub(super) fn offsets_fit(words: usize) -> bool {
    words <= (u32::MAX / 4) as usize
}

impl GemmKernels {
    /// The handle whose routed gate, up and down take `routed`: a gate's or a bench's, to hold the forms against
    /// each other. The same bits.
    #[must_use]
    pub fn with_routed_form(self, routed: RoutedForm) -> GemmKernels {
        GemmKernels { routed, ..self }
    }

    /// Whether launch `what` over `n_slots` slots routed over `picks` experts goes over pairs of tiles, which the rule
    /// takes from `mean` columns an expert, `none` why it has no such entry; a handle held to the pairs refuses that by
    /// name, `form` the entry's.
    pub(super) fn takes_pairs(
        &self,
        what: &'static str,
        (form, none): (&str, Option<&str>),
        (mean, n_slots, picks): (Option<usize>, usize, usize),
    ) -> Result<bool, GpuError> {
        match (self.routed, none) {
            (RoutedForm::Tiles, _) => Ok(false),
            (RoutedForm::Rule, none) => {
                Ok(none.is_none() && fills_pairs(crate::NATIVE_FP4, mean, n_slots, picks))
            }
            (RoutedForm::Pairs, None) => Ok(true),
            (RoutedForm::Pairs, Some(why)) => {
                Err(GpuError::shape(what, format!("no {form}: {why}")))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the rule takes the pairs: from its type's columns an expert, on a build with the native FP4 products.
    /// Mutants: the build left out of the rule, one floor for every type.
    #[test]
    fn the_rule_takes_pairs_from_its_types_columns() {
        // Ten slots a row over 512 experts: 1,639 rows make 32 columns an expert.
        let of = pair_mean_cols;
        assert!(!fills_pairs(true, of(GemmWeight::Iq3S), 1_638 * 10, 512));
        assert!(fills_pairs(true, of(GemmWeight::Iq3S), 1_639 * 10, 512));
        // The types whose pairs need more columns to pay, at theirs and under it.
        for (ty, rows) in [(GemmWeight::Q2K, 8_192), (GemmWeight::Q6K, 32_768)] {
            assert!(!fills_pairs(true, of(ty), (rows - 1) * 10, 512), "{ty:?}");
            assert!(fills_pairs(true, of(ty), rows * 10, 512), "{ty:?}");
        }
        // The types whose tiles are faster at any width.
        for ty in [GemmWeight::Q4K, GemmWeight::Q5K] {
            assert!(!fills_pairs(true, of(ty), 40_960 * 10, 512), "{ty:?}");
        }
        // The down's rule waits for 160 columns: 8,192 rows.
        let down = Some(DOWN_PAIR_MEAN_COLS);
        assert!(!fills_pairs(true, down, 8_191 * 10, 512));
        assert!(fills_pairs(true, down, 8_192 * 10, 512));
        for mean in [of(GemmWeight::Iq3S), down] {
            assert!(fills_pairs(true, mean, 20_480 * 10, 512));
            // A card of any other build keeps its entries.
            assert!(!fills_pairs(false, mean, 20_480 * 10, 512));
        }
    }

    /// Every n-tile of a pair is one warp's in each group of rows, every column of them one thread quarter's, and
    /// a warp past the rows multiplies nothing. Mutants: `nts` rounded down, `c0` without the warp's side.
    #[test]
    fn a_blocks_warps_cut_the_pairs_columns_once() {
        for per in [8usize, 16] {
            for len in 1..=PAIR_COLS {
                // Two slabs and a half.
                let rows = 20 * per;
                for slab in 0..3 {
                    let mut folded = vec![0usize; PAIR_COLS * PAIR_ROWS / 16];
                    for tid in 0..PAIR_THREADS {
                        let cut = Cut::of(tid, len, (slab, per, rows));
                        assert_eq!((cut.col, cut.quarter), (tid / 4, tid % 4));
                        assert_eq!(cut.col_live, cut.col < len.next_multiple_of(8));
                        assert!(cut.nt_live <= cut.nts && cut.nts <= GEMM_NT);
                        let past = slab * 8 * per + cut.rg * per >= rows;
                        assert!(!(past && cut.active), "slab {slab}: a warp past the rows");
                        if cut.active && tid % 32 == 0 {
                            for c in cut.c0..cut.c0 + 8 * cut.nt_live {
                                folded[cut.rg * PAIR_COLS + c] += 1;
                            }
                        }
                    }
                    for (at, &n) in folded.iter().enumerate() {
                        let (rg, c) = (at / PAIR_COLS, at % PAIR_COLS);
                        let want = c < len.next_multiple_of(8) && slab * 8 * per + rg * per < rows;
                        assert_eq!(n, usize::from(want), "{len} slots: group {rg}, column {c}");
                    }
                }
            }
        }
    }
}
