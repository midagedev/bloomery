//! The dense BF16 product in blocks of [`FINE_ROWS`] rows by [`FINE_COLS`] columns, for a weight of few, long rows:
//! [`bf16_mma_body`]'s values bit for bit. The hyper-connections' wide down runs it at the widths `hc_gated::DownForm::of`
//! gives it (`hc_gated_down_fine_4`), and the gated router's prompt logits at every width
//! (`qwen35moe_router_logits_bf16_mma`, `qwen35moe_router_logits_512_bf16_mma`).
//!
//! Why finer. While a launch has fewer blocks than the card has multiprocessors it lasts as long as one block, and a
//! block lasts as long as its own products: one of [`MMA_ROWS`] by [`MMA_COLS`] gives each tensor core 64 `m16n8k16` for
//! every 32 values of K, however few of its columns exist. Flash-Next's down, 324 rows of 10,240 values, is three such
//! blocks for up to 128 columns: three of an RTX 5090's 170 multiprocessors work, 348 us [measured], while the weight is
//! 4 us of the card's memory [derived]. Here a tensor core does 16 for every 64 values, an eighth, and 64 columns are 11
//! blocks. The price is reads: a line of the weight is read once every 64 columns instead of 128, a column once every 32
//! rows instead of 128, all but the first out of L2. So the whole tile is the better one where its own blocks fill the
//! card. The down's rows in one product never do: at 4,096 columns, the widest walk, their 96 whole blocks and the 704
//! here take the same time [measured: prompts of 9.5 to 130 thousand ids on a server]. Cut in eight parts of K they do,
//! and there the whole tile takes half of it, so the down has both tiles and a rule between them (`hc_gated::DownForm`).
//! The router never does, whose launches take 2,048 columns at most: 513 rows are 80 whole blocks there, and five for up
//! to 128 columns, a quarter of the down's chain in each, 87 us [derived from the down's 348]. The 34 here hold an eighth
//! of a tensor core's products each.
//!
//! A cell is one `m16n8k16` chain from zero over K in increasing order, whatever the tile around it, and the cells that go
//! to the exact owner are those whose row or column holds an operand [`mma_fits`] refuses, a fact of the two lines alone.
//! So the tile's shape is free. The staging allocation is the whole tile's: four stages of 64 values of each line, the
//! one being read and three on their way. Warps that share a tensor core take different column quarters, so a tile of at
//! most 32 live columns runs one warp a core.

use super::*;

/// Rows and columns of a block.
pub(crate) const FINE_ROWS: usize = 32;
pub(crate) const FINE_COLS: usize = 64;
/// Values of every line a stage holds, in 32-value chunks laid out as the whole tile's stage lines ([`mma_piece_at`]):
/// each chunk's row lines, then its column lines.
const LINE_VALUES: usize = 64;
const CHUNKS: usize = LINE_VALUES / MMA_LINE;
const PIECES: usize = CHUNKS * MMA_PIECES;
const LINES: usize = FINE_ROWS + FINE_COLS;
const COLS_AT: usize = FINE_ROWS * MMA_LINE_WORDS;
const CHUNK_WORDS: usize = LINES * MMA_LINE_WORDS;
const STAGE_WORDS: usize = CHUNKS * CHUNK_WORDS;
/// Stages in shared memory.
const RING: usize = 4;
/// A warp's rows and columns: one m16 fragment by two n8 ones.
const WARP_ROWS: usize = 16;
const WARP_COLS: usize = 16;
const WARPS: usize = MMA_THREADS as usize / 32;
/// Column lines a thread copies a piece of.
const COPIES: usize = FINE_COLS * PIECES / MMA_THREADS as usize;
/// Words past the votes at which a stage holds the line flags.
const FLAGS_AT: usize = WARPS;

const _: () = assert!(RING * STAGE_WORDS == STAGES * STAGE_FLOATS);
const _: () = assert!(FINE_ROWS * PIECES == MMA_THREADS as usize && COPIES == 2);
const _: () = assert!(FINE_ROWS / WARP_ROWS * (FINE_COLS / WARP_COLS) == WARPS);
const _: () = assert!(FLAGS_AT.is_multiple_of(4) && FLAGS_AT + LINES * PIECES <= STAGE_WORDS);
// The exact owner's tiles cover a block: one of its row tiles by whole column tiles; K is a multiple of its line.
const _: () = assert!(FINE_ROWS == TILE_ROWS && FINE_COLS.is_multiple_of(TILE_COLS));
const _: () = assert!(LINE.is_multiple_of(LINE_VALUES));

/// Blocks of a launch over `rows` rows and `n` columns.
#[inline(always)]
pub(crate) fn fine_grid(rows: usize, n: usize) -> usize {
    n.div_ceil(FINE_COLS) * rows.div_ceil(FINE_ROWS)
}

/// A dense product of a copied BF16 weight and BF16 columns, tile `b` ([`MmaRows::tile`]) rows `32·(b mod B) ..` and
/// columns `64·(b / B) ..` for the `B` row tiles; writes `y[c · rows + r]`. A cell of a row or a column that holds an operand [`mma_fits`]
/// refuses is the exact owner's, as [`bf16_mma_body`]'s.
///
/// # Safety
/// [`bf16_mma_body`]'s, over [`fine_grid`]'s blocks of [`MMA_THREADS`] threads.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) unsafe fn bf16_mma_fine_body<W: MmaRows, X: MmaCols>(
    w: W,
    x: X,
    (rows, k, n): (u32, u32, u32),
    y: &mut DisjointSlice<impl ProductCell>,
    sh: *mut f32,
) {
    const { assert!(W::COPIED && !W::SCALED && !X::SCALED && W::REPLAY_ROWS == 1) };
    let (rows, k, n) = (rows as usize, k as usize, n as usize);
    let (b, tid) = (w.tile(), thread::threadIdx_x() as usize);
    let row_tiles = rows.div_ceil(FINE_ROWS);
    let (row0, col0) = (b % row_tiles * FINE_ROWS, b / row_tiles * FINE_COLS);
    if col0 >= n {
        return; // block-uniform
    }
    let (wp, lane) = (tid / 32, tid % 32);
    let (wr, wc) = (wp % 2 * WARP_ROWS, wp / 2 * WARP_COLS);
    // Warp-uniform: whether any of the warp's cells exists.
    let live = row0 + wr < rows && col0 + wc < n;
    let stages = k / LINE_VALUES;
    let words = sh.cast::<u32>();

    // This thread's piece of a stage: of one row line and of two column lines; a line past the last is staged as the last.
    let (line, piece) = (tid / PIECES, tid % PIECES);
    let (chunk, slot) = (piece / MMA_PIECES, piece % MMA_PIECES);
    let w_src = w.line_at((row0 + line).min(rows - 1), k) + 8 * piece;
    let w_dst = chunk * CHUNK_WORDS + mma_piece_at(line, slot);
    let cols = [
        (col0 + line).min(n - 1),
        (col0 + line + FINE_ROWS).min(n - 1),
    ];
    let x_src = [
        x.col_at(cols[0], k) + 8 * piece,
        x.col_at(cols[1], k) + 8 * piece,
    ];
    let x_dst = [
        chunk * CHUNK_WORDS + COLS_AT + mma_piece_at(line, slot),
        chunk * CHUNK_WORDS + COLS_AT + mma_piece_at(line + FINE_ROWS, slot),
    ];
    // Bit 0 (1 + i) is set once this thread stages a value of its row line (column line i) that fails mma_fits.
    let mut bad = 0u32;
    for i in 0..COPIES {
        thread::__unroll_config::<0>();
        // SAFETY: cols[i] < n is a live column.
        bad |= u32::from(unsafe { x.refused(cols[i]) }) << (1 + i);
    }
    let copy = |s: usize| -> u32 {
        let stage = words.wrapping_add(s % RING * STAGE_WORDS);
        let (at, dst) = (w_src + s * LINE_VALUES, stage.wrapping_add(w_dst));
        // SAFETY: stage s lies inside K, so the eight values lie in a live row; dst is this thread's own aligned 16 bytes of
        // a stage no warp reads before the wait and the barrier that complete it.
        let fits = unsafe { W::land(w.fetch(dst, at), dst, at) };
        let mut off = u32::from(!fits);
        for i in 0..COPIES {
            thread::__unroll_config::<0>();
            let dst = stage.wrapping_add(x_dst[i]);
            // SAFETY: as the weight's, of a live column, into this thread's own column piece.
            let fits = unsafe { X::land(x.fetch(dst, x_src[i] + s * LINE_VALUES), dst) };
            off |= u32::from(!fits) << (1 + i);
        }
        off
    };
    for s in 0..RING - 1 {
        thread::__unroll_config::<0>();
        if s < stages {
            bad |= copy(s);
        }
        // SAFETY: commits this thread's copies of stage s as one group, empty past the last stage.
        unsafe { cp_async_commit_group() };
    }

    // The ldmatrix rows of the whole tile's fragments: A row `lane % 16` at K half `lane / 16`; B column `lane % 8 +
    // 8·(lane / 16)` at K half `(lane / 8) % 2`. The warp's line offsets keep the bits that pick the permutation.
    let a_lane = mma_piece_at(lane % 16, lane / 16);
    let b_lane = mma_piece_at(lane % 8 + 8 * (lane / 16), (lane / 8) % 2);
    // SAFETY: sh is this block's shared allocation (this fn's contract).
    let shared = unsafe { cvta_generic_to_shared_u32(words.cast_const().cast::<u8>()) };
    let mut acc = [[0.0f32; 4]; 2];
    let mut s = 0usize;
    while s < stages {
        // SAFETY: RING − 1 groups precede the loop and one each pass, so leaving the two newest pending completes stage
        // s's. The barrier then publishes every thread's copies of it, and tells that every warp is done reading stage
        // s − 1, whose buffer the copy below refills.
        unsafe { cp_async_wait_group(2) };
        thread::sync_threads();
        if s + RING - 1 < stages {
            bad |= copy(s + RING - 1);
        }
        // SAFETY: one group per pass, empty near the end.
        unsafe { cp_async_commit_group() };
        let at = s % RING * STAGE_WORDS;
        if live {
            for c in 0..CHUNKS {
                thread::__unroll_config::<0>();
                for step in 0..2 {
                    thread::__unroll_config::<0>();
                    let (from, half) = (at + c * CHUNK_WORDS, 8 * step);
                    let a_at = from + wr * MMA_LINE_WORDS + (a_lane ^ half);
                    let b_at = from + COLS_AT + wc * MMA_LINE_WORDS + (b_lane ^ half);
                    // SAFETY: the warp is converged; each lane's 16-byte row lies in this published stage's row lines.
                    let fa = unsafe { ldmatrix_x4_shared_u32(shared + (4 * a_at) as u32) };
                    // SAFETY: as above, in the stage's column lines.
                    let fb = unsafe { ldmatrix_x4_shared_u32(shared + (4 * b_at) as u32) };
                    for j in 0..2 {
                        thread::__unroll_config::<0>();
                        let b = [fb[2 * j], fb[2 * j + 1]];
                        // SAFETY: the whole warp is converged; A is row-major and B column-major in the step's layout.
                        acc[j] = unsafe { W::mma(acc[j], fa, b, 0, 0, 0, j) };
                    }
                }
            }
        }
        // SAFETY: the wait completed this thread's copies of stage s, which no warp overwrites before the next barrier.
        bad |= u32::from(!unsafe { W::landed_fits(words.add(at + w_dst)) });
        for i in 0..COPIES {
            thread::__unroll_config::<0>();
            // SAFETY: as the weight's, this thread's column piece.
            bad |= u32::from(!unsafe { X::landed_fits(words.add(at + x_dst[i])) }) << (1 + i);
        }
        s += 1;
    }

    // The pipeline left this stage unread since an earlier barrier: the votes, then the line flags, reuse it.
    let free = words.wrapping_add(stages % RING * STAGE_WORDS);
    let refused = warp::any(bad != 0);
    if lane == 0 {
        // SAFETY: each warp owns one vote word of the unread stage.
        unsafe { *free.add(wp) = u32::from(refused) };
    }
    thread::sync_threads();
    let mut any = 0u32;
    for i in 0..WARPS {
        thread::__unroll_config::<0>();
        // SAFETY: the barrier published the warps' votes.
        any |= unsafe { *free.add(i) };
    }
    let replay = any != 0;
    let flags = free.wrapping_add(FLAGS_AT);
    if replay {
        // SAFETY: this thread's piece of its row line and of its column lines: its own words, past the votes.
        unsafe {
            *flags.add(line * PIECES + piece) = bad & 1;
            *flags.add((FINE_ROWS + line) * PIECES + piece) = bad >> 1 & 1;
            *flags.add((2 * FINE_ROWS + line) * PIECES + piece) = bad >> 2 & 1;
        }
        thread::sync_threads();
    }
    let line_bad = |line: usize| {
        let at = flags.wrapping_add(line * PIECES).cast::<U32x4>();
        // SAFETY: the barrier published the line's eight flags, two aligned groups of four.
        let ([a, b, c, d], [e, f, g, h]) = unsafe { ((*at).0, (*at.add(1)).0) };
        a | b | c | d | e | f | g | h != 0
    };
    for j in 0..2 {
        thread::__unroll_config::<0>();
        for i in 0..4 {
            thread::__unroll_config::<0>();
            let (r, c) = fragment_cell((wr, wc + 8 * j), lane, i);
            if row0 + r < rows && col0 + c < n {
                let v = acc[j][i];
                let exact = replay && (line_bad(r) || line_bad(FINE_ROWS + c) || !v.is_finite());
                let v = if exact { f32::NAN } else { v };
                // SAFETY: a live cell, this thread's alone: the fragments of a block's warps are disjoint.
                unsafe {
                    *y.get_unchecked_mut((col0 + c) * rows + row0 + r) = ProductCell::of(v);
                }
            }
        }
    }
    if !replay {
        return; // block-uniform
    }
    // Publishes the marked stores and retires the flags' readers.
    thread::sync_threads();
    for dc in 0..FINE_COLS / TILE_COLS {
        let c = col0 + dc * TILE_COLS;
        if c >= n {
            continue; // block-uniform: the exact tile holds no output
        }
        for pass in 0..TILE_ROWS / ROW_GROUPS {
            // SAFETY: the passes cover disjoint checked row ranges of this block's cells and reuse the exact owner's
            // allocation with its block of threads; each rewrites the cells left NaN.
            unsafe {
                f32_tile_at::<W, X::Exact, 1, true>(
                    w,
                    x.exact(),
                    (rows, k, n),
                    y,
                    sh,
                    (row0, c, pass),
                )
            };
            thread::sync_threads();
        }
    }
}
