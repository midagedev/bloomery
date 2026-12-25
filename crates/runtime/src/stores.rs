//! The size rules of the stores a layer keeps beside its weights, one owner
//! for the plan that counts their bytes and the card body that allocates
//! them: the recurrent conv ring's rows, the PLE conv ring's rows, a window
//! layer's key ring ([`window_rows`], [`ring_rows`], [`Rows`],
//! [`cut_depth_keeps`]), the pooled plane's rows, a selecting layer's raw
//! index key ring ([`index_ring_rows`]), and each layer's bytes by
//! kind. Pure arithmetic over the file's widths; a card constant that must
//! equal one of these holds itself to it with a `const` assertion where it is
//! defined.

/// Bytes of an f16 value.
pub const F16_BYTES: u64 = 2;
/// Bytes of an f32 value.
pub const F32_BYTES: u64 = 4;
/// Bytes of a u32 word.
pub const U32_BYTES: u64 = 4;

/// u64 words of a delta replay table row: state, stamp, carry, layer and
/// record.
pub const DELTA_REPLAY_WORDS: usize = 5;
/// Device bytes of one delta replay table row.
pub const DELTA_REPLAY_BYTES: u64 = (DELTA_REPLAY_WORDS * std::mem::size_of::<u64>()) as u64;

/// The widest call a later call may roll back into, in positions: a ring
/// keeps its conv's reach plus this many inputs, so a cut anywhere inside a
/// pass of up to `PASS_ROWS` positions still finds every input its next
/// position reads.
pub const PASS_ROWS: usize = 8;

/// The columns a prompt reader and host batch port hold for a load: its
/// ubatch and at least one verify pass.
#[must_use]
pub const fn reader_columns(ubatch: u64) -> u64 {
    if ubatch < PASS_ROWS as u64 {
        PASS_ROWS as u64
    } else {
        ubatch
    }
}

/// Rows of a recurrent layer's conv ring: the reach of a `conv`-tap conv and
/// a pass of [`PASS_ROWS`] positions.
///
/// # Panics
///
/// On a conv of no tap, by name.
#[must_use]
pub const fn conv_ring_rows(conv: usize) -> usize {
    conv_ring_rows_for(conv, PASS_ROWS)
}

/// [`conv_ring_rows`] for a ring that takes back a call of `pass` positions: the reach of a
/// `conv`-tap conv and `pass` rows. A model whose verify window is wider than [`PASS_ROWS`] passes
/// its width here, in the one place the plan and the card body size a ring from.
///
/// # Panics
///
/// On a conv of no tap or a pass of no row, by name.
#[must_use]
pub const fn conv_ring_rows_for(conv: usize, pass: usize) -> usize {
    assert!(conv >= 1, "conv_ring_rows: a conv of at least one tap");
    assert!(
        pass >= 1,
        "conv_ring_rows_for: a pass of at least one position"
    );
    conv - 1 + pass
}

/// A recurrent layer's conv ring in bytes: [`conv_ring_rows`] rows of `channels` f32 values.
///
/// # Panics
///
/// On a conv of no tap, by name.
#[must_use]
pub const fn conv_ring_bytes(conv: usize, channels: u64) -> u64 {
    conv_ring_bytes_for(conv, PASS_ROWS, channels)
}

/// [`conv_ring_bytes`] for a ring of [`conv_ring_rows_for`] `(conv, pass)` rows.
///
/// # Panics
///
/// On a conv of no tap or a pass of no row, by name.
#[must_use]
pub const fn conv_ring_bytes_for(conv: usize, pass: usize, channels: u64) -> u64 {
    conv_ring_rows_for(conv, pass) as u64 * channels * F32_BYTES
}

/// Rows of a PLE conv ring: the reach of `taps` taps `dilation` apart and a
/// pass.
///
/// # Panics
///
/// On a conv of no tap, by name.
#[must_use]
pub const fn ple_ring_rows(taps: usize, dilation: usize) -> usize {
    assert!(taps >= 1, "ple_ring_rows: a conv of at least one tap");
    (taps - 1) * dilation + PASS_ROWS
}

/// The positions one prompt pass appends before it reads, which a window ring
/// keeps room for beside its window. It equals `model::moe::UNION_MAX_COLS`,
/// the batch every card prompt walk takes; the plan that sizes a ring from
/// it holds the two equal with a `const` assertion.
pub const PROMPT_BATCH: u64 = 512;

/// The rows a window ring's length is padded up to a multiple of.
const RING_ALIGN: u64 = 256;

/// Rows a ring of `window` rows holds once `positions` positions have been
/// appended: every position until it fills, `window` after. The rows of a
/// ring that keeps exactly its window (the DSpark context ring) and the
/// clamp of [`ring_rows`]. Any row-count width: the callers hold theirs as
/// `usize` and `u64`.
#[must_use]
pub fn window_rows<T: Ord>(window: T, positions: T) -> T {
    positions.min(window)
}

/// Rows a window layer's ring holds at `ctx_max`: the window plus one prompt
/// batch ([`PROMPT_BATCH`]), padded up to a multiple of `RING_ALIGN`, and
/// never past `ctx_max`. A pass of up to a batch appends its rows before it
/// reads, so the window's oldest row survives it.
#[must_use]
pub fn ring_rows(window: u64, ctx_max: u64) -> u64 {
    let span = window.saturating_add(PROMPT_BATCH - 1);
    window_rows(span.div_ceil(RING_ALIGN) * RING_ALIGN, ctx_max)
}

/// Rows the ring of a loop pass past the first holds at `ctx_max` positions, for a pass that
/// attends its own last `window` rows beside another bank
/// ([`models::LoopSpec::later_window`]): the window and one fewer than the `batch` rows its widest
/// launch appends, so a launch's rows never land on one its first row still reads, and never past
/// `ctx_max`. Exact, where [`ring_rows`] pads: the ring sits behind the first pass's rows in one
/// tensor, and its rows are named by a list, not walked as a ring.
#[must_use]
pub fn later_rows(window: u64, batch: u64, ctx_max: u64) -> u64 {
    window_rows(window.saturating_add(batch.saturating_sub(1)), ctx_max)
}

/// How many rows a window layer holds. A full layer holds `ctx_max` under
/// either choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// The engine's default: [`ring_rows`] rows.
    Ring,
    /// Every position. The default-context search and the oracle sequence
    /// use this term.
    Plane,
}

impl Rows {
    /// Rows held under this choice. No window means a full layer.
    #[must_use]
    pub fn count(self, window: Option<u64>, ctx_max: u64) -> u64 {
        match (self, window) {
            (Self::Ring, Some(w)) => ring_rows(w, ctx_max),
            _ => ctx_max,
        }
    }
}

/// Whether a cut of `depth` positions (`pos - n`) still leaves the keys the
/// pass at `n` reads. A plane (`rows == ctx`) does. A ring holds
/// `[pos - rows, pos)` and that pass appends row `n` and reads
/// `[n - window + 1, n]`, so the cut is free when
/// `depth <= rows - window + 1`. The ring is at least the window plus one
/// prompt batch minus one, which is why a cut inside that slack writes
/// nothing.
#[must_use]
pub fn cut_depth_keeps(depth: u64, rows: u64, ctx: u64, window: u64) -> bool {
    if rows == ctx {
        return true;
    }
    depth <= ring_cut_reach(rows, window)
}

/// The positions a window ring of `rows` rows over `window` takes back, from the end the ring
/// was last written to: `rows - window + 1`, the slack [`cut_depth_keeps`] spends.
#[must_use]
pub const fn ring_cut_reach(rows: u64, window: u64) -> u64 {
    rows.saturating_sub(window).saturating_add(1)
}

/// The ring rows a copy taken at `at` keeps of a window ring of `rows` rows over `window` keys
/// (position `p` at row `p mod rows`): the rows of the `window - 1` positions below `at`, which
/// the pass at `at` reads (`[at - window + 1, at)`, [`cut_depth_keeps`]'s), as two runs of rows in
/// position order, the second empty unless the span wraps the ring. A position below 0 is the row
/// it wraps to, so every copy is `window - 1` rows long whatever `at` is; a later pass never reads
/// those rows. A copy of these rows, written back at the same rows, gives a pass at `at` every key
/// it reads below `at` however far past `at` the ring was written since.
///
/// # Panics
///
/// On a window of no key, or a window past the ring's rows, by name.
#[must_use]
pub fn window_keep_runs(at: u64, window: u64, rows: u64) -> [std::ops::Range<u64>; 2] {
    assert!(
        window >= 1 && window <= rows,
        "window_keep_runs: a window of {window} keys over a ring of {rows} rows"
    );
    let keep = window - 1;
    let start = (at % rows + rows - keep) % rows;
    let end = start + keep;
    if end <= rows {
        [start..end, 0..0]
    } else {
        [start..rows, 0..end - rows]
    }
}

/// The positions a recurrent conv ring of [`conv_ring_rows`] rows takes back, from the end the
/// ring was last written to. A step at `q` reads the inputs of `q - (conv - 1) .. q - 1`, each in
/// slot `p mod rows`; the slot of the oldest is next written by `q - (conv - 1) + rows`, so the
/// ring still holds them while the written end is at most `rows - (conv - 1)` = [`PASS_ROWS`]
/// positions past `q`.
///
/// # Panics
///
/// On a conv of no tap, by name.
#[must_use]
pub const fn conv_cut_reach(conv: usize) -> usize {
    conv_cut_reach_for(conv, PASS_ROWS)
}

/// [`conv_cut_reach`] of a ring of [`conv_ring_rows_for`] `(conv, pass)` rows: `pass` positions.
/// A verify window of `pass` rows written from `p` leaves the written end `p + pass`; a window
/// that keeps only its first row rolls back to `p + 1`, `pass - 1` below that end, and a step
/// there reads the inputs of `p - (conv - 2) .. p`, which the ring holds.
///
/// # Panics
///
/// On a conv of no tap or a pass of no row, by name.
#[must_use]
pub const fn conv_cut_reach_for(conv: usize, pass: usize) -> usize {
    conv_ring_rows_for(conv, pass) - (conv - 1)
}

/// The positions a body whose stores are all positional takes back, from the end its writes
/// reached: the least of its conv ring's ([`conv_cut_reach`] of the `conv`-tap conv) and each
/// window ring's ([`ring_cut_reach`] of `(rows, window)`, the rings alone: a plane takes any
/// cut). A rollback needs no checkpoint inside it.
///
/// # Panics
///
/// On a conv of no tap, by name.
#[must_use]
pub fn rollback_reach(conv: usize, rings: impl IntoIterator<Item = (u64, u64)>) -> u32 {
    rollback_reach_for(conv, PASS_ROWS, rings)
}

/// [`rollback_reach`] of a body whose conv ring takes back a call of `pass` positions
/// ([`conv_cut_reach_for`]).
///
/// # Panics
///
/// On a conv of no tap or a pass of no row, by name.
#[must_use]
pub fn rollback_reach_for(
    conv: usize,
    pass: usize,
    rings: impl IntoIterator<Item = (u64, u64)>,
) -> u32 {
    let least = rings
        .into_iter()
        .map(|(rows, window)| ring_cut_reach(rows, window))
        .fold(conv_cut_reach_for(conv, pass) as u64, u64::min);
    u32::try_from(least).unwrap_or(u32::MAX)
}

/// The lowest position a body whose writes reached `end` (one past the highest position any
/// step or pass wrote since the last reset) takes back to, given its [`rollback_reach`]. The depth
/// is measured from the written end, not from where the body stands: a rollback leaves the rows
/// it passed over where they are, so a second one is as deep as the first and the span between.
#[must_use]
pub const fn rollback_floor(end: u32, reach: u32) -> u32 {
    end.saturating_sub(reach)
}

/// The lowest position a body takes back to by position, no copy, given the end its window rings
/// were last written to (or stand at after a restore, [`ring_written_end`]): the pass at `at`
/// appends row `at` and reads the keys of `[at - window + 1, at)`, which a ring of `rows` over
/// `window` still holds while the written end is at most `at + `[`ring_cut_reach`]. A plane (no
/// ring) takes any position: 0. `rings` are the `(rows, window)` of the rings alone.
#[must_use]
pub fn ring_floor(end: u32, rings: impl IntoIterator<Item = (u64, u64)>) -> u32 {
    rings
        .into_iter()
        .map(|(rows, window)| ring_cut_reach(rows, window))
        .min()
        .map_or(0, |reach| {
            rollback_floor(end, u32::try_from(reach).unwrap_or(u32::MAX))
        })
}

/// The end a body's window rings stand at after a restore of a copy taken at `at` that holds the
/// rows of the keys the pass at `at` reads ([`window_keep_runs`]): `at` plus the least
/// [`ring_cut_reach`], so [`ring_floor`] of it is `at` itself. The rows of the positions below
/// those keys, and the rows past `at`, are whatever the ring held before the restore, so no
/// position below `at` is taken back by position; a pass or step writes the rows past `at` before
/// it reads them, and every position written past the end moves the floor up from there. No ring:
/// `at`.
#[must_use]
pub fn ring_written_end(at: u32, rings: impl IntoIterator<Item = (u64, u64)>) -> u32 {
    let reach = rings
        .into_iter()
        .map(|(rows, window)| ring_cut_reach(rows, window))
        .min()
        .map_or(0, |r| u32::try_from(r).unwrap_or(u32::MAX));
    at.saturating_add(reach)
}

/// Rows of a pooled key plane over `ctx` positions in pools of `pool`, the
/// last pool counted whole. `pool` is at least one.
#[must_use]
pub const fn pooled_rows(ctx: usize, pool: usize) -> usize {
    ctx.div_ceil(pool)
}

/// A gated-delta-rule layer's state and conv ring over `v_heads` value heads
/// and `k_heads` key heads of `state` values with a `conv`-tap conv, in
/// bytes: `v_heads` heads of `state × state` f32 and the ring's rows of the
/// conv's channels, `2·k_heads·state + v_heads·state`, in f32.
#[must_use]
pub const fn recurrent_bytes(v_heads: usize, k_heads: usize, state: usize, conv: usize) -> u64 {
    let (v, k, d) = (v_heads as u64, k_heads as u64, state as u64);
    let channels = 2 * k * d + v * d;
    v * d * d * F32_BYTES + conv_ring_bytes(conv, channels)
}

/// A Mamba-2 layer's stores in f32 values, `[state, ring]`: `d_inner` channels
/// of `d_state` scan state, and the conv ring's rows
/// ([`conv_ring_rows`] of the `conv`-tap conv) of `conv_dim` channels. The
/// plan counts a layer's store by these lengths and the card body allocates
/// it by them.
#[must_use]
pub const fn mamba2_lens(
    d_inner: usize,
    d_state: usize,
    conv: usize,
    conv_dim: usize,
) -> [usize; 2] {
    [d_inner * d_state, conv_ring_rows(conv) * conv_dim]
}

/// A Mamba-2 layer's stores in bytes ([`mamba2_lens`], f32): what it holds
/// whatever the context, one sequence's.
#[must_use]
pub const fn mamba2_bytes(d_inner: usize, d_state: usize, conv: usize, conv_dim: usize) -> u64 {
    let [state, ring] = mamba2_lens(d_inner, d_state, conv, conv_dim);
    (state + ring) as u64 * F32_BYTES
}

/// Rows of a verify on a model whose gated-delta-rule layers record it
/// (Qwen3.8's `Body38`): each row's key, update and head decay go into the
/// layer's record ([`delta_record_bytes`]), and the commit replays the kept
/// rows into the state's one lane.
pub const DELTA_VERIFY_ROWS: usize = 4;

/// F32s of a gated-delta-rule layer's verify record over `v_heads` value
/// heads of `state` values for up to `rows` rows: per row and value head the
/// key, the update and the head decay, `3·state` f32 (the decay's word
/// padded to the key's alignment). `None` past `usize`.
#[must_use]
pub const fn delta_record_words(v_heads: usize, state: usize, rows: usize) -> Option<usize> {
    let Some(row) = v_heads.checked_mul(state) else {
        return None;
    };
    let Some(row) = row.checked_mul(3) else {
        return None;
    };
    rows.checked_mul(row)
}

/// Bytes of [`delta_record_words`].
///
/// # Panics
///
/// A record past `usize`, by name.
#[must_use]
pub const fn delta_record_bytes(v_heads: usize, state: usize, rows: usize) -> u64 {
    match delta_record_words(v_heads, state, rows) {
        Some(words) => words as u64 * F32_BYTES,
        None => panic!("delta_record_bytes: a record past usize"),
    }
}

/// Bytes a gated-delta-rule layer holds past [`recurrent_bytes`]' one state
/// lane when it keeps `lanes` lanes (at least one) over `v_heads` value
/// heads of `state × state` f32: the other `lanes − 1` lanes and a u32
/// stamp a lane (the position the lane's state stands at).
///
/// # Panics
///
/// On no lane, by name.
#[must_use]
pub const fn delta_lane_bytes(v_heads: usize, state: usize, lanes: usize) -> u64 {
    assert!(lanes >= 1, "delta_lane_bytes: a state of at least one lane");
    let (v, d, l) = (v_heads as u64, state as u64, lanes as u64);
    (l - 1) * v * d * d * F32_BYTES + l * U32_BYTES
}

/// Tokens of a chunk of the chunked gated delta rule a prompt runs on a
/// model with a carry (Qwen3.8's `Body38`).
pub const DELTA_CHUNK_ROWS: usize = 16;

/// Rows of a gated-delta-rule layer's carry: the tokens of the chunk a call
/// left out of the state, a chunk at most (a call that ends inside a chunk,
/// or a prompt's closing call that keeps the chunk its last id completes).
pub const DELTA_CARRY_ROWS: usize = DELTA_CHUNK_ROWS;

/// Words before a carry's rows: the rows' count, the position after them
/// and two spare words.
pub const DELTA_CARRY_HEAD: usize = 4;

/// Bytes of a gated-delta-rule layer's carry over `v_heads` value heads and
/// `k_heads` key heads of `state` values: [`DELTA_CARRY_HEAD`] words, then
/// [`DELTA_CARRY_ROWS`] rows of the key and value heads and each row's β
/// and decay a value head, in f32.
#[must_use]
pub const fn delta_carry_bytes(v_heads: usize, k_heads: usize, state: usize) -> u64 {
    let row = (k_heads + v_heads) * state + 2 * v_heads;
    (DELTA_CARRY_HEAD + DELTA_CARRY_ROWS * row) as u64 * F32_BYTES
}

/// A PLE conv ring of `taps` taps `dilation` apart over `streams` streams
/// of `n_embd` values, in bytes (f32).
#[must_use]
pub const fn ple_ring_bytes(taps: usize, dilation: usize, streams: usize, n_embd: usize) -> u64 {
    ple_ring_rows(taps, dilation) as u64 * (streams * n_embd) as u64 * F32_BYTES
}

/// A GQA position's K and V over `kv_heads` heads of `head_dim`, in f16.
#[must_use]
pub const fn kv_row_bytes(kv_heads: usize, head_dim: usize) -> u64 {
    2 * (kv_heads * head_dim) as u64 * F16_BYTES
}

/// A GQA position's K and V over `kv_heads` heads of `head_dim` in q8_0's
/// two-plane layout: per side a code byte and a f16 scale's half byte every
/// 32 values (`2 + 32·1 = 34` bytes a block, `17/16` a value), both planes
/// quantized together by the one format choice.
#[must_use]
pub const fn kv_q8_row_bytes(kv_heads: usize, head_dim: usize) -> u64 {
    assert!(head_dim.is_multiple_of(32), "a q8_0 block covers 32 values");
    2 * (kv_heads * head_dim) as u64 * 17 / 16
}

/// A GQA layer's K and V over `ctx` positions: [`kv_q8_row_bytes`] a position when `q8`, else
/// [`kv_row_bytes`].
#[must_use]
pub const fn kv_plane_bytes(kv_heads: usize, head_dim: usize, q8: bool, ctx: u64) -> u64 {
    ctx * if q8 {
        kv_q8_row_bytes(kv_heads, head_dim)
    } else {
        kv_row_bytes(kv_heads, head_dim)
    }
}

/// A GQA layer's K and V over `ctx` positions for arbitrary per-head K and V row byte widths
/// (`k_row_bytes`, `v_row_bytes` — e.g. from `model::arch::kv_quant::KvSideFmt::row_bytes`).
#[must_use]
pub const fn kv_plane_bytes_pair(
    kv_heads: usize,
    k_row_bytes: u64,
    v_row_bytes: u64,
    ctx: u64,
) -> u64 {
    ctx * (kv_heads as u64) * (k_row_bytes + v_row_bytes)
}

/// A selecting attention layer's positional bytes at `ctx` positions for arbitrary per-head K and
/// V row byte widths (index/pooled keys stay FP16).
#[must_use]
pub const fn selecting_rows_bytes_pair(
    kv_heads: usize,
    k_row_bytes: u64,
    v_row_bytes: u64,
    idx_dim: usize,
    pool: usize,
    ctx: usize,
) -> u64 {
    kv_plane_bytes_pair(kv_heads, k_row_bytes, v_row_bytes, ctx as u64)
        + pooled_rows(ctx, pool) as u64 * idx_dim as u64 * F16_BYTES
}

/// A selecting attention layer's total bytes at `ctx` positions for arbitrary per-head K and V row
/// byte widths: [`selecting_rows_bytes_pair`] plus its FP16 raw index key ring.
#[must_use]
pub const fn selecting_bytes_pair(
    kv_heads: usize,
    k_row_bytes: u64,
    v_row_bytes: u64,
    idx_dim: usize,
    pool: usize,
    ctx: usize,
) -> u64 {
    selecting_rows_bytes_pair(kv_heads, k_row_bytes, v_row_bytes, idx_dim, pool, ctx)
        + index_ring_bytes(idx_dim, pool)
}

/// A dense attention layer's bytes at `ctx` positions: each position's K and
/// V ([`kv_row_bytes`]) and nothing else — the MTP draft layer's store, which
/// attends to every position it holds.
#[must_use]
pub const fn dense_kv_bytes(kv_heads: usize, head_dim: usize, ctx: usize) -> u64 {
    ctx as u64 * kv_row_bytes(kv_heads, head_dim)
}

/// Rows of a selecting layer's raw index key ring: the keys of a pool not
/// yet complete (`pool − 1` positions) and a pass, so a cut anywhere inside
/// a pass of up to [`PASS_ROWS`] positions still finds every key its next
/// pool reads.
///
/// # Panics
///
/// On a pool of no position, by name.
#[must_use]
pub const fn index_ring_rows(pool: usize) -> usize {
    assert!(
        pool >= 1,
        "index_ring_rows: a pool of at least one position"
    );
    pool - 1 + PASS_ROWS
}

/// A selecting layer's raw index key ring in bytes: [`index_ring_rows`] rows
/// of `idx_dim` f16 values.
#[must_use]
pub const fn index_ring_bytes(idx_dim: usize, pool: usize) -> u64 {
    index_ring_rows(pool) as u64 * idx_dim as u64 * F16_BYTES
}

/// A selecting attention layer's positional bytes at `ctx` positions: each
/// position's K and V ([`kv_plane_bytes`] in the layout `q8` names), and one
/// pooled key of `idx_dim` f16 a pool of `pool` positions ([`pooled_rows`]).
/// What a sequence state carries of the layer by position. The index keys
/// stay f16 in either layout.
#[must_use]
pub const fn selecting_rows_bytes(
    kv_heads: usize,
    head_dim: usize,
    q8: bool,
    idx_dim: usize,
    pool: usize,
    ctx: usize,
) -> u64 {
    kv_plane_bytes(kv_heads, head_dim, q8, ctx as u64)
        + pooled_rows(ctx, pool) as u64 * idx_dim as u64 * F16_BYTES
}

/// A selecting attention layer's bytes at `ctx` positions: its positional
/// rows ([`selecting_rows_bytes`]) and its raw index key ring
/// ([`index_ring_bytes`]).
#[must_use]
pub const fn selecting_bytes(
    kv_heads: usize,
    head_dim: usize,
    q8: bool,
    idx_dim: usize,
    pool: usize,
    ctx: usize,
) -> u64 {
    selecting_rows_bytes(kv_heads, head_dim, q8, idx_dim, pool, ctx)
        + index_ring_bytes(idx_dim, pool)
}

/// How a step reads a by-position buffer: every row (`Scan`) or a bounded list of rows (`Select`).
/// The architecture fact that decides where a buffer's pages may live: a scanned buffer is read
/// whole every step, so a host page would cost the step its whole size at the host link's rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Scan,
    Select { rows: u64 },
}

/// Where a by-position buffer's pages may live, read from its [`Access`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// The card only.
    Card,
    /// The card or the host.
    Host,
}

impl Access {
    /// A `Scan` buffer is card-only, a `Select` buffer may sit on the host.
    #[must_use]
    pub const fn class(self) -> Class {
        match self {
            Access::Scan => Class::Card,
            Access::Select { .. } => Class::Host,
        }
    }
}

/// One by-position buffer of a layer's store: `runs` runs of `rows(ctx)` rows of `row` bytes, one
/// row every `per` positions (a pooled key's row covers `per`). `runs` is the head-run count a
/// room pages each run of apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PosBuf {
    pub what: &'static str,
    pub row: u64,
    pub per: u64,
    pub runs: u64,
    pub access: Access,
}

impl PosBuf {
    /// Rows of one run over `positions` positions: the last partial row counted whole.
    #[must_use]
    pub fn rows(&self, positions: u64) -> u64 {
        positions.div_ceil(self.per)
    }

    /// One run's bytes over `positions` positions.
    #[must_use]
    pub fn run_bytes(&self, positions: u64) -> u64 {
        self.rows(positions).saturating_mul(self.row)
    }

    /// The buffer's exact bytes over `positions` positions.
    #[must_use]
    pub fn bytes(&self, positions: u64) -> u64 {
        self.run_bytes(positions).saturating_mul(self.runs)
    }
}

/// Every layer's by-position buffers, times the sequences that hold them; the fixed stores (rings,
/// recurrent and compressor states) are not in it. One declaration for the plan's floor and
/// padding terms and the card body's room constructors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PosLayout {
    layers: std::sync::Arc<[Vec<PosBuf>]>,
    slots: u64,
}

impl PosLayout {
    /// The layout of one sequence: `layers[l]` is layer `l`'s buffers.
    #[must_use]
    pub fn new(layers: Vec<Vec<PosBuf>>) -> PosLayout {
        PosLayout {
            layers: layers.into(),
            slots: 1,
        }
    }

    /// The same layout held by `slots` sequences: every byte count times `slots`.
    #[must_use]
    pub fn times(&self, slots: u64) -> PosLayout {
        PosLayout {
            layers: std::sync::Arc::clone(&self.layers),
            slots: self.slots.saturating_mul(slots),
        }
    }

    /// Layer `layer`'s buffers; none past the layers it names.
    #[must_use]
    pub fn buffers(&self, layer: usize) -> &[PosBuf] {
        self.layers.get(layer).map_or(&[], Vec::as_slice)
    }

    /// `layer`'s exact by-position bytes over `positions` positions.
    #[must_use]
    pub fn bytes(&self, layer: usize, positions: u64) -> u64 {
        self.sum(layer, |_| true, |b| b.bytes(positions))
    }

    /// The bytes of `layer`'s `Select` buffers over `positions` positions: the part a host-backed
    /// room holds off the card.
    #[must_use]
    pub fn host_able(&self, layer: usize, positions: u64) -> u64 {
        self.sum(
            layer,
            |b| b.access.class() == Class::Host,
            |b| b.bytes(positions),
        )
    }

    /// `layer`'s bytes over `positions` positions with every run rounded up to whole pages of
    /// `page(class)`, the class of a buffer being its [`Access::class`]; a buffer whose class
    /// has no page (`None`) holds none. A room backs whole pages run by run.
    #[must_use]
    pub fn paged(&self, layer: usize, positions: u64, page: impl Fn(Class) -> Option<u64>) -> u64 {
        self.sum(
            layer,
            |b| page(b.access.class()).is_some(),
            |b| {
                let page = page(b.access.class()).expect("filtered to the classes with a page");
                b.run_bytes(positions)
                    .div_ceil(page)
                    .saturating_mul(page)
                    .saturating_mul(b.runs)
            },
        )
    }

    /// The bytes `layer`'s buffers hold past their exact rows at `positions` positions when every
    /// buffer (its runs together) is rounded up to whole pages of `page(class)`: a class with no
    /// page (`None`) holds none and adds none. The rounding the plan reserves at the cap; `None`
    /// past u64.
    #[must_use]
    pub fn padding(
        &self,
        layer: usize,
        positions: u64,
        page: impl Fn(Class) -> Option<u64>,
    ) -> Option<u64> {
        let mut extra = 0u64;
        for b in self.buffers(layer) {
            let Some(page) = page(b.access.class()) else {
                continue;
            };
            let bytes = b.bytes(positions);
            let whole = bytes.div_ceil(page).checked_mul(page)?;
            extra = extra.checked_add(whole - bytes)?;
        }
        extra.checked_mul(self.slots)
    }

    /// `layer`'s `Select` buffers over `positions` positions, each buffer (its runs together)
    /// rounded up to whole pages of `page`, per sequence, then times the slots: what a host room holds
    /// once its sequences reach every position; `None` past u64.
    #[must_use]
    pub fn host_whole(&self, layer: usize, positions: u64, page: u64) -> Option<u64> {
        let mut whole = 0u64;
        for b in self.buffers(layer) {
            if b.access.class() != Class::Host {
                continue;
            }
            let bytes = b.bytes(positions);
            whole = whole.checked_add(bytes.div_ceil(page).checked_mul(page)?)?;
        }
        whole.checked_mul(self.slots)
    }

    /// Whether any layer holds a buffer a host-backed room may back ([`Class::Host`], a `Select`
    /// buffer): the layout has a host term to grow. A layout of scanned buffers alone is card-only
    /// whatever `BLOOMERY_KV_HOST` says.
    #[must_use]
    pub fn host_capable(&self) -> bool {
        self.layers
            .iter()
            .flatten()
            .any(|b| b.access.class() == Class::Host)
    }

    /// Layers the layout names.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    fn sum(
        &self,
        layer: usize,
        keep: impl Fn(&PosBuf) -> bool,
        of: impl Fn(&PosBuf) -> u64,
    ) -> u64 {
        self.buffers(layer)
            .iter()
            .filter(|b| keep(b))
            .map(of)
            .fold(0u64, u64::saturating_add)
            .saturating_mul(self.slots)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DELTA_VERIFY_ROWS, PASS_ROWS, PROMPT_BATCH, RING_ALIGN, Rows, conv_cut_reach,
        conv_cut_reach_for, conv_ring_bytes, conv_ring_bytes_for, conv_ring_rows,
        conv_ring_rows_for, cut_depth_keeps, delta_carry_bytes, delta_lane_bytes,
        delta_record_bytes, delta_record_words, dense_kv_bytes, index_ring_bytes, index_ring_rows,
        kv_plane_bytes, kv_row_bytes, later_rows, mamba2_bytes, mamba2_lens, ple_ring_bytes,
        ple_ring_rows, pooled_rows, recurrent_bytes, ring_cut_reach, ring_floor, ring_rows,
        ring_written_end, rollback_floor, rollback_reach, rollback_reach_for, selecting_bytes,
        selecting_rows_bytes, window_keep_runs, window_rows,
    };

    /// A GQA layer's planes over `ctx` positions are `ctx` rows of the layout asked for: f16 K and V,
    /// or q8_0's 17/16 byte a value. Mutant: the two layouts swapped, or `ctx` not applied.
    #[test]
    fn a_gqa_layers_planes_are_ctx_rows_of_its_layout() {
        assert_eq!(kv_plane_bytes(4, 128, false, 32_768), 32_768 * 2048);
        assert_eq!(kv_plane_bytes(4, 128, true, 32_768), 32_768 * 1088);
        assert_eq!(kv_plane_bytes(4, 128, false, 0), 0);
    }

    /// A later pass's ring keeps its window through the widest launch: a launch of `batch` rows ends
    /// `batch - 1` past its first row, whose window starts `window - 1` before it, so
    /// `window + batch - 1` rows hold both. A one-row launch holds the window alone, and no ring
    /// passes the context. Mutant: the window alone at any launch (the 4,096-row launch's last rows
    /// then land on the window of its first), or the multiple-of-`RING_ALIGN` pad of a window layer.
    #[test]
    fn a_later_passes_ring_is_its_window_and_the_launch() {
        assert_eq!(later_rows(128, 1, 1 << 20), 128);
        assert_eq!(later_rows(128, 512, 1 << 20), 639);
        assert_eq!(later_rows(128, 4_096, 1 << 20), 4_223);
        assert_eq!(later_rows(128, 512, 100), 100);
        assert_eq!(later_rows(u64::MAX, 2, 7), 7);
    }

    /// A conv ring is `conv_ring_rows` rows of `channels` f32: a seven-tap conv over 2,048 channels
    /// holds 14 rows, 14 · 2,048 · 4 = 114,688 bytes; a four-tap conv over 10,240 channels 11
    /// rows, 450,560 bytes (the ring term of [`recurrent_bytes`]). Mutant: f16 bytes, or `conv`
    /// rows (the pass left out).
    #[test]
    fn a_conv_ring_is_its_rows_of_f32_channels() {
        assert_eq!(conv_ring_bytes(7, 2048), 114_688);
        assert_eq!(conv_ring_bytes(4, 10_240), 450_560);
        assert_eq!(
            recurrent_bytes(48, 16, 128, 4) - 48 * 128 * 128 * 4,
            conv_ring_bytes(4, 10_240)
        );
    }

    /// A Mamba-2 layer of 32 channels at state 128 with a 4-tap conv over
    /// 1,056 conv channels: 4,096 f32 of scan state and eleven conv rows.
    #[test]
    fn mamba2_sizes() {
        assert_eq!(mamba2_lens(32, 128, 4, 1056), [4096, 11 * 1056]);
        assert_eq!(mamba2_bytes(32, 128, 4, 1056), (4096 + 11 * 1056) * 4);
    }

    /// Qwen3.8's sizes: a GDN layer holds 48 heads of 128 × 128 f32,
    /// eleven conv rows of 10,240 f32 channels and a carry of four words and
    /// sixteen rows of 64 heads of 128 f32 and 2 × 48 f32; the PLE ring 17
    /// rows of four 2,560-value streams; an attention position 2 × 2 × 256 f16 of K and V
    /// (17/16 B a value in q8_0), a 128-value pooled key per four positions, the last pool
    /// whole, and eleven raw index key rows of 128 f16 whatever the context.
    #[test]
    fn qwen38_sizes() {
        assert_eq!(conv_ring_rows(4), 11);
        assert_eq!(ple_ring_rows(4, 3), 17);
        assert_eq!(recurrent_bytes(48, 16, 128, 4), 3_145_728 + 11 * 10_240 * 4);
        assert_eq!(delta_carry_bytes(48, 16, 128), (4 + 16 * (8192 + 96)) * 4);
        assert_eq!(ple_ring_bytes(4, 3, 4, 2560), 696_320);
        assert_eq!(kv_row_bytes(2, 256), 2048);
        assert_eq!(index_ring_rows(4), 11);
        assert_eq!(index_ring_bytes(128, 4), 2816);
        assert_eq!(
            selecting_rows_bytes(2, 256, false, 128, 4, 4096),
            4096 * 2048 + 1024 * 256
        );
        assert_eq!(
            selecting_bytes(2, 256, false, 128, 4, 4096),
            4096 * 2048 + 1024 * 256 + 2816
        );
        assert_eq!(
            selecting_bytes(2, 256, false, 128, 4, 4097),
            4097 * 2048 + 1025 * 256 + 2816
        );
        // q8_0: 2 · 2 · 256 values at 17/16 B, the index keys unchanged.
        assert_eq!(
            selecting_bytes(2, 256, true, 128, 4, 4096),
            4096 * 1088 + 1024 * 256 + 2816
        );
    }

    /// Qwen3.8's MTP layer: 2 × 2 × 256 f16 of K and V a position and no
    /// index key, at every position to the context.
    #[test]
    fn qwen38_mtp_store() {
        assert_eq!(dense_kv_bytes(2, 256, 4096), 8_388_608);
        assert_eq!(dense_kv_bytes(2, 256, 32_768), 67_108_864);
        assert_eq!(dense_kv_bytes(2, 256, 1), 2048);
        assert_eq!(dense_kv_bytes(2, 256, 0), 0);
    }

    /// Qwen3.8's delta store past the one lane `recurrent_bytes` counts: the
    /// lane's u32 stamp and a record of four verify rows, 48 heads of 3 × 128
    /// f32 a row.
    #[test]
    fn qwen38_lane_and_record() {
        assert_eq!(DELTA_VERIFY_ROWS, 4);
        assert_eq!(delta_lane_bytes(48, 128, 1), 4);
        assert_eq!(
            delta_record_bytes(48, 128, DELTA_VERIFY_ROWS),
            4 * 48 * 384 * 4
        );
        assert_eq!(delta_record_words(usize::MAX, 128, 1), None);
    }

    #[test]
    #[should_panic(expected = "delta_lane_bytes: a state of at least one lane")]
    fn a_state_of_no_lane_is_refused() {
        let _ = delta_lane_bytes(48, 128, std::hint::black_box(0));
    }

    /// A conv of no tap has no reach: both ring sizes refuse it by name
    /// rather than wrap to a ring of `usize::MAX` rows.
    #[test]
    #[should_panic(expected = "conv_ring_rows: a conv of at least one tap")]
    fn a_conv_of_no_tap_is_refused() {
        let _ = conv_ring_rows(std::hint::black_box(0));
    }

    #[test]
    #[should_panic(expected = "ple_ring_rows: a conv of at least one tap")]
    fn a_ple_conv_of_no_tap_is_refused() {
        let _ = ple_ring_rows(std::hint::black_box(0), 3);
    }

    /// A window ring holds the positions appended so far until it fills, then
    /// its window: counted out as the length of the last `window` positions of
    /// `0..positions`, over a sweep that crosses the fill point.
    #[test]
    fn window_rows_are_the_last_window_positions() {
        for window in 0u64..=20 {
            for positions in 0u64..=40 {
                let kept = (positions.saturating_sub(window)..positions).count() as u64;
                assert_eq!(
                    window_rows(window, positions),
                    kept,
                    "window {window}, {positions} positions"
                );
            }
        }
    }

    /// The padded ring is the least multiple of 256 that holds the window and
    /// a prompt batch's other 511 rows, clamped to the context. The oracle
    /// counts the multiples out with the numbers written in, so a change to
    /// either constant or an off-by-one in the span turns this red; the
    /// anchors are the published MiMo trunk's window (128 positions in 768
    /// rows) and the edge where 513 fills 1,024 rows exactly.
    #[test]
    fn ring_rows_pad_the_window_and_a_batch() {
        assert_eq!((PROMPT_BATCH, RING_ALIGN), (512, 256));
        let least = |window: u64| (0u64..).map(|k| k * 256).find(|&r| r >= window + 511);
        let contexts = [
            0u64,
            1,
            255,
            256,
            257,
            511,
            512,
            639,
            640,
            767,
            768,
            769,
            1_023,
            1_024,
            1_025,
            1_279,
            1_280,
            1_281,
            4_160,
            1 << 20,
            u64::MAX,
        ];
        for window in 1u64..=1_300 {
            let span = least(window).expect("a multiple of 256 reaches any window");
            for ctx in contexts {
                assert_eq!(
                    ring_rows(window, ctx),
                    ctx.min(span),
                    "window {window}, context {ctx}"
                );
            }
        }
        assert_eq!(ring_rows(128, 4_160), 768);
        assert_eq!(ring_rows(513, 1 << 20), 1_024);
        assert_eq!(ring_rows(514, 1 << 20), 1_280);
        assert_eq!(ring_rows(8, 9), 9, "a ring never passes the context");
    }

    /// The row choice: a window layer on the ring holds [`ring_rows`], on the
    /// plane every position; a full layer holds the context either way.
    #[test]
    fn rows_choose_ring_or_plane() {
        assert_eq!(Rows::Ring.count(Some(128), 4_160), 768);
        assert_eq!(Rows::Plane.count(Some(128), 4_160), 4_160);
        assert_eq!(Rows::Ring.count(None, 4_160), 4_160);
        assert_eq!(Rows::Plane.count(None, 4_160), 4_160);
    }

    /// A ring cut keeps `n` through `rows - window + 1` positions and refuses
    /// the next one. A plane (`rows == ctx`) keeps a cut of any depth. At a
    /// context the ring still fills, the two are the same term.
    #[test]
    fn a_ring_cut_past_the_slack_is_refused() {
        let window = 128;
        let ctx = 4_160;
        let rows = ring_rows(window, ctx);
        assert_eq!(
            rows,
            (window + PROMPT_BATCH - 1).div_ceil(RING_ALIGN) * RING_ALIGN
        );
        assert!(rows < ctx, "the ring is shorter than this context");
        let slack = rows - window + 1;
        assert!(cut_depth_keeps(slack, rows, ctx, window));
        assert!(!cut_depth_keeps(slack + 1, rows, ctx, window));
        assert!(cut_depth_keeps(slack + 1, ctx, ctx, window));
        let filled = ring_rows(8, 9);
        assert_eq!(filled, 9);
        assert!(cut_depth_keeps(1_000, filled, 9, 8));
    }

    /// A feed of 1,600 leaves the written end at 1,600. The cut to 960 is
    /// depth 640, inside the slack. The end stays 1,600, so the cut to 950
    /// is depth 650 and is refused. Depth 10, measured from 960, is the
    /// overwritten-key reading.
    #[test]
    fn a_second_cut_is_measured_from_the_written_end() {
        let window = 128;
        let ctx = 4_160;
        let rows = ring_rows(window, ctx);
        let written = 1_600;
        let first = 960;
        let second = 950;
        assert!(cut_depth_keeps(written - first, rows, ctx, window));
        assert!(!cut_depth_keeps(written - second, rows, ctx, window));
        assert!(cut_depth_keeps(first - second, rows, ctx, window));
    }

    /// A conv ring as the kernels index it: the input of position `p` in slot `p mod rows`, a step
    /// at `q` reading the inputs of `q - d` (`d` in `1..conv`) from their slots, none before the
    /// sequence start. It holds the position each slot's input is of.
    struct SimRing {
        slots: Vec<Option<usize>>,
        conv: usize,
    }

    impl SimRing {
        fn new(conv: usize) -> SimRing {
            SimRing::with_pass(conv, PASS_ROWS)
        }

        /// The ring of a body that verifies windows of `pass` rows.
        fn with_pass(conv: usize, pass: usize) -> SimRing {
            SimRing {
                slots: vec![None; conv_ring_rows_for(conv, pass)],
                conv,
            }
        }

        fn write(&mut self, p: usize) {
            let rows = self.slots.len();
            self.slots[p % rows] = Some(p);
        }

        /// Whether a step at `q` finds the input of every predecessor it reads.
        fn reads_hold(&self, q: usize) -> bool {
            let rows = self.slots.len();
            (1..self.conv)
                .filter(|&d| q >= d)
                .all(|d| self.slots[(q - d) % rows] == Some(q - d))
        }
    }

    /// A conv ring takes back [`PASS_ROWS`] positions from the written end and not one more: a
    /// step at the position `depth` below the end finds its predecessors exactly while
    /// `depth <= PASS_ROWS`, for every conv of two taps up to eight, and
    /// [`conv_cut_reach`] and [`rollback_floor`] say so. Mutants: a floor that takes
    /// `PASS_ROWS + 1` fails its equality with `end - PASS_ROWS`; a ring a row short
    /// (`conv_ring_rows` one less) fails the reach's equality with `PASS_ROWS`.
    #[test]
    fn a_conv_ring_takes_back_a_pass_and_no_more() {
        for conv in 2..=8usize {
            assert_eq!(conv_cut_reach(conv), PASS_ROWS, "conv {conv}");
            assert_eq!(rollback_reach(conv, []) as usize, PASS_ROWS, "conv {conv}");
            let end = 40;
            let mut ring = SimRing::new(conv);
            (0..end).for_each(|p| ring.write(p));
            let floor = rollback_floor(end as u32, rollback_reach(conv, [])) as usize;
            assert_eq!(floor, end - PASS_ROWS);
            for q in end - PASS_ROWS - 3..=end {
                assert_eq!(
                    ring.reads_hold(q),
                    q >= floor,
                    "conv {conv}: a step at {q} after writes to {end}"
                );
            }
        }
    }

    /// The ring a body builds for a verify window of `pass` rows takes back `pass` positions from
    /// the written end and not one more, at the captured verify's 8 rows and at the wide
    /// window's 24 and 32, for every conv of two taps up to eight: a step at the position `depth`
    /// below the end finds its predecessors exactly while `depth <= pass`, and
    /// [`conv_cut_reach_for`], [`rollback_reach_for`] and [`rollback_floor`] say so. The three
    /// arithmetic functions of the captured verify are the `_for` ones at [`PASS_ROWS`]. Mutants: a
    /// ring a row short (`conv_ring_rows_for` returning `conv - 2 + pass`) fails the reach's
    /// equality with `pass` and the step at the floor; a reach that answers [`PASS_ROWS`] for a wide
    /// window fails the equality with `pass`.
    #[test]
    fn a_conv_ring_takes_back_the_window_it_is_built_for_and_no_more() {
        for conv in 1..=8usize {
            assert_eq!(conv_ring_rows(conv), conv_ring_rows_for(conv, PASS_ROWS));
            assert_eq!(conv_cut_reach(conv), conv_cut_reach_for(conv, PASS_ROWS));
            assert_eq!(
                rollback_reach(conv, [(1030, 1024)]),
                rollback_reach_for(conv, PASS_ROWS, [(1030, 1024)])
            );
            assert_eq!(
                conv_ring_bytes(conv, 10),
                conv_ring_bytes_for(conv, PASS_ROWS, 10)
            );
        }
        for pass in [PASS_ROWS, 24, 32] {
            for conv in 2..=8usize {
                let ctx = format!("conv {conv}, pass {pass}");
                assert_eq!(conv_ring_rows_for(conv, pass), conv - 1 + pass, "{ctx}");
                assert_eq!(conv_cut_reach_for(conv, pass), pass, "{ctx}");
                let reach = rollback_reach_for(conv, pass, []);
                assert_eq!(reach as usize, pass, "{ctx}");
                let end = 100;
                let mut ring = SimRing::with_pass(conv, pass);
                (0..end).for_each(|p| ring.write(p));
                let floor = rollback_floor(end as u32, reach) as usize;
                assert_eq!(floor, end - pass, "{ctx}");
                for q in end - pass - 3..=end {
                    assert_eq!(
                        ring.reads_hold(q),
                        q >= floor,
                        "{ctx}: a step at {q} after writes to {end}"
                    );
                }
            }
        }
    }

    /// A verify window of `pass` rows from `p` writes `p .. p + pass`, and a window whose first
    /// rejected draft is row 1 keeps its first row alone and rolls back to `p + 1`, `pass - 1`
    /// below the written end: the ring built for that window finds every input the step at `p + 1`
    /// reads, at 24 and at 32 rows and for every conv of two taps up to eight, where the 8-row ring
    /// of the captured verify has lost them (this is why a wide window needs its ring built for
    /// it). Mutant: `conv_ring_rows_for` that ignores `pass` (the 8-row ring) fails the first
    /// assertion.
    #[test]
    fn a_wide_window_that_keeps_only_its_first_row_is_taken_back() {
        for pass in [24, 32] {
            for conv in 2..=8usize {
                let p = 50;
                let window = |ring: &mut SimRing| {
                    (0..p + pass).for_each(|q| ring.write(q));
                };
                let (mut wide, mut captured) = (SimRing::with_pass(conv, pass), SimRing::new(conv));
                window(&mut wide);
                window(&mut captured);
                let end = (p + pass) as u32;
                let n = p + 1;
                assert!(
                    n >= rollback_floor(end, rollback_reach_for(conv, pass, [])) as usize,
                    "conv {conv}, pass {pass}: the floor takes the cut to {n}"
                );
                assert!(
                    wide.reads_hold(n),
                    "conv {conv}, pass {pass}: the step at {n} after a window written to {end}"
                );
                assert!(
                    !captured.reads_hold(n),
                    "conv {conv}, pass {pass}: the 8-row ring does not take the window back"
                );
                assert!(
                    n < rollback_floor(end, rollback_reach(conv, [])) as usize,
                    "conv {conv}, pass {pass}: the captured verify's floor refuses the cut"
                );
            }
        }
    }

    /// A ring of the Mini's visits' 6,656 channels at four taps holds `conv_ring_rows_for` rows: 11
    /// at the captured verify's 8, 27 at 24, 35 at 32 [derived: 3 + pass], so 292,864 B, 718,848 B
    /// and 931,840 B a visit; a pass of no position is refused by name. Mutant: `pass` dropped
    /// (the reach's 3 rows), or rows counted at f16.
    #[test]
    fn a_ring_for_a_wide_window_is_its_rows_of_f32_channels() {
        for (pass, rows, bytes) in [(8, 11, 292_864), (24, 27, 718_848), (32, 35, 931_840)] {
            assert_eq!(conv_ring_rows_for(4, pass), rows);
            assert_eq!(conv_ring_bytes_for(4, pass, 6_656), bytes);
        }
        assert_eq!(conv_ring_bytes(4, 6_656), 292_864);
    }

    #[test]
    #[should_panic(expected = "conv_ring_rows_for: a pass of at least one position")]
    fn a_ring_for_a_pass_of_no_position_is_refused_by_name() {
        let _ = conv_ring_rows_for(4, std::hint::black_box(0));
    }

    /// The depth is measured from the written end. Writes to 34 and a rollback to 30 leave the
    /// rows 30..34 in the ring; a second rollback to 24 is six positions below where the body
    /// stands and ten below the end, and the ring no longer holds the inputs of 22 and 21 (the
    /// writes of 33 and 32 took their slots). Measured from where the body stands, the rule would
    /// grant it. Mutant: the floor taken from the held position instead of the end fails.
    #[test]
    fn a_second_rollback_is_measured_from_the_written_end() {
        let conv = 4;
        let reach = rollback_reach(conv, []);
        let mut ring = SimRing::new(conv);
        (0..34).for_each(|p| ring.write(p));
        let (end, held) = (34u32, 30u32);
        let floor = rollback_floor(end, reach);
        assert_eq!(floor, 26);
        assert!(!ring.reads_hold(24), "the ring was taken for deeper");
        assert!(24 < floor, "a rollback to 24 passes the floor");
        assert!(held - reach <= 24, "from the held position it would pass");
        assert!(ring.reads_hold(26) && ring.reads_hold(30));
        assert!(!ring.reads_hold(25));
    }

    /// The reach is the least of the conv ring's and each window ring's: Inkling 2's four-tap
    /// conv and rings of 1,536 rows over a window of 1,024 take back eight (the conv's, the
    /// rings' being 513); a ring of the window and six rows takes back seven, and the tightest of
    /// two rings binds. A window ring's reach is the slack [`cut_depth_keeps`] spends: they agree
    /// at every depth.
    #[test]
    fn the_reach_is_the_least_of_the_conv_and_the_rings() {
        assert_eq!(rollback_reach(4, []), 8);
        assert_eq!(rollback_reach(4, [(1536, 1024)]), 8);
        assert_eq!(ring_cut_reach(1536, 1024), 513);
        assert_eq!(rollback_reach(4, [(1030, 1024)]), 7);
        assert_eq!(
            rollback_reach(4, [(1536, 1024), (1028, 1024), (1030, 1024)]),
            5
        );
        let (rows, ctx, window) = (1536u64, 4096u64, 1024u64);
        for depth in 0..=2000 {
            assert_eq!(
                cut_depth_keeps(depth, rows, ctx, window),
                depth <= ring_cut_reach(rows, window),
                "depth {depth}"
            );
        }
    }

    /// A pass at a position below the written end finds the keys it reads while the window rings
    /// were written at most [`ring_cut_reach`] past it, against a ring simulated write by write
    /// (position `p` at row `p mod rows`): at every written end and position the floor grants no
    /// position whose keys `[at - window + 1, at)` an overwrite took, and from the first position
    /// whose keys all exist it grants exactly the ones that survive. Inkling 2's ring of 1,536
    /// rows over 1,024 keys, written to 2,071 positions, takes back to 1,558 up; a plane has no
    /// floor; the tightest of two rings binds. Mutants: the slack taken without its `+ 1`
    /// (`rows - window`), or the conv ring's reach (8) in its place, fails the simulation.
    #[test]
    fn the_window_rings_floor_is_bounded_by_their_slack() {
        assert_eq!(ring_floor(2071, [(1536, 1024)]), 1558);
        assert_eq!(ring_floor(2071, []), 0);
        assert_eq!(ring_floor(300, [(1536, 1024)]), 0);
        assert_eq!(ring_floor(2071, [(1536, 1024), (1030, 1024)]), 2071 - 7);
        for (rows, window) in [(1536u64, 1024u64), (13, 8), (10, 8), (8, 8), (2, 2)] {
            for end in 0..3 * rows {
                // A row holds the highest position written to it; position `p` is intact while
                // no position `p + rows` was written, below the end.
                let intact = |p: u64| p + rows >= end;
                let floor = u64::from(ring_floor(
                    u32::try_from(end).expect("a position"),
                    [(rows, window)],
                ));
                for at in 0..=end {
                    let keys = at.saturating_sub(window - 1)..at;
                    let found = keys.clone().all(intact);
                    if at >= floor {
                        assert!(found, "rows {rows} window {window} end {end} at {at}");
                    }
                    if at + 1 >= window {
                        assert_eq!(
                            at >= floor,
                            found,
                            "rows {rows} window {window} end {end} at {at}"
                        );
                    }
                }
            }
        }
    }

    /// After a restore of a copy at `at` that holds the rows of `[at - window + 1, at)`
    /// ([`window_keep_runs`]) and any run of writes from `at` on, the floor grants no position
    /// whose keys are not what the copy and the writes left, against a ring simulated row by
    /// row: the restored rows hold their own positions, every other row a stale mark, and a
    /// write puts its position in its row. The floor is `at` until a write passes the slack
    /// ([`ring_written_end`] puts the end `ring_cut_reach` past `at`), then the written end's.
    /// Mutants, both red (run 2026-12-06): the end one short of the slack past `at` (`reach - 1`)
    /// puts the floor at `at - 1`, and `at` itself as the end puts it `reach` below `at`, onto
    /// rows the restore did not write: the stands-at-its-point assertion fails in both.
    #[test]
    fn a_restored_ring_stands_at_its_point_and_moves_up_with_the_writes() {
        assert_eq!(ring_written_end(1850, [(1536, 1024)]), 1850 + 513);
        assert_eq!(
            ring_floor(ring_written_end(1850, [(1536, 1024)]), [(1536, 1024)]),
            1850
        );
        assert_eq!(ring_written_end(1850, []), 1850);
        assert_eq!(
            ring_written_end(1850, [(1536, 1024), (1030, 1024)]),
            1850 + 7
        );
        // Every point and run of writes for the small rings; for Inkling 2's, the edges of the
        // slack and of the wrap, which the small rings' every case already covers in the large.
        let edges = [
            0u64, 1, 7, 8, 512, 513, 514, 1023, 1024, 1535, 1536, 1850, 3071,
        ];
        for (rows, window) in [(1536u64, 1024u64), (13, 8), (10, 8), (8, 8), (2, 2)] {
            let rings = [(rows, window)];
            let big = rows > 100;
            let ats: Vec<u64> = if big {
                edges.to_vec()
            } else {
                (0..2 * rows).collect()
            };
            let extras: Vec<u64> = if big {
                edges.to_vec()
            } else {
                (0..2 * rows).collect()
            };
            for &at in &ats {
                let restored = ring_written_end(u32::try_from(at).expect("a position"), rings);
                assert_eq!(
                    u64::from(ring_floor(restored, rings)),
                    at,
                    "rows {rows} window {window} at {at}: a restore stands at its point"
                );
                for &extra in &extras {
                    // The ring row by row: the position it holds, `None` for a stale mark.
                    let mut ring: Vec<Option<u64>> = vec![None; rows as usize];
                    for p in at.saturating_sub(window - 1)..at {
                        ring[(p % rows) as usize] = Some(p);
                    }
                    for p in at..at + extra {
                        ring[(p % rows) as usize] = Some(p);
                    }
                    let end = restored.max(u32::try_from(at + extra).expect("a position"));
                    let floor = u64::from(ring_floor(end, rings));
                    assert_eq!(
                        floor,
                        at.max((at + extra).saturating_sub(ring_cut_reach(rows, window))),
                        "rows {rows} window {window} at {at} extra {extra}"
                    );
                    let top = at + extra;
                    let qs: Vec<u64> = if big {
                        vec![floor, floor + 1, (floor + top) / 2, top]
                    } else {
                        (floor..=top).collect()
                    };
                    for q in qs.into_iter().filter(|q| (floor..=top).contains(q)) {
                        for p in q.saturating_sub(window - 1)..q {
                            assert_eq!(
                                ring[(p % rows) as usize],
                                Some(p),
                                "rows {rows} window {window} at {at} extra {extra}: a pass at \
                                 {q} reads {p}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The rows a window copy keeps are the rows of the `window - 1` positions below `at`, in
    /// position order (a position below 0 at the row it wraps to), against an oracle that maps
    /// each position to its row one by one; Inkling 2's ring of 1,536 rows over 1,024 keys at the
    /// prefix mark 1,850 wraps. Mutant: `window` rows kept, the span started at `at - window`, or
    /// the wrapped run's rows taken from the ring's end.
    #[test]
    fn a_window_copy_keeps_the_rows_of_the_keys_below_its_position() {
        assert_eq!(window_keep_runs(1850, 1024, 1536), [827..1536, 0..314]);
        assert_eq!(window_keep_runs(1023, 1024, 1536), [0..1023, 0..0]);
        for rows in [1u64, 2, 5, 8, 13] {
            for window in 1..=rows {
                for at in 0..3 * rows {
                    let runs = window_keep_runs(at, window, rows);
                    let got: Vec<u64> = runs.iter().flat_map(Clone::clone).collect();
                    let want: Vec<u64> = (0..window - 1)
                        .map(|i| {
                            let p = i128::from(at) - i128::from(window) + 1 + i128::from(i);
                            u64::try_from(p.rem_euclid(i128::from(rows))).expect("a row")
                        })
                        .collect();
                    assert_eq!(got, want, "at {at} window {window} rows {rows}");
                    assert!(runs[1].is_empty() || runs[0].end == rows, "{runs:?}");
                }
            }
        }
    }

    /// A window copy of a window wider than its ring is refused by name.
    #[test]
    #[should_panic(expected = "a window of 9 keys over a ring of 8 rows")]
    fn a_window_past_its_ring_is_refused() {
        let _ = window_keep_runs(0, 9, 8);
    }

    /// The pooled plane counts a partial last pool whole and nothing past it.
    #[test]
    fn pooled_rows_round_up() {
        for (ctx, want) in [
            (0usize, 0usize),
            (1, 1),
            (4, 1),
            (5, 2),
            (8, 2),
            (2051, 513),
        ] {
            assert_eq!(pooled_rows(ctx, 4), want, "ctx {ctx}");
        }
    }
}

#[cfg(test)]
mod pos_layout_tests {
    use super::{Access, Class, PosBuf, PosLayout, kv_plane_bytes, selecting_rows_bytes};

    const MIB2: u64 = 2 << 20;

    /// One selecting layer as Qwen3.8 holds it: K and V planes of `[ctx][head]` runs, one run a
    /// kv head, f16 or q8_0 (data and scales), and a pooled key a pool of 4, scanned.
    fn selecting_layer(q8: bool) -> Vec<PosBuf> {
        let select = Access::Select { rows: 2_051 };
        let plane = |what, row| PosBuf {
            what,
            row,
            per: 1,
            runs: 2,
            access: select,
        };
        let mut bufs = if q8 {
            vec![
                plane("k data", 256),
                plane("k scales", 16),
                plane("v data", 256),
                plane("v scales", 16),
            ]
        } else {
            vec![plane("k", 512), plane("v", 512)]
        };
        bufs.push(PosBuf {
            what: "pooled",
            row: 256,
            per: 4,
            runs: 1,
            access: Access::Scan,
        });
        bufs
    }

    fn layout(q8: bool) -> PosLayout {
        PosLayout::new(vec![vec![], selecting_layer(q8)])
    }

    /// The descriptor's bytes are the size rules' bytes in both cache layouts, its host-able part
    /// is the planes alone, and a layer it does not name is empty.
    #[test]
    fn bytes_and_host_able_follow_the_size_rules() {
        for q8 in [false, true] {
            let l = layout(q8);
            for ctx in [0u64, 1, 4, 5, 2_051, 8_192, 262_144] {
                assert_eq!(
                    l.bytes(1, ctx),
                    selecting_rows_bytes(2, 256, q8, 128, 4, ctx as usize),
                    "q8 {q8} ctx {ctx}"
                );
                assert_eq!(l.host_able(1, ctx), kv_plane_bytes(2, 256, q8, ctx));
            }
            assert_eq!((l.bytes(0, 4096), l.bytes(7, 4096)), (0, 0));
        }
    }

    /// The class is the access fact: scanned is card-only, selected may sit on the host.
    #[test]
    fn a_scanned_buffer_is_card_class_and_a_selected_one_host_class() {
        assert_eq!(Access::Scan.class(), Class::Card);
        assert_eq!(Access::Select { rows: 1 }.class(), Class::Host);
    }

    /// A layout has a host term to grow only where a buffer is host-class: the selecting layers'
    /// planes are, a layout of scanned buffers alone (K3's latent cache) and an empty one are not,
    /// so a family whose body yields host experts to its host K/V's growth arms the planner's
    /// growth (`KvBytes::host_yields` of the placement crate) on the first and on nothing else.
    /// Mutant: `host_capable` true for a scanned buffer.
    #[test]
    fn a_layout_is_host_capable_by_a_selected_buffer_only() {
        assert!(layout(false).host_capable());
        assert!(layout(true).host_capable());
        let scanned = |what| PosBuf {
            what,
            row: 256,
            per: 1,
            runs: 1,
            access: Access::Scan,
        };
        let card_only = PosLayout::new(vec![vec![scanned("cache")], vec![scanned("index")]]);
        assert!(!card_only.host_capable());
        assert!(!PosLayout::new(vec![vec![], vec![]]).host_capable());
        let mixed = PosLayout::new(vec![
            vec![scanned("cache")],
            vec![PosBuf {
                what: "cache",
                row: 256,
                per: 1,
                runs: 1,
                access: Access::Select { rows: 4 },
            }],
        ]);
        assert!(mixed.host_capable(), "one selected layer is enough");
    }

    /// A room backs whole pages run by run: at 8,192 positions each 512 B plane run is 4 MiB, 2
    /// pages, and the pooled run (2,048 rows of 256 B = 0.5 MiB) one page, the design's 226.5 MB a
    /// 12-layer slot.
    #[test]
    fn paged_rounds_each_run_not_the_buffer() {
        let l = layout(false);
        let page = |_| Some(MIB2);
        // K and V, 2 runs each, 2 pages a run, and one pooled page.
        assert_eq!(l.paged(1, 8_192, page), (2 * 2 * 2 + 1) * MIB2);
        assert_eq!(l.paged(1, 8_192, page) * 12, 226_492_416);
        // A class with no page holds none: the host classes off the card.
        let card_only = |c| (c == Class::Card).then_some(MIB2);
        assert_eq!(l.paged(1, 8_192, card_only), MIB2);
        // The runs of a buffer round apart: two runs of 3 MiB are 4 MiB each, though the buffer's
        // 6 MiB is whole pages (no padding).
        let odd = PosLayout::new(vec![vec![PosBuf {
            what: "odd",
            row: 3 << 20,
            per: 1,
            runs: 2,
            access: Access::Scan,
        }]]);
        assert_eq!(odd.paged(0, 1, |_| Some(MIB2)), 8 << 20);
        assert_eq!(odd.padding(0, 1, |_| Some(MIB2)), Some(0));
    }

    /// The padding rounds each buffer, its runs together (the plan's reserve at the cap), per
    /// sequence and then times the slots; a class with no page adds none.
    #[test]
    fn padding_rounds_each_buffer_per_sequence() {
        let l = layout(false);
        let page = |_| Some(MIB2);
        // ctx 5: K = 5 · 1,024 B → 2 MiB − 5,120; V the same; pooled 2 rows · 256 B.
        let want = 2 * (MIB2 - 5 * 1_024) + (MIB2 - 2 * 256);
        assert_eq!(l.padding(1, 5, page), Some(want));
        assert_eq!(l.times(3).padding(1, 5, page), Some(3 * want));
        let card_only = |c| (c == Class::Card).then_some(MIB2);
        assert_eq!(l.padding(1, 5, card_only), Some(MIB2 - 2 * 256));
        assert_eq!(l.padding(1, 5, |_| None), Some(0));
        assert_eq!(l.times(u64::MAX).padding(1, 5, page), None);
    }

    /// The host room's whole bytes: the selected buffers rounded per buffer per sequence, times the
    /// slots; the scanned ones none.
    #[test]
    fn host_whole_counts_the_selected_buffers_only() {
        let l = layout(false);
        // ctx 5: K and V each 5,120 B of 2 runs → one page apiece.
        assert_eq!(l.host_whole(1, 5, MIB2), Some(2 * MIB2));
        assert_eq!(l.times(4).host_whole(1, 5, MIB2), Some(8 * MIB2));
        assert_eq!(l.host_whole(0, 5, MIB2), Some(0));
    }

    /// Slots scale every byte count and compose.
    #[test]
    fn times_scales_every_count_and_composes() {
        let l = layout(false);
        let two = l.times(2).times(3);
        assert_eq!(two.bytes(1, 4_096), 6 * l.bytes(1, 4_096));
        assert_eq!(two.host_able(1, 4_096), 6 * l.host_able(1, 4_096));
        assert_eq!(l.times(u64::MAX).bytes(1, 4_096), u64::MAX);
    }
}
