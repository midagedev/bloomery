//! Qwen3.8's resident state on the card: each layer's store, and the arena
//! every layer of one walk shares (they run in turn) for up to `rows` tokens
//! — the decode step's one, an eager pass's up to [`PASS_ROWS`], a ubatch
//! walk's up to its load-time size ([`Arena38::wide`]). Everything is
//! allocated once at load; a selecting store's addresses are reserved there
//! and its rows backed as a sequence's positions reach them
//! ([`Store38::fit`]). Buffers are token-major (`[rows][width]`)
//! unless their comment names another layout; a unit of `m <= rows` tokens
//! uses the first `m` rows.
//!
//! The store sizes are `runtime::stores`'s rules, which the plan counts by:
//! the constants the card's kernels are built for are held to them here, and
//! the load holds the stores it allocated to the rules' bytes
//! ([`store_rule_bytes`]).

use super::body38::WHAT_SHARE;
use super::narrow_tap::NarrowTaps38;
use super::plan38::{Geo38, Layer38, geo};
use super::scratch::{
    Dims, IN_IDS, IN_POS0, Inbox, Io, KvPlanes, LANE, RecStore, param_view, put_input,
};
use crate::GpuError;
use crate::flash_gqa::{listed_partials_ms_len, listed_partials_v_len_256};
use crate::hc_gated::HcScratch;
use crate::hc_narrow::HcPairs;
use crate::kv_format::KvQ8;
use crate::linear::{self, LinearShape};
use crate::ple;
use crate::qsa::{self, QsaScratch};
use crate::room::kv::{CardKeep, kv_backing};
use crate::room::{Backing, Given, Room, Roomed, Run, SharedPages};
use crate::route_softmax::{RouterDims, RouterOut};
use crate::site::ByName;
use crate::tensor::WindowMut;
use cuda_core::{CudaStream, DeviceBuffer};
use runtime::hc_gated::Geometry;
use runtime::stores;
use runtime::stores::Access;
use std::cell::RefCell;
use std::sync::Arc;

/// The most tokens an eager pass walks: the m-column kernels' width.
pub(super) const PASS_ROWS: usize = 8;

/// The rows one selecting run of a ubatch walk of up to `rows` tokens takes
/// over caches of `ctx` positions: as many as the plan's selection bytes
/// (`place::SELECT_RUN_BYTES`) hold at the selection's bytes a row
/// ([`QsaScratch::row_bytes`]), in whole groups of the score pass's
/// [`qsa::MAX_ROWS`], at least one group and at most `rows`. Each run uses
/// two selection launches and one attention launch, which needs no
/// partials.
pub(super) fn select_run(rows: usize, ctx: usize) -> usize {
    let row = QsaScratch::row_bytes(ctx, geo::KEPT) as u64;
    let fit = usize::try_from(model::arch::qwen35moe::place::SELECT_RUN_BYTES / row)
        .expect("a quotient of the plan's selection bytes fits a 64-bit usize");
    (fit / qsa::MAX_ROWS * qsa::MAX_ROWS)
        .max(qsa::MAX_ROWS)
        .min(rows)
}

/// The most tokens one router launch of a ubatch walk takes, and so one
/// routed table over them: 2,048 tokens at the router's eleven slots a token
/// fit one GEMM route table, and a 4,096-token ubatch routes in two. The
/// tier's block route runs in runs of this many. So does the card route,
/// unless its plan gives it a run of the whole ubatch
/// (`place::card_route_run`); at ten slots a token, that run fits one table.
pub(super) const ROUTE_ROWS: usize = 2048;

// The card's rings keep the rows the plan counts them by.
const _: () = assert!(
    linear::PASS_ROWS == stores::PASS_ROWS
        && linear::RING_ROWS == stores::conv_ring_rows(linear::CONV_TAPS)
        && ple::RING_ROWS == stores::ple_ring_rows(ple::TAPS, ple::DILATION)
        && qsa::RING_ROWS == stores::index_ring_rows(geo::POOL)
        && PASS_ROWS <= stores::PASS_ROWS
);

/// Lanes of a delta store's state: one. A verify records its rows beside
/// the state and the commit replays the kept ones into that lane
/// (`linear::delta`'s `enqueue_delta_recovery`).
// PIN(2026-10-30): the lane-rotation test and the gates' planted-lane cases
// (`delta_stamp` on a lane no call wrote) are removed: a delta store has one
// lane, a verify's rows go to its record, and a commit moves no lane word.
pub(super) const LANES: usize = 1;

/// The most rows a verify runs, which a delta store's record holds.
/// `runtime::stores` owns the count.
pub(super) const VERIFY_ROWS: usize = stores::DELTA_VERIFY_ROWS;

/// What a selecting store's K/V planes' room is named, for a fit's refusal.
pub(super) const KV_PLANES: &str = "a Qwen3.8 slot's K/V planes";

/// How a selecting layer's planes are read: the selector's top-k rows of them a step, so a page
/// may sit on the host.
pub(super) const PLANES_ACCESS: Access = Access::Select { rows: 2_048 };

/// The `BLOOMERY_KV_HOST` lever's typed word and what the plan's stage card keeps free
/// ([`CardKeep`]: its margin under its budget), what [`KvLevers::backing`] maps to a room's
/// backing for a buffer: one map of the lever word (`kv_backing`), the class rule for each
/// buffer's access.
#[derive(Clone, Copy, Debug)]
pub(super) struct KvLevers {
    pub(super) word: bloomery_levers::KvHost,
    pub(super) keep: CardKeep,
}

impl KvLevers {
    /// The backing a buffer read as `access` takes under the lever.
    pub(super) fn backing(self, access: Access) -> Backing {
        kv_backing(self.word, access, self.keep).into()
    }
}

/// A layer's store: the delta rule's recurrent state ([`LANES`] lane), its
/// lane's stamp (`linear::delta`'s module doc), conv ring, carry and verify
/// record ([`VERIFY_ROWS`] rows), or a
/// selecting attention layer's K/V planes, its raw indexer key ring
/// (`[qsa::RING_ROWS][IDX_DIM]` f16, `crate::qsa`'s module doc) and its pooled
/// keys (`[pools][IDX_DIM]` f16), the planes and the pooled keys each in a
/// room whose pages are backed as far as the sequence's positions reach
/// ([`Store38::fit`]).
pub(super) enum Store38 {
    Rec(RecStore),
    Qsa {
        kv: Roomed<KvPlanes>,
        ring: DeviceBuffer<u16>,
        pooled: Roomed<DeviceBuffer<u16>>,
    },
}

impl Store38 {
    /// A zeroed delta store of [`LANES`] lane with a carry and a record of
    /// `verify_rows` rows, the lane stamped at position 0.
    pub(super) fn rec_rows(
        stream: &CudaStream,
        gdn: LinearShape,
        verify_rows: usize,
    ) -> Result<Store38, GpuError> {
        Ok(Store38::Rec(RecStore::gdn(stream, gdn, verify_rows)?))
    }

    /// A delta store's stamp back to a fresh store's: the lane at position
    /// 0. Never inside a capture.
    pub(super) fn restamp(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if let Store38::Rec(rec) = self {
            rec.restamp(stream)?;
        }
        Ok(())
    }

    /// A selecting store of `ctx` positions over the planes `d` cuts, its
    /// K/V planes in the load's cache format `kv` (the index keys f16) and
    /// backed where the lever says for a selected buffer ([`KvLevers::backing`],
    /// `BLOOMERY_KV_HOST`), its pooled keys where it says for a scanned one
    /// (the card: the indexer scans them every step), no row backed until a
    /// fit reaches it, zeroed then on `stream`.
    pub(super) fn qsa(
        stream: &Arc<CudaStream>,
        d: &Dims,
        kv: KvQ8,
        levers: KvLevers,
    ) -> Result<Store38, GpuError> {
        let pools = qsa::pools_for(d.ctx);
        let run = Run {
            at: 0,
            row: geo::IDX_DIM * size_of::<u16>(),
            per: geo::POOL,
            rows: pools,
        };
        Ok(Store38::Qsa {
            kv: KvPlanes::roomed_backed(
                stream,
                (d.n_kv, d.ctx, d.head),
                kv,
                KV_PLANES,
                levers.backing(PLANES_ACCESS),
            )?,
            ring: DeviceBuffer::zeroed(stream, qsa::RING_ROWS * geo::IDX_DIM)?,
            pooled: Roomed::with_backing(
                Arc::clone(stream),
                pools * geo::IDX_DIM,
                &[run],
                "a Qwen3.8 slot's pooled keys",
                levers.backing(Access::Scan),
                |[b]| b,
            )?,
        })
    }

    /// Device bytes the store's layout takes: what the plan counts it at.
    pub(super) fn bytes(&self) -> usize {
        match self {
            Store38::Rec(rec) => rec.bytes(),
            Store38::Qsa { kv, ring, pooled } => kv.bytes() + ring.num_bytes() + pooled.num_bytes(),
        }
    }

    /// Device bytes a selecting store's pages with memory of their own
    /// hold; none for a delta store.
    pub(super) fn mapped(&self) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => kv.mapped() + pooled.mapped(),
        }
    }

    /// The card bytes and the host bytes a selecting store's K/V planes'
    /// pages with memory of their own hold — the room the
    /// `BLOOMERY_KV_HOST` lever backs ([`backing_of`]), the pooled keys
    /// apart; (0, 0) for a delta store.
    pub(super) fn kv_room(&self) -> (usize, usize) {
        match self {
            Store38::Rec(_) => (0, 0),
            Store38::Qsa { kv, .. } => (kv.mapped(), kv.host_mapped()),
        }
    }

    /// Device bytes a selecting store's pages hold once all are backed;
    /// none for a delta store. The tests' reading, the load's growth reads
    /// [`Store38::card_whole`].
    #[cfg(test)]
    pub(super) fn whole(&self) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => kv.whole() + pooled.whole(),
        }
    }

    /// [`Store38::whole`] of the rooms only the card may back
    /// (`Room::card_whole`): the pooled keys, and the K/V planes unless
    /// `BLOOMERY_KV_HOST` lets them spill or sit on the host; none for a
    /// delta store.
    pub(super) fn card_whole(&self) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => kv.card_whole() + pooled.card_whole(),
        }
    }

    /// [`Store38::mapped`] of the rooms only the card may back
    /// ([`Store38::card_whole`]'s).
    pub(super) fn card_mapped(&self) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => kv.card_mapped() + pooled.card_mapped(),
        }
    }

    /// A selecting store's rooms; none for a delta store, which holds no
    /// rows by position.
    fn rooms(&mut self) -> impl Iterator<Item = &mut Room> {
        let qsa = match self {
            Store38::Rec(_) => None,
            Store38::Qsa { kv, pooled, .. } => Some((kv, pooled)),
        };
        qsa.into_iter().flat_map(|(kv, pooled)| {
            (kv.rooms_mut().iter_mut()).chain(pooled.rooms_mut().iter_mut())
        })
    }

    /// A selecting store's rows of the first `positions` positions backed
    /// ([`Room::fit`]). Never inside a capture.
    pub(super) fn fit(&mut self, positions: usize) -> Result<(), GpuError> {
        self.rooms().try_for_each(|r| r.fit(positions))
    }

    /// The bytes of new pages a fit of the first `positions` positions still
    /// asks ([`Roomed::asks`]); none for a delta store.
    pub(super) fn asks(&self, positions: usize) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => kv.asks(positions) + pooled.asks(positions),
        }
    }

    /// [`Store38::asks`] of the rooms whose new pages may land on the host (the K/V planes under
    /// `BLOOMERY_KV_HOST` `spill` or `all`; the pooled keys are card-only); none for a delta store.
    pub(super) fn host_asks(&self, positions: usize) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => {
                kv.host_asks(positions) + pooled.host_asks(positions)
            }
        }
    }

    /// The card bytes the store still asks for the rows from `pos` to `through`,
    /// another sequence's under `shares`, after the card refused it a page
    /// ([`Roomed::lacks`]); 0 for a delta store.
    pub(super) fn lacks(&self, pos: usize, through: usize, shares: bool) -> u64 {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => {
                kv.lacks(pos, through, shares) + pooled.lacks(pos, through, shares)
            }
        }
    }

    /// A selecting store's card pages past the first `positions` positions
    /// counted into `given` ([`Roomed::give_past`]).
    pub(super) fn give_past(&self, positions: usize, given: &mut Given) {
        if let Store38::Qsa { kv, pooled, .. } = self {
            kv.give_past(positions, given);
            pooled.give_past(positions, given);
        }
    }

    /// A selecting store's pages a write from position `pos` on reaches given
    /// memory no other sequence's store maps ([`Room::own_from`]): every
    /// writer's first step after its fit. Never inside a capture.
    pub(super) fn own_from(&mut self, pos: usize) -> Result<(), GpuError> {
        self.rooms().try_for_each(|r| r.own_from(pos))
    }

    /// A selecting store's rows of the first `positions` positions taken
    /// from `from`, the same layer's store of another sequence
    /// ([`Roomed::share`]): its K/V planes' and its pooled keys' pages
    /// below the prefix mapped, the page where it ends copied. Its raw key
    /// ring is a checkpoint store, put back with the recurrent ones. Nothing
    /// for a delta store. Refused by name for stores of two kinds, and as
    /// [`Roomed::share`] refuses. Never inside a capture.
    pub(super) fn share(
        &mut self,
        from: &Store38,
        positions: usize,
    ) -> Result<SharedPages, GpuError> {
        match (self, from) {
            (Store38::Rec(_), Store38::Rec(_)) => Ok(SharedPages::default()),
            (
                Store38::Qsa { kv, pooled, .. },
                Store38::Qsa {
                    kv: kv_from,
                    pooled: pooled_from,
                    ..
                },
            ) => Ok(kv.share(kv_from, positions)? + pooled.share(pooled_from, positions)?),
            _ => Err(GpuError::shape(
                WHAT_SHARE,
                "a store's share from another kind of store",
            )),
        }
    }

    /// Device bytes of a selecting store's pages another sequence's store
    /// maps too; none for a delta store.
    pub(super) fn shared(&self) -> usize {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => kv.shared() + pooled.shared(),
        }
    }

    /// Every row of a selecting store backed: what a read or write of its
    /// whole planes takes.
    pub(super) fn fill(&mut self) -> Result<(), GpuError> {
        self.fit(usize::MAX)
    }

    /// A sequence's end: the memory of a selecting store's pages past the
    /// first `within` positions (and past the rows it reached) given back.
    pub(super) fn settle_within(&mut self, within: usize) -> Result<(), GpuError> {
        self.rooms().try_for_each(|r| r.settle_within(within))
    }

    /// The card bytes of a selecting store's pages past the first `positions`
    /// positions ([`Roomed::backed_past`], less those of its planes that lie on
    /// the host); 0 for a delta store.
    pub(super) fn card_past(&self, positions: usize) -> u64 {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => {
                let host = kv.host_mapped().saturating_sub(kv.host_within(positions));
                let planes = kv.backed_past(positions).saturating_sub(host as u64);
                planes + pooled.backed_past(positions)
            }
        }
    }

    /// The device bytes of unbacked card pages within the first `positions`
    /// positions of a selecting store; 0 for a delta store.
    pub(super) fn unbacked_within(&self, positions: usize) -> u64 {
        match self {
            Store38::Rec(_) => 0,
            Store38::Qsa { kv, pooled, .. } => {
                kv.unbacked_within(positions) + pooled.unbacked_within(positions)
            }
        }
    }
}

/// The refusal of a delta store without the carry [`Store38::rec`] keeps.
pub(super) fn no_carry() -> GpuError {
    GpuError::state(
        "qwen4exp delta store",
        "a delta store's carry (`Store38::rec` keeps one)",
    )
}

/// The bytes `runtime::stores` counts for a delta store of [`LANES`] lane
/// with its record of `verify_rows` rows and for a selecting store at `ctx`
/// positions in the cache format `kv`: what the load's allocations must equal.
pub(super) fn store_rule_bytes_rows(
    ctx: usize,
    kv: KvQ8,
    gdn: LinearShape,
    verify_rows: usize,
) -> (u64, u64) {
    let pair = kv.pair();
    let kb = pair.k.row_bytes(geo::HEAD as u64).unwrap();
    let vb = pair.v.row_bytes(geo::HEAD as u64).unwrap();
    (
        stores::recurrent_bytes(gdn.n_v, gdn.n_k, linear::HEAD, linear::CONV_TAPS)
            + stores::delta_lane_bytes(gdn.n_v, linear::HEAD, LANES)
            + stores::delta_record_bytes(gdn.n_v, linear::HEAD, verify_rows)
            + stores::delta_carry_bytes(gdn.n_v, gdn.n_k, linear::HEAD),
        stores::selecting_bytes_pair(geo::N_KV, kb, vb, geo::IDX_DIM, geo::POOL, ctx),
    )
}

/// The dims the shared scratch types take ([`KvPlanes`]): the planes' heads
/// and `ctx`, the router's instance.
pub(super) fn dims(router: RouterDims, ctx: usize, g: Geo38) -> Dims {
    Dims {
        hidden: g.hidden,
        n_head: g.n_head,
        n_kv: geo::N_KV,
        head: geo::HEAD,
        q_rows: g.q_rows(),
        ff: g.ff,
        router: Some(router),
        lin: Some(g.gdn()),
        ctx,
    }
}

/// A delta layer's intermediates.
pub(super) struct Gdn38 {
    /// The q·k·v channels and `z`.
    pub(super) x: DeviceBuffer<f32>,
    pub(super) z: DeviceBuffer<f32>,
    /// The joined β·α projection token-major, each row's β values then its
    /// α's (`program38::beta_alpha_rows`), which the conv reads in place.
    pub(super) ba: DeviceBuffer<f32>,
    pub(super) conv: DeviceBuffer<f32>,
    pub(super) beta: DeviceBuffer<f32>,
    pub(super) decay: DeviceBuffer<f32>,
    pub(super) o: DeviceBuffer<f32>,
}

/// A selecting attention layer's intermediates.
pub(super) struct Qsa38 {
    /// The query projection's `[q | gate]` rows, the keys and values.
    pub(super) qg: DeviceBuffer<f32>,
    pub(super) k: DeviceBuffer<f32>,
    pub(super) v: DeviceBuffer<f32>,
    /// The normed and turned queries: a pass's rows, none in a ubatch walk's
    /// arena (its flashes norm and turn the queries they read).
    pub(super) q: DeviceBuffer<f32>,
    /// The flash's partials, over a list's width: a pass's rows, none in a
    /// ubatch walk's arena (its listed prefill flash takes none).
    pub(super) part_v: DeviceBuffer<f32>,
    pub(super) part_ms: DeviceBuffer<f32>,
    /// The indexer's raw keys and queries, token-major.
    pub(super) kr: DeviceBuffer<f32>,
    pub(super) qi: DeviceBuffer<f32>,
    /// The selection's queries, scores and lists.
    pub(super) sel: QsaScratch,
}

/// The PLE site's intermediates: the table's rows as read (`raw`, 9 bytes
/// a 16 values: IQ4_NL and NVFP4 rows whole, Q5_1, Q8_0, F8 and BF16 rows in
/// parts) and decoded into `e` on the card
/// ([`crate::rows::RowKernels::enqueue`]), the key and value projections,
/// the gate's outputs.
pub(super) struct Ple38 {
    pub(super) e: DeviceBuffer<f32>,
    pub(super) raw: DeviceBuffer<u8>,
    pub(super) key: DeviceBuffer<f32>,
    pub(super) value: DeviceBuffer<f32>,
    pub(super) gv: DeviceBuffer<f32>,
    pub(super) ngv: DeviceBuffer<f32>,
    pub(super) gate: DeviceBuffer<f32>,
}

/// The arena of one walk for up to `rows` tokens.
pub(super) struct Arena38 {
    pub(super) rows: usize,
    /// The embedding rows, and each row's position and live key count, which
    /// the embedding launch writes.
    pub(super) emb: DeviceBuffer<f32>,
    pub(super) pos: DeviceBuffer<u32>,
    pub(super) n_keys: DeviceBuffer<u32>,
    /// The residual streams, `[rows][STREAMS][HIDDEN]`, in two buffers: the
    /// PLE site writes the streams into the other one, and the walk goes on
    /// from there; a walk leaves its last streams in buffer [`final_res`].
    /// A ubatch walk carries its streams as BF16 values in the other buffer,
    /// which its arena allocates at `rows·STREAMS·HIDDEN` halfwords, and
    /// writes F32 values into buffer [`final_res`] only where a PLE site
    /// reads them and where its last combine leaves its last streams.
    pub(super) res: [DeviceBuffer<f32>; 2],
    /// A mix's output (the mixer's input) and a sub-layer's output (the next
    /// combine's input).
    pub(super) mixed: DeviceBuffer<f32>,
    pub(super) y: DeviceBuffer<f32>,
    pub(super) hc: HcScratch,
    /// The mixer's rows before the output projection: the gated norm's, or
    /// the attention's under its gate.
    pub(super) attn: DeviceBuffer<f32>,
    pub(super) gdn: Gdn38,
    pub(super) qsa: Qsa38,
    pub(super) ple: Ple38,
    /// The router's results, `N_USED + 1` slots a token (the shared expert's
    /// last), and the card's places the handoff writes (no routed expert
    /// lives on the card; the places are all the host's).
    pub(super) route: RouterOut,
    pub(super) sel: DeviceBuffer<u32>,
    /// The feed-forward block's input on an eager pass, the shared expert's
    /// gate, up, SwiGLU and output.
    pub(super) ffn_x: DeviceBuffer<f32>,
    pub(super) sh_g: DeviceBuffer<f32>,
    pub(super) sh_u: DeviceBuffer<f32>,
    pub(super) sh_h: DeviceBuffer<f32>,
    pub(super) sh_y: DeviceBuffer<f32>,
    /// The by-name projections' forms and staging: the main stream's, and the
    /// branch's, whose projections run beside the main stream's
    /// ([`Branch`](crate::Branch)) and so share none of its.
    pub(super) by: ByName,
    pub(super) by_fork: ByName,
    pub(super) packed: Packed38,
}

/// The narrow arm's rows: a block's input as BF16 pairs
/// (`Elem::enqueue_to_bf16_pairs`), which its dense sites read on the tensor
/// cores ([`crate::site::narrow_on`]) in place of the f32 rows. One buffer
/// serves a layer's three inputs in turn: the mixer's, its output
/// projection's after the mixer's forks joined, and the shared expert's.
pub(super) struct Packed38 {
    /// Whether the arena's walks pack at all; off, every site reads f32 rows.
    pub(super) on: bool,
    /// Whether `xb` holds the pairs of the last mix's rows, which its launch
    /// wrote ([`crate::hc_narrow`]) and no later packing has replaced.
    pub(super) held: bool,
    pub(super) xb: DeviceBuffer<f32>,
    /// The narrow mix's scratch.
    pub(super) hc: HcPairs,
    /// A gate's record of the narrow launches, when it armed one
    /// (`GpuModel::<Body38>::set_narrow_taps`). In a cell because the sites
    /// record while they share the arena's pairs.
    pub(super) tap: Option<RefCell<NarrowTaps38>>,
}

impl Packed38 {
    /// Device bytes.
    pub(super) fn bytes(&self) -> usize {
        self.xb.num_bytes() + self.hc.bytes()
    }
}

/// The buffer of [`Arena38::res`] that holds a walk's last streams under
/// `plans`: a walk starts in buffer 0 and each PLE site past layer 0 moves it
/// to the other one.
pub(super) fn final_res(plans: &[Layer38]) -> usize {
    plans.iter().skip(1).filter(|p| p.ple.is_some()).count() % 2
}

impl Arena38 {
    /// The arena for up to `rows` (1..=[`PASS_ROWS`]) tokens over caches of
    /// `ctx` positions. Load-time only.
    pub(super) fn new(
        stream: &CudaStream,
        g: Geo38,
        router: RouterDims,
        rows: usize,
        ctx: usize,
        by: (ByName, ByName),
    ) -> Result<Arena38, GpuError> {
        if !(1..=PASS_ROWS).contains(&rows) {
            return Err(GpuError::shape(
                "qwen4exp::Arena38::new",
                format!("{rows} rows; an arena holds 1..={PASS_ROWS}"),
            ));
        }
        let route = RouterOut::with_tokens(stream, router, rows)?;
        Arena38::alloc(stream, g, (rows, None), (rows, rows), route, ctx, by)
    }

    /// A ubatch walk's arena for up to `rows` (1..=`most`) tokens over caches
    /// of `ctx` positions, `fin` the walk's [`final_res`]: every token-major
    /// buffer for `rows` tokens (the stream buffer other than `fin` in BF16), the
    /// selection's scratch for a run of [`select_run`] rows (its selecting
    /// rows run in runs of that many) and no selected-flash queries or
    /// partials, the router's buffers for [`ROUTE_ROWS`] (it routes in runs of that many).
    /// Load-time only.
    pub(super) fn wide(
        stream: &CudaStream,
        g: Geo38,
        router: RouterDims,
        (rows, most, fin): (usize, usize, usize),
        ctx: usize,
        by: (ByName, ByName),
    ) -> Result<Arena38, GpuError> {
        if !(1..=most).contains(&rows) || fin > 1 {
            return Err(GpuError::shape(
                "qwen4exp::Arena38::wide",
                format!(
                    "{rows} rows, final streams {fin}; a ubatch arena holds 1..={most} rows and two stream buffers"
                ),
            ));
        }
        let route = RouterOut::for_ubatch(stream, router, rows.min(ROUTE_ROWS))?;
        let mut a = Arena38::alloc(
            stream,
            g,
            (rows, Some(1 - fin)),
            (select_run(rows, ctx), 0),
            route,
            ctx,
            by,
        )?;
        // The prompt form's records take the q·k·v rows' room once the conv
        // has read them (`wide38::gdn`); a short walk needs a little more
        // than the rows.
        let work = linear::delta::prompt_work_len(g.gdn(), rows);
        if a.gdn.x.len() < work {
            a.gdn.x = DeviceBuffer::zeroed(stream, work)?;
        }
        Ok(a)
    }

    /// The buffers for `rows` tokens (stream buffer `bf16`, when named, at a
    /// halfword a value), the selection's for `sel` rows and the selected
    /// flash's queries and partials for `parts`, the router's `route`.
    fn alloc(
        stream: &CudaStream,
        g: Geo38,
        (rows, bf16): (usize, Option<usize>),
        (sel, parts): (usize, usize),
        route: RouterOut,
        ctx: usize,
        (by, by_fork): (ByName, ByName),
    ) -> Result<Arena38, GpuError> {
        let f = |n: usize| DeviceBuffer::<f32>::zeroed(stream, rows * n);
        let u = |n: usize| DeviceBuffer::<u32>::zeroed(stream, rows * n);
        let (h, wide) = (g.hidden, g.wide());
        let s: LinearShape = g.gdn();
        let width = qsa::list_width(geo::KEPT);
        let geometry = Geometry::new(geo::STREAMS as u32, g.rank as u32, h as u32)
            .map_err(|e| GpuError::shape("qwen4exp::Arena38::new", e.to_string()))?;
        let streams = |b: usize| f(if bf16 == Some(b) { wide / 2 } else { wide });
        Ok(Arena38 {
            rows,
            emb: f(h)?,
            pos: u(1)?,
            n_keys: u(1)?,
            res: [streams(0)?, streams(1)?],
            mixed: f(h)?,
            y: f(h)?,
            hc: HcScratch::new(stream, geometry)?,
            attn: f(g.attn())?,
            gdn: Gdn38 {
                x: f(s.channels())?,
                z: f(s.n_v * linear::HEAD)?,
                ba: f(2 * s.n_v)?,
                conv: f(s.channels())?,
                beta: f(s.n_v)?,
                decay: f(s.n_v)?,
                o: f(s.n_v * linear::HEAD)?,
            },
            qsa: Qsa38 {
                qg: f(g.q_rows())?,
                k: f(geo::KV)?,
                v: f(geo::KV)?,
                q: DeviceBuffer::zeroed(stream, parts * g.attn())?,
                part_v: DeviceBuffer::zeroed(
                    stream,
                    listed_partials_v_len_256(parts, g.n_head, width),
                )?,
                part_ms: DeviceBuffer::zeroed(
                    stream,
                    listed_partials_ms_len(parts, g.n_head, width),
                )?,
                kr: f(geo::IDX_DIM)?,
                qi: f(geo::IDX_HEADS * geo::IDX_DIM)?,
                sel: QsaScratch::new(stream, sel, ctx, geo::KEPT)?,
            },
            ple: Ple38 {
                e: f(h)?,
                raw: DeviceBuffer::zeroed(stream, rows * h / 16 * 9)?,
                key: f(wide)?,
                value: f(h)?,
                gv: f(wide)?,
                ngv: f(wide)?,
                gate: f(geo::STREAMS)?,
            },
            route,
            sel: u(g.n_used)?,
            ffn_x: f(h)?,
            sh_g: f(g.ff)?,
            sh_u: f(g.ff)?,
            sh_h: f(g.ff)?,
            sh_y: f(h)?,
            by,
            by_fork,
            packed: Packed38 {
                on: false,
                held: false,
                xb: DeviceBuffer::zeroed(stream, parts * h.max(g.attn()) / 2)?,
                hc: HcPairs::new(stream, geometry, parts)?,
                tap: None,
            },
        })
    }

    /// Device bytes of the by-name projections' forms and staging and of the
    /// narrow arm's pairs, which the plan's arena counts leave out
    /// ([`Arena38::bytes`]).
    pub(super) fn by_bytes(&self) -> usize {
        self.by.bytes() + self.by_fork.bytes() + self.packed.bytes()
    }

    /// Device bytes.
    pub(super) fn bytes(&self) -> usize {
        let g = &self.gdn;
        let q = &self.qsa;
        let p = &self.ple;
        let f32s = [
            &self.emb,
            &self.res[0],
            &self.res[1],
            &self.mixed,
            &self.y,
            &self.attn,
            &g.x,
            &g.z,
            &g.ba,
            &g.conv,
            &g.beta,
            &g.decay,
            &g.o,
            &q.qg,
            &q.k,
            &q.v,
            &q.q,
            &q.part_v,
            &q.part_ms,
            &q.kr,
            &q.qi,
            &q.sel.q_out,
            &q.sel.scores,
            &p.e,
            &p.key,
            &p.value,
            &p.gv,
            &p.ngv,
            &p.gate,
            &self.ffn_x,
            &self.sh_g,
            &self.sh_u,
            &self.sh_h,
            &self.sh_y,
        ];
        let hc = [
            &self.hc.xn,
            &self.hc.dpart,
            &self.hc.ipart,
            &self.hc.lo,
            &self.hc.wgt,
        ];
        f32s.iter()
            .chain(hc.iter())
            .map(|b| b.num_bytes())
            .sum::<usize>()
            + [
                &self.pos,
                &self.n_keys,
                &self.sel,
                &q.sel.list,
                &q.sel.n_sel,
            ]
            .iter()
            .map(|b| b.num_bytes())
            .sum::<usize>()
            + p.raw.num_bytes()
            + self.route.bytes()
    }
}

/// A gate's per-layer taps of the decode step: each layer's streams after
/// its combine (`STREAMS · HIDDEN`), and its router's logits and slot ids as
/// the step's arena holds them (its first `EXPERTS` logits and `N_USED` ids
/// are the step's row). Allocated when armed, never on the step's path
/// otherwise; a pass writes none.
pub(super) struct Taps38 {
    pub(super) out: Vec<DeviceBuffer<f32>>,
    pub(super) logits: Vec<DeviceBuffer<f32>>,
    pub(super) ids: Vec<DeviceBuffer<u32>>,
}

impl Taps38 {
    /// Zeroed taps for `layers` layers, the route taps as wide as `route`'s
    /// buffers.
    pub(super) fn new(
        stream: &CudaStream,
        g: Geo38,
        layers: usize,
        route: &RouterOut,
    ) -> Result<Taps38, GpuError> {
        let each = |n: usize| {
            (0..layers)
                .map(|_| DeviceBuffer::zeroed(stream, n))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(Taps38 {
            out: each(g.wide())?,
            logits: each(route.logits.len())?,
            ids: (0..layers)
                .map(|_| DeviceBuffer::zeroed(stream, route.ids.len()))
                .collect::<Result<Vec<_>, _>>()?,
        })
    }

    /// Device bytes.
    pub(super) fn bytes(&self) -> usize {
        self.out.iter().map(DeviceBuffer::num_bytes).sum::<usize>()
            + self
                .logits
                .iter()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
            + self.ids.iter().map(DeviceBuffer::num_bytes).sum::<usize>()
    }
}

/// A ubatch walk's input record — its first position, up to `rows` ids and
/// the lane word — and the window of the ids its last write holds.
pub(super) struct WideRecord {
    rows: usize,
    ids: WindowMut<'static, u32>,
    pos0: WindowMut<'static, u32>,
    lane: WindowMut<'static, u32>,
    inbox: Inbox,
}

impl WideRecord {
    /// A zeroed record for up to `rows` ids. Load-time only.
    pub(super) fn new(stream: &CudaStream, rows: usize) -> Result<WideRecord, GpuError> {
        if rows == 0 {
            return Err(GpuError::shape(
                "qwen4exp::WideRecord::new",
                "a record of no row",
            ));
        }
        let inbox = Inbox::new(stream, IN_IDS + rows + 1)?;
        // SAFETY: every window lies inside the inbox's `IN_IDS + rows + 1`
        // device words, and the inbox moves into the struct beside them (a
        // move of the handle, not of the allocation), where it outlives them.
        let (ids, pos0, lane) = unsafe {
            (
                param_view::<u32>(inbox.dev(), IN_IDS, 1),
                param_view::<u32>(inbox.dev(), IN_POS0, 1),
                param_view::<u32>(inbox.dev(), IN_IDS + rows, 1),
            )
        };
        Ok(WideRecord {
            rows,
            ids,
            pos0,
            lane,
            inbox,
        })
    }

    /// Write `tokens` (1..=`rows`) from position `pos` and the lane word,
    /// enqueue the record's copy, and window its ids. Asynchronous: the walk
    /// behind it reads it.
    pub(super) fn write(
        &mut self,
        stream: &CudaStream,
        tokens: &[u32],
        pos: u32,
    ) -> Result<(), GpuError> {
        let (n, rows) = (tokens.len(), self.rows);
        if !(1..=rows).contains(&n) {
            return Err(GpuError::shape(
                "qwen4exp::WideRecord::write",
                format!("{n} rows; a ubatch takes 1..={rows}"),
            ));
        }
        let host = self.inbox.host_mut()?;
        put_input(host, tokens, pos)?;
        host[IN_IDS + rows] = LANE;
        self.inbox.upload(stream, IN_IDS + rows + 1)?;
        // SAFETY: `IN_IDS + n <= IN_IDS + rows`, inside the inbox's device
        // words, which outlive the window (it lives in the struct beside
        // them).
        self.ids = unsafe { param_view::<u32>(self.inbox.dev(), IN_IDS, n) };
        Ok(())
    }

    /// The input of the last write's ubatch, as its first launch reads it.
    pub(super) fn io(&self) -> Io<'_> {
        Io {
            ids: &self.ids,
            pos0: &self.pos0,
            first: 0,
            lane: Some(&self.lane),
        }
    }

    /// Device bytes.
    pub(super) fn bytes(&self) -> usize {
        self.inbox.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::{Arena38, Geo38, ROUTE_ROWS, RouterDims, geo};
    use crate::site::ByName;
    use crate::weights::Weights;
    use model::arch::models::shape::{MoeShape, rules};

    const Q38_GEO: Geo38 = Geo38 {
        hidden: 2560,
        rank: 320,
        n_head: 24,
        v_heads: 48,
        ff: 640,
        experts: 512,
        n_used: 10,
    };

    /// Admission counts the actual rooms' whole capacities at a small,
    /// non-pool-aligned context on every slot, and one shared spare page.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_room_admission_counts_every_slots_whole_pages() {
        use super::{KvLevers, KvPlanes, KvQ8, Store38, dims};
        use model::arch::models::{
            Act, Arch, ChatSpec, Ffn, Gqa, LayerSpec, Mixer, ModelSpec, OutGate, PoolRule,
            Residual, Rope, RopeMode, Selector,
        };
        use model::placement::{ModelTensors, RowTableSource, workstation::HostRead};
        let gpu = crate::Gpu::new().expect("CUDA device 0");
        let page = gpu.allocation_granularity().expect("the granularity") as u64;
        let ctx = 17;
        let stream = gpu.stream_handle();
        let rope = Rope {
            mode: RopeMode::NormTail,
            dims: geo::HEAD as u32,
            base: 1e7,
            yarn: None,
            factors: false,
        };
        let spec = ModelSpec {
            arch: Arch::Qwen4Exp,
            hidden: Q38_GEO.hidden as u32,
            vocab: 2,
            ctx_train: ctx as u32,
            rms_eps: 1e-6,
            layers: vec![LayerSpec {
                mixer: Mixer::Gqa(Gqa {
                    heads: Q38_GEO.n_head as u32,
                    kv_heads: geo::N_KV as u32,
                    head_dim: geo::HEAD as u32,
                    value_dim: geo::HEAD as u32,
                    rope,
                    qk_norm: true,
                    o_norm: false,
                    out_gate: OutGate::Packed,
                    select: Some(Selector::TokenPool {
                        heads: 4,
                        d: geo::IDX_DIM as u32,
                        top_k: 2048,
                        pool: geo::POOL as u32,
                        rule: PoolRule::Mean { rope },
                    }),
                    window: None,
                    sinks: false,
                    value_scale: None,
                }),
                ffn: Ffn::Dense {
                    ff: 1,
                    act: Act::SwiGlu { limit: None },
                },
                residual: Residual::Plain,
                extras: Vec::new(),
            }],
            mtp: Vec::new(),
            hc: None,
            engram: None,
            encoder: None,
            logit_epilogue: None,
            chat: ChatSpec {
                pre: String::new(),
                template: None,
                tools: None,
                reasoning: None,
            },
            loop_: None,
        };
        let mut inputs = model::arch::qwen35moe::place::PlanInputs {
            kv: model::arch::qwen35moe::place::KvLayout::of_spec(&spec).expect("the layout"),
            spec,
            model: ModelTensors {
                tensors: Vec::new(),
                layers: 1,
                experts: 0,
                experts_used: 0,
                bf16_words: |_| false,
                dense_slab: None,
            },
            room: (u64::MAX, HostRead::Given),
            row_source: RowTableSource::Split,
            arena: None,
            kv_host_page: None,
            captures: None,
        };
        let router = RouterDims::of(MoeShape {
            rule: rules::SOFTMAX_NORM_GATED,
            experts: Q38_GEO.experts as u32,
            top_k: Q38_GEO.n_used as u32,
        })
        .expect("Qwen3.8's router");
        for kv in [KvQ8::F16, KvQ8::Q8] {
            inputs.kv = inputs.kv.in_q8_if(kv == KvQ8::Q8);
            for slots in [1, 16] {
                let stores: Vec<_> = (0..slots)
                    .map(|_| {
                        Store38::qsa(
                            &stream,
                            &dims(router, ctx, Q38_GEO),
                            kv,
                            KvLevers {
                                word: bloomery_levers::KvHost::Off,
                                keep: crate::CardKeep::default(),
                            },
                        )
                        .expect("a selecting store")
                    })
                    .collect();
                for drafts in [false, true] {
                    let draft: Vec<_> = (0..if drafts { slots } else { 0 })
                        .map(|_| {
                            KvPlanes::roomed(
                                &stream,
                                (geo::N_KV, ctx, geo::HEAD),
                                kv,
                                "the Qwen3.8 MTP draft's store",
                            )
                            .expect("a draft store")
                        })
                        .collect();
                    let raw = runtime::stores::selecting_rows_bytes(
                        geo::N_KV,
                        geo::HEAD,
                        kv == KvQ8::Q8,
                        geo::IDX_DIM,
                        geo::POOL,
                        ctx,
                    ) * slots as u64
                        + draft.iter().map(|s| s.bytes() as u64).sum::<u64>();
                    let whole = stores.iter().map(Store38::whole).sum::<usize>()
                        + draft.iter().map(|s| s.whole()).sum::<usize>();
                    let padding = inputs
                        .room_padding(
                            ctx as u64,
                            slots as u64,
                            drafts,
                            page,
                            bloomery_levers::KvHost::Off,
                        )
                        .expect("admitted padding");
                    assert_eq!(
                        raw + padding,
                        whole as u64 + page,
                        "{kv:?}, slots {slots}, drafts {drafts}"
                    );
                }
            }
        }
    }

    /// A ubatch walk's arena holds each position the bytes the plan counts
    /// for it (`place::UBATCH_ARENA_TOKEN_BYTES`), no more and no fewer:
    /// between [`ROUTE_ROWS`] and `place::UBATCH_PLANNED` rows its router's
    /// buffers and its selection's run stay one size, so the arena grows by
    /// its token-major rows alone.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_ubatch_arena_holds_a_position_the_bytes_the_plan_counts() {
        let gpu = crate::Gpu::new().expect("CUDA device 0");
        let router = RouterDims::of(MoeShape {
            rule: rules::SOFTMAX_NORM_GATED,
            experts: Q38_GEO.experts as u32,
            top_k: Q38_GEO.n_used as u32,
        })
        .expect("Qwen3.8's router");
        let w = Weights::default();
        let by = || ByName::for_sites(&gpu, &w, std::iter::empty::<&str>(), 1).expect("no site");
        let bytes = |rows: usize| {
            let a = Arena38::wide(
                gpu.stream(),
                Q38_GEO,
                router,
                (rows, rows, 1),
                8192,
                (by(), by()),
            )
            .expect("a ubatch arena");
            a.bytes() as u64
        };
        let plan = model::arch::qwen35moe::place::UBATCH_ARENA_TOKEN_BYTES;
        let (lo, hi) = (
            ROUTE_ROWS,
            model::arch::qwen35moe::place::UBATCH_PLANNED as usize,
        );
        let grown = bytes(hi) - bytes(lo);
        let rows = (hi - lo) as u64;
        eprintln!("ubatch arena: {grown} B over {rows} rows, the plan counts {plan} B a row");
        assert_eq!(grown % rows, 0, "the arena grows by whole rows");
        assert_eq!(grown / rows, plan);
    }

    /// The wide mixes' scratch that norms its streams into BF16 values alone
    /// holds [`HC_BF16_TOKEN_BYTES`](model::arch::qwen35moe::place::HC_BF16_TOKEN_BYTES)
    /// a column less than the F32 one: the bytes a plan leaves out for it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_bf16_mix_scratch_is_the_bytes_the_plan_leaves_out() {
        let gpu = crate::Gpu::new().expect("CUDA device 0");
        let geo = runtime::hc_gated::Geometry::new(
            geo::STREAMS as u32,
            Q38_GEO.rank as u32,
            Q38_GEO.hidden as u32,
        )
        .expect("Qwen3.8's mixes");
        let bytes = |cols: usize, bf16: bool| {
            crate::hc_gated::HcWideScratch::new(gpu.stream(), geo, cols, bf16)
                .expect("a wide mix scratch")
                .bytes() as u64
        };
        let plan = model::arch::qwen35moe::place::HC_BF16_TOKEN_BYTES;
        for cols in [64, 512] {
            assert_eq!(
                bytes(cols, false) - bytes(cols, true),
                cols as u64 * plan,
                "{cols} columns"
            );
        }
    }
}
