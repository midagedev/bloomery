//! Host copies of a body's recurrent stores at chosen positions: the device
//! half of `runtime::seqstate`. A body hands in its copied stores
//! (`runtime::state::copied`) as one list, always in the same order, and
//! this owns the pinned host slots, the ledger's rules and the copies.
//!
//! Plain copies run on the engine stream: restores wait for their host-to-device
//! transfer before returning, while takes without a window record a per-slot
//! completion event (`Slot::done`) and return asynchronously — the next read,
//! overwrite, or drop waits on that event (`Slot::wait_done`), so no pinned slot
//! is ever read, reused or freed under a copy in flight. A cut is planned when
//! the model is cut and carried out at the body's next device call
//! ([`Checkpoints::apply`]), since a cut has no stream; a take carries out
//! a waiting cut first. The one exception is a take of window rows
//! ([`RingWindow`]): its rows (the bulk of the bytes) are copied on the
//! checkpoints' own lane stream, enqueued not by the take but at the body's next
//! launch ([`Checkpoints::kick`]), behind the engine stream's work the take
//! recorded, and not waited for. The take returns at once; the call that took the
//! point reads its logits before the one device-to-host copy engine is busy with
//! the rows, and the engine's next launches run beside them
//! ([`Checkpoints::fence`], [`Checkpoints::land`]).
//!
//! A prompt group's inner marks are taken store by store: a take opened
//! before the group ([`Checkpoints::open_take`]) gets each store's copy
//! enqueued where that store holds the mark's state ([`Checkpoints::copy`]),
//! and is sealed once the group's walk is waited for and found sound
//! ([`Checkpoints::seal`]) or abandoned ([`Checkpoints::abandon`]). Its
//! copies are in flight between the open and the seal or abandon, and its
//! slot is the open take's alone until then.
//!
//! The sequence's budgeted slots are pinned and zeroed at construction,
//! and kept for the load. Each slot records the position its last finished
//! copy holds, apart from the ledger: a restore reads a slot only as that
//! position ([`seqstate::restorable`]), so no ledger point can hand back a
//! slot no copy filled.
//!
//! A sequence state on the host ([`saved`]) carries the stores of some of
//! these points away and hands them back: [`Checkpoints::read_point`] copies
//! a point's slot out, [`Checkpoints::adopt`] makes a point of host bytes.
//! A save off the request path has the copy-out run on its copy stream
//! ([`Checkpoints::enqueue_point`]): a take or an open take that the ledger
//! gives a slot it still reads has its own copy wait for that on the card, an
//! adopt waits here, any other runs beside it, and no slot is freed before it
//! lands.
//!
//! A body whose every store is a plane of positions takes no checkpoint: its
//! state is the rows alone ([`planes`]).
//!
//! A body whose windowed visits keep their K/V rows in rings also copies, at each point, the
//! rows of the keys the pass at the point reads ([`RingWindow`]): a restore then serves however
//! far the rings were written past the point. Those rows are u16 planes copied by strided 2-D
//! copies ([`Checkpoints::take_with`], [`Checkpoints::apply_with`]); the f32 stores' calls
//! ([`Checkpoints::take`], [`Checkpoints::apply`]) refuse by name a checkpoint made with
//! them, and so does everything that reads a point's slot as f32s alone (a saved state).
//!
//! The take's rows are on the lane until the body says it may write them: a ring takes a write
//! of position `q` at row `q mod rows`, which holds position `q - rows`, so a point at `at`
//! (keys `at - window + 1 ..= at`) keeps its rows through every write below `at + reach` (the
//! reach is [`runtime::stores::ring_cut_reach`]) and loses them to the write at it. The body
//! calls [`Checkpoints::fence`] with the end of each step, pass or verify before launching it;
//! a call that stays under the reach runs beside the copy, any other waits for it. Every read
//! of the slot ([`Checkpoints::apply_with`], the next take) lands the copy first, so the slot's
//! position (`Slot::holds`) is set where the copy is known finished.
//!
//! A state's byte form, what a slot file carries, is [`bytes`]'; a restore
//! from it onto a model, read as it is put, is [`restore`]'s skeleton.

use crate::DeviceBufferRaw;
pub mod bytes;
pub mod planes;
pub mod pointed;
pub mod restore;
pub mod saved;
pub mod sheet;
pub mod stage;
pub mod staging;

use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};

use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer, sys};
use runtime::prompt::fold_marks;
use runtime::seqstate::{self, Cut, Floors, Kept, Ledger, Price, Stats, Take, Why};

use crate::graph::cu;
use crate::model::ChainBody;
use crate::tensor::{Pitched, dtoh_2d, htod_2d};
use crate::{Gpu, GpuError, GpuModel};

const WHAT: &str = "checkpoint";

/// One slot: a pinned buffer per store, and the position its last finished
/// copy holds — none when made, and none again after a copy that failed.
struct Slot {
    bufs: Vec<PinnedHostBuffer<f32>>,
    /// One pinned buffer a window plane ([`RingWindow::planes`]): the plane's rows of the keys
    /// below the point, `[n_kv][keep][head]` in position order. Empty with no window.
    wins: Vec<PinnedHostBuffer<u16>>,
    holds: Option<u32>,
    /// Completion event for an asynchronous store copy into `bufs`; waited on
    /// lazily before reading, overwriting, or dropping the slot.
    done: Mutex<Option<CudaEvent>>,
}

impl Slot {
    fn wait_done(&self) -> Result<(), GpuError> {
        let mut guard = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ev) = guard.as_ref() {
            ev.synchronize()?;
            *guard = None;
        }
        Ok(())
    }

    fn set_done(&mut self, ev: CudaEvent) {
        *self.done.get_mut().unwrap_or_else(PoisonError::into_inner) = Some(ev);
    }

    fn has_done(&mut self) -> bool {
        self.done
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }
}

/// The window rows a point holds beside its f32 stores: the K and V planes of the windowed visits
/// that keep a ring (`[n_kv][rows][head]` u16, position `p` at row `p mod rows`), and of each the
/// rows of the `window - 1` positions below the point's ([`runtime::stores::window_keep_runs`]) —
/// the keys the pass at the point reads. Every visit's ring is the same shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingWindow {
    /// Planes copied: a K and a V a ring visit.
    pub planes: usize,
    /// Key heads of a plane.
    pub n_kv: usize,
    /// Values of a head's row.
    pub head: usize,
    /// Rows of a head's ring.
    pub rows: usize,
    /// The keys a windowed pass attends, itself among them.
    pub window: usize,
}

impl RingWindow {
    /// The rows a point keeps of each head: the keys below the position, `window - 1`.
    #[must_use]
    pub const fn keep(&self) -> usize {
        self.window - 1
    }

    /// The u16 values of one plane's copy.
    #[must_use]
    pub const fn plane_len(&self) -> usize {
        self.n_kv * self.keep() * self.head
    }

    /// The u16 values of a whole plane in the card's stores.
    #[must_use]
    pub const fn store_len(&self) -> usize {
        self.n_kv * self.rows * self.head
    }

    /// The host bytes the planes of one point copy.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        (self.planes * self.plane_len() * size_of::<u16>()) as u64
    }

    /// Refused by name unless the copy moves something and the ring holds the window.
    pub(crate) fn check(&self) -> Result<(), GpuError> {
        let RingWindow {
            planes,
            n_kv,
            head,
            rows,
            window,
        } = *self;
        if planes == 0 || n_kv == 0 || head == 0 || window < 2 || window > rows {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a window copy of {planes} planes of {n_kv} heads of {head} values over a \
                     ring of {rows} rows and a window of {window} keys: a copy needs a plane, a \
                     head, a value and a window of two keys within its ring"
                ),
            });
        }
        let big = [n_kv, rows, head, planes]
            .iter()
            .try_fold(size_of::<u16>(), |a, &n| a.checked_mul(n));
        if big.is_none() {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a window copy of {planes} planes of {n_kv}x{rows}x{head} overflows"
                ),
            });
        }
        Ok(())
    }

    /// The 2-D copies that move one plane's window rows of a point at `at`, as
    /// `(card byte, host byte, shape)`: one a run of [`runtime::stores::window_keep_runs`] (two
    /// where the span wraps the ring), `n_kv` rows of the run's width, the card's `rows` rows
    /// apart and the host's `keep` rows apart, the second run after the first so the host rows
    /// stand in position order.
    fn copies(&self, at: u32) -> Vec<(usize, usize, Pitched)> {
        let row = self.head * size_of::<u16>();
        let runs =
            runtime::stores::window_keep_runs(u64::from(at), self.window as u64, self.rows as u64);
        let mut host_row = 0;
        let mut out = Vec::with_capacity(2);
        for run in runs.iter().filter(|r| !r.is_empty()) {
            // The ring's rows are below `rows`, a usize: the casts hold.
            let (first, len) = (run.start as usize, (run.end - run.start) as usize);
            out.push((
                first * row,
                host_row * row,
                Pitched {
                    width: len * row,
                    rows: self.n_kv,
                    dev_pitch: self.rows * row,
                    host_pitch: self.keep() * row,
                },
            ));
            host_row += len;
        }
        out
    }
}

/// A window take whose rows are on the lane's stream and not waited for: the slot they fill, the
/// position of the point, and the event the lane records after the last of them.
struct Inflight {
    slot: usize,
    at: u32,
    done: CudaEvent,
}

/// A window take whose rows are not enqueued yet: the stores' copies and an event after them are on
/// the engine stream, and the rows go to the lane at the next [`Checkpoints::kick`], which the body
/// calls before its next launch (with [`Checkpoints::fence`]). The slot they fill, the position of
/// the point, and the event the lane waits for (the pass that wrote the rows, the stores' copies).
struct Deferred {
    slot: usize,
    at: u32,
    ready: CudaEvent,
}

/// What the lane's takes did: how many went to it, and how many times a call that needed the
/// slot ([`Checkpoints::fence`], [`Checkpoints::land`]) found the copy not yet finished and
/// waited. Waits near the takes mean the copy was not hidden.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneStats {
    pub takes: u64,
    pub waited: u64,
}

/// A take opened inside a prompt group ([`Checkpoints::open_take`]): the
/// mark it is of, its slot, and which stores' copies are enqueued. Sealed or
/// abandoned, never dropped: a take neither seals is a slot holding nothing
/// that no restore reads.
#[must_use]
#[derive(Debug)]
pub struct Pending {
    at: u32,
    slot: usize,
    sent: Vec<bool>,
    /// The window planes whose rows are enqueued ([`Checkpoints::copy_plane`]); none for checkpoints
    /// that hold no window.
    rows: Vec<bool>,
}

impl Pending {
    /// The mark the take is of.
    #[must_use]
    pub fn at(&self) -> u32 {
        self.at
    }

    /// Nothing is enqueued into its slot yet.
    fn untouched(&self) -> bool {
        !self.sent.iter().chain(&self.rows).any(|&s| s)
    }
}

/// One model's checkpoints: the ledger, the stores' lengths, the slots. A
/// body with no recurrent store to copy has none of the three
/// ([`Checkpoints::stateless`]).
pub struct Checkpoints {
    /// `None` for a body with no store to copy.
    ledger: Option<Ledger>,
    /// f32s of each copied store, in the body's order.
    lens: Vec<usize>,
    /// The window rows each point holds beside the stores, or none.
    win: Option<RingWindow>,
    /// The stream a take's window rows are copied on, made with the checkpoints; none with no
    /// window.
    lane: Option<Arc<CudaStream>>,
    /// The take whose window rows are on the lane, not waited for ([`Checkpoints::land`]).
    deferred: Option<Deferred>,
    inflight: Option<Inflight>,
    lane_stats: LaneStats,
    slots: Vec<Slot>,
    /// The ledger's points and the slot each fills, ascending by position:
    /// the ledger's own map, kept beside it from what its calls return.
    points: Vec<(u32, usize)>,
    /// Takes opened and neither sealed nor abandoned: copies may be in
    /// flight into their slots.
    open: usize,
    /// The spacing of a prompt call's inner checkpoints (`seqstate::marks`).
    every: u32,
    /// The saves' copies of a point's slot that may still run
    /// ([`Checkpoints::enqueue_point`]): the slot each reads, not written
    /// before its end.
    reading: Mutex<Vec<(usize, CudaEvent)>>,
    ctx: Arc<CudaContext>,
}

/// The host bytes one checkpoint of stores of `lens` f32s copies.
#[must_use]
pub fn point_bytes(lens: &[usize]) -> u64 {
    lens.iter().map(|&n| (n * size_of::<f32>()) as u64).sum()
}

/// The price of checkpoints of stores of `lens` f32s taken inside a prompt
/// call every `every` positions: what a family's body makes its sequences'
/// `Checkpoints` with ([`Checkpoints::sequence`]) and what its plan reserves
/// the host for.
#[must_use]
pub fn price(lens: &[usize], every: u32) -> Price {
    Price {
        point_bytes: point_bytes(lens),
        every,
    }
}

/// [`price`] of checkpoints that also hold the window rows `win` names: the stores' bytes and the
/// planes'.
#[must_use]
pub fn price_windowed(lens: &[usize], win: &RingWindow, every: u32) -> Price {
    Price {
        point_bytes: point_bytes(lens) + win.bytes(),
        every,
    }
}

/// [`Price::budget`] of `price` at `ctx` positions, refused by name as the
/// rule refuses: the one figure a sequence's `Checkpoints` is made with and
/// a plan reserves a sequence.
pub fn budget(price: Price, ctx: u64) -> Result<u64, GpuError> {
    price.budget(ctx).map_err(|e| GpuError::Shape {
        what: WHAT,
        detail: format!("the budget at {ctx} positions: {e}"),
    })
}

impl Checkpoints {
    /// One sequence's checkpoints of stores of `lens` f32s in a load of
    /// `ctx` positions, taken inside a prompt call every `every` positions:
    /// held to the sequence's budget ([`budget`] of its [`price`]), refused
    /// by name when the ledger made is not exactly that many slots. The one
    /// constructor: no body names a budget of its own.
    pub fn sequence(
        cuda: &Arc<CudaContext>,
        lens: Vec<usize>,
        ctx: usize,
        every: u32,
    ) -> Result<Checkpoints, GpuError> {
        Checkpoints::sequence_of(cuda, lens, None, ctx, every)
    }

    /// [`Checkpoints::sequence`] of points that also hold the window rows `win` names
    /// ([`RingWindow`]), budgeted at the stores' bytes and the planes' ([`price_windowed`]).
    pub fn sequence_windowed(
        cuda: &Arc<CudaContext>,
        lens: Vec<usize>,
        win: RingWindow,
        ctx: usize,
        every: u32,
    ) -> Result<Checkpoints, GpuError> {
        win.check()?;
        Checkpoints::sequence_of(cuda, lens, Some(win), ctx, every)
    }

    fn sequence_of(
        cuda: &Arc<CudaContext>,
        lens: Vec<usize>,
        win: Option<RingWindow>,
        ctx: usize,
        every: u32,
    ) -> Result<Checkpoints, GpuError> {
        let positions = u64::try_from(ctx).map_err(|_| GpuError::Shape {
            what: WHAT,
            detail: format!("a context of {ctx} positions passes u64"),
        })?;
        let price = match &win {
            Some(w) => price_windowed(&lens, w, every),
            None => price(&lens, every),
        };
        let granted = budget(price, positions)?;
        let ckpt = Checkpoints::new_with(cuda, lens, win, granted, every)?;
        seqstate::check_ledger(granted, ckpt.capacity(), ckpt.bytes()).map_err(|e| {
            GpuError::Shape {
                what: WHAT,
                detail: format!("at {ctx} positions: {e}"),
            }
        })?;
        Ok(ckpt)
    }

    /// Checkpoints of stores of `lens` f32s, as many as `budget` bytes of
    /// host slots hold, taken inside a prompt call every `every` positions.
    /// Refused by name when not one fits. The tests' constructor: a body's is
    /// [`Checkpoints::sequence`].
    #[cfg(test)]
    fn new(
        ctx: &Arc<CudaContext>,
        lens: Vec<usize>,
        budget: u64,
        every: u32,
    ) -> Result<Checkpoints, GpuError> {
        Checkpoints::new_with(ctx, lens, None, budget, every)
    }

    /// [`Checkpoints::new`] of points that also hold the window rows `win` names.
    fn new_with(
        ctx: &Arc<CudaContext>,
        lens: Vec<usize>,
        win: Option<RingWindow>,
        budget: u64,
        every: u32,
    ) -> Result<Checkpoints, GpuError> {
        let bytes = point_bytes(&lens) + win.as_ref().map_or(0, RingWindow::bytes);
        let cap = seqstate::capacity(budget, bytes).map_err(refused)?;
        let ledger = Ledger::new(cap, every).map_err(refused)?;
        let planes = win.as_ref().map_or((0, 0), |w| (w.planes, w.plane_len()));
        let lane = win.as_ref().map(|_| ctx.new_stream()).transpose()?;
        let slots = (0..cap)
            .map(|_| {
                let bufs = lens
                    .iter()
                    .map(|&n| {
                        crate::tensor::pinned_zeroed::<f32>(
                            ctx,
                            n,
                            "cuMemAllocHost (a checkpoint's rows)",
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let wins = (0..planes.0)
                    .map(|_| {
                        crate::tensor::pinned_zeroed::<u16>(
                            ctx,
                            planes.1,
                            "cuMemAllocHost (a checkpoint's window)",
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Slot {
                    bufs,
                    wins,
                    holds: None,
                    done: Mutex::new(None),
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        Ok(Checkpoints {
            ledger: Some(ledger),
            lens,
            win,
            lane,
            deferred: None,
            inflight: None,
            lane_stats: LaneStats::default(),
            slots,
            points: Vec::new(),
            open: 0,
            every,
            reading: Mutex::new(Vec::new()),
            ctx: Arc::clone(ctx),
        })
    }

    /// The checkpoints of a body whose trunk holds no recurrent store: nothing
    /// to copy, so no ledger, no slot and no point. Its K/V rows are cut by
    /// position, so a cut keeps every position it asks for up to the held one
    /// ([`Checkpoints::kept`]), a call's only mark is its end
    /// ([`Checkpoints::marks`]), and a take, a restore and a waiting cut move
    /// nothing. [`Checkpoints::sequence`] still refuses a body whose stores
    /// came out empty: the body states the difference.
    #[must_use]
    pub fn stateless(ctx: &Arc<CudaContext>, every: u32) -> Checkpoints {
        Checkpoints {
            ledger: None,
            lens: Vec::new(),
            win: None,
            lane: None,
            deferred: None,
            inflight: None,
            lane_stats: LaneStats::default(),
            slots: Vec::new(),
            points: Vec::new(),
            open: 0,
            every,
            reading: Mutex::new(Vec::new()),
            ctx: Arc::clone(ctx),
        }
    }

    /// f32s of each copied store, in the body's order.
    #[must_use]
    pub fn lens(&self) -> &[usize] {
        &self.lens
    }

    /// The window rows a point holds beside the stores, or none.
    #[must_use]
    pub fn window(&self) -> Option<RingWindow> {
        self.win
    }

    /// Bytes one checkpoint copies: the stores' and the window planes'.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        point_bytes(&self.lens) + self.win.as_ref().map_or(0, RingWindow::bytes)
    }

    /// Checkpoints the budget holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.ledger.as_ref().map_or(0, Ledger::capacity)
    }

    /// Slots made so far.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn stats(&self) -> Stats {
        self.ledger
            .as_ref()
            .map_or_else(Stats::default, Ledger::stats)
    }

    /// The checkpoints' positions, ascending.
    #[must_use]
    pub fn positions(&self) -> Vec<u32> {
        self.ledger
            .as_ref()
            .map_or_else(Vec::new, Ledger::positions)
    }

    /// The points a save at `pos` carries, ascending: every anchor of the
    /// ledger below `pos` and the last point below it
    /// ([`seqstate::save_points`]), and the newest start of a user's turn where the
    /// body tells of them ([`Ledger::save_points`]). The one pick, whatever the family.
    #[must_use]
    pub fn save_points(&self, pos: u32) -> Vec<u32> {
        self.ledger
            .as_ref()
            .map_or_else(Vec::new, |l| l.save_points(pos))
    }

    /// What a cut to at most `n` keeps of the `held` positions, and why. With
    /// no store to copy ([`Checkpoints::stateless`]) every position up to
    /// `held` is kept, the body's own rule.
    #[must_use]
    pub fn kept(&self, n: u32, held: u32) -> Kept {
        match &self.ledger {
            Some(ledger) => ledger.keep(n, held),
            None => {
                let at = n.min(held);
                let why = if at == held {
                    Why::Current
                } else if at == 0 {
                    Why::Empty
                } else {
                    Why::Rule
                };
                Kept {
                    asked: n,
                    held,
                    at,
                    why,
                }
            }
        }
    }

    /// [`Checkpoints::kept`] for a body that also takes a cut back by position, with no copy
    /// ([`Ledger::keep_floored`]): `floors` say from where it does and from which checkpoint a
    /// restore is sound. With no store to copy ([`Checkpoints::stateless`]) it is
    /// [`Checkpoints::kept`].
    #[must_use]
    pub fn kept_floored(&self, n: u32, held: u32, floors: Floors) -> Kept {
        match &self.ledger {
            Some(ledger) => ledger.keep_floored(n, held, floors),
            None => self.kept(n, held),
        }
    }

    /// A prompt call begins at `from`, the position the model stands at,
    /// ahead of its takes ([`Ledger::call`]): a call that begins after steps,
    /// a reply's own, takes points that leave before the end of the request's
    /// prompt. Nothing with no store to copy.
    pub fn call(&mut self, from: u32) {
        if let Some(ledger) = self.ledger.as_mut() {
            ledger.call(from);
        }
    }

    /// The positions a prompt call from `from` to `to` takes a checkpoint at;
    /// with no store to copy, the call's end alone.
    #[must_use]
    pub fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        if self.ledger.is_some() {
            seqstate::marks(from, to, self.every)
        } else if to > from {
            vec![to]
        } else {
            Vec::new()
        }
    }

    /// Whether a cut waits for [`Checkpoints::apply`].
    #[must_use]
    pub fn pending(&self) -> bool {
        self.ledger
            .as_ref()
            .is_some_and(|ledger| ledger.pending().is_some())
    }

    /// Plan a cut to `n` of the `held` positions; refused by name unless a
    /// checkpoint, the held position or 0 is at `n`. With no store to copy,
    /// refused by name only past `held`: nothing is planned.
    pub fn cut(&mut self, n: u32, held: u32) -> Result<(), GpuError> {
        let Some(ledger) = self.ledger.as_mut() else {
            return if n > held {
                Err(refused(seqstate::CheckpointError::Past { n, held }))
            } else {
                Ok(())
            };
        };
        let cut = ledger.cut(n, held).map_err(refused)?;
        if cut != Cut::Stay {
            self.points.retain(|&(p, _)| p <= n);
        }
        Ok(())
    }

    /// A cut to `n` for a body that is not told the position the model stands at
    /// ([`Rollback::rollback_on`]): `GpuModel::rollback` refuses a position past it before the
    /// body is asked, and a cut to that position is not asked of the body, so what is planned
    /// is a copy back of the checkpoint at `n`, or the empty model at 0, against no held limit.
    /// A position that holds no checkpoint is refused by name with the positions that do, so
    /// the planning's stand-in for the held position never reaches a message.
    pub fn restore(&mut self, n: u32) -> Result<(), GpuError> {
        const NOT_TOLD: u32 = u32::MAX;
        let points = self.positions();
        if self.ledger.is_some() && n != 0 && !points.contains(&n) {
            return Err(GpuError::shape(
                WHAT,
                format!("a restore to position {n}: no checkpoint stands there, only {points:?}"),
            ));
        }
        self.cut(n, NOT_TOLD)
    }

    /// A cut to `n` of the `held` positions that the body takes by position, its copied stores
    /// holding what a step at `n` reads ([`Ledger::by_position`]): every point past `n` is
    /// dropped as another branch's, nothing is planned, and a restore already waiting stays.
    /// Refused by name past `held`.
    pub fn by_position(&mut self, n: u32, held: u32) -> Result<(), GpuError> {
        let Some(ledger) = self.ledger.as_mut() else {
            return if n > held {
                Err(refused(seqstate::CheckpointError::Past { n, held }))
            } else {
                Ok(())
            };
        };
        ledger.by_position(n, held).map_err(refused)?;
        self.points.retain(|&(p, _)| p <= n);
        Ok(())
    }

    /// Carry out the waiting cut on `stores`: each from its slot, or each
    /// zeroed. Waits for the copies. Nothing when no cut waits. Refused by
    /// name, with a cut waiting, by checkpoints that hold window rows: they
    /// restore through [`Checkpoints::apply_with`].
    pub fn apply(
        &mut self,
        stream: &CudaStream,
        stores: &mut [&mut DeviceBuffer<f32>],
    ) -> Result<(), GpuError> {
        self.apply_with(stream, stores, &mut [])
    }

    /// [`Checkpoints::apply`] of checkpoints that hold window rows: a restore also writes each
    /// plane's rows of the keys below the point back to the rows they were copied from, and
    /// leaves every other row of the ring as it stands; the empty model leaves the planes (a
    /// row is written by its own step or pass before it is read). `planes` are the
    /// [`RingWindow::planes`] planes, in the order [`Checkpoints::take_with`] copied them.
    pub fn apply_with(
        &mut self,
        stream: &CudaStream,
        stores: &mut [&mut DeviceBuffer<f32>],
        planes: &mut [&mut DeviceBuffer<u16>],
    ) -> Result<(), GpuError> {
        let Some(cut) = self.ledger.as_ref().and_then(Ledger::pending) else {
            return Ok(());
        };
        // A restore reads a slot a window copy may still be filling, and writes rows that copy
        // may still be reading: the copy a take left waiting is enqueued, and it waits for it.
        self.kick(planes)?;
        self.land()?;
        self.check(stores)?;
        self.check_planes(planes)?;
        match cut {
            Cut::Stay => {}
            Cut::Empty => stores
                .iter_mut()
                .try_for_each(|s| s.zero_raw(stream).map_err(GpuError::from))?,
            Cut::Restore { slot, at } => {
                let src = self.slots.get(slot).ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the restored checkpoint's slot",
                })?;
                seqstate::restorable(slot, src.holds, at).map_err(refused)?;
                src.wait_done()?;
                // SAFETY: on `Ok`, `self.slots[slot].done` is recorded right
                // below (and waited on before `src` is overwritten or dropped);
                // on `Err` (including event recording), `stream` is synchronized
                // before returning.
                let mut r = unsafe { enqueue_slot(stream, src, stores) };
                if r.is_ok()
                    && let Some(win) = &self.win
                {
                    // SAFETY: same as above.
                    r = unsafe { enqueue_window(stream, src, (win, at), planes) };
                }
                if let Err(e) = r {
                    let _ = stream.synchronize();
                    return Err(e);
                }
                match stream.record_event(None) {
                    Ok(ev) => self.slots[slot].set_done(ev),
                    Err(e) => {
                        let _ = stream.synchronize();
                        return Err(e.into());
                    }
                }
            }
        }
        if let Some(ledger) = self.ledger.as_mut() {
            ledger.applied();
        }
        Ok(())
    }

    /// A checkpoint of `stores` at `at`, the position the model stands at,
    /// after any waiting cut: a copy into a free, new or evicted slot, or
    /// nothing where one stands or at 0. Records a per-slot completion event
    /// and returns asynchronously; the next read, overwrite, or drop waits on
    /// that event ([`Slot::wait_done`]).
    pub fn take(
        &mut self,
        stream: &CudaStream,
        at: u32,
        stores: &mut [&mut DeviceBuffer<f32>],
    ) -> Result<Take, GpuError> {
        self.take_with(stream, at, stores, &mut [])
    }

    /// [`Checkpoints::take`] of checkpoints that hold window rows: the copy also takes each
    /// plane's rows of the keys below `at` ([`RingWindow`]). `planes` are the
    /// [`RingWindow::planes`] planes, whole, in a fixed order the restore ([`Checkpoints::apply_with`])
    /// repeats. The stores are waited for as ever; the window rows are not: they are on the
    /// lane's stream, behind the engine stream's work so far, when the call returns. The caller
    /// fences every later write ([`Checkpoints::fence`]) and the slot lands at the next read
    /// of it ([`Checkpoints::land`]).
    pub fn take_with(
        &mut self,
        stream: &CudaStream,
        at: u32,
        stores: &mut [&mut DeviceBuffer<f32>],
        planes: &mut [&mut DeviceBuffer<u16>],
    ) -> Result<Take, GpuError> {
        // The ledger may hand this take the slot the last one is filling.
        self.kick(planes)?;
        self.land()?;
        self.apply_with(stream, stores, planes)?;
        self.check(stores)?;
        self.check_planes(planes)?;
        let Some(ledger) = self.ledger.as_mut() else {
            // No store to copy: the K/V rows below `at` are the state.
            return Ok(Take::Held);
        };
        let take = ledger.take(at).map_err(refused)?;
        if let Take::Copy { slot, evicted, .. } = take {
            self.took(at, slot, evicted);
            if let Err(e) = self.copy_into(stream, slot, at, (stores, planes)) {
                // The slot holds part of a copy: no point may name it.
                self.clear();
                return Err(e);
            }
        }
        Ok(take)
    }

    /// A take of the mark `at` opened ahead of the stores reaching it, after
    /// any waiting cut on `stores` (which hold the model's position): the
    /// ledger's point at `at` and its slot, which holds nothing until the
    /// take is sealed. `None` where one stands or at 0 (nothing to copy).
    /// Refused by name as [`Checkpoints::take`] refuses.
    pub fn open_take(
        &mut self,
        stream: &CudaStream,
        at: u32,
        stores: &mut [&mut DeviceBuffer<f32>],
    ) -> Result<Option<Pending>, GpuError> {
        self.plain("an open take")?;
        self.open_take_with(stream, at, stores, &mut [])
    }

    /// [`Checkpoints::open_take`] of checkpoints that hold window rows: the take is sealed once each
    /// store ([`Checkpoints::copy`]) and each of `planes` ([`Checkpoints::copy_plane`]) was copied at the
    /// mark. The rows go with the stores on the engine stream, so the take waits for no lane; one a call
    /// before left there is landed first.
    pub fn open_take_with(
        &mut self,
        stream: &CudaStream,
        at: u32,
        stores: &mut [&mut DeviceBuffer<f32>],
        planes: &mut [&mut DeviceBuffer<u16>],
    ) -> Result<Option<Pending>, GpuError> {
        self.settle(planes)?;
        self.apply_with(stream, stores, planes)?;
        self.check(stores)?;
        self.check_planes(planes)?;
        let Some(ledger) = self.ledger.as_mut() else {
            return Ok(None);
        };
        let Take::Copy { slot, evicted, .. } = ledger.take(at).map_err(refused)? else {
            return Ok(None);
        };
        self.took(at, slot, evicted);
        self.slots[slot].wait_done()?;
        self.slots[slot].holds = None;
        self.open += 1;
        Ok(Some(Pending {
            at,
            slot,
            sent: vec![false; self.lens.len()],
            rows: vec![false; self.win.map_or(0, |w| w.planes)],
        }))
    }

    /// Enqueue the window rows of plane `i`, `plane` holding the keys below the open take's mark, into its
    /// slot, behind the engine stream's work. Refused by name for a plane past the window's or copied
    /// already.
    pub fn copy_plane(
        &mut self,
        stream: &CudaStream,
        pending: &mut Pending,
        i: usize,
        plane: &mut DeviceBuffer<u16>,
    ) -> Result<(), GpuError> {
        let win = self.win.ok_or(GpuError::State {
            what: WHAT,
            missing: "a window (these checkpoints hold stores alone)",
        })?;
        if pending.rows.get(i) != Some(&false) || plane.len() != win.store_len() {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "plane {i}'s rows of {} values into the take at {}: the window has {} planes of {}, \
                     each copied once",
                    plane.len(),
                    pending.at,
                    win.planes,
                    win.store_len()
                ),
            });
        }
        if pending.untouched() {
            self.unread_on(stream, pending.slot)?;
        }
        let dst = self
            .slots
            .get_mut(pending.slot)
            .and_then(|s| s.wins.get_mut(i))
            .ok_or(GpuError::State {
                what: WHAT,
                missing: "the open take's slot",
            })?;
        // The slot is the open take's: read, written or freed only after its seal or its abandon, which
        // wait for this stream.
        take_window(
            stream,
            &win,
            pending.at,
            &[plane],
            std::slice::from_mut(dst),
        )?;
        pending.rows[i] = true;
        Ok(())
    }

    /// The last take's window rows on the host: the copy a take left waiting enqueued and landed
    /// ([`Checkpoints::kick`], [`Checkpoints::land`]), so that no copy fills a slot after this returns.
    fn settle(&mut self, planes: &[&mut DeviceBuffer<u16>]) -> Result<(), GpuError> {
        self.kick(planes)?;
        self.land()
    }

    /// The host bytes a point's window rows take, 0 for checkpoints that hold none.
    #[must_use]
    pub fn window_bytes(&self) -> u64 {
        self.win.map_or(0, |w| w.bytes())
    }

    /// The point at `at` is the start of a user's turn ([`Ledger::turn`]).
    pub fn turn(&mut self, at: u32) -> Result<(), GpuError> {
        self.ledger_mut()?.turn(at).map_err(refused)
    }

    /// The points were adopted from a state that carries `carried`: the one it carried as a turn's start
    /// ([`seqstate::carried_turn`]) is one here too, where the put-back reached it.
    pub fn turn_carried(&mut self, carried: &[u32]) -> Result<(), GpuError> {
        match seqstate::carried_turn(carried, self.every) {
            Some(at) if self.positions().contains(&at) => self.turn(at),
            _ => Ok(()),
        }
    }

    /// Enqueue store `i`'s copy, `store` holding the open take's mark, into
    /// its slot. Refused by name for a store past the list, of another
    /// length, or copied already.
    pub fn copy(
        &mut self,
        stream: &CudaStream,
        pending: &mut Pending,
        i: usize,
        store: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let len = self.lens.get(i).copied();
        if len != Some(store.len()) || pending.sent.get(i) != Some(&false) {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "store {i}'s copy of {} f32s into the take at {}: the checkpoints copy {}                      stores of {:?}, and store {i} is {}",
                    store.len(),
                    pending.at,
                    self.lens.len(),
                    self.lens,
                    if pending.sent.get(i) == Some(&true) {
                        "copied already"
                    } else {
                        "not one of them or of another length"
                    }
                ),
            });
        }
        if pending.untouched() {
            self.unread_on(stream, pending.slot)?;
        }
        let dst = self
            .slots
            .get_mut(pending.slot)
            .and_then(|s| s.bufs.get_mut(i))
            .ok_or(GpuError::State {
                what: WHAT,
                missing: "the open take's slot",
            })?;
        // SAFETY: `dst` is the open take's slot's, which nothing else reads
        // (a save's copy of it ends before this one starts: `unread_on`),
        // writes or frees until the take is sealed (recording `slot.done` or
        // synchronizing the stream) or abandoned (synchronizing the stream), or
        // the checkpoints drop (synchronizing the context).
        unsafe { store.copy_to_pinned_host_async(stream, dst)? };
        pending.sent[i] = true;
        Ok(())
    }

    /// Close `pending`'s open count and check that its point is still live and
    /// every store was copied. Returns `Ok(None)` when a later open evicted the
    /// take; on a missing store, forgets the point and returns a named error.
    fn check_seal(&mut self, pending: Pending) -> Result<Option<(u32, usize)>, GpuError> {
        self.open = self.open.saturating_sub(1);
        let Pending {
            at,
            slot,
            sent,
            rows,
        } = pending;
        if !self.points.contains(&(at, slot)) {
            return Ok(None);
        }
        if let Some(i) = rows.iter().position(|s| !s) {
            self.forget(at)?;
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("the take at {at} sealed with window plane {i} not copied"),
            });
        }
        if let Some(i) = sent.iter().position(|s| !s) {
            self.forget(at)?;
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("the take at {at} sealed with store {i} not copied"),
            });
        }
        Ok(Some((at, slot)))
    }

    /// The open take sealed: a completion event recorded on `stream` (waited on
    /// lazily before the slot is read, reused, or dropped), its slot holding
    /// its mark. A take a later open evicted (a budget of fewer slots than the
    /// group's marks) is sealed as nothing. Refused by name, the take given
    /// back, when a store was not copied.
    pub fn seal(&mut self, stream: &CudaStream, pending: Pending) -> Result<(), GpuError> {
        let checked = self.check_seal(pending);
        let Some((at, slot)) = (match checked {
            Ok(Some(live)) => Some(live),
            Ok(None) => {
                stream.synchronize()?;
                None
            }
            Err(e) => {
                let _ = stream.synchronize();
                return Err(e);
            }
        }) else {
            return Ok(());
        };
        let ev = match stream.record_event(None) {
            Ok(ev) => ev,
            Err(e) => {
                let _ = stream.synchronize();
                self.forget(at)?;
                return Err(e.into());
            }
        };
        self.slots[slot].set_done(ev);
        self.slots[slot].holds = Some(at);
        Ok(())
    }

    /// [`Checkpoints::seal`] with `edit` run over the slot's stores, in the
    /// body's order, once its copies are waited for and before the slot
    /// holds the mark: a body whose stores reached the mark's state a row
    /// past it rewrites the words that row moved. An edit's refusal is the
    /// seal's, the take forgotten.
    pub fn seal_with(
        &mut self,
        stream: &CudaStream,
        pending: Pending,
        edit: impl FnOnce(&mut [&mut [f32]]) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let synced = stream.synchronize();
        let Some((at, slot)) = self.check_seal(pending)? else {
            synced?;
            return Ok(());
        };
        if let Err(e) = synced {
            self.forget(at)?;
            return Err(e.into());
        }
        let mut stores: Vec<&mut [f32]> = (self.slots[slot].bufs.iter_mut())
            .map(PinnedHostBuffer::as_mut_slice)
            .collect();
        if let Err(e) = edit(&mut stores) {
            self.forget(at)?;
            return Err(e);
        }
        self.slots[slot].holds = Some(at);
        Ok(())
    }

    /// The open take given back: its copies waited for, its point forgotten
    /// ([`Ledger::forget`]) and every other point left as it stands.
    pub fn abandon(&mut self, stream: &CudaStream, pending: Pending) -> Result<(), GpuError> {
        let synced = stream.synchronize();
        self.open = self.open.saturating_sub(1);
        if self.points.contains(&(pending.at, pending.slot)) {
            self.forget(pending.at)?;
        }
        synced?;
        Ok(())
    }

    /// The point at `at` given back to the ledger ([`Ledger::forget`]) and
    /// out of the points beside it; every other point stands.
    fn forget(&mut self, at: u32) -> Result<(), GpuError> {
        self.ledger_mut()?.forget(at).map_err(refused)?;
        self.points.retain(|&(p, _)| p != at);
        Ok(())
    }

    /// The ledger's new point at `at` in `slot`, which the point at
    /// `evicted` gave up when there was one.
    fn took(&mut self, at: u32, slot: usize, evicted: Option<u32>) {
        if let Some(e) = evicted {
            self.points.retain(|&(p, _)| p != e);
        }
        let i = self.points.partition_point(|&(p, _)| p < at);
        self.points.insert(i, (at, slot));
    }

    /// The slot of the point at `at`, which its last finished copy holds;
    /// refused by name when no point stands there or its slot holds another
    /// position.
    fn slot_of(&self, at: u32) -> Result<&Slot, GpuError> {
        let slot = self
            .points
            .iter()
            .find(|&&(p, _)| p == at)
            .map(|&(_, s)| s)
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "no checkpoint at position {at}; they stand at {:?}",
                    self.positions()
                ),
            })?;
        let src = self.slots.get(slot).ok_or(GpuError::State {
            what: WHAT,
            missing: "the point's slot",
        })?;
        seqstate::restorable(slot, src.holds, at).map_err(refused)?;
        src.wait_done()?;
        Ok(src)
    }

    /// The point at `at`'s stores into `dst`, one after another in the
    /// body's order ([`Checkpoints::lens`] summed); refused by name when no
    /// point stands there, its slot holds another position, or `dst` is
    /// another length. Host memory only.
    pub fn read_point(&self, at: u32, dst: &mut [f32]) -> Result<(), GpuError> {
        self.plain("a read of a point")?;
        self.stores_at(at, dst)
    }

    /// [`Checkpoints::read_point`] of any checkpoints: a caller that holds the window rows beside the
    /// stores ([`saved::window`]).
    fn stores_at(&self, at: u32, dst: &mut [f32]) -> Result<(), GpuError> {
        let src = self.slot_of(at)?;
        self.fits(dst.len())?;
        let mut off = 0;
        for b in &src.bufs {
            dst[off..off + b.len()].copy_from_slice(b.as_slice());
            off += b.len();
        }
        Ok(())
    }

    /// The point at `at`'s stores as the host slices its slot holds, in the
    /// body's order: [`Checkpoints::read_point`]'s values with no copy.
    /// Refused by name as it refuses for a point that does not stand or whose
    /// slot holds another position. Host memory only.
    pub fn point_stores(&self, at: u32) -> Result<impl Iterator<Item = &[f32]> + '_, GpuError> {
        self.plain("a read of a point's stores")?;
        self.slices_at(at)
    }

    /// [`Checkpoints::point_stores`] of any checkpoints ([`Checkpoints::stores_at`]).
    fn slices_at(&self, at: u32) -> Result<impl Iterator<Item = &[f32]> + '_, GpuError> {
        Ok(self
            .slot_of(at)?
            .bufs
            .iter()
            .map(PinnedHostBuffer::as_slice))
    }

    /// The point at `at`'s stores put on `stores`, another sequence's stores
    /// of the same body in the body's order: what a sequence that takes this
    /// one's prefix starts its recurrent stores from. Waits for the copies.
    /// Refused by name, nothing copied, as [`Checkpoints::read_point`]
    /// refuses and for stores of other lengths.
    pub fn load_point(
        &self,
        stream: &CudaStream,
        at: u32,
        stores: &mut [&mut DeviceBuffer<f32>],
    ) -> Result<(), GpuError> {
        self.plain("a load of a point")?;
        self.check(stores)?;
        put_slot(stream, self.slot_of(at)?, stores)
    }

    /// The point at `at`'s stores copied after the work `stream` holds, into
    /// `dst` in [`Checkpoints::read_point`]'s layout: a host copy the driver
    /// runs in the stream's order, so the call returns once it is queued, and
    /// the slot is not written before it has completed. Refused by name,
    /// nothing queued, as [`Checkpoints::read_point`] refuses.
    ///
    /// # Safety
    ///
    /// `dst .. dst + dst_len` must be writable pinned memory that nothing
    /// reads, writes or frees until the copy has completed, and `self` must
    /// outlive the copy or be waited for first (its drop does).
    pub unsafe fn enqueue_point(
        &self,
        stream: &CudaStream,
        at: u32,
        dst: *mut f32,
        dst_len: usize,
    ) -> Result<(), GpuError> {
        self.plain("a copy of a point out")?;
        self.fits(dst_len)?;
        let src = self.slot_of(at)?;
        let mut parts: Vec<(usize, usize, usize)> = Vec::with_capacity(src.bufs.len());
        let mut off = 0;
        for b in &src.bufs {
            // SAFETY: `off + b.len()` is within `dst_len` (the lens sum to it).
            let to = unsafe { dst.add(off) };
            parts.push((b.as_slice().as_ptr() as usize, to as usize, b.len() * 4));
            off += b.len();
        }
        let slot = self.points.iter().find(|&&(p, _)| p == at);
        let &(_, slot) = slot.ok_or(GpuError::State {
            what: WHAT,
            missing: "the point a copy reads",
        })?;
        let data = Box::into_raw(Box::new(parts)).cast::<c_void>();
        // SAFETY: `data` is the box `copy_point` takes back, once; the
        // addresses in it are the slot's pinned buffers (not written or freed
        // while a copy reads them: `unread`, `unread_on`, `Drop`) and the
        // caller's `dst`.
        let rc = unsafe { sys::cuLaunchHostFunc(stream.cu_stream(), Some(copy_point), data) };
        if rc != sys::cudaError_enum_CUDA_SUCCESS {
            // SAFETY: the launch failed, so `copy_point` never takes it.
            drop(unsafe { Box::from_raw(data.cast::<Vec<(usize, usize, usize)>>()) });
        }
        cu(rc, "cuLaunchHostFunc")?;
        let end = match stream.record_event(None) {
            Ok(end) => end,
            Err(e) => {
                stream.synchronize()?;
                return Err(e.into());
            }
        };
        let mut reading = self.reading.lock().unwrap_or_else(PoisonError::into_inner);
        // One that failed is kept: whoever writes its slot is told.
        reading.retain(|(_, end)| !matches!(end.query(), Ok(true)));
        reading.push((slot, end));
        Ok(())
    }

    /// What `stream` is given from here on starts once no save's copy reads
    /// `slot` ([`Checkpoints::enqueue_point`]), which the caller is about to
    /// have it write; the call waits for nothing.
    fn unread_on(&self, stream: &CudaStream, slot: usize) -> Result<(), GpuError> {
        let reading = self.reading.lock().unwrap_or_else(PoisonError::into_inner);
        for (_, end) in reading.iter().filter(|&&(read, _)| read == slot) {
            stream.wait(end)?;
        }
        Ok(())
    }

    /// Waits for the saves whose copy still reads `slot`
    /// ([`Checkpoints::enqueue_point`]), which the caller is about to write
    /// from the host; the ones that have completed are let go.
    fn unread(&self, slot: usize) -> Result<(), GpuError> {
        let mut reading = self.reading.lock().unwrap_or_else(PoisonError::into_inner);
        let mut live = Vec::new();
        let mut failed = None;
        for (read, end) in reading.drain(..) {
            let done = if read == slot {
                end.synchronize().map(|()| true)
            } else {
                end.query()
            };
            match done {
                Ok(true) => {}
                Ok(false) => live.push((read, end)),
                Err(err) => {
                    failed.get_or_insert(err);
                    live.push((read, end));
                }
            }
        }
        *reading = live;
        failed.map_or(Ok(()), |err| Err(err.into()))
    }

    /// A point at `at` whose stores are `src` ([`Checkpoints::read_point`]'s
    /// layout): a slot the ledger gives it, filled from the host. The model
    /// is cut without a copy: `at` lies at or above every point, and no cut
    /// waits. Refused by name otherwise, at 0, where a point stands, and when
    /// `src` is another length; a slot left half written names no point.
    /// Host memory only.
    pub fn adopt(&mut self, at: u32, src: &[f32]) -> Result<(), GpuError> {
        self.plain("an adopt")?;
        self.adopt_stores(at, src)
    }

    /// [`Checkpoints::adopt`] of any checkpoints. Where they hold a window the slot holds no position until
    /// its rows are put beside the stores ([`Checkpoints::adopt_rows`]), so a point adopted without them is
    /// refused by every read and restore of it.
    fn adopt_stores(&mut self, at: u32, src: &[f32]) -> Result<(), GpuError> {
        self.fits(src.len())?;
        let whole = self.win.is_none();
        let take = self.ledger_mut()?.take(at).map_err(refused)?;
        let Take::Copy { slot, evicted, .. } = take else {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("a point adopted at {at}, where the ledger takes {take:?}"),
            });
        };
        self.took(at, slot, evicted);
        match self.adopted_slot(slot) {
            Ok(dst) => {
                let mut off = 0;
                for b in &mut dst.bufs {
                    let n = b.len();
                    b.as_mut_slice().copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                dst.holds = whole.then_some(at);
                Ok(())
            }
            Err(e) => {
                // The slot holds another point's bytes: none may name it.
                self.clear();
                Err(e)
            }
        }
    }

    /// Slot `slot` for the host to write, once no copy reads or fills it.
    fn adopted_slot(&mut self, slot: usize) -> Result<&mut Slot, GpuError> {
        self.unread(slot)?;
        let dst = self.slots.get_mut(slot).ok_or(GpuError::State {
            what: WHAT,
            missing: "the adopted point's slot",
        })?;
        dst.wait_done()?;
        Ok(dst)
    }

    /// The window rows `src` of the point [`Checkpoints::adopt_stores`] put at `at`, every plane's one after
    /// another ([`RingWindow::plane_len`] values each), beside its stores: the slot then holds `at`. Refused
    /// by name where no such point waits and for rows of another length. Host memory only.
    fn adopt_rows(&mut self, at: u32, src: &[u16]) -> Result<(), GpuError> {
        let slot = self.points.iter().find(|&&(p, _)| p == at).map(|&(_, s)| s);
        let Some(dst) = slot
            .and_then(|s| self.slots.get_mut(s))
            .filter(|s| s.holds.is_none())
        else {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "window rows of a point at {at}, where none was adopted without them"
                ),
            });
        };
        let want: usize = dst.wins.iter().map(PinnedHostBuffer::len).sum();
        if src.len() != want {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("{} window values for a point of {want}", src.len()),
            });
        }
        let mut off = 0;
        for b in &mut dst.wins {
            let n = b.len();
            b.as_mut_slice().copy_from_slice(&src[off..off + n]);
            off += n;
        }
        dst.holds = Some(at);
        Ok(())
    }

    /// The window rows the slot of the point at `at` holds, a plane at a time in the body's order. Refused
    /// by name as [`Checkpoints::read_point`] refuses for a point that does not stand.
    fn rows_at(&self, at: u32) -> Result<impl Iterator<Item = &[u16]> + '_, GpuError> {
        Ok(self
            .slot_of(at)?
            .wins
            .iter()
            .map(PinnedHostBuffer::as_slice))
    }

    /// Refused by name unless `len` f32s are one checkpoint's.
    fn fits(&self, len: usize) -> Result<(), GpuError> {
        let want: usize = self.lens.iter().sum();
        if len == want {
            Ok(())
        } else {
            Err(GpuError::Shape {
                what: WHAT,
                detail: format!("{len} host f32s for a checkpoint of {want}"),
            })
        }
    }

    /// `stores`, which hold position `at`, into slot `slot`'s buffers. With no
    /// window (`win.is_none()`), records a completion event (`dst.done`) and
    /// sets `dst.holds = Some(at)` so the call returns asynchronously; the next
    /// read, overwrite, or drop waits on that event ([`Slot::wait_done`]). With
    /// a window the rows are enqueued on the lane behind the engine stream's
    /// work (the stores' copies included) and the slot holds `at` when they
    /// land ([`Checkpoints::land`]); an enqueue that fails waits for what was
    /// enqueued on both streams before it is returned.
    fn copy_into(
        &mut self,
        stream: &CudaStream,
        slot: usize,
        at: u32,
        (stores, planes): (&[&mut DeviceBuffer<f32>], &[&mut DeviceBuffer<u16>]),
    ) -> Result<(), GpuError> {
        let win = self.win;
        let lane = self.lane.clone();
        self.unread_on(stream, slot)?;
        let dst = self.slots.get_mut(slot).ok_or(GpuError::State {
            what: WHAT,
            missing: "the checkpoint's slot",
        })?;
        dst.wait_done()?;
        dst.holds = None;
        let mut sent: Result<(), GpuError> = Ok(());
        for (s, h) in stores.iter().zip(dst.bufs.iter_mut()) {
            // SAFETY: `dst.done` is recorded below (for `win.is_none()`), or
            // the stream/lane is synchronized before `h` is read, overwritten,
            // or freed.
            sent = unsafe { s.copy_to_pinned_host_async(stream, h) }.map_err(GpuError::from);
            if sent.is_err() {
                break;
            }
        }
        if sent.is_ok() && win.is_none() {
            match stream.record_event(None) {
                Ok(ev) => {
                    dst.set_done(ev);
                    dst.holds = Some(at);
                    return Ok(());
                }
                Err(e) => {
                    let _ = stream.synchronize();
                    return Err(e.into());
                }
            }
        }
        let mut ready = None;
        if sent.is_ok()
            && let Some(win) = &win
        {
            sent = match &lane {
                // The rows wait for the body's next launch ([`Checkpoints::kick`]): only the event
                // after the pass and the stores' copies is recorded here.
                Some(_) => stream
                    .record_event(None)
                    .map(|e| ready = Some(e))
                    .map_err(GpuError::from),
                None => take_window(stream, win, at, planes, &mut dst.wins),
            };
        }
        if let (Ok(()), Some(ready)) = (&sent, ready) {
            // The stream stays unsynchronized: nothing reads the slot before its rows landed.
            self.deferred = Some(Deferred { slot, at, ready });
            return Ok(());
        }
        let lane_synced = lane.as_ref().map(|l| l.synchronize()).transpose();
        let synced = stream.synchronize();
        sent?;
        lane_synced?;
        synced?;
        dst.holds = Some(at);
        Ok(())
    }

    /// The window rows of the last take go to the lane: behind the pass and the stores' copies the
    /// take recorded (`ready`), as [`Checkpoints::land`]'s copy. The body calls it before the next
    /// launch of the engine stream, after the readbacks the call's caller made (a prompt's logits
    /// row), so the one device-to-host copy engine is not busy with the rows when they ask for it.
    /// Nothing when no take waits. A copy that cannot be enqueued leaves no point: the checkpoints
    /// are cleared and the error is returned.
    pub fn kick(&mut self, planes: &[&mut DeviceBuffer<u16>]) -> Result<(), GpuError> {
        let Some(Deferred { slot, at, ready }) = self.deferred.take() else {
            return Ok(());
        };
        let (Some(lane), Some(win)) = (self.lane.clone(), self.win) else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a lane for the deferred window copy",
            });
        };
        self.check_planes(planes)?;
        let dst = self.slots.get_mut(slot).ok_or(GpuError::State {
            what: WHAT,
            missing: "the checkpoint's slot",
        })?;
        match lane_window(&lane, &ready, &win, at, planes, &mut dst.wins) {
            Ok(done) => {
                self.inflight = Some(Inflight { slot, at, done });
                self.lane_stats.takes += 1;
                Ok(())
            }
            Err(e) => {
                // What was enqueued is waited for before the slot is read or freed.
                let waited = lane.synchronize();
                self.clear();
                waited?;
                Err(e)
            }
        }
    }

    /// The position of the take whose window rows wait for [`Checkpoints::kick`], if one does.
    #[must_use]
    pub fn deferred(&self) -> Option<u32> {
        self.deferred.as_ref().map(|d| d.at)
    }

    /// The window copy of the last take finished, and its slot recorded as holding its position:
    /// waits for the lane's event (`waited` in [`LaneStats`] counts a wait that found the copy
    /// still running). Nothing when no copy is in flight. A copy that failed leaves no point:
    /// the checkpoints are cleared and the error is returned.
    pub fn land(&mut self) -> Result<(), GpuError> {
        let Some(Inflight { slot, at, done }) = self.inflight.take() else {
            return Ok(());
        };
        let running = matches!(done.query(), Ok(false));
        if let Err(e) = done.synchronize() {
            self.clear();
            return Err(e.into());
        }
        self.lane_stats.waited += u64::from(running);
        if let Some(s) = self.slots.get_mut(slot) {
            s.holds = Some(at);
        }
        Ok(())
    }

    /// Called before the body launches work that writes the ring rows of positions below `end`
    /// (a step, a pass, a verify): lands the window copy in flight when that work reaches
    /// [`runtime::stores::ring_cut_reach`] past the copy's point, the first write that takes a
    /// row the point keeps (position `at + reach` at row `(at + reach) mod rows` holds
    /// position `at + reach - rows`, the oldest key of the point); a call that ends below it
    /// leaves the copy running beside it. Nothing with no copy in flight.
    pub fn fence(&mut self, end: u32) -> Result<(), GpuError> {
        if self.deferred.is_some() {
            return Err(GpuError::State {
                what: WHAT,
                missing: "the deferred window copy enqueued (kick) before the fence",
            });
        }
        let (Some(f), Some(win)) = (&self.inflight, &self.win) else {
            return Ok(());
        };
        let reach = runtime::stores::ring_cut_reach(win.rows as u64, win.window as u64);
        if u64::from(end) > u64::from(f.at) + reach {
            self.land()?;
        }
        Ok(())
    }

    /// The position of the window copy in flight, if one is.
    #[must_use]
    pub fn in_flight(&self) -> Option<u32> {
        self.inflight.as_ref().map(|f| f.at)
    }

    /// What the lane's takes did ([`LaneStats`]).
    #[must_use]
    pub fn lane_stats(&self) -> LaneStats {
        self.lane_stats
    }

    /// Every checkpoint dropped and no cut waiting: the model is empty. The
    /// slots stay made.
    pub fn clear(&mut self) {
        if let Some(ledger) = self.ledger.as_mut() {
            ledger.clear();
        }
        self.points.clear();
    }

    /// The ledger, refused by name for checkpoints with no store to copy
    /// ([`Checkpoints::stateless`]).
    fn ledger_mut(&mut self) -> Result<&mut Ledger, GpuError> {
        self.ledger.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "a ledger (these checkpoints copy no store)",
        })
    }

    /// Refused by name unless `planes` are the window planes this was made for, in order: none
    /// for checkpoints with no window, else [`RingWindow::planes`] of [`RingWindow::store_len`]
    /// u16s.
    fn check_planes(&self, planes: &[&mut DeviceBuffer<u16>]) -> Result<(), GpuError> {
        let want = self
            .win
            .as_ref()
            .map_or((0, 0), |w| (w.planes, w.store_len()));
        let bad = planes.len() != want.0 || planes.iter().any(|p| p.len() != want.1);
        if bad {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{} window planes of {:?} u16s; the checkpoints copy {} of {}",
                    planes.len(),
                    planes.iter().map(|p| p.len()).collect::<Vec<_>>(),
                    want.0,
                    want.1
                ),
            });
        }
        Ok(())
    }

    /// Refused by name by checkpoints that hold window rows: `what` reads or writes a point as
    /// its f32 stores alone, which would drop the planes.
    fn plain(&self, what: &str) -> Result<(), GpuError> {
        match &self.win {
            None => Ok(()),
            Some(_) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{what} on checkpoints that hold window rows: a point is its f32 stores \
                     and the planes' rows, and this takes the stores alone"
                ),
            }),
        }
    }

    /// Refused by name unless `stores` are the stores of the lengths this
    /// was made for, in order.
    fn check(&self, stores: &[&mut DeviceBuffer<f32>]) -> Result<(), GpuError> {
        let lens: Vec<usize> = stores.iter().map(|s| s.len()).collect();
        if lens != self.lens {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{} stores of {lens:?} f32s; the checkpoints copy {} of {:?}",
                    lens.len(),
                    self.lens.len(),
                    self.lens
                ),
            });
        }
        Ok(())
    }
}

/// A body whose prompt call takes the checkpoints its marks name ([`prompt_marked`]): the two
/// hooks the common marks loop reads, over the body's own [`Checkpoints`] and the stores it
/// copies.
pub trait Marked: ChainBody {
    /// The positions a prompt call from `from` to `to` takes a checkpoint at
    /// ([`Checkpoints::marks`] of the body's checkpoints).
    fn marks(&self, from: u32, to: u32) -> Vec<u32>;

    /// A prompt call begins at `from` ([`Checkpoints::call`] of the body's checkpoints), ahead of
    /// its checkpoints.
    fn call(&mut self, from: u32);

    /// A checkpoint at `pos`, the position the stores stand at, after any waiting cut; nothing
    /// where one stands. Refused by name when the stores hold another position.
    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError>;
}

/// The prompt `ids` from the model's position through `feed`, and the checkpoints the call's
/// marks name: `feed` runs the ids from one mark to the next (the whole call when a mark is its
/// end alone) and returns the argmax after its last id, and a checkpoint is taken after each
/// segment has returned, so a segment that faulted leaves none. The call's start is a mark when
/// the model holds any position there, so a prompt that resumes at a checkpoint finds it kept.
/// Refused by name: no id, ids past `u32`, a call whose marks read no token.
pub fn prompt_marked<B: Marked>(
    model: &mut GpuModel<B>,
    ids: &[u32],
    mut feed: impl FnMut(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
) -> Result<u32, GpuError> {
    const CALL: &str = "checkpoint::prompt_marked";
    let (from, to) = call_span(model, ids, CALL)?;
    let (_, _, body) = model.body_parts(CALL)?;
    body.call(from);
    let marks = body.marks(from, to);
    let (_, token) = walk_marks(model, ids, &marks, &mut feed, CALL)?;
    token.ok_or_else(|| GpuError::shape(CALL, "a prompt that read no token"))
}

/// The positions a call of `ids` runs from and to. Refused by name: no id, ids past `u32`.
fn call_span<B: Marked>(
    model: &GpuModel<B>,
    ids: &[u32],
    call: &'static str,
) -> Result<(u32, u32), GpuError> {
    if ids.is_empty() {
        return Err(GpuError::shape(call, "a prompt of no id"));
    }
    let from = model.pos();
    u32::try_from(ids.len())
        .ok()
        .and_then(|n| from.checked_add(n))
        .map(|to| (from, to))
        .ok_or_else(|| GpuError::shape(call, "ids past u32"))
}

/// `ids` from the model's position through `feed` up to the last of `marks`, a checkpoint taken at
/// each: the ids run, and the argmax after the last of them (`None` where every mark is the call's
/// start).
fn walk_marks<B: Marked>(
    model: &mut GpuModel<B>,
    ids: &[u32],
    marks: &[u32],
    feed: &mut impl FnMut(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
    call: &'static str,
) -> Result<(usize, Option<u32>), GpuError> {
    let from = model.pos();
    let (mut ran, mut token) = (0, None);
    for &mark in marks {
        let end = (mark - from) as usize;
        if end > ran {
            token = Some(feed(model, &ids[ran..end])?);
            ran = end;
        }
        let pos = model.pos();
        let (gpu, _, body) = model.body_parts(call)?;
        body.checkpoint(gpu, pos)?;
    }
    Ok((ran, token))
}

/// A body whose prompt call may close ([`runtime::prompt::CallEnd::Close`]): the last id runs in
/// the call's last segment, and the call's end mark, one id before it, is taken after the segment.
/// The stores it copies must still hold the state of that position then: a ring by position does
/// when the slot the last id takes held a row no later position's window reads.
pub trait Closing: Marked {
    /// What the state one id before the call's end holds beside the stores and the last id moves.
    type Behind;

    /// [`Closing::Behind`] as `ids`, from the position the body stands at, will leave it; read
    /// before they run.
    fn behind(&self, ids: &[u32]) -> Result<Self::Behind, GpuError>;

    /// A checkpoint at `pos`, one id before the position the stores stand at, with `behind`.
    /// Refused by name when the stores hold another position.
    fn checkpoint_behind(
        &mut self,
        gpu: &Gpu,
        pos: u32,
        behind: Self::Behind,
    ) -> Result<Take, GpuError>;
}

/// [`prompt_marked`] of a closing call: the checkpoints of the call less its last id, and that id
/// run in the last segment, so a later request keeps of the call what it keeps of that call and a
/// step. A call of one id is that id's segment alone, after the mark at its start: a prompt asked
/// again, of which every id but the last is kept, runs its last id through `feed` as the first time.
/// Refused by name: no id, ids past `u32`.
pub fn prompt_closing<B: Closing>(
    model: &mut GpuModel<B>,
    ids: &[u32],
    mut feed: impl FnMut(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
) -> Result<u32, GpuError> {
    const CALL: &str = "checkpoint::prompt_closing";
    let (from, to) = call_span(model, ids, CALL)?;
    let (_, _, body) = model.body_parts(CALL)?;
    body.call(from);
    let marks = body.marks(from, to - 1);
    let Some(inner) = fold_marks(from, ids.len(), &marks) else {
        // No row before the last id: the call's end mark is its start.
        if from > 0 {
            let (gpu, _, body) = model.body_parts(CALL)?;
            body.checkpoint(gpu, from)?;
        }
        return feed(model, ids);
    };
    let (ran, _) = walk_marks(model, ids, inner, &mut feed, CALL)?;
    let seg = &ids[ran..];
    let behind = model.body(CALL)?.behind(&seg[..seg.len() - 1])?;
    let token = feed(model, seg)?;
    let (gpu, _, body) = model.body_parts(CALL)?;
    body.checkpoint_behind(gpu, to - 1, behind)?;
    Ok(token)
}

impl Drop for Checkpoints {
    /// With a take open, its copies may still write its slot, a window copy may be on the lane
    /// and a save's point copy may still read them: the context is waited for before the
    /// slots are freed, under the device's capture
    /// lock ([`crate::capsync::ctx_sync_in_drop`], which a drop path calls
    /// because it must not panic).
    fn drop(&mut self) {
        let reading = !self
            .reading
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty();
        let slot_inflight = self.slots.iter_mut().any(Slot::has_done);
        if self.open > 0
            || reading
            || self.inflight.is_some()
            || self.deferred.is_some()
            || slot_inflight
        {
            let _ = crate::capsync::ctx_sync_in_drop(&self.ctx, "Checkpoints::drop");
        }
    }
}

/// Enqueue `src`'s buffers onto `stores`, one to one, on `stream` without
/// waiting.
///
/// # Safety
/// The caller must ensure `stream` finishes the enqueued copies (by recording
/// `src`'s `done` event or synchronizing `stream`) before `src` is modified or
/// dropped, synchronizing `stream` if this returns `Err`.
unsafe fn enqueue_slot(
    stream: &CudaStream,
    src: &Slot,
    stores: &mut [&mut DeviceBuffer<f32>],
) -> Result<(), GpuError> {
    for (s, h) in stores.iter_mut().zip(&src.bufs) {
        // SAFETY: caller's contract guarantees `stream` is synchronized before
        // `h` is written or freed.
        unsafe { s.copy_from_pinned_host_async(stream, h)? };
    }
    Ok(())
}

/// `src`'s buffers onto `stores`, one to one, on `stream`; waits for the
/// copies.
fn put_slot(
    stream: &CudaStream,
    src: &Slot,
    stores: &mut [&mut DeviceBuffer<f32>],
) -> Result<(), GpuError> {
    // SAFETY: synchronized unconditionally right below before returning.
    let sent = unsafe { enqueue_slot(stream, src, stores) };
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(())
}

/// [`take_window`] on `lane`, behind the work the engine stream held when `ready` was recorded
/// (the pass that wrote the rows, the stores' copies of the same take): the lane waits for
/// `ready` and records the event a caller lands on after the last copy. Nothing is waited for
/// here.
fn lane_window(
    lane: &CudaStream,
    ready: &CudaEvent,
    win: &RingWindow,
    at: u32,
    planes: &[&mut DeviceBuffer<u16>],
    wins: &mut [PinnedHostBuffer<u16>],
) -> Result<CudaEvent, GpuError> {
    lane.wait(ready)?;
    take_window(lane, win, at, planes, wins)?;
    Ok(lane.record_event(None)?)
}

/// `planes`' window rows of the point at `at` into the slot's `wins`, one 2-D copy a run
/// ([`RingWindow`]), enqueued on `stream` and not waited for: the caller synchronizes before the
/// slot is read or freed, whether or not every copy was enqueued.
fn take_window(
    stream: &CudaStream,
    win: &RingWindow,
    at: u32,
    planes: &[&mut DeviceBuffer<u16>],
    wins: &mut [PinnedHostBuffer<u16>],
) -> Result<(), GpuError> {
    let copies = win.copies(at);
    for (plane, host) in planes.iter().zip(wins.iter_mut()) {
        let bytes = host.num_bytes();
        let base = host.as_mut_ptr().cast::<u8>();
        for &(dev_off, host_off, shape) in &copies {
            // SAFETY: `base + host_off` is inside the slot's buffer, which `dtoh_2d`
            // checks against `bytes - host_off`; the buffer is neither read nor freed
            // before the caller's synchronize, and the slots are only touched through
            // `&mut Checkpoints`.
            unsafe {
                dtoh_2d(
                    stream,
                    plane,
                    dev_off,
                    base.add(host_off),
                    bytes.saturating_sub(host_off),
                    shape,
                )?;
            }
        }
    }
    Ok(())
}

/// Enqueue the slot's window rows of the point at `at` back to `planes`, one
/// 2-D copy a run, without waiting.
///
/// # Safety
/// The caller must ensure `stream` finishes the enqueued copies (by recording
/// `src`'s `done` event or synchronizing `stream`) before `src` is modified or
/// dropped, synchronizing `stream` if this returns `Err`.
unsafe fn enqueue_window(
    stream: &CudaStream,
    src: &Slot,
    (win, at): (&RingWindow, u32),
    planes: &mut [&mut DeviceBuffer<u16>],
) -> Result<(), GpuError> {
    let copies = win.copies(at);
    for (plane, host) in planes.iter_mut().zip(&src.wins) {
        let bytes = host.num_bytes();
        let base = host.as_ptr().cast::<u8>();
        for &(dev_off, host_off, shape) in &copies {
            // SAFETY: caller's contract guarantees `stream` is synchronized
            // before `host` is written or freed; `base + host_off` is checked
            // by `htod_2d` against `bytes - host_off`.
            unsafe {
                htod_2d(
                    stream,
                    plane,
                    dev_off,
                    base.add(host_off),
                    bytes.saturating_sub(host_off),
                    shape,
                )?;
            }
        }
    }
    Ok(())
}

/// The host copy [`Checkpoints::enqueue_point`] queues: `(from, to, bytes)`
/// each, as addresses. Runs on the driver's thread in the stream's order and
/// makes no driver call.
unsafe extern "C" fn copy_point(data: *mut c_void) {
    // SAFETY: the box `enqueue_point` leaked for this one call.
    let parts = unsafe { Box::from_raw(data.cast::<Vec<(usize, usize, usize)>>()) };
    for &(from, to, bytes) in parts.iter() {
        // SAFETY: both ranges are pinned memory `enqueue_point`'s contract
        // keeps unwritten and unfreed until this copy has completed, and they
        // are different buffers.
        unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, bytes) };
    }
}

/// A stream held shut for a test: what is enqueued on it after [`hold::Hold::on`]
/// does not start until the test opens the hold, so a copy behind it is in
/// flight for as long as the test says, whatever else the device or the
/// driver is doing. The one owner, too, of the rule every shut stream
/// follows: the test runs alone ([`hold::require_serial_pass`]).
#[cfg(test)]
pub(crate) mod hold {
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use cuda_core::{CudaStream, sys};

    use crate::GpuError;
    use crate::graph::cu;

    /// Runs on the driver's thread in the stream's order, and returns once
    /// the flag is up.
    unsafe extern "C" fn wait_open(flag: *mut c_void) {
        // SAFETY: the `Arc` count `Hold::on` handed this call.
        let flag = unsafe { Arc::from_raw(flag.cast::<AtomicBool>()) };
        while !flag.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Panics by name unless the tests run one at a time.
    ///
    /// A test whose stream is shut — held ([`Hold`]), or parked on a wait
    /// that its own host stores release — and that makes a driver call before
    /// it opens the stream must run alone: a device-wide sync in a parallel
    /// test (`cuMemFree` is one) waits for the shut stream while holding the
    /// driver's lock that this test's next call needs, and neither returns.
    /// A test that waits for cuda-core's retirement thread
    /// ([`crate::tensor::settle_retirements`]) must run alone too: the thread
    /// is the process's one and runs every other test's frees first, each a
    /// `cuMemFree` that drains the device, so in the parallel pass the wait
    /// is the pass's backlog (9.5 s with the driver's JIT cache off).
    /// So such a test is named `hw_held_…`, the lib's parallel pass skips that
    /// prefix, and a second pass runs it under `RUST_TEST_THREADS=1`
    /// (`just gate-gpu-lib`); the helper that shuts the stream or settles
    /// calls this and refuses by name anywhere else. `what` names that helper.
    pub(crate) fn require_serial_pass(what: &str) {
        assert_eq!(
            std::env::var("RUST_TEST_THREADS").as_deref(),
            Ok("1"),
            "{what}: a shut stream deadlocks a parallel test's device-wide sync, and a wait for \
             the retirement thread queues behind every parallel test's frees: name the test \
             hw_held_… so gate-gpu-lib runs it in its RUST_TEST_THREADS=1 pass"
        );
    }

    /// The hold; dropping it opens it, so a failed assert never leaves the
    /// stream shut. While it is shut the test must not wait for anything
    /// enqueued behind it: no land, no event or stream sync, no extent drop,
    /// and it drops no device buffer: cuda-core frees a dropped buffer on its
    /// retirement thread, whose `cuMemFree` waits for the shut stream with the
    /// driver's lock held, and the test's next driver call queues behind it.
    /// [`Hold::on`] settles that thread before it shuts the stream, so a free
    /// the test's earlier drops queued is over by then. It runs alone
    /// ([`require_serial_pass`]).
    pub struct Hold(Arc<AtomicBool>);

    impl Hold {
        /// Shuts `stream` after the work it holds so far, once cuda-core's
        /// retirement thread ran what was queued before. Panics by name
        /// unless the tests run one at a time (see [`Hold`]).
        pub fn on(stream: &CudaStream) -> Result<Hold, GpuError> {
            require_serial_pass("Hold::on");
            crate::tensor::settle_retirements(stream);
            let flag = Arc::new(AtomicBool::new(false));
            let data = Arc::into_raw(Arc::clone(&flag)).cast_mut().cast::<c_void>();
            // SAFETY: `data` is a live `Arc` count that `wait_open` takes.
            let rc = unsafe { sys::cuLaunchHostFunc(stream.cu_stream(), Some(wait_open), data) };
            if rc != sys::cudaError_enum_CUDA_SUCCESS {
                // SAFETY: the launch failed, so `wait_open` never takes it.
                drop(unsafe { Arc::from_raw(data.cast::<AtomicBool>()) });
            }
            cu(rc, "cuLaunchHostFunc")?;
            Ok(Hold(flag))
        }

        /// Opens the hold: the stream runs on.
        pub fn open(&self) {
            self.0.store(true, Ordering::Release);
        }
    }

    impl Drop for Hold {
        fn drop(&mut self) {
            self.open();
        }
    }
}

fn refused(e: seqstate::CheckpointError) -> GpuError {
    GpuError::Shape {
        what: WHAT,
        detail: e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Hold::on` shuts the stream after cuda-core's retirement thread ran
    /// what was queued before it. With the thread busy and a buffer dropped
    /// behind that work, its free is still queued when the stream shuts
    /// unless `Hold::on` waits: the thread's `cuMemFree` then takes the
    /// driver's lock and waits for the shut stream, and the copy call a held
    /// stream's test makes after the free began never returns. FAIL-first: a
    /// `Hold::on` that does not settle leaves that call timing out.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_hold_shuts_after_the_frees_queued_before_it_ran() {
        use crate::checkpoint::staging::Staging;
        use crate::tensor::{Pitched, dtoh_2d};
        use std::sync::mpsc;
        use std::time::Duration;

        struct Busy(mpsc::Sender<()>, mpsc::Sender<()>);
        impl Drop for Busy {
            fn drop(&mut self) {
                let _ = self.0.send(());
                std::thread::sleep(Duration::from_millis(100));
                let _ = self.1.send(());
            }
        }

        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let source = cuda_core::DeviceBuffer::<u16>::zeroed(&stream, 1024).expect("a source");
        let dropped = cuda_core::DeviceBuffer::<u8>::zeroed(&stream, 4096).expect("a buffer");
        let pool = Staging::pinned(&ctx, 2 << 20).expect("a pool");
        let mut staged = pool.lend(1024, 0).expect("a lend").expect("room");
        stream.synchronize().expect("the buffers are ready");
        let (started_tx, started_rx) = mpsc::channel();
        let (ended_tx, ended_rx) = mpsc::channel();
        cuda_core::completion::retain_until_complete(Busy(started_tx, ended_tx), &stream)
            .expect("work for the retirement thread");
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the retirement thread is busy");
        drop(dropped);
        let hold = hold::Hold::on(&stream).expect("a held stream");
        let (done_tx, done_rx) = mpsc::channel();
        let held = Arc::clone(&stream);
        let copy = std::thread::spawn(move || {
            // The free queued behind the busy work begins once it ends.
            ended_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("the busy work ended");
            std::thread::sleep(Duration::from_millis(20));
            // SAFETY: the extent is held until the stream is synchronized below.
            let result = unsafe {
                dtoh_2d(
                    &held,
                    &source,
                    0,
                    staged.rows_ptr(),
                    staged.rows_bytes(),
                    Pitched {
                        width: 2048,
                        rows: 1,
                        dev_pitch: 2048,
                        host_pitch: 2048,
                    },
                )
            };
            done_tx.send(result.is_ok()).expect("the copy is queued");
            (source, staged)
        });
        let queued = done_rx.recv_timeout(Duration::from_secs(5));
        assert_eq!(
            queued,
            Ok(true),
            "the copy call returns while the stream is shut"
        );
        hold.open();
        stream.synchronize().expect("the copy ran");
        copy.join().expect("the copy thread");
    }

    /// A sequence's checkpoints hold the points one prompt call over its
    /// context takes and the previous call's end: stores of 7 f32s spaced
    /// 512 apart make 2 points at 512 positions, 9 at 4,096 (the marks 512 to
    /// 3,584, the end and one more), each of
    /// `point_bytes`, the ledger exactly the budget's slots; a context past
    /// the u32 positions is refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_sequence_holds_the_budget_of_its_context() {
        let (ctx, _stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lens = vec![4, 3];
        for (positions, points) in [(512usize, 2usize), (4_096, 9)] {
            let c = Checkpoints::sequence(&ctx, lens.clone(), positions, 512).expect("checkpoints");
            assert_eq!(c.capacity(), points, "{positions} positions");
            assert_eq!(c.slots(), points, "all slots pinned before a take");
            assert!(c.slots.iter().all(|s| s.holds.is_none()));
            assert_eq!(c.bytes(), point_bytes(&lens));
            let planned = budget(price(&lens, 512), positions as u64).expect("a budget");
            assert_eq!(planned, points as u64 * c.bytes(), "{positions} positions");
        }
        let Err(e) = Checkpoints::sequence(&ctx, lens, usize::MAX, 512) else {
            panic!("a context past the u32 positions is refused");
        };
        assert!(e.to_string().contains("passes the u32 positions"), "{e}");
    }

    /// Checkpoints with no store to copy keep every position a cut asks for
    /// up to the held one (the body's rule, no reason of a checkpoint's), mark
    /// only a call's end, hold no point and plan nothing for a cut; a cut past
    /// the held position and an adopted point are refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_checkpoints_without_a_store_keep_every_position() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut c = Checkpoints::stateless(&ctx, 512);
        assert_eq!((c.capacity(), c.bytes(), c.slots()), (0, 0, 0));
        assert_eq!(c.marks(0, 1300), vec![1300]);
        assert_eq!(c.marks(200, 1300), vec![1300]);
        assert!(c.marks(300, 300).is_empty());
        let k = c.kept(700, 1000);
        assert_eq!((k.at, k.why), (700, Why::Rule));
        let k = c.kept(2000, 1000);
        assert_eq!((k.at, k.why), (1000, Why::Current));
        let k = c.kept(0, 1000);
        assert_eq!((k.at, k.why), (0, Why::Empty));
        c.cut(700, 1000).expect("a cut within the held positions");
        assert!(!c.pending() && c.positions().is_empty());
        let Err(e) = c.cut(1001, 1000) else {
            panic!("a cut past the held position is refused");
        };
        assert!(e.to_string().contains("1001"), "{e}");
        let taken = c.take(&stream, 700, &mut []).expect("a take of no store");
        assert_eq!(taken, Take::Held);
        let Err(e) = c.adopt(700, &[]) else {
            panic!("a point adopted into checkpoints with no ledger is refused");
        };
        assert!(e.to_string().contains("copy no store"), "{e}");
    }

    /// A restore reads a slot only as the position its last finished copy
    /// holds: a ledger point planted on a slot made and never copied is
    /// refused by name, and the stores keep what they held; a slot a take
    /// filled restores.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_restore_refuses_a_slot_no_copy_filled() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut c = Checkpoints::sequence(&ctx, vec![4, 3], 512, 512).expect("checkpoints");
        let mut a = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let mut b = DeviceBuffer::from_host(&stream, &[2.0f32; 3]).expect("a store");
        let take = c
            .take(&stream, 5, &mut [&mut a, &mut b])
            .expect("a take at 5");
        assert!(matches!(take, Take::Copy { slot: 0, .. }), "{take:?}");
        // The ledger names a new slot at 9, but no copy runs.
        let planted = c
            .ledger_mut()
            .expect("a ledger")
            .take(9)
            .expect("the ledger's point at 9");
        assert!(
            matches!(
                planted,
                Take::Copy {
                    slot: 1,
                    new: true,
                    ..
                }
            ),
            "{planted:?}"
        );
        assert!(c.slots[1].holds.is_none());
        c.cut(9, 10).expect("a cut to the planted point");
        let err = c
            .apply(&stream, &mut [&mut a, &mut b])
            .expect_err("a restore of a slot no copy filled");
        assert!(
            err.to_string()
                .contains("a restore of position 9 from slot 1, which no copy has finished"),
            "{err}"
        );
        assert_eq!(a.to_host_vec(&stream).expect("a"), [1.0; 4]);
        c.clear();
        a.copy_from_host(&stream, &[0.0; 4]).expect("a");
        let take = c
            .take(&stream, 5, &mut [&mut a, &mut b])
            .expect("a take at 5");
        let Take::Copy { slot, .. } = take else {
            panic!("{take:?}");
        };
        c.slots[slot].wait_done().expect("take finished");
        assert!(!c.slots[slot].has_done());
        a.copy_from_host(&stream, &[3.0; 4]).expect("a");
        c.cut(5, 6).expect("a cut to 5");
        c.apply(&stream, &mut [&mut a, &mut b])
            .expect("a restore of the copied slot");
        assert!(
            c.slots[slot].has_done(),
            "restore must record the slot's done event before returning"
        );
        assert_eq!(a.to_host_vec(&stream).expect("a"), [0.0; 4]);
    }

    /// A group's take store by store: open, one copy a store, seal leaves
    /// the slot holding the mark, and a restore of it gives the stores the
    /// copied bits; a seal with a store not copied is refused by name and
    /// leaves no point; an abandon gives back its own point alone — on an
    /// empty ledger the ledger is empty again, every earlier point stands.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_open_copy_seal_and_abandon() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut c = Checkpoints::sequence(&ctx, vec![4, 3], 512, 512).expect("checkpoints");
        let mut a = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let mut b = DeviceBuffer::from_host(&stream, &[2.0f32; 3]).expect("a store");
        let p = c
            .open_take(&stream, 9, &mut [&mut a, &mut b])
            .expect("an open take at 9")
            .expect("a copy at 9");
        assert_eq!(p.at(), 9);
        c.abandon(&stream, p).expect("an abandon");
        assert!(c.positions().is_empty(), "{:?}", c.positions());
        let mut p = c
            .open_take(&stream, 5, &mut [&mut a, &mut b])
            .expect("an open take at 5")
            .expect("a copy at 5");
        let slot = p.slot;
        c.copy(&stream, &mut p, 0, &a).expect("store 0's copy");
        let again = c.copy(&stream, &mut p, 0, &a).expect_err("store 0 twice");
        assert!(again.to_string().contains("copied already"), "{again}");
        c.copy(&stream, &mut p, 1, &b).expect("store 1's copy");
        a.copy_from_host(&stream, &[7.0; 4]).expect("a");
        c.seal(&stream, p).expect("a seal");
        assert_eq!(c.slots[slot].holds, Some(5));
        assert_eq!(c.positions(), vec![5]);
        let mut p = c
            .open_take(&stream, 9, &mut [&mut a, &mut b])
            .expect("an open take at 9")
            .expect("a copy at 9");
        c.copy(&stream, &mut p, 0, &a).expect("store 0's copy");
        let short = c
            .seal(&stream, p)
            .expect_err("a seal with store 1 not copied");
        assert!(
            short
                .to_string()
                .contains("the take at 9 sealed with store 1 not copied"),
            "{short}"
        );
        assert_eq!(c.positions(), vec![5]);
        let p = c
            .open_take(&stream, 9, &mut [&mut a, &mut b])
            .expect("an open take at 9")
            .expect("a copy at 9");
        c.abandon(&stream, p).expect("an abandon");
        assert_eq!(c.positions(), vec![5]);
        c.cut(5, 9).expect("a cut to 5");
        c.apply(&stream, &mut [&mut a, &mut b])
            .expect("a restore of the sealed take");
        assert_eq!(a.to_host_vec(&stream).expect("a"), [1.0; 4]);
        assert_eq!(b.to_host_vec(&stream).expect("b"), [2.0; 3]);
    }

    /// Inkling 2's window rows as a point copies them: 40 ring visits' K and V planes (80) of 8
    /// key heads of 128 values, 1,536 rows over a 1,024-key window, keep the 1,023 keys below the
    /// point, 167,608,320 B [derived: 80 × 8 × 1,023 × 128 × 2], the figure Metal's point of the
    /// Mini holds beside its conv rings (171,442,176 B less 3,833,856). The copies are one a run
    /// of `window_keep_runs`: the prefix mark 1,850 wraps the ring, rows 827..1,536 then 0..314,
    /// the second after the first in the host's rows (position order); a point whose keys do not
    /// wrap is one copy. Each copy is 8 head rows of the run's width, the card's rows 1,536 apart
    /// and the host's 1,023. Mutants: `window` rows kept, the runs' host rows not stacked (the
    /// second at row 0), a pitch of the ring's rows on the host.
    #[test]
    fn a_window_point_is_the_keys_below_it_in_one_copy_a_run() {
        let w = RingWindow {
            planes: 80,
            n_kv: 8,
            head: 128,
            rows: 1536,
            window: 1024,
        };
        assert_eq!((w.keep(), w.plane_len()), (1023, 8 * 1023 * 128));
        assert_eq!(w.bytes(), 167_608_320);
        assert_eq!(w.store_len(), 8 * 1536 * 128);
        let row = 128 * 2;
        let shape = |rows: usize| Pitched {
            width: rows * row,
            rows: 8,
            dev_pitch: 1536 * row,
            host_pitch: 1023 * row,
        };
        assert_eq!(
            w.copies(1850),
            [(827 * row, 0, shape(709)), (0, 709 * row, shape(314))]
        );
        assert_eq!(w.copies(1023), [(0, 0, shape(1023))]);
        // Every point's copies move exactly the keep rows, onto disjoint host rows.
        for at in [0u32, 1, 1022, 1023, 1024, 1535, 1536, 1537, 4119, 5747] {
            let copies = w.copies(at);
            let rows: usize = copies.iter().map(|c| c.2.width / row).sum();
            assert_eq!(rows, 1023, "at {at}");
            assert_eq!(copies[0].1, 0, "at {at}");
            if let [a, b] = copies[..] {
                assert_eq!(b.1, a.2.width, "at {at}: the host rows stack");
            }
        }
        for bad in [
            RingWindow { window: 1, ..w },
            RingWindow { window: 1537, ..w },
            RingWindow { planes: 0, ..w },
            RingWindow { n_kv: 0, ..w },
            RingWindow { head: 0, ..w },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
        assert!(w.check().is_ok());
    }

    /// A point of window rows gives back the rows a later write took, and only those: a ring of
    /// 12 rows over a window of 8 keys (7 kept) with two heads of 4 values and two ring visits
    /// (four planes), written to the point, copied, written on 30 positions (the ring wraps
    /// twice and every row holds a later position), cut back and restored: the rows of the 7
    /// positions below the point hold those positions again, in every plane and head, wrapped
    /// or not, and every other row holds what the later writes left, as does the conv store.
    /// Points at 5 (keys below 0 and so fewer than a window of positions), 12, 20, 26 (wrapped)
    /// and 35. A restore of a point taken without its planes ([`Checkpoints::take`]) and a take
    /// with the wrong planes are refused by name. Mutants, each red on the box (2026-12-06, at 5,
    /// plane 0): the copy of the first run only (a wrapped point restores some of its rows),
    /// host rows not stacked (the second run lands on the first's), a restore that writes
    /// nothing.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_window_point_restores_the_rows_a_later_write_took() {
        const ROWS: usize = 12;
        const HEAD: usize = 4;
        const HEADS: usize = 2;
        const PLANES: usize = 4;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let win = RingWindow {
            planes: PLANES,
            n_kv: HEADS,
            head: HEAD,
            rows: ROWS,
            window: 8,
        };
        // The value a write of position `p` leaves in plane `i`, head `h`, value `e`.
        let tag = |i: usize, h: usize, p: usize, e: usize| (p * 64 + i * 16 + h * 4 + e) as u16;
        // The planes after positions `0..upto` were written, position `p` at row `p mod ROWS`.
        let written = |upto: usize| -> Vec<Vec<u16>> {
            (0..PLANES)
                .map(|i| {
                    let mut v = vec![0u16; HEADS * ROWS * HEAD];
                    for p in 0..upto {
                        for h in 0..HEADS {
                            for e in 0..HEAD {
                                v[(h * ROWS + p % ROWS) * HEAD + e] = tag(i, h, p, e);
                            }
                        }
                    }
                    v
                })
                .collect()
        };
        for at in [5usize, 12, 20, 26, 35] {
            let mut c = Checkpoints::sequence_windowed(&ctx, vec![3], win, 512, 0)
                .expect("checkpoints with a window");
            assert_eq!(c.bytes(), 3 * 4 + 4 * 2 * 7 * 4 * 2, "a point's bytes");
            let before = written(at);
            let later = written(at + 30);
            let mut planes: Vec<DeviceBuffer<u16>> = before
                .iter()
                .map(|v| DeviceBuffer::from_host(&stream, v).expect("a plane"))
                .collect();
            let mut conv = DeviceBuffer::from_host(&stream, &[1.0f32, 2.0, 3.0]).expect("a conv");
            let at32 = u32::try_from(at).expect("a position");
            let take = {
                let mut lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.take_with(&stream, at32, &mut [&mut conv], &mut lent)
                    .expect("a take with its planes")
            };
            assert!(matches!(take, Take::Copy { .. }), "{take:?}");
            assert_eq!((c.deferred(), c.in_flight()), (Some(at32), None), "at {at}");
            {
                let lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.kick(&lent).expect("the rows go to the lane");
            }
            assert_eq!((c.deferred(), c.in_flight()), (None, Some(at32)), "at {at}");
            // The body's fence before a launch that writes past the ring's slack: the rows
            // are on the lane until it lands them.
            c.fence(at32 + 30)
                .expect("the copy lands before the later writes");
            assert_eq!(c.in_flight(), None, "at {at}");
            for (p, v) in planes.iter_mut().zip(&later) {
                p.copy_from_host(&stream, v).expect("later writes");
            }
            conv.copy_from_host(&stream, &[9.0, 9.0, 9.0])
                .expect("conv");
            c.cut(at32, at32 + 30).expect("a cut to the point");
            {
                let mut lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.apply_with(&stream, &mut [&mut conv], &mut lent)
                    .expect("a restore with its planes");
            }
            assert_eq!(conv.to_host_vec(&stream).expect("conv"), [1.0, 2.0, 3.0]);
            // The rows of the 7 positions below the point, as they were at the point.
            let kept: Vec<usize> = (0..7).map(|k| (at + 12 * 4 - 7 + k) % ROWS).collect();
            for (i, plane) in planes.iter().enumerate() {
                let got = plane.to_host_vec(&stream).expect("a plane");
                let mut want = later[i].clone();
                for h in 0..HEADS {
                    for &r in &kept {
                        let at_ = (h * ROWS + r) * HEAD;
                        want[at_..at_ + HEAD].copy_from_slice(&before[i][at_..at_ + HEAD]);
                    }
                }
                assert_eq!(got, want, "at {at}, plane {i}");
            }
        }
        // A point of planes is not a point of stores alone, in either direction.
        let mut c =
            Checkpoints::sequence_windowed(&ctx, vec![3], win, 512, 0).expect("checkpoints");
        let mut conv = DeviceBuffer::from_host(&stream, &[1.0f32; 3]).expect("a conv");
        let plain = c
            .take(&stream, 9, &mut [&mut conv])
            .expect_err("a take with no planes");
        assert!(plain.to_string().contains("0 window planes"), "{plain}");
        let mut one = DeviceBuffer::<u16>::zeroed(&stream, HEADS * ROWS * HEAD).expect("a plane");
        let few = c
            .take_with(&stream, 9, &mut [&mut conv], &mut [&mut one])
            .expect_err("a take with one plane of four");
        assert!(few.to_string().contains("1 window planes"), "{few}");
        let mut dst = [0.0f32; 3];
        let read = c
            .read_point(9, &mut dst)
            .expect_err("a read of a point of planes as stores");
        assert!(read.to_string().contains("hold window rows"), "{read}");
        assert!(c.adopt(9, &[0.0; 3]).is_err());
    }

    /// A window take returns while its rows drain, and a write that would take them waits for
    /// the copy: the lane stream is held shut, a point of 2 planes is taken at 20 over a ring of
    /// 12 rows and a window of 8 keys (the reach 5, [`runtime::stores::ring_cut_reach`]) and the
    /// call returns with the copy in flight (the hold opens 1.5 s later, from another thread,
    /// so a take that waited would return after it); a fence at the reach leaves the copy
    /// running and the slot unlanded, a fence one past it waits for the hold, lands the slot at
    /// its position, and only then are the later writes made, so the restore gives the rows the
    /// point was taken with. Mutants, each red on the box: a take that synchronizes the lane
    /// (it returns after the hold opens), a fence that lands at the reach itself (the same), a
    /// fence that never lands or never waits (the restore reads the later rows).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_window_take_returns_while_its_rows_drain() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;
        const ROWS: usize = 12;
        const HEAD: usize = 4;
        const HEADS: usize = 2;
        const AT: usize = 20;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let win = RingWindow {
            planes: 2,
            n_kv: HEADS,
            head: HEAD,
            rows: ROWS,
            window: 8,
        };
        let tag = |i: usize, h: usize, p: usize, e: usize| (p * 64 + i * 16 + h * 4 + e) as u16;
        let written = |upto: usize| -> Vec<Vec<u16>> {
            (0..2)
                .map(|i| {
                    let mut v = vec![0u16; HEADS * ROWS * HEAD];
                    for p in 0..upto {
                        for h in 0..HEADS {
                            for e in 0..HEAD {
                                v[(h * ROWS + p % ROWS) * HEAD + e] = tag(i, h, p, e);
                            }
                        }
                    }
                    v
                })
                .collect()
        };
        let (before, later) = (written(AT), written(AT + 30));
        let mut c =
            Checkpoints::sequence_windowed(&ctx, vec![3], win, 512, 0).expect("checkpoints");
        let mut planes: Vec<DeviceBuffer<u16>> = before
            .iter()
            .map(|v| DeviceBuffer::from_host(&stream, v).expect("a plane"))
            .collect();
        let mut conv = DeviceBuffer::from_host(&stream, &[1.0f32, 2.0, 3.0]).expect("a conv");
        stream.synchronize().expect("the planes are in");
        let lane = Arc::clone(c.lane.as_ref().expect("a lane with a window"));
        let hold = hold::Hold::on(&lane).expect("a held lane");
        let opened = AtomicBool::new(false);
        let at = AT as u32;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(1_500));
                opened.store(true, Ordering::Release);
                hold.open();
            });
            let take = {
                let mut lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.take_with(&stream, at, &mut [&mut conv], &mut lent)
                    .expect("a take with its planes")
            };
            assert!(matches!(take, Take::Copy { .. }), "{take:?}");
            assert!(
                !opened.load(Ordering::Acquire),
                "the take returned only after the lane ran: it waited for its rows"
            );
            assert_eq!(
                (c.deferred(), c.in_flight(), c.lane_stats().takes),
                (Some(at), None, 0),
                "a take enqueues nothing on the lane"
            );
            {
                let lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.kick(&lent).expect("the rows go to the lane");
            }
            assert!(
                !opened.load(Ordering::Acquire),
                "the kick returned only after the lane ran: it waited for its rows"
            );
            assert_eq!((c.deferred(), c.in_flight()), (None, Some(at)));
            assert!(c.slots.iter().all(|s| s.holds.is_none()), "unlanded");
            // The pass at the point appends rows up to the reach and no further.
            c.fence(at + 5).expect("a fence at the reach");
            assert!(
                !opened.load(Ordering::Acquire) && c.in_flight() == Some(at),
                "a write that reaches no kept row waited for the copy"
            );
            c.fence(at + 6).expect("a fence past the reach");
            assert!(
                opened.load(Ordering::Acquire),
                "a write that takes a kept row did not wait for the copy"
            );
            assert_eq!(c.in_flight(), None);
            assert!(
                c.slots.iter().any(|s| s.holds == Some(at)),
                "the slot holds its position once landed"
            );
        });
        assert_eq!(
            c.lane_stats(),
            LaneStats {
                takes: 1,
                waited: 1
            }
        );
        for (p, v) in planes.iter_mut().zip(&later) {
            p.copy_from_host(&stream, v).expect("later writes");
        }
        c.cut(at, at + 30).expect("a cut to the point");
        {
            let mut lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
            c.apply_with(&stream, &mut [&mut conv], &mut lent)
                .expect("a restore with its planes");
        }
        let kept: Vec<usize> = (0..7).map(|k| (AT + 12 * 4 - 7 + k) % ROWS).collect();
        for (i, plane) in planes.iter().enumerate() {
            let got = plane.to_host_vec(&stream).expect("a plane");
            let mut want = later[i].clone();
            for h in 0..HEADS {
                for &r in &kept {
                    let at_ = (h * ROWS + r) * HEAD;
                    want[at_..at_ + HEAD].copy_from_slice(&before[i][at_..at_ + HEAD]);
                }
            }
            assert_eq!(got, want, "plane {i}");
        }
    }

    /// The lane's copy follows the engine stream's pending work: the engine stream is held shut,
    /// plane 0 is zeroed behind the hold, and a point taken then returns with its copy in flight
    /// (the hold opens 1.5 s later, from another thread). Once the hold has opened and the copy
    /// landed, the restore gives plane 0's kept rows as zeros, what the stream's last work left,
    /// and plane 1's as it stood. Mutant, red on the box: a lane that does not wait for the
    /// engine stream's event copies the rows the zeroing had not yet reached (plane 0 restores
    /// its old rows).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_window_take_follows_the_engine_streams_pending_work() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;
        const ROWS: usize = 12;
        const HEAD: usize = 4;
        const HEADS: usize = 2;
        const AT: usize = 20;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let win = RingWindow {
            planes: 2,
            n_kv: HEADS,
            head: HEAD,
            rows: ROWS,
            window: 8,
        };
        let tag = |i: usize, h: usize, p: usize, e: usize| (1 + p * 64 + i * 16 + h * 4 + e) as u16;
        let written = |upto: usize| -> Vec<Vec<u16>> {
            (0..2)
                .map(|i| {
                    let mut v = vec![0u16; HEADS * ROWS * HEAD];
                    for p in 0..upto {
                        for h in 0..HEADS {
                            for e in 0..HEAD {
                                v[(h * ROWS + p % ROWS) * HEAD + e] = tag(i, h, p, e);
                            }
                        }
                    }
                    v
                })
                .collect()
        };
        let (before, later) = (written(AT), written(AT + 30));
        let mut c =
            Checkpoints::sequence_windowed(&ctx, vec![3], win, 512, 0).expect("checkpoints");
        let mut planes: Vec<DeviceBuffer<u16>> = before
            .iter()
            .map(|v| DeviceBuffer::from_host(&stream, v).expect("a plane"))
            .collect();
        let mut conv = DeviceBuffer::from_host(&stream, &[1.0f32, 2.0, 3.0]).expect("a conv");
        stream.synchronize().expect("the planes are in");
        let hold = hold::Hold::on(&stream).expect("a held engine stream");
        planes[0]
            .zero_raw(&stream)
            .expect("a zeroing behind the hold");
        let opened = AtomicBool::new(false);
        let at = AT as u32;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(1_500));
                opened.store(true, Ordering::Release);
                hold.open();
            });
            let take = {
                let mut lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.take_with(&stream, at, &mut [&mut conv], &mut lent)
                    .expect("a take with its planes")
            };
            assert!(matches!(take, Take::Copy { .. }), "{take:?}");
            assert!(
                !opened.load(Ordering::Acquire),
                "the take returned only after the engine stream ran: it waited for its rows"
            );
            assert_eq!(c.deferred(), Some(at));
            {
                let lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
                c.kick(&lent).expect("the rows go to the lane");
            }
            assert!(
                !opened.load(Ordering::Acquire),
                "the kick returned only after the engine stream ran: it waited for its rows"
            );
            assert_eq!(c.in_flight(), Some(at));
            c.fence(at + 6).expect("a fence past the reach");
            assert!(opened.load(Ordering::Acquire), "the fence did not wait");
        });
        for (p, v) in planes.iter_mut().zip(&later) {
            p.copy_from_host(&stream, v).expect("later writes");
        }
        c.cut(at, at + 30).expect("a cut to the point");
        {
            let mut lent: Vec<&mut DeviceBuffer<u16>> = planes.iter_mut().collect();
            c.apply_with(&stream, &mut [&mut conv], &mut lent)
                .expect("a restore with its planes");
        }
        let kept: Vec<usize> = (0..7).map(|k| (AT + 12 * 4 - 7 + k) % ROWS).collect();
        for (i, plane) in planes.iter().enumerate() {
            let got = plane.to_host_vec(&stream).expect("a plane");
            let mut want = later[i].clone();
            for h in 0..HEADS {
                for &r in &kept {
                    let at_ = (h * ROWS + r) * HEAD;
                    if i == 0 {
                        want[at_..at_ + HEAD].fill(0);
                    } else {
                        want[at_..at_ + HEAD].copy_from_slice(&before[i][at_..at_ + HEAD]);
                    }
                }
            }
            assert_eq!(got, want, "plane {i}");
        }
    }
}
