//! Adaptive expert residency, the machine: which routed experts of each layer
//! sit in the stage card's stacks, moved between passes by the residency rule
//! ([`runtime::swaprule`]) without a recapture.
//!
//! A captured chain reads the stage card's copy of the slot map at replay
//! (the handoff's `map[row_off + id]`) and addresses an expert's weights by
//! its slot in one flat stack a layer, so moving an expert on or off the card
//! is two things: its bytes into a free slot of each stack, and two words of
//! the card's copy. The machine owns the ordering of both.
//!
//! **Slots.** A layer's card slots are its load's `n_l`, the map's capacity
//! ([`SlotMap::capacity`]). At [`SwapMachine::new`] the seed's last `spares`
//! slots are freed (their experts go to the host), so `n_l − spares` are live
//! and each layer has `spares` free slots; the first `pinned` seed experts
//! are never a victim. A slot is in one state of its layer's [`SlotLedger`]:
//! `Live(e)`, `Spare`, `Filling` — being written for a flip made at an
//! earlier boundary — `Reserved(e)`, being written by a reset or a call's
//! return, or `Withdrawn`, a tail slot a release took off the machine
//! ([`SwapMachine::release_tail`]): nothing fills it until
//! [`SwapMachine::restore_tail`] gives it back. No map
//! entry names a `Filling`, `Reserved` or `Withdrawn` slot, so no kernel
//! reads it and neither device view shows it.
//!
//! **The tier.** A map may hold tier card entries (a two-card placement).
//! They are no part of the machine: never a victim, never admitted, never a
//! card slot. The rule sees the stage card's set alone and holds each tier
//! expert away ([`SwapRule::new_placed`]); the tier's stacks and its copy of
//! the map are never written.
//!
//! **Flips.** A flip made at boundary `b` admits an expert into a spare slot
//! while its victim stays live; both change at boundary `b + delay`. At `b`
//! the machine sends its copy lane ([`super::lane`]) the flip's job, then
//! enqueues on its copy stream, behind the event of boundary `b` (the slot's
//! last reader has run), a wait for the lane's word, per part the copy from
//! the staging ring into the slot's place in its stack and the source's
//! convert step ([`SwapSource::convert`]), a word back to the lane, and the
//! flip's event; a lane thread prepares the victim for the host
//! ([`SwapSource::prepare_victim`]), then copies the source bytes into the
//! ring, gated to the staging window ([`SwapMachine::window`]), which a step
//! service closes only while it computes a layer's host experts. When the
//! flip lands, the admitted expert is in one tier: the source frees what the
//! host held of it ([`SwapSource::release_host`]).
//!
//! **Boundaries.** [`SwapMachine::boundary`] runs before each pass's launch,
//! in this order: the jobs of the flips live here are made due, and the host
//! waits until the lane has published each (its victim prepared,
//! its bytes in the ring, or its failure recorded); a staging failure is
//! refused by name there, before anything changes, and a victim the host
//! does not serve from resident pages goes to it all the same (**Host
//! residency**). Then the engine stream waits for those
//! flips' copies; the changed words of the card's copy are written on the
//! engine stream; the host [`SlotMap`] takes the same change; this boundary's
//! event is recorded; then the rule plans and the new flips' copies are
//! issued. A flip lands at `b + delay` whatever its copy's progress: a late
//! copy makes the engine stream wait, and the boundary never moves, so the
//! same history of passes gives the same map at every pass. A boundary may be
//! made ahead of its pass ([`SwapMachine::boundary_ahead`]) — once the pass
//! before it is served and ended, before that pass's readback — and the next
//! launch takes it ([`SwapMachine::take_ahead`]): the same boundary, its
//! engine stream work in the same place between the two passes, its host
//! time under the pass before it.
//!
//! **No wait without a bound.** A flip landing at a boundary makes its job
//! due: the lane stages a due job whatever the window says. The host's wait
//! for it cannot close a cycle: it ends before this boundary enqueues
//! anything on the engine stream; staging a due job waits on two things:
//! the lane's receive lock, which a thread holds only for an earlier job —
//! due as well — through that job's preparation, these same two waits and,
//! for a job the window opened, its copy into the ring; and its ring slot's
//! previous copy, which waits on a boundary event recorded at or before the
//! boundary that issued the job, and the engine stream reaches
//! that event having waited only on copies that landed earlier — each of
//! which the host waited for at its own landing — and on the host words of
//! passes this thread served before this boundary: a boundary runs after the
//! last launched pass's host service has returned, after that pass's
//! readback or ahead of it. Every host wait the machine
//! makes — for a landing job, for a ring slot's last copy, for the copy
//! stream at a reset or a drop — ends by [`MachineCfg::deadline`] with a
//! named error; only a job not yet due waits for the window, and with it its
//! copy and any context synchronize or card free behind that copy: the
//! machine's owner drops it before it frees anything
//! ([`crate::host::HostTier::stop_swap`]), and the drop releases every such
//! copy. A panic on a lane thread is a staging failure of its job,
//! published like any other. A job's preparation waits on nothing of the
//! chain's: the victim's fill reads on the lane's own thread
//! ([`SwapSource::prepare_victim`]) and takes beside the chain only the
//! tier's books lock, which a claim, a pin, a release or a publish holds for
//! a few stores with no wait inside it — never the pool's dispatch mutex,
//! which the chain's host compute holds while it waits for its workers. A
//! lane read of an admitted expert's bytes is open only inside its job's
//! staging, which the host waits for before the flip lands, so the landing's
//! release of the promoted expert's host copy
//! ([`SwapSource::release_host`], on the machine's thread) finds none open.
//!
//! **No cycle through the card.** The copy stream's wait for a staging word
//! is a stream memory op, an order the driver's scheduler does not see: a
//! driver may run every stream of the context on one hardware queue (WDDM
//! under WSL2, or `CUDA_DEVICE_MAX_CONNECTIONS=1`), and then everything
//! enqueued on any stream after that wait — the engine stream's next launch,
//! its readback — waits for the word too. So the lane raises every word
//! without waiting on anything the card runs after it. A job stages
//! once its ring slot's previous copy has drained, which sits ahead of its
//! wait on the copy stream, and once it is open: the window open, the job
//! due, or a flush. Due and flush are raised by host waits that need nothing
//! of the card ([`SwapMachine::boundary`], [`SwapMachine::begin_call`], a
//! reset's drain); the window is closed only from a step service's go
//! landing to its signal, or its failure (`host::step`'s `Closed`), while
//! host code runs that waits on nothing of the card, and a prompt's batch
//! walk never closes it. The tier's books lock, the one lock beside the
//! chain's a preparation takes, is held by threads that wait on nothing
//! inside it, the card included. Each word is therefore raised in bounded
//! time whatever the card does after it, and one hardware queue only
//! serializes the streams; it cannot close a cycle.
//!
//! **Broken.** An error after a call's first change — a boundary's first
//! engine stream wait, `end_pass`'s first fold into the rule, a reset's first
//! cancel — leaves the device table, the host map, the ledger and the rule
//! out of step, and so does a staging failure: the machine then refuses every
//! later call by name. An error before the first change leaves it as it was.
//!
//! **Host residency.** Whether the host serves an expert the card gives up
//! from resident pages has one owner, `host_serves`, which every site that
//! sends an expert to the host asks: a boundary's landing victims, a call's
//! picked victims and the experts its end sends back, the spare slots'
//! experts at [`SwapMachine::new`] and the admitted experts a reset sends
//! back. A host set the load populated and did not lock can lose a page to
//! the page cache after the load or after a lane thread's prepare: the
//! owner then reads the expert's pages in again on the machine's thread
//! ([`SwapSource::prepare_victim`]), a page fault's cost paid once and
//! counted ([`PassReport::rereads`]). An expert still not resident after it
//! — one the host set does not hold, or whose pages the page cache let go
//! again in between — the host would serve from the file, a page fault a
//! step: the owner counts it and names it ([`Unresident`]; a boundary's
//! [`PassReport::unresident`], a call's [`CallReport::unresident`]), and its
//! site decides by one rule: a refusal before any move skips, one after a
//! landed copy proceeds. A call's pick, whose copies have not started, is
//! refused by name ([`GpuError::Unresident`]), the machine unchanged, and
//! its caller goes on with nothing admitted
//! ([`crate::host::HostTier::call_pick`]). Every other site sends the expert
//! on (`send_on`): a boundary's landing victim, whose admit's copy has
//! landed, a spare slot's at the load, one a reset or a call's end sends
//! back; the host serves it from the file's mapping, the same bytes a page
//! fault at a time, and the machine follows it from boundary to boundary
//! until it is resident again or off the host, counting the passes served so
//! ([`PassReport::faulting`]): a sustained page pressure shows in the
//! records, not as a quiet slowdown.
//!
//! **Counting.** The ids a pass routes are noted per (layer, row) into a
//! [`Tally`] and folded into the rule at [`SwapMachine::end_pass`] for the
//! pass's kept rows only, so a rejected row leaves no trace.
//!
//! **Calls.** A prompt call is one pass whose map moves inside it: between
//! [`SwapMachine::begin_call`] and [`SwapMachine::end_call`] the rule makes
//! no plan and every boundary, end of pass and reset is refused, and each
//! [`SwapMachine::call_pick`] moves one layer's pool — its live, unpinned
//! residents outside the rule's flips in flight — toward the hottest experts
//! of the counts it is given ([`SwapRule::call_pick`]), all at once: the
//! admitted experts' jobs go to the lane, which stages them whatever the
//! window says for the call, on all its threads; the copy stream waits for
//! the layer's reader event (the last engine stream read of the layer's slots,
//! [`SwapMachine::call_reader`], or the call's start) and copies them in; the
//! layer's landed event follows; then the host map, the rule and the card's
//! copy of the layer's words change, the victims to the host (which serves
//! them from resident pages from this pick on) and each admitted expert to
//! its victim's slot, `Landing` in the ledger. No engine stream kernel may
//! read a landing slot before the engine stream waits for the layer's landed
//! event ([`SwapMachine::call_landed`]); the layer's next reader event makes
//! that wait itself and turns its landing slots `Live`, and a pick of a layer
//! whose last pick no reader has waited for is refused by name. The call
//! ends with every landing slot waited for and live, and either keeps its
//! placement for the passes after it or returns each layer to the set it
//! started with. A pick's landed event follows its copies whether or not
//! the lane staged their bytes (a failed job publishes its word all the
//! same), so a slot whose parts never all staged may be read by the call's
//! compute: the call's next pick refuses a staging failure by name, and its
//! end waits on the host within the deadline until the lane has finished
//! every job and refuses one too, so no call that read such a slot ends
//! standing, kept or not.
//!
//! **Returns.** A call not kept may return a layer before its end, once the
//! call has read the layer for the last time and its host service has run
//! ([`SwapMachine::return_layer`]): the admitted experts go to the host and
//! their slots are `Reserved` for the experts the call sent away, whose
//! copies wait on the copy stream for the layer's reader event and join one
//! queue the walk pumps while it waits for a later layer's front
//! ([`SwapMachine::return_pump`]), never more than [`RETURN_AHEAD`] jobs
//! ahead of the lane, so a later pick's copies queue behind no more than
//! that. Nothing reads the layer again in the call (a pick or a reader of it
//! is refused by name). The end issues what is left, waits on the host
//! within the deadline until the lane has staged every job — a staging
//! failure is refused before any slot goes live — and the engine stream
//! waits for each layer's return-landed event before the words v → s: the
//! end state of a return made whole at the end, slot for slot.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ::model::placement::elastic::{planes_slots, seed_tail};
use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, sys};
use runtime::swaprule::{CountRows, Flip, KeptRows, Shape, SwapParams, SwapRule};

use super::lane::{
    self, Job, Lane, LaneStats, NO_FLIP_LANDING, WORD_STRIDE, dispatch, ring_ticket,
};
use super::nvtier::DirectScratch;
use super::page_hint;
use super::slots::{HOST, Slot, SlotMap};
use super::xstream::{LandBatch, LandRows, land_batch_size};
use super::{Drain, drain_within, poll_drained};
use crate::GpuError;
use crate::graph::{mem_batch, op_write};
use crate::tensor::DeviceTensor;

// The ring's size and the shared state keep their paths here, where
// `wide38`'s queue floor and the engine watchdog name them.
pub use super::lane::RING_SLOTS;
pub(crate) use super::lane::Shared;

/// The residency lever: `off`, or the rule under a named parameter set
/// ([`RuleSet`]) with `P` pinned seed experts a layer and `S` spare slots a
/// layer (`mid-p<P>-s<S>`, `quick-p<P>-s<S>`, `eager-p<P>-s<S>`).
/// The values a binary takes are the lever registry's, read at `main`
/// (`bloomery_levers::Levers::residency`); `bloomery_levers::residency_word`
/// is their grammar.
pub use bloomery_levers::RESIDENCY;
pub use bloomery_levers::RuleSet;

/// What [`RESIDENCY`] asks a load for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// The load's slot map for the model's life: no machine.
    Off,
    /// The rule under `set`'s parameters, `pinned` seed experts a layer never
    /// a victim, `spares` free slots a layer.
    Mid {
        set: RuleSet,
        pinned: usize,
        spares: usize,
    },
}

impl Residency {
    /// The rule under [`RuleSet::Mid`], every family's set: what a caller that builds the value
    /// itself names, so a set or a field added to the word changes no such caller.
    #[must_use]
    pub const fn mid(pinned: usize, spares: usize) -> Residency {
        Residency::Mid {
            set: RuleSet::Mid,
            pinned,
            spares,
        }
    }

    /// The word of [`RESIDENCY`] that asks for this value ([`Residency::parse`]'s inverse).
    #[must_use]
    pub fn word(self) -> String {
        match self {
            Residency::Off => "off".to_owned(),
            Residency::Mid {
                set,
                pinned,
                spares,
            } => set.word(pinned, spares),
        }
    }

    /// `v` as a value of [`RESIDENCY`], in the lever's grammar
    /// ([`bloomery_levers::residency_word`]: `off`, or a set's name and
    /// `-p<P>-s<S>`, `S` at least 1), for a load that hosts every churn pool it runs. Anything
    /// else is refused by name, a word that asks for its pool unhosted
    /// ([`bloomery_levers::UNHOSTED_SUFFIX`]) included: a load that carries
    /// one reads it with [`Residency::parse_asking`].
    pub fn parse(v: &str) -> Result<Residency, GpuError> {
        if let Some(bloomery_levers::ResidencyWord::Mid { unhosted: true, .. }) =
            bloomery_levers::residency_word(v)
        {
            return Err(GpuError::shape(
                "Residency::parse",
                bloomery_levers::unhosted_refusal(v),
            ));
        }
        Residency::parse_asking(v)
    }

    /// [`Residency::parse`] for a load that carries an unhosted pool: the
    /// word's [`bloomery_levers::UNHOSTED_SUFFIX`], which asks for it, is
    /// taken and read again by the load's own rule
    /// (`bloomery_levers::room_for`).
    pub fn parse_asking(v: &str) -> Result<Residency, GpuError> {
        match bloomery_levers::residency_word(v) {
            Some(bloomery_levers::ResidencyWord::Off) => Ok(Residency::Off),
            Some(bloomery_levers::ResidencyWord::Mid {
                set,
                pinned,
                spares,
                ..
            }) => Ok(Residency::Mid {
                set,
                pinned,
                spares,
            }),
            None => Err(GpuError::shape(
                "Residency::parse",
                format!(
                    "{RESIDENCY}={v:?}: it takes off, mid-p<P>-s<S>, quick-p<P>-s<S> or \
                     eager-p<P>-s<S> (S at least 1)"
                ),
            )),
        }
    }

    /// The rule's parameters at the model's live delay `delay` (passes from
    /// the boundary that makes a flip to the one it lands at; [`eager`] lands
    /// a pass later whatever it is), and the pinned count; `None` for `off`.
    #[must_use]
    pub fn params(self, delay: u64) -> Option<(SwapParams, usize)> {
        match self {
            Residency::Off => None,
            Residency::Mid {
                set,
                pinned,
                spares,
            } => {
                let of = match set {
                    RuleSet::Mid => SwapParams::mid(delay),
                    RuleSet::Quick => quick(delay),
                    RuleSet::Eager => eager(delay),
                };
                Some((SwapParams { spares, ..of }, pinned))
            }
        }
    }
}

/// [`RuleSet::Quick`]'s parameters: a plan at every kept row, up to 24 flips a plan, an admitted
/// count that clears its victim's by 1 after one miss, counts that halve in 34 plans. For a family
/// whose expert is small beside a pass and whose text changes experts quickly (Mistral 5 Nano: 512
/// experts a layer, half of them on the card, a flip 3.3 MB).
/// [derived] Its own routes over three texts, 1,200 ids each, replayed over its shipped slots in
/// drafted windows of three rows: the host's experts a window fall from 57, 50 and 71 under
/// `mid-p0-s1` to 28, 23 and 45, for 7 to 11 flips a window in place of 3 to 4. A cap of 8 leaves
/// 42, 33 and 60 (a text's first windows ask for more), 48 with four spares 25, 20 and 42 for
/// twice the longest burst; a decay of 0.95 to 0.995 reads the same.
fn quick(delay: u64) -> SwapParams {
    SwapParams {
        every: 1,
        cap: 24,
        margin: 1.0,
        min_count: 1.0,
        decay: 0.98,
        ..SwapParams::mid(delay)
    }
}

/// [`RuleSet::Eager`]'s parameters: a plan at every pass, landing at the next one, up to 48 flips a
/// plan, an admitted count of 2 that clears its victim's by 1.5, counts that halve in 17 plans, taken
/// from every row a pass ran ([`CountRows::Ran`]) and kept when a new sequence begins. For a family
/// whose 48 experts cross the card's link well inside one pass (Qwen3.8-Flash-Next: 512 experts a
/// layer, half of them on the card, a flip 1.74 MB, 3 ms for 48 on a PCIe 5.0 link).
/// [derived] Flash-Next's own routes over three sets of chats, replayed over 12,665 card experts in
/// the windows its draft ran, a turned-down row routed half the time as the text went on and half as
/// another of its rows: 93 to 94 % of the picks on the card for 15 to 21 flips a pass, where
/// `mid-p0-s1` has 87 to 88 % for 7 and `quick-p0-s2` 91 % for 20 to 23. Each part alone, taken back:
/// landing two passes later costs 1.2 to 1.5 points, the kept rows alone 1.6 to 2.1, counts cleared at
/// a new sequence 0.3 to 0.8, a cap of 24 0.4 to 0.6. A margin of 1 to 2 and a decay of 0.94 to 0.98
/// read within 0.2.
/// The flips land a pass later whatever the model's live delay, so a family of larger experts makes
/// fewer of them a plan ([`landing_cap`]): a boundary waits for a staging that is late
/// ([`PassReport::wait_us`]).
fn eager(delay: u64) -> SwapParams {
    SwapParams {
        every: 1,
        cap: 48,
        margin: 1.5,
        min_count: 2.0,
        decay: 0.96,
        rows: CountRows::Ran,
        carry: true,
        ..SwapParams::mid(delay.min(1))
    }
}

/// The bytes a plan's flips may copy where they land at the next boundary: 7 ms of a PCIe 5.0 link
/// at the 28 GB/s one expert's copy reads there, inside a pass of the families whose experts are that
/// large (V4.1 9 to 14 ms). The count is the same on a slower link, where the copies take longer (14 ms
/// at half the rate [derived]) and the engine stream waits at the landing for what is left of them.
const LANDING_BYTES: usize = 200_000_000;

/// The flips of a plan that lands at the next boundary: `cap`, or as many experts of `expert` bytes
/// as [`LANDING_BYTES`] holds where that is fewer, one at least. 48 up to 4.1 MB an expert, 11 at
/// V4.1's 16.85 MB.
/// [derived] V4.1's own chats replayed at 40 and 100 slots a layer under [`RuleSet::Eager`]: a cap of
/// 11 puts 68.2 and 82.4 % of the picks on the card, 48 69.6 and 82.7 %, 5 64.4 and 80.4 %, and
/// `mid-p0-s1` 63.9 and 77.2 %.
fn landing_cap(cap: usize, expert: usize) -> usize {
    cap.min((LANDING_BYTES / expert.max(1)).max(1))
}

/// The lend lever (`BLOOMERY_NODE_LEND`): `1` lets the machine lend the
/// experts homed on a tier to the stage card (`0`: they run where the load
/// put them for the machine's life; unset: the machine lends over a map that
/// holds tier experts and a card copy of every holding tier's places, and
/// does not lend over any other). A lent expert is an ordinary resident the
/// rule may admit and evict; its bytes come from the host's file like any
/// admit's, the tier keeps its own, and an eviction gives the expert back to
/// its tier slot ([`SlotMap::lend`]). A machine asked to lend (`1`) over a
/// map whose tier holds experts and has no card copy of its places
/// ([`SlotMap::tier_places`]) refuses by name. The lever registry parses it
/// (`bloomery_levers::node_lend`); a load hands the machine what it read as
/// [`MachineCfg::lend`].
pub use bloomery_levers::NODE_LEND;

// ----------------------------------------------------------------- source

/// How the lane turns an expert's source bytes into its slot's bytes, as it
/// stages them: the bytes moved and checked, never arithmetic. A slot part is
/// [`Transform::target_len`] of its source's length: the same, but where the
/// source holds both of NVFP4's planes interleaved and the slot one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    /// The slot holds the source bytes as they are.
    Identity,
    /// NVFP4 codes, in the form `Nvfp4From` names, into the card's NVFP4
    /// code plane: each 64-value block's 32 code bytes in GGUF's nibble
    /// order ([`crate::mxfp4`]'s card layout).
    Nvfp4Codes(Nvfp4From),
    /// NVFP4's UE4M3 block scales, in the form `Nvfp4From` names, into the
    /// card's NVFP4 scale plane, each byte checked: one that is no UE4M3
    /// scale is refused by name, as the card's NVFP4 load refuses it
    /// ([`crate::mxfp4::repack`]).
    Ue4m3Scales(Nvfp4From),
    /// A checkpoint folder's MXFP4 rows (`GgmlType::MXFP4_ROWS`, `gguf::Place::Stack`): the
    /// expert's code plane, values `2i` and `2i + 1` in code byte `i`, with its E8M0 scale plane
    /// ([`Piece::with`], a byte a 32 values) into ggml's MXFP4 blocks the card holds: per 32
    /// values the scale byte, then 16 bytes with value `j` the low nibble of byte `j` and value
    /// `j + 16` the high. The slot part is 17 bytes a 16 code bytes.
    Mxfp4Blocks,
}

/// The form an NVFP4 source holds an expert's codes and block scales in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4From {
    /// One plane alone, a checkpoint folder's (`gguf::Place::Stack`): the
    /// codes of 16-value groups in ModelOpt's nibble order
    /// (`qdot::nvfp4_codes_to_blocks` moves them), or the scale bytes as they
    /// are. The slot part is the source's length.
    Plane,
    /// GGUF's NVFP4 blocks (`GgmlType::NVFP4`: four UE4M3 scale bytes, then
    /// 32 code bytes, a 64 values), both planes interleaved: the slot part is
    /// the one plane of them ([`crate::planes::split_plane`]), 32 or 4 bytes
    /// of each 36.
    Blocks,
}

impl Transform {
    /// The bytes of the slot part `src_len` source bytes become; `None` for a
    /// source of no whole NVFP4 blocks under [`Nvfp4From::Blocks`].
    #[must_use]
    pub fn target_len(self, src_len: usize) -> Option<usize> {
        use crate::planes::{Format, Side, plane_len};
        match self {
            Transform::Identity
            | Transform::Nvfp4Codes(Nvfp4From::Plane)
            | Transform::Ue4m3Scales(Nvfp4From::Plane) => Some(src_len),
            Transform::Nvfp4Codes(Nvfp4From::Blocks) => {
                plane_len(Format::Nvfp4, Side::Codes, src_len)
            }
            Transform::Ue4m3Scales(Nvfp4From::Blocks) => {
                plane_len(Format::Nvfp4, Side::Scales, src_len)
            }
            Transform::Mxfp4Blocks => src_len.is_multiple_of(16).then_some(src_len / 16 * 17),
        }
    }

    /// `src`, a part as its source holds it, into `dst`, its slot's bytes.
    /// Refused by name, before `dst` is written: a `dst` that is not
    /// [`Transform::target_len`] of the source, codes of no whole 16-value
    /// groups, a block-scale byte that is no UE4M3 scale (bit 7 set, or
    /// E4M3's NaN 0x7F).
    pub fn apply(self, src: &[u8], dst: &mut [u8]) -> Result<(), GpuError> {
        const WHAT: &str = "Transform::apply";
        if self.target_len(src.len()) != Some(dst.len()) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{self:?}: {} source bytes into a slot part of {}",
                    src.len(),
                    dst.len()
                ),
            ));
        }
        use crate::planes::{Format, Side, split_plane};
        let refuse = |e: String| GpuError::shape(WHAT, format!("{self:?}: {e}"));
        match self {
            Transform::Identity => dst.copy_from_slice(src),
            Transform::Nvfp4Codes(Nvfp4From::Blocks) => {
                split_plane(Format::Nvfp4, Side::Codes, src, dst).map_err(refuse)?;
            }
            Transform::Ue4m3Scales(Nvfp4From::Blocks) => {
                split_plane(Format::Nvfp4, Side::Scales, src, dst).map_err(refuse)?;
            }
            Transform::Nvfp4Codes(Nvfp4From::Plane) => {
                qdot::nvfp4_codes_to_blocks(src, dst).map_err(|e| refuse(e.to_string()))?;
            }
            Transform::Ue4m3Scales(Nvfp4From::Plane) => {
                // Every UE4M3 scale byte is below 0x7F: the max is one pass the
                // compiler vectorizes, the position only for the refusal.
                if src.iter().fold(0u8, |m, &b| m.max(b)) >= 0x7F {
                    let at = src.iter().position(|&b| b >= 0x7F).unwrap_or(0);
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "{self:?}: byte {at} is {:#04x}, no UE4M3 scale (bit 7 set, or E4M3's \
                             NaN)",
                            src[at]
                        ),
                    ));
                }
                dst.copy_from_slice(src);
            }
            Transform::Mxfp4Blocks => {
                return Err(GpuError::shape(
                    WHAT,
                    "Mxfp4Blocks: the code plane alone, without its scale plane (Piece::apply)",
                ));
            }
        }
        Ok(())
    }

    /// [`Transform::apply`] with the second plane `with` a transform reads beside `src`: the
    /// scale plane of [`Transform::Mxfp4Blocks`], a byte a 32 values of `src`'s; empty for every
    /// other transform. Refused by name, before `dst` is written: a `with` of another length, a
    /// scale byte 0xFF (E8M0's NaN, no scale of any value; the made path of the same format
    /// refuses it, `hf::modelopt::mxfp4_append`), and [`Transform::apply`]'s refusals.
    ///
    /// The folder's planes are kept in place and no load pass reads their scale bytes, so this is
    /// where an in-place stack's scales are first in hand. The check is one `memchr` over the
    /// part's scale plane ahead of the block loop that reads it next: 1/16 of the code plane's
    /// bytes, about 98 KB against a 1.5 MB part at Nano's shapes ([derived]: 4096 rows of 768
    /// values, 24 scale bytes and 384 code bytes a row).
    pub fn apply_with(self, src: &[u8], with: &[u8], dst: &mut [u8]) -> Result<(), GpuError> {
        const WHAT: &str = "Transform::apply_with";
        if self != Transform::Mxfp4Blocks {
            if !with.is_empty() {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{self:?} reads no second plane, given {} bytes", with.len()),
                ));
            }
            return self.apply(src, dst);
        }
        if self.target_len(src.len()) != Some(dst.len()) || with.len() * 16 != src.len() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "Mxfp4Blocks: {} code bytes and {} scale bytes into a slot part of {}",
                    src.len(),
                    with.len(),
                    dst.len()
                ),
            ));
        }
        if with.contains(&0xFF) {
            let at = with.iter().position(|&b| b == 0xFF).unwrap_or(0);
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "Mxfp4Blocks: scale byte {at} is 0xff, E8M0's NaN: no scale of its 32 values"
                ),
            ));
        }
        for ((block, codes), &scale) in dst
            .as_chunks_mut::<17>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<16>().0)
            .zip(with)
        {
            block[0] = scale;
            for j in 0..8 {
                // Values 2j, 2j + 1 (byte j) and 2j + 16, 2j + 17 (byte j + 8) go to bytes 2j and
                // 2j + 1: value v the low nibble of byte v, value v + 16 the high.
                let (lo, hi) = (codes[j], codes[j + 8]);
                block[1 + 2 * j] = (lo & 0x0F) | (hi << 4);
                block[2 + 2 * j] = (lo >> 4) | (hi & 0xF0);
            }
        }
        Ok(())
    }
}

/// One part of an expert as its source holds it: `bytes`, turned into the
/// slot's by `transform`, which reads `with` beside them where it takes a
/// second plane ([`Transform::Mxfp4Blocks`]'s scales; empty otherwise).
#[derive(Clone, Copy, Debug)]
pub struct Piece<'a> {
    pub bytes: &'a [u8],
    pub transform: Transform,
    pub with: &'a [u8],
}

impl Piece<'_> {
    /// The slot bytes the piece becomes ([`Transform::target_len`]).
    #[must_use]
    pub fn target_len(&self) -> Option<usize> {
        self.transform.target_len(self.bytes.len())
    }

    /// The piece into `dst`, its slot's bytes ([`Transform::apply_with`]).
    pub fn apply(&self, dst: &mut [u8]) -> Result<(), GpuError> {
        self.transform.apply_with(self.bytes, self.with, dst)
    }
}

/// A model's side of the machine: where an expert's bytes come from, where
/// they go on the card, and whether the host can serve an expert the card
/// gives up. The lane's threads call [`SwapSource::source`], up to
/// [`super::lane::LANE_THREADS`] at once, and [`SwapSource::prepare_victim`]
/// for a flip's victim, one at a time in issue order; the thread that drives
/// the machine calls `prepare_victim` too, at [`SwapMachine::new`] for the
/// experts the spare slots give up and at [`SwapMachine::reset`] for the
/// admitted experts it sends back, and makes every other call.
pub trait SwapSource: Send + Sync {
    /// Bytes one expert takes in each of layer `layer`'s stage stacks (its
    /// parts: gate, up, down, …), in stack order; every entry a multiple of
    /// 4. Empty for a layer whose stacks the source holds none of: nothing
    /// of that layer ever stages, so the machine takes no part in it.
    fn part_bytes(&self, layer: usize) -> &[usize];

    /// The host layout of the whole source: layer tensor types and dimensions and any host
    /// repacking, including layers held wholly on the host. Union and staging calibrations
    /// use it: different host kernels or source transforms must have different tags.
    fn union_tag(&self) -> Result<String, GpuError>;

    /// Part `part` of layer `layer`'s expert `id` as its source holds it:
    /// [`SwapSource::part_bytes`]`(layer)[part]` bytes once transformed.
    fn source(&self, layer: usize, id: u32, part: usize) -> Result<Piece<'_>, GpuError>;

    /// A lane is about to read layer `layer`'s expert `id` through
    /// [`SwapSource::source`], part after part: the bytes stay until its
    /// [`SwapSource::release_read`], which every lane makes after an open,
    /// its copy failed or not. Nothing by default.
    fn open_read(&self, layer: usize, id: u32) -> Result<(), GpuError> {
        let _ = (layer, id);
        Ok(())
    }

    /// Layer `layer`'s expert `id` is about to be read through
    /// [`SwapSource::source`] by a lane thread: queue what that read will need
    /// from the drive (a read-ahead hint over the bytes its parts read) and
    /// return the bytes hinted. A hint only: it reads no part, changes
    /// nothing a flip's landing depends on, and a source may hint less or
    /// nothing. Called from the machine's hint thread, one expert at a time,
    /// beside the lane's own reads. Nothing hinted by default.
    fn advise(&self, layer: usize, id: u32) -> Result<u64, GpuError> {
        let _ = (layer, id);
        Ok(0)
    }

    /// Queue for reading what the page cache does not hold of the bytes
    /// [`SwapSource::source`] lends for layer `layer`'s experts `ids`
    /// ([`os::advise_absent`]), a hint like [`SwapSource::advise`] for a lane
    /// that streams whole layers ([`super::bulk::BulkLane::read_ahead`]):
    /// counted in `tally`, a failure too. An expert the NVMe tier's arena
    /// serves is left to its direct reads.
    fn read_ahead(&self, layer: usize, ids: &[u32], tally: &page_hint::Tally) {
        const WHAT: &str = "SwapSource::read_ahead";
        for &id in ids.iter().filter(|&&id| !self.paged(layer, id)) {
            for part in 0..self.part_bytes(layer).len() {
                match self.source(layer, id, part) {
                    Ok(piece) => tally.note(WHAT, os::advise_absent(piece.bytes)),
                    Err(e) => tally.fail(WHAT, &e),
                }
            }
        }
    }

    /// The lane that opened layer `layer`'s expert `id`
    /// ([`SwapSource::open_read`]) is done with the pieces
    /// [`SwapSource::source`] lent: the source lets go of what those reads
    /// brought in. Nothing by default: a source whose reads leave nothing
    /// behind.
    fn release_read(&self, layer: usize, id: u32) -> Result<(), GpuError> {
        let _ = (layer, id);
        Ok(())
    }

    /// The device address slot `slot` of layer `layer`'s stack `part` starts
    /// at. The stacks stay allocated and in place until the machine's copy
    /// stream has drained: its owner stops the machine before it frees them
    /// ([`crate::host::HostTier::stop_swap`]).
    fn dest(&self, layer: usize, part: usize, slot: u32) -> Result<sys::CUdeviceptr, GpuError>;

    /// Enqueue on `stream`, the machine's copy stream, whatever turns part
    /// `part`'s staged bytes, just copied to `dst`, into the slot's layout in
    /// place (a source whose card layout differs from its host bytes); the
    /// copies of later parts and the flip's event follow it on the stream.
    /// Nothing by default: the staged bytes are the slot's.
    fn convert(
        &self,
        layer: usize,
        part: usize,
        dst: sys::CUdeviceptr,
        stream: &CudaStream,
    ) -> Result<(), GpuError> {
        let _ = (layer, part, dst, stream);
        Ok(())
    }

    /// Bring layer `layer`'s expert `id` to where the host serves it from
    /// resident pages (read its pages in). The lane calls it for a flip's
    /// victim ahead of the landing, on its own thread; the machine's thread
    /// calls it again for an expert it finds not host-resident when it sends
    /// it to the host, whose pages the page cache let go since. Neither
    /// takes anything the chain's compute holds while it waits for workers.
    fn prepare_victim(&self, layer: usize, id: u32) -> Result<(), GpuError>;

    /// Whether the host serves layer `layer`'s expert `id` from resident
    /// pages now. The machine asks it through its one decision
    /// (`host_serves`): an expert that is not is prepared and asked again,
    /// and one that still is not is counted ([`Unresident`]), its site
    /// refusing the flip or sending the expert on.
    fn host_resident(&self, layer: usize, id: u32) -> Result<bool, GpuError>;

    /// Stage every part of layer `layer`'s expert `id` into `dst`, packed in
    /// [`SwapSource::part_bytes`] order, using `scratch` for any aligned direct
    /// reads. The default opens the read, transforms each part from
    /// [`SwapSource::source`], and releases the read whether or not a part
    /// failed; a source backed by [`super::nvtier::NvTier`] overrides this to
    /// stage unfilled NVMe experts directly via [`DirectFile`] instead of
    /// faulting through the file mapping.
    fn stage_expert(
        &self,
        layer: usize,
        id: u32,
        dst: &mut [u8],
        _scratch: &mut DirectScratch,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapSource::stage_expert";
        let parts = self.part_bytes(layer);
        let total: usize = parts.iter().sum();
        if dst.len() != total {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {layer} expert {id}: staging buffer of {} B for parts totaling {total} B",
                    dst.len()
                ),
            ));
        }
        self.open_read(layer, id)?;
        let copied = (|| {
            let mut at = 0usize;
            for (part, &want) in parts.iter().enumerate() {
                let piece = self.source(layer, id, part)?;
                if piece.target_len() != Some(want) {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "layer {layer} expert {id} part {part}: {} source bytes ({:?}) for a \
                             slot of {want}",
                            piece.bytes.len(),
                            piece.transform
                        ),
                    ));
                }
                piece.apply(&mut dst[at..at + want])?;
                at += want;
            }
            Ok(())
        })();
        let released = self.release_read(layer, id);
        copied.and(released)
    }

    /// Whether the NVMe tier pages layer `layer`'s expert `id`, so a lane's
    /// copy of it reads the drive rather than host memory: the plan's fact
    /// the expert stream prices its lane by ([`super::xstream`]). No by
    /// default.
    fn paged(&self, layer: usize, id: u32) -> bool {
        let _ = (layer, id);
        false
    }

    /// Whether layer `layer`'s expert `id` can be staged from host memory
    /// without a drive read (resident in the host segment or currently filled
    /// in the NVMe arena). [`super::xstream::XStream`] uses this to order
    /// RAM-ready experts ahead of disk-backed experts within a layer's stream
    /// so H2D uploads and card GEMMs overlap disk reads.
    fn fast_stage(&self, layer: usize, id: u32) -> bool {
        !self.paged(layer, id)
    }

    /// Release what the host holds of layer `layer`'s expert `id`, which
    /// stays on the card: when its flip lands and at a reset that leaves it
    /// there; the bytes released, 0 for an expert the host held nothing of
    /// by then. A lane has no read of it open: the landing follows its
    /// copy's staging.
    fn release_host(&self, layer: usize, id: u32) -> Result<u64, GpuError>;

    /// The device bytes [`SwapSource::release_stacks`]`(layer, from)` would
    /// give back: the pages of layer `layer`'s stacks that lie wholly at or
    /// past slot `from` and hold memory. 0 by default, and for a source
    /// whose stacks are plain buffers.
    fn stack_tail_bytes(&self, layer: usize, from: usize) -> Result<u64, GpuError> {
        let _ = (layer, from);
        Ok(0)
    }

    /// Give back the device memory of the pages of layer `layer`'s stacks
    /// that lie wholly at or past slot `from`: the device bytes freed. The
    /// machine calls it after the copies that moved the layer's live experts
    /// out of those slots have landed and no kernel launched after them
    /// reads those slots (they are [`SlotState::Withdrawn`]); nothing reads
    /// or writes them until [`SwapSource::restore_stacks`]. Nothing by
    /// default: the stacks are plain buffers.
    fn release_stacks(&self, layer: usize, from: usize) -> Result<u64, GpuError> {
        let _ = (layer, from);
        Ok(0)
    }

    /// The device bytes [`SwapSource::restore_stacks`]`(layer, from, to)`
    /// would back: the pages of layer `layer`'s stacks that hold a byte of
    /// slots `from..to` and gave their memory back or never had it. 0 by
    /// default, and for a source whose stacks are plain buffers.
    fn restore_stack_bytes(&self, layer: usize, from: usize, to: usize) -> Result<u64, GpuError> {
        let _ = (layer, from, to);
        Ok(0)
    }

    /// Back again, zeroed on `stream` in stream order, every page of layer
    /// `layer`'s stacks that holds a byte of slots `from..to` and gave its
    /// memory back: the device bytes backed. Nothing by default.
    fn restore_stacks(
        &self,
        layer: usize,
        from: usize,
        to: usize,
        stream: &CudaStream,
    ) -> Result<u64, GpuError> {
        let _ = (layer, from, to, stream);
        Ok(0)
    }

    /// The device bytes layer `layer`'s stacks have given back and not had
    /// backed again. 0 by default.
    fn released_bytes(&self, layer: usize) -> u64 {
        let _ = layer;
        0
    }
}

// ------------------------------------------------------------------ tally

/// The most ids a row routes a layer that a [`Tally`] holds: one bit each.
pub const TALLY_TOP_K: usize = 64;

/// The ids a pass routes, per (row, layer), as the host sees them: filled
/// one slot at a time by [`Tally::note`] and folded into the rule at
/// [`SwapMachine::end_pass`]. `Tally::off()` notes nothing.
#[derive(Clone, Debug, Default)]
pub struct Tally {
    on: bool,
    layers: Range<usize>,
    top_k: usize,
    max_rows: usize,
    /// `((row * layers + layer) * top_k + k)`.
    ids: Vec<u32>,
    /// Per (row, layer), a bit per slot noted this pass.
    filled: Vec<u64>,
    /// Per (row, layer), a bit per slot the pass cut ([`Tally::note_cut`]).
    cut: Vec<u64>,
    /// Per layer: no pass routes it, so no note of it is taken
    /// ([`MachineCfg::unrouted`]).
    unrouted: Vec<bool>,
    /// Per layer, the times a pass visits it ([`Tally::set_visits`]).
    visits: Vec<u32>,
    /// Per (row, layer), the visits before the one `filled` and `cut` hold.
    done: Vec<u32>,
    /// The weighed ids of the visits `done` counts.
    again: Vec<Again>,
}

/// An id a layer's visit before the last routed a row.
#[derive(Clone, Copy, Debug)]
struct Again {
    /// `row * layers + layer`.
    cell: usize,
    visit: u32,
    id: u32,
}

impl Tally {
    /// A tally that notes nothing: the step port's without a machine.
    #[must_use]
    pub fn off() -> Tally {
        Tally::default()
    }

    fn new(layers: Range<usize>, top_k: usize, max_rows: usize, unrouted: Vec<bool>) -> Tally {
        let cells = layers.len() * max_rows;
        Tally {
            on: true,
            layers,
            top_k,
            max_rows,
            ids: vec![0; cells * top_k],
            filled: vec![0; cells],
            cut: vec![0; cells],
            visits: vec![1; unrouted.len()],
            done: vec![0; cells],
            again: Vec::new(),
            unrouted,
        }
    }

    /// A pass visits layer `l` of the tally `visits[l]` times: a looped
    /// trunk runs each stored layer of its core once a loop, its routing noted
    /// at every one. The notes past a layer's last visit are still refused as
    /// noted twice. Refused by name: a count for other than every layer, a
    /// layer of no visit, and a tally with a pass noted in it.
    pub fn set_visits(&mut self, visits: &[u32]) -> Result<(), GpuError> {
        const WHAT: &str = "Tally::set_visits";
        if !self.on || visits.len() != self.layers.len() || visits.contains(&0) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "visits {visits:?} for a tally (on {}) of layers {:?}",
                    self.on, self.layers
                ),
            ));
        }
        if (0..self.filled.len()).any(|cell| self.accounted(cell) != 0) {
            return Err(GpuError::state(WHAT, "a tally with no pass noted"));
        }
        self.visits = visits.to_vec();
        // Every note a pass can keep, so a steady step allocates nothing.
        let more: usize = visits.iter().map(|&v| v as usize - 1).sum();
        self.again = Vec::with_capacity(more * self.max_rows * self.top_k);
        Ok(())
    }

    /// A note at a cell whose visit is whole opens the layer's next visit, if
    /// the pass makes one. Refused by name when the just-finished visit's cut
    /// slots are not a tail with at least one weighed slot, so an earlier
    /// visit cannot hide an invalid cut pattern before `check_tally`.
    fn next_visit(&mut self, cell: usize, what: &'static str) -> Result<(), GpuError> {
        let more = self.done[cell] + 1 < self.visits[cell % self.layers.len()];
        if !more || self.accounted(cell) != self.full() {
            return Ok(());
        }
        let Some(w) = self.weighed(cell) else {
            let n = self.layers.len();
            return Err(GpuError::shape(
                what,
                format!(
                    "row {} at layer {}, visit {}: slots cut {:#b} of noted {:#b}; the cut slots \
                     must be the tail and one slot must be weighed",
                    cell / n,
                    self.layers.start + cell % n,
                    self.done[cell],
                    self.cut[cell],
                    self.filled[cell]
                ),
            ));
        };
        let (visit, at) = (self.done[cell], cell * self.top_k);
        for k in 0..w {
            let id = self.ids[at + k];
            self.again.push(Again { cell, visit, id });
        }
        self.filled[cell] = 0;
        self.cut[cell] = 0;
        self.done[cell] += 1;
        Ok(())
    }

    /// Whether layer `layer` is one this tally counts: a caller that routes
    /// other layers too asks before it notes.
    #[must_use]
    pub fn covers(&self, layer: usize) -> bool {
        self.on && self.layers.contains(&layer)
    }

    /// Slot `k` of row `row`'s routing at layer `layer` is `id`. A tally that
    /// is off notes nothing. Refused by name: a layer it does not cover
    /// ([`Tally::covers`]), a row or a slot past its shape, a slot noted
    /// twice in one pass, and a layer no pass routes
    /// ([`MachineCfg::unrouted`]).
    pub fn note(&mut self, layer: usize, row: usize, k: usize, id: u32) -> Result<(), GpuError> {
        const WHAT: &str = "Tally::note";
        if !self.on {
            return Ok(());
        }
        if !self.layers.contains(&layer) || row >= self.max_rows || k >= self.top_k {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {layer} row {row} slot {k}: the tally holds layers {:?}, {} rows, \
                     top-{}",
                    self.layers, self.max_rows, self.top_k
                ),
            ));
        }
        if self.unrouted[layer - self.layers.start] {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {layer} row {row}: a layer no pass routes (MachineCfg::unrouted); its \
                     routing is not the rule's"
                ),
            ));
        }
        let cell = row * self.layers.len() + (layer - self.layers.start);
        self.next_visit(cell, WHAT)?;
        let bit = 1u64 << k;
        if self.filled[cell] & bit != 0 {
            return Err(GpuError::shape(
                WHAT,
                format!("layer {layer} row {row}: slot {k} noted twice in one pass"),
            ));
        }
        if self.cut[cell] & bit != 0 {
            return Err(GpuError::shape(
                WHAT,
                format!("layer {layer} row {row}: slot {k} was cut in this pass"),
            ));
        }
        self.filled[cell] |= bit;
        self.ids[cell * self.top_k + k] = id;
        Ok(())
    }

    /// Slot `k` of row `row`'s routing at layer `layer` is cut: the pass
    /// does not weigh it, so it is neither a hit nor a miss and no heat. A
    /// tally that is off notes nothing. Refused by name, as [`Tally::note`]
    /// does, and for a slot already noted.
    pub fn note_cut(&mut self, layer: usize, row: usize, k: usize) -> Result<(), GpuError> {
        const WHAT: &str = "Tally::note_cut";
        if !self.on {
            return Ok(());
        }
        if !self.layers.contains(&layer) || row >= self.max_rows || k >= self.top_k {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {layer} row {row} slot {k}: the tally holds layers {:?}, {} rows, \
                     top-{}",
                    self.layers, self.max_rows, self.top_k
                ),
            ));
        }
        if self.unrouted[layer - self.layers.start] {
            return Err(GpuError::shape(
                WHAT,
                format!("layer {layer} row {row}: a layer no pass routes (MachineCfg::unrouted)"),
            ));
        }
        let cell = row * self.layers.len() + (layer - self.layers.start);
        self.next_visit(cell, WHAT)?;
        let bit = 1u64 << k;
        if self.filled[cell] & bit != 0 || self.cut[cell] & bit != 0 {
            return Err(GpuError::shape(
                WHAT,
                format!("layer {layer} row {row}: slot {k} noted twice in one pass"),
            ));
        }
        self.cut[cell] |= bit;
        Ok(())
    }

    /// Forget the noted ids and cuts: the next pass starts empty.
    pub fn clear(&mut self) {
        self.filled.fill(0);
        self.cut.fill(0);
        self.done.fill(0);
        self.again.clear();
    }

    /// The slots of a cell accounted for: noted or cut.
    fn accounted(&self, cell: usize) -> u64 {
        self.filled[cell] | self.cut[cell]
    }

    /// How many leading slots of a cell are weighed: the noted ones, which
    /// must be exactly the slots before the cut tail.
    fn weighed(&self, cell: usize) -> Option<usize> {
        let n = self.filled[cell].count_ones() as usize;
        let prefix = if n == TALLY_TOP_K {
            u64::MAX
        } else {
            (1u64 << n) - 1
        };
        (n > 0 && self.filled[cell] == prefix).then_some(n)
    }

    /// Every slot of a cell noted.
    fn full(&self) -> u64 {
        if self.top_k == TALLY_TOP_K {
            u64::MAX
        } else {
            (1u64 << self.top_k) - 1
        }
    }
}

// ----------------------------------------------------------------- ledger

/// One tail release's rule outcome for [`SwapMachine::withdraw`]: the top
/// `k` slots of `layer` withdrawn, `live` the layer's `(slot, id)` pairs,
/// `victims` the rule's coldest-first ids, `event` the pack's copy event.
struct Withdrawal<'a> {
    layer: usize,
    k: usize,
    live: &'a [(u32, u32)],
    victims: &'a [u32],
    event: usize,
}

/// One card slot of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Expert `e` is live in the slot: the map names it.
    Live(u32),
    /// Free: no map entry names it and nothing is being written into it.
    Spare,
    /// Being written for expert `e`, live from boundary `live_at` on; `event`
    /// is the machine's copy event for it. No map entry names it.
    Filling { e: u32, live_at: u64, event: usize },
    /// Being written for seed expert `e` by a reset, live once the reset's
    /// copies have landed. No map entry names it.
    Reserved(u32),
    /// Named by the map for expert `e`, admitted by a call's pick whose
    /// copies no engine stream wait covers yet: `event` is the machine's
    /// landed event for it ([`SwapMachine::call_landed`]).
    Landing { e: u32, event: usize },
    /// Off the machine: a tail slot a release withdrew
    /// ([`SwapMachine::release_tail`]). No map entry names it and nothing
    /// fills it — no flip, pick, reset, reseed or return — until
    /// [`SwapMachine::restore_tail`] gives it back as `Spare`.
    Withdrawn,
}

/// Per layer, the state of each stage card slot below the layer's capacity:
/// the in-flight side of the slot map, which the map itself never shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotLedger {
    layers: Range<usize>,
    /// Per layer, its slots.
    rows: Vec<Vec<SlotState>>,
}

impl SlotLedger {
    /// The ledger of `map`'s stage card: each live entry `Live`, every other
    /// slot below the row's capacity `Spare`.
    pub fn of_map(map: &SlotMap) -> Result<SlotLedger, GpuError> {
        let layers = map.layers();
        let mut rows = Vec::with_capacity(layers.len());
        for l in layers.clone() {
            let mut row = vec![SlotState::Spare; map.capacity(l)?];
            for id in 0..map.n_expert() as u32 {
                if let Some(Slot::Card(s)) = map.slot(l, id) {
                    row[s as usize] = SlotState::Live(id);
                }
            }
            rows.push(row);
        }
        Ok(SlotLedger { layers, rows })
    }

    /// Layer `layer`'s slots; `None` for a layer outside the ledger.
    #[must_use]
    pub fn row(&self, layer: usize) -> Option<&[SlotState]> {
        layer
            .checked_sub(self.layers.start)
            .and_then(|i| self.rows.get(i))
            .map(Vec::as_slice)
    }

    fn row_mut(&mut self, layer: usize) -> &mut Vec<SlotState> {
        &mut self.rows[layer - self.layers.start]
    }

    /// A call's pick sends slot `slot` of layer `layer` from victim `victim`
    /// to expert `e`, landing behind landed event `event`. Refused by name,
    /// the ledger unchanged: a layer or a slot outside it, and a slot that is
    /// not `Live(victim)`.
    pub fn to_landing(
        &mut self,
        layer: usize,
        slot: u32,
        victim: u32,
        e: u32,
        event: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SlotLedger::to_landing";
        let st = layer
            .checked_sub(self.layers.start)
            .and_then(|i| self.rows.get_mut(i))
            .and_then(|row| row.get_mut(slot as usize))
            .ok_or_else(|| {
                GpuError::shape(
                    WHAT,
                    format!("layer {layer} slot {slot} is outside the ledger"),
                )
            })?;
        if *st != SlotState::Live(victim) {
            return Err(GpuError::protocol(
                WHAT,
                format!("layer {layer} slot {slot} is {st:?}, not live with the victim {victim}"),
            ));
        }
        *st = SlotState::Landing { e, event };
        Ok(())
    }

    /// Layer `layer`'s landing slots turn `Live`: the engine stream waits for
    /// their landed event from here on. Whether it held any; a layer outside
    /// the ledger holds none.
    pub fn land(&mut self, layer: usize) -> bool {
        let Some(row) = layer
            .checked_sub(self.layers.start)
            .and_then(|i| self.rows.get_mut(i))
        else {
            return false;
        };
        let mut any = false;
        for st in row.iter_mut() {
            if let SlotState::Landing { e, .. } = *st {
                *st = SlotState::Live(e);
                any = true;
            }
        }
        any
    }

    /// Layer `layer`'s first landing slot, if any.
    #[must_use]
    pub fn landing(&self, layer: usize) -> Option<(u32, SlotState)> {
        self.row(layer)?
            .iter()
            .enumerate()
            .find(|(_, s)| matches!(s, SlotState::Landing { .. }))
            .map(|(i, &s)| (i as u32, s))
    }

    /// Layer `layer`'s lowest spare slot.
    fn spare(&self, layer: usize) -> Option<u32> {
        self.row(layer)?
            .iter()
            .position(|s| *s == SlotState::Spare)
            .map(|s| s as u32)
    }

    /// Layer `layer`'s withdrawn slots: the tail a release took
    /// ([`SwapMachine::release_tail`]) and no restore gave back; 0 for a
    /// layer outside the ledger.
    #[must_use]
    pub fn withdrawn(&self, layer: usize) -> usize {
        self.row(layer).map_or(0, |row| {
            row.iter()
                .filter(|s| matches!(s, SlotState::Withdrawn))
                .count()
        })
    }
}

// --------------------------------------------------------------- readback

/// The stage card's copy of a slot map, read back from the card
/// ([`CardTable::read`]) or rebuilt from its words ([`CardTable::new`]):
/// `layers × n_expert` entries, row by row as [`SlotMap::stage_view`] lays
/// them, [`HOST`] for an expert the stage card holds no slot of. The chain
/// reads this copy at replay and the machine writes it, so it is the
/// placement the card computes; [`CardTable::check`] holds it to the host map
/// and the machine's ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardTable {
    layers: Range<usize>,
    n_expert: usize,
    entries: Vec<u32>,
}

/// An entry of a [`CardTable`] that the host map or the ledger names
/// otherwise: the card's entry, the map's and the ledger's slot, [`HOST`]
/// for none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableOff {
    pub layer: usize,
    pub id: u32,
    pub card: u32,
    pub map: u32,
    pub ledger: u32,
}

/// A [`CardTable`] against the host map and the ledger
/// ([`CardTable::check`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableCheck {
    /// Entries other than the host map's stage view.
    pub vs_map: usize,
    /// Entries other than the ledger's `Live` and `Landing` slots; `None` on
    /// a load with no machine, which keeps no ledger.
    pub vs_ledger: Option<usize>,
    /// Stage card slots that two ids of one layer both name.
    pub doubled: usize,
    /// The first entries off the map or the ledger, in table order, at most
    /// [`TableCheck::FIRST`].
    pub first: Vec<TableOff>,
}

impl TableCheck {
    /// The entries [`TableCheck::first`] names at most.
    pub const FIRST: usize = 6;
}

/// Two [`CardTable`]s of one shape, entry by entry
/// ([`CardTable::sets_vs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetDiff {
    /// Entries on the stage card in one table and on the host in the other.
    pub set: usize,
    /// Entries on the stage card in both, at another slot.
    pub slot: usize,
}

impl CardTable {
    /// The stage card's copy `view` of `map`, read back on `stream`, the
    /// engine stream every boundary writes it on, so the read waits behind
    /// those writes. `machine` is the load's residency machine when it runs
    /// one. Refused by name: a view other than the copy the machine writes, a
    /// read while a prompt call is open (its picks move the map inside the
    /// call), and a view of another length than the map's.
    pub fn read(
        view: &DeviceBuffer<u32>,
        map: &SlotMap,
        machine: Option<&SwapMachine>,
        stream: &CudaStream,
    ) -> Result<CardTable, GpuError> {
        const WHAT: &str = "CardTable::read";
        if let Some(m) = machine {
            if m.view != view.cu_deviceptr() {
                return Err(GpuError::shape(
                    WHAT,
                    "the view is not the copy of the map the residency machine writes",
                ));
            }
            if m.call_open() {
                return Err(GpuError::protocol(
                    WHAT,
                    "a prompt call is open: its picks move the map inside the call",
                ));
            }
        }
        if view.len() != map.layers().len() * map.n_expert() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a view of {} words for the map's layers {:?} of {} experts",
                    view.len(),
                    map.layers(),
                    map.n_expert()
                ),
            ));
        }
        CardTable::new(map.layers(), map.n_expert(), view.to_host_vec(stream)?)
    }

    /// The table of `entries` over `layers`, `n_expert` a layer (a table kept
    /// in a file). Refused by name: no expert a layer, and another count of
    /// entries.
    pub fn new(
        layers: Range<usize>,
        n_expert: usize,
        entries: Vec<u32>,
    ) -> Result<CardTable, GpuError> {
        if n_expert == 0 || entries.len() != layers.len() * n_expert {
            return Err(GpuError::shape(
                "CardTable::new",
                format!(
                    "{} entries for layers {layers:?} of {n_expert} experts",
                    entries.len()
                ),
            ));
        }
        Ok(CardTable {
            layers,
            n_expert,
            entries,
        })
    }

    /// The layers the table covers.
    #[must_use]
    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// The experts of each layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// The entries, row by row.
    #[must_use]
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    /// The entries that name a stage card slot.
    #[must_use]
    pub fn on_card(&self) -> usize {
        self.entries.iter().filter(|&&e| e != HOST).count()
    }

    /// The table against the host map `map` and, on a load that runs a
    /// machine, its `ledger`: the entries off each, the slots named twice in
    /// a layer, and the first entries off either. Refused by name: a map or a
    /// ledger over other layers or experts, and a ledger slot holding an
    /// expert past the layer's.
    pub fn check(
        &self,
        map: &SlotMap,
        ledger: Option<&SlotLedger>,
    ) -> Result<TableCheck, GpuError> {
        const WHAT: &str = "CardTable::check";
        let n = self.n_expert;
        if map.layers() != self.layers || map.n_expert() != n {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a table of layers {:?} of {n} experts, a map of layers {:?} of {}",
                    self.layers,
                    map.layers(),
                    map.n_expert()
                ),
            ));
        }
        let view = map.stage_view();
        let held = match ledger {
            None => None,
            Some(ledger) => {
                let mut slots = vec![HOST; self.entries.len()];
                for (i, l) in self.layers.clone().enumerate() {
                    let row = ledger.row(l).ok_or_else(|| {
                        GpuError::shape(WHAT, format!("the ledger has no row for layer {l}"))
                    })?;
                    for (slot, st) in row.iter().enumerate() {
                        if let SlotState::Live(e) | SlotState::Landing { e, .. } = *st {
                            if e as usize >= n {
                                return Err(GpuError::shape(
                                    WHAT,
                                    format!("layer {l} slot {slot} holds expert {e} of {n}"),
                                ));
                            }
                            slots[i * n + e as usize] = slot as u32;
                        }
                    }
                }
                Some(slots)
            }
        };
        let mut c = TableCheck {
            vs_map: 0,
            vs_ledger: held.as_ref().map(|_| 0),
            doubled: 0,
            first: Vec::new(),
        };
        for (k, &card) in self.entries.iter().enumerate() {
            let at_ledger = held.as_ref().map_or(HOST, |h| h[k]);
            let off_map = card != view[k];
            let off_ledger = held.is_some() && card != at_ledger;
            c.vs_map += usize::from(off_map);
            if let Some(v) = c.vs_ledger.as_mut() {
                *v += usize::from(off_ledger);
            }
            if (off_map || off_ledger) && c.first.len() < TableCheck::FIRST {
                c.first.push(TableOff {
                    layer: self.layers.start + k / n,
                    id: (k % n) as u32,
                    card,
                    map: view[k],
                    ledger: at_ledger,
                });
            }
        }
        for row in self.entries.chunks(n) {
            let mut named: Vec<u32> = row.iter().copied().filter(|&e| e != HOST).collect();
            named.sort_unstable();
            c.doubled += named.windows(2).filter(|w| w[0] == w[1]).count();
        }
        Ok(c)
    }

    /// The entries that differ from `view`, a stage view of the table's
    /// shape (the map as it stood earlier); another length is refused by
    /// name.
    pub fn differ(&self, view: &[u32]) -> Result<usize, GpuError> {
        if view.len() != self.entries.len() {
            return Err(GpuError::shape(
                "CardTable::differ",
                format!(
                    "a view of {} entries against a table of {}",
                    view.len(),
                    self.entries.len()
                ),
            ));
        }
        Ok(self
            .entries
            .iter()
            .zip(view)
            .filter(|(a, b)| a != b)
            .count())
    }

    /// The table against `other`, entry by entry: the experts on the stage
    /// card in one and on the host in the other, and those on the card in
    /// both at another slot (a load places each layer's card set in its own
    /// slot order). A table of another shape is refused by name.
    pub fn sets_vs(&self, other: &CardTable) -> Result<SetDiff, GpuError> {
        if other.layers != self.layers || other.n_expert != self.n_expert {
            return Err(GpuError::shape(
                "CardTable::sets_vs",
                format!(
                    "a table of layers {:?} of {} experts against one of {:?} of {}",
                    self.layers, self.n_expert, other.layers, other.n_expert
                ),
            ));
        }
        let mut d = SetDiff { set: 0, slot: 0 };
        for (&a, &b) in self.entries.iter().zip(&other.entries) {
            match (a == HOST, b == HOST) {
                (true, true) => {}
                (false, false) => d.slot += usize::from(a != b),
                _ => d.set += 1,
            }
        }
        Ok(d)
    }
}

// ---------------------------------------------------------------- staging

/// Nanoseconds since `t0`, saturated ([`super::nanos`]).
fn nanos(t0: Instant) -> u64 {
    super::nanos(t0.elapsed())
}

/// Whole microseconds since `t0`, saturated.
fn micros(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// A staging failure as the machine returns it, the source of a
/// [`GpuError::Plan`]: the job, its layer and expert, the boundary that
/// found it (`None` elsewhere: a reset, a call's pick or its end, which the
/// error's `what` names), and the lane thread's own error, which is the
/// chain's next link.
#[derive(Debug)]
pub struct StagingFailed {
    pub boundary: Option<u64>,
    pub job: u64,
    pub layer: usize,
    pub id: u32,
    pub error: GpuError,
}

impl std::fmt::Display for StagingFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let at = self
            .boundary
            .map(|b| format!(", found at boundary {b}"))
            .unwrap_or_default();
        write!(
            f,
            "staging failed for job {} (layer {} expert {}){at}: {}",
            self.job, self.layer, self.id, self.error
        )
    }
}

impl std::error::Error for StagingFailed {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// Experts found not host-resident and resident once their pages were read
/// in again (`host_serves`): how many, their bytes and the host nanoseconds
/// it took, since a boundary last took them ([`PassReport::rereads`]).
#[derive(Default)]
struct Rereads {
    n: AtomicU64,
    bytes: AtomicU64,
    ns: AtomicU64,
}

impl Rereads {
    fn note(&self, bytes: u64, ns: u64) {
        self.n.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.ns.fetch_add(ns, Ordering::Relaxed);
    }

    /// The count, the bytes and the microseconds, each back to 0.
    fn take(&self) -> (usize, u64, u64) {
        let n = self.n.swap(0, Ordering::Relaxed);
        let bytes = self.bytes.swap(0, Ordering::Relaxed);
        let us = self.ns.swap(0, Ordering::Relaxed) / 1000;
        (n as usize, bytes, us)
    }
}

/// Where the machine sends an expert to the host, the site of a
/// `host_serves` decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostSite {
    /// A spare slot's expert at [`SwapMachine::new`].
    Load,
    /// A boundary's landing victim of expert `admit` into slot `slot`.
    Boundary { admit: u32, slot: u32 },
    /// An admitted expert a reset sends back.
    Reset,
    /// A call's pick's victim of expert `admit`.
    Pick { admit: u32 },
    /// An expert a call admitted, sent back at the end of a call not kept.
    Restore,
    /// A tail release's victim ([`SwapMachine::release_tail`]).
    Release,
}

impl HostSite {
    /// The site as a record's word.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            HostSite::Load => "load",
            HostSite::Boundary { .. } => "boundary",
            HostSite::Reset => "reset",
            HostSite::Pick { .. } => "pick",
            HostSite::Restore => "restore",
            HostSite::Release => "release",
        }
    }
}

impl std::fmt::Display for HostSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            HostSite::Load => write!(f, "a spare slot's expert"),
            HostSite::Boundary { admit, slot } => {
                write!(f, "the victim of expert {admit} into slot {slot}")
            }
            HostSite::Reset => write!(f, "an admitted expert the reset sends back"),
            HostSite::Pick { admit } => write!(f, "the victim of expert {admit} in a call's pick"),
            HostSite::Restore => write!(f, "an expert a call admitted"),
            HostSite::Release => write!(f, "the victim of a tail release"),
        }
    }
}

/// An expert the machine sent toward the host that is not host-resident
/// once its pages were read in again (`host_serves`): the host serves it
/// from the file, a page fault a step. Its layer, its id and its site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unresident {
    pub layer: usize,
    pub id: u32,
    pub site: HostSite,
}

impl Unresident {
    /// `layer:id:site`, a record's list item.
    #[must_use]
    pub fn mark(&self) -> String {
        format!("{}:{}:{}", self.layer, self.id, self.site.word())
    }
}

impl std::fmt::Display for Unresident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "layer {} expert {}, {}, is not host-resident after its pages were read in again: \
             the host would serve it from the file (a page fault a step), so the flip is refused",
            self.layer, self.id, self.site
        )
    }
}

/// The experts `host_serves` found not host-resident once their pages were
/// read in again, since a report last took them — a boundary's
/// ([`PassReport::unresident`]) or a call's end's
/// ([`CallReport::unresident`]): how many, and the last
/// [`Unresidents::LAST`] of them, oldest first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unresidents {
    count: usize,
    last: [Option<Unresident>; Unresidents::LAST],
}

impl Unresidents {
    /// The experts kept by name.
    pub const LAST: usize = 4;

    fn note(&mut self, u: Unresident) {
        self.count += 1;
        match self.last.iter_mut().find(|s| s.is_none()) {
            Some(free) => *free = Some(u),
            None => {
                self.last.rotate_left(1);
                self.last[Unresidents::LAST - 1] = Some(u);
            }
        }
    }

    /// How many.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// The last ones, oldest first.
    pub fn last(&self) -> impl Iterator<Item = Unresident> + '_ {
        self.last.iter().flatten().copied()
    }
}

/// Whether the host serves an expert the machine sends it from resident
/// pages (`host_serves`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Served {
    /// From resident pages: now, or once read in again.
    Resident,
    /// From the file: not resident once read in again, and counted.
    Unresident(Unresident),
}

/// An expert a site sent to the host not host-resident (`send_on`),
/// followed from boundary to boundary until it is resident again or leaves
/// the host: the passes those boundaries opened with the host serving it
/// from the file, a page fault a step it is routed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Faulted {
    pub expert: Unresident,
    pub passes: u64,
}

impl Faulted {
    /// `layer:id:site:passes`, a record's list item.
    #[must_use]
    pub fn mark(&self) -> String {
        format!("{}:{}", self.expert.mark(), self.passes)
    }
}

/// The followed experts a boundary found still on the host and not
/// resident, which the pass it opens serves from the file
/// ([`PassReport::faulting`]): how many, and the first
/// [`Faulting::FIRST`] of them, the longest followed first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Faulting {
    count: usize,
    first: [Option<Faulted>; Faulting::FIRST],
}

impl Faulting {
    /// The experts kept by name.
    pub const FIRST: usize = 4;

    fn of(followed: &[Faulted]) -> Faulting {
        let mut out = Faulting {
            count: followed.len(),
            ..Faulting::default()
        };
        for (slot, f) in out.first.iter_mut().zip(followed) {
            *slot = Some(*f);
        }
        out
    }

    /// How many.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// The first ones, the longest followed first.
    pub fn first(&self) -> impl Iterator<Item = Faulted> + '_ {
        self.first.iter().flatten().copied()
    }
}

// ---------------------------------------------------------------- machine

/// What one boundary did ([`SwapMachine::boundary`]), for the `residency
/// pass` record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassReport {
    /// The boundary: passes since the load or the last reset.
    pub boundary: u64,
    /// The rows the pass before it kept (0 at boundary 0).
    pub kept: usize,
    /// The kept rows as a mask, bit `r` = row `r` kept (0 at boundary 0):
    /// a prefix's mask for every pass but a drafted slots pass's, each
    /// slot's accepted rows.
    pub rows: u64,
    /// Flips that went live here.
    pub landed: usize,
    /// Of those, the ones whose copy had not completed when the host reached
    /// the boundary, before it made them due: the engine stream waited for
    /// them. Each one is also noted in the machine's debug ring with the
    /// terms of its wait, or counted by a full ring
    /// ([`SwapMachine::take_late_flips`]).
    pub late: usize,
    /// Flips the rule made here.
    pub made: usize,
    /// Flips in flight after this boundary.
    pub in_flight: usize,
    /// Bytes this boundary's flips copy.
    pub bytes: u64,
    /// Host microseconds of the pass's end before this boundary (the fold of
    /// its kept rows into the rule).
    pub end_us: u64,
    /// Host microseconds of the whole boundary call: the wait, the landing,
    /// the plan and the issue.
    pub boundary_us: u64,
    /// Host microseconds this boundary waited for its landing jobs' staging.
    pub wait_us: u64,
    /// Host microseconds this boundary spent issuing its flips' copies (the
    /// copy stream's enqueues and the lane's jobs).
    pub issue_us: u64,
    /// Lane microseconds since the last boundary, summed over the lane's
    /// threads (thread-µs): copying experts' bytes into the ring, and
    /// preparing victims for the host.
    pub stage_us: u64,
    pub prepare_us: u64,
    /// The slots of the flips that landed here that the source freed
    /// ([`SwapSource::release_host`]), and the bytes those slots take: the
    /// room a later fill takes, which an anonymous arena also returns to the
    /// kernel and a pinned one keeps.
    pub released: usize,
    pub released_bytes: u64,
    /// Of the flips that landed here, microseconds from the first one's issue
    /// to this boundary's start (the window the lane had) and to the last
    /// one's copy staged (the lane's budget for them); 0 with no flip landing
    /// or none whose stamps the ring still holds.
    pub window_us: u64,
    pub lane_span_us: u64,
    /// Experts the machine's thread found not host-resident and read in
    /// again since the last boundary (the load's, a call's and a reset's
    /// with it): a page the page cache let go after the load or after the
    /// lane's prepare. Their bytes (whole experts, as the source
    /// holds them: the pages read are at most these), and the host
    /// microseconds the reads and their checks took on the machine's thread.
    pub rereads: usize,
    pub reread_bytes: u64,
    pub reread_us: u64,
    /// Experts found not host-resident once their pages were read in again
    /// since the last boundary, this one's landing victims, the load's and
    /// a reset's with it (`host_serves`), each sent to the host all the
    /// same, the host serving it from the file; the last of them by name.
    pub unresident: Unresidents,
    /// The experts sent to the host not resident that this boundary found
    /// still on the host and not resident, which the pass it opens serves
    /// from the file, each with the passes it has been served so.
    pub faulting: Faulting,
    /// Made ahead of its pass ([`SwapMachine::boundary_ahead`]): after the
    /// pass before it was served and ended, before that pass's readback.
    pub ahead: bool,
    /// The engine's step and pass readbacks before this boundary, as its
    /// caller stamps it ([`BoundaryAt`]); 0 from a driver of the machine.
    pub reads: u64,
    /// The flips the prompt call that ended in the pass before this boundary
    /// picked — its admits over every layer and unit of the call — when one
    /// ended before it.
    pub picked: Option<usize>,
    /// Slots withdrawn over the machine's layers at this boundary: the tail
    /// releases since the load less the restores, per layer in the ledger
    /// ([`SlotLedger::withdrawn`]).
    pub withdrawn: usize,
    /// The device bytes the stacks of the machine's layers have given back
    /// and not had backed again at this boundary ([`SwapSource::released_bytes`]).
    pub withdrawn_bytes: u64,
}

/// Where a residency boundary runs in the engine's pass order, with the
/// engine's readbacks before it ([`PassReport::reads`]): what a body's host
/// service is told at every boundary call
/// ([`crate::host::HostTier::swap_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryAt {
    /// Before a pass's launch: the boundary made ahead of it taken when the
    /// machine holds one, else the boundary made here.
    Launch { reads: u64 },
    /// After a pass's host service and its kept rows, before its readback:
    /// the next pass's boundary made ahead, under the rest of the pass.
    Ahead { reads: u64 },
}

impl BoundaryAt {
    /// The readbacks the caller stamps.
    #[must_use]
    pub fn reads(self) -> u64 {
        match self {
            BoundaryAt::Launch { reads } | BoundaryAt::Ahead { reads } => reads,
        }
    }
}

// ------------------------------------------------------------ late flips

/// Where a late flip's job stood when the boundary that lands it found its
/// copy incomplete ([`LateFlip`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LateAt {
    /// In the lane's queue: its victim's preparation had not begun.
    #[default]
    Queued,
    /// Its victim's preparation had begun and not ended.
    Preparing,
    /// Prepared and not staged: the staging window, its ring slot's drain or
    /// the source read held it.
    Staging,
    /// Staged: the copy stream held it — its own copy, or the copies ahead
    /// of it.
    Staged,
    /// Its stamp cell holds a later job: only its identities are known.
    Gone,
}

/// One flip whose copy's event — the copy stream's host-to-device copy
/// included — had not completed when the host reached the boundary that
/// lands it ([`PassReport::late`]): the flip's identities, where its job
/// stood ([`LateAt`]) and the five terms its issue→boundary time `budget_ns`
/// splits into, held in the machine's debug ring
/// ([`SwapMachine::take_late_flips`]). The terms sum to the budget
/// ([`LateFlip::of`]): `queue_ns` from the issue to the victim's
/// preparation, `prepare_ns` the preparation, `wait_ns` from its end to the
/// source read (the staging window and the ring slot's drain), `read_ns` the
/// source read of the admit's parts into staging, and `copy_ns` from the
/// staging word to the boundary — the copy stream's, the copy itself and
/// the copies ahead of it. A term the job had not reached is 0, and the one
/// it stood in runs to the boundary: so the largest names the mechanism —
/// the lane queue, the drive (the preparation or the read), staging, or the
/// copy stream. `Gone` holds 0 in every term.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LateFlip {
    pub layer: usize,
    /// The expert the flip copies onto the stage card.
    pub admit: u32,
    /// The expert it displaces to the host.
    pub victim: u32,
    /// The boundary whose rule made the flip and issued its copy.
    pub issued_at: u64,
    /// The boundary that found the copy incomplete and lands it.
    pub landed_at: u64,
    pub at: LateAt,
    pub budget_ns: u64,
    pub queue_ns: u64,
    pub prepare_ns: u64,
    pub wait_ns: u64,
    pub read_ns: u64,
    pub copy_ns: u64,
    /// The lane's backlog at its issue: copies issued and not yet staged,
    /// each of which the copy stream waits for ahead of this one.
    pub ahead: u64,
}

impl LateFlip {
    /// The terms of a late flip from its job's stamps `stamp` (`None`: the
    /// cell holds a later job) at `now`, the boundary's start, both in
    /// nanoseconds since the stamp epoch; the identities are the caller's.
    /// `wait_ns` is the remainder of the budget past the four stamped terms,
    /// so the five always sum to it.
    pub(super) fn of(stamp: Option<lane::Stamp>, now: u64) -> LateFlip {
        let Some(s) = stamp else {
            return LateFlip {
                at: LateAt::Gone,
                ..LateFlip::default()
            };
        };
        let budget = now.saturating_sub(s.queued);
        let at = if s.staged != 0 {
            LateAt::Staged
        } else if s.prepare != 0 {
            LateAt::Staging
        } else if s.prepare_at != 0 {
            LateAt::Preparing
        } else {
            LateAt::Queued
        };
        let queue = match at {
            LateAt::Queued => budget,
            _ if s.prepare_at != 0 => s.prepare_at.saturating_sub(s.queued),
            // A job with no victim prepares nothing: its queue wait sits in
            // the wait term.
            _ => 0,
        };
        let prepare = match at {
            LateAt::Preparing => now.saturating_sub(s.prepare_at),
            _ => s.prepare,
        };
        let (read, copy) = match at {
            LateAt::Staged => (s.read, now.saturating_sub(s.staged)),
            _ => (0, 0),
        };
        LateFlip {
            at,
            budget_ns: budget,
            queue_ns: queue,
            prepare_ns: prepare,
            wait_ns: budget.saturating_sub(queue + prepare + read + copy),
            read_ns: read,
            copy_ns: copy,
            ahead: s.ahead,
            ..LateFlip::default()
        }
    }
}

/// The late-flip debug ring, taken ([`SwapMachine::take_late_flips`]): the
/// flips the boundaries noted since the last take, and how many a full ring
/// dropped — counted, never dropped silently.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LateLog {
    pub flips: Vec<LateFlip>,
    pub dropped: u64,
}

/// The most late flips the ring holds; past it the ring counts.
const LATE_RING: usize = 64;

/// The boundaries' late flips ([`PassReport::late`]): the first
/// [`LATE_RING`] of them since the last take, a full ring counting the rest.
#[derive(Default)]
struct LateRing {
    flips: Vec<LateFlip>,
    dropped: u64,
}

impl LateRing {
    fn note(&mut self, f: LateFlip) {
        if self.flips.len() >= LATE_RING {
            self.dropped += 1;
        } else {
            self.flips.push(f);
        }
    }

    fn take(&mut self) -> LateLog {
        LateLog {
            flips: std::mem::take(&mut self.flips),
            dropped: std::mem::take(&mut self.dropped),
        }
    }
}

/// Why a dropped machine leaked its shared state ([`Leak`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeakReason {
    /// A lane thread was still inside the source past the deadline.
    Join,
    /// The copies waiting on staging words could not be let through.
    Release,
    /// The copy stream did not drain within the deadline.
    Drain,
    /// The copy stream's query returned a driver error: a sticky fault of
    /// the context, not a wait.
    Fault,
}

impl LeakReason {
    /// The reason as the `residency leak` record's word.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            LeakReason::Join => "join",
            LeakReason::Release => "release",
            LeakReason::Drain => "drain",
            LeakReason::Fault => "fault",
        }
    }
}

/// What a dropped machine leaked rather than free under a copy or a thread
/// that may still use it: the staging ring's and the staging words' pinned
/// bytes, and with them the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leak {
    pub reason: LeakReason,
    /// The driver error's `CUresult` on a fault ([`Leak::fault`]), kept for
    /// the `residency leak` record: the one fact of the fault the driver
    /// already reported. `None` on every other reason, which names no driver
    /// error.
    pub code: Option<u32>,
    pub ring_bytes: u64,
    pub words_bytes: u64,
}

impl Leak {
    /// The leak for the driver error the copy stream's query returned at a
    /// drop: the reason `fault` with the error's `CUresult` as `code`, so
    /// the record names which fault, not only that there was one. The
    /// driver's own text it asks the context for at print time, which a
    /// faulted context may not answer; the code it already gave. A drain's
    /// error is a driver error always (the poll builds it from the query),
    /// so a codeless fault is an error of another kind, which that path
    /// cannot make.
    #[must_use]
    pub fn fault(e: &GpuError, ring_bytes: u64, words_bytes: u64) -> Leak {
        Leak {
            reason: LeakReason::Fault,
            code: match e {
                GpuError::Driver { source, .. } => Some(source.0),
                _ => None,
            },
            ring_bytes,
            words_bytes,
        }
    }
}

/// Where a dropped machine reports a leak; set once a process.
static LEAK_SINK: OnceLock<fn(&Leak)> = OnceLock::new();

/// Report every leak of a dropped machine to `sink` (the binaries' `residency
/// leak` record). Unset, the drop names the leak on stderr. `false` when a
/// sink is set already.
pub fn set_leak_sink(sink: fn(&Leak)) -> bool {
    LEAK_SINK.set(sink).is_ok()
}

/// Where a reset's wall went ([`SwapMachine::reset`], read after it through
/// [`SwapMachine::last_reset_phases`]): each phase's host wall and what it handled, so a reset
/// that costs more than its bytes over the link says which phase did. A measurement kept beside
/// the reset, never an input to it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResetPhases {
    /// The copy stream drained before anything changed.
    pub drain_in: Duration,
    /// Flips in flight cancelled and the live experts off the seed sent to the host
    /// (`prepare_victim`, the host send, the map words, the slot freed), with how many were sent.
    pub send_back: Duration,
    pub sent: usize,
    /// The seed experts copied back, the host thread's issue of the copies (ring ticket, lane
    /// hand-off, the stream's waits and copies), beside the drains between batches of
    /// [`RING_SLOTS`]: `copy_issue` without the drains, `copy_drain` the drains' waits, `drains`
    /// how many, `copies` and `copy_bytes` what they moved.
    pub copy_issue: Duration,
    pub copy_drain: Duration,
    pub drains: usize,
    pub copies: usize,
    pub copy_bytes: u64,
    /// The lane's own stamps of those copies summed: the time its threads spent reading the
    /// experts' bytes from the host source into the staging ring. A sum over threads, so it can
    /// pass the wall; 0 where a job's stamps were gone.
    pub lane_read: Duration,
    /// The copied experts live in the host map, the ledger and the card's copy, the host pages
    /// released (`released` of them, whose bytes the report counts), the rule at its seed, every
    /// layer's maps checked.
    pub commit: Duration,
    pub released: usize,
    /// The whole reset.
    pub total: Duration,
}

/// Where a fill's wall went ([`SwapMachine::fill_bytes`], read through
/// [`SwapMachine::last_fill_phases`]): the search for the largest `k`, the refusals checked before
/// the first change, the pages backed again (`restore_stacks` over every layer: the memory mapped
/// and its zeroing enqueued), and the rule and ledger changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FillPhases {
    pub plan: Duration,
    pub check: Duration,
    pub back: Duration,
    /// `restore_stacks` calls made (a layer each) and the device bytes they backed.
    pub back_calls: usize,
    pub back_bytes: u64,
    pub commit: Duration,
    pub total: Duration,
}

/// What a reset did ([`SwapMachine::reset`]), for the `residency reset`
/// record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResetReport {
    /// Flips in flight the reset cancelled.
    pub cancelled: usize,
    /// Experts copied back onto the card.
    pub copies: usize,
    /// Entries of the live map that differ from the seed after the reset:
    /// experts live and not in the seed, plus seed experts not live.
    pub diff: usize,
    /// Host bytes released ([`SwapSource::release_host`]): the seed experts
    /// back on the card, and the victims of cancelled flips, which stay on
    /// it.
    pub dropped_bytes: u64,
}

/// What one tail release did ([`SwapMachine::release_tail`]): the victims'
/// ids, coldest first (the rule's order), the pack's moves each
/// `(id, from, to)`, the withdrawn slot range, and the device bytes the
/// layer's stacks gave back ([`SwapSource::release_stacks`]; every page of the
/// tail that held memory, 0 for plain stacks).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Released {
    pub victims: Vec<u32>,
    pub moves: Vec<(u32, u32, u32)>,
    pub withdrawn: Range<usize>,
    pub freed_bytes: u64,
}

/// What [`SwapMachine::free_bytes`] did: the `k` slots released on every
/// machine layer that has stacks, the device bytes that gave back in all, and
/// each layer's release.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Freed {
    pub k: usize,
    pub bytes: u64,
    pub layers: Vec<(usize, Released)>,
}

/// What [`SwapMachine::fill_bytes`] restored: `k` slots a layer, the device
/// bytes their pages took, and per layer the bytes backed there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filled {
    pub k: usize,
    pub bytes: u64,
    pub layers: Vec<(usize, u64)>,
}

/// What a prompt call asks of the machine ([`SwapMachine::begin_call`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallCfg {
    /// The least count an admitted expert has in a pick's counts.
    pub floor: u32,
}

/// Which of a pick's victims the host must serve from resident pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Victims {
    /// Every one, since the call's next rows may route to it: a pick with one
    /// the host cannot serve is refused whole ([`GpuError::Unresident`]).
    Resident,
    /// The ones a counted row reached: a flip whose victim is not resident once
    /// its pages are read in again is dropped, the victim kept on the card. One
    /// no counted row reached goes as it is, its pages not read in
    /// ([`CallPick::unread`]). For the pick behind a call's last row, whose
    /// counts say that the text after it seldom routes there: the file is read
    /// when it does. A plan that pages experts through the file's mapping alone
    /// holds none of its card's experts on the host, so a pick that asks for
    /// every victim admits nothing there.
    Reached,
    /// Every one, as it is: a flip whose victim is not resident now is dropped,
    /// and nothing is read in for it. One the NVMe tier pages is resident while
    /// its arena holds it, as no expert on the card is. For a pick that moves
    /// what pays back within a few tokens, which a read from the drive never
    /// does.
    Held,
}

/// What one pick did ([`SwapMachine::call_pick`]), for the `call stream`
/// record.
#[derive(Clone, Debug, Default)]
pub struct CallPick {
    pub layer: usize,
    /// Experts admitted, each in place of a pool resident sent to the host.
    pub admitted: usize,
    /// Pool residents the pick wanted and kept, and the victims it kept for
    /// their pages ([`Victims::Reached`]).
    pub kept: usize,
    /// Victims sent to the host whose pages the host set does not hold resident,
    /// read from the file when a row routes to them ([`Victims::Reached`]).
    pub unread: usize,
    /// Flips the pick chose and did not make, their victims not resident on the
    /// host ([`Victims::Reached`], [`Victims::Held`]); counted in `kept` too.
    pub dropped: usize,
    /// Bytes the admitted experts' copies move.
    pub bytes: u64,
    /// The admitted experts' summed counts: the columns that leave the host
    /// union for the card.
    pub admit_cols: u64,
    /// The victims' summed counts: the columns that move back to the host
    /// union, the pool residents the admits displace.
    pub victim_cols: u64,
    /// The pick's input: FNV-1a 64 over its counts (each a little-endian
    /// `u32`, expert order). Two calls whose picks differ at a layer with
    /// equal digests differ in the card set they picked from, not the ids.
    pub counts: u64,
    /// Host microseconds the pick took: the choice, the jobs, the copy
    /// stream's enqueues and the words.
    pub pick_us: u64,
    /// Of those, host microseconds it waited for the lane to take
    /// in enough of the call's earlier jobs.
    pub backlog_us: u64,
    /// Host microseconds from this pick's start to the lane's staging of
    /// the layer's last outstanding pick job — the whole copy,
    /// the backlog jobs beside the union included, so at or past `pick_us`.
    /// 0 until the call's end reads it back
    /// ([`SwapMachine::fill_staged_us`]): a pick that moved nothing, or one
    /// no machine measured, carries 0 and the record leaves the part out.
    pub staged_us: u64,
    /// The least count the pick admitted ([`CallCfg::floor`]), as this pick
    /// found it; 0 when the pick was refused and no floor was read.
    pub floor: u64,
    /// The pick's backlog bound: the most of the call's jobs the staging
    /// thread may leave unstaged when the pick issues another
    /// ([`SwapMachine::call_backlog`], or the call's own
    /// [`SwapMachine::set_call_backlog`]); 0 when the pick was refused.
    pub backlog: u64,
    /// 1 when the pick admitted from the no-probe floor (the stream floor a
    /// load whose lane probe never ran admits from), 0 from a measured rule.
    pub fallback: u32,
    /// 1 when this is the nothing of a pick the machine refused (a victim
    /// the host could not serve from resident pages), so `kept` 0 means the
    /// pick never ran, not that it kept no pool.
    pub refused: u32,
    /// The pick's landing batches, a GEMM batch each ([`LandBatch`]): the
    /// leading one the layer's live slots (no copy lands in them), then the
    /// admits' slots in slot order, a third of them a batch. The layer's
    /// card route waits each batch's event before the GEMM batch over its
    /// slots, so the copies and the GEMMs pipeline.
    pub land: Vec<LandBatch>,
    /// The pick's start in the staging stamps' epoch
    /// ([`Shared::epoch`]), for `staged_us`'s late read; 0 without one.
    pub(crate) pick_at_ns: u64,
}

impl CallPick {
    /// The pick that admits nothing at layer `layer` from `counts`: what a
    /// pick the machine refused stands for, every expert where it was —
    /// `refused` marks it, so its empty halves do not read as a choice.
    #[must_use]
    pub fn nothing(layer: usize, counts: &[u32]) -> CallPick {
        CallPick {
            layer,
            counts: counts_digest(counts),
            refused: 1,
            ..CallPick::default()
        }
    }
}

/// What a call did ([`SwapMachine::end_call`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallReport {
    /// Picks that admitted at least one expert.
    pub picks: usize,
    pub admitted: usize,
    pub bytes: u64,
    pub pick_us: u64,
    pub backlog_us: u64,
    /// Whether the call's placement stays for the passes after it.
    pub kept: bool,
    /// Experts copied back onto the card when it did not.
    pub restored: usize,
    /// Host microseconds the end took.
    pub end_us: u64,
    /// Host microseconds the walk spent in the call's return before the end
    /// ([`SwapMachine::return_layer`], [`SwapMachine::return_pump`]): the
    /// pairing, the words and the copies' enqueues, and the pump's waits for
    /// the lane; 0 when the whole return ran at the end.
    pub return_us: u64,
    /// Experts found not host-resident once their pages were read in again
    /// in the call (`host_serves`): a pick's victim, whose pick was refused
    /// and admitted nothing, or an admitted expert the end sent back all
    /// the same, the host serving it from the file; the last of them by
    /// name.
    pub unresident: Unresidents,
}

/// An open call: what it asked, each layer's card set at its start (in the
/// rule's layer numbering, ascending ids), and its sums so far.
struct Call {
    cfg: CallCfg,
    /// The pick path's backlog bound ([`SwapMachine::wait_backlog`]): the
    /// machine's own until a caller narrows it
    /// ([`SwapMachine::set_call_backlog`]); the boundary path never reads
    /// it. The call's own: a new call starts at the machine's.
    backlog: u64,
    start: Vec<Vec<u32>>,
    report: CallReport,
    /// The flush as the call found it.
    flush_was: bool,
}

/// The return of a call not kept, layer by layer, as the walk asks for it
/// ([`SwapMachine::return_layer`]) and the end finishes it: per layer of the
/// map whether its return was asked, its copies not yet issued and whether
/// its return-landed event was recorded; the copies not yet issued in the
/// order asked; every returned copy and the rule's undo flips, for the end.
#[derive(Default)]
struct Returns {
    asked: Vec<bool>,
    left: Vec<usize>,
    recorded: Vec<bool>,
    pending: std::collections::VecDeque<(usize, u32, u32, Gate)>,
    back: Vec<(usize, u32, u32)>,
    undo: Vec<Flip>,
    us: u64,
}

impl Returns {
    /// A call's empty return over `layers` layers of the map.
    fn open(&mut self, layers: usize) {
        for v in [&mut self.asked, &mut self.recorded] {
            v.clear();
            v.resize(layers, false);
        }
        self.left.clear();
        self.left.resize(layers, 0);
        self.pending.clear();
        self.back.clear();
        self.undo.clear();
        self.us = 0;
    }

    /// Whether the walk asked for any layer's return.
    fn any(&self) -> bool {
        self.asked.iter().any(|&a| a)
    }
}

/// The most of a call's jobs the lane may hold unstaged when the walk issues
/// another return copy ([`SwapMachine::return_pump`]): the layer's pick
/// issues its own copies behind at most this many.
const RETURN_AHEAD: u64 = RING_SLOTS as u64;

/// Where a copy's wait for the readers of its slot comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    /// This boundary's event, enqueued once for every copy issued behind it.
    Boundary,
    /// Enqueued by the caller already (a call's pick: the layer's reader
    /// event).
    Waited,
    /// Enqueued already by the call's return of the layer
    /// ([`SwapMachine::return_layer`]: the layer's last reader event); a
    /// return's job carries no pick stamp.
    Returned,
}

/// The card copies of the tiers' place views a lending machine writes, one per
/// tier the map names ([`SlotMap::tier_copies`]).
type TierViews = Vec<Option<Arc<DeviceTensor<u32>>>>;

/// The shape a machine is built for.
#[derive(Clone, Debug)]
pub struct MachineCfg {
    /// The rule's parameters; `spares` is each layer's free slots and
    /// `delay` must be 1 or more (a copy needs a pass to land in).
    pub params: SwapParams,
    /// Per layer of the map, the seed experts never a victim.
    pub pinned: Vec<usize>,
    /// Ids a row routes a layer, 1 to [`TALLY_TOP_K`].
    pub top_k: usize,
    /// The most rows one pass runs.
    pub max_rows: usize,
    /// Layers of the map no pass routes (a draft layer whose experts the
    /// host serves beside the chain): each has no card slot, a note of it is
    /// refused by name, and a kept row needs none of it
    /// ([`runtime::swaprule::SwapRule::with_unrouted`]). Empty for a load
    /// whose passes route every layer of its map.
    pub unrouted: Vec<usize>,
    /// The bound on every host wait the machine makes: a wait past it is a
    /// named error, never a hang. Each wait is counted from the call that
    /// makes it, and a landing's or a reset's wait includes the rest of the
    /// engine stream's pass before the boundary event its copies wait on, so
    /// the bound must be longer than the longest pass plus one expert's
    /// preparation and staging.
    pub deadline: Duration,
    /// The machine lends the experts homed on a tier to the stage card
    /// ([`NODE_LEND`]): `Some(false)` leaves them where the load put them,
    /// `Some(true)` lends or refuses by name, `None` (unset) lends where the
    /// map allows it ([`SwapMachine::lend_tables`]) and leaves them
    /// otherwise.
    pub lend: Option<bool>,
}

/// The machine's view of a load's map ([`SwapMachine::new`]): per layer, the
/// stage card's experts in slot order, the tier's experts, and the pinned
/// count; the experts the spare slots give up.
struct Layout {
    order: Vec<Vec<u32>>,
    tier: Vec<Vec<u32>>,
    pinned: Vec<usize>,
    freed: Vec<(usize, u32)>,
    /// Per layer, the slots past the live experts the stacks are reserved
    /// for: withdrawn until a fill restores them.
    withdrawn: Vec<usize>,
    /// Per layer, the experts the seed list ranks past the live ones so a fill can grow the
    /// rule's card set bound ([`seed_tail`]); empty where nothing is withdrawn.
    tail: Vec<Vec<u32>>,
}

/// A flip live at a boundary as the ledger holds it.
#[derive(Clone, Copy, Debug)]
struct Landing {
    layer: usize,
    slot: u32,
    admit: u32,
    victim: u32,
    event: usize,
    job: u64,
}

/// The residency machine over one stage card's slot map.
///
/// Field order is drop order: the lane's threads are stopped and joined in
/// `Drop` before the ring and the words they read are freed.
pub struct SwapMachine {
    rule: SwapRule,
    ledger: SlotLedger,
    layers: Range<usize>,
    n_expert: usize,
    rule_shape: Shape,
    /// The stage card's copy of the map: the words a boundary writes.
    view: sys::CUdeviceptr,
    copy: Arc<CudaStream>,
    /// Recorded on the engine stream at every boundary: a copy into a slot
    /// freed at or before it waits for it.
    boundary_event: CudaEvent,
    /// The copy stream already waits for the last record of
    /// `boundary_event`: one wait serves every copy issued behind it.
    copy_waits_boundary: bool,
    /// Per flip in flight, the copy stream's event and the flip's job;
    /// `free` lists the idle.
    events: Vec<CudaEvent>,
    event_job: Vec<u64>,
    /// Per flip in flight, the boundary that issued it, for the late-flip
    /// ring ([`LateFlip::issued_at`]).
    event_at: Vec<u64>,
    /// The boundaries' late flips ([`PassReport::late`]), for
    /// [`SwapMachine::take_late_flips`].
    late: LateRing,
    /// The bytes of the experts the map words put on the stage card and
    /// sent back to the host since the machine's start
    /// ([`SwapMachine::moved_bytes`]).
    moved: (u64, u64),
    free: Vec<usize>,
    /// Jobs issued: job `n` stages through [`ring_ticket`]`(n)`.
    jobs_issued: u64,
    /// The boundary planned last; `None` until the first.
    planned: Option<u64>,
    /// A boundary made ahead of its pass ([`SwapMachine::boundary_ahead`])
    /// that no launch has taken yet ([`SwapMachine::take_ahead`]).
    ahead: Option<u64>,
    /// The rule's flips land at the boundary after the one that makes them
    /// ([`SwapParams::delay`] of 1).
    lands_next: bool,
    kept: KeptRows,
    /// Host microseconds the last pass's end took (the fold into the rule),
    /// for the next boundary's report.
    end_us: u64,
    ops: Vec<sys::CUstreamBatchMemOpParams>,
    changed: Vec<(usize, u32, u32)>,
    /// The machine lends the experts homed on a tier to the stage card
    /// ([`MachineCfg::lend`]).
    lend: bool,
    /// Per tier: the card copy of its view the machine writes as an expert
    /// is lent or comes home ([`SlotMap::tier_places`]); `None` for a tier no
    /// reader made one for.
    tier_views: TierViews,
    /// The words queued for the tiers' copies: (layer, id, tier, entry),
    /// written with the card's ([`SwapMachine::write_changed`]).
    tier_changed: Vec<(usize, u32, usize, u32)>,
    /// The error that broke the machine, named in every later refusal.
    broken: Option<String>,
    /// The experts `host_serves` found not host-resident since a report
    /// last took them: the next boundary's, or the open call's end's.
    unresident: Unresidents,
    /// The experts sent to the host not host-resident, followed until
    /// resident again or off the host ([`SwapMachine::recheck`]).
    faulted: Vec<Faulted>,
    /// Per layer of the map: a call's landed event (on the copy stream,
    /// after a pick's copies) and reader event (on the engine stream, after
    /// the call's last read of the layer's slots); the open call.
    call_landed: Vec<CudaEvent>,
    call_read: Vec<CudaEvent>,
    /// Per layer of the map, the open call's return-landed event: on the copy
    /// stream after the last copy of the layer's return.
    call_returned: Vec<CudaEvent>,
    /// The open call's return as the walk asked for it.
    ret: Returns,
    call: Option<Call>,
    /// The prompt call that ended since the boundary last reported one: the
    /// flips it picked, for that boundary's pass report.
    call_picked: Option<usize>,
    picks: Vec<Flip>,
    /// The pick's landing batches' map rows and events ([`LandRows`]).
    land: LandRows,
    /// The experts the machine's thread read in again since a boundary last
    /// took them (`host_serves`).
    rereads: Rereads,
    /// Where the last reset's and the last fill's wall went
    /// ([`SwapMachine::last_reset_phases`], [`SwapMachine::last_fill_phases`]).
    reset_phases: ResetPhases,
    fill_phases: FillPhases,
    lane: Lane,
    shared: Arc<Shared>,
}

/// Operations one stream memory batch carries at most.
const BATCH_OPS: usize = 128;

impl SwapMachine {
    /// The machine over `slots`, the stage card's map, whose copy on the card
    /// is `view` (`layers × n_expert` words, row by row as
    /// [`SlotMap::stage_view`]), for the stacks `source` names; `stream` is
    /// the engine stream. Each layer's seed is its stage card experts in slot
    /// order, the map's capacity = live; its last `params.spares` go to the
    /// host now (their slots free) and its first `pinned[l]` are never a
    /// victim; its tier experts stay where they are. A layer with no card
    /// slot takes no part. `view` and the stacks stay allocated and in place
    /// until the machine is dropped and its copy stream has drained.
    ///
    /// A rule whose flips land at the next boundary makes no more of them a plan
    /// than their bytes allow ([`landing_cap`]).
    ///
    /// A layer whose stage card capacity passes its live count has its slots
    /// past the live ones withdrawn from the start (`SlotMap::reserve_card`:
    /// the stacks reserved for a fill, [`SwapMachine::fill_bytes`]).
    /// Refused by name: a layer whose live experts are not its first slots,
    /// a layer with live card slots fewer than `pinned + spares + 1`, a
    /// delay of 0, a pinned list of another length, a view of another
    /// length, a `top_k` of 0 or past [`TALLY_TOP_K`], and a part not a
    /// whole number of words. A freed expert the host does not serve from
    /// resident pages once its pages are read in again goes to the host all
    /// the same (`send_on`): the host serves it from the file, and the
    /// first boundary's report counts it and follows it
    /// ([`PassReport::unresident`], [`PassReport::faulting`]).
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        slots: &mut SlotMap,
        view: &DeviceBuffer<u32>,
        source: Arc<dyn SwapSource>,
        mut cfg: MachineCfg,
    ) -> Result<SwapMachine, GpuError> {
        const WHAT: &str = "SwapMachine::new";
        let layers = slots.layers();
        let n_expert = slots.n_expert();
        if cfg.params.delay == 0 {
            return Err(GpuError::shape(
                WHAT,
                "a live delay of 0: a flip's copy needs a pass to land in",
            ));
        }
        if cfg.top_k == 0 || cfg.top_k > TALLY_TOP_K {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "top-{}: a tally holds 1 to {TALLY_TOP_K} ids a row",
                    cfg.top_k
                ),
            ));
        }
        if cfg.pinned.len() != layers.len() || view.len() != layers.len() * n_expert {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} pinned counts and a view of {} words for layers {layers:?} of {n_expert} \
                     experts",
                    cfg.pinned.len(),
                    view.len()
                ),
            ));
        }
        // A ring slot holds any layer's expert, so it is sized by the widest:
        // the layers whose parts differ (a layer's stacks of another type)
        // stage at their own offsets and never fill the slot.
        let mut slot_bytes = 0usize;
        let mut parts_named = false;
        for l in layers.clone() {
            let parts = source.part_bytes(l);
            if parts.is_empty() {
                continue;
            }
            parts_named = true;
            if parts.iter().any(|&b| b == 0 || b % 4 != 0) {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {l}: expert parts of {parts:?} bytes: each a nonzero multiple \
                             of 4"
                    ),
                ));
            }
            slot_bytes = slot_bytes.max(parts.iter().sum());
        }
        if !parts_named {
            return Err(GpuError::shape(
                WHAT,
                "no layer of the map names expert parts: the source holds no stacks the machine \
                 could move",
            ));
        }
        let layout = SwapMachine::layout(slots, &cfg.pinned, cfg.params.spares)?;
        let (lend, tier_views) = SwapMachine::lend_tables(slots, cfg.lend)?;
        let mut unrouted = Vec::with_capacity(cfg.unrouted.len());
        for &l in &cfg.unrouted {
            let cap = match layers.contains(&l) {
                true => slots.capacity(l)?,
                false => 0,
            };
            if !layers.contains(&l) || cap != 0 {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {l} listed as routed by no pass: it must be a layer of the map \
                         {layers:?} with no card slot, and holds {cap}"
                    ),
                ));
            }
            unrouted.push(l - layers.start);
        }
        let rereads = Rereads::default();
        let mut unresident = Unresidents::default();
        let mut faulted = Vec::new();
        for &(l, id) in &layout.freed {
            if source.paged(l, id) {
                continue;
            }
            source.prepare_victim(l, id)?;
            send_on(
                &*source,
                &rereads,
                (&mut unresident, &mut faulted),
                l,
                id,
                HostSite::Load,
            )?;
        }
        if cfg.params.delay == 1 {
            let expert = (layers.clone())
                .map(|l| source.part_bytes(l).iter().sum())
                .max()
                .unwrap_or(0);
            cfg.params.cap = landing_cap(cfg.params.cap, expert);
        }
        let rule = SwapMachine::rule_of(&layout, &cfg, n_expert, &unrouted, lend)?;
        let events = (0..layers.len() * cfg.params.spares)
            .map(|_| ctx.new_event_with_flags(None))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ledger = SlotLedger::of_map(slots)?;
        for (l, &reserved) in layers.clone().zip(&layout.withdrawn) {
            let row = ledger.row_mut(l);
            let at = row.len() - reserved;
            row[at..].fill(SlotState::Withdrawn);
        }
        let copy = crate::role_stream(ctx, crate::StreamRole::Background)?;
        let boundary_event = ctx.new_event_with_flags(None)?;
        let call_landed = (0..layers.len())
            .map(|_| ctx.new_event_with_flags(None))
            .collect::<Result<Vec<_>, _>>()?;
        let call_read = (0..layers.len())
            .map(|_| ctx.new_event_with_flags(None))
            .collect::<Result<Vec<_>, _>>()?;
        let call_returned = (0..layers.len())
            .map(|_| ctx.new_event_with_flags(None))
            .collect::<Result<Vec<_>, _>>()?;
        let land = LandRows::new(stream, layers.len(), n_expert)?;
        // The lane starts last: from here the machine's drop owns it, and
        // nothing can fail between. A lending machine's lane also starts the
        // threads that hint the expert reads it issues.
        let (shared, lane) = lane::start(ctx, source, slot_bytes, cfg.deadline, layers.end, lend)?;
        let mut m = SwapMachine {
            rule,
            ledger,
            rule_shape: Shape {
                experts: n_expert,
                top_k: cfg.top_k,
                max_rows: cfg.max_rows,
            },
            layers,
            n_expert,
            view: view.cu_deviceptr(),
            copy,
            boundary_event,
            copy_waits_boundary: false,
            free: (0..events.len()).rev().collect(),
            event_job: vec![0; events.len()],
            event_at: vec![0; events.len()],
            late: LateRing::default(),
            moved: (0, 0),
            events,
            jobs_issued: 0,
            planned: None,
            ahead: None,
            lands_next: cfg.params.delay == 1,
            end_us: 0,
            kept: KeptRows::prefix(0),
            ops: Vec::with_capacity(BATCH_OPS),
            changed: Vec::new(),
            lend,
            tier_views,
            tier_changed: Vec::new(),
            broken: None,
            unresident,
            faulted,
            call_landed,
            call_read,
            call_returned,
            ret: Returns::default(),
            call: None,
            call_picked: None,
            picks: Vec::new(),
            land,
            rereads,
            reset_phases: ResetPhases::default(),
            fill_phases: FillPhases::default(),
            lane,
            shared,
        };
        for &(l, id) in &layout.freed {
            let s = slots.evict(l, id)?;
            if let Slot::Card(s) = s {
                m.ledger.row_mut(l)[s as usize] = SlotState::Spare;
            }
            m.changed.push((l, id, HOST));
        }
        m.write_changed(stream)?;
        drain_within(
            stream,
            m.shared.deadline,
            "SwapMachine::new: the engine stream after the spare slots' words",
        )?;
        Ok(m)
    }

    /// The seed, tier and freed experts of each layer of `slots`, `pinned`
    /// and `spares` a layer; the load's map shapes [`SwapMachine::new`]
    /// refuses are refused here.
    fn layout(slots: &SlotMap, pinned: &[usize], spares: usize) -> Result<Layout, GpuError> {
        const WHAT: &str = "SwapMachine::new";
        let layers = slots.layers();
        let n_expert = slots.n_expert();
        let mut out = Layout {
            order: Vec::with_capacity(layers.len()),
            tier: Vec::with_capacity(layers.len()),
            pinned: Vec::with_capacity(layers.len()),
            freed: Vec::new(),
            withdrawn: Vec::with_capacity(layers.len()),
            tail: Vec::with_capacity(layers.len()),
        };
        for (i, l) in layers.enumerate() {
            let (cap, live) = (slots.capacity(l)?, slots.on_card(l)?);
            if cap < live {
                return Err(GpuError::shape(
                    WHAT,
                    format!("layer {l}: {live} live experts in {cap} slots"),
                ));
            }
            // The live experts fill the slots from 0 (`SlotMap::of_plan`); the
            // slots past them are the reserve a fill restores, and hold no expert.
            let mut order = vec![HOST; cap];
            let mut tier = Vec::new();
            for id in 0..n_expert as u32 {
                match slots.slot(l, id) {
                    Some(Slot::Card(s)) => order[s as usize] = id,
                    Some(Slot::Tier { .. }) => tier.push(id),
                    Some(Slot::Host) | None => {}
                }
            }
            if order[..live].contains(&HOST) || order[live..].iter().any(|&id| id != HOST) {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {l}: {live} live experts in {cap} slots are not its first {live}; \
                         the load's map holds a gap"
                    ),
                ));
            }
            order.truncate(live);
            out.tail
                .push(seed_tail(n_expert, &order, &tier, cap - live));
            out.tier.push(tier);
            out.withdrawn.push(cap - live);
            if live == 0 {
                out.order.push(Vec::new());
                out.pinned.push(0);
                continue;
            }
            if live < pinned[i] + spares + 1 {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {l}: {live} card slots for {} pinned, {spares} spare and one that \
                         moves",
                        pinned[i]
                    ),
                ));
            }
            out.freed
                .extend(order[live - spares..].iter().map(|&id| (l, id)));
            out.order.push(order);
            out.pinned.push(pinned[i]);
        }
        Ok(out)
    }

    /// The rule over `layout`: each layer's seed its slot order, its card set
    /// the seed less its spares, its tier experts away, the layers
    /// `unrouted` (the rule's numbering) routed by no pass.
    fn rule_of(
        layout: &Layout,
        cfg: &MachineCfg,
        n_expert: usize,
        unrouted: &[usize],
        lend: bool,
    ) -> Result<SwapRule, GpuError> {
        // The seed lists past the live experts hold the ranks a fill's slots take; the card
        // set stays the first `capacity` of them.
        let ranked: Vec<Vec<u32>> = layout
            .order
            .iter()
            .zip(&layout.tail)
            .map(|(o, t)| o.iter().chain(t).copied().collect())
            .collect();
        let seed: Vec<&[u32]> = ranked.iter().map(Vec::as_slice).collect();
        let away: Vec<&[u32]> = layout.tier.iter().map(Vec::as_slice).collect();
        let capacity: Vec<usize> = layout
            .order
            .iter()
            .map(|o| o.len().saturating_sub(cfg.params.spares))
            .collect();
        let shape = Shape {
            experts: n_expert,
            top_k: cfg.top_k,
            max_rows: cfg.max_rows,
        };
        SwapRule::new_placed(cfg.params, shape, &seed, &capacity, &layout.pinned, &away)
            .and_then(|r| r.with_unrouted(unrouted))
            .and_then(|r| if lend { r.with_lend() } else { Ok(r) })
            .map_err(|e| rule_err("SwapMachine::new", e))
    }

    /// Whether the machine lends, and the card copies of the tiers' views a
    /// lending machine writes ([`SlotMap::tier_copies`]), one per tier the
    /// map names; none when it does not lend. Asked to lend (`Some(true)`),
    /// a tier that holds experts in some layer and has no copy is refused by
    /// name: the handoff would still read those experts' places as the
    /// tier's. Unset (`None`) lends when the map has experts homed on a tier
    /// and every tier that holds some has its copy, and does not lend
    /// otherwise, refusing nothing.
    fn lend_tables(slots: &SlotMap, ask: Option<bool>) -> Result<(bool, TierViews), GpuError> {
        if ask == Some(false) {
            return Ok((false, Vec::new()));
        }
        let views = slots.tier_copies();
        let mut homed_any = false;
        for (tier, view) in views.iter().enumerate() {
            let homed = slots
                .layers()
                .any(|l| slots.on_tier_of(tier, l).is_ok_and(|k| k > 0));
            homed_any |= homed;
            if homed && view.is_none() {
                return match ask {
                    None => Ok((false, Vec::new())),
                    Some(_) => Err(GpuError::shape(
                        "SwapMachine::new",
                        format!(
                            "{NODE_LEND}=1 over tier {tier}, which holds experts and has no card \
                             copy of its places: the machine writes that copy as an expert is lent"
                        ),
                    )),
                };
            }
        }
        match (ask, homed_any) {
            (None, false) => Ok((false, Vec::new())),
            _ => Ok((true, views)),
        }
    }

    /// The staging window word: the lane copies while it is nonzero (a due
    /// job and a flush aside). The step port closes it only while a service
    /// computes a layer's host experts, so the staging memcpy does not take
    /// DRAM from them; a machine nobody gates leaves it at 1.
    #[must_use]
    pub fn window(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.shared.window)
    }

    /// What the machine holds, for the error of an engine wait that ran out
    /// of its bound: the shared state's own rendering
    /// ([`Shared::stall_note`]), which the engine watchdog reads too.
    #[must_use]
    pub(crate) fn stall_note(&self) -> String {
        self.shared.stall_note()
    }

    /// The shared state, for the engine watchdog's stall note
    /// ([`crate::watchdog`]).
    #[must_use]
    pub(crate) fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    /// What the machine's copy lane did since the load: the jobs each of its
    /// threads took, and the most that staged at once of each kind
    /// ([`LaneStats`]).
    #[must_use]
    pub fn lane_stats(&self) -> LaneStats {
        self.shared.lane_stats()
    }

    /// The next boundary a filling flip lands at, mirrored onto the shared
    /// state for a reader that holds no machine ([`Shared::stall_note`]):
    /// stored at the end of the two calls that fill or empty a slot — a
    /// boundary and a reset — so once each.
    fn mirror_landing(&self) {
        let lands = self
            .layers
            .clone()
            .filter_map(|l| self.ledger.row(l))
            .flatten()
            .filter_map(|st| match st {
                SlotState::Filling { live_at, .. } => Some(*live_at),
                _ => None,
            })
            .min();
        self.shared
            .next_landing
            .store(lands.unwrap_or(NO_FLIP_LANDING), Ordering::Relaxed);
    }

    /// The machine's copy stream, for a gate that holds its copies to show
    /// the engine stream waits for them; nothing else enqueues on it.
    #[must_use]
    pub fn copy_stream(&self) -> &CudaStream {
        &self.copy
    }

    /// A tally of this machine's shape for a pass's routed ids
    /// ([`Tally::note`]): the step port's, which [`SwapMachine::end_pass`]
    /// folds.
    #[must_use]
    pub fn tally(&self) -> Tally {
        let r = self.rule_shape;
        Tally::new(
            self.layers.clone(),
            r.top_k,
            r.max_rows,
            self.rule.unrouted().to_vec(),
        )
    }

    /// The slot ledger.
    #[must_use]
    pub fn ledger(&self) -> &SlotLedger {
        &self.ledger
    }

    /// The rule, for a reader of its card sets and flips in flight.
    #[must_use]
    pub fn rule(&self) -> &SwapRule {
        &self.rule
    }

    /// Whether a boundary has opened a pass that no [`SwapMachine::end_pass`]
    /// has ended yet: the next boundary needs that pass's kept rows.
    #[must_use]
    pub fn pass_open(&self) -> bool {
        self.planned == Some(self.rule.passes())
    }

    /// The boundary made ahead of its pass that no launch has taken yet
    /// ([`SwapMachine::boundary_ahead`]), when there is one.
    #[must_use]
    pub fn ahead(&self) -> Option<u64> {
        self.ahead
    }

    /// Refuse `what` while a boundary made ahead waits for its pass's
    /// launch: that pass has not run, so nothing may end it or open another
    /// boundary before it. One wording for every refusal of it.
    pub(crate) fn refuse_if_ahead(&self, what: &'static str) -> Result<(), GpuError> {
        match self.ahead {
            Some(b) => Err(GpuError::protocol(
                what,
                format!(
                    "boundary {b} was made ahead of its pass and no launch has taken it \
                     (SwapMachine::take_ahead): the pass it opened has not run"
                ),
            )),
            None => Ok(()),
        }
    }

    /// The error that broke the machine, when one has.
    #[must_use]
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// Layer `layer`'s seed: its card set at the load less the spares, in
    /// slot order — the rule's ([`SwapRule::seed`]). A layer outside the map
    /// is refused by name.
    pub fn seed(&self, layer: usize) -> Result<Vec<u32>, GpuError> {
        const WHAT: &str = "SwapMachine::seed";
        let l = self.rule_layer(layer, WHAT)?;
        self.rule.seed(l).map_err(|e| rule_err(WHAT, e))
    }

    /// Layer `layer`'s pinned seed experts: its seed's first this many — the
    /// rule's ([`SwapRule::pinned`]). A layer outside the map is refused by
    /// name.
    pub fn pinned(&self, layer: usize) -> Result<usize, GpuError> {
        const WHAT: &str = "SwapMachine::pinned";
        let l = self.rule_layer(layer, WHAT)?;
        self.rule.pinned(l).map_err(|e| rule_err(WHAT, e))
    }

    /// Layer `layer`'s index in the rule, or the refusal of `what`.
    fn rule_layer(&self, layer: usize, what: &'static str) -> Result<usize, GpuError> {
        layer
            .checked_sub(self.layers.start)
            .filter(|&l| l < self.layers.len())
            .ok_or_else(|| {
                GpuError::shape(
                    what,
                    format!(
                        "layer {layer} is outside the machine's layers {:?}",
                        self.layers
                    ),
                )
            })
    }

    fn refuse_if_broken(&self, what: &'static str) -> Result<(), GpuError> {
        match &self.broken {
            Some(why) => Err(GpuError::protocol(
                what,
                format!("the machine is broken and refuses every call: {why}"),
            )),
            None => Ok(()),
        }
    }

    /// Refuse `what` while a prompt call is open: its map moves until
    /// [`SwapMachine::end_call`].
    fn refuse_in_call(&self, what: &'static str) -> Result<(), GpuError> {
        if self.call.is_some() {
            return Err(GpuError::state(what, "no prompt call open (end_call)"));
        }
        Ok(())
    }

    /// `r`, breaking the machine when it is an error: the call made a change
    /// before it failed. `at` names the call, made only on an error.
    fn after_change<T>(
        &mut self,
        r: Result<T, GpuError>,
        at: impl FnOnce() -> String,
    ) -> Result<T, GpuError> {
        if let Err(e) = &r
            && self.broken.is_none()
        {
            self.broken = Some(format!("{}: {e}", at()));
        }
        r
    }

    /// The lane's first failure as `what`'s error, which breaks the
    /// machine; `boundary` names where it was found.
    fn refuse_staging_failure(
        &mut self,
        what: &'static str,
        boundary: Option<u64>,
    ) -> Result<(), GpuError> {
        let Some(f) = self.shared.take_failure() else {
            return Ok(());
        };
        let e = StagingFailed {
            boundary,
            job: f.job,
            layer: f.layer,
            id: f.id,
            error: f.error,
        };
        self.broken = Some(e.to_string());
        Err(GpuError::plan(what, e))
    }

    /// End the pass the last boundary opened: fold `tally`'s `kept` rows
    /// into the rule and clear it. Refused by name, the machine
    /// unchanged: a pass no boundary opened, a tally of another shape or off
    /// ([`SwapMachine::tally`]), a kept row past the pass's rows, a kept row
    /// with a layer not every slot of which was noted, a row with some slots
    /// of a layer noted and not all, and a noted row routing an id twice or
    /// past the experts. A failure of the fold itself breaks the machine.
    pub fn end_pass(&mut self, tally: &mut Tally, kept: KeptRows) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::end_pass";
        let start = Instant::now();
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        self.refuse_if_ahead(WHAT)?;
        if self.planned != Some(self.rule.passes()) {
            return Err(GpuError::state(WHAT, "a boundary before the pass"));
        }
        let r = self.rule_shape;
        if !tally.on
            || tally.layers != self.layers
            || tally.top_k != r.top_k
            || tally.max_rows != r.max_rows
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a tally (on {}) of layers {:?}, top-{}, {} rows for a machine of layers \
                     {:?}, top-{}, {} rows",
                    tally.on,
                    tally.layers,
                    tally.top_k,
                    tally.max_rows,
                    self.layers,
                    r.top_k,
                    r.max_rows
                ),
            ));
        }
        if let Some(row) = kept.past(r.max_rows) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "row {row} of {} rows kept of a pass of at most {}",
                    kept.count(),
                    r.max_rows
                ),
            ));
        }
        self.check_tally(tally, kept, WHAT)?;
        let pass = self.rule.passes();
        let folded = self.fold(tally, kept, WHAT);
        self.after_change(folded, || format!("the end of pass {pass}"))?;
        tally.clear();
        self.kept = kept;
        self.end_us = micros(start);
        Ok(())
    }

    /// `tally` accounts, for each kept row, every slot of every layer
    /// but the ones no pass routes, and for each other row every slot of a
    /// layer or none; a slot is accounted when noted or cut, the cut slots
    /// are the tail and at least one is weighed; every weighed slot names a
    /// distinct id below the experts.
    fn check_tally(&self, t: &Tally, kept: KeptRows, what: &'static str) -> Result<(), GpuError> {
        let n = self.layers.len();
        let full = t.full();
        for row in 0..t.max_rows {
            for (l, &unrouted) in self.rule.unrouted().iter().enumerate().take(n) {
                let cell = row * n + l;
                let mask = t.accounted(cell);
                let layer = self.layers.start + l;
                if mask == 0 && (!kept.keeps(row) || unrouted) {
                    continue;
                }
                if mask != full {
                    let missing: Vec<usize> =
                        (0..t.top_k).filter(|&k| mask & (1 << k) == 0).collect();
                    return Err(GpuError::shape(
                        what,
                        format!(
                            "row {row} at layer {layer}: slots {missing:?} of top-{} not noted \
                             ({} rows kept)",
                            t.top_k,
                            kept.count()
                        ),
                    ));
                }
                if kept.keeps(row) && t.done[cell] + 1 != t.visits[l] {
                    return Err(GpuError::shape(
                        what,
                        format!(
                            "row {row} at layer {layer}: {} visits noted of the pass's {}",
                            t.done[cell] + 1,
                            t.visits[l]
                        ),
                    ));
                }
                let Some(w) = t.weighed(cell) else {
                    return Err(GpuError::shape(
                        what,
                        format!(
                            "row {row} at layer {layer}: slots cut {:#b} of noted {:#b}; the \
                             cut slots must be the tail and one slot must be weighed",
                            t.cut[cell], t.filled[cell]
                        ),
                    ));
                };
                let ids = &t.ids[cell * t.top_k..cell * t.top_k + w];
                for (k, &id) in ids.iter().enumerate() {
                    if id as usize >= self.n_expert || ids[..k].contains(&id) {
                        return Err(GpuError::shape(
                            what,
                            format!(
                                "row {row} at layer {layer}: ids {ids:?}, one past the {} experts \
                                 or twice",
                                self.n_expert
                            ),
                        ));
                    }
                }
            }
        }
        for (i, a) in t.again.iter().enumerate() {
            let twice = t.again[..i]
                .iter()
                .rev()
                .take_while(|b| (b.cell, b.visit) == (a.cell, a.visit))
                .any(|b| b.id == a.id);
            if a.id as usize >= self.n_expert || twice {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "row {} at layer {}, visit {}: id {}, past the {} experts or twice",
                        a.cell / n,
                        self.layers.start + a.cell % n,
                        a.visit,
                        a.id,
                        self.n_expert
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Every fully noted cell of `t` into the rule, then the pass ended at
    /// `kept`'s rows: the rule drops the rows outside the set.
    fn fold(&mut self, t: &Tally, kept: KeptRows, what: &'static str) -> Result<(), GpuError> {
        let n = self.layers.len();
        for row in 0..t.max_rows {
            for l in 0..n {
                let cell = row * n + l;
                if t.accounted(cell) == 0 {
                    continue;
                }
                let Some(w) = t.weighed(cell) else {
                    return Err(GpuError::shape(what, "a cell with no weighed prefix"));
                };
                let ids = &t.ids[cell * t.top_k..cell * t.top_k + w];
                self.rule
                    .observe_weighed(l, row, ids)
                    .map_err(|e| rule_err(what, e))?;
            }
        }
        for a in &t.again {
            self.rule
                .observe_again(a.cell % n, a.cell / n, a.id)
                .map_err(|e| rule_err(what, e))?;
        }
        self.rule.end_pass(kept).map_err(|e| rule_err(what, e))
    }

    /// The boundary before the next pass, on the engine stream `stream`, with
    /// the host map `slots`: the flips live here land (the stream waits for
    /// their copies, the card's copy and `slots` change), this boundary's
    /// event is recorded, then the rule plans and the new flips' copies are
    /// issued. Refused by name, the machine unchanged: a boundary twice with
    /// no pass between, one while a boundary made ahead waits for its launch
    /// ([`SwapMachine::boundary_ahead`]), and a landing job not staged within
    /// the deadline. A landing flip whose victim the host does not serve from
    /// resident pages lands all the same, its copy in place: a victim whose
    /// pages the page cache let go since the lane's prepare is read
    /// in on this thread ([`PassReport::rereads`]), and one still not
    /// resident after it is served from the file, counted and followed
    /// ([`PassReport::unresident`], [`PassReport::faulting`]).
    /// Refused by name, the machine broken: a staging failure, a ledger that
    /// does not hold the flips the rule lands, and any error after the first
    /// change.
    pub fn boundary(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
    ) -> Result<PassReport, GpuError> {
        const WHAT: &str = "SwapMachine::boundary";
        let start = Instant::now();
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        self.refuse_if_ahead(WHAT)?;
        let b = self.rule.passes();
        if self.planned == Some(b) {
            return Err(GpuError::state(WHAT, "a pass since the last boundary"));
        }
        self.refuse_staging_failure(WHAT, Some(b))?;
        let landing = self.landing(b);
        let landing = self.after_change(landing, || format!("boundary {b}"))?;
        let mut report = PassReport {
            boundary: b,
            kept: if b == 0 { 0 } else { self.kept.count() },
            rows: if b == 0 { 0 } else { self.kept.mask() },
            end_us: std::mem::take(&mut self.end_us),
            picked: self.call_picked.take(),
            ..PassReport::default()
        };
        for f in &landing {
            if !self.events[f.event].query()? {
                report.late += 1;
                self.note_late(b, f, start);
            }
            self.shared.due.fetch_max(f.job + 1, Ordering::AcqRel);
        }
        let t0 = Instant::now();
        for f in &landing {
            self.wait_staged(f, WHAT)?;
        }
        report.wait_us = micros(t0);
        self.refuse_staging_failure(WHAT, Some(b))?;
        (report.window_us, report.lane_span_us) = self.landing_span(&landing, start);
        // The flips' copies have landed in their slots: a victim the host
        // does not serve from resident pages goes all the same.
        let lend = self.lend;
        for f in landing
            .iter()
            .filter(|f| !lent(slots, lend, f.layer, f.victim))
        {
            send_on(
                &*self.shared.source,
                &self.rereads,
                (&mut self.unresident, &mut self.faulted),
                f.layer,
                f.victim,
                HostSite::Boundary {
                    admit: f.admit,
                    slot: f.slot,
                },
            )?;
        }
        let changed = self.land_and_plan(b, stream, slots, &landing, &mut report);
        self.after_change(changed, || format!("boundary {b}"))?;
        let faulting = self.recheck(slots);
        report.faulting = self.after_change(faulting, || format!("boundary {b}"))?;
        report.stage_us = self.shared.stage_ns.swap(0, Ordering::Relaxed) / 1000;
        report.prepare_us = self.shared.prepare_ns.swap(0, Ordering::Relaxed) / 1000;
        (report.rereads, report.reread_bytes, report.reread_us) = self.rereads.take();
        report.unresident = std::mem::take(&mut self.unresident);
        report.withdrawn = self.layers.clone().map(|l| self.ledger.withdrawn(l)).sum();
        report.withdrawn_bytes = self
            .layers
            .clone()
            .map(|l| self.shared.source.released_bytes(l))
            .sum();
        self.planned = Some(b);
        self.mirror_landing();
        report.boundary_us = micros(start);
        Ok(report)
    }

    /// [`SwapMachine::boundary`] made ahead of the pass it opens: after the
    /// pass before it was served and ended ([`SwapMachine::end_pass`]), while
    /// the engine stream may still run that pass's last kernels, so the
    /// boundary's host time runs under them. The engine stream's order is a
    /// boundary's at the launch: its waits, the card's words and its event
    /// follow the pass before it and precede the next launch. The pass it
    /// opens takes it exactly once ([`SwapMachine::take_ahead`]); until then
    /// every boundary, end of pass and prompt call is refused by name. Under
    /// a rule whose flips land at the next boundary its jobs stage side by
    /// side until that launch, while no pass computes on the host: staged one
    /// at a time they would run on into the pass's layers. Its refusals are
    /// [`SwapMachine::boundary`]'s.
    pub fn boundary_ahead(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
    ) -> Result<PassReport, GpuError> {
        // Before the boundary issues its first job, and off again when it is
        // refused: then no launch takes it.
        self.shared
            .between
            .store(self.lands_next, Ordering::Release);
        let made = self.boundary(stream, slots);
        if made.is_err() {
            self.shared.between.store(false, Ordering::Release);
        }
        let mut report = made?;
        self.ahead = Some(report.boundary);
        report.ahead = true;
        Ok(report)
    }

    /// The launch of the pass a boundary made ahead opened takes it: the
    /// boundary, once. Refused by name, the machine unchanged: no boundary
    /// made ahead waiting (none was made, or a launch took it already — a
    /// second take), a broken machine and an open call.
    pub fn take_ahead(&mut self) -> Result<u64, GpuError> {
        const WHAT: &str = "SwapMachine::take_ahead";
        // A pass follows, or a refusal: either way the host may compute.
        self.shared.between.store(false, Ordering::Release);
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        let b = self.ahead.ok_or_else(|| {
            GpuError::state(
                WHAT,
                "a boundary made ahead of this pass (SwapMachine::boundary_ahead): none waits, \
                 so none was made or a launch took it already",
            )
        })?;
        if self.planned != Some(b) || self.rule.passes() != b {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "boundary {b} was made ahead, and the machine stands at pass {} planned {:?}",
                    self.rule.passes(),
                    self.planned
                ),
            ));
        }
        self.ahead = None;
        Ok(b)
    }

    /// The bytes of the experts the map words put on the stage card
    /// (promotions) and sent back to the host (demotions) since the
    /// machine's start, an expert counted at its map word's change — its
    /// layer's parts, which every expert of the layer shares.
    #[must_use]
    pub fn moved_bytes(&self) -> (u64, u64) {
        self.moved
    }

    /// The late-flip debug ring, taken ([`LateLog`]): the flips the
    /// boundaries noted since the last take — their identities and the
    /// staging stamps that decompose each one's issue→boundary time — and
    /// how many a full ring dropped. A take empties it.
    pub fn take_late_flips(&mut self) -> LateLog {
        self.late.take()
    }

    /// Flip `f`, found late at boundary `b`, into the debug ring: its
    /// identities and issuing boundary from the machine's books, its terms
    /// from its job's stamps against this boundary's own start
    /// ([`LateFlip::of`]).
    fn note_late(&mut self, b: u64, f: &Landing, start: Instant) {
        let now = lane::since_epoch(self.shared.epoch, start);
        self.late.note(LateFlip {
            layer: f.layer,
            admit: f.admit,
            victim: f.victim,
            issued_at: self.event_at[f.event],
            landed_at: b,
            ..LateFlip::of(self.shared.stamps.of(f.job), now)
        });
    }

    /// Wait, within the deadline, until landing flip `f`'s job is staged or
    /// its failure recorded.
    fn wait_staged(&self, f: &Landing, what: &'static str) -> Result<(), GpuError> {
        let (ring, ticket) = ring_ticket(f.job)?;
        let shared = &self.shared;
        let staged = || shared.staged(ring).load(Ordering::Acquire) >= ticket;
        match shared.wait_until(staged, Some(shared.deadline)) {
            Ok(true) => Ok(()),
            Ok(false) => Err(GpuError::protocol(what, "the lane has stopped")),
            Err(waited) => Err(GpuError::protocol(
                what,
                format!(
                    "layer {}: the victim {} of expert {} was not prepared for the host and its \
                     bytes staged in {waited:?} (deadline {:?})",
                    f.layer, f.victim, f.admit, shared.deadline
                ),
            )),
        }
    }

    /// Every followed expert against `slots`, the map the pass this boundary
    /// opens runs on: one back on the card, or resident again, leaves the
    /// list; every other one that pass serves from the file, one more pass
    /// counted. The ones left, for the report. Nothing to do and nothing
    /// allocated while none is followed.
    fn recheck(&mut self, slots: &SlotMap) -> Result<Faulting, GpuError> {
        let mut refused: Option<GpuError> = None;
        self.faulted.retain_mut(|u| {
            if refused.is_some() {
                return true;
            }
            let gone = match self
                .shared
                .source
                .host_resident(u.expert.layer, u.expert.id)
            {
                Ok(resident) => {
                    slots.slot(u.expert.layer, u.expert.id) != Some(Slot::Host) || resident
                }
                Err(e) => {
                    refused = Some(e);
                    return true;
                }
            };
            if gone {
                false
            } else {
                u.passes += 1;
                true
            }
        });
        if let Some(e) = refused {
            return Err(e);
        }
        Ok(Faulting::of(&self.faulted))
    }

    /// The window and the lane's span of the flips landing at a boundary that
    /// began at `start`: from the earliest of their issues to the boundary
    /// and to the last of their copies staged, in microseconds; 0 and 0 where
    /// no landing flip's stamps are held, or one has not staged.
    fn landing_span(&self, landing: &[Landing], start: Instant) -> (u64, u64) {
        let stamps = landing
            .iter()
            .map(|f| self.shared.stamps.of(f.job))
            .collect::<Option<Vec<_>>>();
        let Some(stamps) = stamps.filter(|st| !st.is_empty() && st.iter().all(|s| s.staged != 0))
        else {
            return (0, 0);
        };
        let first = stamps.iter().map(|s| s.queued).min().unwrap_or(0);
        let last = stamps.iter().map(|s| s.staged).max().unwrap_or(0);
        let now = lane::since_epoch(self.shared.epoch, start);
        (
            now.saturating_sub(first) / 1000,
            last.saturating_sub(first) / 1000,
        )
    }

    /// The flips live at boundary `b` as the ledger holds them, in the rule's
    /// order. The ledger must hold each flip the rule lands there, once.
    fn landing(&self, b: u64) -> Result<Vec<Landing>, GpuError> {
        let mut out = Vec::new();
        let mut want = 0usize;
        for f in self.rule.in_flight().iter().filter(|f| f.live_at <= b) {
            want += 1;
            let layer = f.layer_of(self.layers.start);
            for (slot, st) in self.ledger.row(layer).unwrap_or(&[]).iter().enumerate() {
                if let SlotState::Filling { e, live_at, event } = *st
                    && e == f.admit
                    && live_at == f.live_at
                {
                    out.push(Landing {
                        layer,
                        slot: slot as u32,
                        admit: e,
                        victim: f.evict,
                        event,
                        job: self.event_job[event],
                    });
                }
            }
        }
        if out.len() != want {
            return Err(GpuError::protocol(
                "SwapMachine::boundary",
                format!(
                    "at boundary {b} the rule lands {want} flips and the slot ledger holds {} \
                     filling slots for them",
                    out.len()
                ),
            ));
        }
        Ok(out)
    }

    /// Boundary `b`'s changes, the first on: the engine stream's waits for
    /// the landing copies, the card's copy, the host map, the ledger, the
    /// boundary event, the rule's plan and the new flips' copies; then the
    /// host map, the ledger and the rule agree on every layer the rule
    /// landed.
    fn land_and_plan(
        &mut self,
        b: u64,
        stream: &CudaStream,
        slots: &mut SlotMap,
        landing: &[Landing],
        report: &mut PassReport,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::boundary";
        for f in landing {
            stream.wait(&self.events[f.event])?;
            self.changed.push((f.layer, f.admit, f.slot));
            self.changed.push((f.layer, f.victim, HOST));
            self.queue_tier_words(slots, f.layer, Some(f.admit), Some(f.victim))?;
        }
        self.write_changed(stream)?;
        for f in landing {
            let Slot::Card(freed) = slots.evict(f.layer, f.victim)? else {
                return Err(GpuError::protocol(
                    WHAT,
                    format!(
                        "layer {}: victim {} was not on the stage card",
                        f.layer, f.victim
                    ),
                ));
            };
            admit_card(slots, self.lend, f.layer, f.admit, f.slot)?;
            let row = self.ledger.row_mut(f.layer);
            row[f.slot as usize] = SlotState::Live(f.admit);
            row[freed as usize] = SlotState::Spare;
            self.free.push(f.event);
            // The admitted expert is on the card now, and its copy staged
            // before this boundary: what the host held of it goes.
            let freed_bytes = self.shared.source.release_host(f.layer, f.admit)?;
            report.released += usize::from(freed_bytes > 0);
            report.released_bytes += freed_bytes;
        }
        report.landed = landing.len();
        self.boundary_event.record(stream)?;
        self.copy_waits_boundary = false;
        if b > 0 {
            let made: Vec<Flip> = self.rule.plan(b).map_err(|e| rule_err(WHAT, e))?.to_vec();
            let t0 = Instant::now();
            for f in &made {
                report.bytes += self.issue(b, slots, f)?;
            }
            report.issue_us = micros(t0);
            report.made = made.len();
        }
        for (i, f) in landing.iter().enumerate() {
            if landing[..i].iter().all(|g| g.layer != f.layer) {
                self.agree(f.layer, slots, WHAT)?;
            }
        }
        report.in_flight = self.rule.in_flight().len();
        Ok(())
    }

    /// Issue flip `f`, made at boundary `b`, into its layer's lowest spare
    /// slot, with an event for its landing ([`SwapMachine::copy_into`]). The
    /// bytes it copies.
    fn issue(&mut self, b: u64, slots: &SlotMap, f: &Flip) -> Result<u64, GpuError> {
        const WHAT: &str = "SwapMachine::issue";
        let l = f.layer_of(self.layers.start);
        let spare = self.ledger.spare(l).ok_or_else(|| {
            GpuError::protocol(WHAT, format!("layer {l}: a flip with no spare slot"))
        })?;
        let event = self
            .free
            .pop()
            .ok_or_else(|| GpuError::protocol(WHAT, "more flips in flight than spares"))?;
        self.event_job[event] = self.jobs_issued;
        self.event_at[event] = b;
        // A victim lent from a tier goes home, not to the host: nothing to prepare.
        let victim = Some(f.evict).filter(|&v| !lent(slots, self.lend, l, v));
        let bytes = self.copy_into(slots, l, f.admit, spare, victim, Gate::Boundary)?;
        self.events[event].record(&self.copy)?;
        self.ledger.row_mut(l)[spare as usize] = SlotState::Filling {
            e: f.admit,
            live_at: f.live_at,
            event,
        };
        Ok(bytes)
    }

    /// Hand the lane layer `l`'s expert `id` as a job (preparing
    /// `victim` first), then enqueue on the copy stream, behind the wait for
    /// the slot's readers (`gate`) and the job's staging word, its copy into
    /// slot `spare` of each stack.
    /// Every stack's destination is resolved before anything is enqueued.
    /// The bytes it copies.
    fn copy_into(
        &mut self,
        slots: &SlotMap,
        l: usize,
        id: u32,
        spare: u32,
        victim: Option<u32>,
        gate: Gate,
    ) -> Result<u64, GpuError> {
        const WHAT: &str = "SwapMachine::copy_into";
        let at = slots.slot(l, id);
        if at != Some(Slot::Host) && !(self.lend && matches!(at, Some(Slot::Tier { .. }))) {
            return Err(GpuError::protocol(
                WHAT,
                format!("layer {l}: expert {id} to the card, which the map has on {at:?}"),
            ));
        }
        // Every copy waits on the copy stream for its staging. Behind a
        // window held closed, with no flush, a job stages only once its flip
        // is due, which a later boundary of this host thread makes; so this
        // thread must never enqueue so much behind unstaged jobs that the
        // stream's queue fills and the enqueue blocks. A boundary issues at
        // most the flips the rule keeps in flight (one event each); a reset
        // stages whatever the window says. Past that the call is refused. A
        // prompt call's picks, its walk's return copies and its end's return
        // to the call's start stage whatever the window says too (the call's
        // flush, on until the end has seen every job staged), and are issued
        // only once the lane has taken in all but a bound of the jobs before
        // them ([`SwapMachine::call_backlog`], [`RETURN_AHEAD`]).
        let waiting = self.jobs_issued - self.shared.served.load(Ordering::Acquire);
        if !self.shared.flush.load(Ordering::Acquire) && waiting >= self.events.len() as u64 {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "layer {l} expert {id}: {waiting} copies already wait for staging with no \
                     flush, and a boundary issues at most the {} flips the rule keeps in flight",
                    self.events.len()
                ),
            ));
        }
        let source = Arc::clone(&self.shared.source);
        let parts = source.part_bytes(l);
        let dsts = (0..parts.len())
            .map(|part| source.dest(l, part, spare))
            .collect::<Result<Vec<_>, _>>()?;
        let n = self.jobs_issued;
        let (ring, ticket) = ring_ticket(n)?;
        // The job's issue stamp — the one clock read a job adds — written
        // before the lane can take it, with the copies already ahead.
        self.shared.stamps.issue(
            n,
            lane::since_epoch(self.shared.epoch, Instant::now()),
            waiting,
        );
        let job = Job {
            n,
            layer: l,
            id,
            victim,
            ring,
            ticket,
            stamp: gate == Gate::Waited,
        };
        // A lent expert's bytes are in no resident page: the kernel queues them
        // under the lane's earlier jobs while the lane reads them one at a time.
        if self.lend && matches!(at, Some(Slot::Tier { .. })) {
            self.lane.advise(&self.shared, l, id);
        }
        let d = self.lane.send(job, WHAT)?;
        self.jobs_issued += 1;
        self.shared
            .jobs_issued
            .store(self.jobs_issued, Ordering::Relaxed);
        let copy = Arc::clone(&self.copy);
        if gate == Gate::Boundary && !self.copy_waits_boundary {
            copy.wait(&self.boundary_event)?;
            self.copy_waits_boundary = true;
        }
        dispatch::wait_staged(&copy, &self.shared.words, &d)?;
        let drained = self.shared.words.dev_at((2 * d.ring() + 1) * WORD_STRIDE);
        let mut at = 0usize;
        for (part, (&len, &dst)) in parts.iter().zip(&dsts).enumerate() {
            self.shared
                .ring
                .copy_to_device(d.ring(), at, len, dst, &copy)?;
            source.convert(l, part, dst, &copy)?;
            at += len;
        }
        // SAFETY: ring slot `d.ring()`'s drained word lies in the staging
        // words, which stay allocated until the copy stream has drained (the
        // machine's drop leaks them otherwise).
        unsafe {
            mem_batch(
                &copy,
                &mut [op_write(drained, d.ticket())],
                "swap: ring drained",
            )?;
        }
        Ok(at as u64)
    }

    /// Layer `layer`'s host map, ledger and rule agree, else refused by name:
    /// the map's stage card set is the rule's card set, each `Live(e)` slot
    /// of the ledger is the map's slot of `e`, and the map names no other
    /// slot. Allocation-free.
    fn agree(&self, layer: usize, slots: &SlotMap, what: &'static str) -> Result<(), GpuError> {
        let l = self.rule_layer(layer, what)?;
        for id in 0..self.n_expert as u32 {
            let rule = self.rule.is_live(l, id).map_err(|e| rule_err(what, e))?;
            let map = matches!(slots.slot(layer, id), Some(Slot::Card(_)));
            if rule != map {
                return Err(GpuError::protocol(
                    what,
                    format!(
                        "layer {layer} expert {id}: on the stage card in the host map {map}, in \
                         the rule's card set {rule}"
                    ),
                ));
            }
        }
        let row = self.ledger.row(layer).unwrap_or(&[]);
        let mut live = 0usize;
        for (s, st) in row.iter().enumerate() {
            if let SlotState::Live(e) | SlotState::Landing { e, .. } = *st {
                live += 1;
                if slots.slot(layer, e) != Some(Slot::Card(s as u32)) {
                    return Err(GpuError::protocol(
                        what,
                        format!(
                            "layer {layer}: the ledger holds expert {e} live in slot {s}, the host \
                             map has it on {:?}",
                            slots.slot(layer, e)
                        ),
                    ));
                }
            }
        }
        let on_card = slots.on_card(layer)?;
        if live != on_card {
            return Err(GpuError::protocol(
                what,
                format!(
                    "layer {layer}: the host map names {on_card} stage card slots, the ledger \
                     holds {live} live"
                ),
            ));
        }
        Ok(())
    }

    /// Write the queued changes of the card's copy on `stream`, in stream
    /// order: each (layer, id, entry) one word, its bytes counted as moved
    /// ([`SwapMachine::moved_bytes`]).
    fn write_changed(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        for &(l, _, entry) in &self.changed {
            let bytes: usize = self.shared.source.part_bytes(l).iter().sum();
            if entry == HOST {
                self.moved.1 += bytes as u64;
            } else {
                self.moved.0 += bytes as u64;
            }
        }
        let changed = std::mem::take(&mut self.changed);
        let r = self.write_words(&changed, stream);
        if r.is_err() {
            self.changed = changed;
            return r;
        }
        self.write_tier_words(stream)
    }

    /// The queued words of the tiers' copies onto them on `stream`, in stream
    /// order and behind the card's own ([`SwapMachine::write_changed`]): the
    /// tier's place of a lent expert is [`HOST`], and of one come home its
    /// slot. None counted as moved.
    fn write_tier_words(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::write_tier_words";
        if self.tier_changed.is_empty() {
            return Ok(());
        }
        let words = std::mem::take(&mut self.tier_changed);
        let (n, start) = (self.n_expert, self.layers.start);
        for chunk in words.chunks(BATCH_OPS) {
            self.ops.clear();
            for &(l, id, tier, entry) in chunk {
                let Some(Some(table)) = self.tier_views.get(tier) else {
                    return Err(GpuError::protocol(
                        WHAT,
                        format!("layer {l} expert {id}: tier {tier} has no card copy to write"),
                    ));
                };
                let word = (l - start) * n + id as usize;
                self.ops.push(op_write(
                    table.buf().cu_deviceptr() + 4 * word as u64,
                    entry,
                ));
            }
            // SAFETY: each word is a (layer, expert) of the machine's, inside
            // its tier's copy (a tensor of the map's rows, which `lend_tables`
            // took a share of and the machine keeps allocated).
            unsafe { mem_batch(stream, &mut self.ops, "swap: the tier's map words")? };
        }
        Ok(())
    }

    /// Queue the tiers' copies' words for a move of layer `layer`'s experts
    /// `admit` onto the stage card and `victim` off it, read from `slots`
    /// before the move: an admit homed on a tier is lent, its place there
    /// [`HOST`]; a victim lent goes home, its place its tier slot. The moves
    /// themselves are [`admit_card`] and [`SlotMap::evict`]. A machine that
    /// does not lend queues nothing; a lent victim the map has no tier home
    /// for is refused by name, since its tier word could not be written back.
    fn queue_tier_words(
        &mut self,
        slots: &SlotMap,
        layer: usize,
        admit: Option<u32>,
        victim: Option<u32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::queue_tier_words";
        if !self.lend {
            return Ok(());
        }
        if let Some(a) = admit
            && let Some(Slot::Tier { tier, .. }) = slots.slot(layer, a)
        {
            self.tier_changed.push((layer, a, tier, HOST));
        }
        if let Some(v) = victim
            && slots.is_lent(layer, v)
        {
            let Some(Slot::Tier { tier, slot }) = slots.home(layer, v) else {
                return Err(GpuError::protocol(
                    WHAT,
                    format!(
                        "layer {layer}: expert {v} is lent and the map has no tier slot it came \
                         from"
                    ),
                ));
            };
            self.tier_changed.push((layer, v, tier, slot));
        }
        Ok(())
    }

    /// `words` onto the card's copy on `stream`, in stream order: each
    /// (layer, id, entry) one word, none counted as moved — the pack's moves
    /// within the card ([`SwapMachine::release_tail`]), which copy no expert
    /// on or off it.
    fn write_words(
        &mut self,
        words: &[(usize, u32, u32)],
        stream: &CudaStream,
    ) -> Result<(), GpuError> {
        let (view, n) = (self.view, self.n_expert);
        let start = self.layers.start;
        for chunk in words.chunks(BATCH_OPS) {
            self.ops.clear();
            self.ops.extend(chunk.iter().map(|&(l, id, entry)| {
                let word = (l - start) * n + id as usize;
                op_write(view + 4 * word as u64, entry)
            }));
            // SAFETY: each word is a (layer, expert) of the machine's, inside
            // `view` (its length checked in `new`), which the caller keeps
            // allocated and in place until the machine is dropped
            // ([`SwapMachine::new`]).
            unsafe { mem_batch(stream, &mut self.ops, "swap: the card's map words")? };
        }
        Ok(())
    }

    /// Back to the seed at a quiet boundary, on the engine stream `stream`
    /// with the host map `slots`: the staging drains, the flips in flight are
    /// cancelled, every live expert not in its layer's seed goes to the host
    /// and every seed expert not live is copied back onto the card, the
    /// engine stream waiting for the copies; the host pages of the seed
    /// experts back on the card and of the cancelled flips' victims are
    /// released; the rule returns to its seed, and a boundary made ahead
    /// waiting for its launch goes with the pass it opened, which never ran.
    /// The seed is the set, not the slots: a seed expert live in another slot
    /// than the load gave it stays there, and one copied back takes the lowest
    /// spare slot.
    /// The caller's tally is its own to clear ([`Tally::clear`]). Refused by name, the machine unchanged:
    /// a copy stream that does not drain within the deadline. Refused by
    /// name, the machine broken: a staging failure, an expert sent to the
    /// host the source cannot serve from resident pages, and any error after
    /// the first change.
    pub fn reset(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
    ) -> Result<ResetReport, GpuError> {
        const WHAT: &str = "SwapMachine::reset";
        // A refusal before the reset ran leaves the reading of what ran: none, never the last
        // reset's ([`SwapMachine::last_reset_phases`]).
        self.reset_phases = ResetPhases::default();
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        let t0 = Instant::now();
        self.drain_copies(WHAT)?;
        let mut phases = ResetPhases {
            drain_in: t0.elapsed(),
            ..ResetPhases::default()
        };
        self.reset_phases = phases;
        self.refuse_staging_failure(WHAT, None)?;
        let r = self.relayout(stream, slots, &mut phases);
        let out = self.after_change(r, || "reset".to_string());
        self.mirror_landing();
        phases.total = t0.elapsed();
        self.reset_phases = phases;
        out
    }

    /// [`SwapMachine::reset`] to a new seed, `order[i]` the ranking of the
    /// machine's `i`-th layer ([`SwapRule::reseed`]): the pinned experts stay
    /// and the rest of each layer's card set becomes its order's first, which
    /// every later reset returns to. Refused by name, the machine unchanged:
    /// what the reset refuses and an order the rule refuses; the machine
    /// broken as the reset's is.
    pub fn reseed(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        order: &[&[u32]],
    ) -> Result<ResetReport, GpuError> {
        const WHAT: &str = "SwapMachine::reseed";
        self.reset_phases = ResetPhases::default();
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        let t0 = Instant::now();
        self.drain_copies(WHAT)?;
        let mut phases = ResetPhases {
            drain_in: t0.elapsed(),
            ..ResetPhases::default()
        };
        self.reset_phases = phases;
        self.refuse_staging_failure(WHAT, None)?;
        self.rule.reseed(order).map_err(|e| rule_err(WHAT, e))?;
        let r = self.relayout(stream, slots, &mut phases);
        let out = self.after_change(r, || "reseed".to_string());
        self.mirror_landing();
        phases.total = t0.elapsed();
        self.reset_phases = phases;
        out
    }

    /// The reset's changes, the first on ([`SwapMachine::reset`]): the flips
    /// in flight cancelled, the admitted experts sent back to the host, the
    /// seed experts copied back onto the card, then the maps, the ledger and
    /// the rule at the seed.
    fn relayout(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        phases: &mut ResetPhases,
    ) -> Result<ResetReport, GpuError> {
        let mut report = ResetReport::default();
        let t = Instant::now();
        let cancelled = self.cancel_in_flight(&mut report)?;
        let (back, sent) = self.send_back(slots)?;
        phases.send_back = t.elapsed();
        phases.sent = sent;
        let placed = self.copy_back(stream, slots, &back, phases)?;
        let t = Instant::now();
        let done = self.commit(stream, slots, &placed, &cancelled, &mut report, phases);
        phases.commit = t.elapsed();
        done?;
        Ok(report)
    }

    /// Every filling slot back to spare, its event free: the flips the rule
    /// has in flight, which the ledger must hold one a slot.
    fn cancel_in_flight(&mut self, report: &mut ResetReport) -> Result<Vec<Flip>, GpuError> {
        const WHAT: &str = "SwapMachine::reset";
        let cancelled: Vec<Flip> = self.rule.in_flight().to_vec();
        for l in self.layers.clone() {
            for st in self.ledger.row_mut(l).iter_mut() {
                if let SlotState::Filling { event, .. } = *st {
                    *st = SlotState::Spare;
                    self.free.push(event);
                    report.cancelled += 1;
                }
            }
        }
        if report.cancelled != cancelled.len() {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "the rule has {} flips in flight and the slot ledger {} filling slots",
                    cancelled.len(),
                    report.cancelled
                ),
            ));
        }
        Ok(cancelled)
    }

    /// Every live expert not in its layer's seed to the host (prepared; one
    /// not host-resident once read in again goes all the same, `send_on`),
    /// its slot spare; the seed experts not live, per layer, which the reset
    /// copies back.
    fn send_back(&mut self, slots: &mut SlotMap) -> Result<(Vec<(usize, u32)>, usize), GpuError> {
        const WHAT: &str = "SwapMachine::reset";
        let mut back = Vec::new();
        let mut sent = 0;
        for (i, l) in self.layers.clone().enumerate() {
            let seed = self.rule.seed(i).map_err(|e| rule_err(WHAT, e))?;
            let live: Vec<u32> = (0..self.n_expert as u32)
                .filter(|&id| matches!(slots.slot(l, id), Some(Slot::Card(_))))
                .collect();
            for &id in live.iter().filter(|id| !seed.contains(id)) {
                // An expert lent from a tier goes home, not to the host; a
                // paged NVMe expert is served on demand by its direct-IO arena.
                if !lent(slots, self.lend, l, id) && !self.shared.source.paged(l, id) {
                    self.shared.source.prepare_victim(l, id)?;
                    send_on(
                        &*self.shared.source,
                        &self.rereads,
                        (&mut self.unresident, &mut self.faulted),
                        l,
                        id,
                        HostSite::Reset,
                    )?;
                }
                self.queue_tier_words(slots, l, None, Some(id))?;
                if let Slot::Card(s) = slots.evict(l, id)? {
                    self.ledger.row_mut(l)[s as usize] = SlotState::Spare;
                }
                self.changed.push((l, id, HOST));
                sent += 1;
            }
            back.extend(
                seed.iter()
                    .filter(|id| !live.contains(id))
                    .map(|&id| (l, id)),
            );
        }
        Ok((back, sent))
    }

    /// The copies of `back`'s seed experts into spare slots, reserved, behind
    /// this call's boundary event on `stream`, drained; the placements.
    fn copy_back(
        &mut self,
        stream: &CudaStream,
        slots: &SlotMap,
        back: &[(usize, u32)],
        phases: &mut ResetPhases,
    ) -> Result<Vec<(usize, u32, u32)>, GpuError> {
        const WHAT: &str = "SwapMachine::reset";
        let t0 = Instant::now();
        let first_job = self.jobs_issued;
        self.boundary_event.record(stream)?;
        self.copy_waits_boundary = false;
        // The seed's copies stage as they are issued, whatever the window
        // says, pipelined under a ring-sized backlog bound so the host never
        // fills the copy stream's queue behind unstaged copies and never
        // drains the GPU stream to zero mid-reset. On an error in between the
        // flush stays on, which only stages sooner.
        self.shared.flush.store(true, Ordering::Release);
        let mut placed = Vec::with_capacity(back.len());
        for &(l, id) in back {
            self.wait_backlog_bound(WHAT, RING_SLOTS as u64)?;
            let spare = self.ledger.spare(l).ok_or_else(|| {
                GpuError::protocol(
                    WHAT,
                    format!("layer {l}: no free slot for seed expert {id}"),
                )
            })?;
            phases.copy_bytes += self.copy_into(slots, l, id, spare, None, Gate::Boundary)?;
            self.ledger.row_mut(l)[spare as usize] = SlotState::Reserved(id);
            placed.push((l, id, spare));
        }
        let t = Instant::now();
        self.drain_copies(WHAT)?;
        phases.copy_drain += t.elapsed();
        phases.drains += 1;
        self.shared.flush.store(false, Ordering::Release);
        self.refuse_staging_failure(WHAT, None)?;
        phases.copies = placed.len();
        phases.copy_issue = t0.elapsed().saturating_sub(phases.copy_drain);
        // The lane's stamp of each job this reset issued: the time its threads read the bytes.
        phases.lane_read = (first_job..self.jobs_issued)
            .filter_map(|n| self.shared.stamps.of(n))
            .map(|s| Duration::from_nanos(s.read))
            .sum();
        Ok(placed)
    }

    /// The copied seed experts live in the host map, the ledger and the
    /// card's copy, the host pages of those and of the cancelled flips'
    /// victims still on the card released, the rule at its seed; then every
    /// layer's diff from the seed counted and its maps agreeing.
    fn commit(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        placed: &[(usize, u32, u32)],
        cancelled: &[Flip],
        report: &mut ResetReport,
        phases: &mut ResetPhases,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::reset";
        report.dropped_bytes += self.place(slots, placed)?;
        phases.released += placed.len();
        for f in cancelled {
            let l = f.layer_of(self.layers.start);
            if matches!(slots.slot(l, f.evict), Some(Slot::Card(_))) {
                report.dropped_bytes += self.shared.source.release_host(l, f.evict)?;
                phases.released += 1;
            }
        }
        report.copies = placed.len();
        self.write_changed(stream)?;
        self.rule.reset();
        self.planned = None;
        self.ahead = None;
        self.shared.between.store(false, Ordering::Release);
        self.kept = KeptRows::prefix(0);
        self.end_us = 0;
        for (i, l) in self.layers.clone().enumerate() {
            let seed = self.rule.seed(i).map_err(|e| rule_err(WHAT, e))?;
            let live: Vec<u32> = (0..self.n_expert as u32)
                .filter(|&id| matches!(slots.slot(l, id), Some(Slot::Card(_))))
                .collect();
            report.diff += live.iter().filter(|id| !seed.contains(id)).count();
            report.diff += seed.iter().filter(|id| !live.contains(id)).count();
            self.agree(l, slots, WHAT)?;
        }
        Ok(())
    }

    /// The copied experts of `placed` live in the host map and the ledger, their words queued for
    /// the card's copy ([`SwapMachine::write_changed`]) and their host pages released: the bytes of
    /// those.
    fn place(
        &mut self,
        slots: &mut SlotMap,
        placed: &[(usize, u32, u32)],
    ) -> Result<u64, GpuError> {
        let mut dropped = 0;
        for &(l, id, spare) in placed {
            self.queue_tier_words(slots, l, Some(id), None)?;
            admit_card(slots, self.lend, l, id, spare)?;
            self.ledger.row_mut(l)[spare as usize] = SlotState::Live(id);
            self.changed.push((l, id, spare));
            dropped += self.shared.source.release_host(l, id)?;
        }
        Ok(dropped)
    }

    /// The refusals of a release of layer `layer`'s top `k` slots, as `what`
    /// makes them, with the machine unchanged: the layer's rule index and its
    /// live `(slot, id)` pairs when the release may run
    /// ([`SwapMachine::release_tail`] names each refusal).
    fn tail_checked(
        &self,
        layer: usize,
        k: usize,
        what: &'static str,
    ) -> Result<(usize, Vec<(u32, u32)>), GpuError> {
        self.refuse_if_broken(what)?;
        if self.call.is_some() {
            return Err(GpuError::state(
                what,
                "a prompt call is open: retry at the next boundary, after end_call",
            ));
        }
        let l = self.rule_layer(layer, what)?;
        let row = self.ledger.row(layer).unwrap_or(&[]);
        if self.shared.source.part_bytes(layer).is_empty() || row.is_empty() {
            return Err(GpuError::shape(
                what,
                format!(
                    "layer {layer}: the machine takes no part in it (no expert parts or no card \
                     slot)"
                ),
            ));
        }
        if k == 0 {
            return Err(GpuError::shape(
                what,
                "a k of 0: name the slots to withdraw",
            ));
        }
        let live: Vec<(u32, u32)> = row
            .iter()
            .enumerate()
            .filter_map(|(s, &st)| match st {
                SlotState::Live(e) => Some((s as u32, e)),
                _ => None,
            })
            .collect();
        let pinned = self.pinned(layer)?;
        if live.len() < k + pinned + 1 {
            return Err(GpuError::shape(
                what,
                format!(
                    "layer {layer}: {k} of {} live would leave {}, under the floor of {pinned} \
                     pinned + 1 live: the machine holds a layer at pinned + spares + 1 slots",
                    live.len(),
                    live.len().saturating_sub(k)
                ),
            ));
        }
        if let Some((s, st)) = row.iter().enumerate().find(|(_, st)| {
            !matches!(
                st,
                SlotState::Live(_) | SlotState::Spare | SlotState::Withdrawn
            )
        }) {
            return Err(GpuError::protocol(
                what,
                format!(
                    "layer {layer}: slot {s} is {st:?}, a flip or a call's move in flight: retry \
                     at the next boundary"
                ),
            ));
        }
        let withdrawn = self.ledger.withdrawn(layer);
        let cap = row.len() - withdrawn;
        if row[cap..]
            .iter()
            .any(|s| !matches!(s, SlotState::Withdrawn))
        {
            return Err(GpuError::protocol(
                what,
                format!(
                    "layer {layer}: its withdrawn slots are not its top {withdrawn}, so the \
                     ledger is out of step"
                ),
            ));
        }
        if self.free.is_empty() {
            return Err(GpuError::protocol(
                what,
                "every copy event held by a flip in flight: retry at the next boundary",
            ));
        }
        Ok((l, live))
    }

    /// Layer `layer`'s top `k` slots off the machine: the `k` coldest of its
    /// live experts — the rule's own victim order, the live streams' blended
    /// heat, fewest uses first then the lower id, pinned never one
    /// ([`SwapRule::coldest`]) — go to the host exactly as a landed flip's
    /// victims do (`send_on`), their map words HOST; every live expert of a
    /// slot at or past the layer's capacity less `k` moves by a
    /// device-to-device copy of each part into a victim's freed slot below
    /// it (the pack, which leaves the layer's live experts in its lowest
    /// slots); and the top `k` slots turn [`SlotState::Withdrawn`]: no map
    /// entry names them, no flip, pick, reset, reseed or return fills them,
    /// and the layer's capacity, as every path but
    /// [`SwapMachine::restore_tail`] reads it, is `k` less — the rule's card
    /// set bound and reset target with it ([`SwapRule::take`]). Once the pack's
    /// copies have landed the layer's stacks give back the pages wholly at or
    /// past the line ([`SwapSource::release_stacks`]), counted in
    /// [`Released::freed_bytes`].
    ///
    /// The floor is the one [`SwapMachine::new`] holds, `pinned + spares + 1`
    /// slots: the release leaves the layer's spare slots as many as it found
    /// them — every slot it withdraws at the top it frees below the line or
    /// fills with a move — so the layer keeps its `spares` and the release
    /// keeps `pinned + 1` live, one expert that moves. The copies
    /// run on the machine's copy stream behind the boundary event recorded
    /// after the victims' words, and the engine stream waits for the pack's
    /// event before the movers' words change: a slot being written is never
    /// named by the map. Refused by name, the machine unchanged: a broken
    /// machine, a prompt call open, `k` of 0, `k` past the floor (a layer
    /// with no card slot included), a layer outside the map or one the
    /// machine takes no part in, a flip or a call's move in flight on the
    /// layer, and every copy event held by a flip in flight — the last two
    /// name the retry: the next boundary. An error after the first change
    /// breaks the machine.
    pub fn release_tail(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        layer: usize,
        k: usize,
    ) -> Result<Released, GpuError> {
        const WHAT: &str = "SwapMachine::release_tail";
        let (l, live) = self.tail_checked(layer, k, WHAT)?;
        let victims = self.rule.coldest(l, k).map_err(|e| rule_err(WHAT, e))?;
        self.rule.take(l, &victims).map_err(|e| rule_err(WHAT, e))?;
        let event = self
            .free
            .pop()
            .expect("the refusal above holds an event free");
        let w = Withdrawal {
            layer,
            k,
            live: &live,
            victims: &victims,
            event,
        };
        let r = self.withdraw(w, stream, slots);
        match self.after_change(r, || format!("the tail release of layer {layer}")) {
            Ok(out) => {
                self.free.push(event);
                Ok(out)
            }
            Err(e) => Err(e),
        }
    }

    /// The release's changes after the rule's ([`SwapMachine::release_tail`]):
    /// the victims go to the host and their words HOST, the boundary event
    /// recorded after those words, the pack's device copies behind it, the
    /// engine stream's wait for the pack's event, then the movers' words,
    /// the host map and the ledger — the freed slots the pack leaves
    /// `Spare`, the top `k` `Withdrawn` ([`Withdrawal`]).
    fn withdraw(
        &mut self,
        w: Withdrawal<'_>,
        stream: &CudaStream,
        slots: &mut SlotMap,
    ) -> Result<Released, GpuError> {
        let Withdrawal {
            layer,
            k,
            live,
            victims,
            event,
        } = w;
        const WHAT: &str = "SwapMachine::release_tail";
        let cap =
            self.ledger.row(layer).map_or(0, <[SlotState]>::len) - self.ledger.withdrawn(layer);
        let slot_of = |id: u32| {
            live.iter()
                .find(|&&(_, e)| e == id)
                .map(|&(s, _)| s)
                .ok_or_else(|| {
                    GpuError::protocol(
                        WHAT,
                        format!("layer {layer}: victim {id} holds no live slot"),
                    )
                })
        };
        let mut freed: Vec<u32> = Vec::with_capacity(k);
        for &v in victims {
            let s = slot_of(v)?;
            if (s as usize) < cap - k {
                freed.push(s);
            }
        }
        freed.sort_unstable();
        let mut movers: Vec<(u32, u32)> = Vec::new();
        for &(s, e) in live {
            if (s as usize) >= cap - k && !victims.contains(&e) {
                movers.push((e, s));
            }
        }
        movers.sort_unstable_by_key(|&(_, from)| from);
        if freed.len() < movers.len() {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "layer {layer}: {k} victims freed {} slots below the line for {} movers",
                    freed.len(),
                    movers.len()
                ),
            ));
        }
        let moves: Vec<(u32, u32, u32)> = movers
            .iter()
            .zip(&freed)
            .map(|(&(e, from), &to)| (e, from, to))
            .collect();
        let lend = self.lend;
        for &v in victims.iter().filter(|&&v| !lent(slots, lend, layer, v)) {
            send_on(
                &*self.shared.source,
                &self.rereads,
                (&mut self.unresident, &mut self.faulted),
                layer,
                v,
                HostSite::Release,
            )?;
        }
        for &v in victims {
            let s = slot_of(v)?;
            self.queue_tier_words(slots, layer, None, Some(v))?;
            match slots.evict(layer, v)? {
                Slot::Card(at) if at == s => {}
                at => {
                    return Err(GpuError::protocol(
                        WHAT,
                        format!("layer {layer}: victim {v} left the slot {at:?}, not {s}"),
                    ));
                }
            }
            self.changed.push((layer, v, HOST));
        }
        // The victims' words first: no kernel launched after them reads their
        // slots, and the pack's copies wait behind the boundary event the
        // words precede.
        self.write_changed(stream)?;
        self.boundary_event.record(stream)?;
        self.copy_waits_boundary = false;
        self.copy.wait(&self.boundary_event)?;
        self.copy_waits_boundary = true;
        // The pack: every move's parts, device to device. Every destination
        // is resolved before anything is enqueued, as a fill's are.
        let source = Arc::clone(&self.shared.source);
        let parts = source.part_bytes(layer);
        let mut pack = Vec::with_capacity(moves.len() * parts.len());
        for &(_, from, to) in &moves {
            for (part, &len) in parts.iter().enumerate() {
                pack.push((
                    source.dest(layer, part, from)?,
                    source.dest(layer, part, to)?,
                    len,
                ));
            }
        }
        // Each move copies between two slots of a live stack the caller keeps
        // allocated and in place until the machine is dropped
        // ([`SwapSource::dest`]); its source lies at or past the capacity less
        // `k`, its destination below it, so the two never meet.
        for &(src, dst, len) in &pack {
            super::tier::copy_page(&self.copy, dst, src, len)?;
        }
        self.events[event].record(&self.copy)?;
        stream.wait(&self.events[event])?;
        let mut words = Vec::with_capacity(moves.len());
        for &(id, from, to) in &moves {
            if lent(slots, self.lend, layer, id) {
                // Still lent, in another slot.
                let at = slots.relocate(layer, id, to)?;
                if at != from {
                    return Err(GpuError::protocol(
                        WHAT,
                        format!("layer {layer}: expert {id} left the slot {at}, not {from}"),
                    ));
                }
            } else {
                match slots.evict(layer, id)? {
                    Slot::Card(at) if at == from => {}
                    at => {
                        return Err(GpuError::protocol(
                            WHAT,
                            format!("layer {layer}: expert {id} left the slot {at:?}, not {from}"),
                        ));
                    }
                }
                slots.admit(layer, id, Slot::Card(to))?;
            }
            self.ledger.row_mut(layer)[to as usize] = SlotState::Live(id);
            words.push((layer, id, to));
        }
        self.write_words(&words, stream)?;
        {
            let row = self.ledger.row_mut(layer);
            for &s in &freed[moves.len()..] {
                row[s as usize] = SlotState::Spare;
            }
            row[cap - k..cap].fill(SlotState::Withdrawn);
        }
        self.agree(layer, slots, WHAT)?;
        // The pack's copies have landed once the copy stream drains, and so has every
        // engine launch before the boundary event the copy stream waited for; no launch
        // after the victims' words names a slot at or past the line, so the pages wholly
        // past it give their memory back.
        let from = cap - k;
        let freed_bytes = if source.stack_tail_bytes(layer, from)? > 0 {
            self.drain_copies(WHAT)?;
            source.release_stacks(layer, from)?
        } else {
            0
        };
        Ok(Released {
            victims: victims.to_vec(),
            moves,
            withdrawn: from..cap,
            freed_bytes,
        })
    }

    /// The same top `k` slots off every layer of the machine that holds
    /// stage stacks ([`SwapMachine::release_tail`] on each), the smallest `k`
    /// whose stacks give back at least `bytes` device bytes
    /// ([`SwapSource::stack_tail_bytes`] over each layer's slots from its
    /// capacity less `k`): the bytes a caller short of card memory asks for.
    /// Refused by name, the machine unchanged: a broken machine, `bytes` of
    /// 0, a machine with no layer of stacks, no `k` within the floor
    /// (`pinned + 1` live on every layer) that reaches `bytes` — the refusal
    /// names the most the floor allows — and every refusal the release of a
    /// layer makes at that `k`, all checked before the first layer moves. An
    /// error while the layers release (the machine breaks, as the release's
    /// own) leaves the layers released before it released.
    pub fn free_bytes(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        bytes: u64,
    ) -> Result<Freed, GpuError> {
        const WHAT: &str = "SwapMachine::free_bytes";
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        if bytes == 0 {
            return Err(GpuError::shape(WHAT, "0 bytes: name the bytes to free"));
        }
        let held = self.held_layers();
        if held.is_empty() {
            return Err(GpuError::shape(
                WHAT,
                "no layer of the machine holds stage stacks",
            ));
        }
        let most = self.most_slots(&held, |live, pinned| live.saturating_sub(pinned + 1))?;
        let mut freed = 0u64;
        let mut found = None;
        for k in 1..=most {
            freed = self.tail_bytes(&held, k)?;
            if freed >= bytes {
                found = Some(k);
                break;
            }
        }
        let Some(k) = found else {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{bytes} B to free: the floor of pinned + 1 live on every layer allows {most} \
                     slots a layer, which give back {freed} B"
                ),
            ));
        };
        self.drop_flips(slots, WHAT)?;
        for &l in &held {
            self.tail_checked(l, k, WHAT)?;
        }
        let mut out = Freed {
            k,
            ..Freed::default()
        };
        for &l in &held {
            let r = self.release_tail(stream, slots, l, k)?;
            out.bytes += r.freed_bytes;
            out.layers.push((l, r));
        }
        Ok(out)
    }

    /// The flips in flight dropped at a quiet boundary, as `what` asks: their copies drained, their
    /// slots spare again, and the host pages of the victims still on the card released. Nothing with
    /// none in flight. Refused by name, the machine unchanged: a ledger that holds another count of
    /// them than the rule, a copy stream that does not drain, and a staging failure.
    fn drop_flips(&mut self, slots: &SlotMap, what: &'static str) -> Result<(), GpuError> {
        if self.rule.in_flight().is_empty() {
            return Ok(());
        }
        let filling: usize = self
            .layers
            .clone()
            .map(|l| {
                self.ledger.row(l).map_or(0, |r| {
                    r.iter()
                        .filter(|s| matches!(s, SlotState::Filling { .. }))
                        .count()
                })
            })
            .sum();
        let pending = self.rule.in_flight().len();
        if filling != pending {
            return Err(GpuError::protocol(
                what,
                format!(
                    "the rule has {pending} flips in flight and the slot ledger {filling} \
                     filling slots"
                ),
            ));
        }
        self.drain_copies(what)?;
        self.refuse_staging_failure(what, None)?;
        let cancelled = self.rule.cancel_in_flight();
        for l in self.layers.clone() {
            for st in self.ledger.row_mut(l).iter_mut() {
                if let SlotState::Filling { event, .. } = *st {
                    *st = SlotState::Spare;
                    self.free.push(event);
                }
            }
        }
        for f in &cancelled {
            let l = f.layer_of(self.layers.start);
            if matches!(slots.slot(l, f.evict), Some(Slot::Card(_))) {
                self.shared.source.release_host(l, f.evict)?;
            }
        }
        self.mirror_landing();
        Ok(())
    }

    /// The device bytes K/V planes that would lie on the host otherwise may ask of
    /// [`SwapMachine::free_bytes`]: what the top slots give back that every layer with stage
    /// stacks may lose to them (`placement::elastic::planes_slots`), one count of slots a layer.
    /// 0 for a machine with no stacks, and for one whose stacks give no page back.
    ///
    /// # Errors
    ///
    /// The source's refusal to count its stacks' pages.
    pub fn planes_bytes(&self) -> Result<u64, GpuError> {
        let held = self.held_layers();
        if held.is_empty() {
            return Ok(0);
        }
        match self.most_slots(&held, |live, pinned| {
            planes_slots(live, pinned, self.n_expert)
        })? {
            0 => Ok(0),
            k => self.tail_bytes(&held, k),
        }
    }

    /// The most slots a give-back takes of every layer of `held`: the fewest `gives` allows one of
    /// them, asked with its live experts and its pinned ones.
    fn most_slots(
        &self,
        held: &[usize],
        gives: impl Fn(usize, usize) -> usize,
    ) -> Result<usize, GpuError> {
        let mut most = usize::MAX;
        for &l in held {
            let live = self.ledger.row(l).map_or(0, |row| {
                row.iter()
                    .filter(|s| matches!(s, SlotState::Live(_)))
                    .count()
            });
            most = most.min(gives(live, self.pinned(l)?));
        }
        Ok(most)
    }

    /// The device bytes the top `k` standing slots of every layer of `held` give back.
    fn tail_bytes(&self, held: &[usize], k: usize) -> Result<u64, GpuError> {
        let mut bytes = 0;
        for &l in held {
            bytes += (self.shared.source).stack_tail_bytes(l, self.standing_slots(l) - k)?;
        }
        Ok(bytes)
    }

    /// The layers whose stage stacks the machine holds: those the source
    /// names expert parts for and the ledger has a row of.
    fn held_layers(&self) -> Vec<usize> {
        let source = &self.shared.source;
        self.layers
            .clone()
            .filter(|&l| {
                !source.part_bytes(l).is_empty()
                    && self.ledger.row(l).is_some_and(|r| !r.is_empty())
            })
            .collect()
    }

    /// The elastic quantum's terms: the layers the machine holds stage stacks
    /// of and the bytes one slot takes, the ring's slot (the widest layer's
    /// parts). `None` when it holds none.
    #[must_use]
    pub fn quantum(&self) -> Option<(u64, u64)> {
        let layers = self.held_layers().len();
        (layers > 0).then(|| (layers as u64, self.shared.ring.slot_bytes() as u64))
    }

    /// The slots of layer `layer`'s stacks the machine holds: its row less the tail a release took
    /// ([`SwapMachine::free_bytes`]) and no fill gave back; 0 for a layer outside the ledger.
    #[must_use]
    pub fn standing_slots(&self, layer: usize) -> usize {
        self.ledger.row(layer).map_or(0, <[SlotState]>::len) - self.ledger.withdrawn(layer)
    }

    /// The withdrawn slots a fill could restore on every machine layer: the fewest
    /// over the layers that hold stage stacks, 0 when none does
    /// ([`SwapMachine::fill_bytes`] restores the same `k` on each).
    #[must_use]
    pub fn withdrawn_slots(&self) -> usize {
        self.held_layers()
            .iter()
            .map(|&l| self.ledger.withdrawn(l))
            .min()
            .unwrap_or(0)
    }

    /// The most slots any one machine layer has withdrawn: what a caller that asks whether
    /// anything is left to restore reads ([`SwapMachine::withdrawn_slots`] is the fewest, what
    /// one fill restores a layer, and reads 0 while a layer still holds a withdrawn slot when
    /// the others hold none). The layers differ only after a release that failed part way
    /// ([`SwapMachine::free_bytes`] leaves the layers it released before the error released).
    #[must_use]
    pub fn withdrawn_most(&self) -> usize {
        self.held_layers()
            .iter()
            .map(|&l| self.ledger.withdrawn(l))
            .max()
            .unwrap_or(0)
    }

    /// The withdrawn slots the card's free bytes can take back: the same
    /// lowest `k` withdrawn slots restored on every layer of the machine that
    /// holds stage stacks ([`SwapMachine::restore_tail`] on each), the largest
    /// `k` within every layer's withdrawn count whose pages
    /// ([`SwapSource::restore_stack_bytes`] over each layer's slots from its
    /// capacity through `k` more) back at most `bytes` device bytes: the
    /// other half of [`SwapMachine::free_bytes`], what a fill after a
    /// measurement of the card asks for. `Ok` with `k` of 0 when no layer has
    /// a withdrawn slot, or the first slot's pages pass `bytes`. Refused by
    /// name, the machine unchanged: a broken machine, `bytes` of 0, a machine
    /// with no layer of stacks, and every refusal the restore of a layer
    /// makes at that `k` (the ledger's and the rule's bound), all checked
    /// before the first layer restores. All or nothing: the pages of every
    /// layer are backed before the first layer's rule or ledger changes, and
    /// an error backing a layer's pages gives the pages of the layers backed
    /// before it, and its own backed so far, back, so the machine is as it
    /// was and the error is the backing's; a rollback that fails breaks the
    /// machine.
    pub fn fill_bytes(&mut self, bytes: u64) -> Result<Filled, GpuError> {
        const WHAT: &str = "SwapMachine::fill_bytes";
        // As [`SwapMachine::reset`]: a fill that ends early reads none of the last fill's wall.
        self.fill_phases = FillPhases::default();
        self.refuse_if_broken(WHAT)?;
        if bytes == 0 {
            return Err(GpuError::shape(WHAT, "0 bytes: name the bytes to fill"));
        }
        let t0 = Instant::now();
        let mut phases = FillPhases::default();
        let source = Arc::clone(&self.shared.source);
        let held = self.held_layers();
        if held.is_empty() {
            return Err(GpuError::shape(
                WHAT,
                "no layer of the machine holds stage stacks",
            ));
        }
        let most = held
            .iter()
            .map(|&l| self.ledger.withdrawn(l))
            .min()
            .unwrap_or(0);
        let mut found = 0;
        let mut backing = 0u64;
        for k in 1..=most {
            let mut sum = 0u64;
            for &l in &held {
                let len = self.ledger.row(l).map_or(0, <[SlotState]>::len);
                let at = len - self.ledger.withdrawn(l);
                sum += source.restore_stack_bytes(l, at, at + k)?;
            }
            if sum > bytes {
                break;
            }
            found = k;
            backing = sum;
        }
        let mut out = Filled {
            k: found,
            bytes: backing,
            layers: Vec::new(),
        };
        phases.plan = t0.elapsed();
        if found == 0 {
            phases.total = phases.plan;
            self.fill_phases = phases;
            return Ok(out);
        }
        let t = Instant::now();
        for &l in &held {
            self.restore_checked(l, found, WHAT)?;
            let i = self.rule_layer(l, WHAT)?;
            self.rule
                .give_cap(i, found)
                .map_err(|e| rule_err(WHAT, e))?;
        }
        phases.check = t.elapsed();
        // The pages first, every layer's, zeroed on the copy stream ahead of any fill of the
        // slots; the rule and the ledger change only once all are backed.
        let t = Instant::now();
        let mut at: Vec<(usize, usize)> = Vec::with_capacity(held.len());
        for &l in &held {
            let len = self.ledger.row(l).map_or(0, <[SlotState]>::len);
            let from = len - self.ledger.withdrawn(l);
            at.push((l, from));
            match self
                .shared
                .source
                .restore_stacks(l, from, from + found, &self.copy)
            {
                Ok(backed) => out.layers.push((l, backed)),
                Err(e) => return Err(self.unback(&at, e)),
            }
        }
        phases.back = t.elapsed();
        phases.back_calls = out.layers.len();
        phases.back_bytes = out.layers.iter().map(|&(_, b)| b).sum();
        let t = Instant::now();
        for &(l, from) in &at {
            let i = self.rule_layer(l, WHAT)?;
            let r = self.rule.give(i, found).map_err(|e| rule_err(WHAT, e));
            self.after_change(r, || format!("the fill of layer {l}"))?;
            for st in &mut self.ledger.row_mut(l)[from..from + found] {
                *st = SlotState::Spare;
            }
        }
        phases.commit = t.elapsed();
        phases.total = t0.elapsed();
        self.fill_phases = phases;
        Ok(out)
    }

    /// Experts copied into the empty slots a fill backed ([`SwapMachine::fill_bytes`]), on the
    /// engine stream `stream` with the host map `slots`, at a quiet boundary: on every layer the
    /// ones off the card the rule holds warmest ([`SwapRule::warmest_off`]), as many as its bound
    /// leaves past its card set. Every expert on the card stays where it is and the rule keeps its
    /// counts, where a reset ([`SwapMachine::reset`]) puts the whole card set back to the seed and
    /// copies all that use moved. The flips in flight are dropped, as [`SwapMachine::free_bytes`]
    /// drops them. Refused by name, the machine unchanged: what the reset refuses. An error after
    /// the first change breaks the machine.
    pub fn refill(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
    ) -> Result<ResetReport, GpuError> {
        const WHAT: &str = "SwapMachine::refill";
        self.reset_phases = ResetPhases::default();
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        let t0 = Instant::now();
        self.drain_copies(WHAT)?;
        let mut phases = ResetPhases {
            drain_in: t0.elapsed(),
            ..ResetPhases::default()
        };
        self.refuse_staging_failure(WHAT, None)?;
        let cancelled = self.rule.in_flight().len();
        self.drop_flips(slots, WHAT)?;
        let mut back = Vec::new();
        for (i, l) in self.layers.clone().enumerate() {
            let ids = self.rule.warmest_off(i).map_err(|e| rule_err(WHAT, e))?;
            back.extend(ids.into_iter().map(|id| (l, id)));
        }
        let r = self.copy_in(stream, slots, &back, &mut phases);
        let out = self.after_change(r, || "refill".to_string());
        self.mirror_landing();
        phases.total = t0.elapsed();
        self.reset_phases = phases;
        out.map(|dropped_bytes| ResetReport {
            cancelled,
            copies: back.len(),
            diff: 0,
            dropped_bytes,
        })
    }

    /// The refill's changes ([`SwapMachine::refill`]): `back`'s experts copied into spare slots, then
    /// live in the maps, the ledger and the rule, every layer's maps agreeing; the host bytes
    /// released.
    fn copy_in(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        back: &[(usize, u32)],
        phases: &mut ResetPhases,
    ) -> Result<u64, GpuError> {
        const WHAT: &str = "SwapMachine::refill";
        let placed = self.copy_back(stream, slots, back, phases)?;
        let t = Instant::now();
        let dropped = self.place(slots, &placed)?;
        phases.released += placed.len();
        self.write_changed(stream)?;
        for (i, l) in self.layers.clone().enumerate() {
            let ids: Vec<u32> = (back.iter())
                .filter(|&&(at, _)| at == l)
                .map(|&(_, id)| id)
                .collect();
            self.rule.admit(i, &ids).map_err(|e| rule_err(WHAT, e))?;
            self.agree(l, slots, WHAT)?;
        }
        phases.commit = t.elapsed();
        Ok(dropped)
    }

    /// Where the last [`SwapMachine::fill_bytes`] spent its wall; all zero before the first and
    /// for a fill that ended in an error (none of an earlier fill's wall is left standing), and
    /// the search alone for a fill that restored nothing.
    #[must_use]
    pub fn last_fill_phases(&self) -> FillPhases {
        self.fill_phases
    }

    /// Where the last [`SwapMachine::reset`] (or [`SwapMachine::reseed`]) spent its wall; all zero
    /// before the first, and for one refused before it drained the copy stream; the drain's wall
    /// alone (`drain_in`) for one refused after it, and the part that ran for one that failed
    /// after its first change.
    #[must_use]
    pub fn last_reset_phases(&self) -> ResetPhases {
        self.reset_phases
    }

    /// A fill that failed backing the last layer of `layers` (each with the slot its restored
    /// slots start at): the pages of those layers at or past that slot given back, those
    /// of layers whose backing had completed and the failing one's backed so far, the copy
    /// stream drained first so no zeroing is still queued on them. `cause` is returned as
    /// it was; a rollback that cannot give the pages back breaks the machine and returns an
    /// error naming both.
    fn unback(&mut self, layers: &[(usize, usize)], cause: GpuError) -> GpuError {
        const WHAT: &str = "SwapMachine::fill_bytes";
        let source = Arc::clone(&self.shared.source);
        let undone = self.drain_copies(WHAT).and_then(|()| {
            layers
                .iter()
                .try_for_each(|&(l, from)| source.release_stacks(l, from).map(drop))
        });
        match undone {
            Ok(()) => cause,
            Err(e) => {
                let why =
                    format!("{cause}; the pages backed before it could not be given back: {e}");
                self.broken = Some(why.clone());
                GpuError::protocol(WHAT, why)
            }
        }
    }

    /// [`SwapMachine::restore_tail`]'s refusals, checked without a change.
    fn restore_checked(&self, layer: usize, k: usize, what: &'static str) -> Result<(), GpuError> {
        if self.call.is_some() {
            return Err(GpuError::state(
                what,
                "a prompt call is open: retry at the next boundary, after end_call",
            ));
        }
        self.rule_layer(layer, what)?;
        let row = self.ledger.row(layer).unwrap_or(&[]);
        if self.shared.source.part_bytes(layer).is_empty() || row.is_empty() {
            return Err(GpuError::shape(
                what,
                format!(
                    "layer {layer}: the machine takes no part in it (no expert parts or no card \
                     slot)"
                ),
            ));
        }
        if k == 0 {
            return Err(GpuError::shape(what, "a k of 0: name the slots to restore"));
        }
        let withdrawn = self.ledger.withdrawn(layer);
        let at = row.len() - withdrawn;
        if withdrawn < k || row[at..].iter().any(|s| !matches!(s, SlotState::Withdrawn)) {
            return Err(GpuError::shape(
                what,
                format!(
                    "layer {layer}: {k} slots to restore over {withdrawn} withdrawn, the \
                     withdrawn tail {:?}",
                    &row[at..]
                ),
            ));
        }
        Ok(())
    }

    /// The lowest `k` withdrawn slots of layer `layer` — the ones nearest
    /// its live slots, what an unmapped tail remaps first — back to `Spare`
    /// ([`SwapMachine::release_tail`]'s other half), so the withdrawn stay
    /// the row's top: the layer's capacity grows again — the rule's card set
    /// bound and reset target with it ([`SwapRule::give`]) — and nothing is
    /// copied: a slot's bytes are stale until a fill overwrites them.
    /// Refused by name, the machine unchanged: a broken machine, a prompt
    /// call open, `k` of 0, a layer outside the map or one the machine takes
    /// no part in, fewer than `k` withdrawn slots, and a slot of the
    /// withdrawn tail that is not `Withdrawn`. The pages those slots lie on
    /// that gave their memory back are backed again first, zeroed on the copy
    /// stream ([`SwapSource::restore_stacks`]): a failure to back them leaves
    /// the rule and the ledger as they were, the pages backed so far backed.
    pub fn restore_tail(&mut self, layer: usize, k: usize) -> Result<(), GpuError> {
        self.restore_tail_backed(layer, k).map(|_| ())
    }

    /// [`SwapMachine::restore_tail`], returning the device bytes the pages
    /// backed again took.
    fn restore_tail_backed(&mut self, layer: usize, k: usize) -> Result<u64, GpuError> {
        const WHAT: &str = "SwapMachine::restore_tail";
        self.refuse_if_broken(WHAT)?;
        self.restore_checked(layer, k, WHAT)?;
        let l = self.rule_layer(layer, WHAT)?;
        let len = self.ledger.row(layer).map_or(0, <[SlotState]>::len);
        let at = len - self.ledger.withdrawn(layer);
        // The pages first, zeroed on the copy stream ahead of any fill of the slots: a
        // refusal to back them leaves the rule and the ledger as they were.
        let backed = self
            .shared
            .source
            .restore_stacks(layer, at, at + k, &self.copy)?;
        self.rule.give(l, k).map_err(|e| rule_err(WHAT, e))?;
        for st in &mut self.ledger.row_mut(layer)[at..at + k] {
            *st = SlotState::Spare;
        }
        Ok(backed)
    }

    /// What layer `layer`'s slots from `first` on hold, for a prompt call that borrows their
    /// memory inside the open pass and copies the same experts back after it
    /// ([`crate::host::bulk::Loan`]): each slot with an expert live in it or on its way into it,
    /// slots ascending. `stream`, the engine stream, waits for the copies on their way, so the
    /// borrower's first write follows them. The machine keeps its books: the slots hold these
    /// experts again before its next boundary, call or reset. Refused by name: no pass open, a
    /// prompt call or a reset that still moves slots of the layer, a layer outside the map.
    pub fn lend_tail(
        &self,
        stream: &CudaStream,
        layer: usize,
        first: u32,
    ) -> Result<Vec<(u32, u32)>, GpuError> {
        const WHAT: &str = "SwapMachine::lend_tail";
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        self.refuse_if_ahead(WHAT)?;
        self.rule_layer(layer, WHAT)?;
        if !self.pass_open() {
            return Err(GpuError::state(WHAT, "a boundary before the loan"));
        }
        let row = self
            .ledger
            .row(layer)
            .ok_or_else(|| GpuError::state(WHAT, "the layer's slots in the ledger"))?;
        let mut out = Vec::new();
        for (s, state) in (0u32..).zip(row).skip(first as usize) {
            match *state {
                SlotState::Live(e) => out.push((s, e)),
                SlotState::Filling { e, event, .. } => {
                    stream.wait(&self.events[event])?;
                    out.push((s, e));
                }
                SlotState::Spare | SlotState::Withdrawn => {}
                SlotState::Reserved(_) | SlotState::Landing { .. } => {
                    return Err(GpuError::protocol(
                        WHAT,
                        format!("layer {layer} slot {s} is {state:?} with no call open"),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Open a prompt call on the engine stream `stream`, inside the pass the
    /// last boundary opened: the rule makes no plan and every boundary, end
    /// of pass and reset is refused until [`SwapMachine::end_call`]; the
    /// lane stages every job whatever the window says; each
    /// layer's reader event is recorded here, after every pass before the
    /// call. Refused by name, the machine unchanged: a call open already and
    /// no pass open (a boundary first).
    pub fn begin_call(&mut self, stream: &CudaStream, cfg: CallCfg) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::begin_call";
        self.refuse_if_broken(WHAT)?;
        self.refuse_in_call(WHAT)?;
        self.refuse_if_ahead(WHAT)?;
        if !self.pass_open() {
            return Err(GpuError::state(WHAT, "a boundary before the call"));
        }
        let mut start = Vec::with_capacity(self.layers.len());
        for i in 0..self.layers.len() {
            let live = self.rule.live(i).map_err(|e| rule_err(WHAT, e))?;
            start.push(live.collect());
        }
        for ev in &self.call_read {
            ev.record(stream)?;
        }
        self.ret.open(self.layers.len());
        let flush_was = self.shared.flush.swap(true, Ordering::AcqRel);
        self.call = Some(Call {
            cfg,
            backlog: self.call_backlog(),
            start,
            report: CallReport::default(),
            flush_was,
        });
        Ok(())
    }

    /// The layer's landed event of the open call: the engine stream waits for
    /// it before any read of the slots the layer's last pick admitted into.
    /// A layer outside the map is refused by name.
    pub fn call_landed(&self, layer: usize) -> Result<&CudaEvent, GpuError> {
        let i = self.rule_layer(layer, "SwapMachine::call_landed")?;
        Ok(&self.call_landed[i])
    }

    /// Layer `layer`'s slots have had their last read of the call so far on
    /// the engine stream `stream`: the stream waits for the layer's landed
    /// event, which turns its landing slots `Live`, and records the layer's
    /// reader event, which the layer's next pick's copies wait for. Refused
    /// by name: no call open, a layer outside the map, a layer the call
    /// returned ([`SwapMachine::return_layer`]: its slots take the call's
    /// start set back, and nothing reads them until the end).
    pub fn call_reader(&mut self, layer: usize, stream: &CudaStream) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::call_reader";
        self.refuse_if_broken(WHAT)?;
        if self.call.is_none() {
            return Err(GpuError::state(WHAT, "a prompt call open (begin_call)"));
        }
        let i = self.rule_layer(layer, WHAT)?;
        self.refuse_returned(i, layer, WHAT)?;
        let r = self.land_layer(layer, stream);
        self.after_change(r, || format!("the call's reader of layer {layer}"))?;
        let r = self.call_read[i].record(stream).map_err(GpuError::from);
        self.after_change(r, || format!("the call's reader of layer {layer}"))
    }

    /// Layer `layer`'s landing slots, if any: the engine stream `stream`
    /// waits for the layer's landed event and they turn `Live`.
    fn land_layer(&mut self, layer: usize, stream: &CudaStream) -> Result<(), GpuError> {
        if self.ledger.landing(layer).is_none() {
            return Ok(());
        }
        stream.wait(&self.call_landed[layer - self.layers.start])?;
        self.ledger.land(layer);
        Ok(())
    }

    /// The most of a call's jobs the lane has not taken in when a
    /// pick issues another: the flips a boundary may keep in flight, and a
    /// ring's worth at least, so the copy stream never holds so many copies
    /// behind unstaged jobs that an enqueue blocks inside the driver.
    fn call_backlog(&self) -> u64 {
        self.events.len().max(RING_SLOTS) as u64
    }

    /// Wait, within the deadline, until the lane has taken in all
    /// but [`SwapMachine::call_backlog`] of the jobs issued — the open
    /// call's own bound where a caller set one
    /// ([`SwapMachine::set_call_backlog`]); the boundary's issue path reads
    /// the machine's, not this wait.
    fn wait_backlog(&self, what: &'static str) -> Result<(), GpuError> {
        let bound = self
            .call
            .as_ref()
            .map_or_else(|| self.call_backlog(), |c| c.backlog);
        self.wait_backlog_bound(what, bound)
    }

    fn wait_backlog_bound(&self, what: &'static str, bound: u64) -> Result<(), GpuError> {
        let issued = self.jobs_issued;
        let shared = &self.shared;
        let fits = || issued - shared.served.load(Ordering::Acquire) < bound;
        match shared.wait_until(fits, Some(shared.deadline)) {
            Ok(true) => Ok(()),
            Ok(false) => Err(GpuError::protocol(what, "the lane has stopped")),
            Err(waited) => Err(GpuError::protocol(
                what,
                format!(
                    "the lane took in no job of the call's last {bound} in {waited:?} \
                     (deadline {:?})",
                    shared.deadline
                ),
            )),
        }
    }

    /// The open call's pick at layer `layer` from `counts`, the ids a batch
    /// of the call routes there (one count per expert of the layer), at most
    /// `cap` experts wanted ([`SwapRule::call_pick`], the call's floor), with
    /// `victims` the host must serve: on
    /// the engine stream `stream` and the host map `slots`, each admitted
    /// expert's job goes to the lane and its copy onto the copy
    /// stream behind the layer's reader event, the layer's landed event
    /// after the last; then each victim goes to the host and each admitted
    /// expert to its victim's slot, `Landing`, in the host map, the rule and
    /// the card's copy of the layer's words (written on `stream`). Refused by
    /// name, the machine unchanged: no call open, a layer outside the map,
    /// counts of another length, a layer whose last pick no reader has
    /// waited for ([`SwapMachine::call_reader`]), a layer the call returned
    /// ([`SwapMachine::return_layer`]: only the call's last unit returns,
    /// after the layer's last pick), and under [`Victims::Resident`] a victim the
    /// host cannot serve from resident pages once its pages are read in again —
    /// [`GpuError::Unresident`], counted in the call's report, which a
    /// caller can do without ([`crate::host::HostTier::call_pick`]: the pick
    /// admits nothing). Refused by name, the machine broken: a staging
    /// failure the lane recorded (an earlier pick's slot the call may have
    /// read without its bytes). Any error after the first job is sent breaks
    /// the machine.
    pub fn call_pick(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        layer: usize,
        counts: &[u32],
        (cap, victims): (usize, Victims),
    ) -> Result<CallPick, GpuError> {
        const WHAT: &str = "SwapMachine::call_pick";
        let t0 = Instant::now();
        self.refuse_if_broken(WHAT)?;
        let floor = match &self.call {
            Some(c) => c.cfg.floor,
            None => return Err(GpuError::state(WHAT, "a prompt call open (begin_call)")),
        };
        self.refuse_staging_failure(WHAT, None)?;
        let i = self.rule_layer(layer, WHAT)?;
        self.refuse_returned(i, layer, WHAT)?;
        if let Some((s, st)) = self.ledger.landing(layer) {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "layer {layer}: slot {s} is {st:?} from its last pick, which no reader has \
                     waited for (call_reader)"
                ),
            ));
        }
        let mut picks = std::mem::take(&mut self.picks);
        let kept = self
            .rule
            .call_pick(i, counts, cap, floor, &mut picks)
            .map_err(|e| rule_err(WHAT, e));
        let kept = match kept {
            Ok(k) => k,
            Err(e) => {
                self.picks = picks;
                return Err(e);
            }
        };
        let mut report = CallPick {
            layer,
            kept,
            counts: counts_digest(counts),
            ..CallPick::default()
        };
        let wanted = picks.len();
        match self.check_victims(slots, (layer, counts), &mut picks, victims, WHAT) {
            Ok(unread) => report.unread = unread,
            Err(e) => {
                self.picks = picks;
                return Err(e);
            }
        }
        report.dropped = wanted - picks.len();
        report.kept += report.dropped;
        let moved = self.move_pool(stream, slots, layer, &picks, &mut report);
        let moved = self.after_change(moved, || format!("the call's pick of layer {layer}"));
        report.admitted = picks.len();
        // The rule refused counts of another length than the layer's experts
        // above, so every flip's ids index them.
        report.admit_cols = picks
            .iter()
            .map(|f| u64::from(counts[f.admit as usize]))
            .sum();
        report.victim_cols = picks
            .iter()
            .map(|f| u64::from(counts[f.evict as usize]))
            .sum();
        self.picks = picks;
        moved?;
        report.pick_us = micros(t0);
        report.floor = u64::from(floor);
        report.backlog = self
            .call
            .as_ref()
            .map_or_else(|| self.call_backlog(), |c| c.backlog);
        report.pick_at_ns = t0
            .checked_duration_since(self.shared.epoch)
            .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
        if let Some(c) = self.call.as_mut() {
            let r = &mut c.report;
            r.picks += usize::from(report.admitted > 0);
            r.admitted += report.admitted;
            r.bytes += report.bytes;
            r.pick_us += report.pick_us;
            r.backlog_us += report.backlog_us;
        }
        Ok(report)
    }

    /// Every victim of `picks` is on the stage card in the host map and
    /// served by the host from resident pages — read in again here when the
    /// page cache let its pages go, since nothing prepared it before the
    /// pick — else refused by name as `what`: a victim still not resident
    /// once read in again is counted and refused as
    /// [`GpuError::Unresident`], which a caller can do without (the pick
    /// admits nothing), or under [`Victims::Reached`] its flip dropped from
    /// `picks`. Under [`Victims::Held`] no page is read in: a victim not
    /// resident as it is has its flip dropped, one the NVMe tier would page in
    /// too. The victims that go without their pages, which the layer's `counts`
    /// do not reach.
    fn check_victims(
        &mut self,
        slots: &SlotMap,
        (layer, counts): (usize, &[u32]),
        picks: &mut Vec<Flip>,
        victims: Victims,
        what: &'static str,
    ) -> Result<usize, GpuError> {
        let mut unread = 0;
        let mut kept = Vec::new();
        for f in picks.iter() {
            if !matches!(slots.slot(layer, f.evict), Some(Slot::Card(_))) {
                return Err(GpuError::protocol(
                    what,
                    format!(
                        "layer {layer}: victim {} of expert {} is on {:?} in the host map, not \
                         the stage card",
                        f.evict,
                        f.admit,
                        slots.slot(layer, f.evict)
                    ),
                ));
            }
            // A victim lent from a tier goes home: the host does not serve it.
            if lent(slots, self.lend, layer, f.evict) {
                continue;
            }
            let source = &*self.shared.source;
            if victims == Victims::Reached && counts.get(f.evict as usize) == Some(&0) {
                let served =
                    source.paged(layer, f.evict) || source.host_resident(layer, f.evict)?;
                unread += usize::from(!served);
                continue;
            }
            if victims == Victims::Held {
                if !source.host_resident(layer, f.evict)? {
                    kept.push(f.evict);
                }
                continue;
            }
            let served = host_serves(
                source,
                &self.rereads,
                &mut self.unresident,
                layer,
                f.evict,
                HostSite::Pick { admit: f.admit },
            )?;
            if let Served::Unresident(refused) = served {
                match victims {
                    Victims::Resident => return Err(GpuError::Unresident { what, refused }),
                    Victims::Reached | Victims::Held => kept.push(f.evict),
                }
            }
        }
        picks.retain(|f| !kept.contains(&f.evict));
        Ok(unread)
    }

    /// A pick's changes, the first on ([`SwapMachine::call_pick`]). The
    /// copies land in victim-slot order, a landing batch a third of them
    /// ([`land_batch_size`]), each batch's event recorded on the copy stream
    /// after its last copy: the layer's card route runs a GEMM batch over
    /// each batch's slots behind its own event, the slots no copy lands in
    /// first, so the copies and the route's GEMMs pipeline instead of the
    /// route waiting for them all. The pick's set is the same either order —
    /// each flip a distinct slot — so only the copy stream's order moves.
    fn move_pool(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        layer: usize,
        picks: &[Flip],
        report: &mut CallPick,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::call_pick";
        if picks.is_empty() {
            return Ok(());
        }
        let i = layer - self.layers.start;
        let mut to = Vec::with_capacity(picks.len());
        for f in picks {
            let Some(Slot::Card(s)) = slots.slot(layer, f.evict) else {
                return Err(GpuError::protocol(
                    WHAT,
                    format!("layer {layer}: victim {} left the stage card", f.evict),
                ));
            };
            to.push(s);
        }
        self.copy.wait(&self.call_read[i])?;
        // The batches' rows before any copy: the layer's places as the stage
        // card reads them, batch 0 the live slots (every victim HOST), batch
        // b the b-th landing batch's admits at their slots, every other
        // expert HOST.
        let row = slots
            .row(layer)
            .ok_or_else(|| GpuError::protocol(WHAT, format!("layer {layer} outside the map")))?;
        let places: Vec<u32> = row
            .iter()
            .map(|&w| match Slot::of(w) {
                Slot::Card(s) => s,
                Slot::Host | Slot::Tier { .. } => HOST,
            })
            .collect();
        let mut order: Vec<(usize, u32)> = picks
            .iter()
            .zip(&to)
            .enumerate()
            .map(|(j, (_, &s))| (j, s))
            .collect();
        // Stage RAM-ready admits (host segment or filled NVMe arena slots)
        // ahead of disk-backed admits so the earliest landing batches complete
        // at PCIe speed and overlap card GEMMs with direct NVMe reads.
        // Non-paged sources return `fast_stage == true` for all experts,
        // preserving ascending slot order.
        order.sort_unstable_by_key(|&(j, s)| {
            (
                u8::from(!self.shared.source.fast_stage(layer, picks[j].admit)),
                s,
            )
        });
        let per = land_batch_size(order.len());
        let batches = order.len().div_ceil(per);
        // The pick's stamp counter ahead of the first job's issue: the lane
        // takes one a staged copy, and the thread that finishes the last
        // stamps the layer's wall at the zero crossing (`Shared::pick_left`).
        self.shared
            .pick_left
            .get(layer)
            .ok_or_else(|| GpuError::protocol(WHAT, format!("layer {layer} outside the map")))?
            .store(order.len() as u64, Ordering::Release);
        {
            let live = self.land.row_mut(i, 0)?;
            live.copy_from_slice(&places);
            for f in picks {
                live[f.evict as usize] = HOST;
            }
            for b in 0..batches {
                let row = self.land.row_mut(i, b + 1)?;
                row.fill(HOST);
                for &(j, s) in &order[b * per..order.len().min((b + 1) * per)] {
                    row[picks[j].admit as usize] = s;
                }
            }
        }
        // Behind the card routes of the layer's last walk, ahead of this one's.
        self.land.publish(stream, i, batches)?;
        for (k, &(j, s)) in order.iter().enumerate() {
            let t = Instant::now();
            self.wait_backlog(WHAT)?;
            report.backlog_us += micros(t);
            report.bytes += self.copy_into(slots, layer, picks[j].admit, s, None, Gate::Waited)?;
            if (k + 1) % per == 0 || k + 1 == order.len() {
                self.land.event(i, k / per).record(&self.copy)?;
            }
        }
        self.call_landed[i].record(&self.copy)?;
        report.land.reserve(batches + 1);
        report.land.push(LandBatch {
            map: self.land.row_dev(i, 0),
            event: None,
        });
        report.land.extend((0..batches).map(|b| LandBatch {
            map: self.land.row_dev(i, b + 1),
            event: Some(self.land.event(i, b)),
        }));
        let moves: Vec<Flip> = picks.iter().map(|f| Flip { layer: i, ..*f }).collect();
        self.rule.settle(&moves).map_err(|e| rule_err(WHAT, e))?;
        for (f, &s) in picks.iter().zip(&to) {
            self.ledger.to_landing(layer, s, f.evict, f.admit, i)?;
            self.queue_tier_words(slots, layer, Some(f.admit), Some(f.evict))?;
            slots.evict(layer, f.evict)?;
            admit_card(slots, self.lend, layer, f.admit, s)?;
            self.changed.push((layer, f.evict, HOST));
            self.changed.push((layer, f.admit, s));
        }
        self.write_changed(stream)?;
        self.agree(layer, slots, WHAT)
    }

    /// Whether a prompt call starting at position `start` returns its
    /// placement at its end ([`SwapRule::call_history`]); a call at 0 clears
    /// the rule's heat first, the placement as it is.
    pub fn call_history(&mut self, start: u32) -> bool {
        self.rule.call_history(start)
    }

    /// Take the heat as it stands for [`SwapMachine::prior`]
    /// ([`SwapRule::keep_prior`]).
    pub fn keep_prior(&mut self) {
        self.rule.keep_prior();
    }

    /// Layer `layer`'s experts by what a decode before the sequence used
    /// ([`SwapRule::prior`]). Refused by name: a layer outside the map.
    pub fn prior(&self, layer: usize) -> Result<Option<&[f64]>, GpuError> {
        const WHAT: &str = "SwapMachine::prior";
        let i = self.rule_layer(layer, WHAT)?;
        self.rule.prior(i).map_err(|e| rule_err(WHAT, e))
    }

    /// End the open call on the engine stream `stream` with the host map
    /// `slots`: every landing slot's landed event waited for and the slot
    /// `Live`; then, when `kept`, the placement stays for the passes after
    /// the call, else every layer returns to the set it started the call
    /// with, the experts the call sent to the host copied back into the slots
    /// of those it admitted, which go back to the host. A call whose walk
    /// returned no layer copies them behind a boundary event of `stream`
    /// (`restore`); one whose walk returned layers
    /// ([`SwapMachine::return_layer`]) returns the rest the same way and
    /// lands them all (`land_returns`). The staging window gates the lane
    /// again. An expert the end sends back that the host does not serve from
    /// resident pages once its pages are read in again goes all the same
    /// (`send_on`), counted ([`CallReport::unresident`]) and followed from
    /// the next boundary on ([`PassReport::faulting`]). The flips the call
    /// picked wait here for the boundary after it ([`PassReport::picked`]).
    /// Refused by name, the machine unchanged: no call open. Any error after
    /// the first change breaks the machine, and so do a call kept whose
    /// walk returned a layer and a staging failure: a kept call waits on the
    /// host within the deadline until the lane has finished every job issued
    /// and refuses a failure before its placement stays, as a return does
    /// before its slots go live.
    pub fn end_call(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        kept: bool,
    ) -> Result<CallReport, GpuError> {
        const WHAT: &str = "SwapMachine::end_call";
        let t0 = Instant::now();
        self.refuse_if_broken(WHAT)?;
        let Some(call) = self.call.take() else {
            return Err(GpuError::state(WHAT, "a prompt call open (begin_call)"));
        };
        let r = self.close_call(stream, slots, &call, kept);
        let restored = self.after_change(r, || "the end of a call".to_string())?;
        self.call_picked = Some(call.report.admitted);
        self.shared.flush.store(call.flush_was, Ordering::Release);
        Ok(CallReport {
            kept,
            restored,
            end_us: micros(t0),
            return_us: self.ret.us,
            unresident: std::mem::take(&mut self.unresident),
            ..call.report
        })
    }

    /// The end's changes ([`SwapMachine::end_call`]); the experts restored.
    fn close_call(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        call: &Call,
        kept: bool,
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "SwapMachine::end_call";
        for l in self.layers.clone() {
            self.land_layer(l, stream)?;
        }
        if kept {
            if self.ret.any() {
                return Err(GpuError::protocol(
                    WHAT,
                    "a call kept whose walk returned layers to the call's start",
                ));
            }
            self.wait_staged_all(WHAT)?;
            self.refuse_staging_failure(WHAT, None)?;
            for l in self.layers.clone() {
                self.agree(l, slots, WHAT)?;
            }
            return Ok(0);
        }
        if !self.ret.any() {
            return self.restore(stream, slots, &call.start);
        }
        self.land_returns(stream, slots, &call.start)
    }

    /// Layer `l`'s (rule layer `i`) pairs back to `was`, its card set at the
    /// call's start: the experts the call admitted and the ones it sent to
    /// the host, ascending ids, zipped; per pair the admitted one `a` to the
    /// host (`send_on`), its slot `s` `Reserved` for the other `v` and the
    /// word a → HOST queued. Each copy `(l, v, s)` is appended to `back`, the
    /// rule's undo flip to `undo`. Refused by name: an unequal count, an
    /// admitted expert off the stage card.
    fn pair_back(
        &mut self,
        slots: &mut SlotMap,
        (i, l): (usize, usize),
        was: &[u32],
        back: &mut Vec<(usize, u32, u32)>,
        undo: &mut Vec<Flip>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::end_call";
        let now: Vec<u32> = self.rule.live(i).map_err(|e| rule_err(WHAT, e))?.collect();
        let came: Vec<u32> = now.iter().copied().filter(|id| !was.contains(id)).collect();
        let went: Vec<u32> = was.iter().copied().filter(|id| !now.contains(id)).collect();
        if came.len() != went.len() {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "layer {l}: the call admitted {came:?} and sent {went:?} to the host, not one \
                     for one"
                ),
            ));
        }
        for (&a, &v) in came.iter().zip(&went) {
            send_on(
                &*self.shared.source,
                &self.rereads,
                (&mut self.unresident, &mut self.faulted),
                l,
                a,
                HostSite::Restore,
            )?;
            let Slot::Card(s) = slots.evict(l, a)? else {
                return Err(GpuError::protocol(
                    WHAT,
                    format!("layer {l}: expert {a} the call admitted is off the stage card"),
                ));
            };
            self.ledger.row_mut(l)[s as usize] = SlotState::Reserved(v);
            self.changed.push((l, a, HOST));
            back.push((l, v, s));
            undo.push(Flip {
                layer: i,
                admit: v,
                evict: a,
                live_at: self.rule.passes(),
            });
        }
        Ok(())
    }

    /// Every layer back to `start`, its card set at the call's start (the
    /// rule's layer numbering, ascending ids): per layer the experts the call
    /// admitted and the ones it sent to the host pair up in ascending ids;
    /// each admitted one goes to the host, and its slot takes the other,
    /// copied behind a boundary event of `stream`. The copies go out as a
    /// pick's do: the call's flush still on, the lane stages them whatever
    /// the window says, and each is issued once the lane has taken in all
    /// but the backlog bound of the jobs before it
    /// ([`SwapMachine::wait_backlog`]), so the next copies stage while the
    /// copy stream runs the current ones and the copy stream never holds
    /// more than that bound behind unstaged jobs; one drain after the last.
    /// The experts copied back.
    fn restore(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        start: &[Vec<u32>],
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "SwapMachine::end_call";
        let mut back = Vec::new();
        let mut undo = Vec::new();
        for (i, l) in self.layers.clone().enumerate() {
            self.pair_back(slots, (i, l), &start[i], &mut back, &mut undo)?;
        }
        self.write_changed(stream)?;
        self.boundary_event.record(stream)?;
        self.copy_waits_boundary = false;
        for &(l, v, s) in &back {
            self.wait_backlog(WHAT)?;
            self.copy_into(slots, l, v, s, None, Gate::Boundary)?;
        }
        self.drain_copies(WHAT)?;
        self.refuse_staging_failure(WHAT, None)?;
        for &(l, v, s) in &back {
            self.queue_tier_words(slots, l, Some(v), None)?;
            admit_card(slots, self.lend, l, v, s)?;
            self.ledger.row_mut(l)[s as usize] = SlotState::Live(v);
            self.changed.push((l, v, s));
        }
        self.write_changed(stream)?;
        self.rule.settle(&undo).map_err(|e| rule_err(WHAT, e))?;
        for l in self.layers.clone() {
            self.agree(l, slots, WHAT)?;
        }
        Ok(back.len())
    }

    /// Layer `layer`'s return to the call's start, inside the call: the
    /// walk asks once the call has read the layer for the last time and its
    /// host service has run — only the call's last unit returns, a call not
    /// kept. On the engine stream `stream` and the host map `slots`, the
    /// layer's pairs ([`SwapMachine::end_call`]'s, ascending ids zipped):
    /// each admitted expert to the host, its slot `Reserved` for the expert
    /// it took the place of, the layer's words a → HOST written; the copy
    /// stream waits for the layer's reader event (its last read of the call,
    /// [`SwapMachine::call_reader`]), and the layer's copies join the call's
    /// queue of returns, those the lane has room for issued now
    /// ([`SwapMachine::return_pump`] issues the rest; the end whatever is
    /// left). The rule, the words v → s and the slots' `Live` wait for the
    /// end: a pick or a reader of the layer is refused by name from here
    /// on. Refused by name, the machine unchanged: no call open, a layer
    /// outside the map, a layer returned already, a layer whose last pick no
    /// reader has waited for. Any error after the first change breaks the
    /// machine.
    pub fn return_layer(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        layer: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SwapMachine::return_layer";
        let t0 = Instant::now();
        self.refuse_if_broken(WHAT)?;
        let Some(call) = self.call.as_ref() else {
            return Err(GpuError::state(WHAT, "a prompt call open (begin_call)"));
        };
        let i = self.rule_layer(layer, WHAT)?;
        let was = call.start[i].clone();
        self.refuse_returned(i, layer, WHAT)?;
        if let Some((s, st)) = self.ledger.landing(layer) {
            return Err(GpuError::protocol(
                WHAT,
                format!(
                    "layer {layer}: slot {s} is {st:?} from its last pick, which no reader has \
                     waited for (call_reader)"
                ),
            ));
        }
        let (mut back, mut undo) = (Vec::new(), Vec::new());
        let r = self
            .pair_back(slots, (i, layer), &was, &mut back, &mut undo)
            .and_then(|()| self.write_changed(stream))
            .and_then(|()| match back.is_empty() {
                true => Ok(()),
                false => self.copy.wait(&self.call_read[i]).map_err(GpuError::from),
            });
        self.after_change(r, || format!("the call's return of layer {layer}"))?;
        let ret = &mut self.ret;
        ret.asked[i] = true;
        ret.left[i] = back.len();
        ret.pending
            .extend(back.iter().map(|&(l, v, s)| (l, v, s, Gate::Returned)));
        ret.back.extend(back);
        ret.undo.extend(undo);
        let r = self.issue_returns(slots, None);
        self.after_change(r, || format!("the call's return of layer {layer}"))?;
        self.ret.us += micros(t0);
        Ok(())
    }

    /// Issue the call's queued return copies ([`SwapMachine::return_layer`])
    /// while the lane holds fewer than [`RETURN_AHEAD`] of the machine's jobs
    /// unstaged; past that, wait for the lane until `stop` (given the copies
    /// this pump issued) says to stop or the queue is empty. `stop` is the
    /// caller's moment: the walk's is the next layer's download landing, so
    /// the copies fill the host's wait for the card's front and the layer's
    /// pick issues its own behind at most [`RETURN_AHEAD`] of them. The
    /// copies issued. Refused by name: no call open; a lane that stages no
    /// job within the deadline while copies wait, which breaks the machine,
    /// as does any error after the first copy.
    pub fn return_pump(
        &mut self,
        slots: &SlotMap,
        mut stop: impl FnMut(usize) -> Result<bool, GpuError>,
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "SwapMachine::return_pump";
        let t0 = Instant::now();
        self.refuse_if_broken(WHAT)?;
        if self.call.is_none() {
            return Err(GpuError::state(WHAT, "a prompt call open (begin_call)"));
        }
        let r = self.issue_returns(slots, Some(&mut stop));
        let r = self.after_change(r, || "the call's return pump".to_string());
        self.ret.us += micros(t0);
        r
    }

    /// The call's return copies queued and not issued yet: how far the lane
    /// fell behind, a timing the walk's price never reads
    /// ([`runtime::xsplit::ReturnCost`]).
    #[must_use]
    pub fn returns_owed(&self) -> usize {
        self.ret.pending.len()
    }

    /// The call's queued return copies issued while the lane holds fewer
    /// than [`RETURN_AHEAD`] of the machine's jobs unstaged: with no `stop`,
    /// those that fit now and no wait ([`SwapMachine::return_layer`]); with
    /// one, `stop` asked (given the copies issued) before every copy and
    /// every turn of the wait for the lane, until it says so or the queue is
    /// empty ([`SwapMachine::return_pump`]). The copies issued.
    fn issue_returns(
        &mut self,
        slots: &SlotMap,
        mut stop: Option<&mut dyn FnMut(usize) -> Result<bool, GpuError>>,
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "SwapMachine::return_pump";
        let mut issued = 0usize;
        let (mut turns, mut since) = (0u32, Instant::now());
        while !self.ret.pending.is_empty() {
            if let Some(stop) = stop.as_mut()
                && stop(issued)?
            {
                break;
            }
            let waiting = self.jobs_issued - self.shared.served.load(Ordering::Acquire);
            if waiting < RETURN_AHEAD {
                self.issue_return(slots)?;
                issued += 1;
                (turns, since) = (0, Instant::now());
                continue;
            }
            if stop.is_none() {
                break;
            }
            if since.elapsed() > self.shared.deadline {
                return Err(GpuError::protocol(
                    WHAT,
                    format!(
                        "the lane took in no job of the call's last {RETURN_AHEAD} in {:?} \
                         (deadline {:?}) with {} return copies waiting",
                        since.elapsed(),
                        self.shared.deadline,
                        self.ret.pending.len()
                    ),
                ));
            }
            if turns < 256 {
                std::hint::spin_loop();
                turns += 1;
            } else {
                std::thread::sleep(Duration::from_micros(20));
            }
        }
        Ok(issued)
    }

    /// The call's next queued return copy issued ([`SwapMachine::copy_into`],
    /// its gate the one it was queued with), and its layer's return-landed
    /// event recorded on the copy stream after the layer's last.
    fn issue_return(&mut self, slots: &SlotMap) -> Result<(), GpuError> {
        let Some((l, v, s, gate)) = self.ret.pending.pop_front() else {
            return Ok(());
        };
        self.copy_into(slots, l, v, s, None, gate)?;
        let i = l - self.layers.start;
        self.ret.left[i] -= 1;
        if self.ret.left[i] == 0 {
            self.call_returned[i].record(&self.copy)?;
            self.ret.recorded[i] = true;
        }
        Ok(())
    }

    /// The end of a call whose walk returned layers
    /// ([`SwapMachine::return_layer`]): the layers it did not return paired
    /// back to `start` as `restore` pairs them, behind a boundary event of
    /// `stream`; every copy not issued yet issued against the machine's
    /// backlog bound; a host wait, within the deadline, until the lane has
    /// staged every job (so a staging failure is refused by name before any
    /// slot goes live); then the engine stream waits for each layer's
    /// return-landed event — the one order between the copies still running
    /// and the words — and the words v → s, the slots `Live` and the rule's
    /// undo: `restore`'s end state, slot for slot. The experts copied back.
    fn land_returns(
        &mut self,
        stream: &CudaStream,
        slots: &mut SlotMap,
        start: &[Vec<u32>],
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "SwapMachine::end_call";
        let (mut rest, mut undo) = (Vec::new(), Vec::new());
        for (i, l) in self.layers.clone().enumerate() {
            if self.ret.asked[i] {
                continue;
            }
            let from = rest.len();
            self.pair_back(slots, (i, l), &start[i], &mut rest, &mut undo)?;
            self.ret.left[i] = rest.len() - from;
        }
        if !rest.is_empty() {
            self.write_changed(stream)?;
            self.boundary_event.record(stream)?;
            self.copy_waits_boundary = false;
        }
        self.ret
            .pending
            .extend(rest.iter().map(|&(l, v, s)| (l, v, s, Gate::Boundary)));
        self.ret.back.extend(rest);
        self.ret.undo.extend(undo);
        while !self.ret.pending.is_empty() {
            self.wait_backlog(WHAT)?;
            self.issue_return(slots)?;
        }
        self.wait_staged_all(WHAT)?;
        self.refuse_staging_failure(WHAT, None)?;
        for (i, &recorded) in self.ret.recorded.iter().enumerate() {
            if recorded {
                stream.wait(&self.call_returned[i])?;
            }
        }
        let back = std::mem::take(&mut self.ret.back);
        for &(l, v, s) in &back {
            self.queue_tier_words(slots, l, Some(v), None)?;
            admit_card(slots, self.lend, l, v, s)?;
            self.ledger.row_mut(l)[s as usize] = SlotState::Live(v);
            self.changed.push((l, v, s));
        }
        self.write_changed(stream)?;
        let undo = std::mem::take(&mut self.ret.undo);
        self.rule.settle(&undo).map_err(|e| rule_err(WHAT, e))?;
        for l in self.layers.clone() {
            self.agree(l, slots, WHAT)?;
        }
        Ok(back.len())
    }

    /// Wait, within the deadline, until the lane has finished (staged, or
    /// failed) every job issued; past it the refusal of `what` names the
    /// count.
    fn wait_staged_all(&self, what: &'static str) -> Result<(), GpuError> {
        let issued = self.jobs_issued;
        let shared = &self.shared;
        let staged = || shared.served.load(Ordering::Acquire) >= issued;
        match shared.wait_until(staged, Some(shared.deadline)) {
            Ok(true) => Ok(()),
            Ok(false) => Err(GpuError::protocol(what, "the lane has stopped")),
            Err(waited) => Err(GpuError::protocol(
                what,
                format!(
                    "the lane finished {} of the {issued} jobs issued in {waited:?} (deadline \
                     {:?})",
                    shared.served.load(Ordering::Acquire),
                    shared.deadline
                ),
            )),
        }
    }

    /// Refuse `what` at rule layer `i` (`layer` in the map) when the open
    /// call returned it ([`SwapMachine::return_layer`]).
    fn refuse_returned(&self, i: usize, layer: usize, what: &'static str) -> Result<(), GpuError> {
        if self.ret.asked.get(i).copied().unwrap_or(false) {
            return Err(GpuError::protocol(
                what,
                format!(
                    "layer {layer} returned to the call's start already (return_layer): no pick \
                     or read of it until the call's end"
                ),
            ));
        }
        Ok(())
    }

    /// The open call's floor from its next pick on: the least count an
    /// admitted expert has in a pick's counts ([`CallCfg::floor`]). Refused
    /// by name with no call open.
    pub fn set_call_floor(&mut self, floor: u32) -> Result<(), GpuError> {
        match self.call.as_mut() {
            Some(c) => {
                c.cfg.floor = floor;
                Ok(())
            }
            None => Err(GpuError::state(
                "SwapMachine::set_call_floor",
                "a prompt call open (begin_call)",
            )),
        }
    }

    /// The open call's pick path's backlog bound from its next pick on: the
    /// most of the call's jobs the lane may leave unstaged when a
    /// pick issues another. The call's own until this; the boundary's issue
    /// path keeps the machine's bound whatever this says, and the call's end
    /// drops the value with the call. Refused by name with no call open and
    /// for a bound of no jobs.
    pub fn set_call_backlog(&mut self, backlog: u64) -> Result<(), GpuError> {
        const WHAT_B: &str = "SwapMachine::set_call_backlog";
        if backlog == 0 {
            return Err(GpuError::shape(
                WHAT_B,
                "a backlog bound of at least one job (a pick always leaves the \
                 lane one to take)",
            ));
        }
        match self.call.as_mut() {
            Some(c) => {
                c.backlog = backlog;
                Ok(())
            }
            None => Err(GpuError::state(WHAT_B, "a prompt call open (begin_call)")),
        }
    }

    /// Read each pick's `staged_us` back, after the call's end: the layer's
    /// stamp less the pick's start, whole microseconds, 0 where the layer
    /// stamped nothing past the pick's start (a pick that moved nothing). A
    /// layer the call picks again keeps one stamp cell, so an earlier pick
    /// of it reads the later crossing. The stamps are final once every copy
    /// landed; the call's end orders the engine stream behind the copies, not
    /// the host, so a caller reads them after it has synchronized the engine
    /// stream (the engine's readback of the prompt's last token).
    pub fn fill_staged_us(&self, picks: &mut [(usize, CallPick)]) {
        for (_, p) in picks.iter_mut() {
            let stamp = self
                .shared
                .pick_stamp_ns
                .get(p.layer)
                .map_or(0, |s| s.load(Ordering::Acquire));
            p.staged_us = stamp.checked_sub(p.pick_at_ns).map_or(0, |ns| ns / 1_000);
        }
    }

    /// Whether a prompt call is open.
    #[must_use]
    pub fn call_open(&self) -> bool {
        self.call.is_some()
    }

    /// Stage every queued job whatever the window says and wait, within the
    /// deadline, for the copy stream to drain; past it the refusal of
    /// `what` names the wait. The flush is as it was after.
    fn drain_copies(&self, what: &'static str) -> Result<(), GpuError> {
        let was = self.shared.flush.swap(true, Ordering::AcqRel);
        let r = poll_drained(&self.copy, self.shared.deadline).map_err(|e| match e {
            Drain::Driver(e) | Drain::Exit(e) => e,
            Drain::Late(waited) => GpuError::protocol(
                what,
                format!(
                    "the copy stream did not drain in {waited:?} (deadline {:?})",
                    self.shared.deadline
                ),
            ),
        });
        self.shared.flush.store(was, Ordering::Release);
        r
    }

    /// The bound on every host wait the machine makes
    /// ([`MachineCfg::deadline`]).
    #[must_use]
    pub fn deadline(&self) -> Duration {
        self.shared.deadline
    }

    /// The machine's source: what the expert stream ([`super::xstream`])
    /// copies a prompt unit's streamed experts from.
    #[must_use]
    pub(crate) fn source(&self) -> Arc<dyn SwapSource> {
        Arc::clone(&self.shared.source)
    }
}

/// FNV-1a 64 over `counts`, each a little-endian `u32`: a pick's input
/// ([`CallPick::counts`]).
fn counts_digest(counts: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &c in counts {
        for b in c.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

impl Drop for SwapMachine {
    fn drop(&mut self) {
        let deadline = self.shared.deadline;
        let joined = self.lane.stop(&self.shared, deadline);
        // A copy still waiting for a ticket the thread never published is let
        // through, so the stream can drain before the ring is freed.
        let released = self.shared.release_waits(self.jobs_issued).is_ok();
        // The copy stream waits on no host word now, only on boundary events
        // of the engine stream. Past the deadline (an engine stream held by
        // something else) the ring and the words are leaked, never freed
        // under a copy that may still read them. A thread still inside the
        // source past the deadline is left to finish on its own with its
        // reference, and the shared state is leaked too: its last owner would
        // free pinned pages and the source on that thread, inside the driver
        // beside whatever this process runs next.
        let ring_bytes = (RING_SLOTS * self.shared.ring.slot_bytes()) as u64;
        let words_bytes = (2 * RING_SLOTS * WORD_STRIDE) as u64;
        let leak = if !joined {
            Some(Leak {
                reason: LeakReason::Join,
                code: None,
                ring_bytes,
                words_bytes,
            })
        } else if !released {
            Some(Leak {
                reason: LeakReason::Release,
                code: None,
                ring_bytes,
                words_bytes,
            })
        } else {
            match poll_drained(&self.copy, deadline) {
                Ok(()) => None,
                // The process's exit takes the ring, the words and the
                // source with it: nothing is freed under the driver, and
                // nothing is named.
                Err(Drain::Exit(_)) => {
                    std::mem::forget(Arc::clone(&self.shared));
                    return;
                }
                Err(Drain::Late(_)) => Some(Leak {
                    reason: LeakReason::Drain,
                    code: None,
                    ring_bytes,
                    words_bytes,
                }),
                Err(Drain::Driver(e)) => Some(Leak::fault(&e, ring_bytes, words_bytes)),
            }
        };
        if let Some(leak) = leak {
            std::mem::forget(Arc::clone(&self.shared));
            match LEAK_SINK.get() {
                Some(sink) => sink(&leak),
                None => eprintln!(
                    "SwapMachine drop: leaked the staging ring ({} B), the staging words ({} B) \
                     and the source: {}",
                    leak.ring_bytes,
                    leak.words_bytes,
                    leak.reason.word()
                ),
            }
        }
    }
}

/// A flip's layer in the map's numbering, the rule's layer offset by `start`.
trait LayerOf {
    fn layer_of(&self, start: usize) -> usize;
}

impl LayerOf for Flip {
    fn layer_of(&self, start: usize) -> usize {
        start + self.layer
    }
}

fn rule_err(what: &'static str, e: runtime::swaprule::SwapRuleError) -> GpuError {
    GpuError::Plan {
        what,
        source: Box::new(e),
    }
}

/// Layer `layer`'s expert `id` onto stage card slot `slot` of `slots`: an
/// expert the host computes is admitted; one homed on a tier is lent
/// ([`SlotMap::lend`]) by a machine that lends (`lend`), and refused by name
/// by one that does not ([`SlotMap::admit`] takes only an expert the host
/// computes). The words of the tiers' copies are
/// [`SwapMachine::queue_tier_words`]'s.
fn admit_card(
    slots: &mut SlotMap,
    lend: bool,
    layer: usize,
    id: u32,
    slot: u32,
) -> Result<(), GpuError> {
    match slots.slot(layer, id) {
        Some(Slot::Tier { .. }) if lend => slots.lend(layer, id, slot).map(drop),
        _ => slots.admit(layer, id, Slot::Card(slot)),
    }
}

/// Layer `layer`'s expert `id` is lent to the stage card: only a machine that
/// lends (`lend`) has any, so one that does not never reads the map's lent
/// entries.
fn lent(slots: &SlotMap, lend: bool, layer: usize, id: u32) -> bool {
    lend && slots.is_lent(layer, id)
}

/// The machine's one decision whether the host serves layer `layer`'s
/// expert `id`, sent to the host at `site`, from resident pages, made on the
/// machine's thread for every expert it sends there: an NVMe-paged expert is
/// served on demand through the NVMe tier's direct-IO arena (and staged via
/// `DirectFile` when promoted again), so an evicted card expert never needs
/// to be pre-filled into the arena before leaving the card; otherwise resident
/// now, it does;
/// else its pages are read in again ([`SwapSource::prepare_victim`]) and it
/// is asked once more — a page the page cache let go since the load or the
/// lane's prepare, read back at a page fault's cost once and
/// counted in `rereads`. Still not resident (the host set does not hold it,
/// or the page cache let it go again in between), the host would serve it
/// from the file: counted in `unresident`, and the site's to refuse or to
/// send it on. A free function, not a method a source could override: the
/// decision and its counts are the machine's.
fn host_serves(
    source: &dyn SwapSource,
    rereads: &Rereads,
    unresident: &mut Unresidents,
    layer: usize,
    id: u32,
    site: HostSite,
) -> Result<Served, GpuError> {
    if source.paged(layer, id) {
        return Ok(Served::Resident);
    }
    if source.host_resident(layer, id)? {
        return Ok(Served::Resident);
    }
    let t0 = Instant::now();
    source.prepare_victim(layer, id)?;
    if !source.host_resident(layer, id)? {
        let u = Unresident { layer, id, site };
        unresident.note(u);
        return Ok(Served::Unresident(u));
    }
    let bytes: usize = source.part_bytes(layer).iter().sum();
    rereads.note(bytes as u64, nanos(t0));
    Ok(Served::Resident)
}

/// Layer `layer`'s expert `id` to the host at `site`, a site whose flip
/// already moved or must (a boundary's landing victim, whose admit's copy
/// has landed; a spare slot's at the load; one a reset or a call's end
/// sends back): `host_serves` decides and counts in `unresident`, and an
/// expert not resident goes all the same — the host serves it from the
/// file's mapping, the same bytes a page fault at a time — followed in
/// `faulted` (once: a second sending restarts its count) until a boundary
/// finds it resident again or off the host ([`SwapMachine::recheck`]). The
/// one site that refuses instead is a call's pick, before any move
/// ([`Victims`]).
fn send_on(
    source: &dyn SwapSource,
    rereads: &Rereads,
    (unresident, faulted): (&mut Unresidents, &mut Vec<Faulted>),
    layer: usize,
    id: u32,
    site: HostSite,
) -> Result<(), GpuError> {
    if let Served::Unresident(u) = host_serves(source, rereads, unresident, layer, id, site)? {
        faulted.retain(|f| (f.expert.layer, f.expert.id) != (layer, id));
        faulted.push(Faulted {
            expert: u,
            passes: 0,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::lane::Stamp;
    use super::super::slots::{HOST, Slot, SlotMap};
    use super::{
        CardTable, CountRows, LATE_RING, LateAt, LateFlip, LateRing, Nvfp4From, Residency, RuleSet,
        SetDiff, SlotLedger, SlotState, SwapParams, TableCheck, TableOff, Tally, Transform,
        landing_cap,
    };
    use crate::GpuError;

    /// A slot part is its source's bytes moved and checked: a folder plane's
    /// codes in the block's order (`qdot`'s rule), its block scales and the
    /// identity as they are; GGUF NVFP4 blocks give each of the two planes the
    /// card's load splits them into (`planes::split_rows`), 32 and 4 bytes of
    /// each 36, which is the part's target length. A scale byte that is no
    /// UE4M3 scale (0x7F, and bit 7 set) and lengths that are not the
    /// target's are refused by name with the slot unwritten. Mutants:
    /// `Ue4m3Scales` copying without its check — the 0x7F and 0x80 arms take
    /// the bytes; the blocks read as one plane — the lengths are refused.
    #[test]
    fn a_transform_moves_its_bytes_and_refuses_a_byte_that_is_no_scale() {
        let src: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37)).collect();
        let mut want = vec![0u8; src.len()];
        qdot::nvfp4_codes_to_blocks_scalar(&src, &mut want).expect("whole groups");
        let mut got = vec![0xA5u8; src.len()];
        Transform::Nvfp4Codes(Nvfp4From::Plane)
            .apply(&src, &mut got)
            .expect("whole groups");
        assert_eq!(got, want, "the codes in the block's order");
        let scales: Vec<u8> = (0..0x7Fu8).collect();
        let mut slot = vec![0xA5u8; scales.len()];
        Transform::Ue4m3Scales(Nvfp4From::Plane)
            .apply(&scales, &mut slot)
            .expect("every byte below 0x7F is a scale");
        assert_eq!(slot, scales);
        Transform::Identity.apply(&src, &mut got).expect("equal");
        assert_eq!(got, src);
        for bad in [0x7Fu8, 0x80, 0xFF] {
            let mut part = vec![0x10u8; 32];
            part[19] = bad;
            let mut slot = vec![0xA5u8; 32];
            match Transform::Ue4m3Scales(Nvfp4From::Plane).apply(&part, &mut slot) {
                Err(GpuError::Shape { detail, .. }) => assert!(
                    detail.contains("byte 19") && detail.contains("no UE4M3 scale"),
                    "{detail}"
                ),
                other => panic!("byte {bad:#04x} is no scale, got {other:?}"),
            }
            assert!(slot.iter().all(|&b| b == 0xA5), "a refusal wrote the slot");
        }
        match Transform::Identity.apply(&src, &mut [0u8; 63]) {
            Err(GpuError::Shape { detail, .. }) => {
                assert!(detail.contains("64 source bytes"), "{detail}");
            }
            other => panic!("lengths that differ are refused, got {other:?}"),
        }
        // Six GGUF blocks, two rows of three: valid scales, any codes.
        let mut blocks: Vec<u8> = (0..6 * 36u32).map(|i| (i * 89 % 251) as u8).collect();
        for blk in blocks.as_chunks_mut::<36>().0 {
            for b in &mut blk[..4] {
                *b &= 0x7E;
            }
        }
        let (mut codes, mut heads) = (vec![0u8; 6 * 32], vec![0u8; 6 * 4]);
        crate::planes::split_rows(
            crate::planes::Format::Nvfp4,
            3,
            0,
            &blocks,
            &mut codes,
            &mut heads,
        )
        .expect("valid blocks");
        for (t, want) in [
            (Transform::Nvfp4Codes(Nvfp4From::Blocks), &codes),
            (Transform::Ue4m3Scales(Nvfp4From::Blocks), &heads),
        ] {
            assert_eq!(t.target_len(blocks.len()), Some(want.len()), "{t:?}");
            assert_eq!(t.target_len(35), None, "{t:?}");
            let mut slot = vec![0xA5u8; want.len()];
            t.apply(&blocks, &mut slot).expect("valid blocks");
            assert_eq!(&slot, want, "{t:?}: the load's plane");
            let mut whole = vec![0xA5u8; blocks.len()];
            assert!(
                t.apply(&blocks, &mut whole).is_err(),
                "{t:?} into a slot of the blocks"
            );
            let mut bad = blocks.clone();
            bad[36 * 4 + 2] = 0x7F;
            let mut slot = vec![0xA5u8; want.len()];
            match t.apply(&bad, &mut slot) {
                Err(GpuError::Shape { detail, .. }) => {
                    assert!(detail.contains("block 4 sub-block 2"), "{detail}");
                }
                other => panic!("{t:?}: 0x7F is no scale, got {other:?}"),
            }
            assert!(slot.iter().all(|&b| b == 0xA5), "a refusal wrote the slot");
        }
    }

    /// A folder's MXFP4 rows stage as ggml's blocks ([`Transform::Mxfp4Blocks`]): two 32-value
    /// blocks whose value `j` and `j + 16` differ give, per block, the scale byte and then
    /// value `j` in the low nibble and `j + 16` in the high of byte `j`, the layout
    /// `crate::mxfp4::decode_block` reads in value order. A scale plane of
    /// another length, a code plane of no whole 16 bytes, a second plane under another transform,
    /// the code plane alone through `apply` and a scale byte 0xFF (E8M0's NaN, in either block)
    /// are refused by name with the slot unwritten.
    /// Mutant: the nibbles copied in the planes' order (value `2i` low, `2i + 1` high) — the
    /// decode reads other values. Mutant: `apply_with` without the `contains(&0xFF)` check stages
    /// the NaN scale into the slot.
    #[test]
    fn a_folder_mxfp4_expert_stages_as_ggml_blocks() {
        // Value v of block b: v and v + 16 differ, and so do v and 2v but at v = 0. The planes hold
        // values 2i, 2i + 1 in code byte i.
        let value = |b: usize, v: usize| ((7 * v + 3 * b + 5 * (v / 16)) % 16) as u8;
        let codes: Vec<u8> = (0..2)
            .flat_map(|b| (0..16).map(move |i| value(b, 2 * i) | (value(b, 2 * i + 1) << 4)))
            .collect();
        let scales = [0x7Fu8, 0x81];
        let piece = super::Piece {
            bytes: &codes,
            transform: Transform::Mxfp4Blocks,
            with: &scales,
        };
        assert_eq!(piece.target_len(), Some(34));
        let mut slot = [0u8; 34];
        piece.apply(&mut slot).expect("two whole blocks");
        for (b, block) in slot.as_chunks::<17>().0.iter().enumerate() {
            assert_eq!(block[0], scales[b], "block {b}'s scale byte");
            for j in 0..16 {
                let q = block[1 + j];
                assert_eq!(q & 0x0F, value(b, j), "block {b} value {j}");
                assert_eq!(q >> 4, value(b, j + 16), "block {b} value {}", j + 16);
            }
        }
        let mut untouched = [0xAAu8; 34];
        for (src, with) in [(&codes[..], &scales[..1]), (&codes[..30], &scales[..])] {
            assert!(
                Transform::Mxfp4Blocks
                    .apply_with(src, with, &mut untouched)
                    .is_err()
            );
        }
        assert!(
            Transform::Identity
                .apply_with(&codes, &scales, &mut [0u8; 32])
                .is_err()
        );
        assert!(
            Transform::Mxfp4Blocks
                .apply(&codes, &mut untouched)
                .is_err()
        );
        for (nan, block) in [([0xFFu8, 0x81], 0), ([0x7F, 0xFF], 1)] {
            match Transform::Mxfp4Blocks.apply_with(&codes, &nan, &mut untouched) {
                Err(GpuError::Shape { detail, .. }) => assert!(
                    detail.contains(&format!("scale byte {block} is 0xff")),
                    "{detail}"
                ),
                other => panic!("a scale byte 0xff in block {block} is no scale, got {other:?}"),
            }
        }
        // The largest finite scale byte stages.
        Transform::Mxfp4Blocks
            .apply_with(&codes, &[0xFE, 0x00], &mut [0u8; 34])
            .expect("0xfe is a scale");
        assert!(
            untouched.iter().all(|&b| b == 0xAA),
            "a refusal wrote the slot"
        );
    }

    /// A card table against its map and ledger: the map's own copy is off
    /// neither; a copy that kept a landed flip's victim in its old slot is
    /// off both there, and doubles the slot the admitted expert took; a check
    /// with no ledger leaves the ledger's count out. Against another
    /// table, a set off the card counts once per side and a slot order
    /// apart once per entry; another shape is refused by name. Mutant: the
    /// slots named twice counted on the host map, which never holds a stale
    /// entry.
    #[test]
    fn a_card_table_names_its_entries_off_the_map_and_the_ledger() {
        let h = HOST;
        let mut map = SlotMap::from_rows(3..5, 4, vec![0, 1, h, h, 1, h, 0, h]).expect("two rows");
        let at_load = map.stage_view();
        let copy = CardTable::new(3..5, 4, at_load.clone()).expect("the map's copy");
        let none = TableCheck {
            vs_map: 0,
            vs_ledger: Some(0),
            doubled: 0,
            first: Vec::new(),
        };
        let ledger = SlotLedger::of_map(&map).expect("a ledger");
        assert_eq!(copy.check(&map, Some(&ledger)).expect("the copy"), none);
        assert_eq!(copy.check(&map, None).expect("no ledger").vs_ledger, None);
        // Layer 3: expert 1 leaves slot 1, expert 2 lands there; the stale
        // copy kept 1 in slot 1 and wrote 2 there too.
        assert_eq!(map.evict(3, 1).expect("1 off"), Slot::Card(1));
        map.admit(3, 2, Slot::Card(1)).expect("2 into slot 1");
        let ledger = SlotLedger::of_map(&map).expect("a ledger");
        let stale = CardTable::new(3..5, 4, vec![0, 1, 1, h, 1, h, 0, h]).expect("stale");
        let c = stale.check(&map, Some(&ledger)).expect("the stale copy");
        assert_eq!((c.vs_map, c.vs_ledger, c.doubled), (1, Some(1), 1));
        let off = TableOff {
            layer: 3,
            id: 1,
            card: 1,
            map: h,
            ledger: h,
        };
        assert_eq!(c.first, [off]);
        assert_eq!(stale.differ(&at_load).expect("one shape"), 1);
        let landed = CardTable::new(3..5, 4, map.stage_view()).expect("the landed copy");
        assert_eq!(landed.check(&map, Some(&ledger)).expect("landed"), none);
        assert_eq!(landed.differ(&at_load).expect("one shape"), 2);
        assert_eq!(
            landed.sets_vs(&copy).expect("one shape"),
            SetDiff { set: 2, slot: 0 }
        );
        let reordered = CardTable::new(3..5, 4, vec![1, 0, h, h, 1, h, 0, h]).expect("reordered");
        assert_eq!(
            reordered.sets_vs(&copy).expect("one shape"),
            SetDiff { set: 0, slot: 2 }
        );
        assert_eq!(landed.on_card(), 4);
        let one_row = SlotMap::from_rows(3..4, 4, vec![0, h, h, h]).expect("a row");
        let wide = CardTable::new(3..4, 8, vec![h; 8]).expect("8 wide");
        for (e, want) in [
            (
                CardTable::new(3..5, 4, vec![h; 7]).expect_err("7 of 8"),
                "CardTable::new: 7 entries for layers 3..5 of 4 experts",
            ),
            (
                CardTable::new(3..5, 0, Vec::new()).expect_err("no expert"),
                "CardTable::new: 0 entries for layers 3..5 of 0 experts",
            ),
            (
                copy.differ(&[h; 4]).expect_err("half a view"),
                "CardTable::differ: a view of 4 entries against a table of 8",
            ),
            (
                copy.sets_vs(&wide).expect_err("another shape"),
                "CardTable::sets_vs: a table of layers 3..5 of 4 experts against one of 3..4 of 8",
            ),
            (
                copy.check(&one_row, None).expect_err("another map"),
                "CardTable::check: a table of layers 3..5 of 4 experts, a map of layers 3..4 of 4",
            ),
        ] {
            assert_eq!(e.to_string(), want);
        }
    }

    /// The parse takes exactly what the lever's grammar takes
    /// (`bloomery_levers::residency_word`, the one owner), with the same
    /// numbers; the suffix only where the load carries an unhosted pool.
    /// Mutant: a parse of its own that drifts from the lever's.
    #[test]
    fn parse_is_the_levers_grammar() {
        for v in [
            "off",
            "mid-p0-s1",
            "mid-p33-s1",
            "mid-p40-s2",
            "quick-p0-s2",
            "quick-p0-s0",
            "eager-p0-s1",
            "eager-p0-s0",
            "eager",
            "quick",
            "",
            "on",
            "mid",
            "mid-p-s1",
            "mid-p4-s0",
            "mid-p04-s1",
            "mid-p4-s1x",
            "mid-p+4-s1",
            "mid-p0-s1-unhosted",
            "off-unhosted",
        ] {
            assert_eq!(
                Residency::parse_asking(v).is_ok(),
                bloomery_levers::residency_word(v).is_some(),
                "{v:?}"
            );
        }
        // A load that hosts every pool refuses the suffix by name, and one
        // that carries an unhosted pool takes it.
        let e = Residency::parse("mid-p0-s1-unhosted").expect_err("a body that hosts");
        assert!(
            e.to_string()
                .contains("-unhosted asks to keep the churn pool")
        );
        assert_eq!(
            Residency::parse_asking("mid-p0-s1-unhosted").ok(),
            Some(Residency::Mid {
                set: RuleSet::Mid,
                pinned: 0,
                spares: 1
            })
        );
        assert_eq!(
            Residency::parse("mid-p0-s1").ok(),
            Residency::parse_asking("mid-p0-s1").ok()
        );
        assert_eq!(
            Residency::parse("mid-p40-s2").ok(),
            Some(Residency::Mid {
                set: RuleSet::Mid,
                pinned: 40,
                spares: 2
            })
        );
    }

    /// A word's set is the parameters the machine runs: `mid`'s are the
    /// replay's, `quick`'s and `eager`'s their own, the spares and the pinned
    /// count come from the word under every one, and the delay from the model
    /// but under `eager`, which lands a pass later. Mutants: `params` reading
    /// `SwapParams::mid` whatever the set; `eager` at the model's delay.
    #[test]
    fn a_words_set_is_the_rules_parameters() {
        let of = |v: &str| {
            let r = Residency::parse(v).expect("a word");
            r.params(3).expect("a machine")
        };
        let mid = SwapParams::mid(3);
        assert_eq!(of("mid-p7-s1"), (mid, 7));
        let (p, pinned) = of("quick-p7-s2");
        assert_eq!((pinned, p.spares, p.delay, p.decay), (7, 2, 3, 0.98));
        assert_eq!((p.every, p.cap, p.margin, p.min_count), (1, 24, 1.0, 1.0));
        assert_eq!((p.rows, p.carry), (CountRows::Kept, false));
        let (p, pinned) = of("eager-p7-s2");
        assert_eq!((pinned, p.spares, p.delay, p.decay), (7, 2, 1, 0.96));
        assert_eq!((p.every, p.cap, p.margin, p.min_count), (1, 48, 1.5, 2.0));
        assert_eq!((p.rows, p.carry), (CountRows::Ran, true));
        assert_eq!(Residency::Off.params(3), None);
        assert_eq!(Residency::mid(7, 1).word(), "mid-p7-s1");
        for v in ["off", "mid-p0-s1", "quick-p7-s2", "eager-p0-s1"] {
            assert_eq!(Residency::parse(v).expect("a word").word(), v);
        }
    }

    /// A plan that lands at the next boundary copies no more than the landing bytes: the word's own cap
    /// for the small experts of Flash-Next, Mistral 5 Nano, fewer for larger ones, never none. Mutants:
    /// the cap whatever the bytes; the bound in place of a smaller cap; no flip for an expert past it.
    #[test]
    fn a_plan_that_lands_next_is_bound_by_its_bytes() {
        let eager = |mb: f64| landing_cap(48, (mb * 1e6) as usize);
        assert_eq!([1.75, 3.34, 4.0].map(eager), [48; 3]);
        assert_eq!(
            [4.28, 4.96, 11.89, 15.34, 16.85].map(eager),
            [46, 40, 16, 13, 11]
        );
        assert_eq!(
            [landing_cap(4, 16_850_000), eager(250.0), landing_cap(48, 0)],
            [4, 1, 48]
        );
    }

    /// An off tally notes nothing; a live one refuses a slot noted twice, a
    /// note outside its shape and a note of a layer no pass routes, by name.
    #[test]
    fn a_tally_refuses_a_double_and_an_out_of_shape_note() {
        let mut off = Tally::off();
        assert!(off.note(9, 9, 9, 1).is_ok() && !off.covers(0));
        let mut t = Tally::new(2..4, 3, 2, vec![false, true]);
        let unrouted = t.note(3, 0, 0, 1).expect_err("a layer no pass routes");
        assert!(
            unrouted.to_string().contains("no pass routes"),
            "{unrouted}"
        );
        t.note(2, 0, 1, 7).expect("a first note");
        let twice = t.note(2, 0, 1, 8).expect_err("a slot twice");
        assert!(twice.to_string().contains("noted twice"), "{twice}");
        for (layer, row, k) in [(1, 0, 0), (4, 0, 0), (2, 2, 0), (2, 0, 3)] {
            assert!(t.note(layer, row, k, 0).is_err(), "({layer}, {row}, {k})");
        }
        t.clear();
        t.note(2, 0, 1, 8)
            .expect("a cleared tally takes the slot again");
    }

    /// A looped layer's slots are noted once a visit: a whole visit opens the
    /// next, its ids kept for the rule, and a note past the last visit is
    /// refused as noted twice. A layer of one visit keeps the old refusal, a
    /// visit half noted does not open the next, and a clear starts over.
    #[test]
    fn a_tally_counts_a_looped_layers_visits() {
        let mut t = Tally::new(2..4, 2, 1, vec![false, false]);
        assert!(t.set_visits(&[1]).is_err() && t.set_visits(&[1, 0]).is_err());
        t.set_visits(&[1, 3]).expect("layer 3 looped");
        let room = t.again.capacity();
        for pass in 0..2 {
            for visit in 0..3u32 {
                t.note(3, 0, 0, 10 + visit).expect("slot 0");
                assert!(t.note(3, 0, 0, 9).is_err(), "half a visit, pass {pass}");
                t.note(3, 0, 1, 20 + visit).expect("slot 1");
            }
            assert!(t.note(3, 0, 0, 1).is_err(), "a fourth visit");
            t.note(2, 0, 0, 5).expect("slot 0");
            t.note(2, 0, 1, 6).expect("slot 1");
            assert!(t.note(2, 0, 0, 5).is_err(), "a second visit of layer 2");
            let again: Vec<(usize, u32, u32)> =
                t.again.iter().map(|a| (a.cell, a.visit, a.id)).collect();
            assert_eq!(again, [(1, 0, 10), (1, 0, 20), (1, 1, 11), (1, 1, 21)]);
            assert_eq!((t.done[1], &t.ids[2..4]), (2, &[12, 22][..]));
            assert!(t.set_visits(&[1, 1]).is_err(), "a pass noted");
            t.clear();
        }
        assert_eq!(t.again.capacity(), room, "a pass allocated");
        // An earlier visit whose cut slot is not a tail (or that weighs no slot) is refused when
        // the next visit opens, rather than silently cleared.
        t.note_cut(3, 0, 0).expect("cut slot 0");
        t.note(3, 0, 1, 7).expect("note slot 1");
        assert!(
            t.note(3, 0, 0, 8).is_err(),
            "non-tail cut on earlier visit must be refused"
        );
        t.clear();
    }

    /// A cut tail is accounted without being noted: the weighed prefix is what
    /// the machine folds, a cut slot noted or a slot cut twice is refused by
    /// name, and a cell with no weighed slot or a cut that is not the tail has
    /// no weighed prefix.
    #[test]
    fn a_tally_accounts_a_cut_tail_as_neither_noted_nor_missing() {
        let mut t = Tally::new(2..3, 4, 1, vec![false]);
        t.note(2, 0, 0, 7).expect("slot 0");
        t.note(2, 0, 1, 8).expect("slot 1");
        t.note_cut(2, 0, 2).expect("slot 2 cut");
        t.note_cut(2, 0, 3).expect("slot 3 cut");
        assert_eq!(t.accounted(0), t.full());
        assert_eq!(t.weighed(0), Some(2));
        assert!(t.note(2, 0, 2, 1).is_err());
        assert!(t.note_cut(2, 0, 2).is_err() && t.note_cut(2, 0, 0).is_err());
        t.clear();
        t.note(2, 0, 0, 7).expect("slot 0");
        t.note(2, 0, 2, 8).expect("slot 2");
        assert_eq!(t.weighed(0), None, "a hole before the tail");
        t.clear();
        t.note_cut(2, 0, 0).expect("cut");
        assert_eq!(t.weighed(0), None, "nothing weighed");
        let mut off = Tally::off();
        assert!(off.note_cut(9, 9, 9).is_ok());
    }

    /// A call's pick takes a live slot from its victim to `Landing`, and the
    /// layer's reader makes it `Live`: the slot is named throughout, only a
    /// slot live with the named victim takes a landing, and landing touches
    /// its own layer alone.
    #[test]
    fn a_pick_lands_through_landing_to_live() {
        let h = HOST;
        let map = SlotMap::from_rows(3..5, 4, vec![0, 1, h, h, 1, h, 0, h]).expect("two rows");
        let mut ledger = SlotLedger::of_map(&map).expect("a ledger");
        assert_eq!(
            ledger.row(3),
            Some(&[SlotState::Live(0), SlotState::Live(1)][..])
        );
        ledger
            .to_landing(3, 1, 1, 3, 0)
            .expect("slot 1 holds victim 1");
        assert_eq!(
            ledger.landing(3),
            Some((1, SlotState::Landing { e: 3, event: 0 }))
        );
        assert_eq!(ledger.landing(4), None);
        let before = ledger.clone();
        for (layer, slot, victim) in [(3, 1, 1), (3, 0, 1), (4, 0, 0), (5, 0, 0), (3, 2, 0)] {
            assert!(
                ledger.to_landing(layer, slot, victim, 2, 0).is_err(),
                "layer {layer} slot {slot} victim {victim}"
            );
            assert_eq!(ledger, before);
        }
        assert!(!ledger.land(4), "layer 4 holds no landing");
        assert!(ledger.land(3));
        assert_eq!(
            ledger.row(3),
            Some(&[SlotState::Live(0), SlotState::Live(3)][..])
        );
        assert!(!ledger.land(3) && !ledger.land(9));
    }

    /// The late-flip ring holds what the boundaries noted and counts what a
    /// full ring drops — never dropping a line silently — and a take empties
    /// both. A ring that overwrote or dropped silently would answer fewer
    /// than the passes counted late.
    #[test]
    fn the_late_ring_counts_what_a_full_ring_drops() {
        let mut ring = LateRing::default();
        let flip = |layer: usize| LateFlip {
            layer,
            ..LateFlip::default()
        };
        for layer in 0..LATE_RING {
            ring.note(flip(layer));
        }
        assert_eq!(ring.flips.len(), LATE_RING, "the ring holds its bound");
        assert_eq!(ring.dropped, 0);
        ring.note(flip(LATE_RING));
        assert_eq!(ring.flips.len(), LATE_RING, "a full ring keeps its bound");
        assert_eq!(ring.dropped, 1, "the dropped line is counted");
        let log = ring.take();
        assert_eq!(
            (log.flips.len(), log.dropped),
            (LATE_RING, 1),
            "the take answers the ring's whole count"
        );
        assert_eq!(log.flips.first().map(|f| f.layer), Some(0));
        let again = ring.take();
        assert!(
            again.flips.is_empty() && again.dropped == 0,
            "the take empties the ring"
        );
    }

    /// A late flip's five terms sum to its issue→boundary budget wherever
    /// its job stood, and the one it stood in runs to the boundary: queued,
    /// preparing, prepared and not staged, staged; a job whose cell a later
    /// one took holds no term.
    #[test]
    fn a_late_flips_terms_close_its_budget() {
        let now = 10_000;
        let terms = |f: &LateFlip| f.queue_ns + f.prepare_ns + f.wait_ns + f.read_ns + f.copy_ns;
        let queued = Stamp {
            queued: 1_000,
            ahead: 3,
            ..Stamp::default()
        };
        let cases = [
            (queued, LateAt::Queued, [9_000, 0, 0, 0, 0]),
            (
                Stamp {
                    prepare_at: 2_000,
                    ..queued
                },
                LateAt::Preparing,
                [1_000, 8_000, 0, 0, 0],
            ),
            (
                Stamp {
                    prepare_at: 2_000,
                    prepare: 3_000,
                    ..queued
                },
                LateAt::Staging,
                [1_000, 3_000, 5_000, 0, 0],
            ),
            (
                Stamp {
                    prepare_at: 2_000,
                    prepare: 3_000,
                    read: 1_500,
                    staged: 7_500,
                    ..queued
                },
                LateAt::Staged,
                [1_000, 3_000, 1_000, 1_500, 2_500],
            ),
        ];
        for (stamp, at, want) in cases {
            let f = LateFlip::of(Some(stamp), now);
            assert_eq!(f.at, at, "{stamp:?}");
            assert_eq!(
                [f.queue_ns, f.prepare_ns, f.wait_ns, f.read_ns, f.copy_ns],
                want,
                "{at:?}"
            );
            assert_eq!(terms(&f), f.budget_ns, "{at:?}: the terms close the budget");
            assert_eq!((f.budget_ns, f.ahead), (9_000, 3), "{at:?}");
        }
        let gone = LateFlip::of(None, now);
        assert_eq!(
            (gone.at, gone.budget_ns, terms(&gone)),
            (LateAt::Gone, 0, 0)
        );
    }

    /// Prompt pick and restore sites skip synchronous victim pre-fills for
    /// experts paged by the NVMe tier (which serves them on demand via direct
    /// I/O), while decode boundaries and non-paged experts keep checking and
    /// preparing residency as before.
    #[test]
    fn host_serves_skips_paged_prompt_pick_and_restore_victims() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use super::{HostSite, Piece, Rereads, Served, SwapSource, Unresidents, host_serves};

        struct FakeSource {
            paged: bool,
            resident: AtomicBool,
            prepares: AtomicUsize,
        }

        impl SwapSource for FakeSource {
            fn part_bytes(&self, _layer: usize) -> &[usize] {
                &[4096]
            }

            fn union_tag(&self) -> Result<String, crate::GpuError> {
                Ok("fake".to_string())
            }

            fn source(
                &self,
                _layer: usize,
                _id: u32,
                _part: usize,
            ) -> Result<Piece<'_>, crate::GpuError> {
                Ok(Piece {
                    bytes: &[],
                    transform: Transform::Identity,
                    with: &[],
                })
            }

            fn dest(
                &self,
                _layer: usize,
                _part: usize,
                _slot: u32,
            ) -> Result<cuda_core::sys::CUdeviceptr, crate::GpuError> {
                Ok(0)
            }

            fn prepare_victim(&self, _layer: usize, _id: u32) -> Result<(), crate::GpuError> {
                self.prepares.fetch_add(1, Ordering::Relaxed);
                self.resident.store(true, Ordering::Relaxed);
                Ok(())
            }

            fn host_resident(&self, _layer: usize, _id: u32) -> Result<bool, crate::GpuError> {
                Ok(self.resident.load(Ordering::Relaxed))
            }

            fn paged(&self, _layer: usize, _id: u32) -> bool {
                self.paged
            }

            fn release_host(&self, _layer: usize, _id: u32) -> Result<u64, crate::GpuError> {
                Ok(0)
            }
        }

        let paged = FakeSource {
            paged: true,
            resident: AtomicBool::new(false),
            prepares: AtomicUsize::new(0),
        };
        let rereads = Rereads::default();
        let mut unresident = Unresidents::default();
        for site in [
            HostSite::Load,
            HostSite::Boundary { admit: 7, slot: 0 },
            HostSite::Reset,
            HostSite::Pick { admit: 7 },
            HostSite::Restore,
            HostSite::Release,
        ] {
            let got = host_serves(&paged, &rereads, &mut unresident, 0, 3, site).unwrap();
            assert_eq!(
                got,
                Served::Resident,
                "paged victim at {site:?} is served on demand by the NVMe tier"
            );
        }
        assert_eq!(
            paged.prepares.load(Ordering::Relaxed),
            0,
            "paged victims never trigger synchronous pre-fills"
        );
        assert_eq!(
            rereads.take().0,
            0,
            "skipped paged victims record no reread"
        );

        // Non-paged sources still prepare and count victims across sites.
        let unpaged = FakeSource {
            paged: false,
            resident: AtomicBool::new(false),
            prepares: AtomicUsize::new(0),
        };
        let pick = host_serves(
            &unpaged,
            &rereads,
            &mut unresident,
            0,
            3,
            HostSite::Pick { admit: 7 },
        )
        .unwrap();
        assert_eq!(
            pick,
            Served::Resident,
            "non-paged pick victim becomes resident after prepare"
        );
        assert_eq!(
            unpaged.prepares.load(Ordering::Relaxed),
            1,
            "non-paged pick still prepares an unresident victim"
        );
        assert_eq!(
            rereads.take().0,
            1,
            "non-paged pick prepare is counted as a reread"
        );
    }

    /// A source's read-ahead looks at every part of the experts it is asked for:
    /// pages already there are counted and not queued, an expert the arena
    /// serves is passed over, and one with no bytes to lend is a counted
    /// failure behind which the others are still looked at.
    #[test]
    fn a_read_ahead_looks_at_every_part_and_passes_over_the_arenas() {
        use super::{Piece, SwapSource};
        use crate::GpuError;
        use crate::host::page_hint::{HintCounts, Tally};

        const PART: usize = 1 << 20;
        const PAGED: u32 = 1;
        const TORN: u32 = 2;
        struct Held(Vec<u8>);
        impl SwapSource for Held {
            fn part_bytes(&self, _: usize) -> &[usize] {
                &[PART, PART]
            }
            fn union_tag(&self) -> Result<String, GpuError> {
                Ok("held".to_string())
            }
            fn source(&self, _: usize, id: u32, part: usize) -> Result<Piece<'_>, GpuError> {
                if id == TORN {
                    return Err(GpuError::state("Held::source", "this expert"));
                }
                Ok(Piece {
                    bytes: &self.0[part * PART..(part + 1) * PART],
                    transform: Transform::Identity,
                    with: &[],
                })
            }
            fn dest(
                &self,
                _: usize,
                _: usize,
                _: u32,
            ) -> Result<cuda_core::sys::CUdeviceptr, GpuError> {
                Ok(0)
            }
            fn prepare_victim(&self, _: usize, _: u32) -> Result<(), GpuError> {
                Ok(())
            }
            fn host_resident(&self, _: usize, _: u32) -> Result<bool, GpuError> {
                Ok(true)
            }
            fn paged(&self, _: usize, id: u32) -> bool {
                id == PAGED
            }
            fn release_host(&self, _: usize, _: u32) -> Result<u64, GpuError> {
                Ok(0)
            }
        }

        let source = Held(vec![1; 2 * PART]);
        let tally = Tally::default();
        source.read_ahead(0, &[PAGED], &tally);
        assert_eq!(tally.read(), HintCounts::default(), "the arena's expert");
        source.read_ahead(0, &[PAGED, TORN, 0], &tally);
        let got = tally.read();
        assert_eq!((got.queued, got.failed), (0, 2), "{got:?}");
        let looked = got.resident as usize;
        assert!(
            (2 * PART..2 * PART + (4 << 16)).contains(&looked),
            "{got:?}"
        );
    }
}
