//! The handoff of a token's routed slots to the host tier, on the card
//! ([`HandoffKernels::enqueue_handoff`]): one launch writes the handoff
//! straight into its image in the host-mapped page ([`super::page`]) — the
//! region's sequence word, the router's ids and weights, the activation — so
//! no copy node carries it, and writes each slot's place in the card's routed
//! stacks from the slot map's card copy ([`super::slots`]): the layer's row at
//! the id, [`HOST`] for an expert the card does not hold. The card's routed
//! launches read those places, so which experts the card computes comes from
//! the map alone. An id past the expert count has no place: it raises
//! [`FaultSite::ExpertId`] there.
//!
//! The entries are built per routed slot count a token — `ds41_ffn_handoff`
//! for 6 (DeepSeek-V4.1), `_4` (MiniMax-M3), `_8` (GLM-5.3-Flash), `_9` (Bolt) and
//! `_10` (Qwen3.8), all but the first over one body ([`handoff_at`]) — and the
//! launcher picks the entry from the page's slot count ([`HandoffSlots::of`]),
//! refusing any other by name.
//! `ds41_ffn_handoff_10_cols` writes a row of several columns of ten slots in
//! one launch ([`HandoffKernels::enqueue_handoff_cols`]);
//! [`HandoffKernels::enqueue_places_cols`] writes the places alone of such a
//! row, for a walk whose routing reaches the host by a download, through
//! `crate::card_slots`' `ds41_ffn_places`. `ds41_ffn_handoff_4_tier`,
//! `ffn_handoff_6_tier` and `ds41_ffn_handoff_8_tier` hand over four, six or eight
//! slots of a layer an expert tier holds experts of: the same writes, the slots'
//! tier places and the activation in f32 into
//! the row's tier image ([`HandoffKernels::enqueue_handoff_tier`]);
//! `ds41_ffn_handoff_10_cols_tier` is `_10_cols`'s of such a layer, every
//! column's tier places and activation into the row's tier image
//! ([`HandoffKernels::enqueue_handoff_cols_tier`]).
//! `ffn_handoff_n_tier` is the same writes of a layer at any slot count, the count a
//! launch argument ([`HandoffKernels::enqueue_handoff_tier_n`]): a model whose router picks a
//! count the per-count entries are not built for (Kimi K3's and Hy4-flash's 16) uses it, and
//! the per-count entries stay as they are. A layer at such a count that no tier card holds
//! experts of runs the same entry with its tier writes into a [`TierSink`]
//! ([`HandoffKernels::enqueue_handoff_sunk`]): one entry hands over any count, with a tier and
//! without.

use std::fmt;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use super::page::HandoffLayout;
use super::slots::HOST;
use super::step::HandoffTarget;
use super::tier::{TierImageLayout, TierTarget};
use crate::card_slots::{CardSlotKernels, ColPlaces};
use crate::{FaultSink, FaultSite, GpuError, launch_u32};

/// Threads per block of the handoff.
const HANDOFF_THREADS: u32 = 256;

/// Slots a token of the first entry, `ds41_ffn_handoff`, whose contract
/// spells it as a literal.
const N_USED: usize = 6;
/// Slots a token of the `_4`, `_8`, `_9` and `_10` entries, whose contracts spell
/// them as literals.
const SLOTS_4: usize = 4;
const SLOTS_8: usize = 8;
const SLOTS_9: usize = 9;
const SLOTS_10: usize = 10;
// The instance table's counts are the entries' own.
const _: () = assert!(
    HandoffSlots::Four.n() == SLOTS_4
        && HandoffSlots::Six.n() == N_USED
        && HandoffSlots::Eight.n() == SLOTS_8
        && HandoffSlots::Nine.n() == SLOTS_9
        && HandoffSlots::Ten.n() == SLOTS_10
);

/// The routed slot counts a token the handoff's entries are built for: one
/// entry per count, picked at launch, and every other count refused by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffSlots {
    /// `ds41_ffn_handoff_4`.
    Four,
    /// `ds41_ffn_handoff`.
    Six,
    /// `ds41_ffn_handoff_8`.
    Eight,
    /// `ds41_ffn_handoff_9`.
    Nine,
    /// `ds41_ffn_handoff_10`.
    Ten,
}

/// A slot count no handoff entry serves ([`HandoffSlots::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoffRefused {
    pub n_used: usize,
}

impl fmt::Display for HandoffRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} routed slots a token: the handoff's entries are built for 4, 6, 8, 9 and 10",
            self.n_used
        )
    }
}

impl std::error::Error for HandoffRefused {}

impl HandoffSlots {
    /// The entry for `n_used` slots a token, or the count refused.
    pub fn of(n_used: usize) -> Result<HandoffSlots, HandoffRefused> {
        match n_used {
            4 => Ok(HandoffSlots::Four),
            6 => Ok(HandoffSlots::Six),
            8 => Ok(HandoffSlots::Eight),
            9 => Ok(HandoffSlots::Nine),
            10 => Ok(HandoffSlots::Ten),
            _ => Err(HandoffRefused { n_used }),
        }
    }

    /// The entry's slot count.
    #[must_use]
    pub const fn n(self) -> usize {
        match self {
            HandoffSlots::Four => 4,
            HandoffSlots::Six => 6,
            HandoffSlots::Eight => 8,
            HandoffSlots::Nine => 9,
            HandoffSlots::Ten => 10,
        }
    }
}

#[cuda_module]
mod handoff_kernels {
    use super::*;

    /// The handoff, written straight into its image in the host-mapped page,
    /// and the card's places — one thread per activation value `d < n`,
    /// which copies `x[d]` to the image's word `x_at + d`. Threads `s < 6`
    /// also copy slot `s`'s id and weight to words `ids_at + s` and `wts_at +
    /// s` and write `sel[s] = map[row_off + id]` — the id's slot in the card's
    /// routed stacks, or [`HOST`]. An id not below `n_expert` has no place:
    /// it raises [`FaultSite::ExpertId`] on `fault` and its `sel` is
    /// [`HOST`], so no card kernel reads a row for it; the id itself goes to
    /// the image as it came. Thread 0 copies the region's sequence word to
    /// `seq_at`.
    /// The go that follows orders every write here before its generation.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 6,
            w_in.len() >= 6,
            map.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 6,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 6,
            x_at >= wts_at + 6,
            image.len() >= x_at + n,
            sel.len() >= 6
        )
    )]
    pub fn ds41_ffn_handoff(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        // SAFETY: d < n <= x.len(), and x_at + d < x_at + n <= image.len(), by
        // the launch contract; the image's words past x_at are the activation's
        // alone, and thread d is word x_at + d's only writer.
        unsafe {
            *image.get_unchecked_mut(x_at as usize + d) = (*x.get_unchecked(d)).to_bits();
        }
        if d < N_USED {
            // SAFETY: d < 6 <= ids_in.len() and w_in.len() by the launch
            // contract.
            let (id, w) = unsafe { (*ids_in.get_unchecked(d), *w_in.get_unchecked(d)) };
            let place = if id < n_expert {
                // SAFETY: id < n_expert, so row_off + id < map.len() by the
                // launch contract.
                unsafe { *map.get_unchecked(row_off as usize + id as usize) }
            } else {
                fault.raise(FaultSite::ExpertId);
                HOST
            };
            // SAFETY: d < 6 <= sel.len(); ids_at + d and wts_at + d lie in the
            // routing's two spans, which the contract keeps apart from each
            // other, from seq_at and from the activation, all inside the image;
            // thread d is each of those words' only writer.
            unsafe {
                *image.get_unchecked_mut(ids_at as usize + d) = id;
                *image.get_unchecked_mut(wts_at as usize + d) = w.to_bits();
                *sel.get_unchecked_mut(d) = place;
            }
        }
        if d == 0 {
            // SAFETY: seq.len() >= 1, and seq_at < ids_at is inside the image
            // and no other span's word, by the launch contract; thread 0 alone
            // writes it.
            unsafe { *image.get_unchecked_mut(seq_at as usize) = *seq.get_unchecked(0) };
        }
    }

    /// [`ds41_ffn_handoff`] of eight slots a token ([`handoff_at`]): threads
    /// `s < 8` copy slot `s`'s id and weight and write its place.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 8,
            w_in.len() >= 8,
            map.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 8,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 8,
            x_at >= wts_at + 8,
            image.len() >= x_at + n,
            sel.len() >= 8
        )
    )]
    pub fn ds41_ffn_handoff_8(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // SLOTS_8 slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<SLOTS_8>(&a, d, &mut image, &mut sel) };
    }

    /// [`ds41_ffn_handoff`] and the row's f32 tier image, with the same
    /// per-thread writes and following go as [`ds41_ffn_handoff_8_tier`].
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 6,
            w_in.len() >= 6,
            map.len() >= row_off + n_expert,
            tmap.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 6,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 6,
            x_at >= wts_at + 6,
            image.len() >= x_at + n,
            tx_at >= tsel_at + 6,
            timage.len() >= tx_at + n,
            sel.len() >= 6,
            tsel.len() >= 6
        )
    )]
    pub fn ffn_handoff_6_tier(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        tmap: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        tsel_at: u32,
        tx_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut timage: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
        mut tsel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // N_USED slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<N_USED>(&a, d, &mut image, &mut sel) };
        let t = TierIn {
            tmap,
            tsel_at,
            tx_at,
        };
        // SAFETY: d < n, and the launch contract is `handoff_tier_at`'s at
        // N_USED slots; thread d is the launch's only thread at d.
        unsafe { handoff_tier_at::<N_USED>(&a, &t, d, &mut timage, &mut tsel) };
    }

    /// [`ds41_ffn_handoff_8`] and the row's f32 tier image
    /// ([`handoff_tier_at`]): beside the handoff and the stage card's places,
    /// threads `s < 8` write `tsel[s] = tmap[row_off + id]` — the id's slot
    /// on the expert tier, or [`HOST`] (an id past `n_expert` has raised
    /// already) — and copy it to the tier image's word `tsel_at + s`; thread
    /// `d` copies `x[d]` to the tier image's word `tx_at + d`. The go that
    /// follows orders every write here before its generation and the tier's
    /// go.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 8,
            w_in.len() >= 8,
            map.len() >= row_off + n_expert,
            tmap.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 8,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 8,
            x_at >= wts_at + 8,
            image.len() >= x_at + n,
            tx_at >= tsel_at + 8,
            timage.len() >= tx_at + n,
            sel.len() >= 8,
            tsel.len() >= 8
        )
    )]
    pub fn ds41_ffn_handoff_8_tier(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        tmap: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        tsel_at: u32,
        tx_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut timage: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
        mut tsel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // SLOTS_8 slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<SLOTS_8>(&a, d, &mut image, &mut sel) };
        let t = TierIn {
            tmap,
            tsel_at,
            tx_at,
        };
        // SAFETY: d < n, and the launch contract is `handoff_tier_at`'s at
        // SLOTS_8 slots; thread d is the launch's only thread at d.
        unsafe { handoff_tier_at::<SLOTS_8>(&a, &t, d, &mut timage, &mut tsel) };
    }

    /// [`ds41_ffn_handoff_8_tier`] at four slots a token: [`ds41_ffn_handoff_4`]
    /// and the row's f32 tier image ([`handoff_tier_at`]), threads `s < 4`
    /// writing the slots' tier places.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 4,
            w_in.len() >= 4,
            map.len() >= row_off + n_expert,
            tmap.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 4,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 4,
            x_at >= wts_at + 4,
            image.len() >= x_at + n,
            tx_at >= tsel_at + 4,
            timage.len() >= tx_at + n,
            sel.len() >= 4,
            tsel.len() >= 4
        )
    )]
    pub fn ds41_ffn_handoff_4_tier(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        tmap: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        tsel_at: u32,
        tx_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut timage: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
        mut tsel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // SLOTS_4 slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<SLOTS_4>(&a, d, &mut image, &mut sel) };
        let t = TierIn {
            tmap,
            tsel_at,
            tx_at,
        };
        // SAFETY: d < n, and the launch contract is `handoff_tier_at`'s at
        // SLOTS_4 slots; thread d is the launch's only thread at d.
        unsafe { handoff_tier_at::<SLOTS_4>(&a, &t, d, &mut timage, &mut tsel) };
    }

    /// [`ds41_ffn_handoff`] of four slots a token ([`handoff_at`]): threads
    /// `s < 4` copy slot `s`'s id and weight and write its place.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 4,
            w_in.len() >= 4,
            map.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 4,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 4,
            x_at >= wts_at + 4,
            image.len() >= x_at + n,
            sel.len() >= 4
        )
    )]
    pub fn ds41_ffn_handoff_4(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // SLOTS_4 slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<SLOTS_4>(&a, d, &mut image, &mut sel) };
    }

    /// [`ds41_ffn_handoff`] of nine slots a token ([`handoff_at`]): threads
    /// `s < 9` copy slot `s`'s id and weight and write its place.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 9,
            w_in.len() >= 9,
            map.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 9,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 9,
            x_at >= wts_at + 9,
            image.len() >= x_at + n,
            sel.len() >= 9
        )
    )]
    pub fn ds41_ffn_handoff_9(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // SLOTS_9 slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<SLOTS_9>(&a, d, &mut image, &mut sel) };
    }

    /// [`ds41_ffn_handoff`] of ten slots a token ([`handoff_at`]): threads
    /// `s < 10` copy slot `s`'s id and weight and write its place.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= 10,
            w_in.len() >= 10,
            map.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= 10,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + 10,
            x_at >= wts_at + 10,
            image.len() >= x_at + n,
            sel.len() >= 10
        )
    )]
    pub fn ds41_ffn_handoff_10(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        let a = HandoffIn {
            ids_in,
            w_in,
            map,
            row_off,
            n_expert,
            x,
            seq,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < n, and the launch contract is `handoff_at`'s at
        // SLOTS_10 slots; thread d is the launch's only thread at d.
        unsafe { handoff_at::<SLOTS_10>(&a, d, &mut image, &mut sel) };
    }

    /// The handoff of `m` columns of ten slots in one launch: one thread per
    /// value `d < m·n` of the columns' activations, which copies `x[d]` to
    /// the image's word `x_at + d`; thread `d` of column `c = d / n` whose
    /// value `e = d % n` is below ten also copies column `c`'s slot `e` —
    /// the router's word `c·pitch + e` — to words `ids_at + 10·c + e` and
    /// `wts_at + 10·c + e` and writes `sel[10·c + e]`, the id's place or
    /// [`HOST`] with [`FaultSite::ExpertId`] raised for an id not below
    /// `n_expert`. Thread 0 copies the region's sequence word to `seq_at`.
    /// Each column's words are what [`ds41_ffn_handoff_10`] writes for it
    /// alone at those offsets. The go that follows orders every write here
    /// before its generation.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            pitch >= 10,
            ids_in.len() >= m * pitch,
            w_in.len() >= m * pitch,
            map.len() >= row_off + n_expert,
            x.len() >= m * n,
            seq.len() >= 1,
            n >= 10,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + m * 10,
            x_at >= wts_at + m * 10,
            image.len() >= x_at + m * n,
            sel.len() >= m * 10
        )
    )]
    pub fn ds41_ffn_handoff_10_cols(
        ids_in: &[u32],
        w_in: &[f32],
        pitch: u32,
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        m: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= m as usize * n as usize {
            return;
        }
        let a = ColsIn {
            ids_in,
            w_in,
            pitch,
            map,
            row_off,
            n_expert,
            x,
            seq,
            n,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < m·n and the launch contract matches `handoff_cols_at::<SLOTS_10>`.
        unsafe { handoff_cols_at::<SLOTS_10>(&a, d, &mut image, &mut sel) };
    }

    /// [`ds41_ffn_handoff_10_cols`] for 8 routed slots a token.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            pitch >= 8,
            ids_in.len() >= m * pitch,
            w_in.len() >= m * pitch,
            map.len() >= row_off + n_expert,
            x.len() >= m * n,
            seq.len() >= 1,
            n >= 8,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + m * 8,
            x_at >= wts_at + m * 8,
            image.len() >= x_at + m * n,
            sel.len() >= m * 8
        )
    )]
    pub fn ds41_ffn_handoff_8_cols(
        ids_in: &[u32],
        w_in: &[f32],
        pitch: u32,
        map: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        m: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= m as usize * n as usize {
            return;
        }
        let a = ColsIn {
            ids_in,
            w_in,
            pitch,
            map,
            row_off,
            n_expert,
            x,
            seq,
            n,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        // SAFETY: d < m·n and the launch contract matches `handoff_cols_at::<SLOTS_8>`.
        unsafe { handoff_cols_at::<SLOTS_8>(&a, d, &mut image, &mut sel) };
    }

    /// [`ds41_ffn_handoff_10_cols`] of a tier layer ([`handoff_cols_tier_at`]):
    /// beside its writes, thread `d` copies `x[d]` to the tier image's word
    /// `tx_at + d`, and the thread of column `c`'s slot `e < 10` writes
    /// `tsel[10·c + e] = tmap[row_off + id]` — the id's slot on the expert
    /// tier, or [`HOST`] (an id past `n_expert` has raised already) — and
    /// copies it to the tier image's word `tsel_at + 10·c + e`. The go that
    /// follows orders every write here before its generation and the tier's
    /// go.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            pitch >= 10,
            ids_in.len() >= m * pitch,
            w_in.len() >= m * pitch,
            map.len() >= row_off + n_expert,
            tmap.len() >= row_off + n_expert,
            x.len() >= m * n,
            seq.len() >= 1,
            n >= 10,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + m * 10,
            x_at >= wts_at + m * 10,
            image.len() >= x_at + m * n,
            tx_at >= tsel_at + m * 10,
            timage.len() >= tx_at + m * n,
            sel.len() >= m * 10,
            tsel.len() >= m * 10
        )
    )]
    pub fn ds41_ffn_handoff_10_cols_tier(
        ids_in: &[u32],
        w_in: &[f32],
        pitch: u32,
        map: &[u32],
        tmap: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        m: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        tsel_at: u32,
        tx_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut timage: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
        mut tsel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= m as usize * n as usize {
            return;
        }
        let a = ColsIn {
            ids_in,
            w_in,
            pitch,
            map,
            row_off,
            n_expert,
            x,
            seq,
            n,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        let t = TierIn {
            tmap,
            tsel_at,
            tx_at,
        };
        // SAFETY: d < m·n, and the launch contract is `handoff_cols_tier_at`'s
        // at ten slots a column; thread d is the launch's only thread at d.
        unsafe {
            handoff_cols_tier_at::<SLOTS_10>(
                &a,
                &t,
                d,
                &mut image,
                &mut timage,
                &mut sel,
                &mut tsel,
            );
        }
    }

    /// [`ds41_ffn_handoff_10_cols_tier`] for 8 routed slots a token.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            pitch >= 8,
            ids_in.len() >= m * pitch,
            w_in.len() >= m * pitch,
            map.len() >= row_off + n_expert,
            tmap.len() >= row_off + n_expert,
            x.len() >= m * n,
            seq.len() >= 1,
            n >= 8,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + m * 8,
            x_at >= wts_at + m * 8,
            image.len() >= x_at + m * n,
            tx_at >= tsel_at + m * 8,
            timage.len() >= tx_at + m * n,
            sel.len() >= m * 8,
            tsel.len() >= m * 8
        )
    )]
    pub fn ds41_ffn_handoff_8_cols_tier(
        ids_in: &[u32],
        w_in: &[f32],
        pitch: u32,
        map: &[u32],
        tmap: &[u32],
        row_off: u32,
        n_expert: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        m: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        tsel_at: u32,
        tx_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut timage: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
        mut tsel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= m as usize * n as usize {
            return;
        }
        let a = ColsIn {
            ids_in,
            w_in,
            pitch,
            map,
            row_off,
            n_expert,
            x,
            seq,
            n,
            seq_at,
            ids_at,
            wts_at,
            x_at,
            fault,
        };
        let t = TierIn {
            tmap,
            tsel_at,
            tx_at,
        };
        // SAFETY: d < m·n and the launch contract matches `handoff_cols_tier_at::<SLOTS_8>`.
        unsafe {
            handoff_cols_tier_at::<SLOTS_8>(
                &a,
                &t,
                d,
                &mut image,
                &mut timage,
                &mut sel,
                &mut tsel,
            );
        }
    }

    /// The handoff of a tier layer at `n_used` slots a token, the count a launch argument: the
    /// writes of [`ds41_ffn_handoff_8_tier`] with `n_used` in place of eight. Thread `d < n`
    /// copies the activation's value `d` into the host image and the tier image; threads `s <
    /// n_used` copy slot `s`'s id and weight into the host image and write its place in the
    /// stage card's stacks (`sel`) and in the tier's (`tsel`, and the tier image's places). An id
    /// not below `n_expert` raises [`FaultSite::ExpertId`] there and its places are [`HOST`].
    /// Thread 0 copies the region's sequence word. The go that follows orders every write before
    /// its generation.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            ids_in.len() >= n_used,
            w_in.len() >= n_used,
            map.len() >= row_off + n_expert,
            tmap.len() >= row_off + n_expert,
            x.len() >= n,
            seq.len() >= 1,
            n >= n_used,
            ids_at >= seq_at + 1,
            wts_at >= ids_at + n_used,
            x_at >= wts_at + n_used,
            image.len() >= x_at + n,
            tx_at >= tsel_at + n_used,
            timage.len() >= tx_at + n,
            sel.len() >= n_used,
            tsel.len() >= n_used
        )
    )]
    pub fn ffn_handoff_n_tier(
        ids_in: &[u32],
        w_in: &[f32],
        map: &[u32],
        tmap: &[u32],
        row_off: u32,
        n_expert: u32,
        n_used: u32,
        x: &[f32],
        seq: &[u32],
        n: u32,
        seq_at: u32,
        ids_at: u32,
        wts_at: u32,
        x_at: u32,
        tsel_at: u32,
        tx_at: u32,
        fault: FaultSink,
        mut image: DisjointSlice<u32>,
        mut timage: DisjointSlice<u32>,
        mut sel: DisjointSlice<u32>,
        mut tsel: DisjointSlice<u32>,
    ) {
        let d = thread::index_1d().get();
        if d >= n as usize {
            return;
        }
        // SAFETY: d < n <= x.len(), x_at + d < x_at + n <= image.len() and tx_at + d < tx_at + n <=
        // timage.len() by the launch contract; the words past x_at and past tx_at are the
        // activation's alone, and thread d is each word's only writer.
        unsafe {
            let v = (*x.get_unchecked(d)).to_bits();
            *image.get_unchecked_mut(x_at as usize + d) = v;
            *timage.get_unchecked_mut(tx_at as usize + d) = v;
        }
        if d < n_used as usize {
            // SAFETY: d < n_used <= ids_in.len() and w_in.len() by the launch contract.
            let (id, w) = unsafe { (*ids_in.get_unchecked(d), *w_in.get_unchecked(d)) };
            let (place, tplace) = if id < n_expert {
                // SAFETY: id < n_expert, so row_off + id < map.len() and tmap.len() by the launch
                // contract.
                unsafe {
                    (
                        *map.get_unchecked(row_off as usize + id as usize),
                        *tmap.get_unchecked(row_off as usize + id as usize),
                    )
                }
            } else {
                fault.raise(FaultSite::ExpertId);
                (HOST, HOST)
            };
            // SAFETY: d < n_used <= sel.len() and tsel.len(); ids_at + d and wts_at + d lie in the
            // routing's two spans, tsel_at + d in the places' span, which the contract keeps apart
            // from each other, from seq_at and from the activations, all inside their images; thread
            // d is each of those words' only writer.
            unsafe {
                *image.get_unchecked_mut(ids_at as usize + d) = id;
                *image.get_unchecked_mut(wts_at as usize + d) = w.to_bits();
                *sel.get_unchecked_mut(d) = place;
                *tsel.get_unchecked_mut(d) = tplace;
                *timage.get_unchecked_mut(tsel_at as usize + d) = tplace;
            }
        }
        if d == 0 {
            // SAFETY: seq.len() >= 1, and seq_at < ids_at is inside the image and no other span's
            // word, by the launch contract; thread 0 alone writes it.
            unsafe { *image.get_unchecked_mut(seq_at as usize) = *seq.get_unchecked(0) };
        }
    }
}

/// What a handoff entry of `N` slots reads ([`handoff_at`]): its arguments
/// but the value count, as [`handoff_kernels::ds41_ffn_handoff`] names them.
struct HandoffIn<'a> {
    ids_in: &'a [u32],
    w_in: &'a [f32],
    map: &'a [u32],
    row_off: u32,
    n_expert: u32,
    x: &'a [f32],
    seq: &'a [u32],
    seq_at: u32,
    ids_at: u32,
    wts_at: u32,
    x_at: u32,
    fault: FaultSink,
}

/// Thread `d`'s part of the handoff of `N` slots a token:
/// `ds41_ffn_handoff`'s rule with `N` in place of six — thread `d` copies
/// `x[d]` to the image's word `x_at + d`; threads `s < N` copy slot `s`'s id
/// and weight to words `ids_at + s` and `wts_at + s` and write `sel[s]`, the
/// id's place or [`HOST`] with [`FaultSite::ExpertId`] raised for an id not
/// below `n_expert`; thread 0 copies the sequence word.
///
/// SAFETY: `d < n`, and no other thread of the launch runs `d`;
/// `ids_in.len()`, `w_in.len()` and `sel.len() >= N`, `n >= N`,
/// `map.len() >= row_off + n_expert`, `x.len() >= n`, `seq.len() >= 1`,
/// `ids_at >= seq_at + 1`, `wts_at >= ids_at + N`, `x_at >= wts_at + N` and
/// `image.len() >= x_at + n`.
#[inline(always)]
unsafe fn handoff_at<const N: usize>(
    a: &HandoffIn<'_>,
    d: usize,
    image: &mut DisjointSlice<u32>,
    sel: &mut DisjointSlice<u32>,
) {
    // SAFETY: d < n <= x.len(), and x_at + d < x_at + n <= image.len(), by
    // this fn's contract; the image's words past x_at are the activation's
    // alone, and thread d is word x_at + d's only writer.
    unsafe {
        *image.get_unchecked_mut(a.x_at as usize + d) = (*a.x.get_unchecked(d)).to_bits();
    }
    if d < N {
        // SAFETY: d < N <= ids_in.len() and w_in.len() by this fn's contract.
        let (id, w) = unsafe { (*a.ids_in.get_unchecked(d), *a.w_in.get_unchecked(d)) };
        let place = if id < a.n_expert {
            // SAFETY: id < n_expert, so row_off + id < map.len() by this fn's
            // contract.
            unsafe { *a.map.get_unchecked(a.row_off as usize + id as usize) }
        } else {
            a.fault.raise(FaultSite::ExpertId);
            HOST
        };
        // SAFETY: d < N <= sel.len(); ids_at + d and wts_at + d lie in the
        // routing's two spans, which the contract keeps apart from each
        // other, from seq_at and from the activation, all inside the image;
        // thread d is each of those words' only writer.
        unsafe {
            *image.get_unchecked_mut(a.ids_at as usize + d) = id;
            *image.get_unchecked_mut(a.wts_at as usize + d) = w.to_bits();
            *sel.get_unchecked_mut(d) = place;
        }
    }
    if d == 0 {
        // SAFETY: seq.len() >= 1, and seq_at < ids_at is inside the image and
        // no other span's word, by this fn's contract; thread 0 alone writes
        // it.
        unsafe { *image.get_unchecked_mut(a.seq_at as usize) = *a.seq.get_unchecked(0) };
    }
}

/// What a tier handoff entry reads beside [`HandoffIn`]: the slot map's tier
/// copy (`tmap`, the card copy's row offsets) and the tier image's two
/// fields, the places at `tsel_at` and the f32 activation at `tx_at`.
struct TierIn<'a> {
    tmap: &'a [u32],
    tsel_at: u32,
    tx_at: u32,
}

/// Thread `d`'s part of a tier handoff of `N` slots a token, after its
/// [`handoff_at`]: thread `d` copies `x[d]` to the tier image's word `tx_at
/// + d`; threads `s < N` write `tsel[s]`, the id's place in the tier view —
/// [`HOST`] for an id not below `n_expert`, which `handoff_at` has raised —
/// and copy it to the tier image's word `tsel_at + s`.
///
/// SAFETY: `d < n`, and no other thread of the launch runs `d`; the
/// contract of `handoff_at` at `N`, and `tmap.len() >= row_off + n_expert`,
/// `tsel.len() >= N`, `tx_at >= tsel_at + N` and `timage.len() >= tx_at +
/// n`.
#[inline(always)]
unsafe fn handoff_tier_at<const N: usize>(
    a: &HandoffIn<'_>,
    t: &TierIn<'_>,
    d: usize,
    timage: &mut DisjointSlice<u32>,
    tsel: &mut DisjointSlice<u32>,
) {
    // SAFETY: d < n <= x.len(), and tx_at + d < tx_at + n <= timage.len(),
    // by this fn's contract; the tier image's words past tx_at are the
    // activation's alone, and thread d is word tx_at + d's only writer.
    unsafe {
        *timage.get_unchecked_mut(t.tx_at as usize + d) = (*a.x.get_unchecked(d)).to_bits();
    }
    if d < N {
        // SAFETY: d < N <= ids_in.len() by this fn's contract.
        let id = unsafe { *a.ids_in.get_unchecked(d) };
        let place = if id < a.n_expert {
            // SAFETY: id < n_expert, so row_off + id < tmap.len() by this
            // fn's contract.
            unsafe { *t.tmap.get_unchecked(a.row_off as usize + id as usize) }
        } else {
            HOST
        };
        // SAFETY: d < N <= tsel.len(); tsel_at + d < tsel_at + N <= tx_at,
        // the places' span, apart from the activation's; thread d is both
        // words' only writer.
        unsafe {
            *tsel.get_unchecked_mut(d) = place;
            *timage.get_unchecked_mut(t.tsel_at as usize + d) = place;
        }
    }
}

/// What a tier handoff of several columns reads ([`handoff_cols_tier_at`]):
/// its arguments but the column count and the tier's, as
/// [`handoff_kernels::ds41_ffn_handoff_10_cols_tier`] names them.
struct ColsIn<'a> {
    ids_in: &'a [u32],
    w_in: &'a [f32],
    pitch: u32,
    map: &'a [u32],
    row_off: u32,
    n_expert: u32,
    x: &'a [f32],
    seq: &'a [u32],
    n: u32,
    seq_at: u32,
    ids_at: u32,
    wts_at: u32,
    x_at: u32,
    fault: FaultSink,
}

/// Thread `d`'s part of a plain handoff of columns of `N` slots.
///
/// SAFETY: `d < m·n` for the launch's `m` columns, and no other thread of the
/// launch runs `d`; the caller's launch contract bounds every slice for `N`.
#[inline(always)]
unsafe fn handoff_cols_at<const N: usize>(
    a: &ColsIn<'_>,
    d: usize,
    image: &mut DisjointSlice<u32>,
    sel: &mut DisjointSlice<u32>,
) {
    // SAFETY: d < m·n <= x.len(), and x_at + d < x_at + m·n <= image.len().
    unsafe {
        *image.get_unchecked_mut(a.x_at as usize + d) = (*a.x.get_unchecked(d)).to_bits();
    }
    let n = a.n as usize;
    let (c, e) = (d / n, d % n);
    if e < N {
        let at = c * a.pitch as usize + e;
        // SAFETY: c < m and e < N <= pitch.
        let (id, w) = unsafe { (*a.ids_in.get_unchecked(at), *a.w_in.get_unchecked(at)) };
        let place = if id < a.n_expert {
            // SAFETY: id < n_expert, so row_off + id < map.len().
            unsafe { *a.map.get_unchecked(a.row_off as usize + id as usize) }
        } else {
            a.fault.raise(FaultSite::ExpertId);
            HOST
        };
        let k = N * c + e;
        // SAFETY: k < N·m <= sel.len(); ids_at + k and wts_at + k are disjoint.
        unsafe {
            *image.get_unchecked_mut(a.ids_at as usize + k) = id;
            *image.get_unchecked_mut(a.wts_at as usize + k) = w.to_bits();
            *sel.get_unchecked_mut(k) = place;
        }
    }
    if d == 0 {
        // SAFETY: seq.len() >= 1 and seq_at < ids_at.
        unsafe { *image.get_unchecked_mut(a.seq_at as usize) = *a.seq.get_unchecked(0) };
    }
}

/// Thread `d`'s part of a tier handoff of columns of `N` slots: column `c = d
/// / n`, value `e = d % n`. Thread `d` copies `x[d]` to the image's word
/// `x_at + d` and to the tier image's word `tx_at + d`; when `e < N` it
/// copies column `c`'s slot `e` — the router's word `c·pitch + e` — to words
/// `ids_at + N·c + e` and `wts_at + N·c + e`, writes `sel[N·c + e]`, the
/// id's place, and `tsel[N·c + e]`, its tier place, both [`HOST`] with
/// [`FaultSite::ExpertId`] raised for an id not below `n_expert`, and copies
/// the tier place to the tier image's word `tsel_at + N·c + e`; thread 0
/// copies the sequence word.
///
/// SAFETY: `d < m·n` for the launch's `m` columns, and no other thread of
/// the launch runs `d`; `pitch >= N`, `ids_in.len()` and `w_in.len() >=
/// m·pitch`, `map.len()` and `tmap.len() >= row_off + n_expert`, `x.len() >=
/// m·n`, `seq.len() >= 1`, `n >= N`, `ids_at >= seq_at + 1`, `wts_at >=
/// ids_at + m·N`, `x_at >= wts_at + m·N`, `image.len() >= x_at + m·n`,
/// `tx_at >= tsel_at + m·N`, `timage.len() >= tx_at + m·n` and `sel.len()`
/// and `tsel.len() >= m·N`.
#[inline(always)]
unsafe fn handoff_cols_tier_at<const N: usize>(
    a: &ColsIn<'_>,
    t: &TierIn<'_>,
    d: usize,
    image: &mut DisjointSlice<u32>,
    timage: &mut DisjointSlice<u32>,
    sel: &mut DisjointSlice<u32>,
    tsel: &mut DisjointSlice<u32>,
) {
    // SAFETY: d < m·n <= x.len(), and x_at + d < x_at + m·n <= image.len()
    // and tx_at + d < tx_at + m·n <= timage.len(), by this fn's contract; the
    // words past x_at and tx_at are the activations' alone, and thread d is
    // each word's only writer.
    unsafe {
        let v = (*a.x.get_unchecked(d)).to_bits();
        *image.get_unchecked_mut(a.x_at as usize + d) = v;
        *timage.get_unchecked_mut(t.tx_at as usize + d) = v;
    }
    let n = a.n as usize;
    let (c, e) = (d / n, d % n);
    if e < N {
        let at = c * a.pitch as usize + e;
        // SAFETY: c < m and e < N <= pitch, so at < m·pitch <= ids_in.len()
        // and w_in.len() by this fn's contract.
        let (id, w) = unsafe { (*a.ids_in.get_unchecked(at), *a.w_in.get_unchecked(at)) };
        let (place, tplace) = if id < a.n_expert {
            let row = a.row_off as usize + id as usize;
            // SAFETY: id < n_expert, so row_off + id < map.len() and
            // tmap.len() by this fn's contract.
            unsafe { (*a.map.get_unchecked(row), *t.tmap.get_unchecked(row)) }
        } else {
            a.fault.raise(FaultSite::ExpertId);
            (HOST, HOST)
        };
        let k = N * c + e;
        // SAFETY: k < N·m <= sel.len() and tsel.len(); ids_at + k and wts_at
        // + k lie in the routing's two spans of N·m words, apart from each
        // other, from seq_at and from the activations; tsel_at + k < tsel_at
        // + N·m <= tx_at, the tier places' span; thread d is the only one at
        // (c, e), so each word's only writer.
        unsafe {
            *image.get_unchecked_mut(a.ids_at as usize + k) = id;
            *image.get_unchecked_mut(a.wts_at as usize + k) = w.to_bits();
            *sel.get_unchecked_mut(k) = place;
            *tsel.get_unchecked_mut(k) = tplace;
            *timage.get_unchecked_mut(t.tsel_at as usize + k) = tplace;
        }
    }
    if d == 0 {
        // SAFETY: seq.len() >= 1, and seq_at < ids_at is inside the image and
        // no other span's word, by this fn's contract; thread 0 alone writes
        // it.
        unsafe { *image.get_unchecked_mut(a.seq_at as usize) = *a.seq.get_unchecked(0) };
    }
}

/// What [`HandoffKernels::enqueue_handoff`] reads: a token's routed ids and
/// weights (the target layout's `n_used` each), and the slot map's card copy
/// with the layer's row at `row_off` (`n_expert` places a row).
pub struct Handoff<'a> {
    pub ids: &'a DeviceBuffer<u32>,
    pub weights: &'a DeviceBuffer<f32>,
    pub map: &'a DeviceBuffer<u32>,
    pub row_off: usize,
    pub n_expert: usize,
}

/// The tier image of a layer no tier card holds experts of, at a slot count no per-count handoff
/// entry is built for: [`HandoffKernels::enqueue_handoff_sunk`] runs the any-count tier entry
/// with its tier writes here, and no card reads them. `n_used + hidden` words of image (the
/// places, then the activation) and `n_used` places. Load-time only.
pub struct TierSink {
    image: DeviceBuffer<u32>,
    tsel: DeviceBuffer<u32>,
    layout: TierImageLayout,
}

impl TierSink {
    /// The sink of a boundary of `n_used` slots over an activation of `hidden` values. A count
    /// of none or past the activation is refused by name, as the tier entry refuses it.
    /// Load-time only.
    pub fn new(stream: &CudaStream, n_used: usize, hidden: usize) -> Result<TierSink, GpuError> {
        if n_used == 0 || n_used > hidden {
            return Err(GpuError::shape(
                "TierSink::new",
                format!(
                    "{n_used} slots over {hidden} values: the any-count entry hands over one \
                     to the activation's width"
                ),
            ));
        }
        let layout = TierImageLayout {
            sel: 0,
            q3: n_used,
            d8: n_used,
            x: n_used,
            n_used,
            q3_words: 0,
            d8_len: 0,
            x_len: hidden,
            hidden,
            cols: 1,
        };
        Ok(TierSink {
            image: DeviceBuffer::zeroed(stream, layout.words())?,
            tsel: DeviceBuffer::zeroed(stream, n_used)?,
            layout,
        })
    }

    /// The sink of a slot count no per-count handoff entry is built for ([`HandoffSlots::of`]),
    /// `None` for a count with one, whose entry writes no tier image. [`TierSink::new`]'s
    /// refusals are its own. Load-time only.
    pub fn unless_built(
        stream: &CudaStream,
        n_used: usize,
        hidden: usize,
    ) -> Result<Option<TierSink>, GpuError> {
        match HandoffSlots::of(n_used) {
            Ok(_) => Ok(None),
            Err(_) => TierSink::new(stream, n_used, hidden).map(Some),
        }
    }

    /// Device bytes of the image and the places.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.image.num_bytes() + self.tsel.num_bytes()
    }
}

/// The handoff's kernels, loaded once by a program whose layers hand their
/// routed slots to the host tier, or alone by a gate.
pub struct HandoffKernels {
    module: handoff_kernels::LoadedModule,
    places: CardSlotKernels,
}

impl HandoffKernels {
    /// The places' kernels the handoff's routes share: for a program that
    /// places a prompt batch's slots beside its handoff.
    #[must_use]
    pub fn places(&self) -> &CardSlotKernels {
        &self.places
    }

    /// Load the handoff's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<HandoffKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the
        // module above; each launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(handoff_kernels, ctx)? };
        Ok(HandoffKernels {
            module,
            places: CardSlotKernels::load(ctx)?,
        })
    }

    /// Enqueue the handoff of `target.layout.n_used` slots a token
    /// (`ds41_ffn_handoff` for 6, `ds41_ffn_handoff_8` for 8,
    /// `ds41_ffn_handoff_9` for 9, `ds41_ffn_handoff_10` for 10; any other
    /// count is refused by name, [`HandoffSlots::of`]): `h`'s routing and
    /// `target`'s activation into `target`'s image, with the region's
    /// sequence word, and each slot's place into `sel`. An id past the stack
    /// raises [`FaultSite::ExpertId`] on `fault` and its place is [`HOST`].
    /// One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_handoff(
        &self,
        stream: &CudaStream,
        h: &Handoff<'_>,
        target: HandoffTarget<'_>,
        fault: FaultSink,
        sel: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let lay = target.layout;
        let slots = HandoffSlots::of(lay.n_used).map_err(|e| GpuError::Shape {
            what: "ds41_ffn_handoff",
            detail: e.to_string(),
        })?;
        let what = match slots {
            HandoffSlots::Four => "ds41_ffn_handoff_4",
            HandoffSlots::Six => "ds41_ffn_handoff",
            HandoffSlots::Eight => "ds41_ffn_handoff_8",
            HandoffSlots::Nine => "ds41_ffn_handoff_9",
            HandoffSlots::Ten => "ds41_ffn_handoff_10",
        };
        let n = lay.hidden;
        let grid = launch_u32(what, "grid", n.div_ceil(HANDOFF_THREADS as usize))?;
        let cfg = LaunchConfig1D::new(grid, HANDOFF_THREADS, 0);
        let (row_off, n_expert) = (
            launch_u32(what, "row_off", h.row_off)?,
            launch_u32(what, "n_expert", h.n_expert)?,
        );
        let at = [
            launch_u32(what, "n", n)?,
            launch_u32(what, "seq_at", lay.seq)?,
            launch_u32(what, "ids_at", lay.ids)?,
            launch_u32(what, "wts_at", lay.weights)?,
            launch_u32(what, "x_at", lay.x)?,
        ];
        match slots {
            HandoffSlots::Six => {
                let prep = self.module.prepare_ds41_ffn_handoff(cfg)?;
                self.module.ds41_ffn_handoff(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    fault,
                    target.image,
                    sel,
                )?;
            }
            HandoffSlots::Eight => {
                let prep = self.module.prepare_ds41_ffn_handoff_8(cfg)?;
                self.module.ds41_ffn_handoff_8(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    fault,
                    target.image,
                    sel,
                )?;
            }
            HandoffSlots::Four => {
                let prep = self.module.prepare_ds41_ffn_handoff_4(cfg)?;
                self.module.ds41_ffn_handoff_4(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    fault,
                    target.image,
                    sel,
                )?;
            }
            HandoffSlots::Nine => {
                let prep = self.module.prepare_ds41_ffn_handoff_9(cfg)?;
                self.module.ds41_ffn_handoff_9(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    fault,
                    target.image,
                    sel,
                )?;
            }
            HandoffSlots::Ten => {
                let prep = self.module.prepare_ds41_ffn_handoff_10(cfg)?;
                self.module.ds41_ffn_handoff_10(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    fault,
                    target.image,
                    sel,
                )?;
            }
        }
        Ok(())
    }
}

impl HandoffKernels {
    /// Enqueue the handoff of a tier layer of four, six or eight slots a token
    /// (`ds41_ffn_handoff_4_tier`, `ffn_handoff_6_tier` or `ds41_ffn_handoff_8_tier`):
    /// [`HandoffKernels::enqueue_handoff`]'s
    /// writes into `target`, and each slot's tier place (from `tmap`, the
    /// slot map's tier copy at the card copy's row offsets) into `tsel` and
    /// with the activation into the f32 tier image `ttarget`. A layout of
    /// another slot count or width, and a tier image of another form
    /// ([`super::tier::TierAct::F32`] only), are refused by name. One launch.
    /// Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's routing, maps, targets, sink and places (rust-quality R8)"
    )]
    pub fn enqueue_handoff_tier(
        &self,
        stream: &CudaStream,
        h: &Handoff<'_>,
        tmap: &DeviceBuffer<u32>,
        (target, ttarget): (HandoffTarget<'_>, TierTarget<'_>),
        fault: FaultSink,
        (sel, tsel): (&mut DeviceBuffer<u32>, &mut DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        let (lay, tl) = (target.layout, ttarget.layout);
        let slots = check_tier(&lay, &tl)?;
        let what = "F32 tier handoff";
        let n = lay.hidden;
        let grid = launch_u32(what, "grid", n.div_ceil(HANDOFF_THREADS as usize))?;
        let cfg = LaunchConfig1D::new(grid, HANDOFF_THREADS, 0);
        let row_off = launch_u32(what, "row_off", h.row_off)?;
        let n_expert = launch_u32(what, "n_expert", h.n_expert)?;
        let at = [
            launch_u32(what, "n", n)?,
            launch_u32(what, "seq_at", lay.seq)?,
            launch_u32(what, "ids_at", lay.ids)?,
            launch_u32(what, "wts_at", lay.weights)?,
            launch_u32(what, "x_at", lay.x)?,
            launch_u32(what, "tsel_at", tl.sel)?,
            launch_u32(what, "tx_at", tl.x)?,
        ];
        match slots {
            HandoffSlots::Four => {
                let prep = self.module.prepare_ds41_ffn_handoff_4_tier(cfg)?;
                self.module.ds41_ffn_handoff_4_tier(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    tmap,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    at[5],
                    at[6],
                    fault,
                    target.image,
                    ttarget.image,
                    sel,
                    tsel,
                )?;
            }
            HandoffSlots::Six => {
                let prep = self.module.prepare_ffn_handoff_6_tier(cfg)?;
                self.module.ffn_handoff_6_tier(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    tmap,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    at[5],
                    at[6],
                    fault,
                    target.image,
                    ttarget.image,
                    sel,
                    tsel,
                )?;
            }
            HandoffSlots::Eight => {
                let prep = self.module.prepare_ds41_ffn_handoff_8_tier(cfg)?;
                self.module.ds41_ffn_handoff_8_tier(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    h.map,
                    tmap,
                    row_off,
                    n_expert,
                    target.x,
                    target.seq,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    at[5],
                    at[6],
                    fault,
                    target.image,
                    ttarget.image,
                    sel,
                    tsel,
                )?;
            }
            HandoffSlots::Nine | HandoffSlots::Ten => {
                return Err(GpuError::shape(
                    "HandoffKernels::enqueue_handoff_tier",
                    format!("no F32 tier handoff entry for {slots:?}"),
                ));
            }
        }
        Ok(())
    }

    /// [`HandoffKernels::enqueue_handoff_tier`] at any slot count (`ffn_handoff_n_tier`): the
    /// boundary's `n_used` slots, one to the activation's width, the count a launch argument. A
    /// layout whose slot counts differ between the boundary and the tier image, a tier image that
    /// is not the f32 activation of one column, and a count past the activation are refused by
    /// name. One launch. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's routing, maps, targets, sink and places (rust-quality R8)"
    )]
    pub fn enqueue_handoff_tier_n(
        &self,
        stream: &CudaStream,
        h: &Handoff<'_>,
        tmap: &DeviceBuffer<u32>,
        (target, ttarget): (HandoffTarget<'_>, TierTarget<'_>),
        fault: FaultSink,
        places: (&mut DeviceBuffer<u32>, &mut DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        let tier = (ttarget.image, ttarget.layout);
        self.launch_handoff_n_tier(stream, (h, tmap), (target, tier), fault, places)
    }

    /// [`HandoffKernels::enqueue_handoff`] at a slot count no per-count entry is built for, one
    /// to the activation's width: the any-count tier entry `ffn_handoff_n_tier`, its tier writes
    /// (the activation's copy and each slot's place in `h.map`) into `sink`, which no card reads.
    /// A `sink` of another slot count or width is refused by name, as the tier entry's refusals
    /// are. One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_handoff_sunk(
        &self,
        stream: &CudaStream,
        h: &Handoff<'_>,
        target: HandoffTarget<'_>,
        sink: &mut TierSink,
        fault: FaultSink,
        sel: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let TierSink {
            image,
            tsel,
            layout,
        } = sink;
        self.launch_handoff_n_tier(
            stream,
            (h, h.map),
            (target, (image, *layout)),
            fault,
            (sel, tsel),
        )
    }

    /// The one launch of `ffn_handoff_n_tier`: `h`'s routing and `target`'s activation into the
    /// host image, the slots' places in `tmap` and the activation into the tier image `timage`
    /// at `tl`, after [`check_tier_n`].
    fn launch_handoff_n_tier(
        &self,
        stream: &CudaStream,
        (h, tmap): (&Handoff<'_>, &DeviceBuffer<u32>),
        (target, (timage, tl)): (HandoffTarget<'_>, (&mut DeviceBuffer<u32>, TierImageLayout)),
        fault: FaultSink,
        (sel, tsel): (&mut DeviceBuffer<u32>, &mut DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        const WHAT: &str = "ffn_handoff_n_tier";
        let lay = target.layout;
        check_tier_n(&lay, &tl)?;
        let n = lay.hidden;
        let grid = launch_u32(WHAT, "grid", n.div_ceil(HANDOFF_THREADS as usize))?;
        let cfg = LaunchConfig1D::new(grid, HANDOFF_THREADS, 0);
        let prep = self.module.prepare_ffn_handoff_n_tier(cfg)?;
        self.module.ffn_handoff_n_tier(
            stream,
            &prep,
            h.ids,
            h.weights,
            h.map,
            tmap,
            launch_u32(WHAT, "row_off", h.row_off)?,
            launch_u32(WHAT, "n_expert", h.n_expert)?,
            launch_u32(WHAT, "n_used", lay.n_used)?,
            target.x,
            target.seq,
            launch_u32(WHAT, "n", n)?,
            launch_u32(WHAT, "seq_at", lay.seq)?,
            launch_u32(WHAT, "ids_at", lay.ids)?,
            launch_u32(WHAT, "wts_at", lay.weights)?,
            launch_u32(WHAT, "x_at", lay.x)?,
            launch_u32(WHAT, "tsel_at", tl.sel)?,
            launch_u32(WHAT, "tx_at", tl.x)?,
            fault,
            target.image,
            timage,
            sel,
            tsel,
        )?;
        Ok(())
    }

    /// Enqueue the handoff of `m` columns of ten slots in one launch
    /// (`ds41_ffn_handoff_10_cols`): column `c`'s routing — `h`'s ids and
    /// weights from word `c·pitch`, `pitch` words a column — and its
    /// activation, `target.x`'s values `c·hidden ..`, into `target`'s image
    /// at the layout's offsets plus `c·n_used` and `c·hidden`, the region's
    /// sequence word, and each slot's place into `sel` (`10·m`). A layout of
    /// another slot count, `m` of 0, a pitch under ten and a `sel` shorter
    /// than `10·m` are refused by name. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's routing, its pitch and width, the target, the sink and the places"
    )]
    pub fn enqueue_handoff_cols(
        &self,
        stream: &CudaStream,
        h: &Handoff<'_>,
        pitch: usize,
        m: usize,
        target: HandoffTarget<'_>,
        fault: FaultSink,
        sel: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let lay = target.layout;
        let slots = check_cols(&lay, (pitch, m), sel.len())?;
        let what = match slots {
            HandoffSlots::Ten => "ds41_ffn_handoff_10_cols",
            HandoffSlots::Eight => "ds41_ffn_handoff_8_cols",
            _ => unreachable!("check_cols accepts only 8 or 10 slots"),
        };
        let n = lay.hidden;
        let grid = launch_u32(what, "grid", (m * n).div_ceil(HANDOFF_THREADS as usize))?;
        let cfg = LaunchConfig1D::new(grid, HANDOFF_THREADS, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    launch_u32(what, "pitch", pitch)?,
                    h.map,
                    launch_u32(what, "row_off", h.row_off)?,
                    launch_u32(what, "n_expert", h.n_expert)?,
                    target.x,
                    target.seq,
                    launch_u32(what, "n", n)?,
                    launch_u32(what, "m", m)?,
                    launch_u32(what, "seq_at", lay.seq)?,
                    launch_u32(what, "ids_at", lay.ids)?,
                    launch_u32(what, "wts_at", lay.weights)?,
                    launch_u32(what, "x_at", lay.x)?,
                    fault,
                    target.image,
                    sel,
                )?;
            }};
        }
        match slots {
            HandoffSlots::Ten => {
                launch!(prepare_ds41_ffn_handoff_10_cols, ds41_ffn_handoff_10_cols)
            }
            HandoffSlots::Eight => {
                launch!(prepare_ds41_ffn_handoff_8_cols, ds41_ffn_handoff_8_cols)
            }
            _ => unreachable!("check_cols accepts only 8 or 10 slots"),
        }
        Ok(())
    }

    /// Enqueue the handoff of `m` columns of 8 or 10 slots of a tier layer in
    /// one launch (`ds41_ffn_handoff_{8,10}_cols_tier`).
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's routing, its pitch and width, the tier map, the targets, the sink and the places (rust-quality R8)"
    )]
    pub fn enqueue_handoff_cols_tier(
        &self,
        stream: &CudaStream,
        h: &Handoff<'_>,
        (pitch, m): (usize, usize),
        tmap: &DeviceBuffer<u32>,
        (target, ttarget): (HandoffTarget<'_>, TierTarget<'_>),
        fault: FaultSink,
        (sel, tsel): (&mut DeviceBuffer<u32>, &mut DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        let (lay, tl) = (target.layout, ttarget.layout);
        let slots = check_cols_tier(&lay, &tl, (pitch, m), (sel.len(), tsel.len()))?;
        let what = match slots {
            HandoffSlots::Ten => "ds41_ffn_handoff_10_cols_tier",
            HandoffSlots::Eight => "ds41_ffn_handoff_8_cols_tier",
            _ => unreachable!("check_cols_tier accepts only 8 or 10 slots"),
        };
        let n = lay.hidden;
        let grid = launch_u32(what, "grid", (m * n).div_ceil(HANDOFF_THREADS as usize))?;
        let cfg = LaunchConfig1D::new(grid, HANDOFF_THREADS, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    h.ids,
                    h.weights,
                    launch_u32(what, "pitch", pitch)?,
                    h.map,
                    tmap,
                    launch_u32(what, "row_off", h.row_off)?,
                    launch_u32(what, "n_expert", h.n_expert)?,
                    target.x,
                    target.seq,
                    launch_u32(what, "n", n)?,
                    launch_u32(what, "m", m)?,
                    launch_u32(what, "seq_at", lay.seq)?,
                    launch_u32(what, "ids_at", lay.ids)?,
                    launch_u32(what, "wts_at", lay.weights)?,
                    launch_u32(what, "x_at", lay.x)?,
                    launch_u32(what, "tsel_at", tl.sel)?,
                    launch_u32(what, "tx_at", tl.x)?,
                    fault,
                    target.image,
                    ttarget.image,
                    sel,
                    tsel,
                )?;
            }};
        }
        match slots {
            HandoffSlots::Ten => launch!(
                prepare_ds41_ffn_handoff_10_cols_tier,
                ds41_ffn_handoff_10_cols_tier
            ),
            HandoffSlots::Eight => launch!(
                prepare_ds41_ffn_handoff_8_cols_tier,
                ds41_ffn_handoff_8_cols_tier
            ),
            _ => unreachable!("check_cols_tier accepts only 8 or 10 slots"),
        }
        Ok(())
    }

    /// Enqueue the places alone of `m` columns of ten slots
    /// ([`CardSlotKernels::enqueue_places_cols`]): column `c`'s slot `e` —
    /// `p.ids`'s word `c·pitch + e` — into `sel[10·c + e]`.
    pub fn enqueue_places_cols(
        &self,
        stream: &CudaStream,
        p: &Places<'_>,
        pitch: usize,
        m: usize,
        fault: FaultSink,
        sel: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.enqueue_places_cols_used(stream, p, (SLOTS_10, pitch, m), fault, sel)
    }

    /// [`HandoffKernels::enqueue_places_cols`] for `used` routed slots a token
    /// (packed into `sel` at stride `used`, read from `p.ids` at stride `pitch`).
    pub fn enqueue_places_cols_used(
        &self,
        stream: &CudaStream,
        p: &Places<'_>,
        (used, pitch, m): (usize, usize, usize),
        fault: FaultSink,
        sel: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        if used == 0 || pitch < used {
            return Err(GpuError::shape(
                "ds41_ffn_places",
                format!("columns at a pitch of {pitch}: the {used} routed slots come first"),
            ));
        }
        let cols = ColPlaces {
            ids: p.ids,
            ids_pitch: pitch,
            used,
            sel_pitch: used,
            m,
            map: p.map,
            row_off: p.row_off,
            n_expert: p.n_expert,
        };
        self.places.enqueue_places_cols(stream, &cols, fault, sel)
    }
}

/// The single-token F32 tier handoff's layout contract, shared by its
/// slot entries. The generated launch checks the input and output spans.
fn check_tier(lay: &HandoffLayout, tl: &TierImageLayout) -> Result<HandoffSlots, GpuError> {
    let slots = HandoffSlots::of(lay.n_used);
    if !matches!(
        slots,
        Ok(HandoffSlots::Four | HandoffSlots::Six | HandoffSlots::Eight)
    ) || tl.n_used != lay.n_used
        || tl.x_len != lay.hidden
        || tl.q3_words != 0
        || tl.d8_len != 0
    {
        return Err(GpuError::Shape {
            what: "HandoffKernels::enqueue_handoff_tier",
            detail: format!(
                "the boundary carries {} slots of {} values and the tier image {} slots, {} \
                 f32, {} code words, {} scales; the entries hand over matching 4, 6 or 8 slots \
                 and the activation in f32",
                lay.n_used, lay.hidden, tl.n_used, tl.x_len, tl.q3_words, tl.d8_len
            ),
        });
    }
    slots.map_err(|e| GpuError::shape("HandoffKernels::enqueue_handoff_tier", e.to_string()))
}

/// [`HandoffKernels::enqueue_handoff_tier_n`]'s layout contract, by name before the launch: the
/// boundary carries at least one slot and no more than the activation's values, the tier image
/// the same slot count and the activation in f32, one column.
fn check_tier_n(lay: &HandoffLayout, tl: &TierImageLayout) -> Result<(), GpuError> {
    if lay.n_used == 0
        || lay.n_used > lay.hidden
        || tl.n_used != lay.n_used
        || tl.x_len != lay.hidden
        || tl.q3_words != 0
        || tl.d8_len != 0
        || tl.cols != 1
    {
        return Err(GpuError::Shape {
            what: "HandoffKernels::enqueue_handoff_tier_n",
            detail: format!(
                "the boundary carries {} slots of {} values and the tier image {} slots of {} f32 \
                 values, {} code words, {} scales and {} columns; the entry hands over matching \
                 slots (at least one, no more than the activation's values) and the activation \
                 in f32, one column",
                lay.n_used, lay.hidden, tl.n_used, tl.x_len, tl.q3_words, tl.d8_len, tl.cols
            ),
        });
    }
    Ok(())
}

/// [`HandoffKernels::enqueue_handoff_cols`]'s refusals, by name before the
/// launch: a layout of another slot count, `m` of 0, a pitch under ten, and a
/// `sel` of `sel_len` places shorter than `m` columns of ten.
fn check_cols(
    lay: &HandoffLayout,
    (pitch, m): (usize, usize),
    sel_len: usize,
) -> Result<HandoffSlots, GpuError> {
    const WHAT: &str = "ds41_ffn_handoff_cols";
    let slots = HandoffSlots::of(lay.n_used);
    if !matches!(slots, Ok(HandoffSlots::Eight | HandoffSlots::Ten)) || m == 0 || pitch < lay.n_used
    {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "{} slots a column, {m} columns, a pitch of {pitch}: the entry is built for \
                 8 or 10 slots, one column or more, a pitch of at least the slot count",
                lay.n_used
            ),
        });
    }
    check_places(WHAT, "sel", sel_len, lay.n_used, m)?;
    slots.map_err(|e| GpuError::shape(WHAT, e.to_string()))
}

/// [`HandoffKernels::enqueue_handoff_cols_tier`]'s refusals, by name before
/// the launch.
fn check_cols_tier(
    lay: &HandoffLayout,
    tl: &TierImageLayout,
    (pitch, m): (usize, usize),
    (sel_len, tsel_len): (usize, usize),
) -> Result<HandoffSlots, GpuError> {
    const WHAT: &str = "ds41_ffn_handoff_cols_tier";
    let slots = HandoffSlots::of(lay.n_used);
    if !matches!(slots, Ok(HandoffSlots::Eight | HandoffSlots::Ten))
        || tl.n_used != lay.n_used
        || !(1..=tl.cols).contains(&m)
        || pitch < lay.n_used
        || tl.x_len != tl.cols * lay.hidden
        || tl.q3_words != 0
        || tl.d8_len != 0
    {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the boundary carries {} slots of {} values, the tier image {} slots a column \
                 over {} columns, {} f32, {} code words, {} scales, {m} columns at a pitch of \
                 {pitch}; the entry hands over matching 8 or 10 slots and the activation in f32, \
                 one column or more up to the tier image's, a pitch of at least the slot count",
                lay.n_used, lay.hidden, tl.n_used, tl.cols, tl.x_len, tl.q3_words, tl.d8_len
            ),
        });
    }
    check_places(WHAT, "sel", sel_len, lay.n_used, m)?;
    check_places(WHAT, "tsel", tsel_len, lay.n_used, m)?;
    slots.map_err(|e| GpuError::shape(WHAT, e.to_string()))
}

/// `which` (a places buffer of `len` words) refused by name unless it holds
/// `m` columns of `used` places.
fn check_places(
    what: &'static str,
    which: &str,
    len: usize,
    used: usize,
    m: usize,
) -> Result<(), GpuError> {
    let need = used * m;
    if len < need {
        return Err(GpuError::Shape {
            what,
            detail: format!(
                "{which} holds {len} places, {m} columns of {used} need {need}: the launch \
                 writes every column's places"
            ),
        });
    }
    Ok(())
}

/// What [`HandoffKernels::enqueue_places_cols`] reads: the router's ids and
/// the slot map's card copy with the layer's row at `row_off` (`n_expert`
/// places a row).
pub struct Places<'a> {
    pub ids: &'a DeviceBuffer<u32>,
    pub map: &'a DeviceBuffer<u32>,
    pub row_off: usize,
    pub n_expert: usize,
}

#[cfg(test)]
mod tests {
    use super::{
        HandoffRefused, HandoffSlots, check_cols, check_cols_tier, check_tier, check_tier_n,
    };
    use crate::host::page::HandoffLayout;
    use crate::host::tier::TierImageLayout;

    const HIDDEN: usize = 16;

    fn boundary() -> HandoffLayout {
        HandoffLayout {
            seq: 0,
            ids: 1,
            weights: 11,
            x: 21,
            n_used: 10,
            hidden: HIDDEN,
        }
    }

    /// A tier image of `cols` f32 columns of ten slots.
    fn image(cols: usize) -> TierImageLayout {
        TierImageLayout {
            sel: 0,
            q3: 0,
            d8: 0,
            x: 10 * cols,
            n_used: 10,
            q3_words: 0,
            d8_len: 0,
            x_len: cols * HIDDEN,
            hidden: HIDDEN,
            cols,
        }
    }

    #[test]
    fn slots_of_takes_four_six_eight_nine_and_ten_only() {
        const TAKEN: [usize; 5] = [4, 6, 8, 9, 10];
        for n in 0..=16 {
            match HandoffSlots::of(n) {
                Ok(s) => {
                    assert!(TAKEN.contains(&n), "{n} slots picked an entry");
                    assert_eq!(s.n(), n);
                }
                Err(e) => {
                    assert!(!TAKEN.contains(&n), "{n} slots refused");
                    assert_eq!(e, HandoffRefused { n_used: n });
                    assert!(e.to_string().starts_with(&format!("{n} routed slots")));
                }
            }
        }
    }

    #[test]
    fn a_token_tier_handoff_requires_matching_f32_slot_images() {
        for n_used in 0..=10 {
            let lay = HandoffLayout {
                n_used,
                ..boundary()
            };
            for tier_slots in 0..=10 {
                let tl = TierImageLayout {
                    n_used: tier_slots,
                    x: tier_slots,
                    ..image(1)
                };
                assert_eq!(
                    check_tier(&lay, &tl).is_ok(),
                    matches!(n_used, 4 | 6 | 8) && tier_slots == n_used,
                    "host {n_used}, tier {tier_slots}"
                );
            }
        }
        for n_used in [4, 6, 8] {
            let lay = HandoffLayout {
                n_used,
                ..boundary()
            };
            let tl = TierImageLayout {
                n_used,
                x: n_used,
                ..image(1)
            };
            for x_len in [0, HIDDEN - 1, HIDDEN + 1, 2 * HIDDEN] {
                assert!(check_tier(&lay, &TierImageLayout { x_len, ..tl }).is_err());
            }
            assert!(check_tier(&lay, &TierImageLayout { q3_words: 1, ..tl }).is_err());
            assert!(check_tier(&lay, &TierImageLayout { d8_len: 1, ..tl }).is_err());
        }
    }

    /// A tier handoff of `m` columns over a page of 8 refuses, by name, a
    /// `tsel` or a `sel` shorter than `10·m`, and takes ones of exactly that:
    /// the launch writes every column's places.
    #[test]
    fn a_tier_handoff_refuses_places_shorter_than_its_columns() {
        let (lay, tl) = (boundary(), image(8));
        for m in 1..=8 {
            let at = |sel, tsel| check_cols_tier(&lay, &tl, (11, m), (sel, tsel));
            assert!(at(10 * m, 10 * m).is_ok(), "{m} columns, places of 10·m");
            assert!(at(80, 80).is_ok(), "{m} columns, places of 80");
            let e = at(10 * m, 10 * m - 1).expect_err("one place short in tsel");
            assert!(e.to_string().contains("tsel holds"), "{m}: {e}");
            let e = at(10 * m - 1, 10 * m).expect_err("one place short in sel");
            assert!(e.to_string().contains("sel holds"), "{m}: {e}");
        }
        let e =
            check_cols_tier(&lay, &tl, (11, 8), (80, 40)).expect_err("a tsel cut for 4 columns");
        assert!(e.to_string().contains("tsel holds 40 places"), "{e}");
        assert!(
            check_cols_tier(&lay, &tl, (11, 9), (90, 90)).is_err(),
            "past the image's columns"
        );
    }

    /// The plain handoff of `m` columns refuses, by name, a `sel` shorter
    /// than `10·m`.
    #[test]
    fn a_handoff_refuses_a_sel_shorter_than_its_columns() {
        let lay = boundary();
        for m in 1..=8 {
            assert!(check_cols(&lay, (11, m), 10 * m).is_ok(), "{m} columns");
            let e = check_cols(&lay, (11, m), 10 * m - 1).expect_err("one place short");
            assert!(e.to_string().contains("sel holds"), "{m}: {e}");
        }
        assert!(check_cols(&lay, (11, 0), 80).is_err(), "no columns");
        assert!(check_cols(&lay, (9, 2), 80).is_err(), "a pitch under ten");
    }

    /// The any-count tier handoff takes every slot count from one to the activation's width and
    /// refuses, by name, a mismatched image, a count of zero or past the activation, and a
    /// tier image that is not one f32 column.
    #[test]
    fn the_any_count_tier_handoff_takes_every_count_and_refuses_a_bad_image() {
        for n_used in 0..=HIDDEN + 2 {
            let lay = HandoffLayout {
                n_used,
                ..boundary()
            };
            let tl = TierImageLayout {
                n_used,
                x: n_used,
                ..image(1)
            };
            assert_eq!(
                check_tier_n(&lay, &tl).is_ok(),
                (1..=HIDDEN).contains(&n_used),
                "{n_used} slots"
            );
        }
        let lay = HandoffLayout {
            n_used: 2,
            ..boundary()
        };
        let tl = TierImageLayout {
            n_used: 2,
            x: 2,
            ..image(1)
        };
        assert!(check_tier_n(&lay, &tl).is_ok());
        let bad = [
            TierImageLayout { n_used: 3, ..tl },
            TierImageLayout {
                x_len: HIDDEN + 1,
                ..tl
            },
            TierImageLayout { q3_words: 1, ..tl },
            TierImageLayout { d8_len: 1, ..tl },
            TierImageLayout { cols: 2, ..tl },
        ];
        for b in bad {
            let e = check_tier_n(&lay, &b).expect_err("a layout the entry does not take");
            assert!(e.to_string().contains("enqueue_handoff_tier_n"), "{e}");
        }
    }
}
