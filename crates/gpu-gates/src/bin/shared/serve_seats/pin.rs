//! The seats' one owner of the engine thread's pin, under `BLOOMERY_PIN_MAIN`.
//!
//! `bind::SeatEngine::spawn` opens a seat on a thread of its own, named `engine`, which then
//! runs the seat's open, every step, pass and prompt call. A [`Seat`]'s open, step,
//! pass and prompt call run on that thread, and a pool job called from it makes it the job's
//! dispatcher: the job is `threads` chunks behind one barrier and the caller runs the last chunk
//! itself. Unpinned, it floats onto the SMT sibling of a pinned worker and every
//! barrier waits for it ([`threads::Pool::pin_caller`]); pinned to the pool's dispatcher slot it
//! runs the chunk on a cpu of its own. So a seat pins its engine thread first, at the top of
//! its open, whatever its plan keeps on the host: a load's own reads and packs run on the pool
//! too. A thread the engine thread spawns after the pin inherits its one-cpu mask, so such a
//! thread floats itself (`threads::helper::spawn_helper` with `Placement::Float`, or
//! `float_caller` first).
//!
//! A seat includes this file by path, `#[path = "pin.rs"] mod pin;`, and calls [`engine`] with
//! the lever's ask: the per-model seat binaries (`bloomery-serve-ds41`,
//! `bloomery-serve-qwen38`) include their seat at the binary's root, where `super` is no
//! sibling of the seats. The census in `mod.rs` holds every seat to the call.

/// Pin the calling thread, a seat's engine thread, to the pool's dispatcher slot under
/// `pin_main` (`BLOOMERY_PIN_MAIN` as the seat's levers read it), building the pool where
/// nothing built it. Whether the pin took, for the seat's `load` record (`pinned`): false where
/// the lever is off, and where the kernel refused the mask (a container, a platform with no
/// per-thread one), each of which leaves the thread floating.
pub(crate) fn engine(pin_main: bool) -> bool {
    pin_main && threads::pool().pin_caller()
}
