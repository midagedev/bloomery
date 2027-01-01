//! The residency machine's gate (`bloomery_gpu::host::swap`): synthetic
//! stacks and a synthetic source, no model file, as `gate_hybrid`'s refusal
//! arm builds its own boundary.
//!
//! The model: layers 2..6 of 32 experts, top-4, with 12, 12, 10 and 0 card
//! slots (the last layer has none and takes no part); each expert has three
//! parts of 1024, 1024 and 1536 bytes, random words from its (layer, id,
//! part). One captured graph per arm launches a probe a (layer, part): each
//! routed id reads its place in the card's copy of the map, as the handoff
//! does, and a card place's slot's words through the stack, as the `_sel`
//! launches do, into one sum. The host serves every id the host map sends
//! it with the source's sum under another rule, and the tier every id the
//! host map puts on the tier under a third, so the pass's value depends on
//! which experts the card holds, as the engine's bits do. A pass's value is
//! the FNV-1a of every routed id's (id, side, parts); a card sum that is not
//! its expert's is `stale`, an id two sides serve `double`, one no side
//! serves `miss`.
//!
//! The trace: 120 passes of the synthetic router (a hot set of 8 drifting
//! every 20 passes, never the seed's first 4), every fifth pass two rows of
//! which the first is kept. The rule: every 2 kept rows, cap 6, margin 1,
//! min count 2, decay 0.9, one spare, live delay 3, 4 pinned seed experts a
//! layer.
//!
//! Each pass runs in the engine's order: the ids refreshed by a
//! synchronizing copy, the boundary, the graph, then the engine stream
//! drained by polling with a bound (a stream waiting on a copy nothing
//! stages is a named failure, not a hang) and read back.
//!
//! Clauses (the residency design's bit contract c1–c7, and the machine's own):
//! - c1: the same history twice with the copies prompt, and once with the
//!   copy stream held (c3's run), gives the same pass values and the same
//!   flips, and the run makes flips on every card layer.
//! - c2: the adaptive run equals, pass for pass, a static replay that puts
//!   each pass's card sets in place with synchronous copies into slots by
//!   ascending id (other slot numbers than the machine's) and a fresh map.
//! - c3: with the staging window closed for the whole run, a copy is staged
//!   only once its flip is due (its live boundary reached), so every landing
//!   is late; no card sum is stale, no id served twice or not at all.
//! - c3 engine: with the machine's copy stream held by a host word from the
//!   boundary that issues a flip until after the launch of the pass it lands
//!   at, the engine stream is still waiting when the host looks, and after
//!   the release the pass reads no stale sum (its mutant: no engine stream
//!   wait on the flip's event).
//! - c3 boundary event: with the engine stream held through a pass that reads
//!   a victim, the next boundary lands the flip that frees the victim's slot
//!   and issues a flip into it; after the release the held pass reads no
//!   stale sum (its mutant: the copy does not wait for the boundary event).
//!   Its arm runs at live delay 2, so a landing boundary is a planning one.
//! - c4: (its mutant: the card's map word written when the flip is made) is
//!   red in c3's run.
//! - c5: every pass of every run has no double and no miss (its mutant: the
//!   host map one pass late).
//! - c6: an independent rule fed every row of the trace and ended at the kept
//!   rows makes, boundary for boundary, the flips the machine made (its
//!   mutant: the machine ends each pass at every row it noted).
//! - clock: a history of passes that keep 2 rows each plans every `every`
//!   kept rows — flips at odd boundaries too, which a pass clock at `every` 2
//!   never issues — and the machine's flips are an independent rule's over
//!   the same history (its mutant: the rule's clock counting passes).
//! - eager: the trace under the `eager` word's own parameters (a plan at every
//!   pass, flips live at the next boundary, every row a pass ran counted),
//!   with the copies prompt, with the staging window closed, and with every
//!   boundary made ahead of its pass, where the lane stages side by side: the
//!   runs' values are clean, the same and a static replay's, every flip lands one
//!   boundary after the one that made it, and the flips are an independent
//!   rule's under those parameters and not the rule's that counts the kept
//!   rows alone (its mutants: the word at the model's live delay; the
//!   machine's rule counting the kept rows).
//! - c7: a reset with flips in flight cancels them and brings every layer's
//!   card set back to its seed (`residency reset` diff=0, the live sets and
//!   the slot ledger's), releases the host pages of the seed experts it
//!   copies back and of the cancelled flips' victims that stay on the card,
//!   and the trace after it gives the fresh run's values.
//! - reseed: with flips in flight, an order of another length is refused
//!   by name and leaves the machine working; a reseed to every layer's ids
//!   in descending order lands each card set on its pinned seed experts and
//!   the order's first (`residency reset` diff=0, the live sets, the rule's
//!   and the slot ledger's), and a reset after 40 more passes returns there
//!   (its mutant: the machine relayouts without reseeding the rule).
//! - tier: a map with tier entries runs with flips on every card layer, and
//!   no flip admits or evicts a tier expert, though one of them is an expert
//!   the stage-only run admits; every tier entry is unchanged after the run
//!   (its mutant: the tier's experts in the rule's card set, so a victim).
//! - staging failure: a source that fails a landing flip's expert under held
//!   copies is a named error at the boundary it lands at, with no stale sum
//!   in any pass before it (its mutant: the failure not read again after the
//!   landing waits).
//! - tally: a slot noted twice and a note outside the tally's shape are
//!   refused by name, and so is a kept row with a slot missing, after which
//!   the machine takes the full row (its mutant: a note that does not check
//!   the slot's bit).
//! - ahead: the trace driven with every boundary after the first made ahead
//!   of its pass (`SwapMachine::boundary_ahead`: after the pass before it is
//!   launched and ended, before that pass's drain and readback, the engine's
//!   step order) and taken by its launch (`SwapMachine::take_ahead`) gives
//!   the prompt run's values and flips; then a boundary made ahead refuses a
//!   boundary, an end of pass and a prompt call by name until a launch takes
//!   it, the take returns it once and a second take is refused by name, and
//!   a reset drops one made ahead (its mutant: a take that leaves the
//!   boundary waiting, so the second take passes).
//! - keep: a count the tier's own `keep_rows` gives with no pass open,
//!   after a reset, is refused by name — the write side of the boundary's
//!   kept-count refusal — and nothing is stored, so the next boundary
//!   still runs (its mutant: the refusal dropped, the count stored).
//! - broken: a failure after a boundary's first change is a named error, and
//!   every later boundary, end of pass and reset is refused naming it (its
//!   mutant: the machine not marked broken).
//! - panic: a source that panics on a flip's expert is a named error at or
//!   before the boundary the flip lands at, within the deadline (its mutant:
//!   no catch on the lane's threads).
//! - pinned: no flip evicts a pinned seed expert and each keeps its slot for
//!   the whole run, while flips evict other seed experts.
//! - fault code: the driver error the copy stream's query returns at a drop
//!   is a fault leak that carries its code, and the `residency leak` record
//!   prints it (its mutant: the code dropped, the word `fault` alone).
//! - stall: a victim that takes longer to prepare than the machine's
//!   deadline is a named error at the boundary it would land at, returned
//!   before the preparation ends; the machine dropped then leaves its lane
//!   threads to finish, never one of theirs to free, and reports the leak by
//!   name.
//! - placement: a machine built on a thread pinned to one cpu runs each of
//!   its lane threads off that cpu.
//! - hints: a machine whose config does not lend starts no `swap-advise`
//!   thread, one that lends starts `ADVISE_THREADS` (its mutant: the lane
//!   starts them for every machine); unset lends over a map whose tier holds
//!   experts and has the card's copy of its places, and over no other (its
//!   mutants: unset lends everywhere; unset never lends; unset over a tier
//!   with no copy is refused), and a machine asked to lend over a tier with
//!   no copy is refused by name.
//! - lane-a: a reset under a closed window (c7's arm, every job's staging
//!   paced so that jobs taken one after another overlap) stages its seed
//!   copies on two lane threads or more, back at the seed, and the trace
//!   after it gives the fresh run's values (its mutant: one lane thread).
//! - lane-b: c1's history with the copies prompt and every job's staging
//!   paced stages the jobs the window opened one at a time (`peak_window`
//!   1), with the prompt run's values and flips; the reset above and c3's
//!   history under a closed window, paced too, stage the jobs a flush or a
//!   landing opened several at once (`peak_open` 2 or more), the held run
//!   with the prompt run's values and every landing late (its mutants: the
//!   receive lock released before a window job's stage; a job's gate judged
//!   outside the lock — each a `peak_window` past 1). With every boundary made
//!   ahead and its jobs given the time to stage before the launch, the `eager`
//!   word's machine stages them several at once (`peak_open` 2 or more) with
//!   no landing late, and c1's, whose flips land later, one at a time
//!   (`peak_open` 0) (its mutants: the time between two passes never said to
//!   the lane; said whatever the live delay).
//! - lane-c: a pick of more admits than the ring holds, its copies held on
//!   the copy stream while the lane stages, leaves every admitted slot with
//!   its admit's bytes once released: a job that takes a ring slot again
//!   waits for that slot's last copy to drain (its mutant: no drained wait,
//!   the slot's bytes overwritten before its copy reads them).
//! - leaks: once every machine is dropped, the stall arm's is the one leak
//!   reported.
//! - queue: two arms, each a run to its last flip and a reset under a closed
//!   window (as the engine's step port leaves it between passes) that
//!   finish within [`QUEUE_BOUND`], every layer back at its seed. The light
//!   arm's source adds [`LIGHT`] command a part (a job the engine's size), and
//!   its reset copies more seed experts than flips are kept in flight: the
//!   in-flight bound refuses that by name unless the reset's copies stage as
//!   they are issued. The heavy arm, run only once the light one passes,
//!   adds [`INFLATE`] copy stream commands a part (one job then carries more
//!   than the stream queues): a job reaches the lane before its
//!   commands reach the copy stream, and the reset's copies go out a ring's
//!   worth at a time, so the host never blocks enqueuing behind copies
//!   nothing stages. Its mutants: the job sent after its commands; the
//!   reset's copies all enqueued with the flush turned on only after the
//!   last (the light arm's refusal, then with the bound removed the heavy
//!   arm's block). A watchdog thread names a clause past the bound, then
//!   ends the process.
//! - dropq: a machine left with a copy queued behind a staging word (the
//!   first flip boundary issued under a closed window, its jobs not due),
//!   inside a wrapper whose first field synchronizes the context on drop, as
//!   the V4.1 body's ring shadows do: the wrapper's drop stops the machine
//!   first ([`bloomery_gpu::host::HostTier::stop_swap`]'s order), so the
//!   whole drop ends within the machine's deadline with no leak. Its mutant:
//!   the wrapper without that drop, today's field order, which waits in the
//!   synchronize for ever — the queue arm's watchdog names it and ends the
//!   process.
//! - dropq (tier): the same machine inside a real [`HostTier`] — a boundary,
//!   a seed map, a started machine, the passes driven through the tier's own
//!   `keep_rows` and `swap_boundary` — dropped as the engine drops the tier:
//!   its `Drop` stops the machine before any field frees, so the drop ends
//!   within the deadline with no leak. Its mutant: production `stop_swap`'s
//!   body emptied, which leaves the drop freeing the boundary's buffers
//!   while the copy still waits — the clause's watchdog names it.
//! - dropq (free): a plain [`DeviceBuffer`] free with the same copy queued,
//!   timed on its own thread: whether a free blocks behind a copy nothing
//!   stages, which the stop-before-any-free order rests on. A measurement,
//!   not a verdict — the line names the outcome either way.
//!
//! Calls (the prompt call mode, `SwapMachine::begin_call` .. `end_call`):
//! an arm runs 40 passes of the trace, then a call of 8 steps, each step a
//! pick of every layer from its ids' counts (floor 1) and a probe after the
//! engine stream waits for each layer's landed event, each layer's reader
//! after the readback; every expert is host-resident from the load (the
//! churn pool is in the host set).
//! - s1 scripted: a kept call's step values equal a static replay of the
//!   card sets its picks left, no pick is left landing at its end, and the
//!   passes after it run clean; a call not kept returns every layer to its
//!   start set, and the passes after it run clean (its mutant: the host map
//!   admits each expert into another pair's slot).
//! - s2 landing wait: with the copy stream held over the first step's picks
//!   (two wanted a layer), the engine stream is still waiting when the arm
//!   looks after the probe's launch, and no step reads a stale sum (its
//!   mutant: the landed event recorded before the pick's copies).
//! - s3 host map at the pick: no step of the kept call serves an id twice or
//!   not at all (its mutant: the host map moves at the layer's reader, one
//!   layer late).
//! - s4 victim refusal: a pick whose victim the source cannot serve from
//!   resident pages is refused by name, the machine unbroken and the host
//!   map unmoved (its mutant: the victims not checked).
//! - s5 floor: a call whose floor is raised between two picks admits no
//!   expert whose count is under the new floor, and a floor set with no call
//!   open is refused by name (its mutant: the pick reads the floor the call
//!   began with, not the one set since).
//! - s6 landing batches: a pick of six admits reports a live batch (no event,
//!   the layer's places with every victim and every admit `HOST`) and landing
//!   batches of a third of the admits in ascending slot order, each row
//!   naming its own admits at their slots alone; with the lane held at the
//!   later batches' jobs, the first batch's event alone lands its slots and
//!   leaves the later batches' uncopied, and every batch's event lands all
//!   (its mutants: every batch's event recorded after the last copy; each
//!   batch's first admit in the previous batch's row).
//! - s7 pick: s4's fault met by the engine's caller of the pick (a real
//!   `HostTier`): the pick admits nothing and leaves the layer's host map as
//!   it was, the call goes on (another layer's pick admits) and ends, and its
//!   report counts the refusal and names it; an expert the call's end or a
//!   reset sends back not resident goes all the same, counted, and the next
//!   boundary finds it served from the file (its mutants: the tier passing
//!   the refusal on; `send_on` refusing). No bit claim against a pick that
//!   was not refused: the unit's experts take the host's path, not the
//!   card's.
//! - s7 after: the pick behind a call's last row, no pool expert resident on
//!   the host: a victim the counted rows did not reach goes to the host all the
//!   same, counted, and one they reached stays on the card.
//! - s7 boundary: a flip whose victim the host does not serve from resident
//!   pages lands at its boundary all the same, the victim served from the
//!   file: every pass runs with the prompt run's values and flips, the
//!   boundaries count and name the victims and follow them, each one's fault
//!   passes counted while the fault holds (its mutant: `send_on` refusing).
//! - s7 load: a spare slot's expert the host does not serve from resident
//!   pages at the load goes to the host all the same: the machine builds and
//!   its first boundary counts it, names it and finds it served from the
//!   file (its mutant: `send_on` refusing).
//!   PIN(2026-10-07): s7 boundary and s7 load replace the `refusal` clause,
//!   which held both refusals fatal. The contract is counted, not fatal: a
//!   refusal before any move skips (s4, s7 pick); one after a landed copy,
//!   or where the expert must leave the card, proceeds. That stays correct
//!   because the host reads an expert from the file's own mapping, whose
//!   pages a fault brings back as the same bytes; only the time moves, and
//!   the records now show it.
//!
//! - s8 backlog: a pick's wait for the lane returns at the bound the call's
//!   setter named. With the lane held at every job, a pick of three admits
//!   under a bound of three issues all its jobs, each taken by a lane thread
//!   up to the lane's threads, and
//!   returns; under a bound of two it is refused by name at its third job,
//!   the message naming the bound, and a bound of no jobs and a bound set
//!   with no call open are refused by name (its mutants: the setter's value
//!   never stored, so the pick waits on the machine's own bound; the wait's
//!   bound one job loose).
//! - s9 staged: a pick's `staged_us` is the wall from the pick's start to
//!   the staging of its layer's last pick job. With the lane let through
//!   the first of a two-admit pick's jobs to reach the source and held at the
//!   other for
//!   the settle time, the call's end reads it at the settle time or more,
//!   past the pick's own host time, and a pick that admits nothing reads 0
//!   (its mutants: the stamp posted at the layer's first job, which the
//!   hold leaves under the settle time; the stamp read from another layer's
//!   cell, which gives the pick that moved nothing a wall).
//! - s10 return paced: a call not kept with every job's staging paced from
//!   the load on: its end copies back more experts than the ring holds,
//!   issued against the lane's backlog with no drain between them, and
//!   returns, paced and unpaced, with every expert where the return's rule
//!   puts it, slot for slot (per layer the call's admitted and sent experts
//!   paired in ascending ids, each admitted one on the host, the other in
//!   its slot); the passes after it give the unpaced arm's values, clean
//!   (its mutant: the drain after the end's last copy dropped, so the slots
//!   go live while their copies still stage).
//! - s10 closed: the same return, paced, with the staging window closed over
//!   the call's end as a step service closes it (no real path does: a
//!   prompt's batch walk never closes the window and a call refuses every
//!   boundary), whole at the end and finished there after a walk's return:
//!   every expert where the return's rule puts it, slot for slot, and the
//!   passes after give the unpaced end's values, clean — the end's copies
//!   stage under the call's flush (its mutant: the flush put back before the
//!   end's copies).
//! - s11 return in the walk: a call not kept whose last step returns every
//!   layer after its readers and its serve (`SwapMachine::return_layer`,
//!   the queue pumped empty, or paced with its copies slowed and a ring's
//!   worth pumped, the rest left to the end) makes the end's picks pick for
//!   pick and copies back as many, ends with every expert where the return's
//!   rule puts it and at the end's own places, slot for slot, and the
//!   passes after give the end's values, clean; a third arm, paced, leaves a
//!   ring's worth of copies to the end behind a hold on the copy stream: the
//!   engine stream is still waiting for them when the arm looks, a settle
//!   after the end (its mutant: the words v → s written with no engine
//!   stream wait on the layers' return-landed events — the engine stream
//!   idle at the look).
//! - s12 return reader: a one-step call, the engine stream held over the
//!   step's probe, every layer returned behind it: the copy stream is still
//!   waiting when the arm looks, and the step reads no stale sum and gives
//!   the unheld twin's value (its mutant: the return's copies not waiting on
//!   the layer's reader event).
//! - s13 pick after return: a layer returned after a call's first step: the
//!   next pick of it is refused by name, the machine whole, and the end
//!   lands it with the layers it returns itself, every layer back at its
//!   start set, the passes after clean (its mutant: the refusal dropped).
//! - s14 pick failure: with every host expert of layer 2 staging block
//!   scales that are no UE4M3 scales (its last part, after its first two
//!   staged), a kept call is refused by name at a pick after the failing
//!   one, no later step running, and a kept call whose one pick is layer
//!   2's is refused by name at its end; the machine is broken after both
//!   (its mutants: the pick's refusal dropped; the kept end's refusal
//!   dropped).
//!
//! Evicted (a host set populated and not locked, whose pages the page cache
//! lets go): a victim not host-resident when the machine decides is read
//! back in and the flip goes on — at a boundary whose landing victims the
//! lane prepared and lost again, at a call's pick and at the end
//! of a call not kept — each arm running to its end with the values, card
//! sets and flips of its twin without the fault, and counting the experts it
//! read in again (its mutant: no prepare in the machine's one decision,
//! which finds each not resident: the pick refused by name, the boundary's
//! victims and the end's expert sent on, none read in again).
//!
//! Tail releases ([`SwapMachine::release_tail`],
//! [`SwapMachine::restore_tail`]): layer 2 at 8 card slots, pinned 1, one
//! spare — the machine's own shape, a mover possible only through a landed
//! flip holding its admit in the top slot.
//! - tail pack: one landed flip admits expert 7 into slot 7 (its victim the
//!   colder 2); the heat then — every pass routing 0, 1, 3, 4 and 7, never
//!   5 or 6 — makes 5 and 6 the coldest, and `release_tail(2)` demotes
//!   exactly those, moves the admit of slot 7 into 5's freed slot 5 by
//!   device-to-device copies and withdraws the top slots 6, 7: every live
//!   expert's slot bytes read back equal its source bytes, the card's map
//!   copy names no slot at or past 6 and agrees with the host map and the
//!   ledger (withdrawn slots included), and the pass after the release
//!   serves the moved admit from its new slot, clean (its mutant: the
//!   pack's copies skipped).
//! - tail withdrawn: no flip before the release (every pass routing 0, 1,
//!   2, 3): the heat makes 4 and 5 the coldest, and `release_tail(2)`
//!   demotes them, moves the expert of slot 6 into 4's freed slot 4 and
//!   withdraws 6, 7; a later flip that wants the host expert 4 lands in the
//!   freed slot 5, never a withdrawn 6 or 7, and the reset after it returns
//!   the layer to the release's shrunk seed with 6, 7 withdrawn still; the
//!   boundary's record shows the withdrawn count (its mutant: the withdrawn
//!   slots left `Spare`).
//! - tail floors: pinned 5, every pass routing the pinned 0, 1, 2, 3: a
//!   release of 1 takes the coldest unpinned expert (5), never a pinned one
//!   though its count ties, keeps every pinned slot; a release of 2 is past
//!   the floor (`pinned + 1` live) and refused by name, as are a k of 0, a
//!   call open, a layer the machine takes no part in and one outside the
//!   map — each with the machine unchanged and unbroken (its mutant: a
//!   coldest that admits the pinned).
//! - tail restore: after the withdrawn arm's release, a restore of 3 is
//!   refused by name (2 withdrawn) and one of 1 twice turns 6 then 7
//!   `Spare` — the lowest withdrawn first, so the withdrawn stay the row's
//!   top — the layer's capacity and its seed back, so a reset copies the
//!   seed's missing 4 and 5 into the freed slot 5 and the restored 6 — and
//!   a flip after it admits into 7; a restore with none left is refused by
//!   name (its mutant: a restore that leaves the ledger as it was).
//! - tail pages: over a source whose layer-2 stacks are a page room (8 slots
//!   of 3 MiB), `release_tail(2)` reports the bytes of the pages wholly at or
//!   past slot 6 freed, the device's free bytes grow by at least that, the
//!   room holds the pages below with slots 0..6 reading back their words, the
//!   boundaries after it record the withdrawn bytes; a restore of 1 twice backs
//!   the pages of slot 6 and then of slot 7 and no others, and after the reset
//!   slot 7 reads zero (its mutants: the machine's call to give the pages back
//!   skipped; the restore's call to back them skipped).
//! - tail fill: `fill_bytes` is all or nothing. Layers 2, 3 and 4 each release 2
//!   slots; a fill whose backing of layer 4's pages fails leaves every layer's
//!   ledger, the rule, layer 2's page room and the machine as the release left
//!   them (the pages layer 2 had backed given back; `withdrawn_slots` and
//!   `withdrawn_most` both 2), and the same call with the failure lifted
//!   restores 2 slots on each layer (its mutants: a fill that restores layer by
//!   layer with no rollback; the rollback skipped).
//! - phases: the machine's reading of the last reset and of the last fill is the
//!   last call's own: after a reset that ran, a reset refused (a prompt call open)
//!   reads no phase, and after a fill that ran, a refused fill (0 bytes) reads none
//!   (their mutant: the readings assigned only at the end of a call that got there,
//!   which leaves the earlier call's wall under a refusal).

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_swap", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::DeviceBufferRaw;
    use std::ops::Range;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, PoisonError, mpsc};
    use std::time::{Duration, Instant};

    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::lane::{ADVISE_THREADS, LANE_THREADS, LaneStats, RING_SLOTS};
    use bloomery_gpu::host::slots::{HOST, Slot, SlotMap};
    use bloomery_gpu::host::swap::{
        CallCfg, CallPick, CallReport, CardTable, FillPhases, HostSite, Leak, LeakReason,
        MachineCfg, Nvfp4From, PassReport, Piece, ResetPhases, Residency, SlotState, SwapMachine,
        SwapSource, Transform, Victims, set_leak_sink,
    };
    use bloomery_gpu::host::xstream::land_batch_size;
    use bloomery_gpu::hybrid::{Boundary, BoundaryShape, HostExperts, HostTier};
    use bloomery_gpu::{
        DeviceTensor, Gpu, GpuError, Graph, HostFlags, StackRoom, Window, WindowMut,
    };
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::{GateError, checks_failed, verdict};
    use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DriverError, LaunchConfig1D, sys};
    use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
    use cuda_host::cuda_module;
    use model::Tensor2;
    use runtime::swaprule::{CountRows, Flip, KeptRows, Shape, SwapParams, SwapRule};

    const LAYERS: Range<usize> = 2..6;
    const L: usize = LAYERS.end - LAYERS.start;
    const E: usize = 32;
    const K: usize = 4;
    const MAX_ROWS: usize = 2;
    const NIDS: usize = MAX_ROWS * K;
    const N_L: [usize; L] = [12, 12, 10, 0];
    const PART_BYTES: [usize; 3] = [1024, 1024, 1536];
    const PARTS: usize = PART_BYTES.len();
    /// Bytes one expert takes over its parts.
    const EXPERT_BYTES: u64 = 1024 + 1024 + 1536;
    const PINNED: usize = 4;
    const PASSES: usize = 120;
    /// The machine's bound on every host wait in the arms that must pass.
    const DEADLINE: Duration = Duration::from_secs(10);
    /// The stall arm's bound, and how long its slow victim takes to prepare.
    const STALL_DEADLINE: Duration = Duration::from_millis(300);
    const SLOW: Duration = Duration::from_secs(2);
    /// How soon a dropped machine's copy stream must drain; a copy it left
    /// waiting on the slow victim's ticket never does.
    const RELEASED: Duration = Duration::from_millis(500);
    /// How long after its drop the stall arm's lane threads may take to
    /// end: the slow preparation one was left inside, and their exits.
    const JOINED: Duration = Duration::from_secs(4);
    /// The gate's own bound on a pass's engine stream.
    const ENGINE_DRAIN: Duration = Duration::from_secs(30);
    /// How long a held arm lets the unheld side run before it looks: every
    /// copy and launch here takes microseconds.
    const HOLD_SETTLE: Duration = Duration::from_millis(200);
    /// How long a paced job's staging takes ([`Pace`]): far past a lane
    /// thread's wake from the receive lock, so a job the lane takes while
    /// another stages overlaps it.
    const PACE: Duration = Duration::from_millis(5);
    /// What the between clause gives a boundary's jobs before the launch: the
    /// pace of every job one boundary can make (a spare a layer), one after
    /// another, twice over.
    const BETWEEN: Duration = Duration::from_millis(5 * 2 * L as u64);
    const DELAY: u64 = 3;
    /// Copy stream commands the queue arm's source adds to each part it
    /// copies: one job then carries thousands and a reset's seed copies tens
    /// of thousands, past what a stream queues before an enqueue blocks.
    const INFLATE: usize = 2048;
    /// The light queue arm's commands a part: a job then carries the engine's
    /// size of work (its staging wait, three copies, a command a part, the
    /// drained write), far under what a stream queues, so the in-flight bound
    /// in the reset's copies is what refuses them, not the driver.
    const LIGHT: usize = 1;
    /// The queue arm's bound on its run and reset, which take a few seconds
    /// when every copy stages as it is issued.
    const QUEUE_BOUND: Duration = Duration::from_secs(20);
    /// How long the queue arm's watchdog waits after naming a blocked clause
    /// before it ends the process: a stack watch (`BLOOMERY_GATE_STACKS`
    /// under this) dumps the blocked threads in between.
    const QUEUE_GRACE: Duration = Duration::from_secs(60);
    /// The boundary-event arm's live delay: with `every` 2 a flip lands at a
    /// planning boundary.
    const DELAY_EVEN: u64 = 2;
    /// The tier arm's boundary width: nothing serves on it, it only has to
    /// allocate and free as the engine's does.
    const TIER_HIDDEN: usize = 256;
    /// How long the free arm looks at a plain free with a copy queued behind
    /// an unstaged job before it releases the machine behind it: past this
    /// the free is blocked, and only the machine's drop ends the block.
    const FREE_LOOK: Duration = Duration::from_secs(2);
    /// The host's rule: its sum is the card's under this mask, so a pass's
    /// value says which side served each id.
    const HOST_MASK: u32 = 0x1234_5678;
    /// The tier's rule, as the host's.
    const TIER_MASK: u32 = 0x0f0f_a5a5;
    /// A probe output for an id the card's map sends to the host.
    const OUT_HOST: u32 = u32::MAX;
    /// A probe output for a place past the stack.
    const OUT_PAST: u32 = u32::MAX - 1;
    /// A probe output for an id past the experts.
    const OUT_BAD_ID: u32 = u32::MAX - 2;

    #[cuda_module]
    mod probe_kernels {
        use super::*;

        /// One routed id a thread, `n_ids` of them: id `j` of layer `li` of
        /// `n_layers` in `ids` (row `j / k`, slot `j % k`), its place `map[row_off
        /// + id]`, and for a card place the sum over the slot's `words` words
        /// of `word · (i + 1)`, wrapping, halved (so it never meets the three
        /// marks) — at `out[out_at + j]`. A host place writes [`OUT_HOST`], a
        /// place at or past `cap` [`OUT_PAST`], an id past `n_expert`
        /// [`OUT_BAD_ID`].
        #[allow(
            clippy::too_many_arguments,
            reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
        )]
        #[kernel]
        #[launch_bounds(32)]
        #[launch_contract(
            domain = 1,
            block = (32, 1, 1),
            requires = (
                map.len() >= row_off + n_expert,
                stack.len() >= cap * words,
                out.len() >= out_at + n_ids
            )
        )]
        pub fn swap_probe(
            map: &[u32],
            row_off: u32,
            n_expert: u32,
            ids: &[u32],
            li: u32,
            n_layers: u32,
            k: u32,
            n_ids: u32,
            stack: &[u32],
            cap: u32,
            words: u32,
            out_at: u32,
            mut out: DisjointSlice<u32>,
        ) {
            let j = thread::index_1d().get();
            if j >= n_ids as usize {
                return;
            }
            let k = k as usize;
            let at = ((j / k) * n_layers as usize + li as usize) * k + j % k;
            let v = if at >= ids.len() {
                OUT_BAD_ID
            } else {
                // SAFETY: at < ids.len(), checked above.
                let id = unsafe { *ids.get_unchecked(at) };
                if id >= n_expert {
                    OUT_BAD_ID
                } else {
                    // SAFETY: id < n_expert, so row_off + id < map.len() by
                    // the launch contract.
                    let place = unsafe { *map.get_unchecked(row_off as usize + id as usize) };
                    if place == HOST {
                        OUT_HOST
                    } else if place >= cap {
                        OUT_PAST
                    } else {
                        let base = place as usize * words as usize;
                        let mut sum = 0u32;
                        let mut i = 0usize;
                        while i < words as usize {
                            // SAFETY: place < cap, so base + i < cap · words
                            // <= stack.len() by the launch contract.
                            let w = unsafe { *stack.get_unchecked(base + i) };
                            sum = sum.wrapping_add(w.wrapping_mul(i as u32 + 1));
                            i += 1;
                        }
                        sum >> 1
                    }
                }
            };
            // SAFETY: out_at + j < out_at + n_ids <= out.len() by the launch
            // contract, and thread j is the word's only writer.
            unsafe { *out.get_unchecked_mut(out_at as usize + j) = v };
        }
    }

    /// Word `i` of part `p` of layer `l`'s expert `e`.
    fn word(l: usize, e: u32, p: usize, i: usize) -> u32 {
        let mut x = (l as u64) << 48 ^ u64::from(e) << 32 ^ (p as u64) << 24 ^ i as u64;
        x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (x >> 32) as u32
    }

    /// The probe's sum of part `p` of layer `l`'s expert `e`, from the source.
    fn expect(l: usize, e: u32, p: usize) -> u32 {
        let mut sum = 0u32;
        for i in 0..PART_BYTES[p] / 4 {
            sum = sum.wrapping_add(word(l, e, p, i).wrapping_mul(i as u32 + 1));
        }
        sum >> 1
    }

    fn li(l: usize) -> usize {
        l - LAYERS.start
    }

    /// What an arm's source does wrong: `stuck` experts never become
    /// host-resident, `evicted` ones lose their pages after every prepare
    /// but the machine's own thread's — not resident from the load,
    /// `all_resident` or not, and a lane thread's prepare of one leaves
    /// it not resident (the page cache let it go again before the machine
    /// looked) — `slow` ones take `SLOW` to prepare, `fail_source` and
    /// `panic_source` fail or panic when their bytes are read, `bad_scale`
    /// ones' last part is block scales that are no UE4M3 scales (the lane's
    /// transform refuses it after the parts before it staged), every stack
    /// destination of layer `fail_dest` is an error, and each part a copy
    /// moves carries `inflate` more copy stream commands, and the backing of layer
    /// `fail_restore`'s stack pages is an error while its flag is up. `dropped_on` gets
    /// the name of the thread that drops the source.
    #[derive(Clone, Debug, Default)]
    struct Faults {
        dropped_on: Arc<Mutex<Option<String>>>,
        stuck: Vec<(usize, u32)>,
        evicted: Vec<(usize, u32)>,
        /// Experts the source says the NVMe tier pages.
        paged: Vec<(usize, u32)>,
        slow: Vec<(usize, u32)>,
        fail_source: Option<(usize, u32)>,
        panic_source: Option<(usize, u32)>,
        bad_scale: Vec<(usize, u32)>,
        fail_dest: Option<usize>,
        inflate: usize,
        /// Every expert host-resident from the load (a churn pool the load's
        /// host set holds), bar the stuck ones.
        all_resident: bool,
        /// Holds the lane inside the source from a job on.
        hold: Option<Arc<SourceHold>>,
        /// Paces every job's staging while it is on.
        pace: Option<Arc<Pace>>,
        /// A page room standing for layer 2's stacks: the source gives its pages back
        /// and backs them again at the machine's call.
        rooms: Option<Arc<PageRooms>>,
        /// The layer whose `restore_stacks` fails while the flag is up
        /// ([`SwapMachine::fill_bytes`]'s rollback).
        fail_restore: Option<(usize, Arc<AtomicBool>)>,
    }

    /// A gate-side hold on the lane: once armed, the source blocks reading
    /// the part 0 of a job until it is opened — every job from the
    /// `allow`-th to reach the source on (counted from the arming), or,
    /// armed by experts, every job of those — so the copies of the jobs it
    /// lets through land and the others stay behind their staging word. The
    /// lane's threads reach the source in no fixed order, so a hold that
    /// must let given jobs through names their experts.
    #[derive(Debug, Default)]
    struct SourceHold {
        armed: AtomicBool,
        open: AtomicBool,
        allow: std::sync::atomic::AtomicUsize,
        seen: std::sync::atomic::AtomicUsize,
        /// Armed by experts: the ids it holds, whatever their order.
        ids: Mutex<Option<Vec<u32>>>,
    }

    impl SourceHold {
        /// Let `allow` jobs through from here, hold the rest.
        fn arm(&self, allow: usize) {
            self.arm_with(allow, None);
        }

        /// Hold the jobs of experts `ids` from here, let the rest through.
        fn arm_ids(&self, ids: &[u32]) {
            self.arm_with(0, Some(ids.to_vec()));
        }

        fn arm_with(&self, allow: usize, ids: Option<Vec<u32>>) {
            *self.ids.lock().unwrap_or_else(PoisonError::into_inner) = ids;
            self.seen.store(0, Ordering::Release);
            self.allow.store(allow, Ordering::Release);
            self.open.store(false, Ordering::Release);
            self.armed.store(true, Ordering::Release);
        }

        fn release(&self) {
            self.open.store(true, Ordering::Release);
        }

        /// Jobs the lane has taken to the source since the arming.
        fn taken(&self) -> usize {
            self.seen.load(Ordering::Acquire)
        }

        /// The source's side: called with each job's part 0, expert `id`.
        fn pass(&self, id: u32) {
            if !self.armed.load(Ordering::Acquire) {
                return;
            }
            let k = self.seen.fetch_add(1, Ordering::AcqRel);
            let held = match &*self.ids.lock().unwrap_or_else(PoisonError::into_inner) {
                Some(ids) => ids.contains(&id),
                None => k >= self.allow.load(Ordering::Acquire),
            };
            if held {
                while !self.open.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }

    /// A gate-side pace on the lane: while on, every job's staging takes
    /// [`PACE`] at its part 0, as a model expert's memcpy takes its time; a
    /// synthetic expert's own staging takes less than a lane thread's wake
    /// from the receive lock, so without it the jobs the lane takes one
    /// after another never stage at once.
    #[derive(Debug)]
    struct Pace {
        on: AtomicBool,
    }

    impl Pace {
        fn new(on: bool) -> Pace {
            Pace {
                on: AtomicBool::new(on),
            }
        }

        fn set(&self, on: bool) {
            self.on.store(on, Ordering::Release);
        }

        /// The source's side: called with each job's part 0.
        fn pass(&self) {
            if self.on.load(Ordering::Acquire) {
                std::thread::sleep(PACE);
            }
        }
    }

    /// Opens its hold when dropped: every path out of an arm that armed one.
    struct HoldGuard(Arc<SourceHold>);

    impl Drop for HoldGuard {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    /// The synthetic source: every expert's bytes on the host; the stacks'
    /// addresses; residency per expert, the card's experts not resident at
    /// load (their pages dropped), a stuck expert never resident (a host
    /// expert too), preparing makes any other expert resident.
    struct Synth {
        bytes: Vec<Vec<u8>>,
        bases: Vec<[sys::CUdeviceptr; PARTS]>,
        caps: [usize; L],
        resident: Vec<AtomicBool>,
        faults: Faults,
        prepared: AtomicU32,
    }

    impl Synth {
        fn new(stacks: &Stacks, caps: [usize; L], faults: Faults) -> Synth {
            let mut bytes = Vec::with_capacity(L * E * PARTS);
            for l in LAYERS {
                for e in 0..E as u32 {
                    for (p, &n) in PART_BYTES.iter().enumerate() {
                        bytes.push(
                            (0..n / 4)
                                .flat_map(|i| word(l, e, p, i).to_le_bytes())
                                .collect(),
                        );
                    }
                }
            }
            let resident = (0..L * E)
                .map(|x| {
                    let (l, e) = (LAYERS.start + x / E, (x % E) as u32);
                    let stuck = faults.stuck.contains(&(l, e));
                    let evicted = faults.evicted.contains(&(l, e));
                    AtomicBool::new(
                        !stuck && !evicted && (faults.all_resident || x % E >= caps[x / E]),
                    )
                })
                .collect();
            Synth {
                bytes,
                bases: stacks.bases(),
                caps,
                resident,
                faults,
                prepared: AtomicU32::new(0),
            }
        }
    }

    impl Synth {
        /// The page room that stands for layer `layer`'s stacks, when the arm
        /// has one: layer 2's alone.
        fn page_room(&self, layer: usize) -> Option<&PageRooms> {
            self.faults
                .rooms
                .as_deref()
                .filter(|_| layer == LAYERS.start)
        }
    }

    impl Drop for Synth {
        fn drop(&mut self) {
            let name = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            if let Ok(mut on) = self.faults.dropped_on.lock() {
                *on = Some(name);
            }
        }
    }

    /// Every leak a dropped machine of this process reported, in order.
    static LEAKS: Mutex<Vec<Leak>> = Mutex::new(Vec::new());

    /// The gate's leak sink: the `residency leak` record, and the leak kept
    /// for the clauses.
    fn note_leak(l: &Leak) {
        record::residency_leak(l).print();
        if let Ok(mut v) = LEAKS.lock() {
            v.push(*l);
        }
    }

    fn leaks() -> Result<Vec<Leak>, GateError> {
        Ok(LEAKS
            .lock()
            .map_err(|_| "gate_swap: the leak list")?
            .clone())
    }

    /// The name of the thread `task` (a `/proc/self/task` entry), or `None`
    /// for one that exited after the directory was read: its entry is gone.
    fn task_comm(task: &std::fs::DirEntry) -> Result<Option<String>, GateError> {
        match std::fs::read_to_string(task.path().join("comm")) {
            Ok(comm) => Ok(Some(comm.trim_end().to_owned())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// The tids of this process's threads named `name`.
    fn tids_named(name: &str) -> Result<Vec<String>, GateError> {
        let mut out = Vec::new();
        for t in std::fs::read_dir("/proc/self/task")? {
            let t = t?;
            if task_comm(&t)?.as_deref() == Some(name) {
                out.push(t.file_name().to_string_lossy().into_owned());
            }
        }
        Ok(out)
    }

    /// The tids of this process's threads named as the swap machine names
    /// its lane threads.
    fn staging_tids() -> Result<Vec<String>, GateError> {
        tids_named("swap-staging")
    }

    /// Cpus in a kernel cpu list (`0-63`, `0,32`, `0-3,8`).
    fn list_cpus(list: &str) -> Result<usize, GateError> {
        let mut n = 0;
        for part in list.trim().split(',') {
            n += match part.split_once('-') {
                Some((a, b)) => b.parse::<usize>()? - a.parse::<usize>()? + 1,
                None => {
                    part.parse::<usize>()?;
                    1
                }
            };
        }
        Ok(n)
    }

    /// The calling thread's mask set to `cpus`.
    fn set_mask(cpus: &[usize]) -> Result<(), GateError> {
        // SAFETY: `set` is a zeroed cpu_set_t only written through `CPU_SET`
        // with indices read from a mask of the same size, and
        // `sched_setaffinity` reads it with the matching size.
        let ok = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        };
        if ok {
            Ok(())
        } else {
            Err(format!("gate_swap: sched_setaffinity to {cpus:?}").into())
        }
    }

    /// placement: a machine built on a thread pinned to one cpu (as a
    /// binary's step thread is) runs each of its [`LANE_THREADS`] lane
    /// threads off that cpu: the staging copies never take turns with the
    /// step. With no pool built the lane threads float, each one's mask wider
    /// than the one cpu.
    fn placement(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let wide = threads::helper::mask()?;
        let Some(&c) = wide.first().filter(|_| wide.len() > 1) else {
            println!("placement: the gate thread's mask is {wide:?}, too narrow to tell FAIL");
            return Ok(false);
        };
        let before = staging_tids()?;
        set_mask(&[c])?;
        let built = plain(gpu, pm, Faults::default(), DELAY);
        let restored = set_mask(&wide);
        let r = built?;
        restored?;
        let mut lanes = Vec::with_capacity(LANE_THREADS);
        for tid in staging_tids()?.into_iter().filter(|t| !before.contains(t)) {
            let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status"))?;
            let list = status
                .lines()
                .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
                .ok_or("gate_swap: Cpus_allowed_list")?
                .trim()
                .to_owned();
            let cpus = list_cpus(&list)?;
            lanes.push((tid, list, cpus));
        }
        drop(r);
        let off = lanes
            .iter()
            .all(|(_, list, cpus)| !(*cpus == 1 && *list == c.to_string()));
        let ok = lanes.len() == LANE_THREADS && off;
        let named: Vec<String> = lanes
            .iter()
            .map(|(tid, list, cpus)| format!("{tid} Cpus_allowed_list {list} ({cpus} cpus)"))
            .collect();
        println!(
            "placement: a machine built on a thread pinned to cpu {c}: its {} lane threads (want \
             {LANE_THREADS}) {named:?}, each off cpu {c} {off} {}",
            lanes.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// hints: what a machine's lend ask comes to, read at the `swap-advise`
    /// threads its lane starts (a machine that does not lend starts the lane's
    /// threads and no more, one that lends starts [`ADVISE_THREADS`]) and at
    /// whether it opens. Over a map with no tier expert, `Some(false)` and
    /// unset do not lend and `Some(true)` does. Over a map whose tier holds
    /// experts and has no card copy of its places, unset does not lend and
    /// opens, `Some(true)` is refused by name; with the copy, unset lends.
    fn hints(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        // (arm, the map holds tier experts, the card holds the tier's places,
        // the ask, the threads wanted or `None` for a refusal by name)
        type Arm = (&'static str, bool, bool, Option<bool>, Option<usize>);
        const ARMS: [Arm; 6] = [
            ("off, no tier expert", false, false, Some(false), Some(0)),
            (
                "on, no tier expert",
                false,
                false,
                Some(true),
                Some(ADVISE_THREADS),
            ),
            ("unset, no tier expert", false, false, None, Some(0)),
            ("unset, tier experts, no copy", true, false, None, Some(0)),
            ("on, tier experts, no copy", true, false, Some(true), None),
            (
                "unset, tier experts, copy",
                true,
                true,
                None,
                Some(ADVISE_THREADS),
            ),
        ];
        let tiers = tier_sets(trace);
        let mut ok = true;
        for (arm, tiered, copy, ask, want) in ARMS {
            let before = tids_named("swap-advise")?;
            let map = seed_map(if tiered { &tiers } else { &[] })?;
            if copy {
                map.tier_places(gpu.stream(), 0)?;
            }
            let asked = MachineCfg {
                lend: ask,
                ..cfg(DELAY, DEADLINE)
            };
            let r = start(gpu, pm, map, Faults::default(), asked)?;
            let now = tids_named("swap-advise")?;
            let started = now.iter().filter(|t| !before.contains(t)).count();
            let good = match (want, &r.err) {
                (Some(n), None) => started == n,
                (None, Some(e)) => e.contains("no card copy"),
                _ => false,
            };
            println!(
                "hints: {arm}: {started} swap-advise threads (want {want:?}), error {} {}",
                show(&r.err),
                verdict(good)
            );
            ok &= good;
            drop(r);
        }
        Ok(ok)
    }

    /// Threads of this process named as the swap machine names its staging
    /// thread.
    fn staging_threads() -> Result<usize, GateError> {
        let mut n = 0;
        for t in std::fs::read_dir("/proc/self/task")? {
            n += usize::from(task_comm(&t?)?.as_deref() == Some("swap-staging"));
        }
        Ok(n)
    }

    impl SwapSource for Synth {
        fn union_tag(&self) -> Result<String, GpuError> {
            Ok(format!("synthetic-swap parts={:?}", self.part_bytes(0)))
        }

        fn part_bytes(&self, _layer: usize) -> &[usize] {
            &PART_BYTES
        }

        fn source(&self, layer: usize, id: u32, part: usize) -> Result<Piece<'_>, GpuError> {
            if part == 0
                && let Some(h) = &self.faults.hold
            {
                h.pass(id);
            }
            if part == 0
                && let Some(p) = &self.faults.pace
            {
                p.pass();
            }
            if self.faults.fail_source == Some((layer, id)) {
                return Err(GpuError::Shape {
                    what: "Synth::source",
                    detail: format!("layer {layer} expert {id}: the source fails it"),
                });
            }
            if self.faults.panic_source == Some((layer, id)) {
                panic!("Synth::source panics on layer {layer} expert {id} (gate_swap's panic arm)");
            }
            if part == PARTS - 1 && self.faults.bad_scale.contains(&(layer, id)) {
                // 0x7F is E4M3's NaN, no UE4M3 scale.
                static NAN_SCALES: [u8; PART_BYTES[PARTS - 1]] = [0x7F; PART_BYTES[PARTS - 1]];
                return Ok(Piece {
                    bytes: &NAN_SCALES,
                    transform: Transform::Ue4m3Scales(Nvfp4From::Plane),
                    with: &[],
                });
            }
            let at = (li(layer) * E + id as usize) * PARTS + part;
            Ok(Piece {
                bytes: &self.bytes[at],
                transform: Transform::Identity,
                with: &[],
            })
        }

        fn dest(&self, layer: usize, part: usize, slot: u32) -> Result<sys::CUdeviceptr, GpuError> {
            if slot as usize >= self.caps[li(layer)].max(1) || self.faults.fail_dest == Some(layer)
            {
                return Err(GpuError::Shape {
                    what: "Synth::dest",
                    detail: format!("layer {layer} slot {slot}"),
                });
            }
            Ok(self.bases[li(layer)][part] + (slot as usize * PART_BYTES[part]) as u64)
        }

        /// `inflate` one-word memsets on the stream, into the stack of the
        /// layer with no card slot (one slot no probe reads).
        fn convert(
            &self,
            _layer: usize,
            _part: usize,
            _dst: sys::CUdeviceptr,
            stream: &CudaStream,
        ) -> Result<(), GpuError> {
            let scratch = self.bases[L - 1][0];
            for _ in 0..self.faults.inflate {
                // SAFETY: `scratch` is the first word of a live stack buffer
                // of the arm's card, which outlives the machine; the memset
                // writes that one word on the stream.
                let rc = unsafe { sys::cuMemsetD32Async(scratch, 0, 1, stream.cu_stream()) };
                if rc != sys::cudaError_enum_CUDA_SUCCESS {
                    return Err(GpuError::Shape {
                        what: "Synth::convert",
                        detail: format!("cuMemsetD32Async rc {rc}"),
                    });
                }
            }
            Ok(())
        }

        fn prepare_victim(&self, layer: usize, id: u32) -> Result<(), GpuError> {
            self.prepared.fetch_add(1, Ordering::Relaxed);
            if self.faults.slow.contains(&(layer, id)) {
                std::thread::sleep(SLOW);
            }
            let staging = std::thread::current().name() == Some("swap-staging");
            let evicted = staging && self.faults.evicted.contains(&(layer, id));
            if !self.faults.stuck.contains(&(layer, id)) && !evicted {
                self.resident[li(layer) * E + id as usize].store(true, Ordering::Release);
            }
            Ok(())
        }

        fn host_resident(&self, layer: usize, id: u32) -> Result<bool, GpuError> {
            Ok(self.resident[li(layer) * E + id as usize].load(Ordering::Acquire))
        }

        fn paged(&self, layer: usize, id: u32) -> bool {
            self.faults.paged.contains(&(layer, id))
        }

        fn release_host(&self, layer: usize, id: u32) -> Result<u64, GpuError> {
            self.resident[li(layer) * E + id as usize].store(false, Ordering::Release);
            Ok(EXPERT_BYTES)
        }

        fn stack_tail_bytes(&self, layer: usize, from: usize) -> Result<u64, GpuError> {
            match self.page_room(layer) {
                Some(r) => r.room.tail_bytes(from * ROOM_SLOT),
                None => Ok(0),
            }
        }

        fn release_stacks(&self, layer: usize, from: usize) -> Result<u64, GpuError> {
            match self.page_room(layer) {
                Some(r) => r.room.release_from(from * ROOM_SLOT),
                None => Ok(0),
            }
        }

        fn restore_stacks(
            &self,
            layer: usize,
            from: usize,
            to: usize,
            stream: &CudaStream,
        ) -> Result<u64, GpuError> {
            if let Some((l, armed)) = &self.faults.fail_restore
                && *l == layer
                && armed.load(Ordering::Acquire)
            {
                return Err(GpuError::Shape {
                    what: "Synth::restore_stacks",
                    detail: format!("layer {layer}: the source cannot back the pages"),
                });
            }
            match self.page_room(layer) {
                Some(r) => r.room.restore(from * ROOM_SLOT, to * ROOM_SLOT, stream),
                None => Ok(0),
            }
        }

        fn released_bytes(&self, layer: usize) -> u64 {
            self.page_room(layer).map_or(0, |r| r.room.released())
        }
    }

    /// Bytes one slot takes in [`PageRooms`]' stack: not a page multiple, so
    /// a slot straddles page boundaries as a routed stack's slot does.
    const ROOM_SLOT: usize = 3 << 20;
    /// Slots of that stack: layer 2's card slots in the tail clauses.
    const ROOM_SLOTS: usize = 8;

    /// A stack room standing for layer 2's stacks in the clause that gives
    /// pages back: [`ROOM_SLOTS`] slots of [`ROOM_SLOT`] bytes, every page
    /// backed, slot `s` holding the word `s + 1` throughout. The machine's
    /// copies run against [`Stacks`], so the room's bytes are the clause's
    /// own: what the machine's calls give back and back again.
    struct PageRooms {
        room: StackRoom,
        view: Mutex<Option<DeviceBuffer<u32>>>,
    }

    impl std::fmt::Debug for PageRooms {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("PageRooms")
        }
    }

    impl PageRooms {
        fn new(gpu: &Gpu) -> Result<PageRooms, GateError> {
            let words = ROOM_SLOT / 4;
            let (mut view, room) = StackRoom::new(
                gpu.stream_handle(),
                ROOM_SLOTS * words,
                "gate_swap's page room",
            )?;
            for s in 0..ROOM_SLOTS {
                WindowMut::<u32>::of_mut(&mut view, s * ROOM_SLOT, words)?
                    .copy_from_host(gpu.stream(), &vec![s as u32 + 1; words])?;
            }
            gpu.stream().synchronize()?;
            Ok(PageRooms {
                room,
                view: Mutex::new(Some(view)),
            })
        }

        /// Slot `s`'s words, read on the engine stream.
        fn slot(&self, gpu: &Gpu, s: usize) -> Result<Vec<u32>, GateError> {
            let held = self.view.lock().unwrap_or_else(PoisonError::into_inner);
            let view = held
                .as_ref()
                .ok_or("gate_swap: the page room's view is gone")?;
            Ok(Window::<u32>::of(view, s * ROOM_SLOT, ROOM_SLOT / 4)?.to_host_vec(gpu.stream())?)
        }

        /// Whether slots `0..upto` read back their own words.
        fn intact(&self, gpu: &Gpu, upto: usize) -> Result<bool, GateError> {
            for s in 0..upto {
                if self.slot(gpu, s)? != vec![s as u32 + 1; ROOM_SLOT / 4] {
                    return Ok(false);
                }
            }
            Ok(true)
        }
    }

    impl Drop for PageRooms {
        fn drop(&mut self) {
            // The view is taken apart without a free before the room drops.
            let held = self.view.get_mut().unwrap_or_else(PoisonError::into_inner);
            if let Some(view) = held.take() {
                drop(view);
            }
        }
    }

    /// One arm's card: a stack a (layer, part) of `max(cap, 1)` slots.
    struct Stacks {
        bufs: Vec<Vec<DeviceBuffer<u32>>>,
    }

    impl Stacks {
        fn new(gpu: &Gpu) -> Result<Stacks, GateError> {
            let s = gpu.stream();
            let mut bufs = Vec::with_capacity(L);
            for &n in &N_L {
                let mut parts = Vec::with_capacity(PARTS);
                for &b in &PART_BYTES {
                    parts.push(DeviceBuffer::<u32>::zeroed(s, n.max(1) * b / 4)?);
                }
                bufs.push(parts);
            }
            Ok(Stacks { bufs })
        }

        fn bases(&self) -> Vec<[sys::CUdeviceptr; PARTS]> {
            self.bufs
                .iter()
                .map(|p| {
                    [
                        p[0].cu_deviceptr(),
                        p[1].cu_deviceptr(),
                        p[2].cu_deviceptr(),
                    ]
                })
                .collect()
        }

        /// Expert `e` of layer `l` into slot `slot`, synchronously.
        fn put(&mut self, gpu: &Gpu, l: usize, e: u32, slot: usize) -> Result<(), GateError> {
            for (p, &b) in PART_BYTES.iter().enumerate() {
                let words: Vec<u32> = (0..b / 4).map(|i| word(l, e, p, i)).collect();
                let at = slot * b / 4;
                let buf = &mut self.bufs[li(l)][p];
                // SAFETY: slot < the stack's slots (callers place below the
                // layer's capacity), so [at, at + b/4) is inside `buf`; the
                // copy is synchronous and `words` outlives it.
                let rc = unsafe {
                    sys::cuMemcpyHtoD_v2(
                        buf.cu_deviceptr() + (at * 4) as u64,
                        words.as_ptr().cast(),
                        b,
                    )
                };
                if rc != sys::cudaError_enum_CUDA_SUCCESS {
                    return Err(format!("gate_swap: cuMemcpyHtoD_v2 rc {rc}").into());
                }
            }
            gpu.stream().synchronize()?;
            Ok(())
        }
    }

    /// The seed: experts `0..n_l` of every layer in slots `0..n_l`, and each
    /// layer's `tier[i]` experts in tier slots `0..` in that order.
    fn seed_map(tier: &[Vec<u32>]) -> Result<SlotMap, GateError> {
        let mut rows = vec![HOST; L * E];
        for (i, &n) in N_L.iter().enumerate() {
            for e in 0..n {
                rows[i * E + e] = e as u32;
            }
            for (s, &e) in tier
                .get(i)
                .map_or(&[][..], Vec::as_slice)
                .iter()
                .enumerate()
            {
                rows[i * E + e as usize] = Slot::Tier {
                    tier: 0,
                    slot: s as u32,
                }
                .entry()?;
            }
        }
        Ok(SlotMap::from_rows(LAYERS, E, rows)?)
    }

    /// The synthetic router: per pass its rows (each `L` × `K` ids) and its
    /// kept count.
    struct Trace {
        passes: Vec<(Vec<[[u32; K]; L]>, usize)>,
    }

    fn trace() -> Trace {
        let mut x: u32 = 1;
        let mut below = |n: u32| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) % n
        };
        let mut passes = Vec::with_capacity(PASSES);
        for p in 0..PASSES {
            let rows = if p % 5 == 4 { 2 } else { 1 };
            let mut out = Vec::with_capacity(rows);
            for _ in 0..rows {
                let mut r = [[0u32; K]; L];
                for (i, ids) in r.iter_mut().enumerate() {
                    let base = (PINNED + (p / 20) * 3 + i * 2) as u32;
                    let mut n = 0;
                    while n < K {
                        let e = if below(4) < 3 {
                            PINNED as u32 + (base - PINNED as u32 + below(8)) % (E - PINNED) as u32
                        } else {
                            PINNED as u32 + below((E - PINNED) as u32)
                        };
                        if !ids[..n].contains(&e) {
                            ids[n] = e;
                            n += 1;
                        }
                    }
                }
                out.push(r);
            }
            passes.push((out, 1));
        }
        Trace { passes }
    }

    fn params(delay: u64) -> SwapParams {
        SwapParams {
            every: 2,
            cap: 6,
            margin: 1.0,
            min_count: 2.0,
            decay: 0.9,
            spares: 1,
            ..SwapParams::mid(delay)
        }
    }

    /// The trace's first `2 × passes` rows re-chunked into `passes` passes
    /// of 2 rows each, both kept: the drafted shape (a pass of several kept
    /// rows) at this trace's own routing.
    fn two_row_trace(trace: &Trace, passes: usize) -> Trace {
        let flat: Vec<[[u32; K]; L]> = trace
            .passes
            .iter()
            .flat_map(|(rows, _)| rows.iter().copied())
            .take(2 * passes)
            .collect();
        Trace {
            passes: flat.chunks(2).map(|c| (c.to_vec(), 2)).collect(),
        }
    }

    /// A card with the probe's graph over its own buffers. The graph is
    /// declared first so it drops before the buffers it reads.
    struct Card {
        graph: Option<Graph>,
        stacks: Stacks,
        view: DeviceBuffer<u32>,
        ids: DeviceBuffer<u32>,
        out: DeviceBuffer<u32>,
    }

    impl Card {
        fn new(gpu: &Gpu, map: &SlotMap) -> Result<Card, GateError> {
            let s = gpu.stream();
            let mut stacks = Stacks::new(gpu)?;
            for l in LAYERS {
                for e in 0..E as u32 {
                    if let Some(Slot::Card(slot)) = map.slot(l, e) {
                        stacks.put(gpu, l, e, slot as usize)?;
                    }
                }
            }
            Ok(Card {
                graph: None,
                stacks,
                view: DeviceBuffer::from_host(s, &map.stage_view())?,
                ids: DeviceBuffer::<u32>::zeroed(s, MAX_ROWS * L * K)?,
                out: DeviceBuffer::<u32>::zeroed(s, L * PARTS * NIDS)?,
            })
        }

        /// Capture the probe of every (layer, part) once.
        fn capture(
            &mut self,
            gpu: &Gpu,
            pm: &probe_kernels::LoadedModule,
        ) -> Result<(), GateError> {
            let Card {
                stacks,
                view,
                ids,
                out,
                ..
            } = self;
            let graph = gpu.capture(|stream| {
                for (i, l) in LAYERS.enumerate() {
                    for (p, &b) in PART_BYTES.iter().enumerate() {
                        let prep = pm
                            .prepare_swap_probe(LaunchConfig1D::new(1, 32, 0))
                            .map_err(|e| GpuError::Shape {
                                what: "gate_swap probe",
                                detail: e.to_string(),
                            })?;
                        pm.swap_probe(
                            stream,
                            &prep,
                            view,
                            (i * E) as u32,
                            E as u32,
                            ids,
                            i as u32,
                            L as u32,
                            K as u32,
                            NIDS as u32,
                            &stacks.bufs[i][p],
                            N_L[i] as u32,
                            (b / 4) as u32,
                            ((i * PARTS + p) * NIDS) as u32,
                            out,
                        )
                        .map_err(|e| GpuError::Shape {
                            what: "gate_swap probe",
                            detail: format!("layer {l} part {p}: {e}"),
                        })?;
                    }
                }
                Ok(())
            })?;
            self.graph = Some(graph);
            Ok(())
        }

        /// The pass's ids into the buffer the graph reads, on the engine
        /// stream.
        fn refresh(&mut self, gpu: &Gpu, rows: &[[[u32; K]; L]]) -> Result<(), GateError> {
            let mut flat = vec![0u32; MAX_ROWS * L * K];
            for (r, row) in rows.iter().enumerate() {
                for (i, ids) in row.iter().enumerate() {
                    flat[(r * L + i) * K..][..K].copy_from_slice(ids);
                }
            }
            self.ids.copy_from_host(gpu.stream(), &flat)?;
            Ok(())
        }

        fn launch(&self, gpu: &Gpu) -> Result<(), GateError> {
            self.graph
                .as_ref()
                .ok_or("gate_swap: no captured probe")?
                .launch(gpu.stream())?;
            Ok(())
        }

        fn read(&self, gpu: &Gpu) -> Result<Vec<u32>, GateError> {
            Ok(self.out.to_host_vec(gpu.stream())?)
        }
    }

    /// A pass's value and its three error counts.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Value {
        fnv: u64,
        stale: u32,
        double: u32,
        miss: u32,
    }

    /// The pass's value from the probe's output `out` and the host map.
    fn value(rows: &[[[u32; K]; L]], out: &[u32], slots: &SlotMap) -> Value {
        let mut v = Value {
            fnv: 0xcbf2_9ce4_8422_2325,
            ..Value::default()
        };
        let mut mix = |x: u32| {
            for b in x.to_le_bytes() {
                v.fnv ^= u64::from(b);
                v.fnv = v.fnv.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let (mut stale, mut double, mut miss) = (0, 0, 0);
        for (r, row) in rows.iter().enumerate() {
            for (i, ids) in row.iter().enumerate() {
                let l = LAYERS.start + i;
                for (k, &id) in ids.iter().enumerate() {
                    let j = r * K + k;
                    let card = (0..PARTS).map(|p| out[(i * PARTS + p) * NIDS + j]);
                    let on_card = out[i * PARTS * NIDS + j] != OUT_HOST;
                    let entry = slots.slot(l, id);
                    let on_host = entry == Some(Slot::Host);
                    let on_tier = matches!(entry, Some(Slot::Tier { .. }));
                    mix(id);
                    match u32::from(on_card) + u32::from(on_host) + u32::from(on_tier) {
                        0 => miss += 1,
                        1 => {}
                        _ => double += 1,
                    }
                    if on_card {
                        mix(1);
                        for (p, got) in card.enumerate() {
                            if got != expect(l, id, p) {
                                stale += 1;
                            }
                            mix(got);
                        }
                    }
                    if on_host {
                        mix(2);
                        for p in 0..PARTS {
                            mix(expect(l, id, p) ^ HOST_MASK);
                        }
                    }
                    if on_tier {
                        mix(3);
                        for p in 0..PARTS {
                            mix(expect(l, id, p) ^ TIER_MASK);
                        }
                    }
                }
            }
        }
        v.stale = stale;
        v.double = double;
        v.miss = miss;
        v
    }

    /// How an adaptive run's copies are timed.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Copies {
        /// The window open: a copy runs as soon as it is issued.
        Prompt,
        /// The window closed until a flip's live boundary is enqueued.
        Held,
    }

    /// A stream an arm holds by a host flag ([`HostFlags::enqueue_wait`]).
    #[derive(Clone, Copy)]
    enum Hold<'a> {
        None,
        /// The machine's copy stream, from before boundary `from` until
        /// after the launch of pass `to`; the arm looks whether the engine
        /// stream is still waiting before it releases.
        Copies {
            flags: &'a HostFlags,
            from: usize,
            to: usize,
        },
        /// The engine stream, from before pass `at`'s launch until after
        /// boundary `at + 1`.
        Engine {
            flags: &'a HostFlags,
            at: usize,
        },
    }

    impl Hold<'_> {
        /// Raise the hold's flag: every path out of a held arm does.
        fn release(self) -> Result<(), GateError> {
            match self {
                Hold::None => Ok(()),
                Hold::Copies { flags, .. } | Hold::Engine { flags, .. } => Ok(flags.raise(0)?),
            }
        }
    }

    /// What an adaptive run saw: per pass its value, its report and its
    /// card sets; the flips made, with the boundary; and the machine, the
    /// map and the card, for the arms that go on.
    struct Run {
        delay: u64,
        values: Vec<Value>,
        reports: Vec<PassReport>,
        sets: Vec<Vec<Vec<u32>>>,
        flips: Vec<(u64, Flip)>,
        slot_moves: usize,
        pinned_kept: bool,
        /// A held arm: whether the stream held on the other side was still
        /// waiting when the arm looked.
        held_waited: Option<bool>,
        /// An engine hold: whether the machine's copy stream was still
        /// waiting when the arm looked, before the release.
        copy_waited: Option<bool>,
        err: Option<String>,
        machine: Option<SwapMachine>,
        slots: SlotMap,
        card: Card,
    }

    /// Every expert's place in `slots`, per layer by id.
    fn places(slots: &SlotMap) -> Vec<Vec<Option<Slot>>> {
        LAYERS
            .map(|l| (0..E as u32).map(|e| slots.slot(l, e)).collect())
            .collect()
    }

    /// The places a call's end not kept leaves, from the places `before` it
    /// and each layer's card set at the call's start: per layer the experts
    /// the call admitted and the ones it sent to the host pair up in
    /// ascending ids, each admitted one goes to the host and the other takes
    /// its slot (`SwapMachine::end_call`'s return).
    fn returned(before: &[Vec<Option<Slot>>], start: &[Vec<u32>]) -> Vec<Vec<Option<Slot>>> {
        before
            .iter()
            .zip(start)
            .map(|(row, was)| {
                let now: Vec<u32> = (0..E as u32)
                    .filter(|&e| matches!(row[e as usize], Some(Slot::Card(_))))
                    .collect();
                let came = now.iter().filter(|e| !was.contains(e));
                let went = was.iter().filter(|e| !now.contains(e));
                let mut out = row.clone();
                for (&a, &v) in came.zip(went) {
                    out[v as usize] = row[a as usize];
                    out[a as usize] = Some(Slot::Host);
                }
                out
            })
            .collect()
    }

    fn card_sets(slots: &SlotMap) -> Vec<Vec<u32>> {
        LAYERS
            .map(|l| {
                (0..E as u32)
                    .filter(|&e| matches!(slots.slot(l, e), Some(Slot::Card(_))))
                    .collect()
            })
            .collect()
    }

    fn cfg(delay: u64, deadline: Duration) -> MachineCfg {
        MachineCfg {
            params: params(delay),
            pinned: N_L
                .iter()
                .map(|&n| if n > 0 { PINNED } else { 0 })
                .collect(),
            top_k: K,
            max_rows: MAX_ROWS,
            unrouted: Vec::new(),
            deadline,
            lend: Some(false),
        }
    }

    /// Wait for the engine stream to drain, polling, at most `ENGINE_DRAIN`:
    /// a stream that waits on a copy nothing stages is a named failure here,
    /// not a hang in a synchronizing call.
    fn drain(gpu: &Gpu) -> Result<(), String> {
        let t0 = Instant::now();
        loop {
            match gpu.stream().query() {
                Ok(true) => return Ok(()),
                Ok(false) if t0.elapsed() > ENGINE_DRAIN => {
                    return Err(format!(
                        "the engine stream did not drain in {:?}: it waits on a copy that was \
                         never staged",
                        t0.elapsed()
                    ));
                }
                Ok(false) => std::thread::sleep(Duration::from_micros(50)),
                Err(e) => return Err(format!("cuStreamQuery: {e}")),
            }
        }
    }

    /// Note every row of a pass into the tally.
    fn note_rows(
        tally: &mut bloomery_gpu::host::swap::Tally,
        rows: &[[[u32; K]; L]],
    ) -> Result<(), GateError> {
        for (r, row) in rows.iter().enumerate() {
            for (i, ids) in row.iter().enumerate() {
                for (k, &id) in ids.iter().enumerate() {
                    tally.note(LAYERS.start + i, r, k, id)?;
                }
            }
        }
        Ok(())
    }

    /// Drive `passes` of the trace through a machine, in the engine's order:
    /// per pass the ids refreshed (a synchronizing copy), the boundary, the
    /// graph, a bounded drain and the readback, the value, then the ids
    /// noted and the pass's end with its kept rows. Held, the staging window
    /// stays closed for the whole run, so every copy is staged only once its
    /// flip is due. `hold` holds a stream for one stretch ([`Hold`]); an
    /// engine hold takes the next boundary before the held pass is read, and
    /// refreshes the next pass's ids only after the release.
    fn drive(
        gpu: &Gpu,
        run: &mut Run,
        trace: &Trace,
        passes: Range<usize>,
        copies: Copies,
        hold: Hold<'_>,
    ) -> Result<(), GateError> {
        let r = drive_held(gpu, run, trace, passes, copies, hold);
        if r.is_err() {
            hold.release()?;
        }
        r
    }

    /// [`drive`]'s passes; `drive` raises the hold's flag when this fails.
    fn drive_held(
        gpu: &Gpu,
        run: &mut Run,
        trace: &Trace,
        passes: Range<usize>,
        copies: Copies,
        hold: Hold<'_>,
    ) -> Result<(), GateError> {
        let stream = gpu.stream();
        let delay = run.delay;
        let m = run.machine.as_mut().ok_or("gate_swap: no machine")?;
        let window = m.window();
        let mut tally = m.tally();
        if copies == Copies::Held {
            window.store(0, Ordering::Release);
        }
        let mut pinned_slots: Vec<Vec<(u32, Option<Slot>)>> = Vec::with_capacity(L);
        for l in LAYERS {
            let seed = m.seed(l)?;
            let pins = m.pinned(l)?;
            pinned_slots.push(
                seed[..pins]
                    .iter()
                    .map(|&e| (e, run.slots.slot(l, e)))
                    .collect(),
            );
        }
        let mut pre: Option<PassReport> = None;
        let end = passes.end;
        for p in passes {
            let (rows, kept) = &trace.passes[p];
            let report = match pre.take() {
                Some(r) => {
                    run.card.refresh(gpu, rows)?;
                    r
                }
                None => {
                    run.card.refresh(gpu, rows)?;
                    if let Hold::Copies { flags, from, .. } = hold
                        && p == from
                    {
                        flags.clear(0)?;
                        flags.enqueue_wait(m.copy_stream(), 0)?;
                    }
                    match m.boundary(stream, &mut run.slots) {
                        Ok(r) => r,
                        Err(e) => {
                            run.err = Some(e.to_string());
                            window.store(1, Ordering::Release);
                            hold.release()?;
                            return Ok(());
                        }
                    }
                }
            };
            for f in m.rule().in_flight() {
                if f.live_at == report.boundary + delay {
                    run.flips.push((report.boundary, *f));
                }
            }
            run.slot_moves += report.landed;
            if let Hold::Engine { flags, at } = hold
                && p == at
            {
                flags.clear(0)?;
                flags.enqueue_wait(stream, 0)?;
                run.card.launch(gpu)?;
                note_rows(&mut tally, rows)?;
                m.end_pass(&mut tally, KeptRows::prefix(*kept))?;
                let held_map = run.slots.clone();
                if p + 1 < end {
                    match m.boundary(stream, &mut run.slots) {
                        Ok(r) => pre = Some(r),
                        Err(e) => {
                            run.err = Some(format!("the boundary after held pass {p}: {e}"));
                            window.store(1, Ordering::Release);
                            hold.release()?;
                            return Ok(());
                        }
                    }
                }
                std::thread::sleep(HOLD_SETTLE);
                run.held_waited = Some(stream.query() == Ok(false));
                run.copy_waited = Some(m.copy_stream().query() == Ok(false));
                hold.release()?;
                if let Err(e) = drain(gpu) {
                    run.err = Some(format!("pass {p}: {e}"));
                    window.store(1, Ordering::Release);
                    return Ok(());
                }
                let out = run.card.read(gpu)?;
                run.values.push(value(rows, &out, &held_map));
                run.reports.push(report);
                run.sets.push(card_sets(&held_map));
                continue;
            }
            run.card.launch(gpu)?;
            if let Hold::Copies { to, .. } = hold
                && p == to
            {
                std::thread::sleep(HOLD_SETTLE);
                run.held_waited = Some(stream.query() == Ok(false));
                hold.release()?;
            }
            if let Err(e) = drain(gpu) {
                run.err = Some(format!("pass {p}: {e}"));
                window.store(1, Ordering::Release);
                hold.release()?;
                return Ok(());
            }
            let out = run.card.read(gpu)?;
            run.values.push(value(rows, &out, &run.slots));
            run.reports.push(report);
            run.sets.push(card_sets(&run.slots));
            note_rows(&mut tally, rows)?;
            m.end_pass(&mut tally, KeptRows::prefix(*kept))?;
        }
        window.store(1, Ordering::Release);
        run.pinned_kept = LAYERS.zip(&pinned_slots).all(|(l, pins)| {
            pins.iter()
                .all(|&(e, slot)| slot.is_some() && run.slots.slot(l, e) == slot)
        });
        Ok(())
    }

    /// Drive `passes` of the trace with every boundary after the first made
    /// ahead of its pass: per pass the ids refreshed, the boundary taken
    /// (the first made), the graph, the ids noted and the pass's end, the
    /// next pass's boundary made ahead ([`SwapMachine::boundary_ahead`]),
    /// then the bounded drain and the readback, the value read against the
    /// map the pass ran on. A boundary made ahead that made flips is given
    /// `rest` before its launch.
    fn drive_ahead(
        gpu: &Gpu,
        run: &mut Run,
        trace: &Trace,
        passes: Range<usize>,
        rest: Duration,
    ) -> Result<(), GateError> {
        let stream = gpu.stream();
        let delay = run.delay;
        let m = run.machine.as_mut().ok_or("gate_swap: no machine")?;
        let mut tally = m.tally();
        let mut pre: Option<PassReport> = None;
        let end = passes.end;
        for p in passes {
            let (rows, kept) = &trace.passes[p];
            run.card.refresh(gpu, rows)?;
            let report = match pre.take() {
                Some(r) => {
                    m.take_ahead()?;
                    r
                }
                None => m.boundary(stream, &mut run.slots)?,
            };
            for f in m.rule().in_flight() {
                if f.live_at == report.boundary + delay {
                    run.flips.push((report.boundary, *f));
                }
            }
            run.slot_moves += report.landed;
            run.card.launch(gpu)?;
            note_rows(&mut tally, rows)?;
            m.end_pass(&mut tally, KeptRows::prefix(*kept))?;
            let ran_on = run.slots.clone();
            if p + 1 < end {
                let made = m.boundary_ahead(stream, &mut run.slots)?;
                if made.made > 0 {
                    std::thread::sleep(rest);
                }
                pre = Some(made);
            }
            drain(gpu).map_err(|e| format!("pass {p}: {e}"))?;
            let out = run.card.read(gpu)?;
            run.values.push(value(rows, &out, &ran_on));
            run.reports.push(report);
            run.sets.push(card_sets(&ran_on));
        }
        Ok(())
    }

    /// Whether `r` is the refusal of a boundary made ahead that no launch
    /// has taken.
    fn refused_ahead<T>(r: Result<T, GpuError>) -> bool {
        r.err()
            .is_some_and(|e| e.to_string().contains("made ahead of its pass"))
    }

    /// ahead: the trace with its boundaries made ahead against run `a`, then
    /// the made-ahead state's refusals on that machine.
    fn ahead(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        drive_ahead(gpu, &mut r, trace, 0..PASSES, Duration::ZERO)?;
        let same = r.err.is_none()
            && r.values.len() == PASSES
            && fnvs(&r.values) == fnvs(&a.values)
            && r.flips == a.flips
            && clean(&r.values);
        let made = r.reports.iter().filter(|p| p.ahead).count();
        let n = r.values.len();
        let Run { machine, slots, .. } = &mut r;
        let m = machine.as_mut().ok_or("gate_swap: no machine")?;
        let b = m.boundary_ahead(stream, slots)?.boundary;
        let boundary = refused_ahead(m.boundary(stream, slots));
        let mut t = m.tally();
        let end = refused_ahead(m.end_pass(&mut t, KeptRows::prefix(0)));
        let call = refused_ahead(m.begin_call(stream, CallCfg { floor: 1 }));
        let took = m.take_ahead().ok() == Some(b);
        let again = m.take_ahead().err().map(|e| e.to_string());
        let twice = again.as_deref().is_some_and(|e| e.contains("none waits"));
        m.end_pass(&mut t, KeptRows::prefix(0))?;
        m.boundary_ahead(stream, slots)?;
        m.reset(stream, slots)?;
        let dropped = m.ahead().is_none() && m.take_ahead().is_err();
        let unbroken = m.broken().is_none();
        let ok = same
            && made == PASSES - 1
            && boundary
            && end
            && call
            && took
            && twice
            && dropped
            && unbroken;
        println!(
            "ahead: {} passes with {made} boundaries made ahead, values and flips equal the \
             prompt run {same}; boundary {b} made ahead refuses a boundary {boundary}, an end of \
             pass {end}, a prompt call {call}; taken once {took}, a second take {again:?} \
             refused {twice}; a reset drops one made ahead {dropped}; unbroken {unbroken} {}",
            n,
            verdict(ok)
        );
        Ok(ok)
    }

    /// A fresh arm over `slots`: its card, its captured probe and a machine
    /// of `cfg` over a source with `faults`.
    fn start(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        mut slots: SlotMap,
        faults: Faults,
        cfg: MachineCfg,
    ) -> Result<Run, GateError> {
        let mut card = Card::new(gpu, &slots)?;
        card.capture(gpu, pm)?;
        let source = Arc::new(Synth::new(&card.stacks, N_L, faults));
        let delay = cfg.params.delay;
        let machine = SwapMachine::new(
            gpu.context(),
            gpu.stream(),
            &mut slots,
            &card.view,
            source,
            cfg,
        );
        let (machine, err) = match machine {
            Ok(m) => (Some(m), None),
            Err(e) => (None, Some(e.to_string())),
        };
        Ok(Run {
            delay,
            values: Vec::new(),
            reports: Vec::new(),
            sets: Vec::new(),
            flips: Vec::new(),
            slot_moves: 0,
            pinned_kept: false,
            held_waited: None,
            copy_waited: None,
            err,
            machine,
            slots,
            card,
        })
    }

    /// A fresh stage-only arm at live delay `delay` with the pass deadline.
    fn plain(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        faults: Faults,
        delay: u64,
    ) -> Result<Run, GateError> {
        start(gpu, pm, seed_map(&[])?, faults, cfg(delay, DEADLINE))
    }

    fn clean(values: &[Value]) -> bool {
        values
            .iter()
            .all(|v| v.stale == 0 && v.double == 0 && v.miss == 0)
    }

    fn errs(values: &[Value]) -> (u32, u32, u32) {
        values.iter().fold((0, 0, 0), |(s, d, m), v| {
            (s + v.stale, d + v.double, m + v.miss)
        })
    }

    fn fnvs(values: &[Value]) -> Vec<u64> {
        values.iter().map(|v| v.fnv).collect()
    }

    fn show(e: &Option<String>) -> String {
        e.as_ref()
            .map_or_else(|| "none".to_string(), ToString::to_string)
    }

    /// Per card layer, the flips `run` made there.
    fn flips_per_layer(run: &Run) -> Vec<usize> {
        LAYERS
            .map(|l| {
                run.flips
                    .iter()
                    .filter(|(_, f)| f.layer + LAYERS.start == l)
                    .count()
            })
            .collect()
    }

    /// Flips on every layer with card slots and on no other.
    fn flips_everywhere(run: &Run) -> bool {
        flips_per_layer(run)
            .iter()
            .zip(N_L)
            .all(|(&n, cap)| (cap == 0) == (n == 0))
    }

    /// Whether any row of pass `pass` routes expert `id` at the rule's layer
    /// `layer`: the probe then reads its slot.
    fn routes(trace: &Trace, pass: usize, layer: usize, id: u32) -> bool {
        trace
            .passes
            .get(pass)
            .is_some_and(|(rows, _)| rows.iter().any(|row| row[layer].contains(&id)))
    }

    /// The first flip `run` made: its boundary, its layer in the map's
    /// numbering and the flip.
    fn first_flip(run: &Run) -> Result<(u64, usize, Flip), GateError> {
        let &(b, f) = run.flips.first().ok_or("gate_swap: the run made no flip")?;
        Ok((b, LAYERS.start + f.layer, f))
    }

    /// The static replay: per pass, the adaptive run's card sets placed by
    /// synchronous copies, each layer's set in slots by ascending id, and a
    /// fresh map from those rows.
    fn static_replay(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        sets: &[Vec<Vec<u32>>],
    ) -> Result<Vec<Value>, GateError> {
        let mut slots = seed_map(&[])?;
        let mut card = Card::new(gpu, &slots)?;
        card.capture(gpu, pm)?;
        let mut placed: Vec<Vec<u32>> = vec![Vec::new(); L];
        let mut values = Vec::with_capacity(sets.len());
        for (p, set) in sets.iter().enumerate() {
            let mut rows = vec![HOST; L * E];
            for (i, ids) in set.iter().enumerate() {
                for (s, &e) in ids.iter().enumerate() {
                    rows[i * E + e as usize] = s as u32;
                    if placed[i].get(s) != Some(&e) {
                        card.stacks.put(gpu, LAYERS.start + i, e, s)?;
                    }
                }
                placed[i].clone_from(ids);
            }
            slots = SlotMap::from_rows(LAYERS, E, rows)?;
            card.view
                .copy_from_host(gpu.stream(), &slots.stage_view())?;
            let (pass_rows, _) = &trace.passes[p];
            card.refresh(gpu, pass_rows)?;
            card.launch(gpu)?;
            let out = card.read(gpu)?;
            values.push(value(pass_rows, &out, &slots));
        }
        Ok(values)
    }

    /// The flips an independent rule makes over the trace at live delay
    /// `delay`, boundary by boundary: every row observed, each pass ended at
    /// its kept rows, each boundary after the first planned — the machine's
    /// seed (slots `0..n_l` less one spare), pinned counts and parameters.
    fn rule_replay(trace: &Trace, delay: u64) -> Result<Vec<(u64, Flip)>, GateError> {
        rule_replay_under(trace, params(delay))
    }

    /// [`rule_replay`] under `params`.
    fn rule_replay_under(trace: &Trace, params: SwapParams) -> Result<Vec<(u64, Flip)>, GateError> {
        let seeds: Vec<Vec<u32>> = N_L.iter().map(|&n| (0..n as u32).collect()).collect();
        let refs: Vec<&[u32]> = seeds.iter().map(Vec::as_slice).collect();
        let capacity: Vec<usize> = N_L.iter().map(|&n| n.saturating_sub(1)).collect();
        let pinned = cfg(params.delay, DEADLINE).pinned;
        let shape = Shape {
            experts: E,
            top_k: K,
            max_rows: MAX_ROWS,
        };
        let mut r = SwapRule::new_pinned(params, shape, &refs, &capacity, &pinned)?;
        let mut flips = Vec::new();
        for (p, (rows, kept)) in trace.passes.iter().enumerate() {
            let b = p as u64;
            if b > 0 {
                flips.extend(r.plan(b)?.iter().map(|&f| (b, f)));
            }
            for (row, ids) in rows.iter().enumerate() {
                for (i, layer_ids) in ids.iter().enumerate() {
                    r.observe(i, row, layer_ids)?;
                }
            }
            r.end_pass(KeptRows::prefix(*kept))?;
        }
        Ok(flips)
    }

    /// Per card layer, two experts off the seed for the tier: the one the
    /// trace's kept rows route most (the rule would admit it) and the one
    /// they route least; lower id first on a tie.
    fn tier_sets(trace: &Trace) -> Vec<Vec<u32>> {
        let mut counts = vec![[0u32; E]; L];
        for (rows, kept) in &trace.passes {
            for row in &rows[..*kept] {
                for (i, ids) in row.iter().enumerate() {
                    for &id in ids {
                        counts[i][id as usize] += 1;
                    }
                }
            }
        }
        (0..L)
            .map(|i| {
                if N_L[i] == 0 {
                    return Vec::new();
                }
                let off = N_L[i] as u32..E as u32;
                let hot = off
                    .clone()
                    .max_by_key(|&e| (counts[i][e as usize], std::cmp::Reverse(e)))
                    .expect("experts off the seed");
                let cold = off
                    .filter(|&e| e != hot)
                    .min_by_key(|&e| (counts[i][e as usize], e))
                    .expect("two experts off the seed");
                vec![hot, cold]
            })
            .collect()
    }

    // ------------------------------------------------------------ clauses

    fn c1(a: &Run, b: &Run, h: &Run) -> bool {
        let c1 = a.err.is_none()
            && b.err.is_none()
            && h.err.is_none()
            && a.values.len() == PASSES
            && fnvs(&a.values) == fnvs(&b.values)
            && fnvs(&a.values) == fnvs(&h.values)
            && a.flips == b.flips
            && a.flips == h.flips
            && flips_everywhere(a);
        println!(
            "c1 same history: {} passes, {} flips (per layer {:?}), landed {}; prompt twice \
             equal {} flips equal {}; held equal {} flips equal {}; errors {} / {} / {} {}",
            a.values.len(),
            a.flips.len(),
            flips_per_layer(a),
            a.slot_moves,
            fnvs(&a.values) == fnvs(&b.values),
            a.flips == b.flips,
            fnvs(&a.values) == fnvs(&h.values),
            a.flips == h.flips,
            show(&a.err),
            show(&b.err),
            show(&h.err),
            verdict(c1)
        );
        c1
    }

    fn c2(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let reference = static_replay(gpu, pm, trace, &a.sets)?;
        let first_diff = fnvs(&a.values)
            .iter()
            .zip(fnvs(&reference))
            .position(|(x, y)| *x != y);
        let c2 = reference.len() == a.values.len() && first_diff.is_none() && clean(&reference);
        println!(
            "c2 static replay (slots by ascending id, synchronous copies): {} passes, first \
             differing pass {first_diff:?}, reference errors (stale, double, miss) {:?} {}",
            reference.len(),
            errs(&reference),
            verdict(c2)
        );
        Ok(c2)
    }

    fn c3(a: &Run, h: &Run) -> bool {
        let late: usize = h.reports.iter().map(|r| r.late).sum();
        let c3 = h.err.is_none()
            && late > 0
            && late == h.slot_moves
            && clean(&h.values)
            && fnvs(&h.values) == fnvs(&a.values);
        println!(
            "c3 held copies (window closed all run): late landings {late} of {}, errors (stale, \
             double, miss) {:?}, values = the prompt run's {}, prompt run's late landings {} {}",
            h.slot_moves,
            errs(&h.values),
            fnvs(&h.values) == fnvs(&a.values),
            a.reports.iter().map(|r| r.late).sum::<usize>(),
            verdict(c3)
        );
        c3
    }

    /// c3 engine: the copy stream held by a host word from the boundary of
    /// the first flip whose admitted expert the pass it lands at routes, until
    /// after that pass's launch.
    fn c3_engine(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let Some(&(b0, f)) = a
            .flips
            .iter()
            .find(|(b, f)| routes(trace, (b + DELAY) as usize, f.layer, f.admit))
        else {
            println!("c3 engine waits: no flip whose admitted expert its landing pass routes FAIL");
            return Ok(false);
        };
        let l = LAYERS.start + f.layer;
        let flags = HostFlags::new(gpu.context(), 1)?;
        let (from, to) = (b0 as usize, (b0 + DELAY) as usize);
        let mut e = plain(gpu, pm, Faults::default(), DELAY)?;
        drive(
            gpu,
            &mut e,
            trace,
            0..PASSES,
            Copies::Prompt,
            Hold::Copies {
                flags: &flags,
                from,
                to,
            },
        )?;
        let pass = e.values.get(to).copied().unwrap_or_default();
        let ok = e.err.is_none()
            && e.held_waited == Some(true)
            && clean(&e.values)
            && fnvs(&e.values) == fnvs(&a.values);
        println!(
            "c3 engine waits: copy stream held from boundary {from} (layer {l} expert {} into the \
             card) to after pass {to}'s launch: engine stream still waiting {:?}; pass {to} \
             (stale, double, miss) ({}, {}, {}), run errors {:?}, values = the prompt run's {}; \
             error {} {}",
            f.admit,
            e.held_waited,
            pass.stale,
            pass.double,
            pass.miss,
            errs(&e.values),
            fnvs(&e.values) == fnvs(&a.values),
            show(&e.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// c3 boundary event: at live delay 2, the engine stream held through
    /// the pass before a boundary that lands a flip and issues one into the
    /// slot its victim frees, a pass that routes that victim.
    fn c3_event(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let mut q = plain(gpu, pm, Faults::default(), DELAY_EVEN)?;
        drive(gpu, &mut q, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let reuse = q.flips.iter().find_map(|&(b, f)| {
            let land = b + DELAY_EVEN;
            (routes(trace, (land - 1) as usize, f.layer, f.evict)
                && q.flips
                    .iter()
                    .any(|&(b2, g)| b2 == land && g.layer == f.layer))
            .then_some((land, f))
        });
        let Some((b, f)) = reuse else {
            println!(
                "c3 boundary event: no boundary at delay {DELAY_EVEN} lands a flip whose victim the \
                 pass before it routes and issues one in the same layer ({} flips) FAIL",
                q.flips.len()
            );
            return Ok(false);
        };
        let at = (b - 1) as usize;
        let flags = HostFlags::new(gpu.context(), 1)?;
        let mut v = plain(gpu, pm, Faults::default(), DELAY_EVEN)?;
        drive(
            gpu,
            &mut v,
            trace,
            0..PASSES,
            Copies::Prompt,
            Hold::Engine { flags: &flags, at },
        )?;
        let pass = v.values.get(at).copied().unwrap_or_default();
        let ok = q.err.is_none()
            && v.err.is_none()
            && v.held_waited == Some(true)
            && v.copy_waited == Some(true)
            && clean(&v.values)
            && fnvs(&v.values) == fnvs(&q.values);
        println!(
            "c3 boundary event: engine stream held through pass {at}, which reads layer {} victim \
             {}; boundary {b} frees its slot and issues into it; the copy stream still waiting \
             {:?}; held pass (stale, double, miss) ({}, {}, {}), run errors {:?}, values = the \
             unheld run's {}; errors {} / {} {}",
            LAYERS.start + f.layer,
            f.evict,
            v.copy_waited,
            pass.stale,
            pass.double,
            pass.miss,
            errs(&v.values),
            fnvs(&v.values) == fnvs(&q.values),
            show(&q.err),
            show(&v.err),
            verdict(ok)
        );
        Ok(ok)
    }

    fn c5(runs: &[&Run]) -> bool {
        let c5 = runs.iter().all(|r| clean(&r.values));
        let per: Vec<(u32, u32, u32)> = runs.iter().map(|r| errs(&r.values)).collect();
        println!(
            "c5 host map and card map agree every pass: errors (stale, double, miss) prompt, \
             prompt, held {per:?} {}",
            verdict(c5)
        );
        c5
    }

    fn c6(trace: &Trace, a: &Run) -> Result<bool, GateError> {
        let want = rule_replay(trace, DELAY)?;
        let first_diff = (0..want.len().max(a.flips.len()))
            .find(|&i| want.get(i) != a.flips.get(i))
            .map(|i| (want.get(i).copied(), a.flips.get(i).copied()));
        let c6 = !want.is_empty() && first_diff.is_none();
        println!(
            "c6 kept rows only: an independent rule over every row, ended at the kept rows, makes \
             {} flips, the machine {}; first difference (rule, machine) {first_diff:?} {}",
            want.len(),
            a.flips.len(),
            verdict(c6)
        );
        Ok(c6)
    }

    /// The kept-row clock over a two-row-pass history: with `every` 2 and
    /// every pass keeping 2 rows the machine plans at every boundary, so
    /// some flip is issued at an odd one — a pass clock at `every` 2 issues
    /// flips at even boundaries only — and its flips are an independent
    /// rule's over the same history, its values clean.
    fn clock(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let two = two_row_trace(trace, 40);
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        drive(
            gpu,
            &mut r,
            &two,
            0..two.passes.len(),
            Copies::Prompt,
            Hold::None,
        )?;
        let want = rule_replay(&two, DELAY)?;
        let first_diff = (0..want.len().max(r.flips.len()))
            .find(|&i| want.get(i) != r.flips.get(i))
            .map(|i| (want.get(i).copied(), r.flips.get(i).copied()));
        let odd = r.flips.iter().filter(|(b, _)| b % 2 == 1).count();
        let ok = r.err.is_none()
            && !want.is_empty()
            && first_diff.is_none()
            && odd > 0
            && clean(&r.values);
        println!(
            "clock kept rows: {} two-row passes, {} flips (an independent rule's {}), at odd \
             boundaries {odd} (a pass clock at every 2 issues none), errors (stale, double, miss) \
             {:?}, first difference (rule, machine) {first_diff:?} {}",
            two.passes.len(),
            r.flips.len(),
            want.len(),
            errs(&r.values),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The `eager` word of this gate's pinned count, and its parameters at
    /// this gate's live delay.
    fn eager_params() -> Result<(String, SwapParams), GateError> {
        let word = bloomery_levers::RuleSet::Eager.word(PINNED, 1);
        let (params, _) = Residency::parse(&word)?
            .params(DELAY)
            .ok_or("gate_swap: the eager word runs no machine")?;
        Ok((word, params))
    }

    /// The machine under the `eager` word's parameters, whose flips land a
    /// boundary after the one that makes them, prompt and with the staging
    /// window closed for the whole run.
    fn eager(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let (word, params) = eager_params()?;
        let mut runs = Vec::new();
        for copies in [Copies::Prompt, Copies::Held] {
            let cfg = MachineCfg {
                params,
                ..cfg(DELAY, DEADLINE)
            };
            let mut r = start(gpu, pm, seed_map(&[])?, Faults::default(), cfg)?;
            drive(gpu, &mut r, trace, 0..PASSES, copies, Hold::None)?;
            runs.push(r);
        }
        let cfg = MachineCfg {
            params,
            ..cfg(DELAY, DEADLINE)
        };
        let mut early = start(gpu, pm, seed_map(&[])?, Faults::default(), cfg)?;
        drive_ahead(gpu, &mut early, trace, 0..PASSES, Duration::ZERO)?;
        let (r, held) = (&runs[0], &runs[1]);
        let fixed = static_replay(gpu, pm, trace, &r.sets)?;
        let want = rule_replay_under(trace, params)?;
        let kept = rule_replay_under(
            trace,
            SwapParams {
                rows: CountRows::Kept,
                ..params
            },
        )?;
        let next = r.flips.iter().all(|(b, f)| f.live_at == b + 1);
        let same = [&held.values, &early.values, &fixed]
            .iter()
            .all(|v| fnvs(v) == fnvs(&r.values));
        let ruled = [r, held, &early].iter().all(|run| run.flips == want) && want != kept;
        let ok = r.err.is_none()
            && held.err.is_none()
            && early.err.is_none()
            && flips_everywhere(r)
            && next
            && same
            && ruled
            && clean(&r.values)
            && clean(&held.values)
            && clean(&early.values);
        println!(
            "eager: {word}: {} flips on every card layer {}, each live at the next boundary {next}, \
             an independent rule's {} ({} where only kept rows count) {ruled}; the values prompt, \
             held, ahead and placed by hand the same {same}, errors (stale, double, miss) {:?}, \
             {:?} and {:?}; run errors {}, {} and {} {}",
            r.flips.len(),
            flips_everywhere(r),
            want.len(),
            kept.len(),
            errs(&r.values),
            errs(&held.values),
            errs(&early.values),
            show(&r.err),
            show(&held.err),
            show(&early.err),
            verdict(ok)
        );
        Ok(ok)
    }

    fn pinned(a: &Run) -> bool {
        let pinned_victim = a
            .flips
            .iter()
            .filter(|(_, f)| (f.evict as usize) < PINNED)
            .count();
        let seed_victims = a
            .flips
            .iter()
            .filter(|(_, f)| (PINNED..N_L[f.layer]).contains(&(f.evict as usize)))
            .count();
        let pinned = pinned_victim == 0 && a.pinned_kept && seed_victims > 0;
        println!(
            "pinned: flips evicting a pinned seed expert {pinned_victim}, every pinned expert in its \
             load slot throughout {}, flips evicting an unpinned seed expert {seed_victims} {}",
            a.pinned_kept,
            verdict(pinned)
        );
        pinned
    }

    /// priority: the machine's copy stream runs behind the engine's. At one
    /// priority the card places a launched unpack grid's pending blocks before
    /// the engine's next launch, and the engine waits the unpack out.
    fn priority(gpu: &Gpu, a: &Run) -> Result<bool, GateError> {
        let m = a
            .machine
            .as_ref()
            .ok_or("priority: the arm has no machine")?;
        let engine = gpu.stream().priority()?;
        let copy = m.copy_stream().priority()?;
        let ok = copy > engine;
        println!(
            "priority: copy stream {copy}, engine stream {engine} (a larger value is a lower \
             priority) {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// c7: a fresh arm driven to the last boundary that made flips, so they
    /// are in flight, then reset, then the trace again from the seed.
    fn c7(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let &(b_last, _) = a.flips.last().ok_or("gate_swap: the run made no flip")?;
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..b_last as usize + 1,
            Copies::Prompt,
            Hold::None,
        )?;
        let driven = r.err.is_none();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let in_flight: Vec<Flip> = m.rule().in_flight().to_vec();
        let mut stay = 0u64;
        for f in &in_flight {
            if m.seed(LAYERS.start + f.layer)?.contains(&f.evict) {
                stay += 1;
            }
        }
        let reset = m.reset(gpu.stream(), &mut r.slots);
        let rep = match reset {
            Ok(rep) => rep,
            Err(e) => {
                println!("c7 reset after boundary {b_last}: {e} FAIL");
                return Ok(false);
            }
        };
        record::residency_reset(&rep).print();
        let mut sets_seed = true;
        let mut ledger_seed = true;
        for (i, l) in LAYERS.enumerate() {
            let mut seed = m.seed(l)?;
            let seed_len = seed.len();
            seed.sort_unstable();
            sets_seed &= card_sets(&r.slots)[i] == seed
                && m.rule()
                    .live(i)
                    .is_ok_and(|live| live.collect::<Vec<_>>() == seed);
            let row = m.ledger().row(l).unwrap_or(&[]);
            let live = row
                .iter()
                .filter(|s| matches!(s, SlotState::Live(_)))
                .count();
            let spare = row.iter().filter(|s| **s == SlotState::Spare).count();
            ledger_seed &= live == seed_len && spare == row.len() - live;
        }
        let want_dropped = (rep.copies as u64 + stay) * EXPERT_BYTES;
        r.values.clear();
        r.flips.clear();
        drive(gpu, &mut r, trace, 0..40, Copies::Prompt, Hold::None)?;
        let again = r.err.is_none() && fnvs(&r.values) == fnvs(&a.values[..40]);
        let c7 = driven
            && rep.diff == 0
            && rep.cancelled == in_flight.len()
            && rep.cancelled > 0
            && rep.copies > 0
            && rep.dropped_bytes == want_dropped
            && sets_seed
            && ledger_seed
            && again;
        println!(
            "c7 reset after boundary {b_last}: diff {} cancelled {} (in flight {}) copies {} \
             dropped_bytes {} (want {want_dropped}: copies and {stay} cancelled victims that stay); \
             card sets = the seed {sets_seed}, slot ledger = the seed's {ledger_seed}; 40 passes \
             after it = the fresh run's {again} {}",
            rep.diff,
            rep.cancelled,
            in_flight.len(),
            rep.copies,
            rep.dropped_bytes,
            verdict(c7)
        );
        Ok(c7)
    }

    /// reseed: a fresh arm driven to the last boundary that made flips, a
    /// refused order, the reseed, 40 passes, a reset.
    fn reseed(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let &(b_last, _) = a.flips.last().ok_or("gate_swap: the run made no flip")?;
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..b_last as usize + 1,
            Copies::Prompt,
            Hold::None,
        )?;
        let driven = r.err.is_none();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let desc: Vec<u32> = (0..E as u32).rev().collect();
        let mut want = Vec::with_capacity(L);
        for (i, l) in LAYERS.enumerate() {
            let pinned = m.rule().pinned(i).map_err(|e| e.to_string())?;
            let seed = m.seed(l)?;
            let mut set: Vec<u32> = seed[..pinned].to_vec();
            set.extend(
                desc.iter()
                    .filter(|id| !set.contains(id))
                    .take(seed.len() - pinned)
                    .collect::<Vec<_>>(),
            );
            set.sort_unstable();
            want.push(set);
        }
        let short = vec![&desc[..]; L - 1];
        let refused = m
            .reseed(gpu.stream(), &mut r.slots, &short)
            .err()
            .map(|e| e.to_string());
        let named = refused.as_deref().is_some_and(|e| {
            e.contains("SwapMachine::reseed") && e.contains("one order per layer")
        });
        let order = vec![&desc[..]; L];
        let rep = match m.reseed(gpu.stream(), &mut r.slots, &order) {
            Ok(rep) => rep,
            Err(e) => {
                println!("reseed after boundary {b_last}: {e} FAIL");
                return Ok(false);
            }
        };
        record::residency_reset(&rep).print();
        let at_want = |m: &SwapMachine, slots: &SlotMap| -> Result<bool, GateError> {
            let mut ok = card_sets(slots) == want;
            for (i, l) in LAYERS.enumerate() {
                let mut seed = m.seed(l)?;
                seed.sort_unstable();
                let live = m.rule().live(i).map_err(|e| e.to_string())?;
                let row = m.ledger().row(l).unwrap_or(&[]);
                let on = row
                    .iter()
                    .filter(|s| matches!(s, SlotState::Live(_)))
                    .count();
                let spare = row.iter().filter(|s| **s == SlotState::Spare).count();
                ok &= seed == want[i]
                    && live.collect::<Vec<_>>() == want[i]
                    && on == want[i].len()
                    && spare == row.len() - on;
            }
            Ok(ok)
        };
        let landed = rep.diff == 0 && rep.copies > 0 && at_want(m, &r.slots)?;
        r.values.clear();
        r.flips.clear();
        drive(gpu, &mut r, trace, 0..40, Copies::Prompt, Hold::None)?;
        let moved = !r.flips.is_empty();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let back = m.reset(gpu.stream(), &mut r.slots)?;
        let returned = back.diff == 0 && at_want(m, &r.slots)?;
        let ok = driven && named && landed && moved && returned;
        println!(
            "reseed after boundary {b_last}: an order short of a layer refused {refused:?} named \
             {named}; to descending ids diff {} copies {} at the pinned and the order's first \
             {landed}; 40 passes made flips {moved}; the reset after them diff {} back at the \
             reseed {returned} {}",
            rep.diff,
            rep.copies,
            back.diff,
            verdict(ok)
        );
        Ok(ok)
    }

    /// `run` on this thread under a watchdog: past [`QUEUE_BOUND`] the
    /// watchdog prints `fail` and, after [`QUEUE_GRACE`], ends the process —
    /// a host blocked inside the driver has nothing that returns it.
    fn watched<T>(fail: String, run: impl FnOnce() -> T) -> T {
        let (done, watched) = mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            if watched.recv_timeout(QUEUE_BOUND).is_err() {
                println!("{fail}");
                std::thread::sleep(QUEUE_GRACE);
                std::process::abort();
            }
        });
        let ran = run();
        let _ = done.send(());
        let _ = watchdog.join();
        ran
    }

    /// queue: an arm whose source adds `inflate` commands a part, driven to
    /// the last boundary that made flips, its window closed, then reset under
    /// a watchdog; `heavy` also asks for the tens of thousands of commands
    /// that overflow the stream's queue, `light` for more reset copies than
    /// flips kept in flight (the bound a reset without its flush would meet).
    fn queue(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
        inflate: usize,
    ) -> Result<bool, GateError> {
        let arm = if inflate == LIGHT { "light" } else { "heavy" };
        let &(b_last, _) = a.flips.last().ok_or("gate_swap: the run made no flip")?;
        let run = || -> Result<_, GateError> {
            let faults = Faults {
                inflate,
                ..Faults::default()
            };
            let mut r = plain(gpu, pm, faults, DELAY)?;
            drive(
                gpu,
                &mut r,
                trace,
                0..b_last as usize + 1,
                Copies::Prompt,
                Hold::None,
            )?;
            let driven = r.err.is_none();
            let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
            let window = m.window();
            window.store(0, Ordering::Release);
            let t0 = Instant::now();
            let reset = m.reset(gpu.stream(), &mut r.slots);
            let took = t0.elapsed();
            window.store(1, Ordering::Release);
            Ok((driven, reset, took))
        };
        let (driven, reset, took) = watched(
            format!(
                "queue ({arm}): the clause did not finish in {QUEUE_BOUND:?}: the host blocked \
                 enqueuing copies behind copies nothing stages FAIL"
            ),
            run,
        )?;
        let rep = match reset {
            Ok(rep) => rep,
            Err(e) => {
                println!("queue ({arm}) reset after boundary {b_last}: {e} FAIL");
                return Ok(false);
            }
        };
        let commands = rep.copies * PARTS * inflate;
        let enough = if inflate == LIGHT {
            rep.copies > LAYERS.len()
        } else {
            commands >= 10_000
        };
        let ok = driven && rep.diff == 0 && enough;
        println!(
            "queue ({arm}): a reset under a closed window, {} seed copies carrying {commands} copy \
             stream commands of their sources, returned in {:.1} ms, diff {}: {}",
            rep.copies,
            took.as_secs_f64() * 1e3,
            rep.diff,
            verdict(ok)
        );
        Ok(ok)
    }

    /// tier: a two-card map, each card layer's hottest and coldest expert off
    /// the seed on the tier.
    fn tier(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let tiers = tier_sets(trace);
        let mut t = start(
            gpu,
            pm,
            seed_map(&tiers)?,
            Faults::default(),
            cfg(DELAY, DEADLINE),
        )?;
        let built = t.err.is_none();
        drive(gpu, &mut t, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let touches = t
            .flips
            .iter()
            .filter(|(_, f)| tiers[f.layer].contains(&f.admit) || tiers[f.layer].contains(&f.evict))
            .count();
        let kept = LAYERS.enumerate().all(|(i, l)| {
            tiers[i].iter().enumerate().all(|(s, &e)| {
                t.slots.slot(l, e)
                    == Some(Slot::Tier {
                        tier: 0,
                        slot: s as u32,
                    })
            })
        });
        let bait = a
            .flips
            .iter()
            .any(|(_, f)| tiers[f.layer].first() == Some(&f.admit));
        let ok = built
            && t.err.is_none()
            && t.values.len() == PASSES
            && flips_everywhere(&t)
            && touches == 0
            && kept
            && bait
            && clean(&t.values);
        println!(
            "tier: tier experts {tiers:?}; {} flips (per layer {:?}), flips admitting or evicting a \
             tier expert {touches}, every tier entry unchanged {kept}, a tier expert the stage-only \
             run admits {bait}, errors (stale, double, miss) {:?}; error {} {}",
            t.flips.len(),
            flips_per_layer(&t),
            errs(&t.values),
            show(&t.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// staging failure: held copies, the first flip's expert fails to read.
    fn staging_failure(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (b0, l, f) = first_flip(a)?;
        let faults = Faults {
            fail_source: Some((l, f.admit)),
            ..Faults::default()
        };
        let mut g = plain(gpu, pm, faults, DELAY)?;
        drive(gpu, &mut g, trace, 0..PASSES, Copies::Held, Hold::None)?;
        let land = b0 + DELAY;
        let said = show(&g.err);
        let named = said.contains("staging failed for job")
            && said.contains(&format!("layer {l} expert {}", f.admit))
            && said.contains(&format!("found at boundary {land}"));
        let ok = named && g.values.len() == land as usize && clean(&g.values);
        println!(
            "staging failure: layer {l} expert {}'s source fails, its flip made at {b0} lands at \
             {land} under held copies: after {} passes \"{said}\" named {named}, errors (stale, \
             double, miss) {:?} {}",
            f.admit,
            g.values.len(),
            errs(&g.values),
            verdict(ok)
        );
        Ok(ok)
    }

    /// tally: the refusals of a note and of a kept row with a slot missing.
    fn tally_clause(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(gpu.stream(), &mut r.slots)?;
        let (rows, _) = &trace.passes[0];
        let mut t = m.tally();
        t.note(LAYERS.start, 0, 0, rows[0][0][0])?;
        let twice = t.note(LAYERS.start, 0, 0, rows[0][0][1]);
        let twice_named = twice
            .as_ref()
            .is_err_and(|e| e.to_string().contains("noted twice"));
        let shapes = [
            (LAYERS.end, 0, 0),
            (LAYERS.start - 1, 0, 0),
            (LAYERS.start, MAX_ROWS, 0),
            (LAYERS.start, 0, K),
        ];
        let outside = shapes
            .iter()
            .filter(|&&(l, row, k)| t.note(l, row, k, 0).is_err())
            .count();
        let mut t = m.tally();
        let skip = (LAYERS.start + 1, 2usize);
        for (i, ids) in rows[0].iter().enumerate() {
            for (k, &id) in ids.iter().enumerate() {
                if (LAYERS.start + i, k) != skip {
                    t.note(LAYERS.start + i, 0, k, id)?;
                }
            }
        }
        let missing = m.end_pass(&mut t, KeptRows::prefix(1));
        let missing_named = missing.as_ref().is_err_and(|e| {
            e.to_string()
                .contains(&format!("row 0 at layer {}: slots [2]", skip.0))
        });
        let unbroken = m.broken().is_none();
        t.note(skip.0, 0, skip.1, rows[0][1][2])?;
        let taken = m.end_pass(&mut t, KeptRows::prefix(1)).is_ok();
        let ok = twice_named && outside == shapes.len() && missing_named && unbroken && taken;
        println!(
            "tally: a slot noted twice {:?}; notes outside the shape refused {outside} of {}; a kept \
             row missing a slot {:?}; not broken {unbroken}; the full row then taken {taken} {}",
            twice.err().map(|e| e.to_string()),
            shapes.len(),
            missing.err().map(|e| e.to_string()),
            verdict(ok)
        );
        Ok(ok)
    }

    /// keep: the tier's own `keep_rows` refuses a count with no pass open —
    /// the write side of the boundary's kept-count refusal.
    fn keep_clause(gpu: &Gpu) -> Result<bool, GateError> {
        let stacks = Stacks::new(gpu)?;
        let source = Arc::new(Synth::new(&stacks, N_L, Faults::default()));
        let slots = seed_map(&[])?;
        let view = Arc::new(DeviceTensor::upload(
            gpu.stream(),
            &slots.stage_view(),
            L,
            E,
        )?);
        let boundary = Boundary::with_rows(
            gpu.context(),
            gpu.stream(),
            BoundaryShape {
                hidden: TIER_HIDDEN,
                n_used: K,
            },
            MAX_ROWS,
        )?;
        let mut tier = HostTier::new(boundary, slots, NoExperts, L)?;
        tier.start_swap(
            gpu.context(),
            gpu.stream(),
            view,
            source,
            cfg(DELAY, DEADLINE),
        )?;
        tier.swap_boundary(gpu.stream())?
            .ok_or("gate_swap: the tier's boundary")?;
        let kept_open = tier.keep_rows(KeptRows::prefix(1), PassKind::Step).is_ok();
        tier.swap_reset(gpu.stream())?
            .ok_or("gate_swap: the tier's reset")?;
        let no_pass = tier.swap().is_some_and(|m| !m.pass_open());
        let refused = tier
            .keep_rows(KeptRows::prefix(1), PassKind::Step)
            .err()
            .map(|e| e.to_string());
        let named = refused
            .as_deref()
            .is_some_and(|e| e.contains("no boundary opened the pass"));
        let after = tier.swap_boundary(gpu.stream()).is_ok();
        let ok = kept_open && no_pass && named && after;
        println!(
            "keep: a step kept on the pass the boundary opened {kept_open}; after the reset no \
             pass open {no_pass}, that keep {refused:?} named {named}, nothing stored (the next \
             boundary {after}) {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// broken: every stack destination of the first flip's layer fails, so
    /// its boundary fails after its first change.
    fn broken(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (b1, l, _) = first_flip(a)?;
        let faults = Faults {
            fail_dest: Some(l),
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        drive(gpu, &mut r, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let first = show(&r.err);
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let again = m
            .boundary(gpu.stream(), &mut r.slots)
            .err()
            .map(|e| e.to_string());
        let mut t = m.tally();
        let end = m
            .end_pass(&mut t, KeptRows::prefix(0))
            .err()
            .map(|e| e.to_string());
        let reset = m
            .reset(gpu.stream(), &mut r.slots)
            .err()
            .map(|e| e.to_string());
        let names = |s: &Option<String>| {
            s.as_ref()
                .is_some_and(|s| s.contains("broken") && s.contains(&format!("boundary {b1}")))
        };
        let ok = first.contains("Synth::dest")
            && r.values.len() == b1 as usize
            && m.broken().is_some()
            && names(&again)
            && names(&end)
            && names(&reset);
        println!(
            "broken: layer {l}'s stacks fail at the flip made at boundary {b1}: \"{first}\"; then \
             boundary {again:?}, end of pass {end:?}, reset {reset:?} {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// panic: the source panics on the first flip's expert.
    fn panic_clause(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (b0, l, f) = first_flip(a)?;
        let faults = Faults {
            panic_source: Some((l, f.admit)),
            ..Faults::default()
        };
        println!(
            "panic: the lane thread's panic message below is this clause's (layer {l} expert \
             {})",
            f.admit
        );
        let mut r = plain(gpu, pm, faults, DELAY)?;
        let t0 = Instant::now();
        drive(gpu, &mut r, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let took = t0.elapsed();
        let said = show(&r.err);
        let ok = said.contains("panicked")
            && said.contains(&format!("layer {l} expert {}", f.admit))
            && r.values.len() <= (b0 + DELAY) as usize
            && took < DEADLINE;
        println!(
            "panic: flip made at {b0}, lands at {}: after {} passes in {took:?} \"{said}\" {}",
            b0 + DELAY,
            r.values.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// fault code: a driver error the copy stream's query returns at a drop
    /// is a fault leak that carries the error's `CUresult`, and the
    /// `residency leak` record prints it — the driver's own text asks the
    /// context at print time, which a faulted context may not answer, so the
    /// code it already gave is the fact to keep. The drop's arm is
    /// `Leak::fault`, driven here with the code a sticky context fault
    /// carries; no card has to fault for the clause.
    fn fault_code() -> Result<bool, GateError> {
        const CODE: sys::cudaError_enum = sys::cudaError_enum_CUDA_ERROR_ILLEGAL_ADDRESS;
        let (ring, words) = (65536u64, 512u64);
        let leak = Leak::fault(
            &GpuError::Driver {
                op: None,
                source: DriverError(CODE),
            },
            ring,
            words,
        );
        let line = record::residency_leak(&leak).line();
        let ok = leak
            == Leak {
                reason: LeakReason::Fault,
                code: Some(CODE),
                ring_bytes: ring,
                words_bytes: words,
            }
            && line == format!("residency leak reason=fault code={CODE} ring={ring} words={words}");
        println!(
            "fault code: a query returning {CODE}: the leak's reason {:?} code {:?}, the record \
             \"{line}\" {}",
            leak.reason.word(),
            leak.code,
            verdict(ok)
        );
        Ok(ok)
    }

    /// stall: a victim that takes longer to prepare than the machine's
    /// deadline is a named error at the boundary it would land at, not a
    /// wait without end; and the machine, dropped with that preparation in
    /// flight, leaves no copy waiting on the card, and its lane threads, left
    /// to finish the preparation, are never the last owner of the shared
    /// state (one would free the ring's pinned pages and the source there,
    /// inside the driver beside the next clause). The clause ends only once
    /// those threads have. A copy nobody releases holds every later free on the
    /// card, so on that fail the gate ends here, by name.
    fn stall(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let faults = Faults {
            slow: vec![(2usize, 7u32)],
            ..Faults::default()
        };
        let dropped_on = Arc::clone(&faults.dropped_on);
        let threads = staging_threads()?;
        let leaks_before = leaks()?.len();
        let mut st = start(gpu, pm, seed_map(&[])?, faults, cfg(DELAY, STALL_DEADLINE))?;
        let t0 = Instant::now();
        drive(gpu, &mut st, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let took = t0.elapsed();
        let stall_said = show(&st.err);
        let m = st.machine.take().ok_or("gate_swap: no machine")?;
        let ev = gpu.context().new_event_with_flags(None)?;
        ev.record(m.copy_stream())?;
        let t1 = Instant::now();
        drop(m);
        let dropped = t1.elapsed();
        let t2 = Instant::now();
        let mut drained = ev.query()?;
        while !drained && t2.elapsed() < RELEASED {
            std::thread::sleep(Duration::from_micros(200));
            drained = ev.query()?;
        }
        let drain_took = t2.elapsed();
        let mut left = staging_threads()?;
        while left > threads && t1.elapsed() < JOINED {
            std::thread::sleep(Duration::from_millis(5));
            left = staging_threads()?;
        }
        let joined = left <= threads;
        let on = dropped_on
            .lock()
            .map_err(|_| "gate_swap: the drop cell")?
            .clone();
        let leaked: Vec<LeakReason> = leaks()?[leaks_before..].iter().map(|l| l.reason).collect();
        let stall = stall_said.contains("was not prepared for the host")
            && stall_said.contains("layer 2: the victim 7")
            && took < SLOW
            && drained
            && dropped < SLOW
            && joined
            && on.as_deref() != Some("swap-staging")
            && leaked == [LeakReason::Join];
        println!(
            "stall: a victim {SLOW:?} to prepare under a {STALL_DEADLINE:?} deadline: after {} passes \
             in {took:?} \"{stall_said}\"; dropped in {dropped:?}, the copy stream {}; its lane \
             threads {} {:?} after the drop, the source dropped on {on:?} (never swap-staging), \
             leaks reported {leaked:?} (want [Join]) {}",
            st.values.len(),
            if drained {
                format!("drained {drain_took:?} after it")
            } else {
                format!("still waiting {RELEASED:?} after it")
            },
            if joined { "ended" } else { "still running" },
            t1.elapsed(),
            verdict(stall)
        );
        if !drained {
            println!(
                "gate_swap: FAIL — a dropped machine left a copy waiting on the card; every later \
                 free on the card would wait on it, so the gate ends here"
            );
            std::process::exit(1);
        }
        Ok(stall)
    }

    /// Synchronizes the context when it drops, as the V4.1 body's ring
    /// shadows do — through the capture-safe owner, which a drop path calls
    /// because it must not panic.
    struct CtxSync(Arc<CudaContext>);

    impl Drop for CtxSync {
        fn drop(&mut self) {
            if let Err(e) = bloomery_gpu::capsync::ctx_sync_in_drop(&self.0, "gate_swap CtxSync") {
                println!("dropq: the context synchronize failed: {e}");
            }
        }
    }

    /// Host experts for the tier arm's `HostTier`: no service runs there, so
    /// one writes the zeros an empty list does.
    struct NoExperts;

    impl HostExperts for NoExperts {
        fn experts_into(
            &mut self,
            _layer: usize,
            _x: &Tensor2,
            _experts: &[(u32, f32)],
            out: &mut [f32],
            _columns: u64,
        ) -> Result<(), GpuError> {
            out.fill(0.0);
            Ok(())
        }
    }

    /// An owner that drops the context's synchronize before its machine, as
    /// `Body` declares `shadows` before `hybrid`: its drop stops the machine
    /// first, as `HostTier::stop_swap` does for `Body`, `GpuModel` and the
    /// host tier.
    struct Dropq {
        _sync: CtxSync,
        machine: Option<SwapMachine>,
    }

    impl Drop for Dropq {
        fn drop(&mut self) {
            drop(self.machine.take());
        }
    }

    /// dropq: `a`'s first flip boundary issued under a closed window, so its
    /// copies wait on staging words the lane will not raise until
    /// the flips are due; then the machine dropped inside a [`Dropq`] under
    /// the queue arm's watchdog ([`watched`]).
    fn dropq(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (b_first, _, _) = first_flip(a)?;
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..b_first as usize,
            Copies::Prompt,
            Hold::None,
        )?;
        let driven = r.err.is_none();
        let mut m = r.machine.take().ok_or("gate_swap: no machine")?;
        let window = m.window();
        window.store(0, Ordering::Release);
        let made = m.boundary(gpu.stream(), &mut r.slots)?.made;
        std::thread::sleep(HOLD_SETTLE);
        let waiting = m.copy_stream().query() == Ok(false);
        let leaks_before = leaks()?.len();
        let owner = Dropq {
            _sync: CtxSync(Arc::clone(gpu.context())),
            machine: Some(m),
        };
        let took = watched(
            format!(
                "dropq: the drop did not finish in {QUEUE_BOUND:?}: the context synchronized \
                 while a copy waited on a staging word the machine had not released FAIL"
            ),
            || {
                let t0 = Instant::now();
                drop(owner);
                t0.elapsed()
            },
        );
        let leaked = leaks()?.len() - leaks_before;
        let ok = driven && made > 0 && waiting && took < DEADLINE && leaked == 0;
        println!(
            "dropq: boundary {b_first} made {made} flips under a closed window, the copy stream \
             {} before the drop; the machine dropped before the context synchronize in {:.1} ms \
             (deadline {DEADLINE:?}), {leaked} leaks: {}",
            if waiting { "waiting" } else { "idle" },
            took.as_secs_f64() * 1e3,
            verdict(ok)
        );
        Ok(ok)
    }

    /// dropq (tier): the tier arm of the drop order — a real [`HostTier`]
    /// holding a machine with a copy queued behind a staging word, driven to
    /// the first flip boundary through the tier's own `keep_rows` and
    /// `swap_boundary`, then dropped as the engine drops a tier: its `Drop`
    /// stops the machine before any field frees, so the drop ends within the
    /// machine's deadline with no leak.
    fn dropq_tier(gpu: &Gpu, trace: &Trace, a: &Run) -> Result<bool, GateError> {
        let (b_first, _, _) = first_flip(a)?;
        // The stacks and the map outlive the tier, as the model's weights
        // and its map copy do; the tier is dropped inside the clause.
        let stacks = Stacks::new(gpu)?;
        let mut tier = tier_over(gpu, &stacks, Faults::default())?;
        let window = tier.swap().ok_or("gate_swap: the tier's machine")?.window();
        for (rows, kept) in &trace.passes[..b_first as usize] {
            tier.swap_boundary(gpu.stream())?
                .ok_or("gate_swap: the tier's boundary")?;
            note_rows(
                tier.swap_tally().ok_or("gate_swap: the tier's tally")?,
                rows,
            )?;
            tier.keep_rows(KeptRows::prefix(*kept), PassKind::Driver)?;
        }
        window.store(0, Ordering::Release);
        let made = tier
            .swap_boundary(gpu.stream())?
            .ok_or("gate_swap: the tier's boundary")?
            .1
            .made;
        std::thread::sleep(HOLD_SETTLE);
        let waiting = tier
            .swap()
            .is_some_and(|m| m.copy_stream().query() == Ok(false));
        let leaks_before = leaks()?.len();
        let took = watched(
            format!(
                "dropq (tier): the drop did not finish in {QUEUE_BOUND:?}: the tier freed its \
                 boundary while a copy waited on a staging word the machine had not released — \
                 production stop_swap's order FAIL"
            ),
            || {
                let t0 = Instant::now();
                drop(tier);
                t0.elapsed()
            },
        );
        let leaked = leaks()?.len() - leaks_before;
        let ok = made > 0 && waiting && took < DEADLINE && leaked == 0;
        println!(
            "dropq (tier): a HostTier whose boundary, map and passes drove {} flips (boundary \
             {b_first} made {made} under a closed window, the copy stream {} before the drop): the \
             tier dropped, its machine stopped first, in {:.1} ms (deadline {DEADLINE:?}), \
             {leaked} leaks: {}",
            a.flips.len(),
            if waiting { "waiting" } else { "idle" },
            took.as_secs_f64() * 1e3,
            verdict(ok)
        );
        Ok(ok)
    }

    /// dropq (free): a plain [`DeviceBuffer`] free with the same copy queued
    /// behind a staging word, timed on its own thread so the main thread can
    /// still drop the machine — the only thing that would end a block. The
    /// line names the outcome either way; it never fails the clause, for the
    /// stop-before-any-free order rests on what it measures.
    fn dropq_free(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (b_first, _, _) = first_flip(a)?;
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..b_first as usize,
            Copies::Prompt,
            Hold::None,
        )?;
        let driven = r.err.is_none();
        let mut machine = Some(r.machine.take().ok_or("gate_swap: no machine")?);
        let window = machine.as_ref().ok_or("gate_swap: no machine")?.window();
        window.store(0, Ordering::Release);
        let made = machine
            .as_mut()
            .ok_or("gate_swap: no machine")?
            .boundary(gpu.stream(), &mut r.slots)?
            .made;
        std::thread::sleep(HOLD_SETTLE);
        let waiting = machine
            .as_ref()
            .is_some_and(|m| m.copy_stream().query() == Ok(false));
        let leaks_before = leaks()?.len();
        // A small synchronous allocation, its zeroing done: a plain cuMemFree
        // in `DeviceBuffer`'s drop, the free the model's graphs and heads
        // make — of memory the queued copy never touches.
        let buf = DeviceBuffer::<u32>::zeroed(gpu.stream(), 1)?;
        gpu.stream().synchronize()?;
        let (freed, back) = mpsc::channel::<Duration>();
        let freeing = std::thread::spawn(move || {
            let t0 = Instant::now();
            drop(buf);
            let _ = freed.send(t0.elapsed());
        });
        let release = format!(
            "dropq (free): the machine's drop did not finish in {QUEUE_BOUND:?}: the stop that \
             releases every staging wait did not return FAIL"
        );
        let stop = |machine: &mut Option<SwapMachine>| {
            watched(release, || {
                let t0 = Instant::now();
                drop(machine.take());
                t0.elapsed()
            })
        };
        let (free_took, blocked, machine_ms) = match back.recv_timeout(FREE_LOOK) {
            Ok(took) => {
                let _ = freeing.join();
                let ms = stop(&mut machine).as_secs_f64() * 1e3;
                (Some(took), false, ms)
            }
            Err(_) => {
                // The free is still behind the queued copy: the machine's
                // drop releases the staging waits, the copy runs, and the
                // block ends — the free's own thread reports when.
                let ms = stop(&mut machine).as_secs_f64() * 1e3;
                let took = back.recv_timeout(QUEUE_BOUND).ok();
                if took.is_some() {
                    let _ = freeing.join();
                }
                (took, true, ms)
            }
        };
        let leaked = leaks()?.len() - leaks_before;
        let ok = driven && made > 0 && waiting && leaked == 0;
        let free = if !blocked {
            format!(
                "returned in {:.0} µs while the copy was queued",
                free_took.map_or(0.0, |d| d.as_secs_f64() * 1e6)
            )
        } else {
            format!(
                "blocked for at least {FREE_LOOK:?}, the machine's drop ({machine_ms:.1} ms) {} \
                 it",
                if free_took.is_some() {
                    format!(
                        "then ended it, the free returning in {:.0} µs",
                        free_took.map_or(0.0, |d| d.as_secs_f64() * 1e6)
                    )
                } else {
                    format!("did not end it within {QUEUE_BOUND:?}")
                }
            )
        };
        println!(
            "dropq (free): boundary {b_first} made {made} flips under a closed window, the copy \
             stream {} before it; a plain free of an unrelated buffer {free}; the machine's own \
             drop took {machine_ms:.1} ms, {leaked} leaks: {}",
            if waiting { "waiting" } else { "idle" },
            verdict(ok)
        );
        Ok(ok)
    }

    // ------------------------------------------------------------- calls

    /// The trace passes a call arm runs before its call, and the call's
    /// steps: each a pick of every layer from the step's ids, then a probe.
    const CALL_BEFORE: usize = 40;
    const CALL_STEPS: Range<usize> = 40..48;
    /// Passes a call arm runs after its call.
    const CALL_AFTER: Range<usize> = 48..68;

    /// What a call arm saw: per step its value and its card sets after the
    /// step's picks, the picks, whether the held engine stream was still
    /// waiting when the arm looked, the call's report and its error.
    #[derive(Default)]
    struct CallSeen {
        values: Vec<Value>,
        sets: Vec<Vec<Vec<u32>>>,
        picks: Vec<CallPick>,
        start: Vec<Vec<u32>>,
        /// Every expert's place in the host map just before the call's end,
        /// or, for a call whose walk returned, just before the first return.
        before_end: Vec<Vec<Option<Slot>>>,
        held_waited: Option<bool>,
        /// A walk's engine hold ([`Walk::hold`]): whether the copy stream was
        /// still waiting when the arm looked, before the release.
        copy_waited: Option<bool>,
        /// Right after a walk's end (under [`Walk::copy_hold`], a settle
        /// after it): whether the engine stream and the copy stream were
        /// still busy (the end's last copies running or held, the engine
        /// stream waiting for them).
        end_waited: Option<(bool, bool)>,
        /// Under [`Walk::copy_hold`]: the return copies left to the end.
        end_left: Option<usize>,
        /// The refusal of a pick of a layer the walk returned early.
        refused: Option<String>,
        report: Option<CallReport>,
        err: Option<String>,
    }

    /// One call on `run`'s machine over `steps`, in the prefill's order: a
    /// boundary opens the call's pass; per step the ids refreshed, each
    /// layer's pick from the step's counts (at most `cap` wanted, floor 1),
    /// the engine stream's wait for each layer's landed event, the probe, a
    /// bounded drain and the readback, then each layer's reader; the call
    /// ends `kept` or not, and its pass with no row kept. `hold` holds the
    /// copy stream from before the first step's picks until after its
    /// probe's launch.
    fn call(
        gpu: &Gpu,
        run: &mut Run,
        steps: &[(Vec<[[u32; K]; L]>, usize)],
        cap: usize,
        kept: bool,
        hold: Option<&HostFlags>,
    ) -> Result<CallSeen, GateError> {
        let r = call_held(gpu, run, steps, cap, kept, hold);
        if let Some(flags) = hold {
            flags.raise(0)?;
        }
        r
    }

    /// [`call`]'s steps; `call` raises the hold's flag after.
    fn call_held(
        gpu: &Gpu,
        run: &mut Run,
        steps: &[(Vec<[[u32; K]; L]>, usize)],
        cap: usize,
        kept: bool,
        hold: Option<&HostFlags>,
    ) -> Result<CallSeen, GateError> {
        let stream = gpu.stream();
        let mut seen = CallSeen {
            start: card_sets(&run.slots),
            ..CallSeen::default()
        };
        let m = run.machine.as_mut().ok_or("gate_swap: no machine")?;
        let fail = |seen: &mut CallSeen, e: String| seen.err = Some(e);
        if let Err(e) = m.boundary(stream, &mut run.slots) {
            fail(&mut seen, format!("the call's boundary: {e}"));
            return Ok(seen);
        }
        m.begin_call(stream, CallCfg { floor: 1 })?;
        for (step, (rows, _)) in steps.iter().enumerate() {
            run.card.refresh(gpu, rows)?;
            if step == 0
                && let Some(flags) = hold
            {
                flags.clear(0)?;
                flags.enqueue_wait(m.copy_stream(), 0)?;
            }
            for (i, l) in LAYERS.enumerate() {
                let mut counts = vec![0u32; E];
                for row in rows {
                    for &id in &row[i] {
                        counts[id as usize] += 1;
                    }
                }
                match m.call_pick(stream, &mut run.slots, l, &counts, (cap, Victims::Resident)) {
                    Ok(p) => seen.picks.push(p),
                    Err(e) => {
                        fail(&mut seen, format!("step {step} layer {l}: {e}"));
                        return Ok(seen);
                    }
                }
            }
            for l in LAYERS {
                stream.wait(m.call_landed(l)?)?;
            }
            run.card.launch(gpu)?;
            if step == 0
                && let Some(flags) = hold
            {
                std::thread::sleep(HOLD_SETTLE);
                seen.held_waited = Some(stream.query() == Ok(false));
                flags.raise(0)?;
            }
            if let Err(e) = drain(gpu) {
                fail(&mut seen, format!("step {step}: {e}"));
                return Ok(seen);
            }
            let out = run.card.read(gpu)?;
            seen.values.push(value(rows, &out, &run.slots));
            seen.sets.push(card_sets(&run.slots));
            for l in LAYERS {
                m.call_reader(l, stream)?;
            }
        }
        seen.before_end = places(&run.slots);
        match m.end_call(stream, &mut run.slots, kept) {
            Ok(rep) => seen.report = Some(rep),
            Err(e) => {
                fail(&mut seen, format!("end_call: {e}"));
                return Ok(seen);
            }
        }
        let mut tally = m.tally();
        m.end_pass(&mut tally, KeptRows::prefix(0))?;
        Ok(seen)
    }

    /// A call arm: every expert host-resident (the churn pool is in the
    /// host set), `CALL_BEFORE` passes of the trace, then its call.
    fn call_arm(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        faults: Faults,
        cap: usize,
        kept: bool,
        hold: Option<&HostFlags>,
    ) -> Result<(Run, CallSeen), GateError> {
        let faults = Faults {
            all_resident: true,
            ..faults
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..CALL_BEFORE,
            Copies::Prompt,
            Hold::None,
        )?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: the call arm before its call: {e}").into());
        }
        let steps = &trace.passes[CALL_STEPS];
        let seen = call(gpu, &mut r, steps, cap, kept, hold)?;
        Ok((r, seen))
    }

    /// s1 scripted and s3 host map: a kept call's steps, pick by pick,
    /// equal a static replay of the card sets they left (synchronous copies,
    /// other slot numbers, a fresh map), with no stale sum and no id served
    /// twice or not at all — the host map moves at the pick, never a layer
    /// later — and every pick lands before the passes after the call, which
    /// run clean; a call not kept returns every layer to its start set, and
    /// the passes after it run clean too (its mutants: the host map admits
    /// each expert into another pair's slot; the host map moves at the
    /// layer's reader).
    fn s1_s3(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let (mut r, seen) = call_arm(gpu, pm, trace, Faults::default(), usize::MAX, true, None)?;
        let sub = Trace {
            passes: trace.passes[CALL_STEPS].to_vec(),
        };
        let replay = static_replay(gpu, pm, &sub, &seen.sets)?;
        let admitted: usize = seen.picks.iter().map(|p| p.admitted).sum();
        let landed = LAYERS.clone().all(|l| {
            r.machine
                .as_ref()
                .and_then(|m| m.ledger().landing(l))
                .is_none()
        });
        let before_after = r.values.len();
        drive(gpu, &mut r, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let after = r.values[before_after..].to_vec();
        let s1 = seen.err.is_none()
            && r.err.is_none()
            && admitted > 0
            && seen.values.len() == CALL_STEPS.len()
            && fnvs(&seen.values) == fnvs(&replay)
            && clean(&replay)
            && landed
            && clean(&after);
        let s3 = seen.err.is_none() && clean(&seen.values);
        let (mut n, restored) =
            call_arm(gpu, pm, trace, Faults::default(), usize::MAX, false, None)?;
        let back = n.err.is_none()
            && restored.err.is_none()
            && card_sets(&n.slots) == restored.start
            && restored
                .report
                .is_some_and(|rep| !rep.kept && rep.restored > 0);
        let before_n = n.values.len();
        drive(gpu, &mut n, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let back = back && n.err.is_none() && clean(&n.values[before_n..]);
        if let Some(rep) = seen.report {
            record::call_report(&rep).print();
        }
        println!(
            "s1 scripted: a kept call of {} steps, {admitted} experts admitted: step values = the \
             static replay's {}, replay clean {}, every pick landed by the end {landed}, {} passes \
             after it (stale, double, miss) {:?}; not kept: every layer back at its start set, then \
             clean {back}; errors {} / {} / {} {}",
            CALL_STEPS.len(),
            fnvs(&seen.values) == fnvs(&replay),
            clean(&replay),
            after.len(),
            errs(&after),
            show(&seen.err),
            show(&r.err),
            show(&restored.err),
            verdict(s1 && back)
        );
        println!(
            "s3 host map at the pick: the call's steps (stale, double, miss) {:?} {}",
            errs(&seen.values),
            verdict(s3)
        );
        Ok(s1 && back && s3)
    }

    /// s2 landing wait: the copy stream held from before a call's first
    /// picks (two wanted a layer) until after the first step's probe launch:
    /// the engine stream is still waiting on the layers' landed events when
    /// the arm looks, and after the release the probe reads no stale sum
    /// (its mutant: the landed event recorded before the pick's copies).
    fn s2(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        let flags = HostFlags::new(gpu.context(), 1)?;
        // Two wanted a layer: the first step's jobs stay under the machine's
        // backlog bound while the copy stream holds the ring.
        let (r, seen) = call_arm(gpu, pm, trace, Faults::default(), 2, true, Some(&flags))?;
        let first = seen.values.first().copied().unwrap_or_default();
        let admitted = seen.picks.iter().take(L).map(|p| p.admitted).sum::<usize>();
        let ok = seen.err.is_none()
            && r.err.is_none()
            && admitted > 0
            && seen.held_waited == Some(true)
            && clean(&seen.values);
        println!(
            "s2 landing wait: copy stream held over the first step's picks ({admitted} admitted): \
             engine stream still waiting {:?}; first step (stale, double, miss) ({}, {}, {}), all \
             steps {:?}; error {} {}",
            seen.held_waited,
            first.stale,
            first.double,
            first.miss,
            errs(&seen.values),
            show(&seen.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// s4 victim refusal: a pool resident the source cannot serve from
    /// resident pages is refused by name at the pick that would evict it,
    /// with the machine unbroken and the host map unmoved (its mutant: the
    /// victims not checked).
    fn s4(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        // Layer 2's pool residents; its spare's expert (the last seed slot)
        // must be resident for the machine to start. No pass before the
        // call: a flip would refuse the same victims at its boundary.
        let stuck: Vec<(usize, u32)> = (PINNED as u32..(N_L[0] - 1) as u32)
            .map(|e| (2, e))
            .collect();
        let faults = Faults {
            stuck,
            all_resident: true,
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: s4's machine: {e}").into());
        }
        let before = r.slots.clone();
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let (rows, _) = &trace.passes[CALL_STEPS.start];
        let mut counts = vec![0u32; E];
        for row in rows {
            for &id in &row[0] {
                counts[id as usize] += 1;
            }
        }
        let said = match m.call_pick(
            stream,
            &mut r.slots,
            LAYERS.start,
            &counts,
            (usize::MAX, Victims::Resident),
        ) {
            Ok(p) => format!("picked, {} admitted", p.admitted),
            Err(e) => e.to_string(),
        };
        let named = said.contains("is not host-resident") && said.contains("layer 2 expert");
        let unbroken = m.broken().is_none();
        let unmoved = r.slots == before;
        let ended = m.end_call(stream, &mut r.slots, true).is_ok();
        let s4 = named && unbroken && unmoved && ended;
        println!(
            "s4 victim refusal: \"{said}\" named {named}, machine unbroken {unbroken}, host map \
             unmoved {unmoved}, the call ends {ended} {}",
            verdict(s4)
        );
        Ok(s4)
    }

    /// s5 floor: a call whose floor is raised between two picks admits no
    /// expert whose count is under the new floor, and a floor set with no
    /// call open is refused by name (its mutant: the pick reads the floor
    /// the call began with, not the one set since). `set_call_floor` refuses
    /// no floor value itself — 0 is a floor every count passes.
    fn s5(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        // Counts built for the clause, not the trace's: the contract is the
        // floor against the ranking, and the ranking needs counts the trace
        // need not give. Layer 2's pool at the call's start is the seed's
        // experts 4..=10 (the pinned 0..=3 never a victim, the spare's
        // expert 11 off the card).
        const HOT: u32 = 20;
        const WARM: u32 = 21;
        const UNDER: u32 = 22;
        const OVER: u32 = 23;
        const FLOOR2: u32 = 2;
        let faults = Faults {
            all_resident: true,
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: s5's machine: {e}").into());
        }
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        let refused = match m.set_call_floor(0) {
            Ok(()) => "set".to_string(),
            Err(e) => e.to_string(),
        };
        let refused_named = refused.contains("SwapMachine::set_call_floor")
            && refused.contains("a prompt call open");
        m.begin_call(stream, CallCfg { floor: 1 })?;
        // The first pick at floor 1: two off-seed experts over zero-count
        // victims, counts 10 and 1.
        let mut c1 = vec![0u32; E];
        c1[HOT as usize] = 10;
        c1[WARM as usize] = 1;
        let first = m.call_pick(
            stream,
            &mut r.slots,
            LAYERS.start,
            &c1,
            (usize::MAX, Victims::Resident),
        )?;
        for l in LAYERS {
            m.call_reader(l, stream)?;
        }
        let between = card_sets(&r.slots);
        m.set_call_floor(FLOOR2)?;
        // The second pick at floor 2: of its off-card counts, 5 passes the
        // floor and 1 does not.
        let mut c2 = vec![0u32; E];
        c2[UNDER as usize] = 1;
        c2[OVER as usize] = 5;
        let second = m.call_pick(
            stream,
            &mut r.slots,
            LAYERS.start,
            &c2,
            (usize::MAX, Victims::Resident),
        )?;
        let after = card_sets(&r.slots);
        let gained: Vec<u32> = after[0]
            .iter()
            .filter(|id| !between[0].contains(id))
            .copied()
            .collect();
        let under: Vec<u32> = gained
            .iter()
            .filter(|&&id| c2[id as usize] < FLOOR2)
            .copied()
            .collect();
        let ended = m.end_call(stream, &mut r.slots, true).is_ok();
        let ok = refused_named
            && first.admitted == 2
            && second.admitted == 1
            && gained == [OVER]
            && under.is_empty()
            && ended;
        println!(
            "s5 floor: floor 1 then {FLOOR2}: the first pick admitted {} experts, the second \
             admitted {} (gained {gained:?}, of them under the floor {under:?}); set_call_floor(0) \
             with no call open \"{refused}\" named {refused_named}, the call ends {ended} {}",
            first.admitted,
            second.admitted,
            verdict(ok)
        );
        Ok(ok)
    }

    /// The `u32` words at device address `ptr`, `n` of them, read on `stream`.
    fn words(stream: &CudaStream, ptr: sys::CUdeviceptr, n: usize) -> Result<Vec<u32>, GateError> {
        let buf = DeviceBuffer::<u32>::zeroed(stream, n)?;
        // SAFETY: `ptr` is a landing row of `n` words, alive while the
        // machine lives; `buf` holds `n` words; the copy is drained below.
        let rc = unsafe {
            sys::cuMemcpyDtoDAsync_v2(buf.cu_deviceptr(), ptr, 4 * n, stream.cu_stream())
        };
        if rc != sys::cudaError_enum_CUDA_SUCCESS {
            return Err(format!("cuMemcpyDtoDAsync rc {rc}").into());
        }
        Ok(buf.to_host_vec(stream)?)
    }

    /// Layer `l`'s stack's snapshot buffers, one a part, not yet filled.
    fn snap_alloc(stream: &CudaStream, l: usize) -> Result<Vec<DeviceBuffer<u32>>, GateError> {
        PART_BYTES
            .iter()
            .map(|&b| {
                Ok(DeviceBuffer::<u32>::zeroed(
                    stream,
                    N_L[li(l)].max(1) * b / 4,
                )?)
            })
            .collect()
    }

    /// Layer `l`'s stack copied into `snap` on `stream`, behind whatever the
    /// stream has waited for.
    fn snap_fill(
        stream: &CudaStream,
        stacks: &Stacks,
        l: usize,
        snap: &mut [DeviceBuffer<u32>],
    ) -> Result<(), GateError> {
        for (s, buf) in snap.iter_mut().zip(&stacks.bufs[li(l)]) {
            s.copy_from_device_raw(buf, stream)?;
        }
        Ok(())
    }

    /// Whether slot `slot` of layer `l`'s snapshot holds expert `e`'s bytes.
    fn slot_holds(
        stream: &CudaStream,
        snap: &[DeviceBuffer<u32>],
        l: usize,
        slot: u32,
        e: u32,
    ) -> Result<bool, GateError> {
        for (p, buf) in snap.iter().enumerate() {
            let w = PART_BYTES[p] / 4;
            let got = buf.to_host_vec(stream)?;
            let at = slot as usize * w;
            if !(0..w).all(|i| got[at + i] == word(l, e, p, i)) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// s6 landing batches: one pick of six admits splits into landing
    /// batches of a third (two admits) in ascending slot order. The live
    /// batch has no event and the layer's places with every victim and every
    /// admit `HOST`; each landing batch has an event and its own admits at
    /// their slots alone, every other expert `HOST`. With the lane held at
    /// the later batches' jobs, the engine stream waiting for the first
    /// batch's event alone finishes with the first batch's slots holding
    /// their admits' bytes and the later batches' slots not, and after the
    /// release the call's landed event leaves every admitted slot holding
    /// its admit's bytes (its mutants: every batch's event recorded after
    /// the last copy; each batch's first admit in the previous batch's row).
    fn s6(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        // Counts built for the clause, as s5's: layer 2's pool at the call's
        // start is the seed's experts 4..=10, so six off-card experts take
        // six of its seven slots.
        const WANT: [u32; 6] = [20, 21, 22, 23, 24, 25];
        let layer = LAYERS.start;
        let hold = Arc::new(SourceHold::default());
        let faults = Faults {
            all_resident: true,
            hold: Some(Arc::clone(&hold)),
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: s6's machine: {e}").into());
        }
        // Every path out opens the hold, before the machine drops.
        let _guard = HoldGuard(Arc::clone(&hold));
        let stream = gpu.stream();
        let per = land_batch_size(WANT.len());
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let before: Vec<Slot> = (0..E as u32)
            .map(|e| r.slots.slot(layer, e).unwrap_or(Slot::Host))
            .collect();
        let mut counts = vec![0u32; E];
        for (k, &e) in WANT.iter().enumerate() {
            counts[e as usize] = 10 - k as u32;
        }
        // The rule admits the hottest first, each into the coldest pool
        // resident's slot by id (`SwapRule::call_pick`), so the jobs go out
        // in `WANT`'s order (held below): the hold names the jobs past the
        // first batch by their experts.
        hold.arm_ids(&WANT[per..]);
        let pick = m.call_pick(
            stream,
            &mut r.slots,
            layer,
            &counts,
            (usize::MAX, Victims::Resident),
        )?;
        let after: Vec<Slot> = (0..E as u32)
            .map(|e| r.slots.slot(layer, e).unwrap_or(Slot::Host))
            .collect();

        // The expected rows, from the host map before and after the pick.
        let card = |s: Slot| match s {
            Slot::Card(c) => Some(c),
            _ => None,
        };
        let mut admits: Vec<(u32, u32)> = (0..E as u32)
            .filter(|&e| card(before[e as usize]).is_none())
            .filter_map(|e| card(after[e as usize]).map(|s| (s, e)))
            .collect();
        admits.sort_unstable();
        let live_want: Vec<u32> = (0..E)
            .map(|e| match (card(before[e]), card(after[e])) {
                (Some(b), Some(_)) => b,
                _ => HOST,
            })
            .collect();
        let chunks: Vec<&[(u32, u32)]> = admits.chunks(per).collect();
        let shape_ok = pick.admitted == WANT.len()
            && admits.len() == WANT.len()
            && admits.iter().map(|&(_, e)| e).eq(WANT)
            && pick.land.len() == 1 + chunks.len()
            && chunks.len() == 3;
        // The boundary: the engine stream waits for the first landing
        // batch's event alone; the lane holds every later batch's jobs.
        let mut first_ok = false;
        let mut later_ok = false;
        let mut waited = false;
        // Freed only after the hold opens: a free waits for the copy stream.
        let mut first_snap = None;
        if shape_ok && let Some(ev) = pick.land[1].event.as_deref() {
            let mut snap = snap_alloc(stream, layer)?;
            stream.wait(ev)?;
            snap_fill(stream, &r.card.stacks, layer, &mut snap)?;
            std::thread::sleep(HOLD_SETTLE);
            waited = stream.query() == Ok(false);
            if !waited {
                first_ok = true;
                later_ok = true;
                for (k, &(s, e)) in admits.iter().enumerate() {
                    let holds = slot_holds(stream, &snap, layer, s, e)?;
                    if k < per {
                        first_ok &= holds;
                    } else {
                        later_ok &= !holds;
                    }
                }
            }
            first_snap = Some(snap);
        }
        let held = hold.taken();
        hold.release();
        drop(first_snap);
        // The rows after the release: a read's buffer is freed behind the copy
        // stream.
        let mut rows_ok = shape_ok && pick.land[0].event.is_none();
        let mut rows_seen = Vec::new();
        for (b, lb) in pick.land.iter().enumerate() {
            let row = words(stream, lb.map, E)?;
            if b > 0 && shape_ok {
                let mut want = vec![HOST; E];
                for &(s, e) in chunks[b - 1] {
                    want[e as usize] = s;
                }
                rows_ok &= lb.event.is_some() && row == want;
            } else if b == 0 {
                rows_ok &= row == live_want;
            }
            rows_seen.push(
                row.iter()
                    .enumerate()
                    .filter(|&(_, &w)| w != HOST)
                    .map(|(e, &w)| (e, w))
                    .collect::<Vec<_>>(),
            );
        }
        // Every batch's event, through the call's landed event.
        stream.wait(m.call_landed(layer)?)?;
        let mut snap = snap_alloc(stream, layer)?;
        snap_fill(stream, &r.card.stacks, layer, &mut snap)?;
        let mut all_ok = shape_ok;
        for &(s, e) in &admits {
            all_ok &= slot_holds(stream, &snap, layer, s, e)?;
        }
        for l in LAYERS {
            m.call_reader(l, stream)?;
        }
        let ended = m.end_call(stream, &mut r.slots, true).is_ok();
        let boundary_ok = first_ok && later_ok && !waited && held >= per;
        let ok = rows_ok && boundary_ok && all_ok && hold.taken() == WANT.len() && ended;
        println!(
            "s6 landing batches: {} admits (slots {:?}) in {} landing batches of {per}: rows {} \
             (live {:?}, batches {:?}); first batch's event alone with the lane held from job \
             {per}: engine stream still waiting {waited}, first batch's slots landed {first_ok}, \
             later batches' slots uncopied {later_ok}, jobs taken {held}; every batch's event: all \
             slots landed {all_ok}, jobs taken {}, call ends {ended} {}",
            pick.admitted,
            admits.iter().map(|&(s, _)| s).collect::<Vec<_>>(),
            pick.land.len().saturating_sub(1),
            rows_ok,
            rows_seen.first(),
            rows_seen.get(1..),
            hold.taken(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// s8 backlog: the call's backlog bound sets where a pick's wait for the
    /// lane returns. The lane is held at every job, so no job is ever served:
    /// a pick issues job `k` when `k` is under the bound, and blocks at the
    /// first that is not. A pick of three admits under a bound of three
    /// issues all three and returns, each job taken to the source by a lane
    /// thread of its own up to the lane's threads; under a bound of
    /// two it is refused by name at the third job within the deadline, the
    /// message naming the bound, and the machine, broken by an error after the
    /// first job, is dropped behind the released hold. A bound of no jobs and a
    /// bound set with no call open are each refused by name. Its mutants: the
    /// setter's value never stored (the pick waits on the machine's own bound,
    /// which three jobs never reach), the wait one job loose (the bound's
    /// third-job refusal does not come).
    fn s8(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        const WANT: [u32; 3] = [20, 21, 22];
        let layer = LAYERS.start;
        let stream = gpu.stream();
        let mut counts = vec![0u32; E];
        for (k, &e) in WANT.iter().enumerate() {
            counts[e as usize] = 10 - k as u32;
        }
        // Arm one: a bound of three, three admits.
        let hold = Arc::new(SourceHold::default());
        let faults = Faults {
            all_resident: true,
            hold: Some(Arc::clone(&hold)),
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: s8's machine: {e}").into());
        }
        let _guard = HoldGuard(Arc::clone(&hold));
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        let no_call = m.set_call_backlog(3).err().map(|e| e.to_string());
        let no_call_named = no_call.as_deref().is_some_and(|e| {
            e.contains("SwapMachine::set_call_backlog") && e.contains("a prompt call open")
        });
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let zero = m.set_call_backlog(0).err().map(|e| e.to_string());
        let zero_named = zero.as_deref().is_some_and(|e| {
            e.contains("SwapMachine::set_call_backlog") && e.contains("at least one job")
        });
        m.set_call_backlog(3)?;
        hold.arm(0);
        let t0 = Instant::now();
        let fits = m.call_pick(
            stream,
            &mut r.slots,
            layer,
            &counts,
            (usize::MAX, Victims::Resident),
        );
        let fit_took = t0.elapsed();
        std::thread::sleep(HOLD_SETTLE);
        let held_at = hold.taken();
        hold.release();
        let fit_ok = fits.as_ref().is_ok_and(|p| p.admitted == WANT.len())
            && fit_took < STALL_DEADLINE
            && held_at == WANT.len().min(LANE_THREADS);
        for l in LAYERS {
            m.call_reader(l, stream)?;
        }
        let ended = m.end_call(stream, &mut r.slots, true).is_ok();
        drop(r);
        drop(_guard);

        // Arm two: a bound of two, three admits, a short deadline.
        let hold = Arc::new(SourceHold::default());
        let faults = Faults {
            all_resident: true,
            hold: Some(Arc::clone(&hold)),
            ..Faults::default()
        };
        let mut r = start(gpu, pm, seed_map(&[])?, faults, cfg(DELAY, STALL_DEADLINE))?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: s8's second machine: {e}").into());
        }
        let _guard = HoldGuard(Arc::clone(&hold));
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        m.set_call_backlog(2)?;
        hold.arm(0);
        let t0 = Instant::now();
        let refused = m
            .call_pick(
                stream,
                &mut r.slots,
                layer,
                &counts,
                (usize::MAX, Victims::Resident),
            )
            .err()
            .map(|e| e.to_string());
        let refused_took = t0.elapsed();
        hold.release();
        let refused_named = refused.as_deref().is_some_and(|e| {
            e.contains("SwapMachine::call_pick") && e.contains("the call's last 2 in")
        });
        let blocked_ok = refused_named && refused_took >= STALL_DEADLINE;
        let ok = no_call_named && zero_named && fit_ok && ended && blocked_ok;
        println!(
            "s8 backlog: set_call_backlog with no call open \"{}\" named {no_call_named}, of no jobs \
             \"{}\" named {zero_named}; a bound of 3 and 3 admits under a held lane: pick \
             {} in {fit_took:?}, jobs taken {held_at}, call ends {ended}; a bound of 2 and 3 admits: \
             \"{}\" after {refused_took:?} (deadline {STALL_DEADLINE:?}), named {refused_named} {}",
            no_call.as_deref().unwrap_or("accepted"),
            zero.as_deref().unwrap_or("accepted"),
            fits.as_ref()
                .map_or_else(|e| e.to_string(), |p| format!("admitted {}", p.admitted)),
            refused.as_deref().unwrap_or("returned"),
            verdict(ok)
        );
        Ok(ok)
    }

    /// s9 staged: a pick's `staged_us` is read back at the call's end as the
    /// wall from the pick's start to the staging of its layer's last pick job.
    /// With the lane let through the first job of a pick of two admits (layer
    /// 2) to reach the source and held at the other for the settle time,
    /// beside a
    /// pick that admits nothing (layer 3), the layer-2 pick reads at least the
    /// settle time and at least its own host time, and the pick that moved
    /// nothing reads 0, its layer's stamp never posted. Its mutants: the stamp
    /// posted at the layer's first job (staged before the hold, far under the
    /// settle time), the stamp read from another layer's cell (the pick that
    /// moved nothing then reads a wall).
    fn s9(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        const WANT: [u32; 2] = [20, 21];
        let (busy, idle) = (LAYERS.start, LAYERS.start + 1);
        let hold = Arc::new(SourceHold::default());
        let faults = Faults {
            all_resident: true,
            hold: Some(Arc::clone(&hold)),
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: s9's machine: {e}").into());
        }
        let _guard = HoldGuard(Arc::clone(&hold));
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let mut counts = vec![0u32; E];
        for (k, &e) in WANT.iter().enumerate() {
            counts[e as usize] = 10 - k as u32;
        }
        hold.arm(1);
        let first = m.call_pick(
            stream,
            &mut r.slots,
            busy,
            &counts,
            (usize::MAX, Victims::Resident),
        )?;
        let none = m.call_pick(
            stream,
            &mut r.slots,
            idle,
            &[0u32; E],
            (usize::MAX, Victims::Resident),
        )?;
        std::thread::sleep(HOLD_SETTLE);
        hold.release();
        for l in LAYERS {
            m.call_reader(l, stream)?;
        }
        m.end_call(stream, &mut r.slots, true)?;
        // The end orders the engine stream behind the copies, not the host:
        // the engine reads the stamps after its readback, so this does too.
        drain(gpu)?;
        let mut picks = vec![(0usize, first), (0usize, none)];
        m.fill_staged_us(&mut picks);
        let settle_us = u64::try_from(HOLD_SETTLE.as_micros())?;
        let (busy_pick, idle_pick) = (&picks[0].1, &picks[1].1);
        let ok = busy_pick.admitted == WANT.len()
            && busy_pick.staged_us >= settle_us
            && busy_pick.staged_us >= busy_pick.pick_us
            && idle_pick.admitted == 0
            && idle_pick.staged_us == 0;
        println!(
            "s9 staged: staging held {HOLD_SETTLE:?} after a pick of {} admits: staged_us {} (want \
             {settle_us} or more, its pick_us {}); a pick that moved nothing: admitted {}, staged_us \
             {} (want 0) {}",
            busy_pick.admitted,
            busy_pick.staged_us,
            busy_pick.pick_us,
            idle_pick.admitted,
            idle_pick.staged_us,
            verdict(ok)
        );
        Ok(ok)
    }

    /// s10 return paced: a call not kept, every job's staging paced from the
    /// load on, so the end's copies back to the call's start — more than the
    /// ring holds, issued against the lane's backlog with no drain between
    /// them — still stage when the end has issued its last. Both that arm
    /// and its unpaced twin end with every expert where the return's rule
    /// puts it, slot for slot: per layer the experts the call admitted and
    /// the ones it sent to the host paired in ascending ids, each admitted
    /// one on the host and the other in its slot, from the host map just
    /// before the end; and the passes after the paced end give the twin's
    /// values, clean. Its mutant: the drain after the end's last copy
    /// dropped (the slots go live while their copies still stage, so the
    /// passes after read stale sums).
    fn s10(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        let (mut n, twin) = call_arm(gpu, pm, trace, Faults::default(), usize::MAX, false, None)?;
        let twin_slots = places(&n.slots) == returned(&twin.before_end, &twin.start);
        let before_n = n.values.len();
        drive(gpu, &mut n, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let pace = Arc::new(Pace::new(true));
        let faults = Faults {
            pace: Some(Arc::clone(&pace)),
            ..Faults::default()
        };
        let (mut p, seen) = call_arm(gpu, pm, trace, faults, usize::MAX, false, None)?;
        pace.set(false);
        let paced_slots = places(&p.slots) == returned(&seen.before_end, &seen.start);
        let back = card_sets(&p.slots) == seen.start;
        let before_p = p.values.len();
        drive(gpu, &mut p, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let restored = seen.report.map_or(0, |rep| rep.restored);
        if let Some(rep) = seen.report {
            record::call_report(&rep).print();
        }
        let after = &p.values[before_p..];
        let same = fnvs(after) == fnvs(&n.values[before_n..]);
        let ok = seen.err.is_none()
            && p.err.is_none()
            && n.err.is_none()
            && twin.err.is_none()
            && seen.report.is_some_and(|rep| !rep.kept)
            && restored > RING_SLOTS
            && back
            && paced_slots
            && twin_slots
            && same
            && clean(after);
        println!(
            "s10 return paced: a call not kept, every job's staging paced {PACE:?}: {restored} \
             experts copied back (want more than the ring's {RING_SLOTS}), every layer at its \
             start set {back}, every expert where the return's rule puts it, slot for slot, \
             paced {paced_slots} and unpaced {twin_slots}; {} passes after it (stale, double, \
             miss) {:?}, their values = the unpaced arm's {same}; errors {} / {} / {} / {} {}",
            after.len(),
            errs(after),
            show(&seen.err),
            show(&p.err),
            show(&twin.err),
            show(&n.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// How a call's walk returns ([`call_walk`]).
    #[derive(Clone, Copy, Default)]
    struct Walk<'a> {
        /// The last step returns every layer it has not returned
        /// (`SwapMachine::return_layer`) after its readers and its serve;
        /// else the end returns them.
        last: bool,
        /// After the last step's returns, the queue pumped
        /// (`SwapMachine::return_pump`) until this many copies are issued.
        pump: Option<usize>,
        /// The engine stream held from before the last step's probe until
        /// the arm has looked after the returns.
        hold: Option<&'a HostFlags>,
        /// A layer returned after a step's readers: (step, layer).
        early: Option<(usize, usize)>,
        /// The staging window closed over the call's end, as a step service
        /// closes it.
        closed: bool,
        /// Before the call's end: the queue pumped until at most a ring's
        /// worth of return copies is left (a ring stages them whole under a
        /// held copy stream), then the copy stream held until the arm has
        /// looked after the end.
        copy_hold: Option<&'a HostFlags>,
    }

    /// Copy stream commands a part in the walk arms that look at the end
    /// ([`Faults::inflate`]): a copy runs long past its staging, so the end's
    /// last copies still run when it returns.
    const SLOW_COPY: usize = 128;

    /// One call on `run`'s machine over `steps`, not kept, its return in the
    /// walk as `w` says, in the prefill's order: a boundary opens the call's
    /// pass; per step the ids refreshed, each layer's pick from the step's
    /// counts (floor 1), the engine stream's wait for each layer's landed
    /// event and the probe. A step before the last is read back, then each
    /// layer's reader; the last records each layer's reader right behind the
    /// probe (the walk's order: the route, then the reader), takes the host
    /// map the step's host side serves from (its serve), then returns each
    /// layer, and is read back against that map. The call ends not kept, its
    /// pass with no row kept.
    fn call_walk(
        gpu: &Gpu,
        run: &mut Run,
        steps: &[(Vec<[[u32; K]; L]>, usize)],
        w: Walk<'_>,
    ) -> Result<CallSeen, GateError> {
        let window = run.machine.as_ref().map(SwapMachine::window);
        let r = call_walk_held(gpu, run, steps, w);
        for flags in [w.hold, w.copy_hold].into_iter().flatten() {
            flags.raise(0)?;
        }
        if let Some(window) = window {
            window.store(1, Ordering::Release);
        }
        r
    }

    /// The counts of one step's ids at map layer index `i`.
    fn step_counts(rows: &[[[u32; K]; L]], i: usize) -> Vec<u32> {
        let mut counts = vec![0u32; E];
        for row in rows {
            for &id in &row[i] {
                counts[id as usize] += 1;
            }
        }
        counts
    }

    /// [`call_walk`]'s steps; `call_walk` raises the hold and opens the
    /// window after.
    fn call_walk_held(
        gpu: &Gpu,
        run: &mut Run,
        steps: &[(Vec<[[u32; K]; L]>, usize)],
        w: Walk<'_>,
    ) -> Result<CallSeen, GateError> {
        let stream = gpu.stream();
        let mut seen = CallSeen {
            start: card_sets(&run.slots),
            ..CallSeen::default()
        };
        let m = run.machine.as_mut().ok_or("gate_swap: no machine")?;
        let fail = |seen: &mut CallSeen, e: String| seen.err = Some(e);
        if let Err(e) = m.boundary(stream, &mut run.slots) {
            fail(&mut seen, format!("the call's boundary: {e}"));
            return Ok(seen);
        }
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let last = steps.len() - 1;
        let mut returned: Vec<usize> = Vec::new();
        for (step, (rows, _)) in steps.iter().enumerate() {
            run.card.refresh(gpu, rows)?;
            for (i, l) in LAYERS.enumerate() {
                let counts = step_counts(rows, i);
                let r = m.call_pick(
                    stream,
                    &mut run.slots,
                    l,
                    &counts,
                    (usize::MAX, Victims::Resident),
                );
                match (returned.contains(&l), r) {
                    (false, Ok(p)) => seen.picks.push(p),
                    (true, Err(e)) => seen.refused = Some(e.to_string()),
                    (true, Ok(_)) => {
                        fail(
                            &mut seen,
                            format!("step {step} layer {l}: a pick of a returned layer passed"),
                        );
                        return Ok(seen);
                    }
                    (false, Err(e)) => {
                        fail(&mut seen, format!("step {step} layer {l}: {e}"));
                        return Ok(seen);
                    }
                }
            }
            let held = step == last && w.hold.is_some();
            if step == last
                && let Some(flags) = w.hold
            {
                flags.clear(0)?;
                flags.enqueue_wait(stream, 0)?;
            }
            for l in LAYERS {
                if !returned.contains(&l) {
                    stream.wait(m.call_landed(l)?)?;
                }
            }
            run.card.launch(gpu)?;
            let served = if step == last && w.last {
                for l in LAYERS {
                    m.call_reader(l, stream)?;
                }
                let served = run.slots.clone();
                seen.before_end = places(&run.slots);
                for l in LAYERS {
                    if returned.contains(&l) {
                        continue;
                    }
                    if let Err(e) = m.return_layer(stream, &mut run.slots, l) {
                        fail(&mut seen, format!("the return of layer {l}: {e}"));
                        return Ok(seen);
                    }
                }
                if let Some(n) = w.pump
                    && let Err(e) = m.return_pump(&run.slots, |k| Ok(k >= n))
                {
                    fail(&mut seen, format!("the return pump: {e}"));
                    return Ok(seen);
                }
                Some(served)
            } else {
                None
            };
            if held && let Some(flags) = w.hold {
                std::thread::sleep(HOLD_SETTLE);
                seen.copy_waited = Some(m.copy_stream().query() == Ok(false));
                flags.raise(0)?;
            }
            if let Err(e) = drain(gpu) {
                fail(&mut seen, format!("step {step}: {e}"));
                return Ok(seen);
            }
            let out = run.card.read(gpu)?;
            let map = served.as_ref().unwrap_or(&run.slots);
            seen.values.push(value(rows, &out, map));
            seen.sets.push(card_sets(map));
            if served.is_none() {
                for l in LAYERS {
                    if !returned.contains(&l) {
                        m.call_reader(l, stream)?;
                    }
                }
            }
            if let Some((at, l)) = w.early
                && at == step
            {
                if let Err(e) = m.return_layer(stream, &mut run.slots, l) {
                    fail(&mut seen, format!("the early return of layer {l}: {e}"));
                    return Ok(seen);
                }
                returned.push(l);
            }
        }
        if !w.last {
            seen.before_end = places(&run.slots);
        }
        if let Some(flags) = w.copy_hold {
            let owed = m.returns_owed();
            if let Err(e) = m.return_pump(&run.slots, |k| Ok(k + RING_SLOTS >= owed)) {
                fail(&mut seen, format!("the return pump before the end: {e}"));
                return Ok(seen);
            }
            seen.end_left = Some(m.returns_owed());
            flags.clear(0)?;
            flags.enqueue_wait(m.copy_stream(), 0)?;
        }
        if w.closed {
            m.window().store(0, Ordering::Release);
        }
        match m.end_call(stream, &mut run.slots, false) {
            Ok(rep) => {
                if w.copy_hold.is_some() {
                    std::thread::sleep(HOLD_SETTLE);
                }
                seen.end_waited = Some((
                    stream.query() == Ok(false),
                    m.copy_stream().query() == Ok(false),
                ));
                if let Some(flags) = w.copy_hold {
                    flags.raise(0)?;
                }
                seen.report = Some(rep);
            }
            Err(e) => {
                fail(&mut seen, format!("end_call: {e}"));
                return Ok(seen);
            }
        }
        m.window().store(1, Ordering::Release);
        let mut tally = m.tally();
        m.end_pass(&mut tally, KeptRows::prefix(0))?;
        Ok(seen)
    }

    /// A walk arm: every expert host-resident, `CALL_BEFORE` passes of the
    /// trace, then a call over `steps` returning as `w` says.
    fn walk_arm(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        faults: Faults,
        steps: Range<usize>,
        w: Walk<'_>,
    ) -> Result<(Run, CallSeen), GateError> {
        let faults = Faults {
            all_resident: true,
            ..faults
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..CALL_BEFORE,
            Copies::Prompt,
            Hold::None,
        )?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: the walk arm before its call: {e}").into());
        }
        let seen = call_walk(gpu, &mut r, &trace.passes[steps], w)?;
        Ok((r, seen))
    }

    /// Each pick's layer, admits and counts digest: what two calls over the
    /// same steps must agree on pick for pick.
    fn pick_keys(seen: &CallSeen) -> Vec<(usize, usize, u64)> {
        seen.picks
            .iter()
            .map(|p| (p.layer, p.admitted, p.counts))
            .collect()
    }

    /// s10 closed: the end's return with the staging window closed over the
    /// end, as a step service closes it — no real path does (a prompt's
    /// batch walk never closes the window, and a call refuses every
    /// boundary), so this pins the order the end's copies rely on, not a
    /// case the engine meets: they stage under the call's flush, which the
    /// end puts back only after it has seen every job staged. Both the end's
    /// whole return and a walk's return finished at the end, paced, end with
    /// every expert where the return's rule puts it, slot for slot, and the
    /// passes after give the unpaced end's values, clean (its mutant: the
    /// call's flush put back before the end's copies — the backlog's wait
    /// then names its deadline).
    fn s10_closed(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let (mut n, _) = call_arm(gpu, pm, trace, Faults::default(), usize::MAX, false, None)?;
        let before_n = n.values.len();
        drive(gpu, &mut n, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let want = fnvs(&n.values[before_n..]);
        let mut ok = n.err.is_none();
        for (name, last) in [("the end's", false), ("the walk's", true)] {
            let pace = Arc::new(Pace::new(true));
            let faults = Faults {
                pace: Some(Arc::clone(&pace)),
                ..Faults::default()
            };
            let w = Walk {
                last,
                closed: true,
                ..Walk::default()
            };
            let (mut p, seen) = walk_arm(gpu, pm, trace, faults, CALL_STEPS, w)?;
            pace.set(false);
            let slot_for_slot = places(&p.slots) == returned(&seen.before_end, &seen.start);
            let before_p = p.values.len();
            drive(gpu, &mut p, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
            let restored = seen.report.map_or(0, |rep| rep.restored);
            let after = &p.values[before_p..];
            let same = fnvs(after) == want;
            let arm = seen.err.is_none()
                && p.err.is_none()
                && restored > RING_SLOTS
                && slot_for_slot
                && same
                && clean(after);
            println!(
                "s10 closed, {name} return: the window closed over the end, every job's staging \
                 paced {PACE:?}: {restored} experts copied back (want more than {RING_SLOTS}), \
                 every expert where the return's rule puts it, slot for slot, {slot_for_slot}; {} \
                 passes after it (stale, double, miss) {:?}, their values = the unpaced end's \
                 {same}; errors {} / {} {}",
                after.len(),
                errs(after),
                show(&seen.err),
                show(&p.err),
                verdict(arm)
            );
            ok &= arm;
        }
        Ok(ok)
    }

    /// s11 return in the walk: a call not kept whose last step returns
    /// every layer after its readers and its serve, against the same call
    /// returned whole at its end. Unpaced, the queue pumped empty in the
    /// walk; paced and its copies slowed ([`SLOW_COPY`]), a ring's worth
    /// pumped and the rest left to the end. Each makes the end's picks, pick
    /// for pick (layer, admits, counts), and copies back as many; each ends
    /// with every expert where the return's rule puts it, slot for slot, the
    /// end's own places; the passes after give the end's values, clean; the
    /// walk spent host time in the return. A third arm, paced, pumps until a
    /// ring's worth of copies is left to the end and holds the copy stream
    /// before the end ([`Walk::copy_hold`]): a settle after the end, the
    /// engine stream is still waiting for the held copies when the arm looks
    /// (its mutant: the end's words v → s written with no engine stream wait
    /// on the layers' return-landed events — the engine stream idle at the
    /// look). The look right after the slowed arm's end is printed, not
    /// judged: the words the end just enqueued keep the engine stream busy
    /// for a moment either way.
    fn s11(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        let (mut c, cs) = call_arm(gpu, pm, trace, Faults::default(), usize::MAX, false, None)?;
        let end_places = places(&c.slots);
        let before_c = c.values.len();
        drive(gpu, &mut c, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let want = fnvs(&c.values[before_c..]);
        let c_restored = cs.report.map_or(0, |rep| rep.restored);
        let mut ok = c.err.is_none() && cs.err.is_none() && c_restored > RING_SLOTS;
        let flags = HostFlags::new(gpu.context(), 1)?;
        for (name, paced, slowed, held) in [
            ("unpaced, pumped empty", false, false, false),
            ("paced and slowed, a ring pumped", true, true, false),
            (
                "paced, a ring left to the end behind a held copy stream",
                true,
                false,
                true,
            ),
        ] {
            let pace = Arc::new(Pace::new(paced));
            let faults = Faults {
                pace: Some(Arc::clone(&pace)),
                inflate: if slowed { SLOW_COPY } else { 0 },
                ..Faults::default()
            };
            let w = Walk {
                last: true,
                pump: match (held, slowed) {
                    (true, _) => None,
                    (false, true) => Some(RING_SLOTS),
                    (false, false) => Some(usize::MAX),
                },
                copy_hold: held.then_some(&flags),
                ..Walk::default()
            };
            let (mut p, seen) = walk_arm(gpu, pm, trace, faults, CALL_STEPS, w)?;
            pace.set(false);
            if let Some(rep) = seen.report {
                record::call_report(&rep).print();
            }
            let picks = pick_keys(&seen) == pick_keys(&cs);
            let restored = seen.report.map_or(0, |rep| rep.restored);
            let rule = places(&p.slots) == returned(&seen.before_end, &seen.start);
            let as_end = places(&p.slots) == end_places;
            let walked = seen
                .report
                .is_some_and(|rep| rep.return_us > 0 && !rep.kept);
            let before_p = p.values.len();
            drive(gpu, &mut p, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
            let after = &p.values[before_p..];
            let same = fnvs(after) == want;
            let waited = !held
                || (seen.end_waited == Some((true, true)) && seen.end_left.is_some_and(|n| n > 0));
            let arm = seen.err.is_none()
                && p.err.is_none()
                && picks
                && restored == c_restored
                && rule
                && as_end
                && walked
                && waited
                && same
                && clean(after)
                && clean(&seen.values);
            println!(
                "s11 return in the walk, {name}: the end's picks pick for pick {picks}, {restored} \
                 experts copied back (the end's {c_restored}), every expert where the return's \
                 rule puts it, slot for slot, {rule} and at the end's places {as_end}, the walk's \
                 return time {:?} us; after the end (engine stream waiting, copies running) {:?}, \
                 copies left to the end {:?} (judged under the hold: {waited}); the call's steps \
                 (stale, double, miss) {:?}; {} passes after it {:?}, their values = the end's \
                 {same}; errors {} / {} {}",
                seen.report.map(|rep| rep.return_us),
                seen.end_waited,
                seen.end_left,
                errs(&seen.values),
                after.len(),
                errs(after),
                show(&seen.err),
                show(&p.err),
                verdict(arm)
            );
            ok &= arm;
        }
        Ok(ok)
    }

    /// s12 return reader: a one-step call not kept, the engine stream held
    /// from before the step's probe; the step's readers, its serve and every
    /// layer's return issued behind the hold. Every expert the step admitted
    /// is one it routes, so every return copy writes a slot the held probe
    /// reads: the copy stream is still waiting (behind the layers' reader
    /// events) when the arm looks, and after the release the step reads no
    /// stale sum and gives the unheld twin's value (its mutant: the return's
    /// copies not waiting on the layer's reader event — they land under the
    /// held probe, which reads the experts they bring back).
    fn s12(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        let one = CALL_STEPS.start..CALL_STEPS.start + 1;
        let w = Walk {
            last: true,
            ..Walk::default()
        };
        let (t, twin) = walk_arm(gpu, pm, trace, Faults::default(), one.clone(), w)?;
        let flags = HostFlags::new(gpu.context(), 1)?;
        let held = Walk {
            hold: Some(&flags),
            ..w
        };
        let (h, seen) = walk_arm(gpu, pm, trace, Faults::default(), one, held)?;
        let restored = seen.report.map_or(0, |rep| rep.restored);
        let same = fnvs(&seen.values) == fnvs(&twin.values);
        let ok = seen.err.is_none()
            && twin.err.is_none()
            && h.err.is_none()
            && t.err.is_none()
            && restored > 0
            && seen.copy_waited == Some(true)
            && clean(&seen.values)
            && same;
        println!(
            "s12 return reader: a one-step call, the engine stream held over its probe, {restored} \
             experts returned behind it: copy stream still waiting {:?}; the held step (stale, \
             double, miss) {:?}, its value = the unheld twin's {same}; errors {} / {} {}",
            seen.copy_waited,
            errs(&seen.values),
            show(&seen.err),
            show(&twin.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// s13 pick after return: a two-step call not kept whose walk returns
    /// layer 2 after the first step's readers: the second step's pick of
    /// layer 2 is refused by name, the machine whole; its probe serves layer
    /// 2 from the host, clean; the end returns the other layers itself and
    /// lands layer 2's with them, every layer back at its start set, and the
    /// passes after run clean (its mutant: the refusal dropped — the pick runs on
    /// the rule's unsettled set, whose admitted experts the host map already
    /// sent back).
    fn s13(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        let two = CALL_STEPS.start..CALL_STEPS.start + 2;
        let w = Walk {
            early: Some((0, LAYERS.start)),
            ..Walk::default()
        };
        let (mut r, seen) = walk_arm(gpu, pm, trace, Faults::default(), two, w)?;
        let named = seen
            .refused
            .as_deref()
            .is_some_and(|e| e.contains("returned to the call's start already"));
        let back = card_sets(&r.slots) == seen.start;
        let restored = seen.report.map_or(0, |rep| rep.restored);
        let before = r.values.len();
        drive(gpu, &mut r, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        let after = &r.values[before..];
        let ok = seen.err.is_none()
            && r.err.is_none()
            && named
            && restored > 0
            && back
            && clean(&seen.values)
            && clean(after);
        println!(
            "s13 pick after return: layer {} returned after the first step: the second step's \
             pick of it refused by name {named} ({}); {restored} experts copied back, every layer \
             at its start set {back}; the steps (stale, double, miss) {:?}, {} passes after it \
             {:?}; errors {} / {} {}",
            LAYERS.start,
            show(&seen.refused),
            errs(&seen.values),
            after.len(),
            errs(after),
            show(&seen.err),
            show(&r.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// s14 pick failure: every host expert of layer 2 stages its last part
    /// as block scales that are no UE4M3 scales ([`Faults::bad_scale`]), so
    /// each job a pick of layer 2 issues fails in the lane's transform after
    /// its first parts staged, and its copy lands all the same. A kept call
    /// of the trace's steps is refused by name at a pick after the failing
    /// one, no step after the failing pick's runs, and the machine is broken;
    /// a kept call whose one pick is layer 2's is refused by name at its end,
    /// no report, the machine broken (its mutants: the pick's refusal
    /// dropped, so the call runs every step; the kept end's refusal dropped,
    /// so the call ends kept).
    fn s14(gpu: &Gpu, pm: &probe_kernels::LoadedModule, trace: &Trace) -> Result<bool, GateError> {
        let faults = Faults {
            bad_scale: layer2(N_L[0] as u32..E as u32),
            ..Faults::default()
        };
        let staged = |said: &str, at: &str| {
            said.contains(at)
                && said.contains("staging failed for job")
                && said.contains(&format!("(layer {} expert", LAYERS.start))
                && said.contains("no UE4M3 scale")
        };
        let (p, many) = fresh_call(gpu, pm, trace, faults.clone(), CALL_STEPS, true)?;
        let many_said = show(&many.err);
        let broken_p = p.machine.as_ref().is_some_and(|m| m.broken().is_some());
        let at_pick = staged(&many_said, "SwapMachine::call_pick")
            && many.values.len() <= 1
            && many.report.is_none()
            && broken_p;

        let faults = Faults {
            all_resident: true,
            ..faults
        };
        let mut e = plain(gpu, pm, faults, DELAY)?;
        if let Some(err) = &e.err {
            return Err(format!("gate_swap: s14's machine: {err}").into());
        }
        let stream = gpu.stream();
        let m = e.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut e.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let counts = step_counts(&trace.passes[CALL_STEPS.start].0, 0);
        let admitted = m
            .call_pick(
                stream,
                &mut e.slots,
                LAYERS.start,
                &counts,
                (usize::MAX, Victims::Resident),
            )?
            .admitted;
        let ended = m.end_call(stream, &mut e.slots, true);
        let end_said = said(&ended);
        let broken_e = m.broken().is_some();
        let at_end = admitted > 0 && staged(&end_said, "SwapMachine::end_call") && broken_e;
        println!(
            "s14 pick failure: layer {}'s host experts stage block scales that are no UE4M3 \
             scales; a kept call of {} steps ran {} (stale, double, miss) {:?}, then \"{many_said}\" \
             refused at a pick {at_pick}, broken {broken_p}; a kept call of one pick ({admitted} \
             admitted) ended \"{end_said}\", broken {broken_e} {}",
            LAYERS.start,
            CALL_STEPS.len(),
            many.values.len(),
            errs(&many.values),
            verdict(at_pick && at_end)
        );
        Ok(at_pick && at_end)
    }

    /// A real [`HostTier`] over `stacks`, as `dropq_tier` builds one, its
    /// machine started over a source with `faults`: the engine's caller of
    /// the machine. The caller declares `stacks` first, so they drop after
    /// the tier.
    fn tier_over(
        gpu: &Gpu,
        stacks: &Stacks,
        faults: Faults,
    ) -> Result<HostTier<NoExperts>, GateError> {
        let source = Arc::new(Synth::new(stacks, N_L, faults));
        let slots = seed_map(&[])?;
        let view = Arc::new(DeviceTensor::upload(
            gpu.stream(),
            &slots.stage_view(),
            L,
            E,
        )?);
        let boundary = Boundary::with_rows(
            gpu.context(),
            gpu.stream(),
            BoundaryShape {
                hidden: TIER_HIDDEN,
                n_used: K,
            },
            MAX_ROWS,
        )?;
        let mut tier = HostTier::new(boundary, slots, NoExperts, L)?;
        tier.start_swap(
            gpu.context(),
            gpu.stream(),
            view,
            source,
            cfg(DELAY, DEADLINE),
        )?;
        Ok(tier)
    }

    /// `r`'s outcome as a line's text: `ok` when it is `Ok`.
    fn said<T>(r: &Result<T, GpuError>) -> String {
        match r {
            Ok(_) => "ok".to_string(),
            Err(e) => e.to_string(),
        }
    }

    /// Whether `u` holds `count` experts, each one `want` names.
    fn names(
        u: &bloomery_gpu::host::swap::Unresidents,
        count: usize,
        want: impl Fn(&bloomery_gpu::host::swap::Unresident) -> bool,
    ) -> bool {
        u.count() == count && u.last().count() == count && u.last().all(|x| want(&x))
    }

    /// s7 pick: s4's fault — layer 2's pool not host-resident once its pages
    /// are read in again — met by the engine's caller of the pick
    /// (`HostTier::call_pick`, which `call_pick_routed_scaled` reaches), in a call
    /// whose layer 3 pick admits an expert the host does not serve from
    /// resident pages either (`HOT`, its pages gone and never read back).
    /// Layer 2's pick admits nothing and leaves the layer's host map as it
    /// was, layer 3's admits `HOT`, and the call, not kept, ends with `HOT`
    /// sent back all the same (the host serves it from the file); its report
    /// counts both and names them (layer 2's pool expert at the pick, `HOT`
    /// at the end). A second call, kept, admits `HOT` again, and a reset
    /// sends it back all the same, which the next boundary counts and names,
    /// and finds still served from the file (a fault pass of 1 or more). No
    /// bit claim against a pick that was not refused: the unit's layer 2
    /// experts take the host's path, not the card's. Its mutants: the tier
    /// passing the pick's refusal on, as the base did, so the call errors;
    /// `send_on` refusing, as the base's end and reset did.
    fn s7_pick(gpu: &Gpu, trace: &Trace) -> Result<bool, GateError> {
        const HOT: u32 = 20;
        let (l2, l3) = (LAYERS.start, LAYERS.start + 1);
        let pool = layer2(PINNED as u32..(N_L[0] - 1) as u32);
        let mut stuck = pool.clone();
        stuck.push((l3, HOT));
        // A host expert is resident from the load unless its pages are gone
        // too.
        let faults = Faults {
            stuck,
            evicted: vec![(l3, HOT)],
            all_resident: true,
            ..Faults::default()
        };
        let stacks = Stacks::new(gpu)?;
        let mut tier = tier_over(gpu, &stacks, faults)?;
        let stream = gpu.stream();
        tier.swap_boundary(stream)?
            .ok_or("gate_swap: the tier's boundary")?;
        let start = tier.slots().clone();
        // Layer 2: s4's counts. Layer 3: one hot expert over its pool.
        let (rows, _) = &trace.passes[CALL_STEPS.start];
        let mut c2 = vec![0u32; E];
        for row in rows {
            for &id in &row[0] {
                c2[id as usize] += 1;
            }
        }
        let mut c3 = vec![0u32; E];
        c3[HOT as usize] = 10;
        let admitted = |r: &Result<CallPick, GpuError>| r.as_ref().ok().map(|p| p.admitted);

        // The first call, not kept.
        tier.call_begin(stream, CallCfg { floor: 1 })?;
        let pick2 = tier.call_pick(stream, l2, &c2, usize::MAX);
        let unmoved = tier.slots().row(l2) == start.row(l2);
        let pick3 = tier.call_pick(stream, l3, &c3, usize::MAX);
        let hot_in = matches!(tier.slots().slot(l3, HOT), Some(Slot::Card(_)));
        for l in LAYERS {
            tier.call_reader(l, stream)?;
        }
        let end = tier.call_end(stream, false);
        let rep = end.as_ref().ok().copied().flatten();
        let back = tier.slots() == &start;
        let first = rep.is_some_and(|r| {
            r.restored == 1
                && names(&r.unresident, 2, |u| match u.site {
                    HostSite::Pick { .. } => pool.contains(&(u.layer, u.id)),
                    HostSite::Restore => (u.layer, u.id) == (l3, HOT),
                    _ => false,
                })
        });
        let call1 = admitted(&pick2) == Some(0)
            && unmoved
            && admitted(&pick3) == Some(1)
            && hot_in
            && back
            && first;

        // The second call, kept, then a reset.
        let mut call2 = false;
        let mut reset = String::from("not reached");
        let mut counted = String::from("not reached");
        if call1 {
            tier.call_begin(stream, CallCfg { floor: 1 })?;
            let again = tier.call_pick(stream, l3, &c3, usize::MAX);
            for l in LAYERS {
                tier.call_reader(l, stream)?;
            }
            let kept = tier.call_end(stream, true);
            let r = tier.swap_reset(stream);
            reset = said(&r);
            let b = tier.swap_boundary(stream);
            let pass = b.as_ref().ok().and_then(|p| p.as_ref()).map(|(_, p)| *p);
            counted = pass.map_or_else(
                || said(&b),
                |p| {
                    format!(
                        "{:?}, faulting {:?}",
                        p.unresident.last().map(|u| u.mark()).collect::<Vec<_>>(),
                        p.faulting.first().map(|f| f.mark()).collect::<Vec<_>>()
                    )
                },
            );
            call2 = admitted(&again) == Some(1)
                && kept.is_ok()
                && r.is_ok()
                && tier.slots() == &start
                && pass.is_some_and(|p| {
                    names(&p.unresident, 1, |u| {
                        (u.layer, u.id, u.site) == (l3, HOT, HostSite::Reset)
                    }) && p.faulting.count() == 1
                        && p.faulting.first().all(|f| {
                            (f.expert.layer, f.expert.id, f.expert.site)
                                == (l3, HOT, HostSite::Reset)
                                && f.passes >= 1
                        })
                });
            if let Some(p) = pass {
                record::residency_pass(&p).print();
            }
        }
        let unbroken = tier.swap().is_some_and(|m| m.broken().is_none());
        let ok = call1 && call2 && unbroken;
        println!(
            "s7 pick: layer 2's pool and layer 3's expert {HOT} not resident once read in again: \
             layer 2's pick \"{}\" ({:?} admitted), its host map unmoved {unmoved}; layer 3's pick \
             {:?} admitted, {HOT} on the card {hot_in}; the call, not kept, ends \"{}\", every \
             layer back at its start {back}, unresident {} {:?}; a kept call and a reset \"{reset}\", \
             the next boundary's unresident {counted}; machine unbroken {unbroken} {}",
            said(&pick2),
            admitted(&pick2),
            admitted(&pick3),
            said(&end),
            rep.map_or(0, |r| r.unresident.count()),
            rep.iter()
                .flat_map(|r| r.unresident.last())
                .map(|u| u.mark())
                .collect::<Vec<_>>(),
            verdict(ok)
        );
        if let Some(r) = rep {
            record::call_report(&r).print();
        }
        Ok(ok)
    }

    /// The host's experts hotter than all of layer 2's pool in [`s7_after`], and
    /// that pool: the card's experts bar the pinned.
    const AFTER_HOT: Range<u32> = 20..27;
    const AFTER_LIVE: Range<u32> = PINNED as u32..(N_L[0] - 1) as u32;

    /// [`s7_after`]'s held pick over a pool the NVMe tier pages, no slot of its
    /// arena filled: whether every flip is dropped and the map stays. Such a
    /// victim's bytes are on the drive alone.
    fn held_paged(gpu: &Gpu) -> Result<bool, GateError> {
        let l2 = LAYERS.start;
        let faults = Faults {
            stuck: layer2(AFTER_LIVE),
            paged: layer2(AFTER_LIVE),
            all_resident: true,
            ..Faults::default()
        };
        let stacks = Stacks::new(gpu)?;
        let mut tier = tier_over(gpu, &stacks, faults)?;
        let stream = gpu.stream();
        tier.swap_boundary(stream)?
            .ok_or("gate_swap: the paged tier's boundary")?;
        let start = tier.slots().clone();
        let mut counts = vec![0u32; E];
        for e in AFTER_HOT {
            counts[e as usize] = 10;
        }
        tier.call_begin(stream, CallCfg { floor: 1 })?;
        let pick = tier.call_pick_after(stream, l2, &counts, Victims::Held)?;
        for l in LAYERS {
            tier.call_reader(l, stream)?;
        }
        tier.call_end(stream, true)?;
        Ok(
            (pick.admitted, pick.dropped, pick.unread) == (0, AFTER_LIVE.len(), 0)
                && tier.slots() == &start,
        )
    }

    /// s7 after: the pick behind a call's last row
    /// ([`HostTier::call_pick_after`]) where the host serves none of layer 2's
    /// pool from resident pages, as on a plan whose host set does not hold its
    /// card's experts. Seven host experts are hotter than the whole pool of
    /// seven, two of which the counted rows reached: the five not reached go to
    /// the host for the hottest five, counted `unread` and asked for no page,
    /// and the two stay on the card, counted in the call's report. The next
    /// boundary and a reset pass over the kept placement, the reset back at the
    /// start. Before it, a pick that takes only what the host holds as it is
    /// ([`Victims::Held`]) moves none of the seven and counts none against the
    /// host, on this load and on one whose pool the NVMe tier pages with no slot
    /// filled ([`held_paged`]). Its mutants: every victim asked for
    /// ([`Victims::Resident`]), which admits nothing; a reached one sent all the
    /// same; a held pick that asks for pages, whose two misses the report then
    /// counts beside the pick's; a held pick that takes a paged victim, which
    /// moves all seven.
    fn s7_after(gpu: &Gpu) -> Result<bool, GateError> {
        const HOT: Range<u32> = AFTER_HOT;
        const REACHED: Range<u32> = 4..6;
        let l2 = LAYERS.start;
        let live = AFTER_LIVE;
        let paged = held_paged(gpu)?;
        let faults = Faults {
            stuck: layer2(live.clone()),
            all_resident: true,
            ..Faults::default()
        };
        let stacks = Stacks::new(gpu)?;
        let mut tier = tier_over(gpu, &stacks, faults)?;
        let stream = gpu.stream();
        tier.swap_boundary(stream)?
            .ok_or("gate_swap: the tier's boundary")?;
        let start = tier.slots().clone();
        let mut counts = vec![0u32; E];
        for e in HOT {
            counts[e as usize] = 10;
        }
        for e in REACHED {
            counts[e as usize] = 3;
        }
        tier.call_begin(stream, CallCfg { floor: 1 })?;
        // Moves that pay back read no page in: none is made over this pool, and none is named.
        let still = tier.call_pick_after(stream, l2, &counts, Victims::Held);
        let held = (still.as_ref())
            .is_ok_and(|p| (p.admitted, p.dropped, p.unread) == (0, live.len(), 0))
            && tier.slots() == &start
            && paged;
        let pick = tier.call_pick_after(stream, l2, &counts, Victims::Reached);
        for l in LAYERS {
            tier.call_reader(l, stream)?;
        }
        let end = tier.call_end(stream, true);
        let on_card =
            |t: &HostTier<NoExperts>, e: u32| matches!(t.slots().slot(l2, e), Some(Slot::Card(_)));
        let gone = live.len() - REACHED.len();
        let moved = HOT.zip(0..).all(|(e, i)| on_card(&tier, e) == (i < gone))
            && live
                .into_iter()
                .all(|e| on_card(&tier, e) == REACHED.contains(&e));
        let said_pick = pick.as_ref().is_ok_and(|p| {
            (p.admitted, p.kept, p.unread, p.refused) == (gone, REACHED.len(), gone, 0)
                && (p.admit_cols, p.victim_cols) == (10 * gone as u64, 0)
        });
        let rep = end.as_ref().ok().copied().flatten();
        let named = rep.is_some_and(|r| {
            r.admitted == gone
                && names(&r.unresident, REACHED.len(), |u| {
                    u.layer == l2
                        && REACHED.contains(&u.id)
                        && matches!(u.site, HostSite::Pick { .. })
                })
        });
        // No pass ran behind the readers, so no row of the tally's is kept.
        let boundary = tier
            .keep_rows(KeptRows::prefix(0), PassKind::Driver)
            .and_then(|()| tier.swap_boundary(stream).map(|_| ()));
        let reset = tier.swap_reset(stream);
        let back = tier.slots() == &start;
        let unbroken = tier.swap().is_some_and(|m| m.broken().is_none());
        let ok = held
            && said_pick
            && moved
            && named
            && boundary.is_ok()
            && reset.is_ok()
            && back
            && unbroken;
        println!(
            "s7 after: layer 2's pool not resident, 2 of its 7 reached by the counted rows: a pick \
             of the held alone \"{}\" moves none {held} (of a paged pool {paged}); the \
             pick \"{}\" admits {:?} (want {gone}), keeps {:?}, {:?} unread; the map as wanted \
             {moved}, the report names the two kept {named}; the next boundary \"{}\", a reset \
             \"{}\", back at the start {back}; machine unbroken {unbroken} {}",
            said(&still),
            said(&pick),
            pick.as_ref().ok().map(|p| p.admitted),
            pick.as_ref().ok().map(|p| p.kept),
            pick.as_ref().ok().map(|p| p.unread),
            said(&boundary),
            said(&reset),
            verdict(ok)
        );
        Ok(ok)
    }

    /// s7 boundary: layer 2's pool experts never host-resident (the host set
    /// does not hold them, or the page cache lets them go again before the
    /// machine looks), so every flip whose victim is one of them meets the
    /// refusal at the boundary it lands at, its admit's copy in its slot:
    /// each lands all the same, its victim served from the file. The card
    /// computes what it computes without the fault — every pass runs with
    /// the prompt run's values and flips — and the boundaries count the
    /// victims and name them (layer 2, a pool expert, a boundary) and follow
    /// them: while the fault holds, a later boundary still finds one served
    /// from the file, a fault pass count of 1 or more. Its mutant: `send_on`
    /// refusing, the base's error that ended the step.
    fn s7_boundary(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let stuck = layer2(PINNED as u32..(N_L[0] - 1) as u32);
        let faults = Faults {
            stuck: stuck.clone(),
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        drive(gpu, &mut r, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let same = r.err.is_none()
            && r.values.len() == PASSES
            && fnvs(&r.values) == fnvs(&a.values)
            && r.flips == a.flips
            && clean(&r.values);
        let counted: usize = r.reports.iter().map(|p| p.unresident.count()).sum();
        let named = r.reports.iter().flat_map(|p| p.unresident.last()).all(|u| {
            stuck.contains(&(u.layer, u.id)) && matches!(u.site, HostSite::Boundary { .. })
        });
        let longest = r
            .reports
            .iter()
            .flat_map(|p| p.faulting.first())
            .filter(|f| stuck.contains(&(f.expert.layer, f.expert.id)))
            .map(|f| f.passes)
            .max()
            .unwrap_or(0);
        let shown = r.reports.iter().position(|p| p.faulting.count() > 0);
        let ok = same && counted >= 1 && named && longest >= 1;
        println!(
            "s7 boundary: layer 2's pool never resident: {} passes, values and flips equal the \
             prompt run {same}, (stale, double, miss) {:?}; {counted} victims counted, named \
             {named}, the longest followed served from the file for {longest} passes; error {} {}",
            r.values.len(),
            errs(&r.values),
            show(&r.err),
            verdict(ok)
        );
        if let Some(i) = shown {
            record::residency_pass(&r.reports[i]).print();
        }
        Ok(ok)
    }

    /// s7 load: a spare slot's expert the host does not serve from resident
    /// pages at the load (layer 3's expert 11, its pages never read in) goes
    /// to the host all the same, which serves it from the file: the machine
    /// builds with the expert on the host, and its first boundary counts it,
    /// names it and finds it served from the file. Its mutant: `send_on`
    /// refusing, the base's load refused at construction.
    fn s7_load(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let (l, e) = (LAYERS.start + 1, (N_L[1] - 1) as u32);
        let faults = Faults {
            stuck: vec![(l, e)],
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        let built = show(&r.err);
        let on_host = r.slots.slot(l, e) == Some(Slot::Host);
        let first = match r.machine.as_mut() {
            Some(m) => m
                .boundary(gpu.stream(), &mut r.slots)
                .map_err(|x| x.to_string()),
            None => Err("no machine".to_string()),
        };
        let named = first.as_ref().is_ok_and(|p| {
            names(&p.unresident, 1, |u| {
                (u.layer, u.id, u.site) == (l, e, HostSite::Load)
            }) && p.faulting.count() == 1
                && p.faulting
                    .first()
                    .all(|f| (f.expert.layer, f.expert.id) == (l, e) && f.passes >= 1)
        });
        let ok = r.err.is_none() && on_host && named;
        println!(
            "s7 load: layer {l} expert {e}, a spare slot's, not resident once read in again: the \
             load's error {built}, the expert on the host {on_host}, the first boundary's \
             unresident and faulting {} {}",
            match &first {
                Ok(p) => format!(
                    "{:?} {:?}",
                    p.unresident.last().map(|u| u.mark()).collect::<Vec<_>>(),
                    p.faulting.first().map(|f| f.mark()).collect::<Vec<_>>()
                ),
                Err(x) => x.clone(),
            },
            verdict(ok)
        );
        Ok(ok)
    }

    // ----------------------------------------------------------- evicted

    /// Layer 2's experts `ids`, for a fault's list.
    fn layer2(ids: Range<u32>) -> Vec<(usize, u32)> {
        ids.map(|e| (2, e)).collect()
    }

    /// A call arm with no pass before its call: every expert host-resident
    /// from the load bar `faults`' evicted and stuck ones, the call over
    /// passes `steps` of the trace (`kept` or not), then, when it ended,
    /// the passes `CALL_AFTER`. No boundary before the call lands a flip, so
    /// none takes one of the call's victims first.
    fn fresh_call(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        faults: Faults,
        steps: Range<usize>,
        kept: bool,
    ) -> Result<(Run, CallSeen), GateError> {
        let faults = Faults {
            all_resident: true,
            ..faults
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: a fresh call arm's machine: {e}").into());
        }
        let seen = call(gpu, &mut r, &trace.passes[steps], usize::MAX, kept, None)?;
        if seen.err.is_none() {
            drive(gpu, &mut r, trace, CALL_AFTER, Copies::Prompt, Hold::None)?;
        }
        Ok((r, seen))
    }

    /// A fresh call arm `(r, seen)` ran to its end with the values, card
    /// sets and flips of its twin `(t, tseen)` without the fault, clean.
    fn call_twin(r: &Run, seen: &CallSeen, t: &Run, tseen: &CallSeen) -> bool {
        seen.err.is_none()
            && r.err.is_none()
            && tseen.err.is_none()
            && t.err.is_none()
            && fnvs(&seen.values) == fnvs(&tseen.values)
            && seen.sets == tseen.sets
            && fnvs(&r.values) == fnvs(&t.values)
            && r.values.len() == CALL_AFTER.len()
            && r.flips == t.flips
            && clean(&seen.values)
            && clean(&r.values)
    }

    /// The experts read in again that `run`'s boundaries reported.
    fn rereads(run: &Run) -> usize {
        run.reports.iter().map(|p| p.rereads).sum()
    }

    /// The experts read in again that the first boundary after a fresh
    /// call arm's call reported: the call's own, as no flip lands there.
    fn call_rereads(run: &Run) -> usize {
        run.reports.first().map_or(0, |p| p.rereads)
    }

    /// Experts the twin's picks admitted at layer 2.
    fn admitted_l2(seen: &CallSeen) -> usize {
        seen.picks
            .iter()
            .filter(|p| p.layer == 2)
            .map(|p| p.admitted)
            .sum()
    }

    /// evicted: a victim whose pages the page cache let go after the load
    /// or after a lane thread's prepare (a host set populated, not
    /// locked) is read back in by the machine, never refused — at a
    /// boundary (layer 2's pool, whose flips' victims the lane
    /// prepares and loses again), at a call's pick (layer 2's pool, not
    /// resident from the load) and at a call's end (layer 2's host experts,
    /// which a one-step call admits and its end, not kept, sends back; one
    /// step, so no later pick takes one as its victim first) each arm runs
    /// to its end with its twin's values without the fault (its mutant: no
    /// prepare in the machine's one decision, which finds each not resident:
    /// the pick refused by name, the boundary's victims and the end's expert
    /// sent on, none read in again).
    /// Each arm reports its victims read in again, its twin and the runs
    /// without a fault `clean_runs` none (a count that fires on a resident
    /// victim is red).
    fn evicted(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
        clean_runs: &[&Run],
    ) -> Result<bool, GateError> {
        let pool = layer2(PINNED as u32..(N_L[0] - 1) as u32);
        let faults = Faults {
            evicted: pool.clone(),
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        drive(gpu, &mut r, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let at_boundary = r.err.is_none()
            && r.values.len() == PASSES
            && fnvs(&r.values) == fnvs(&a.values)
            && r.flips == a.flips
            && clean(&r.values)
            && rereads(&r) > 0;
        println!(
            "evicted boundary: layer 2's pool lost after the lane's prepare, {} passes, \
             values and flips equal the prompt run {}, {} victims read in again; error {} {}",
            r.values.len(),
            fnvs(&r.values) == fnvs(&a.values) && r.flips == a.flips,
            rereads(&r),
            show(&r.err),
            verdict(at_boundary)
        );

        let (tp, tpseen) = fresh_call(gpu, pm, trace, Faults::default(), CALL_STEPS, true)?;
        let faults = Faults {
            evicted: pool,
            ..Faults::default()
        };
        let (p, pseen) = fresh_call(gpu, pm, trace, faults, CALL_STEPS, true)?;
        let at_pick = admitted_l2(&tpseen) > 0
            && call_twin(&p, &pseen, &tp, &tpseen)
            && call_rereads(&p) > 0
            && rereads(&tp) == 0;
        println!(
            "evicted pick: layer 2's pool not resident from the load, a kept call of {} steps \
             ({} admitted at layer 2 in the twin), then {} passes: equal to the twin {}, the call's \
             victims read in again {} (twin {}); error {} {}",
            CALL_STEPS.len(),
            admitted_l2(&tpseen),
            p.values.len(),
            call_twin(&p, &pseen, &tp, &tpseen),
            call_rereads(&p),
            rereads(&tp),
            show(&pseen.err),
            verdict(at_pick)
        );

        let one = CALL_STEPS.start..CALL_STEPS.start + 1;
        let (te, teseen) = fresh_call(gpu, pm, trace, Faults::default(), one.clone(), false)?;
        let faults = Faults {
            evicted: layer2(N_L[0] as u32..E as u32),
            ..Faults::default()
        };
        let (e, eseen) = fresh_call(gpu, pm, trace, faults, one, false)?;
        let restored = teseen.report.map_or(0, |rep| rep.restored);
        let at_end = admitted_l2(&teseen) > 0
            && restored > 0
            && call_twin(&e, &eseen, &te, &teseen)
            && call_rereads(&e) > 0
            && rereads(&te) == 0;
        println!(
            "evicted end: layer 2's host experts not resident, a one-step call not kept ({} \
             admitted at layer 2, {restored} restored in the twin), then {} passes: equal to the \
             twin {}, the call's experts read in again {} (twin {}); error {} {}",
            admitted_l2(&teseen),
            e.values.len(),
            call_twin(&e, &eseen, &te, &teseen),
            call_rereads(&e),
            rereads(&te),
            show(&eseen.err),
            verdict(at_end)
        );
        let none: Vec<usize> = clean_runs.iter().map(|r| rereads(r)).collect();
        let quiet = none.iter().all(|&n| n == 0);
        println!(
            "evicted none: the runs without a fault read in again {none:?} victims (want 0 each) {}",
            verdict(quiet)
        );
        Ok(at_boundary && at_pick && at_end && quiet)
    }

    /// A fresh stage-only arm whose source paces every job's staging
    /// ([`Pace`]), the pace on from the start when `on`; the pace, to turn.
    fn paced(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        on: bool,
    ) -> Result<(Run, Arc<Pace>), GateError> {
        let pace = Arc::new(Pace::new(on));
        let faults = Faults {
            pace: Some(Arc::clone(&pace)),
            ..Faults::default()
        };
        Ok((plain(gpu, pm, faults, DELAY)?, pace))
    }

    // ------------------------------------------------------- tail releases

    /// A seed map with layer 2 holding `l2` card slots (its experts `0..l2`
    /// in slot order), every other layer its `N_L` share: the tail-release
    /// clauses' own layer shape.
    fn map_with(l2: usize) -> Result<SlotMap, GateError> {
        let mut rows = vec![HOST; L * E];
        for (i, &n) in N_L.iter().enumerate() {
            let cap = if i == 0 { l2 } else { n };
            for e in 0..cap {
                rows[i * E + e] = e as u32;
            }
        }
        Ok(SlotMap::from_rows(LAYERS, E, rows)?)
    }

    /// [`cfg`] with layer 2's pinned count `pin0`.
    fn cfg_pin(delay: u64, pin0: usize) -> MachineCfg {
        MachineCfg {
            pinned: [pin0, PINNED, PINNED, 0].to_vec(),
            ..cfg(delay, DEADLINE)
        }
    }

    /// A trace of one-row, one-kept-row passes whose layer 2 routes `rows`,
    /// one row each in order, every other layer [0, 1, 2, 3]: the
    /// tail-release clauses' heat.
    fn tail_trace(rows: &[&[u32]]) -> Trace {
        Trace {
            passes: rows
                .iter()
                .map(|ids| {
                    let mut row = [[0u32, 1, 2, 3]; L];
                    row[0].copy_from_slice(ids);
                    (vec![row], 1)
                })
                .collect(),
        }
    }

    /// tail pack: layer 2 at 8 slots, pinned 1, one landed flip holding its
    /// admit in the top slot 7 (its victim the colder id 2), so the heat at
    /// the release — every pass routing 0, 1, 3, 4 and 7, never 5 or 6 —
    /// makes 5 and 6 the coldest: `release_tail(2)` demotes exactly those,
    /// moves the admit of slot 7 into 5's freed slot 5 by device copies and
    /// withdraws the top slots 6,7. Every live expert's slot bytes read back
    /// equal its source bytes, the card's map copy names no slot at or past
    /// 6 and is off the host map and the ledger by nothing (withdrawn slots
    /// included), and the pass after the release serves the moved admit from
    /// its new slot, clean. Its mutant: the pack's copies skipped (the moved
    /// slot keeps the victim's bytes).
    fn tail_pack(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let a = [0u32, 1, 3, 7];
        let b = [0u32, 1, 4, 7];
        let rows: Vec<&[u32]> = (0..9)
            .map(|p| if p % 2 == 0 { &a[..] } else { &b[..] })
            .chain([&a[..]])
            .collect();
        let trace = tail_trace(&rows);
        let mut r = start(gpu, pm, map_with(8)?, Faults::default(), cfg_pin(DELAY, 1))?;
        drive(gpu, &mut r, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let driven = r.err.is_none() && r.flips.len() == 1;
        let l = LAYERS.start;
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let released = m.release_tail(stream, &mut r.slots, l, 2)?;
        let row: Vec<SlotState> = m.ledger().row(l).unwrap_or(&[]).to_vec();
        let withdrawn = m.ledger().withdrawn(l);
        let want = vec![
            SlotState::Live(0),
            SlotState::Live(1),
            SlotState::Spare,
            SlotState::Live(3),
            SlotState::Live(4),
            SlotState::Live(7),
            SlotState::Withdrawn,
            SlotState::Withdrawn,
        ];
        let packed = released.victims == vec![5, 6]
            && released.moves == vec![(7, 7, 5)]
            && released.withdrawn == (6..8)
            && row == want
            && withdrawn == 2;
        let map = r.slots.slot(l, 7) == Some(Slot::Card(5))
            && r.slots.slot(l, 5) == Some(Slot::Host)
            && r.slots.slot(l, 6) == Some(Slot::Host);
        let mut snap = snap_alloc(stream, l)?;
        snap_fill(stream, &r.card.stacks, l, &mut snap)?;
        let mut holds = true;
        for (s, st) in row.iter().enumerate() {
            if let SlotState::Live(e) = st {
                holds &= slot_holds(stream, &snap, l, s as u32, *e)?;
            }
        }
        let machine = r.machine.as_ref().ok_or("gate_swap: no machine")?;
        let table = CardTable::read(&r.card.view, &r.slots, Some(machine), stream)?;
        let check = table.check(&r.slots, Some(machine.ledger()))?;
        let entries = &table.entries()[..E];
        let words = entries[7] == 5
            && entries[5] == HOST
            && entries[6] == HOST
            && entries.iter().all(|&e| e == HOST || e < 6)
            && (check.vs_map, check.vs_ledger, check.doubled) == (0, Some(0), 0);
        drive(gpu, &mut r, &trace, 9..10, Copies::Prompt, Hold::None)?;
        let after = r.err.is_none() && clean(&r.values) && r.values.len() == 10;
        let ok = driven && packed && map && holds && words && after;
        println!(
            "tail pack: 8 slots, a landed flip's admit at 7, the coldest 5 and 6 demoted and \
             moved {:?} (want 7: 7 to 5) {packed}; every live slot its expert's bytes {holds}; \
             withdrawn {withdrawn} (want 2), the map names slot 5 for 7 and no slot past 5, the \
             card's copy off the map and the ledger by ({}, {:?}, {}) (want 0, Some(0), 0); the \
             pass after clean {after}; error {} {}",
            released.moves,
            check.vs_map,
            check.vs_ledger,
            check.doubled,
            show(&r.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// tail withdrawn: layer 2 at 8 slots, pinned 1, no flip before the
    /// release (every pass routing 0, 1, 2, 3), so the heat makes 4 and 5
    /// the coldest: `release_tail(2)` demotes them, moves the expert of slot
    /// 6 into 4's freed slot 4 and withdraws the top slots 6,7. A later flip
    /// that wants the host expert 4 lands it in the freed slot 5, never a
    /// withdrawn 6 or 7; the reset after it returns the layer to the
    /// release's shrunk seed with 6,7 withdrawn still, and the boundary's
    /// record shows the withdrawn count. Its mutant: the withdrawn slots
    /// left `Spare`.
    fn tail_withdrawn(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let warm = [0u32, 1, 2, 3];
        let hot = [0u32, 1, 6, 4];
        let more = [0u32, 1, 2, 4];
        let rows: Vec<&[u32]> = (0..9)
            .map(|_| &warm[..])
            .chain([&hot[..]])
            .chain((0..7).map(|_| &more[..]))
            .chain((0..2).map(|_| &warm[..]))
            .collect();
        let trace = tail_trace(&rows);
        let mut r = start(gpu, pm, map_with(8)?, Faults::default(), cfg_pin(DELAY, 1))?;
        drive(gpu, &mut r, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let driven = r.err.is_none() && r.flips.is_empty();
        let l = LAYERS.start;
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let released = m.release_tail(stream, &mut r.slots, l, 2)?;
        let row: Vec<SlotState> = m.ledger().row(l).unwrap_or(&[]).to_vec();
        let want = vec![
            SlotState::Live(0),
            SlotState::Live(1),
            SlotState::Live(2),
            SlotState::Live(3),
            SlotState::Live(6),
            SlotState::Spare,
            SlotState::Withdrawn,
            SlotState::Withdrawn,
        ];
        let packed = released.victims == vec![4, 5]
            && released.moves == vec![(6, 6, 4)]
            && released.withdrawn == (6..8)
            && row == want;
        drive(gpu, &mut r, &trace, 9..17, Copies::Prompt, Hold::None)?;
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let row: Vec<SlotState> = m.ledger().row(l).unwrap_or(&[]).to_vec();
        let flip_landed = r.err.is_none()
            && r.flips.len() == 1
            && row[..6]
                == [
                    SlotState::Live(0),
                    SlotState::Live(1),
                    SlotState::Live(2),
                    SlotState::Live(3),
                    SlotState::Spare,
                    SlotState::Live(4),
                ][..]
            && row[6..] == [SlotState::Withdrawn, SlotState::Withdrawn];
        let reported = r.reports.len() >= 10
            && r.reports[9].withdrawn == 2
            && r.reports[9..].iter().all(|p| p.withdrawn == 2);
        if let Some(p) = r.reports.get(9) {
            record::residency_pass(p).print();
        }
        let rep = m.reset(stream, &mut r.slots)?;
        let row: Vec<SlotState> = m.ledger().row(l).unwrap_or(&[]).to_vec();
        let kept = rep.diff == 0
            && rep.copies == 0
            && m.ledger().withdrawn(l) == 2
            && row[6..] == [SlotState::Withdrawn, SlotState::Withdrawn];
        drive(
            gpu,
            &mut r,
            &trace,
            17..rows.len(),
            Copies::Prompt,
            Hold::None,
        )?;
        let after = r.err.is_none() && clean(&r.values) && r.values.len() == rows.len();
        let ok = driven && packed && flip_landed && reported && kept && after;
        println!(
            "tail withdrawn: the coldest 4 and 5 demoted, the expert of slot 6 moved to 4 \
             {packed}; a flip wanting the host 4 landed it in slot 5 (never a withdrawn 6 or 7) \
             {flip_landed}; the boundary's record says withdrawn={} (want 2) {reported}; the \
             reset diff {} copies {} keeps 6,7 withdrawn {kept}; {} passes clean {after}; error \
             {} {}",
            r.reports.get(9).map_or(usize::MAX, |p| p.withdrawn),
            rep.diff,
            rep.copies,
            r.values.len(),
            show(&r.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// tail floors: layer 2 at 8 slots, pinned 5, every pass routing the
    /// pinned 0, 1, 2, 3: a release of 1 takes the coldest unpinned expert
    /// (5), never a pinned one though its count ties, and keeps every pinned
    /// slot; a release of 2 is past the floor (`pinned + 1` live) and
    /// refused by name, as are a k of 0, a call open, a layer the machine
    /// takes no part in and one outside the map — each with the machine
    /// unchanged (its ledger and the host map as they stood) and unbroken.
    /// Its mutant: a coldest that admits the pinned.
    fn tail_floors(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let warm = [0u32, 1, 2, 3];
        let rows: Vec<&[u32]> = (0..9).map(|_| &warm[..]).collect();
        let trace = tail_trace(&rows);
        let mut r = start(gpu, pm, map_with(8)?, Faults::default(), cfg_pin(DELAY, 5))?;
        drive(gpu, &mut r, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let driven = r.err.is_none();
        let l = LAYERS.start;
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let ledger_was = m.ledger().clone();
        let map_was = r.slots.stage_view();
        let past = m
            .release_tail(stream, &mut r.slots, l, 2)
            .err()
            .map(|e| e.to_string());
        let zero = m
            .release_tail(stream, &mut r.slots, l, 0)
            .err()
            .map(|e| e.to_string());
        let no_part = m
            .release_tail(stream, &mut r.slots, LAYERS.end - 1, 1)
            .err()
            .map(|e| e.to_string());
        let outside = m
            .release_tail(stream, &mut r.slots, LAYERS.end + 3, 1)
            .err()
            .map(|e| e.to_string());
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let in_call = m
            .release_tail(stream, &mut r.slots, l, 1)
            .err()
            .map(|e| e.to_string());
        m.end_call(stream, &mut r.slots, true)?;
        let unchanged =
            m.ledger() == &ledger_was && r.slots.stage_view() == map_was && m.broken().is_none();
        let named = |e: &Option<String>, what: &str| e.as_deref().is_some_and(|e| e.contains(what));
        let floor = named(&past, "under the floor of 5 pinned + 1");
        let k_zero = named(&zero, "a k of 0");
        let part = named(&no_part, "takes no part");
        let out = named(&outside, "outside the machine's layers");
        let call = named(&in_call, "a prompt call is open");
        let released = m.release_tail(stream, &mut r.slots, l, 1)?;
        let unpinned = released.victims == vec![5]
            && m.ledger().withdrawn(l) == 1
            && (0u32..5).all(|e| r.slots.slot(l, e) == Some(Slot::Card(e)));
        let ok = driven && unchanged && floor && k_zero && part && out && call && unpinned;
        println!(
            "tail floors: pinned 5, a release of 2 {past:?} named the floor {floor}, a k of 0 \
             {zero:?} named {k_zero}, layer {} {no_part:?} named its no part {part}, a layer \
             outside {outside:?} named {out}, a release in a call {in_call:?} named {call}; each \
             left the machine unchanged {unchanged}; a release of 1 took the coldest unpinned \
             {:?} and no pinned slot {unpinned} {}",
            LAYERS.end - 1,
            released.victims,
            verdict(ok)
        );
        Ok(ok)
    }

    /// tail restore: after the withdrawn arm's release (victims 4 and 5, the
    /// expert of slot 6 moved to 4, the top slots 6,7 withdrawn), a restore
    /// of 3 is refused by name (2 withdrawn) and one of 1 twice turns 6 then
    /// 7 `Spare` — the lowest withdrawn first, so the withdrawn stay the
    /// row's top — the layer's capacity and its seed back, so a reset copies
    /// the seed's missing 4 and 5 into the freed slot 5 and the restored 6 —
    /// and a flip after it admits into 7; a restore with none left is
    /// refused by name. Its mutant: a restore that leaves the ledger as it
    /// was.
    fn tail_restore(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let warm = [0u32, 1, 2, 3];
        let hot7 = [0u32, 1, 2, 7];
        let rows: Vec<&[u32]> = (0..9)
            .map(|_| &warm[..])
            .chain((0..8).map(|_| &hot7[..]))
            .collect();
        let trace = tail_trace(&rows);
        let mut r = start(gpu, pm, map_with(8)?, Faults::default(), cfg_pin(DELAY, 1))?;
        drive(gpu, &mut r, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let l = LAYERS.start;
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let released = m.release_tail(stream, &mut r.slots, l, 2)?;
        let packed = released.victims == vec![4, 5] && released.moves == vec![(6, 6, 4)];
        let ledger_was = m.ledger().clone();
        let past = m.restore_tail(l, 3).err().map(|e| e.to_string());
        let unchanged = m.ledger() == &ledger_was;
        m.restore_tail(l, 1)?;
        let mid = m.restore_tail(l, 2).err().map(|e| e.to_string());
        m.restore_tail(l, 1)?;
        let row: Vec<SlotState> = m.ledger().row(l).unwrap_or(&[]).to_vec();
        let spare_again = m.ledger().withdrawn(l) == 0
            && row[6..] == [SlotState::Spare, SlotState::Spare]
            && mid.is_some();
        let none = m.restore_tail(l, 1).err().map(|e| e.to_string());
        let named = |e: &Option<String>, what: &str| e.as_deref().is_some_and(|e| e.contains(what));
        let past_named = named(&past, "3 slots to restore over 2 withdrawn");
        let mid_named = named(&mid, "2 slots to restore over 1 withdrawn");
        let none_named = named(&none, "1 slots to restore over 0 withdrawn");
        let rep = m.reset(stream, &mut r.slots)?;
        let row: Vec<SlotState> = m.ledger().row(l).unwrap_or(&[]).to_vec();
        let reseeded = rep.diff == 0
            && rep.copies == 2
            && row[..7]
                == [
                    SlotState::Live(0),
                    SlotState::Live(1),
                    SlotState::Live(2),
                    SlotState::Live(3),
                    SlotState::Live(6),
                    SlotState::Live(4),
                    SlotState::Live(5),
                ][..]
            && row[7] == SlotState::Spare;
        drive(
            gpu,
            &mut r,
            &trace,
            9..rows.len(),
            Copies::Prompt,
            Hold::None,
        )?;
        let row: Vec<SlotState> = r
            .machine
            .as_ref()
            .ok_or("gate_swap: no machine")?
            .ledger()
            .row(l)
            .unwrap_or(&[])
            .to_vec();
        let into7 = r.err.is_none()
            && r.flips.len() == 1
            && row[7] == SlotState::Live(7)
            && clean(&r.values);
        let ok = packed
            && past_named
            && unchanged
            && mid_named
            && spare_again
            && none_named
            && reseeded
            && into7;
        println!(
            "tail restore: a restore of 3 over 2 withdrawn {past:?} named {past_named} and left \
             the ledger {unchanged}; one of 1 twice turned 6 then 7 Spare {spare_again} (the \
             second over 1 withdrawn {mid:?} named {mid_named}), one with none left {none:?} \
             named {none_named}; the reset copies {} (want 2: the freed 5 and the restored 6) \
             back at the seed {reseeded}; a flip after it admitted into 7 {into7} {}",
            rep.copies,
            verdict(ok)
        );
        Ok(ok)
    }

    /// tail pages: layer 2 at 8 slots, pinned 1, every pass routing 0, 1, 2, 3, over a source whose
    /// layer-2 stacks are a page room (8 slots of 3 MiB, every page backed, slot `s` holding the
    /// word `s + 1`). `release_tail(2)` reports bytes freed equal to the pages wholly at or past
    /// slot 6 (derived here from the page and the slot), the device's free bytes grow by at least
    /// that, the room holds exactly the pages below, slots 0..6 read back their words, and every
    /// boundary after it records `withdrawn_bytes` of the same count. `restore_tail(1)` twice
    /// backs the pages of slot 6 and then of slot 7 and no others; after the reset's drain slot 7
    /// reads zero, the slots below still their words, and no byte is withdrawn. Its mutants: the
    /// machine's call to give the pages back skipped (nothing freed); the restore's call to back
    /// them skipped (the room stays short).
    fn tail_pages(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        let page = gpu.allocation_granularity()?;
        let pages = (ROOM_SLOTS * ROOM_SLOT).div_ceil(page);
        let below = |slot: usize| (slot * ROOM_SLOT).div_ceil(page);
        let (line, gone) = (6usize, (pages - below(6)) * page);
        let rooms = Arc::new(PageRooms::new(gpu)?);
        let warm = [0u32, 1, 2, 3];
        let rows: Vec<&[u32]> = (0..12).map(|_| &warm[..]).collect();
        let trace = tail_trace(&rows);
        let faults = Faults {
            rooms: Some(Arc::clone(&rooms)),
            ..Faults::default()
        };
        let mut r = start(gpu, pm, map_with(8)?, faults, cfg_pin(DELAY, 1))?;
        drive(gpu, &mut r, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let l = LAYERS.start;
        let stream = gpu.stream();
        let (free0, _) = gpu.mem_info()?;
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let released = m.release_tail(stream, &mut r.slots, l, 2)?;
        let (free1, _) = gpu.mem_info()?;
        let freed = gone > 0 && released.freed_bytes == gone as u64;
        let grew = free1 >= free0 + gone;
        let given = rooms.room.backed()? == pages * page - gone
            && rooms.room.released() == gone as u64
            && rooms.intact(gpu, line)?;
        drive(gpu, &mut r, &trace, 9..12, Copies::Prompt, Hold::None)?;
        let reported = r.reports.len() >= 10
            && r.reports[9..]
                .iter()
                .all(|p| p.withdrawn_bytes == gone as u64);
        if let Some(p) = r.reports.get(9) {
            record::residency_pass(p).print();
        }
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.restore_tail(l, 1)?;
        let after_one = pages.min(below(line).max((7 * ROOM_SLOT).div_ceil(page)));
        let one = rooms.room.backed()? == after_one * page
            && rooms.room.released() == ((pages - after_one) * page) as u64;
        m.restore_tail(l, 1)?;
        let whole = rooms.room.backed()? == pages * page && rooms.room.released() == 0;
        m.reset(stream, &mut r.slots)?;
        let zeroed = rooms.slot(gpu, 7)? == vec![0u32; ROOM_SLOT / 4] && rooms.intact(gpu, line)?;
        let unbroken = r.err.is_none()
            && r.machine
                .as_ref()
                .is_some_and(|m| m.broken().is_none() && m.ledger().withdrawn(l) == 0);
        let ok = freed && grew && given && reported && one && whole && zeroed && unbroken;
        println!(
            "tail pages: release_tail(2) freed {} B (want the {gone} B of the pages past slot \
             {line}, page {page} B) {freed}; the device's free bytes {free0} -> {free1} {grew}; the \
             room holds the {} B below and slots 0..{line} read back {given}; the boundaries after \
             it record withdrawn_bytes {} {reported}; a restore of 1 backed the pages of slot 6 \
             alone ({after_one} of {pages} pages) {one}; a second the rest {whole}; after the \
             reset's drain slot 7 reads zero and the slots below their words {zeroed}; machine \
             unbroken {unbroken} {}",
            released.freed_bytes,
            pages * page - gone,
            r.reports.get(9).map_or(u64::MAX, |p| p.withdrawn_bytes),
            verdict(ok)
        );
        Ok(ok)
    }

    /// tail fill, all or nothing: layers 2, 3 and 4 each release 2 slots (layer 2's stacks a
    /// page room, the others plain), then `fill_bytes` runs with the source failing to back layer
    /// 4's pages. Layer 2's pages are backed by then (the fill backs every layer's pages before
    /// it changes any layer's rule or ledger), and the failure gives them back: the error names
    /// the source, every layer's ledger and the rule are as the release left them, layer 2's room
    /// holds the pages it held before the fill and `released` the bytes it had given back, the
    /// machine is not broken, and the fewest and the most slots withdrawn are both 2. With the
    /// failure lifted the same call restores 2 slots on each layer: no slot withdrawn, the room
    /// whole, the machine unbroken, and a reset copies the seed. Its mutants: the fill that
    /// restores layer by layer with no rollback (the pre-cache046 `fill_bytes`: layers 2 and 3
    /// restored, layer 4 withdrawn, `withdrawn_slots` reads 0 though a layer still holds 2); the
    /// rollback skipped (the room stays backed).
    fn tail_fill_rolls_back(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
    ) -> Result<bool, GateError> {
        let page = gpu.allocation_granularity()?;
        let pages = (ROOM_SLOTS * ROOM_SLOT).div_ceil(page);
        let below = |slot: usize| (slot * ROOM_SLOT).div_ceil(page);
        let gone = (pages - below(6)) * page;
        let rooms = Arc::new(PageRooms::new(gpu)?);
        let armed = Arc::new(AtomicBool::new(false));
        let last = LAYERS.start + 2;
        let warm = [0u32, 1, 2, 3];
        let rows: Vec<&[u32]> = (0..12).map(|_| &warm[..]).collect();
        let trace = tail_trace(&rows);
        let faults = Faults {
            rooms: Some(Arc::clone(&rooms)),
            fail_restore: Some((last, Arc::clone(&armed))),
            ..Faults::default()
        };
        let mut r = start(gpu, pm, map_with(8)?, faults, cfg_pin(DELAY, 1))?;
        drive(gpu, &mut r, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        for l in LAYERS.start..=last {
            m.release_tail(stream, &mut r.slots, l, 2)?;
        }
        let ledger_was = m.ledger().clone();
        let rule_was = m.rule().clone();
        let counts = (m.withdrawn_slots(), m.withdrawn_most());
        let held_room =
            rooms.room.backed()? == pages * page - gone && rooms.room.released() == gone as u64;
        armed.store(true, Ordering::Release);
        let failed = m.fill_bytes(1 << 40).err().map(|e| e.to_string());
        let named = failed.as_deref().is_some_and(|e| {
            e.contains("Synth::restore_stacks") && e.contains(&format!("layer {last}"))
        });
        let unchanged = m.ledger() == &ledger_was
            && m.rule() == &rule_was
            && m.broken().is_none()
            && (m.withdrawn_slots(), m.withdrawn_most()) == counts;
        let given = rooms.room.backed()? == pages * page - gone
            && rooms.room.released() == gone as u64
            && rooms.intact(gpu, 6)?;
        armed.store(false, Ordering::Release);
        let filled = m.fill_bytes(1 << 40)?;
        let whole = filled.k == 2
            && filled.layers.len() == last - LAYERS.start + 1
            && (LAYERS.start..=last).all(|l| m.ledger().withdrawn(l) == 0)
            && rooms.room.backed()? == pages * page
            && rooms.room.released() == 0
            && (m.withdrawn_slots(), m.withdrawn_most()) == (0, 0);
        m.reset(stream, &mut r.slots)?;
        let unbroken = r.err.is_none() && r.machine.as_ref().is_some_and(|m| m.broken().is_none());
        let ok = held_room && counts == (2, 2) && named && unchanged && given && whole && unbroken;
        println!(
            "tail fill: layers {}..={last} released 2 slots each, the room holding {} B ({gone} B              given back, {held_room}); a fill whose backing of layer {last} fails: {failed:?} names              the source {named}; the ledger, the rule, the broken flag and the withdrawn counts              {counts:?} as the release left them {unchanged}; layer 2's room as before {given}; the              same call with the failure lifted restored {} slots on {} layers, none withdrawn, the              room whole {whole}; machine unbroken after a reset {unbroken} {}",
            LAYERS.start,
            pages * page - gone,
            filled.k,
            filled.layers.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// phases: `last_reset_phases` and `last_fill_phases` read the last call's own wall. A reset
    /// that ran reads a drain and a total; the next reset, refused for the prompt call open,
    /// reads none of it. A fill that ran (layers 2..=4 released 2 slots each, the same fill after)
    /// reads its pages backed; the next fill, refused for naming 0 bytes, reads none. Its mutant:
    /// a call that assigns its reading only when it gets to the end, which leaves the earlier
    /// call's under a refusal (what the readings were before the reset and the fill cleared them
    /// at their entry).
    fn phases_are_the_last_calls(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut r = plain(gpu, pm, Faults::default(), DELAY)?;
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.reset(stream, &mut r.slots)?;
        let ran = m.last_reset_phases();
        let reset_ran = ran.total > Duration::ZERO && ran.drains >= 1;
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let refused = m.reset(stream, &mut r.slots).err().map(|e| e.to_string());
        let said = refused
            .as_deref()
            .is_some_and(|e| e.contains("no prompt call open"));
        let reset_clear = m.last_reset_phases() == ResetPhases::default();
        let ended = m.end_call(stream, &mut r.slots, true).is_ok();

        let rooms = Arc::new(PageRooms::new(gpu)?);
        let warm = [0u32, 1, 2, 3];
        let rows: Vec<&[u32]> = (0..12).map(|_| &warm[..]).collect();
        let trace = tail_trace(&rows);
        let faults = Faults {
            rooms: Some(Arc::clone(&rooms)),
            ..Faults::default()
        };
        let mut f = start(gpu, pm, map_with(8)?, faults, cfg_pin(DELAY, 1))?;
        drive(gpu, &mut f, &trace, 0..9, Copies::Prompt, Hold::None)?;
        let m = f.machine.as_mut().ok_or("gate_swap: no machine")?;
        for l in LAYERS.start..=LAYERS.start + 2 {
            m.release_tail(stream, &mut f.slots, l, 2)?;
        }
        m.fill_bytes(1 << 40)?;
        let did = m.last_fill_phases();
        let fill_ran = did.total > Duration::ZERO && did.back_calls > 0;
        let zero = m.fill_bytes(0).err().map(|e| e.to_string());
        let zero_said = zero.as_deref().is_some_and(|e| e.contains("0 bytes"));
        let fill_clear = m.last_fill_phases() == FillPhases::default();
        let ok = reset_ran
            && said
            && reset_clear
            && ended
            && fill_ran
            && zero_said
            && fill_clear
            && r.err.is_none()
            && f.err.is_none();
        println!(
            "phases: a reset that ran read total {:?} over {} drains {reset_ran}; the next, \
             {refused:?} (the prompt call open) named {said}, reads no phase {reset_clear}, the call \
             ends {ended}; a fill that ran read total {:?} over {} backing calls {fill_ran}; the next, {zero:?} named {zero_said}, reads no phase {fill_clear} {}",
            ran.total,
            ran.drains,
            did.total,
            did.back_calls,
            verdict(ok)
        );
        Ok(ok)
    }

    fn lane_stats(run: &Run) -> Result<LaneStats, GateError> {
        Ok(run
            .machine
            .as_ref()
            .ok_or("gate_swap: no machine")?
            .lane_stats())
    }

    /// lane-b (window): c1's history with the copies prompt and every job's
    /// staging paced, so a boundary's later flips are taken while its first
    /// stages: the jobs the window opened stage under the receive lock, one
    /// at a time, and the run gives the prompt run's values and flips. A
    /// paced job can be due by the time a thread takes it, so `peak_open` is
    /// not judged here. Its mutants: the lock released before a window job's
    /// stage; the job's gate judged outside the lock.
    fn lane_window(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (mut r, _pace) = paced(gpu, pm, true)?;
        drive(gpu, &mut r, trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let st = lane_stats(&r)?;
        let most = r.reports.iter().map(|p| p.made).max().unwrap_or(0);
        let same = r.err.is_none()
            && fnvs(&r.values) == fnvs(&a.values)
            && r.flips == a.flips
            && clean(&r.values);
        let ok = same && most >= 2 && st.peak_window == 1;
        println!(
            "lane-b window: c1's history, the copies prompt, every job's staging paced {PACE:?}, \
             the most flips one boundary made {most} (want 2 or more): peak_window {} (want 1), \
             peak_open {} (not judged), jobs taken {:?}; values and flips = the prompt run's \
             {same}; error {} {}",
            st.peak_window,
            st.peak_open,
            st.taken,
            show(&r.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// lane-b (between): the trace with every boundary made ahead, every job's
    /// staging paced and [`BETWEEN`] given before each launch, so every job
    /// stages between two passes and no landing makes one due: under the
    /// `eager` word, whose flips land at the next boundary, several at once,
    /// and under c1's parameters one at a time. Its mutants: the time between
    /// two passes never said to the lane; said whatever the live delay.
    fn lane_between(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for (name, params, several) in [
            ("eager's", eager_params()?.1, true),
            ("c1's", params(DELAY), false),
        ] {
            let faults = Faults {
                pace: Some(Arc::new(Pace::new(true))),
                ..Faults::default()
            };
            let cfg = MachineCfg {
                params,
                ..cfg(DELAY, DEADLINE)
            };
            let mut r = start(gpu, pm, seed_map(&[])?, faults, cfg)?;
            drive_ahead(gpu, &mut r, trace, 0..PASSES, BETWEEN)?;
            let st = lane_stats(&r)?;
            let most = r.reports.iter().map(|p| p.made).max().unwrap_or(0);
            let late: usize = r.reports.iter().map(|p| p.late).sum();
            let as_said = match several {
                true => st.peak_open >= 2 && st.peak_window <= 1,
                false => st.peak_open == 0 && st.peak_window == 1,
            };
            let good = r.err.is_none() && clean(&r.values) && most >= 2 && late == 0 && as_said;
            println!(
                "lane-b between: {name} parameters, every boundary made ahead with {BETWEEN:?} \
                 before its launch, every job's staging paced {PACE:?}, the most flips one \
                 boundary made {most} (want 2 or more): peak_open {} (want {}), peak_window {} \
                 (want {}), late landings {late} (want 0), jobs taken {:?}; error {} {}",
                st.peak_open,
                if several { "2 or more" } else { "0" },
                st.peak_window,
                if several { "1 at most" } else { "1" },
                st.taken,
                show(&r.err),
                verdict(good)
            );
            ok &= good;
        }
        Ok(ok)
    }

    /// lane-b (due): c3's history, the window closed for the whole run, with
    /// every job's staging paced: a boundary that lands two flips or more
    /// makes their jobs due at once, and the lane stages them on several
    /// threads at once; every landing is late and the values are the prompt
    /// run's. Its mutant: one lane thread (`peak_open` 1).
    fn lane_due(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let (mut h, _pace) = paced(gpu, pm, true)?;
        drive(gpu, &mut h, trace, 0..PASSES, Copies::Held, Hold::None)?;
        let st = lane_stats(&h)?;
        let late: usize = h.reports.iter().map(|p| p.late).sum();
        let most = h.reports.iter().map(|p| p.landed).max().unwrap_or(0);
        let same = h.err.is_none()
            && fnvs(&h.values) == fnvs(&a.values)
            && clean(&h.values)
            && late == h.slot_moves;
        let ok = same && most >= 2 && st.peak_open >= 2;
        println!(
            "lane-b due: c3's history, the window closed all run, every job's staging paced \
             {PACE:?}, the most flips one boundary landed {most} (want 2 or more): peak_open {} \
             (want 2 or more), peak_window {}, jobs taken {:?}; late landings {late} of {}, values \
             = the prompt run's {same}; error {} {}",
            st.peak_open,
            st.peak_window,
            st.taken,
            h.slot_moves,
            show(&h.err),
            verdict(ok)
        );
        Ok(ok)
    }

    /// lane-a and lane-b (flush): c7's arm, driven unpaced to the last
    /// boundary that made flips, then reset under a closed window with every
    /// job's staging paced: the reset's seed copies stage under its flush on
    /// two lane threads or more (lane-a) and several at once (lane-b), every
    /// layer back at its seed, and the trace after it gives the fresh run's
    /// values. Its mutant: one lane thread (one thread takes every job,
    /// `peak_open` 1).
    fn lane_flush(
        gpu: &Gpu,
        pm: &probe_kernels::LoadedModule,
        trace: &Trace,
        a: &Run,
    ) -> Result<bool, GateError> {
        let &(b_last, _) = a.flips.last().ok_or("gate_swap: the run made no flip")?;
        let (mut r, pace) = paced(gpu, pm, false)?;
        drive(
            gpu,
            &mut r,
            trace,
            0..b_last as usize + 1,
            Copies::Prompt,
            Hold::None,
        )?;
        let driven = r.err.is_none();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        let before = m.lane_stats();
        let window = m.window();
        window.store(0, Ordering::Release);
        pace.set(true);
        let reset = m.reset(gpu.stream(), &mut r.slots);
        pace.set(false);
        window.store(1, Ordering::Release);
        let after = m.lane_stats();
        let rep = match reset {
            Ok(rep) => rep,
            Err(e) => {
                println!("lane-a reset after boundary {b_last}: {e} FAIL");
                return Ok(false);
            }
        };
        let took: Vec<u64> = after
            .taken
            .iter()
            .zip(&before.taken)
            .map(|(x, y)| x - y)
            .collect();
        let threads = took.iter().filter(|&&n| n > 0).count();
        r.values.clear();
        r.flips.clear();
        drive(gpu, &mut r, trace, 0..40, Copies::Prompt, Hold::None)?;
        let again = r.err.is_none() && fnvs(&r.values) == fnvs(&a.values[..40]);
        let lane_a = driven && rep.diff == 0 && rep.copies >= 16 && threads >= 2 && again;
        let lane_b = after.peak_open >= 2;
        println!(
            "lane-a flush: a reset after boundary {b_last} under a closed window, every job's \
             staging paced {PACE:?}: {} seed copies (want 16 or more), diff {}, jobs taken per \
             lane thread {took:?} ({threads} threads took one, want 2 or more); 40 passes after it \
             = the fresh run's {again} {}",
            rep.copies,
            rep.diff,
            verdict(lane_a)
        );
        println!(
            "lane-b flush: the same reset: peak_open {} (want 2 or more; {} before it), \
             peak_window {} {}",
            after.peak_open,
            before.peak_open,
            after.peak_window,
            verdict(lane_b)
        );
        Ok(lane_a && lane_b)
    }

    /// lane-c: no stale sum when a ring slot is taken again. A call's pick
    /// of six admits (s6's counts, more jobs than the ring holds) with the
    /// machine's copy stream held from before the pick: the lane stages the
    /// first ring's worth while their copies wait, and the jobs that take
    /// those ring slots again wait for each slot's copy to drain; after the
    /// release every admitted slot holds its admit's bytes. Its mutant: the
    /// drained wait skipped (a later job's bytes overwrite an earlier one's
    /// in its ring slot before that one's copy reads them).
    fn lane_reuse(gpu: &Gpu, pm: &probe_kernels::LoadedModule) -> Result<bool, GateError> {
        const WANT: [u32; 6] = [20, 21, 22, 23, 24, 25];
        let layer = LAYERS.start;
        let faults = Faults {
            all_resident: true,
            ..Faults::default()
        };
        let mut r = plain(gpu, pm, faults, DELAY)?;
        if let Some(e) = &r.err {
            return Err(format!("gate_swap: lane-c's machine: {e}").into());
        }
        let flags = HostFlags::new(gpu.context(), 1)?;
        let stream = gpu.stream();
        let m = r.machine.as_mut().ok_or("gate_swap: no machine")?;
        m.boundary(stream, &mut r.slots)?;
        m.begin_call(stream, CallCfg { floor: 1 })?;
        let mut counts = vec![0u32; E];
        for (k, &e) in WANT.iter().enumerate() {
            counts[e as usize] = 10 - k as u32;
        }
        flags.clear(0)?;
        flags.enqueue_wait(m.copy_stream(), 0)?;
        let pick = m.call_pick(
            stream,
            &mut r.slots,
            layer,
            &counts,
            (usize::MAX, Victims::Resident),
        );
        std::thread::sleep(HOLD_SETTLE);
        // Every path out raises the flag before the pick's error is read.
        flags.raise(0)?;
        let pick = pick?;
        let admits: Vec<(u32, u32)> = WANT
            .iter()
            .filter_map(|&e| match r.slots.slot(layer, e) {
                Some(Slot::Card(s)) => Some((s, e)),
                _ => None,
            })
            .collect();
        stream.wait(m.call_landed(layer)?)?;
        let mut snap = snap_alloc(stream, layer)?;
        snap_fill(stream, &r.card.stacks, layer, &mut snap)?;
        let mut holds = 0usize;
        for &(s, e) in &admits {
            holds += usize::from(slot_holds(stream, &snap, layer, s, e)?);
        }
        for l in LAYERS {
            m.call_reader(l, stream)?;
        }
        let ended = m.end_call(stream, &mut r.slots, true).is_ok();
        let ok = pick.admitted == WANT.len()
            && admits.len() == WANT.len()
            && WANT.len() > RING_SLOTS
            && holds == WANT.len()
            && ended;
        println!(
            "lane-c ring slot reuse: a pick of {} admits through {RING_SLOTS} ring slots, the copy \
             stream held {HOLD_SETTLE:?} while the lane staged: admitted slots holding their \
             admit's bytes after the release {holds} of {}, call ends {ended} {}",
            pick.admitted,
            admits.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        if !set_leak_sink(note_leak) {
            return Err("gate_swap: a leak sink was set before the gate's".into());
        }
        let gpu = Gpu::new()?;
        // SAFETY: the module is this binary's own, loaded once into the
        // card's context before any launch.
        let pm = unsafe { bloomery_gpu::shared_module!(probe_kernels, gpu.context())? };
        let trace = trace();
        println!(
            "gate_swap: layers {LAYERS:?} of {E} experts, top-{K}, card slots {N_L:?}, parts \
             {PART_BYTES:?} B, {PASSES} passes, rule every 2 cap 6 margin 1 min 2 decay 0.9, one \
             spare, delay {DELAY}, {PINNED} pinned"
        );
        let mut a = plain(&gpu, &pm, Faults::default(), DELAY)?;
        drive(&gpu, &mut a, &trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let mut b = plain(&gpu, &pm, Faults::default(), DELAY)?;
        drive(&gpu, &mut b, &trace, 0..PASSES, Copies::Prompt, Hold::None)?;
        let mut h = plain(&gpu, &pm, Faults::default(), DELAY)?;
        drive(&gpu, &mut h, &trace, 0..PASSES, Copies::Held, Hold::None)?;

        let mut ok = c1(&a, &b, &h);
        ok &= c2(&gpu, &pm, &trace, &a)?;
        ok &= c3(&a, &h);
        ok &= c3_engine(&gpu, &pm, &trace, &a)?;
        ok &= c3_event(&gpu, &pm, &trace)?;
        ok &= c5(&[&a, &b, &h]);
        ok &= c6(&trace, &a)?;
        ok &= clock(&gpu, &pm, &trace)?;
        ok &= eager(&gpu, &pm, &trace)?;
        ok &= pinned(&a);
        ok &= priority(&gpu, &a)?;
        record::residency_pass(&a.reports.last().copied().unwrap_or_default()).print();
        ok &= c7(&gpu, &pm, &trace, &a)?;
        ok &= reseed(&gpu, &pm, &trace, &a)?;
        ok &= tier(&gpu, &pm, &trace, &a)?;
        ok &= staging_failure(&gpu, &pm, &trace, &a)?;
        ok &= tally_clause(&gpu, &pm, &trace)?;
        ok &= ahead(&gpu, &pm, &trace, &a)?;
        ok &= keep_clause(&gpu)?;
        ok &= broken(&gpu, &pm, &trace, &a)?;
        ok &= panic_clause(&gpu, &pm, &trace, &a)?;
        ok &= fault_code()?;
        ok &= stall(&gpu, &pm, &trace)?;
        ok &= placement(&gpu, &pm)?;
        ok &= hints(&gpu, &pm, &trace)?;
        ok &= lane_window(&gpu, &pm, &trace, &a)?;
        ok &= lane_between(&gpu, &pm, &trace)?;
        ok &= lane_due(&gpu, &pm, &trace, &a)?;
        ok &= lane_flush(&gpu, &pm, &trace, &a)?;
        ok &= lane_reuse(&gpu, &pm)?;
        let light = queue(&gpu, &pm, &trace, &a, LIGHT)?;
        ok &= light;
        if light {
            ok &= queue(&gpu, &pm, &trace, &a, INFLATE)?;
        } else {
            println!(
                "queue (heavy): not run — the light arm failed, and the heavy arm would block the \
                 process on the same defect FAIL"
            );
        }
        ok &= dropq(&gpu, &pm, &trace, &a)?;
        ok &= dropq_tier(&gpu, &trace, &a)?;
        ok &= dropq_free(&gpu, &pm, &trace, &a)?;
        ok &= s1_s3(&gpu, &pm, &trace)?;
        ok &= s2(&gpu, &pm, &trace)?;
        ok &= s4(&gpu, &pm, &trace)?;
        ok &= s5(&gpu, &pm)?;
        ok &= s6(&gpu, &pm)?;
        ok &= s8(&gpu, &pm)?;
        ok &= s9(&gpu, &pm)?;
        ok &= s10(&gpu, &pm, &trace)?;
        ok &= s10_closed(&gpu, &pm, &trace)?;
        ok &= s11(&gpu, &pm, &trace)?;
        ok &= s12(&gpu, &pm, &trace)?;
        ok &= s13(&gpu, &pm, &trace)?;
        ok &= s14(&gpu, &pm, &trace)?;
        ok &= s7_pick(&gpu, &trace)?;
        ok &= s7_after(&gpu)?;
        ok &= s7_boundary(&gpu, &pm, &trace, &a)?;
        ok &= s7_load(&gpu, &pm)?;
        ok &= evicted(&gpu, &pm, &trace, &a, &[&a, &b, &h])?;
        ok &= tail_pack(&gpu, &pm)?;
        ok &= tail_withdrawn(&gpu, &pm)?;
        ok &= tail_floors(&gpu, &pm)?;
        ok &= tail_restore(&gpu, &pm)?;
        ok &= tail_pages(&gpu, &pm)?;
        ok &= tail_fill_rolls_back(&gpu, &pm)?;
        ok &= phases_are_the_last_calls(&gpu, &pm)?;
        drop((a, b, h));
        let all: Vec<LeakReason> = leaks()?.iter().map(|l| l.reason).collect();
        let only_stall = all == [LeakReason::Join];
        println!(
            "leaks: every machine dropped, leaks reported {all:?} (want the stall arm's [Join] \
             alone) {}",
            verdict(only_stall)
        );
        ok &= only_stall;

        if ok {
            println!(
                "gate_swap: PASS — the same history gives the same values and flips whatever the \
                 copies' timing, equal to a static replay of its card sets and to an independent \
                 rule over the kept rows; late copies are waited for by the engine stream, and a \
                 copy into a freed slot by the boundary before it; the host and card maps never \
                 serve an id twice or not at all; a reset with flips in flight returns to the \
                 seed; tier entries never move; a staging failure, a panic, a broken machine, a \
                 bad tally and a host wait past its deadline are each a \
                 named error, and a dropped machine leaves no copy waiting on the card; an owner \
                 that syncs or frees after its machine, and the host tier itself, drop within \
                 the machine's deadline (dropq), and a plain free against a queued copy is named \
                 (dropq free); pinned seed experts never move; a prompt call's picks equal a static replay of their card sets, land before any read, move the host map at the pick, refuse a victim the host cannot serve and take a floor raised between two picks at the next, and a pick's landing batches each name their own admits and each land behind their own event; a pick's wait for the lane returns at the call's backlog bound and its `staged_us` reads the wall to the staging of its layer's last job; a call's end copies its way back under the same bound and waits for its last copy, its copies staging under the call's flush whatever the window says; a call's walk returns each layer after its last read, its copies behind that read, its words back to the call's start only once the engine stream has waited for them, with the end's picks and end state, and no pick or read of a layer after its return; a call whose pick's bytes failed to stage is refused at its next pick or its end; a victim whose pages the page cache let go is read in again and counted at a boundary, a pick and a call's end; one still not resident skips the pick through the tier, and goes to the host counted and followed at a boundary, the load, a reset and a call's end; the lane stages the jobs the window opened one at a time and those a flush or a landing opened on several threads at once, and a ring slot taken again waits for its last copy."
            );
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
