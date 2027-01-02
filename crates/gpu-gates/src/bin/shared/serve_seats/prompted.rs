//! What a hybrid seat's hooks answer over a body on the common prompt walk ([`PromptBody`]) and the common
//! tier rooms ([`TierRooms`]), whatever its attention: how many units a walk plans for, the reserve given
//! back to the experts where the bulk prompt cannot run, the expert stream's ring and its line, a long
//! prompt's note and record, the K/V rooms' give-back, and the prompt cache and its files over a body that
//! can be cut at its checkpoints alone ([`PointBody`]). A family's hook ([`super::hybrid::Family`]) is
//! one call into this file with its own facts beside it.

use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use bloomery_gpu::checkpoint::Marked;
use bloomery_gpu::checkpoint::bytes::{Put, Take};
use bloomery_gpu::checkpoint::pointed::{
    PointBody, PointSeq, seq_put, seq_restore, seq_resume_prefix, seq_save, seq_save_bytes,
    seq_take,
};
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::xstream::XStreamBody;
use bloomery_gpu::model::ChainBody;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::{ElasticBody as _, GpuError, GpuModel, KvGiveback};
use bloomery_gpu_deepseek41::prompt_body::{self, PromptBody};
use bloomery_gpu_gates::bind::{Cached, PutBack, byte_failure, put_back};
use bloomery_gpu_gates::generate::Place;
use bloomery_gpu_gates::{GateError, record};
use bloomery_levers::Levers;
use model::placement::Plan;
use serve::{Saved, StateError};

use super::tiered::PromptKeep;
use super::xstream_rule::{Stage, plans_ring, xstream_rule};

/// The units a walk runs in a load with no bulk prompt: one, whose host pass more would not speed, or the
/// lever's under the expert stream, which copies less a row the more rows share a copy.
fn without_bulk(levers: &Levers) -> usize {
    match levers.xstream() {
        Some("split") => levers.prefill_group(),
        _ => 1,
    }
}

/// The units a walk plans for: `BLOOMERY_PREFILL_GROUP`; unset, the bulk prompt's walk of `bulk`, or
/// [`without_bulk`]'s where a lever keeps the bulk prompt off (its own, or a residency of `off`, whose
/// slots it borrows).
pub fn group(levers: &Levers, bulk: usize) -> usize {
    let off = levers.bulk_prompt() == Some(false) || levers.residency() == Some("off");
    match levers.prefill_group_set() {
        Some(g) => g,
        None if off => without_bulk(levers),
        None => bulk,
    }
}

/// Where the plan's card experts cannot lend a bulk prompt its segments (`short` says why), the units
/// reserved for its walk are experts instead, but [`without_bulk`]'s; the load line says whether that load
/// runs it. A set lever keeps its reserve.
pub fn narrower<'a>(
    levers: &Levers,
    now: PromptKeep,
    plan: impl FnOnce() -> Option<(Plan<'a>, bool)>,
    short: impl FnOnce(&Plan<'a>) -> Result<Option<String>, GpuError>,
) -> Result<Option<(PromptKeep, String)>, GateError> {
    let group = without_bulk(levers);
    let set = levers.prefill_group_set().is_some() || levers.bulk_prompt().is_some();
    if set || now.group <= group {
        return Ok(None);
    }
    let why = match plan() {
        Some((_, false)) => Some("no residency machine to borrow slots from".to_owned()),
        Some((plan, true)) => short(&plan)?,
        None => Some("no plan holds them".to_owned()),
    };
    Ok(why.map(|why| {
        let why = format!(
            "bulk prompt: planned without its walk of {} units: {why}",
            now.group
        );
        (PromptKeep { group, ..now }, why)
    }))
}

/// Whether the plan keeps the stream's ring out of the expert budget: where the lever asks for the stream.
/// Unset, the ring's room holds experts, which a step reads.
pub fn ring(levers: &Levers, place: Place) -> bool {
    let off = levers.residency() == Some("off");
    levers.xstream().is_some() && plans_ring(levers.xstream(), Stage::of(place), off)
}

/// The expert stream of the opened load `m` by the common rule, and its bulk prompt armed; the line of both.
pub fn stream<B: PromptBody + XStreamBody>(
    m: &mut GpuModel<B>,
    name: &'static str,
    set: Option<&str>,
    (place, residency): (Place, Residency),
) -> Result<Option<String>, GateError> {
    let (gpu, w, body) = m.body_parts(name)?;
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    // First, so that the ring pass's buffers are made once, at the larger of the two rings.
    let bulk = body.arm_bulk(gpu, w, (levers.bulk_prompt(), levers.bulk_share()))?;
    let line = match set {
        Some(_) => xstream_rule(gpu, body, set, Stage::of(place), residency)?,
        None => format!(
            "xstream={} (unset: its ring's room holds experts)",
            body.xstream_word()
        ),
    };
    let least = body.bulk_least().map(|n| format!(" least={n}"));
    Ok(Some(format!("{line} {bulk}{}", least.unwrap_or_default())))
}

/// The fewest ids of a prompt call the load runs as parts ([`prompt_body::part_ids`]).
pub fn prompt_passes<B: PromptBody>(m: &GpuModel<B>, name: &'static str) -> Option<NonZeroUsize> {
    prompt_body::part_ids(m.body(name).ok()?).and_then(NonZeroUsize::new)
}

/// Where the next part of the call of slot `slot` ends ([`prompt_body::prompt_part`]); the body was told the
/// call's message starts.
pub fn prompt_part<B: PromptBody + Marked>(
    m: &mut GpuModel<B>,
    slot: usize,
    (call, at): (Range<u32>, u32),
) -> Result<usize, GateError> {
    Ok(prompt_body::prompt_part(m, slot, (call, at))? as usize)
}

/// Why long prompts stopped streaming whole layers, said once.
pub fn prompt_note<B: PromptBody>(
    m: &mut GpuModel<B>,
    name: &'static str,
) -> Result<Option<String>, GateError> {
    let went = m.body_parts(name)?.2.bulk_went();
    Ok(went.map(|why| {
        format!("bulk prompt: long prompts share the experts with the host from here: {why}")
    }))
}

/// The call's bulk walks (`stat bulk`).
pub fn prompt_stat<B: PromptBody>(
    m: &mut GpuModel<B>,
    name: &'static str,
) -> Result<Option<record::Record>, GateError> {
    let took = m.body_parts(name)?.2.take_bulk();
    Ok(took.map(|t| {
        let us = |d: Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
        let s = t.share.unwrap_or_default();
        record::Record::new(&record::STAT_BULK)
            .u("ids", t.ids as u64)
            .u("experts", t.lane.experts)
            .u("bytes", t.lane.bytes)
            .u("fill_us", t.lane.fill_us)
            .u("asleep_us", t.lane.asleep_us)
            .u("open_us", us(t.open))
            .u("walk_us", us(t.walk))
            .u("back_us", us(t.back))
            .u("map_fits", t.lane.maps.fits)
            .u("map_pages", t.lane.maps.pages)
            .u("map_gone", t.lane.maps.gone)
            .u("map_us", t.lane.maps.us)
            .u("split_layers", s.layers)
            .u("idle", s.idle)
            .u("hosted", s.hosted)
            .u("host_slots", s.host_slots)
            .u("wait_us", s.wait_us)
            .u("split_us", s.split_us)
            .u("serve_us", s.serve_us)
    }))
}

/// `--kv-giveback` on the body before serving.
pub fn set_kv_giveback<B: ChainBody + TierRooms>(
    m: &mut GpuModel<B>,
    name: &'static str,
    mode: KvGiveback,
) -> Result<(), GateError> {
    let body = m.body_parts(name)?.2;
    TierRooms::set_kv_giveback(body, mode).map_err(|e| format!("--kv-giveback reset: {e}").into())
}

/// The bytes resets gave back since the load.
pub fn gave_back_bytes<B: ChainBody + TierRooms>(
    m: &GpuModel<B>,
    name: &'static str,
) -> Option<u64> {
    let body = m.body(name).ok()?;
    Some(TierRooms::kv_giveback_stats(body).fill_bytes)
}

/// A reset's give-back records.
pub fn note_giveback<B: ChainBody + TierRooms>(
    m: &mut GpuModel<B>,
    name: &'static str,
    wall: Duration,
) -> Result<(), GateError> {
    let body = m.body_parts(name)?.2;
    let moves = body.take_moves();
    let stats = TierRooms::kv_giveback_stats(body);
    super::elastic::note_giveback(wall, &moves, &stats, &TierRooms::kv_giveback_phases(body));
    Ok(())
}

// The prompt cache of a body cut at its checkpoints: what a session switched away from is held as, and the
// files it goes to.

/// The host bytes a snapshot of the sequence would hold.
pub fn snapshot_size<B: PointBody>(m: &mut GpuModel<B>) -> Result<Option<u64>, GateError> {
    Ok(Some(seq_save_bytes(m)?))
}

/// The sequence state ([`seq_save`]) as the prompt cache holds it, taken on the request path.
pub fn snapshot<B: PointBody>(m: &mut GpuModel<B>) -> Result<Arc<dyn Saved>, GateError> {
    let state = Cached::<PointSeq<B>, ()>::landed(seq_save(m)?, ());
    Ok(Arc::new(state.with_put(put_seq)))
}

/// The first `n` positions `state` can be cut to, put back after the model's reset ([`seq_resume_prefix`]);
/// the positions the model holds.
pub fn resume_prefix<B: PointBody>(
    m: &mut GpuModel<B>,
    state: &dyn Saved,
    n: usize,
) -> Result<usize, GateError> {
    let n = u32::try_from(n).unwrap_or(u32::MAX);
    put_back(&mut Selected(m), state, B::WHAT, |g, body| {
        seq_resume_prefix(g.0, body, n)
    })
}

/// A cache file entry's bytes ([`put_seq`]'s) read for this load, the model untouched
/// ([`Cached::read_entry`]): refused by name for a state of another model, card or context too.
pub fn read_saved<B: PointBody>(
    m: &mut GpuModel<B>,
    state: Vec<u8>,
    n_tokens: usize,
) -> Result<Arc<dyn Saved>, StateError> {
    Cached::<PointSeq<B>, ()>::read_entry(&state, n_tokens, |r| seq_take(m, r), put_seq)
}

/// The sequence written to `out` straight from the card and the checkpoints' slots ([`seq_put`]), the model
/// unchanged; the bytes written.
pub fn save_state<B: PointBody>(
    m: &mut GpuModel<B>,
    out: &mut dyn Write,
) -> Result<u64, StateError> {
    let mut w = Put::new(out);
    seq_put(m, &mut w).map_err(byte_failure)?;
    w.flush().map_err(byte_failure)?;
    Ok(w.bytes())
}

/// The state [`save_state`] wrote, put into the model as it is read ([`seq_restore`]); the positions
/// restored.
pub fn restore_state<B: PointBody>(
    m: &mut GpuModel<B>,
    input: &mut dyn Read,
) -> Result<usize, StateError> {
    let mut r = Take::new(input);
    Ok(seq_restore(m, &mut r).map_err(byte_failure)? as usize)
}

/// The model a state is put back on, reset before the put.
struct Selected<'m, B: PointBody>(&'m mut GpuModel<B>);

impl<B: PointBody> PutBack for Selected<'_, B> {
    type Body = PointSeq<B>;
    type Side = ();

    fn takes(&self, _side: &()) -> Result<(), GateError> {
        Ok(())
    }

    fn reset_selected(&mut self) -> Result<(), GateError> {
        Ok(self.0.reset()?)
    }

    fn unpark(&mut self, _side: &()) -> Result<(), GateError> {
        Ok(())
    }
}

/// A cached state in its byte form, which [`read_saved`] reads back.
fn put_seq<B: PointBody>(
    body: &PointSeq<B>,
    _side: &(),
    out: &mut dyn Write,
) -> Result<u64, StateError> {
    let mut w = Put::new(out);
    body.put(&mut w).map_err(byte_failure)?;
    w.flush().map_err(byte_failure)?;
    Ok(w.bytes())
}
