//! Mistral 5's prompt calls on the common host streaming
//! ([`PromptStream`](bloomery_gpu::host::prompt_stream::PromptStream), the `BLOOMERY_XSTREAM`
//! lever): the body hands the common owners its own facts as data and holds no stream code of its
//! own.
//!
//! A call opens inside the residency pass its boundary opened ([`Body::prompt`]); each unit of the
//! pass is one walk of one unit ([`super::placed::walk_pass`]). At a hosted block's shadow the walk
//! picks ([`PromptStream::unit_pick`](bloomery_gpu::host::prompt_stream::PromptStream::unit_pick)):
//! the residency machine moves the host experts the unit's rows route to at least
//! [`M5_ADMIT_FLOOR`] times into the card's stacks, in place of their coldest residents, and the
//! host's union leaves them out. The card's slots then run under the moved map, behind every
//! landing batch's event. The pick stays for the decode after a call at position 0 and returns to
//! the call's start otherwise ([`Body::stream_begin`]).
//!
//! `split` is refused in the form refusal the unset rule falls back from to `admit`: the stream's
//! ring runs a streamed expert's slots as the common ring pass, which has no form for this
//! family's ungated clamped relu² experts (its MXFP4 blocks the route GEMM now reads, the
//! clamped square between the two matrices it does not).
//!
//! With both levers unset a placed load runs the machine and `admit` ([`residency_at`],
//! [`xstream_word`]): the speed levers are on by default where they damage no quality, and this
//! pair's prompt is the real gate's `admit` arm's (its logits in the pass and the reference bands).

use bloomery_gpu::host::swap::{CallPick, CallReport, Residency};
use bloomery_gpu::host::xstream::{XMode, XSTREAM_FORM, XStreamBody};
use bloomery_gpu::{Gpu, GpuError};
use bloomery_levers::ResidencyAt;
use cuda_core::CudaStream;

use super::Body;

/// The word an unset `BLOOMERY_RESIDENCY` runs on a load the machine serves: the common rule's quick
/// set (`bloomery_gpu::host::swap::Residency::params`). A block routes ten of 512 experts a token and
/// moves one in 3.3 MB, so the set that follows the text pays for its copies.
pub const RESIDENCY_SERVING: &str = bloomery_levers::RESIDENCY_SERVING_QUICK;

/// What decides `BLOOMERY_RESIDENCY` unset on a placed load with passes of `rows` rows
/// ([`bloomery_levers::Levers::residency_at`], then the pair rule over the plan,
/// `bloomery_levers::residency_at_plan`): the serving word ([`RESIDENCY_SERVING`]; a placed load is
/// the placement the machine runs over), `off` where the load feeds its prompt as steps (passes of one
/// row: each id would end a pass the rule counts) and, `fixed`, beside a check that compares two
/// walks bit for bit (`--draft-check`, `--mtp-check`), whose placement must not move between them.
#[must_use]
pub fn residency_at(rows: usize, fixed: bool) -> ResidencyAt {
    ResidencyAt {
        serving_place: !fixed,
        prefill_steps: rows <= 1,
        ..ResidencyAt::FIXED
    }
}

/// The prompt stream's word a placed load runs (`BLOOMERY_XSTREAM`): as set; unset, `admit`
/// under a residency machine on a load with passes of more than one row, `off` otherwise (the
/// pick moves the machine's pool, and a load that steps its prompt has no walk to pick in). Not
/// the common rule's `split`: the family's ring pass has no form ([`ring_refusal`]).
/// PIN(2026-12-18): `admit` read 1,718 / 2,023 / 2,248 tok/s at 1k / 4k / 16k ids against 894 /
/// 904 / 895 off, and decode 103.3 / 109.2 against 93.9 / 96.6 (p32 / p4096), RTX 5090, a
/// `--write-split` copy, lease (`docs/cards/m5stream-pp-admit.card`, `m5stream-tg.card`).
#[must_use]
pub fn xstream_word(set: Option<&'static str>, residency: Residency, rows: usize) -> &'static str {
    set.unwrap_or(if residency == Residency::Off || rows <= 1 {
        "off"
    } else {
        "admit"
    })
}

/// The least count of a unit's rows a pick admits a host expert at, this family's own floor (the
/// common `ADMIT_FLOOR`, 32, is for a family that gives none). An admit moves an expert for the
/// rest of the call: one expert's copy (3,342,336 bytes, 128.6 us at the 5090's Gen4 lane) against
/// the host union's 9.25 us an expert and 6.8 us a column breaks even near 18 columns in one unit
/// [derived], and an admitted expert serves the call's later units too, so the floor sits under one
/// unit's break-even; lower, the lane's backlog and the pick's host time take the gain back.
/// PIN(2026-12-18): 16, the fastest of 8, 16 and 32 in looks of a 4096-id prompt at 384 rows (RTX
/// 5090, a `--write-split` copy, untimed): 1,676 / 1,940 / 1,532 tok/s against 880 with the
/// stream off; at 8 the backlog was 87 ms and the picks' host time 174 ms.
const M5_ADMIT_FLOOR: u32 = 16;

/// Why `split` is refused: the stream's ring runs a streamed expert as the common ring pass, a
/// gated pair of GEMMs with no form for an ungated clamped relu² expert. The form refusal
/// ([`XSTREAM_FORM`]) is the one the unset rule reads as "no ring for this layout" and answers
/// with `admit`; nothing is reserved or started when it is returned.
fn ring_refusal() -> GpuError {
    GpuError::shape(
        XSTREAM_FORM,
        "mistral5 routed experts are ungated clamped relu² pairs, which the ring pass has no form \
         for, so the expert stream has no ring for them; `admit` moves them into the card's stacks",
    )
}

impl Body {
    /// Open the prompt call's streaming over `n` ids from position `start`
    /// ([`PromptStream::begin`](bloomery_gpu::host::prompt_stream::PromptStream::begin), every
    /// unit of the pass a walk of a placed load): whether the call returns to its start, which is
    /// a call that continues a sequence holding decode heat. `false` and nothing more on a
    /// whole-card load or while the lever is off, which leaves the rule's heat as the steps made
    /// it.
    pub(crate) fn stream_begin(
        &mut self,
        stream: &CudaStream,
        n: usize,
        start: u32,
    ) -> Result<bool, GpuError> {
        if self.xs.stream.mode() == XMode::Off {
            return Ok(false);
        }
        let blocks = self.walk.len();
        let Some(p) = self.placed.as_mut() else {
            return Ok(false);
        };
        // Read once: the call keeps no row, so the history does not move until its end.
        let history = p.shell.hybrid.call_history(start);
        self.xs.stream.begin(
            &mut p.shell.hybrid,
            stream,
            true,
            n,
            start as usize + n,
            history,
            M5_ADMIT_FLOOR,
            0.0,
            blocks,
        )?;
        Ok(history)
    }

    /// End the prompt call's streaming
    /// ([`PromptStream::end`](bloomery_gpu::host::prompt_stream::PromptStream::end)), its
    /// placement `kept` for the decode after it; nothing on a whole-card load or a call that did
    /// not stream.
    pub(crate) fn stream_end(&mut self, stream: &CudaStream, kept: bool) -> Result<(), GpuError> {
        match self.placed.as_mut() {
            Some(p) => self.xs.stream.end(&mut p.shell.hybrid, stream, kept),
            None => Ok(()),
        }
    }

    /// The last streaming prompt call's picks, each with its walk, and its end; empty and `None`
    /// after a call that did not stream. Taken
    /// ([`PromptStream::take_pick_records`](bloomery_gpu::host::prompt_stream::PromptStream::take_pick_records)):
    /// a second read is empty.
    pub fn take_stream_records(&mut self) -> (Vec<(usize, CallPick)>, Option<CallReport>) {
        self.xs.stream.take_pick_records()
    }
}

impl XStreamBody for Body {
    /// What the next prompt calls move (`BLOOMERY_XSTREAM`): `off` until set here. `Split` is
    /// refused in the form refusal ([`ring_refusal`]) before anything starts. Refused by name:
    /// `admit` or `split` on a load opened with passes of one row (no walk to pick in) or on a
    /// whole-card load, with no residency machine, and any change while a call streams.
    fn set_xstream(&mut self, gpu: &Gpu, mode: XMode) -> Result<(), GpuError> {
        const WHAT_S: &str = "mistral5::Body::set_xstream";
        if mode != XMode::Off && self.hosted.is_none() {
            return Err(GpuError::State {
                what: WHAT_S,
                missing: "a placed load opened with passes of more than one row (the walks the \
                          stream serves)",
            });
        }
        let tier = self.placed.as_mut().map(|p| &mut p.shell.hybrid);
        self.xs
            .set_xstream(tier, (gpu, WHAT_S), mode, |_| Err(ring_refusal()))
    }

    /// The load line's `xstream=` word
    /// ([`PromptStream::word`](bloomery_gpu::host::prompt_stream::PromptStream::word)); the mode
    /// alone on a whole-card load.
    fn xstream_word(&self) -> String {
        match &self.placed {
            Some(p) => self.xs.stream.word(&p.shell.hybrid),
            None => self.xs.stream.mode().word().to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use bloomery_gpu::GpuError;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::host::xstream::XSTREAM_FORM;
    use bloomery_levers::{ResidencyWhy, residency_unset};

    use super::{RESIDENCY_SERVING, residency_at, ring_refusal, xstream_word};

    /// Both levers unset, a placed load with passes runs the serving word and `admit`; a load that
    /// steps its prompt and a bit-for-bit check run `off`; a set word is the set word. Mutants:
    /// `residency_at` reading `serving_place: false` (every unset load `off`), `xstream_word`
    /// answering `off` unset (the stream never on by default) or `admit` at one row.
    #[test]
    fn unset_levers_run_the_machine_and_admit_on_a_load_with_passes() {
        let on = residency_unset(residency_at(384, false)).serving(RESIDENCY_SERVING);
        assert_eq!((on.word, on.why), (RESIDENCY_SERVING, ResidencyWhy::Place));
        let steps = residency_unset(residency_at(1, false)).serving(RESIDENCY_SERVING);
        assert_eq!((steps.word, steps.why), ("off", ResidencyWhy::PrefillSteps));
        let fixed = residency_unset(residency_at(384, true));
        assert_eq!((fixed.word, fixed.why), ("off", ResidencyWhy::FixedPlace));
        let mid = Residency::parse(RESIDENCY_SERVING).expect("the serving word parses");
        assert_eq!(xstream_word(None, mid, 384), "admit");
        assert_eq!(xstream_word(None, mid, 1), "off");
        assert_eq!(xstream_word(None, Residency::Off, 384), "off");
        assert_eq!(xstream_word(Some("off"), mid, 384), "off");
        assert_eq!(xstream_word(Some("admit"), Residency::Off, 384), "admit");
    }

    /// `split` is refused in the form refusal the unset rule falls back from to `admit`: any other
    /// refusal fails the default load. Mutant: `ring_refusal` names another `what`.
    #[test]
    fn split_is_refused_in_the_form_the_unset_rule_answers_with_admit() {
        assert!(
            matches!(
                ring_refusal(),
                GpuError::Shape {
                    what: XSTREAM_FORM,
                    ..
                }
            ),
            "{}",
            ring_refusal()
        );
    }
}
