//! The clock of drafted rounds ([`Gpu::clock_rounds`]): the marks of `bloomery_device::round` taken as the engine passes
//! them, each a reading of the host's clock and, for the ends of a walk and of the verify, an event on the engine's
//! stream. A `Gpu` whose clock was never started reads no clock and records no event: a mark is one load of an empty
//! cell.
//!
//! The seat brackets a round ([`Gpu::begin_round`], [`Gpu::end_round`]); the marks inside are the draft's own (a chain's
//! in `arch::qwen3moe::mtp38`, a block's in the app's `CardDspark`, on the target's `Gpu` whatever its own) and the
//! verify's (`GpuModel::launch_rows`, `read_rows`). A chain replay outside a round
//! and a prompt call part the rounds around them, so no round's first gap holds another call's work.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

pub use bloomery_device::round::Mark;
use bloomery_device::round::{CARD_MARKS, CardTimes, HostTimes, split};
use cuda_core::{CudaContext, CudaEvent, CudaStream};

use crate::host::nanos;
use crate::{Gpu, GpuError};

/// One drafted round the clock split.
#[derive(Clone, Debug)]
pub struct Round {
    pub host: HostTimes,
    pub card: CardTimes,
    /// Rounds since the last one returned that were no chain, or none, and one captured verify: a plain step, a
    /// verify whose graph the round captured.
    pub left_out: u64,
}

/// The clock's state between two marks.
pub(crate) struct Clock {
    base: Instant,
    /// Two rounds' events: the last round's stay until this one's first gap is read.
    events: Vec<CudaEvent>,
    /// The half of `events` this round records, and how many it has.
    half: usize,
    used: usize,
    begin: Option<u64>,
    marks: Vec<(Mark, u64)>,
    /// The end of the round just before and its last event; `None` after a round left out or other work.
    last: Option<(u64, usize)>,
    left_out: u64,
}

impl Clock {
    fn new(ctx: &Arc<CudaContext>) -> Result<Clock, GpuError> {
        // `elapsed_ms` takes timed events alone; an event made with no flag is not.
        let timed = Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
        Ok(Clock {
            base: Instant::now(),
            events: (0..2 * CARD_MARKS)
                .map(|_| ctx.new_event_with_flags(timed))
                .collect::<Result<_, _>>()?,
            half: 0,
            used: 0,
            begin: None,
            marks: Vec::with_capacity(2 * CARD_MARKS),
            last: None,
            left_out: 0,
        })
    }

    fn now(&self) -> u64 {
        nanos(self.base.elapsed())
    }

    fn begin(&mut self) {
        self.half ^= 1;
        self.used = 0;
        self.marks.clear();
        self.begin = Some(self.now());
    }

    fn mark(&mut self, stream: &CudaStream, m: Mark) -> Result<(), GpuError> {
        self.event(stream, m)?;
        self.read(m);
        Ok(())
    }

    /// The card's part of a mark: an event behind what the stream holds, for a mark that is one.
    fn event(&mut self, stream: &CudaStream, m: Mark) -> Result<(), GpuError> {
        if self.begin.is_some() && m.on_card() {
            // Past its half's events a round keeps counting and is left out at its end.
            if self.used < CARD_MARKS {
                self.events[self.half * CARD_MARKS + self.used].record(stream)?;
            }
            self.used += 1;
        }
        Ok(())
    }

    /// The host's part of a mark: a reading of its clock.
    fn read(&mut self, m: Mark) {
        if self.begin.is_none() {
            self.last = None;
        } else {
            self.marks.push((m, self.now()));
        }
    }

    /// The round over: its split, `None` for a round left out. The verify's ids were read behind its last event, so
    /// every event of a round that splits has passed.
    fn end(&mut self) -> Result<Option<Round>, GpuError> {
        let end = self.now();
        let begin = self.begin.take().ok_or(GpuError::state(
            "Gpu::end_round",
            "a round begun (Gpu::begin_round)",
        ))?;
        let last = self.last.take();
        let ran = split(last.map(|l| l.0), begin, &self.marks, end)
            .filter(|_| (1..=CARD_MARKS).contains(&self.used));
        let Some((walks, host)) = ran else {
            self.left_out += 1;
            return Ok(None);
        };
        let us = |a: &CudaEvent, b: &CudaEvent| -> Result<f64, GpuError> {
            Ok(f64::from(a.elapsed_ms(b)?) * 1e3)
        };
        let at = self.half * CARD_MARKS;
        let own = &self.events[at..at + self.used];
        let gap = last
            .map(|(_, e)| us(&self.events[e], &own[0]))
            .transpose()?;
        let spans = own
            .windows(2)
            .map(|w| us(&w[0], &w[1]))
            .collect::<Result<Vec<_>, _>>()?;
        let card = CardTimes::of(walks, gap, &spans).ok_or(GpuError::state(
            "Gpu::end_round",
            "an event for each of the round's marks on the stream",
        ))?;
        self.last = Some((end, at + self.used - 1));
        Ok(Some(Round {
            host,
            card,
            left_out: std::mem::take(&mut self.left_out),
        }))
    }
}

impl Gpu {
    fn round_clock(&self) -> Option<MutexGuard<'_, Clock>> {
        self.rounds
            .get()
            .map(|c| c.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Time the drafted rounds from here on. Load-time only; a second call changes nothing.
    pub fn clock_rounds(&self) -> Result<(), GpuError> {
        if self.rounds.get().is_none() {
            let clock = Mutex::new(Clock::new(self.context())?);
            let _ = self.rounds.set(clock);
        }
        Ok(())
    }

    /// A round begins on the engine thread; one begun before it and never ended is forgotten. Nothing without a clock.
    pub fn begin_round(&self) {
        if let Some(mut c) = self.round_clock() {
            c.begin();
        }
    }

    /// The round begun last is over: its times, `None` without a clock and for a round it left out ([`Round`]). What
    /// this call and its caller do with them falls in the next round's `turn`. Refused by name with no round begun.
    pub fn end_round(&self) -> Result<Option<Round>, GpuError> {
        match self.round_clock() {
            Some(mut c) => c.end(),
            None => Ok(None),
        }
    }

    /// The engine passes `m`: outside a round it parts the rounds around it. Never inside a capture. Nothing without a
    /// clock.
    pub fn round_mark(&self, m: Mark) -> Result<(), GpuError> {
        match self.round_clock() {
            Some(mut c) => c.mark(self.stream(), m),
            None => Ok(()),
        }
    }

    /// The host's part alone of [`Gpu::round_mark`], for a mark whose place on the stream is not reached yet:
    /// [`Gpu::round_event`] records it there, before the next mark that is on the card.
    pub(crate) fn round_read(&self, m: Mark) {
        if let Some(mut c) = self.round_clock() {
            c.read(m);
        }
    }

    /// The card's part of a mark [`Gpu::round_read`] has read.
    pub(crate) fn round_event(&self, m: Mark) -> Result<(), GpuError> {
        match self.round_clock() {
            Some(mut c) => c.event(self.stream(), m),
            None => Ok(()),
        }
    }

    /// Work that is no round's runs next: the round after it has no gap to the one before.
    pub(crate) fn part_rounds(&self) {
        if let Some(mut c) = self.round_clock() {
            c.last = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Mark;
    use crate::{Gpu, GpuError};

    /// A clocked round is split at its marks on both clocks, the next one's gap is measured from it, work between two
    /// rounds parts them, and a round with no verify is left out and counted on the next. The card's parts and the
    /// host's cover one round to within the wait of its readback. Mutant: `Clock::begin` without `half ^= 1` records the
    /// second round over the first's last event, and `to_draft` reads a negative or a zero span.
    #[test]
    fn hw_a_clocked_round_splits_at_its_marks() -> Result<(), GpuError> {
        let gpu = Gpu::new()?;
        let stream = gpu.stream();
        assert!(gpu.end_round()?.is_none(), "no clock, no round");
        gpu.clock_rounds()?;
        let mut words = cuda_core::DeviceBuffer::<u32>::zeroed(stream, 32 << 20)?;
        let mut fill = |n: usize| crate::tensor::fill_u32_async(stream, &mut words, (0, n), 7);
        let mut round = |walks: usize, verify: bool| -> Result<_, GpuError> {
            gpu.begin_round();
            gpu.round_mark(Mark::Walks)?;
            for _ in 0..walks {
                fill(8 << 20)?;
                gpu.round_mark(Mark::Walk)?;
            }
            stream.synchronize()?;
            gpu.round_mark(Mark::Drafted)?;
            if verify {
                gpu.round_mark(Mark::Launch)?;
                fill(32 << 20)?;
                for m in [Mark::Launched, Mark::Served, Mark::Answered] {
                    gpu.round_mark(m)?;
                }
                stream.synchronize()?;
                gpu.round_mark(Mark::Read)?;
            }
            gpu.end_round()
        };
        let a = round(2, true)?.expect("a round");
        assert_eq!((a.host.turn, a.card.to_draft, a.left_out), (None, None, 0));
        assert_eq!(a.card.drafts.len(), 2);
        let b = round(1, true)?.expect("a round");
        assert!(
            b.host.turn.is_some() && b.card.to_draft.is_some_and(|t| t > 0.0),
            "{b:?}"
        );
        assert!(
            b.card.drafts[0] > 0.0 && b.card.verify > b.card.drafts[0],
            "{b:?}"
        );
        assert!(round(1, false)?.is_none(), "a chain with no verify");
        let c = round(1, true)?.expect("a round");
        assert_eq!((c.left_out, c.host.turn, c.card.to_draft), (1, None, None));
        gpu.part_rounds();
        let d = round(1, true)?.expect("a round");
        assert_eq!((d.left_out, d.host.turn), (0, None));
        Ok(())
    }
}
