//! The Muse Glimmer 1.5 session: [`GlimmerBody`] behind the session's traits — its prompt as the
//! body's pass or steps ([`bloomery_gpu_glimmer::prompt`]), its keep rule, and the taps a block draft
//! reads ([`bloomery_gpu_glimmer::set_draft_taps`]), so the common drafted path
//! ([`crate::dspark::CardDspark`]) drives it over the body's verify ([`bloomery_gpu_glimmer::rows`]).
//!
//! A window layer's ring holds the keys of its reach below the greatest written end, a full layer's
//! plane every position: a cut keeps every position the rings still reach
//! ([`GlimmerBody::cut_keeps`]), the empty model, or nothing deeper.

use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_glimmer::GlimmerBody;
use runtime::{TapSink, Tapped, TappedPrompt, Want};

use crate::{Keep, Prompt, Session, SessionError, cut_positions};

const WHAT: &str = "glimmer session";

impl Prompt for GlimmerBody {
    /// The pass's units on a load that made the pass, the steps on one that did not
    /// ([`bloomery_gpu_glimmer::prompt`]).
    fn prompt(m: &mut GpuModel<GlimmerBody>, ids: &[u32]) -> Result<u32, GpuError> {
        bloomery_gpu_glimmer::prompt(m, ids)
    }
}

impl Keep for GlimmerBody {
    /// The position the model stands at for an `n` past it; `n` itself where every ring still
    /// holds the keys a prompt at `n` reads ([`GlimmerBody::cut_keeps`]); else nothing.
    fn keepable(m: &GpuModel<GlimmerBody>, n: u32) -> u32 {
        let pos = m.pos();
        if n >= pos {
            return pos;
        }
        m.body(WHAT)
            .map_or(0, |b| if b.cut_keeps(pos, n) { n } else { 0 })
    }

    /// [`cut_positions`]: a reset at 0, else the body's rollback, which refuses by name a cut its
    /// rings cannot serve.
    fn cut(m: &mut GpuModel<GlimmerBody>, n: u32) -> Result<(), GpuError> {
        cut_positions(m, n)
    }
}

impl Tapped for Session<GlimmerBody> {
    /// The tapped layers ([`TappedPrompt::set_taps`]) times the hidden width; 0 with no taps set.
    fn tap_width(&self) -> usize {
        bloomery_gpu_glimmer::draft_tap_width(self.model())
    }

    /// The last call's first `rows` positions' rows entering the tapped layers, in the order they
    /// were named: a verify's rows, or a step's one. Blocking. Refused by name for more rows than
    /// the last walk laid in.
    fn taps(&mut self, rows: usize) -> Result<&[f32], SessionError> {
        Ok(bloomery_gpu_glimmer::draft_taps(self.model_mut(), rows)?)
    }
}

impl TappedPrompt for Session<GlimmerBody> {
    /// Tap the rows entering `layers` from the next call on, in every walk: the step, a verify's
    /// pass, each prompt unit. Refused by name past the layer count and for a card without the
    /// bytes.
    fn set_taps(&mut self, layers: &[usize]) -> Result<(), SessionError> {
        self.idle("set_taps")?;
        Ok(bloomery_gpu_glimmer::set_draft_taps(
            self.model_mut(),
            layers,
        )?)
    }

    /// [`Target::prompt`](runtime::Target::prompt)'s pass with the tapped rows of the call's last
    /// `window` positions handed to `sink` after each unit that holds any of them
    /// ([`bloomery_gpu_glimmer::prompt_tapped`]): the stores and the argmax are the plain call's,
    /// bit for bit. A load without the pass is refused by name.
    fn prompt_tapped(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: TapSink<'_, SessionError>,
    ) -> Result<u32, SessionError> {
        self.idle("prompt_tapped")?;
        let _busy = self.model.prompt_busy();
        let mut refused = None;
        let ran = bloomery_gpu_glimmer::prompt_tapped(
            &mut self.model,
            ids,
            window,
            &mut |first, rows| {
                sink(first, rows).map_err(|e| {
                    refused = Some(e);
                    GpuError::State {
                        what: WHAT,
                        missing: "a tap sink that takes the rows (its error follows)",
                    }
                })
            },
        );
        // The sink's own error first: the call's echo of it is a placeholder.
        if let Some(e) = refused {
            return Err(e);
        }
        Ok(self.read(ran?, Want::Argmax)?.argmax())
    }
}
