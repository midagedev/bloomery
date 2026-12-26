//! Ling 3.3's DSpark draft, driven by the common loop ([`crate::dspark`]) on the target's own card: the
//! owner over the file's three stages (`bloomery_gpu_ling33::draft::layers`), which reads the target's
//! `output` where it stands. [`DraftFile::read`] holds a file to the target before the plan and names its
//! bytes; [`DraftFile::arm`] attaches the tap the draft reads before the target captures anything; and
//! [`DraftFile::open`] loads it beside the session. Everything after is [`CardDspark`]'s.
//!
//! The session hands the draft its rows two ways: a verify's and a step's where they lie on the card
//! (`ChainBody::card_taps`), a prompt call's last window through the host ([`TappedPrompt`]).

use std::sync::Arc;

use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_ling33::Body;
use bloomery_gpu_ling33::draft::features::{attach_features, feature_bytes, prompt_call_tapped};
use bloomery_gpu_ling33::draft::layers::{self, LingLayers};
use gguf::Split;
use model::arch::ling33::dspark::{self as file, Hparams};
use model::arch::ling33::hparams::Hparams as Target;
use model::arch::ling33::media::MediaTokens;
use model::placement::workstation::{BlockDraftBytes, GRANULE};
use runtime::{TapSink, Tapped, TappedPrompt};

use super::WHAT;
use crate::dspark::CardDspark;
use crate::{Session, SessionError};

/// Ling 3.3's DSpark draft: the common loop over its latent stages.
pub type LingDspark = CardDspark<LingLayers>;

/// What the draft's card is called where a record names it: the one its target stands on, whichever it is.
const ON: &str = "target";

/// A draft's file, held to its statement and to its target.
pub struct DraftFile {
    split: Arc<Split>,
    hp: Hparams,
}

/// A refusal of the file, by what it says.
fn stated(e: impl std::fmt::Display) -> SessionError {
    SessionError::Refused(format!("the draft's file: {e}"))
}

impl DraftFile {
    /// `split` as a draft for `target`. A file that is not this draft, holds other tensors than its keys
    /// state, or drafts for another target is refused by what differs.
    pub fn read(split: Split, target: &Target) -> Result<DraftFile, SessionError> {
        let hp = Hparams::read(&split).map_err(stated)?;
        file::check(&split, &hp).map_err(stated)?;
        file::fit(&hp, target).map_err(stated)?;
        file::whole(&split, &hp).map_err(stated)?;
        let split = Arc::new(split);
        Ok(DraftFile { split, hp })
    }

    #[must_use]
    pub fn hp(&self) -> &Hparams {
        &self.hp
    }

    #[must_use]
    pub fn split(&self) -> &Split {
        &self.split
    }

    /// What the draft takes beside the plan's own tensors: on the target's card its weights, rings and
    /// working buffers, and the rows the target lays for it under prompt walks of `group` units; on the host
    /// the one mark its seat keeps to go back to ([`file::mark_bytes`]).
    pub fn room(&self, group: usize) -> Result<BlockDraftBytes, SessionError> {
        let own = file::card_bytes(&self.split, GRANULE).map_err(stated)?;
        let taps = feature_bytes(self.hp.target_layers.len(), self.hp.n_embd, group);
        Ok(BlockDraftBytes {
            card: own.total() + taps,
            host: file::mark_bytes(&self.hp),
        })
    }

    /// The tap of the layers this draft reads, on the loaded target before its first capture
    /// ([`attach_features`]).
    pub fn arm<R: RouterEntry>(&self, m: &mut GpuModel<Body<R>>) -> Result<(), GpuError> {
        attach_features(m, &self.hp.target_layers)
    }

    /// The draft on `s`'s card, its `token_embd` rows read from `target`, the file `s` was loaded from. The
    /// load is held to the bytes [`DraftFile::room`] named. It goes back with its target
    /// ([`CardDspark::with_cuts`]) and proposes no media placeholder, which the target refuses. Load-time only.
    ///
    /// # Safety
    /// The returned draft runs no call after `s`'s model is dropped or its weights are replaced: it reads
    /// the model's `output` in place.
    pub unsafe fn open<R: RouterEntry>(
        &self,
        s: &Session<Body<R>>,
        target: Arc<Split>,
    ) -> Result<LingDspark, SessionError> {
        let media = MediaTokens::read(&target).map_err(|e| SessionError::Refused(e.to_string()))?;
        let on = s.model().gpu();
        let context = Arc::clone(on.context());
        let gpu = Gpu::open_card(ON, Some(on.device_id()?))?;
        let loaded = (|| {
            let (free, _) = gpu.mem_info()?;
            // SAFETY: this fn's own contract, the draft's.
            let body = unsafe { layers::open(&gpu, &self.split, (s.model(), target)) }?;
            let (left, _) = gpu.mem_info()?;
            Ok::<_, GpuError>((body, free.saturating_sub(left)))
        })();
        context.bind_to_thread().map_err(GpuError::from)?;
        let (body, taken) = loaded?;
        let held = layers::held(&body);
        file::card_bytes(&self.split, GRANULE)
            .map_err(stated)?
            .check_held(&held, GRANULE, ON)
            .map_err(|e| SessionError::Refused(format!("the draft's load: {e}")))?;
        let shape = file::shape(&self.hp);
        let draft = CardDspark::new::<Body<R>>(body, gpu, context, ON, shape, held, taken)?;
        Ok(draft.with_cuts().ending_before(media.ids()))
    }
}

impl<R: RouterEntry> Tapped for Session<Body<R>> {
    fn tap_width(&self) -> usize {
        self.model().body(WHAT).map_or(0, Body::feature_width)
    }

    /// [`Body::read_features`] of the last step's or verify's first `rows` rows.
    fn taps(&mut self, rows: usize) -> Result<&[f32], SessionError> {
        let (gpu, _, body) = self.model_mut().body_parts(WHAT)?;
        Ok(body.read_features(gpu, rows)?)
    }
}

impl<R: RouterEntry> TappedPrompt for Session<Body<R>> {
    /// The tap is attached at the open ([`DraftFile::arm`]), before the first capture; a set of other layers
    /// is refused by name.
    fn set_taps(&mut self, layers: &[usize]) -> Result<(), SessionError> {
        match self.model().body(WHAT)?.feature_layers() {
            Some(held) if held == layers => Ok(()),
            held => Err(SessionError::Refused(format!(
                "{WHAT}: the draft reads the layers {layers:?}, the tap attached at the open {held:?}"
            ))),
        }
    }

    /// The session's prompt call with its last `window` positions' rows handed to `sink`
    /// ([`prompt_call_tapped`]): the plain call's checkpoints, stores and argmax. A sink's error ends the
    /// call and comes back as it was.
    fn prompt_tapped(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: TapSink<'_, SessionError>,
    ) -> Result<u32, SessionError> {
        self.idle("prompt_tapped")?;
        let mut refused = None;
        let mut forward = |first: u32, rows: &[f32]| -> Result<(), GpuError> {
            sink(first, rows).map_err(|e| {
                refused = Some(e);
                GpuError::State {
                    what: WHAT,
                    missing: "a tap sink that takes the rows (its error follows)",
                }
            })
        };
        let ran = prompt_call_tapped(self.model_mut(), ids, window, &mut forward);
        // The sink's own error first: the call's echo of it is a placeholder.
        match refused {
            Some(e) => Err(e),
            None => Ok(ran?),
        }
    }
}
