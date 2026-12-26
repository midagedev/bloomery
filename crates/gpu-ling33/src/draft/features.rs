//! The rows a draft reads of the body (the common owner's, [`bloomery_gpu_deepseek41::feature_tap`]):
//! attached for the layers the draft's file names before the first capture ([`attach_features`]), laid by the
//! step and the verify and by a prompt call's units ([`prefill_with`](crate::prefill::prefill_with)), and
//! read back by the session ([`Body::read_features`]).

use bloomery_gpu::draft_taps::TapRowsSink;
use bloomery_gpu::model::GpuModel;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::marked_call;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::feature_tap::FeatureShape;
pub use bloomery_gpu_deepseek41::feature_tap::{FeatureRows, FeatureTap};

use super::pass::MAX_ROWS;
use crate::body::Body;
use crate::prefill::{T_MAX, prefill_with};

const WHAT: &str = "ling33 features";

/// Make the tap a draft reads for `layers`: each the layer whose entering row it is, strictly rising, the
/// layer count the last layer's output. Load-time only, before the first capture: a graph captured without
/// the tap would never write the rows.
///
/// # Errors
/// By name: a model that holds a capture, a second tap, a gate's taps armed, and layers or bytes the common
/// tap refuses.
pub fn attach_features<R: RouterEntry>(
    m: &mut GpuModel<Body<R>>,
    layers: &[usize],
) -> Result<(), GpuError> {
    if m.has_capture() {
        return Err(GpuError::state(
            WHAT,
            "a model with no captured graph: attach the tap before the first capture",
        ));
    }
    let (gpu, _, body) = m.body_parts(WHAT)?;
    if body.feat.is_some() || body.taps.is_some() || body.unit_taps.is_some() {
        return Err(GpuError::state(
            WHAT,
            "a body with one feature tap at most and a gate's taps off",
        ));
    }
    let shape = FeatureShape {
        states: body.mixers.len() + 1,
        hidden: body.hp.n_embd,
        pass_rows: MAX_ROWS,
        unit_rows: T_MAX,
    };
    body.feat = Some(FeatureTap::new(gpu, layers, shape, body.units.group())?);
    Ok(())
}

/// A session's prompt call ([`prompt_call`](crate::prefill::prompt_call): its checkpoints, its fits, its
/// residency passes and its launches) with the rows of the call's last `window` positions handed to `sink`
/// in order, a group of units at a time, whichever of the call's segments run them.
///
/// # Errors
/// As the plain call's; no tap; and the sink's own, which ends the call.
pub fn prompt_call_tapped<R: RouterEntry>(
    m: &mut GpuModel<Body<R>>,
    ids: &[u32],
    window: usize,
    sink: &mut TapRowsSink<'_>,
) -> Result<u32, GpuError> {
    let mut left = ids.len();
    marked_call(m, ids, |m, seg| {
        left = left.saturating_sub(seg.len());
        // The positions of this segment inside the call's window: those the later segments leave of it.
        let window = window.saturating_sub(left);
        let next = m.run_rows(seg.len(), WHAT, |gpu, w, body, head, at| {
            let rows = FeatureRows {
                window,
                sink: &mut *sink,
            };
            prefill_with((gpu, w), body, head, (seg, at), Some(rows))
        })?;
        next.ok_or_else(|| GpuError::state(WHAT, "the head's token after the prompt"))
    })
}

/// The device bytes [`attach_features`] makes for `taps` layers of a body of `hidden` values a row, under
/// prompt walks of groups of `group` units: what a load's reserve holds.
#[must_use]
pub fn feature_bytes(taps: usize, hidden: usize, group: usize) -> u64 {
    let rows = MAX_ROWS + bloomery_gpu_deepseek41::prompt_walk::group_sets(group) * T_MAX;
    (size_of::<f32>() * taps * hidden * rows) as u64
}

impl<R: RouterEntry> Body<R> {
    /// The layers the tap reads the entering row of; `None` without a tap.
    #[must_use]
    pub fn feature_layers(&self) -> Option<&[usize]> {
        self.feat.as_ref().map(|f| f.step.layers())
    }

    /// The values of one position's tapped rows; 0 without a tap.
    #[must_use]
    pub fn feature_width(&self) -> usize {
        self.feat.as_ref().map_or(0, |f| f.step.width())
    }

    /// The first `rows` rows of the last step or verify, a position's tapped layers in order. Blocking on
    /// the engine stream.
    ///
    /// # Errors
    /// By name: no tap, and more rows than the last walk laid in.
    pub fn read_features(&mut self, gpu: &Gpu, rows: usize) -> Result<&[f32], GpuError> {
        let f = self
            .feat
            .as_mut()
            .ok_or(GpuError::state(WHAT, "a feature tap (attach_features)"))?;
        f.step.read_into(gpu.stream(), 0, rows)
    }
}
