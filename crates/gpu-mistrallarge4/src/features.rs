//! The feature tap a block draft reads (the common owner's, [`bloomery_gpu_deepseek41::feature_tap`]):
//! attached for the layers the draft's file names before the first capture ([`attach_features`]), its rows
//! laid by the step and a verify ([`PASS_ROWS`]; `crate::step`) and by a prompt call's units
//! ([`crate::prefill::prefill_with`]), and read back by the session ([`Body::read_features`]).

use bloomery_gpu::model::GpuModel;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::feature_tap::FeatureShape;
pub use bloomery_gpu_deepseek41::feature_tap::{FeatureRows, FeatureTap};

use crate::body::Body;
use crate::body::rows::PASS_ROWS;
use crate::prefill::T_MAX;

/// What the tap's refusals name.
const WHAT: &str = "mistrallarge4 features";

/// Build the feature tap a draft reads ([`Body::read_features`]) for `layers` — a draft's
/// `target_layers`, strictly rising, each at most the layer count (the count itself is the last
/// layer's output) — beside the step and the verify's rows. Before the first capture: a graph
/// captured without the tap would never write the rows its readback returns, so a model that
/// holds one is refused. Load-time only.
pub fn attach_features(m: &mut GpuModel<Body>, layers: &[usize]) -> Result<(), GpuError> {
    const WHAT_A: &str = "mistrallarge4 attach_features";
    if m.has_capture() {
        return Err(GpuError::State {
            what: WHAT_A,
            missing: "a model with no captured graph: attach the tap before the first capture",
        });
    }
    let (gpu, _, body) = m.body_parts(WHAT_A)?;
    body.attach_features(gpu, layers)
}

impl Body {
    /// [`attach_features`] on the body: refused when a tap exists already and while the
    /// per-layer taps are armed (a gate's span and injected rows would leave copies standing on
    /// rows the walk did not enter).
    fn attach_features(&mut self, gpu: &Gpu, layers: &[usize]) -> Result<(), GpuError> {
        const WHAT_A: &str = "mistrallarge4 Body::attach_features";
        if self.feat.is_some() || self.taps.is_some() {
            return Err(GpuError::State {
                what: WHAT_A,
                missing: "a body with one feature tap at most and the per-layer taps off",
            });
        }
        let shape = FeatureShape {
            states: self.sh.n_layer + 1,
            hidden: self.sh.hidden,
            pass_rows: PASS_ROWS,
            unit_rows: T_MAX,
        };
        self.feat = Some(FeatureTap::new(gpu, layers, shape, self.units.group())?);
        Ok(())
    }

    /// The layers the feature tap reads the input of, in its order (the layer count is the last
    /// layer's output); `None` without a tap.
    #[must_use]
    pub fn feature_layers(&self) -> Option<&[usize]> {
        self.feat.as_ref().map(|f| f.step.layers())
    }

    /// f32 values of one position's features: tapped layers × the model's width; 0 without a
    /// tap.
    #[must_use]
    pub fn feature_width(&self) -> usize {
        self.feat.as_ref().map_or(0, |f| f.step.width())
    }

    /// Device bytes of the feature tap's buffers, the step's and the prompt group's; 0 without
    /// a tap.
    #[must_use]
    pub fn feature_bytes(&self) -> usize {
        self.feat.as_ref().map_or(0, FeatureTap::bytes)
    }

    /// The first `rows` rows of the last step or verify pass, one [`Body::feature_width`] row
    /// each, a position's tapped layers in the order they were named: row `r` holds the features
    /// of position `pos + r`. Blocking on the engine stream. Refused by name without a tap, for
    /// more rows than the last walk laid in, and after a prompt call (which lays its rows in the
    /// prompt buffer, [`FeatureRows`]).
    pub fn read_features(&mut self, gpu: &Gpu, rows: usize) -> Result<&[f32], GpuError> {
        let f = self.feat.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "a feature tap (attach_features)",
        })?;
        f.step.read_into(gpu.stream(), 0, rows)
    }
}
