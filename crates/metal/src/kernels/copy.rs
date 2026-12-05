//! A copy of f32 values on the device: `kernels/copy.metal`'s `copy_f32`, one thread a value.
//! What an image's rows ride into a prompt pass's embedding rows with (`session::media`): the
//! tower's output rows, copied over the rows the embedding kernel wrote for the image's
//! placeholder ids, inside the pass's own command buffer.

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};

use super::{Kernels, check_window_len};

/// The threads in a copy's threadgroup.
const GROUP_THREADS: usize = 256;

const WHAT: &str = "copy rows";

impl Kernels {
    /// Encode `dst = src`, value by value: one dispatch. Windows of different lengths, an empty
    /// copy or one whose count is no `u32` are refused by name and nothing is encoded.
    #[must_use = "a refused launch encoded nothing"]
    pub fn copy_f32(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        src: Window<'_, f32, MetalDevice>,
        dst: WindowMut<'_, f32, MetalDevice>,
    ) -> Result<(), DeviceError> {
        let n = src.len().get();
        if n == 0 {
            return Err(super::range(WHAT, "a copy of no values"));
        }
        check_window_len(WHAT, "dst", dst.len(), n)?;
        let count = u32::try_from(n)
            .map_err(|_| super::range(WHAT, format!("{n} values are past a u32 count")))?;
        let count = count.to_ne_bytes();
        encoder.set_pipeline(&self.copy_f32);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of_mut(&dst)?)?;
        slot.set(Binding::of(&src)?)?;
        slot.set(Binding::bytes(&count)?)?;
        slot.dispatch_groups(n.div_ceil(GROUP_THREADS), 1, GROUP_THREADS)
    }
}
