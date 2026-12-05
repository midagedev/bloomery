//! What the common host tier and its residency machine read of Ergo's routed stacks: two a layer
//! (the up and the down, no gate), the stacks the relu² card leg and host layer serve.

use std::sync::Arc;

use bloomery_gpu::GpuError;
use bloomery_gpu::host::swap_source::{Convert, FileStacks};
use cuda_core::CudaContext;
use gguf::quant::GgmlType;
use model::arch::ergo::names;
use model::placement::ModelTensors;

use crate::body::{WHAT, shape};

/// Ergo's routed stacks as the load path's [`FileStacks`]: per layer `[up, down]` with their file
/// types, `None` on a dense layer, the slot map over the routed run's layers. No convert step: the
/// card holds the file's bytes, and an r8 sidecar beside the file is refused by name.
pub struct Relu2Stacks {
    types: Vec<Option<[GgmlType; 2]>>,
    run_len: usize,
}

impl Relu2Stacks {
    /// The stacks of `model`'s layers; the map holds `run_len` layers (the routed run). A layer
    /// that holds one of its two stacks without the other is refused by name. Load-time only.
    pub fn of(model: &ModelTensors, run_len: usize) -> Result<Relu2Stacks, GpuError> {
        let find = |name: &str| model.tensors.iter().find(|t| t.name == name).map(|t| t.ty);
        let mut types = Vec::with_capacity(model.layers);
        for l in 0..model.layers {
            let (up, down) = (names::ffn_up_exps(l), names::ffn_down_exps(l));
            types.push(match (find(&up), find(&down)) {
                (None, None) => None,
                (Some(u), Some(d)) => Some([u, d]),
                (None, Some(_)) => return Err(shape(format!("{up}: missing beside {down}"))),
                (Some(_), None) => return Err(shape(format!("{down}: missing beside {up}"))),
            });
        }
        Ok(Relu2Stacks { types, run_len })
    }
}

impl FileStacks for Relu2Stacks {
    fn names(&self, layer: usize) -> Vec<String> {
        vec![names::ffn_up_exps(layer), names::ffn_down_exps(layer)]
    }

    fn types(&self, layer: usize) -> &[GgmlType] {
        self.types
            .get(layer)
            .and_then(Option::as_ref)
            .map_or(&[], |t| t.as_slice())
    }

    fn map_layers(&self) -> Option<usize> {
        Some(self.run_len)
    }

    fn open(
        &self,
        _dims: &[u64],
        _parts: &[usize],
        sidecar: bool,
        _ctx: &Arc<CudaContext>,
    ) -> Result<Option<Arc<dyn Convert>>, GpuError> {
        if sidecar {
            return Err(shape(format!(
                "an r8 sidecar beside the file: {WHAT}'s routed stacks are the file's bytes as \
                 they stand (BLOOMERY_R8=off)"
            )));
        }
        Ok(None)
    }
}
