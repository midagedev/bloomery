//! An Ergo file's placement inputs: the family's half of the path from the file's headers to a
//! plan. The tensors' roles, the typed description and the trunk's stores are read once
//! ([`Inputs::describe`]): a windowed layer holds a ring of
//! [`runtime::stores::ring_rows`] rows and a full layer a plane of every position
//! ([`KvLayout::of`]), each row the layer's key and value rows in f16. [`Inputs::read`] refuses a
//! file whose features no program runs, every one listed. The plan is the Ergo body's
//! (`crates/gpu-ergo`, `Program::ErgoBody`): the common hybrid plan over the description
//! ([`PlanInputs`], [`plan_inputs`]), the routed stacks by the body's rule (the common card leg's
//! relu² form, `accepts::routed_rule`), the rest on the host tier and past the room on the NVMe tier.
//! The body walks a prompt by its step, so the inputs state no prompt reserve, and it hangs no
//! expert tier card (the tier leg runs no relu² act yet), so a machine that names one is refused by
//! name.

use gguf::Split;
use models::ModelSpec;

use super::spec;
use crate::arch::coverage;
use crate::arch::flint::place::{MoeWidths, moe_widths};
pub use crate::arch::place_hybrid::PlaceError;
use crate::arch::place_hybrid::{self, KvLayout};
use crate::placement::{ModelTensors, PlacementError, Role, Unimplemented};

/// The body's plan inputs: the common hybrid plan over the description, carrying the one set of
/// routed widths the routed layers state ([`MoeWidths`], the common reading of them).
pub type PlanInputs = place_hybrid::PlanInputs<MoeWidths>;

/// The plan inputs of `split` as the file is ([`Inputs::describe`]'s description, the routed widths
/// and the NVMe tier the host-run loader serves): what a gate that feeds ids reads, whatever the
/// features only the tokenizer and the tool-call parser carry. A file of more than one set of routed
/// widths is refused by name.
pub fn plan_inputs(split: &Split) -> Result<PlanInputs, PlacementError> {
    let read = spec::read(split)?;
    let widths = moe_widths(&read.spec)?;
    Ok(PlanInputs::new("Ergo", widths, read.tensors, read.spec)?.with_nvme_tier())
}

/// [`plan_inputs`] with the refusals: `Err` for a file with a feature no program runs, every one
/// listed (a start's read).
pub fn read_plan(split: &Split) -> Result<PlanInputs, PlacementError> {
    plan_inputs(split)?.runnable()
}

/// What a plan of an Ergo file is made from: every tensor with its role, the typed description the
/// coverage check reads, and the trunk's stores.
#[derive(Clone, Debug)]
pub struct Inputs {
    /// Every tensor with its role, and the model's layer and expert counts.
    pub model: ModelTensors,
    /// The typed model description.
    pub spec: ModelSpec,
    /// Each trunk layer's stores: a windowed layer's ring, a full layer's plane.
    pub kv: KvLayout,
}

impl Inputs {
    /// `split`'s tensors' roles, then its description, then its stores, the first that fails being
    /// the error.
    pub fn describe(split: &Split) -> Result<Inputs, PlacementError> {
        let read = spec::read(split)?;
        let kv = KvLayout::of(read.spec.layers.iter().map(|l| &l.mixer))?;
        Ok(Inputs {
            model: read.tensors,
            spec: read.spec,
            kv,
        })
    }

    /// [`Inputs::describe`] with the refusals: `Err` for a file with a feature no program runs,
    /// every one listed.
    pub fn read(split: &Split) -> Result<Inputs, PlacementError> {
        let inputs = Inputs::describe(split)?;
        let missing = inputs.unimplemented();
        if missing.is_empty() {
            Ok(inputs)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// Every feature of the file no program in this tree runs, as [`coverage::check`] lists them.
    /// Empty for a file a program runs.
    pub fn unimplemented(&self) -> Vec<Unimplemented> {
        coverage::check(&self.spec, &self.model)
    }

    /// The file's weights once, by what holds them: the routed stacks, which the expert rule
    /// splits between a card and the host; the trunk's, every tensor a step reads beside them; and
    /// the unread's.
    #[must_use]
    pub fn weights(&self) -> Weights {
        let mut weights = Weights::default();
        for t in &self.model.tensors {
            match t.role {
                Role::RoutedExperts => weights.routed += t.file_bytes,
                Role::Unread | Role::Unused => weights.unread += t.file_bytes,
                _ => weights.trunk += t.file_bytes,
            }
        }
        weights
    }
}

/// The weights' bytes of an Ergo file, by what holds them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    /// The routed stacks' (`ffn_{up,down}_exps.weight`).
    pub routed: u64,
    /// Every other tensor a step reads: the attention, the norms and scales, the router, the dense
    /// block, the shared expert, the embedding and the head.
    pub trunk: u64,
    /// The tensors no step reads.
    pub unread: u64,
}

impl Weights {
    /// The three summed.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.routed + self.trunk + self.unread
    }
}

#[cfg(test)]
mod tests {
    use super::super::hparams::tests::{keys, tensors, typed};
    use super::super::names::Qkv;
    use super::Inputs;
    use crate::arch::synthetic::{V, header_typed};
    use crate::placement::accepts::program_of;
    use crate::placement::{KvBytes, PlacementError, Role};
    use runtime::stores::{F16_BYTES, ring_rows};

    /// The small file's inputs read through a header of `tag`: `describe`'s and `read`'s verdicts
    /// over one opened split. The file is removed.
    fn opened(
        tag: &str,
    ) -> (
        Result<Inputs, PlacementError>,
        Result<Inputs, PlacementError>,
    ) {
        let global = [
            ("tokenizer.ggml.model", V::Str("llama")),
            ("tokenizer.ggml.pre", V::Str("default")),
        ];
        let path = header_typed(tag, "ergo", &keys(), &global, &typed(&tensors(Qkv::Split)));
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let got = (Inputs::describe(&split), Inputs::read(&split));
        drop(split);
        let _ = std::fs::remove_file(&path);
        got
    }

    /// The small file's stores are a windowed layer's ring and a full layer's plane: the three
    /// windowed layers hold [`ring_rows`] of the 16 window at every depth past it, the full one
    /// every position, a row its 2 key heads of 8 values, the key and the value, in f16. `read`
    /// refuses the small file by its widths (a head of 8 values: no instance of the Ergo body's),
    /// never by the program, which runs the family. Mutants: a windowed layer's store read as a
    /// plane's; a full layer's as a ring's.
    #[test]
    fn the_stores_are_a_ring_a_windowed_layer_and_a_plane_a_full_one() {
        let (described, read) = opened("ergo-place");
        let inputs = described.expect("the small file describes");
        assert_eq!(
            program_of(models::Arch::Ergo),
            Some(crate::placement::accepts::Program::ErgoBody)
        );
        assert_eq!(inputs.spec.layers.len(), 4);
        let ring = |ctx: u64| ring_rows(16, ctx);
        const ROW: u64 = 2 * 8 * 2 * F16_BYTES;
        for ctx in [1_u64, 16, 100, 527, 768, 4096] {
            for l in 0..3 {
                assert_eq!(inputs.kv.rows_at(l, ctx), ring(ctx), "layer {l} at {ctx}");
                assert_eq!(inputs.kv.layer_bytes(l, ctx), ring(ctx) * ROW);
            }
            assert_eq!(inputs.kv.rows_at(3, ctx), ctx, "the full layer at {ctx}");
            assert_eq!(inputs.kv.layer_bytes(3, ctx), ctx * ROW);
            assert_eq!(inputs.kv.bytes(0..4, ctx), (3 * ring(ctx) + ctx) * ROW);
        }
        // The ring is the window and a prompt batch less one, aligned (768 rows), and fills with
        // the positions until then: 528 rows at 528, full past 768.
        assert_eq!(
            (ring(1), ring(527), ring(528), ring(4096)),
            (1, 527, 528, 768)
        );
        let weights = inputs.weights();
        assert_eq!(weights.unread, 0);
        assert_eq!(
            weights.trunk,
            inputs
                .model
                .tensors
                .iter()
                .filter(|t| t.role != Role::RoutedExperts)
                .map(|t| t.file_bytes)
                .sum::<u64>()
        );
        // Three routed layers of two stacks each.
        assert_eq!(
            inputs
                .model
                .tensors
                .iter()
                .filter(|t| t.role == Role::RoutedExperts)
                .count(),
            6
        );
        assert_eq!(
            weights.total(),
            inputs
                .model
                .tensors
                .iter()
                .map(|t| t.file_bytes)
                .sum::<u64>()
        );
        match read {
            Err(PlacementError::Unimplemented(list)) => {
                assert!(
                    list.iter()
                        .any(|u| u.feature.starts_with("GQA flash, head 8"))
                        && !list.iter().any(|u| u.feature == "a layer program for ergo"),
                    "{list:?}"
                );
            }
            other => panic!("the small file's widths are no instance of the body's: {other:?}"),
        }
    }
}
