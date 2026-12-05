//! The rows the card reads per expert in its stacks' order: a routed layer's per-expert gain
//! rows (`ffn_post_exp_norm`) as the card leg's norm reads them (`card_leg::Relu2Post`, row `p`
//! the expert at place `p`), the slot map deciding which expert sits at each place.

use bloomery_gpu::hybrid::{Slot, SlotMap};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use gguf::Split;
use model::arch::ergo::{host, names};

use crate::body::{WHAT, shape};

/// The expert at each of layer `l`'s card places, place `p` at index `p`: the map's card entries
/// inverted. A place no expert names, or one two experts name, is refused by name: the load's map
/// holds as many card slots as card experts, each once.
pub(crate) fn card_ids(map: &SlotMap, l: usize) -> Result<Vec<u32>, GpuError> {
    let row = map
        .row(l)
        .ok_or_else(|| shape(format!("layer {l}: no row in the slot map")))?;
    let n_card = map.on_card(l)?;
    let mut ids = vec![u32::MAX; n_card];
    for (e, &entry) in row.iter().enumerate() {
        if let Slot::Card(p) = Slot::of(entry) {
            let at = ids.get_mut(p as usize).ok_or_else(|| {
                shape(format!(
                    "layer {l}: expert {e} at card place {p} of {n_card}"
                ))
            })?;
            if *at != u32::MAX {
                return Err(shape(format!(
                    "layer {l}: card place {p} holds experts {} and {e}",
                    *at
                )));
            }
            *at = e as u32;
        }
    }
    if let Some(p) = ids.iter().position(|&e| e == u32::MAX) {
        return Err(shape(format!(
            "layer {l}: card place {p} of {n_card} holds no expert"
        )));
    }
    Ok(ids)
}

/// Whether the card holds its experts in id order from 0: place `p` expert `p`.
fn in_id_order(ids: &[u32]) -> bool {
    ids.iter().enumerate().all(|(p, &e)| e as usize == p)
}

/// One routed layer's per-expert gain rows on the card, in its stacks' order.
pub(crate) enum CardGain {
    /// The layer's card holds no expert: no rows, and the weights' tensor is not read.
    Empty,
    /// The card holds its experts in id order from 0: the weights' own rows, read from row 0.
    Resident(String),
    /// Any other order: the card's experts' rows gathered in place order at the load.
    Gathered(DeviceBuffer<f32>),
}

impl CardGain {
    /// Layer `l`'s gain rows for the card experts `ids` (place order, [`card_ids`]) of `n_expert`
    /// rows of `embd` values: the resident tensor when the places are the ids from 0, else the
    /// rows of `ids` read from the file and uploaded ([`host::rows_in_order`]); none when `ids`
    /// is empty ([`CardGain::Empty`]): the tensor is not touched. Load-time only.
    pub(crate) fn of(
        gpu: &Gpu,
        (file, w): (&Split, &Weights),
        l: usize,
        ids: &[u32],
        (n_expert, embd): (usize, usize),
    ) -> Result<CardGain, GpuError> {
        if ids.is_empty() {
            return Ok(CardGain::Empty);
        }
        let name = names::ffn_post_exp_norm(l);
        if in_id_order(ids) {
            let gain = w.f32_buf(WHAT, &name)?;
            if gain.len() < ids.len() * embd {
                return Err(shape(format!(
                    "{name}: {} values for {} card experts of {embd}",
                    gain.len(),
                    ids.len()
                )));
            }
            return Ok(CardGain::Resident(name));
        }
        let all = host::gains(file, l, n_expert, embd).map_err(|e| shape(e.to_string()))?;
        let rows = host::rows_in_order(&all, embd, ids).map_err(|e| shape(e.to_string()))?;
        Ok(CardGain::Gathered(DeviceBuffer::from_host(
            gpu.stream(),
            &rows,
        )?))
    }

    /// The rows the card leg's norm reads. Refused by name on a layer whose card holds no expert:
    /// its leg does not run.
    pub(crate) fn rows<'a>(&'a self, w: &'a Weights) -> Result<&'a DeviceBuffer<f32>, GpuError> {
        match self {
            CardGain::Empty => Err(shape("a card with no experts has no gain rows")),
            CardGain::Resident(name) => w.f32_buf(WHAT, name),
            CardGain::Gathered(rows) => Ok(rows),
        }
    }

    /// Device bytes the load made for it beside the weights.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            CardGain::Empty | CardGain::Resident(_) => 0,
            CardGain::Gathered(rows) => rows.num_bytes(),
        }
    }
}

/// The F32 tensor `name` of `file` as `width` values. Missing, of another type or another length
/// is refused by name. Load-time only.
pub(crate) fn f32_row(file: &Split, name: &str, width: usize) -> Result<Vec<f32>, GpuError> {
    let (_, t) = file
        .find(name)
        .ok_or_else(|| shape(format!("{name}: not a tensor of the file")))?;
    if t.ty != gguf::GgmlType::F32 {
        return Err(shape(format!("{name}: {:?}, an F32 row wanted", t.ty)));
    }
    let bytes = file.data(name).map_err(|e| shape(format!("{name}: {e}")))?;
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() || words.len() != width {
        return Err(shape(format!(
            "{name}: {} bytes, not {width} f32 values",
            bytes.len()
        )));
    }
    Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
}
