//! One card's dense tensors in one allocation: which of them it holds, where each of their
//! buffers starts and how many bytes it is. The plan's allocator model counts the slab from here
//! and the loader cuts it from here, so what is counted is what is allocated.
//!
//! A buffer of a granule or more takes whole granules of its own, so a 6.25 MiB matrix on a 2 MiB
//! granule leaves 1.75 MiB unused; end to end in one allocation only the last granule has a rest.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use gguf::card::CardFormat;
use models::Role;

use super::machine::{Device, Format, ModelTensor, ModelTensors, SMALL_ALIGN};
use super::refusal::PlacementError;
use super::table::Row;

/// What becomes of a dense tensor once its card holds it, as the program that loads it says
/// ([`ModelTensors::dense_slab`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabPlace {
    /// Resident as loaded for the life of the load.
    Resident,
    /// A row-gathered table the program's kernels also read where the host holds it
    /// ([`super::table::Segment::read_in_place`]): on the card as [`SlabPlace::Resident`] is, unless leaving the
    /// card puts more routed experts on the cards.
    Yields,
    /// Rows of a joint weight the program makes of the layer's tensors after the load: the part
    /// `at` (0 first) of its layer's joint `joint`. The parts lie end to end in the slab, so the
    /// joint is those bytes and no copy.
    Part { joint: u8, at: u8 },
    /// Freed after the load (a merged tensor split in two): an allocation of its own, since the
    /// slab frees no part of itself.
    Freed,
}

/// A program's answer for each of its dense tensors.
pub type SlabRule = fn(&ModelTensor) -> SlabPlace;

/// Where a tensor's buffer starts in the slab: a multiple of this. It is the alignment the
/// driver gives a small allocation of its own ([`SMALL_ALIGN`]), so a buffer is no less aligned
/// in the slab than out of it, and it covers a cache line and the widest vector a kernel loads
/// (16 bytes). A joint's parts after its first start where the part before them ends: nothing
/// reads them but the joint.
pub const SLAB_ALIGN: u64 = SMALL_ALIGN;

/// The slab of one card's dense tensors (module doc).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseSlab {
    /// Each tensor's buffers in upload order, by the tensor's name.
    places: BTreeMap<String, Vec<Range<u64>>>,
    bytes: u64,
}

/// One dense upload of a card: the tensor, its card format and its buffers' bytes in upload
/// order.
pub(super) type DenseUpload<'m> = (&'m ModelTensor, CardFormat, Vec<u64>);

/// A joint's parts: each its place in the joint and its upload.
type Parts = Vec<(u8, usize)>;

impl DenseSlab {
    /// The slab card `card` of `rows` loads `model`'s dense tensors into; `None` for a program
    /// that packs none ([`ModelTensors::dense_slab`]) and for a card with none to pack. A
    /// segment whose buffers cannot be derived, or do not sum to its resident bytes, is refused
    /// by name.
    pub fn of_card(
        model: &ModelTensors,
        rows: &[Row],
        card: usize,
    ) -> Result<Option<DenseSlab>, PlacementError> {
        let mut uploads = Vec::new();
        for (t, s) in rows
            .iter()
            .filter_map(|r| Some((model.tensors.get(r.tensor)?, &r.segments)))
            .flat_map(|(t, segments)| segments.iter().map(move |s| (t, s)))
        {
            if let (Device::Card(c), Format::Card(format)) = (s.device, s.format)
                && c == card
                && t.role != Role::RoutedExperts
            {
                let buffers = s.buffer_bytes(t, model.experts)?;
                if buffers.iter().sum::<u64>() != s.resident_bytes {
                    return Err(PlacementError::tensor(
                        t,
                        format!(
                            "card buffers {buffers:?} do not sum to the segment's {} resident bytes",
                            s.resident_bytes
                        ),
                    ));
                }
                uploads.push((t, format, buffers));
            }
        }
        Ok(DenseSlab::of(model.dense_slab, uploads))
    }

    /// The slab of one card's dense `uploads`, laid out in their order.
    pub(super) fn of<'m>(
        rule: Option<SlabRule>,
        uploads: impl IntoIterator<Item = DenseUpload<'m>>,
    ) -> Option<DenseSlab> {
        let rule = rule?;
        let uploads: Vec<DenseUpload<'m>> = uploads.into_iter().collect();
        let mut joints: HashMap<(Option<usize>, u8), Parts> = HashMap::new();
        for (i, (t, ..)) in uploads.iter().enumerate() {
            if let SlabPlace::Part { joint, at } = rule(t) {
                joints.entry((t.layer, joint)).or_default().push((at, i));
            }
        }
        for parts in joints.values_mut() {
            parts.sort_unstable();
        }
        let mut slab = DenseSlab {
            places: BTreeMap::new(),
            bytes: 0,
        };
        for (i, (t, _, buffers)) in uploads.iter().enumerate() {
            match rule(t) {
                SlabPlace::Resident | SlabPlace::Yields => {
                    let place = buffers
                        .iter()
                        .map(|&b| slab.cut(SLAB_ALIGN, b))
                        .collect::<Vec<_>>();
                    slab.places.insert(t.name.clone(), place);
                }
                SlabPlace::Part { joint, .. } => {
                    let parts = &joints[&(t.layer, joint)];
                    let first = parts.iter().map(|&(_, i)| i).min() == Some(i);
                    if first && lies_end_to_end(parts, &uploads) {
                        for (n, &(_, i)) in parts.iter().enumerate() {
                            let (t, _, buffers) = &uploads[i];
                            let align = if n == 0 { SLAB_ALIGN } else { 1 };
                            let place = vec![slab.cut(align, buffers[0])];
                            slab.places.insert(t.name.clone(), place);
                        }
                    }
                }
                SlabPlace::Freed => {}
            }
        }
        slab.bytes = slab.bytes.next_multiple_of(SLAB_ALIGN);
        (slab.bytes > 0).then_some(slab)
    }

    /// The next `bytes` of the slab from a multiple of `align`.
    fn cut(&mut self, align: u64, bytes: u64) -> Range<u64> {
        let start = self.bytes.next_multiple_of(align);
        self.bytes = start + bytes;
        start..self.bytes
    }

    /// The slab's one allocation, in bytes: a multiple of [`SLAB_ALIGN`].
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Tensor `name`'s buffers in the slab, in upload order; `None` for one the slab does not
    /// hold, whose buffers are allocations of their own.
    #[must_use]
    pub fn place(&self, name: &str) -> Option<&[Range<u64>]> {
        self.places.get(name).map(Vec::as_slice)
    }

    /// Every tensor the slab holds, by name.
    pub fn places(&self) -> impl Iterator<Item = (&str, &[Range<u64>])> {
        self.places.iter().map(|(n, p)| (n.as_str(), p.as_slice()))
    }
}

/// Whether a joint of `parts` (each its place in the joint and its upload, sorted) is its parts'
/// bytes end to end: two parts or more, numbered from 0 without a gap, every one a single plane
/// of the same element and row width. A joint of other parts is copied out of them, which frees
/// them, so they take allocations of their own.
fn lies_end_to_end(parts: &[(u8, usize)], uploads: &[DenseUpload<'_>]) -> bool {
    let plane = |i: usize| {
        let (t, format, buffers) = &uploads[i];
        let words = match format {
            CardFormat::F32 | CardFormat::Bf16AsF32 => false,
            CardFormat::Bf16Raw => true,
            _ => return None,
        };
        (buffers.len() == 1).then_some((words, t.dims.first().copied()))
    };
    parts.len() > 1
        && parts
            .iter()
            .enumerate()
            .all(|(n, &(at, i))| usize::from(at) == n && plane(i).is_some())
        && parts.iter().all(|&(_, i)| plane(i) == plane(parts[0].1))
}
