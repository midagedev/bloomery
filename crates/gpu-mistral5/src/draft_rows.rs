//! The next-token draft's head over a list of the vocabulary's rows: the trunk's `output.weight`
//! read in place at the ids most text is made of and at the ids this conversation has used.
//!
//! The whole head reads 0.8 GB for a draft's one row, more than the draft's block. The tokenizer's
//! ids are its merge ranks, so the first [`FIRST_IDS`] of them hold the common tokens of every
//! script; an id past them that the context holds (a prompt's, an answer's) is likely again, and
//! takes a slot of the [`SEEN_IDS`] beside them. An id outside the list is never proposed, which
//! ends a window early and never changes a token: the trunk's verify reads its whole head.
//!
//! The list's length is fixed, so a launch's shape is: an unused slot names id 0, a second copy of a
//! row the list holds already. The launches are the common ones: the listed rows' product
//! (`enqueue_mxfp8_gemv_ids`, `enqueue_bf16_gemv_ids`; over a block-quantized output the row's
//! quantization and [`ListedGemv`]) and the argmax with its probability among the listed rows
//! ([`MtpKernels::enqueue_argmax_p_rows_fault`]).

use bloomery_gpu::head::TokenReadback;
use bloomery_gpu::joined_gemv::ListedGemv;
use bloomery_gpu::mtp::{ArgmaxPArgs, MtpKernels};
use bloomery_gpu::q8f32::{Bf16GemvIdsArgs, Mxfp8GemvIdsArgs};
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{Gpu, GpuError, PinnedStage};
use cuda_core::{CudaStream, DeviceBuffer};

/// What this file's errors name.
const WHAT: &str = "mistral5::RowHead";

/// The ids every list holds: `0 .. FIRST_IDS`.
pub const FIRST_IDS: usize = 65_536;
/// Slots for ids past them that a context used.
pub const SEEN_IDS: usize = 2_048;
/// Words of a launch's result: the id, its probability's bits, the fault word and its site mask.
const OUT_WORDS: usize = 4;
/// Rows of the list.
pub const LIST_ROWS: usize = SEEN_IDS + FIRST_IDS;

/// Which ids past [`FIRST_IDS`] hold a slot, on the host.
struct Seen {
    /// The slot's id, `SEEN_IDS` of them, 0 where none was given.
    slots: Vec<u32>,
    /// One bit an id of the vocabulary: whether a slot names it.
    held: Vec<u64>,
    /// The slot the next id takes: the oldest once every slot is used.
    next: usize,
    /// Whether the card's list is behind `slots`.
    dirty: bool,
}

impl Seen {
    fn new(vocab: usize) -> Seen {
        Seen {
            slots: vec![0; SEEN_IDS],
            held: vec![0; vocab.div_ceil(64)],
            next: 0,
            dirty: true,
        }
    }

    /// The ids of a pass: each past [`FIRST_IDS`] without a slot takes the oldest one. An id past the
    /// vocabulary takes none (the pass that carries it is refused by its own checks).
    fn note(&mut self, ids: &[u32]) {
        for &id in ids {
            let (word, bit) = (id as usize / 64, 1u64 << (id % 64));
            if (id as usize) < FIRST_IDS || self.held.get(word).is_none_or(|w| w & bit != 0) {
                continue;
            }
            let old = std::mem::replace(&mut self.slots[self.next], id);
            if old != 0 {
                self.held[old as usize / 64] &= !(1u64 << (old % 64));
            }
            self.held[word] |= bit;
            self.next = (self.next + 1) % SEEN_IDS;
            self.dirty = true;
        }
    }
}

/// The draft's head over [`LIST_ROWS`] rows of the trunk's output (module doc).
pub struct RowHead {
    seen: Seen,
    /// The list on the card, the seen ids' slots first.
    list: DeviceBuffer<u32>,
    stage: PinnedStage<u32>,
    logits: DeviceBuffer<f32>,
    /// `out` on the host, copied behind each launch ([`RowHead::send`]).
    read: TokenReadback,
    /// Whether a copy was sent that [`RowHead::token`] has not read.
    sent: bool,
    /// The id, its probability's bits and the fault's two words.
    out: DeviceBuffer<u32>,
    done: DeviceBuffer<u32>,
    no_map: DeviceBuffer<u32>,
    /// A block-quantized output's launch; `None` for the forms whose launch reads the f32 row.
    coded: Option<ListedGemv>,
    vocab: usize,
}

/// Whether a head of this form has a gemv over listed rows that reads the f32 row
/// ([`RowHead::enqueue`]).
fn listed(w: &DevWeight) -> bool {
    matches!(
        w,
        DevWeight::Mxfp8 { .. } | DevWeight::Mxfp6 { .. } | DevWeight::Bf16 { .. }
    )
}

impl RowHead {
    /// The list's head for a vocabulary of `vocab` ids scored by the weight `name` of `w`; `None` for
    /// one no longer than the list, whose whole head is the shorter read, and for a weight whose
    /// form has no launch over listed rows ([`listed`]), whose drafts score the whole head.
    /// Load-time only.
    pub fn new(
        gpu: &Gpu,
        (w, name): (&Weights, &str),
        vocab: usize,
    ) -> Result<Option<RowHead>, GpuError> {
        let head = w.resident(WHAT, name)?;
        if vocab <= LIST_ROWS {
            return Ok(None);
        }
        let coded = ListedGemv::over(gpu, head)?;
        if coded.is_none() && !listed(head) {
            return Ok(None);
        }
        let stream = gpu.stream();
        let mut list = vec![0u32; SEEN_IDS];
        list.extend(0..FIRST_IDS as u32);
        Ok(Some(RowHead {
            seen: Seen::new(vocab),
            list: DeviceBuffer::from_host(stream, &list)?,
            stage: PinnedStage::new(gpu.context(), SEEN_IDS)?,
            logits: DeviceBuffer::zeroed(stream, LIST_ROWS)?,
            read: TokenReadback::new(gpu, OUT_WORDS)?,
            sent: false,
            out: DeviceBuffer::zeroed(stream, OUT_WORDS)?,
            done: DeviceBuffer::zeroed(stream, 1)?,
            no_map: DeviceBuffer::zeroed(stream, 1)?,
            coded,
            vocab,
        }))
    }

    /// The device bytes of the list and the launches' results.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.logits.num_bytes()
            + self.coded.as_ref().map_or(0, ListedGemv::bytes)
            + [&self.list, &self.out, &self.done, &self.no_map]
                .iter()
                .map(|b| b.num_bytes())
                .sum::<usize>()
    }

    /// The ids a pass of the trunk reads, before the next draft.
    pub fn note(&mut self, ids: &[u32]) {
        self.seen.note(ids);
    }

    /// The ids the next launch may propose, slot by slot (a gate's read).
    #[must_use]
    pub fn ids(&self) -> Vec<u32> {
        self.seen
            .slots
            .iter()
            .copied()
            .chain(0..FIRST_IDS as u32)
            .collect()
    }

    /// Send the ids noted since the last call to the card's list: before the launches that score them
    /// ([`RowHead::enqueue`]), and never inside a capture, whose replays would send this call's list
    /// again. Asynchronous.
    pub fn upload_noted(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if self.seen.dirty {
            self.stage
                .write_and_upload_at(stream, &mut self.list, 0, &self.seen.slots)?;
            self.seen.dirty = false;
        }
        Ok(())
    }

    /// Enqueue the listed rows of `out` (the trunk's `output.weight`) by the row `x` and the argmax
    /// over them, the list as [`RowHead::upload_noted`] left it. Two launches, and a block-quantized
    /// output's quantization of `x`. Refused by name: a weight of a form [`RowHead::new`] opens no list
    /// for. Asynchronous, capturable.
    pub fn enqueue(
        &mut self,
        gpu: &Gpu,
        k: &MtpKernels,
        (w, name): (&Weights, &str),
        x: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let fault = gpu.unlabelled_sink();
        match (w.get(name), self.coded.as_mut()) {
            (Some(head @ DevWeight::KQuant { .. }), Some(coded)) => {
                let rows = (head, &self.list, LIST_ROWS);
                coded.enqueue(gpu, rows, x, fault, &mut self.logits)?;
            }
            (Some(DevWeight::Mxfp8 { .. } | DevWeight::Mxfp6 { .. }), _) => {
                gpu.q8f32().enqueue_mxfp8_gemv_ids(
                    stream,
                    Mxfp8GemvIdsArgs {
                        w: w.e4m3(WHAT, name)?,
                        ids: &self.list,
                        rows: LIST_ROWS,
                        x,
                        m: 1,
                        y: &mut self.logits,
                    },
                    fault,
                )?
            }
            (Some(DevWeight::Bf16 { w, .. }), _) => gpu.q8f32().enqueue_bf16_gemv_ids(
                stream,
                Bf16GemvIdsArgs {
                    w,
                    ids: &self.list,
                    rows: LIST_ROWS,
                    x,
                    m: 1,
                    y: &mut self.logits,
                },
                fault,
            )?,
            _ => {
                return Err(GpuError::tensor(
                    WHAT,
                    name.to_owned(),
                    "MXFP8 or MXFP6 planes, BF16 words or a listed block type",
                ));
            }
        }
        k.enqueue_argmax_p_rows_fault(
            stream,
            ArgmaxPArgs {
                x: &self.logits,
                n: LIST_ROWS,
                m: 1,
                map: Some(&self.list),
                no_map: &self.no_map,
                vocab: self.vocab,
                fault,
                out: &mut self.out,
                done: &mut self.done,
            },
        )
    }

    /// Enqueue the copy of the last launch's id and probability to the host, right behind the launch
    /// or its replay and never inside a capture: [`RowHead::token`] then waits for that launch alone,
    /// not for what the stream was given after it. Asynchronous.
    pub fn send(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.read.send(gpu, &self.out)?;
        self.sent = true;
        Ok(())
    }

    /// The id and the probability among the listed rows that [`RowHead::send`] copied, once: waits
    /// for the copy. Refused by name with no copy sent since the last read, whose words are an earlier
    /// draft's.
    pub fn token(&mut self) -> Result<(u32, f32), GpuError> {
        if !std::mem::take(&mut self.sent) {
            return Err(GpuError::state(
                WHAT,
                "a copy of the last launch's id (RowHead::send): none waits to be read",
            ));
        }
        match self.read.read(WHAT)? {
            [id, p] => Ok((*id, f32::from_bits(*p))),
            words => Err(GpuError::shape(
                WHAT,
                format!(
                    "a readback of {} words: an id and its probability",
                    words.len()
                ),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FIRST_IDS, SEEN_IDS, Seen};

    const VOCAB: usize = 262_144;

    #[test]
    fn an_id_takes_one_slot_and_a_common_one_none() {
        let mut s = Seen::new(VOCAB);
        s.dirty = false;
        s.note(&[5, FIRST_IDS as u32 - 1]);
        assert!(!s.dirty, "the first ids need no slot");
        s.note(&[FIRST_IDS as u32, 200_000, 200_000, FIRST_IDS as u32]);
        assert!(s.dirty);
        assert_eq!(s.slots[..3], [FIRST_IDS as u32, 200_000, 0]);
        assert_eq!(s.next, 2);
    }

    #[test]
    fn a_full_list_gives_up_its_oldest_id_and_takes_it_again() {
        let mut s = Seen::new(VOCAB);
        let first = FIRST_IDS as u32;
        let ids: Vec<u32> = (first..first + SEEN_IDS as u32).collect();
        s.note(&ids);
        assert_eq!(s.slots, ids);
        s.note(&[250_000]);
        assert_eq!((s.slots[0], s.next), (250_000, 1));
        s.note(&[first]);
        assert_eq!(
            (s.slots[1], s.next),
            (first, 2),
            "the evicted id is new again"
        );
        s.note(&[250_000]);
        assert_eq!(s.next, 2, "an id that holds a slot takes no other");
    }

    #[test]
    fn an_id_past_the_vocabulary_takes_no_slot() {
        let mut s = Seen::new(VOCAB);
        s.dirty = false;
        s.note(&[VOCAB as u32, u32::MAX]);
        assert!(!s.dirty);
    }
}
