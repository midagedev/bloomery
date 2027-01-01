//! The draft's cache rows of a bulk prompt chunk ([`crate::body::bulk`]).
//!
//! A prompt runs the draft for its cache alone, and a cache row is a function of the draft
//! block's input row: the input pack, its projection, the attention norm, the key, value and index
//! key projections, the append. Nothing of the block past the norm enters it, so the prompt leaves
//! the block's attention, experts and readout out, and the rows are the block's own bit for bit
//! where the projections' tiles agree.

use bloomery_gpu::mtp::MtpInputArgs;
use bloomery_gpu::{GpuError, PinnedStage};

use super::{Draft, HostEmbed};
use crate::block::bulk::{BulkCx, BulkRows, Carry};
use crate::lin::Lin;
use crate::mixer::bulk::ChunkWords;

impl Draft {
    /// The cache rows of a chunk's first `next.len()` rows, whose readout rows `rows` holds
    /// ([`crate::block::Program::bulk_readout`]) and whose carry `c` is done with: row `i` pairs
    /// its readout row with `next[i]`, the id after its position, looked up through `stage`.
    /// `cx` is the trunk's last block's of the chunk.
    pub(crate) fn bulk_rows(
        &mut self,
        cx: &BulkCx<'_>,
        (embed, stage): (&HostEmbed, &mut PinnedStage<f32>),
        next: &[u32],
        (rows, c): (&mut BulkRows, &mut Carry),
        words: ChunkWords<'_>,
    ) -> Result<(), GpuError> {
        if next.is_empty() {
            return Ok(());
        }
        let stream = cx.gpu.stream();
        let cx = BulkCx {
            w: &self.w,
            b: 0,
            m: next.len(),
            fault: cx.gpu.layer_sink(cx.b + 1)?,
            ..*cx
        };
        embed.upload_from(stream, stage, next, rows.embed_mut())?;
        let (e, h, out) = rows.pair();
        self.k.enqueue_mtp_input(
            stream,
            MtpInputArgs {
                e,
                h,
                enorm: &self.enorm,
                hnorm: &self.hnorm,
                hidden: self.dim,
                eps: self.eps,
                m: cx.m,
                streams: 1,
                fault: cx.fault,
                out,
            },
        )?;
        self.prog.bulk_first_read(&cx, &self.eh_proj, rows, c)?;
        self.mixers.bulk_cache(&cx, rows, words)
    }

    /// The block's dense sites, whose wide side the bulk prompt's rows are cut for.
    pub(crate) fn lin(&self) -> &Lin {
        self.prog.lin()
    }

    /// Whether the bulk prompt keeps this draft's cache: not under a gate's defect, which only the
    /// small passes run.
    pub(crate) fn bulk_keeps(&self) -> bool {
        self.mutant.is_none()
    }
}
