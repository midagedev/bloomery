//! The V4.1 step graph's node count, predicted from the file and the body: the one owner the step
//! gate's `--structure` clause and the DSpark loop gate's tapped counts read, so a count a gate
//! pinned for the real file is a value derived from the header and the file's tensor types.

use bloomery_gpu_deepseek41::body::Body;
use bloomery_gpu_gates::GateError;
use gguf::{GgmlType, Split};
use model::arch::deepseek41::hparams::{CandidateRole, Hparams};
use model::arch::deepseek41::names;

/// Flag waits a step holds: the engram rows' arrival, one per step.
pub const ARRIVALS: usize = 1;

/// What [`predicted`] counted: the step's kernels by sub-layer and the memops, with the layer kinds
/// that make them.
pub struct Predicted {
    /// Per layer kind (its name), the attention's kernels, the MoE's and how many layers are of it.
    pub kinds: Vec<(String, usize, usize, usize)>,
    /// The row's start besides the gather: the MoE piece's bonus table (`Body::row_launches`).
    pub row: usize,
    pub attn: usize,
    pub ffn: usize,
    pub glue: usize,
    pub kernels: usize,
    pub memops: usize,
}

impl Predicted {
    /// The table the step gate pins, one line a layer kind and the step's.
    pub fn print(&self) {
        for (name, a, f, n) in &self.kinds {
            println!(
                "predict kind={name} layers={n} attn_kernels={a} ffn_kernels={f} memops=2 \
                 nodes_per_layer={}",
                a + f + 2
            );
        }
        println!(
            "predict step: gather 1 + row start {} + attn {} + ffn {} + glue {} = {} kernels, {} \
             memops (go and wait per layer, {ARRIVALS} rows wait), {ARRIVALS} memcpy (the rows' \
             arrival), 0 other",
            self.row, self.attn, self.ffn, self.glue, self.kernels, self.memops
        );
    }

    /// The captured step's node count: kernels, memops and the rows' one copy.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.kernels + self.memops + ARRIVALS
    }
}

/// Whether a layer whose MoE piece enqueues `ffn_launches` kernels (`FfnPiece::launches`) runs card
/// experts: the piece enqueues 7 without them and 10 with them, one more in either case when the
/// shared expert's down reads q8_1 rows.
pub fn has_card_experts(ffn_launches: usize) -> bool {
    ffn_launches >= 10
}

/// The step's predicted kernels: per layer the attention's (12, and on a
/// compressor's layer its kv projection, its gate and pool above ratio 1
/// or its row at ratio 1, and three for index keys; on an indexer layer
/// its two projections and the score and top-k passes, and without a
/// compressor the q8_1 of the normed input its weights read unless q_a
/// or kv, being K-quants, already had the norm leave it; two more on a
/// layer the candidate mask gives a role — the source's block keys and
/// selection, a consumer's compaction and remap; one more for wo_a's
/// output in q8_1 when wo_b reads it — the q rope, the inverse rope and
/// the heads' q8_1 for a Q3_K wo_a are the attention's two launches' own;
/// a projection of Q5_K, Q8_0 or BF16 weights reads f32 and takes no q8_1
/// launch, so index keys cost two when their projection is one) and the
/// MoE sub-layer's (its own count: ten with card experts, seven without,
/// one more for a q8_1 shared down projection); the row's start (the
/// gather, and the MoE piece's bonus table with the router's resident
/// bonus on, `Body::row_launches`); the glue's (the broadcast, three and
/// two per engram site and one more for the looked-up rows' q8_1 when wkv
/// is a K-quant, the collapse and the head's: its norm, the gemv, the
/// argmax, and the q8_1 of its input unless `output.weight` is Q8_0 or
/// BF16) — less one launch for each projection a Q3_K row join folds into
/// another's (`join_projections`). The types come from `split`. Printed as
/// the table G2 pins.
pub fn predicted(split: &Split, hp: &Hparams, body: &Body) -> Result<Predicted, GateError> {
    let ty = |name: String| {
        split
            .find(&name)
            .map(|(_, t)| t.ty)
            .ok_or_else(|| format!("{name} is not in the file"))
    };
    let q8_1 = |t: GgmlType| matches!(t, GgmlType::Q3_K | GgmlType::Q4_K);
    let mut kinds: Vec<(String, usize, usize, usize)> = Vec::new();
    let mut attn_total = 0;
    let mut ffn_total = 0;
    for (l, k) in hp.layers.iter().enumerate() {
        let own = k
            .compressor
            .filter(|_| k.stream.is_some_and(|s| s.kv_source == l));
        let normed_q8_1 = q8_1(ty(names::attn_q_a(l))?) || q8_1(ty(names::attn_kv(l))?);
        // PIN(2026-09-24): `join_projections` folds each group of Q3_K projections of one
        // activation into one launch (ds41dense): kv and the indexer's weights into q_a's,
        // the indexer's query into q_b's, a gated compressor's gate into its kv.
        let q3k = |name: String| ty(name).map(|t| t == GgmlType::Q3_K);
        let proj_q3k = !k.indexer || q3k(names::indexer_proj(l))?;
        let join_qkv = q3k(names::attn_q_a(l))? && q3k(names::attn_kv(l))? && proj_q3k;
        let join_query = k.indexer && q3k(names::attn_q_b(l))? && q3k(names::indexer_attn_q_b(l))?;
        let join_kv_gate = own.is_some_and(|c| c.gated)
            && q3k(names::attn_compressor_kv(l))?
            && q3k(names::attn_compressor_gate(l))?;
        let folded = usize::from(join_qkv) * (1 + usize::from(k.indexer))
            + usize::from(join_query)
            + usize::from(join_kv_gate);
        // PIN(2026-10-25): the launches that only quantize an activation to q8_1 go with the
        // weights that read it (`Dense::reads_q8_1`: Q3_K and Q4_K); a Q5_K, Q8_0 or BF16
        // projection reads the f32 activation (ISTA's dense types). The index keys' q8_1 of the
        // pooled row follows indexer.attn_k, the indexer's q8_1 of the normed input indexer.proj;
        // Q3_K files count as before.
        // PIN(2026-12-10): the q rope, the inverse rope and the heads' q8_1 for wo_a ride in the
        // attention's segment pass and merge (`AttnKernels::enqueue_folded`, ds41fold): 14 + [wo_a
        // reads q8_1] becomes 12.
        let keys_q8_1 = k.index_keys && q8_1(ty(names::indexer_attn_k(l))?);
        let proj_q8_1 = k.indexer && q8_1(ty(names::indexer_proj(l))?);
        let attn = 12 - folded
            + own.map_or(0, |c| 1 + if c.gated { 2 } else { 1 })
            + if k.index_keys {
                2 + usize::from(keys_q8_1)
            } else {
                0
            }
            + match (k.indexer, own) {
                (false, _) => 0,
                (true, Some(_)) => 4,
                (true, None) if normed_q8_1 || !proj_q8_1 => 4,
                (true, None) => 5,
            }
            // PIN(2026-10-02): the candidate mask's launches (candwire): two on its
            // source and two on each consumer, 2 + 4 × 2 = 10 a step on the V4.1 file.
            + 2 * usize::from(hp.candidate_role(l).is_some())
            + usize::from(q8_1(ty(names::attn_output_b(l))?));
        let ffn = body
            .ffn_launches(l)
            .ok_or_else(|| format!("the ffn piece does not run layer {l}"))?;
        attn_total += attn;
        ffn_total += ffn;
        let name = format!(
            "{}{}{}{}{}",
            match (k.stream, own) {
                (None, _) => "window".to_string(),
                (Some(s), Some(_)) => format!("source-r{}", s.ratio),
                (Some(s), None) => format!("reader-r{}", s.ratio),
            },
            if k.indexer { "+indexer" } else { "" },
            match hp.candidate_role(l) {
                Some(CandidateRole::Source) => "+cand-source",
                Some(CandidateRole::Consumer) => "+cand-consumer",
                None => "",
            },
            if k.engram.is_some() { "+engram" } else { "" },
            if has_card_experts(ffn) {
                "+card"
            } else {
                "+host-only"
            }
        );
        match kinds.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.3 += 1,
            None => kinds.push((name, attn, ffn, 1)),
        }
    }
    let sites = hp.engram()?.layer_ids.len();
    let mut wkv_q8_1 = 0;
    for &l in &hp.engram()?.layer_ids {
        wkv_q8_1 += usize::from(q8_1(ty(hp.engram()?.wkv(l))?));
    }
    // The head's launches (`HeadLaunches::at(1)` and its final norm): the norm, the gemv, the
    // argmax and, where the gemv reads q8_1 rows (a Q8_0 or BF16 head reads f32), their quantizer.
    let head_quantizes = !matches!(ty(names::output())?, GgmlType::Q8_0 | GgmlType::BF16);
    let glue = 1 + 3 * sites + wkv_q8_1 + 2 * sites + 1 + 3 + usize::from(head_quantizes);
    // PIN(2026-12-10): the resident bonus's bias is one launch at the row's start over every
    // layer's row of the slot map (`BonusRows`, ds41fold), not one before each layer's router.
    let row = body.row_launches();
    let kernels = 1 + row + attn_total + ffn_total + glue;
    // PIN(2026-09-25): the engram rows reach the card after the launch — one flag wait and
    // one copy before the first site's token-only work (`RowsArrival`), where the step had
    // two batches per layer and no copy.
    let memops = 2 * hp.n_layer + ARRIVALS;
    Ok(Predicted {
        kinds,
        row,
        attn: attn_total,
        ffn: ffn_total,
        glue,
        kernels,
        memops,
    })
}
