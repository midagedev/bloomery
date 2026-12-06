//! A `nemotron_h` file planned onto a machine: the family's half of the one
//! path from the file's headers to a whole-card plan. The hyperparameters,
//! every tensor's role, the typed description and each layer's store bytes
//! are read once ([`describe`]; [`read`] refuses a file whose features no
//! program runs, every one listed); the plan itself is the hybrid trunk's
//! ([`PlanInputs::plan`]), which both Nemotron-H families share.
//!
//! A sequence's stores are an attention layer's K and V planes, which grow
//! with the context, and a Mamba-2 layer's scan state and conv ring, which do
//! not; an MLP layer holds nothing ([`Holds`]).

use gguf::{GgmlType, Split};

use super::hparams::{Hparams, Kind};
use super::names::{ATTN_K, ATTN_OUTPUT, ATTN_Q, ATTN_V, FFN_DOWN, FFN_UP, SSM_IN, SSM_OUT};
use super::spec;
pub use crate::arch::hybrid::{Holds, KvLayout, PlaceError, PlanInputs};
use crate::placement::kernels::wide_act_bytes;
use crate::placement::{ModelTensors, PlacementError};

/// The most ids one prompt pass takes: the rows the body cuts its pass buffers for
/// (`min(PASS_ROWS, ctx)`), which the plan reserves ([`pass_reserve_bytes`]). The body holds this
/// equal to its own by assertion.
pub const PASS_ROWS: usize = 512;

/// The kernels' constants the pass's buffers are sized by: the flash's head width, its segments a
/// row's head and the rows of one flash run (`MAX_PASS_ROWS`), the GEMM routes' column tile and the
/// word record's leading word. The body holds each equal to the kernels' by assertion.
pub const HEAD: usize = 128;
/// See [`HEAD`].
pub const FLASH_SEGMENTS: usize = 80;
/// See [`HEAD`].
pub const MAX_PASS_ROWS: usize = 8;
/// See [`HEAD`].
pub const GEMM_BN: usize = 64;
/// See [`HEAD`].
pub const WORD_HEAD: usize = 1;

/// The widths a prompt pass's buffers are cut from, every one a fact of the file or the kernels
/// ([`pass_bytes`]): the body collects the same from its loaded layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassDims {
    /// `embedding_length`.
    pub hidden: usize,
    /// The key heads of an attention layer (0 where no layer is attention).
    pub n_kv: usize,
    /// The query heads of an attention layer.
    pub n_head: usize,
    /// A Mamba-2 layer's in-projection row (`Ssm::d_in_proj`).
    pub in_proj: usize,
    /// A Mamba-2 layer's inner width.
    pub d_inner: usize,
    /// A Mamba-2 layer's scan heads.
    pub ssm_heads: usize,
    /// A Mamba-2 layer's conv channels.
    pub conv_dim: usize,
    /// The widest dense MLP's feed-forward width (0 where no layer is an MLP).
    pub ff: usize,
    /// The widths the projection sites read, each with the file types of the sites that read
    /// rows of that many values: the pass keeps one set of quantized forms a width, in the forms
    /// its types read ([`wide_act_bytes`]).
    pub sites: Vec<(usize, Vec<GgmlType>)>,
}

/// The device bytes the pass's buffers hold at `rows` rows of `d`: every buffer the body's
/// `Prompt::new` allocates, by the same widths, four bytes a value. The one formula of those
/// bytes: the plan keeps them as its prompt term ([`pass_reserve_bytes`]) and the body asserts it
/// allocated exactly them. Terms: the pass's two residual streams and the chain's `xn` and
/// `delta` (`4 · hidden`); the Mamba-2 in-projection and `y` rows; the query and attention rows
/// (`2 · n_head · HEAD`); the key and value rows twice, as computed and regrouped head-major
/// (`4 · n_kv · HEAD`); the MLP's up and activation rows (`2 · ff`); the flash's partials for at
/// most [`MAX_PASS_ROWS`] rows; the embedding's position and key-count words a row, the word
/// record and its ids; the one-expert GEMM table; the Mamba-2 pass scratch (the conv outputs and
/// two words a scan head); and the quantized wide forms a site width reads. A width that is 0
/// holds one value a row, as the buffers' `max(1)` does.
#[must_use]
pub fn pass_bytes(d: &PassDims, rows: usize) -> usize {
    let f = size_of::<f32>();
    let z = |n: usize| rows * n.max(1) * f;
    let kv_width = d.n_kv * HEAD;
    let attn_rows = rows.min(MAX_PASS_ROWS);
    let f32s = 4 * z(d.hidden)
        + z(d.in_proj)
        + z(d.d_inner)
        + 2 * z(d.n_head * HEAD)
        + 4 * z(kv_width)
        + 2 * z(d.ff)
        + attn_rows * d.n_head * FLASH_SEGMENTS * (HEAD + 2) * f;
    let u32s = (2 * rows + WORD_HEAD + d.n_kv + rows) * size_of::<u32>();
    let route = {
        let tiles = rows / GEMM_BN + 1.min(rows);
        (rows + 2 * tiles + 2 + rows) * size_of::<u32>()
    };
    let mamba2 = rows * d.conv_dim * f + 2 * rows * d.ssm_heads * f;
    let forms: usize = d
        .sites
        .iter()
        .map(|(k, tys)| wide_act_bytes(tys.iter().copied(), rows as u64, *k as u64) as usize)
        .sum();
    f32s + u32s + route + mamba2 + forms
}

/// `sites`, each a projection site's input width and type, grouped by width: each width with the
/// distinct types of the sites that read rows of that many values, widths and types in the order
/// first seen. The one grouping of the pass's quantized forms: the plan groups the file's headers
/// by it ([`pass_dims`], `T` the file type) and the load groups the sites it resolved by it
/// (`gpu::arch::nemotron_h::prefill::Prompt::new`, `T` the site type), so the forms the plan
/// counts ([`pass_bytes`]) and the forms the load allocates are one set whatever mix of types a
/// file holds, a layer's sites of one width in different types included.
#[must_use]
pub fn sites_by_width<T: Copy + PartialEq>(
    sites: impl IntoIterator<Item = (usize, T)>,
) -> Vec<(usize, Vec<T>)> {
    let mut by_width: Vec<(usize, Vec<T>)> = Vec::new();
    for (k, ty) in sites {
        match by_width.iter_mut().find(|(width, _)| *width == k) {
            Some((_, tys)) => {
                if !tys.contains(&ty) {
                    tys.push(ty);
                }
            }
            None => by_width.push((k, vec![ty])),
        }
    }
    by_width
}

/// The widths of the pass of a file of `hp` whose tensors are `model`, from its headers alone:
/// each projection site's input width and file type (a Mamba-2 layer's in and out projections, an
/// attention layer's four, an MLP's up and down), grouped by width.
#[must_use]
pub fn pass_dims(hp: &Hparams, model: &ModelTensors) -> PassDims {
    const STEMS: [&str; 8] = [
        SSM_IN,
        SSM_OUT,
        ATTN_Q,
        ATTN_K,
        ATTN_V,
        ATTN_OUTPUT,
        FFN_UP,
        FFN_DOWN,
    ];
    let sites = sites_by_width(
        model
            .tensors
            .iter()
            .filter(|t| {
                t.layer.is_some_and(|l| {
                    t.name
                        .strip_prefix(&format!("blk.{l}."))
                        .is_some_and(|stem| STEMS.contains(&stem))
                })
            })
            .map(|t| (t.dims.first().copied().unwrap_or(0) as usize, t.ty)),
    );
    PassDims {
        hidden: hp.n_embd,
        n_kv: hp.kv.iter().copied().max().unwrap_or(0),
        n_head: hp.n_head,
        in_proj: hp.ssm.d_in_proj,
        d_inner: hp.ssm.d_inner,
        ssm_heads: hp.ssm.n_heads,
        conv_dim: hp.ssm.conv_dim,
        ff: hp.ff.iter().copied().max().unwrap_or(0),
        sites,
    }
}

/// The card bytes the plan keeps for a load's prompt pass: [`pass_bytes`] at [`PASS_ROWS`] rows,
/// the rows the body cuts at every context from [`PASS_ROWS`] positions up (below it the pass is
/// `ctx` rows and this reserve is more than it holds).
#[must_use]
pub fn pass_reserve_bytes(hp: &Hparams, model: &ModelTensors) -> u64 {
    pass_bytes(&pass_dims(hp, model), PASS_ROWS) as u64
}

/// `split`'s hyperparameters, then its tensors' roles, then its description,
/// the first that fails being the error; then a file with a feature the
/// engine does not run ([`PlacementError::Unimplemented`], every one listed).
pub fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
    describe(split)?.runnable()
}

/// [`read`] without the refusals: the file as it is, for a gate that plans or
/// describes a file whatever the coverage list holds.
pub fn describe(split: &Split) -> Result<PlanInputs, PlacementError> {
    let hp = Hparams::read(split)?;
    let read = spec::read(split)?;
    let reserve = pass_reserve_bytes(&hp, &read.tensors);
    PlanInputs::new(read.tensors, read.spec, kv_layout(&hp), reserve)
}

/// The store each layer of `hp` holds: a Mamba-2 layer its scan, an attention
/// layer its key heads' planes, an MLP layer nothing.
#[must_use]
pub fn kv_layout(hp: &Hparams) -> KvLayout {
    KvLayout::of(
        &hp.ssm,
        hp.key_len,
        hp.kinds
            .iter()
            .zip(&hp.kv)
            .map(|(kind, &kv_heads)| match kind {
                Kind::Mamba => Holds::Scan,
                Kind::Attention => Holds::Attention { kv_heads },
                Kind::Mlp => Holds::Nothing,
            }),
    )
}

#[cfg(test)]
mod tests {
    use gguf::{GgmlType, Split};

    use super::super::hparams::Hparams;
    use super::super::spec::tests::{CONV, HEAD, INNER, KV, geo, keys, tensors};
    use super::{
        PASS_ROWS, PassDims, PlaceError, PlanInputs, describe, pass_bytes, pass_dims,
        pass_reserve_bytes, sites_by_width,
    };
    use crate::arch::hybrid::Experts;
    use crate::arch::synthetic::{V, header_shaped};
    use crate::placement::kernels::wide_act_bytes;
    use crate::placement::workstation;
    use crate::placement::{KvBytes, PlanLevers};

    /// The synthetic header's layers, in order: Mamba, MLP, attention, and
    /// the same again.
    const KINDS: &str = "mpampa";

    fn inputs(tag: &str) -> PlanInputs {
        read_both(tag).1
    }

    /// The synthetic header's hyperparameters and the inputs read from it.
    fn read_both(tag: &str) -> (Hparams, PlanInputs) {
        let g = geo();
        let path = header_shaped(
            tag,
            "nemotron_h",
            &keys(&g),
            &[
                ("tokenizer.ggml.pre", V::Str("qwen2")),
                ("tokenizer.chat_template", V::Str("{{ messages }}")),
            ],
            &tensors(&g, true),
        );
        let split = Split::open(&path).expect("the synthetic header opens");
        let hp = Hparams::read(&split).expect("the synthetic header reads");
        let inputs = describe(&split).expect("the synthetic header describes");
        let _ = std::fs::remove_file(&path);
        (hp, inputs)
    }

    /// The conv channels and the scan state the synthetic layers hold.
    fn mamba_bytes() -> u64 {
        let g = geo();
        let conv_dim = INNER + 2 * g.n_groups * g.d_state;
        (INNER * g.d_state + (CONV - 1 + 8) * conv_dim) * 4
    }

    /// An attention layer's bytes grow with the context by K and V of its
    /// heads; a Mamba-2 layer's are one number at every context; an MLP layer
    /// and a layer past the last hold none.
    #[test]
    fn each_kind_holds_its_own_bytes() {
        let kv = inputs("nemotron-place-bytes").kv;
        let row = 2 * (KV as u64 * HEAD) * 2;
        assert_eq!(row, 64);
        assert_eq!(mamba_bytes(), 62_848);
        for (layer, kind) in KINDS.chars().enumerate() {
            for ctx in [1, 9, 4096] {
                let want = match kind {
                    'm' => mamba_bytes(),
                    'a' => row * ctx,
                    _ => 0,
                };
                assert_eq!(kv.layer_bytes(layer, ctx), want, "layer {layer} at {ctx}");
            }
        }
        assert_eq!(kv.layer_bytes(KINDS.len(), 9), 0);
        let sum: u64 = (0..KINDS.len()).map(|l| kv.layer_bytes(l, 9)).sum();
        assert_eq!(sum, 2 * mamba_bytes() + 2 * row * 9);
    }

    /// Two plans of one file at two contexts differ in the cache term by the
    /// attention layers' bytes of the extra positions and by nothing else:
    /// the Mamba-2 state is not counted a position.
    #[test]
    fn the_context_moves_only_the_attention_term() {
        let inputs = inputs("nemotron-place-ctx");
        let machine = workstation::plan_gate(inputs.model.layers);
        let levers = PlanLevers::default();
        let (a, b) = (1_024u64, 4_096u64);
        let small = inputs.plan(&machine, a, &levers).expect("a short plan");
        let large = inputs.plan(&machine, b, &levers).expect("a long plan");
        let row = 2 * (KV as u64 * HEAD) * 2;
        let attn_layers = 2;
        assert_eq!(
            large.cards[0].kv_bytes - small.cards[0].kv_bytes,
            attn_layers * row * (b - a)
        );
        assert_eq!(
            small.cards[0].kv_bytes,
            2 * mamba_bytes() + attn_layers * row * a
        );
        assert_eq!(small.cards[0].dense_bytes, large.cards[0].dense_bytes);
        assert_eq!(small.host.experts + small.host.expert_bytes, 0);
        assert_eq!(small.nvme_bytes, 0);
    }

    /// The widths of a small pass, every buffer of `Prompt::new` by hand at 16 rows (four bytes a
    /// value): the residual streams, `xn` and `delta` 4 · 64 · 64 = 16,384; the in-projection
    /// 64 · 200 = 12,800 and `y` 64 · 80 = 5,120; `q` and `attn` 2 · 64 · 512 = 65,536; `k`, `v`
    /// and the regrouped pair 4 · 64 · 256 = 65,536; `up` and `act` 2 · 64 · 128 = 16,384; the
    /// flash partials 8 rows · 4 heads · 80 segments · 130 values · 4 B = 1,331,200; the words
    /// (2 · 16 + 1 + 2 + 16) · 4 = 204; the one-expert table (16 + 2 · 1 + 2 + 16) · 4 = 144; the
    /// Mamba-2 scratch 16 · 96 · 4 + 2 · 16 · 4 · 4 = 6,656; the forms: a Q8_0 site at 64 values
    /// 16 · 80 = 1,280, and at 256 values a Q4_K site's q8_1 planes (2,088 B a column · 16 =
    /// 33,408) beside a Q8_0 site's blocks of 32 (16 · 4 steps · 80 = 5,120).
    fn small() -> PassDims {
        PassDims {
            hidden: 64,
            n_kv: 2,
            n_head: 4,
            in_proj: 200,
            d_inner: 80,
            ssm_heads: 4,
            conv_dim: 96,
            ff: 128,
            sites: vec![
                (64, vec![GgmlType::Q8_0]),
                (256, vec![GgmlType::Q4_K, GgmlType::Q8_0]),
            ],
        }
    }

    /// One grouping of the pass's sites: the same widths and types in, the same groups out for
    /// the plan's file types and the load's site types, a width's types the distinct ones in first
    /// seen order, so a mix a file holds (per-layer types of one width, a type no dense site
    /// reads) groups one way. The forms those groups count are the plan's one rule
    /// ([`wide_act_bytes`]): a width read by a Q5_0 and a Q8_0 site holds the union of their
    /// forms, and one read by a type with no dense site holds none.
    #[test]
    fn the_pass_groups_a_mixed_type_header_one_way() {
        let sites = [
            (3136, GgmlType::Q5_0),
            (3136, GgmlType::Q8_0),
            (3136, GgmlType::Q5_0),
            (4096, GgmlType::Q4_K),
            (3136, GgmlType::Q4_K),
            (1792, GgmlType::F16),
            (1792, GgmlType::BF16),
        ];
        let by_width = sites_by_width(sites);
        assert_eq!(
            by_width,
            vec![
                (3136, vec![GgmlType::Q5_0, GgmlType::Q8_0, GgmlType::Q4_K]),
                (4096, vec![GgmlType::Q4_K]),
                (1792, vec![GgmlType::F16, GgmlType::BF16]),
            ]
        );
        // The same grouping over a stand-in type (the load's site type) is the same shape.
        let id = |ty: GgmlType| match ty {
            GgmlType::Q5_0 => 0u8,
            GgmlType::Q8_0 => 1,
            GgmlType::Q4_K => 2,
            GgmlType::F16 => 3,
            _ => 4,
        };
        let ids = sites.map(|(k, ty)| (k, id(ty)));
        let load = sites_by_width(ids);
        assert_eq!(
            load.iter()
                .map(|(k, tys)| (*k, tys.len()))
                .collect::<Vec<_>>(),
            by_width
                .iter()
                .map(|(k, tys)| (*k, tys.len()))
                .collect::<Vec<_>>()
        );
        // A width's forms are the union of its sites' forms, whatever order the types come in,
        // and the pass counts each width once.
        let rows: usize = 512;
        let union = |tys: &[GgmlType]| wide_act_bytes(tys.iter().copied(), rows as u64, 3136);
        assert_eq!(
            union(&[GgmlType::Q5_0, GgmlType::Q8_0, GgmlType::Q4_K]),
            union(&[GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q5_0])
        );
        assert!(
            union(&[GgmlType::Q5_0, GgmlType::Q4_K]) > union(&[GgmlType::Q5_0]),
            "a K-quant site adds the q8_1 blocks of 128 beside the Q5_0 site's blocks of 32"
        );
        assert_eq!(
            union(&[GgmlType::Q5_0, GgmlType::Q5_0]),
            union(&[GgmlType::Q5_0])
        );
        let dims = |sites: Vec<(usize, Vec<GgmlType>)>| PassDims {
            hidden: 3136,
            n_kv: 0,
            n_head: 0,
            in_proj: 0,
            d_inner: 0,
            ssm_heads: 0,
            conv_dim: 0,
            ff: 0,
            sites,
        };
        let mixed = pass_bytes(&dims(by_width.clone()), rows);
        let split = pass_bytes(
            &dims(vec![
                (3136, vec![GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q5_0]),
                (4096, vec![GgmlType::Q4_K]),
                (1792, vec![GgmlType::BF16, GgmlType::F16]),
            ]),
            rows,
        );
        assert_eq!(
            mixed, split,
            "the order a width's types come in moves no byte"
        );
    }

    /// The pass's bytes are every buffer the body cuts, term by term, and each term is in the
    /// sum: a term dropped from the formula moves the figure by exactly its bytes.
    #[test]
    fn the_pass_is_every_buffer_the_body_cuts() {
        let d = small();
        let hand = 16_384 + 12_800 + 5_120 + 65_536 + 65_536 + 16_384 + 1_331_200 // f32 rows
            + 204 + 144 + 6_656 // words, the table, the Mamba-2 scratch
            + 1_280 + 33_408 + 5_120; // the wide forms
        assert_eq!(hand, 1_559_772);
        assert_eq!(pass_bytes(&d, 16), hand);
        // No attention layer: the key and value rows (four buffers of 16 rows) shrink to one
        // value a row, and the word record loses its two key-head words.
        let mut none = small();
        none.n_kv = 0;
        assert_eq!(
            pass_bytes(&d, 16) - pass_bytes(&none, 16),
            (4 * 64 * 256 - 4 * 64) + 2 * 4
        );
        // The forms of the second width are the 33,408 + 5,120 bytes of that width's sites.
        let mut forms = small();
        forms.sites.pop();
        assert_eq!(pass_bytes(&d, 16) - pass_bytes(&forms, 16), 33_408 + 5_120);
        // 32 rows: every row buffer doubles but the flash's partials (at most 8 rows), the word
        // record's head and key-head words and the table's tile.
        assert_eq!(
            pass_bytes(&d, 32),
            2 * 181_760 + 1_331_200 + 396 + 272 + 2 * 6_656 + 2 * 39_808
        );
        assert_eq!(pass_bytes(&d, 32), 1_788_316);
    }

    /// The plan reserves the pass its file's headers give: the reserve is [`pass_bytes`] of the
    /// widths [`pass_dims`] reads at [`PASS_ROWS`] rows, the card's prompt term holds it, and a
    /// plan counts it beside the same plan with none (the card's bytes differ by exactly it).
    #[test]
    fn the_plan_reserves_the_pass_the_file_gives() {
        let (hp, inputs) = read_both("nemotron-place-pass");
        let dims = pass_dims(&hp, &inputs.model);
        // The synthetic file's sites: every width is hidden 32 (the Mamba-2 and attention
        // inputs, the attention output's `n_head · HEAD` and the MLP's up) or the MLP's 64.
        let widths: Vec<usize> = dims.sites.iter().map(|(k, _)| *k).collect();
        assert_eq!(widths.len(), 2, "{widths:?}");
        assert!(widths.contains(&32) && widths.contains(&64), "{widths:?}");
        assert_eq!(
            (dims.hidden, dims.n_kv, dims.n_head, dims.ff, dims.d_inner),
            (32, KV as usize, 4, 64, INNER as usize)
        );
        let reserve = pass_bytes(&dims, PASS_ROWS);
        assert!(reserve > 0);
        assert_eq!(reserve as u64, pass_reserve_bytes(&hp, &inputs.model));
        assert_eq!(inputs.prompt_reserve, reserve as u64);
        let machine = workstation::plan_gate(inputs.model.layers);
        let levers = PlanLevers::default();
        let reserved = inputs.plan(&machine, 4_096, &levers).expect("a plan");
        assert_eq!(reserved.cards[0].prompt_bytes, reserve as u64);
        let mut unreserved = inputs.clone();
        unreserved.prompt_reserve = 0;
        let bare = unreserved
            .plan(&machine, 4_096, &levers)
            .expect("a plan with no pass");
        assert_eq!(bare.cards[0].prompt_bytes, 0);
        assert_eq!(
            reserved.cards[0].bytes() - bare.cards[0].bytes(),
            reserve as u64
        );
    }

    /// A file with no routed stacks has no expert to place: every arm of
    /// [`Experts`] plans it as [`PlanInputs::plan`] does.
    #[test]
    fn a_file_with_no_routed_stacks_plans_the_same_under_every_arm() {
        let inputs = inputs("nemotron-place-arms");
        let machine = workstation::plan_gate(inputs.model.layers);
        let levers = PlanLevers::default();
        let card = inputs.plan(&machine, 4, &levers).expect("a plan");
        for experts in [Experts::Card, Experts::Placed, Experts::Host] {
            let plan = inputs
                .plan_with(&machine, 4, &levers, experts)
                .unwrap_or_else(|e| panic!("{experts:?}: {e}"));
            assert_eq!(format!("{plan:?}"), format!("{card:?}"), "{experts:?}");
        }
    }

    /// A context of no position, a tier card and a second card are refused by
    /// name.
    #[test]
    fn a_machine_or_context_the_body_does_not_run_is_refused() {
        let inputs = inputs("nemotron-place-refuse");
        let levers = PlanLevers::default();
        let machine = workstation::plan_gate(inputs.model.layers);
        assert!(matches!(
            inputs.plan(&machine, 0, &levers),
            Err(PlaceError::CtxZero)
        ));
        let mut tiered = machine.clone();
        let mut tier = tiered.cards[0].clone();
        tier.layers = 0..0;
        tier.head = false;
        tier.token_embedding = false;
        tiered.tiers.push(tier);
        match inputs.plan(&tiered, 4, &levers) {
            Err(e @ PlaceError::Tier { tier: 0, .. }) => assert!(
                e.to_string()
                    .contains("the nemotron_h body runs every layer on one card"),
                "{e}"
            ),
            other => panic!("{other:?}, not the tier refusal"),
        }
        let mut two = machine;
        let mut second = two.cards[0].clone();
        second.layers = 0..0;
        second.head = false;
        second.token_embedding = false;
        two.cards.push(second);
        match inputs.plan(&two, 4, &levers) {
            Err(e @ PlaceError::Cards(2, _)) => assert_eq!(
                e.to_string(),
                "the placement puts the layers on 2 cards; the nemotron_h chain runs on one"
            ),
            other => panic!("{other:?}, not the card-count refusal"),
        }
    }
}
