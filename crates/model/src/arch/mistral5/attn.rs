//! The `*` sublayer of `mistral5` (Mistral 5 Nano): sparse multi-query attention with a DSA indexer, as host reference math.
//!
//! One layer is 16 query heads of 256 sharing one key/value head (`n_kv_heads 1`). There is no rope anywhere (`nope`,
//! `dsa.rope_head_dim 0`, `match_nope`), no q/k norm, no sinks and no output gate: `q = wq x`, `k = wk x`, `v = wv x` on the
//! sublayer's normed input `x`, scores `q_h . k / 16` over the rows the indexer lists, softmax over those rows only, `y = wo
//! (softmax V)`. A token at position `p` sees rows `0..=p` (itself included); at most `top_k` (2048) of them are listed, and
//! with `p + 1 <= top_k` the list is every row, so the attention is dense below the cut.
//!
//! The indexer ([`IndexerWeights`]) lists the rows. For a token with normed input `x`:
//! `q = wq_b (LayerNorm_q x)` as 4 heads of 128, head weights `w = weights_proj x` (4 values), index key `k = LayerNorm_k (wk x)`
//! (128 values, cached per row), and the score of row `j` is `sum_h w_h * weights_scale * relu(q_h . k_j)` with
//! `weights_scale = 128^-0.5 * 4^-0.5`. Both `wk` and `weights_proj` read `x`, not the query's LayerNorm. The list is the
//! `top_k` best rows, ties to the lower row, ascending. The rule is the one `crates/gpu/src/indexer.rs` states for the
//! V4.1 indexer (`relu`, `w * scale`, head sum, `min(n_vis, top_k)` best rows, ties to the lower row); what differs is 4 heads
//! instead of 32 (the reference zero-pads to 32 for DeepGEMM, which adds `relu(0) * 0 = 0`), no Hadamard, no rope, LayerNorm
//! keys and queries instead, and the FP8 steps below. `mistrallarge4`'s attention is MLA with a latent, YaRN and SSMax; nothing
//! of its body applies, only the list-then-attend shape.
//!
//! # Sharing
//!
//! `dsa.sharing` has one entry per `M` and `*` sublayer and the reference reads the `*` ones only
//! (`index_topk_pattern`, `layer_pattern.py:105-115`): `"full"` is a layer with its own indexer that is sparse, `"shared"` is
//! sparse without an indexer (it reads the list the last indexer layer left in the shared top-k buffer, so it reuses the
//! previous one), and `"off"` marks no indexer and not sparse. In Nano every `*` is `"full"` (8 of 8; the `"off"` entries sit at
//! the `M` sublayers and mean nothing there), so each attention layer scores its own rows. [`Layer::full`] and
//! [`Layer::shared`] are the two layers; [`Sharing::from_mode`] refuses `"off"` on an attention layer by name, because the
//! reference builds that layer through the same class with no indexer and would read a stale buffer: its meaning is not
//! readable and Nano has none.
//!
//! # Where the reference rounds, and the steps this has for it
//!
//! Every value between two operations here is an f32 and every dot product is accumulated in f64 and rounded once, so the
//! result does not depend on a summation order. The reference holds bf16 between operations (projection outputs, the
//! `k_norm` result before it is quantised, `p` before the PV dot, the output) and fp32 inside kernels; those bf16 roundings
//! are not applied. The oracle measured the reference's bf16 points against this math at a relative deviation of `2.7e-3` on
//! the output of one row (`tools/ref/mistral5/attn_ref.py`, printed on every run). Two FP8 roundings are explicit, each its own
//! switch in [`Precision`], both on in Nano and neither a default of the engine:
//!
//! * [`IndexRounding::Fp8`] (`dsa.fp8_indexer`): each head's 128 query values get one scale, `amax / 448` rounded up to a power
//!   of two, and become e4m3 (clamped to +-448, round to nearest even); the scale folds into the head weight
//!   (`w * q_scale * weights_scale`). Each key's 128 values do the same, the key's scale applied to its dot product. `relu`
//!   commutes with a positive scale, so folding is exact.
//! * [`KvRounding::Fp8DsMla`] (`dsa.fp8_kv_cache`): K and V of a row, 256 values each, take one such scale per 128 values and
//!   are stored as the 528-byte `fp8_ds_mla` row `[K e4m3 | V e4m3 | 4 f32 scales]`; the attention reads them back as
//!   `code * scale`. The MTP layer has this off (bf16 rows).
//!
//! The reference rounds at three more places this module does not model: the MXFP8 activation quantisation in front of every
//! FP8 linear (`wq`, `wk`, `wv`, `wo`, the indexer's `wq_b`; fused into the wide-residual read for the first four's input),
//! the bf16 roundings above, and `p.to(bf16)` before the PV dot. A card body compares at the linear boundary.
//!
//! # Bytes per position
//!
//! The K/V row is 528 bytes in the reference's FP8 format (1024 in bf16) and the indexer key row 132 bytes (128 e4m3 and one f32
//! scale; 256 in bf16). Nano has 8 attention layers: `8 * (528 + 132) = 5280` bytes per position, 5.28 MB per 1k positions
//! (derived; [`Shape::nano_bytes_per_position`] and its test). The indexer reads every cached key row of a layer per token
//! (`132 * n` bytes), the attention reads `top_k` K/V rows (`528 * 2048 = 1,081,344` bytes) however long the context is.
//!
//! # What the reference leaves undefined, and the pin
//!
//! `top_k_per_row_prefill`, `top_k_per_row_decode` and `fused_mqa_topk` return an unordered list and take ties at the k-th
//! score in atomic order (`fused_mqa_topk.py:76`); no readable code fixes a tie rule. [`select_top_k`] fixes it: ties go to
//! the lower row, `-0.0` and `+0.0` are one value. With real keys exact ties are rare except at `relu`'s zero, where a key
//! whose heads all dot to `<= 0` scores exactly 0: one key in 16 for four independent heads, about half of them when the heads
//! agree.

use std::fmt;

use thiserror::Error;

use super::forward::{Shared, par_chunks};

/// Values under one FP8 scale in the K/V rows and in the indexer's query heads and keys (`quant_block_size 128`).
pub const FP8_GROUP: usize = 128;
/// The largest finite e4m3 value; a group's scale is its `amax / E4M3_MAX` rounded up to a power of two.
pub const E4M3_MAX: f32 = 448.0;

/// What a call of this module refused, by name.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AttnError {
    /// A shape field that cannot describe a layer, or an FP8 switch whose group size the shape does not meet.
    #[error("shape: {0}")]
    Shape(&'static str),
    /// A weight slice of another length than the shape needs.
    #[error("{tensor}: {got} values, the shape needs {want}")]
    WeightLen {
        /// The tensor, by its name in the checkpoint.
        tensor: &'static str,
        /// The length given.
        got: usize,
        /// The length the shape needs.
        want: usize,
    },
    /// An input that is not whole rows of `hidden` values.
    #[error("input is {got} values, rows of {hidden} cannot make that")]
    InputLen {
        /// The length given.
        got: usize,
        /// The row width.
        hidden: usize,
    },
    /// A NaN or infinity where the math is undefined.
    #[error("{what} is not finite")]
    NonFinite {
        /// Which value.
        what: &'static str,
    },
    /// A sharing string the reference does not read.
    #[error("sharing mode {0:?} is not one of \"full\", \"shared\", \"off\"")]
    UnknownSharing(String),
    /// `"off"` on an attention layer: the reference gives such a layer no indexer and no list of its own, its meaning is not
    /// readable, and Nano has none.
    #[error(
        "sharing \"off\" on an attention layer has no defined meaning in the reference's readable code"
    )]
    OffOnAttention,
    /// A list handed to a layer that computes its own, or none handed to a layer that reuses one.
    #[error("{0}")]
    SharingMismatch(&'static str),
    /// A position past the rows cached.
    #[error("position {pos} is past the {rows} cached rows")]
    PositionPastCache {
        /// The position asked for.
        pos: usize,
        /// The rows cached.
        rows: usize,
    },
    /// A cache built by a layer of another precision or sharing mode.
    #[error("the cache was built for a layer of another precision or sharing mode")]
    CacheMismatch,
    /// A list that is not strictly ascending, or names a row the token cannot see.
    #[error("the list is not strictly ascending rows at or below position {pos}")]
    BadList {
        /// The token's position.
        pos: usize,
    },
}

/// Which of the reference's two sharing modes a `*` layer has. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sharing {
    /// `"full"`: its own indexer, its own list.
    Full,
    /// `"shared"`: no indexer, the previous indexer layer's list.
    Shared,
}

impl Sharing {
    /// The mode of one `dsa.sharing` entry read at a `*` sublayer.
    pub fn from_mode(mode: &str) -> Result<Sharing, AttnError> {
        match mode {
            "full" => Ok(Sharing::Full),
            "shared" => Ok(Sharing::Shared),
            "off" => Err(AttnError::OffOnAttention),
            other => Err(AttnError::UnknownSharing(other.to_owned())),
        }
    }
}

/// The dimensions of one `*` layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Width of the sublayer's input and output rows (`dim`).
    pub hidden: usize,
    /// Query heads (`n_heads`); the one key/value head is implied.
    pub n_heads: usize,
    /// Values of a query, key and value head (`head_dim`).
    pub head_dim: usize,
    /// Indexer query heads (`dsa.n_heads`).
    pub index_heads: usize,
    /// Values of an indexer head and of an index key (`dsa.head_dim`).
    pub index_head_dim: usize,
    /// Rows a token's list holds at most (`dsa.topk`).
    pub top_k: usize,
    /// Epsilon of both indexer LayerNorms (`dsa.norm_eps`), as the f32 the kernels take.
    pub index_norm_eps: f32,
}

impl Shape {
    /// Nano's `*` layer, from `params.json` (`dim`, `n_heads`, `head_dim`, `dsa`).
    pub const NANO: Shape = Shape {
        hidden: 3072,
        n_heads: 16,
        head_dim: 256,
        index_heads: 4,
        index_head_dim: 128,
        top_k: 2048,
        index_norm_eps: 1e-6,
    };

    /// Attention layers of Nano (`*` in `hybrid_layer_pattern`).
    pub const NANO_LAYERS: usize = 8;

    /// Bytes of one cached K/V row in the reference's format for `kv`.
    #[must_use]
    pub const fn kv_row_bytes(&self, kv: KvRounding) -> usize {
        match kv {
            KvRounding::Fp8DsMla => 2 * self.head_dim + 4 * (2 * self.head_dim / FP8_GROUP),
            KvRounding::Exact => 2 * self.head_dim * 2,
        }
    }

    /// Bytes of one cached index key in the reference's format for `index`.
    #[must_use]
    pub const fn index_row_bytes(&self, index: IndexRounding) -> usize {
        match index {
            IndexRounding::Fp8 => self.index_head_dim + 4 * (self.index_head_dim / FP8_GROUP),
            IndexRounding::Exact => self.index_head_dim * 2,
        }
    }

    /// Bytes one position costs across Nano's attention layers, K/V plus index keys, in the reference's formats.
    #[must_use]
    pub const fn nano_bytes_per_position(precision: Precision) -> usize {
        Shape::NANO_LAYERS
            * (Shape::NANO.kv_row_bytes(precision.kv)
                + Shape::NANO.index_row_bytes(precision.indexer))
    }

    fn check(&self, precision: Precision) -> Result<(), AttnError> {
        let dims = [
            self.hidden,
            self.n_heads,
            self.head_dim,
            self.index_heads,
            self.index_head_dim,
            self.top_k,
        ];
        if dims.contains(&0) {
            return Err(AttnError::Shape("every dimension is at least 1"));
        }
        if !(self.index_norm_eps.is_finite() && self.index_norm_eps > 0.0) {
            return Err(AttnError::Shape(
                "the indexer's LayerNorm epsilon is positive and finite",
            ));
        }
        if precision.kv == KvRounding::Fp8DsMla && !self.head_dim.is_multiple_of(FP8_GROUP) {
            return Err(AttnError::Shape(
                "the FP8 K/V row scales groups of 128: head_dim is a multiple of 128",
            ));
        }
        if precision.indexer == IndexRounding::Fp8 && self.index_head_dim != FP8_GROUP {
            return Err(AttnError::Shape(
                "the FP8 indexer kernels take heads of exactly 128 values",
            ));
        }
        let floors = precision.floors;
        if ![floors.index_q_amax, floors.index_k_amax, floors.kv_scale]
            .iter()
            .all(|f| f.is_finite() && *f >= 0.0)
        {
            return Err(AttnError::Shape("FP8 floors are finite and not negative"));
        }
        Ok(())
    }
}

/// How the indexer's query and keys are rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexRounding {
    /// No rounding step: the f32 values as computed (the reference's `dsa.fp8_indexer false` holds bf16 keys).
    Exact,
    /// The reference's UE8M0 e4m3 quantisation of each query head and each key (`dsa.fp8_indexer true`).
    Fp8,
}

/// How the cached K and V rows are rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvRounding {
    /// No rounding step: the f32 values as computed (the reference's `fp8_kv_cache false` holds bf16 rows).
    Exact,
    /// The reference's 528-byte `fp8_ds_mla` row.
    Fp8DsMla,
}

/// The amax floors of the FP8 steps. A floor raises a group's amax before its scale is taken; 0 is no floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fp8Floors {
    /// `dsa_fp8_indexer_q_amax_floor`.
    pub index_q_amax: f32,
    /// `dsa_fp8_indexer_k_amax_floor`.
    pub index_k_amax: f32,
    /// `dsa_fp8_kv_cache_scale_floor`, times 448 to make an amax.
    pub kv_scale: f32,
}

impl Fp8Floors {
    /// What the reference's config reader gives Nano: `params.json` names no floor, and `mistral.py:607-614` turns an absent
    /// floor into 0.0 and sets the attribute, so the indexer's own default of 1e-10 is never reached.
    pub const NONE: Fp8Floors = Fp8Floors {
        index_q_amax: 0.0,
        index_k_amax: 0.0,
        kv_scale: 0.0,
    };
}

/// Which FP8 roundings a layer applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Precision {
    /// The indexer's query and key rounding.
    pub indexer: IndexRounding,
    /// The K/V row rounding.
    pub kv: KvRounding,
    /// The amax floors.
    pub floors: Fp8Floors,
}

impl Precision {
    /// Nano's 8 attention layers: FP8 indexer, FP8 K/V rows.
    pub const NANO: Precision = Precision {
        indexer: IndexRounding::Fp8,
        kv: KvRounding::Fp8DsMla,
        floors: Fp8Floors::NONE,
    };
    /// The MTP layer: FP8 indexer, bf16 K/V rows (`mtp.dsa.fp8_kv_cache false`).
    pub const MTP: Precision = Precision {
        indexer: IndexRounding::Fp8,
        kv: KvRounding::Exact,
        floors: Fp8Floors::NONE,
    };
    /// No rounding step at all: the reference math in f32.
    pub const EXACT: Precision = Precision {
        indexer: IndexRounding::Exact,
        kv: KvRounding::Exact,
        floors: Fp8Floors::NONE,
    };
}

/// The attention's weights, row-major `[out][in]` as the checkpoint stores them (`attention.wq` and the rest).
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    /// `wq`, `[n_heads * head_dim][hidden]`; head `h` is rows `h * head_dim ..`.
    pub wq: &'a [f32],
    /// `wk`, `[head_dim][hidden]`.
    pub wk: &'a [f32],
    /// `wv`, `[head_dim][hidden]`.
    pub wv: &'a [f32],
    /// `wo`, `[hidden][n_heads * head_dim]`.
    pub wo: &'a [f32],
}

/// The indexer's weights (`attention.indexer.*`).
#[derive(Clone, Copy, Debug)]
pub struct IndexerWeights<'a> {
    /// `q_input_norm.weight`, `[hidden]`.
    pub q_input_norm_weight: &'a [f32],
    /// `q_input_norm.bias`, `[hidden]`.
    pub q_input_norm_bias: &'a [f32],
    /// `wq_b`, `[index_heads * index_head_dim][hidden]`.
    pub wq_b: &'a [f32],
    /// `wk`, `[index_head_dim][hidden]`.
    pub wk: &'a [f32],
    /// `weights_proj`, `[index_heads][hidden]`.
    pub weights_proj: &'a [f32],
    /// `k_norm.weight`, `[index_head_dim]`.
    pub k_norm_weight: &'a [f32],
    /// `k_norm.bias`, `[index_head_dim]`.
    pub k_norm_bias: &'a [f32],
}

enum Lists<'a> {
    Own(IndexerWeights<'a>),
    Previous,
}

/// One `*` layer: its weights, its shape and the roundings it applies.
pub struct Layer<'a> {
    shape: Shape,
    weights: Weights<'a>,
    lists: Lists<'a>,
    precision: Precision,
}

/// The rows a layer has cached: K/V per position, and index keys when the layer has an indexer.
pub struct Cache {
    rows: usize,
    kv: KvStore,
    index: IndexStore,
}

enum KvStore {
    Exact {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    /// `rows * 528` bytes (for head_dim 256), each row `[K codes | V codes | f32 scales]`.
    Fp8 {
        bytes: Vec<u8>,
        row_bytes: usize,
    },
}

enum IndexStore {
    None,
    Exact(Vec<f32>),
    /// `rows * 132` bytes, each row `[128 codes | f32 scale]`.
    Fp8 {
        bytes: Vec<u8>,
        row_bytes: usize,
    },
}

/// What one token's pass gave.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// The sublayer's output, `[hidden]`.
    pub y: Vec<f32>,
    /// The attention before `wo`, `[n_heads * head_dim]`.
    pub attention: Vec<f32>,
    /// The rows attended, ascending.
    pub list: Vec<u32>,
    /// The indexer's score of every row `0..=pos`; empty on a layer that reuses a list.
    pub scores: Vec<f32>,
}

impl<'a> Layer<'a> {
    /// A layer with its own indexer (`"full"`).
    pub fn full(
        shape: Shape,
        weights: Weights<'a>,
        indexer: IndexerWeights<'a>,
        precision: Precision,
    ) -> Result<Layer<'a>, AttnError> {
        shape.check(precision)?;
        check_weights(&shape, &weights)?;
        check_indexer(&shape, &indexer)?;
        Ok(Layer {
            shape,
            weights,
            lists: Lists::Own(indexer),
            precision,
        })
    }

    /// A layer that reads the list of the last indexer layer (`"shared"`).
    pub fn shared(
        shape: Shape,
        weights: Weights<'a>,
        precision: Precision,
    ) -> Result<Layer<'a>, AttnError> {
        shape.check(precision)?;
        check_weights(&shape, &weights)?;
        Ok(Layer {
            shape,
            weights,
            lists: Lists::Previous,
            precision,
        })
    }

    /// Which sharing mode this layer is.
    #[must_use]
    pub fn sharing(&self) -> Sharing {
        match self.lists {
            Lists::Own(_) => Sharing::Full,
            Lists::Previous => Sharing::Shared,
        }
    }

    /// Bytes one cached position takes on this layer in the reference's formats.
    #[must_use]
    pub fn bytes_per_position(&self) -> usize {
        let index = match self.lists {
            Lists::Own(_) => self.shape.index_row_bytes(self.precision.indexer),
            Lists::Previous => 0,
        };
        self.shape.kv_row_bytes(self.precision.kv) + index
    }

    /// An empty cache for this layer.
    #[must_use]
    pub fn new_cache(&self) -> Cache {
        let kv = match self.precision.kv {
            KvRounding::Exact => KvStore::Exact {
                k: Vec::new(),
                v: Vec::new(),
            },
            KvRounding::Fp8DsMla => KvStore::Fp8 {
                bytes: Vec::new(),
                row_bytes: self.shape.kv_row_bytes(KvRounding::Fp8DsMla),
            },
        };
        let index = match (&self.lists, self.precision.indexer) {
            (Lists::Previous, _) => IndexStore::None,
            (Lists::Own(_), IndexRounding::Exact) => IndexStore::Exact(Vec::new()),
            (Lists::Own(_), IndexRounding::Fp8) => IndexStore::Fp8 {
                bytes: Vec::new(),
                row_bytes: self.shape.index_row_bytes(IndexRounding::Fp8),
            },
        };
        Cache { rows: 0, kv, index }
    }

    /// Projects K, V and (with an indexer) the index key of every row of `x` (`[t][hidden]`) and caches them at the next
    /// positions.
    pub fn append(&self, cache: &mut Cache, x: &[f32]) -> Result<(), AttnError> {
        let hidden = self.shape.hidden;
        self.check_cache(cache)?;
        let rows = self.rows_of(x)?;
        let mut k = vec![0.0f32; self.shape.head_dim];
        let mut v = vec![0.0f32; self.shape.head_dim];
        for t in 0..rows {
            let xr = &x[t * hidden..(t + 1) * hidden];
            project(self.weights.wk, xr, &mut k);
            project(self.weights.wv, xr, &mut v);
            self.push_kv(cache, &k, &v);
            if let Lists::Own(ix) = &self.lists {
                self.push_index_key(cache, ix, xr);
            }
            cache.rows += 1;
        }
        Ok(())
    }

    /// The pass of the token at `pos` over the rows `0..=pos` already cached, `x_row` its normed input. A `"full"` layer is given
    /// `previous: None` and lists its own rows; a `"shared"` layer is given the list to reuse.
    pub fn row(
        &self,
        cache: &Cache,
        pos: usize,
        x_row: &[f32],
        previous: Option<&[u32]>,
    ) -> Result<Row, AttnError> {
        if x_row.len() != self.shape.hidden {
            return Err(AttnError::InputLen {
                got: x_row.len(),
                hidden: self.shape.hidden,
            });
        }
        if !x_row.iter().all(|v| v.is_finite()) {
            return Err(AttnError::NonFinite {
                what: "the input row",
            });
        }
        self.check_cache(cache)?;
        if pos >= cache.rows {
            return Err(AttnError::PositionPastCache {
                pos,
                rows: cache.rows,
            });
        }
        let (list, scores) = match (&self.lists, previous) {
            (Lists::Own(ix), None) => {
                let scores = self.index_scores(cache, ix, pos, x_row)?;
                (select_top_k(&scores, self.shape.top_k)?, scores)
            }
            (Lists::Own(_), Some(_)) => {
                return Err(AttnError::SharingMismatch(
                    "a \"full\" layer lists its own rows; no list is given to it",
                ));
            }
            (Lists::Previous, Some(list)) => {
                if !list.windows(2).all(|w| w[0] < w[1])
                    || list.last().is_some_and(|&r| r as usize > pos)
                {
                    return Err(AttnError::BadList { pos });
                }
                (list.to_vec(), Vec::new())
            }
            (Lists::Previous, None) => {
                return Err(AttnError::SharingMismatch(
                    "a \"shared\" layer reuses a list; none is given",
                ));
            }
        };
        let (attention, y) = self.attend(cache, x_row, &list);
        Ok(Row {
            y,
            attention,
            list,
            scores,
        })
    }

    /// Appends the `x` rows, then runs the pass of every one of them: the prompt pass. `lists` is the previous layer's
    /// list of each row for a `"shared"` layer.
    pub fn prompt(
        &self,
        cache: &mut Cache,
        x: &[f32],
        lists: Option<&[Vec<u32>]>,
    ) -> Result<Vec<Row>, AttnError> {
        let first = cache.rows;
        self.append(cache, x)?;
        let hidden = self.shape.hidden;
        let mut out = Vec::with_capacity(cache.rows - first);
        for t in 0..cache.rows - first {
            let previous = lists.and_then(|l| l.get(t)).map(Vec::as_slice);
            out.push(self.row(cache, first + t, &x[t * hidden..(t + 1) * hidden], previous)?);
        }
        Ok(out)
    }

    /// Appends one row and runs its pass: the decode step.
    pub fn step(
        &self,
        cache: &mut Cache,
        x_row: &[f32],
        previous: Option<&[u32]>,
    ) -> Result<Row, AttnError> {
        self.append(cache, x_row)?;
        self.row(cache, cache.rows - 1, x_row, previous)
    }

    fn check_cache(&self, cache: &Cache) -> Result<(), AttnError> {
        let kv = matches!(
            (&cache.kv, self.precision.kv),
            (KvStore::Exact { .. }, KvRounding::Exact)
                | (KvStore::Fp8 { .. }, KvRounding::Fp8DsMla)
        );
        let index = matches!(
            (&cache.index, &self.lists, self.precision.indexer),
            (IndexStore::None, Lists::Previous, _)
                | (IndexStore::Exact(_), Lists::Own(_), IndexRounding::Exact)
                | (IndexStore::Fp8 { .. }, Lists::Own(_), IndexRounding::Fp8)
        );
        if kv && index {
            Ok(())
        } else {
            Err(AttnError::CacheMismatch)
        }
    }

    fn rows_of(&self, x: &[f32]) -> Result<usize, AttnError> {
        let hidden = self.shape.hidden;
        if !x.len().is_multiple_of(hidden) {
            return Err(AttnError::InputLen {
                got: x.len(),
                hidden,
            });
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(AttnError::NonFinite { what: "the input" });
        }
        Ok(x.len() / hidden)
    }

    fn push_kv(&self, cache: &mut Cache, k: &[f32], v: &[f32]) {
        match &mut cache.kv {
            KvStore::Exact { k: ks, v: vs } => {
                ks.extend_from_slice(k);
                vs.extend_from_slice(v);
            }
            KvStore::Fp8 { bytes, row_bytes } => {
                // Layout `sparse_mqa_fp8_cache.py:45-66`: K codes, V codes, then the scales of K's groups and V's groups.
                let hd = self.shape.head_dim;
                let groups = hd / FP8_GROUP;
                let start = bytes.len();
                bytes.resize(start + *row_bytes, 0);
                let row = &mut bytes[start..];
                let (codes, scales) = row.split_at_mut(2 * hd);
                let floor = E4M3_MAX * self.precision.floors.kv_scale;
                for (part, values) in [k, v].into_iter().enumerate() {
                    for g in 0..groups {
                        let lo = part * hd + g * FP8_GROUP;
                        let scale = quantize_group(
                            &values[g * FP8_GROUP..(g + 1) * FP8_GROUP],
                            floor,
                            &mut codes[lo..lo + FP8_GROUP],
                        );
                        let at = 4 * (part * groups + g);
                        scales[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                    }
                }
            }
        }
    }

    fn push_index_key(&self, cache: &mut Cache, ix: &IndexerWeights<'_>, x: &[f32]) {
        let nd = self.shape.index_head_dim;
        let mut raw = vec![0.0f32; nd];
        project(ix.wk, x, &mut raw);
        let mut key = vec![0.0f32; nd];
        layer_norm(
            &raw,
            ix.k_norm_weight,
            ix.k_norm_bias,
            self.shape.index_norm_eps,
            &mut key,
        );
        match &mut cache.index {
            IndexStore::Exact(keys) => keys.extend_from_slice(&key),
            IndexStore::Fp8 { bytes, row_bytes } => {
                let start = bytes.len();
                bytes.resize(start + *row_bytes, 0);
                let (codes, scale) = bytes[start..].split_at_mut(nd);
                let s = quantize_group(&key, self.precision.floors.index_k_amax, codes);
                scale.copy_from_slice(&s.to_le_bytes());
            }
            IndexStore::None => {}
        }
    }

    /// The scores of rows `0..=pos` for the token at `pos`.
    fn index_scores(
        &self,
        cache: &Cache,
        ix: &IndexerWeights<'_>,
        pos: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, AttnError> {
        let (nh, nd) = (self.shape.index_heads, self.shape.index_head_dim);
        let mut q_in = vec![0.0f32; self.shape.hidden];
        layer_norm(
            x,
            ix.q_input_norm_weight,
            ix.q_input_norm_bias,
            self.shape.index_norm_eps,
            &mut q_in,
        );
        let mut q = vec![0.0f32; nh * nd];
        project(ix.wq_b, &q_in, &mut q);
        let mut w = vec![0.0f32; nh];
        project(ix.weights_proj, x, &mut w); // the head weights read the normed input, not the query's LayerNorm
        let weights_scale = ((nd as f64).powf(-0.5) * (nh as f64).powf(-0.5)) as f32;
        let n_vis = pos + 1;
        let mut scores = vec![0.0f32; n_vis];
        match (&cache.index, self.precision.indexer) {
            (IndexStore::Exact(keys), IndexRounding::Exact) => {
                let head_w: Vec<f32> = w.iter().map(|h| h * weights_scale).collect();
                for (j, s) in scores.iter_mut().enumerate() {
                    let key = &keys[j * nd..(j + 1) * nd];
                    *s = head_sum(
                        &head_w,
                        (0..nh).map(|h| (dot(&q[h * nd..(h + 1) * nd], key) as f32, 1.0)),
                    );
                }
            }
            (IndexStore::Fp8 { bytes, row_bytes }, IndexRounding::Fp8) => {
                // Each head's query to e4m3 with its own scale; the scale folds into the head weight (`w * q_scale`, then
                // `* weights_scale`, f32 each), and the keys' scale applies to the dot.
                let mut head_w = vec![0.0f32; nh];
                let mut q_dec = vec![0.0f32; nh * nd];
                let mut codes = vec![0u8; nd];
                for h in 0..nh {
                    let scale = quantize_group(
                        &q[h * nd..(h + 1) * nd],
                        self.precision.floors.index_q_amax,
                        &mut codes,
                    );
                    head_w[h] = (w[h] * scale) * weights_scale;
                    for (d, c) in q_dec[h * nd..(h + 1) * nd].iter_mut().zip(&codes) {
                        *d = E4M3_TABLE[usize::from(*c)];
                    }
                }
                for (j, s) in scores.iter_mut().enumerate() {
                    let row = &bytes[j * row_bytes..(j + 1) * row_bytes];
                    let (key_codes, scale) = row.split_at(nd);
                    let key_scale = f32::from_le_bytes([scale[0], scale[1], scale[2], scale[3]]);
                    *s = head_sum(
                        &head_w,
                        (0..nh).map(|h| {
                            (
                                dot_codes(&q_dec[h * nd..(h + 1) * nd], key_codes) as f32,
                                key_scale,
                            )
                        }),
                    );
                }
            }
            _ => return Err(AttnError::CacheMismatch),
        }
        if !scores.iter().all(|s| s.is_finite()) {
            return Err(AttnError::NonFinite {
                what: "an indexer score",
            });
        }
        Ok(scores)
    }

    /// Softmax attention of the 16 heads over the listed rows, then `wo`. Returns `(attention, y)`.
    fn attend(&self, cache: &Cache, x: &[f32], list: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let (nh, hd) = (self.shape.n_heads, self.shape.head_dim);
        let mut q = vec![0.0f32; nh * hd];
        project(self.weights.wq, x, &mut q);
        let (k, v) = gather_kv(cache, list, hd);
        let scale = 1.0 / (hd as f64).sqrt();
        let mut attention = vec![0.0f32; nh * hd];
        let mut p = vec![0.0f64; list.len()];
        let mut acc = vec![0.0f64; hd];
        for h in 0..nh {
            let qh: Vec<f64> = q[h * hd..(h + 1) * hd]
                .iter()
                .map(|&e| f64::from(e))
                .collect();
            for (j, pj) in p.iter_mut().enumerate() {
                *pj = qh
                    .iter()
                    .zip(&k[j * hd..(j + 1) * hd])
                    .fold(0.0, |a, (x, y)| a + x * y)
                    * scale;
            }
            let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for pj in &mut p {
                *pj = (*pj - max).exp();
                sum += *pj;
            }
            acc.fill(0.0);
            for (j, pj) in p.iter().enumerate() {
                for (a, vd) in acc.iter_mut().zip(&v[j * hd..(j + 1) * hd]) {
                    *a += pj * vd;
                }
            }
            for (o, a) in attention[h * hd..(h + 1) * hd].iter_mut().zip(&acc) {
                *o = (a / sum) as f32;
            }
        }
        let mut y = vec![0.0f32; self.shape.hidden];
        project(self.weights.wo, &attention, &mut y);
        (attention, y)
    }
}

fn check_weights(shape: &Shape, w: &Weights<'_>) -> Result<(), AttnError> {
    let q = shape.n_heads * shape.head_dim;
    check_len("attention.wq", w.wq.len(), q * shape.hidden)?;
    check_len("attention.wk", w.wk.len(), shape.head_dim * shape.hidden)?;
    check_len("attention.wv", w.wv.len(), shape.head_dim * shape.hidden)?;
    check_len("attention.wo", w.wo.len(), shape.hidden * q)
}

fn check_indexer(shape: &Shape, ix: &IndexerWeights<'_>) -> Result<(), AttnError> {
    let nd = shape.index_head_dim;
    check_len(
        "indexer.q_input_norm.weight",
        ix.q_input_norm_weight.len(),
        shape.hidden,
    )?;
    check_len(
        "indexer.q_input_norm.bias",
        ix.q_input_norm_bias.len(),
        shape.hidden,
    )?;
    check_len(
        "indexer.wq_b",
        ix.wq_b.len(),
        shape.index_heads * nd * shape.hidden,
    )?;
    check_len("indexer.wk", ix.wk.len(), nd * shape.hidden)?;
    check_len(
        "indexer.weights_proj",
        ix.weights_proj.len(),
        shape.index_heads * shape.hidden,
    )?;
    check_len("indexer.k_norm.weight", ix.k_norm_weight.len(), nd)?;
    check_len("indexer.k_norm.bias", ix.k_norm_bias.len(), nd)
}

fn check_len(tensor: &'static str, got: usize, want: usize) -> Result<(), AttnError> {
    if got == want {
        Ok(())
    } else {
        Err(AttnError::WeightLen { tensor, got, want })
    }
}

impl Cache {
    /// Positions cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether no position is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// FNV-1a 64 over the FP8 K/V rows (the reference's 528-byte layout), `None` when the rows are not FP8.
    #[must_use]
    pub fn kv_digest(&self) -> Option<u64> {
        match &self.kv {
            KvStore::Fp8 { bytes, .. } => Some(fnv1a64(bytes)),
            KvStore::Exact { .. } => None,
        }
    }

    /// FNV-1a 64 over the FP8 index key rows (128 codes and the f32 scale, 132 bytes), `None` when they are not FP8.
    #[must_use]
    pub fn index_digest(&self) -> Option<u64> {
        match &self.index {
            IndexStore::Fp8 { bytes, .. } => Some(fnv1a64(bytes)),
            IndexStore::None | IndexStore::Exact(_) => None,
        }
    }
}

impl fmt::Debug for Cache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Cache({} rows)", self.rows)
    }
}

/// K and V of the listed rows as f64, `[list.len()][head_dim]` each; an FP8 row reads back as `code * scale`.
fn gather_kv(cache: &Cache, list: &[u32], hd: usize) -> (Vec<f64>, Vec<f64>) {
    let mut k = Vec::with_capacity(list.len() * hd);
    let mut v = Vec::with_capacity(list.len() * hd);
    match &cache.kv {
        KvStore::Exact { k: ks, v: vs } => {
            for &j in list {
                let j = j as usize;
                k.extend(ks[j * hd..(j + 1) * hd].iter().map(|&e| f64::from(e)));
                v.extend(vs[j * hd..(j + 1) * hd].iter().map(|&e| f64::from(e)));
            }
        }
        KvStore::Fp8 { bytes, row_bytes } => {
            let groups = hd / FP8_GROUP;
            for &j in list {
                let row = &bytes[j as usize * row_bytes..(j as usize + 1) * row_bytes];
                let (codes, scales) = row.split_at(2 * hd);
                for (part, out) in [&mut k, &mut v].into_iter().enumerate() {
                    for g in 0..groups {
                        let at = 4 * (part * groups + g);
                        let scale = f32::from_le_bytes([
                            scales[at],
                            scales[at + 1],
                            scales[at + 2],
                            scales[at + 3],
                        ]);
                        let lo = part * hd + g * FP8_GROUP;
                        out.extend(
                            codes[lo..lo + FP8_GROUP]
                                .iter()
                                .map(|&c| f64::from(E4M3_TABLE[usize::from(c)] * scale)),
                        );
                    }
                }
            }
        }
    }
    (k, v)
}

/// `sum_h w_h * relu(dot_h * scale)` over the heads, the head sum accumulated in f64 from `+0.0` and rounded once; `-0.0` is
/// `+0.0`. `dots` yields each head's f32 dot product and the f32 scale it takes (1 where the key has none).
fn head_sum(head_w: &[f32], dots: impl Iterator<Item = (f32, f32)>) -> f32 {
    let mut sum = 0.0f64;
    for (w, (d, scale)) in head_w.iter().zip(dots) {
        let d = d * scale;
        let relu = if d > 0.0 { d } else { 0.0 };
        sum += f64::from(*w) * f64::from(relu);
    }
    let s = sum as f32;
    if s == 0.0 { 0.0 } else { s }
}

/// The `top_k` best rows of `scores` — descending score, ties to the lower row, `-0.0` and `+0.0` one value — as a strictly
/// ascending list. With `scores.len() <= top_k` the list is every row. A non-finite score is refused by name.
pub fn select_top_k(scores: &[f32], top_k: usize) -> Result<Vec<u32>, AttnError> {
    if !scores.iter().all(|s| s.is_finite()) {
        return Err(AttnError::NonFinite { what: "a score" });
    }
    if top_k == 0 {
        return Err(AttnError::Shape("a list holds at least one row"));
    }
    let n =
        u32::try_from(scores.len()).map_err(|_| AttnError::Shape("a list names rows by u32"))?;
    if scores.len() <= top_k {
        return Ok((0..n).collect());
    }
    let key = |j: u32| {
        let s = scores[j as usize];
        if s == 0.0 { 0.0 } else { s }
    };
    let mut order: Vec<u32> = (0..n).collect();
    order.select_nth_unstable_by(top_k - 1, |&a, &b| {
        key(b).total_cmp(&key(a)).then(a.cmp(&b))
    });
    order.truncate(top_k);
    order.sort_unstable();
    Ok(order)
}

/// Whether `list` is a top-`top_k` selection of `scores` under some tie order: strictly ascending rows, `min(n, top_k)` of them,
/// and no row outside the list scoring above a row inside (`-0.0` and `+0.0` one value). A kernel that takes ties in its own
/// order (the reference's does) is compared by this, not by list equality; the list [`select_top_k`] returns satisfies it.
#[must_use]
pub fn is_valid_top_k(scores: &[f32], list: &[u32], top_k: usize) -> bool {
    let key = |s: f32| if s == 0.0 { 0.0 } else { s };
    if !scores.iter().all(|s| s.is_finite())
        || list.len() != scores.len().min(top_k)
        || !list.windows(2).all(|w| w[0] < w[1])
        || list.last().is_some_and(|&r| r as usize >= scores.len())
    {
        return false;
    }
    let mut inside = vec![false; scores.len()];
    for &r in list {
        inside[r as usize] = true;
    }
    let floor = list
        .iter()
        .map(|&r| key(scores[r as usize]))
        .min_by(f32::total_cmp);
    let ceiling = scores
        .iter()
        .zip(&inside)
        .filter(|(_, i)| !**i)
        .map(|(s, _)| key(*s))
        .max_by(f32::total_cmp);
    match (floor, ceiling) {
        (Some(f), Some(c)) => f.total_cmp(&c).is_ge(),
        _ => true,
    }
}

/// `out = w x` for `w` row-major `[out.len()][x.len()]`: each value is a dot product accumulated in f64, rounded once to f32. A
/// product big enough to pay for a dispatch runs its rows on the pool; a row's value does not depend on the split.
fn project(w: &[f32], x: &[f32], out: &mut [f32]) {
    let k = x.len();
    let rows = out.len().min(w.len() / k.max(1));
    let shared = Shared::new(out);
    par_chunks(rows, rows * k, |r| {
        for j in r {
            let v = dot(&w[j * k..(j + 1) * k], x) as f32;
            // SAFETY: `j` is inside this chunk's range of `0..rows`, which no other chunk has.
            unsafe { shared.put(j, v) };
        }
    });
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |acc, (x, y)| acc + f64::from(*x) * f64::from(*y))
}

fn dot_codes(a: &[f32], codes: &[u8]) -> f64 {
    a.iter().zip(codes).fold(0.0, |acc, (x, c)| {
        acc + f64::from(*x) * f64::from(E4M3_TABLE[usize::from(*c)])
    })
}

/// LayerNorm with weight and bias (`vllm` `LayerNorm`): mean-centred, biased variance, f64 inside, f32 out.
fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f64;
    let mean = x.iter().fold(0.0f64, |a, &v| a + f64::from(v)) / n;
    let var = x
        .iter()
        .fold(0.0f64, |a, &v| a + (f64::from(v) - mean).powi(2))
        / n;
    let rstd = 1.0 / (var + f64::from(eps)).sqrt();
    for (((o, &v), &w), &b) in out.iter_mut().zip(x).zip(weight).zip(bias) {
        *o = ((f64::from(v) - mean) * rstd * f64::from(w) + f64::from(b)) as f32;
    }
}

/// The scale of a group of FP8 values: `max(amax, floor) / 448` in f32, rounded up to a power of two through the exponent bits
/// (`indexer.py:92-105`, `sparse_mqa_fp8_cache.py:54-59`). An all-zero group has scale 0.
#[must_use]
pub fn pow2_scale(amax: f32, floor: f32) -> f32 {
    let scale = amax.max(floor) / E4M3_MAX;
    f32::from_bits(scale.to_bits().wrapping_add(0x007F_FFFF) & 0x7F80_0000)
}

/// Writes the e4m3 codes of `values` under one scale and returns the scale: `code = e4m3(clamp(v / scale, +-448))`, nothing
/// but zero for a zero scale.
pub fn quantize_group(values: &[f32], floor: f32, codes: &mut [u8]) -> f32 {
    let amax = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = pow2_scale(amax, floor);
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    for (c, v) in codes.iter_mut().zip(values) {
        *c = e4m3_encode((*v * inv).clamp(-E4M3_MAX, E4M3_MAX));
    }
    scale
}

/// The e4m3 (`float8_e4m3fn`) code of a finite `x` with `|x| <= 448`, round to nearest even; `-0.0` is `0x80`.
///
/// # Panics
///
/// On a NaN or a magnitude past 448: the callers clamp first, and past 448 the next code is the format's NaN.
#[must_use]
pub fn e4m3_encode(x: f32) -> u8 {
    assert!(
        x.abs() <= E4M3_MAX,
        "e4m3_encode takes a finite value clamped to +-448, got {x}"
    );
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let mag = bits & 0x7FFF_FFFF;
    let code = if mag < 0x3C80_0000 {
        // Below 2^-6: subnormals, whole multiples of 2^-9; 8 is the smallest normal's code.
        (f32::from_bits(mag) * 512.0).round_ties_even() as u32
    } else {
        // Keep the top 3 mantissa bits with round-to-nearest-even; a carry moves into the exponent. The f32 exponent field
        // `e` is e4m3's `e - 120`.
        ((mag + 0x7_FFFF + ((mag >> 20) & 1)) >> 20) - (120 << 3)
    };
    sign | code as u8
}

/// The value of an e4m3 code (`0x7F` and `0xFF` are NaN).
const fn e4m3_value(code: u8) -> f32 {
    let e = ((code >> 3) & 0xF) as u32;
    let m = (code & 7) as u32;
    let mag = if e == 0xF && m == 7 {
        f32::NAN
    } else if e == 0 {
        m as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    };
    if code & 0x80 != 0 { -mag } else { mag }
}

static E4M3_TABLE: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = e4m3_value(i as u8);
        i += 1;
    }
    t
};

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    // The oracle's fixture (`tools/ref/mistral5/attn_ref.py` writes it; its docstring has the layout).
    const FIXTURE: &[u8] = include_bytes!("../../../../../tools/ref/mistral5/attn_fixture.bin");

    /// The fixture's layer is Nano's `*` layer with the hidden size cut to 64; everything the FP8 groups and the top-k meet
    /// (16 heads of 256, 4 indexer heads of 128, top_k 2048) is Nano's.
    const HIDDEN: usize = 64;
    const SHAPE: Shape = Shape {
        hidden: HIDDEN,
        ..Shape::NANO
    };

    // The generator both sides use: SplitMix64 outputs `seed + 1 ..= seed + n`, top 24 bits centred, over 2^23 (exact in f32).
    const SEED_W: u64 = 0x4D35_A77E_0000_0000;
    const SEED_X: u64 = 0x4D35_0A11_0000_0000;
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

    fn uniform(seed: u64, n: usize) -> Vec<f32> {
        (1..=n as u64)
            .map(|i| {
                let mut z = seed.wrapping_add(i.wrapping_mul(GAMMA));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 40) as i64 - (1 << 23)) as f32 / 8_388_608.0
            })
            .collect()
    }

    /// The fixture layer's weights, generated as the oracle generates them.
    struct Owned {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_nw: Vec<f32>,
        q_nb: Vec<f32>,
        wq_b: Vec<f32>,
        iwk: Vec<f32>,
        wp: Vec<f32>,
        k_nw: Vec<f32>,
        k_nb: Vec<f32>,
    }

    impl Owned {
        /// With `zero_ties` the four indexer heads read one query, so a key whose dot is `<= 0` scores exactly 0.
        fn generate(zero_ties: bool) -> Owned {
            let s_in = (3.0f64 / HIDDEN as f64).sqrt() as f32;
            let s_o = (3.0f64 / (16.0 * 256.0)).sqrt() as f32;
            let mat = |id: u64, n: usize, s: f32| -> Vec<f32> {
                uniform(SEED_W + id, n).into_iter().map(|u| u * s).collect()
            };
            let ln_w = |id: u64, n: usize| -> Vec<f32> {
                uniform(SEED_W + id, n)
                    .into_iter()
                    .map(|u| 1.0 + u * 0.25)
                    .collect()
            };
            let ln_b = |id: u64, n: usize| -> Vec<f32> {
                uniform(SEED_W + id, n)
                    .into_iter()
                    .map(|u| u * 0.25)
                    .collect()
            };
            let mut wq_b = mat(7, 4 * 128 * HIDDEN, s_in);
            if zero_ties {
                for h in 1..4 {
                    wq_b.copy_within(0..128 * HIDDEN, h * 128 * HIDDEN);
                }
            }
            Owned {
                wq: mat(1, 16 * 256 * HIDDEN, s_in),
                wk: mat(2, 256 * HIDDEN, s_in),
                wv: mat(3, 256 * HIDDEN, s_in),
                wo: mat(4, HIDDEN * 16 * 256, s_o),
                q_nw: ln_w(5, HIDDEN),
                q_nb: ln_b(6, HIDDEN),
                wq_b,
                iwk: mat(8, 128 * HIDDEN, s_in),
                wp: mat(9, 4 * HIDDEN, s_in),
                k_nw: ln_w(10, 128),
                k_nb: ln_b(11, 128),
            }
        }

        fn weights(&self) -> Weights<'_> {
            Weights {
                wq: &self.wq,
                wk: &self.wk,
                wv: &self.wv,
                wo: &self.wo,
            }
        }

        fn indexer(&self) -> IndexerWeights<'_> {
            IndexerWeights {
                q_input_norm_weight: &self.q_nw,
                q_input_norm_bias: &self.q_nb,
                wq_b: &self.wq_b,
                wk: &self.iwk,
                weights_proj: &self.wp,
                k_norm_weight: &self.k_nw,
                k_norm_bias: &self.k_nb,
            }
        }

        fn full(&self, precision: Precision) -> Layer<'_> {
            Layer::full(SHAPE, self.weights(), self.indexer(), precision)
                .expect("the fixture's shapes are valid")
        }
    }

    /// The input rows of a fixture case: plain, a base block repeated every `period` rows (`kind` 1), or plain from the zero-tie
    /// case's own seed (`kind` 2).
    fn gen_x(kind: u32, n: usize, period: usize) -> Vec<f32> {
        let s = 3.0f64.sqrt() as f32;
        if kind == 1 {
            let base: Vec<f32> = uniform(SEED_X + 5000, period * HIDDEN)
                .into_iter()
                .map(|u| u * s)
                .collect();
            return (0..n)
                .flat_map(|p| base[(p % period) * HIDDEN..(p % period + 1) * HIDDEN].to_vec())
                .collect();
        }
        let seed = SEED_X + n as u64 + if kind == 2 { 7000 } else { 0 };
        uniform(seed, n * HIDDEN)
            .into_iter()
            .map(|u| u * s)
            .collect()
    }

    // ---- the fixture reader
    struct Rd<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl<'a> Rd<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] {
            let s = &self.bytes[self.at..self.at + n];
            self.at += n;
            s
        }
        fn u8(&mut self) -> u8 {
            self.take(1)[0]
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().expect("4 bytes"))
        }
        fn u64(&mut self) -> u64 {
            u64::from_le_bytes(self.take(8).try_into().expect("8 bytes"))
        }
        fn f32(&mut self) -> f32 {
            f32::from_le_bytes(self.take(4).try_into().expect("4 bytes"))
        }
        fn f32s(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f32()).collect()
        }
    }

    struct FxRow {
        pos: usize,
        y: Vec<f32>,
        /// Empty when the row sees at most `top_k` rows (its list is every row).
        list: Vec<u32>,
        /// Empty when the oracle stored none.
        scores: Vec<f32>,
    }

    struct FxCombo {
        indexer_fp8: bool,
        kv_fp8: bool,
        kv_digest: u64,
        index_digest: u64,
        rows: Vec<FxRow>,
    }

    struct FxCase {
        name: String,
        n: usize,
        kind: u32,
        period: usize,
        combos: Vec<FxCombo>,
    }

    struct Fixture {
        codec: Vec<(f32, u8)>,
        scales: Vec<(f32, f32)>,
        cases: Vec<FxCase>,
    }

    impl Fixture {
        fn parse(bytes: &[u8]) -> Fixture {
            let mut r = Rd { bytes, at: 0 };
            assert_eq!(r.take(8), b"M5ATTNFX", "the fixture's magic");
            assert_eq!(r.u32(), 1, "the fixture's version");
            let codec = (0..r.u32()).map(|_| (r.f32(), r.u8())).collect();
            let scales = (0..r.u32()).map(|_| (r.f32(), r.f32())).collect();
            let mut cases = Vec::new();
            for _ in 0..r.u32() {
                let name_len = r.u32() as usize;
                let name = String::from_utf8(r.take(name_len).to_vec()).expect("a utf-8 case name");
                let (n, kind, period, ncombo) =
                    (r.u32() as usize, r.u32(), r.u32() as usize, r.u32());
                let mut combos = Vec::new();
                for _ in 0..ncombo {
                    let (indexer_fp8, kv_fp8) = (r.u8() == 1, r.u8() == 1);
                    r.take(2);
                    let (kv_digest, index_digest, nrows) = (r.u64(), r.u64(), r.u32());
                    let mut rows = Vec::new();
                    for _ in 0..nrows {
                        let pos = r.u32() as usize;
                        let y = r.f32s(HIDDEN);
                        let nlist = r.u32() as usize;
                        let list = (0..nlist)
                            .map(|_| u32::from(u16::from_le_bytes([r.u8(), r.u8()])))
                            .collect();
                        let nscores = r.u32() as usize;
                        rows.push(FxRow {
                            pos,
                            y,
                            list,
                            scores: r.f32s(nscores),
                        });
                    }
                    combos.push(FxCombo {
                        indexer_fp8,
                        kv_fp8,
                        kv_digest,
                        index_digest,
                        rows,
                    });
                }
                cases.push(FxCase {
                    name,
                    n,
                    kind,
                    period,
                    combos,
                });
            }
            assert_eq!(r.at, bytes.len(), "the whole fixture was read");
            Fixture {
                codec,
                scales,
                cases,
            }
        }

        fn case(&self, name: &str) -> &FxCase {
            self.cases
                .iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("no fixture case {name}"))
        }
    }

    fn fixture() -> &'static Fixture {
        static FX: OnceLock<Fixture> = OnceLock::new();
        FX.get_or_init(|| Fixture::parse(FIXTURE))
    }

    fn precision_of(indexer_fp8: bool, kv_fp8: bool) -> Precision {
        Precision {
            indexer: if indexer_fp8 {
                IndexRounding::Fp8
            } else {
                IndexRounding::Exact
            },
            kv: if kv_fp8 {
                KvRounding::Fp8DsMla
            } else {
                KvRounding::Exact
            },
            floors: Fp8Floors::NONE,
        }
    }

    fn max_rel(got: &[f32], want: &[f32]) -> f64 {
        let scale = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
        let diff = got.iter().zip(want).fold(0.0f64, |m, (g, w)| {
            m.max((f64::from(*g) - f64::from(*w)).abs())
        });
        if scale == 0.0 { diff } else { diff / scale }
    }

    /// The band of the output `y` of one row against the oracle, relative to the row's largest value: 2^-18.
    ///
    /// Derived, not fitted: the chain K, V -> scores -> softmax -> PV -> `wo` has five f32 stage boundaries, a stage value
    /// that differs from the oracle's moves by at most one ulp (2^-23 relative), and softmax amplifies a logit's relative
    /// error by its size, at most 6 on these seeded inputs (their logits have a standard deviation of 1): 5 * 6 * 2^-23 =
    /// 3.6e-6 < 2^-18 = 3.8e-6. A wrong list, scale or weight moves `y` by 1e-3 or more.
    const Y_BAND: f64 = 1.0 / 262_144.0;
    /// The band of an indexer score: four stage values (q, k, the head weight, the dot) of one ulp each, summed over 4 heads
    /// without cancellation beyond the row's largest score: 4 * 2^-23 = 2^-21; kept at 2^-20.
    const SCORE_BAND: f64 = 1.0 / 1_048_576.0;

    /// The first rows a list holds that the oracle's does not, and the reverse, for a failing message.
    fn list_diff(got: &[u32], want: &[u32]) -> String {
        let only_got: Vec<u32> = got
            .iter()
            .copied()
            .filter(|r| want.binary_search(r).is_err())
            .collect();
        let only_want: Vec<u32> = want
            .iter()
            .copied()
            .filter(|r| got.binary_search(r).is_err())
            .collect();
        format!(
            "{} rows only in ours (first {:?}), {} only in the oracle's (first {:?})",
            only_got.len(),
            &only_got[..only_got.len().min(6)],
            only_want.len(),
            &only_want[..only_want.len().min(6)]
        )
    }

    fn run_case(name: &str) {
        let case = fixture().case(name);
        let x = gen_x(case.kind, case.n, case.period);
        let owned = Owned::generate(case.kind == 2);
        for combo in &case.combos {
            let tag = format!(
                "{name}/idx_fp8={} kv_fp8={}",
                combo.indexer_fp8, combo.kv_fp8
            );
            let layer = owned.full(precision_of(combo.indexer_fp8, combo.kv_fp8));
            let mut cache = layer.new_cache();
            layer
                .append(&mut cache, &x)
                .expect("the fixture's rows are finite");
            // The FP8 rows are bytes: equal to the oracle's torch float8 casts or not.
            assert_eq!(
                cache.kv_digest().unwrap_or(0),
                combo.kv_digest,
                "{tag}: the cached K/V rows' bytes"
            );
            assert_eq!(
                cache.index_digest().unwrap_or(0),
                combo.index_digest,
                "{tag}: the cached index key rows' bytes"
            );
            for row in &combo.rows {
                let got = layer
                    .row(
                        &cache,
                        row.pos,
                        &x[row.pos * HIDDEN..(row.pos + 1) * HIDDEN],
                        None,
                    )
                    .expect("a row of the fixture runs");
                let n_vis = row.pos + 1;
                if n_vis <= SHAPE.top_k {
                    assert!(
                        row.list.is_empty(),
                        "{tag} row {}: the oracle stores a list only past top_k",
                        row.pos
                    );
                    assert_eq!(
                        got.list,
                        (0..n_vis as u32).collect::<Vec<_>>(),
                        "{tag} row {}: dense below top_k",
                        row.pos
                    );
                } else {
                    assert_eq!(
                        got.list.len(),
                        SHAPE.top_k,
                        "{tag} row {}: list length",
                        row.pos
                    );
                    assert!(
                        is_valid_top_k(&got.scores, &got.list, SHAPE.top_k)
                            && is_valid_top_k(&got.scores, &row.list, SHAPE.top_k),
                        "{tag} row {}: a list is no top-k of our scores",
                        row.pos
                    );
                    assert!(
                        got.list == row.list,
                        "{tag} row {}: top-k list differs from the oracle: {}",
                        row.pos,
                        list_diff(&got.list, &row.list)
                    );
                }
                let y_rel = max_rel(&got.y, &row.y);
                assert!(
                    y_rel <= Y_BAND,
                    "{tag} row {}: y deviates from the oracle by {y_rel:e} (band {Y_BAND:e})",
                    row.pos
                );
                let s_rel = if row.scores.is_empty() {
                    0.0
                } else {
                    assert_eq!(
                        got.scores.len(),
                        row.scores.len(),
                        "{tag} row {}: score count",
                        row.pos
                    );
                    let rel = max_rel(&got.scores, &row.scores);
                    assert!(
                        rel <= SCORE_BAND,
                        "{tag} row {}: scores deviate from the oracle by {rel:e} (band {SCORE_BAND:e})",
                        row.pos
                    );
                    rel
                };
                eprintln!(
                    "attn {tag} row {}: y max rel {y_rel:.2e}, scores max rel {s_rel:.2e}",
                    row.pos
                );
            }
        }
    }

    #[test]
    fn fixture_is_small_and_whole() {
        assert!(
            FIXTURE.len() < 200_000,
            "the fixture is {} bytes",
            FIXTURE.len()
        );
        let fx = fixture();
        let names: Vec<&str> = fx.cases.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            ["n1", "n64", "n2048", "n3000", "dup3000", "zero3000"]
        );
        assert_eq!(fx.case("n3000").n, 3000);
    }

    #[test]
    fn one_position() {
        run_case("n1");
    }

    #[test]
    fn sixty_four_positions_all_four_roundings() {
        run_case("n64");
    }

    #[test]
    fn two_thousand_and_forty_eight_positions() {
        run_case("n2048");
    }

    #[test]
    fn three_thousand_positions_select_the_top_k() {
        run_case("n3000");
    }

    #[test]
    fn triplicated_rows_tie_at_the_kth_place() {
        run_case("dup3000");
    }

    #[test]
    fn zero_scores_tie_at_the_kth_place() {
        run_case("zero3000");
    }

    #[test]
    fn e4m3_encoder_is_torchs_on_every_vector() {
        let fx = fixture();
        assert!(fx.codec.len() > 1000, "{} codec vectors", fx.codec.len());
        for (v, c) in &fx.codec {
            assert_eq!(e4m3_encode(*v), *c, "e4m3 of {v:e} ({:#010x})", v.to_bits());
        }
        // The first 127 vectors are the 127 finite magnitudes and the mirrored half their negatives: the decoder is torch's.
        let half = fx.codec.len() / 2;
        for (v, c) in fx.codec[..127].iter().chain(&fx.codec[half..half + 127]) {
            assert_eq!(
                E4M3_TABLE[usize::from(*c)].to_bits(),
                v.to_bits(),
                "decode of code {c:#04x}"
            );
        }
        assert!(
            E4M3_TABLE[0x7F].is_nan() && E4M3_TABLE[0xFF].is_nan(),
            "0x7F and 0xFF are the format's NaN"
        );
        assert!(
            E4M3_TABLE[..127].windows(2).all(|w| w[0] < w[1]),
            "codes 0..=126 rise"
        );
        assert_eq!(E4M3_TABLE[0x7E], 448.0, "the largest finite value");
    }

    #[test]
    fn scale_is_amax_over_448_rounded_up_to_a_power_of_two() {
        for (amax, scale) in &fixture().scales {
            assert_eq!(
                pow2_scale(*amax, 0.0).to_bits(),
                scale.to_bits(),
                "scale of amax {amax:e}"
            );
        }
        assert_eq!(pow2_scale(448.0, 0.0), 1.0);
        assert_eq!(pow2_scale(448.5, 0.0), 2.0, "just past 448 goes up a power");
        assert_eq!(pow2_scale(0.0, 0.0), 0.0, "an all-zero group has scale 0");
        assert_eq!(
            pow2_scale(1.0, 448.0 * 4.0),
            4.0,
            "a floor raises the amax first"
        );
    }

    #[test]
    fn a_quantised_group_is_within_half_an_e4m3_step() {
        let values = uniform(77, 128);
        let mut codes = vec![0u8; 128];
        let scale = quantize_group(&values, 0.0, &mut codes);
        assert!(
            scale > 0.0 && scale.to_bits() & 0x007F_FFFF == 0,
            "the scale is a power of two"
        );
        for (v, c) in values.iter().zip(&codes) {
            let back = E4M3_TABLE[usize::from(*c)] * scale;
            // e4m3 keeps 3 mantissa bits: half a step is 2^-4 of a normal value, 2^-10 of the scale below the normals.
            assert!(
                (v - back).abs() <= v.abs() / 16.0 + scale / 1024.0,
                "{v} -> {back}"
            );
        }
        let mut zeros = vec![1u8; 128];
        assert_eq!(quantize_group(&[0.0; 128], 0.0, &mut zeros), 0.0);
        assert!(
            zeros.iter().all(|c| *c == 0),
            "an all-zero group is all zero codes"
        );
    }

    #[test]
    fn top_k_ties_go_to_the_lower_row() {
        assert_eq!(
            select_top_k(&[0.5, 0.9, 0.9, 0.9, 0.1, 0.9], 3),
            Ok(vec![1, 2, 3])
        );
        assert_eq!(
            select_top_k(&[3.0, 1.0, 1.0, 1.0, 2.0], 3),
            Ok(vec![0, 1, 4])
        );
        // -0.0 and +0.0 are one value, so row 0 (a -0.0) is not ranked below the +0.0 rows after it.
        assert_eq!(select_top_k(&[-0.0, 0.0, 0.0, 1.0], 2), Ok(vec![0, 3]));
        assert_eq!(select_top_k(&[0.0, -0.0, -0.0, 1.0], 3), Ok(vec![0, 1, 3]));
        assert_eq!(
            select_top_k(&[0.25, 0.5], 2),
            Ok(vec![0, 1]),
            "at most top_k rows: every row"
        );
        assert_eq!(select_top_k(&[], 4), Ok(vec![]));
        assert_eq!(
            select_top_k(&[1.0, f32::NAN], 1),
            Err(AttnError::NonFinite { what: "a score" })
        );
        assert!(matches!(select_top_k(&[1.0], 0), Err(AttnError::Shape(_))));
    }

    #[test]
    fn a_valid_top_k_is_any_tie_order() {
        let scores = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for list in [[0, 1, 5], [2, 4, 5], [1, 3, 5]] {
            assert!(is_valid_top_k(&scores, &list, 3), "{list:?}");
        }
        assert!(
            !is_valid_top_k(&scores, &[0, 1, 2], 3),
            "the 1.0 is left out"
        );
        assert!(!is_valid_top_k(&scores, &[0, 5], 3), "too short");
        assert!(!is_valid_top_k(&scores, &[5, 1, 0], 3), "not ascending");
        assert!(
            !is_valid_top_k(&scores, &[0, 1, 6], 3),
            "a row past the scores"
        );
        assert!(
            is_valid_top_k(&scores, &[0, 1, 2, 3, 4, 5], 8),
            "at most top_k rows: every row"
        );
        assert!(
            !is_valid_top_k(&[1.0, f32::NAN], &[0], 1),
            "a NaN score has no order"
        );
        let mixed = [-0.0, 0.0, 2.0, -1.0];
        assert!(
            is_valid_top_k(&mixed, &[0, 2], 2) && is_valid_top_k(&mixed, &[1, 2], 2),
            "one zero"
        );
        assert!(
            !is_valid_top_k(&mixed, &[2, 3], 2),
            "-1.0 is below the zeros"
        );
        assert_eq!(
            select_top_k(&scores, 3).map(|l| is_valid_top_k(&scores, &l, 3)),
            Ok(true)
        );
    }

    #[test]
    fn the_cache_bytes_are_the_references() {
        assert_eq!(
            Shape::NANO.kv_row_bytes(KvRounding::Fp8DsMla),
            528,
            "K 256 + V 256 e4m3 + 4 f32 scales"
        );
        assert_eq!(
            Shape::NANO.index_row_bytes(IndexRounding::Fp8),
            132,
            "128 e4m3 + one f32 scale"
        );
        assert_eq!(
            Shape::NANO.kv_row_bytes(KvRounding::Exact),
            1024,
            "bf16 K and V"
        );
        assert_eq!(
            Shape::NANO.index_row_bytes(IndexRounding::Exact),
            256,
            "bf16 key"
        );
        assert_eq!(
            Shape::nano_bytes_per_position(Precision::NANO),
            5280,
            "8 layers x (528 + 132)"
        );
        assert_eq!(
            Shape::NANO.top_k * Shape::NANO.kv_row_bytes(KvRounding::Fp8DsMla),
            1_081_344,
            "K/V bytes read per token"
        );
        let owned = Owned::generate(false);
        let layer = owned.full(Precision::NANO);
        assert_eq!(layer.bytes_per_position(), 660);
        let mut cache = layer.new_cache();
        layer
            .append(&mut cache, &gen_x(0, 5, 0))
            .expect("finite rows");
        assert_eq!(cache.len(), 5);
        assert!(matches!(&cache.kv, KvStore::Fp8 { bytes, .. } if bytes.len() == 5 * 528));
        assert!(matches!(&cache.index, IndexStore::Fp8 { bytes, .. } if bytes.len() == 5 * 132));
        let shared =
            Layer::shared(SHAPE, owned.weights(), Precision::NANO).expect("a shared layer");
        assert_eq!(
            shared.bytes_per_position(),
            528,
            "a layer without an indexer caches no index key"
        );
    }

    #[test]
    fn the_prompt_pass_is_the_steps_one_by_one() {
        let owned = Owned::generate(false);
        let x = gen_x(0, 64, 0);
        for precision in [Precision::NANO, Precision::EXACT, Precision::MTP] {
            let layer = owned.full(precision);
            let mut prompt_cache = layer.new_cache();
            let prompt = layer
                .prompt(&mut prompt_cache, &x, None)
                .expect("the prompt runs");
            let mut step_cache = layer.new_cache();
            for (t, want) in prompt.iter().enumerate() {
                let got = layer
                    .step(&mut step_cache, &x[t * HIDDEN..(t + 1) * HIDDEN], None)
                    .expect("a step runs");
                assert!(
                    got == *want,
                    "{precision:?} position {t}: the step differs from the prompt pass"
                );
                assert_eq!(
                    want.list,
                    (0..=t as u32).collect::<Vec<_>>(),
                    "dense below top_k"
                );
                assert_eq!(want.scores.len(), t + 1);
            }
            assert_eq!(prompt_cache.kv_digest(), step_cache.kv_digest());
            assert_eq!(prompt_cache.index_digest(), step_cache.index_digest());
        }
    }

    #[test]
    fn a_shared_layer_attends_the_list_it_is_given() {
        let owned = Owned::generate(false);
        let x = gen_x(0, 40, 0);
        let full = owned.full(Precision::NANO);
        let shared =
            Layer::shared(SHAPE, owned.weights(), Precision::NANO).expect("a shared layer");
        assert_eq!(
            (full.sharing(), shared.sharing()),
            (Sharing::Full, Sharing::Shared)
        );
        let mut full_cache = full.new_cache();
        let rows = full.prompt(&mut full_cache, &x, None).expect("full prompt");
        let lists: Vec<Vec<u32>> = rows.iter().map(|r| r.list.clone()).collect();
        let mut shared_cache = shared.new_cache();
        let again = shared
            .prompt(&mut shared_cache, &x, Some(&lists))
            .expect("shared prompt");
        for (a, b) in rows.iter().zip(&again) {
            assert_eq!(a.y, b.y, "same K/V, same list: the same output");
            assert!(b.scores.is_empty(), "a shared layer scores nothing");
        }
        // A hand-made list: rows 2 and 5 only, so the softmax is over two rows.
        let two = shared
            .row(
                &shared_cache,
                39,
                &x[39 * HIDDEN..40 * HIDDEN],
                Some(&[2, 5]),
            )
            .expect("two rows");
        assert_eq!(two.list, vec![2, 5]);
        assert_ne!(two.y, rows[39].y);
        let x39 = &x[39 * HIDDEN..40 * HIDDEN];
        assert_eq!(
            shared.row(&shared_cache, 39, x39, None),
            Err(AttnError::SharingMismatch(
                "a \"shared\" layer reuses a list; none is given"
            ))
        );
        assert!(matches!(
            full.row(&full_cache, 39, x39, Some(&[1])),
            Err(AttnError::SharingMismatch(_))
        ));
        assert_eq!(
            shared.row(
                &shared_cache,
                10,
                &x[10 * HIDDEN..11 * HIDDEN],
                Some(&[3, 11])
            ),
            Err(AttnError::BadList { pos: 10 })
        );
        assert_eq!(
            shared.row(
                &shared_cache,
                10,
                &x[10 * HIDDEN..11 * HIDDEN],
                Some(&[3, 3])
            ),
            Err(AttnError::BadList { pos: 10 })
        );
        assert_eq!(
            shared.row(
                &shared_cache,
                10,
                &x[10 * HIDDEN..11 * HIDDEN],
                Some(&[4, 3])
            ),
            Err(AttnError::BadList { pos: 10 })
        );
    }

    #[test]
    fn sharing_modes_are_read_by_name() {
        assert_eq!(Sharing::from_mode("full"), Ok(Sharing::Full));
        assert_eq!(Sharing::from_mode("shared"), Ok(Sharing::Shared));
        assert_eq!(Sharing::from_mode("off"), Err(AttnError::OffOnAttention));
        assert_eq!(
            Sharing::from_mode("Full"),
            Err(AttnError::UnknownSharing("Full".to_owned()))
        );
        // params.json of Nano: `hybrid_layer_pattern` and `dsa.sharing`, one entry per sublayer. Every `*` is "full"; every
        // "full" sits on a `*`; the "off" entries are at M, E and - sublayers, where they mean nothing.
        const PATTERN: &str =
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        const SHARING: &str = "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";
        let entries: Vec<&str> = SHARING.split(',').collect();
        assert_eq!(entries.len(), PATTERN.len(), "one entry per sublayer");
        let mut stars = 0;
        for (c, mode) in PATTERN.chars().zip(&entries) {
            assert_eq!(
                c == '*',
                *mode == "full",
                "sublayer {c:?} has sharing {mode}"
            );
            if c == '*' {
                stars += 1;
                assert_eq!(Sharing::from_mode(mode), Ok(Sharing::Full));
            }
        }
        assert_eq!(stars, Shape::NANO_LAYERS);
    }

    #[test]
    fn refusals_are_named() {
        let owned = Owned::generate(false);
        let layer = owned.full(Precision::NANO);
        let mut cache = layer.new_cache();
        // a weight of the wrong length
        let short = &owned.wq[1..];
        let bad = Weights {
            wq: short,
            ..owned.weights()
        };
        assert!(matches!(
            Layer::full(SHAPE, bad, owned.indexer(), Precision::NANO),
            Err(AttnError::WeightLen {
                tensor: "attention.wq",
                ..
            })
        ));
        // FP8 groups the shape cannot make
        let odd = Shape {
            head_dim: 100,
            ..SHAPE
        };
        assert!(matches!(
            Layer::shared(odd, owned.weights(), Precision::NANO),
            Err(AttnError::Shape(_))
        ));
        let narrow = Shape {
            index_head_dim: 64,
            ..SHAPE
        };
        assert!(matches!(
            Layer::shared(narrow, owned.weights(), Precision::NANO),
            Err(AttnError::Shape(_))
        ));
        // inputs
        assert_eq!(
            layer.append(&mut cache, &[0.0; HIDDEN + 1]),
            Err(AttnError::InputLen {
                got: HIDDEN + 1,
                hidden: HIDDEN
            })
        );
        let mut nan = vec![0.5f32; HIDDEN];
        nan[3] = f32::NAN;
        assert_eq!(
            layer.append(&mut cache, &nan),
            Err(AttnError::NonFinite { what: "the input" })
        );
        assert!(cache.is_empty(), "a refused append caches nothing");
        let x = gen_x(0, 3, 0);
        layer.append(&mut cache, &x).expect("finite rows");
        assert_eq!(
            layer.row(&cache, 3, &x[..HIDDEN], None),
            Err(AttnError::PositionPastCache { pos: 3, rows: 3 })
        );
        nan.fill(f32::INFINITY);
        assert_eq!(
            layer.row(&cache, 0, &nan, None),
            Err(AttnError::NonFinite {
                what: "the input row"
            })
        );
        // a cache of another precision
        let other = owned.full(Precision::EXACT);
        assert_eq!(
            other.row(&cache, 0, &x[..HIDDEN], None),
            Err(AttnError::CacheMismatch)
        );
        assert_eq!(other.append(&mut cache, &x), Err(AttnError::CacheMismatch));
    }
}
