//! The oracle's fixture of the `*` sublayer and the generator both sides use for its inputs: `tools/ref/mistral5/attn_ref.py`
//! writes `attn_fixture.bin` (its docstring has the layout), and the weights and input rows are not stored: SplitMix64 outputs
//! recreate them here exactly as the oracle does. The host reference's tests and the card's gate
//! (`gate_mistral5_attn`) read the same bytes through this module.

use std::sync::OnceLock;

use super::attn::{
    Fp8Floors, IndexRounding, IndexerWeights, KvRounding, Layer, Precision, Shape, Weights,
};

// The oracle's fixture (`tools/ref/mistral5/attn_ref.py` writes it; its docstring has the layout).
pub const FIXTURE: &[u8] = include_bytes!("../../../../../tools/ref/mistral5/attn_fixture.bin");

/// The fixture's layer is Nano's `*` layer with the hidden size cut to 64; everything the FP8 groups and the top-k meet
/// (16 heads of 256, 4 indexer heads of 128, top_k 2048) is Nano's.
pub const HIDDEN: usize = 64;
pub const SHAPE: Shape = Shape {
    hidden: HIDDEN,
    ..Shape::NANO
};
/// [`SHAPE`] at the Flash's heads: 32 query heads and 8 indexer heads.
pub const SHAPE_FLASH: Shape = Shape {
    n_heads: 32,
    index_heads: 8,
    ..SHAPE
};

// The generator both sides use: SplitMix64 outputs `seed + 1 ..= seed + n`, top 24 bits centred, over 2^23 (exact in f32).
const SEED_W: u64 = 0x4D35_A77E_0000_0000;
const SEED_X: u64 = 0x4D35_0A11_0000_0000;
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

pub fn uniform(seed: u64, n: usize) -> Vec<f32> {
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
pub struct Owned {
    /// `wq`, `[16 * 256][HIDDEN]`.
    pub wq: Vec<f32>,
    /// `wk`, `[256][HIDDEN]`.
    pub wk: Vec<f32>,
    /// `wv`, `[256][HIDDEN]`.
    pub wv: Vec<f32>,
    /// `wo`, `[HIDDEN][16 * 256]`.
    pub wo: Vec<f32>,
    /// The indexer's `q_input_norm.weight`, `[HIDDEN]`.
    pub q_nw: Vec<f32>,
    /// The indexer's `q_input_norm.bias`, `[HIDDEN]`.
    pub q_nb: Vec<f32>,
    /// The indexer's `wq_b`, `[4 * 128][HIDDEN]`.
    pub wq_b: Vec<f32>,
    /// The indexer's `wk`, `[128][HIDDEN]`.
    pub iwk: Vec<f32>,
    /// The indexer's `weights_proj`, `[4][HIDDEN]`.
    pub wp: Vec<f32>,
    /// The indexer's `k_norm.weight`, `[128]`.
    pub k_nw: Vec<f32>,
    /// The indexer's `k_norm.bias`, `[128]`.
    pub k_nb: Vec<f32>,
}

impl Owned {
    /// With `zero_ties` the four indexer heads read one query, so a key whose dot is `<= 0` scores exactly 0.
    pub fn generate(zero_ties: bool) -> Owned {
        Owned::generate_at(SHAPE, zero_ties)
    }

    /// [`Owned::generate`] at the heads of `shape`: a matrix's rows are the seeded stream's, so the first heads are
    /// [`SHAPE`]'s own rows and the K, V and index-key weights are the same.
    pub fn generate_at(shape: Shape, zero_ties: bool) -> Owned {
        let (nh, nih) = (shape.n_heads, shape.index_heads);
        let s_in = (3.0f64 / HIDDEN as f64).sqrt() as f32;
        let s_o = (3.0f64 / (nh as f64 * 256.0)).sqrt() as f32;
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
        let mut wq_b = mat(7, nih * 128 * HIDDEN, s_in);
        if zero_ties {
            for h in 1..nih {
                wq_b.copy_within(0..128 * HIDDEN, h * 128 * HIDDEN);
            }
        }
        Owned {
            wq: mat(1, nh * 256 * HIDDEN, s_in),
            wk: mat(2, 256 * HIDDEN, s_in),
            wv: mat(3, 256 * HIDDEN, s_in),
            wo: mat(4, HIDDEN * nh * 256, s_o),
            q_nw: ln_w(5, HIDDEN),
            q_nb: ln_b(6, HIDDEN),
            wq_b,
            iwk: mat(8, 128 * HIDDEN, s_in),
            wp: mat(9, nih * HIDDEN, s_in),
            k_nw: ln_w(10, 128),
            k_nb: ln_b(11, 128),
        }
    }

    pub fn weights(&self) -> Weights<'_> {
        Weights {
            wq: &self.wq,
            wk: &self.wk,
            wv: &self.wv,
            wo: &self.wo,
        }
    }

    pub fn indexer(&self) -> IndexerWeights<'_> {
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

    pub fn full(&self, precision: Precision) -> Layer<'_> {
        Layer::full(SHAPE, self.weights(), self.indexer(), precision)
            .expect("the fixture's shapes are valid")
    }
}

/// The input rows of a fixture case: plain, a base block repeated every `period` rows (`kind` 1), or plain from the zero-tie
/// case's own seed (`kind` 2).
pub fn gen_x(kind: u32, n: usize, period: usize) -> Vec<f32> {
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

pub struct FxRow {
    /// The row's position.
    pub pos: usize,
    /// The oracle's output `y`, `[HIDDEN]`.
    pub y: Vec<f32>,
    /// Empty when the row sees at most `top_k` rows (its list is every row).
    pub list: Vec<u32>,
    /// Empty when the oracle stored none.
    pub scores: Vec<f32>,
}

pub struct FxCombo {
    /// The indexer's FP8 rounding is on.
    pub indexer_fp8: bool,
    /// The K/V rows are the reference's FP8 rows.
    pub kv_fp8: bool,
    /// FNV-1a over the K/V cache bytes (0 when exact).
    pub kv_digest: u64,
    /// FNV-1a over the index-key cache bytes (0 when exact).
    pub index_digest: u64,
    /// The rows the oracle ran.
    pub rows: Vec<FxRow>,
}

pub struct FxCase {
    /// The case's name.
    pub name: String,
    /// Positions.
    pub n: usize,
    /// Input kind ([`gen_x`]).
    pub kind: u32,
    /// The repeat period of kind 1.
    pub period: usize,
    /// The roundings the oracle ran.
    pub combos: Vec<FxCombo>,
}

pub struct Fixture {
    /// `(value, e4m3 code)` pairs of the oracle's encoder.
    pub codec: Vec<(f32, u8)>,
    /// `(amax, scale)` pairs of the oracle's power-of-two scale.
    pub scales: Vec<(f32, f32)>,
    /// The cases.
    pub cases: Vec<FxCase>,
}

impl Fixture {
    pub fn parse(bytes: &[u8]) -> Fixture {
        let mut r = Rd { bytes, at: 0 };
        assert_eq!(r.take(8), b"M5ATTNFX", "the fixture's magic");
        assert_eq!(r.u32(), 1, "the fixture's version");
        let codec = (0..r.u32()).map(|_| (r.f32(), r.u8())).collect();
        let scales = (0..r.u32()).map(|_| (r.f32(), r.f32())).collect();
        let mut cases = Vec::new();
        for _ in 0..r.u32() {
            let name_len = r.u32() as usize;
            let name = String::from_utf8(r.take(name_len).to_vec()).expect("a utf-8 case name");
            let (n, kind, period, ncombo) = (r.u32() as usize, r.u32(), r.u32() as usize, r.u32());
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

    pub fn case(&self, name: &str) -> &FxCase {
        self.cases
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("no fixture case {name}"))
    }
}

pub fn fixture() -> &'static Fixture {
    static FX: OnceLock<Fixture> = OnceLock::new();
    FX.get_or_init(|| Fixture::parse(FIXTURE))
}

pub fn precision_of(indexer_fp8: bool, kv_fp8: bool) -> Precision {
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
