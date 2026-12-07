//! The draws of the chain as it was before the six samplers, pinned: a request that sets none of
//! the new fields must draw exactly the ids it drew then (the default path stays bit-identical).
//!
//! The expected ids below were read off the untouched sampler (`crates/sampler/src/lib.rs` at
//! commit ab06c6583, before gap046 g5) by running this file with an empty table and printing
//! what it drew; they are not derived. The inputs are code: splitmix64 rows and a fixed parameter table, so the file needs
//! no data. Each case draws `DRAWS` ids from one sampler over three rows in turn, feeding every
//! drawn id back into the history, as the server's loop does.
//!
//! Pure host code, no box resources.

use sampler::{Sampler, SamplerParams};

const DRAWS: usize = 24;
const VOCAB: usize = 300;

struct Gen(u64);

impl Gen {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Roughly normal with standard deviation `sd` (sum of four uniforms).
    fn normal(&mut self, sd: f64) -> f32 {
        let s: f64 = (0..4).map(|_| self.unit()).sum::<f64>() - 2.0;
        (s * sd * 3f64.sqrt()) as f32
    }
}

/// Three rows: a broad one, a peaked one and one with ties, a repeated level and `-inf`.
fn rows() -> [Vec<f32>; 3] {
    let mut g = Gen(0xB100_0001);
    let broad: Vec<f32> = (0..VOCAB).map(|_| g.normal(2.0)).collect();
    let mut peaked: Vec<f32> = (0..VOCAB).map(|_| g.normal(1.0)).collect();
    peaked[17] += 3.5;
    peaked[211] += 3.0;
    let tied: Vec<f32> = (0..VOCAB)
        .map(|i| match i % 7 {
            0 => 1.5,
            1 => 1.5,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 0.0,
            _ => g.normal(0.5),
        })
        .collect();
    [broad, peaked, tied]
}

fn base() -> SamplerParams {
    SamplerParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 0,
        seed: 0,
    }
}

/// The cases, by name: each is a parameter set the server can build today.
fn cases() -> Vec<(&'static str, SamplerParams)> {
    vec![
        (
            "defaults seed 1",
            SamplerParams {
                seed: 1,
                ..SamplerParams::default()
            },
        ),
        (
            "defaults seed 2",
            SamplerParams {
                seed: 2,
                ..SamplerParams::default()
            },
        ),
        (
            "defaults seed 99",
            SamplerParams {
                seed: 99,
                ..SamplerParams::default()
            },
        ),
        (
            "hot top_p only",
            SamplerParams {
                temperature: 1.3,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                seed: 3,
                ..base()
            },
        ),
        (
            "min_p 0.2 top_k 10",
            SamplerParams {
                temperature: 0.7,
                top_k: 10,
                top_p: 1.0,
                min_p: 0.2,
                seed: 4,
                ..base()
            },
        ),
        (
            "cold",
            SamplerParams {
                temperature: 0.2,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                seed: 5,
                ..base()
            },
        ),
        ("plain softmax", SamplerParams { seed: 6, ..base() }),
        (
            "top_k 1",
            SamplerParams {
                top_k: 1,
                seed: 7,
                ..base()
            },
        ),
        (
            "repeat 1.3 window 16",
            SamplerParams {
                repeat_penalty: 1.3,
                repeat_last_n: 16,
                seed: 8,
                ..SamplerParams::default()
            },
        ),
        (
            "frequency and presence window 64",
            SamplerParams {
                frequency_penalty: 0.4,
                presence_penalty: 0.3,
                repeat_last_n: 64,
                seed: 9,
                ..SamplerParams::default()
            },
        ),
        (
            "all three penalties",
            SamplerParams {
                repeat_penalty: 1.15,
                frequency_penalty: 0.2,
                presence_penalty: 0.1,
                repeat_last_n: 32,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.98,
                min_p: 0.02,
                seed: 10,
            },
        ),
        (
            "repeat below 1 raises",
            SamplerParams {
                repeat_penalty: 0.8,
                repeat_last_n: 8,
                seed: 11,
                ..SamplerParams::default()
            },
        ),
        (
            "greedy after penalties",
            SamplerParams {
                temperature: 0.0,
                presence_penalty: 0.5,
                repeat_last_n: 64,
                seed: 12,
                ..base()
            },
        ),
        (
            "greedy",
            SamplerParams {
                temperature: 0.0,
                seed: 13,
                ..base()
            },
        ),
    ]
}

/// The ids one case draws.
fn draws(p: SamplerParams) -> Vec<u32> {
    let rows = rows();
    let mut s = Sampler::new(p).expect("the table's parameters are valid");
    // A prompt tail the penalties can read before the first draw.
    let mut history: Vec<u32> = (0..20).map(|i| (i * 13 % 50) as u32).collect();
    let mut out = Vec::new();
    for step in 0..DRAWS {
        let id = s.sample(&rows[step % 3], &history);
        history.push(id);
        out.push(id);
    }
    out
}

/// What the untouched sampler drew, case by case.
const EXPECTED: &[(&str, [u32; DRAWS])] = &[
    (
        "defaults seed 1",
        [
            29, 17, 71, 240, 211, 15, 259, 17, 112, 5, 3, 126, 272, 211, 77, 93, 17, 63, 259, 17,
            57, 62, 211, 43,
        ],
    ),
    (
        "defaults seed 2",
        [
            242, 231, 21, 232, 211, 28, 217, 17, 78, 232, 231, 43, 23, 264, 127, 242, 211, 92, 240,
            17, 0, 62, 17, 85,
        ],
    ),
    (
        "defaults seed 99",
        [
            19, 17, 49, 96, 148, 22, 3, 17, 112, 97, 231, 21, 242, 17, 50, 123, 17, 119, 242, 231,
            56, 3, 159, 84,
        ],
    ),
    (
        "hot top_p only",
        [
            170, 217, 92, 258, 48, 169, 168, 53, 137, 240, 64, 294, 86, 2, 295, 248, 211, 49, 216,
            265, 259, 236, 256, 21,
        ],
    ),
    (
        "min_p 0.2 top_k 10",
        [
            242, 211, 14, 5, 17, 21, 3, 17, 0, 248, 17, 29, 3, 17, 22, 248, 17, 1, 19, 17, 7, 259,
            17, 14,
        ],
    ),
    (
        "cold",
        [
            259, 17, 84, 3, 17, 99, 242, 17, 43, 242, 211, 29, 242, 17, 71, 19, 17, 106, 242, 17,
            42, 242, 17, 113,
        ],
    ),
    (
        "plain softmax",
        [
            274, 243, 172, 3, 211, 15, 259, 266, 187, 215, 260, 119, 162, 57, 229, 3, 82, 43, 144,
            17, 179, 3, 17, 35,
        ],
    ),
    (
        "top_k 1",
        [
            259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0,
            259, 17, 0,
        ],
    ),
    (
        "repeat 1.3 window 16",
        [
            192, 222, 91, 213, 231, 35, 62, 211, 134, 258, 121, 77, 248, 211, 127, 269, 17, 84, 3,
            231, 36, 242, 38, 99,
        ],
    ),
    (
        "frequency and presence window 64",
        [
            259, 17, 35, 19, 58, 120, 284, 260, 36, 5, 253, 161, 248, 97, 154, 86, 17, 84, 284,
            223, 127, 235, 211, 70,
        ],
    ),
    (
        "all three penalties",
        [
            95, 114, 70, 242, 147, 120, 274, 211, 117, 144, 40, 77, 62, 38, 108, 19, 240, 284, 53,
            183, 32, 275, 17, 288,
        ],
    ),
    (
        "repeat below 1 raises",
        [
            259, 17, 14, 3, 17, 28, 248, 231, 71, 3, 17, 29, 151, 17, 36, 117, 17, 0, 248, 231, 8,
            62, 17, 120,
        ],
    ),
    (
        "greedy after penalties",
        [
            259, 17, 1, 242, 17, 7, 248, 17, 14, 3, 17, 22, 259, 17, 29, 259, 17, 35, 259, 17, 36,
            259, 17, 42,
        ],
    ),
    (
        "greedy",
        [
            259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0, 259, 17, 0,
            259, 17, 0,
        ],
    ),
];

#[test]
fn the_default_path_draws_what_it_drew_before_the_new_samplers() {
    let got: Vec<(&str, Vec<u32>)> = cases().into_iter().map(|(n, p)| (n, draws(p))).collect();
    assert_eq!(
        got.len(),
        EXPECTED.len(),
        "the case table and the pinned table differ in length"
    );
    for ((name, ids), (pinned_name, pinned)) in got.iter().zip(EXPECTED) {
        assert_eq!(name, pinned_name);
        assert_eq!(
            ids.as_slice(),
            pinned.as_slice(),
            "case {name:?} draws other ids than it did"
        );
    }
}
