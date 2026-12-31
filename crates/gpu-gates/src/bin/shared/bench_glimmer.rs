//! `gate_nvfp4 --bench-kernels`' Glimmer-sized dense NVFP4 arms: what a
//! 30B dense body's projections cost per call at one, eight and sixteen
//! columns, and the single `gate` and `down` products at a prompt unit's,
//! through the paths that exist (`nvfp4_glim_<unit>_<path>_m<m>`).
//!
//! Units: `mlp` (quantize the input, gate, up, SwiGLU into the down's input
//! form, down: 6656 -> 19968 -> 6656), `attn` (quantize, the q, out-gate, k
//! and v projections of 4096, 4096, 256 and 256 rows over 6656 values, the
//! quantize of 4096 values, o: 6656 rows), and the single products `gate`
//! (19968 x 6656), `down` (6656 x 19968) and `head` (202048 x 6656), each one
//! launch over an input already quantized. Paths: `gemv` (`Nvfp4Kernels`, q8_1
//! columns, one to eight of them: what `site::kgemv` runs), `fp4` (the
//! 32-value GEMM on a `GemmAct32::new_routed` scratch, which on a native FP4
//! build (`NATIVE_FP4`) runs the block-scaled FP4 MMA) and `q8` (the same
//! GEMM on a `GemmAct32::new` scratch: `gemm_nvfp4p`, dp4a over q8 blocks of
//! 32). The `fp4` and `q8` arms run the one-expert table filled for their
//! columns, as a dense site does; the `fp4` products at 512 and 2,048 columns
//! are a prompt unit's, in the tiles `BLOOMERY_FP4_DENSE` picks. `w4` is the W4A16 entry (`Nvfp4Kernels::enqueue_w4a16`):
//! the BF16 pairs of each input, then each product on the BF16 tensor cores
//! (the attention's q, out-gate, k and v as one launch).
//!
//! The weights are random planes (codes uniform, block scales uniform over
//! the e4m3 bytes 0x30..0x48, the tensor scale 0.01): no arm's time depends
//! on a value. A unit cycles through sets of weights ([`MLP_SETS`],
//! [`ATTN_SETS`]), so the bytes a launch reads were last read after at
//! least 224 MB (the MLP's gate, up and down) of other weights, more than
//! the card's 96 MB L2 holds; the single `gate` and `down` arms cycle the
//! MLP sets' matrices. Every arm of one unit cycles the same sets.
//!
//! `--bench-check` runs each arm's unit once, untimed, and refuses a fault, a
//! non-finite or all-zero output, and a pair of paths that disagree by more
//! than their activation forms do ([`check`]).

use crate::bench_arm::{N, burst, fill_pattern_f32, print_arm, replay};
use bloomery_gpu::gemm::{
    GateUp32Args, Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct32, GemmInput, GemmKernels,
    GemmRoute,
};
use bloomery_gpu::mxfp4::{
    NV_BLOCK_BYTES, NV_BLOCK_VALUES, Nvfp4, Nvfp4Kernels, Nvfp4Weight, repack,
};
use bloomery_gpu::mxfp4_sel::Nvfp4Stack;
use bloomery_gpu::{DeviceTensor, FaultSink, Gpu, GpuError, NATIVE_FP4, NodeInfo, Q8Act};
use bloomery_gpu_gates::{Fnv1a64, GateError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::quant::{GgmlType, dequant_row};

const HID: usize = 6656;
const FF: usize = 19968;
const ATTN: usize = 4096;
const KV: usize = 256;
const VOCAB: usize = 202_048;
/// Sets of MLP weights a unit cycles through, and of attention weights.
const MLP_SETS: usize = 3;
const ATTN_SETS: usize = 4;
const TENSOR_SCALE: f32 = 0.01;

/// Every arm's name: unit, path, columns.
pub const ARMS: [&str; 47] = [
    "nvfp4_glim_mlp_gemv_m1",
    "nvfp4_glim_mlp_gemvw_m1",
    "nvfp4_glim_mlpg_gemv_m1",
    "nvfp4_glim_mlp_gemv_m8",
    "nvfp4_glim_mlp_fp4_m8",
    "nvfp4_glim_mlp_fp4_m16",
    "nvfp4_glim_mlp_q8_m8",
    "nvfp4_glim_mlp_q8_m16",
    "nvfp4_glim_attn_gemv_m1",
    "nvfp4_glim_attn_gemvw_m1",
    "nvfp4_glim_attn_gemv_m8",
    "nvfp4_glim_attn_fp4_m8",
    "nvfp4_glim_attn_fp4_m16",
    "nvfp4_glim_attn_q8_m8",
    "nvfp4_glim_attn_q8_m16",
    "nvfp4_glim_gate_gemv_m1",
    "nvfp4_glim_gate_gemvw_m1",
    "nvfp4_glim_gate_gemv_m8",
    "nvfp4_glim_gate_fp4_m16",
    "nvfp4_glim_gate_q8_m16",
    "nvfp4_glim_down_gemv_m1",
    "nvfp4_glim_down_gemvw_m1",
    "nvfp4_glim_down_gemv_m8",
    "nvfp4_glim_down_fp4_m16",
    "nvfp4_glim_down_q8_m16",
    "nvfp4_glim_head_gemv_m1",
    "nvfp4_glim_head_gemvw_m1",
    "nvfp4_glim_head_gemv_m8",
    "nvfp4_glim_head_fp4_m8",
    "nvfp4_glim_head_fp4_m16",
    "nvfp4_glim_head_q8_m8",
    "nvfp4_glim_head_q8_m16",
    "nvfp4_glim_mlpf_fp4_m16",
    "nvfp4_glim_attnf_fp4_m16",
    "nvfp4_glim_down_fp4_m8",
    "nvfp4_glim_gate_fp4_m8",
    "nvfp4_glim_attn_w4_m8",
    "nvfp4_glim_attn_w4_m16",
    "nvfp4_glim_gate_w4_m8",
    "nvfp4_glim_down_w4_m8",
    "nvfp4_glim_head_w4_m8",
    "nvfp4_glim_head_w4_m16",
    "nvfp4_glim_mlp_w4_m8",
    "nvfp4_glim_gate_fp4_m512",
    "nvfp4_glim_gate_fp4_m2048",
    "nvfp4_glim_down_fp4_m512",
    "nvfp4_glim_down_fp4_m2048",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    Mlp,
    /// `Mlp` with the gate, up and SwiGLU as the one launch of `enqueue_gate_up_silu` (one column).
    MlpG,
    /// `Mlp` with the gate, up, SwiGLU and the down's quantize in the one
    /// launch `enqueue_gate_up_sel32` runs (`gate_up_nvfp4_mma`).
    MlpF,
    Attn,
    /// `Attn` with q, out-gate, k and v as one stacked matrix of 8,448 rows
    /// and one product.
    AttnF,
    Gate,
    Down,
    Head,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Gemv,
    /// `Gemv` through the column-loop entry at one column (`enqueue_gemv_cols`): the reference the
    /// one-column entry is timed against.
    GemvCols,
    Fp4,
    Q8,
    /// The W4A16 entry over BF16 columns (`Nvfp4Kernels::enqueue_w4a16`).
    W4,
}

/// One arm as its name spells it.
#[derive(Clone, Copy)]
struct Arm {
    name: &'static str,
    unit: Unit,
    path: Path,
    m: usize,
}

fn arms() -> Vec<Arm> {
    ARMS.iter()
        .map(|&name| {
            let mut parts = name["nvfp4_glim_".len()..].split('_');
            let unit = match parts.next() {
                Some("mlp") => Unit::Mlp,
                Some("mlpg") => Unit::MlpG,
                Some("mlpf") => Unit::MlpF,
                Some("attn") => Unit::Attn,
                Some("attnf") => Unit::AttnF,
                Some("gate") => Unit::Gate,
                Some("down") => Unit::Down,
                _ => Unit::Head,
            };
            let path = match parts.next() {
                Some("gemv") => Path::Gemv,
                Some("gemvw") => Path::GemvCols,
                Some("fp4") => Path::Fp4,
                Some("w4") => Path::W4,
                _ => Path::Q8,
            };
            let m = parts
                .next()
                .and_then(|m| m.strip_prefix('m'))
                .and_then(|m| m.parse().ok())
                .unwrap_or(1);
            Arm {
                name,
                unit,
                path,
                m,
            }
        })
        .collect()
}

/// A fast deterministic word stream (xorshift64*), the planes' fill.
struct Words(u64);

impl Words {
    fn word(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

/// One NVFP4 matrix as the cards hold it: code plane, block-scale plane and
/// one tensor scale.
struct Mat {
    qs: DeviceTensor<u32>,
    e: DeviceTensor<u32>,
    scales: DeviceTensor<f32>,
    rows: usize,
    k: usize,
}

impl Mat {
    fn new(stream: &CudaStream, rows: usize, k: usize, seed: u64) -> Result<Mat, GateError> {
        let mut words = Words(seed | 1);
        let qs: Vec<u32> = (0..rows * k / 8).map(|_| words.word()).collect();
        let e: Vec<u32> = (0..rows * k / NV_BLOCK_VALUES)
            .map(|_| u32::from_le_bytes(words.word().to_le_bytes().map(|b| 0x30 + b % 0x18)))
            .collect();
        Ok(Mat {
            qs: DeviceTensor::upload(stream, &qs, rows, k / 8)?,
            e: DeviceTensor::upload(stream, &e, rows, k / NV_BLOCK_VALUES)?,
            scales: DeviceTensor::upload(stream, &[TENSOR_SCALE], 1, 1)?,
            rows,
            k,
        })
    }

    fn gemv(&self) -> Nvfp4Weight<'_> {
        Nvfp4Weight {
            qs: &self.qs,
            e: &self.e,
            scale: TENSOR_SCALE,
        }
    }

    fn wide(&self) -> Gemm32Weight<'_> {
        Gemm32Weight::Nvfp4Planes(Nvfp4Stack {
            qs: &self.qs,
            e: &self.e,
            scales: &self.scales,
        })
    }

    fn bytes(&self) -> u64 {
        (self.rows * self.k / NV_BLOCK_VALUES * NV_BLOCK_BYTES) as u64
    }
}

/// The weights of one MLP, and of one attention block's projections.
struct MlpSet {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct AttnSet {
    q: Mat,
    g: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    /// q, out-gate, k and v stacked, read by the `attnf` arm alone.
    qgkv: Option<Mat>,
}

/// The weights the kept arms read.
#[derive(Default)]
struct Sets {
    mlp: Vec<MlpSet>,
    attn: Vec<AttnSet>,
    head: Option<Mat>,
}

impl Sets {
    fn new(stream: &CudaStream, arms: &[Arm]) -> Result<Sets, GateError> {
        let has = |f: fn(Unit) -> bool| arms.iter().any(|a| f(a.unit));
        let mut sets = Sets::default();
        if has(|u| {
            matches!(
                u,
                Unit::Mlp | Unit::MlpG | Unit::MlpF | Unit::Gate | Unit::Down
            )
        }) {
            for s in 0..MLP_SETS as u64 {
                sets.mlp.push(MlpSet {
                    gate: Mat::new(stream, FF, HID, 0x61_0000 + s)?,
                    up: Mat::new(stream, FF, HID, 0x62_0000 + s)?,
                    down: Mat::new(stream, HID, FF, 0x63_0000 + s)?,
                });
            }
        }
        if has(|u| matches!(u, Unit::Attn | Unit::AttnF)) {
            let stacked = has(|u| u == Unit::AttnF);
            for s in 0..ATTN_SETS as u64 {
                sets.attn.push(AttnSet {
                    qgkv: stacked
                        .then(|| Mat::new(stream, 2 * ATTN + 2 * KV, HID, 0x76_0000 + s))
                        .transpose()?,
                    q: Mat::new(stream, ATTN, HID, 0x71_0000 + s)?,
                    g: Mat::new(stream, ATTN, HID, 0x72_0000 + s)?,
                    k: Mat::new(stream, KV, HID, 0x73_0000 + s)?,
                    v: Mat::new(stream, KV, HID, 0x74_0000 + s)?,
                    o: Mat::new(stream, HID, ATTN, 0x75_0000 + s)?,
                });
            }
        }
        if has(|u| u == Unit::Head) {
            sets.head = Some(Mat::new(stream, VOCAB, HID, 0x81_0000)?);
        }
        Ok(sets)
    }
}

/// The loaded kernels.
struct Rig<'a> {
    gpu: &'a Gpu,
    nv: Nvfp4Kernels,
    gk: GemmKernels,
    g32: Gemm32Kernels,
    sink: FaultSink,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a Gpu) -> Result<Rig<'a>, GateError> {
        Ok(Rig {
            gpu,
            nv: Nvfp4Kernels::load(gpu.context())?,
            gk: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            sink: gpu.unlabelled_sink(),
        })
    }
}

impl Rig<'_> {
    /// One NVFP4 product through the entry `path` names: the routed one (one column runs the
    /// one-column kernel) or, for `GemvCols`, the column-loop kernel at the same column count.
    fn gemv(
        &self,
        st: &CudaStream,
        path: Path,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if path == Path::GemvCols {
            self.nv.enqueue_gemv_cols(st, w, act, y)
        } else {
            self.nv.enqueue_gemv(st, w, act, y)
        }
    }
}

fn zeros(stream: &CudaStream, n: usize) -> Result<DeviceBuffer<f32>, GpuError> {
    Ok(DeviceBuffer::zeroed(stream, n)?)
}

/// The wide products' inputs for one arm: the one-expert table filled for
/// the arm's columns once, outside any capture, and a scratch per width.
struct Wide {
    route: GemmRoute,
    act: Vec<GemmAct32>,
}

/// One arm's unit, its buffers and its position in the weight sets.
struct Run<'a> {
    rig: &'a Rig<'a>,
    sets: &'a Sets,
    arm: Arm,
    /// The unit's input rows, and the attention's second input (o's).
    x: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    /// Every product's rows; the last is the unit's final output.
    out: Vec<DeviceBuffer<f32>>,
    /// q8_1 columns of each input width (the `gemv` path).
    q8: Vec<Q8Act>,
    /// The `fp4` and `q8` paths' table and scratches.
    wide: Option<Wide>,
    /// The `w4` path's BF16 pairs of each input width.
    xb: Vec<DeviceBuffer<f32>>,
    /// The fused gate and up launch's slot list, which it leaves untouched.
    sel: DeviceBuffer<u32>,
    i: usize,
}

impl<'a> Run<'a> {
    fn new(rig: &'a Rig<'a>, sets: &'a Sets, arm: Arm) -> Result<Run<'a>, GateError> {
        let stream = rig.gpu.stream();
        let m = arm.m;
        // The input width of each quantize, and the rows of each product.
        let (widths, outs): (&[usize], &[usize]) = match arm.unit {
            Unit::Mlp | Unit::MlpG | Unit::MlpF => (&[HID, FF], &[FF, FF, FF, HID]),
            Unit::Attn => (&[HID, ATTN], &[ATTN, ATTN, KV, KV, HID]),
            Unit::AttnF => (&[HID, ATTN], &[2 * ATTN + 2 * KV, HID]),
            Unit::Gate => (&[HID], &[FF]),
            Unit::Down => (&[FF], &[HID]),
            Unit::Head => (&[HID], &[VOCAB]),
        };
        let x_width = if arm.unit == Unit::Down { FF } else { HID };
        let (mut q8, mut wide, mut xb) = (Vec::new(), None, Vec::new());
        if matches!(arm.path, Path::Gemv | Path::GemvCols) {
            for &k in widths {
                q8.push(Q8Act::with_k(stream, m, k)?);
            }
        } else if arm.path == Path::W4 {
            for &k in widths {
                xb.push(zeros(stream, m * k / 2)?);
            }
        } else {
            let mut route = GemmRoute::new(stream, m, 1)?;
            rig.gk
                .enqueue_route_dense(stream, m, &mut route, rig.sink)?;
            stream.synchronize()?;
            let act = widths
                .iter()
                .map(|&k| match (arm.path, arm.unit) {
                    (Path::Fp4, Unit::MlpF) if k == FF => {
                        GemmAct32::new_gate_up_output(stream, m, k)
                    }
                    (Path::Fp4, _) => GemmAct32::new_routed(stream, m, k),
                    _ => GemmAct32::new(stream, m, k),
                })
                .collect::<Result<Vec<_>, _>>()?;
            wide = Some(Wide { route, act });
        }
        Ok(Run {
            rig,
            sets,
            arm,
            x: DeviceBuffer::from_host(stream, &fill_pattern_f32(m * x_width))?,
            a: DeviceBuffer::from_host(stream, &fill_pattern_f32(m * ATTN))?,
            out: outs
                .iter()
                .map(|&rows| zeros(stream, m * rows))
                .collect::<Result<_, _>>()?,
            q8,
            wide,
            xb,
            sel: DeviceBuffer::zeroed(stream, m)?,
            i: 0,
        })
    }

    /// The bytes of the weights one launch of the unit reads.
    fn bytes(&self) -> u64 {
        match self.arm.unit {
            Unit::Mlp | Unit::MlpG | Unit::MlpF => {
                let s = &self.sets.mlp[0];
                s.gate.bytes() + s.up.bytes() + s.down.bytes()
            }
            Unit::Attn | Unit::AttnF => {
                let s = &self.sets.attn[0];
                s.q.bytes() + s.g.bytes() + s.k.bytes() + s.v.bytes() + s.o.bytes()
            }
            Unit::Gate => self.sets.mlp[0].gate.bytes(),
            Unit::Down => self.sets.mlp[0].down.bytes(),
            Unit::Head => self.sets.head.as_ref().map_or(0, Mat::bytes),
        }
    }

    /// One unit's launches on `st`, the next set of weights each call.
    fn enq(&mut self, st: &CudaStream) -> Result<(), GpuError> {
        let set = self.i;
        self.i += 1;
        let (rig, sets, m) = (self.rig, self.sets, self.arm.m);
        // The products of the unit, each (weights, rows, input scratch index,
        // output index): the quantizes between them are the paths'.
        match (self.arm.unit, self.arm.path) {
            (Unit::Mlp, Path::Gemv | Path::GemvCols) => {
                let s = &sets.mlp[set % sets.mlp.len()];
                let [g, u, h, y] = self.out.as_mut_slice() else {
                    unreachable!("the mlp unit has four outputs")
                };
                let [ax, ah] = self.q8.as_mut_slice() else {
                    unreachable!("the mlp unit has two widths")
                };
                let path = self.arm.path;
                rig.gpu
                    .enqueue_quantize_q8_1_on(st, &self.x, ax, rig.sink)?;
                rig.gemv(st, path, s.gate.gemv(), ax, g)?;
                rig.gemv(st, path, s.up.gemv(), ax, u)?;
                rig.gpu.elem().enqueue_swiglu(st, g, u, m * FF, h)?;
                rig.gpu.enqueue_quantize_q8_1_on(st, h, ah, rig.sink)?;
                rig.gemv(st, path, s.down.gemv(), ah, y)
            }
            (Unit::MlpG, _) => {
                let s = &sets.mlp[set % sets.mlp.len()];
                let [_, _, h, y] = self.out.as_mut_slice() else {
                    unreachable!("the mlp unit has four outputs")
                };
                let [ax, ah] = self.q8.as_mut_slice() else {
                    unreachable!("the mlp unit has two widths")
                };
                rig.gpu
                    .enqueue_quantize_q8_1_on(st, &self.x, ax, rig.sink)?;
                rig.nv
                    .enqueue_gate_up_silu(st, (s.gate.gemv(), s.up.gemv()), ax, h)?;
                rig.gpu.enqueue_quantize_q8_1_on(st, h, ah, rig.sink)?;
                rig.nv.enqueue_gemv(st, s.down.gemv(), ah, y)
            }
            (Unit::Mlp, Path::W4) => {
                let s = &sets.mlp[set % sets.mlp.len()];
                let [g, u, h, y] = self.out.as_mut_slice() else {
                    unreachable!("the mlp unit has four outputs")
                };
                let [bx, bh] = self.xb.as_mut_slice() else {
                    unreachable!("the mlp unit has two widths")
                };
                rig.nv
                    .enqueue_bf16_pairs(st, &self.x, m * HID, rig.sink, bx)?;
                rig.nv.enqueue_w4a16(st, s.gate.gemv(), bx, (m, HID), g)?;
                rig.nv.enqueue_w4a16(st, s.up.gemv(), bx, (m, HID), u)?;
                rig.gpu.elem().enqueue_swiglu(st, g, u, m * FF, h)?;
                rig.nv.enqueue_bf16_pairs(st, h, m * FF, rig.sink, bh)?;
                rig.nv.enqueue_w4a16(st, s.down.gemv(), bh, (m, FF), y)
            }
            (Unit::Mlp, _) => {
                let s = &sets.mlp[set % sets.mlp.len()];
                let [g, u, _, y] = self.out.as_mut_slice() else {
                    unreachable!("the mlp unit has four outputs")
                };
                let Some(Wide { route, act }) = self.wide.as_mut() else {
                    unreachable!("a wide arm holds its table")
                };
                let [xa, ha] = act.as_mut_slice() else {
                    unreachable!("the mlp unit has two widths")
                };
                rig.g32
                    .enqueue_quantize_gemm32(st, &self.x, m, xa, rig.sink)?;
                for (w, y) in [(&s.gate, &mut *g), (&s.up, &mut *u)] {
                    wide_product(rig, st, (w, &*route, &*xa), y)?;
                }
                rig.g32.enqueue_swiglu_quant32(st, g, u, m, ha, rig.sink)?;
                wide_product(rig, st, (&s.down, &*route, &*ha), y)
            }
            (Unit::MlpF, _) => {
                let s = &sets.mlp[set % sets.mlp.len()];
                let [g, u, _, y] = self.out.as_mut_slice() else {
                    unreachable!("the mlp unit has four outputs")
                };
                let Some(Wide { route, act }) = self.wide.as_mut() else {
                    unreachable!("a wide arm holds its table")
                };
                let [xa, ha] = act.as_mut_slice() else {
                    unreachable!("the mlp unit has two widths")
                };
                rig.g32
                    .enqueue_quantize_gemm32(st, &self.x, m, xa, rig.sink)?;
                rig.g32.enqueue_gate_up_sel32(
                    st,
                    GateUp32Args {
                        w: [s.gate.wide(), s.up.wide()],
                        rows_per_expert: FF,
                        x: &*xa,
                        route: &*route,
                        input: GemmInput::PerSlot,
                        sel: &self.sel,
                        n_card: m,
                        g,
                        u,
                        act: &mut *ha,
                    },
                    rig.sink,
                )?;
                wide_product(rig, st, (&s.down, &*route, &*ha), y)
            }
            (Unit::AttnF, _) => {
                let s = &sets.attn[set % sets.attn.len()];
                let [qgkv, y] = self.out.as_mut_slice() else {
                    unreachable!("the attnf unit has two outputs")
                };
                let Some(Wide { route, act }) = self.wide.as_mut() else {
                    unreachable!("a wide arm holds its table")
                };
                let [xa, aa] = act.as_mut_slice() else {
                    unreachable!("the attn unit has two widths")
                };
                let w = s
                    .qgkv
                    .as_ref()
                    .expect("the attnf arm made its stacked matrix");
                rig.g32
                    .enqueue_quantize_gemm32(st, &self.x, m, xa, rig.sink)?;
                wide_product(rig, st, (w, &*route, &*xa), qgkv)?;
                rig.g32
                    .enqueue_quantize_gemm32(st, &self.a, m, aa, rig.sink)?;
                wide_product(rig, st, (&s.o, &*route, &*aa), y)
            }
            (Unit::Attn, Path::Gemv | Path::GemvCols) => {
                let s = &sets.attn[set % sets.attn.len()];
                let [q, g, k, v, y] = self.out.as_mut_slice() else {
                    unreachable!("the attn unit has five outputs")
                };
                let [ax, aa] = self.q8.as_mut_slice() else {
                    unreachable!("the attn unit has two widths")
                };
                let path = self.arm.path;
                rig.gpu
                    .enqueue_quantize_q8_1_on(st, &self.x, ax, rig.sink)?;
                rig.gemv(st, path, s.q.gemv(), ax, q)?;
                rig.gemv(st, path, s.g.gemv(), ax, g)?;
                rig.gemv(st, path, s.k.gemv(), ax, k)?;
                rig.gemv(st, path, s.v.gemv(), ax, v)?;
                rig.gpu
                    .enqueue_quantize_q8_1_on(st, &self.a, aa, rig.sink)?;
                rig.gemv(st, path, s.o.gemv(), aa, y)
            }
            (Unit::Attn, Path::W4) => {
                let s = &sets.attn[set % sets.attn.len()];
                let [q, g, k, v, y] = self.out.as_mut_slice() else {
                    unreachable!("the attn unit has five outputs")
                };
                let [bx, ba] = self.xb.as_mut_slice() else {
                    unreachable!("the attn unit has two widths")
                };
                rig.nv
                    .enqueue_bf16_pairs(st, &self.x, m * HID, rig.sink, bx)?;
                rig.nv.enqueue_w4a16_quad(
                    st,
                    [s.q.gemv(), s.g.gemv(), s.k.gemv(), s.v.gemv()],
                    bx,
                    (m, HID),
                    [q, g, k, v],
                )?;
                rig.nv
                    .enqueue_bf16_pairs(st, &self.a, m * ATTN, rig.sink, ba)?;
                rig.nv.enqueue_w4a16(st, s.o.gemv(), ba, (m, ATTN), y)
            }
            (Unit::Attn, _) => {
                let s = &sets.attn[set % sets.attn.len()];
                let [q, g, k, v, y] = self.out.as_mut_slice() else {
                    unreachable!("the attn unit has five outputs")
                };
                let Some(Wide { route, act }) = self.wide.as_mut() else {
                    unreachable!("a wide arm holds its table")
                };
                let [xa, aa] = act.as_mut_slice() else {
                    unreachable!("the attn unit has two widths")
                };
                rig.g32
                    .enqueue_quantize_gemm32(st, &self.x, m, xa, rig.sink)?;
                for (w, y) in [(&s.q, q), (&s.g, g), (&s.k, k), (&s.v, v)] {
                    wide_product(rig, st, (w, &*route, &*xa), y)?;
                }
                rig.g32
                    .enqueue_quantize_gemm32(st, &self.a, m, aa, rig.sink)?;
                wide_product(rig, st, (&s.o, &*route, &*aa), y)
            }
            (unit, path) => {
                let w = match unit {
                    Unit::Gate => &sets.mlp[set % sets.mlp.len()].gate,
                    Unit::Down => &sets.mlp[set % sets.mlp.len()].down,
                    _ => sets.head.as_ref().expect("the head arm made its matrix"),
                };
                let [y] = self.out.as_mut_slice() else {
                    unreachable!("a single product has one output")
                };
                if matches!(path, Path::Gemv | Path::GemvCols) {
                    rig.gemv(st, path, w.gemv(), &self.q8[0], y)
                } else if path == Path::W4 {
                    rig.nv.enqueue_w4a16(st, w.gemv(), &self.xb[0], (m, w.k), y)
                } else {
                    let Some(Wide { route, act }) = self.wide.as_mut() else {
                        unreachable!("a wide arm holds its table")
                    };
                    wide_product(rig, st, (w, &*route, &act[0]), y)
                }
            }
        }
    }

    /// Quantize the single products' input once, outside any timing: a
    /// single arm's launch reads columns that are already there.
    fn prepare(&mut self, st: &CudaStream) -> Result<(), GpuError> {
        if !matches!(self.arm.unit, Unit::Gate | Unit::Down | Unit::Head) {
            return Ok(());
        }
        let rig = self.rig;
        if matches!(self.arm.path, Path::Gemv | Path::GemvCols) {
            rig.gpu
                .enqueue_quantize_q8_1_on(st, &self.x, &mut self.q8[0], rig.sink)
        } else if self.arm.path == Path::W4 {
            let n = self.xb[0].len() * 2;
            rig.nv
                .enqueue_bf16_pairs(st, &self.x, n, rig.sink, &mut self.xb[0])
        } else if let Some(w) = self.wide.as_mut() {
            rig.g32
                .enqueue_quantize_gemm32(st, &self.x, self.arm.m, &mut w.act[0], rig.sink)
        } else {
            Ok(())
        }
    }
}

/// One wide product `y = W x` over `m` columns of `act` on the one-expert
/// table.
fn wide_product(
    rig: &Rig<'_>,
    st: &CudaStream,
    (w, route, act): (&Mat, &GemmRoute, &GemmAct32),
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    rig.g32.enqueue_gemm32(
        st,
        Gemm32Args {
            w: w.wide(),
            rows_per_expert: w.rows,
            act,
            route,
            input: GemmInput::PerSlot,
            y,
        },
    )
}

/// The kernel an arm's product launches name: the routed gemv entry by the arm's column count
/// (`Nvfp4Kernels::enqueue_gemv`: the one-column entry at one column, the column loop above), the
/// column-loop entry for `GemvCols`, the fused gate, up and SwiGLU launch for `MlpG`, and for the FP4 path the
/// one of its tiles that the captured `nodes` launched.
fn kernel_of(arm: &Arm, nodes: &[NodeInfo]) -> &'static str {
    let ran = |name: &&str| {
        let mut kernels = nodes.iter().filter_map(|n| n.kernel.as_ref());
        kernels.any(|k| k.name == *name)
    };
    let dense = ["gemm_nvfp4_dense", "gemm_nvfp4_dense_c128"]
        .into_iter()
        .find(ran);
    if let (Path::Fp4, Some(name)) = (arm.path, dense) {
        return name;
    }
    match (arm.path, NATIVE_FP4) {
        (Path::Gemv, _) if arm.unit == Unit::MlpG => "nvfp4_gate_up_silu",
        (Path::Gemv, _) if arm.m == 1 => "nvfp4_gemv1",
        (Path::Gemv | Path::GemvCols, _) => "nvfp4_gemv",
        (Path::Fp4, true) => "gemm_nvfp4_mma",
        (Path::Fp4, false) => "gemm_nvfp4p(no native FP4 in this build)",
        (Path::Q8, _) => "gemm_nvfp4p",
        (Path::W4, _) if arm.unit == Unit::Attn => "bf16_pairs+nvfp4_w4a16_quad+nvfp4_w4a16",
        (Path::W4, _) if arm.unit == Unit::Mlp => {
            "bf16_pairs+nvfp4_w4a16(gate,up)+swiglu+nvfp4_w4a16"
        }
        (Path::W4, _) => "nvfp4_w4a16",
    }
}

/// The kept arms: every one when `only` is `None`, else those whose name
/// starts with it.
fn kept(only: Option<&str>) -> Vec<Arm> {
    arms()
        .into_iter()
        .filter(|a| only.is_none_or(|o| a.name.starts_with(o)))
        .collect()
}

/// `--bench-kernels`: each kept arm's eager burst and graph replay.
pub fn run(gpu: &Gpu, only: Option<&str>) -> Result<(), GateError> {
    let kept = kept(only);
    if kept.is_empty() {
        return Ok(());
    }
    let rig = Rig::new(gpu)?;
    let stream = gpu.stream();
    let sets = Sets::new(stream, &kept)?;
    stream.synchronize()?;
    println!(
        "bench glim native_fp4_build={NATIVE_FP4} mlp_sets={MLP_SETS} attn_sets={ATTN_SETS} \
         hid={HID} ff={FF} attn={ATTN} kv={KV} vocab={VOCAB}"
    );
    for arm in kept {
        let mut run = Run::new(&rig, &sets, arm)?;
        run.prepare(stream)?;
        let bytes = run.bytes();
        let mut enq = |st: &CudaStream| run.enq(st);
        let eager = burst(stream, &mut enq)?;
        let g = gpu.capture(|st| (0..N).try_for_each(|_| enq(st)))?;
        let graph = replay(stream, &g)?;
        print_arm(arm.name, arm.m, bytes, g.node_count(), eager, graph);
        println!(
            "bench glim op={} kernel={} launches_a_unit={}",
            arm.name,
            kernel_of(&arm, &g.nodes()?),
            g.node_count() / N
        );
        if let Some(f) = gpu.take_fault()? {
            return Err(format!("bench glim op={}: the fault word is set: {f:?}", arm.name).into());
        }
    }
    Ok(())
}

/// The RMS of `a - b` over the RMS of `b`.
fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut s) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += (f64::from(x) - f64::from(y)).powi(2);
        s += f64::from(y).powi(2);
    }
    (d / s).sqrt()
}

/// `--bench-check`: every arm's unit once, untimed. Each output must be
/// finite and not all zero and the fault word clear (a timed arm that ran a
/// refusal path would time the refusal); and the `gate` product of the three
/// paths over eight columns of one input must agree to the bound the
/// activation forms derive: the q8_1 columns (127 levels a block of 128) and
/// the q8 blocks of 32 each add a relative error of about 0.004 on data like
/// the fill's (LSB / sqrt 12 over the data's rms), so their rows differ by
/// about 0.006 RMS, bound 0.02; the FP4 columns (e2m1 grid, block scale e4m3)
/// add about 0.11 on the same data (step / sqrt 12 over the grid's three
/// bands, 0.38 of the scaled unit, over the rms), bound 0.2.
pub fn check(gpu: &Gpu) -> Result<(), GateError> {
    let all: Vec<Arm> = kept(None);
    let rig = Rig::new(gpu)?;
    let stream = gpu.stream();
    let sets = Sets::new(stream, &all)?;
    stream.synchronize()?;
    println!("bench glim check native_fp4_build={NATIVE_FP4}");
    let mut ok = true;
    for arm in &all {
        let mut run = Run::new(&rig, &sets, *arm)?;
        run.prepare(stream)?;
        run.enq(stream)?;
        stream.synchronize()?;
        let fault = gpu.take_fault()?;
        let last = run.out.last().expect("a unit has an output");
        let y = last.to_host_vec(stream)?;
        let finite = y.iter().all(|v| v.is_finite());
        let nonzero = y.iter().any(|v| *v != 0.0);
        let rms = (y.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
        let pass = fault.is_none() && finite && nonzero;
        ok &= pass;
        println!(
            "bench glim check op={} fault={fault:?} finite={finite} nonzero={nonzero} rms={rms:.4} y_fnv={:016x} {}",
            arm.name,
            Fnv1a64::default().f32s(&y).value(),
            if pass { "PASS" } else { "FAIL" }
        );
    }
    let mut ys = Vec::new();
    for path in [Path::Gemv, Path::Q8, Path::Fp4] {
        let arm = Arm {
            name: "nvfp4_glim_gate",
            unit: Unit::Gate,
            path,
            m: 8,
        };
        let mut run = Run::new(&rig, &sets, arm)?;
        run.prepare(stream)?;
        run.enq(stream)?;
        stream.synchronize()?;
        ys.push(run.out[0].to_host_vec(stream)?);
    }
    for (name, y, bound) in [("q8", &ys[1], 0.02), ("fp4", &ys[2], 0.2)] {
        let r = rel_rms(y, &ys[0]);
        let pass = r.is_finite() && r <= bound;
        ok &= pass;
        println!(
            "bench glim check gate_m8 {name}_vs_gemv rel_rms={r:.5} bound={bound} {}",
            if pass { "PASS" } else { "FAIL" }
        );
    }
    ok &= w4a16_check(&rig, stream)?;
    for (unit, name) in [(Unit::Gate, "gate"), (Unit::Attn, "attn")] {
        let mut ys = Vec::new();
        for path in [Path::Gemv, Path::W4] {
            let arm = Arm {
                name: "nvfp4_glim_w4",
                unit,
                path,
                m: 8,
            };
            let mut run = Run::new(&rig, &sets, arm)?;
            run.prepare(stream)?;
            run.enq(stream)?;
            stream.synchronize()?;
            ys.push(
                run.out
                    .iter()
                    .map(|o| o.to_host_vec(stream))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        // Every product of the unit: the gemv's q8_1 columns add about 0.004 (above), the BF16
        // columns about 0.001 (2^-9 / sqrt 3), bound 0.02 as the q8 path's.
        for (i, (w4, gemv)) in ys[1].iter().zip(&ys[0]).enumerate() {
            let r = rel_rms(w4, gemv);
            let pass = r.is_finite() && r <= 0.02;
            ok &= pass;
            println!(
                "bench glim check {name}_m8 product {i} w4_vs_gemv rel_rms={r:.5} bound=0.02 {}",
                if pass { "PASS" } else { "FAIL" }
            );
        }
    }
    if ok {
        Ok(())
    } else {
        Err("bench glim check: an arm failed".into())
    }
}

/// `v` rounded to BF16, nearest even (finite `v`): the columns `Nvfp4Kernels::enqueue_bf16_pairs`
/// writes.
fn bf16_rne(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

/// The W4A16 entry against the f64 product of the rows as the file's rule dequantizes them
/// (`gguf::quant::dequant_row`, the bytes `repack` lays into the planes) and the columns' BF16
/// values, times the tensor scale: 250 rows (no whole number of 16-row tiles), both input widths,
/// column counts inside the first n8 tile, at its end, inside the second and at its end, scale
/// bytes over the e4m3 normals and a subnormal one in every 61st block. The entry's one rounding
/// past the columns' BF16 is the tensor cores' F32 sums, a relative RMS of about 1e-6 on these
/// sums; a code decoded wrong or a value met with another column's moves it by percents (the
/// smallest code alone, 0.5, carries 0.4 % of a row's energy), so the bound is 1e-4.
fn w4a16_check(rig: &Rig<'_>, stream: &CudaStream) -> Result<bool, GateError> {
    const ROWS: usize = 250;
    let mut ok = true;
    for k in [HID, ATTN] {
        let n_blk = k / NV_BLOCK_VALUES;
        let mut words = Words(0x5a5a_0000 + k as u64);
        let mut bytes = Vec::with_capacity(ROWS * n_blk * NV_BLOCK_BYTES);
        for b in 0..ROWS * n_blk {
            for (sub, x) in words.word().to_le_bytes().into_iter().enumerate() {
                bytes.push(if b % 61 == 0 && sub == 0 {
                    1 + x % 7
                } else {
                    0x30 + x % 0x18
                });
            }
            for _ in 0..8 {
                bytes.extend_from_slice(&words.word().to_le_bytes());
            }
        }
        let mut dec = vec![0.0f32; ROWS * k];
        for (row, out) in bytes
            .chunks_exact(n_blk * NV_BLOCK_BYTES)
            .zip(dec.chunks_exact_mut(k))
        {
            dequant_row(GgmlType::NVFP4, row, out)?;
        }
        let planes = repack::<Nvfp4>(&bytes, ROWS, k)?;
        let qs = DeviceTensor::upload(stream, &planes.qs, ROWS, k / 8)?;
        let e = DeviceTensor::upload(stream, &planes.e, ROWS, n_blk)?;
        let w = Nvfp4Weight {
            qs: &qs,
            e: &e,
            scale: TENSOR_SCALE,
        };
        for m in [2, 8, 13, 16] {
            let x = fill_pattern_f32(m * k);
            let xd = DeviceBuffer::from_host(stream, &x)?;
            let mut xb = zeros(stream, m * k / 2)?;
            let mut y = zeros(stream, m * ROWS)?;
            rig.nv
                .enqueue_bf16_pairs(stream, &xd, m * k, rig.sink, &mut xb)?;
            rig.nv.enqueue_w4a16(stream, w, &xb, (m, k), &mut y)?;
            stream.synchronize()?;
            let y = y.to_host_vec(stream)?;
            let mut want = vec![0.0f32; m * ROWS];
            for (c, col) in x.chunks_exact(k).enumerate() {
                for (r, row) in dec.chunks_exact(k).enumerate() {
                    let s: f64 = row
                        .iter()
                        .zip(col)
                        .map(|(&a, &b)| f64::from(a) * f64::from(bf16_rne(b)))
                        .sum();
                    want[c * ROWS + r] = (s * f64::from(TENSOR_SCALE)) as f32;
                }
            }
            let r = rel_rms(&y, &want);
            let pass = r.is_finite() && r <= 1e-4;
            ok &= pass;
            println!(
                "bench glim check w4a16 k={k} m={m} rows={ROWS} vs_f64 rel_rms={r:.3e} bound=1e-4 {}",
                if pass { "PASS" } else { "FAIL" }
            );
        }
    }
    Ok(ok)
}
