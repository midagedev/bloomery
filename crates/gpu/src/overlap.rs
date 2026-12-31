//! Kernels set up while the one before them runs: the programmatic edges of a captured graph.
//!
//! Behind an ordinary edge the card sets a kernel up once the one before it has ended, and every edge of a chain of
//! short launches costs that set-up and the first weights' way from DRAM. Behind a programmatic edge it sets the kernel
//! up once every block of the one before has called `cores::next_may_start` or ended: behind another early kernel that
//! is while it still runs, behind any other as it ends. The kernel asks for its weights, which no launch writes, and its
//! own `griddepcontrol.wait` (`cores::wait_for_last`) holds it there until that one's writes are visible. [`EARLY`]
//! names the entries written so. An entry that does not wait would read what is not written yet, so no other kernel gets
//! such an edge, and a lib test holds the table to the compiled code both ways.
//!
//! An entry that only waits, before its first load, is not worth the edge: with every entry of the engine so,
//! Qwen4's drafted round gained a little more and Mistral 5's lost more than that (`docs/perf-tried.md`).

use std::collections::HashMap;
use std::ptr;
use std::sync::OnceLock;

use cuda_core::sys;

use crate::GpuError;
use crate::graph::{cu, node_info};

const WHAT: &str = "overlap";

/// The entries that ask for weights and then wait: the ones launched behind a programmatic edge.
const EARLY: &[&str] = &[
    "bf16_gemv_mcol_vec",
    "dense_join_wide_2",
    "dense_join_wide_4",
    "hc_narrow_down_4",
    "hc_narrow_up_mix_4",
    "iq1_m_cols4",
    "iq1_m_cols4_two",
    "iq1_m_down_join",
    "iq1_s_cols4",
    "iq1_s_cols4_two",
    "iq1_s_down_join",
    "iq2_s_cols4",
    "iq2_s_cols4_two",
    "iq2_s_down_join",
    "iq2_xs_cols4",
    "iq2_xs_cols4_two",
    "iq2_xs_down_join",
    "iq2_xxs_cols4",
    "iq2_xxs_cols4_two",
    "iq2_xxs_down_join",
    "iq3_s_cols4",
    "iq3_s_cols4_two",
    "iq3_s_down_join",
    "iq3_xxs_cols4",
    "iq3_xxs_cols4_two",
    "iq3_xxs_down_join",
    "iq4_xs_cols4",
    "iq4_xs_cols4_two",
    "iq4_xs_down_join",
    "q2_0_cols4",
    "q2_0_cols4_two",
    "q2_k_cols4",
    "q2_k_cols4_two",
    "q2_k_down_join",
    "q5_k_cols4",
    "q5_k_cols4_two",
    "q8_0_w8a16",
    "qwen35moe_router_pairs",
    "qwen35moe_router_pairs_512",
    "qwen35moe_router_pairs_512_bf16",
    "qwen35moe_router_pairs_bf16",
];

/// Of [`EARLY`], the entries that join paths: each edge into one becomes programmatic where every one comes from a kernel,
/// and its wait is for all of them. The card sets it up once each has let its dependents start or has ended.
const JOINS: &[&str] = &[
    "iq1_m_down_join",
    "iq1_s_down_join",
    "iq2_s_down_join",
    "iq2_xs_down_join",
    "iq2_xxs_down_join",
    "iq3_s_down_join",
    "iq3_xxs_down_join",
    "iq4_xs_down_join",
    "q2_k_down_join",
];

/// The entries that let their dependents start and wait for nothing themselves: they read only what the launch before
/// them wrote, or that names the weights they ask for, and the early kernel behind each asks for its own while they run.
#[cfg(test)]
const LETS: &[&str] = &[
    "iq1_m_gate_up_q8",
    "iq1_s_gate_up_q8",
    "iq2_s_gate_up_q8",
    "iq2_xs_gate_up_q8",
    "iq2_xxs_gate_up_q8",
    "iq3_s_gate_up_q8",
    "iq3_xxs_gate_up_q8",
    "iq4_xs_gate_up_q8",
    "quantize_q8_1_cols4",
];

/// `BLOOMERY_OVERLAP`, read once a process where the first graph is captured: whether the captured edges become
/// programmatic. `off` keeps them, over the same module, so the two are arms of one binary.
fn asked() -> Result<bool, GpuError> {
    static ASKED: OnceLock<Result<bool, String>> = OnceLock::new();
    ASKED
        .get_or_init(|| bloomery_levers::overlap().map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| GpuError::plan(WHAT, e))
}

/// The entry `node`, of a live graph template, launches; `None` for a node that is no kernel.
fn entry(node: sys::CUgraphNode) -> Result<Option<String>, GpuError> {
    // SAFETY: a node of a live template (this fn's callers read it off the template's own edges).
    let info = unsafe { node_info(node)? };
    Ok(info.kernel.map(|k| k.name))
}

/// One edge as the driver reports it.
pub(crate) struct Edge {
    pub(crate) from: sys::CUgraphNode,
    pub(crate) to: sys::CUgraphNode,
    pub(crate) data: sys::CUgraphEdgeData,
}

impl Edge {
    /// Whether the edge holds its kernel back by the kernel's own wait.
    pub(crate) fn programmatic(&self) -> bool {
        self.data.type_ == PROGRAMMATIC
    }
}

/// `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`, and the port of a kernel node that leaves it where the kernel lets its
/// dependents start (`CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC`).
const PROGRAMMATIC: u8 = 1;

/// Every edge of the live template `graph`, its data with it: a query without the data is an error once one edge has any,
/// and so is a query for the data of a graph that has none (one launch, or launches that share nothing).
pub(crate) fn edges(graph: sys::CUgraph) -> Result<Vec<Edge>, GpuError> {
    let mut n = 0usize;
    // SAFETY: with null arrays the call writes the count of the live template's edges alone.
    let rc = unsafe {
        sys::cuGraphGetEdges_v2(
            graph,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut n,
        )
    };
    cu(rc, "cuGraphGetEdges_v2")?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut from: Vec<sys::CUgraphNode> = vec![ptr::null_mut(); n];
    let mut to: Vec<sys::CUgraphNode> = vec![ptr::null_mut(); n];
    // SAFETY: plain integers, for which all-zero is the ordinary edge.
    let mut data = vec![unsafe { std::mem::zeroed::<sys::CUgraphEdgeData>() }; n];
    // SAFETY: the three arrays hold the count just reported.
    let rc = unsafe {
        sys::cuGraphGetEdges_v2(
            graph,
            from.as_mut_ptr(),
            to.as_mut_ptr(),
            data.as_mut_ptr(),
            &mut n,
        )
    };
    cu(rc, "cuGraphGetEdges_v2")?;
    Ok(from
        .into_iter()
        .zip(to)
        .zip(data)
        .take(n)
        .map(|((from, to), data)| Edge { from, to, data })
        .collect())
}

/// Whether `kernel`, behind `edges` edges from kernels, is set up while those run.
fn starts_early(kernel: &str, edges: usize) -> bool {
    EARLY.contains(&kernel) && (edges == 1 || JOINS.contains(&kernel))
}

/// Make the edge into every [`EARLY`] kernel of the live, not yet instantiated template `graph` programmatic where it is
/// the kernel's one edge and comes from a kernel, and every edge into one of [`JOINS`] where all of them do. Returns the
/// edges made. Any other kernel that joins two paths, or one that follows a copy or a stream memory operation, starts
/// after them as captured, and so does every kernel of a build below sm_90, which has no such wait.
pub(crate) fn overlap(graph: sys::CUgraph) -> Result<usize, GpuError> {
    if !cfg!(bloomery_grid_wait) || !asked()? {
        return Ok(0);
    }
    let edges = edges(graph)?;
    // The edges into a node, and whether each is an ordinary one from a kernel.
    let mut into: HashMap<sys::CUgraphNode, (usize, bool)> = HashMap::new();
    for e in &edges {
        let plain = !e.programmatic() && entry(e.from)?.is_some();
        let (n, all) = into.entry(e.to).or_insert((0, true));
        *n += 1;
        *all &= plain;
    }
    let (mut from, mut to, mut was) = (Vec::new(), Vec::new(), Vec::new());
    for e in &edges {
        let (n, plain) = into[&e.to];
        if plain && entry(e.to)?.is_some_and(|k| starts_early(&k, n)) {
            from.push(e.from);
            to.push(e.to);
            was.push(e.data);
        }
    }
    let n = from.len();
    if n == 0 {
        return Ok(0);
    }
    // SAFETY: plain integers, for which all-zero is the ordinary edge.
    let mut edge: sys::CUgraphEdgeData = unsafe { std::mem::zeroed() };
    edge.from_port = PROGRAMMATIC;
    edge.type_ = PROGRAMMATIC;
    let now = vec![edge; n];
    // SAFETY: the edges just read off the template, taken out and put back between the same nodes; the arrays hold `n`.
    let rc = unsafe {
        sys::cuGraphRemoveDependencies_v2(graph, from.as_ptr(), to.as_ptr(), was.as_ptr(), n)
    };
    cu(rc, "cuGraphRemoveDependencies_v2")?;
    // SAFETY: as above; every kernel in `to` waits before it reads what a kernel writes.
    let rc = unsafe {
        sys::cuGraphAddDependencies_v2(graph, from.as_ptr(), to.as_ptr(), now.as_ptr(), n)
    };
    cu(rc, "cuGraphAddDependencies_v2")?;
    Ok(n)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{EARLY, JOINS, LETS, starts_early};
    use crate::graph::Graph;
    use crate::q8f32::{Bf16GemvMcolArgs, GemvOut};
    use crate::{DeviceBufferRaw, DeviceTensor, Gpu, GpuError};
    use cuda_core::{CudaStream, DeviceBuffer};
    use std::cell::RefCell;

    /// The side of the slow launch's matrix in [`behind_a_slow_launch`], and its columns.
    const SIDE: usize = 4096;
    const COLS: usize = 8;
    /// The floats it hands on: whole numbers under 512 in magnitude, so each is the pair of BF16 values (0, itself).
    pub(crate) const HANDED: usize = SIDE * COLS;

    /// A launch over the values handed to it.
    pub(crate) type Behind<'a> =
        dyn Fn(&CudaStream, &DeviceBuffer<f32>) -> Result<(), GpuError> + 'a;

    /// A slow early kernel and what it reads: it leaves [`HANDED`] whole numbers.
    pub(crate) struct Slow {
        w: DeviceTensor<u32>,
        x: DeviceBuffer<f32>,
    }

    impl Slow {
        pub(crate) fn new(stream: &CudaStream) -> Slow {
            let words: Vec<u32> = (0..SIDE * SIDE / 2)
                .map(|i| {
                    let h = (i as u32).wrapping_mul(0x9e37_79b9) ^ (i as u32 >> 7);
                    0x3f80_3f80 | (h.wrapping_mul(0x85eb_ca6b) & 0x8000_8000)
                })
                .collect();
            let x: Vec<f32> = (0..HANDED)
                .map(|i| {
                    if (i * 7 + i / SIDE) % 5 < 2 {
                        -1.0
                    } else {
                        1.0
                    }
                })
                .collect();
            Slow {
                w: DeviceTensor::upload(stream, &words, SIDE, SIDE / 2).expect("the slow weight"),
                x: DeviceBuffer::from_host(stream, &x).expect("the slow launch's values"),
            }
        }

        /// The launch, into `y`'s [`HANDED`] values.
        pub(crate) fn launch(
            &self,
            gpu: &Gpu,
            s: &CudaStream,
            y: &mut DeviceBuffer<f32>,
        ) -> Result<(), GpuError> {
            let (w, x, out) = (&self.w, &self.x, GemvOut::TokenMajor);
            gpu.q8f32().enqueue_bf16_gemv_mcol(
                s,
                Bf16GemvMcolArgs {
                    w,
                    x,
                    m: COLS,
                    out,
                    y,
                },
            )
        }
    }

    /// The early launch `launch` makes over the values a slow early kernel writes, captured behind it and replayed, leaves
    /// in what `read` returns the bits it leaves when that kernel has ended first. The values are zeros before each
    /// replay, so a launch that read any of them before its wait parts.
    pub(crate) fn behind_a_slow_launch(
        gpu: &Gpu,
        what: &str,
        launch: &Behind<'_>,
        read: &dyn Fn() -> Vec<u32>,
    ) {
        let stream = gpu.stream();
        let slow = Slow::new(stream);
        let mut handed = DeviceBuffer::<f32>::zeroed(stream, HANDED).expect("the handed values");
        slow.launch(gpu, stream, &mut handed)
            .expect("the slow launch");
        stream.synchronize().expect("its end");
        launch(stream, &handed).expect("the launch behind it");
        stream.synchronize().expect("its end");
        let want = read();
        let handed = RefCell::new(handed);
        let graph = Graph::capture(stream, |s| {
            slow.launch(gpu, s, &mut handed.borrow_mut())?;
            launch(s, &handed.borrow())
        })
        .expect("the capture");
        assert_eq!(graph.node_count(), 2, "{what}");
        let early = usize::from(cfg!(bloomery_grid_wait));
        assert_eq!(graph.overlapped(), early, "{what} is set up early");
        for r in 0..20 {
            handed.borrow_mut().zero_raw(stream).expect("zeros");
            graph.launch(stream).expect("a replay");
            stream.synchronize().expect("the replay's end");
            let off = read().iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(
                off,
                0,
                "{what} replay {r}: {off} of {} values part",
                want.len()
            );
        }
    }

    /// The bits of `b`.
    pub(crate) fn bits(stream: &CudaStream, b: &DeviceBuffer<f32>) -> Vec<u32> {
        let v = b.to_host_vec(stream).expect("readback");
        v.into_iter().map(f32::to_bits).collect()
    }

    /// Noise for `rows` rows of `k` values in Q8_0's planes.
    pub(crate) fn q8_0_noise(
        gpu: &Gpu,
        rows: usize,
        k: usize,
    ) -> (DeviceTensor<u32>, DeviceTensor<u16>) {
        let n = rows * k / 32;
        let q: Vec<u32> = (0..n as u32 * 8)
            .map(|i| (i ^ (i >> 5)).wrapping_mul(0x9e37_79b1).rotate_left(9))
            .collect();
        let d: Vec<u16> = (0..n)
            .map(|i| crate::flash::f32_to_f16_bits(0.001 + (i % 61) as f32 * 1e-4))
            .collect();
        let s = gpu.stream();
        (
            DeviceTensor::upload(s, &q, rows, k / 4).expect("the codes"),
            DeviceTensor::upload(s, &d, rows, k / 32).expect("the scales"),
        )
    }

    /// The narrow Q8_0 product and the four pairs routers behind a slow launch ([`behind_a_slow_launch`]). Mutants: the
    /// wait of `w8a16_walk`, and of `gated_pairs_body`, moved behind its first products.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_narrow_product_and_the_routers_wait_for_the_launch_before_them() {
        use crate::arch::qwen3moe::router::gated::{RouterKernels, RouterOut, RouterWeight};
        use crate::route_softmax::RouterDims;
        use model::arch::models::shape::{MoeShape, rules};
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        for (rows, k, m) in [(512, 4096, 8), (512, 2048, 16)] {
            let (q, d) = q8_0_noise(&gpu, rows, k);
            let y = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, rows * m).expect("y"));
            behind_a_slow_launch(
                &gpu,
                &format!("q8_0_w8a16 {rows}x{k} m={m}"),
                &|s, xb| {
                    let y = &mut y.borrow_mut();
                    gpu.q8f32().enqueue_q8_0_w8a16(s, (&q, &d), xb, m, y)
                },
                &|| bits(stream, &y.borrow()),
            );
        }
        let kernels = RouterKernels::load(gpu.context()).expect("the routers");
        for (experts, used, k) in [(256usize, 8u32, 2048usize), (512, 10, 2560)] {
            let (rows, m) = (experts + 1, 8);
            let w: Vec<f32> = (0..rows * k)
                .map(|i| ((i as u32).wrapping_mul(0x9e37_79b9) >> 20) as f32 * 1e-6 - 2e-3)
                .collect();
            let wf = DeviceTensor::upload(stream, &w, rows, k).expect("the f32 weight");
            let words: Vec<u32> = w
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0].to_bits() >> 16) | (p[1].to_bits() & 0xffff_0000))
                .collect();
            let wb = DeviceTensor::upload(stream, &words, rows, k / 2).expect("the bf16 weight");
            for (form, weight) in [
                ("f32", RouterWeight::F32(&wf)),
                ("bf16", RouterWeight::Bf16 { w: &wb }),
            ] {
                let dims = RouterDims::of(MoeShape {
                    rule: rules::SOFTMAX_NORM_GATED,
                    experts: experts as u32,
                    top_k: used,
                })
                .expect("the dims");
                let out = RefCell::new(RouterOut::with_tokens(stream, dims, m).expect("out"));
                behind_a_slow_launch(
                    &gpu,
                    &format!("the router of {experts} over {form}"),
                    &|s, xb| {
                        let out = &mut out.borrow_mut();
                        kernels.enqueue_pairs(s, weight, xb, m, gpu.unlabelled_sink(), out)
                    },
                    &|| bits(stream, &out.borrow().logits),
                );
            }
        }
    }

    /// A kernel behind one edge starts early where it is in [`EARLY`]; behind several, where it joins paths ([`JOINS`],
    /// every one an early entry). Mutants: the count left out; a name in [`JOINS`] alone.
    #[test]
    fn a_kernel_behind_several_starts_early_where_it_is_a_join() {
        for k in JOINS {
            assert!(EARLY.contains(k), "{k} waits for nothing");
        }
        for k in EARLY {
            assert!(starts_early(k, 1), "{k}");
            assert_eq!(starts_early(k, 2), JOINS.contains(k), "{k}");
        }
        assert!(!starts_early("q8_1_quantize_sel", 1));
    }

    /// The tables and the compiled code agree both ways: every entry of the crate's PTX that waits is in [`EARLY`], and
    /// every one it names waits and lets its own dependents start; the entries that let theirs start without a wait
    /// are [`LETS`]'; below sm_90 nothing does either. Mutants: a name out of a table, and one put in whose kernel
    /// does not wait.
    #[test]
    fn the_early_entries_are_the_ones_that_wait() {
        use cuda_host::embedded::{ArtifactPayloadKind, artifact_bundles_from_current_exe};
        let bundles = artifact_bundles_from_current_exe().expect("the test binary's bundles");
        let (mut waiting, mut letting) = (Vec::new(), Vec::new());
        let mut entries = 0;
        for b in &bundles {
            let Some(text) = b.payload(ArtifactPayloadKind::Ptx) else {
                continue;
            };
            let text = String::from_utf8_lossy(text);
            for part in text.split("\n.visible .entry ").skip(1) {
                entries += 1;
                let name = &part[..part.find('(').expect("an entry's signature")];
                let body = &part[..part.find("\n}").expect("an entry's end")];
                let (waits, lets) = (
                    body.contains("griddepcontrol.wait"),
                    body.contains("griddepcontrol.launch_dependents"),
                );
                assert!(lets || !waits, "{name}: a wait without the trigger");
                if waits {
                    waiting.push(name.to_owned());
                } else if lets {
                    letting.push(name.to_owned());
                }
            }
        }
        if entries == 0 {
            eprintln!("skip: the binary was packed, so it carries no PTX to read");
            return;
        }
        assert!(entries > 500, "{entries} entries read");
        waiting.sort();
        letting.sort();
        if cfg!(bloomery_grid_wait) {
            assert_eq!(waiting, EARLY);
            assert_eq!(letting, LETS);
        } else {
            assert!(waiting.is_empty(), "{waiting:?}");
            assert!(letting.is_empty(), "{letting:?}");
        }
    }

    /// A chain of products, each over the one before's output, replayed from a graph whose every kernel but the first is
    /// set up while the last one runs: every link's values are the eager chain's bits, where each launch ends before the
    /// next is made. The outputs hold zeros before each replay, so a link that read before its wait sums less. At three
    /// columns the entry is an early one; at one it is not, and its edges stay as captured. Mutant:
    /// `bf16_gemv_mcol_vec`'s wait moved behind its walk.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_kernel_set_up_early_reads_what_the_one_before_wrote() {
        const N: usize = 4096;
        const LINKS: usize = 12;
        const REPLAYS: usize = 20;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        // Signs from a hash, ±1/64: a link keeps the length of what it reads.
        let words: Vec<u32> = (0..N * N / 2)
            .map(|i| {
                let h = (i as u32).wrapping_mul(0x9e37_79b9) ^ (i as u32 >> 7);
                let h = h.wrapping_mul(0x85eb_ca6b);
                0x3c80_3c80 | (h & 0x8000_8000)
            })
            .collect();
        let w = DeviceTensor::upload(stream, &words, N, N / 2).expect("the weight");
        for m in [1usize, 3] {
            let first: Vec<f32> = (0..N * m).map(|i| 1.0 + (i % 17) as f32 / 16.0).collect();
            let mut at: Vec<DeviceBuffer<f32>> = (0..=LINKS)
                .map(|_| DeviceBuffer::from_host(stream, &first).expect("a link's values"))
                .collect();
            let link = |s: &cuda_core::CudaStream, at: &mut [DeviceBuffer<f32>], i: usize| {
                let (read, write) = at.split_at_mut(i + 1);
                gpu.q8f32().enqueue_bf16_gemv_mcol(
                    s,
                    Bf16GemvMcolArgs {
                        w: &w,
                        x: &read[i],
                        m,
                        out: GemvOut::TokenMajor,
                        y: &mut write[0],
                    },
                )
            };
            let read = |at: &[DeviceBuffer<f32>]| -> Vec<Vec<u32>> {
                at.iter()
                    .map(|b| {
                        let v = b.to_host_vec(stream).expect("readback");
                        v.into_iter().map(f32::to_bits).collect()
                    })
                    .collect()
            };
            for i in 0..LINKS {
                link(stream, &mut at, i).expect("a launch");
                stream.synchronize().expect("the launch's end");
            }
            let want = read(&at);
            assert!(
                want.iter()
                    .all(|l| l.iter().filter(|v| **v << 1 == 0).count() < l.len() / 8),
                "a link of zeros would hide an early read"
            );
            let graph =
                Graph::capture(stream, |s| (0..LINKS).try_for_each(|i| link(s, &mut at, i)))
                    .expect("the capture");
            assert_eq!(graph.node_count(), LINKS);
            assert_eq!(graph.span().expect("the span"), LINKS);
            let early = if cfg!(bloomery_grid_wait) && m > 1 {
                LINKS - 1
            } else {
                0
            };
            assert_eq!(graph.overlapped(), early, "kernels set up early, m={m}");
            for r in 0..REPLAYS {
                for b in &mut at[1..] {
                    b.zero_raw(stream).expect("zeros over the last replay");
                }
                graph.launch(stream).expect("a replay");
                let got = read(&at);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let off = g.iter().zip(w).filter(|(g, w)| g != w).count();
                    assert_eq!(off, 0, "m={m} replay {r} link {i}: {off} values part");
                }
            }
        }
    }
    /// A graph of one launch has no edge to ask for: it is captured, holds none set up early, and replays the launch.
    /// Mutant: [`edges`]' return on a count of zero taken out.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_graph_of_one_launch_is_captured_without_an_edge() {
        const N: usize = 1024;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        // The identity over 4, in BF16: row r holds 0.25 at column r.
        let words: Vec<u32> = (0..N * N / 2)
            .map(|i| match (i / (N / 2), 2 * (i % (N / 2))) {
                (r, c) if r == c => 0x0000_3e80,
                (r, c) if r == c + 1 => 0x3e80_0000,
                _ => 0,
            })
            .collect();
        let w = DeviceTensor::upload(stream, &words, N, N / 2).expect("the weight");
        let first: Vec<f32> = (0..N).map(|i| 1.0 + (i % 17) as f32 / 16.0).collect();
        let x = DeviceBuffer::from_host(stream, &first).expect("the values");
        let mut y = DeviceBuffer::from_host(stream, &first).expect("the output");
        let graph = Graph::capture(stream, |s| {
            gpu.q8f32().enqueue_bf16_gemv_mcol(
                s,
                Bf16GemvMcolArgs {
                    w: &w,
                    x: &x,
                    m: 1,
                    out: GemvOut::TokenMajor,
                    y: &mut y,
                },
            )
        })
        .expect("the capture");
        assert_eq!((graph.node_count(), graph.overlapped()), (1, 0));
        graph.launch(stream).expect("a replay");
        let want: Vec<f32> = first.iter().map(|v| v / 4.0).collect();
        assert_eq!(y.to_host_vec(stream).expect("readback"), want);
    }
}
