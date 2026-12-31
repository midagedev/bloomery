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
//! The wait orders plain `ld.global` loads only. A slice the kernel only reads is compiled to `ld.global.nc`, outside the
//! memory model, and the assembler lifts those over the wait, so an early entry hands every slice a launch before it may
//! write to `cores::still_written`. [`EARLY`] says of each slice an entry reads which kind it is, and a second lib test
//! traces every load of the compiled entries to its slice: one of a written slice that is `.nc`, or ahead of the wait, is
//! red. A third says when an edge may be made at all ([`set_up_early`]).
//!
//! An entry that only waits, before its first load, is not worth the edge: with every entry of the engine so,
//! Qwen4's drafted round gained a little more and Mistral 5's lost more than that (`docs/perf-tried.md`).

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::ptr;
use std::sync::OnceLock;

use cuda_core::sys;

use crate::GpuError;
use crate::graph::{cu, node_info};

const WHAT: &str = "overlap";

/// An entry launched behind a programmatic edge, with the slices it reads by their places among the ones of its signature.
struct Early {
    entry: &'static str,
    /// Weights, and in a join what a launch before the joined ones wrote ([`JOINS`]): nothing writes them from the
    /// moment the entry may start, so it may read them ahead of its wait.
    settled: &'static [usize],
    /// What a launch it waits for may write: handed to `cores::still_written` and read behind the wait.
    written: &'static [usize],
}

const fn early(entry: &'static str, settled: &'static [usize], written: &'static [usize]) -> Early {
    Early {
        entry,
        settled,
        written,
    }
}

/// The entries that ask for weights and then wait: the ones launched behind a programmatic edge, by name.
const EARLY: &[Early] = &[
    early("bf16_gemv_mcol_vec", &[0], &[1]),
    early("dense_join_wide_2", &[0, 1], &[2]),
    early("dense_join_wide_4", &[0, 1, 2, 3], &[4]),
    early("gdn_conv_rows", &[1, 4, 5, 6, 10], &[0, 2, 3]),
    early("hc_narrow_down_4", &[0, 1, 2], &[3, 4]),
    early("hc_narrow_up_mix_4", &[0, 1], &[2, 3, 4]),
    early("iq1_m_cols4", &[0], &[1, 3]),
    early("iq1_m_cols4_two", &[0], &[1, 3]),
    early("iq1_m_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq1_s_cols4", &[0], &[1, 3]),
    early("iq1_s_cols4_two", &[0], &[1, 3]),
    early("iq1_s_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq2_s_cols4", &[0], &[1, 3]),
    early("iq2_s_cols4_two", &[0], &[1, 3]),
    early("iq2_s_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq2_xs_cols4", &[0], &[1, 3]),
    early("iq2_xs_cols4_two", &[0], &[1, 3]),
    early("iq2_xs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq2_xxs_cols4", &[0], &[1, 3]),
    early("iq2_xxs_cols4_two", &[0], &[1, 3]),
    early("iq2_xxs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq3_s_cols4", &[0], &[1, 3]),
    early("iq3_s_cols4_two", &[0], &[1, 3]),
    early("iq3_s_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq3_xxs_cols4", &[0], &[1, 3]),
    early("iq3_xxs_cols4_two", &[0], &[1, 3]),
    early("iq3_xxs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq4_xs_cols4", &[0], &[1, 3]),
    early("iq4_xs_cols4_two", &[0], &[1, 3]),
    early("iq4_xs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("q2_0_cols4", &[0], &[1, 3]),
    early("q2_0_cols4_two", &[0], &[1, 3]),
    early("q2_k_cols4", &[0], &[1, 3]),
    early("q2_k_cols4_two", &[0], &[1, 3]),
    early("q2_k_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("q5_k_cols4", &[0], &[1, 2, 3]),
    early("q5_k_cols4_two", &[0], &[1, 2, 3]),
    early("q8_0_w8a16", &[0, 1], &[2]),
    early("qwen35moe_router_pairs", &[0], &[1]),
    early("qwen35moe_router_pairs_512", &[0], &[1]),
    early("qwen35moe_router_pairs_512_bf16", &[0], &[1]),
    early("qwen35moe_router_pairs_bf16", &[0], &[1]),
];

// An early entry waits for something it reads, and a slice is in one of its lists.
const _: () = {
    let mut e = 0;
    while e < EARLY.len() {
        let (settled, written) = (EARLY[e].settled, EARLY[e].written);
        assert!(
            !written.is_empty(),
            "an early entry with nothing to wait for"
        );
        let mut i = 0;
        while i < settled.len() * written.len() {
            assert!(
                settled[i / written.len()] != written[i % written.len()],
                "a slice in both lists"
            );
            i += 1;
        }
        e += 1;
    }
};

/// Of [`EARLY`], the entries that join paths: each edge into one becomes programmatic where every one comes from a kernel,
/// and its wait is for all of them. The card sets it up once each has let its dependents start or has ended. Ahead of its
/// wait it reads what a launch wrote before the ones it joins (the router's places that name its weights, a delta layer's
/// conv ring), so that one has to have ended by then: one of the joined launches is behind ordinary edges alone, started
/// once everything before it had ended, or the join is not set up early.
const JOINS: &[&str] = &[
    "gdn_conv_rows",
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
    "gdn_norm_gate_cols4",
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

/// Of [`EARLY`], the entries with loads whose address is made of a slice of each list and that only a settled slice may
/// have: ahead of the wait, or `ld.global.nc`. How many each holds, every one the routers' BF16 weight ahead of their
/// wait, whose rows the compiler steps through by their distance from the input's: one more is a load to read in the PTX
/// before it is counted here.
///
/// PIN(2026-12-31): of the sm_120a module, [derived] from a scan of its PTX: the only loads of either entry ahead of the
/// wait are plain, in two groups of 16, one the weight's own and one of both slices. The mixed loads of `hc_narrow_down_4`
/// (8) and `q8_0_w8a16` (16) are plain and behind it, right for either slice.
#[cfg(test)]
const MIXED: &[(&str, usize)] = &[
    ("qwen35moe_router_pairs_512_bf16", 16),
    ("qwen35moe_router_pairs_bf16", 16),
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

/// Whether `kernel`, behind `edges` edges from kernels, may be set up while those run.
fn starts_early(kernel: &str, edges: usize) -> bool {
    EARLY.iter().any(|e| e.entry == kernel) && (edges == 1 || JOINS.contains(&kernel))
}

/// The nodes set up while the ones before them run, of a graph with `edges` (from, to, whether the driver reports it an
/// ordinary one) whose kernels launch `entries`; a node that is no kernel has none there. All edges into one of them
/// come from kernels. A join stays with its edges as captured where every launch it joins may itself start early.
fn set_up_early<N: Copy + Eq + Hash>(
    edges: &[(N, N, bool)],
    entries: &HashMap<N, String>,
) -> HashSet<N> {
    // The edges into a node, and whether each is an ordinary one from a kernel.
    let mut into: HashMap<N, (usize, bool)> = HashMap::new();
    for (from, to, ordinary) in edges {
        let (n, plain) = into.entry(*to).or_insert((0, true));
        *n += 1;
        *plain &= *ordinary && entries.contains_key(from);
    }
    let may: HashSet<N> = into
        .iter()
        .filter(|(to, (n, plain))| *plain && entries.get(to).is_some_and(|k| starts_early(k, *n)))
        .map(|(to, _)| *to)
        .collect();
    let settled = |to: &N| {
        !JOINS.contains(&entries[to].as_str())
            || edges
                .iter()
                .any(|(from, t, _)| t == to && !may.contains(from))
    };
    may.iter().copied().filter(settled).collect()
}

/// Make the edge into every [`EARLY`] kernel of the live, not yet instantiated template `graph` programmatic where it is
/// the kernel's one edge and comes from a kernel, and every edge into one of [`JOINS`] where all of them do and one of
/// the launches it joins starts behind ordinary edges ([`set_up_early`]). Returns the edges made. Any other kernel that
/// joins two paths, or one that follows a copy or a stream memory operation, starts after them as captured, and so does
/// every kernel of a build below sm_90, which has no such wait.
pub(crate) fn overlap(graph: sys::CUgraph) -> Result<usize, GpuError> {
    if !cfg!(bloomery_grid_wait) || !asked()? {
        return Ok(0);
    }
    let edges = edges(graph)?;
    let mut entries: HashMap<sys::CUgraphNode, String> = HashMap::new();
    for node in edges.iter().flat_map(|e| [e.from, e.to]) {
        if !entries.contains_key(&node)
            && let Some(name) = entry(node)?
        {
            entries.insert(node, name);
        }
    }
    let shape: Vec<_> = edges
        .iter()
        .map(|e| (e.from, e.to, !e.programmatic()))
        .collect();
    let early = set_up_early(&shape, &entries);
    let (mut from, mut to, mut was) = (Vec::new(), Vec::new(), Vec::new());
    for e in edges.iter().filter(|e| early.contains(&e.to)) {
        from.push(e.from);
        to.push(e.to);
        was.push(e.data);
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
    use super::{EARLY, Early, JOINS, LETS, MIXED, set_up_early, starts_early};
    use crate::graph::Graph;
    use crate::q8f32::{Bf16GemvMcolArgs, GemvOut};
    use crate::{DeviceBufferRaw, DeviceTensor, Gpu, GpuError};
    use cuda_core::{CudaStream, DeviceBuffer};
    use std::cell::RefCell;
    use std::collections::{HashMap, HashSet};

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
            assert!(starts_early(k, 1), "{k} waits for nothing");
        }
        for k in EARLY.iter().map(|e| e.entry) {
            assert!(starts_early(k, 1), "{k}");
            assert_eq!(starts_early(k, 2), JOINS.contains(&k), "{k}");
        }
        assert!(!starts_early("q8_1_quantize_sel", 1));
    }

    /// Which nodes of a graph are set up early, node 0 what starts it: an early entry behind its one edge from a kernel,
    /// a join behind several while one of the launches it joins, or the one alone, starts behind ordinary edges, and no
    /// kernel behind a copy (node 9, which launches nothing) or behind an edge that is programmatic already. Mutants: the
    /// `settled` filter of [`set_up_early`] taken out; its `entries.contains_key(from)`; its `*ordinary`.
    #[test]
    fn a_join_is_set_up_early_behind_a_launch_that_is_not() {
        const GATE_UP: &str = "iq4_xs_gate_up_q8";
        const SHARED: &str = "q8_0_w8a16";
        const JOIN: &str = "iq4_xs_down_join";
        let set = |names: &[&str], edges: &[(usize, usize, bool)]| {
            let entries: HashMap<usize, String> = names
                .iter()
                .enumerate()
                .map(|(i, n)| (i, (*n).to_owned()))
                .collect();
            set_up_early(edges, &entries)
        };
        let on = |to: &[usize]| to.iter().copied().collect::<HashSet<_>>();
        let fork = [(0, 1, true), (0, 2, true), (1, 3, true), (2, 3, true)];
        assert_eq!(set(&["q", GATE_UP, SHARED, JOIN], &fork), on(&[2, 3]));
        assert_eq!(set(&["q", SHARED, SHARED, JOIN], &fork), on(&[1, 2]));
        assert_eq!(set(&["q", GATE_UP, SHARED, SHARED], &fork), on(&[2]));
        let row = [(0, 1, true), (1, 2, true)];
        assert_eq!(set(&["q", GATE_UP, JOIN], &row), on(&[2]));
        assert_eq!(set(&["q", SHARED, JOIN], &row), on(&[1]));
        assert_eq!(set(&["q", SHARED, SHARED], &row), on(&[1, 2]));
        let copied = [(0, 1, true), (1, 2, true), (9, 2, true)];
        assert_eq!(set(&["q", GATE_UP, JOIN], &copied), on(&[]));
        assert_eq!(set(&["q", SHARED], &[(9, 1, true)]), on(&[]));
        assert_eq!(set(&["q", SHARED], &[(0, 1, false)]), on(&[]));
    }

    /// Every entry of the crate's PTX in the running binary, by its name, to the end of its body: the bundles' own, or in
    /// a binary packed with their cubins (`tools/oxart-pack.sh`) the PTX it keeps beside them.
    pub(crate) fn compiled() -> Vec<(String, String)> {
        use cuda_host::embedded::{ArtifactPayloadKind, artifact_bundles_from_current_exe};
        let exe = std::env::current_exe().expect("the test binary");
        let mut entries = Vec::new();
        for b in &artifact_bundles_from_current_exe().expect("the test binary's bundles") {
            let own = b.payload(ArtifactPayloadKind::Ptx).map(<[u8]>::to_vec);
            let text = own.or_else(|| crate::file_ptx(&exe, &b.name).expect("the packed PTX"));
            let text = String::from_utf8(text.unwrap_or_default()).expect("PTX is text");
            for part in text.split("\n.visible .entry ").skip(1) {
                let name = &part[..part.find('(').expect("an entry's signature")];
                let body = &part[..part.find("\n}").expect("an entry's end")];
                entries.push((name.to_owned(), body.to_owned()));
            }
        }
        let n = entries.len();
        assert!(
            n > 500,
            "{n} entries in the binary's PTX: nothing to hold the tables to"
        );
        entries
    }

    /// The place, among `body`'s lines, of every line a thread can reach before it has passed the entry's
    /// `griddepcontrol.wait`: by the branches, since the compiler lays blocks out in an order of its own and one that
    /// runs ahead of the wait may stand below it. A predicated wait is passed by neither side.
    pub(crate) fn ahead_of_wait(body: &str) -> Vec<usize> {
        let lines: Vec<&str> = body.lines().map(str::trim_start).collect();
        let label = |l: &str| {
            l.starts_with('$')
                .then(|| l.split(':').next().unwrap_or(l).to_owned())
        };
        let at: HashMap<String, usize> = (lines.iter().enumerate())
            .filter_map(|(i, l)| Some((label(l)?, i)))
            .collect();
        let named = |l: &str| -> Vec<String> {
            l.split(|c: char| !(c.is_ascii_alphanumeric() || "_$".contains(c)))
                .filter(|t| t.starts_with('$'))
                .map(str::to_owned)
                .collect()
        };
        let mut ahead = vec![false; lines.len()];
        let mut from = vec![0];
        while let Some(start) = from.pop() {
            for i in start..lines.len() {
                if ahead[i] {
                    break;
                }
                ahead[i] = true;
                let l = lines[i];
                let (always, op) = match l.strip_prefix('@') {
                    Some(l) => (
                        false,
                        l.split_once([' ', '\t']).map_or("", |l| l.1.trim_start()),
                    ),
                    None => (true, l),
                };
                if op.starts_with("bra") {
                    let to = named(op);
                    let to = to
                        .first()
                        .and_then(|t| at.get(t))
                        .expect("a branch's label");
                    from.push(*to);
                } else if op.starts_with("brx") {
                    // The table's own line lists the blocks.
                    let table = named(op);
                    let table = table
                        .first()
                        .and_then(|t| at.get(t))
                        .expect("a branch table");
                    let list = lines[*table..].iter().take_while(|l| !l.is_empty());
                    let end = list
                        .clone()
                        .position(|l| l.ends_with(';'))
                        .expect("its end");
                    let blocks = list.take(end + 1).flat_map(|l| named(l)).skip(1);
                    from.extend(blocks.map(|t| *at.get(&t).expect("a table's label")));
                }
                let ends = ["bra", "brx", "ret", "exit", "griddepcontrol.wait"];
                if always && ends.iter().any(|e| op.starts_with(e)) {
                    break;
                }
            }
        }
        (0..lines.len()).filter(|&i| ahead[i]).collect()
    }

    /// A block below the wait that a branch above it leads to is ahead of it, one that only the code behind the wait
    /// reaches is not, and a loop back is followed once. Mutants: the lines above the wait by the text's order (the
    /// block at `$L_far` is missed); a branch followed without the line behind it.
    #[test]
    fn what_runs_ahead_of_the_wait_is_found_by_its_branches() {
        let body = "\tld.a;\n\t@%p1 bra \t$L_far;\n\tbra.uni \t$L_wait;\n$L_back:\n\tld.b;\n\
                    $L_wait:                  // %bb1\n\tld.c;\n\tgriddepcontrol.wait;\n\tld.d;\n\t@%p2 bra $L_tail;\n\tret;\n\
                    $L_far:\n\tld.e;\n\t@%p3 bra $L_far;\n\tbra.uni $L_back;\n$L_tail:\n\tld.f;\n\tret;";
        let lines: Vec<&str> = body.lines().collect();
        let loads = |body: &str| -> String {
            let at = ahead_of_wait(body).into_iter();
            at.filter_map(|i| lines[i].trim_start().strip_prefix("ld."))
                .map(|l| l.trim_end_matches(';'))
                .collect()
        };
        assert_eq!(loads(body), "abce");
        assert_eq!(
            loads(&body.replace("@%p1 bra \t$L_far", "@%p1 bra \t$L_tail")),
            "acf"
        );
    }

    /// The tables and the compiled code agree both ways: every entry of the crate's PTX that waits is in [`EARLY`], and
    /// every one it names waits and lets its own dependents start; the entries that let theirs start without a wait
    /// are [`LETS`]'; below sm_90 nothing does either. Mutants: a name out of a table, and one put in whose kernel
    /// does not wait.
    #[test]
    fn the_early_entries_are_the_ones_that_wait() {
        let (mut waiting, mut letting) = (Vec::new(), Vec::new());
        for (name, body) in compiled() {
            let (waits, lets) = (
                body.contains("griddepcontrol.wait"),
                body.contains("griddepcontrol.launch_dependents"),
            );
            assert!(lets || !waits, "{name}: a wait without the trigger");
            if waits {
                waiting.push(name);
            } else if lets {
                letting.push(name);
            }
        }
        waiting.sort();
        letting.sort();
        if cfg!(bloomery_grid_wait) {
            let early: Vec<_> = EARLY.iter().map(|e| e.entry).collect();
            assert_eq!(waiting, early);
            assert_eq!(letting, LETS);
        } else {
            assert!(waiting.is_empty(), "{waiting:?}");
            assert!(letting.is_empty(), "{letting:?}");
        }
    }

    /// The bit in [`Load::of`] for one of the module's own arrays: a table, or where a refused vector view points.
    const TABLE: u64 = 1 << 63;

    /// A load from the card's memory in an entry's PTX.
    #[derive(Debug, PartialEq)]
    struct Load {
        /// What its address is made of: a bit for each slice, by its place among the signature's, or [`TABLE`].
        of: u64,
        /// Whether it is `ld.global.nc`, which no wait orders.
        nc: bool,
        /// Whether it stands behind the entry's first wait.
        waited: bool,
    }

    /// The loads of the entry `text`, from its name to the end of its body, in order. An address is followed back over
    /// the 64-bit registers to the parameters it comes from, over every assignment of each register.
    fn loads(text: &str) -> Vec<Load> {
        let (signature, body) = text.split_once("\n{").expect("an entry's body");
        let slices: Vec<&str> = signature
            .lines()
            .filter(|l| l.contains(" .ptr "))
            .map(|l| l.trim_end_matches(',').rsplit(' ').next().expect("a name"))
            .collect();
        assert!(slices.len() < 63, "a bit a slice");
        let names = |s: &str| -> Vec<String> {
            s.split(|c: char| !(c.is_ascii_alphanumeric() || "%_$".contains(c)))
                .filter(|t| t.starts_with(|c: char| !c.is_ascii_digit()))
                .map(str::to_owned)
                .collect()
        };
        // Per line: the register it writes with what that is made of, or the address it loads from.
        let (mut writes, mut reads) = (Vec::new(), Vec::new());
        let mut waited = vec![true; body.lines().count()];
        for i in ahead_of_wait(body) {
            waited[i] = false;
        }
        for (line, waited) in body.lines().zip(waited) {
            let mut l = line.trim_start();
            if l.starts_with('@') {
                l = l
                    .split_once([' ', '\t'])
                    .map_or("", |(_, l)| l.trim_start());
            }
            let (op, args) = l.split_once([' ', '\t']).unwrap_or((l, ""));
            let kind = |k: &str| op.starts_with(k);
            if kind("ld.global") {
                let at = args.find('[').expect("an address");
                let nc = op.split('.').any(|p| p == "nc");
                reads.push((names(&args[at..]), nc, waited));
            } else if kind("ld.param") {
                let regs = names(args);
                if let [to, from] = &regs[..]
                    && let Some(i) = slices.iter().position(|s| s == from)
                {
                    writes.push((to.clone(), Vec::new(), 1u64 << i));
                }
            } else if !(kind("ld.") || kind("st.") || kind("bra") || kind("setp") || kind("//")) {
                let mut regs = names(args).into_iter();
                if let Some(to) = regs.next().filter(|r| r.starts_with("%rd")) {
                    let (from, own): (Vec<_>, Vec<_>) = regs.partition(|r| r.starts_with('%'));
                    writes.push((to, from, if own.is_empty() { 0 } else { TABLE }));
                }
            }
        }
        let mut of: HashMap<&str, u64> = HashMap::new();
        let made = |of: &HashMap<&str, u64>, regs: &[String]| {
            let bits = regs.iter().map(|r| match of.get(r.as_str()) {
                Some(b) => *b,
                None if r.starts_with('%') => 0,
                None => TABLE,
            });
            bits.fold(0, |a, b| a | b)
        };
        loop {
            let mut more = false;
            for (to, from, own) in &writes {
                let bits = own | made(&of, from);
                let held = of.entry(to).or_insert(0);
                more |= *held | bits != *held;
                *held |= bits;
            }
            if !more {
                break;
            }
        }
        reads
            .iter()
            .map(|(regs, nc, waited)| Load {
                of: made(&of, regs),
                nc: *nc,
                waited: *waited,
            })
            .collect()
    }

    /// The bits of [`Load::of`] of the slices of a list.
    fn mask(slices: &[usize]) -> u64 {
        slices.iter().fold(0, |m, i| m | 1 << i)
    }

    /// How many loads of the early entry `e`, whose PTX is `text`, are made of a slice of each list and would be wrong
    /// for the written one ([`MIXED`]).
    fn mixed(e: &Early, text: &str) -> usize {
        let (settled, written) = (mask(e.settled), mask(e.written));
        let of_both = |l: &&Load| l.of & settled != 0 && l.of & written != 0;
        let loads = loads(text);
        let of_both = loads.iter().filter(of_both);
        of_both.filter(|l| l.nc || !l.waited).count()
    }

    /// What is wrong with the loads of the early entry `e`, whose PTX is `text`. Which slice a load made of one from each
    /// list reads is not known here ([`mixed`] counts them): the written one has a load of its own.
    fn faults(e: &Early, text: &str) -> Vec<String> {
        let (settled, written) = (mask(e.settled), mask(e.written));
        let loads = loads(text);
        let mut wrong = Vec::new();
        for (i, l) in loads.iter().enumerate() {
            let what = if l.of == 0 {
                "from an address that is followed to nothing"
            } else if l.of & !(settled | written | TABLE) != 0 {
                "of a slice the table does not name"
            } else if l.of & written == 0 || l.of & settled != 0 {
                continue;
            } else if l.nc {
                "of a written slice that no wait orders"
            } else if !l.waited {
                "of a written slice ahead of the wait"
            } else {
                continue;
            };
            wrong.push(format!("{}: load {i} is one {what}: {l:?}", e.entry));
        }
        for i in e.written {
            if !loads.iter().any(|l| l.of & !TABLE == 1 << i) {
                wrong.push(format!("{}: no load of slice {i}", e.entry));
            }
        }
        wrong
    }

    /// A small early entry over a weight and a written slice in the forms the compiler gives them, and what is found in
    /// it with one line another. Mutants: the fixpoint of [`loads`] run once (the loop's second address is then followed
    /// to nothing); `nc` false; `waited` true from the start.
    #[test]
    fn a_load_is_followed_to_its_slice() {
        const TEXT: &str = "tiny(
\t.param .u64 .ptr .align 4 tiny_param_0,
\t.param .u64 tiny_param_1,
\t.param .u64 .ptr .align 4 tiny_param_2,
\t.param .u64 tiny_param_3,
\t.param .u32 tiny_param_4
)
.reqntid 128, 1, 1
{
\t.reg .b64 \t%rd<10>;
\tld.param.b64 \t%rd1, [tiny_param_0];
\tld.param.b64 \t%rd2, [tiny_param_2];
\tld.param.b64 \t%rd7, [tiny_param_3];
\tgriddepcontrol.launch_dependents;
\t// %rd2 is written while this grid runs
\tcvta.to.global.u64 \t%rd3, %rd1;
$L__BB0_1:
\tadd.s64 \t%rd6, %rd5, 16;
\tld.global.nc.b128 \t%rq1, [%rd3+16];
@%p1 bra \t$L__BB0_2;
\tgriddepcontrol.wait;
$L__BB0_2:
\tcvta.to.global.u64 \t%rd4, %rd2;
\tmul.wide.u32 \t%rd8, %r1, 4;
\tadd.s64 \t%rd5, %rd4, %rd8;
\tld.global.v4.b32 \t{%r2, %r3, %r4, %r5}, [%rd5];
\tld.global.b32 \t%r6, [%rd6];
\tmov.b64 \t%rd9, __device_global_0;
\tld.global.nc.b32 \t%r7, [%rd9+4];
@!%p2 bra \t$L__BB0_1;
\tret;";
        const TINY: Early = super::early("tiny", &[0], &[1]);
        let load = |of, nc, waited| Load { of, nc, waited };
        assert_eq!(
            loads(TEXT),
            [
                load(1, true, false),
                load(2, false, true),
                load(2, false, true),
                load(TABLE, true, true),
            ]
        );
        let with = |a: &str, b: &str| {
            assert_eq!(TEXT.matches(a).count(), 1, "{a}");
            faults(&TINY, &TEXT.replace(a, b)).join("\n")
        };
        assert_eq!(with("tiny(", "tiny("), "");
        assert!(with("ld.global.b32 \t%r6", "ld.global.nc.b32 \t%r6").contains("no wait orders"));
        assert!(with("\tgriddepcontrol.wait;\n", "").contains("ahead of the wait"));
        assert!(with("%rd3, %rd1", "%rd3, %rd7").contains("followed to nothing"));
        assert_eq!(
            with(
                "mul.wide.u32 \t%rd8, %r1, 4",
                "mov.b64 \t%rd8, __device_global_1"
            ),
            ""
        );
        let swapped = Early {
            settled: &[0, 1],
            written: &[],
            ..TINY
        };
        assert!(
            faults(&swapped, TEXT).is_empty(),
            "a settled slice is read anywhere"
        );
        let short = Early {
            settled: &[],
            ..TINY
        };
        assert!(
            faults(&short, TEXT)
                .join("")
                .contains("the table does not name")
        );
        let unread = Early {
            settled: &[1],
            written: &[0],
            ..TINY
        };
        assert!(faults(&unread, &TEXT.replace(".nc", "")).len() == 1);
        // The second address by its distance from the weight's: both slices', and two loads of it.
        let both = TEXT.replace("mul.wide.u32 \t%rd8, %r1, 4", "sub.s64 \t%rd8, %rd3, %rd7");
        assert_eq!(loads(&both)[1], load(3, false, true));
        assert_eq!((mixed(&TINY, TEXT), mixed(&TINY, &both)), (0, 0));
        let nc = both.replace("ld.global.b32 \t%r6", "ld.global.nc.b32 \t%r6");
        assert_eq!(mixed(&TINY, &nc), 1);
        let ahead = both.replace("\tgriddepcontrol.wait;\n", "");
        assert_eq!(mixed(&TINY, &ahead), 2);
    }

    /// In the compiled early entries every load of a slice that a launch before may still write is one the wait orders,
    /// and stands behind it; a load that may be either list's and would be wrong for the written one is one [`MIXED`]
    /// counts. Mutants: a `still_written` out of any early entry (its loads turn `ld.global.nc`); the wait of `cols4`'s
    /// walk behind its first pass; a slice moved to the other list of [`EARLY`]; an entry out of [`MIXED`].
    #[test]
    fn the_early_entries_read_what_a_launch_writes_behind_their_wait() {
        if !cfg!(bloomery_grid_wait) {
            eprintln!("skip: no kernel of this build is set up early");
            return;
        }
        let (mut seen, mut wrong) = (HashSet::new(), Vec::new());
        for (name, text) in compiled() {
            let Some(e) = EARLY.iter().find(|e| e.entry == name) else {
                continue;
            };
            seen.insert(e.entry);
            wrong.extend(faults(e, &text));
            let (n, held) = (mixed(e, &text), MIXED.iter().find(|m| m.0 == name));
            let held = held.map_or(0, |m| m.1);
            if n != held {
                wrong.push(format!(
                    "{name}: {n} loads of either list's slice, {held} read in the PTX"
                ));
            }
        }
        assert_eq!(seen.len(), EARLY.len(), "early entries read");
        assert!(
            wrong.is_empty(),
            "{} loads:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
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
