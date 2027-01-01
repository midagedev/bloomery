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
//! The wait orders plain `ld.global` loads, and the `cp.async` copies issued behind it, which the memory model holds as
//! it does those. A slice the kernel only reads is compiled to `ld.global.nc`, outside that model, and the assembler
//! lifts those over the wait, so an early entry hands every slice a launch before it may write to
//! `cores::still_written`. [`EARLY`] says of each slice an entry reads which kind it is, and a second lib test traces
//! every load and every such copy of the compiled entries to its slice: one of a written slice that is `.nc`, or ahead
//! of the wait, is red. A third says when an edge may be made at all ([`set_up_early`]).
//!
//! That a settled slice is one is a fact of the graph, not of the kernel, so each capture reads it off its own launches:
//! a launch that may still run once an early one is set up, and writes what that one takes for settled, is an error that
//! names both ([`written_under`]).
//!
//! An entry that only waits, before its first load, is not worth the edge: with every entry of the engine so,
//! Qwen4's drafted round gained a little more and Mistral 5's lost more than that (`docs/perf-tried.md`).

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::ops::Range;
use std::ptr;
use std::sync::OnceLock;

use cuda_core::sys;

use crate::GpuError;
use crate::graph::{cu, node_info, slices};

const WHAT: &str = "overlap";

/// An entry launched behind a programmatic edge, with the slices it reads by their places among the ones of its signature.
struct Early {
    entry: &'static str,
    /// Weights, and in a join what a launch before the joined ones wrote ([`JOINS`]): nothing writes them from the
    /// moment the entry may start, so it may read them ahead of its wait.
    settled: &'static [usize],
    /// What a launch it waits for may write: handed to `cores::still_written` and read behind the wait.
    written: &'static [usize],
    /// Of the slices it reads, those it also writes; what it only writes is in no list.
    updates: &'static [usize],
}

const fn early(entry: &'static str, settled: &'static [usize], written: &'static [usize]) -> Early {
    Early {
        entry,
        settled,
        written,
        updates: &[],
    }
}

/// The entries that ask for weights and then wait: the ones launched behind a programmatic edge, by name.
const EARLY: &[Early] = &[
    early("bf16_gemv_mcol_vec", &[0], &[1]),
    early("dense_join_wide_2", &[0, 1], &[2]),
    early("dense_join_wide_4", &[0, 1, 2, 3], &[4]),
    Early {
        updates: &[10],
        ..early("gdn_conv_rows", &[1, 4, 5, 6, 10], &[0, 2, 3])
    },
    early("hc_ahead_down_bf16_4", &[0, 1, 2], &[3]),
    Early {
        updates: &[3],
        ..early("hc_ahead_norm_4", &[2], &[0, 1, 3])
    },
    early("hc_ahead_up_mix_bf16_4", &[0], &[1, 2, 3]),
    early("hc_narrow_down_4", &[0, 1, 2], &[3, 4]),
    Early {
        updates: &[3],
        ..early("hc_narrow_norm_ahead_4", &[2], &[0, 1, 3])
    },
    early("hc_narrow_up_mix_4", &[0, 1], &[2, 3, 4]),
    early("hc_narrow_up_mix_ahead_4", &[0, 1], &[2, 3, 4]),
    early("iq1_m_cols4", &[0], &[1, 3]),
    early("iq1_m_cols4_two", &[0], &[1, 3]),
    early("iq1_m_cols8", &[0], &[1, 3]),
    early("iq1_m_cols8_two", &[0], &[1, 3]),
    early("iq1_m_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq1_s_cols4", &[0], &[1, 3]),
    early("iq1_s_cols4_two", &[0], &[1, 3]),
    early("iq1_s_cols8", &[0], &[1, 3]),
    early("iq1_s_cols8_two", &[0], &[1, 3]),
    early("iq1_s_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq2_s_cols4", &[0], &[1, 3]),
    early("iq2_s_cols4_two", &[0], &[1, 3]),
    early("iq2_s_cols8", &[0], &[1, 3]),
    early("iq2_s_cols8_two", &[0], &[1, 3]),
    early("iq2_s_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq2_xs_cols4", &[0], &[1, 3]),
    early("iq2_xs_cols4_two", &[0], &[1, 3]),
    early("iq2_xs_cols8", &[0], &[1, 3]),
    early("iq2_xs_cols8_two", &[0], &[1, 3]),
    early("iq2_xs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq2_xxs_cols4", &[0], &[1, 3]),
    early("iq2_xxs_cols4_two", &[0], &[1, 3]),
    early("iq2_xxs_cols8", &[0], &[1, 3]),
    early("iq2_xxs_cols8_two", &[0], &[1, 3]),
    early("iq2_xxs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq3_s_cols4", &[0], &[1, 3]),
    early("iq3_s_cols4_two", &[0], &[1, 3]),
    early("iq3_s_cols8", &[0], &[1, 3]),
    early("iq3_s_cols8_two", &[0], &[1, 3]),
    early("iq3_s_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq3_xxs_cols4", &[0], &[1, 3]),
    early("iq3_xxs_cols4_two", &[0], &[1, 3]),
    early("iq3_xxs_cols8", &[0], &[1, 3]),
    early("iq3_xxs_cols8_two", &[0], &[1, 3]),
    early("iq3_xxs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("iq4_xs_cols4", &[0], &[1, 3]),
    early("iq4_xs_cols4_two", &[0], &[1, 3]),
    early("iq4_xs_cols8", &[0], &[1, 3]),
    early("iq4_xs_cols8_two", &[0], &[1, 3]),
    early("iq4_xs_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("q2_0_cols4", &[0], &[1, 3]),
    early("q2_0_cols4_two", &[0], &[1, 3]),
    early("q2_0_cols8", &[0], &[1, 3]),
    early("q2_0_cols8_two", &[0], &[1, 3]),
    early("q2_k_cols4", &[0], &[1, 3]),
    early("q2_k_cols4_two", &[0], &[1, 3]),
    early("q2_k_cols8", &[0], &[1, 3]),
    early("q2_k_cols8_two", &[0], &[1, 3]),
    early("q2_k_down_join", &[0, 3, 4], &[1, 2, 5]),
    early("q4_k_cols4", &[0], &[1, 2, 3]),
    early("q4_k_cols4_two", &[0], &[1, 2, 3]),
    early("q4_k_cols8", &[0], &[1, 2, 3]),
    early("q4_k_cols8_two", &[0], &[1, 2, 3]),
    early("q5_k_cols4", &[0], &[1, 2, 3]),
    early("q5_k_cols4_two", &[0], &[1, 2, 3]),
    early("q5_k_cols8", &[0], &[1, 2, 3]),
    early("q5_k_cols8_two", &[0], &[1, 2, 3]),
    early("q6_k_cols4", &[0], &[1, 3]),
    early("q6_k_cols4_two", &[0], &[1, 3]),
    early("q6_k_cols8", &[0], &[1, 3]),
    early("q6_k_cols8_two", &[0], &[1, 3]),
    early("q8_0_w8a16", &[0, 1], &[2]),
    early("qwen35moe_router_fused_512_bf16_mma", &[0], &[1]),
    early("qwen35moe_router_fused_bf16_mma", &[0], &[1]),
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

/// The entries that let their dependents start and wait for nothing themselves, with the slices they only read, by their
/// places among the ones of the signature: they read only what the launch before them wrote, or that names the weights they
/// ask for, and the early kernel behind each asks for its own while they run.
const LETS: &[(&str, &[usize])] = &[
    ("gdn_norm_gate_cols4", &[0, 1, 2]),
    ("iq1_m_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq1_s_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq2_s_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq2_xs_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq2_xxs_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq3_s_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq3_xxs_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("iq4_xs_gate_up_q8", &[0, 1, 2, 3, 4]),
    ("quantize_q8_1_cols4", &[0]),
];

/// The entries of the two tables that read a slice of 2-byte elements, its place 1 (a Q8_0 matrix's scales); every other
/// slice of theirs is of 4-byte ones.
const SCALES: &[&str] = &[
    "hc_narrow_down_4",
    "hc_narrow_up_mix_4",
    "hc_narrow_up_mix_ahead_4",
    "q8_0_w8a16",
];

/// The bytes of an element of slice `slice` of `entry`, one of the two tables'.
fn width(entry: &str, slice: usize) -> u64 {
    if slice == 1 && SCALES.contains(&entry) {
        2
    } else {
        4
    }
}

/// Whether `entry` may write its slice `slice`; `None` for one that lets no dependent start before it has ended.
fn writes(entry: &str, slice: usize) -> Option<bool> {
    let early = EARLY.iter().find(|e| e.entry == entry).map(|e| {
        e.updates.contains(&slice) || ![e.settled, e.written].iter().any(|l| l.contains(&slice))
    });
    let lets = |&(name, reads): &(&str, &[usize])| (name == entry).then(|| !reads.contains(&slice));
    early.or_else(|| LETS.iter().find_map(lets))
}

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

/// A kernel of a captured graph that lets its dependents start while it runs: its entry, one of the two tables', and the
/// bytes of each of its slices, in the signature's order.
struct Launch {
    entry: String,
    slices: Vec<Range<u64>>,
}

impl Launch {
    /// Whether `entry` lets its dependents start before it has ended, so that a launch of it is one of these.
    fn lets(entry: &str) -> bool {
        writes(entry, 0).is_some()
    }

    /// `entry` launched over the slices `taken`, each its address and its elements; `None` for an entry that has ended
    /// before anything behind it starts.
    fn of(entry: String, taken: &[(u64, u64)]) -> Option<Launch> {
        let bytes = |(i, &(at, n)): (usize, &(u64, u64))| at..at + n * width(&entry, i);
        let slices = taken.iter().enumerate().map(bytes).collect();
        Launch::lets(&entry).then_some(Launch { entry, slices })
    }
}

/// The launches that may still run as the card sets `at` up, one of the nodes `early`, where `into` holds each node's
/// sources. It sets `at` up once each of them has let its dependents start, and that one may have started the same way, so
/// they are followed back while `lets`; a source behind an ordinary edge, or one that lets no dependent start, has ended,
/// and with it all that led to it. `depth` is a node's longest way from a start: nothing under the lowest of the launches
/// found leads to one.
fn still_runs<N: Copy + Eq + Hash>(
    at: N,
    into: &HashMap<N, Vec<N>>,
    depth: &HashMap<N, usize>,
    early: &HashSet<N>,
    lets: impl Fn(N) -> bool,
) -> HashSet<N> {
    let sources = |n: N| into.get(&n).into_iter().flatten().copied();
    let (mut runs, mut ended, mut open) = (HashSet::new(), Vec::new(), vec![at]);
    while let Some(n) = open.pop() {
        for from in sources(n) {
            if !early.contains(&n) || !lets(from) {
                ended.push(from);
            } else if runs.insert(from) {
                open.push(from);
            }
        }
    }
    let Some(low) = runs.iter().map(|n| depth[n]).min() else {
        return runs;
    };
    let mut gone = HashSet::new();
    while let Some(n) = ended.pop() {
        if depth[&n] >= low && gone.insert(n) {
            ended.extend(sources(n));
        }
    }
    runs.retain(|n| !gone.contains(n));
    runs
}

/// Each node's sources by `edges` (from, to), and the longest way to it from a node with none.
fn sources_of<N: Copy + Eq + Hash>(
    edges: impl Iterator<Item = (N, N)>,
) -> (HashMap<N, Vec<N>>, HashMap<N, usize>) {
    let mut into: HashMap<N, Vec<N>> = HashMap::new();
    let mut out: HashMap<N, Vec<N>> = HashMap::new();
    for (from, to) in edges {
        into.entry(from).or_default();
        into.entry(to).or_default().push(from);
        out.entry(from).or_default().push(to);
    }
    let mut left: HashMap<N, usize> = into.iter().map(|(n, from)| (*n, from.len())).collect();
    let mut depth: HashMap<N, usize> = into.keys().map(|n| (*n, 0)).collect();
    let mut open: Vec<N> = left.iter().filter(|l| *l.1 == 0).map(|l| *l.0).collect();
    while let Some(n) = open.pop() {
        let next = depth[&n] + 1;
        for to in out.get(&n).into_iter().flatten() {
            depth.entry(*to).and_modify(|d| *d = next.max(*d));
            if let Some(l) = left.get_mut(to) {
                *l -= 1;
                if *l == 0 {
                    open.push(*to);
                }
            }
        }
    }
    (into, depth)
}

/// The settled slice of an early launch that one still running as the card sets it up may write, in a graph with `edges`
/// (from, to) whose nodes `early` are set up early and where `launches` are the kernels that let their dependents start;
/// `None` where there is none. Such a slice is read ahead of the wait, so the launch would take what is not written yet, in
/// some replays and not in others.
fn written_under<N: Copy + Eq + Hash>(
    edges: impl Iterator<Item = (N, N)>,
    early: &HashSet<N>,
    launches: &HashMap<N, Launch>,
) -> Option<String> {
    let (into, depth) = sources_of(edges);
    let lets = |n: N| launches.contains_key(&n);
    for at in early {
        let l = &launches[at];
        let of = |e: &&Early| e.entry == l.entry;
        let settled = EARLY.iter().find(of).map_or(&[][..], |e| e.settled);
        if let Some(i) = settled.iter().find(|i| **i >= l.slices.len()) {
            let n = l.slices.len();
            return Some(format!(
                "{} is launched over {n} slices, and reads its slice {i}",
                l.entry
            ));
        }
        for from in still_runs(*at, &into, &depth, early, lets) {
            let w = &launches[&from];
            for (j, to) in w.slices.iter().enumerate() {
                if writes(&w.entry, j) == Some(false) || to.is_empty() {
                    continue;
                }
                let read = |i: &&usize| {
                    let r = &l.slices[**i];
                    !r.is_empty() && r.start < to.end && to.start < r.end
                };
                if let Some(i) = settled.iter().find(read) {
                    return Some(format!(
                        "{} reads its slice {i} ahead of its wait, and {}, which may still run then, writes there \
                         (its slice {j})",
                        l.entry, w.entry
                    ));
                }
            }
        }
    }
    None
}

/// Make the edge into every [`EARLY`] kernel of the live, not yet instantiated template `graph` programmatic where it is
/// the kernel's one edge and comes from a kernel, and every edge into one of [`JOINS`] where all of them do and one of
/// the launches it joins starts behind ordinary edges ([`set_up_early`]). Returns the edges made. Any other kernel that
/// joins two paths, or one that follows a copy or a stream memory operation, starts after them as captured, and so does
/// every kernel of a build below sm_90, which has no such wait. A graph where one of them would read ahead of its wait what
/// a launch before it may still write is refused by name ([`written_under`]), its edges as they were.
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
    let mut launches = HashMap::new();
    for (node, entry) in entries {
        if Launch::lets(&entry) {
            // SAFETY: a kernel node of the live template: `entry` named what it launches.
            let taken = unsafe { slices(node)? };
            launches.extend(Launch::of(entry, &taken).map(|l| (node, l)));
        }
    }
    if let Some(what) = written_under(edges.iter().map(|e| (e.from, e.to)), &early, &launches) {
        return Err(GpuError::plan(WHAT, what));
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
    use super::{
        EARLY, Early, JOINS, LETS, Launch, set_up_early, starts_early, width, writes, written_under,
    };
    use crate::graph::{Graph, slices_in};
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

    /// The narrow Q8_0 product, the four pairs routers and, on a card with the dense MMA tile, the two fused ones over F32
    /// activations behind a slow launch ([`behind_a_slow_launch`]). Mutants: the wait of `w8a16_walk`, and of
    /// `gated_pairs_body`, moved behind its first products.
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
        let tiles = crate::dense_mma(gpu.context()).expect("the card's compute capability");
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
            let wb = RouterWeight::Bf16 { w: &wb };
            for (form, weight, fused) in [
                ("f32", RouterWeight::F32(&wf), false),
                ("bf16", wb, false),
                ("bf16 and f32 activations", wb, true),
            ] {
                if fused && !tiles {
                    continue;
                }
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
                    &|s, x| {
                        let (out, sink) = (&mut out.borrow_mut(), gpu.unlabelled_sink());
                        if fused {
                            kernels.enqueue_fused(s, weight, x, m, sink, out)
                        } else {
                            kernels.enqueue_pairs(s, weight, x, m, sink, out)
                        }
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

    /// A slice an early launch takes for settled and one that may still run as it is set up writes is found: the launch
    /// before it, one further back along launches that start early, one that updates a slice it reads. One that has ended
    /// by then is none: behind a launch that started behind an ordinary edge, or one that lets no dependent start; and so
    /// is a slice beside the written one, whose length is in its own elements. Mutants: `still_runs` left at the sources
    /// of `at`; its `gone` left empty; [`Launch::of`] of every entry, and of none; `updates` unread; [`width`] 4 for a
    /// scale; the overlap asked of the written slice's first byte alone, and of the read one's.
    #[test]
    fn a_settled_slice_that_a_running_launch_writes_is_found() {
        const Q8: &str = "quantize_q8_1_cols4";
        const SHARED: &str = "q8_0_w8a16";
        const ROUTER: &str = "qwen35moe_router_pairs";
        /// A slice as a launch takes it: its address and its elements.
        type Slice = (u64, u64);
        // A launch of `entry` over `n` slices far from each other and from every other launch's, but for `own`.
        let launch = |node: u64, entry: &str, n: u64, own: &[(usize, Slice)]| {
            let far = |i: u64| (0x10_0000 * (100 * (node + 1) + i + 1), 16);
            let mut taken: Vec<Slice> = (0..n).map(far).collect();
            for &(i, slice) in own {
                taken[i] = slice;
            }
            (node, Launch::of(entry.to_owned(), &taken))
        };
        let found = |edges: &[(u64, u64)], early: &[u64], launches: Vec<(u64, Option<Launch>)>| {
            let early = early.iter().copied().collect();
            let launches = launches.into_iter().filter_map(|(n, l)| Some((n, l?)));
            written_under(edges.iter().copied(), &early, &launches.collect())
        };
        // 64 words, 0x5000 up to 0x5100.
        let (row, w) = ([(0, 1)], (0x5000, 64));
        let beside = |written: Slice, codes: Slice| {
            let a = launch(0, Q8, 4, &[(3, written)]);
            let b = launch(1, SHARED, 4, &[(0, codes)]);
            found(&row, &[1], vec![a, b])
        };
        let what = beside(w, w).expect("the codes are written");
        assert!(what.contains("q8_0_w8a16 reads its slice 0"), "{what}");
        assert!(what.contains("quantize_q8_1_cols4"), "{what}");
        assert!(beside((0x4f04, 64), w).is_some(), "its first word");
        assert!(beside((0x50fc, 64), w).is_some(), "its last word");
        assert_eq!(beside((0x4f00, 64), w), None, "the word before it");
        assert_eq!(beside((0x5100, 64), w), None, "the word behind it");
        assert_eq!(beside((0x5010, 0), w), None, "nothing written");
        assert_eq!(beside(w, (0x5010, 0)), None, "nothing read");
        // The scales: 64 of 2 bytes, and what the launch before writes begins where they end.
        let scales = |from: u64| {
            let b = launch(1, SHARED, 4, &[(1, w)]);
            let a = launch(0, Q8, 4, &[(1, (from, 64))]);
            found(&row, &[1], vec![a, b])
        };
        assert_eq!((scales(0x5080), scales(0x507e).is_some()), (None, true));
        // What the launch before only reads, and one that ends before its dependents start.
        for (entry, slice) in [(Q8, 0), ("rms_norm", 3)] {
            let a = launch(0, entry, 4, &[(slice, w)]);
            let b = launch(1, SHARED, 4, &[(0, w)]);
            assert_eq!(found(&row, &[1], vec![a, b]), None, "{entry}");
        }
        // Two back: the router started early lets the product start while the quantizer runs, and no longer where it
        // started behind it, nor behind an entry that ends first.
        let chain = |between: &str, early: &[u64]| {
            let a = launch(0, Q8, 4, &[(1, w)]);
            let b = launch(1, between, 7, &[]);
            let c = launch(2, SHARED, 4, &[(0, w)]);
            found(&[(0, 1), (1, 2)], early, vec![a, b, c])
        };
        assert!(chain(ROUTER, &[1, 2]).is_some());
        assert_eq!(chain(ROUTER, &[2]), None);
        assert_eq!(chain("rms_norm", &[2]), None);
        // The router's places, which a join reads ahead of its wait: the gate·up it joins started once the router had
        // ended, though the shared product beside it started while it ran.
        let fork = [(0, 1), (0, 2), (1, 3), (2, 3)];
        let join = |early: &[u64]| {
            let a = launch(0, ROUTER, 7, &[(4, w)]);
            let b = launch(1, "iq4_xs_gate_up_q8", 7, &[]);
            let c = launch(2, SHARED, 4, &[]);
            let d = launch(3, "iq4_xs_down_join", 7, &[(4, w)]);
            found(&fork, early, vec![a, b, c, d])
        };
        assert_eq!(join(&[2, 3]), None);
        assert!(join(&[1, 2, 3]).is_some());
        // The conv's ring, which it reads settled and writes.
        let conv = |node| launch(node, "gdn_conv_rows", 11, &[(10, w)]);
        let what = found(&row, &[1], vec![conv(0), conv(1)]).expect("the ring is written");
        assert!(what.contains("its slice 10)"), "{what}");
        // A launch without a slice the table names.
        let short = vec![launch(0, Q8, 4, &[]), launch(1, "gdn_conv_rows", 10, &[])];
        let what = found(&row, &[1], short).expect("it has no slice 10");
        assert!(what.contains("over 10 slices"), "{what}");
    }

    /// A router captured behind a launch that writes its weight is refused by name, and the two apart are captured.
    /// Mutant: the call of [`written_under`] taken out of `overlap`.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_weight_the_launch_before_writes_is_refused() {
        use crate::arch::qwen3moe::router::gated::{RouterKernels, RouterOut, RouterWeight};
        use crate::route_softmax::RouterDims;
        use model::arch::models::shape::{MoeShape, rules};
        if !cfg!(bloomery_grid_wait) {
            eprintln!("skip: no kernel of this build waits");
            return;
        }
        let (rows, k, m) = (257, 2048, 8);
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let slow = Slow::new(stream);
        let kernels = RouterKernels::load(gpu.context()).expect("the routers");
        let dims = RouterDims::of(MoeShape {
            rule: rules::SOFTMAX_NORM_GATED,
            experts: 256,
            top_k: 8,
        })
        .expect("the dims");
        let mut out = RouterOut::with_tokens(stream, dims, m).expect("out");
        let x = DeviceBuffer::<f32>::zeroed(stream, k * m).expect("x");
        let zeros = || DeviceTensor::<f32>::zeroed(stream, rows, k).expect("a weight");
        let (mut w, mut beside) = (zeros(), zeros());
        for own in [true, false] {
            let got = Graph::capture(stream, |s| {
                let to = if own { &mut w } else { &mut beside };
                slow.launch(&gpu, s, to.buf_mut())?;
                let weight = RouterWeight::F32(&w);
                kernels.enqueue_pairs(s, weight, &x, m, gpu.unlabelled_sink(), &mut out)
            });
            match got {
                Ok(g) => assert!(!own && g.overlapped() == 1, "a written weight is captured"),
                Err(e) => {
                    let said = e.to_string();
                    assert!(own, "{said}");
                    assert!(
                        said.contains("qwen35moe_router_pairs reads its slice 0"),
                        "{said}"
                    );
                }
            }
        }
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

    /// The op of a line of PTX, its operands, and the predicate it runs under with whether that is negated.
    fn parted(line: &str) -> (&str, &str, Option<(&str, bool)>) {
        let line = line.trim_start();
        let (under, line) = match line.strip_prefix('@') {
            Some(l) => {
                let (p, l) = l.split_once([' ', '\t']).unwrap_or((l, ""));
                let not = p.strip_prefix('!');
                (Some((not.unwrap_or(p), not.is_some())), l.trim_start())
            }
            None => (None, line),
        };
        let (op, args) = line.split_once([' ', '\t']).unwrap_or((line, ""));
        (op.trim_end_matches(';'), args, under)
    }

    /// The names in a piece of PTX: registers (`%`), labels (`$`) and what the module declares.
    fn names(s: &str) -> impl Iterator<Item = &str> {
        s.split(|c: char| !(c.is_ascii_alphanumeric() || "%_$".contains(c)))
            .filter(|t| t.starts_with(|c: char| !c.is_ascii_digit()))
    }

    /// The space a load or a store names; one that names none is into any, the card's memory as well.
    fn space(op: &str) -> Option<&str> {
        let mut parts = op.split('.');
        parts.find(|p| ["global", "local", "shared", "param", "const"].contains(p))
    }

    /// Whether the operand `of` can be 0 ahead of a walk's first pass, by what `lines` make it of: a counter that starts at
    /// 0, the sum of two such, or a multiple of one (the compiler counts in bytes). `known` holds the registers asked
    /// for, one that is still being asked for as not.
    fn starts_at_zero<'a>(
        lines: &[&'a str],
        of: &'a str,
        known: &mut HashMap<&'a str, bool>,
    ) -> bool {
        if !of.starts_with('%') {
            return of == "0";
        }
        if let Some(held) = known.get(of) {
            return *held;
        }
        known.insert(of, false);
        let zero = lines.iter().any(|l| {
            let (op, args, _) = parted(l);
            let args = args.trim_end_matches(';').split(',').map(str::trim);
            let args: Vec<&str> = args.collect();
            let kind = |k: &str| op.starts_with(k);
            let mut zero = |of| starts_at_zero(lines, of, known);
            match args[..] {
                [to, a] if to == of && (kind("mov.") || kind("cvt.")) => zero(a),
                [to, a, b] if to == of && kind("add.") => zero(a) && zero(b),
                [to, a, _] if to == of && (kind("shl.") || kind("mul.")) => zero(a),
                _ => false,
            }
        });
        known.insert(of, zero);
        zero
    }

    /// The place, among `body`'s lines, of every line a thread can reach before it has passed the entry's
    /// `griddepcontrol.wait`, and whether a wait may still come after it: by the branches, since the compiler lays blocks
    /// out in an order of its own and one that runs ahead of the wait may stand below it. A line that no wait can follow
    /// is ahead of one only on a way with no pass of the walk at all.
    ///
    /// A walk waits in its first pass, `if counter == 0 { wait }`: such a branch around a wait alone, on a counter that
    /// starts at 0, is a wait on both its sides, for a later pass has the first behind it. That a lane idle in the first
    /// pass is idle in every later one is the kernel's own to keep, and not read here. Any other wait under a condition
    /// is one only where it runs.
    pub(crate) fn ahead_of_wait(body: &str) -> Vec<(usize, bool)> {
        let lines: Vec<&str> = body.lines().map(str::trim_start).collect();
        let at: HashMap<&str, usize> = (lines.iter().enumerate())
            .filter(|(_, l)| l.starts_with('$'))
            .map(|(i, l)| (l.split(':').next().unwrap_or(l), i))
            .collect();
        let blocks = |l: &str| -> Vec<usize> {
            let named = names(l).filter(|t| t.starts_with('$'));
            named.map(|t| *at.get(t).expect("a label")).collect()
        };
        // The first line at or after `i` that does something, over the branches that run always.
        let lands = |mut i: usize| -> usize {
            for _ in 0..lines.len() {
                let (op, args, under) = parted(lines.get(i).unwrap_or(&""));
                if op.starts_with("bra") && under.is_none() {
                    i = blocks(args)[0];
                } else if i < lines.len()
                    && (op.is_empty() || op.starts_with('$') || op.starts_with("//"))
                {
                    i += 1;
                } else {
                    break;
                }
            }
            i
        };
        // Whether the branch at `i` under `(p, not)` to line `to` skips a wait and nothing else, in every pass but the
        // first.
        let first_pass = |i: usize, (p, not): (&str, bool), to: usize| -> bool {
            let is_wait = |i: usize| {
                lines
                    .get(i)
                    .is_some_and(|l| l.starts_with("griddepcontrol.wait"))
            };
            let (there, here) = (lands(to), lands(i + 1));
            let taken = is_wait(there) && lands(there + 1) == here;
            if !(taken || is_wait(here) && lands(here + 1) == there) {
                return false;
            }
            let mut set = lines.iter().map(|l| parted(l)).filter(|(op, args, _)| {
                op.starts_with("setp.") && args.split(',').next().is_some_and(|t| t.trim() == p)
            });
            let (Some((op, args, None)), None) = (set.next(), set.next()) else {
                return false;
            };
            let of: Vec<&str> = args
                .trim_end_matches(';')
                .split(',')
                .map(str::trim)
                .collect();
            let equal = op.starts_with("setp.eq.");
            (equal || op.starts_with("setp.ne."))
                && (equal != not) == taken
                && matches!(of[..], [_, a, b] if [a, b].iter().all(|r| {
                    starts_at_zero(&lines, r, &mut HashMap::new())
                }))
        };
        // Where a thread goes from line `i`: the labels it branches to, and whether to the next line too.
        let nexts = |i: usize| -> (Vec<usize>, bool) {
            let (op, args, under) = parted(lines[i]);
            let to = if op.starts_with("brx") {
                // The table's own line lists the blocks.
                let table = blocks(args)[0];
                let end = lines[table..].iter().position(|l| l.ends_with(';'));
                let end = table + end.expect("the table's end");
                let listed = lines[table..=end].iter().flat_map(|l| blocks(l));
                listed.skip(1).collect()
            } else if op.starts_with("bra") {
                blocks(args)
            } else {
                Vec::new()
            };
            let ends = ["bra", "brx", "ret", "exit"];
            let on = under.is_some() || !ends.iter().any(|e| op.starts_with(e));
            (to, on && i + 1 < lines.len())
        };
        let mut ahead = vec![false; lines.len()];
        let mut from = vec![0];
        while let Some(start) = from.pop() {
            for i in start..lines.len() {
                if std::mem::replace(&mut ahead[i], true) {
                    break;
                }
                let (op, _, under) = parted(lines[i]);
                let (to, on) = nexts(i);
                if let ([to], Some(under)) = (&to[..], under)
                    && first_pass(i, under, *to)
                {
                    break;
                }
                from.extend(to);
                if !on || under.is_none() && op.starts_with("griddepcontrol.wait") {
                    break;
                }
            }
        }
        let mut followed = vec![false; lines.len()];
        loop {
            let mut more = false;
            for i in (0..lines.len()).rev() {
                let (to, on) = nexts(i);
                let waits = |i: usize| followed[i] || parted(lines[i]).0 == "griddepcontrol.wait";
                if !followed[i] && to.into_iter().chain(on.then_some(i + 1)).any(waits) {
                    (followed[i], more) = (true, true);
                }
            }
            if !more {
                break;
            }
        }
        let ahead = (0..lines.len()).filter(|&i| ahead[i]);
        ahead.map(|i| (i, followed[i])).collect()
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
            at.filter_map(|(i, _)| lines[i].trim_start().strip_prefix("ld."))
                .map(|l| l.trim_end_matches(';'))
                .collect()
        };
        let to_tail = body.replace("@%p1 bra \t$L_far", "@%p1 bra \t$L_tail");
        assert_eq!(
            (loads(body), loads(&to_tail)),
            ("abce".into(), "acf".into())
        );
        // `e`'s way to the wait is a branch back; behind `f` there is none.
        let waits = |body: &str| -> String {
            let at = ahead_of_wait(body).into_iter().filter(|(_, waits)| *waits);
            at.filter_map(|(i, _)| lines[i].trim_start().strip_prefix("ld."))
                .map(|l| l.trim_end_matches(';'))
                .collect()
        };
        assert_eq!((waits(body), waits(&to_tail)), ("abce".into(), "ac".into()));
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
            assert_eq!(letting, LETS.iter().map(|l| l.0).collect::<Vec<_>>());
        } else {
            assert!(waiting.is_empty(), "{waiting:?}");
            assert!(letting.is_empty(), "{letting:?}");
        }
    }

    /// What the tables say an entry writes is what it stores to, and a launch's slices stand where the capture looks for
    /// them, each of elements as wide as [`width`] says. Mutants: `updates` of the conv taken out; a written slice put in
    /// a [`LETS`] list; a name out of [`SCALES`](super::SCALES).
    #[test]
    fn the_tables_say_what_an_entry_writes() {
        let wrong: Vec<String> = compiled()
            .iter()
            .filter(|(name, _)| cfg!(bloomery_grid_wait) && writes(name, 0).is_some())
            .flat_map(|(name, body)| misnamed(name, body))
            .collect();
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The bit in [`Load::of`] for one of the module's own arrays: a table, or where a refused vector view points.
    const TABLE: u64 = 1 << 63;
    /// The bit in [`Load::of`] for 64 bits read from memory: where they point is not known.
    const READ: u64 = 1 << 62;

    /// A load from the card's memory in an entry's PTX.
    #[derive(Debug, PartialEq)]
    struct Load {
        /// What its address is made of: a bit for each slice, by its place among the signature's, or [`TABLE`].
        of: u64,
        /// Whether it is `ld.global.nc`, which no wait orders.
        nc: bool,
        /// Whether it is a volatile one: ordered as a plain one is, and how an entry reads back what it wrote itself.
        volatile: bool,
        /// Whether it stands behind the entry's first wait.
        waited: bool,
        /// Whether a wait may still come after it.
        waits: bool,
    }

    /// The loads of the entry `text` ([`traced`]).
    fn loads(text: &str) -> Vec<Load> {
        traced(text).0
    }

    /// The loads of the entry `text`, from its name to the end of its body, in order, a `cp.async` one of what it copies
    /// from, and what the address of each of its stores to the card's memory is made of ([`Load::of`]). An address is
    /// followed back over the 64-bit registers to the parameters it comes from: over the last assignment ahead of it in
    /// its own block, or over every one of a register that the block does not assign. (A refused vector view's pointer is
    /// copied from one slice's register into another's before the first is given its own.)
    fn traced(text: &str) -> (Vec<Load>, Vec<u64>) {
        let (signature, body) = text.split_once("\n{").expect("an entry's body");
        let slices: Vec<&str> = signature
            .lines()
            .filter(|l| l.contains(" .ptr "))
            .map(|l| l.trim_end_matches(',').rsplit(' ').next().expect("a name"))
            .collect();
        assert!(slices.len() < 62, "a bit a slice");
        // Per line: the register it writes with what that is made of, or the address it loads from.
        let (mut writes, mut reads, mut stores) = (Vec::new(), Vec::new(), Vec::new());
        let mut waited = vec![(true, false); body.lines().count()];
        for (i, waits) in ahead_of_wait(body) {
            waited[i] = (false, waits);
        }
        // The registers the block has assigned so far, each by the name of its last assignment.
        let mut last: HashMap<String, String> = HashMap::new();
        for (i, (line, waited)) in body.lines().zip(waited).enumerate() {
            let (op, args, under) = parted(line);
            if op.starts_with('$') {
                last.clear();
            }
            let held = |r: &str| last.get(r).map_or(r, String::as_str).to_owned();
            let kind = |k: &str| op.starts_with(k);
            let is = |k: &str| op.split('.').any(|p| p == k);
            if ["st.", "atom.", "red."].into_iter().any(kind)
                && matches!(space(op), None | Some("global"))
            {
                let at = args.split_once('[').expect("an address").1;
                let at = at.split(']').next().expect("its end");
                stores.push(names(at).map(held).collect::<Vec<_>>());
            }
            // The registers the line assigns, and what each is made of.
            let (to, from, own) = if kind("ld.") && !kind("ld.param") {
                let (to, at) = args.split_at(args.find('[').expect("an address"));
                if matches!(space(op), None | Some("global")) {
                    let regs: Vec<String> = names(at).map(held).collect();
                    reads.push((regs, is("nc"), is("volatile"), waited));
                }
                (if op.ends_with("64") { to } else { "" }, Vec::new(), READ)
            } else if kind("ld.param") {
                let (to, from) = args.split_once(',').expect("a parameter");
                let slice = slices.iter().position(|s| names(from).any(|n| n == *s));
                (to, Vec::new(), slice.map_or(0, |i| 1 << i))
            } else if kind("cp.async.") && is("global") {
                // `[to], [from], bytes`: it reads the card's memory and assigns no register.
                let (_, at) = args.split_once("],").expect("where it copies to");
                let at = at.split(']').next().expect("where from");
                let regs: Vec<String> = names(at).map(held).collect();
                reads.push((regs, false, false, waited));
                continue;
            } else if kind("st.") || kind("bra") || kind("setp") || kind("//") {
                continue;
            } else {
                let end = args.find('}').or(args.find(',')).unwrap_or(0);
                let (to, from) = args.split_at(end);
                let (from, own): (Vec<_>, Vec<_>) = names(from).partition(|r| r.starts_with('%'));
                let own = if own.is_empty() { 0 } else { TABLE };
                (to, from.into_iter().map(held).collect(), own)
            };
            for to in names(to).filter(|r| r.starts_with("%rd")) {
                let this = format!("{to}@{i}");
                writes.push((to.to_owned(), vec![this.clone()], 0));
                writes.push((this.clone(), from.clone(), own));
                // Under a predicate the register may keep what it held.
                match under {
                    None => last.insert(to.to_owned(), this),
                    Some(_) => last.remove(to),
                };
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
        let loads = reads
            .iter()
            .map(|(regs, nc, volatile, (waited, waits))| Load {
                of: made(&of, regs),
                nc: *nc,
                volatile: *volatile,
                waited: *waited,
                waits: *waits,
            })
            .collect();
        (loads, stores.iter().map(|regs| made(&of, regs)).collect())
    }

    /// What is wrong with the tables' word on the slices the entry `text` writes, and on where they stand in a launch.
    fn misnamed(name: &str, text: &str) -> Vec<String> {
        let (signature, _) = text.split_once("\n{").expect("an entry's body");
        let (mut params, mut slices) = (Vec::new(), Vec::new());
        for l in signature.lines().filter(|l| l.contains(".param ")) {
            let (i, l) = (params.len() as u64, l.trim_end_matches(','));
            let bytes = match l.rsplit_once('[') {
                Some((_, n)) => n.trim_end_matches(']').parse().expect("a record's bytes"),
                None if l.contains(".param .u64 ") => 8,
                None => 4,
            };
            if let Some((_, a)) = l.split_once(" .ptr .align ") {
                let a: u64 = (a.split(' ').next().expect("an alignment"))
                    .parse()
                    .expect("one");
                slices.push((i, a));
            }
            params.push((bytes, vec![i; bytes / 8]));
        }
        let mut wrong = Vec::new();
        let taken: Vec<u64> = slices_in(&params).into_iter().map(|s| s.0).collect();
        if taken != slices.iter().map(|s| s.0).collect::<Vec<_>>() {
            wrong.push(format!(
                "{name}: the slices {taken:?} of a launch, {slices:?} of the signature"
            ));
        }
        // A slice the entry may write has the alignment of a byte there, whatever its elements are.
        for (i, (_, a)) in slices.iter().enumerate() {
            if *a > 1 && *a != width(name, i) {
                wrong.push(format!("{name}: slice {i} is of {a}-byte elements"));
            }
        }
        for of in traced(text).1 {
            for i in (0..slices.len()).filter(|i| of >> i & 1 == 1) {
                if writes(name, i) != Some(true) {
                    wrong.push(format!(
                        "{name}: a store to slice {i}, which the table says it only reads"
                    ));
                }
            }
        }
        wrong
    }

    /// The bits of [`Load::of`] of the slices of a list.
    fn mask(slices: &[usize]) -> u64 {
        slices.iter().fold(0, |m, i| m | 1 << i)
    }

    /// What is wrong with the loads of the early entry `e`, whose PTX is `text`. A load whose address is made of a slice of
    /// each list is held to the written one's order.
    fn faults(e: &Early, text: &str) -> Vec<String> {
        let (settled, written) = (mask(e.settled), mask(e.written));
        let loads = loads(text);
        let mut wrong = Vec::new();
        for (i, l) in loads.iter().enumerate() {
            let what = if l.volatile && !l.waits {
                continue;
            } else if l.of == 0 || l.of & READ != 0 {
                "from an address that is followed to nothing"
            } else if l.of & !(settled | written | TABLE) != 0 {
                "of a slice the table does not name"
            } else if l.of & written == 0 {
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
        // What it writes, the launch before may still read; and what a function it calls does is not in this text. After
        // a walk of no pass, which no launch asks for, an entry stores its zeros and reads them back without a wait.
        let (_, body) = text.split_once("\n{").expect("an entry's body");
        let lines: Vec<&str> = body.lines().collect();
        for (i, waits) in ahead_of_wait(body) {
            let (op, ..) = parted(lines[i]);
            let writes = ["st.", "atom.", "red."].iter().any(|w| op.starts_with(w));
            if waits && writes && matches!(space(op), None | Some("global")) {
                wrong.push(format!(
                    "{}: a store ahead of the wait: {}",
                    e.entry, lines[i]
                ));
            }
        }
        for l in lines.iter().filter(|l| parted(l).0.starts_with("call")) {
            wrong.push(format!("{}: a call: {l}", e.entry));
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
    /// to nothing); `nc` false; `waited` true from the start; a first pass's branch taken for one on any counter, on either
    /// side, or for no wait; a sum taken for 0 by one of the two; a load in `ld.global` alone; [`READ`] taken as 0; the
    /// stores left unread, an atomic among them, or read on a way with no pass; a register followed over every assignment
    /// of it, or over the last one past a block's start or a predicate; a copy read by where it copies to, left unread, or
    /// taken for an assignment.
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
\tmov.b64 \t%rd10, 0;
$L__BB0_1:
\tadd.s64 \t%rd6, %rd5, 16;
\tld.global.nc.b128 \t%rq1, [%rd3+16];
\tsetp.ne.b64 \t%p1, %rd10, 0;
\t@%p1 bra \t$L__BB0_2;
\tgriddepcontrol.wait;
$L__BB0_2:
\tcvta.to.global.u64 \t%rd4, %rd2;
\tmul.wide.u32 \t%rd8, %r1, 4;
\tadd.s64 \t%rd5, %rd4, %rd8;
\tld.global.v4.b32 \t{%r2, %r3, %r4, %r5}, [%rd5];
\tld.global.b32 \t%r6, [%rd6];
\tmov.b64 \t%rd9, __device_global_0;
\tld.global.nc.b32 \t%r7, [%rd9+4];
\tadd.s64 \t%rd10, %rd10, 1;
\tst.global.b32 \t[%rd3], %r7;
@!%p2 bra \t$L__BB0_1;
\tret;";
        const TINY: Early = super::early("tiny", &[0], &[1]);
        let load = |of, nc, waited| Load {
            of,
            nc,
            volatile: false,
            waited,
            waits: !waited,
        };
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
        // A counter that starts elsewhere, a wait in every pass but the first, one behind the second, one under a
        // predicate, and a load on the branch's way around it.
        for (a, b) in [
            ("mov.b64 \t%rd10, 0", "mov.b64 \t%rd10, %rd7"),
            ("mov.b64 \t%rd10, 0", "mov.b64 \t%rd10, 1"),
            ("setp.ne.b64 \t%p1, %rd10, 0", "setp.eq.b64 \t%p1, %rd10, 0"),
            ("setp.ne.b64 \t%p1, %rd10, 0", "setp.ne.b64 \t%p1, %rd10, 1"),
            (
                "setp.ne.b64 \t%p1, %rd10, 0",
                "setp.ne.b64 \t%p1, %rd7, %rd3",
            ),
            ("$L__BB0_2:", "\tld.global.b32 \t%r9, [%rd2];\n$L__BB0_2:"),
            (
                "\t@%p1 bra \t$L__BB0_2;\n\tgriddepcontrol.wait;",
                "\t@%p3 griddepcontrol.wait;",
            ),
        ] {
            assert!(
                with(a, b).contains("of a written slice ahead of the wait"),
                "{b}"
            );
        }
        // A second loop's counter, in bytes from where the first one ended.
        let guard = "setp.ne.b64 \t%p1, %rd10, 0";
        for (step, against) in [
            ("mul.lo.s64 \t%rd11, %rd10, 544", "0"),
            ("add.s64 \t%rd11, %rd10, %rd12", "%rd10"),
        ] {
            let bytes = format!(
                "mov.b64 \t%rd12, %rd10;\n\t{step};\n\tsetp.ne.b64 \t%p1, %rd11, {against}"
            );
            assert_eq!(with(guard, &bytes), "", "{step}");
            assert!(
                with(
                    guard,
                    &bytes
                        .replace("%rd12, %rd10", "%rd12, 8")
                        .replace("%rd10, 544", "%rd12, 544")
                )
                .contains("ahead of the wait"),
                "{step}"
            );
        }
        // The other forms of a load, 64 bits of memory in an address, a store and a call.
        let plain = "ld.global.b32 \t%r6, [%rd6]";
        assert_eq!(with(plain, "ld.volatile.global.b32 \t%r6, [%rd6]"), "");
        let early = "ld.global.nc.b128 \t%rq1, [%rd3+16];";
        for op in ["ld.volatile.global.b32", "ld.global.b32", "ld.b32"] {
            let more = format!("{early}\n\t{op} \t%r8, [%rd2];");
            assert!(with(early, &more).contains("ahead of the wait"), "{op}");
        }
        // A copy into the block's memory: of the written slice behind the wait and ahead of it, and one to where a
        // register points that a load takes its address from next.
        let copy = "cp.async.cg.shared.global \t[%rd13], [%rd6], 16";
        assert_eq!(with(plain, copy), "");
        for from in ["%rd2", "%rd2+16"] {
            let more = format!("cp.async.cg.shared.global \t[%rd1], [{from}], 16;\n\t{early}");
            assert!(with(early, &more).contains("ahead of the wait"), "{from}");
        }
        let table = "mov.b64 \t%rd9, __device_global_0;";
        let onto = format!("{table}\n\tcp.async.cg.shared.global \t[%rd9], [%rd6], 16;");
        assert_eq!(with(table, &onto), "");
        let copied = TEXT
            .replace("ld.global.v4.b32 \t{%r2, %r3, %r4, %r5}, [%rd5]", copy)
            .replace(plain, copy);
        assert_eq!(faults(&TINY, &copied), [""; 0]);
        let spilled = with(
            "mul.wide.u32 \t%rd8, %r1, 4",
            "ld.local.b64 \t%rd8, [%SP+8]",
        );
        assert!(spilled.contains("followed to nothing"));
        let trigger = "\tgriddepcontrol.launch_dependents;";
        for op in [
            "st.global.b32 \t[%rd3], %r1",
            "st.relaxed.gpu.b32 [%rd3], %r1",
            "atom.global.add.u32 \t%r9, [%rd3], 1",
        ] {
            for at in [early, trigger] {
                let stored = with(at, &format!("{at}\n\t{op};"));
                assert!(stored.contains("a store ahead of the wait"), "{op}");
            }
        }
        let called = with("\tret;", "\tcall.uni (), helper, (param0);\n\tret;");
        assert!(called.contains("a call"));
        // A walk of no pass.
        let none = TEXT
            .replace("$L__BB0_1:", "\t@%p4 bra \t$L__BB0_3;\n$L__BB0_1:")
            .replace(
                "\tret;",
                "$L__BB0_3:\n\tst.global.b32 \t[%rd7], %r9;\n\tld.volatile.global.b32 \t%r9, [%rd7];\n\tret;",
            )
            .replace(trigger, &format!("{trigger}\n\tld.global.nc.b32 \t%r8, [%rd1];"));
        assert_eq!(faults(&TINY, &none), [""; 0]);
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
        // The second address by its distance from the weight's: both slices', and in the written one's order.
        let far = ("mul.wide.u32 \t%rd8, %r1, 4", "sub.s64 \t%rd8, %rd3, %rd7");
        let both = TEXT.replace(far.0, far.1);
        assert_eq!(loads(&both)[1], load(3, false, true));
        assert_eq!(with(far.0, far.1), "tiny: no load of slice 1");
        let nc = both.replace("ld.global.b32 \t%r6", "ld.global.nc.b32 \t%r6");
        assert!(faults(&TINY, &nc).join("").contains("no wait orders"));
        // A pointer copied out of a register that is given the written slice's behind the copy, and one that may hold it
        // already: over a block's start, or by an assignment under a predicate.
        let weight = "cvta.to.global.u64 \t%rd3, %rd1";
        let copied = |between: &str| {
            let to = "mov.b64 \t%rd12, %rd11;\n\t@%p5 bra \t$L__BB0_4;\n\tcvta.to.global.u64 \t%rd12, %rd1;\n$L__BB0_4:\n\t\
                      mov.b64 \t%rd11, %rd2;\n\tselp.b64 \t%rd3, 0, %rd12, %p6";
            with(
                weight,
                &format!("mov.b64 \t%rd11, __device_global_0;\n{between}\t{to}"),
            )
        };
        assert_eq!(copied(""), "");
        // One of a pair that a wide register is parted into.
        let parted = "\tmov.b64 \t%rd11, %rd2;\n\tmov.b128 \t{%rd13, %rd11}, %rq1;\n";
        assert_eq!(copied(parted), "");
        for between in ["$L__BB0_5:\n", "\t@%p7 mov.b64 \t%rd11, %rd2;\n"] {
            assert!(copied(between).contains("no wait orders"), "{between}");
        }
    }

    /// In the compiled early entries every load of a slice that a launch before may still write is one the wait orders,
    /// and stands behind it. Mutants: a `still_written` out of any early entry (its loads turn `ld.global.nc`); the wait
    /// of `cols4`'s walk behind its first pass; a slice moved to the other list of [`EARLY`].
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
