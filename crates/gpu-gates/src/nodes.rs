//! The nodes of a captured graph by type, as the gates count and print them,
//! and a capture's nodes in stream order with the edges between them.

use crate::GateError;
use bloomery_gpu::{GpuError, NodeInfo};
use cuda_core::CudaStream;
use cuda_core::sys::{self, CUgraphNodeType};
use std::collections::HashMap;

/// The node types a gate prints by name, with the name: the driver's
/// `CU_GRAPH_NODE_TYPE_*`, lower case.
const NAMES: [(CUgraphNodeType, &str); 7] = [
    (
        sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL,
        "kernel",
    ),
    (
        sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY,
        "memcpy",
    ),
    (
        sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMSET,
        "memset",
    ),
    (sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST, "host"),
    (sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EMPTY, "empty"),
    (
        sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_WAIT_EVENT,
        "wait_event",
    ),
    (
        sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP,
        "batch_mem_op",
    ),
];

/// The name a gate prints for node type `kind`; `type<n>` for a type with
/// no name here.
pub fn kind_name(kind: CUgraphNodeType) -> String {
    NAMES
        .iter()
        .find(|k| k.0 == kind)
        .map_or_else(|| format!("type{kind}"), |k| k.1.to_string())
}

/// `nodes` counted by type: one count per entry of `kinds`, in its order,
/// and the nodes of every other type together.
pub fn count_kinds<const N: usize>(
    nodes: &[NodeInfo],
    kinds: [CUgraphNodeType; N],
) -> ([usize; N], usize) {
    let mut counts = [0usize; N];
    let mut other = 0;
    for n in nodes {
        match kinds.iter().position(|&k| k == n.kind) {
            Some(i) => counts[i] += 1,
            None => other += 1,
        }
    }
    (counts, other)
}

/// A captured step of `nodes` nodes (`graph`, as the driver lists them) held
/// to the program's count (`counts`: its launches, how many of them are
/// stream memory-operation batches and how many are copies): the `capture
/// graph_nodes=` line a gate prints, or the mismatch refused by name.
pub fn step_census(
    nodes: usize,
    counts: (usize, usize, usize),
    graph: &[NodeInfo],
) -> Result<String, GateError> {
    let (launches, memops, copies) = counts;
    let kernel = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL;
    let memop = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
    let memcpy = sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY;
    let ([k, b, c], other) = count_kinds(graph, [kernel, memop, memcpy]);
    if nodes != launches || b != memops || c != copies || k + b + c != nodes || other != 0 {
        return Err(format!(
            "the captured step is not the program's: {nodes} nodes ({k} kernel, {b} \
             batch_mem_op, {c} memcpy, {other} other) against {launches} launches, \
             {memops} of them batch_mem_op, {copies} memcpy"
        )
        .into());
    }
    Ok(format!(
        "capture graph_nodes={nodes} kernel={k} batch_mem_op={b} memcpy={c} other={other} \
         (the program counts {launches}, {memops} of them batch_mem_op, {copies} memcpy)"
    ))
}

/// One node of a captured template, as a gate reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepNode {
    /// A kernel launch and the entry its launch counts as ([`bloomery_gpu::KernelNode::family`]).
    Kernel(String),
    /// A stream memory-operation batch and its operation count.
    Memop(u32),
    /// Any other node, by [`kind_name`].
    Other(String),
}

/// A capture's nodes in the order they were enqueued, and its edges as
/// indices into that order.
#[derive(Debug)]
pub struct Captured {
    /// The nodes, in enqueue order.
    pub nodes: Vec<StepNode>,
    /// Per node, the nodes it depends on, ascending.
    pub deps: Vec<Vec<usize>>,
    /// Per node, the nodes that depend on it, ascending.
    pub dependents: Vec<Vec<usize>>,
}

impl Captured {
    /// The kernel name of node `i`, or `None` for another kind.
    #[must_use]
    pub fn kernel(&self, i: usize) -> Option<&str> {
        match self.nodes.get(i) {
            Some(StepNode::Kernel(k)) => Some(k.as_str()),
            _ => None,
        }
    }
}

fn drv(rc: sys::CUresult, what: &str) -> Result<(), GateError> {
    if rc == sys::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{what}: CUresult {rc}").into())
    }
}

/// Capture what `enqueue` records on `stream` (and on any stream it forks
/// into the capture) and read the template back, then destroy it without
/// instantiating it: `bloomery_gpu::capture_template` over the begin..end
/// (the device's capture lock lives there), then the walk.
///
/// The order is `cuGraphGetNodes`', which lists a captured template's nodes
/// in the order they were created, that is the host's enqueue order across
/// every stream of the capture. That is taken only when it is also a
/// topological order: an edge from a later node to an earlier one is refused
/// by name rather than read as stream order. When it holds, it is the order
/// Kahn's walk takes with ties broken by that index, and on a one-stream
/// capture (a chain) it is the chain's one order — the order a walk from the
/// root along each node's single successor reads.
pub fn capture_order(
    stream: &CudaStream,
    enqueue: impl FnOnce() -> Result<(), GpuError>,
) -> Result<Captured, GateError> {
    let graph = bloomery_gpu::capture_template(stream, |_| enqueue())?;
    let order = read_template(graph);
    if !graph.is_null() {
        // SAFETY: the non-null handle capture_template returned is a valid
        // template, destroyed exactly once here.
        unsafe { sys::cuGraphDestroy(graph) };
    }
    order
}

/// `graph`'s nodes in `cuGraphGetNodes` order and its edges; see
/// [`capture_order`].
fn read_template(graph: sys::CUgraph) -> Result<Captured, GateError> {
    let mut total = 0usize;
    // SAFETY: a null array asks only for the count.
    let rc = unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut total) };
    drv(rc, "cuGraphGetNodes")?;
    let mut handles: Vec<sys::CUgraphNode> = vec![std::ptr::null_mut(); total];
    let mut n = total;
    // SAFETY: the array holds `n` slots, the count just reported.
    let rc = unsafe { sys::cuGraphGetNodes(graph, handles.as_mut_ptr(), &mut n) };
    drv(rc, "cuGraphGetNodes")?;
    if n != total {
        return Err(format!("cuGraphGetNodes listed {n} of the {total} nodes it counted").into());
    }
    let index: HashMap<usize, usize> = handles
        .iter()
        .enumerate()
        .map(|(i, h)| (*h as usize, i))
        .collect();
    let mut nodes = Vec::with_capacity(total);
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (i, &node) in handles.iter().enumerate() {
        nodes.push(describe(node)?);
        let mut k = 0usize;
        // SAFETY: `node` is a node of the live template; null arrays ask
        // only for the count.
        let rc = unsafe {
            sys::cuGraphNodeGetDependentNodes_v2(
                node,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut k,
            )
        };
        drv(rc, "cuGraphNodeGetDependentNodes_v2")?;
        let mut next: Vec<sys::CUgraphNode> = vec![std::ptr::null_mut(); k];
        if k > 0 {
            // SAFETY: `k` slots, the count just reported; the edge data is
            // not asked for.
            let rc = unsafe {
                sys::cuGraphNodeGetDependentNodes_v2(
                    node,
                    next.as_mut_ptr(),
                    std::ptr::null_mut(),
                    &mut k,
                )
            };
            drv(rc, "cuGraphNodeGetDependentNodes_v2")?;
            next.truncate(k);
        }
        for h in next {
            let j = *index
                .get(&(h as usize))
                .ok_or_else(|| format!("node {i} has a dependent the template does not list"))?;
            if j <= i {
                return Err(format!(
                    "the edge from node {i} to node {j} runs backward in cuGraphGetNodes order: \
                     that order is not the enqueue order and the walk cannot name one"
                )
                .into());
            }
            dependents[i].push(j);
            deps[j].push(i);
        }
    }
    for v in dependents.iter_mut().chain(deps.iter_mut()) {
        v.sort_unstable();
    }
    Ok(Captured {
        nodes,
        deps,
        dependents,
    })
}

/// A node's kind, with its kernel's entry name or its batch's operation
/// count. The kind and the kernel's name come from [`bloomery_gpu::node_info`].
fn describe(node: sys::CUgraphNode) -> Result<StepNode, GateError> {
    // SAFETY: `node` is a node of the live template `read_template` walks.
    let info = unsafe { bloomery_gpu::node_info(node) }?;
    let kind = info.kind;
    if let Some(k) = info.kernel {
        Ok(StepNode::Kernel(k.family().to_string()))
    } else if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP {
        // SAFETY: all-zero is a valid value of this plain C struct (a
        // context, a count, a nullable array pointer, flags), which the call
        // then fills.
        let mut p: sys::CUDA_BATCH_MEM_OP_NODE_PARAMS = unsafe { std::mem::zeroed() };
        // SAFETY: `node` is a batch memory-operation node and `p` the struct
        // the call fills.
        let rc = unsafe { sys::cuGraphBatchMemOpNodeGetParams(node, &mut p) };
        drv(rc, "cuGraphBatchMemOpNodeGetParams")?;
        Ok(StepNode::Memop(p.count))
    } else {
        Ok(StepNode::Other(kind_name(kind)))
    }
}
