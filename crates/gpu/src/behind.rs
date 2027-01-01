//! Kernels that leave the card's slots to the path beside them: the node priorities of a captured graph.
//!
//! The card places pending blocks of one priority in launch order, so a grid of more blocks than the card holds keeps
//! every later launch waiting until its own last block is placed. On a fork ([`crate::graph::Branch`]) that is the other
//! path's next kernel: beside the routed experts' products, thousands of blocks each, a mixer's kernel of 24 blocks
//! starts only as the product ends, and where the mixer's path is the longer one the join waits for it. A pending block
//! of a greater priority is placed first, so such a product at the least priority still fills every slot the other path
//! leaves, and holds none of its launches back.

use std::collections::HashMap;
use std::sync::OnceLock;

use cuda_core::{CudaContext, sys};

use crate::GpuError;
use crate::graph::{KernelNode, cu, node_info, template_nodes};

const WHAT: &str = "behind";

/// The end of the names of the experts' one-row products ([`crate::iq_sel`], [`crate::quant_sel`]).
const PRODUCT: &str = "_gemv_sel";

/// The threads an SM holds, on every card this crate builds for.
const SM_THREADS: u64 = 2048;

/// `BLOOMERY_BEHIND`, read once a process where the first graph is captured: whether the experts' large products run
/// behind the path beside them.
fn asked() -> Result<bool, GpuError> {
    static ASKED: OnceLock<Result<bool, String>> = OnceLock::new();
    ASKED
        .get_or_init(|| bloomery_levers::behind().map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| GpuError::plan(WHAT, e))
}

/// Whether `k` is an experts' product of more threads than `held`, the most the card runs at once.
fn holds_the_card(k: &KernelNode, held: u64) -> bool {
    let of = |v: [u32; 3]| v.into_iter().map(u64::from).product::<u64>();
    k.name.ends_with(PRODUCT) && of(k.grid).saturating_mul(of(k.block)) > held
}

/// Whether each node has a kernel beside it, one of the nodes `kernels` marks that `edges` (`(before, after)`) order
/// neither before it nor after it; `None` for edges that make a cycle. A node that is no kernel, a host tier's wait on a
/// path of its own, takes none of the card's slots.
fn beside(kernels: &[bool], edges: &[(usize, usize)]) -> Option<Vec<bool>> {
    let n = kernels.len();
    let words = n.div_ceil(64);
    let mut after: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut waits = vec![0usize; n];
    for &(from, to) in edges {
        after[from].push(to);
        waits[to] += 1;
    }
    // Bit u of row v: node u runs before node v.
    let mut before = vec![0u64; n * words];
    let mut ready: Vec<usize> = (0..n).filter(|&v| waits[v] == 0).collect();
    let mut done = 0;
    while let Some(v) = ready.pop() {
        done += 1;
        for &to in &after[v] {
            for w in 0..words {
                before[to * words + w] |= before[v * words + w];
            }
            before[to * words + v / 64] |= 1 << (v % 64);
            waits[to] -= 1;
            if waits[to] == 0 {
                ready.push(to);
            }
        }
    }
    if done != n {
        return None;
    }
    // The kernels ordered against each node, itself among them: those before it, and those it is before.
    let mut ordered: Vec<usize> = kernels.iter().map(|&k| usize::from(k)).collect();
    for v in 0..n {
        for u in 0..n {
            if before[v * words + u / 64] >> (u % 64) & 1 == 1 {
                ordered[v] += usize::from(kernels[u]);
                ordered[u] += usize::from(kernels[v]);
            }
        }
    }
    let all = kernels.iter().filter(|&&k| k).count();
    Some(ordered.into_iter().map(|o| o < all).collect())
}

/// Give the least priority to every kernel of the live, not yet instantiated template `graph` that is an experts'
/// product larger than the card and has a kernel beside it. Returns the kernels whose priority that changed: with any, the
/// graph must be instantiated to keep its nodes' priorities. A device without stream priorities keeps the launch order.
pub(crate) fn behind(ctx: &CudaContext, graph: sys::CUgraph) -> Result<usize, GpuError> {
    if !asked()? {
        return Ok(0);
    }
    let range = ctx.stream_priority_range()?;
    if !range.is_supported() {
        return Ok(0);
    }
    let sms = crate::raw_device_attribute(
        ctx.cu_device(),
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
    )?;
    let held = u64::try_from(sms)
        .map_err(|_| GpuError::shape(WHAT, format!("a card of {sms} SMs")))?
        * SM_THREADS;
    let nodes = template_nodes(graph)?;
    let (mut large, mut kernels) = (Vec::new(), Vec::with_capacity(nodes.len()));
    for (i, &node) in nodes.iter().enumerate() {
        // SAFETY: a node of the live template, just listed.
        let info = unsafe { node_info(node)? };
        kernels.push(info.kernel.is_some());
        if info.kernel.is_some_and(|k| holds_the_card(&k, held)) {
            large.push(i);
        }
    }
    if large.is_empty() {
        return Ok(0);
    }
    let at: HashMap<sys::CUgraphNode, usize> =
        nodes.iter().enumerate().map(|(i, &h)| (h, i)).collect();
    let edges: Option<Vec<(usize, usize)>> = crate::overlap::edges(graph)?
        .iter()
        .map(|e| Some((*at.get(&e.from)?, *at.get(&e.to)?)))
        .collect();
    let forked = edges
        .and_then(|e| beside(&kernels, &e))
        .ok_or(GpuError::state(
            WHAT,
            "an acyclic template of its own nodes",
        ))?;
    large.retain(|&i| forked[i]);
    let least = range.least();
    let mut was = Vec::with_capacity(large.len());
    for &i in &large {
        let p = priority(nodes[i])?;
        if p != least {
            set_priority(nodes[i], least)?;
            was.push(p);
        }
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        eprintln!(
            "behind: the first graph with experts' products over {held} threads: {} of them beside another path in {} \
             nodes, {} set from priority {:?} to {least}",
            large.len(),
            nodes.len(),
            was.len(),
            was.first(),
        );
    });
    Ok(was.len())
}

/// The priority of the kernel node `node` of a live template: at first its capture stream's.
fn priority(node: sys::CUgraphNode) -> Result<i32, GpuError> {
    let mut value = sys::CUkernelNodeAttrValue { priority: 0 };
    // SAFETY: a kernel node of a live template and a live out-pointer; the driver writes the union's `priority`, the
    // member this attribute's id names, which is read back.
    unsafe {
        let rc = sys::cuGraphKernelNodeGetAttribute(
            node,
            sys::CUlaunchAttributeID_enum_CU_LAUNCH_ATTRIBUTE_PRIORITY,
            &mut value,
        );
        cu(rc, "cuGraphKernelNodeGetAttribute(PRIORITY)")?;
        Ok(value.priority)
    }
}

/// Set [`priority`].
fn set_priority(node: sys::CUgraphNode, to: i32) -> Result<(), GpuError> {
    let value = sys::CUkernelNodeAttrValue { priority: to };
    // SAFETY: a kernel node of a live template, and the union's member the attribute's id names.
    let rc = unsafe {
        sys::cuGraphKernelNodeSetAttribute(
            node,
            sys::CUlaunchAttributeID_enum_CU_LAUNCH_ATTRIBUTE_PRIORITY,
            &value,
        )
    };
    cu(rc, "cuGraphKernelNodeSetAttribute(PRIORITY)")
}

#[cfg(test)]
mod tests {
    use super::beside;

    /// A chain with one fork: the nodes of both its paths have a kernel beside them, the chain's own none. Where one path
    /// holds no kernel, the other's nodes have none beside them.
    ///
    /// Mutants: only the nodes before a node counted; a node's own bit left out; every node counted for a kernel.
    #[test]
    fn only_a_forks_paths_have_a_node_beside_them() {
        // 0 -> 1 -> { 2 -> 3, 4 } -> 5 -> 6.
        let fork = [(0, 1), (1, 2), (2, 3), (1, 4), (3, 5), (4, 5), (5, 6)];
        assert_eq!(
            beside(&[true; 7], &fork),
            Some(vec![false, false, true, true, true, false, false])
        );
        let waits = [true, true, true, true, false, true, true];
        assert_eq!(
            beside(&waits, &fork),
            Some(vec![false, false, false, false, true, false, false])
        );
        // Past one word of bits, handed over backwards.
        let chain: Vec<(usize, usize)> = (0..150).rev().map(|i| (i, i + 1)).collect();
        assert_eq!(beside(&[true; 151], &chain), Some(vec![false; 151]));
        assert_eq!(beside(&[true; 2], &[(0, 1), (1, 0)]), None, "a cycle");
    }
}
