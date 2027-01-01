//! CUDA graph capture and replay over the driver bindings cuda-core re-exports
//! as `cuda_core::sys` (cutile-rs `cuda-bindings`, bindgen of `^cu.*` against
//! the toolkit headers, resolved through `dlopen("libcuda.so.1")` at first
//! call). cuda-core has `begin_capture`/`end_capture` on its stream but no
//! instantiate/launch wrapper at all — so this file is the
//! bloomery-side wrapper and the shape of the cutile-rs contribution
//! (`docs/upstream/nvlabs-ledger.md` #3).
//!
//! Why graphs at all: the reference engine's decode on this model is faster
//! with CUDA graphs on than with them disabled (docs/gpu-design.md §미정), so
//! replay is the common starting line, not an optimization to earn later.

use crate::GpuError;
use crate::room::elastic::no_pinned;
use cuda_core::{
    CudaContext, CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, DriverError, PinnedHostBuffer,
    sys,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Map a driver result to `GpuError::Driver`, tagged with the driver entry
/// point we called. `DriverError` carries the code and asks the driver for
/// its own string when it is printed.
pub(crate) fn cu(result: sys::CUresult, what: &'static str) -> Result<(), GpuError> {
    if result == sys::cudaError_enum_CUDA_SUCCESS {
        return Ok(());
    }
    Err(GpuError::Driver {
        op: Some(what),
        source: DriverError(result),
    })
}

/// A driver result as cuda-core's error: for [`CudaContext::record_err`] on a
/// drop path, where nothing can return it, and for a refusal of page-locked
/// memory, which names more than its call ([`no_pinned`]).
fn driver(result: sys::CUresult) -> Result<(), DriverError> {
    if result == sys::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(DriverError(result))
    }
}

/// A captured kernel sequence, instantiated for replay.
///
/// Replaying launches the recorded work with the recorded buffer addresses —
/// every buffer the captured closure touched must stay alive and in place for
/// as long as the graph is launched (decision 4: weights, KV and scratch are
/// allocated once at load, so this holds by construction in `GpuModel`).
pub struct Graph {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    nodes: usize,
    /// Kernels behind a programmatic edge ([`Graph::overlapped`]).
    overlapped: usize,
    /// The context the graph was captured in: held so it outlives the
    /// handles, and bound when they are destroyed, as cuda-core's owners do.
    ctx: Arc<CudaContext>,
}

// SAFETY: the handles are opaque driver objects valid across threads while the
// owning context lives, which `ctx` guarantees; nothing here has interior
// mutability.
unsafe impl Send for Graph {}

/// Begin a capture of everything `body` enqueues on `stream`, run the body,
/// and end the capture: the one place in the workspace
/// `cuStreamBeginCapture` is called, so the device's capture lock and this
/// thread's capture note — which keep a context-wide synchronize out of
/// the capture ([`crate::capsync`]) — live here, over the whole
/// begin..end. Returns the raw template for the caller to instantiate
/// ([`Graph::capture`]) or read (`gpu-gates`' node walk) and destroy.
///
/// `stream` must be a real stream (`CudaContext::new_stream`): the driver
/// refuses capture on the legacy null stream, which is what
/// `default_stream()` hands out, so that case is rejected here with a
/// readable error instead of `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`. The
/// body must not allocate, free or synchronize (no `DeviceBuffer::zeroed`
/// / `from_host` / `to_host_vec`, no drops of device buffers) — those are
/// not capturable and abort the capture. A body that returns `Err` or
/// panics still ends the capture and frees the partial template: the
/// stream is capturable again afterwards.
pub fn capture_template<F>(stream: &CudaStream, body: F) -> Result<sys::CUgraph, GpuError>
where
    F: FnOnce(&CudaStream) -> Result<(), GpuError>,
{
    let hs = stream.cu_stream();
    if hs.is_null() {
        return Err(GpuError::state(
            "capture_template",
            "refused on the legacy default (null) stream; capture needs \
             CudaContext::new_stream()",
        ));
    }
    crate::capsync::capture_hold(stream.context().ordinal(), move || {
        // SAFETY: hs is a live stream of the current context and not capturing
        // (a nested capture fails here with the driver's own error).
        let begun = unsafe {
            sys::cuStreamBeginCapture_v2(
                hs,
                sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        cu(begun, "cuStreamBeginCapture_v2")?;
        // The body may fail or unwind; either way the stream must leave
        // capture mode and the half-recorded template must not leak, or every
        // later capture on this stream fails.
        let body_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(stream)));
        let mut graph: sys::CUgraph = ptr::null_mut();
        // SAFETY: the stream is capturing (begun above); end_capture leaves
        // the stream un-captured on every path.
        let ended = cu(
            unsafe { sys::cuStreamEndCapture(hs, &mut graph) },
            "cuStreamEndCapture",
        );
        let discard = |graph: sys::CUgraph| {
            if !graph.is_null() {
                // SAFETY: a non-null handle from end_capture is a valid
                // template, destroyed exactly once here.
                unsafe { sys::cuGraphDestroy(graph) };
            }
        };
        match body_result {
            Err(payload) => {
                discard(graph);
                std::panic::resume_unwind(payload);
            }
            Ok(Err(e)) => {
                discard(graph);
                return Err(e);
            }
            Ok(Ok(())) => {}
        }
        ended?;
        Ok(graph)
    })
}

impl Graph {
    /// Capture everything `body` enqueues on `stream` into a graph and
    /// instantiate it: [`capture_template`] over the begin..end, the edges
    /// that let a kernel start early ([`crate::overlap`]), then the node
    /// count, the instantiation and the once-for-all upload. See
    /// [`capture_template`] for what the body may not do.
    pub(crate) fn capture<F>(stream: &CudaStream, body: F) -> Result<Graph, GpuError>
    where
        F: FnOnce(&CudaStream) -> Result<(), GpuError>,
    {
        // An integrated device's step runs work behind its chain ([`Branch::behind`]), so its replay
        // keeps each node's own priority, as every replay does whose graph holds a kernel set behind
        // the path beside it ([`crate::behind`]); any other takes the launch stream's, the plain
        // instantiation.
        let ctx = stream.context();
        let own = crate::row_prefetch(ctx)?;
        let graph = capture_template(stream, body)?;
        let set = crate::overlap::overlap(graph)
            .and_then(|early| Ok((early, crate::behind::behind(ctx, graph)?)));
        let (overlapped, behind) = match set {
            Ok(n) => n,
            Err(e) => {
                // SAFETY: graph is a valid handle returned by end_capture.
                unsafe { sys::cuGraphDestroy(graph) };
                return Err(e);
            }
        };

        let mut nodes = 0usize;
        // SAFETY: a null node array asks only for the count.
        let rc = unsafe { sys::cuGraphGetNodes(graph, ptr::null_mut(), &mut nodes) };
        if let Err(e) = cu(rc, "cuGraphGetNodes") {
            // SAFETY: graph is a valid handle returned by end_capture.
            unsafe { sys::cuGraphDestroy(graph) };
            return Err(e);
        }

        let flags = if own || behind > 0 {
            sys::CUgraphInstantiate_flags_enum_CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
        } else {
            0
        };
        let mut exec: sys::CUgraphExec = ptr::null_mut();
        // SAFETY: graph is valid; the flags are 0 or one of cuda.h's own. cuda.h
        // 12+ maps `cuGraphInstantiate` to this 3-argument entry point, which
        // is the one the bindings expose.
        let rc = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, u64::from(flags)) };
        if let Err(e) = cu(rc, "cuGraphInstantiateWithFlags") {
            // SAFETY: graph is still the valid handle end_capture returned;
            // the failed instantiation left it untouched.
            unsafe { sys::cuGraphDestroy(graph) };
            return Err(e);
        }
        // From here the handles are owned: a failed upload drops them.
        let captured = Graph {
            graph,
            exec,
            nodes,
            overlapped,
            ctx: Arc::clone(stream.context()),
        };
        // The upload the first launch of an exec would otherwise do inside
        // its own call, done once here on the stream the replays use.
        // SAFETY: exec is the live instantiation above; the stream is the
        // live one it was captured on.
        let rc = unsafe { sys::cuGraphUpload(captured.exec, stream.cu_stream()) };
        cu(rc, "cuGraphUpload")?;
        Ok(captured)
    }

    /// Enqueue one replay on `stream`. Asynchronous; the caller synchronizes.
    pub fn launch(&self, stream: &CudaStream) -> Result<(), GpuError> {
        // SAFETY: exec is a live instantiated graph; the stream belongs to the
        // same context.
        unsafe { launch_exec(self.exec, stream.cu_stream()) }
    }

    /// The instantiated graph, for a launch issued on another thread ([`crate::model::launcher`]).
    pub(crate) fn exec(&self) -> sys::CUgraphExec {
        self.exec
    }

    /// Number of nodes the capture recorded — kernel launches plus any memset
    /// or copy nodes. This is the "launch count" column of the first lease
    /// measurement (docs/gpu-design.md §런치 수).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Kernels of the capture that the card sets up while the one before them runs ([`crate::overlap`]).
    #[must_use]
    pub fn overlapped(&self) -> usize {
        self.overlapped
    }

    /// Every node the capture recorded, in the order `cuGraphGetNodes`
    /// returns them: what an enqueue with more than one graph form (a host
    /// function with a sync mode, a stream memory operation) became, and for
    /// a kernel node the entry it launches and its geometry.
    pub fn nodes(&self) -> Result<Vec<NodeInfo>, GpuError> {
        self.handles()?
            .into_iter()
            // SAFETY: every handle is a node of this template, which lives
            // as long as `self`.
            .map(|node| unsafe { node_info(node) })
            .collect()
    }

    /// The most nodes on one dependency path of the template: the node count
    /// of a capture on one stream, less what each fork's shorter side
    /// ([`Branch`]) runs beside its longer one.
    pub fn span(&self) -> Result<usize, GpuError> {
        self.waits()?
            .longest()
            .ok_or(GpuError::state("Graph::span", "an acyclic template"))
    }

    /// Which of [`Graph::nodes`] wait for which: a fork as the capture
    /// recorded it, read off the template's edges and not off a run.
    pub fn waits(&self) -> Result<Waits, GpuError> {
        let handles = self.handles()?;
        let index: std::collections::HashMap<sys::CUgraphNode, usize> =
            handles.iter().enumerate().map(|(i, &h)| (h, i)).collect();
        let at = |h: &sys::CUgraphNode| {
            index.get(h).copied().ok_or(GpuError::state(
                "Graph::waits",
                "an edge between the template's nodes",
            ))
        };
        let mut from: Vec<Vec<usize>> = vec![Vec::new(); handles.len()];
        for e in &crate::overlap::edges(self.graph)? {
            from[at(&e.to)?].push(at(&e.from)?);
        }
        Ok(Waits { from })
    }

    /// The template's node handles, in the order `cuGraphGetNodes` returns them.
    fn handles(&self) -> Result<Vec<sys::CUgraphNode>, GpuError> {
        template_nodes(self.graph)
    }
}

/// Which nodes of a template wait for which, each node by its place in
/// [`Graph::nodes`]. The edge that lets a kernel be set up early
/// ([`crate::overlap`]) counts as any other: the kernel reads behind it once
/// the node before has ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Waits {
    /// The nodes each node has an edge from.
    from: Vec<Vec<usize>>,
}

impl Waits {
    /// Whether node `then` runs behind node `first` in every replay: a path of
    /// edges leads from `first` to it.
    #[must_use]
    pub fn orders(&self, first: usize, then: usize) -> bool {
        first != then && self.before(then).get(first).is_some_and(|&b| b)
    }

    /// Nodes that neither wait for `node` nor are waited for by it: 0 on a
    /// chain, and on a fork's side the nodes of the other one.
    #[must_use]
    pub fn beside(&self, node: usize) -> usize {
        let before = self.before(node);
        (0..self.from.len())
            .filter(|&n| n != node && !before[n] && !self.orders(node, n))
            .count()
    }

    /// Of every node, whether a path of edges leads from it to `node`.
    fn before(&self, node: usize) -> Vec<bool> {
        let mut seen = vec![false; self.from.len()];
        let mut open = vec![node];
        while let Some(n) = open.pop() {
            for &f in self.from.get(n).into_iter().flatten() {
                if !std::mem::replace(&mut seen[f], true) {
                    open.push(f);
                }
            }
        }
        seen
    }

    /// The most nodes on one path of edges; `None` when the edges close a
    /// ring.
    fn longest(&self) -> Option<usize> {
        let n = self.from.len();
        let mut after: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (t, from) in self.from.iter().enumerate() {
            for &f in from {
                after[f].push(t);
            }
        }
        // Longest path by topological order: a node's depth is one more than
        // its deepest dependency's.
        let mut waits: Vec<usize> = self.from.iter().map(Vec::len).collect();
        let mut depth = vec![1usize; n];
        let mut ready: Vec<usize> = (0..n).filter(|&i| waits[i] == 0).collect();
        let mut done = 0usize;
        while let Some(v) = ready.pop() {
            done += 1;
            for &w in &after[v] {
                depth[w] = depth[w].max(depth[v] + 1);
                waits[w] -= 1;
                if waits[w] == 0 {
                    ready.push(w);
                }
            }
        }
        (done == n).then(|| depth.into_iter().max().unwrap_or(0))
    }
}

/// The node handles of the live template `graph`, in the order `cuGraphGetNodes` returns them.
pub(crate) fn template_nodes(graph: sys::CUgraph) -> Result<Vec<sys::CUgraphNode>, GpuError> {
    let mut n = 0usize;
    // SAFETY: a null node array asks only for the count.
    let rc = unsafe { sys::cuGraphGetNodes(graph, ptr::null_mut(), &mut n) };
    cu(rc, "cuGraphGetNodes")?;
    let mut handles: Vec<sys::CUgraphNode> = vec![ptr::null_mut(); n];
    // SAFETY: the array holds the `n` slots the driver just reported; it writes at most `n` handles.
    let rc = unsafe { sys::cuGraphGetNodes(graph, handles.as_mut_ptr(), &mut n) };
    cu(rc, "cuGraphGetNodes")?;
    handles.truncate(n);
    Ok(handles)
}

/// What the driver reports of `node`: its type, a host node's sync mode, and
/// a kernel node's entry name, geometry and parameters' pointer-sized words.
/// The one reader of these facts: [`Graph::nodes`] and the gates' template
/// walk both call it.
///
/// # Safety
///
/// `node` is a node of a live graph template.
pub unsafe fn node_info(node: sys::CUgraphNode) -> Result<NodeInfo, GpuError> {
    let mut kind: sys::CUgraphNodeType = 0;
    // SAFETY: `node` is a node of a live template (the caller's contract).
    let rc = unsafe { sys::cuGraphNodeGetType(node, &mut kind) };
    cu(rc, "cuGraphNodeGetType")?;
    let host_sync = if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST {
        // SAFETY: all-zero is a valid value of this plain C struct
        // (integers, pointers, a nullable function pointer), which the
        // driver then fills for `node`.
        let mut params: sys::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        // SAFETY: `node` is a live host node and `params` is a writable
        // struct of the type the call fills.
        let rc = unsafe { sys::cuGraphNodeGetParams(node, &mut params) };
        cu(rc, "cuGraphNodeGetParams")?;
        // SAFETY: for a host node the driver fills the `host` member of the
        // union.
        Some(unsafe { params.__bindgen_anon_1.host.syncMode })
    } else {
        None
    };
    let kernel = if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL {
        // SAFETY: `node` is a live kernel node (the caller's contract and
        // the type just read).
        Some(unsafe { kernel_node(node) }?)
    } else {
        None
    };
    Ok(NodeInfo {
        kind,
        host_sync,
        kernel,
    })
}

/// A kernel node's entry name and geometry. A node whose function the driver
/// cannot name, or names in bytes that are not UTF-8, is an error by name,
/// never an empty or lossy name.
///
/// # Safety
///
/// `node` is a kernel node of a live graph template.
unsafe fn kernel_node(node: sys::CUgraphNode) -> Result<KernelNode, GpuError> {
    const WHAT: &str = "Graph::nodes";
    // SAFETY: a kernel node of a live template (the caller's contract).
    let p = unsafe { kernel_params(node)? };
    let mut name: *const std::ffi::c_char = ptr::null();
    if p.func.is_null() {
        if p.kern.is_null() {
            return Err(GpuError::state(WHAT, "a kernel node with no function"));
        }
        // SAFETY: the node launches the library kernel `p.kern`, a live
        // handle; `name` is a local the call writes.
        let rc = unsafe { sys::cuKernelGetName(&mut name, p.kern) };
        cu(rc, "cuKernelGetName")?;
    } else {
        // SAFETY: the node launches the module function `p.func`, a live
        // handle; `name` is a local the call writes.
        let rc = unsafe { sys::cuFuncGetName(&mut name, p.func) };
        cu(rc, "cuFuncGetName")?;
    }
    if name.is_null() {
        return Err(GpuError::state(
            WHAT,
            "a kernel node whose function has no name",
        ));
    }
    // SAFETY: the driver hands back a NUL-terminated name it owns for the
    // function's lifetime; it is copied out at once.
    let name = unsafe { std::ffi::CStr::from_ptr(name) }
        .to_str()
        .map_err(|_| GpuError::state(WHAT, "a kernel entry name that is not UTF-8"))?
        .to_owned();
    Ok(KernelNode {
        name,
        grid: [p.gridDimX, p.gridDimY, p.gridDimZ],
        block: [p.blockDimX, p.blockDimY, p.blockDimZ],
        words: param_words(&p)?,
    })
}

/// The launch of a kernel node as the driver holds it.
///
/// # Safety
///
/// `node` is a kernel node of a live graph template.
unsafe fn kernel_params(node: sys::CUgraphNode) -> Result<sys::CUDA_KERNEL_NODE_PARAMS, GpuError> {
    // SAFETY: all-zero is a valid value of this plain C struct (integers and
    // nullable pointers), which the call then fills.
    let mut p: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
    // SAFETY: `node` is a live kernel node and `p` the struct the call fills.
    let rc = unsafe { sys::cuGraphKernelNodeGetParams_v2(node, &mut p) };
    cu(rc, "cuGraphKernelNodeGetParams_v2")?;
    Ok(p)
}

/// The slices a kernel node's launch hands its entry, in the signature's
/// order ([`slices_in`]).
///
/// # Safety
///
/// `node` is a kernel node of a live graph template.
pub(crate) unsafe fn slices(node: sys::CUgraphNode) -> Result<Vec<(u64, u64)>, GpuError> {
    // SAFETY: the caller's contract.
    let p = unsafe { kernel_params(node)? };
    Ok(slices_in(&params(&p)?))
}

/// The slices among `params`, each as its address and its elements: the entry
/// takes one as two parameters of 8 bytes, and no scalar of it is as wide. A
/// record by value (a fault sink) is wider and is none.
pub(crate) fn slices_in(params: &[Param]) -> Vec<(u64, u64)> {
    let mut wide = params.iter().map(|(bytes, words)| match words[..] {
        [w] if *bytes == 8 => Some(w),
        _ => None,
    });
    let mut slices = Vec::new();
    while let Some(at) = wide.next() {
        if let Some(at) = at
            && let Some(Some(n)) = wide.next()
        {
            slices.push((at, n));
        }
    }
    slices
}

/// The most parameters a kernel node's function is read to have, far past
/// any entry this engine launches: past it the node is refused by name, as a
/// function whose parameter list the driver never ends.
const MOST_PARAMS: usize = 1024;
/// The most bytes one kernel parameter is read to hold: the parameter space
/// of a launch.
const WIDEST_PARAM: usize = 4096;

/// The pointer-sized words of kernel node `p`'s parameters ([`params`]), once
/// each and ascending. Where a launch's device and mapped host addresses are
/// to be found ([`ReplayScratch::of`]): an argument that is an address, and
/// one inside an argument passed by value (a sink's word, a slice's data, a
/// launch record's pointers), is one of these words.
fn param_words(p: &sys::CUDA_KERNEL_NODE_PARAMS) -> Result<Vec<u64>, GpuError> {
    let mut words: Vec<u64> = params(p)?.into_iter().flat_map(|(_, w)| w).collect();
    words.sort_unstable();
    words.dedup();
    Ok(words)
}

/// A parameter's size in bytes, and every whole 8 bytes of its value at the
/// 8-byte-aligned offsets.
pub(crate) type Param = (usize, Vec<u64>);

/// Kernel node `p`'s parameters in the order of its signature. A node
/// launched through `extra`, a parameter the node holds no value for and a
/// function past [`MOST_PARAMS`] parameters are refused by name.
fn params(p: &sys::CUDA_KERNEL_NODE_PARAMS) -> Result<Vec<Param>, GpuError> {
    const WHAT: &str = "Graph::nodes";
    let mut params: Vec<Param> = Vec::new();
    for i in 0..MOST_PARAMS {
        let mut bytes = 0usize;
        // SAFETY: the node is live and `func` (or, it null, `kern`) is the
        // function its launch names; `bytes` is a local the call writes. The
        // offset is not read: `kernelParams[i]` already points at parameter
        // `i`'s value.
        let rc = unsafe {
            if p.func.is_null() {
                sys::cuKernelGetParamInfo(p.kern, i, &mut 0, &mut bytes)
            } else {
                sys::cuFuncGetParamInfo(p.func, i, &mut 0, &mut bytes)
            }
        };
        if rc == sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE {
            return Ok(params);
        }
        cu(rc, "cuFuncGetParamInfo")?;
        if bytes == 0 {
            continue;
        }
        if p.kernelParams.is_null() {
            return Err(GpuError::state(
                WHAT,
                "a kernel node whose parameters go through `extra`, which this reader does not take",
            ));
        }
        if bytes > WIDEST_PARAM {
            return Err(GpuError::shape(
                WHAT,
                format!("a kernel parameter of {bytes} bytes, past {WIDEST_PARAM}"),
            ));
        }
        // SAFETY: the node owns its `kernelParams` array while it lives, and
        // `i` is below the parameter count its function just named.
        let value = unsafe { *p.kernelParams.add(i) };
        if value.is_null() {
            return Err(GpuError::state(
                WHAT,
                "a kernel parameter the node holds no value for",
            ));
        }
        // SAFETY: `value` is the `bytes` the node owns for parameter `i`;
        // `[u8; 8]` needs no alignment, the slice reads whole 8-byte groups
        // inside them and is dropped here.
        let groups = unsafe { std::slice::from_raw_parts(value.cast::<[u8; 8]>(), bytes / 8) };
        let words = groups.iter().map(|g| u64::from_ne_bytes(*g)).collect();
        params.push((bytes, words));
    }
    Err(GpuError::shape(
        WHAT,
        format!("a kernel node past {MOST_PARAMS} parameters"),
    ))
}

/// `cuGraphLaunch` of `exec` on `stream`, mapped to [`GpuError`].
///
/// # Safety
///
/// `exec` is a live instantiated graph (or null, which the driver refuses with
/// an error) that stays alive until the call returns, and `stream` a live
/// stream of the context current on the calling thread.
pub(crate) unsafe fn launch_exec(
    exec: sys::CUgraphExec,
    stream: sys::CUstream,
) -> Result<(), GpuError> {
    // SAFETY: the caller's contract above.
    cu(unsafe { sys::cuGraphLaunch(exec, stream) }, "cuGraphLaunch")
}

/// Make `stream`'s next work wait for everything enqueued on `main` so far, by `at`, and inside a capture on `main` for
/// that alone: what an earlier fork left on `stream` is no longer among its dependencies. That fork's work is waited for
/// by its own join, which the caller enqueued on `main`, or will.
fn follow(main: &CudaStream, at: &CudaEvent, stream: &CudaStream) -> Result<(), GpuError> {
    at.record(main)?;
    stream.wait(at)?;
    // The wait adds the fork point to the branch's capture dependencies and keeps the branch's last node from an
    // earlier fork of the same capture; set to main's, they are the fork point alone.
    let mut status: sys::CUstreamCaptureStatus = 0;
    let mut deps: *const sys::CUgraphNode = ptr::null();
    let mut data: *const sys::CUgraphEdgeData = ptr::null();
    let mut n = 0usize;
    // SAFETY: `main` is a live stream and the four outputs are locals the
    // call writes.
    let rc = unsafe {
        sys::cuStreamGetCaptureInfo_v3(
            main.cu_stream(),
            &mut status,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut deps,
            &mut data,
            &mut n,
        )
    };
    cu(rc, "cuStreamGetCaptureInfo_v3")?;
    match status {
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE => Ok(()),
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE => {
            // SAFETY: `deps` and `data` are the driver's arrays of `n`
            // entries for `main`, valid until the next call on `main`;
            // this call is on the branch and only reads them.
            let rc = unsafe {
                sys::cuStreamUpdateCaptureDependencies_v2(
                    stream.cu_stream(),
                    deps.cast_mut(),
                    data,
                    n,
                    flag(sys::CUstreamUpdateCaptureDependencies_flags_enum_CU_STREAM_SET_CAPTURE_DEPENDENCIES),
                )
            };
            cu(rc, "cuStreamUpdateCaptureDependencies_v2")
        }
        _ => Err(GpuError::state(
            "graph::follow",
            "the main stream's capture is invalidated",
        )),
    }
}

/// A second stream that work can run on beside one main stream, captured or
/// eager alike: [`Branch::fork`] makes the branch wait for everything
/// enqueued on the main stream so far, and [`Forked::join`] makes the main
/// stream wait for everything enqueued on the branch since.
///
/// Inside a capture on the main stream the fork's wait pulls the branch into
/// the same capture, and the fork then sets the branch's capture
/// dependencies to the main stream's, so each fork's work is a parallel path
/// of the graph: an edge from the fork point and one into the join point, no
/// node of its own, on every fork of one capture. Outside a capture the same
/// two event waits order the eager run. The branch's stream and both events
/// are made once, at load: `fork` and `join` only record, wait and set
/// dependencies, which are capturable and allocate nothing. A branch forks
/// only from the main stream it was made for, and one fork is open at a
/// time: [`Forked`] borrows the branch until it is joined or dropped.
pub struct Branch {
    main: Arc<CudaStream>,
    stream: Arc<CudaStream>,
    forked: CudaEvent,
    joined: CudaEvent,
    /// A fork was left open ([`Forked::leave`]) and not rejoined yet.
    left: bool,
}

impl Branch {
    /// A branch of `main`, on a stream of `main`'s context. Load-time only.
    pub fn new(main: Arc<CudaStream>) -> Result<Branch, GpuError> {
        let ctx = main.context();
        Ok(Branch {
            stream: crate::role_stream(ctx, crate::StreamRole::Engine)?,
            forked: ctx.new_event_with_flags(None)?,
            joined: ctx.new_event_with_flags(None)?,
            left: false,
            main,
        })
    }

    /// [`Branch::new`] on a stream of the context's least priority: its blocks take the card's slots
    /// the main stream's leave. A replay keeps that order on an integrated device alone
    /// ([`Graph::capture`]). Refused by name on a device without stream priorities. Load-time only.
    pub fn behind(main: Arc<CudaStream>) -> Result<Branch, GpuError> {
        let ctx = main.context();
        Ok(Branch {
            stream: crate::role_stream(ctx, crate::StreamRole::Background)?,
            forked: ctx.new_event_with_flags(None)?,
            joined: ctx.new_event_with_flags(None)?,
            left: false,
            main,
        })
    }

    /// Start the branch after everything enqueued on the main stream so far.
    /// The branch's work goes on [`Forked::stream`]; the fork must be joined
    /// before the main stream's next reader of that work is enqueued.
    ///
    /// Refused while an earlier fork is left open ([`Forked::leave`]).
    pub fn fork(&mut self) -> Result<Forked<'_>, GpuError> {
        if self.left {
            return Err(GpuError::state(
                "Branch::fork",
                "an earlier fork is still open: rejoin it first",
            ));
        }
        follow(&self.main, &self.forked, &self.stream)?;
        Ok(Forked {
            branch: self,
            open: true,
        })
    }

    /// The branch for the length of one walk, whose calls may leave a fork
    /// open between them ([`Forked::leave`]).
    pub fn walk(&mut self) -> WalkBranch<'_> {
        WalkBranch(self)
    }

    /// Join the fork [`Forked::leave`] left open: the main stream waits for
    /// everything enqueued on the branch. Refused when none is.
    pub fn rejoin(&mut self) -> Result<(), GpuError> {
        if !self.left {
            return Err(GpuError::state("Branch::rejoin", "no fork is left open"));
        }
        self.left = false;
        self.meet()
    }

    /// The main stream waits for everything enqueued on the branch so far.
    fn meet(&self) -> Result<(), GpuError> {
        self.joined.record(&self.stream)?;
        self.main.wait(&self.joined)?;
        Ok(())
    }
}

/// A path of its own in a capture, for work between two calls, beside whatever the main stream is given meanwhile:
/// [`Aside::run`] enqueues it behind everything on the main stream so far, [`Aside::meet`] makes the main stream wait
/// for it. A [`Branch`]'s events and capture dependencies, of any main stream of the context and by shared reference: one
/// piece of work at a time, and the two calls may sit in different owners.
///
/// Inside a capture alone: a walk that fails between the two calls then leaves nothing on the card, whatever the work
/// waits for.
pub(crate) struct Aside {
    stream: Arc<CudaStream>,
    from: CudaEvent,
    done: CudaEvent,
    /// Work is enqueued that no [`Aside::meet`] has waited for.
    open: AtomicBool,
}

impl Aside {
    /// An aside on a stream of `ctx`. Load-time only.
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Aside, GpuError> {
        Ok(Aside {
            stream: crate::role_stream(ctx, crate::StreamRole::Engine)?,
            from: ctx.new_event_with_flags(None)?,
            done: ctx.new_event_with_flags(None)?,
            open: AtomicBool::new(false),
        })
    }

    /// Enqueue `work` on the aside's stream, behind everything on `main` so far. Refused outside a capture on `main`, and
    /// while earlier work is not met.
    pub(crate) fn run(
        &self,
        main: &CudaStream,
        work: impl FnOnce(&CudaStream) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        if self.open.load(Ordering::Relaxed) {
            return Err(GpuError::state(
                "Aside::run",
                "earlier work is not met yet: meet it first",
            ));
        }
        if !capturing(main)? {
            return Err(GpuError::state(
                "Aside::run",
                "a capture on the main stream: eager work has no path of its own",
            ));
        }
        follow(main, &self.from, &self.stream)?;
        work(&self.stream)?;
        self.done.record(&self.stream)?;
        self.open.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Make `main` wait for the work [`Aside::run`] enqueued; `false` when there is none, and nothing is enqueued.
    pub(crate) fn meet(&self, main: &CudaStream) -> Result<bool, GpuError> {
        let open = self.open.swap(false, Ordering::Relaxed);
        if open {
            main.wait(&self.done)?;
        }
        Ok(open)
    }

    /// Forget work a walk that failed left unmet: its capture is gone, and the work with it.
    pub(crate) fn clear(&self) {
        self.open.store(false, Ordering::Relaxed);
    }

    /// The aside's stream.
    #[cfg(test)]
    pub(crate) fn stream(&self) -> &CudaStream {
        &self.stream
    }
}

/// A [`Branch`] borrowed by one walk ([`Branch::walk`]). Dropped with a fork
/// left open (an early error return between [`Forked::leave`] and
/// [`Branch::rejoin`]), it joins it as a dropped [`Forked`] does, so the next
/// walk finds the branch free.
pub struct WalkBranch<'a>(&'a mut Branch);

impl std::ops::Deref for WalkBranch<'_> {
    type Target = Branch;
    fn deref(&self) -> &Branch {
        self.0
    }
}

impl std::ops::DerefMut for WalkBranch<'_> {
    fn deref_mut(&mut self) -> &mut Branch {
        self.0
    }
}

impl Drop for WalkBranch<'_> {
    fn drop(&mut self) {
        if std::mem::take(&mut self.0.left) {
            let _ = self.0.meet();
        }
    }
}

/// A [`Branch`] forked from its main stream and not joined yet.
///
/// Dropped without [`Forked::join`] (an early error return between the two),
/// it joins anyway and ignores the driver's answer: the error already on its
/// way out is the one reported, and a capture is never left with a branch
/// its end would refuse as unjoined.
#[must_use = "a fork is joined before its work is read"]
pub struct Forked<'a> {
    branch: &'a mut Branch,
    open: bool,
}

impl Forked<'_> {
    /// The branch stream the forked work is enqueued on.
    #[must_use]
    pub fn stream(&self) -> &CudaStream {
        &self.branch.stream
    }

    /// Make the main stream wait for everything enqueued on the branch.
    pub fn join(mut self) -> Result<(), GpuError> {
        self.open = false;
        self.branch.meet()
    }

    /// Make the main stream wait for what the branch holds so far, and keep
    /// the fork open: work enqueued on the branch after this runs beside the
    /// main stream's.
    pub fn meet(&self) -> Result<(), GpuError> {
        self.branch.meet()
    }

    /// Leave the fork open past this borrow; [`Branch::rejoin`] joins it
    /// before the main stream's next reader of its work.
    pub fn leave(mut self) {
        self.open = false;
        self.branch.left = true;
    }
}

impl Drop for Forked<'_> {
    fn drop(&mut self) {
        if self.open {
            let _ = self.branch.joined.record(&self.branch.stream);
            let _ = self.branch.main.wait(&self.branch.joined);
        }
    }
}

/// Whether `stream` is recording a capture right now.
pub fn capturing(stream: &CudaStream) -> Result<bool, GpuError> {
    let mut status: sys::CUstreamCaptureStatus = 0;
    // SAFETY: the stream is live and `status` is a local the call writes.
    let rc = unsafe { sys::cuStreamIsCapturing(stream.cu_stream(), &mut status) };
    cu(rc, "cuStreamIsCapturing")?;
    Ok(status != sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE)
}

/// The flags beside `PORTABLE | DEVICEMAP` of memory the card and the CPU
/// both read ([`MappedHost::read_in_place`]): `WRITECOMBINED` on an
/// integrated device, whose card reads such pages at the rate of its own
/// memory; none on a card across PCIe, whose CPU reads write-combined pages
/// uncached.
fn in_place_flags(integrated: bool) -> u32 {
    if integrated {
        sys::CU_MEMHOSTALLOC_WRITECOMBINED
    } else {
        0
    }
}

/// Pinned host memory mapped into the device's address space
/// (`cuMemHostAlloc` with `PORTABLE | DEVICEMAP`, and `WRITECOMBINED` from
/// [`MappedHost::read_in_place`] on an integrated device): the host reaches
/// it at `host`, kernels, copies and stream memory operations at `dev`, from
/// every context of the process. Zeroed by [`MappedHost::new`], freed on
/// drop. Or a shared file's mapping registered the same way
/// ([`MappedHost::shared_file`]), which another process that maps the file
/// reaches too. The one owner of mapped host memory: the host flags
/// ([`HostFlags`]) and the host tier's page are views over it. Its owner
/// keeps every stream and graph that addresses it from running past the
/// drop: it drains the stream, drops the graph first, or ends the process
/// without dropping it.
pub struct MappedHost {
    host: *mut u8,
    dev: sys::CUdeviceptr,
    bytes: usize,
    /// The context that allocated the page: held so it outlives the
    /// allocation, and bound when the page is freed, as cuda-core's owners do.
    ctx: Arc<CudaContext>,
    /// The shared file's mapping, unmapped after the drop unregisters it;
    /// `None` for the driver's own allocation.
    file: Option<memmap2::MmapMut>,
}

// SAFETY: this value alone frees or unregisters the allocation, once, in its
// drop (a shared file's other process holds its own mapping and
// registration); the host pointer is plain process memory any thread may
// reach, and every access to it goes through the methods below.
unsafe impl Send for MappedHost {}
// SAFETY: a host access through `&self` is an atomic word
// ([`MappedHost::atomic_u32`]) or a plain read of bytes the protocol that
// owns the span orders before it — the host tier reads a handoff image only
// after an Acquire load of the generation word saw the go that published it,
// and nothing writes it again before the host's Release signal; a host write
// takes `&mut self`.
unsafe impl Sync for MappedHost {}

impl MappedHost {
    /// `bytes` zeroed bytes of `ctx`'s mapped host memory. `what` names the
    /// allocation in a driver error. Load-time only.
    pub fn new(
        ctx: &Arc<CudaContext>,
        bytes: usize,
        what: &'static str,
    ) -> Result<MappedHost, GpuError> {
        let page = MappedHost::alloc(ctx, bytes, 0, what)?;
        // SAFETY: the allocation holds `bytes` writable bytes and nothing else
        // references it yet.
        unsafe { ptr::write_bytes(page.host, 0, bytes) };
        Ok(page)
    }

    /// [`MappedHost::new`] not zeroed, for bytes the card and the CPU both
    /// read in place: write-combined on an integrated device alone
    /// ([`in_place_flags`]). Its owner reads no byte it did not write.
    /// Load-time only.
    pub(crate) fn read_in_place(
        ctx: &Arc<CudaContext>,
        bytes: usize,
        what: &'static str,
    ) -> Result<MappedHost, GpuError> {
        let flags = in_place_flags(crate::raw_device_integrated(ctx.cu_device())?);
        MappedHost::alloc(ctx, bytes, flags, what)
    }

    /// The one `cuMemHostAlloc` of mapped host memory, with `flags` beside
    /// `PORTABLE | DEVICEMAP`, its bytes as the driver gave them.
    fn alloc(
        ctx: &Arc<CudaContext>,
        bytes: usize,
        flags: u32,
        what: &'static str,
    ) -> Result<MappedHost, GpuError> {
        ctx.bind_to_thread()?;
        let mut host: *mut c_void = ptr::null_mut();
        // SAFETY: the context is current on this thread (bound above) and
        // `host` is a live local the call writes.
        let rc = unsafe {
            sys::cuMemHostAlloc(
                &mut host,
                bytes,
                sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP | flags,
            )
        };
        driver(rc).map_err(|e| no_pinned(what, bytes, e))?;
        let mut dev: sys::CUdeviceptr = 0;
        // SAFETY: `host` is the mapped allocation just made; the flags must be 0.
        let rc = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, host, 0) };
        if let Err(e) = cu(rc, "cuMemHostGetDevicePointer_v2") {
            // SAFETY: `host` came from cuMemHostAlloc and is freed once, here.
            unsafe { sys::cuMemFreeHost(host) };
            return Err(e);
        }
        Ok(MappedHost {
            host: host.cast(),
            dev,
            bytes,
            ctx: Arc::clone(ctx),
            file: None,
        })
    }

    /// The `bytes` of the file at `path` (in the shared-memory directory, so
    /// host memory) mapped shared and registered as `ctx`'s mapped host memory
    /// (`cuMemHostRegister` with `PORTABLE | DEVICEMAP`): this process
    /// reaches them as it reaches [`MappedHost::new`]'s, and every other
    /// process that maps the file reaches the same bytes. With `create` the
    /// file is made `bytes` long and zeroed, and a file already at `path` is
    /// refused; without, the file must be `bytes` long. `bytes` is a whole
    /// number of host pages, as registration takes. `what` names the page in
    /// an error. A file made here is readable and writable by its user alone,
    /// and is removed again when the call fails. Load-time only.
    pub(crate) fn shared_file(
        ctx: &Arc<CudaContext>,
        path: &std::path::Path,
        bytes: usize,
        create: bool,
        what: &'static str,
    ) -> Result<MappedHost, GpuError> {
        if bytes == 0 || !bytes.is_multiple_of(SHARED_PAGE) {
            return Err(GpuError::shape(
                what,
                format!("a shared page of {bytes} bytes: a whole number of {SHARED_PAGE}"),
            ));
        }
        let file = os::open_private(path, create)
            .map_err(|e| GpuError::link(what, format!("{}: {e}", path.display())))?;
        let r = MappedHost::map_file(ctx, &file, path, bytes, create, what);
        if r.is_err() && create {
            drop(std::fs::remove_file(path));
        }
        r
    }

    /// [`MappedHost::shared_file`] once `file`, at `path`, is open.
    fn map_file(
        ctx: &Arc<CudaContext>,
        file: &std::fs::File,
        path: &std::path::Path,
        bytes: usize,
        create: bool,
        what: &'static str,
    ) -> Result<MappedHost, GpuError> {
        let io = |e: std::io::Error| GpuError::link(what, format!("{}: {e}", path.display()));
        if create {
            file.set_len(bytes as u64).map_err(io)?;
        }
        let len = file.metadata().map_err(io)?.len();
        if len != bytes as u64 {
            return Err(GpuError::link(
                what,
                format!("{} holds {len} bytes, the page {bytes}", path.display()),
            ));
        }
        // SAFETY: the process that made the file and the one that opened it
        // reach its bytes only through their registered mappings, by the
        // page's protocol (atomic words, and spans one side writes before the
        // word that hands them over). The file is made by its user alone
        // (mode 0600) under a name a tier server opens alone; that no other
        // process of that user maps it is assumed, not enforced.
        let mut map = unsafe { memmap2::MmapMut::map_mut(file) }.map_err(io)?;
        let host = map.as_mut_ptr();
        ctx.bind_to_thread()?;
        // SAFETY: the context is current on this thread (bound above);
        // `host` is the start of a live, page-aligned mapping of `bytes`
        // bytes, which outlives the registration (the drop unregisters it
        // before the map goes).
        let rc = unsafe {
            sys::cuMemHostRegister_v2(
                host.cast(),
                bytes,
                sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP,
            )
        };
        driver(rc).map_err(|e| no_pinned(what, bytes, e))?;
        let mut dev: sys::CUdeviceptr = 0;
        // SAFETY: the context is current (bound above), `dev` is a live local
        // the call writes, and `host` is the mapping registered just above;
        // the flags must be 0.
        let rc = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, host.cast(), 0) };
        if let Err(e) = cu(rc, "cuMemHostGetDevicePointer_v2") {
            // SAFETY: `host` was registered above and is unregistered once,
            // here.
            unsafe { sys::cuMemHostUnregister(host.cast()) };
            return Err(e);
        }
        Ok(MappedHost {
            host,
            dev,
            bytes,
            ctx: Arc::clone(ctx),
            file: Some(map),
        })
    }

    /// The device address of byte `off`, which the caller's layout keeps
    /// inside the allocation.
    pub fn dev_at(&self, off: usize) -> sys::CUdeviceptr {
        self.dev + off as u64
    }

    /// The allocation's length in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The host address of byte `off`. Computing it touches nothing; each
    /// access proves its own span.
    pub fn host_at(&self, off: usize) -> *mut u8 {
        self.host.wrapping_add(off)
    }

    /// Whether the `len` f32 at byte `off` lie inside the allocation, with no
    /// wrap for an `off` or `len` near `usize::MAX`.
    fn holds(&self, off: usize, len: usize) -> bool {
        len.checked_mul(4)
            .and_then(|n| off.checked_add(n))
            .is_some_and(|end| end <= self.bytes)
    }

    /// The u32 at byte `off` as an atomic; `None` when its address is not
    /// 4-aligned or it passes the allocation.
    pub fn atomic_u32(&self, off: usize) -> Option<&AtomicU32> {
        let word = self.host_at(off).cast::<AtomicU32>();
        if !word.is_aligned() || off.checked_add(4).is_none_or(|end| end > self.bytes) {
            return None;
        }
        // SAFETY: the word's address is aligned and the word is inside the
        // allocation (both checked above); `AtomicU32` has `u32`'s layout,
        // and every host access to a flag word goes through this view.
        Some(unsafe { &*word })
    }

    /// The `len` f32 at byte `off`, for the host to write; `None` when not
    /// 4-aligned or past the allocation. `&mut self` makes it the only host
    /// reference; the owner's protocol keeps the card off the span meanwhile.
    pub(crate) fn f32_mut(&mut self, off: usize, len: usize) -> Option<&mut [f32]> {
        if !off.is_multiple_of(4) || !self.holds(off, len) {
            return None;
        }
        // SAFETY: the span is inside the allocation and 4-aligned (checked
        // above); `&mut self` makes it the only host reference.
        Some(unsafe { std::slice::from_raw_parts_mut(self.host_at(off).cast::<f32>(), len) })
    }

    /// The `len` bytes at byte `off`, for the host to read; `None` past the
    /// allocation. The owner's protocol keeps the card from writing the span
    /// while the slice lives.
    pub(crate) fn bytes_at(&self, off: usize, len: usize) -> Option<&[u8]> {
        if off.checked_add(len).is_none_or(|end| end > self.bytes) {
            return None;
        }
        // SAFETY: the span is inside the allocation (checked above); no host
        // write aliases it while `&self` is held, and the owner's protocol
        // keeps the card off it.
        Some(unsafe { std::slice::from_raw_parts(self.host_at(off).cast_const(), len) })
    }

    /// A copy of the `len` f32 at byte `off`, when inside the allocation.
    pub(crate) fn f32_copy(&self, off: usize, len: usize) -> Option<Vec<f32>> {
        if !off.is_multiple_of(4) || !self.holds(off, len) {
            return None;
        }
        let mut out = vec![0.0f32; len];
        // SAFETY: the span is inside the allocation and 4-aligned (checked
        // above); `out` is a distinct host buffer of `len` f32.
        unsafe {
            ptr::copy_nonoverlapping(self.host_at(off).cast::<f32>(), out.as_mut_ptr(), len);
        }
        Some(out)
    }
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        // Freed under the context that allocated it, not whichever context
        // the thread last bound; an error is kept on that context.
        self.ctx.record_err(self.ctx.bind_to_thread());
        let rc = match self.file {
            // SAFETY: `host` is the mapping `shared_file` registered, whose
            // map is dropped after this body; it is unregistered once, here,
            // after every stream operation and graph that names it (the
            // owner's contract on the type).
            Some(_) => unsafe { sys::cuMemHostUnregister(self.host.cast()) },
            // SAFETY: `host` came from cuMemHostAlloc and is freed once, here,
            // after every stream operation and graph that names it (the
            // owner's contract on the type); the engine declares its graphs
            // before the bodies that own the views over it.
            None => unsafe { sys::cuMemFreeHost(self.host.cast()) },
        };
        self.ctx.record_err(driver(rc));
    }
}

/// The unit a shared page's bytes come in ([`MappedHost::shared_file`]): a
/// whole number of host pages on every host the engine runs on.
pub(crate) const SHARED_PAGE: usize = 1 << 16;

// ------------------------------------------------------ stream memory ops

/// A flag constant of the driver as the `unsigned int` its field or parameter
/// is: the bindings type some enums' constants `c_uint` on Linux and `c_int`
/// on Windows, where every C enum is an `int`.
fn flag<T>(v: T) -> std::ffi::c_uint
where
    T: TryInto<std::ffi::c_uint>,
    T::Error: std::fmt::Debug,
{
    v.try_into().expect("a driver flag is not negative")
}

/// An all-zero batch operation.
fn op_zero() -> sys::CUstreamBatchMemOpParams {
    // SAFETY: every member of the union is a plain C struct of integers, so
    // all-zero bytes are a valid value.
    unsafe { std::mem::zeroed() }
}

/// Wait until the u32 at `addr` is at least `value` in the driver's cyclic
/// order, `(int32_t)(*addr - value) >= 0`, not a plain unsigned `>=`.
pub fn op_wait_geq(addr: sys::CUdeviceptr, value: u32) -> sys::CUstreamBatchMemOpParams {
    let mut p = op_zero();
    p.waitValue = sys::CUstreamBatchMemOpParams_union_CUstreamMemOpWaitValueParams_st {
        operation: sys::CUstreamBatchMemOpType_enum_CU_STREAM_MEM_OP_WAIT_VALUE_32,
        address: addr,
        __bindgen_anon_1:
            sys::CUstreamBatchMemOpParams_union_CUstreamMemOpWaitValueParams_st__bindgen_ty_1 {
                value,
            },
        flags: flag(sys::CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_GEQ),
        alias: 0,
    };
    p
}

/// Write `value` to the u32 at `addr`.
pub fn op_write(addr: sys::CUdeviceptr, value: u32) -> sys::CUstreamBatchMemOpParams {
    let mut p = op_zero();
    p.writeValue = sys::CUstreamBatchMemOpParams_union_CUstreamMemOpWriteValueParams_st {
        operation: sys::CUstreamBatchMemOpType_enum_CU_STREAM_MEM_OP_WRITE_VALUE_32,
        address: addr,
        __bindgen_anon_1:
            sys::CUstreamBatchMemOpParams_union_CUstreamMemOpWriteValueParams_st__bindgen_ty_1 {
                value,
            },
        flags: flag(sys::CUstreamWriteValue_flags_enum_CU_STREAM_WRITE_VALUE_DEFAULT),
        alias: 0,
    };
    p
}

/// A system-scope memory barrier: everything the stream wrote before it is
/// visible system-wide before anything after it.
pub fn op_barrier_sys() -> sys::CUstreamBatchMemOpParams {
    let mut p = op_zero();
    p.memoryBarrier = sys::CUstreamBatchMemOpParams_union_CUstreamMemOpMemoryBarrierParams_st {
        operation: sys::CUstreamBatchMemOpType_enum_CU_STREAM_MEM_OP_BARRIER,
        flags: flag(sys::CUstreamMemoryBarrier_flags_enum_CU_STREAM_MEMORY_BARRIER_TYPE_SYS),
    };
    p
}

/// Atomic reduction `*addr += value` on a u32 (wrapping).
pub fn op_add(addr: sys::CUdeviceptr, value: u32) -> sys::CUstreamBatchMemOpParams {
    let mut p = op_zero();
    p.atomicReduction = sys::CUstreamBatchMemOpParams_union_CUstreamMemOpAtomicReductionParams_st {
        operation: sys::CUstreamBatchMemOpType_enum_CU_STREAM_MEM_OP_ATOMIC_REDUCTION,
        flags: 0,
        reductionOp: sys::CUstreamAtomicReductionOpType_enum_CU_STREAM_ATOMIC_REDUCTION_OP_ADD,
        dataType: sys::CUstreamAtomicReductionDataType_enum_CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32,
        address: addr,
        value: u64::from(value),
        alias: 0,
    };
    p
}

/// The kind of `op`, an operation one of the constructors above made.
fn op_kind(op: &sys::CUstreamBatchMemOpParams) -> sys::CUstreamBatchMemOpType {
    // SAFETY: every member of the union opens with its operation type (the
    // driver's layout), and every operation here is one of this file's
    // constructors' over zeroed bytes, so the field is initialized.
    unsafe { op.operation }
}

/// Whether `op` is a system-scope barrier ([`op_barrier_sys`]).
pub(crate) fn is_barrier(op: &sys::CUstreamBatchMemOpParams) -> bool {
    op_kind(op) == sys::CUstreamBatchMemOpType_enum_CU_STREAM_MEM_OP_BARRIER
}

/// The address and value of `op` when it is an add ([`op_add`]); `None` for
/// every other kind. An atomic reduction of another operator, width or
/// flags, which no constructor here makes, is refused by name as `what`'s.
pub(crate) fn add_of(
    op: &sys::CUstreamBatchMemOpParams,
    what: &'static str,
) -> Result<Option<(sys::CUdeviceptr, u32)>, GpuError> {
    if op_kind(op) != sys::CUstreamBatchMemOpType_enum_CU_STREAM_MEM_OP_ATOMIC_REDUCTION {
        return Ok(None);
    }
    // SAFETY: the operation type names the reduction member as the one the
    // constructor wrote.
    let r = unsafe { op.atomicReduction };
    let add = r.reductionOp
        == sys::CUstreamAtomicReductionOpType_enum_CU_STREAM_ATOMIC_REDUCTION_OP_ADD
        && r.dataType
            == sys::CUstreamAtomicReductionDataType_enum_CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32
        && r.flags == 0;
    match u32::try_from(r.value) {
        Ok(by) if add => Ok(Some((r.address, by))),
        _ => Err(GpuError::shape(
            what,
            format!(
                "an atomic reduction (operator {}, type {}, flags {}, value {}) that is no u32 add",
                r.reductionOp, r.dataType, r.flags, r.value
            ),
        )),
    }
}

/// Enqueue `ops` on `stream` as one batch of stream memory operations: one
/// graph node when captured.
///
/// # Safety
///
/// - Every operation's address must point at a 4-aligned u32 of memory the
///   device reaches in `stream`'s context.
/// - That memory must stay allocated and mapped until the batch has run, and
///   for a captured batch until every launch of the graph has run: the graph
///   bakes the addresses in.
pub unsafe fn mem_batch(
    stream: &CudaStream,
    ops: &mut [sys::CUstreamBatchMemOpParams],
    what: &'static str,
) -> Result<(), GpuError> {
    let n = u32::try_from(ops.len()).map_err(|_| GpuError::shape(what, "batch too long"))?;
    // SAFETY: `ops` is a live array of `n` initialized operations the driver
    // reads during the call (a capture copies them into the node), whose
    // addresses are the caller's contract; the flags must be 0.
    let rc = unsafe { sys::cuStreamBatchMemOp_v2(stream.cu_stream(), n, ops.as_mut_ptr(), 0) };
    cu(rc, what)
}

// ------------------------------------------------------------- host flags

/// Bytes between two flags of a [`HostFlags`]: each has a cache line of its
/// own, so a host store to one never shares a line with another.
const FLAG_STRIDE: usize = 64;

/// Operations in the batch [`HostFlags::enqueue_wait`] enqueues: the one
/// wait. A gate tells this batch from the host tier's go and wait by it.
pub const FLAG_WAIT_OPS: u32 = 1;

/// Flag words the host raises and a stream waits on: a view over mapped host
/// memory ([`MappedHost`]), one word per flag on its own line, zero at
/// allocation.
///
/// [`HostFlags::enqueue_wait`] holds a stream until the host raises a flag —
/// one batch memory-operation node when captured, a wait until the word is
/// non-zero. A captured wait carries its value fixed, so the host, not the
/// graph, rearms the flag: [`HostFlags::clear`] before the launch whose wait
/// it gates, [`HostFlags::raise`] once what the wait guards is in place.
/// A launched wait on a flag the host never raises waits forever: whoever
/// launches a gated wait raises its flag on every path, errors included.
pub struct HostFlags {
    page: MappedHost,
    len: usize,
}

impl HostFlags {
    /// `len` cleared flags of `ctx`. Load-time only.
    pub fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<HostFlags, GpuError> {
        const WHAT: &str = "HostFlags::new";
        if len == 0 {
            return Err(GpuError::shape(WHAT, "no flags"));
        }
        let bytes = len
            .checked_mul(FLAG_STRIDE)
            .ok_or_else(|| GpuError::shape(WHAT, format!("{len} flags pass usize bytes")))?;
        Ok(HostFlags {
            page: MappedHost::new(ctx, bytes, "cuMemHostAlloc (host flags)")?,
            len,
        })
    }

    /// Flags held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: [`HostFlags::new`] refuses zero flags.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Flag `i`'s host word, or the refusal of an index past the flags.
    fn word(&self, i: usize, what: &'static str) -> Result<&AtomicU32, GpuError> {
        let refuse = || GpuError::shape(what, format!("flag {i} of {} flags", self.len));
        if i >= self.len {
            return Err(refuse());
        }
        self.page.atomic_u32(i * FLAG_STRIDE).ok_or_else(refuse)
    }

    /// Lower flag `i`: a wait on it enqueued from here on holds its stream.
    /// Call it only while no launched wait on the flag is pending.
    pub fn clear(&self, i: usize) -> Result<(), GpuError> {
        self.word(i, "HostFlags::clear")?
            .store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Raise flag `i`, after every host store the wait guards (release
    /// order): a stream held on it goes on.
    pub fn raise(&self, i: usize) -> Result<(), GpuError> {
        self.word(i, "HostFlags::raise")?
            .store(1, Ordering::Release);
        Ok(())
    }

    /// Whether flag `i` is raised.
    pub fn raised(&self, i: usize) -> Result<bool, GpuError> {
        Ok(self.word(i, "HostFlags::raised")?.load(Ordering::Acquire) != 0)
    }

    /// Enqueue on `stream` a wait until flag `i` is raised: one batch of
    /// [`FLAG_WAIT_OPS`] stream memory operation, one graph node when
    /// captured. Capturable, allocation-free. In this crate's tests the caller
    /// shuts the stream by hand, so it runs alone
    /// (`checkpoint::hold::require_serial_pass`).
    pub fn enqueue_wait(&self, stream: &CudaStream, i: usize) -> Result<(), GpuError> {
        #[cfg(test)]
        crate::checkpoint::hold::require_serial_pass("HostFlags::enqueue_wait");
        self.wait_for(stream, i)
    }

    /// [`HostFlags::enqueue_wait`] of a flag a service raises.
    fn wait_for(&self, stream: &CudaStream, i: usize) -> Result<(), GpuError> {
        self.word(i, "HostFlags::enqueue_wait")?;
        let mut ops = [op_wait_geq(self.page.dev_at(i * FLAG_STRIDE), 1)];
        const _: () = assert!(FLAG_WAIT_OPS == 1);
        // SAFETY: flag `i`'s word lies in the page, 4-aligned (checked
        // above); the page goes only with the flags, whose owner keeps every
        // wait on them from running past that ([`MappedHost`]'s contract).
        unsafe { mem_batch(stream, &mut ops, "cuStreamBatchMemOp_v2 (host flag wait)") }
    }

    /// Enqueue on `stream` the lowering of flag `i`: [`HostFlags::clear`]
    /// done by the stream behind the work before it, for a launch enqueued
    /// while a wait on the flag may still be ahead of it. Never captured.
    pub fn enqueue_clear(&self, stream: &CudaStream, i: usize) -> Result<(), GpuError> {
        self.word(i, "HostFlags::enqueue_clear")?;
        let mut ops = [op_write(self.page.dev_at(i * FLAG_STRIDE), 0)];
        // SAFETY: as `enqueue_wait`'s: flag `i`'s word lies in the page,
        // 4-aligned, and the page outlives the stream's work on it.
        unsafe { mem_batch(stream, &mut ops, "cuStreamBatchMemOp_v2 (host flag clear)") }
    }
}

/// Rows the host writes after the launch of the graph that reads them: a
/// page-locked staging of rows of `width` values and a host flag a row
/// ([`HostFlags`]). The graph's first reader of a row enqueues its arrival
/// ([`StagedRows::enqueue`]): the wait on the row's flag, then one copy of
/// the row into a device buffer. So the card runs the work before that
/// reader while the host writes the row, and never reads the row before the
/// host wrote it.
///
/// Contract: the host lowers a row's flag before the launch whose arrival it
/// gates ([`StagedRows::clear`]) and writes the row only while its flag is
/// lowered and no copy of the row is in flight, that is after the stream
/// synchronized past the launch before. A launch enqueued behind one whose
/// arrival may not have run yet has the stream lower the flag between the
/// two ([`StagedRows::enqueue_clear`]), and the host writes the row once it
/// has seen the stream pass that lowering. It raises the flag on every path
/// after the launch, an error included ([`StagedRows::deliver`]): a launched
/// arrival waits until then, and the card then reads the row as the staging
/// held it.
pub struct StagedRows<T: DeviceCopy> {
    flags: HostFlags,
    staging: PinnedHostBuffer<T>,
    width: usize,
}

impl<T: DeviceCopy> StagedRows<T> {
    /// `rows` zeroed rows of `width` values in `ctx`, each with its flag
    /// lowered; `op` names the staging's allocation in an error. Load-time
    /// only.
    pub fn new(
        ctx: &Arc<CudaContext>,
        rows: usize,
        width: usize,
        op: &'static str,
    ) -> Result<StagedRows<T>, GpuError> {
        let len = rows.checked_mul(width).ok_or_else(|| {
            GpuError::shape("StagedRows::new", format!("{rows} rows of {width} values"))
        })?;
        let staging = crate::tensor::pinned_zeroed(ctx, len, op)?;
        Ok(StagedRows {
            flags: HostFlags::new(ctx, rows)?,
            staging,
            width,
        })
    }

    /// Lower row `row`'s flag, before the launch whose arrival it gates.
    pub fn clear(&self, row: usize) -> Result<(), GpuError> {
        self.flags.clear(row)
    }

    /// Have `stream` lower row `row`'s flag behind the work before it, ahead
    /// of the launch whose arrival it gates ([`HostFlags::enqueue_clear`]).
    pub fn enqueue_clear(&self, stream: &CudaStream, row: usize) -> Result<(), GpuError> {
        self.flags.enqueue_clear(stream, row)
    }

    /// Row `row`'s staging written by `write`, then its flag raised. The
    /// flag is raised on every path: a `write` that fails, or a row past the
    /// staging, returns its error with the flag raised.
    pub fn deliver(
        &mut self,
        row: usize,
        write: impl FnOnce(&mut [T]) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let (width, held) = (self.width, self.staging.len());
        let staged = self
            .staging
            .get_mut(row * width..(row + 1) * width)
            .ok_or_else(|| {
                GpuError::shape(
                    "StagedRows::deliver",
                    format!("row {row} of {width} values in a staging of {held}"),
                )
            })
            .and_then(write);
        let raised = self.flags.raise(row);
        staged.and(raised)
    }

    /// Enqueue row `row`'s arrival on `stream`: the wait on its flag, then
    /// the row copied over `dst`'s values from value `at` on. Two nodes when
    /// captured (a batch memory operation, a copy). Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        row: usize,
        dst: &mut DeviceBuffer<T>,
        at: usize,
    ) -> Result<(), GpuError> {
        self.enqueue_prefix(stream, row, self.width, dst, at)
    }

    /// [`StagedRows::enqueue`] of the row's first `len` values: the arrival
    /// of a walk that reads fewer values than a row holds.
    pub fn enqueue_prefix(
        &self,
        stream: &CudaStream,
        row: usize,
        len: usize,
        dst: &mut DeviceBuffer<T>,
        at: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "StagedRows::enqueue";
        let width = self.width;
        if len > width {
            return Err(GpuError::shape(
                WHAT,
                format!("{len} values of a row of {width}"),
            ));
        }
        let src = self
            .staging
            .get(row * width..row * width + len)
            .ok_or_else(|| {
                let held = self.staging.len();
                GpuError::shape(
                    WHAT,
                    format!("row {row} of {width} values in a staging of {held}"),
                )
            })?;
        if at.checked_add(len).is_none_or(|end| end > dst.len()) {
            return Err(GpuError::shape(
                WHAT,
                format!("{len} values of a row at {at} of {}", dst.len()),
            ));
        }
        self.flags.wait_for(stream, row)?;
        // SAFETY: the destination is values `at .. at + len` of `dst`
        // (checked above), borrowed mutably for the enqueue; the source is
        // the row in page-locked memory this value owns, whose owner drops
        // the graphs that captured the copy before it, and the host writes
        // the row only while the copy waits on its lowered flag or none is
        // in flight (the type's contract).
        let rc = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst.cu_deviceptr() + (at * size_of::<T>()) as u64,
                src.as_ptr().cast(),
                size_of_val(src),
                stream.cu_stream(),
            )
        };
        cu(rc, "cuMemcpyHtoDAsync_v2 (a staged row's arrival)")
    }
}

/// One node of a captured graph as the driver reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeInfo {
    /// The node's `CUgraphNodeType` (kernel, memcpy, host, batch memop, …).
    pub kind: sys::CUgraphNodeType,
    /// For a host node, the `CUhostTaskSyncMode` it carries.
    pub host_sync: Option<u32>,
    /// For a kernel node, the entry it launches and its geometry.
    pub kernel: Option<KernelNode>,
}

/// A kernel node's launch as the driver reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelNode {
    /// The entry's name (`cuFuncGetName`): the PTX `.entry` the node runs.
    pub name: String,
    /// The grid, in blocks: x, y, z.
    pub grid: [u32; 3],
    /// The block, in threads: x, y, z.
    pub block: [u32; 3],
    /// The pointer-sized words of the node's parameters ([`param_words`]),
    /// once each and ascending: the launch record's addresses are among
    /// them, for [`ReplayScratch::of`] to tell which are the device's.
    pub words: Vec<u64>,
}

/// The shape-chosen and device-chosen variants of one computation, each with the entry it equals bit
/// for bit: `enqueue_rms_norm` takes `rms_norm_narrow` for a narrow row, `enqueue_gated_join`
/// `gated_join_narrow`, `Nvfp4Kernels::enqueue_gemv` `nvfp4_gemv1` at one column, and
/// `enqueue_q8_0_gemv` / `enqueue_gemv_q5_0` their two-warp-per-block variants at mid-size rows; a one-matrix
/// FP4 product of many columns runs `gemm_nvfp4_dense` and its kin in the routed tiles' place. The
/// `_prefetch` entries here are the ones an integrated device launches in their plain entry's place
/// ([`Gpu::row_prefetch`](crate::Gpu::row_prefetch)); the K-quant gemvs' keep names of their own.
pub const KERNEL_VARIANTS: [(&str, &str); 17] = [
    ("rms_norm_narrow", "rms_norm"),
    ("gated_join_narrow", "gated_join"),
    ("nvfp4_gemv1", "nvfp4_gemv"),
    ("q8_0_gemv_w2", "q8_0_gemv"),
    ("q8_0_gemv_prefetch", "q8_0_gemv"),
    ("q8_0_gemv_w2_prefetch", "q8_0_gemv"),
    ("q5_0_gemv_w2", "q5_0_gemv"),
    ("kq_gate_up_act_q4k_prefetch", "kq_gate_up_act_q4k"),
    ("kq_gate_up_act_q5k_prefetch", "kq_gate_up_act_q5k"),
    ("kq_gate_up_act_q8_0_prefetch", "kq_gate_up_act_q8_0"),
    ("hc_ident_pre_prefetch", "hc_ident_pre"),
    ("gemm_nvfp4_dense", "gemm_nvfp4_mma"),
    ("gemm_nvfp4_dense_bf16", "gemm_nvfp4_mma_bf16"),
    ("gate_up_nvfp4_dense", "gate_up_nvfp4_mma_dense"),
    ("gemm_nvfp4_dense_c128", "gemm_nvfp4_mma"),
    ("gemm_nvfp4_dense_bf16_c128", "gemm_nvfp4_mma_bf16"),
    ("gate_up_nvfp4_dense_c128", "gate_up_nvfp4_mma_dense"),
];

impl KernelNode {
    /// The entry a census counts this launch under: a variant in [`KERNEL_VARIANTS`] counts as the
    /// entry it equals bit for bit, so a structure clause asserts on what the step computes, not on
    /// which variant its shape took ([`variant_census`] says which ran).
    #[must_use]
    pub fn family(&self) -> &str {
        KERNEL_VARIANTS
            .iter()
            .find(|(variant, _)| *variant == self.name)
            .map_or(self.name.as_str(), |(_, family)| family)
    }
}

/// Every kernel launch of `nodes` counted under its [`KernelNode::family`]: the census a structure
/// clause holds its per-entry counts to.
#[must_use]
pub fn histogram(nodes: &[NodeInfo]) -> std::collections::BTreeMap<String, usize> {
    let mut h = std::collections::BTreeMap::new();
    for k in nodes.iter().filter_map(|n| n.kernel.as_ref()) {
        *h.entry(k.family().to_string()).or_insert(0) += 1;
    }
    h
}

/// What a graph launched of one family of [`KERNEL_VARIANTS`]: the family's own entry and each of
/// its variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyLaunches {
    /// The family's own entry, which each variant equals bit for bit.
    pub family: &'static str,
    /// Each variant of the family with its launches, in table order.
    pub variants: Vec<(&'static str, usize)>,
    /// Launches of the family's own entry.
    pub base: usize,
    /// The grid x of each own-entry launch: the row count of a norm or join launch (one block a
    /// row), and for a gemv its block count.
    pub base_grid_x: Vec<u32>,
}

impl FamilyLaunches {
    /// The launches of the family under every entry.
    #[must_use]
    pub fn total(&self) -> usize {
        self.base + self.variants.iter().map(|(_, n)| n).sum::<usize>()
    }
}

/// [`variant_census`]'s answer: one [`FamilyLaunches`] a family some launch ran, in the order of the
/// family's first row of the table.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VariantCensus {
    pub families: Vec<FamilyLaunches>,
}

impl VariantCensus {
    /// What `family` launched, `None` when no launch ran it.
    #[must_use]
    pub fn family(&self, family: &str) -> Option<&FamilyLaunches> {
        self.families.iter().find(|f| f.family == family)
    }

    /// The launches of `family`'s own entry.
    #[must_use]
    pub fn base(&self, family: &str) -> usize {
        self.family(family).map_or(0, |f| f.base)
    }

    /// The launches of the variant entry `variant`.
    #[must_use]
    pub fn variant(&self, variant: &str) -> usize {
        self.families
            .iter()
            .flat_map(|f| &f.variants)
            .find(|(v, _)| *v == variant)
            .map_or(0, |(_, n)| *n)
    }

    /// The launches of `family`'s own entry over at most `rows` grid blocks: for a norm or a join
    /// the launches that took the wide entry at a row count the narrow entries hold, so the ones a
    /// row wider than the narrow bound alone may explain.
    #[must_use]
    pub fn base_within_rows(&self, family: &str, rows: u32) -> usize {
        self.family(family)
            .map_or(0, |f| f.base_grid_x.iter().filter(|&&g| g <= rows).count())
    }
}

impl std::fmt::Display for VariantCensus {
    /// `rms_norm=6 [rms_norm_narrow 6, base 0] ...`: each family's count, then each variant's and the
    /// own entry's; empty when the graph launched none of them.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, fam) in self.families.iter().enumerate() {
            if i > 0 {
                f.write_str(" ")?;
            }
            write!(f, "{}={} [", fam.family, fam.total())?;
            for (variant, n) in &fam.variants {
                write!(f, "{variant} {n}, ")?;
            }
            write!(f, "base {}]", fam.base)?;
        }
        Ok(())
    }
}

/// The census of `nodes` over [`KERNEL_VARIANTS`]: per family, the launches of its own entry and of
/// each variant.
#[must_use]
pub fn variant_census(nodes: &[NodeInfo]) -> VariantCensus {
    census_over(&KERNEL_VARIANTS, nodes)
}

/// [`variant_census`] over `table` (variant, family rows, in any order: a family's rows need not
/// be adjacent).
fn census_over(table: &[(&'static str, &'static str)], nodes: &[NodeInfo]) -> VariantCensus {
    let kernels: Vec<&KernelNode> = nodes.iter().filter_map(|n| n.kernel.as_ref()).collect();
    let mut order: Vec<&'static str> = Vec::new();
    for (_, family) in table {
        if !order.contains(family) {
            order.push(family);
        }
    }
    let families = order
        .into_iter()
        .map(|family| {
            let own: Vec<u32> = kernels
                .iter()
                .filter(|k| k.name == family)
                .map(|k| k.grid[0])
                .collect();
            let variants: Vec<(&'static str, usize)> = table
                .iter()
                .filter(|(_, f)| *f == family)
                .map(|(variant, _)| {
                    (
                        *variant,
                        kernels.iter().filter(|k| k.name == *variant).count(),
                    )
                })
                .collect();
            FamilyLaunches {
                family,
                variants,
                base: own.len(),
                base_grid_x: own,
            }
        })
        .filter(|f| f.total() > 0)
        .collect();
    VariantCensus { families }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // Destroyed under the context it was captured in; an error is kept on
        // that context.
        self.ctx.record_err(self.ctx.bind_to_thread());
        // SAFETY: both handles were created in `capture` and are destroyed
        // exactly once here; the exec first, then the template it came from.
        let (exec, graph) = unsafe {
            (
                sys::cuGraphExecDestroy(self.exec),
                sys::cuGraphDestroy(self.graph),
            )
        };
        self.ctx.record_err(driver(exec));
        self.ctx.record_err(driver(graph));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Branch, FLAG_WAIT_OPS, Graph, HostFlags, KernelNode, NodeInfo, StagedRows, Waits,
        capturing, census_over, cu, histogram, in_place_flags, variant_census,
    };
    use crate::DeviceBufferRaw;
    use crate::{DeviceTensor, Gpu, GpuError, Q8Act, capsync};
    use cuda_core::{CudaStream, DeviceBuffer, PinnedHostBuffer, sys};
    use std::ffi::c_void;
    use std::panic::AssertUnwindSafe;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A census counts the one-column and narrow variants under the entry they equal bit for bit,
    /// and every other entry under its own name. Mutant: `nvfp4_gemv1` listed as itself.
    #[test]
    fn a_shape_chosen_variant_counts_as_its_family() {
        let node = |name: &str| KernelNode {
            name: name.to_string(),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            words: Vec::new(),
        };
        for (name, family) in [
            ("rms_norm_narrow", "rms_norm"),
            ("gated_join_narrow", "gated_join"),
            ("nvfp4_gemv1", "nvfp4_gemv"),
            ("rms_norm", "rms_norm"),
            ("nvfp4_gemv", "nvfp4_gemv"),
            ("nvfp4_gate_up_silu", "nvfp4_gate_up_silu"),
            ("gated_join_sum", "gated_join_sum"),
        ] {
            assert_eq!(node(name).family(), family, "{name}");
        }
    }

    /// A signature's slices are its pairs of 8-byte parameters: a 4-byte scalar and a fault sink between them are none.
    /// Mutant: the size left out of the match (the sink's first word is then a slice's address).
    #[test]
    fn a_slice_is_two_parameters() {
        let (word, slice) = (|w: u64| (8, vec![w]), |p: &[(u64, u64)]| p.to_vec());
        let scalar = (4, Vec::new());
        let sink = (16, vec![0xa0, 7]);
        let p = [
            word(0x1000),
            word(64),
            word(0x2000),
            word(0),
            scalar.clone(),
            sink,
            word(0x3000),
            word(5),
            scalar,
        ];
        assert_eq!(
            super::slices_in(&p),
            slice(&[(0x1000, 64), (0x2000, 0), (0x3000, 5)])
        );
        assert_eq!(
            super::slices_in(&[(12, vec![1]), word(2), word(3)]),
            [(2, 3)]
        );
    }

    /// A kernel node of entry `name` over `grid_x` blocks.
    fn launch(name: &str, grid_x: u32) -> NodeInfo {
        NodeInfo {
            kind: sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL,
            host_sync: None,
            kernel: Some(KernelNode {
                name: name.to_string(),
                grid: [grid_x, 1, 1],
                block: [256, 1, 1],
                words: Vec::new(),
            }),
        }
    }

    /// A step's launches: a norm over one row and over 32 (the second one wide), six narrow norms,
    /// three narrow joins, one-column gemvs and a node that is no kernel.
    fn step_nodes() -> Vec<NodeInfo> {
        let mut nodes = vec![
            launch("rms_norm", 1),
            launch("rms_norm", 32),
            launch("add", 1),
        ];
        nodes.extend((0..6).map(|_| launch("rms_norm_narrow", 1)));
        nodes.extend((0..3).map(|_| launch("gated_join_narrow", 1)));
        nodes.extend((0..2).map(|_| launch("nvfp4_gemv1", 832)));
        nodes.push(NodeInfo {
            kind: sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST,
            host_sync: Some(0),
            kernel: None,
        });
        nodes
    }

    /// The histogram counts a variant under its family and every other entry under its name, and a
    /// node that is no kernel in none. Mutant: the fold counts `k.name`.
    #[test]
    fn the_histogram_folds_a_variant_into_its_family() {
        let h = histogram(&step_nodes());
        let got: Vec<(&str, usize)> = h.iter().map(|(k, n)| (k.as_str(), *n)).collect();
        assert_eq!(
            got,
            [
                ("add", 1),
                ("gated_join", 3),
                ("nvfp4_gemv", 2),
                ("rms_norm", 8)
            ]
        );
    }

    /// The census names each family's own launches and each variant's, prints them as the gates do,
    /// and answers the narrow clauses' questions: the own entry's launches over at most 16 rows is
    /// the one wide launch of a row, the 32-row launch being no narrow candidate. Mutants: a
    /// variant counted in `base`; `base_within_rows` counting every own launch.
    #[test]
    fn the_census_splits_a_family_into_its_entries() {
        let c = variant_census(&step_nodes());
        assert_eq!(
            c.to_string(),
            "rms_norm=8 [rms_norm_narrow 6, base 2] gated_join=3 [gated_join_narrow 3, base 0] \
             nvfp4_gemv=2 [nvfp4_gemv1 2, base 0]"
        );
        assert_eq!((c.base("rms_norm"), c.variant("rms_norm_narrow")), (2, 6));
        assert_eq!(c.base_within_rows("rms_norm", 16), 1);
        assert_eq!(c.base_within_rows("rms_norm", 32), 2);
        assert_eq!((c.base("gated_join"), c.base("nvfp4_gemv")), (0, 0));
        assert_eq!(c.variant("nvfp4_gemv1"), 2);
        assert!(c.family("add").is_none() && c.base("add") == 0);
        assert!(variant_census(&[launch("add", 1)]).families.is_empty());
        assert_eq!(variant_census(&[]).to_string(), "");
    }

    /// A family whose rows are not adjacent in the table is one entry of the census, its variants
    /// in table order. Mutant: the families deduplicated unsorted (`a` twice).
    #[test]
    fn a_family_with_rows_apart_in_the_table_is_one_entry() {
        let table = [("a_narrow", "a"), ("b_narrow", "b"), ("a_quad", "a")];
        let nodes = [
            launch("a_quad", 1),
            launch("b_narrow", 1),
            launch("a", 4),
            launch("a_narrow", 1),
            launch("a_narrow", 1),
        ];
        let c = census_over(&table, &nodes);
        let families: Vec<&str> = c.families.iter().map(|f| f.family).collect();
        assert_eq!(families, ["a", "b"]);
        assert_eq!(
            c.to_string(),
            "a=4 [a_narrow 2, a_quad 1, base 1] b=1 [b_narrow 1, base 0]"
        );
    }

    /// Memory the card and the CPU both read is write-combined on an
    /// integrated device alone: on a card across PCIe the CPU's reads of
    /// such pages go uncached.
    #[test]
    fn read_in_place_is_write_combined_on_an_integrated_device_alone() {
        assert_eq!(
            in_place_flags(true),
            sys::CU_MEMHOSTALLOC_WRITECOMBINED,
            "an integrated device"
        );
        assert_eq!(in_place_flags(false), 0, "a card across PCIe");
    }

    /// A captured wait on a flag holds the copy behind it until the host
    /// raises the flag: the graph is launched before the host writes the
    /// staging, the host sleeps, writes it and raises, and the copy lands
    /// what the host wrote after the launch. A replay after a clear waits
    /// again. Without the wait the copy reads the staging as it was at the
    /// launch.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_host_flag_holds_a_copy_until_raised() {
        const N: usize = 1024;
        let (ctx, stream) = capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let flags = HostFlags::new(&ctx, 2).expect("two host flags");
        let mut staging = PinnedHostBuffer::<u32>::zeroed(&ctx, N).expect("pinned staging");
        let dst = DeviceBuffer::<u32>::zeroed(&stream, N).expect("a device buffer");
        stream
            .synchronize()
            .expect("the allocation lands before capture");
        let src = staging.as_ptr();
        let graph = Graph::capture(&stream, |s| {
            flags.enqueue_wait(s, 1)?;
            // SAFETY: `src` is the pinned staging of N words, `dst` a device
            // buffer of N words; both outlive every launch below.
            let rc = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst.cu_deviceptr(),
                    src.cast(),
                    N * size_of::<u32>(),
                    s.cu_stream(),
                )
            };
            cu(rc, "cuMemcpyHtoDAsync_v2")
        })
        .expect("the capture");
        let nodes = graph.nodes().expect("the node list");
        assert_eq!(nodes.len(), 2, "{nodes:?}");
        assert_eq!(
            nodes[0].kind,
            sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP,
            "{nodes:?}"
        );
        for round in 1..=2u32 {
            flags.clear(1).expect("clear");
            graph.launch(&stream).expect("a launch");
            std::thread::sleep(Duration::from_millis(20));
            for (i, w) in staging.as_mut_slice().iter_mut().enumerate() {
                *w = round * 0x1000_0000 + i as u32;
            }
            flags.raise(1).expect("raise");
            stream.synchronize().expect("the replay");
            let got = dst.to_host_vec(&stream).expect("readback");
            let want: Vec<u32> = (0..N as u32).map(|i| round * 0x1000_0000 + i).collect();
            let stale = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(
                stale, 0,
                "round {round}: {stale} of {N} words are not what the host wrote after the \
                 launch — the copy ran before the flag was raised"
            );
        }
        assert!(!flags.raised(0).expect("flag 0"), "flag 0 was never raised");
        assert_eq!(FLAG_WAIT_OPS, 1);
    }

    /// A row the host writes after the launch arrives where the graph reads
    /// it: the captured arrival of row 1 of two (the wait, the copy to value
    /// `AT` on) is launched, the host sleeps, then writes and delivers the
    /// row, and the buffer holds what the host wrote after the launch from
    /// `AT` on and nothing around it. A replay after a clear waits again. A
    /// write that fails is returned and raises the flag all the same: the
    /// replay ends. A row past the staging and a copy past the buffer are
    /// refused by name before anything is enqueued. Without the wait the
    /// copy reads the staging as it stood at the launch.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_staged_row_arrives_after_the_launch() {
        crate::checkpoint::hold::require_serial_pass("graph::tests (a staged row)");
        const W: usize = 4096;
        const AT: usize = 5;
        let (ctx, stream) = capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut rows =
            StagedRows::<f32>::new(&ctx, 2, W, "cuMemAllocHost (test)").expect("two staged rows");
        let mut dst = DeviceBuffer::<f32>::zeroed(&stream, AT + W + 7).expect("a device buffer");
        stream
            .synchronize()
            .expect("the allocation lands before capture");
        let graph =
            Graph::capture(&stream, |s| rows.enqueue(s, 1, &mut dst, AT)).expect("the capture");
        for round in 1..=2usize {
            rows.clear(1).expect("clear");
            graph.launch(&stream).expect("a launch");
            std::thread::sleep(Duration::from_millis(20));
            let want: Vec<f32> = (0..W).map(|i| (round * W + i) as f32).collect();
            rows.deliver(1, |row| {
                row.copy_from_slice(&want);
                Ok(())
            })
            .expect("the delivery");
            stream.synchronize().expect("the replay");
            let got = dst.to_host_vec(&stream).expect("readback");
            let stale = got[AT..AT + W]
                .iter()
                .zip(&want)
                .filter(|(g, w)| g != w)
                .count();
            assert_eq!(
                stale, 0,
                "round {round}: {stale} of {W} values are not what the host delivered after \
                 the launch"
            );
            let around = got[..AT].iter().chain(&got[AT + W..]);
            assert!(
                around.copied().all(|v| v == 0.0),
                "round {round}: around the row"
            );
        }
        rows.clear(1).expect("clear");
        graph.launch(&stream).expect("a launch");
        let failed = rows.deliver(1, |_| {
            Err(GpuError::state(
                "hw_held_a_staged_row_arrives_after_the_launch",
                "a failed write",
            ))
        });
        assert!(failed.is_err(), "a failed write is returned");
        stream
            .synchronize()
            .expect("the replay ends: the flag is raised on a failed write too");
        assert!(rows.deliver(2, |_| Ok(())).is_err(), "row 2 of two");
        assert!(
            rows.enqueue(&stream, 1, &mut dst, AT + 8).is_err(),
            "a copy past the buffer"
        );
        let nodes = graph.nodes().expect("the node list");
        assert_eq!(nodes.len(), 2, "{nodes:?}");
    }

    /// The host function the test graph records. The graph is never
    /// launched, so it never runs.
    unsafe extern "C" fn nothing(_: *mut c_void) {}

    /// A structure gate pins "no host node" by counting the nodes `nodes`
    /// reports as `CU_GRAPH_NODE_TYPE_HOST`; that count means something only
    /// if a captured host function does come back as one. A memset and a
    /// host function, captured: two nodes, exactly one of them a host node
    /// carrying its sync mode.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_nodes_report_a_captured_host_function() {
        let (_ctx, stream) = capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut buf = DeviceBuffer::<u32>::zeroed(&stream, 64).expect("a device buffer");
        stream
            .synchronize()
            .expect("the allocation lands before capture");
        let graph = Graph::capture(&stream, |s| {
            buf.zero_raw(s)?;
            // SAFETY: `s` is the live stream being captured; `nothing` takes
            // any pointer and never reads it, and the graph is never launched.
            let rc = unsafe {
                sys::cuLaunchHostFunc(s.cu_stream(), Some(nothing), std::ptr::null_mut())
            };
            cu(rc, "cuLaunchHostFunc")
        })
        .expect("the capture");
        let nodes = graph.nodes().expect("the node list");
        let host: Vec<_> = nodes
            .iter()
            .filter(|n| n.kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST)
            .collect();
        assert_eq!(nodes.len(), 2, "{nodes:?}");
        assert_eq!(host.len(), 1, "{nodes:?}");
        assert!(host[0].host_sync.is_some(), "{nodes:?}");
        assert!(nodes.iter().all(|n| n.kernel.is_none()), "{nodes:?}");
        assert!(
            nodes
                .iter()
                .any(|n| n.kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMSET),
            "{nodes:?}"
        );
    }

    /// The fork of `hw_a_fork_left_open_runs_on_until_its_rejoin`, written out: main 0, 2, 4, 5 and the branch's 1 and
    /// 3, of which main meets 1 and rejoins 3. Mutants: [`Waits::orders`] over one edge alone; `beside` counting one
    /// side; the last node without the rejoin's edge.
    #[test]
    fn a_node_waits_for_what_a_path_of_edges_leads_from() {
        let mut waits = Waits {
            from: vec![vec![], vec![0], vec![0], vec![1], vec![2, 1], vec![4, 3]],
        };
        assert!(waits.orders(0, 5) && waits.orders(1, 4) && waits.orders(3, 5));
        assert!(!waits.orders(3, 4) && !waits.orders(4, 3) && !waits.orders(5, 0));
        assert!(!waits.orders(2, 2), "a node does not wait for itself");
        let beside = |w: &Waits| (0..6).map(|n| w.beside(n)).collect::<Vec<_>>();
        assert_eq!(beside(&waits), [0, 1, 2, 2, 1, 0]);
        assert_eq!(waits.longest(), Some(4));
        // Without the rejoin nothing waits for the branch's last node.
        waits.from[5] = vec![4];
        assert!(!waits.orders(3, 5));
        assert_eq!(beside(&waits), [0, 1, 2, 3, 1, 1]);
        waits.from[0] = vec![5];
        assert_eq!(waits.longest(), None, "a ring");
    }

    /// A fork met and left open: main's next node waits for what the branch
    /// held at the meet and runs beside what it takes after it, until the
    /// rejoin. A second fork is refused by name while one is left open, so is
    /// a rejoin of none, and a walk dropped with one open joins it. Mutants:
    /// the meet left out of [`Forked::meet`] (an edge less); the drop of
    /// [`WalkBranch`] left out (the last fork is refused).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_fork_left_open_runs_on_until_its_rejoin() {
        let (_ctx, stream) = capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut branch = Branch::new(Arc::clone(&stream)).expect("a branch");
        let mut on_main = DeviceBuffer::<u32>::zeroed(&stream, 64).expect("a device buffer");
        let mut first = DeviceBuffer::<u32>::zeroed(&stream, 64).expect("a device buffer");
        let mut beside = DeviceBuffer::<u32>::zeroed(&stream, 64).expect("a device buffer");
        stream
            .synchronize()
            .expect("the allocations land before capture");
        let mut walk = |s: &CudaStream, branch: &mut Branch, whole: bool| {
            let mut branch = branch.walk();
            on_main.zero_raw(s)?;
            let fork = branch.fork()?;
            first.zero_raw(fork.stream())?;
            on_main.zero_raw(s)?;
            fork.meet()?;
            beside.zero_raw(fork.stream())?;
            fork.leave();
            assert!(branch.fork().is_err(), "a fork beside one left open");
            on_main.zero_raw(s)?;
            if whole {
                branch.rejoin()?;
                assert!(branch.rejoin().is_err(), "a rejoin of no fork");
                on_main.zero_raw(s)?;
            }
            Ok(())
        };
        // main 1, then first beside main 2, then beside beside main 3, main 4.
        let graph = Graph::capture(&stream, |s| walk(s, &mut branch, true)).expect("a capture");
        assert_eq!(graph.node_count(), 6, "the captured nodes");
        assert_eq!(graph.span().expect("the span"), 4, "two pairs side by side");
        assert_eq!(edge_count(&graph), 7, "the meet's edge among them");
        let beside = |graph: &Graph| {
            let waits = graph.waits().expect("the waits");
            let mut beside: Vec<usize> = (0..graph.node_count()).map(|n| waits.beside(n)).collect();
            beside.sort_unstable();
            beside
        };
        assert_eq!(beside(&graph), [0, 0, 1, 1, 2, 2], "the forks' nodes");
        // A walk that ends before its rejoin leaves the capture whole and the branch free.
        let cut = Graph::capture(&stream, |s| walk(s, &mut branch, false)).expect("a capture");
        assert_eq!(cut.node_count(), 5, "the nodes of a walk cut short");
        assert_eq!(beside(&cut), [0, 1, 1, 2, 2], "no node joins them");
        branch
            .fork()
            .expect("a free branch")
            .join()
            .expect("a join");
    }

    /// Edges of `graph`.
    fn edge_count(graph: &Graph) -> usize {
        let mut n = 0usize;
        // SAFETY: `graph.graph` is the live template; with null arrays the
        // call writes the count alone.
        let rc = unsafe {
            sys::cuGraphGetEdges_v2(
                graph.graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut n,
            )
        };
        cu(rc, "cuGraphGetEdges_v2").expect("the edges");
        n
    }

    /// A branch forked three times in one capture is three parallel paths:
    /// each fork's work depends on its fork point alone, and it and main's
    /// node beside it lead into one join point, the next round's fork point.
    /// A branch that kept its node of the round before as a dependency would
    /// carry one edge more on every fork after the first. The middle round
    /// drops its fork instead of joining it, and the drop records the join.
    /// The span counts one of each round's two parallel nodes.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_branch_forks_one_at_a_time_from_its_fork_point() {
        const ROUNDS: usize = 3;
        const CAP: usize = 64;
        let (_ctx, stream) = capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut branch = Branch::new(Arc::clone(&stream)).expect("a branch");
        let mut on_main = DeviceBuffer::<u32>::zeroed(&stream, 64).expect("a device buffer");
        let mut beside = DeviceBuffer::<u32>::zeroed(&stream, 64).expect("a device buffer");
        stream
            .synchronize()
            .expect("the allocations land before capture");
        let graph = Graph::capture(&stream, |s| {
            on_main.zero_raw(s)?;
            for r in 0..ROUNDS {
                let fork = branch.fork()?;
                beside.zero_raw(fork.stream())?;
                on_main.zero_raw(s)?;
                if r == 1 {
                    drop(fork);
                } else {
                    fork.join()?;
                }
                on_main.zero_raw(s)?;
            }
            Ok(())
        })
        .expect("the capture");
        let mut from = [std::ptr::null_mut(); CAP];
        let mut to = [std::ptr::null_mut(); CAP];
        let mut n = CAP;
        // SAFETY: `graph.graph` is the live template and both arrays hold
        // `n` slots; the call writes at most `n` edges and their count.
        let rc = unsafe {
            sys::cuGraphGetEdges_v2(
                graph.graph,
                from.as_mut_ptr(),
                to.as_mut_ptr(),
                std::ptr::null_mut(),
                &mut n,
            )
        };
        cu(rc, "cuGraphGetEdges_v2").expect("the edges");
        assert_eq!(graph.node_count(), 1 + 3 * ROUNDS, "the captured nodes");
        assert_eq!(
            graph.span().expect("the span"),
            1 + 2 * ROUNDS,
            "a round's two parallel nodes add one to the span"
        );
        assert_eq!(
            n,
            4 * ROUNDS,
            "{n} edges for {ROUNDS} rounds, want 4 a round"
        );
        let edges: Vec<_> = from.into_iter().zip(to).take(n).collect();
        let deps = |v| -> Vec<_> {
            let mut d: Vec<_> = edges.iter().filter(|e| e.1 == v).map(|e| e.0).collect();
            d.sort();
            d
        };
        let dependents = |v| -> Vec<_> {
            let mut d: Vec<_> = edges.iter().filter(|e| e.0 == v).map(|e| e.1).collect();
            d.sort();
            d
        };
        let mut point = edges
            .iter()
            .map(|e| e.0)
            .find(|&v| deps(v).is_empty())
            .expect("main's first node");
        for r in 0..ROUNDS {
            let paths = dependents(point);
            assert_eq!(paths.len(), 2, "round {r}: the fork point starts two paths");
            for &v in &paths {
                assert_eq!(
                    deps(v),
                    [point],
                    "round {r}: a path depends on its fork point alone"
                );
            }
            let join = dependents(paths[0]);
            assert_eq!(
                join,
                dependents(paths[1]),
                "round {r}: both paths lead into one node"
            );
            let [join] = join[..] else {
                panic!(
                    "round {r}: the paths lead into {} nodes, want one",
                    join.len()
                );
            };
            assert_eq!(
                deps(join),
                paths,
                "round {r}: the join point waits on the two paths alone"
            );
            point = join;
        }
    }

    /// The step shape of the capture tests below: one [`ROWS`] × [`K`] Q4_K
    /// weight against one f32 column.
    const K: usize = 2048;
    const ROWS: usize = 2048;

    /// `rows` Q4_K rows of `n_sb` super-blocks as u32 words, from a
    /// fixed-seed xorshift64: word 0 of each super-block carries `d` and
    /// `dmin` as positive normal f16 (no NaN or Inf enters), and any pattern
    /// of the other 35 words is a valid Q4_K block. `seed` must be nonzero.
    fn q4k_words(rows: usize, n_sb: usize, seed: u64) -> Vec<u32> {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let half = |r: u64| -> u32 { ((1 + (r % 9) as u32) << 10) | ((r >> 32) as u32 & 0x3ff) };
        let mut out = Vec::with_capacity(rows * n_sb * 36);
        for _ in 0..rows * n_sb {
            let (d, dmin) = (half(next()), half(next()));
            out.push(d | (dmin << 16));
            for _ in 1..36 {
                out.push((next() >> 32) as u32);
            }
        }
        out
    }

    /// Resident weight, column, q8_1 scratch and output of a two-kernel
    /// sequence: quantize the column, then the Q4_K gemv over it.
    struct Step {
        w: DeviceTensor<u32>,
        x: DeviceBuffer<f32>,
        act: Q8Act,
        y: DeviceBuffer<f32>,
    }

    impl Step {
        fn new(gpu: &Gpu) -> Step {
            let s = gpu.stream();
            let n_sb = K / 256;
            let words = q4k_words(ROWS, n_sb, 0x9e37_79b9_7f4a_7c15);
            let w = DeviceTensor::upload(s, &words, ROWS, 36 * n_sb).expect("the weight");
            let x: Vec<f32> = (0..K).map(|i| (i * 37 % 97) as f32 / 48.0 - 1.0).collect();
            let x = DeviceBuffer::from_host(s, &x).expect("the column");
            let act = Q8Act::with_k(s, 1, K).expect("the q8_1 scratch");
            let y = DeviceBuffer::<f32>::zeroed(s, ROWS).expect("the output");
            s.synchronize()
                .expect("the uploads land before any capture");
            Step { w, x, act, y }
        }

        fn enqueue(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
            gpu.enqueue_quantize_q8_1(&self.x, &mut self.act)?;
            gpu.enqueue_gemv_q4k(&self.w, &self.act, &mut self.y)
        }

        /// The sequence enqueued eagerly: what it wrote to `y`.
        fn eager(&mut self, gpu: &Gpu) -> Vec<f32> {
            self.enqueue(gpu).expect("the eager sequence");
            gpu.stream().synchronize().expect("the eager run");
            let y = self.y.to_host_vec(gpu.stream()).expect("readback");
            assert!(
                y.iter().all(|v| v.is_finite()) && y.iter().any(|&v| v != 0.0),
                "the eager output is not finite and nonzero, so a replay that runs nothing \
                 could match it"
            );
            y
        }

        /// `y` zeroed, the sequence captured and replayed once: the graph's
        /// node count and what the replay wrote.
        fn replayed(&mut self, gpu: &Gpu) -> (usize, Vec<f32>) {
            let s = gpu.stream();
            self.y.zero_raw(s).expect("zero y");
            s.synchronize().expect("the zero lands before the capture");
            let graph = gpu.capture(|_| self.enqueue(gpu)).expect("the capture");
            graph.launch(s).expect("a replay");
            s.synchronize().expect("the replay");
            (graph.node_count(), self.y.to_host_vec(s).expect("readback"))
        }

        /// A capture of the sequence records its two launches and replays
        /// `eager` bit for bit; `after` names what ran on the stream before.
        fn assert_replays(&mut self, gpu: &Gpu, eager: &[f32], after: &str) {
            let (nodes, got) = self.replayed(gpu);
            assert_eq!(
                nodes, 2,
                "after {after}: the capture recorded {nodes} nodes"
            );
            let off = eager
                .iter()
                .zip(&got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                off, 0,
                "after {after}: {off} of {ROWS} replayed outputs differ from the eager bits"
            );
        }
    }

    /// Eager = replay: the two-kernel sequence captured into a graph records
    /// two nodes, and one replay over a zeroed output writes the bytes the
    /// same sequence enqueued eagerly wrote — the same launches on the same
    /// addresses.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_two_kernel_capture_replays_the_eager_bytes() {
        let gpu = Gpu::new().expect("a Gpu on device 0");
        let mut step = Step::new(&gpu);
        let eager = step.eager(&gpu);
        step.assert_replays(&gpu, &eager, "an eager run");
    }

    /// `nodes` names each kernel node's entry and geometry in the order the
    /// launches were enqueued: the two-kernel sequence comes back as the
    /// quantizer (one warp per half super-block of the one column, eight
    /// warps per block of 256 threads) and then the Q4_K gemv (eight rows per
    /// block of 256 threads).
    /// A structure gate that compares launch lists by name reads this order.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_nodes_name_each_kernel_in_enqueue_order() {
        let gpu = Gpu::new().expect("a Gpu on device 0");
        let mut step = Step::new(&gpu);
        let graph = gpu.capture(|_| step.enqueue(&gpu)).expect("the capture");
        let got: Vec<(String, [u32; 3], [u32; 3])> = graph
            .nodes()
            .expect("the node list")
            .into_iter()
            .map(|n| {
                let k = n.kernel.expect("every node of the sequence is a kernel");
                (k.name, k.grid, k.block)
            })
            .collect();
        // PIN(2026-12-09): #1300 (735102192) made the quantizer one warp per 128-value block,
        // eight warps per 256-thread block (`Gpu::quantize_q8_1_cols_at_`:
        // `LaunchConfig1D::new(grid.div_ceil(8), 256, 0)` over `grid` = `m * n_sb * 2` blocks), so
        // the one column's `2 * (K / 256)` = 16 blocks launch as 2 blocks of 256 threads. Before
        // it the pin read [16, 1, 1] x [32, 1, 1], one 32-thread block per quant block.
        const QUANT_WARPS_PER_BLOCK: u32 = 8;
        let quant_grid = u32::try_from(2 * (K / 256))
            .expect("fits")
            .div_ceil(QUANT_WARPS_PER_BLOCK);
        let gemv_grid = u32::try_from(ROWS / 8).expect("fits");
        let want = [
            (
                "q3k_quantize_q8_1".to_owned(),
                [quant_grid, 1, 1],
                [32 * QUANT_WARPS_PER_BLOCK, 1, 1],
            ),
            (
                if gpu.row_prefetch() {
                    "q4k_gemv_prefetch"
                } else {
                    "q4k_gemv"
                }
                .to_owned(),
                [gemv_grid, 1, 1],
                [256, 1, 1],
            ),
        ];
        assert_eq!(got.len(), want.len(), "node list {got:?}");
        if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
            panic!(
                "node {i}: expected {:?}, got {:?} (whole list {got:?})",
                want[i], got[i]
            );
        }
    }

    /// A capture body that returns `Err` or panics ends the capture it ran
    /// in: the error or the panic comes back to the caller, the stream is not
    /// left capturing, and the next capture on it records the two nodes and
    /// replays the eager bytes. The test owns its `Gpu` and so its stream;
    /// the context is the device's primary one, shared with every test of
    /// this binary, and a hw test that runs after this one inherits it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_capture_body_that_fails_or_panics_leaves_the_stream_capturable() {
        let gpu = Gpu::new().expect("a Gpu on device 0");
        let mut step = Step::new(&gpu);
        let eager = step.eager(&gpu);

        let failed = gpu.capture(|_| {
            step.enqueue(&gpu)?;
            Err(GpuError::state("graph test", "injected body failure"))
        });
        assert!(
            matches!(
                failed,
                Err(GpuError::State {
                    missing: "injected body failure",
                    ..
                })
            ),
            "the body's own error does not come back from the capture"
        );
        assert!(
            !capturing(gpu.stream()).expect("the capture status"),
            "the stream is still capturing after a body that returned Err"
        );
        step.assert_replays(&gpu, &eager, "a body that returned Err");

        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            gpu.capture(|_| -> Result<(), GpuError> {
                step.enqueue(&gpu)?;
                panic!("injected body panic")
            })
        }));
        let payload = panicked
            .err()
            .expect("the body's panic does not reach the caller");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"injected body panic"),
            "the caller's panic is not the body's"
        );
        assert!(
            !capturing(gpu.stream()).expect("the capture status"),
            "the stream is still capturing after a body that panicked"
        );
        step.assert_replays(&gpu, &eager, "a body that panicked");
    }

    /// How long a race test's capture body holds the window open for thread
    /// B: B's path from the signal to the context-wide synchronize of a
    /// fresh handle's first stream is two handle creations and a priority
    /// query — the synchronize is the first thing a fresh handle does after
    /// its constructor — so this bound covers it many times over, and B
    /// reaches its synchronize while the capture is still open on code that
    /// does not hold it out. It cannot pass red-side on the wait alone: the
    /// capture closes before B's answer only on this timeout, and B always
    /// gets here first. On code that does hold B out (the owner's exclusive
    /// side), the timeout is what the green path pays.
    const RACE_WAIT: Duration = Duration::from_secs(5);

    /// A one-entry PTX module the naming test JIT-loads inside another
    /// thread's capture: the smallest load that reaches the driver's module
    /// path. Its target is at or below every card the gates run on, so the
    /// JIT accepts it everywhere.
    const NOP_PTX: &[u8] = b"\
        .version 7.0\n\
        .target sm_80\n\
        .address_size 64\n\
        .visible .entry capsync_probe_nop()\n\
        {\n\
        \tret;\n\
        }\n";

    /// A fresh handle's first stream waits for a capture on its device:
    /// while thread A captures, thread B opens a second `Gpu`, and B's
    /// open, A's capture and the capture's replay all succeed — the
    /// context-wide synchronize a fresh handle's first stream runs cannot
    /// land inside the capture. The outcome is pinned whole (both sides
    /// succeed), not the mechanism.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_capsync_race_fresh_first_stream_waits_for_a_capture() {
        let gpu = Gpu::new().expect("a Gpu on device 0");
        let mut step = Step::new(&gpu);
        let eager = step.eager(&gpu);
        let (opened_tx, opened_rx) = mpsc::channel::<Result<(), String>>();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        // A `Gpu` never crosses threads: B opens it, drops it and sends only
        // the answer.
        let b = std::thread::spawn(move || {
            go_rx
                .recv_timeout(RACE_WAIT * 2)
                .expect("A signals inside its capture");
            let opened = match Gpu::with_device(0) {
                Ok(_gpu) => Ok(()),
                Err(e) => Err(e.to_string()),
            };
            opened_tx.send(opened).expect("A still collects the open");
        });
        let graph = gpu
            .capture(|_| {
                step.enqueue(&gpu)?;
                go_tx.send(()).expect("B waits for the signal");
                // B answers inside the capture only when nothing held it
                // back; held out, it answers once this capture has ended,
                // and the wait closes on its timeout either way.
                let _ = opened_rx.recv_timeout(RACE_WAIT);
                Ok(())
            })
            .expect("the capture with a second Gpu opening under it");
        assert_eq!(
            graph.node_count(),
            2,
            "the capture recorded what the body enqueued"
        );
        let opened = opened_rx
            .recv_timeout(RACE_WAIT)
            .expect("B finishes once the capture has ended");
        opened.expect("the second Gpu's open under the capture");
        b.join().expect("B does not panic");
        step.assert_replays(
            &gpu,
            &eager,
            "a capture raced by a fresh handle's first stream",
        );
    }

    /// The call that breaks a capture is the context-wide synchronize, not
    /// the work around it: a handle that already has its stream — made
    /// before the capture began — allocates a device buffer and JIT-loads
    /// a module inside the capture, and B's work, the capture and the
    /// replay all succeed, because no path either call takes synchronizes
    /// the whole context. The buffer and the module are dropped after the
    /// capture has ended, so their drops stay out of the claim.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_capsync_alloc_and_module_load_leave_a_capture_whole() {
        let gpu = Gpu::new().expect("a Gpu on device 0");
        let mut step = Step::new(&gpu);
        let eager = step.eager(&gpu);
        let (ctx, stream) = capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let (done_tx, done_rx) = mpsc::channel::<Result<(), String>>();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let (end_tx, end_rx) = mpsc::channel::<()>();
        let b = std::thread::spawn(move || {
            go_rx
                .recv_timeout(RACE_WAIT * 2)
                .expect("A signals inside its capture");
            let work: Result<_, GpuError> = (|| {
                // cuda-core's `DeviceBuffer::zeroed` allocates without binding
                // the stream's context, so this fresh thread binds it first
                // (docs/upstream/nvlabs-ledger.md); the bind is no
                // context-wide call.
                ctx.bind_to_thread()?;
                let bytes = DeviceBuffer::<u32>::zeroed(&stream, 4096)?;
                let module = ctx.load_module_from_image(NOP_PTX)?;
                Ok((bytes, module))
            })();
            let answer = match &work {
                Ok(_) => Ok(()),
                Err(e) => Err(e.to_string()),
            };
            done_tx.send(answer).expect("A still collects the work");
            // The buffer and module drop when this closure returns, which
            // the wait below holds past the capture's end: a drop is not
            // part of what this test claims is safe inside a capture.
            end_rx
                .recv_timeout(RACE_WAIT * 2)
                .expect("A ends its capture");
        });
        let graph = gpu
            .capture(|_| {
                step.enqueue(&gpu)?;
                go_tx.send(()).expect("B waits for the signal");
                // B holds no lock, so its answer lands inside the capture.
                done_rx
                    .recv_timeout(RACE_WAIT)
                    .expect("B's work needs no lock, so it answers inside")
                    .expect("B's allocation and module load inside the capture");
                Ok(())
            })
            .expect("the capture with an allocation and a module load under it");
        assert_eq!(
            graph.node_count(),
            2,
            "the capture recorded what the body enqueued"
        );
        end_tx.send(()).expect("B drops after the capture");
        b.join().expect("B does not panic");
        step.assert_replays(
            &gpu,
            &eager,
            "a capture raced by an allocation and a module load",
        );
    }
}
