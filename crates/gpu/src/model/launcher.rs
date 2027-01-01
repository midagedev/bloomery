//! The thread that issues a replay's `cuGraphLaunch` while the step's thread serves the replay.
//!
//! The call returns once the driver has submitted the whole chain, and the card runs what is submitted meanwhile: the
//! first host layer's go lands well inside the call. Issued on the step's thread, the call holds the service of that go
//! back by the rest of itself and the card waits. A [`Launcher`] issues it from a thread of its own, and the step's
//! thread goes straight into the first service's wait ([`Launcher::beside`]).
//!
//! It is the same graph on the same stream in the same order, so no value depends on the thread: every enqueue ahead of
//! the replay is made before the call is handed over, and none behind it before the call has answered.
//!
//! The thread is pinned to the nearest cpu to the step thread's that no other thread of the engine holds
//! ([`free_beside_caller`]): the SMT sibling of its core, whose caches the driver's state is warm in, unless a worker of
//! the pool or a helper of the load's has that. A step thread that floats, or a process whose every cpu is held, leaves
//! it no place: there is no launch thread, and the step's thread launches.
//!
//! A launch that fails raises a word the waiting service reads ([`Launcher::failed`]): that one ends at once, and the
//! replay's error is the launch's ([`crate::host::HostTier::watch_launch`] says what the tier makes of it).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use cuda_core::{CudaStream, sys};
use threads::beside::{Beside, BesideError};
use threads::helper::{Placement, caller_sibling, free_beside_caller};

use crate::graph::{Graph, cu};
use crate::host::page_hint::parse_flag;
use crate::{Gpu, GpuError};

/// The launch thread's lever.
const LAUNCH_THREAD: &str = "BLOOMERY_LAUNCH_THREAD";

/// Whether a replay with host services is launched on a thread of its own (`BLOOMERY_LAUNCH_THREAD`, read once; on
/// unset).
fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| parse_flag(LAUNCH_THREAD, std::env::var(LAUNCH_THREAD), true))
}

/// A launch thread of one stream, joined on drop.
pub(crate) struct Launcher {
    thread: Mutex<Beside>,
    failed: Arc<AtomicBool>,
}

impl Launcher {
    /// The launcher of `stream` beside the calling thread, which is the one that will serve its replays; `None` where
    /// there is no place for it or the lever is off. A line at the load says which.
    fn for_caller(stream: &Arc<CudaStream>) -> Result<Option<Launcher>, GpuError> {
        let place = match asked() {
            true => free_beside_caller(),
            false => Err("BLOOMERY_LAUNCH_THREAD is 0"),
        };
        let why = match place {
            Err(why) => why,
            Ok(at) => match Launcher::spawn(stream, Placement::Pin(at))? {
                (launcher, Some(cpu)) => {
                    let core = match caller_sibling() == Some(cpu) {
                        true => "the step's core",
                        false => "the step's core has no free cpu",
                    };
                    eprintln!("graph launch: on a thread of its own, cpu {cpu} ({core})");
                    return Ok(Some(launcher));
                }
                (_, None) => "the system refused it its cpu",
            },
        };
        eprintln!("graph launch: on the step's thread ({why})");
        Ok(None)
    }

    /// A launcher of `stream` placed as `at`, and the cpu it is pinned to.
    fn spawn(
        stream: &Arc<CudaStream>,
        at: Placement,
    ) -> Result<(Launcher, Option<usize>), GpuError> {
        let failed = Arc::new(AtomicBool::new(false));
        let (raised, own) = (Arc::clone(&failed), Arc::clone(stream));
        let thread = Beside::spawn("graph-launch", at, move || {
            own.context().bind_to_thread()?;
            Ok(move |exec: *mut ()| {
                // SAFETY: `beside_exec` hands over a live graph of this stream's context, or null, and holds it until
                // this call has answered; the context is current on this thread.
                let rc = unsafe { sys::cuGraphLaunch(exec.cast(), own.cu_stream()) };
                if rc != sys::cudaError_enum_CUDA_SUCCESS {
                    raised.store(true, Ordering::Release);
                }
                rc
            })
        })
        .map_err(|e| match e {
            BesideError::Helper(e) => GpuError::plan("Launcher::spawn", e),
            BesideError::Setup(source) => GpuError::Driver {
                op: Some("cuCtxSetCurrent (launch thread)"),
                source,
            },
        })?;
        let cpu = thread.cpu();
        let thread = Mutex::new(thread);
        Ok((Launcher { thread, failed }, cpu))
    }

    /// The word a failed launch raises, for the waits of the services it leaves without a go. It is lowered again once
    /// the failure is answered.
    pub(crate) fn failed(&self) -> &Arc<AtomicBool> {
        &self.failed
    }

    /// Launch `graph` on the launcher's stream from its thread and run `serve` meanwhile: what `serve` returned once
    /// the launch has answered, or the launch's error. `serve` enqueues nothing on the stream.
    ///
    /// A launch that does not answer once the service is done is a panic by name ([`Beside::run`]), and every later call
    /// is refused: what the driver holds is unknown.
    pub(crate) fn beside<R>(
        &self,
        graph: &Graph,
        serve: impl FnOnce() -> R,
    ) -> Result<R, GpuError> {
        // SAFETY: `graph` is borrowed until `beside_exec` returns, its launch answered.
        unsafe { self.beside_exec(graph.exec(), serve) }
    }

    /// [`Launcher::beside`] of a raw `exec`.
    ///
    /// # Safety
    ///
    /// `exec` is a live instantiated graph of the stream's context, or null, which the driver refuses, and stays alive
    /// until this returns or unwinds; past an unwind over a launch that did not answer, for as long as the process runs.
    unsafe fn beside_exec<R>(
        &self,
        exec: sys::CUgraphExec,
        serve: impl FnOnce() -> R,
    ) -> Result<R, GpuError> {
        // A service that unwound poisoned the lock with its launch answered: the thread takes the next one.
        let mut thread = self.thread.lock().unwrap_or_else(PoisonError::into_inner);
        if thread.lost() {
            return Err(GpuError::state(
                "Launcher::beside",
                "a launch thread whose last launch answered: reload the model",
            ));
        }
        let (served, rc) = thread.run(exec.cast(), serve);
        self.failed.store(false, Ordering::Relaxed);
        cu(rc, "cuGraphLaunch")?;
        Ok(served)
    }
}

impl Gpu {
    /// The thread that launches this card's served replays, made at the first call for the calling thread
    /// ([`Launcher::for_caller`]); `None` where the calling thread launches them itself. Load-time.
    pub(crate) fn start_launcher(&self) -> Result<Option<&Launcher>, GpuError> {
        if self.launcher.get().is_none() {
            let made = Launcher::for_caller(&self.stream)?;
            // Only the thread that steps the model captures, so nothing was made meanwhile.
            let _ = self.launcher.set(made);
        }
        Ok(self.launcher())
    }

    /// Whether this card's served replays are launched on a thread of their own, for a gate to hold that the path a
    /// server takes is the one it ran.
    #[must_use]
    pub fn launches_beside(&self) -> bool {
        self.launcher().is_some()
    }

    /// The thread [`Gpu::start_launcher`] made.
    pub(crate) fn launcher(&self) -> Option<&Launcher> {
        self.launcher.get()?.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::Launcher;
    use crate::tensor::fill_u32_async;
    use crate::{Gpu, GpuError};
    use cuda_core::DeviceBuffer;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};
    use threads::helper::Placement;

    /// A replay launched beside its service runs, in stream order with what is enqueued around it, and a launch that
    /// fails is the error a failed launch on the caller's own thread gives, its word raised while the service still
    /// waits and lowered after. Mutant: the word never raised leaves the service here waiting its two seconds out.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_launch_beside_its_service_answers_it() -> Result<(), GpuError> {
        let gpu = Gpu::new()?;
        let stream = gpu.stream();
        let (launcher, cpu) = Launcher::spawn(&gpu.stream, Placement::Float)?;
        assert_eq!(cpu, None, "a floating launcher");
        let mut words = DeviceBuffer::<u32>::zeroed(stream, 64)?;
        let graph = gpu.capture(|s| fill_u32_async(s, &mut words, (0, 32), 7))?;
        for round in 0..3 {
            fill_u32_async(stream, &mut words, (0, 64), round)?;
            let served = launcher.beside(&graph, || round)?;
            fill_u32_async(stream, &mut words, (16, 32), 9 + round)?;
            assert_eq!(served, round);
            let want: Vec<u32> = (0..64)
                .map(|i| match i {
                    0..16 => 7,
                    16..48 => 9 + round,
                    _ => round,
                })
                .collect();
            assert_eq!(words.to_host_vec(stream)?, want, "round {round}");
        }
        let null = std::ptr::null_mut();
        // SAFETY: null, which the driver refuses: no launch runs.
        let own = unsafe { crate::graph::launch_exec(null, stream.cu_stream()) }
            .expect_err("a null graph does not launch");
        let from = Instant::now();
        // SAFETY: as above.
        let beside = unsafe {
            launcher.beside_exec(null, || {
                while !launcher.failed().load(Ordering::Acquire) {
                    assert!(
                        from.elapsed() < Duration::from_secs(2),
                        "no word of the failure"
                    );
                    std::hint::spin_loop();
                }
            })
        }
        .expect_err("the launch's error is the replay's");
        assert_eq!(format!("{beside:?}"), format!("{own:?}"));
        assert!(!launcher.failed().load(Ordering::Acquire), "answered");
        launcher.beside(&graph, || ())?;
        stream.synchronize()?;
        Ok(())
    }
}
