//! Weights asked into L2 while the card waits for something else: a launch of prefetch hints over the lines of the weights
//! the launches behind the wait read first. No value is read or written, so a walk leaves the same bits with it and without.
//!
//! The lines are named once, at load ([`L2Asks::load`]): a front's weights cut into pieces of [`PIECE_LINES`] lines, one
//! block a piece, a thread of it a hint every 256th line. The launch ends when its hints are out, not when the lines are in:
//! the wait behind it is where they arrive. What a front asks for has to fit the card's L2 beside what the launches before
//! it still read, or the hints push each other out.

use crate::weights::DevWeight;
use crate::{Gpu, GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{kernel, launch_bounds, launch_contract, ptx_asm, thread};
use cuda_host::cuda_module;

/// Bytes of an L2 line.
const LINE: u64 = 128;
/// Lines a block asks for, four a thread.
const PIECE_LINES: u64 = 1024;
const THREADS: u32 = 256;

#[cuda_module]
mod l2_ask_kernels {
    use super::*;

    /// Block `b < n` asks L2 for piece `first + b` of `pieces`: pairs of a line's address and how many lines from it on.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (pieces.len() >= 2 * (first + n))
    )]
    pub fn l2_ask(pieces: &[u64], first: u32, n: u32) {
        let b = thread::blockIdx_x();
        if b >= n {
            return; // block-uniform
        }
        let at = 2 * (first + b) as usize;
        // SAFETY: at + 1 < 2·(first + n) <= pieces.len().
        let (line, lines) = unsafe { (*pieces.get_unchecked(at), *pieces.get_unchecked(at + 1)) };
        let mut l = u64::from(thread::threadIdx_x());
        while l < lines {
            let a = line + LINE * l;
            // SAFETY: a hint at a line that holds bytes of a resident weight ([`L2Asks::load`]'s contract), so it lies in a
            // mapped page; it reads nothing into a register and writes nothing.
            unsafe {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") a);
            }
            l += u64::from(THREADS);
        }
    }
}

/// The pieces of the runs `spans`, each of its bytes from a device address on: the address of a piece's first line and its
/// lines, every line that holds a byte of the run once.
fn pieces(spans: impl IntoIterator<Item = (u64, usize)>) -> Vec<[u64; 2]> {
    let mut out = Vec::new();
    for (at, bytes) in spans {
        let (mut line, end) = (at & !(LINE - 1), at + bytes as u64);
        while bytes > 0 && line < end {
            let lines = (end - line).div_ceil(LINE).min(PIECE_LINES);
            out.push([line, lines]);
            line += LINE * lines;
        }
    }
    out
}

/// The fronts a walk asks for, by their numbers, and the launch that asks.
pub struct L2Asks {
    module: l2_ask_kernels::LoadedModule,
    pieces: DeviceBuffer<u64>,
    /// Front `k`'s pieces are `at[k] .. at[k + 1]`.
    at: Vec<u32>,
}

impl L2Asks {
    /// The weights of `fronts`, in the order the launches read them, cut into pieces on the card. A front of no bytes is
    /// refused by name. Load-time only.
    ///
    /// # Safety
    /// The weights stay resident where they are as long as a launch, or a captured graph, asks for them.
    pub unsafe fn load(gpu: &Gpu, fronts: &[Vec<&DevWeight>]) -> Result<L2Asks, GpuError> {
        const WHAT: &str = "l2_ask::load";
        let mut all: Vec<u64> = Vec::new();
        let mut at = vec![0];
        for (k, front) in fronts.iter().enumerate() {
            let cut = pieces(front.iter().flat_map(|w| w.buffer_spans()));
            if cut.is_empty() {
                return Err(GpuError::shape(WHAT, format!("front {k} holds no weight")));
            }
            all.extend(cut.as_flattened());
            at.push(launch_u32(WHAT, "pieces", all.len() / 2)?);
        }
        if all.is_empty() {
            return Err(GpuError::shape(WHAT, "no front"));
        }
        // SAFETY: this package owns the embedded device bundle produced for the module above; the launcher checks its
        // launch contract.
        let module = unsafe { crate::shared_module!(l2_ask_kernels, gpu.context())? };
        Ok(L2Asks {
            module,
            pieces: DeviceBuffer::from_host(gpu.stream(), &all)?,
            at,
        })
    }

    /// Enqueue the ask for front `k`: one launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue(&self, stream: &CudaStream, k: usize) -> Result<(), GpuError> {
        let Some(&[first, end]) = self.at.get(k..k + 2) else {
            return Err(GpuError::shape(
                "l2_ask::enqueue",
                format!("front {k} of {}", self.at.len() - 1),
            ));
        };
        let n = end - first;
        let cfg = LaunchConfig1D::new(n, THREADS, 0);
        let prep = self.module.prepare_l2_ask(cfg)?;
        self.module.l2_ask(stream, &prep, &self.pieces, first, n)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceTensor;

    /// Every line that holds a byte of a run is in one piece, and no other line: runs on and off a line's start, of one
    /// byte, of a piece's lines exactly and one more, and an empty one. Mutants: the run's start not taken down to its
    /// line; the last line of a run left out where the run ends inside it.
    #[test]
    fn the_pieces_hold_a_runs_lines_once() {
        let full = (LINE * PIECE_LINES) as usize;
        for (at, bytes) in [
            (4096, 1),
            (4096, 128),
            (4096 + 120, 16),
            (1 << 21, full),
            (1 << 21, full + 1),
            ((1 << 21) + 64, 3 * full),
            (4096, 0),
        ] {
            let cut = pieces([(at, bytes)]);
            assert!(cut.iter().all(|p| (1..=PIECE_LINES).contains(&p[1])));
            let got: Vec<u64> = (cut.iter())
                .flat_map(|&[line, lines]| (0..lines).map(move |l| line + LINE * l))
                .collect();
            let want: Vec<u64> = (at / LINE..(at + bytes as u64).div_ceil(LINE))
                .filter(|_| bytes > 0)
                .map(|l| l * LINE)
                .collect();
            assert_eq!(got, want, "{bytes} bytes at {at}");
        }
    }

    /// The ask for a front of a line, a few lines and many pieces runs eager and as one node of a graph and leaves the
    /// weights' bytes as they were; a front past the last is refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_an_ask_reads_and_writes_nothing() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let weight = |rows: usize, k: usize| {
            let v: Vec<f32> = (0..rows * k).map(|i| i as f32).collect();
            let w = DeviceTensor::upload(stream, &v, rows, k).expect("a weight");
            (DevWeight::F32 { w, k }, v)
        };
        let held = [weight(1, 1), weight(3, 33), weight(1030, 1024)];
        let fronts: Vec<Vec<&DevWeight>> =
            vec![held.iter().map(|(w, _)| w).collect(), vec![&held[1].0]];
        // SAFETY: `held` outlives the asks.
        let asks = unsafe { L2Asks::load(&gpu, &fronts) }.expect("the asks");
        for k in 0..2 {
            asks.enqueue(stream, k).expect("an ask");
            let graph = gpu.capture(|s| asks.enqueue(s, k)).expect("its capture");
            assert_eq!(graph.node_count(), 1);
            graph.launch(stream).expect("a replay");
        }
        stream.synchronize().expect("their end");
        for (w, v) in &held {
            let DevWeight::F32 { w, .. } = w else {
                unreachable!("the weights above are F32");
            };
            assert_eq!(&w.buf().to_host_vec(stream).expect("a readback"), v);
        }
        let past = asks.enqueue(stream, 2).expect_err("no such front");
        assert!(past.to_string().contains("front 2 of 2"), "{past}");
    }
}
