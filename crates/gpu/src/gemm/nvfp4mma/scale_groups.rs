//! A probe of what the routed FP4 product pays L2 for its scales, in test builds alone.
//!
//! A step of a routed block is 12,288 bytes of codes and 1,536 of scales, and `gemm_nvfp4_mma` copies the
//! scales 4 bytes at a time: a row's two words of the step come out of one 32-byte sector of its plane and land
//! in two sectors of the stage. The L2 port then moves 13.8, 18.4 or 24.6 KB a step, as the L1 keeps the
//! sector for the row's next steps, a step pays one sector a row, or a sector for each (source, destination)
//! pair, which is what a 16-byte `cp.async` pays.
//!
//! The probe's entry is that kernel's body with the scales read from planes that hold eight rows' words of one
//! 64-value half side by side, by 16-byte copies: the same words to the same places, the same number of copy
//! instructions a warp, every load, MMA and store the same, and 13.8 KB a step under each of the three rules.

use super::native::product_body;
use super::*;
use crate::gemm::fp4_dense::tests::{Input, Matrix, Rig, words};
use crate::gemm::{Gemm32Args, GemmInput};
use std::time::Instant;

/// Rows, or columns in [`col_scale`] order, whose words stand side by side in a regrouped plane.
const GROUP: usize = 8;

#[expect(
    dead_code,
    reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
)]
#[cuda_module]
mod grouped {
    use super::*;

    /// `gemm_nvfp4_mma` over whole tiles of rows and columns and an even number of steps, its scale planes
    /// `we` and `ae` regrouped.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn gemm_nvfp4_mma_groups(
        wq: &[u32],
        we: &[u32],
        ws: &[f32],
        aq: &[u32],
        ae: &[u32],
        ag: &[f32],
        cols: &[u32],
        tiles: &[u32],
        ntiles: &[u32],
        rows: u32,
        steps: u32,
        slots: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let (wp, bp, sp, cp) = product_stages!();
        // SAFETY: the launch contract's 256 threads, and the block's own
        // shared stages and column words.
        unsafe {
            product_body::<_, true>(
                (wq, we, ws),
                (aq, ae, ag),
                (cols, tiles, ntiles),
                (rows, steps, slots, slot_div, row_tiles),
                &mut y,
                (wp, bp, sp, cp),
            )
        }
    }
}

/// The scale plane `e` of `steps` words a line, eight lines' words of a step side by side: line `line_of(p)`
/// at place `p`.
fn regroup(e: &[u32], steps: usize, line_of: impl Fn(usize) -> usize) -> Vec<u32> {
    let mut out = vec![0; e.len()];
    for p in 0..e.len() / steps {
        for k in 0..steps {
            out[(p / GROUP * steps + k) * GROUP + p % GROUP] = e[line_of(p) * steps + k];
        }
    }
    out
}

/// A regrouped plane holds each line's words once, and a tile's columns stand in the order the stage keeps
/// them ([`col_scale`] is its own inverse).
#[test]
fn a_regrouped_plane_holds_every_word_once() {
    let steps = 6;
    let e: Vec<u32> = (0..128 * steps as u32).collect();
    let column = |p: usize| p / 64 * 64 + col_scale(p % 64);
    let out = regroup(&e, steps, column);
    for c in 0..128 {
        let p = c / 64 * 64 + col_scale(c % 64);
        assert_eq!(column(p), c);
        for k in 0..steps {
            let at = (p / 8 * steps + k) * 8 + p % 8;
            assert_eq!(out[at], e[c * steps + k], "column {c} step {k}");
        }
    }
    let mut seen = out;
    seen.sort_unstable();
    assert!(seen.iter().enumerate().all(|(i, &w)| w as usize == i));
}

/// The two entries on the gate matrix of the Glimmer arms at a prompt unit's 2,048 columns (19,968 by 6,656):
/// the same bits, then the time of each, sixteen launches a graph, the arms in turn. The ratio is what the
/// scale copies' sectors cost (docs/cards/fp4-scale-sectors.card reads it).
#[test]
#[ignore = "a timed probe: needs a native FP4 card and the lease"]
fn hw_held_scale_copies_of_sixteen_bytes() -> Result<(), GpuError> {
    const LAUNCHES: usize = 16;
    const ROUNDS: usize = 8;
    assert_eq!(
        std::env::var("RUST_TEST_THREADS").as_deref(),
        Ok("1"),
        "a timed probe runs alone, in gate-gpu-lib's RUST_TEST_THREADS=1 pass"
    );
    let (rows, k, cols) = (19_968usize, 6_656usize, 2_048usize);
    let mut rig = Rig::new()?;
    rig.kernels.native.dense.on = false;
    let stream = rig.gpu.stream();
    let w = Matrix::random(stream, rows, k, &mut words(0x9e37_79b9_7f4a_7c15))?;
    let Input(act, route) = rig.input(cols, k)?;
    let planes = act.native.as_ref().expect("a native scratch");
    let steps = k / 64;
    let we = regroup(&w.1.buf().to_host_vec(stream)?, steps, |p| p);
    let ae = regroup(&planes.e.to_host_vec(stream)?, steps, |p| {
        p / 64 * 64 + col_scale(p % 64)
    });
    let we = DeviceBuffer::from_host(stream, &we)?;
    let ae = DeviceBuffer::from_host(stream, &ae)?;
    // SAFETY: this package owns the embedded device module.
    let module = unsafe { crate::shared_module!(grouped, rig.gpu.context())? };
    let row_tiles = (rows / TILE_ROWS) as u32;
    let grid = (cols / 64) as u32 * row_tiles;
    let mut y = [
        DeviceBuffer::<f32>::zeroed(stream, cols * rows)?,
        DeviceBuffer::<f32>::zeroed(stream, cols * rows)?,
    ];
    let [routed, grouped] = &mut y;
    let graphs = [
        rig.gpu.capture(|s| {
            for _ in 0..LAUNCHES {
                rig.kernels.enqueue_gemm32(
                    s,
                    Gemm32Args {
                        w: w.planes(),
                        rows_per_expert: rows,
                        act: &act,
                        route: &route,
                        input: GemmInput::PerSlot,
                        y: routed,
                    },
                )?;
            }
            Ok(())
        })?,
        rig.gpu.capture(|s| {
            let prep =
                module.prepare_gemm_nvfp4_mma_groups(LaunchConfig1D::new(grid, TILE_THREADS, 0))?;
            for _ in 0..LAUNCHES {
                module.gemm_nvfp4_mma_groups(
                    s,
                    &prep,
                    w.0.buf(),
                    &we,
                    w.2.buf(),
                    &planes.q,
                    &ae,
                    &planes.scale,
                    &route.cols,
                    &route.tiles,
                    &route.n_tiles,
                    rows as u32,
                    steps as u32,
                    cols as u32,
                    1,
                    row_tiles,
                    grouped,
                )?;
            }
            Ok(())
        })?,
    ];
    let mut ms = [Vec::new(), Vec::new()];
    for round in 0..=ROUNDS {
        for arm in [0, 1, 1, 0] {
            let t = Instant::now();
            graphs[arm].launch(stream)?;
            stream.synchronize()?;
            // Round 0 warms the graphs and the clocks.
            if round > 0 {
                ms[arm].push(t.elapsed().as_secs_f64() * 1e3 / LAUNCHES as f64);
            }
        }
    }
    let [routed, grouped] = &y;
    let (a, b) = (routed.to_host_vec(stream)?, grouped.to_host_vec(stream)?);
    let off = a
        .iter()
        .zip(&b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(off, 0, "cells differ of {}", a.len());
    assert!(a.iter().filter(|v| **v != 0.0).count() > a.len() / 2);
    let macs = (rows * k * cols) as f64;
    let [today, probe] = ms.map(|mut v| {
        v.sort_by(f64::total_cmp);
        println!(
            "scale_groups ms min {:.4} median {:.4} max {:.4}",
            v[0],
            v[v.len() / 2],
            v[v.len() - 1]
        );
        v[v.len() / 2]
    });
    println!(
        "scale_groups word_copies_ms={today:.4} tmacs={:.0} group_copies_ms={probe:.4} tmacs={:.0} ratio={:.3} bits_equal=true",
        macs / today / 1e9,
        macs / probe / 1e9,
        today / probe
    );
    Ok(())
}
