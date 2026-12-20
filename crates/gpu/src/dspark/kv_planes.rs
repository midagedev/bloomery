//! A draft layer's new K and V rows into its f16 caches: every key head and every plane the call
//! names in one launch, read straight from the token-major rows the projections left (`m` rows of
//! `heads · head_dim`), where a per-head copy into each head's own rows and a per-head, per-plane
//! append (`flash::kv_append_pos_buf`) took `heads · (2 + 2 · planes)` graph nodes a layer.
//!
//! Row `t` of head `h` lands at cache row `words[first + h] + t` for each `first` the call names
//! ([`PlaneRows::firsts`]): the words the owner staged, read at run time, so a captured graph replays
//! against new positions. A pair of values is rounded once to f16 by the cache's rule
//! (`flash::cache_f16_pair`), lane by lane the per-head append's store. A row at or past the cache's
//! height is stored nowhere and raises [`FaultSite::CachePos`]; a non-finite value or an f16
//! overflow raises [`FaultSite::CacheValue`] and stores NaN.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use crate::flash::cache_f16_pair;
use crate::{DeviceTensor, FaultSink, FaultSite, GpuError, launch_u32};

const THREADS: u32 = 256;

#[cuda_module]
mod kv_planes_kernels {
    use super::*;

    /// Thread `i` stores one pair of K and the same pair of V: plane entry `p`, row `t`, head `h`,
    /// pair `c` (module doc).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            words.len() >= first0 + heads,
            words.len() >= first1 + heads,
            k.len() >= m * heads * hd,
            v.len() >= m * heads * hd,
            kc.len() >= rows * hd,
            vc.len() >= rows * hd
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_kv_planes(
        m: u32,
        heads: u32,
        hd: u32,
        planes: u32,
        first0: u32,
        first1: u32,
        rows: u32,
        words: &[u32],
        k: &[f32],
        v: &[f32],
        mut kc: DisjointSlice<u16>,
        mut vc: DisjointSlice<u16>,
        fault: FaultSink,
    ) {
        let (heads, hd) = (heads as usize, hd as usize);
        let half = hd / 2;
        let row_pairs = heads * half;
        let per_plane = m as usize * row_pairs;
        let i = thread::index_1d().get();
        if i >= planes as usize * per_plane {
            return;
        }
        let p = i / per_plane;
        let r = i - p * per_plane;
        let t = r / row_pairs;
        let r = r - t * row_pairs;
        let h = r / half;
        let c = r - h * half;
        let first = if p == 0 { first0 } else { first1 } as usize;
        // SAFETY: first + h < words.len() by the launch contract (h < heads).
        let pos = unsafe { *words.get_unchecked(first + h) } as usize;
        if pos + t >= rows as usize {
            if c == 0 {
                fault.raise(FaultSite::CachePos);
            }
            return;
        }
        let src = (t * heads + h) * hd + 2 * c;
        let dst = (pos + t) * hd + 2 * c;
        // SAFETY: t < m, h < heads, 2c + 1 < hd, so src + 1 < m · heads · hd <= k.len(), v.len();
        // pos + t < rows, so dst + 1 < rows · hd <= kc.len(), vc.len().
        unsafe {
            let (k0, k1) = cache_f16_pair(*k.get_unchecked(src), *k.get_unchecked(src + 1), fault);
            let (v0, v1) = cache_f16_pair(*v.get_unchecked(src), *v.get_unchecked(src + 1), fault);
            *kc.get_unchecked_mut(dst) = k0;
            *kc.get_unchecked_mut(dst + 1) = k1;
            *vc.get_unchecked_mut(dst) = v0;
            *vc.get_unchecked_mut(dst + 1) = v1;
        }
    }
}

/// Where a call's rows land: `m` rows of `heads` key heads of `head_dim` values, head `h`'s first row
/// at word `first + h` of `words` for each entry of `firsts` (one or two).
pub struct PlaneRows<'a> {
    pub words: &'a DeviceBuffer<u32>,
    pub firsts: &'a [usize],
    pub heads: usize,
    pub head_dim: usize,
    pub m: usize,
    pub fault: FaultSink,
}

/// The loaded module. Owns no stream.
pub struct KvPlanes {
    module: kv_planes_kernels::LoadedModule,
}

impl KvPlanes {
    /// Load this module's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<KvPlanes, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(kv_planes_kernels, ctx)? };
        Ok(KvPlanes { module })
    }

    /// Store K's rows `k` and V's rows `v` (token-major, `m · heads · head_dim` each) into `kc` and
    /// `vc` at `at` (module doc). Refused by name for a shape the caches or words do not hold.
    /// Asynchronous, allocation-free, capturable; `at.words` stays in place for a captured graph's
    /// life.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        at: &PlaneRows<'_>,
        (k, v): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        (kc, vc): (&mut DeviceTensor<u16>, &mut DeviceTensor<u16>),
    ) -> Result<(), GpuError> {
        let what = "KvPlanes::enqueue";
        let PlaneRows {
            words,
            firsts,
            heads,
            head_dim: hd,
            m,
            fault,
        } = *at;
        let rows = kc.rows();
        let (first0, first1) = match *firsts {
            [a] => (a, a),
            [a, b] => (a, b),
            _ => (usize::MAX, usize::MAX),
        };
        let len = m * heads * hd;
        if heads == 0
            || m == 0
            || hd == 0
            || !hd.is_multiple_of(2)
            || first0.max(first1).saturating_add(heads) > words.len()
            || k.len() < len
            || v.len() < len
            || (kc.cols(), vc.cols(), vc.rows()) != (hd, hd, rows)
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "{m} rows of {heads} heads of {hd} at words {firsts:?} of {}: K {}, V {}, \
                     caches {}x{} and {}x{}",
                    words.len(),
                    k.len(),
                    v.len(),
                    kc.rows(),
                    kc.cols(),
                    vc.rows(),
                    vc.cols()
                ),
            ));
        }
        let pairs = firsts.len() * m * heads * hd / 2;
        let grid = launch_u32(what, "grid", pairs.div_ceil(THREADS as usize))?;
        let prep = self
            .module
            .prepare_dspark_kv_planes(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.module.dspark_kv_planes(
            stream,
            &prep,
            launch_u32(what, "m", m)?,
            launch_u32(what, "heads", heads)?,
            launch_u32(what, "hd", hd)?,
            launch_u32(what, "planes", firsts.len())?,
            launch_u32(what, "first0", first0)?,
            launch_u32(what, "first1", first1)?,
            launch_u32(what, "rows", rows)?,
            words,
            k,
            v,
            kc.buf_mut(),
            vc.buf_mut(),
            fault,
        )?;
        Ok(())
    }
}
