//! A prompt unit's NVFP4 twin of a low-bit matrix, made on the card from the resident file bytes.
//!
//! A GEMM over a file type's int8 values runs at the integer tensor cores' rate and spends most of its
//! block's time decoding and moving values; the block-scaled FP4 product ([`super::nvfp4mma`]) reads
//! planes as they lie in memory at twice the rate. So a unit of enough rows ([`TWIN_ROWS`]) writes a
//! site's matrix once as NVFP4 into a scratch slot, and its GEMMs read the slot. The slot holds one
//! site at a time: a walk writes each layer's before it reads it, so the scratch is a few matrices
//! whatever the depth. The idea (dequantize a layer's low-bit weights to NVFP4 a layer at a time for the
//! prompt alone) is Strata's (MIT, `engine/src/glimmer/glimmer_nvfp4_prefill.cuh`, v0.2.47); the planes,
//! the entries and the scale rule are this crate's.
//!
//! What is rounded: sixteen consecutive values of a row, a sub-block, take one UE4M3 scale, a sixth of
//! their largest magnitude rounded to nearest (ties to even), and each value the nearest E2M1 level of it.
//! A site's own power of two ([`Site::frame`]), from its largest value at load, stands under the scales,
//! so a sub-block thirteen octaves under the site's largest still has a normal scale. The file's
//! bytes are untouched: a step, and a unit of fewer rows, read them.
//!
//! The entries read a type through its [`WideRow`] ([`super::wide_rows`]), the wide GEMM's own decoder:
//! one thread a sub-block. A type whose words hold values of several sub-blocks exchanges them through
//! the block's shared memory.

use crate::site::SiteTy;
use crate::tensor::{DeviceTensor, TensorWindow};
use crate::weights::Weights;
use crate::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use gguf::GgmlType;

pub mod arm;
pub(crate) mod fp8;
pub(crate) mod int8;
pub mod sites;
pub(crate) mod stack;

/// The fewest rows a unit reads twins at. A layer's re-encoding costs the time of its low-bit GEMMs over
/// about a hundred rows [derived from an RTX 5090's launches at 512 rows, Glimmer's widths].
pub const TWIN_ROWS: usize = 128;
use model::placement::kernels::TwinForm;
const _: () = assert!(TWIN_ROWS as u64 == model::placement::kernels::TWIN_ROWS);

/// Whether an unset `BLOOMERY_PASS_WEIGHTS` leaves a matrix of type `ty` at the file's values: a type finer than Q4_K, or
/// one this build cannot size. Q4_K takes as many bits a value as NVFP4 itself and is the finest type a prompt was scored
/// at; a finer matrix loses to the rounding what its file was made to keep.
#[must_use]
pub fn finer_than_twin(ty: GgmlType) -> bool {
    ty.finer_than(GgmlType::Q4_K) != Some(false)
}

/// Values an NVFP4 scale word covers.
const STEP: usize = 64;

/// Device bytes of a slot of `values` values: half a byte a code, a byte a sixteen for its scale.
#[must_use]
pub const fn slot_bytes(values: usize) -> usize {
    values / 2 + values / 16
}

/// One matrix that can stand in a slot.
struct Site {
    name: String,
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        expect(dead_code, reason = "the entries' type, on a build that has them")
    )]
    ty: SiteTy,
    rows: usize,
    k: usize,
    /// The slot its planes stand in.
    slot: usize,
    /// Whether a walk may leave it at the file's values ([`Nvfp4Twin::read_all`]).
    late: bool,
    /// The power of two under the site's block scales: `2^(e - 7)` for a largest block scale of exponent
    /// `e`, whose UE4M3 field is then 14.
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        expect(dead_code, reason = "the entries read it, on a build that has them")
    )]
    frame: f32,
}

struct Slot {
    q: DeviceBuffer<u32>,
    e: DeviceBuffer<u32>,
    /// The site whose planes the last [`Nvfp4Twin::write`] left here.
    held: Option<usize>,
}

/// The slots, the sites that may stand in them, and each site's frame on the card.
pub struct Nvfp4Twin {
    #[cfg(bloomery_nvfp4_mma)]
    kernels: entries::Kernels,
    sites: Vec<Site>,
    /// Whether the walks read every site, or leave the late ones ([`Nvfp4Twin::read_all`]).
    all: bool,
    /// The late sites' MXFP8 planes, which a walk that leaves those reads in place of the file's values
    /// ([`Nvfp4Twin::late_as_fp8`]).
    fp8: Option<sites::Twin8Sites>,
    slots: Vec<Slot>,
    /// [`Site::frame`] of each site: the products' tensor scale.
    frames: DeviceBuffer<f32>,
    /// The bits of each site's largest magnitude, read at the load.
    #[cfg(bloomery_nvfp4_mma)]
    peaks: DeviceBuffer<u32>,
}

/// A site's planes in a slot, as [`crate::mxfp4_sel::Nvfp4Stack`]'s tensors.
pub(crate) struct TwinPlanes<'a> {
    pub(crate) qs: TensorWindow<'a, u32>,
    pub(crate) e: TensorWindow<'a, u32>,
    pub(crate) scales: TensorWindow<'a, f32>,
}

impl TwinPlanes<'_> {
    /// The planes as the 32-value GEMM's weight.
    pub(crate) fn weight(&self) -> super::Gemm32Weight<'_> {
        super::Gemm32Weight::Nvfp4Planes(crate::mxfp4_sel::Nvfp4Stack {
            qs: &self.qs,
            e: &self.e,
            scales: &self.scales,
        })
    }
}

impl Nvfp4Twin {
    /// Whether a site of type `ty` has a twin on this build: the K- and I-quants the grouped GEMM runs, and
    /// Q2_0.
    #[must_use]
    pub fn takes(ty: SiteTy) -> bool {
        crate::NATIVE_FP4 && (ty == SiteTy::Q2_0 || crate::site::gemm_weight(ty).is_some())
    }

    /// A twin of a slot a list of `slots`, the resident matrices that take turns in it, the slot as large as
    /// the largest of them; an empty list makes none. Reads every matrix on the card for its largest value and
    /// waits for the answers: load-time only. Refused by name: a name whose type has no twin
    /// ([`Nvfp4Twin::takes`]), a width of no whole super-blocks, and a matrix with a value that is not finite.
    pub fn new(gpu: &Gpu, w: &Weights, slots: &[Vec<&str>]) -> Result<Nvfp4Twin, GpuError> {
        const WHAT: &str = "Nvfp4Twin::new";
        let stream = gpu.stream();
        let (mut sites, mut made) = (Vec::new(), Vec::new());
        for names in slots.iter().filter(|names| !names.is_empty()) {
            let mut values = 0;
            for &name in names {
                let weight = w.resident(WHAT, name)?;
                let (rows, k) = (weight.rows(), weight.k());
                let ty = crate::site::of_resident(weight).filter(|&ty| Nvfp4Twin::takes(ty));
                let Some(ty) = ty else {
                    return Err(GpuError::tensor(WHAT, name, "a type with an NVFP4 twin"));
                };
                if rows == 0 || k == 0 || !k.is_multiple_of(256) {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{name}: {rows} rows of {k} values, not whole super-blocks of 256"),
                    ));
                }
                values = values.max(rows * k);
                sites.push(Site {
                    name: name.to_string(),
                    ty,
                    rows,
                    k,
                    slot: made.len(),
                    late: false,
                    frame: 1.0,
                });
            }
            made.push(Slot {
                q: DeviceBuffer::zeroed(stream, values / 8)?,
                e: DeviceBuffer::zeroed(stream, values / STEP)?,
                held: None,
            });
        }
        if sites.is_empty() {
            return Err(GpuError::shape(WHAT, "no site"));
        }
        Nvfp4Twin::framed(gpu, w, sites, made)
    }

    #[cfg(not(bloomery_nvfp4_mma))]
    fn framed(_: &Gpu, _: &Weights, _: Vec<Site>, _: Vec<Slot>) -> Result<Nvfp4Twin, GpuError> {
        Err(GpuError::state(
            "Nvfp4Twin::new",
            "a build with the native FP4 product",
        ))
    }

    /// The twin with every site's frame, from its largest magnitude as the card reads it.
    #[cfg(bloomery_nvfp4_mma)]
    fn framed(
        gpu: &Gpu,
        w: &Weights,
        mut sites: Vec<Site>,
        mut slots: Vec<Slot>,
    ) -> Result<Nvfp4Twin, GpuError> {
        const WHAT: &str = "Nvfp4Twin::new";
        let stream = gpu.stream();
        let kernels = entries::Kernels::load(gpu.context())?;
        let mut peaks: DeviceBuffer<u32> = DeviceBuffer::zeroed(stream, sites.len())?;
        for (i, s) in sites.iter().enumerate() {
            kernels.enqueue(gpu, w, s, &mut slots[s.slot], (&mut peaks, i, true))?;
        }
        let peaks_h = peaks.to_host_vec(stream)?;
        for (s, bits) in sites.iter_mut().zip(peaks_h) {
            s.frame = encode::frame(f32::from_bits(bits)).ok_or_else(|| {
                GpuError::shape(
                    WHAT,
                    format!(
                        "{}: its largest magnitude is {}",
                        s.name,
                        f32::from_bits(bits)
                    ),
                )
            })?;
        }
        let frames: Vec<f32> = sites.iter().map(|s| s.frame).collect();
        Ok(Nvfp4Twin {
            kernels,
            frames: DeviceBuffer::from_host(stream, &frames)?,
            peaks,
            sites,
            all: true,
            fp8: None,
            slots,
        })
    }

    /// Names the sites a walk may leave at the file's values ([`Nvfp4Twin::read_all`]): those `late` holds.
    pub(crate) fn set_late(&mut self, late: impl Fn(&str) -> bool) {
        for s in &mut self.sites {
            s.late = late(&s.name);
        }
    }

    /// The walks from here on read every site, or with `all` false every site but the late ones
    /// ([`Nvfp4Twin::set_late`]), whose products then read their MXFP8 planes where the twin holds some
    /// ([`Nvfp4Twin::late_as_fp8`]) and the file's values where not. No device work: each walk writes what it reads.
    pub(crate) fn read_all(&mut self, all: bool) {
        self.all = all;
    }

    /// A walk that leaves the late sites reads `fp8`'s planes of them. Load-time only. Refused by name: a late site `fp8`
    /// does not hold, which would read the file's values beside the others' planes.
    pub(crate) fn late_as_fp8(&mut self, fp8: sites::Twin8Sites) -> Result<(), GpuError> {
        const WHAT: &str = "Nvfp4Twin::late_as_fp8";
        let mxfp8 = fp8.form() == TwinForm::Mxfp8;
        if let Some(s) = (self.sites.iter()).find(|s| s.late && !(mxfp8 && fp8.holds(&s.name))) {
            return Err(GpuError::tensor(WHAT, &s.name, "a slot of MXFP8 planes"));
        }
        self.fp8 = Some(fp8);
        Ok(())
    }

    /// The MXFP8 planes a walk reads the late sites by now; `None` where it reads every site as NVFP4, or none of them so.
    #[must_use]
    pub fn late_fp8(&self) -> Option<&sites::Twin8Sites> {
        self.fp8.as_ref().filter(|_| !self.all)
    }

    /// What a walk reads site `name` as now: NVFP4, MXFP8, or `None` for the file's own values.
    #[must_use]
    pub fn reads_as(&self, name: &str) -> Option<SiteTy> {
        if self.holds(name) {
            return Some(SiteTy::Nvfp4);
        }
        (self.late_fp8())
            .is_some_and(|t| t.holds(name))
            .then_some(SiteTy::Mxfp8)
    }

    /// The sites a walk reads as NVFP4 now, and all of them.
    #[must_use]
    pub fn reads(&self) -> (usize, usize) {
        let now = self.sites.iter().filter(|s| self.stands(s)).count();
        (now, self.sites.len())
    }

    /// Whether a walk reads site `s` now ([`Nvfp4Twin::read_all`]).
    fn stands(&self, s: &Site) -> bool {
        self.all || !s.late
    }

    /// Device bytes of the slots, the late sites' MXFP8 ones among them, and of a frame and a peak a site.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.fp8.as_ref().map_or(0, sites::Twin8Sites::bytes)
            + 2 * self.frames.num_bytes()
            + self
                .slots
                .iter()
                .map(|s| s.q.num_bytes() + s.e.num_bytes())
                .sum::<usize>()
    }

    fn site(&self, what: &'static str, name: &str) -> Result<usize, GpuError> {
        self.sites
            .iter()
            .position(|s| s.name == name)
            .ok_or_else(|| GpuError::tensor(what, name, "a site of the NVFP4 twin"))
    }

    /// Whether a walk reads `name` from the twin now: one of its sites, and not one it leaves at the file's values
    /// ([`Nvfp4Twin::read_all`]).
    #[must_use]
    pub fn holds(&self, name: &str) -> bool {
        (self.sites.iter()).any(|s| s.name == name && self.stands(s))
    }

    /// Write site `name`'s planes into its slot: one launch on the engine stream, no allocation, no wait,
    /// capturable. The products that read them are enqueued after it, before the slot's next site is written. A late site
    /// a walk reads as MXFP8 takes its planes there ([`sites::Twin8Sites::stand`]).
    pub fn write(&mut self, gpu: &Gpu, w: &Weights, name: &str) -> Result<(), GpuError> {
        const WHAT: &str = "Nvfp4Twin::write";
        if self.reads_as(name) == Some(SiteTy::Mxfp8)
            && let Some(fp8) = self.fp8.as_mut()
        {
            return fp8.stand(gpu, w, name);
        }
        let at = self.site(WHAT, name)?;
        let slot = &mut self.slots[self.sites[at].slot];
        slot.held = None;
        #[cfg(bloomery_nvfp4_mma)]
        self.kernels
            .enqueue(gpu, w, &self.sites[at], slot, (&mut self.peaks, at, false))?;
        #[cfg(not(bloomery_nvfp4_mma))]
        let _ = (gpu, w);
        slot.held = Some(at);
        Ok(())
    }

    /// [`Nvfp4Twin::write`] where a walk reads `name` from the twin now, else nothing.
    pub(crate) fn write_held(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        name: &str,
    ) -> Result<(), GpuError> {
        if self.reads_as(name).is_some() {
            self.write(gpu, w, name)
        } else {
            Ok(())
        }
    }

    /// Site `name`'s planes, refused by name where its slot was last written for another.
    pub(crate) fn planes(
        &self,
        what: &'static str,
        name: &str,
    ) -> Result<TwinPlanes<'_>, GpuError> {
        let at = self.site(what, name)?;
        let Site { rows, k, slot, .. } = self.sites[at];
        let s = &self.slots[slot];
        if s.held != Some(at) {
            return Err(GpuError::shape(
                what,
                format!("{name}: its slot of the NVFP4 twin was not written for it"),
            ));
        }
        Ok(TwinPlanes {
            qs: DeviceTensor::window_of(&s.q, 0, rows, k / 8)?,
            e: DeviceTensor::window_of(&s.e, 0, rows, k / STEP)?,
            scales: DeviceTensor::window_of(&self.frames, at * size_of::<f32>(), 1, 1)?,
        })
    }
}

/// The rounding of one sub-block, the same on the card and the host.
#[cfg(any(bloomery_nvfp4_mma, test))]
mod encode {
    /// A UE4M3 field the largest block scale of a site takes: one octave of the format's range is left over it.
    const TOP_FIELD: i32 = 14;

    /// The frame of a site whose largest magnitude is `peak`: 1 for a zero matrix, `None` for a peak that is
    /// not finite or whose frame an f32 does not hold.
    pub(super) fn frame(peak: f32) -> Option<f32> {
        if peak == 0.0 {
            return Some(1.0);
        }
        let t = peak / 6.0;
        if !t.is_normal() {
            return None;
        }
        let bits = t.to_bits();
        // The exponent after rounding to three mantissa bits.
        let e = ((bits + 0x7_ffff + ((bits >> 20) & 1)) >> 23) as i32 - 127;
        let field = e - (TOP_FIELD - 7) + 127;
        (1..=254)
            .contains(&field)
            .then(|| f32::from_bits((field as u32) << 23))
    }

    /// [`frame`] as a card launch computes it: a peak with no frame has a NaN, which every product under it then is.
    #[inline(always)]
    pub(super) fn frame_or_nan(peak: f32) -> f32 {
        let bits = (peak / 6.0).to_bits();
        let e = ((bits + 0x7_ffff + ((bits >> 20) & 1)) >> 23) as i32;
        let field = e - (TOP_FIELD - 7);
        if peak == 0.0 {
            1.0
        } else if (bits >> 23) == 0 || (bits >> 23) >= 255 || field < 1 {
            f32::NAN
        } else {
            f32::from_bits((field as u32) << 23)
        }
    }

    /// The UE4M3 byte nearest `amax / (6 · frame)`, ties to even: `x` at most 240 by [`frame`].
    #[inline(always)]
    pub(super) fn scale_byte(amax: f32, frame: f32) -> u32 {
        let x = amax / (6.0 * frame);
        let bits = x.to_bits();
        let normal = ((bits + 0x7_ffff + ((bits >> 20) & 1)) >> 20).wrapping_sub(120 << 3);
        // Below the least normal scale the byte is the multiple of 2^-9: adding 2^23 rounds it to an integer.
        let sub = (x * 512.0 + 8_388_608.0).to_bits() - 0x4b00_0000;
        if x < 1.0 / 64.0 { sub } else { normal }
    }

    /// What multiplies a value to give its E2M1 level's number, 0 for a zero scale.
    #[inline(always)]
    pub(super) fn inverse(byte: u32, frame: f32) -> f32 {
        let s = crate::mxfp4::ue4m3_half(byte) * 2.0 * frame;
        if s > 0.0 { 1.0 / s } else { 0.0 }
    }

    /// The E2M1 codes of `lo` (low nibble) and `hi`, each the level nearest, ties to even, past 6 the 6.
    pub(super) trait Pack {
        fn pair(lo: f32, hi: f32) -> u32;
    }

    /// A word's four int8 values `A` as `s·A + o`.
    #[inline(always)]
    pub(super) fn four(w: u32, [s, o]: [f32; 2]) -> [f32; 4] {
        let v = |i: u32| f32::from((w >> (8 * i)) as i8).mul_add(s, o);
        [v(0), v(1), v(2), v(3)]
    }

    #[inline(always)]
    fn largest(v: [f32; 4]) -> f32 {
        v[0].abs().max(v[1].abs()).max(v[2].abs().max(v[3].abs()))
    }

    /// The largest magnitude of a sub-block's sixteen values, as [`sub_block`] takes them.
    #[inline(always)]
    pub(super) fn peak(a: [u32; 4], so: [f32; 2]) -> f32 {
        largest(four(a[0], so))
            .max(largest(four(a[1], so)))
            .max(largest(four(a[2], so)).max(largest(four(a[3], so))))
    }

    /// The two code words of a sub-block of values `s·A + o`, `A` the int8 values of `a` in value order, byte
    /// `i` the values `i` and `i + 8`, and the sub-block's scale byte. Straight-line code, no loop: a loop over
    /// an indexed array keeps the array in a local depot.
    #[inline(always)]
    pub(super) fn sub_block<P: Pack>(a: [u32; 4], so: [f32; 2], frame: f32) -> ([u32; 2], u32) {
        let v = [
            four(a[0], so),
            four(a[1], so),
            four(a[2], so),
            four(a[3], so),
        ];
        let amax = largest(v[0])
            .max(largest(v[1]))
            .max(largest(v[2]).max(largest(v[3])));
        let byte = scale_byte(amax, frame);
        let inv = inverse(byte, frame);
        let word = |lo: [f32; 4], hi: [f32; 4]| {
            P::pair(lo[0] * inv, hi[0] * inv)
                | (P::pair(lo[1] * inv, hi[1] * inv) << 8)
                | (P::pair(lo[2] * inv, hi[2] * inv) << 16)
                | (P::pair(lo[3] * inv, hi[3] * inv) << 24)
        };
        ([word(v[0], v[2]), word(v[1], v[3])], byte)
    }
}

/// The rows an entry reads: sixteen consecutive values a thread.
#[cfg(any(bloomery_nvfp4_mma, test))]
mod rows {
    use crate::flash::half_bits_to_f32;
    use crate::gemm::wide_rows::{Min, Sum, WideRow};
    use crate::iq_sel::{IQ4_NL_BLOCK_BYTES, Q2_0_BLOCK_BYTES, q2_0_values};
    use gguf::iq_tables::KVALUES_IQ4NL;

    /// One type's units of sixteen int8 values and what makes them the file's: `s·A + o`. `x` is the byte of
    /// the super-block's first word in the stack, `hh` its half and `u < 8` the unit.
    ///
    /// The caller keeps the super-block's `BB` bytes from `x`, padded to whole words, inside `w`, and `x` a
    /// multiple of `BB` (rust-quality R28: a crate-internal trait over unchecked reads under a caller-kept
    /// boundary).
    pub(super) trait TwinRow {
        const BB: usize;
        /// A unit's sixteen values are sub-block `u`'s; else its word `i` is word [`TwinRow::at`] of the half.
        const RUN: bool;
        fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8];
        fn codes(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [u32; 4];
        fn at(u: usize, i: usize) -> usize;
        /// `[s, o]` of sub-block `u` of the half.
        fn affine(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [f32; 2];
    }

    /// The low byte of `v` as an int8 value.
    #[inline(always)]
    fn signed(v: u32) -> f32 {
        f32::from(v as i8)
    }

    // A unit's raw words hold the factors of its 32 values and the super-block's floats, whichever the unit.
    impl<T: WideRow> TwinRow for T {
        const BB: usize = T::BB;
        const RUN: bool = T::RUN;

        #[inline(always)]
        fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
            T::load(w, x, hh, u)
        }

        #[inline(always)]
        fn codes(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [u32; 4] {
            T::codes(r, x, hh, u)
        }

        #[inline(always)]
        fn at(u: usize, i: usize) -> usize {
            T::at(u, i)
        }

        #[inline(always)]
        fn affine(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [f32; 2] {
            let [d, dm] = T::scales(r, x);
            let factor = |u: u32| T::factor(r, x, hh, u);
            let s = match T::SUM {
                Sum::Plain => d,
                Sum::Odd => 2.0 * d,
                Sum::By32 => d * signed(factor(u & !1)),
                Sum::By16 => d * signed(factor(u)),
            };
            let o = match (T::SUM, T::MIN) {
                (Sum::Odd, _) => d,
                (_, Min::None) => 0.0,
                (_, Min::By32) => dm * factor(u | 1) as f32,
                (_, Min::By16) => dm * factor(u) as f32,
            };
            [s, o]
        }
    }

    /// Q2_0 (`GgmlType::Q2_0`): blocks of 64 values, an f16 scale and 16 code bytes, a value
    /// `d · (code - 1)`. Four of them are the super-block of 256.
    pub(super) struct Q2_0;

    /// Bytes of a Q2_0 block.
    const Q2_0_BB: u32 = Q2_0_BLOCK_BYTES as u32;

    impl TwinRow for Q2_0 {
        const BB: usize = 4 * Q2_0_BB as usize;
        const RUN: bool = true;

        #[inline(always)]
        fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
            let b = x + Q2_0_BB * (2 * hh + (u >> 2));
            let c = b + 2 + 4 * (u & 3);
            // SAFETY: the block's 18 bytes start at an even byte inside the super-block, so its scale is in one
            // word and both ends of the unit's four code bytes are inside `w`, by the trait's contract.
            unsafe {
                [
                    *w.get_unchecked((b >> 2) as usize),
                    *w.get_unchecked((c >> 2) as usize),
                    *w.get_unchecked(((c + 3) >> 2) as usize),
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
            }
        }

        #[inline(always)]
        fn codes(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [u32; 4] {
            let c = x + Q2_0_BB * (2 * hh + (u >> 2)) + 2 + 4 * (u & 3);
            let v = crate::kquant::q8_0::q8_0_code(r[1], r[2], 8 * (c & 2));
            [
                q2_0_values(v),
                q2_0_values(v >> 8),
                q2_0_values(v >> 16),
                q2_0_values(v >> 24),
            ]
        }

        #[inline(always)]
        fn at(u: usize, i: usize) -> usize {
            4 * u + i
        }

        #[inline(always)]
        fn affine(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [f32; 2] {
            let b = x + Q2_0_BB * (2 * hh + (u >> 2));
            [half_bits_to_f32((r[0] >> (8 * (b & 2))) as u16), 0.0]
        }
    }

    /// IQ4_NL (`GgmlType::IQ4_NL`): blocks of 32 values, an f16 scale and 16 code bytes, the low nibbles values
    /// `0..16` and the high ones `16..32`, a value `d · kvalues[code]`. Eight of them are the super-block of 256.
    pub(super) struct Iq4Nl;

    /// Bytes of an IQ4_NL block.
    const IQ4_NL_BB: u32 = IQ4_NL_BLOCK_BYTES as u32;

    /// `KVALUES_IQ4NL` as bytes of two words, codes `0..8` then `8..16`.
    const IQ4NL_BYTES: [u64; 2] = {
        let mut t = [0u64; 2];
        let mut i = 0;
        while i < 16 {
            t[i / 8] |= (KVALUES_IQ4NL[i] as u8 as u64) << (8 * (i % 8));
            i += 1;
        }
        t
    };

    /// The four int8 values of the low nibbles of `v`'s bytes.
    #[inline(always)]
    fn iq4_nl_values(v: u32) -> u32 {
        let one = |i: u32| {
            let code = (v >> (8 * i)) & 15;
            let t = if code < 8 {
                IQ4NL_BYTES[0]
            } else {
                IQ4NL_BYTES[1]
            };
            (((t >> (8 * (code & 7))) as u32) & 0xff) << (8 * i)
        };
        one(0) | one(1) | one(2) | one(3)
    }

    impl TwinRow for Iq4Nl {
        const BB: usize = 8 * IQ4_NL_BB as usize;
        const RUN: bool = true;

        #[inline(always)]
        fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
            let b = x + IQ4_NL_BB * (4 * hh + (u >> 1));
            let c = (b + 2) >> 2;
            // SAFETY: the block's 18 bytes start at an even byte inside the super-block, so its scale is in one
            // word and the words of its sixteen code bytes, the last of them at byte `b + 17`, are inside `w`, by
            // the trait's contract.
            unsafe {
                [
                    *w.get_unchecked((b >> 2) as usize),
                    *w.get_unchecked(c as usize),
                    *w.get_unchecked((c + 1) as usize),
                    *w.get_unchecked((c + 2) as usize),
                    *w.get_unchecked((c + 3) as usize),
                    *w.get_unchecked(((b + 17) >> 2) as usize),
                    0,
                    0,
                ]
            }
        }

        #[inline(always)]
        fn codes(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [u32; 4] {
            let b = x + IQ4_NL_BB * (4 * hh + (u >> 1));
            let sh = 8 * ((b + 2) & 2);
            let high = 4 * (u & 1);
            let word = |lo: u32, hi: u32| {
                iq4_nl_values(crate::kquant::q8_0::q8_0_code(lo, hi, sh) >> high)
            };
            [
                word(r[1], r[2]),
                word(r[2], r[3]),
                word(r[3], r[4]),
                word(r[4], r[5]),
            ]
        }

        #[inline(always)]
        fn at(u: usize, i: usize) -> usize {
            4 * u + i
        }

        #[inline(always)]
        fn affine(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [f32; 2] {
            let b = x + IQ4_NL_BB * (4 * hh + (u >> 1));
            [half_bits_to_f32((r[0] >> (8 * (b & 2))) as u16), 0.0]
        }
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod entries {
    use super::encode::{self, Pack};
    use super::rows::{Q2_0, TwinRow};
    use super::{STEP, Site, Slot};
    use crate::gemm::wide_rows::{
        Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2k, Q3k, Q4k, Q5k, Q6k,
    };
    use crate::site::SiteTy;
    use crate::weights::Weights;
    use crate::{Gpu, GpuError};
    use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
    use cuda_device::vector::U32x4;
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
    };
    use cuda_host::cuda_module;
    use std::sync::Arc;

    /// Threads of a block: 32 halves of a super-block, a thread a unit.
    pub(super) const THREADS: usize = 256;
    /// Shared words: the block's halves, 32 words of int8 values each.
    pub(super) const SHARED: usize = THREADS * 4;

    /// The card's own FP4 conversion.
    pub(super) struct CardPack;

    impl Pack for CardPack {
        #[inline(always)]
        fn pair(lo: f32, hi: f32) -> u32 {
            let byte: u32;
            // SAFETY: this conversion only reads and writes registers.
            unsafe {
                ptx_asm!(
                    "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }",
                    out("=r") byte, in("f") lo, in("f") hi,
                );
            }
            byte
        }
    }

    /// Makes the u32 at `p` in global memory the larger of itself and `v`.
    ///
    /// # Safety
    /// `p` addresses a live u32 of a global allocation that this launch only reduces into.
    #[inline(always)]
    pub(super) unsafe fn global_max(p: *mut u32, v: u32) {
        // SAFETY: a reduction on the caller's live global word; the generic-to-global conversion is exact.
        unsafe {
            ptx_asm!(
                "{ .reg .b64 g; cvta.to.global.u64 g, %0; red.relaxed.gpu.global.max.u32 [g], %1; }",
                in("l") p as u64, in("r") v, clobber("memory")
            );
        }
    }

    /// Thread `t`'s sub-block, sub-block `t` of the stack in value order: its codes and scale byte into `q` and
    /// `e`; under `measure` nothing of them, and the bits of the stack's largest magnitude into `peak[at]`. The
    /// entry reads `t`: a plain function's `thread::index_1d` is the host's stub.
    ///
    /// # Safety
    /// The entries' launch contract; `sh` is the block's [`SHARED`] words.
    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        reason = "an entry's arguments and its shared memory (rust-quality R8)"
    )]
    unsafe fn body<R: TwinRow>(
        t: usize,
        w: &[u32],
        halves: usize,
        frame: f32,
        measure: bool,
        at: usize,
        q: &mut DisjointSlice<u32>,
        e: &mut DisjointSlice<u32>,
        peak: &mut DisjointSlice<u32>,
        sh: *mut u32,
    ) {
        // A thread past the last half runs that half again and stores nothing: its warp's shuffles and the
        // block's barriers need it.
        let live = t / 8 < halves;
        let half = if live { t / 8 } else { halves - 1 };
        let u = t % 8;
        let (x, hh, uu) = ((half / 2 * R::BB) as u32, (half % 2) as u32, u as u32);
        let r = R::load(w, x, hh, uu);
        let mut a = R::codes(&r, x, hh, uu);
        if !R::RUN {
            // SAFETY: `at` gives each of the half's 32 words to one unit's word, `t % THREADS / 8` is the
            // half's place among the block's 32, and every store is before the barrier.
            unsafe {
                let rows = sh.add(32 * (t % THREADS / 8));
                *rows.add(R::at(u, 0)) = a[0];
                *rows.add(R::at(u, 1)) = a[1];
                *rows.add(R::at(u, 2)) = a[2];
                *rows.add(R::at(u, 3)) = a[3];
            }
            thread::sync_threads();
            // SAFETY: words `4u .. 4u + 4` of the half, 16-byte aligned, written before the barrier.
            a = unsafe { (*sh.add(32 * (t % THREADS / 8) + 4 * u).cast::<U32x4>()).0 };
        }
        let so = R::affine(&r, x, hh, uu);
        if measure {
            let mut top = encode::peak(a, so).to_bits();
            let mut d = 16;
            while d > 0 {
                top = top.max(warp::shuffle_xor(top, d));
                d /= 2;
            }
            if t % 32 == 0 {
                // SAFETY: `at` is below `peak`'s length by the launch contract; this launch only reduces
                // into it.
                unsafe { global_max(core::ptr::from_mut(peak.get_unchecked_mut(at)), top) };
            }
            return;
        }
        let (codes, byte) = encode::sub_block::<CardPack>(a, so, frame);
        let mut word = byte << (8 * (u & 3));
        word |= warp::shuffle_xor(word, 1);
        word |= warp::shuffle_xor(word, 2);
        if live {
            // SAFETY: sub-block `t < 8 · halves` owns words `2t` and `2t + 1`.
            unsafe {
                *q.get_unchecked_mut(2 * t) = codes[0];
                *q.get_unchecked_mut(2 * t + 1) = codes[1];
            }
            if u & 3 == 0 {
                // SAFETY: the first of four sub-blocks owns their scale word.
                unsafe { *e.get_unchecked_mut(t / 4) = word };
            }
        }
    }

    macro_rules! twin_entries {
        ($($entry:ident: $R:ty, $bb:literal;)*) => {
            $(const _: () = assert!(<$R as TwinRow>::BB == $bb);)*

            #[allow(
                dead_code,
                reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
            )]
            #[cuda_module]
            mod twin_kernels {
                use super::*;

                $(
                    /// The stack's NVFP4 planes, or its largest magnitude ([`body`]).
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            halves >= 1,
                            8 * w.len() >= halves * $bb,
                            q.len() >= 16 * halves,
                            e.len() >= 2 * halves,
                            peak.len() >= at + 1
                        )
                    )]
                    pub fn $entry(
                        w: &[u32],
                        halves: u32,
                        frame: f32,
                        measure: u32,
                        at: u32,
                        mut q: DisjointSlice<u32>,
                        mut e: DisjointSlice<u32>,
                        mut peak: DisjointSlice<u32>,
                    ) {
                        #[allow(
                            static_mut_refs,
                            reason = "shared-memory static accessed through its raw pointer"
                        )]
                        static mut SH: SharedArray<u32, SHARED, 16> = SharedArray::UNINIT;
                        let sh = (&raw mut SH).cast::<u32>();
                        // SAFETY: the launch contract; `SH` is the block's.
                        unsafe {
                            body::<$R>(
                                thread::index_1d().get(),
                                w,
                                halves as usize,
                                frame,
                                measure != 0,
                                at as usize,
                                &mut q,
                                &mut e,
                                &mut peak,
                                sh,
                            )
                        }
                    }
                )*
            }
        };
    }

    twin_entries! {
        twin_q2k: Q2k, 84;
        twin_q3k: Q3k, 110;
        twin_q4k: Q4k, 144;
        twin_q5k: Q5k, 176;
        twin_q6k: Q6k, 210;
        twin_iq2xxs: Iq2Xxs, 66;
        twin_iq2xs: Iq2Xs, 74;
        twin_iq2s: Iq2S, 82;
        twin_iq1s: Iq1S, 50;
        twin_iq1m: Iq1M, 56;
        twin_iq3xxs: Iq3Xxs, 98;
        twin_iq3s: Iq3S, 110;
        twin_iq4xs: Iq4Xs, 136;
        twin_q2_0: Q2_0, 72;
    }

    pub(super) struct Kernels {
        module: twin_kernels::LoadedModule,
    }

    impl Kernels {
        /// Load this file's device bundle into `ctx`. Load-time only.
        pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher
            // checks its launch contract.
            let module = unsafe { crate::shared_module!(twin_kernels, ctx)? };
            Ok(Kernels { module })
        }

        /// Site `s`'s planes into `slot`, or, where `measure`, the bits of its matrix's largest magnitude
        /// reduced into word `at` of `peaks` and nothing into `slot`.
        pub(super) fn enqueue(
            &self,
            gpu: &Gpu,
            w: &Weights,
            s: &Site,
            slot: &mut Slot,
            (peaks, at, measure): (&mut DeviceBuffer<u32>, usize, bool),
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Nvfp4Twin";
            let words = crate::site::kq(w, WHAT, &s.name)?;
            let as_u32 = |what: &'static str, n: usize| {
                u32::try_from(n)
                    .map_err(|_| GpuError::shape(WHAT, format!("{}: {what} {n} past u32", s.name)))
            };
            // A stack's bytes are addressed in 32 bits.
            as_u32("bytes", 4 * words.buf().len())?;
            let halves = s.rows * s.k / 128;
            if slot.q.len() < 16 * halves || slot.e.len() < s.rows * s.k / STEP {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{}: {} x {} values past the slot", s.name, s.rows, s.k),
                ));
            }
            let cfg =
                LaunchConfig1D::new(as_u32("blocks", (8 * halves).div_ceil(THREADS))?, 256, 0);
            let (halves, at) = (as_u32("halves", halves)?, as_u32("place", at)?);
            macro_rules! launch {
                ($prepare:ident, $entry:ident) => {{
                    let prep = self.module.$prepare(cfg)?;
                    self.module.$entry(
                        gpu.stream(),
                        &prep,
                        words.buf(),
                        halves,
                        s.frame,
                        u32::from(measure),
                        at,
                        &mut slot.q,
                        &mut slot.e,
                        peaks,
                    )?;
                }};
            }
            match s.ty {
                SiteTy::Q2K => launch!(prepare_twin_q2k, twin_q2k),
                SiteTy::Q3K => launch!(prepare_twin_q3k, twin_q3k),
                SiteTy::Q4K => launch!(prepare_twin_q4k, twin_q4k),
                SiteTy::Q5K => launch!(prepare_twin_q5k, twin_q5k),
                SiteTy::Q6K => launch!(prepare_twin_q6k, twin_q6k),
                SiteTy::Iq2Xxs => launch!(prepare_twin_iq2xxs, twin_iq2xxs),
                SiteTy::Iq2Xs => launch!(prepare_twin_iq2xs, twin_iq2xs),
                SiteTy::Iq2S => launch!(prepare_twin_iq2s, twin_iq2s),
                SiteTy::Iq1S => launch!(prepare_twin_iq1s, twin_iq1s),
                SiteTy::Iq1M => launch!(prepare_twin_iq1m, twin_iq1m),
                SiteTy::Iq3Xxs => launch!(prepare_twin_iq3xxs, twin_iq3xxs),
                SiteTy::Iq3S => launch!(prepare_twin_iq3s, twin_iq3s),
                SiteTy::Iq4Xs => launch!(prepare_twin_iq4xs, twin_iq4xs),
                SiteTy::Q2_0 => launch!(prepare_twin_q2_0, twin_q2_0),
                ty => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{} is {ty}: a type with no NVFP4 twin", s.name),
                    ));
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::encode::{self, Pack};
    use super::rows::{Iq4Nl, Q2_0, TwinRow};
    use crate::dspark::w4a16::{e2m1_host, ue4m3_host};
    use crate::gemm::wide_rows::{Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Q2k, Q3k, Q4k, Q5k, Q6k};
    use gguf::quant::{GgmlType, dequant_row};

    /// The nearest E2M1 level by its table, ties to the even code: the card's `cvt.rn` spelled out.
    struct HostPack;

    fn level(v: f32) -> u32 {
        let near = |c: &u8| (e2m1_host(*c) - v.abs()).abs();
        let c = (0..8u8)
            .min_by(|a, b| near(a).total_cmp(&near(b)).then((a % 2).cmp(&(b % 2))))
            .expect("eight codes");
        u32::from(c) | (u32::from(v.is_sign_negative()) << 3)
    }

    impl Pack for HostPack {
        fn pair(lo: f32, hi: f32) -> u32 {
            level(lo) | (level(hi) << 4)
        }
    }

    /// The bytes of a super-block's eight IQ4_NL scales.
    pub(super) const IQ4_NL_D: [usize; 8] = [0, 18, 36, 54, 72, 90, 108, 126];

    /// Every type the 8-bit twins are made of (`kernels::TwinForm::takes`): the bytes of 256 values and where the float16
    /// scales stand in them. The card tests of both forms read it.
    pub(super) const TYPES8: [(GgmlType, usize, &[usize]); 15] = [
        (GgmlType::Q2_K, 84, &[80, 82]),
        (GgmlType::Q3_K, 110, &[108]),
        (GgmlType::Q4_K, 144, &[0, 2]),
        (GgmlType::Q5_K, 176, &[0, 2]),
        (GgmlType::Q6_K, 210, &[208]),
        (GgmlType::IQ1_S, 50, &[0]),
        (GgmlType::IQ1_M, 56, &[54]),
        (GgmlType::IQ2_XXS, 66, &[0]),
        (GgmlType::IQ2_XS, 74, &[0]),
        (GgmlType::IQ2_S, 82, &[0]),
        (GgmlType::IQ3_XXS, 98, &[0]),
        (GgmlType::IQ3_S, 110, &[0]),
        (GgmlType::IQ4_XS, 136, &[0]),
        (GgmlType::Q2_0, 72, &[0, 18, 36, 54]),
        (GgmlType::IQ4_NL, 144, &IQ4_NL_D),
    ];

    /// The list names each type a load makes 8-bit planes of, and no other. Mutant: a line of it left out.
    #[test]
    fn the_8_bit_twins_types_are_all_listed() {
        use model::placement::kernels::mxfp8_twin;
        for ty in (0..256).map(GgmlType::from_u32) {
            let listed = TYPES8.iter().filter(|(t, ..)| *t == ty).count();
            assert_eq!(listed, usize::from(mxfp8_twin(ty)), "{ty:?}");
        }
    }

    /// Random super-blocks of a type as a file's bytes, the halfwords at `d_at` floats of exponent 8..=15.
    fn bytes_of(bb: usize, n: usize, d_at: &[usize]) -> Vec<u8> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ bb as u64;
        let mut bytes: Vec<u8> = (0..n * bb)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect();
        for b in bytes.chunks_exact_mut(bb) {
            for &at in d_at {
                b[at + 1] = 0x20 | (b[at + 1] & 0x9f);
            }
        }
        bytes
    }

    /// The int8 values and the affine of every sub-block of `n` super-blocks, as the card's threads hold them.
    pub(super) fn subs<R: TwinRow>(w: &[u32], n: usize) -> Vec<([u32; 4], [f32; 2])> {
        let units = |t: usize| {
            let (x, hh, u) = ((t / 16 * R::BB) as u32, (t / 8 % 2) as u32, (t % 8) as u32);
            let r = R::load(w, x, hh, u);
            let (a, so) = (R::codes(&r, x, hh, u), R::affine(&r, x, hh, u));
            (a, so)
        };
        (0..16 * n)
            .map(|t| {
                let (mut a, so) = units(t);
                if !R::RUN {
                    let mut half = [0u32; 32];
                    for u in 0..8 {
                        let (words, _) = units(t / 8 * 8 + u);
                        for (i, v) in words.into_iter().enumerate() {
                            half[R::at(u, i)] = v;
                        }
                    }
                    a = half[4 * (t % 8)..][..4].try_into().expect("four words");
                }
                (a, so)
            })
            .collect()
    }

    /// The planes the card's body makes of `n` super-blocks, thread by thread, and the frame.
    fn planes<R: TwinRow>(w: &[u32], n: usize) -> (Vec<u32>, Vec<u32>, f32) {
        let subs = subs::<R>(w, n);
        let peak = subs
            .iter()
            .fold(0.0f32, |m, &(a, so)| m.max(encode::peak(a, so)));
        let frame = encode::frame(peak).expect("a finite matrix");
        let (mut q, mut e) = (vec![0u32; 32 * n], vec![0u32; 4 * n]);
        for (t, &(a, so)) in subs.iter().enumerate() {
            let (codes, byte) = encode::sub_block::<HostPack>(a, so, frame);
            q[2 * t..2 * t + 2].copy_from_slice(&codes);
            e[t / 4] |= byte << (8 * (t % 4));
        }
        (q, e, frame)
    }

    /// `n` random super-blocks of a type ([`bytes_of`]) as a stack's words, and their values.
    pub(super) fn stack(ty: GgmlType, bb: usize, n: usize, d_at: &[usize]) -> (Vec<u32>, Vec<f32>) {
        let mut bytes = bytes_of(bb, n, d_at);
        let mut want = vec![0.0f32; 256 * n];
        dequant_row(ty, &bytes, &mut want).expect("a row of whole super-blocks");
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        let w = (bytes.as_chunks::<4>().0.iter())
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        (w, want)
    }

    fn check<R: TwinRow>(ty: GgmlType, d_at: &[usize]) {
        const N: usize = 256;
        let (w, want) = stack(ty, R::BB, N, d_at);
        let (q, e, frame) = planes::<R>(&w, N);
        holds(ty, &want, (&q, &e, frame));
    }

    /// Every value of the planes is the file's to half the distance of the E2M1 levels about it, in units of
    /// the sub-block's scale, and the scale is a sixth of the sub-block's largest magnitude to three bits.
    fn holds(ty: GgmlType, want: &[f32], (q, e, frame): (&[u32], &[u32], f32)) {
        assert_eq!(
            (q.len(), e.len()),
            (want.len() / 8, want.len() / 64),
            "{ty:?}"
        );
        for (t, want) in want.as_chunks::<16>().0.iter().enumerate() {
            let byte = (e[t / 4] >> (8 * (t % 4))) as u8;
            let s = f64::from(ue4m3_host(byte)) * f64::from(frame);
            let amax = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
            assert!(
                (6.0 * s - amax).abs() <= amax / 16.0 * 1.0001 + 6.0 * f64::from(frame) / 1024.0,
                "{ty:?} sub-block {t}: scale {s:e} for {amax:e}"
            );
            for (i, &want) in want.iter().enumerate() {
                let code = (q[2 * t + i % 8 / 4] >> (8 * (i % 4) + 4 * (i / 8))) as u8 & 15;
                let got = f64::from(e2m1_host(code)) * s;
                let want = f64::from(want);
                let half = match want.abs() / s.max(f64::MIN_POSITIVE) {
                    v if v < 2.0 => 0.25,
                    v if v < 4.0 => 0.5,
                    _ => 1.0,
                };
                assert!(
                    (got - want).abs()
                        <= half * s * 1.0001 + 3e-6 * amax + 6.0 * f64::from(frame) / 1024.0,
                    "{ty:?} sub-block {t} value {i}: {got:e}, file {want:e}, scale {s:e}"
                );
            }
        }
    }

    /// The planes the entries write hold the file's values in value order. The types whose decode permutes
    /// bytes with `prmt` (IQ1_S, IQ1_M, IQ4_XS) run on a card alone. Mutants: `at` in place of the run's
    /// order, `u & !1` dropped from a factor's unit, `i` and `i + 8` swapped in a byte.
    #[test]
    fn a_twin_holds_the_files_values() {
        check::<Q2k>(GgmlType::Q2_K, &[80, 82]);
        check::<Q3k>(GgmlType::Q3_K, &[108]);
        check::<Q4k>(GgmlType::Q4_K, &[0, 2]);
        check::<Q5k>(GgmlType::Q5_K, &[0, 2]);
        check::<Q6k>(GgmlType::Q6_K, &[208]);
        check::<Iq2Xxs>(GgmlType::IQ2_XXS, &[0]);
        check::<Iq2Xs>(GgmlType::IQ2_XS, &[0]);
        check::<Iq2S>(GgmlType::IQ2_S, &[0]);
        check::<Iq3Xxs>(GgmlType::IQ3_XXS, &[0]);
        check::<Iq3S>(GgmlType::IQ3_S, &[0]);
        check::<Q2_0>(GgmlType::Q2_0, &[0, 18, 36, 54]);
        check::<Iq4Nl>(GgmlType::IQ4_NL, &IQ4_NL_D);
    }

    /// The scale byte is the UE4M3 value nearest a sixth of the magnitude, over the whole range a site's
    /// sub-blocks span under its frame, a zero sub-block's 0; and the frame leaves the largest at field 14.
    /// Mutants: the subnormal arm dropped, a frame of one octave less.
    #[test]
    fn a_scale_byte_is_the_nearest() {
        for peak in [1.0f32, 0.031, 3.7e-5, 1234.5, 5.999, 6.0] {
            let frame = encode::frame(peak).expect("a finite peak");
            let top = encode::scale_byte(peak, frame);
            assert_eq!(top >> 3, 14, "peak {peak}: byte {top:#x}");
            assert_eq!(encode::scale_byte(0.0, frame), 0);
            let mut amax = peak;
            while amax > peak * 1e-7 {
                let want = f64::from(amax) / 6.0 / f64::from(frame);
                let got = encode::scale_byte(amax, frame);
                let near = |b: u32| (f64::from(ue4m3_host(b as u8)) - want).abs();
                let least = (0..=0x7eu32).map(near).fold(f64::INFINITY, f64::min);
                assert!(
                    near(got) <= least + 1e-6 * want,
                    "peak {peak} amax {amax}: byte {got:#x} for {want}"
                );
                amax *= 0.983;
            }
        }
        for peak in [
            0.0f32,
            1.0,
            0.031,
            3.7e-5,
            5.999,
            6.0,
            1e-37,
            1e38,
            f32::MAX,
        ] {
            let card = encode::frame_or_nan(peak);
            match encode::frame(peak) {
                Some(frame) => assert_eq!(card.to_bits(), frame.to_bits(), "peak {peak}"),
                None => assert!(card.is_nan(), "peak {peak}: {card}"),
            }
        }
        assert!(encode::frame_or_nan(f32::INFINITY).is_nan());
        assert!(encode::frame_or_nan(f32::NAN).is_nan());
        assert_eq!(encode::frame(0.0), Some(1.0));
        assert_eq!(encode::frame(f32::INFINITY), None);
        assert_eq!(encode::frame(f32::NAN), None);
    }

    /// A stack's planes on the card are the host's ([`planes`]) expert by expert, bit for bit but for a zero's sign, each
    /// under the frame of its own largest value, which is its scale: of experts whose values lie eight octaves apart, in
    /// a stack that ends inside a block of half super-blocks; and a second stack written in the first's place takes
    /// nothing of it. Mutants: the peaks not zeroed before a write, `expert` taken from the block's first thread, the
    /// scale stored by thread 0 alone.
    #[cfg(bloomery_nvfp4_mma)]
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_a_stack_twin_gives_each_expert_its_frame() -> Result<(), crate::GpuError> {
        use super::stack::StackTwin;
        type HostPlanes = fn(&[u32], usize) -> (Vec<u32>, Vec<u32>, f32);
        // Blocks an expert, experts, and the width its rows are read at.
        const BLOCKS: usize = 4;
        const EXPERTS: usize = 9;
        const K: usize = 256;
        let types: [(GgmlType, usize, &[usize], HostPlanes); 7] = [
            (GgmlType::IQ2_XXS, 66, &[0], planes::<Iq2Xxs>),
            (GgmlType::IQ2_XS, 74, &[0], planes::<Iq2Xs>),
            (GgmlType::IQ2_S, 82, &[0], planes::<Iq2S>),
            (GgmlType::IQ3_XXS, 98, &[0], planes::<Iq3Xxs>),
            (GgmlType::IQ3_S, 110, &[0], planes::<Iq3S>),
            (GgmlType::Q2_0, 72, &[0, 18, 36, 54], planes::<Q2_0>),
            (GgmlType::IQ4_NL, 144, &IQ4_NL_D, planes::<Iq4Nl>),
        ];
        let unsigned = |q: &[u32]| -> Vec<u32> {
            q.iter()
                .map(|&q| q & !((!(q | (q >> 1) | (q >> 2)) & 0x1111_1111) << 3))
                .collect()
        };
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let mut twin = StackTwin::new(&gpu, EXPERTS, 256 * BLOCKS)?;
        for (ty, bb, d_at, host) in types {
            assert!(StackTwin::takes(ty), "{ty:?}");
            // `low` names the experts eight octaves down: the other ones in the second write.
            for low in [1usize, 0] {
                let mut bytes = bytes_of(bb, BLOCKS * EXPERTS, d_at);
                for (i, b) in bytes.chunks_exact_mut(bb).enumerate() {
                    if i / BLOCKS % 2 == low {
                        for &at in d_at {
                            b[at + 1] &= 0x9f;
                        }
                    }
                }
                let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                assert_eq!(4 * words.len(), bytes.len(), "{ty:?}: whole words");
                let w = crate::DeviceTensor::upload(stream, &words, 1, words.len())?;
                twin.write(&gpu, 1, (ty, &w), EXPERTS)?;
                let p = twin.planes(1, EXPERTS, K)?;
                let (q, e) = (
                    p.qs.buf().to_host_vec(stream)?,
                    p.e.buf().to_host_vec(stream)?,
                );
                let scales = twin.scales_host(&gpu, 1)?;
                let (qn, en) = (32 * BLOCKS, 4 * BLOCKS);
                for x in 0..EXPERTS {
                    let own = &words[x * BLOCKS * bb / 4..(x + 1) * BLOCKS * bb / 4];
                    let (hq, he, frame) = host(own, BLOCKS);
                    assert_eq!(
                        frame.to_bits(),
                        scales[x].to_bits(),
                        "{ty:?} expert {x}, low {low}: the scale"
                    );
                    assert!(
                        he == e[x * en..(x + 1) * en],
                        "{ty:?} expert {x}: the scale bytes"
                    );
                    assert!(
                        unsigned(&hq) == unsigned(&q[x * qn..(x + 1) * qn]),
                        "{ty:?} expert {x}: the codes"
                    );
                }
                assert!(scales[0] != scales[1], "{ty:?}: one frame for both kinds");
            }
        }
        assert!(
            twin.write(
                &gpu,
                0,
                (
                    GgmlType::Q4_K,
                    &crate::DeviceTensor::upload(stream, &[0u32; 36], 1, 36)?
                ),
                1
            )
            .is_err(),
            "a stack type with no twin"
        );
        Ok(())
    }

    /// The card's planes of a matrix of every type a twin takes hold its values ([`holds`]), and are the
    /// host's ([`planes`]) bit for bit but for a zero's sign where the host can decode the type; two matrices
    /// take turns in one slot, each with its own frame, and a product over a twin is the product over those
    /// planes as a resident NVFP4 matrix, bit for bit. The product of a matrix whose slot holds another is
    /// refused by name. Mutants: `sh.add(32 * (t % THREADS / 8))` at the half's own number modulo 16, the
    /// scale word's second shuffle left out, `planes`' frame taken from site 0.
    #[cfg(bloomery_nvfp4_mma)]
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_a_twin_on_the_card_is_the_files_matrix() -> Result<(), crate::GpuError> {
        use super::Nvfp4Twin;
        use crate::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
        use crate::site::{SiteTy, SiteWeight, WideActs, WideKernels, gemm};
        use crate::weights::{DevWeight, Weights};
        use cuda_core::DeviceBuffer;
        type HostPlanes = fn(&[u32], usize) -> (Vec<u32>, Vec<u32>, f32);
        // Two widths. The first's rows end inside a block of 32 half super-blocks and are no whole tiles
        // of 16, which every product's are: its planes are read alone.
        const SHAPES: [(usize, usize); 2] = [(61, 512), (32, 1280)];
        const COLS: usize = 130;
        let types: [(GgmlType, usize, &[usize], Option<HostPlanes>); 14] = [
            (GgmlType::Q2_K, 84, &[80, 82], Some(planes::<Q2k>)),
            (GgmlType::Q3_K, 110, &[108], Some(planes::<Q3k>)),
            (GgmlType::Q4_K, 144, &[0, 2], Some(planes::<Q4k>)),
            (GgmlType::Q5_K, 176, &[0, 2], Some(planes::<Q5k>)),
            (GgmlType::Q6_K, 210, &[208], Some(planes::<Q6k>)),
            (GgmlType::IQ2_XXS, 66, &[0], Some(planes::<Iq2Xxs>)),
            (GgmlType::IQ2_XS, 74, &[0], Some(planes::<Iq2Xs>)),
            (GgmlType::IQ2_S, 82, &[0], Some(planes::<Iq2S>)),
            (GgmlType::IQ3_XXS, 98, &[0], Some(planes::<Iq3Xxs>)),
            (GgmlType::IQ3_S, 110, &[0], Some(planes::<Iq3S>)),
            (GgmlType::Q2_0, 72, &[0, 18, 36, 54], Some(planes::<Q2_0>)),
            (GgmlType::IQ1_S, 50, &[0], None),
            (GgmlType::IQ1_M, 56, &[54], None),
            (GgmlType::IQ4_XS, 136, &[0], None),
        ];
        // A nibble of value zero without its sign.
        let unsigned = |q: &[u32]| -> Vec<u32> {
            q.iter()
                .map(|&q| q & !((!(q | (q >> 1) | (q >> 2)) & 0x1111_1111) << 3))
                .collect()
        };
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let (g32, routes) = (
            Gemm32Kernels::load(gpu.context())?,
            GemmKernels::load(gpu.context())?,
        );
        let kernels = WideKernels {
            gemm: &routes,
            g32: Some(&g32),
        };
        let sink = gpu.unlabelled_sink();
        let mut route = GemmRoute::new(stream, COLS, 1)?;
        routes.enqueue_route_dense(stream, COLS, &mut route, sink)?;
        for (ty, bb, d_at, host) in types {
            assert!(Nvfp4Twin::takes(
                SiteTy::of_ggml(ty).expect("a site's type")
            ));
            let mut w = Weights::default();
            let mut files = Vec::new();
            for (i, (rows, k)) in SHAPES.into_iter().enumerate() {
                let n = rows * k / 256;
                let (mut words, mut want) = stack(ty, bb, n, d_at);
                if i == 1 {
                    // Another frame than the first's: the values eight octaves down.
                    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    for b in bytes[..n * bb].chunks_exact_mut(bb) {
                        for &at in d_at {
                            b[at + 1] &= 0x9f;
                        }
                    }
                    dequant_row(ty, &bytes[..n * bb], &mut want).expect("whole super-blocks");
                    words = (bytes.as_chunks::<4>().0.iter())
                        .map(|&c| u32::from_le_bytes(c))
                        .collect();
                }
                words.resize(words.len().next_multiple_of(rows), 0);
                let held = DevWeight::KQuant {
                    ty,
                    w: crate::DeviceTensor::upload(stream, &words, rows, words.len() / rows)?,
                    k,
                };
                let name = format!("derived.{i}");
                w.insert_derived(name.clone(), held)?;
                files.push((name, words, want));
            }
            let names = files.iter().map(|(name, ..)| name.as_str()).collect();
            let mut twin = Nvfp4Twin::new(&gpu, &w, &[names, Vec::new()])?;
            let frames = twin.frames.to_host_vec(stream)?;
            assert!(
                frames[0] != frames[1],
                "{ty:?}: one frame for both matrices"
            );
            for (i, (rows, k)) in SHAPES.into_iter().enumerate().rev() {
                let (name, words, want) = &files[i];
                twin.write(&gpu, &w, name)?;
                let mut q = twin.slots[0].q.to_host_vec(stream)?;
                let mut e = twin.slots[0].e.to_host_vec(stream)?;
                q.truncate(rows * k / 8);
                e.truncate(rows * k / 64);
                holds(ty, want, (&q, &e, frames[i]));
                if let Some(host) = host {
                    let (hq, he, frame) = host(words, rows * k / 256);
                    assert_eq!(frame.to_bits(), frames[i].to_bits(), "{ty:?} {name}");
                    assert!(he == e, "{ty:?} {name}: the scale bytes");
                    assert!(unsigned(&hq) == unsigned(&q), "{ty:?} {name}: the codes");
                }
                if !rows.is_multiple_of(16) {
                    continue;
                }
                let resident = format!("derived.nvfp4.{i}");
                let held = DevWeight::Nvfp4 {
                    qs: crate::DeviceTensor::upload(stream, &q, rows, k / 8)?,
                    e: crate::DeviceTensor::upload(stream, &e, rows, k / 64)?,
                    k,
                    scale: frames[i],
                    scales: crate::DeviceTensor::upload(stream, &frames[i..=i], 1, 1)?,
                };
                w.insert_derived(resident.clone(), held)?;
                let x: Vec<f32> = (0..COLS * k)
                    .map(|i| ((i * 37 % 257) as f32 - 128.0) / 64.0)
                    .collect();
                let x = DeviceBuffer::from_host(stream, &x)?;
                let tys = [SiteTy::Nvfp4];
                let mut acts = WideActs::new(stream, WideActs::wants_of(&tys), COLS, k)?;
                acts.quantize(&gpu, &kernels, sink, &x, COLS, &tys)?;
                let product = |src: SiteWeight<'_>| -> Result<Vec<u32>, crate::GpuError> {
                    let mut y = DeviceBuffer::from_host(stream, &vec![7.5f32; COLS * rows])?;
                    gemm(
                        &gpu,
                        &kernels,
                        (SiteTy::Nvfp4, &w, src),
                        rows,
                        &acts.input(&x),
                        (&route, GemmInput::PerSlot),
                        COLS,
                        &mut y,
                    )?;
                    let y = y.to_host_vec(stream)?;
                    Ok(y.into_iter().map(f32::to_bits).collect())
                };
                let over = product(SiteWeight::of_twin(name, &twin))?;
                let want = product(SiteWeight::Resident(&resident))?;
                assert!(over == want, "{ty:?} {name}: the product over the twin");
                assert!(
                    want.iter()
                        .any(|&v| f32::from_bits(v) != 7.5 && v << 1 != 0)
                );
                let other = &files[1 - i].0;
                let refused = product(SiteWeight::of_twin(other, &twin))
                    .expect_err("a slot that holds another matrix");
                assert!(
                    refused.to_string().contains("was not written for it"),
                    "{refused}"
                );
            }
        }
        assert!(gpu.take_fault()?.is_none());
        Ok(())
    }
}
