//! A saved state of a body whose checkpoints hold window rows beside their f32 stores
//! ([`super::super::RingWindow`]): the ring's rows of the last keys below a position are part of what that
//! position's stores are, so each position the state carries (its own, and each point) has them as its host
//! value ([`WindowRows`]), in position order whatever row of the ring they stood at.
//!
//! The entries are [`SeqState`]'s with the ring's planes lent beside the stores; the plain entries refuse
//! such checkpoints by name, since a state without the rows would put a point back half. A point adopted by
//! a put-back holds no position until its rows are beside its stores, so one left without them is refused
//! by the cut that would read it.
//!
//! A take whose rows still wait for the lane ([`Checkpoints::kick`]) is landed first: a save reads the point,
//! and a put-back may hand its slot to another.

use cuda_core::{CudaStream, DeviceBuffer};

use super::super::bytes::{Fail, Put, Take};
use super::super::{Checkpoints, RingWindow};
use super::{Carried, Carry, Cuts, HostBytes, Identity, Lent, SeqState, StateHead, shape};
use crate::GpuError;
use crate::tensor::{dtoh_2d, host_filled_beside, htod_2d};

/// The window rows of one position: every plane's one after another, [`RingWindow::plane_len`] values each,
/// a head's rows in position order. A position below the window has fewer keys than the rows kept: they are
/// the last of the rows, and a point's rows before them are zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowRows(Vec<u16>);

impl WindowRows {
    /// The host bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        size_of_val(self.0.as_slice())
    }

    fn check(&self, win: &RingWindow) -> Result<(), GpuError> {
        let want = win.planes * win.plane_len();
        if self.0.len() == want {
            return Ok(());
        }
        Err(shape(format!(
            "a state of {} window values a position put back into {} planes of {}",
            self.0.len(),
            win.planes,
            win.plane_len()
        )))
    }
}

impl HostBytes for WindowRows {
    fn put(&self, w: &mut Put<'_>) -> Result<(), Fail> {
        w.array(&self.0)
    }

    fn take(r: &mut Take<'_>) -> Result<WindowRows, Fail> {
        r.array("a position's window rows").map(WindowRows)
    }
}

/// The ring planes of a body beside the stores it lends.
pub type Planes<'p, 'b> = &'p mut [&'b mut DeviceBuffer<u16>];

/// The values of a plane's copy that hold a key at a point of `at`: the runs of a head `keep` rows apart,
/// each of the keys below `at` the window keeps. A copy is `keep` rows long whatever `at` is, the rows the
/// positions below 0 wrap to first ([`runtime::stores::window_keep_runs`]), so the keys are its last rows.
fn held(win: &RingWindow, at: u32) -> impl Iterator<Item = std::ops::Range<usize>> {
    let (row, keep) = (win.head, win.keep());
    let n = keep.min(at as usize) * row;
    (1..=win.n_kv).map(move |h| h * keep * row - n..h * keep * row)
}

fn window(ckpt: &Checkpoints) -> Result<RingWindow, GpuError> {
    ckpt.win
        .ok_or_else(|| shape("window rows of checkpoints that hold stores alone"))
}

/// The rows `planes` hold of the keys below `at`, whole: a copy is `keep` rows of every head whatever `at` is.
fn read_rows(
    stream: &CudaStream,
    win: &RingWindow,
    at: u32,
    planes: &[&mut DeviceBuffer<u16>],
) -> Result<WindowRows, GpuError> {
    let one = win.plane_len();
    let mut rows = host_filled_beside::<u16>(stream, win.planes * one)?;
    let copies = win.copies(at);
    let mut sent = Ok(());
    'planes: for (plane, host) in planes.iter().zip(rows.chunks_exact_mut(one)) {
        let bytes = size_of_val(host);
        let base = host.as_mut_ptr().cast::<u8>();
        for &(dev_off, host_off, shape) in &copies {
            // SAFETY: `base + host_off` lies inside the plane's chunk, whose rest `dtoh_2d` checks the
            // copy against; the vector is neither read nor freed before the synchronize below, which
            // every path takes.
            sent = unsafe {
                dtoh_2d(
                    stream,
                    plane,
                    dev_off,
                    base.add(host_off),
                    bytes - host_off,
                    shape,
                )
            };
            if sent.is_err() {
                break 'planes;
            }
        }
    }
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(WindowRows(rows))
}

/// `rows` of the keys below `at` to the rows of the ring those keys stand at.
fn write_rows(
    stream: &CudaStream,
    win: &RingWindow,
    at: u32,
    planes: &mut [&mut DeviceBuffer<u16>],
    rows: &WindowRows,
) -> Result<(), GpuError> {
    let copies = win.copies(at);
    let mut sent = Ok(());
    'planes: for (plane, host) in planes.iter_mut().zip(rows.0.chunks_exact(win.plane_len())) {
        let bytes = size_of_val(host);
        let base = host.as_ptr().cast::<u8>();
        for &(dev_off, host_off, shape) in &copies {
            // SAFETY: as [`read_rows`]; `rows` outlives the synchronize below.
            sent = unsafe {
                htod_2d(
                    stream,
                    plane,
                    dev_off,
                    base.add(host_off),
                    bytes - host_off,
                    shape,
                )
            };
            if sent.is_err() {
                break 'planes;
            }
        }
    }
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(())
}

/// The rows of the point at `at` from its slot.
fn point_rows(ckpt: &Checkpoints, win: &RingWindow, at: u32) -> Result<WindowRows, GpuError> {
    let one = win.plane_len();
    let mut rows = vec![0u16; win.planes * one];
    for (dst, src) in rows.chunks_exact_mut(one).zip(ckpt.rows_at(at)?) {
        for r in held(win, at) {
            dst[r.clone()].copy_from_slice(&src[r]);
        }
    }
    Ok(WindowRows(rows))
}

/// Each of `points` with its rows, and those of the state's own position `at`, which `planes` hold.
fn carried(
    stream: &CudaStream,
    at: u32,
    planes: Planes<'_, '_>,
    points: &[u32],
    ckpt: &mut Checkpoints,
) -> Result<(WindowRows, Vec<(u32, WindowRows)>), GpuError> {
    let win = window(ckpt)?;
    ckpt.check_planes(planes)?;
    ckpt.settle(planes)?;
    let current = read_rows(stream, &win, at, planes)?;
    let points = points
        .iter()
        .map(|&p| Ok((p, point_rows(ckpt, &win, p)?)))
        .collect::<Result<Vec<_>, GpuError>>()?;
    Ok((current, points))
}

impl SeqState<WindowRows> {
    /// [`SeqState::save`] of a body whose checkpoints hold the window rows of `planes`: the state carries
    /// each position's.
    pub fn save_windowed(
        (stream, planes): (&CudaStream, Planes<'_, '_>),
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        points: &[u32],
        ckpt: &mut Checkpoints,
    ) -> Result<SeqState<WindowRows>, GpuError> {
        let (current, points) = carried(stream, positions, planes, points, ckpt)?;
        let carry = Carry {
            current,
            points,
            ckpt: Some(ckpt),
            cuts: Cuts::AtPoints,
        };
        Self::save_in(stream, who, positions, lent, carry)
    }

    /// [`SeqState::put_save`] of such a body: the bytes [`SeqState::save_windowed`] and [`SeqState::put`]
    /// write, the arrays straight from the card.
    pub fn put_save_windowed(
        w: &mut Put<'_>,
        (stream, planes): (&CudaStream, Planes<'_, '_>),
        who: &Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        points: &[u32],
        ckpt: &mut Checkpoints,
    ) -> Result<(), Fail> {
        let (current, points) =
            carried(stream, positions, planes, points, ckpt).map_err(Fail::card)?;
        let carry = Carried {
            current: &current,
            points: &points,
            ckpt: Some(ckpt),
            cuts: Cuts::AtPoints,
        };
        Self::put_live(w, stream, who, positions, lent, carry, |_| Ok(()))
    }

    /// [`SeqState::load_prefix`] onto such a body: the positions put back.
    pub fn load_prefix_windowed(
        &self,
        (stream, planes): (&CudaStream, Planes<'_, '_>),
        who: &Identity,
        lent: &mut Lent<'_, '_, '_>,
        ckpt: &mut Checkpoints,
        n: u32,
    ) -> Result<u32, GpuError> {
        let win = window(ckpt)?;
        ckpt.check_planes(planes)?;
        self.values().try_for_each(|v| v.check(&win))?;
        ckpt.settle(planes)?;
        let put = self.resume(stream, who, lent, Some(ckpt), Some(n))?;
        write_rows(stream, &win, put.at, planes, put.current)?;
        for (p, rows) in put.points {
            ckpt.adopt_rows(*p, &rows.0)?;
        }
        Ok(put.at)
    }

    /// The host bytes of the window rows it carries, beside [`SeqState::bytes`].
    #[must_use]
    pub fn window_bytes(&self) -> usize {
        self.values().map(WindowRows::bytes).sum()
    }
}

impl StateHead<WindowRows> {
    /// [`StateHead::check`] of a body whose checkpoints hold window rows.
    pub fn check_windowed(
        &self,
        lent: &Lent<'_, '_, '_>,
        ckpt: &Checkpoints,
    ) -> Result<(), GpuError> {
        let win = window(ckpt)?;
        self.current().check(&win)?;
        self.points().iter().try_for_each(|(_, v)| v.check(&win))?;
        self.check(lent, ckpt)
    }

    /// [`StateHead::take_arrays`] onto such a body.
    pub fn take_arrays_windowed(
        &self,
        r: &mut Take<'_>,
        (stream, planes): (&CudaStream, Planes<'_, '_>),
        lent: &mut Lent<'_, '_, '_>,
        ckpt: &mut Checkpoints,
    ) -> Result<(), Fail> {
        self.check_windowed(lent, ckpt).map_err(Fail::Refused)?;
        let win = window(ckpt).map_err(Fail::Refused)?;
        ckpt.check_planes(planes).map_err(Fail::Refused)?;
        ckpt.settle(planes).map_err(Fail::card)?;
        self.take_stores(r, stream, lent, ckpt)?;
        write_rows(stream, &win, self.positions(), planes, self.current()).map_err(Fail::card)?;
        for (p, rows) in self.points() {
            ckpt.adopt_rows(*p, &rows.0).map_err(Fail::card)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIN: RingWindow = RingWindow {
        planes: 2,
        n_kv: 2,
        head: 3,
        rows: 6,
        window: 4,
    };

    /// The rows kept of a head at a short position are its keys alone, the last of the copy as
    /// [`RingWindow::copies`] lands them; at a long one, all of them.
    #[test]
    fn a_short_position_holds_fewer_rows() {
        let of = |at| held(&WIN, at).collect::<Vec<_>>();
        assert_eq!(of(2), [3..9, 12..18]);
        let last = *WIN.copies(2).last().expect("the keys' run");
        assert_eq!((last.0, last.1), (0, WIN.head * size_of::<u16>()));
        assert_eq!(of(3), [0..9, 9..18]);
        assert_eq!(of(100), [0..9, 9..18]);
    }

    /// Rows go through the byte form as they stood, and are held to the window they are put back into.
    #[test]
    fn rows_of_another_window_are_refused() {
        let rows = WindowRows((0..36).collect());
        assert!(rows.check(&WIN).is_ok());
        assert_eq!(rows.bytes() as u64, WIN.bytes());
        let other = RingWindow { planes: 1, ..WIN };
        let e = rows.check(&other).expect_err("two planes' rows into one");
        assert!(e.to_string().contains("36 window values a position"), "{e}");
        let mut bytes = Vec::new();
        let mut w = Put::new(&mut bytes);
        rows.put(&mut w).unwrap_or_else(|_| panic!("a put"));
        w.flush().unwrap_or_else(|_| panic!("the end"));
        let mut src = bytes.as_slice();
        let mut r = Take::new(&mut src);
        let back = WindowRows::take(&mut r).unwrap_or_else(|_| panic!("a take"));
        assert_eq!(back, rows);
    }

    /// A state of two points and its own position goes to another sequence and back with the ring rows each
    /// stood with: written through bytes straight from the card, restored whole and at a point, and cut to a
    /// carried point after. The ring has 6 rows, so every row a position keeps was written over since.
    ///
    /// Mutants: [`SeqState::load_prefix_windowed`] without its `adopt_rows` loop: the cut is refused, the slot
    /// holding no position. [`held`] over the first rows of a copy: the point at 2 comes back without its
    /// last key.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_windowed_state_goes_and_comes_back() {
        let (cuda, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let who = Identity {
            arch: "test",
            file: "/x".into(),
            card: "card".to_owned(),
            ctx: 64,
        };
        let value = |plane: usize, head: usize, p: usize, e: usize| {
            u16::try_from(1 + p * 32 + plane * 16 + head * 8 + e).expect("a small value")
        };
        // The ring as `n` positions leave it, over what `from` positions left.
        let ring = |n: usize| -> Vec<Vec<u16>> {
            (0..WIN.planes)
                .map(|i| {
                    let mut v = vec![0u16; WIN.store_len()];
                    for p in 0..n {
                        for h in 0..WIN.n_kv {
                            for e in 0..WIN.head {
                                v[(h * WIN.rows + p % WIN.rows) * WIN.head + e] = value(i, h, p, e);
                            }
                        }
                    }
                    v
                })
                .collect()
        };
        let mut store = DeviceBuffer::<f32>::zeroed(&stream, 3).expect("a store");
        let mut planes: Vec<DeviceBuffer<u16>> = ring(0)
            .iter()
            .map(|v| DeviceBuffer::from_host(&stream, v).expect("a plane"))
            .collect();
        let stand = |n: usize, store: &mut DeviceBuffer<f32>, planes: &mut [DeviceBuffer<u16>]| {
            store
                .copy_from_host(&stream, &[n as f32, 0.5, -1.0])
                .expect("the store");
            for (p, v) in planes.iter_mut().zip(ring(n)) {
                p.copy_from_host(&stream, &v).expect("the plane");
            }
        };
        let mut c = Checkpoints::sequence_windowed(&cuda, vec![3], WIN, 512, 0).expect("points");
        for at in [2usize, 9] {
            stand(at, &mut store, &mut planes);
            let mut lent: Vec<_> = planes.iter_mut().collect();
            // The second is taken inside a walk.
            if at == 2 {
                c.take_with(&stream, 2, &mut [&mut store], &mut lent)
                    .expect("a take");
                // As a body before its next launch: the rows go to the lane, and a write past the
                // ring's reach waits for them.
                c.kick(&lent).expect("the rows go to the lane");
                c.fence(9).expect("a fence past the reach");
            } else {
                let mut open = c
                    .open_take_with(&stream, 9, &mut [&mut store], &mut lent)
                    .expect("an open take")
                    .expect("a new point");
                c.copy(&stream, &mut open, 0, &store).expect("the store");
                for (i, p) in lent.iter_mut().enumerate() {
                    c.copy_plane(&stream, &mut open, i, p).expect("a plane");
                }
                c.seal(&stream, open).expect("a seal");
            }
        }
        stand(15, &mut store, &mut planes);
        let save = |c: &mut Checkpoints,
                    store: &mut DeviceBuffer<f32>,
                    planes: &mut [DeviceBuffer<u16>]| {
            let mut lent: Vec<_> = planes.iter_mut().collect();
            let stores = Lent {
                positional: &mut [],
                recurrent: &mut [store],
            };
            SeqState::save_windowed((&stream, &mut lent), who.clone(), 15, &stores, &[2, 9], c)
                .expect("a save")
        };
        let state = save(&mut c, &mut store, &mut planes);
        assert_eq!(state.window_bytes() as u64, 3 * WIN.bytes());
        let (mut held, mut live) = (Vec::new(), Vec::new());
        {
            let mut w = Put::new(&mut held);
            state.put(&mut w).unwrap_or_else(|_| panic!("a put"));
            w.flush().unwrap_or_else(|_| panic!("the end"));
        }
        {
            let mut w = Put::new(&mut live);
            let mut lent: Vec<_> = planes.iter_mut().collect();
            let stores = Lent {
                positional: &mut [],
                recurrent: &mut [&mut store],
            };
            SeqState::put_save_windowed(
                &mut w,
                (&stream, &mut lent),
                &who,
                15,
                &stores,
                &[2, 9],
                &mut c,
            )
            .unwrap_or_else(|_| panic!("a streamed save"));
            w.flush().unwrap_or_else(|_| panic!("the end"));
        }
        assert_eq!(held, live, "the two saves' bytes");
        // The rows of the keys a position keeps, of a plane as the card holds it.
        let kept = |plane: &[u16], at: usize| -> Vec<u16> {
            (0..WIN.n_kv)
                .flat_map(|h| {
                    (at.saturating_sub(WIN.keep())..at).flat_map(move |p| {
                        let r = (h * WIN.rows + p % WIN.rows) * WIN.head;
                        r..r + WIN.head
                    })
                })
                .map(|i| plane[i])
                .collect()
        };
        for (ask, at) in [(15u32, 15usize), (14, 9), (8, 2)] {
            stand(31, &mut store, &mut planes);
            c.clear();
            let mut lent: Vec<_> = planes.iter_mut().collect();
            let mut stores = Lent {
                positional: &mut [],
                recurrent: &mut [&mut store],
            };
            let put = state
                .load_prefix_windowed((&stream, &mut lent), &who, &mut stores, &mut c, ask)
                .expect("a put-back");
            assert_eq!(put as usize, at);
            assert_eq!(store.to_host_vec(&stream).expect("store")[0], at as f32);
            for (i, p) in planes.iter().enumerate() {
                let got = kept(&p.to_host_vec(&stream).expect("plane"), at);
                assert_eq!(got, kept(&ring(at)[i], at), "plane {i} at {at}");
            }
            // The point under it, adopted with its rows, is a cut's.
            if at > 2 {
                c.cut(2, put).expect("a cut");
                let mut lent: Vec<_> = planes.iter_mut().collect();
                c.apply_with(&stream, &mut [&mut store], &mut lent)
                    .expect("the point's stores and rows");
                for (i, p) in planes.iter().enumerate() {
                    let got = kept(&p.to_host_vec(&stream).expect("plane"), 2);
                    assert_eq!(got, kept(&ring(2)[i], 2), "plane {i} cut to 2");
                }
            }
        }
        // Without its rows a state is refused, and says of what.
        let mut stores = Lent {
            positional: &mut [],
            recurrent: &mut [&mut store],
        };
        c.clear();
        let e = state
            .load(&stream, &who, &mut stores, &mut c)
            .expect_err("a plain put-back");
        assert!(e.to_string().contains("hold window rows"), "{e}");
    }
}
