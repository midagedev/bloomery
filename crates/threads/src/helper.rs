//! Helper threads' placement: the one owner of where a thread the engine
//! spawns beside its step thread runs.
//!
//! On Linux a thread inherits its spawner's affinity mask (Windows starts a
//! thread on the process's mask, [`os::THREAD_INHERITS_AFFINITY`]). A binary
//! that pins its step thread to one cpu ([`crate::Pool::pin_caller`]) would
//! hand every helper it spawns later that one cpu, and the helper's work would
//! take turns with the step on it. [`spawn_helper`] places the new thread
//! before its body runs, as its [`Placement`] says: on a cpu, on the SMT sibling of a cpu (the pool
//! runs one thread a physical core, so each core's other logical cpu idles),
//! on a whole core (a cpu and its sibling, a core the pool leaves), or
//! floating. A pin the kernel refuses, or a sibling a core does not have,
//! floats instead, and the list says so; floating off an inherited one-cpu
//! mask widens the mask to every cpu (the kernel keeps it inside the
//! process's cpuset). A mask that cannot be read or widened is a named error
//! and the body never runs. Every placed helper is listed ([`helpers`]) with
//! what it asked for, where it runs and its mask's size, for the binaries'
//! `helper` records. The cpus of the pinned ones that still run are kept beside that list, so a helper that asks for no
//! cpu of its own but for one nobody has finds it ([`free_beside_caller`]).

use std::sync::mpsc;
use std::sync::{Mutex, PoisonError};
use std::thread::JoinHandle;

/// Why a helper was not placed.
#[derive(Debug)]
pub enum HelperError {
    /// The thread could not be spawned.
    Spawn(std::io::Error),
    /// The kernel would not report the new thread's own mask.
    ReadMask,
    /// The kernel refused to widen an inherited one-cpu mask: the helper
    /// would share its spawner's cpu.
    Widen,
    /// The thread ended before it reported its placement.
    Exited,
}

impl HelperError {
    /// The error in words, for callers whose errors carry a static string.
    #[must_use]
    pub fn what(&self) -> &'static str {
        match self {
            HelperError::Spawn(_) => "the helper thread could not be spawned",
            HelperError::ReadMask => "sched_getaffinity refused the helper thread its own mask",
            HelperError::Widen => {
                "sched_setaffinity refused to widen the helper's inherited one-cpu mask: it would \
                 share its spawner's cpu"
            }
            HelperError::Exited => "the helper thread exited before it placed itself",
        }
    }
}

impl std::fmt::Display for HelperError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HelperError::Spawn(e) => write!(f, "{}: {e}", self.what()),
            _ => f.write_str(self.what()),
        }
    }
}

impl std::error::Error for HelperError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HelperError::Spawn(e) => Some(e),
            _ => None,
        }
    }
}

/// Where a helper asks to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Pinned to this cpu.
    Pin(usize),
    /// Pinned to the SMT sibling of this cpu.
    Sibling(usize),
    /// Pinned to the whole core of this cpu: the cpu and its SMT sibling (the
    /// cpu alone on a core without one). A core the worker pool leaves, for
    /// a thread that spins.
    Core(usize),
    /// Floating.
    Float,
}

impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Placement::Pin(c) => write!(f, "pin:{c}"),
            Placement::Sibling(c) => write!(f, "sibling:{c}"),
            Placement::Core(c) => write!(f, "core:{c}"),
            Placement::Float => f.write_str("float"),
        }
    }
}

/// The threads a helper splits one large read over, itself included, and
/// where that count comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    pub threads: usize,
    pub from: PartsFrom,
}

/// Where a helper's [`Parts`] count comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartsFrom {
    /// The worker pool's participants on this machine ([`crate::report`]):
    /// the cores the process's cpu mask leaves, or `BLOOMERY_THREADS`.
    Pool,
    /// The caller named the count.
    Asked,
}

impl Parts {
    /// One thread: the helper reads every job alone.
    pub const ALONE: Parts = Parts::asked(1);

    /// `threads` threads, as the caller names them.
    #[must_use]
    pub const fn asked(threads: usize) -> Parts {
        Parts {
            threads,
            from: PartsFrom::Asked,
        }
    }

    /// As many threads as the worker pool has participants on this machine
    /// ([`crate::report`]): a read the step thread waits for runs over the
    /// cpus its own pool would.
    ///
    /// # Panics
    ///
    /// Panics by name when the worker pool's plan cannot be read.
    #[must_use]
    pub fn pool() -> Parts {
        let plan = match crate::report() {
            Ok(plan) => plan,
            Err(error) => panic!("helper parts: cannot read the worker pool plan: {error}"),
        };
        Parts {
            threads: plan.threads,
            from: PartsFrom::Pool,
        }
    }
}

impl std::fmt::Display for PartsFrom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PartsFrom::Pool => "pool",
            PartsFrom::Asked => "asked",
        })
    }
}

/// A placed helper as [`helpers`] lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Helper {
    pub name: String,
    /// What it asked for.
    pub asked: Placement,
    /// The cpu it is pinned to (the core's own cpu for [`Placement::Core`]);
    /// `None` when it floats.
    pub pinned: Option<usize>,
    /// Cpus in its mask once placed.
    pub cpus: usize,
    /// The threads it splits one read over ([`spawn_parted`]).
    pub parts: Parts,
}

static HELPERS: Mutex<Vec<Helper>> = Mutex::new(Vec::new());

/// Every helper [`spawn_helper`] placed in this process, in spawn order.
#[must_use]
pub fn helpers() -> Vec<Helper> {
    HELPERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// The cpus the pinned helpers that run now hold.
static SEATED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// A pinned helper's cpus in [`SEATED`], held by its thread until its body has ended.
struct Seat(Vec<usize>);

impl Seat {
    fn take(cpus: Vec<usize>) -> Seat {
        let mut seated = SEATED.lock().unwrap_or_else(PoisonError::into_inner);
        seated.extend(&cpus);
        Seat(cpus)
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        let mut seated = SEATED.lock().unwrap_or_else(PoisonError::into_inner);
        for cpu in &self.0 {
            if let Some(at) = seated.iter().position(|c| c == cpu) {
                seated.swap_remove(at);
            }
        }
    }
}

/// Spawn thread `name`, place it as `asked` (a pin the kernel refuses or a
/// sibling the core lacks floats, off any one-cpu mask it inherited), then
/// run `body` on it. Returns once the thread is placed: its handle and the
/// cpu it is pinned to (`None` when it floats). A placement error ends the
/// thread before `body` runs and is returned once it has ended.
pub fn spawn_helper<F>(
    name: &str,
    asked: Placement,
    body: F,
) -> Result<(JoinHandle<()>, Option<usize>), HelperError>
where
    F: FnOnce() + Send + 'static,
{
    spawn_parted(name, asked, Parts::ALONE, body)
}

/// [`spawn_helper`] for a helper whose body splits one read over `parts`
/// threads, listed with the helper.
pub fn spawn_parted<F>(
    name: &str,
    asked: Placement,
    parts: Parts,
    body: F,
) -> Result<(JoinHandle<()>, Option<usize>), HelperError>
where
    F: FnOnce() + Send + 'static,
{
    let (placed_tx, placed_rx) = mpsc::channel::<Result<(Option<usize>, usize), HelperError>>();
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let cpus = match asked {
                Placement::Pin(c) => vec![c],
                Placement::Sibling(c) => sibling_of(c).into_iter().collect(),
                Placement::Core(c) => std::iter::once(c).chain(sibling_of(c)).collect(),
                Placement::Float => Vec::new(),
            };
            let placed = place(&cpus).and_then(|p| Ok((p, mask()?.len())));
            let ok = placed.is_ok();
            let _seat = matches!(placed, Ok((Some(_), _))).then(|| Seat::take(cpus));
            if placed_tx.send(placed).is_ok() && ok {
                body();
            }
        })
        .map_err(HelperError::Spawn)?;
    let placed = placed_rx.recv().map_err(|_| HelperError::Exited);
    match placed {
        Ok(Ok((pinned, cpus))) => {
            HELPERS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Helper {
                    name: name.to_owned(),
                    asked,
                    pinned,
                    cpus,
                    parts,
                });
            Ok((handle, pinned))
        }
        Ok(Err(e)) | Err(e) => {
            let _ = handle.join();
            Err(e)
        }
    }
}

/// Place the calling thread as a [`Placement::Float`] helper, for a thread a
/// caller spawned itself, a scoped one, which [`spawn_helper`]'s `'static`
/// body cannot be: a one-cpu mask inherited from its spawner is widened to
/// every cpu, so the thread does not take turns with the spawner on its cpu.
/// A mask that cannot be read or widened is a named error.
pub fn float_caller() -> Result<(), HelperError> {
    place(&[]).map(|_| ())
}

/// The calling thread's SMT sibling when it is pinned to one cpu. `None` for
/// a floating caller or a core without SMT.
#[must_use]
pub fn caller_sibling() -> Option<usize> {
    sibling_of(sole_cpu().ok()??)
}

/// Why [`free_beside_caller`] has no cpu to give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoCpu {
    /// The calling thread is not pinned to one cpu.
    CallerFloats,
    /// The pool's workers are not pinned, so no cpu is known to be free.
    PoolFloats,
    /// Every cpu of the process has a thread of the engine's: a machine without SMT, whose pool takes each core.
    AllHeld,
}

impl std::fmt::Display for NoCpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NoCpu::CallerFloats => "its cpu is not pinned",
            NoCpu::PoolFloats => "the pool's workers are not pinned, so no cpu is known to be free",
            NoCpu::AllHeld => "every cpu of the process has a thread of the engine's",
        })
    }
}

/// The cpu for a helper that works for the calling thread and may take none from another thread of the engine's: of the
/// process's cpus, the nearest to the caller's that no worker of the pool, no planned link pump and no running pinned
/// helper holds ([`nearest_free`]), or why there is none. Builds the pool.
pub fn free_beside_caller() -> Result<usize, NoCpu> {
    let near = sole_cpu().ok().flatten().ok_or(NoCpu::CallerFloats)?;
    let pool = crate::pool();
    if pool.pin_failed() {
        return Err(NoCpu::PoolFloats);
    }
    let plan = pool.plan();
    let planned = plan.pump.iter().flat_map(|p| &p.cpus);
    let mut held: Vec<usize> = (plan.workers.iter().chain([&plan.caller]).chain(planned))
        .map(|&c| c as usize)
        .collect();
    held.extend(SEATED.lock().unwrap_or_else(PoisonError::into_inner).iter());
    nearest_free(near, pool.topology(), sibling_of, &held).ok_or(NoCpu::AllHeld)
}

/// Of the cpus `groups` lists by L3, the nearest to `near` that is not in `held`: the other cpu of `near`'s own core, then
/// one of its L3, then any, and of two as near the one whose core nobody of `held` is on.
fn nearest_free(
    near: usize,
    groups: &[Vec<u32>],
    sibling: impl Fn(usize) -> Option<usize>,
    held: &[usize],
) -> Option<usize> {
    let (near_id, own) = (u32::try_from(near).ok()?, sibling(near));
    let mut best = None;
    for group in groups {
        let far = !group.contains(&near_id);
        for cpu in group.iter().map(|&c| c as usize) {
            if cpu == near || held.contains(&cpu) {
                continue;
            }
            let shared = sibling(cpu).is_some_and(|s| held.contains(&s));
            let rank = (own != Some(cpu), far, shared);
            if best.is_none_or(|(least, _)| rank < least) {
                best = Some((rank, cpu));
            }
        }
    }
    best.map(|(_, cpu)| cpu)
}

/// The other logical cpu of `cpu`'s core
/// (`/sys/devices/system/cpu/cpu<c>/topology/thread_siblings_list`); `None`
/// for a core without SMT.
#[cfg(target_os = "linux")]
#[must_use]
pub fn sibling_of(cpu: usize) -> Option<usize> {
    let list = std::fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    ))
    .ok()?;
    cpu_list(&list).find(|&c| c != cpu)
}

/// The other logical cpu of `cpu`'s core, from the processor information the
/// system lists; `None` for a core without SMT or a machine that lists none.
#[cfg(windows)]
#[must_use]
pub fn sibling_of(cpu: usize) -> Option<usize> {
    let cpu = u32::try_from(cpu).ok()?;
    let groups = os::l3_groups().ok()?;
    let core = groups
        .iter()
        .flat_map(|group| &group.cores)
        .find(|core| core.contains(&cpu))?;
    core.iter().copied().find(|&c| c != cpu).map(|c| c as usize)
}

/// No sysfs SMT sibling is available on macOS.
#[cfg(target_os = "macos")]
#[must_use]
pub fn sibling_of(_cpu: usize) -> Option<usize> {
    None
}

/// The cpus of the calling thread's mask.
pub fn mask() -> Result<Vec<usize>, HelperError> {
    crate::mask_cpus()
        .map(|cpus| cpus.into_iter().map(|c| c as usize).collect())
        .map_err(|_| HelperError::ReadMask)
}

/// The one cpu the calling thread's mask holds; `None` for a mask of more
/// than one cpu.
fn sole_cpu() -> Result<Option<usize>, HelperError> {
    let m = mask()?;
    Ok(match m.as_slice() {
        &[cpu] => Some(cpu),
        _ => None,
    })
}

/// Place the calling thread: pinned to `cpus` when any are asked for and the
/// kernel allows it (`Some` of the first), else floating (`None`), a one-cpu
/// mask widened.
fn place(cpus: &[usize]) -> Result<Option<usize>, HelperError> {
    if let Some(&c) = cpus.first()
        && pin_to(cpus)
    {
        return Ok(Some(c));
    }
    if sole_cpu()?.is_some() && !float_everywhere() {
        return Err(HelperError::Widen);
    }
    Ok(None)
}

/// Widen the calling thread's affinity to every cpu the set can name; false
/// when the kernel refuses.
fn float_everywhere() -> bool {
    os::float_everywhere().is_ok()
}

/// Pin the calling thread to `cpus`; false when the kernel refuses (a
/// container, a cpu outside the process's set).
fn pin_to(cpus: &[usize]) -> bool {
    let cpus: Result<Vec<u32>, _> = cpus.iter().map(|&c| u32::try_from(c)).collect();
    cpus.is_ok_and(|cpus| os::set_mask(&cpus).is_ok())
}

/// The cpus of a sysfs cpu list (`0,32`, `0-1`, `0-3,8`); a malformed entry
/// ends the list.
#[cfg(target_os = "linux")]
fn cpu_list(text: &str) -> impl Iterator<Item = usize> + '_ {
    text.trim()
        .split(',')
        .map_while(|part| match part.split_once('-') {
            Some((a, b)) => Some(a.parse::<usize>().ok()?..=b.parse::<usize>().ok()?),
            None => part.parse::<usize>().ok().map(|c| c..=c),
        })
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::{PoisonError, SEATED, Seat, nearest_free};

    /// Two L3 groups of four cores of two cpus each, core `c`'s other cpu `c + 8`.
    fn machine() -> (Vec<Vec<u32>>, impl Fn(usize) -> Option<usize> + Copy) {
        let groups = vec![
            vec![0, 1, 2, 3, 8, 9, 10, 11],
            vec![4, 5, 6, 7, 12, 13, 14, 15],
        ];
        (groups, |c| (c < 16).then_some(c ^ 8))
    }

    /// The caller on cpu 5 of a machine whose pool runs one thread a core: its own core's other cpu, and where a helper
    /// has that, the other cpu of a core of its L3; a whole core the pool leaves there goes before a shared one; the other
    /// L3 only once its own is full, and none where every cpu is held.
    /// Mutants: a held cpu taken; the own core, the L3 or the whole core not preferred.
    #[test]
    fn a_helper_takes_the_nearest_cpu_nobody_holds() {
        let (groups, sibling) = machine();
        let take = |held: &[usize]| nearest_free(5, &groups, sibling, held);
        let pool: Vec<usize> = (0..8).collect();
        let with = |more: &[usize]| [&pool[..], more].concat();
        assert_eq!(take(&pool), Some(13));
        assert_eq!(take(&with(&[13])), Some(12));
        assert_eq!(take(&with(&[12, 13, 14, 15])), Some(8));
        assert_eq!(take(&with(&[8, 9, 10, 11, 12, 13, 14, 15])), None);
        // Cores 3 and 6 are left by the pool, and core 4's thread sits on its second cpu.
        let short = [0, 1, 2, 12, 5, 7, 13];
        let with = |more: &[usize]| [&short[..], more].concat();
        assert_eq!(take(&short), Some(6), "a whole core of its L3");
        assert_eq!(take(&with(&[6, 14])), Some(4), "its L3, shared");
        assert_eq!(
            take(&with(&[6, 14, 4, 15])),
            Some(3),
            "a whole core of the other"
        );
        // A machine of one cpu a core has the cores the pool leaves, or none.
        let single = |held: &[usize]| nearest_free(1, &[vec![0, 1, 2]], |_| None, held);
        assert_eq!((single(&[0, 1]), single(&[0, 1, 2])), (Some(2), None));
    }

    /// A seat is held while its helper runs, and two on one cpu are two. Mutant: a drop that leaves the cpu, or takes
    /// both.
    #[test]
    fn a_seat_is_given_back() {
        // Past every cpu a machine has: other tests' helpers hold theirs meanwhile.
        const CPU: usize = 1 << 20;
        let held = || {
            let seated = SEATED.lock().unwrap_or_else(PoisonError::into_inner);
            seated.iter().filter(|&&c| c == CPU).count()
        };
        let (a, b) = (Seat::take(vec![CPU, CPU + 1]), Seat::take(vec![CPU]));
        assert_eq!(held(), 2);
        drop(a);
        assert_eq!(held(), 1);
        drop(b);
        assert_eq!(held(), 0);
    }
}
