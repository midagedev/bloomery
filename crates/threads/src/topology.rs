//! Where the pool's threads can sit: the machine's L3 groups read from sysfs
//! ([`detect_topology`]), cut to the cpus the process may run on
//! ([`Shape::for_link`], the one owner of the pool's placement rule), and the
//! report of the result ([`PoolPlan`]) a plan prints before any thread is
//! spawned. A load with a node tier link also has the pool leave a core for
//! the link's pump thread ([`PumpSeat`]). Nothing here
//! calls the kernel's affinity calls: the mask is an argument, so a test names
//! the mask it cuts by.

use std::fmt;
use std::ops::Range;

use bloomery_levers::LinkPump;

use crate::helper::Placement;

#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        if let Some((a, b)) = part.split_once('-') {
            for c in a.trim().parse::<u32>().unwrap()..=b.trim().parse::<u32>().unwrap() {
                out.push(c);
            }
        } else {
            out.push(part.trim().parse().unwrap());
        }
    }
    out
}

/// One shared L3 as the topology reads it: its cores, each core's logical
/// cpus (the lowest first), and its size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CcdGroup {
    pub(crate) cores: Vec<Vec<u32>>,
    /// The L3's size in bytes; 0 where sysfs does not say.
    pub(crate) l3_bytes: u64,
}

/// What sysfs said of the machine's cpus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Topology {
    pub(crate) groups: Vec<CcdGroup>,
    /// Sysfs listed the cpus' siblings. `false`: a machine with no topology
    /// files, whose `groups` are empty; [`Shape::for_link`] takes the cpus of the
    /// process's mask as the cores of one group.
    pub(crate) read: bool,
}

/// `cache/index3/size` as bytes: `32768K`, `32M`, `1G` or a bare count;
/// `None` for anything else.
#[cfg(any(target_os = "linux", test))]
fn parse_cache_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (digits, unit) = match s.char_indices().last()? {
        (i, 'K' | 'k') => (&s[..i], 1u64 << 10),
        (i, 'M' | 'm') => (&s[..i], 1 << 20),
        (i, 'G' | 'g') => (&s[..i], 1 << 30),
        (_, c) if c.is_ascii_digit() => (s, 1),
        _ => return None,
    };
    digits.parse::<u64>().ok()?.checked_mul(unit)
}

/// The L3 size `read` found at `path`, a `cache/index3/size`: 0 where there is
/// no such file (the topology does not say — a container, a VM). A file that is
/// there and holds no size, or cannot be read, panics by name: a cap taken from
/// it must not be a 0 that looks like an absent L3.
#[cfg(any(target_os = "linux", test))]
fn l3_size(path: &str, read: std::io::Result<String>) -> u64 {
    match read {
        Ok(text) => parse_cache_size(&text).unwrap_or_else(|| {
            panic!("{path} holds {text:?}, not a cache size (K, M, G or a byte count)")
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => panic!("{path}: {e}"),
    }
}

/// Detect the L3 (CCD) topology: one group per shared L3 — its cores' cpus
/// and its size — sorted by primary core id. The primary hyperthread of each
/// core is its lowest sibling id. Ported from `crates/q3k-cpu/src/main.rs:324`
/// (`ccd_topology`), restructured so the physical-core count is recoverable
/// and a core's cpus stay together.
#[cfg(target_os = "linux")]
pub(crate) fn detect_topology() -> Topology {
    detect_with(&|path| std::fs::read_to_string(path))
}

/// The machine's cpu topology: the performance level's cores and the cache
/// they share. The platform names no cpu's level, so the performance level
/// takes the machine's lowest logical cpu ids — one core a physical cpu of
/// the level — and the cache it shares stands where the L3 stands. The pool
/// floats on this platform (it has no per-thread mask), so the ids shape
/// the plan's report and the threads' placement among the level's cores.
#[cfg(target_os = "macos")]
pub(crate) fn detect_topology() -> Topology {
    let levels = os::perf_levels().unwrap_or_else(|e| panic!("the performance levels: {e}"));
    let Some(performance) = levels.first() else {
        return Topology {
            groups: Vec::new(),
            read: false,
        };
    };
    let cores = (0..performance.physical_cpus)
        .map(|cpu| vec![cpu])
        .collect::<Vec<Vec<u32>>>();
    Topology {
        groups: vec![CcdGroup {
            cores,
            l3_bytes: performance.l2_bytes,
        }],
        read: true,
    }
}

/// The machine's L3 topology from the processor information the system
/// lists: one group per shared L3, its cores' cpus and its size. A system
/// that lists no L3 (a virtual machine) reads as no topology, which
/// [`Shape::for_link`] stands the mask's cpus in for.
#[cfg(windows)]
pub(crate) fn detect_topology() -> Topology {
    let groups = os::l3_groups().unwrap_or_else(|e| panic!("the processor topology: {e}"));
    let groups: Vec<CcdGroup> = groups
        .into_iter()
        .map(|group| CcdGroup {
            cores: group.cores,
            l3_bytes: group.bytes,
        })
        .collect();
    Topology {
        read: !groups.is_empty(),
        groups,
    }
}

/// [`detect_topology`] over `read`, the reader of a sysfs file.
#[cfg(any(target_os = "linux", test))]
fn detect_with(read: &dyn Fn(&str) -> std::io::Result<String>) -> Topology {
    let read_sys = |path: &str| read(path).ok();
    let mut groups: Vec<(String, Vec<u32>)> = Vec::new(); // (l3 key, primaries)
    let mut cpu = 0u32;
    while let Some(sib) = read_sys(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    )) {
        let siblings = parse_cpu_list(&sib);
        let primary = *siblings.iter().min().unwrap();
        if primary == cpu {
            let l3 = read_sys(&format!(
                "/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
            ))
            .unwrap_or_default();
            match groups.iter_mut().find(|(k, _)| *k == l3) {
                Some((_, v)) => v.push(cpu),
                None => groups.push((l3, vec![cpu])),
            }
        }
        cpu += 1;
    }
    if groups.is_empty() {
        // No sysfs topology (container?): no groups. The mask's cpus stand in
        // for them ([`Shape::for_link`]), so the pool still has a default thread
        // count of the cpus there are.
        return Topology {
            groups: Vec::new(),
            read: false,
        };
    }
    groups.sort_by_key(|(_, v)| v[0]);
    let groups = groups
        .into_iter()
        .map(|(_, primaries)| {
            let path = format!(
                "/sys/devices/system/cpu/cpu{}/cache/index3/size",
                primaries[0]
            );
            let l3_bytes = l3_size(&path, read(&path));
            let cores = primaries
                .into_iter()
                .map(|p| {
                    let sib = parse_cpu_list(
                        &read_sys(&format!(
                            "/sys/devices/system/cpu/cpu{p}/topology/thread_siblings_list"
                        ))
                        .unwrap_or_default(),
                    );
                    std::iter::once(p)
                        .chain(sib.into_iter().filter(|&s| s != p))
                        .collect()
                })
                .collect();
            CcdGroup { cores, l3_bytes }
        })
        .collect();
    Topology { groups, read: true }
}

/// What the process's cpu mask took from the topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    /// Cpus the topology lists, and of them the mask allows.
    pub topology_cpus: usize,
    pub kept_cpus: usize,
    /// Physical cores, and of them those with an allowed cpu.
    pub cores: usize,
    pub kept_cores: usize,
    /// L3 groups, and of them those with an allowed core.
    pub ccds: usize,
    pub kept_ccds: usize,
    /// Cpus the mask allows that the topology does not list.
    pub unlisted: usize,
    /// The mask shares no cpu with the topology, so the pool takes the mask's
    /// own cpus as one group of one-cpu cores.
    pub from_mask: bool,
}

impl fmt::Display for Cut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the process's cpu mask cuts the topology: {} of {} cpus allowed ({} of {} cores, \
             {} of {} L3 groups)",
            self.kept_cpus,
            self.topology_cpus,
            self.kept_cores,
            self.cores,
            self.kept_ccds,
            self.ccds
        )?;
        if self.unlisted > 0 {
            write!(
                f,
                "; {} allowed cpus are not in the topology",
                self.unlisted
            )?;
        }
        if self.from_mask {
            write!(
                f,
                "; none of the topology's cpus is allowed, so the pool takes the mask's own \
                 cpus as one group"
            )?;
        }
        Ok(())
    }
}

/// The pool's placement rule applied: which cpus its threads can take, and
/// how many threads it runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    /// One Vec per CCD (shared L3), logical cpu ids, primaries before
    /// siblings, every one allowed by the mask.
    pub(crate) topo: Vec<Vec<u32>>,
    /// Each CCD's allowed physical cores, parallel to `topo`: the first
    /// `cores[c]` cpus of `topo[c]` are one a core, the rest their siblings.
    pub(crate) cores: Vec<usize>,
    /// Each CCD's L3 in bytes, parallel to `topo`; 0 where sysfs does not say.
    pub(crate) l3: Vec<u64>,
    /// Cores with an allowed cpu: the default thread count.
    pub(crate) physical: usize,
    /// The pool's participants, the calling thread among them.
    pub(crate) threads: usize,
    /// The cpus the mask allows, ascending.
    pub(crate) allowed: Vec<u32>,
    /// `Some` when the mask took cpus from the topology.
    pub(crate) cut: Option<Cut>,
    /// Sysfs listed the topology ([`Topology::read`]).
    pub(crate) topology_read: bool,
    /// Where a node tier link's pump sits; `None` for a load with no such link.
    pub(crate) pump: Option<PumpSeat>,
}

impl Shape {
    /// [`Shape::for_link`] of a load with no node tier link: the placement
    /// rule a test reads on its own.
    #[cfg(test)]
    pub(crate) fn of(topology: Topology, mask: &[u32], threads: Option<usize>) -> Shape {
        Shape::for_link(topology, mask, threads, LinkPump::None)
    }

    /// `topology` cut to `mask` (the cpus the process may run on), with
    /// `threads` participants or, `None`, one per allowed core. A core whose
    /// lowest cpu the mask leaves out is represented by its lowest allowed
    /// one, so a mask of siblings alone still places one thread a core; a
    /// core with no allowed cpu, and a group with no allowed core, are out.
    /// A mask that shares no cpu with the topology takes its own cpus as one
    /// group of one-cpu cores, and so does a topology sysfs did not list
    /// (`read` false), which has no cpus to cut and so no cut to name.
    ///
    /// A load whose levers ask `link`, a node tier link, has a pump thread
    /// that spins on a logical cpu for the load's life. With the pump pinned
    /// (`BLOOMERY_LINK_PUMP=pin`, the opt-in) the pool leaves it a physical
    /// core: `threads` unset plans the pool one core smaller than the mask
    /// holds, and the pump sits on the core left; `threads` set stands, and
    /// the pump sits on a core the pool does not use when the mask holds one.
    /// A floating pump, asked or by the default, leaves the pool as a load
    /// with no node link has it. A pump that floats says why ([`SeatWhy`]).
    pub(crate) fn for_link(
        topology: Topology,
        mask: &[u32],
        threads: Option<usize>,
        link: LinkPump,
    ) -> Shape {
        let mut allowed = mask.to_vec();
        allowed.sort_unstable();
        allowed.dedup();
        assert!(!allowed.is_empty(), "the process's cpu mask holds no cpu");
        let listed: usize = topology
            .groups
            .iter()
            .flat_map(|g| &g.cores)
            .map(Vec::len)
            .sum();
        let cores: usize = topology.groups.iter().map(|g| g.cores.len()).sum();
        let ccds = topology.groups.len();
        let mut topo = Vec::new();
        let mut kept = Vec::new();
        let mut l3 = Vec::new();
        // Each kept group's cores' allowed cpus, parallel to `topo`'s primaries.
        let mut members: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut kept_cpus = 0;
        for g in &topology.groups {
            let mut primaries = Vec::new();
            let mut siblings = Vec::new();
            let mut cores_here = Vec::new();
            for core in &g.cores {
                let on: Vec<u32> = core
                    .iter()
                    .copied()
                    .filter(|c| allowed.binary_search(c).is_ok())
                    .collect();
                if let Some((&first, rest)) = on.split_first() {
                    primaries.push(first);
                    siblings.extend_from_slice(rest);
                    cores_here.push(on);
                }
            }
            if primaries.is_empty() {
                continue;
            }
            kept_cpus += primaries.len() + siblings.len();
            kept.push(primaries.len());
            primaries.extend(siblings);
            topo.push(primaries);
            members.push(cores_here);
            l3.push(g.l3_bytes);
        }
        let unlisted = allowed.len().saturating_sub(kept_cpus);
        let from_mask = topo.is_empty();
        if from_mask {
            kept_cpus = allowed.len();
            topo.push(allowed.clone());
            kept.push(allowed.len());
            members.push(allowed.iter().map(|&c| vec![c]).collect());
            l3.push(0);
        }
        let kept_cores: usize = kept.iter().sum();
        let physical = kept_cores;
        let cut =
            (topology.read && (from_mask || kept_cpus < listed || unlisted > 0)).then_some(Cut {
                topology_cpus: listed,
                kept_cpus: if from_mask { 0 } else { kept_cpus },
                cores,
                kept_cores: if from_mask { 0 } else { kept_cores },
                ccds,
                kept_ccds: if from_mask { 0 } else { topo.len() },
                unlisted,
                from_mask,
            });
        let (threads, pump) = PumpSeat::plan(link, threads, physical, |t| {
            let (ccd, slot) = ccd_slot(t, Spread::of(&topo, &kept));
            members[ccd][slot].clone()
        });
        Shape {
            topo,
            cores: kept,
            l3,
            physical,
            threads,
            allowed,
            cut,
            topology_read: topology.read,
            pump,
        }
    }

    /// The cpus the topology offers the pool's threads.
    pub(crate) fn cpus(&self) -> usize {
        self.topo.iter().map(Vec::len).sum()
    }

    /// Participants past the cpus there are: they share the last slot of
    /// their CCD ([`Shape::cpu_for`]); below it every participant has a cpu of
    /// its own.
    pub(crate) fn oversubscribed(&self) -> usize {
        self.threads.saturating_sub(self.cpus())
    }

    /// The CCDs the pool spreads over.
    pub(crate) fn spread(&self) -> Spread<'_> {
        Spread::of(&self.topo, &self.cores)
    }

    /// Participant `t`'s CCD and its slot in that CCD's cpu list (physical
    /// cores first), by [`ccd_slot`]. Beyond the cpus there are the last slot
    /// is shared rather than panicking.
    pub(crate) fn cpu_for(&self, t: usize) -> u32 {
        let (ccd, slot) = ccd_slot(t, self.spread());
        let g = &self.topo[ccd];
        g[slot.min(g.len() - 1)]
    }

    /// What building a pool of this shape says, a line each, none when the
    /// pool is the topology as sysfs listed it: the mask's cut, a topology
    /// sysfs did not list, and participants past the cpus there are.
    pub(crate) fn lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(cut) = &self.cut {
            lines.push(format!("bloomery-threads: {cut}; {} threads", self.threads));
        }
        if !self.topology_read {
            lines.push(format!(
                "bloomery-threads: sysfs lists no cpu topology: the pool takes the cpus of the \
                 process's mask as cores of one group ({} threads)",
                self.threads
            ));
        }
        if self.oversubscribed() > 0 {
            lines.push(format!(
                "bloomery-threads: {} threads over {} cpus: the last {} share the last slot of \
                 their L3 group",
                self.threads,
                self.cpus(),
                self.oversubscribed()
            ));
        }
        lines
    }

    /// Where the participants of this shape sit by CCD ([`crate::CcdMap`]),
    /// by the rule [`Shape::cpu_for`] pins by, with the active CCDs' L3 bytes.
    pub(crate) fn ccd_map(&'static self) -> crate::CcdMap {
        let map = crate::CcdMap {
            threads: self.threads,
            spread: self.spread(),
            l3_bytes: 0,
        };
        let l3_bytes = self.l3.iter().take(map.active()).sum();
        crate::CcdMap { l3_bytes, ..map }
    }

    /// The shape as a plan prints it.
    pub(crate) fn plan(&self) -> PoolPlan {
        PoolPlan {
            threads: self.threads,
            workers: (0..self.threads - 1).map(|t| self.cpu_for(t)).collect(),
            caller: self.cpu_for(self.threads - 1),
            allowed: self.allowed.clone(),
            cut: self.cut.clone(),
            pump: self.pump.clone(),
        }
    }
}

/// Where the pump thread of a node tier link sits, decided with the pool's
/// size ([`Shape::for_link`]): the one owner, so no link kind chooses a cpu
/// of its own. The thread spins on a logical cpu for the load's life; on a
/// cpu that shares a core with a pool thread it can slow that thread and the
/// pool's barrier waits for it, so a pinned pump (`BLOOMERY_LINK_PUMP=pin`,
/// the opt-in) takes a whole core the pool does not use; the default pump
/// floats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PumpSeat {
    /// The cpus of the core the pump is pinned to, the core's own cpu first
    /// and its SMT sibling after, every one in the process's mask. Empty: the
    /// pump floats.
    pub cpus: Vec<u32>,
    /// Why the pump sits where it does.
    pub why: SeatWhy,
}

/// Why a pump sits where it does ([`PumpSeat::why`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatWhy {
    /// `BLOOMERY_THREADS` unset and the pump pinned: the pool was planned one
    /// physical core smaller than the mask holds, and the pump sits on the
    /// core left.
    PoolShort,
    /// `BLOOMERY_THREADS` names fewer threads than the mask has cores: the
    /// pool keeps that count and the pump sits on a core outside it.
    ThreadsLeaveCore,
    /// `BLOOMERY_LINK_PUMP=float`: the pool is the one a load with no node
    /// link has and the pump floats.
    Asked,
    /// `BLOOMERY_LINK_PUMP` unset, whose default is `float`: the pool is the
    /// one a load with no node link has and the pump floats.
    Default,
    /// The mask holds one core: none to leave, the pool is that core and the
    /// pump floats on it.
    OneCore,
    /// `BLOOMERY_THREADS` names as many threads as the mask has cores, or
    /// more: no core is outside the pool, and the pump floats.
    ThreadsTakeEveryCore,
}

impl SeatWhy {
    /// The reason as a plan's line says it.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            SeatWhy::PoolShort => "pool-one-core-short",
            SeatWhy::ThreadsLeaveCore => "threads-leave-a-core",
            SeatWhy::Asked => "link-pump-float",
            SeatWhy::Default => "link-pump-default-float",
            SeatWhy::OneCore => "mask-holds-one-core",
            SeatWhy::ThreadsTakeEveryCore => "threads-take-every-core",
        }
    }
}

impl PumpSeat {
    /// Where the pump asks to run: the core's cpus ([`Placement::Core`] of
    /// its own cpu, the sibling joining it), or floating.
    #[must_use]
    pub fn placement(&self) -> Placement {
        match self.cpus.first() {
            Some(&c) => Placement::Core(c as usize),
            None => Placement::Float,
        }
    }

    /// The load's one line about the pump: where it sits, the pool beside it
    /// (`pool` participants) and why. `pinned` is the cpu the pump thread
    /// reports it is pinned to ([`crate::helper::spawn_helper`]); a pin the
    /// kernel refused floats and the line says so, never the seat's wish.
    #[must_use]
    pub fn line(&self, pool: usize, pinned: Option<usize>) -> String {
        let cpus = self
            .cpus
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        match (self.cpus.is_empty(), pinned) {
            (false, Some(_)) => format!(
                "link pump=pin cpu={cpus} pool={pool} why={}",
                self.why.word()
            ),
            (false, None) => format!(
                "link pump=float pool={pool} why=pin-refused asked={cpus} seat={}",
                self.why.word()
            ),
            (true, _) => format!("link pump=float pool={pool} why={}", self.why.word()),
        }
    }

    /// The pool's participants and the pump's seat for a load whose levers
    /// ask `link`, over a mask of `physical` cores: `threads` is
    /// `BLOOMERY_THREADS`; `core` is the cpus of the `t`-th core in the
    /// pool's placement order ([`ccd_slot`]), so a pool of `n` threads has
    /// the cores `n..physical` left.
    fn plan(
        link: LinkPump,
        threads: Option<usize>,
        physical: usize,
        core: impl Fn(usize) -> Vec<u32>,
    ) -> (usize, Option<PumpSeat>) {
        let float = |why| {
            Some(PumpSeat {
                cpus: Vec::new(),
                why,
            })
        };
        match (link, threads) {
            (LinkPump::None, _) => (threads.unwrap_or(physical).max(1), None),
            (LinkPump::Float, _) => (threads.unwrap_or(physical).max(1), float(SeatWhy::Asked)),
            (LinkPump::FloatDefault, _) => {
                (threads.unwrap_or(physical).max(1), float(SeatWhy::Default))
            }
            (LinkPump::Pin, None) if physical < 2 => (1, float(SeatWhy::OneCore)),
            (LinkPump::Pin, None) => (
                physical - 1,
                Some(PumpSeat {
                    cpus: core(physical - 1),
                    why: SeatWhy::PoolShort,
                }),
            ),
            (LinkPump::Pin, Some(n)) => {
                let n = n.max(1);
                if n < physical {
                    (
                        n,
                        Some(PumpSeat {
                            cpus: core(n),
                            why: SeatWhy::ThreadsLeaveCore,
                        }),
                    )
                } else {
                    (n, float(SeatWhy::ThreadsTakeEveryCore))
                }
            }
        }
    }
}

/// The CCDs a pool spreads over, as its placement rule ([`ccd_slot`]) reads
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Spread<'a> {
    /// This many CCDs, each with a core and a cpu for every participant it
    /// takes in turn: CCDs of equal core and cpu counts, or a grouping a test
    /// names.
    Even(usize),
    /// CCDs whose core or cpu counts differ: each CCD's cpus, of which the
    /// first `cores[c]` are one a physical core and the rest their siblings.
    Uneven {
        cpus: &'a [Vec<u32>],
        cores: &'a [usize],
    },
}

impl<'a> Spread<'a> {
    /// The spread over `cpus`, each CCD's cpus, the first `cores[c]` of CCD
    /// `c` one a physical core.
    pub(crate) fn of(cpus: &'a [Vec<u32>], cores: &'a [usize]) -> Spread<'a> {
        let counts = |c: usize| (cores[c], cpus[c].len());
        if (1..cpus.len()).all(|c| counts(c) == counts(0)) {
            Spread::Even(cpus.len())
        } else {
            Spread::Uneven { cpus, cores }
        }
    }

    /// The CCDs.
    pub(crate) fn len(self) -> usize {
        match self {
            Spread::Even(n) => n,
            Spread::Uneven { cpus, .. } => cpus.len(),
        }
    }

    /// The slots of CCD `c`'s cpu list that tier `tier` of an
    /// [`Spread::Uneven`] spread hands out: tier 0 its physical cores, tier 1
    /// their siblings.
    fn tier(cpus: &[Vec<u32>], cores: &[usize], c: usize, tier: usize) -> Range<usize> {
        if tier == 0 {
            0..cores[c]
        } else {
            cores[c]..cpus[c].len()
        }
    }

    /// The participants of `threads` on the CCDs before `c` (all of them for
    /// `c` at or past the last). Over [`Spread::Uneven`] CCDs the place
    /// [`ccd_slot`] gives the next participant, `threads`, says which rounds
    /// are complete and how far the open one has come.
    pub(crate) fn first_lane(self, threads: usize, c: usize) -> usize {
        let c = c.min(self.len());
        match self {
            Spread::Even(n) => {
                let (q, r) = (threads / n, threads % n);
                q * c + c.min(r)
            }
            Spread::Uneven { cpus, cores } => {
                let (next, slot) = ccd_slot(threads, self);
                let on = |g: usize| {
                    let before = usize::from(g < next);
                    match slot.checked_sub(cpus[next].len()) {
                        // Every cpu is taken and `past` rounds went over every CCD.
                        Some(past) => cpus[g].len() + past + before,
                        None => {
                            let tier = usize::from(slot >= cores[next]);
                            let r = slot - Self::tier(cpus, cores, next, tier).start;
                            let own = Self::tier(cpus, cores, g, tier);
                            own.start + if own.len() > r { r + before } else { own.len() }
                        }
                    }
                };
                (0..c).map(on).sum()
            }
        }
    }
}

/// Participant `t`'s place when the pool spreads over `spread`: its CCD and
/// its rank among that CCD's participants, the slot of the CCD's cpu list it
/// takes. Physical cores go first: round `r` hands one participant, in CCD
/// order, to each CCD holding more than `r` allowed cores, so no core takes
/// a second participant while another is free; then the siblings go out in
/// rounds the same way, so no cpu takes a second participant while another
/// is free; once every cpu has one, each round goes over every CCD and its
/// participants share their CCD's last slot. Over [`Spread::Even`] CCDs that
/// is CCD `t % n` as its `t / n`-th. The one owner of the rule: the pool pins
/// by it ([`crate::Pool`]) and [`crate::CcdMap`] answers by it.
pub(crate) fn ccd_slot(t: usize, spread: Spread<'_>) -> (usize, usize) {
    let (cpus, cores) = match spread {
        Spread::Even(n) => return (t % n, t / n),
        Spread::Uneven { cpus, cores } => (cpus, cores),
    };
    let mut left = t;
    for tier in 0..2 {
        let slots = |c: usize| Spread::tier(cpus, cores, c, tier);
        // Round `r` hands a slot of their own to the CCDs holding more than `r`.
        let rounds = (0..cpus.len()).map(|c| slots(c).len()).max().unwrap_or(0);
        for r in 0..rounds {
            let mut open = (0..cpus.len()).filter(|&c| slots(c).len() > r);
            let n = open.clone().count();
            if left < n {
                let c = open
                    .nth(left)
                    .expect("a round's participant is one of its open CCDs");
                return (c, slots(c).start + r);
            }
            left -= n;
        }
    }
    let c = left % cpus.len();
    (c, cpus[c].len() + left / cpus.len())
}

/// Where the pool's threads sit, before or after it is built: what a plan
/// prints so a broker can check every task of the process against its grant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolPlan {
    /// The pool's participants, the calling thread among them.
    pub threads: usize,
    /// Worker `t`'s cpu, `t` in `0..threads - 1`. Empty for a built pool
    /// whose pins failed: it floats over `allowed`.
    pub workers: Vec<u32>,
    /// The cpu of the dispatcher's slot, where `Pool::pin_caller` pins the
    /// calling thread. The pool never pins the caller on its own, nor the
    /// helper threads the engine spawns: those float over `allowed`.
    pub caller: u32,
    /// Every cpu the process may run on (its affinity mask), ascending.
    pub allowed: Vec<u32>,
    /// `Some` when the mask took cpus from the topology.
    pub cut: Option<Cut>,
    /// Where a node tier link's pump sits ([`PumpSeat`]); `None` for a load
    /// whose levers ask no node link, whose plan is then the pool's alone.
    pub pump: Option<PumpSeat>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine of `ccds` L3 groups of `cores` cores of two cpus each, laid
    /// out as the box does: core c of group g is cpu `g*cores + c`, its
    /// sibling `ccds*cores + g*cores + c`.
    fn machine(ccds: u32, cores: u32) -> Topology {
        let smt = ccds * cores;
        Topology {
            groups: (0..ccds)
                .map(|g| CcdGroup {
                    cores: (0..cores)
                        .map(|c| vec![g * cores + c, smt + g * cores + c])
                        .collect(),
                    l3_bytes: 32 << 20,
                })
                .collect(),
            read: true,
        }
    }

    fn all(n: u32) -> Vec<u32> {
        (0..n).collect()
    }

    /// An unconstrained mask keeps the topology as sysfs listed it: the
    /// primaries then the siblings of each group, a thread per core, no cut,
    /// and the pins the rule gave before the mask was read.
    #[test]
    fn a_mask_of_every_cpu_changes_nothing() {
        let t = machine(4, 8);
        let s = Shape::of(t.clone(), &all(64), None);
        assert!(s.cut.is_none());
        assert_eq!((s.physical, s.threads), (32, 32));
        assert_eq!(s.topo.len(), 4);
        for (g, cpus) in s.topo.iter().enumerate() {
            let g = g as u32;
            let want: Vec<u32> = (0..8)
                .map(|c| g * 8 + c)
                .chain((0..8).map(|c| 32 + g * 8 + c))
                .collect();
            assert_eq!(cpus, &want, "group {g}");
        }
        assert_eq!(s.l3, vec![32 << 20; 4]);
        // Worker t sits on CCD t % 4 as that CCD's t / 4-th cpu.
        let plan = s.plan();
        assert_eq!(plan.workers.len(), 31);
        assert_eq!(&plan.workers[..6], &[0, 8, 16, 24, 1, 9]);
        assert_eq!(plan.caller, 31);
        assert_eq!(plan.allowed, all(64));
        // The mask's order and repeats do not matter.
        let mut shuffled = all(64);
        shuffled.reverse();
        shuffled.extend(all(64));
        assert_eq!(Shape::of(t, &shuffled, None), s);
    }

    /// A mask of the first CCD's cpus: one group, its eight cores, no
    /// sibling dropped from it, and the cut says what the mask took.
    #[test]
    fn a_mask_of_one_ccd_cuts_the_others() {
        let mask: Vec<u32> = (0..8).chain(32..40).collect();
        let s = Shape::of(machine(4, 8), &mask, None);
        assert_eq!(s.topo, vec![(0..8).chain(32..40).collect::<Vec<u32>>()]);
        assert_eq!((s.physical, s.threads), (8, 8));
        let cut = s.cut.clone().expect("the mask cuts the topology");
        assert_eq!(
            (cut.topology_cpus, cut.kept_cpus, cut.cores, cut.kept_cores),
            (64, 16, 32, 8)
        );
        assert_eq!((cut.ccds, cut.kept_ccds, cut.unlisted), (4, 1, 0));
        assert!(!cut.from_mask);
        let line = cut.to_string();
        assert!(
            line.contains("16 of 64 cpus")
                && line.contains("8 of 32 cores")
                && line.contains("1 of 4 L3 groups"),
            "{line}"
        );
        // The workers of a one-group pool take that group's cpus in order.
        let plan = s.plan();
        assert_eq!(plan.workers, (0..7).collect::<Vec<u32>>());
        assert_eq!(plan.caller, 7);
        assert_eq!(plan.allowed, mask);
    }

    /// A mask of the primaries alone keeps a thread a core with no sibling to
    /// fall back on; a mask of the siblings alone represents each core by its
    /// sibling, so the pool still runs a thread a core.
    #[test]
    fn a_core_is_kept_by_the_cpu_the_mask_leaves_it() {
        let primaries: Vec<u32> = (0..32).collect();
        let s = Shape::of(machine(4, 8), &primaries, None);
        assert_eq!((s.physical, s.threads, s.cpus()), (32, 32, 32));
        assert_eq!(s.cut.as_ref().map(|c| c.kept_cpus), Some(32));
        let siblings: Vec<u32> = (32..64).collect();
        let s = Shape::of(machine(4, 8), &siblings, None);
        assert_eq!((s.physical, s.threads, s.cpus()), (32, 32, 32));
        assert_eq!(s.topo[1], (40..48).collect::<Vec<u32>>());
        // A core with one of its two cpus allowed.
        let s = Shape::of(machine(1, 2), &[1, 2], None);
        assert_eq!(s.topo, vec![vec![2, 1]], "cores in the group's order");
        assert_eq!(s.physical, 2);
        let s = Shape::of(machine(1, 2), &[1, 3], None);
        assert_eq!(s.topo, vec![vec![1, 3]], "one core, its two cpus");
        assert_eq!(s.physical, 1);
    }

    /// A thread count the lever gave stands over the cores there are, and
    /// the participants past the allowed cpus are counted: they share a slot.
    #[test]
    fn a_set_thread_count_past_the_cpus_is_counted() {
        let mask: Vec<u32> = vec![0, 1, 2, 3];
        let s = Shape::of(machine(1, 4), &mask, Some(6));
        assert_eq!((s.physical, s.threads, s.cpus()), (4, 6, 4));
        assert_eq!(s.oversubscribed(), 2);
        assert_eq!(s.cpu_for(5), 3);
        let s = Shape::of(machine(1, 4), &mask, Some(3));
        assert_eq!(s.oversubscribed(), 0);
        // Zero threads is one: the pool always has a participant.
        assert_eq!(Shape::of(machine(1, 4), &mask, Some(0)).threads, 1);
    }

    /// A mask that leaves the L3 groups unequal (one cpu of the first, four
    /// of the second) places a participant on every allowed cpu before any
    /// cpu takes a second one, and only participants past the cpus share.
    #[test]
    fn unequal_groups_take_every_cpu_before_one_is_shared() {
        let mask = [0, 4, 5, 6, 7];
        let s = Shape::of(machine(2, 4), &mask, None);
        assert_eq!(s.topo, vec![vec![0], vec![4, 5, 6, 7]]);
        assert_eq!((s.threads, s.oversubscribed()), (5, 0));
        let pins = |s: &Shape| {
            let plan = s.plan();
            plan.workers
                .iter()
                .copied()
                .chain([plan.caller])
                .collect::<Vec<u32>>()
        };
        assert_eq!(pins(&s), mask, "a participant on each allowed cpu");
        let over = Shape::of(machine(2, 4), &mask, Some(7));
        assert_eq!(over.oversubscribed(), 2);
        assert_eq!(pins(&over), [0, 4, 5, 6, 7, 0, 7]);
        // Groups of equal counts keep the round robin's closed form.
        let even = Shape::of(machine(2, 4), &[0, 1, 4, 5], None);
        assert_eq!(even.spread(), Spread::Even(2));
        // The CCD map answers by the pins: over groups the mask cut unequal in
        // cpus or in cores, and every thread count to past the cpus, each
        // participant's CCD holds its cpu, no core is taken twice below the
        // core count nor a cpu below the cpu count, and the widths and
        // CCD-major lanes count the participants once each.
        // L3 groups of four cores, the mask, and the groups it leaves.
        type Case = (u32, &'static [u32], &'static [&'static [u32]]);
        let cases: [Case; 3] = [
            (3, &[0, 4, 5, 6, 7, 8, 9], &[&[0], &[4, 5, 6, 7], &[8, 9]]),
            (2, &[0, 8, 4, 5], &[&[0, 8], &[4, 5]]),
            (
                3,
                &[0, 12, 13, 4, 5, 16, 8],
                &[&[0, 13, 12], &[4, 5, 16], &[8]],
            ),
        ];
        for (ccds, mask, groups) in cases {
            let smt = ccds * 4;
            for threads in 1..=mask.len() + 3 {
                let s: &'static Shape =
                    Box::leak(Box::new(Shape::of(machine(ccds, 4), mask, Some(threads))));
                assert_eq!(s.topo, groups, "{mask:?}");
                let (map, pins) = (s.ccd_map(), pins(s));
                let mut seen = vec![false; threads];
                for (t, cpu) in pins.iter().enumerate() {
                    assert!(s.topo[map.ccd_of(t)].contains(cpu), "{threads}: {t} {cpu}");
                    assert!(map.rank_of(t) < map.width(map.ccd_of(t)));
                    assert!(!std::mem::replace(&mut seen[map.lane_of(t)], true));
                    assert_eq!(map.lane_ccd(map.lane_of(t)), map.ccd_of(t));
                }
                let distinct = |key: fn(u32, u32) -> u32| {
                    let mut k: Vec<u32> = pins.iter().map(|&c| key(c, smt)).collect();
                    k.sort_unstable();
                    k.dedup();
                    k.len()
                };
                let what = format!("{mask:?} {threads}: {pins:?}");
                assert_eq!(distinct(|c, _| c), threads.min(mask.len()), "{what}");
                assert_eq!(
                    distinct(|c, smt| c % smt),
                    threads.min(s.physical),
                    "{what}"
                );
                assert_eq!(map.first_lane(groups.len()), threads);
                for c in 0..groups.len() {
                    let on_c = (0..threads).filter(|&t| map.ccd_of(t) == c).count();
                    assert_eq!(map.width(c), on_c, "{threads}: CCD {c}");
                }
            }
        }
    }

    /// The default pool runs a participant on every allowed physical core and
    /// none on an SMT sibling: a mask of one core and its sibling in the first
    /// group and two cores of the second, groups of equal cpu counts, pins the
    /// three participants to the three cores, and the sibling takes the next.
    #[test]
    fn every_allowed_core_takes_a_participant_before_a_sibling() {
        let s = Shape::of(machine(2, 4), &[0, 8, 4, 5], None);
        assert_eq!(s.topo, vec![vec![0, 8], vec![4, 5]]);
        assert_eq!((s.cores.clone(), s.threads), (vec![1, 2], 3));
        let plan = s.plan();
        assert_eq!((plan.workers, plan.caller), (vec![0, 4], 5));
        let more = Shape::of(machine(2, 4), &[0, 8, 4, 5], Some(4)).plan();
        assert_eq!((more.workers, more.caller), (vec![0, 4, 5], 8));
        // Without SMT siblings the cores are the cpus: groups of five and
        // three one-cpu cores take a participant on each cpu in turn.
        let no_smt = Topology {
            groups: [0..5, 5..8]
                .map(|cpus| CcdGroup {
                    cores: cpus.map(|c| vec![c]).collect(),
                    l3_bytes: 0,
                })
                .to_vec(),
            read: true,
        };
        let plan = Shape::of(no_smt, &all(8), None).plan();
        assert_eq!((plan.workers, plan.caller), (vec![0, 5, 1, 6, 2, 7, 3], 4));
    }

    /// A mask that shares no cpu with the topology (a topology that does not
    /// list the cpus the process has) takes its own cpus as one group, the
    /// cut says so, and the pool is never empty.
    #[test]
    fn a_mask_outside_the_topology_is_its_own_group() {
        let s = Shape::of(machine(1, 2), &[10, 11, 12], None);
        assert_eq!(s.topo, vec![vec![10, 11, 12]]);
        assert_eq!((s.physical, s.threads), (3, 3));
        let cut = s.cut.expect("a cut");
        assert!(
            cut.from_mask && cut.kept_cpus == 0 && cut.unlisted == 3,
            "{cut:?}"
        );
        assert!(
            cut.to_string().contains("none of the topology's cpus"),
            "{cut}"
        );
        // Allowed cpus the topology does not list are named beside a real cut.
        let s = Shape::of(machine(1, 2), &[0, 1, 99], None);
        assert_eq!(s.topo, vec![vec![0, 1]]);
        assert_eq!(s.cut.as_ref().map(|c| c.unlisted), Some(1));
    }

    /// A machine with no topology files runs the cpus of the process's mask
    /// as the cores of one group, whichever cpus they are, and says so in the
    /// pool's line instead of naming a cut.
    #[test]
    fn a_machine_with_no_topology_files_runs_the_masks_cpus() {
        let none = |_: &str| Err(std::io::ErrorKind::NotFound.into());
        let standin = detect_with(&none);
        assert!(!standin.read && standin.groups.is_empty());
        // PIN(2026-10-21): three threads for a mask of three cpus holding cpu
        // 0 (was one: the stand-in was the single cpu 0 cut by the mask).
        let s = Shape::of(standin.clone(), &[0, 1, 2], None);
        assert!(!s.topology_read);
        assert_eq!((s.physical, s.threads), (3, 3));
        assert_eq!(s.topo, vec![vec![0, 1, 2]]);
        assert_eq!(s.cut, None);
        let lines = s.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].contains("as cores of one group (3 threads)"),
            "{lines:?}"
        );
        // A mask without cpu 0 follows the same rule.
        let s = Shape::of(standin, &(8..16).collect::<Vec<u32>>(), None);
        assert_eq!((s.physical, s.threads), (8, 8));
        assert_eq!(s.topo, vec![(8..16).collect::<Vec<u32>>()]);
        assert_eq!(s.cut, None);
    }

    /// A sysfs that lists its cpus is read whole: one L3 group of two cores
    /// of two cpus each, the lowest cpu of a core first.
    #[test]
    fn a_listed_topology_is_read_as_listed() {
        let sysfs = |path: &str| -> std::io::Result<String> {
            let file = path.rsplit('/').next().unwrap_or_default();
            let cpu = path
                .split("/cpu/cpu")
                .nth(1)
                .and_then(|r| r.split('/').next())
                .and_then(|n| n.parse::<u32>().ok());
            match (cpu, file) {
                (Some(c @ 0..=3), "thread_siblings_list") => Ok(if c % 2 == 0 {
                    format!("{c},{}", c + 1)
                } else {
                    format!("{},{c}", c - 1)
                }),
                (Some(0..=3), "shared_cpu_list") => Ok("0-3".to_string()),
                (Some(0..=3), "size") => Ok("32M\n".to_string()),
                _ => Err(std::io::ErrorKind::NotFound.into()),
            }
        };
        let t = detect_with(&sysfs);
        assert!(t.read);
        assert_eq!(t.groups.len(), 1);
        assert_eq!(t.groups[0].cores, vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(t.groups[0].l3_bytes, 32 << 20);
    }

    /// A pool says nothing when the mask leaves the topology whole, and one
    /// line for each way it does not: the cut, a topology sysfs did not list,
    /// threads past the cpus.
    #[test]
    fn a_pool_names_what_the_mask_took() {
        let whole = Shape::of(machine(4, 8), &all(64), None);
        assert_eq!(whole.lines(), Vec::<String>::new());
        let one = Shape::of(machine(4, 8), &all(8), None);
        let lines = one.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].starts_with("bloomery-threads: the process's cpu mask cuts the topology")
                && lines[0].ends_with("; 8 threads"),
            "{lines:?}"
        );
        let over = Shape::of(machine(1, 4), &[0, 1], Some(5));
        let lines = over.lines();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[1].contains("5 threads over 2 cpus: the last 3 share"),
            "{lines:?}"
        );
        let standin = Topology {
            groups: vec![CcdGroup {
                cores: vec![vec![0]],
                l3_bytes: 0,
            }],
            read: false,
        };
        let lines = Shape::of(standin, &[0], None).lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].contains("sysfs lists no cpu topology"),
            "{lines:?}"
        );
    }

    /// `cache/index3/size` reads K, M and G suffixes and a bare count, and
    /// refuses a unit or digits it does not know.
    #[test]
    fn cache_sizes_parse() {
        assert_eq!(parse_cache_size("32768K\n"), Some(32 << 20));
        assert_eq!(parse_cache_size("32M"), Some(32 << 20));
        assert_eq!(parse_cache_size("1G"), Some(1 << 30));
        assert_eq!(parse_cache_size("4096"), Some(4096));
        for bad in ["", "K", "12T", "x32M", "-1K", "1.5M"] {
            assert_eq!(parse_cache_size(bad), None, "{bad:?}");
        }
        assert_eq!(parse_cache_size("18446744073709551615K"), None);
    }

    /// An L3 size reads as written, is 0 only where the file is absent, and
    /// a file that is there and holds no size or cannot be read is refused by
    /// name.
    #[test]
    fn an_l3_size_is_absent_or_read_or_refused() {
        let no_file = || Err(std::io::ErrorKind::NotFound.into());
        assert_eq!(l3_size("p", Ok("32768K\n".into())), 32 << 20);
        assert_eq!(l3_size("p", no_file()), 0);
        for (read, named) in [
            (Ok("lots\n".to_string()), "\"lots\\n\""),
            (Ok(String::new()), "\"\""),
            (Err(std::io::ErrorKind::PermissionDenied.into()), "denied"),
        ] {
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                l3_size("sys/index3/size", read)
            }));
            let msg = caught
                .expect_err("a size that is not one is refused")
                .downcast::<String>()
                .expect("a formatted panic");
            assert!(
                msg.contains("sys/index3/size") && msg.contains(named),
                "{msg}"
            );
        }
    }

    /// A load with no node tier link plans the pool as it always has and has
    /// no pump seat: the plan is the pool's alone, whatever `threads` says.
    #[test]
    fn no_node_link_leaves_the_pool_and_the_plan_as_they_were() {
        let t = machine(4, 8);
        for asked in [None, Some(24), Some(32), Some(40)] {
            let s = Shape::for_link(t.clone(), &all(64), asked, LinkPump::None);
            assert_eq!(s, Shape::of(t.clone(), &all(64), asked), "{asked:?}");
            assert_eq!(s.threads, asked.unwrap_or(32), "{asked:?}");
            assert_eq!(s.plan().pump, None, "{asked:?}");
        }
    }

    /// A node link with a pinned pump (`BLOOMERY_LINK_PUMP=pin`, the opt-in)
    /// and the count unset plans the pool one physical core smaller and seats
    /// the pump on the core left: the cpu the pool's own rule would give the
    /// next participant and its SMT sibling, one no participant of the pool
    /// takes. On the box's shape (4 L3 groups of 8 cores) that is cpu 31 and
    /// 63.
    #[test]
    fn a_node_link_with_the_count_unset_leaves_the_pump_a_core() {
        let s = Shape::for_link(machine(4, 8), &all(64), None, LinkPump::Pin);
        assert_eq!((s.physical, s.threads), (32, 31));
        let seat = s.plan().pump.expect("a node link has a seat");
        assert_eq!(seat.cpus, vec![31, 63]);
        assert_eq!(seat.why, SeatWhy::PoolShort);
        let plan = s.plan();
        assert_eq!(plan.workers.len(), 30);
        let pool: Vec<u32> = plan.workers.iter().copied().chain([plan.caller]).collect();
        assert_eq!(pool.len(), 31);
        for cpu in &seat.cpus {
            assert!(!pool.contains(cpu), "cpu {cpu} is in the pool {pool:?}");
        }
        // Every other core is one participant's: the pool plus the pump is every core.
        let mut cores: Vec<u32> = pool.iter().map(|c| c % 32).collect();
        cores.push(seat.cpus[0] % 32);
        cores.sort_unstable();
        assert_eq!(cores, (0..32).collect::<Vec<u32>>());
    }

    /// PIN(2026-12-05): default float, docs/cards/pumppin-ab2.card. The lever
    /// unset beside a node link plans the pool exactly as a load with no node
    /// link does (every core, or the count the user set), the pump floating
    /// with a seat that names the default; nothing is left to a pump.
    #[test]
    fn a_node_link_with_the_lever_unset_plans_the_pool_as_it_was() {
        let t = machine(4, 8);
        for asked in [None, Some(24), Some(31), Some(32), Some(40)] {
            let s = Shape::for_link(t.clone(), &all(64), asked, LinkPump::FloatDefault);
            let none = Shape::for_link(t.clone(), &all(64), asked, LinkPump::None);
            assert_eq!(s.threads, asked.unwrap_or(32), "{asked:?}");
            assert_eq!(s.threads, none.threads, "{asked:?}");
            let plan = s.plan();
            let seat = plan.pump.clone().expect("a node link has a seat");
            assert_eq!(
                (&seat.cpus, seat.why),
                (&vec![], SeatWhy::Default),
                "{asked:?}"
            );
            assert_eq!(seat.placement(), Placement::Float, "{asked:?}");
            assert_eq!(PoolPlan { pump: None, ..plan }, none.plan(), "{asked:?}");
        }
    }

    /// `BLOOMERY_LINK_PUMP=float` asked: every core in the pool, the pump
    /// floating, and the seat says it was asked.
    #[test]
    fn a_floating_pump_leaves_the_pool_every_core() {
        let s = Shape::for_link(machine(4, 8), &all(64), None, LinkPump::Float);
        assert_eq!(s.threads, 32);
        let seat = s.plan().pump.expect("a node link has a seat");
        assert_eq!((seat.cpus, seat.why), (vec![], SeatWhy::Asked));
        let s = Shape::for_link(machine(4, 8), &all(64), Some(24), LinkPump::Float);
        assert_eq!(s.threads, 24);
        assert_eq!(s.plan().pump.map(|p| p.why), Some(SeatWhy::Asked));
    }

    /// A count the user set stands. The pump takes a core outside the pool
    /// when the mask has one (the core the pool's rule would give participant
    /// `n`), and floats, saying why, when the pool takes every core or more.
    #[test]
    fn a_set_count_keeps_its_pool_and_the_pump_takes_a_core_outside_it() {
        let t = machine(4, 8);
        let s = Shape::for_link(t.clone(), &all(64), Some(24), LinkPump::Pin);
        assert_eq!(s.threads, 24);
        let plan = s.plan();
        let seat = plan.pump.clone().expect("a seat");
        // Participant 24 is CCD 0's slot 6: cpu 6, sibling 38.
        assert_eq!(
            (seat.cpus.clone(), seat.why),
            (vec![6, 38], SeatWhy::ThreadsLeaveCore)
        );
        let pool: Vec<u32> = plan.workers.iter().copied().chain([plan.caller]).collect();
        assert_eq!(pool.len(), 24);
        assert!(pool.iter().all(|c| !seat.cpus.contains(c)), "{pool:?}");

        // One thread fewer than the cores, as `pin` with the count unset does.
        let s = Shape::for_link(t.clone(), &all(64), Some(31), LinkPump::Pin);
        let seat = s.plan().pump.expect("a seat");
        assert_eq!(
            (seat.cpus, seat.why),
            (vec![31, 63], SeatWhy::ThreadsLeaveCore)
        );

        for n in [32, 33, 64, 100] {
            let s = Shape::for_link(t.clone(), &all(64), Some(n), LinkPump::Pin);
            assert_eq!(s.threads, n);
            let seat = s.plan().pump.expect("a seat");
            assert_eq!(
                (seat.cpus, seat.why),
                (vec![], SeatWhy::ThreadsTakeEveryCore),
                "{n} threads over 32 cores"
            );
        }
    }

    /// A mask of one core has none to leave: the pool is that core, the pump
    /// floats on it and says so, with the count unset or set. A mask of two
    /// cores leaves the second to the pump.
    #[test]
    fn a_mask_with_no_core_to_leave_floats_the_pump_by_name() {
        let t = machine(4, 8);
        for mask in [vec![5], vec![5, 37]] {
            let s = Shape::for_link(t.clone(), &mask, None, LinkPump::Pin);
            assert_eq!((s.physical, s.threads), (1, 1), "{mask:?}");
            let seat = s.plan().pump.expect("a seat");
            assert_eq!(
                (seat.cpus, seat.why),
                (vec![], SeatWhy::OneCore),
                "{mask:?}"
            );
            let s = Shape::for_link(t.clone(), &mask, Some(1), LinkPump::Pin);
            let seat = s.plan().pump.expect("a seat");
            assert_eq!(
                (seat.cpus, seat.why),
                (vec![], SeatWhy::ThreadsTakeEveryCore),
                "{mask:?}"
            );
        }
        // Two cores of one group: the pool is the first, the pump the second.
        let s = Shape::for_link(t, &[2, 3, 34, 35], None, LinkPump::Pin);
        assert_eq!((s.physical, s.threads), (2, 1));
        let plan = s.plan();
        assert_eq!(plan.caller, 2);
        let seat = plan.pump.expect("a seat");
        assert_eq!((seat.cpus, seat.why), (vec![3, 35], SeatWhy::PoolShort));
    }

    /// The seat holds only cpus the mask allows: a core whose sibling the mask
    /// leaves out is seated on its one cpu, and a mask of siblings alone seats
    /// the sibling that stands for its core; a mask no topology names seats
    /// one of the mask's own cpus.
    #[test]
    fn the_seat_is_inside_the_mask() {
        let t = machine(4, 8);
        // Cores 0..2 of group 0, the second without its sibling (cpu 33).
        let s = Shape::for_link(t.clone(), &[0, 1, 32], None, LinkPump::Pin);
        assert_eq!((s.physical, s.threads), (2, 1));
        let seat = s.plan().pump.expect("a seat");
        assert_eq!(seat.cpus, vec![1]);
        // Siblings alone: cores 0 and 1 are represented by cpus 32 and 33.
        let s = Shape::for_link(t.clone(), &[32, 33], None, LinkPump::Pin);
        let seat = s.plan().pump.expect("a seat");
        assert_eq!((s.physical, s.threads, seat.cpus), (2, 1, vec![33]));
        // A mask the topology does not name: each cpu is a core of one group.
        let s = Shape::for_link(t, &[100, 101, 102], None, LinkPump::Pin);
        let seat = s.plan().pump.expect("a seat");
        assert_eq!((s.physical, s.threads, seat.cpus), (3, 2, vec![102]));
    }

    /// Uneven L3 groups (a 3-core and a 2-core group): the cores the pool
    /// leaves are the last of its own placement order, whatever the groups'
    /// shapes, and no participant sits on them.
    #[test]
    fn the_core_left_is_the_pools_last_even_over_uneven_groups() {
        let t = Topology {
            groups: vec![
                CcdGroup {
                    cores: (0..3).map(|c| vec![c, 10 + c]).collect(),
                    l3_bytes: 0,
                },
                CcdGroup {
                    cores: (3..5).map(|c| vec![c, 10 + c]).collect(),
                    l3_bytes: 0,
                },
            ],
            read: true,
        };
        let mask: Vec<u32> = (0..5).chain(10..15).collect();
        let s = Shape::for_link(t, &mask, None, LinkPump::Pin);
        assert_eq!((s.physical, s.threads), (5, 4));
        let plan = s.plan();
        let seat = plan.pump.clone().expect("a seat");
        let pool: Vec<u32> = plan.workers.iter().copied().chain([plan.caller]).collect();
        assert_eq!(pool.len(), 4);
        assert!(
            pool.iter().all(|c| !seat.cpus.contains(c)),
            "{pool:?} {seat:?}"
        );
        assert_eq!(seat.cpus.len(), 2);
        assert_eq!(seat.cpus[1], seat.cpus[0] + 10);
    }

    /// The load's pump line says the pin that held, the float and its reason,
    /// and a refused pin as a float, never as the seat's wish; the seat asks
    /// the core's first cpu or floating.
    #[test]
    fn the_pump_line_says_where_the_pump_sits_and_why() {
        let seat = Shape::for_link(machine(4, 8), &all(64), None, LinkPump::Pin)
            .plan()
            .pump
            .expect("a seat");
        assert_eq!(seat.placement(), Placement::Core(31));
        assert_eq!(
            seat.line(31, Some(31)),
            "link pump=pin cpu=31,63 pool=31 why=pool-one-core-short"
        );
        assert_eq!(
            seat.line(31, None),
            "link pump=float pool=31 why=pin-refused asked=31,63 seat=pool-one-core-short"
        );
        let float = Shape::for_link(machine(4, 8), &all(64), None, LinkPump::Float)
            .plan()
            .pump
            .expect("a seat");
        assert_eq!(float.placement(), Placement::Float);
        assert_eq!(
            float.line(32, None),
            "link pump=float pool=32 why=link-pump-float"
        );
        let unset = Shape::for_link(machine(4, 8), &all(64), None, LinkPump::FloatDefault)
            .plan()
            .pump
            .expect("a seat");
        assert_eq!(unset.placement(), Placement::Float);
        assert_eq!(
            unset.line(32, None),
            "link pump=float pool=32 why=link-pump-default-float"
        );
        let one = Shape::for_link(machine(4, 8), &[5, 37], None, LinkPump::Pin)
            .plan()
            .pump
            .expect("a seat");
        assert_eq!(
            one.line(1, None),
            "link pump=float pool=1 why=mask-holds-one-core"
        );
    }

    /// A sysfs cpu list reads ranges and singles in order.
    #[test]
    fn a_cpu_list_reads_ranges_and_singles() {
        assert_eq!(parse_cpu_list("0,32\n"), vec![0, 32]);
        assert_eq!(parse_cpu_list("0-3,8"), vec![0, 1, 2, 3, 8]);
    }

    /// The machine's cpu topology: on the platform that reads sysfs, the
    /// shared L3 groups it lists; on the platform that names its performance
    /// levels, the performance level's cores and the cache they share, and
    /// the pool's default thread count is that level's core count.
    #[test]
    fn the_topology_is_the_machines_groups() {
        #[cfg(target_os = "linux")]
        {
            let topology = detect_topology();
            assert_eq!(topology.read, !topology.groups.is_empty());
        }
        #[cfg(windows)]
        {
            let topology = detect_topology();
            assert_eq!(topology.read, !topology.groups.is_empty());
            for group in &topology.groups {
                assert!(group.l3_bytes > 0, "the L3 has a size");
                assert!(!group.cores.is_empty(), "the L3 is shared by a core");
            }
        }
        #[cfg(target_os = "macos")]
        {
            let topology = detect_topology();
            assert!(topology.read, "the performance levels read");
            assert_eq!(topology.groups.len(), 1, "one performance level");
            let group = &topology.groups[0];
            assert!(group.l3_bytes > 0, "the level shares a cache");
            let cpus: Vec<u32> = group.cores.iter().flat_map(|c| c.iter().copied()).collect();
            assert_eq!(cpus, (0..group.cores.len() as u32).collect::<Vec<u32>>());
            // The pool's default thread count is the level's cores.
            let cores = group.cores.len();
            let mask: Vec<u32> = (0..cores as u32 + 2).collect();
            let shape = Shape::of(topology, &mask, None);
            assert_eq!(shape.threads, cores);
            assert_eq!(shape.physical, cores);
        }
    }
}
