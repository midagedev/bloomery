use std::fmt;

use gguf::GgmlType;

use super::Role;
use super::churn::ChurnPool;
use super::host_grow::{self, GrowHold, GrowLayer};
use super::machine::{Card, Device, ExpertList, Format, Heap, ModelTensor, ModelTensors};
use super::refusal::PlacementError;
use super::rule::{card_buffers, per_expert, row_bytes, rows_of};
use super::table::{Plan, Row, Segment};
use super::workstation;

/// What a program's whole load holds on its card past its weights, its
/// cache and its card's set-aside ([`Card::set_aside_bytes`]: the context
/// and the step arenas' scratch), as its own load counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WholeLoad {
    /// Its ubatch arena, which the load checks against the card's free
    /// bytes before allocating, and what that check keeps free past it.
    Checked { arena: u64, reserve: u64 },
    /// A program whose load allocates its arena with no such check and whose
    /// arena's bytes have no formula outside the allocation: the card's
    /// margin is what covers it.
    Unchecked,
}

impl WholeLoad {
    /// The bytes it holds past the set-aside on `card`: the arena and the
    /// reserve, or the card's margin. `None` past u64 bytes.
    #[must_use]
    pub fn past_bytes(self, card: &Card) -> Option<u64> {
        match self {
            WholeLoad::Checked { arena, reserve } => arena.checked_add(reserve),
            WholeLoad::Unchecked => Some(card.margin_bytes),
        }
    }
}

/// What a load of the whole model asks of one card ([`whole_need`]) and
/// what the card had; its `Display` is the verdict in one line, term by
/// term.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeNeed {
    /// The card, its context, scratch, reserves, margin and free reading.
    pub card: Card,
    /// The granules the uploads take through the card's allocator.
    pub weights: u64,
    /// The same uploads' buffer bytes, before the allocator's rounding.
    pub weights_unrounded: u64,
    /// The cache the caller counted: the load's context, every slot.
    pub kv: u64,
    /// What the program holds past them.
    pub load: WholeLoad,
    /// The card's floor over all of it ([`Card::floor_bytes`]).
    pub need: u64,
    /// What the card had: [`Card::read_capped_bytes`].
    pub budget: u64,
}

impl WholeNeed {
    /// Whether the load fits: its need within what the card had.
    #[must_use]
    pub fn fits(&self) -> bool {
        self.need <= self.budget
    }
}

impl fmt::Display for WholeNeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = &self.card;
        write!(
            f,
            "the whole load on {}: {}: need {} B = weights {} B (the allocator's granules; {} B \
             of buffers) + cache {} B + context {} B + scratch {} B + reserves ",
            c.name,
            if self.fits() { "fits" } else { "does not fit" },
            self.need,
            self.weights,
            self.weights_unrounded,
            self.kv,
            c.context_bytes,
            c.scratch_bytes,
        )?;
        match c.reserve_bytes() {
            Some(bytes) => write!(f, "{bytes} B + ")?,
            None => write!(f, "past u64 bytes + ")?,
        }
        match self.load {
            WholeLoad::Checked { arena, reserve } => {
                write!(f, "arena {arena} B + reserve past it {reserve} B")?;
            }
            WholeLoad::Unchecked => write!(
                f,
                "margin {} B (the program's arena under it)",
                c.margin_bytes
            )?,
        }
        write!(f, ", of {} B the card had (", self.budget)?;
        match c.free_bytes {
            Some(free) => write!(
                f,
                "{free} B free of its usable {} B at plan time",
                c.usable_bytes
            )?,
            None => write!(f, "no free reading, its usable {} B", c.usable_bytes)?,
        }
        if let Some(held) = c.held_by {
            write!(f, ", held by {held}")?;
        }
        f.write_str(")")
    }
}

/// What a load of the whole of `model` on `card` with `kv` bytes of cache
/// asks of the card, against what the card had: the one owner of the
/// whole-fit verdict. The load uploads every tensor its loader takes — each
/// of the model's layers and every model-level tensor, whatever its role —
/// in the model's order, each in the card format its role gives its type
/// ([`ModelTensors::card_format`]) and each one's buffers through the card's
/// allocator ([`Heap`]), so the granules are counted; then the cache, the
/// card's set-aside and what the program holds past them (`load`), summed
/// by the card's floor ([`Card::floor_bytes`]). The budget is the card's
/// usable bytes capped by the census's free reading as taken
/// ([`Card::read_capped_bytes`]), not the plan's cap ([`capped`]), which
/// adds the context's own creation back: between the reading and its arena
/// a whole load takes more than these terms — its joined stacks' and its
/// caches' rounding, its rope rows and prompt image, its step arenas — and
/// the context term's whole size is what covers that. A tensor no card
/// format loads is refused by name ([`PlacementError::NoCardFormat`]): the
/// whole load cannot upload it.
pub fn whole_need(
    model: &ModelTensors,
    card: &Card,
    kv: u64,
    load: WholeLoad,
) -> Result<WholeNeed, PlacementError> {
    let mut heap = Heap::new(card.granule_bytes);
    let mut unrounded = 0u64;
    let loaded = model
        .tensors
        .iter()
        .filter(|t| t.layer.is_none_or(|l| l < model.layers));
    for t in loaded {
        let format = model
            .card_format(t)
            .ok_or_else(|| PlacementError::NoCardFormat {
                name: t.name.clone(),
                ty: t.ty,
                role: t.role,
            })?;
        for b in card_buffers(t, format, rows_of(t))? {
            unrounded += b;
            heap.alloc(b);
        }
    }
    let need = load
        .past_bytes(card)
        .and_then(|past| card.floor_bytes(heap.taken, kv, past))
        .ok_or_else(|| card.bytes_past_u64())?;
    Ok(WholeNeed {
        card: card.clone(),
        weights: heap.taken,
        weights_unrounded: unrounded,
        kv,
        load,
        need,
        budget: card.read_capped_bytes(None),
    })
}

/// Whether `r` places a row-gathered table the program reads by row id
/// ([`Role::EngramTable`]): what [`row_table_tier`] places and the row
/// reserve is for.
pub(super) fn row_read(model: &ModelTensors, r: &Row) -> bool {
    model
        .tensors
        .get(r.tensor)
        .is_some_and(|t| t.role == Role::EngramTable)
}

/// The row reserve [`totals`] sets aside: [`workstation::ROW_CACHE`], the
/// engram row cache — the hot rows a reader keeps beside the drive — when
/// any row-gathered table lies on the NVMe tier, 0 when none does. A plan
/// whose maker sizes its tables' reader ([`row_table_tier`]) replaces it.
pub(super) fn row_cache_reserve(model: &ModelTensors, rows: &[Row]) -> u64 {
    let on_nvme = rows
        .iter()
        .filter(|r| row_read(model, r))
        .flat_map(|r| &r.segments)
        .any(|s| s.device == Device::Nvme);
    if on_nvme { workstation::ROW_CACHE } else { 0 }
}

/// The page-cache bytes a reader of `model`'s row-gathered tables
/// ([`Role::EngramTable`]) holds while it reads one call of up to
/// `positions` positions from the NVMe tier: per table, its rows a position
/// ([`ModelTensor::gathered_rows`]) for every position, each physical plane of
/// a row on at most `1 + ceil((plane bytes - 1) / page)` host base pages.
/// Split rows are packed; NVFP4 and MXFP8 part-source rows have separate code
/// and scale planes. The ids are hashed, so a call's rows are counted on pages
/// of their own, and each plane may straddle a page boundary. The reader
/// advises and copies one call at a time, so one call's pages are what must
/// stay resident until its copy. A table with no per-token row count, or a
/// room past u64, is refused by name.
pub fn row_room(
    model: &ModelTensors,
    positions: u64,
    page: u64,
    source: RowTableSource,
) -> Result<u64, PlacementError> {
    model
        .tensors
        .iter()
        .filter(|t| t.role == Role::EngramTable)
        .try_fold(0u64, |sum, t| {
            let rows = t.gathered_rows.ok_or_else(|| {
                PlacementError::tensor(t, "a row-gathered table without a per-token row count")
            })?;
            let bytes = row_bytes(t)?;
            let span = |bytes: u64| 1 + bytes.saturating_sub(1).div_ceil(page);
            // A group of `group` bytes is its codes and one scale byte, each in its own plane.
            let planes = |group: u64, name: &str| {
                if !bytes.is_multiple_of(group) {
                    return Err(PlacementError::tensor(
                        t,
                        format!("{name} row bytes are not whole groups"),
                    ));
                }
                let groups = bytes / group;
                Ok(span(groups * (group - 1)) + span(groups))
            };
            let pages = match (source, t.ty) {
                (RowTableSource::Parts, GgmlType::NVFP4_ROWS) => planes(9, "NVFP4")?,
                (RowTableSource::Parts, GgmlType::MXFP8) => planes(33, "MXFP8")?,
                _ => span(bytes),
            };
            positions
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(pages))
                .and_then(|n| n.checked_mul(page))
                .and_then(|n| sum.checked_add(n))
                .ok_or_else(|| {
                    PlacementError::tensor(
                        t,
                        format!("the row room of a call of {positions} positions passes u64 bytes"),
                    )
                })
        })
}

/// Where a row reader obtains its table. Part sources have no split host set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowTableSource {
    /// A split's mappings, held on the host when its room permits.
    Split,
    /// A part source's file ranges, gathered from the NVMe tier.
    Parts,
}

/// Where `plan`'s row-gathered tables ([`Role::EngramTable`]) are read
/// from, the one rule for a plan whose maker sizes their reader: on the
/// host in their file bytes when `room` — the host's available bytes
/// ([`workstation::host_room`]'s reading, or a room the caller gives) —
/// holds the plan's host need with them there ([`workstation::HostNeed`],
/// no churn pool beside it) and, on a unified machine, `floor` bytes more;
/// else on the NVMe tier, where the role rule placed them ([`place_whole`]),
/// with their reader's room for a call of up to `positions` positions
/// ([`row_room`], on `page` pages) as the plan's row reserve, in place of
/// the row cache [`totals`] set aside. [`RowTableSource::Parts`] stays on
/// NVMe, with its row window sized for the stored planes.
///
/// `floor` is the prompt cache's: the caller's two saved sequence states at
/// the plan's context. The cache's default budget is half of what the room
/// leaves past the need and it holds nothing under one state, so a table
/// that takes the room whole leaves a load with no cache to serve from. A
/// machine whose cards have memory of their own takes the room alone, as
/// every such plan did.
///
/// `page` is the host's base page ([`row_room`]): the row room counts the
/// pages a row sits on, and a host whose base page is not the one this
/// workstation has counts its own.
///
/// A plan with no such table is left as it is; [`Plan::row_tier`] reads the
/// outcome. A table of other than one NVMe file segment, or a sum past u64,
/// is refused by name.
pub fn row_table_tier(
    plan: &mut Plan<'_>,
    room: u64,
    floor: u64,
    positions: u64,
    page: u64,
    source: RowTableSource,
) -> Result<(), PlacementError> {
    let model = plan.model;
    let tables: Vec<usize> = (0..plan.rows.len())
        .filter(|&i| row_read(model, &plan.rows[i]))
        .collect();
    let mut moved = 0u64;
    for &i in &tables {
        let r = &plan.rows[i];
        let t = &model.tensors[r.tensor];
        let [s] = r.segments.as_slice() else {
            return Err(PlacementError::tensor(
                t,
                format!(
                    "the row-gathered table in {} segments, not one",
                    r.segments.len()
                ),
            ));
        };
        if (s.device, s.format) != (Device::Nvme, Format::NvmeFile) {
            return Err(PlacementError::tensor(
                t,
                format!(
                    "the row-gathered table on {:?} as {}, not the NVMe tier's file bytes",
                    s.device, s.format
                ),
            ));
        }
        moved = moved
            .checked_add(s.resident_bytes)
            .ok_or_else(|| PlacementError::tensor(t, "the row-gathered tables' bytes pass u64"))?;
    }
    let Some(&first) = tables.first() else {
        return Ok(());
    };
    let named = &model.tensors[plan.rows[first].tensor];
    let past = |what: &str| PlacementError::tensor(named, format!("{what} passes u64 bytes"));
    let old = plan.host.row_reserve_bytes;
    let mut host_arm = workstation::HostNeed::of(plan, 0);
    host_arm.tables = host_arm
        .tables
        .checked_add(moved)
        .ok_or_else(|| past("the host's tables with the row-gathered ones"))?;
    host_arm.reserves = host_arm.reserves.checked_sub(old).ok_or_else(|| {
        PlacementError::tensor(
            named,
            format!(
                "the plan's row reserve {old} B is past its host reserves {} B",
                host_arm.reserves
            ),
        )
    })?;
    let floor = if plan.machine.unified().is_some() {
        floor
    } else {
        0
    };
    let held = host_arm
        .bytes()
        .checked_add(floor)
        .ok_or_else(|| past("the host's need with the prompt cache's floor"))?;
    let new = if source == RowTableSource::Split && held <= room {
        plan.nvme_bytes = plan.nvme_bytes.checked_sub(moved).ok_or_else(|| {
            PlacementError::tensor(
                named,
                format!(
                    "the row-gathered tables' {moved} B pass the NVMe tier's {} B",
                    plan.nvme_bytes
                ),
            )
        })?;
        plan.host.table_bytes = host_arm.tables;
        plan.host.headroom_bytes -= i128::from(moved);
        for &i in &tables {
            let s = &mut plan.rows[i].segments[0];
            (s.device, s.format) = (Device::Host, Format::HostFile);
        }
        0
    } else {
        row_room(model, positions, page, source)?
    };
    // The plan's own reserves take the new room: the need's leave out the part reads
    // (`workstation::PART_READS`, its `read_ahead`), which stay the plan's.
    plan.host.reserve_bytes = (plan.host.reserve_bytes - old)
        .checked_add(new)
        .ok_or_else(|| past("the host's reserves with the row room"))?;
    plan.host.row_reserve_bytes = new;
    plan.host.headroom_bytes += i128::from(old) - i128::from(new);
    Ok(())
}

/// The room a caller gave through the lever `name` (bytes, `M` and `G`
/// binary units), read as [`workstation::HostRead::Given`]: `Ok(None)` for
/// an unset one — the machine's reading stands. A value that is not bytes,
/// is past u64 or is not UTF-8 is refused by name.
pub fn host_room_given(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<Option<(u64, workstation::HostRead)>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let text = value
        .to_str()
        .ok_or_else(|| format!("{name}={value:?} is not UTF-8; it takes bytes"))?;
    match bloomery_levers::parse_bytes(text) {
        Ok(bytes) => Ok(Some((bytes, workstation::HostRead::Given))),
        Err(e) => Err(format!(
            "{name}={e}; it takes bytes: digits, `_` separators allowed, then nothing, `M` or `G`"
        )),
    }
}

/// One layer's routed stacks as the NVMe expert tier splits them: the layer,
/// each stack's row and the index of its host segment, the ids that segment
/// holds (the same for every stack of the layer), and the bytes of one expert
/// across the stacks.
struct HostLayer {
    layer: usize,
    stacks: Vec<(usize, usize)>,
    ids: Vec<u32>,
    unit: u64,
}

impl HostLayer {
    fn bytes(&self) -> u64 {
        self.unit * self.ids.len() as u64
    }
}

/// The plan's routed layers the host leg serves, as the split reads them ([`HostLayer`]): each
/// layer's stacks with their host segment, in plan order. Refused by name: a host segment that is
/// not the file's bytes or has no list, a layer past the model's, and stacks of one layer whose
/// host lists differ.
fn host_layers(plan: &Plan<'_>) -> Result<Vec<HostLayer>, PlacementError> {
    let model = plan.model;
    let mut layers: Vec<HostLayer> = Vec::new();
    let mut layer_of: Vec<Option<usize>> = vec![None; model.layers];
    for (i, r) in plan.rows.iter().enumerate() {
        let t = &model.tensors[r.tensor];
        let Some(l) = t.layer.filter(|_| t.role == Role::RoutedExperts) else {
            continue;
        };
        let Some((at, s)) = r
            .segments
            .iter()
            .enumerate()
            .find(|(_, s)| s.device == Device::Host)
        else {
            continue;
        };
        if s.format != Format::HostFile {
            return Err(PlacementError::tensor(
                t,
                format!("a host segment as {}, not the file's bytes", s.format),
            ));
        }
        let Some(list) = s.experts.as_ref() else {
            return Err(PlacementError::tensor(
                t,
                "a host segment of a routed stack with no list",
            ));
        };
        let (_, per) = per_expert(t, model.experts_of(t))?;
        let Some(slot) = layer_of.get_mut(l) else {
            return Err(PlacementError::tensor(
                t,
                format!("layer {l} is past the model's"),
            ));
        };
        match *slot {
            None => {
                *slot = Some(layers.len());
                layers.push(HostLayer {
                    layer: l,
                    stacks: vec![(i, at)],
                    ids: list.ids().to_vec(),
                    unit: per,
                });
            }
            Some(k) => {
                let h = &mut layers[k];
                if h.ids != list.ids() {
                    return Err(PlacementError::tensor(
                        t,
                        format!("host experts {list} are not the other stacks' of layer {l}"),
                    ));
                }
                h.stacks.push((i, at));
                h.unit += per;
            }
        }
    }
    Ok(layers)
}

/// Write the split `picks` makes of `layers` (per layer the ids the host keeps, then the ids it
/// pages) into the plan: each stack's host segment becomes a host segment of the kept ids and an
/// NVMe segment of the paged ([`Device::Nvme`], [`Format::NvmeFile`]), and the moved bytes leave
/// the host's resident experts for the NVMe tier's. The one writer of a split's segments.
fn page_out(
    plan: &mut Plan<'_>,
    layers: &[HostLayer],
    picks: &[(Vec<u32>, Vec<u32>)],
) -> Result<(), PlacementError> {
    let model = plan.model;
    let mut moved = 0u64;
    for (l, (on_host, off_host)) in layers.iter().zip(picks) {
        let n = on_host.len();
        for &(i, at) in &l.stacks {
            let t = &model.tensors[plan.rows[i].tensor];
            let (_, per) = per_expert(t, model.experts_of(t))?;
            let (on_host, off_host) = (on_host.clone(), off_host.clone());
            let mut pieces = Vec::with_capacity(2);
            if !on_host.is_empty() {
                pieces.push(Segment {
                    device: Device::Host,
                    format: Format::HostFile,
                    experts: Some(ExpertList::new(on_host, model.experts)?),
                    resident_bytes: n as u64 * per,
                });
            }
            if !off_host.is_empty() {
                let bytes = off_host.len() as u64 * per;
                moved += bytes;
                pieces.push(Segment {
                    device: Device::Nvme,
                    format: Format::NvmeFile,
                    experts: Some(ExpertList::new(off_host, model.experts)?),
                    resident_bytes: bytes,
                });
            }
            plan.rows[i].segments.splice(at..=at, pieces);
        }
    }
    plan.host.expert_bytes -= moved;
    plan.host.nvme_expert_bytes += moved;
    plan.nvme_bytes += moved;
    Ok(())
}

/// Puts the routed experts the host cannot hold on the NVMe tier, for a plan
/// whose host need ([`workstation::HostNeed`], what `HostNeed::check` holds
/// the host's available bytes to) passes `room`: each layer's host-served
/// ids split into the first `r_l`, which stay on the host, and the rest,
/// which the host leg reads from the NVMe tier ([`Device::Nvme`],
/// [`Format::NvmeFile`]) — the tier takes the layer's id tail, or under the
/// plan's rank ([`Plan::expert_rank`]) its coldest host ids
/// ([`ExpertRank::cold_split`]), a layer the rank does not order refused by
/// name. The `r_l` are spread over the layers by their host
/// bytes, so the host's resident bytes fall by the overflow, to within one
/// layer's expert; every stack of a layer splits at the same ids, and the
/// pick moves ids only: every byte the split accounts is the rank's own. A
/// plan whose need `room` holds is left as it is.
///
/// Runs after [`row_table_tier`], which puts the row-gathered tables on the
/// NVMe tier first: a plan that still needs a split with such a table on the
/// host is refused by name. The need is the plan's, with no residency churn
/// pool beside it and no transient window: a reader of the NVMe tier takes
/// its two layers of transient reads from the room beside the plan's need
/// ([`PlacementError::HostRoomFloor`] keeps the room for them).
///
/// The page every window of an NVMe-tier arena slot is aligned to: the
/// `O_DIRECT` alignment the slot's fills read at (engram's `DIRECT_ALIGN`,
/// which the arena's crate holds equal to it at compile time).
pub const ARENA_ALIGN: u64 = 4096;

/// The step port's width: the columns past it do not enter the arena's floor
/// ([`HostTotals::step_slots`]). The model crate's `ops::DEFER_MAX_COLS`
/// holds it equal, by a compile-time assertion in the gpu crate's tier.
pub const STEP_PORT_COLUMNS: usize = 8;

/// The slots of a paged layer one residency lane holds at once beside the
/// step's call: `4 + 1`. Four are open reads: each lane thread pins the slot
/// of the id it stages from `open_read` until its `end_read`, and a flush's
/// or a landing's jobs stage on all `LANE_THREADS` (4) threads at once
/// (`host/lane.rs`, `Shared::serve`). One is a victim claim: the machine's
/// pick check (`SwapMachine::check_victims`) prepares a victim on its own
/// thread while the lane's threads hold their pins (`NvTier::ensure_victim`,
/// published unpinned). There is one lane per swap machine, so a paged layer
/// sees one lane's count. Placement cannot depend on the gpu crate: a test
/// there holds `LANE_THREADS + 1` equal to this value. A claim that finds
/// every candidate pinned is refused by name.
pub const ARENA_LANE_SLOTS: u64 = 4 + 1;

/// The experts of the NVMe tier's arena one batch of a prompt union holds:
/// the unit a claim, a fill and a pin move in. A union over more of a
/// layer's arena ids than its slots less two batches runs in batches, each
/// pinned while it computes and the next claimed and filled beside it, so
/// two batches are pinned at once ([`ArenaFloor::union`]). The model side's
/// batched union and the arena's floor read this one value.
pub const UNION_BATCH_IDS: u64 = 16;

/// The bytes one part of `len` bytes takes in an arena slot: the part and
/// the two partial pages an aligned read of it can span, in whole
/// [`ARENA_ALIGN`] pages. The one shape of a slot's window, which the
/// arena carves and its floor counts.
#[must_use]
pub fn arena_window_bytes(len: u64) -> u64 {
    (len + 2 * ARENA_ALIGN).div_ceil(ARENA_ALIGN) * ARENA_ALIGN
}

/// The bytes one expert's part takes in an arena slot: a window
/// ([`arena_window_bytes`]) for each run its fill reads, `codes` bytes and,
/// for a matrix kept as two planes, `scales` bytes of block scales (0 for a
/// part of one run), whose read lands in a window of its own before the fill
/// moves it to follow the codes. The one shape of a part's place in a slot,
/// which the arena carves and its floor counts.
#[must_use]
pub fn arena_part_bytes(codes: u64, scales: u64) -> u64 {
    let scales = if scales == 0 {
        0
    } else {
        arena_window_bytes(scales)
    };
    arena_window_bytes(codes) + scales
}

/// The runs one expert of routed stack `t`, `per` bytes, is filled from,
/// `(codes, scales)`: NVFP4 rows ([`GgmlType::NVFP4_ROWS`]), which a
/// checkpoint folder keeps as two planes a matrix, its codes (8 of a group's
/// 9 bytes) and its block scales (the ninth); one run of `per` bytes, `(per,
/// 0)`, for every other type. NVFP4 rows a file keeps in one run are counted
/// at the two planes' windows, the larger.
fn stored_planes(t: &ModelTensor, per: u64) -> (u64, u64) {
    match (t.ty, t.ty.type_size()) {
        (GgmlType::NVFP4_ROWS, Some(group)) => {
            let scales = per / group;
            (per - scales, scales)
        }
        _ => (per, 0),
    }
}

/// The NVMe tier arena's floor: the slots a paged layer needs so that one
/// call reads every distinct id it names from its own slot while the lane's
/// pins and claim beside it take others — the call's `k × columns` ids and
/// the lane's slots — or, for a prompt union run in batches, the two batches
/// it pins at once and the lane's slots ([`ArenaFloor::union`]), whichever
/// is larger, and their bytes over one slot of every layer the arena may page.
/// The one owner of the floor: the split dial gives no arena under it
/// ([`nvme_arena_of`]), and the arena's carve at load refuses a budget
/// under its slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaFloor {
    /// The routed width: the ids one column names.
    pub k: u64,
    /// The widest call's columns.
    pub columns: u64,
    /// The slots the lane holds beside the call: [`ARENA_LANE_SLOTS`]
    /// where a stage card holds a routed expert (the residency machine can
    /// run), else none.
    pub lane_slots: u64,
    /// One slot of every layer the host leg serves routed experts of, each
    /// part in its windows ([`arena_part_bytes`]).
    pub slot_set: u64,
    /// The slots a prompt union run in batches holds at once: two batches
    /// ([`UNION_BATCH_IDS`]) and the lane's slots ([`ARENA_LANE_SLOTS`],
    /// whether or not a lane runs: the union's own refusal counts it so).
    pub union: u64,
    /// The larger of `k × columns + lane_slots` and `union`.
    pub slots: u64,
    /// `slots × slot_set`.
    pub bytes: u64,
}

impl ArenaFloor {
    /// The floor of calls of `columns` columns of `k` ids beside `lane_slots`
    /// lane slots, over a slot set of `slot_set` bytes. Refused by name: a
    /// count or a byte total past u64.
    pub fn new(
        k: u64,
        columns: u64,
        lane_slots: u64,
        slot_set: u64,
    ) -> Result<ArenaFloor, PlacementError> {
        let past = || PlacementError::Metadata {
            key: "the NVMe tier arena's floor".to_string(),
            detail: format!(
                "{k} × {columns} ids + {lane_slots} lane slots over a {slot_set} B slot set pass u64"
            ),
        };
        let call = k
            .checked_mul(columns)
            .and_then(|ids| ids.checked_add(lane_slots))
            .ok_or_else(past)?;
        let union = 2 * UNION_BATCH_IDS + ARENA_LANE_SLOTS;
        let slots = call.max(union);
        let bytes = slots.checked_mul(slot_set).ok_or_else(past)?;
        Ok(ArenaFloor {
            k,
            columns,
            lane_slots,
            slot_set,
            union,
            slots,
            bytes,
        })
    }

    /// `plan`'s floor for calls of [`HostTotals::arena_columns`] columns: `k`
    /// the model's routed width, the lane slots where a stage card holds a routed
    /// expert, and the slot set over every layer whose routed stacks the
    /// host leg serves (a host or an NVMe segment) — on a plan the split
    /// has not run on yet, the layers it can page, a bound over the ones it
    /// does, so the arena's carve at load never falls under the slots the
    /// dial sized it for.
    pub fn of(plan: &Plan<'_>) -> Result<ArenaFloor, PlacementError> {
        let model = plan.model;
        let mut slot_set = 0u64;
        for r in &plan.rows {
            let t = &model.tensors[r.tensor];
            if t.role != Role::RoutedExperts
                || t.layer.is_none()
                || !r
                    .segments
                    .iter()
                    .any(|s| matches!(s.device, Device::Host | Device::Nvme))
            {
                continue;
            }
            let (_, per) = per_expert(t, model.experts_of(t))?;
            let (codes, scales) = stored_planes(t, per);
            slot_set = slot_set
                .checked_add(arena_part_bytes(codes, scales))
                .ok_or_else(|| PlacementError::tensor(t, "the arena's slot set passes u64"))?;
        }
        let lane_slots = if plan.n_l.iter().any(|&n| n > 0) {
            ARENA_LANE_SLOTS
        } else {
            0
        };
        ArenaFloor::new(
            model.experts_used,
            plan.host.arena_columns,
            lane_slots,
            slot_set,
        )
    }
}

/// The slots `plan`'s arena holds: its bytes over one slot of every layer the
/// host leg serves routed experts of ([`ArenaFloor::slot_set`]); 0 on a plan
/// with no arena. Refused by name: an arena on a plan with no such layer.
pub fn arena_slots(plan: &Plan<'_>) -> Result<u64, PlacementError> {
    let arena = plan.host.nvme_arena_bytes;
    if arena == 0 {
        return Ok(0);
    }
    let set = ArenaFloor::of(plan)?.slot_set;
    arena
        .checked_div(set)
        .ok_or_else(|| PlacementError::Metadata {
            key: "the NVMe tier arena's slots".to_string(),
            detail: format!("an arena of {arena} B over a slot set of 0 B"),
        })
}

impl fmt::Display for ArenaFloor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} slots a paged layer (the larger of {} × {} ids a call + {} lane slots and {} for \
             a union in batches) × {} B a slot of every paged layer = {} B",
            self.slots,
            self.k,
            self.columns,
            self.lane_slots,
            self.union,
            self.slot_set,
            self.bytes
        )
    }
}

/// [`PlacementError::HostRoomFloor`]'s term for the arena's least, when
/// the floor counts it.
pub(super) fn least_term(least: Option<&ArenaFloor>) -> String {
    least.map_or_else(String::new, |a| {
        format!(
            " + the RAM arena's least, {a}, which BLOOMERY_NVTIER_BYTES=0 leaves out to page \
             through the file mapping"
        )
    })
}

/// What the split dial reads of a plan the NVMe expert tier splits
/// ([`expert_nvme_tier`]).
#[derive(Clone, Copy, Debug)]
pub struct ArenaDial {
    /// The host's room the split reads.
    pub room: u64,
    /// The plan's host terms beside the routed experts.
    pub base: u64,
    /// On a unified machine, the cards' share of the pool that `room` and
    /// `base` both carry (`HostNeed::cards`); 0 where each card has memory
    /// of its own. The dial's step and deep side read the host's room past
    /// it, so a unified card gets the arena a discrete one gets beside the
    /// same card bytes.
    pub cards: u64,
    /// `W`: the host-served expert bytes of the layer with the most.
    pub heavy: u64,
    /// `H`: the host leg's routed-expert bytes before the split.
    pub held: u64,
    /// The plan's host need before the split.
    pub need: u64,
    /// The arena's floor.
    pub least: ArenaFloor,
}

impl ArenaDial {
    /// The tier's room floor without an arena, `base + 3 W`
    /// ([`expert_nvme_tier`]'s file-mapping terms: `1 W` kept host segment plus
    /// `2 W` prompt run-ahead page-cache window). Refused by name past u64.
    pub fn floor(&self) -> Result<u64, PlacementError> {
        3u64.checked_mul(self.heavy)
            .and_then(|w| w.checked_add(self.base))
            .ok_or_else(|| PlacementError::Metadata {
                key: "the NVMe expert tier's floor".to_string(),
                detail: "passes u64 bytes".to_string(),
            })
    }

    /// The tier's room floor with an arena, `base + 2 W`: direct-IO arena reads
    /// bypass the file mapping's page cache so the `2 W` page-cache run-ahead
    /// window halves to `1 W` of host headroom beside the `1 W` kept host
    /// segment, giving the reclaimed `1 W` directly to the arena. Refused by
    /// name past u64.
    pub fn arena_floor(&self) -> Result<u64, PlacementError> {
        2u64.checked_mul(self.heavy)
            .and_then(|w| w.checked_add(self.base))
            .ok_or_else(|| PlacementError::Metadata {
                key: "the NVMe expert tier's floor".to_string(),
                detail: "passes u64 bytes".to_string(),
            })
    }

    /// The room the dial steps at, `H/2 + cards`: where the host's room past
    /// the cards reaches half the host leg. Refused by name past u64.
    fn half(&self) -> Result<u64, PlacementError> {
        (self.held / 2)
            .checked_add(self.cards)
            .ok_or_else(|| PlacementError::Metadata {
                key: "the NVMe expert tier's step".to_string(),
                detail: "passes u64 bytes".to_string(),
            })
    }

    /// What the room leaves above `arena_floor` at the step,
    /// `H/2 + cards − arena_floor` (the deep side's arenas lie under it), when
    /// the arena's least fits under it; `None` on a plan the dial gives no
    /// arena.
    fn peak(&self, arena_floor: u64) -> Result<Option<u64>, PlacementError> {
        Ok(self
            .half()?
            .checked_sub(arena_floor)
            .filter(|&peak| peak >= self.least.bytes))
    }

    /// The least room the dial plans at under the lever's `given` arena:
    /// `base + 3 W` without an arena (`Some(0)` or a plan with no deep side),
    /// `base + W` for an explicit non-zero arena (checked beside `given` in
    /// [`nvme_arena_of`]), and `base + W + least` when unset on a plan with a
    /// deep side.
    pub fn room_floor(&self, given: Option<u64>) -> Result<u64, PlacementError> {
        let arena_floor = self.arena_floor()?;
        Ok(match (given, self.peak(arena_floor)?) {
            (Some(0), _) => self.floor()?,
            (Some(_), _) => arena_floor,
            (None, Some(_)) => arena_floor.checked_add(self.least.bytes).ok_or_else(|| {
                PlacementError::Metadata {
                    key: "the NVMe expert tier's floor".to_string(),
                    detail: "passes u64 bytes".to_string(),
                }
            })?,
            (None, None) => self.floor()?,
        })
    }

    /// The last room the dial gives an arena, `H/2 + cards − 1` — the deep
    /// side's largest, `H/2 + cards − 1 − (base + W)`, its one step to none at
    /// `H/2 + cards` — or `None` on a plan with no deep side.
    pub fn step_room(&self) -> Result<Option<u64>, PlacementError> {
        let arena_floor = self.arena_floor()?;
        let half = self.half()?;
        Ok(self.peak(arena_floor)?.map(|_| half - 1))
    }
}

/// The arena bytes the split dial gives `dial`'s room: the lever
/// `BLOOMERY_NVTIER_BYTES` (`given`) when set, else the default. The one
/// owner of the arena's bytes; the plan states what it chose in
/// [`HostTotals::nvme_arena_bytes`].
///
/// The default, with `F` the floor, `H` the host leg and `M` the arena's
/// least ([`ArenaFloor`]): the room above the floor, `room − F`, while the
/// host's room past the cards ([`ArenaDial::cards`]) is under `H/2` (a deep
/// split: the prompt is NVMe-bound whatever the split, so the arena's warm
/// set costs prefill little); from there on, none (the split keeps every
/// host expert it can and pages through the file mapping, which serves
/// several columns and the draft). No room gets an arena under `M`: a room
/// under `F + M` on a plan with a deep side is refused. The one step is at
/// `H/2 + cards`, from `H/2 + cards − 1 − F` to none; a byte of room moves
/// the arena by one byte everywhere else. A plan whose deep side cannot
/// hold `M` gets none at any room.
///
/// Refused by name: a room under [`ArenaDial::room_floor`]
/// ([`PlacementError::HostRoomFloor`], naming the arena's least when it
/// counts it); a given arena under `M` ([`PlacementError::NvTierArenaUnder`])
/// or past `room − F` ([`PlacementError::NvTierArena`]). A given 0 pages
/// through the file mapping at any room the floor holds.
pub fn nvme_arena_of(dial: &ArenaDial, given: Option<u64>) -> Result<u64, PlacementError> {
    let arena_floor = dial.arena_floor()?;
    let room_floor = dial.room_floor(given)?;
    let room = dial.room;
    if room < room_floor {
        return Err(PlacementError::HostRoomFloor {
            room,
            floor: room_floor,
            base: dial.base,
            layer: dial.heavy,
            need: dial.need,
            arena: (given.is_none() && dial.peak(arena_floor)?.is_some()).then_some(dial.least),
        });
    }
    let least = dial.least;
    match given {
        Some(0) => return Ok(0),
        Some(arena) if arena < least.bytes => {
            return Err(PlacementError::NvTierArenaUnder { arena, least });
        }
        Some(arena) if arena > room - arena_floor => {
            return Err(PlacementError::NvTierArena {
                arena,
                room,
                floor: arena_floor,
            });
        }
        Some(arena) => return Ok(arena),
        None => {}
    }
    if dial.peak(arena_floor)?.is_none() || room >= dial.half()? {
        let floor = dial.floor()?;
        if room < floor {
            return Err(PlacementError::HostRoomFloor {
                room,
                floor,
                base: dial.base,
                layer: dial.heavy,
                need: dial.need,
                arena: None,
            });
        }
        return Ok(0);
    }
    Ok(room - arena_floor)
}

/// The load's line for a paged plan on Windows, what the user can set about it, or `None` off Windows
/// (`windows` is the caller's `cfg!(windows)`) and for a plan that pages nothing. `paged` is the routed-expert
/// bytes the host leg reads past RAM ([`HostTotals::nvme_expert_bytes`]), `resident` those it holds
/// ([`HostTotals::expert_bytes`]), `granted` the arena the load granted the NVMe tier and `direct` whether the
/// tier reads around the system cache (`BLOOMERY_NVTIER_READ=direct`, the default; read only with an arena).
///
/// - No arena: the host leg reads the file mapping, and a page it touches joins the process's working set, which
///   Windows lets pass its maximum while memory is abundant (`SetProcessWorkingSetSizeEx`: "If memory is abundant,
///   the system might allow an application to exceed its maximum working set limit"). The working set therefore
///   stands above the room until the system trims it to the standby cache. A room that holds every host expert
///   pages none of them. No Windows call here changes that without a hard maximum whose effect on the host leg is
///   not known (docs/windows-build.md "Working set").
/// - An arena and direct reads: the shards are opened with `FILE_FLAG_NO_BUFFERING` (`os::open_direct`), so an
///   expert the arena does not hold is read from the drive again at every call; `buffered` reads through the
///   cache.
#[must_use]
pub fn windows_paging_note(
    windows: bool,
    paged: u64,
    resident: u64,
    granted: u64,
    direct: bool,
) -> Option<String> {
    use bloomery_levers::{HOST_ROOM, NVTIER_READ};
    if !windows || paged == 0 {
        return None;
    }
    Some(match (granted, direct) {
        (0, _) => format!(
            "host experts: this plan pages {paged} B of routed experts through the file mapping (arena=0). \
             Windows lets a working set pass its maximum while memory is abundant, so the pages the host \
             leg reads stay in this process's working set, above {HOST_ROOM}, until the system trims them to \
             the standby cache. A {HOST_ROOM} that holds all {total} B of the host's routed experts, and the \
             plan's other host bytes, pages none of them",
            total = resident.saturating_add(paged),
        ),
        (_, true) => format!(
            "nvtier: the arena's reads open the shards without the system cache on Windows \
             (FILE_FLAG_NO_BUFFERING, {NVTIER_READ}=direct), so each call reads from the drive again the \
             paged experts ({paged} B in all) that are not in the arena at that call; {NVTIER_READ}=buffered reads them \
             through the cache (not measured on Windows)"
        ),
        (_, false) => return None,
    })
}

/// The floor is `base + 3 W`: `base` the need with no routed expert on the
/// host, `W` the host bytes of the layer with the most — the room's host
/// terms beside the routed experts hold `1 W` of host-served expert
/// segments, `2 W` of the prompt run-ahead's page-cache window (a host
/// reserve of the split plan) and the RAM arena [`nvme_arena_of`] picks:
/// `1 W + 2 W + arena = room − base` at the largest arena,
/// `room − base − 3 W`. A room under it, or under it and the arena's least
/// where the dial would give the room an arena, is refused by name
/// ([`ArenaDial::room_floor`]); the plan's `host.experts` counts the
/// experts the host leg serves, on either tier.
/// The split plan's headroom is what the room leaves past the arena and the
/// host need, the budget a churn pool beside them must fit.
///
/// `given` is the lever `BLOOMERY_NVTIER_BYTES`'s value ([`nvme_arena_of`]),
/// read once by the family's `describe` beside the room: this function reads
/// no environment, so a gate plans each arm by its own arena.
pub fn expert_nvme_tier(
    plan: &mut Plan<'_>,
    room: u64,
    given: Option<u64>,
) -> Result<(), PlacementError> {
    split_nvme_tier(plan, room, Grant::Given(given))
}

/// [`expert_nvme_tier`] with the lever unset for a load whose prompt passes read
/// every paged id once a pass: the split dial's arena where the dial gives one,
/// else the arena's floor ([`ArenaFloor::of`] on the plan before the split), so
/// a paged plan reads its ids into an arena and never into a smaller one than
/// the dial gives the step.
pub fn expert_nvme_tier_for_passes(plan: &mut Plan<'_>, room: u64) -> Result<(), PlacementError> {
    split_nvme_tier(plan, room, Grant::AtLeastFloor)
}

/// The NVMe tier split at a count the caller names, whatever the room: each routed layer's
/// host-served ids keep their first `keep` on the host and page the rest (the id tail, the
/// split's own pick), through an arena of `slots` slots a layer over the arena's slot set
/// ([`ArenaFloor::of`]), with the books [`expert_nvme_tier`]'s split writes: the window reserve
/// (`2 W`), the moved bytes and the headroom `room` leaves past the arena. For a plan no room
/// pages: a cut of three routed layers, whose floor `base + 3 W` is never under its need
/// `base + Σ W` (`Σ W ≤ 3 W`), so its gate runs the paged path the full file's room takes.
///
/// Refused by name: a plan the split already ran on (a paged byte or an arena), a plan whose K/V
/// grows by yields or that carries a rank (their splits are the room's), a plan with no layer
/// the host serves, a `keep` that leaves a layer no id to page, `slots` under the arena's floor
/// ([`PlacementError::NvTierArenaUnder`]) and a room under the arena.
pub fn expert_nvme_tier_at(
    plan: &mut Plan<'_>,
    room: u64,
    (keep, slots): (u64, u64),
) -> Result<(), PlacementError> {
    let refuse = |detail: String| PlacementError::Metadata {
        key: "the NVMe expert tier's split at a count".to_string(),
        detail,
    };
    if plan.host.nvme_expert_bytes > 0 || plan.host.nvme_arena_bytes > 0 {
        return Err(refuse(format!(
            "the plan pages {} B through an arena of {} B already",
            plan.host.nvme_expert_bytes, plan.host.nvme_arena_bytes
        )));
    }
    if plan.host.grow.armed() || plan.expert_rank.is_some() {
        return Err(refuse(
            "a plan whose K/V grows by yields or that carries a rank splits at its room".into(),
        ));
    }
    let layers = host_layers(plan)?;
    if layers.is_empty() {
        return Err(refuse("no routed layer the host serves".into()));
    }
    let keep_n = usize::try_from(keep).unwrap_or(usize::MAX);
    if let Some(l) = layers.iter().find(|l| l.ids.len() <= keep_n) {
        return Err(refuse(format!(
            "layer {} keeps all its {} host ids at {keep}: none pages",
            l.layer,
            l.ids.len()
        )));
    }
    let least = ArenaFloor::of(plan)?;
    let arena = slots
        .checked_mul(least.slot_set)
        .ok_or_else(|| refuse(format!("{slots} slots of {} B pass u64", least.slot_set)))?;
    if slots < least.slots {
        return Err(PlacementError::NvTierArenaUnder { arena, least });
    }
    let room = room
        .checked_sub(arena)
        .ok_or_else(|| refuse(format!("a room of {room} B under the arena's {arena} B")))?;
    let heavy = layers.iter().map(HostLayer::bytes).max().unwrap_or(0);
    let window = plan
        .host
        .reserve_bytes
        .checked_add(heavy)
        .ok_or_else(|| refuse("the host reserve beside the window passes u64 bytes".into()))?;
    let picks: Vec<(Vec<u32>, Vec<u32>)> = layers
        .iter()
        .map(|l| (l.ids[..keep_n].to_vec(), l.ids[keep_n..].to_vec()))
        .collect();
    plan.host.nvme_arena_bytes = arena;
    plan.host.reserve_bytes = window;
    page_out(plan, &layers, &picks)?;
    plan.host.headroom_bytes = workstation::HostNeed::of(plan, 0).headroom(room);
    Ok(())
}

/// How [`split_nvme_tier`] sizes the arena.
#[derive(Clone, Copy)]
enum Grant {
    /// [`nvme_arena_of`]'s `given`: the lever's value, or the dial's.
    Given(Option<u64>),
    /// The dial's arena, or its floor where the dial gives none.
    AtLeastFloor,
}

/// The bytes of churn pool the split budgets beside the K/V's growth on `plan`, whose host
/// need `need` passes `room`, with `(over, held, heavy)` the bytes it pages without a pool, the
/// host expert bytes it splits and its heaviest layer's.
///
/// The floor's state holds every host expert, the K/V at its floor and the plan's other host
/// terms, and the window the split reserves is idle until the first expert pages, so the room
/// past that state is free at load: the pool's. It is no more than the pool the cards' routed
/// experts can make, and leaves the split at least one layer of host experts. A plan with no
/// growth to yield to, or whose caller cleared [`HostGrow::pool_room`], budgets none.
fn pool_room(
    plan: &Plan<'_>,
    need: &workstation::HostNeed,
    room: u64,
    (over, held, heavy): (u128, u64, u64),
) -> Result<u64, PlacementError> {
    let grow = &plan.host.grow;
    if !grow.armed() || !grow.pool_room {
        return Ok(0);
    }
    let past = |what: &str| PlacementError::Metadata {
        key: "the NVMe expert tier's churn pool room".to_string(),
        detail: format!("{what} passes u64 bytes"),
    };
    let floor_need = need.exact(true).saturating_sub(u128::from(grow.grow_bytes));
    let slack = u128::from(room).saturating_sub(floor_need);
    let mut cards = 0u64;
    for card in 0..plan.machine.cards.len() {
        cards = cards
            .checked_add(ChurnPool::of(plan, card, 0)?.bytes)
            .ok_or_else(|| past("the cards' routed experts"))?;
    }
    let kept = u128::from(held)
        .saturating_sub(over)
        .saturating_sub(u128::from(heavy));
    u64::try_from(slack.min(u128::from(cards)).min(kept)).map_err(|_| past("the pool's room"))
}

/// Whether a room that holds the cap takes the split all the same, with `over` the cap and the
/// window past the room (0 where the window fits beside the cap), `pool` the churn pool the
/// floor's free room holds ([`pool_room`], none under an arena) and `headroom` what the cap
/// leaves of the room: the window does not fit beside the cap, and the pool passes the headroom, which is the pool the room had without
/// it.
pub(super) fn split_pays(over: u128, pool: u64, headroom: u128) -> bool {
    over > 0 && u128::from(pool) > headroom
}

/// The split of the host's routed experts to the NVMe tier, and the yields beside it.
///
/// A room that holds the cap splits nothing and charges the K/V at the cap ([`GrowHold::Room`]).
/// The one exception is a plan whose growth budgets a churn pool ([`HostGrow::budgets_pool`])
/// and whose room holds the cap with less than the split's window to spare
/// (`need + window > room`): it splits like a room the cap passes, the K/V charged at its floor,
/// when that gives the pool more than the headroom the cap leaves. Where the window fits beside
/// the cap, where the split has an arena or its pool would be no larger than that headroom, the
/// plan keeps the books it had.
fn split_nvme_tier(plan: &mut Plan<'_>, room: u64, grant: Grant) -> Result<(), PlacementError> {
    let model = plan.model;
    let need = workstation::HostNeed::of(plan, 0);
    // The exact sum: a need past u64 bytes reads `u64::MAX` in `bytes()`,
    // which a room of `u64::MAX` would hold.
    let exact = need.exact(true);
    let holds = exact <= u128::from(room);
    if holds && !plan.host.grow.budgets_pool() {
        return Ok(());
    }
    if !holds
        && let Some(r) = plan
            .rows
            .iter()
            .find(|r| row_read(model, r) && r.segments.iter().any(|s| s.device == Device::Host))
    {
        return Err(PlacementError::tensor(
            &model.tensors[r.tensor],
            format!(
                "the host need {} B passes the room {room} B with a row-gathered table still on \
                 the host: row_table_tier places it on the NVMe tier first",
                need.bytes()
            ),
        ));
    }
    let layers = host_layers(plan)?;
    let base = workstation::HostNeed { experts: 0, ..need }.bytes();
    let heavy = layers.iter().map(HostLayer::bytes).max().unwrap_or(0);
    // The split dial: the arena's bytes come out of the host segments the
    // room holds, the split running on the room that remains.
    let held = plan.host.expert_bytes;
    let arena = ArenaFloor::of(plan).and_then(|least| {
        let dial = ArenaDial {
            room,
            base,
            cards: need.cards,
            heavy,
            held,
            need: need.bytes(),
            least,
        };
        match grant {
            Grant::Given(given) => nvme_arena_of(&dial, given),
            Grant::AtLeastFloor => match nvme_arena_of(&dial, None)? {
                0 => nvme_arena_of(&dial, Some(dial.least.bytes)),
                dialled => Ok(dialled),
            },
        }
    });
    let arena = match arena {
        Ok(arena) => arena,
        // A room that holds the cap never asked the arena's lever for anything: the split that
        // needs an arena judges its value, and this plan keeps the books it had.
        Err(_) if holds => return Ok(()),
        Err(refused) => return Err(refused),
    };
    let room = room - arena;
    // The prompt run-ahead's page-cache window, `2 W`, is a host reserve of
    // the split plan: the host keeps `keep` of its `held` expert bytes in
    // what the room leaves past the arena and the window, which the floor
    // keeps at least one layer's worth.
    // The split's sums are exact (the need may pass u64 bytes with the floor
    // under it): the reserve is checked, `keep` is computed in u128 from the
    // exact need. A room the cap passes leaves `over` positive; a room that holds the cap
    // splits only where the window passes what it leaves (below), so `over` has no negative
    // part. `3 W` fit u64 (the dial's floor).
    let past = |what: &str| PlacementError::Metadata {
        key: "the NVMe expert tier's split".to_string(),
        detail: format!("{what} passes u64 bytes"),
    };
    // When paging through the file mapping (`arena == 0`), reserve the `2 W`
    // prompt run-ahead page-cache window. When paging through the direct-IO
    // arena (`arena > 0`), reads bypass the page cache so `1 W` suffices for
    // host headroom beside the `1 W` kept host segment, giving the reclaimed
    // `1 W` straight to the arena.
    let window = if arena > 0 { heavy } else { 2 * heavy };
    let over = (exact + u128::from(window)).saturating_sub(u128::from(room));
    // A plan whose K/V grows by yields budgets the churn pool the floor's free room can hold
    // before the growth takes it: those bytes page at the cap beside the growth's and the
    // window's, and all of them stay on the host at load.
    let pool = if arena == 0 {
        pool_room(plan, &need, room, (over, held, heavy))?
    } else {
        0
    };
    // The headroom the cap leaves of the room that is left past the arena: an arena past it is a split
    // with an arena, which budgets no pool (above), so `split_pays` refuses it.
    if holds && !split_pays(over, pool, u128::from(room).saturating_sub(exact)) {
        return Ok(());
    }
    plan.host.nvme_arena_bytes = arena;
    plan.host.reserve_bytes = plan
        .host
        .reserve_bytes
        .checked_add(window)
        .ok_or_else(|| past("the host reserve beside the window"))?;
    let over = over + u128::from(pool);
    let keep = u128::from(held)
        .checked_sub(over)
        .and_then(|keep| u64::try_from(keep).ok())
        .ok_or_else(|| past("the bytes the host keeps"))?;
    let share = |l: &HostLayer| u128::from(keep) * u128::from(l.bytes()) / u128::from(held);
    let mut r: Vec<u64> = layers
        .iter()
        .map(|l| u64::try_from(share(l) / u128::from(l.unit)).unwrap_or(u64::MAX))
        .collect();
    let mut kept: u64 = r.iter().zip(&layers).map(|(&r, l)| r * l.unit).sum();
    // The rest of the bytes to keep go one expert at a time to the layers
    // whose share was cut the most.
    let mut order: Vec<usize> = (0..layers.len()).collect();
    let cut = |k: usize| share(&layers[k]) - u128::from(r[k] * layers[k].unit);
    order.sort_by_key(|&k| std::cmp::Reverse(cut(k) * 1_000_000 / u128::from(layers[k].unit)));
    for k in order {
        let l = &layers[k];
        if r[k] < l.ids.len() as u64 && kept + l.unit <= keep {
            r[k] += 1;
            kept += l.unit;
        }
    }
    // Which `n` of each layer's host ids stay is the pick: the id prefix of the host's list
    // (its id tail paging), or under the plan's rank the layer's hottest host ids with its
    // coldest `ids.len() − n` paging ([`ExpertRank::cold_split`]). The count is the split's own
    // either way, so every byte the need, the arena and the moved sum account is the rank's
    // own. Each layer's paged ids are listed in the order a larger room would keep them: the id
    // tail's front first, the rank's hottest first.
    let mut picks: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(layers.len());
    for (l, &keep_l) in layers.iter().zip(&r) {
        let n = usize::try_from(keep_l)
            .unwrap_or(usize::MAX)
            .min(l.ids.len());
        picks.push(match plan.expert_rank.as_deref() {
            Some(rank) => rank.cold_split(
                l.layer,
                model.layer_experts(l.layer),
                &l.ids,
                (l.ids.len() - n) as u64,
            )?,
            None => (l.ids[..n].to_vec(), l.ids[n..].to_vec()),
        });
    }
    // A plan that charges its host K/V at a floor keeps on the host the paged experts the room
    // between the floor and the cap holds, and lists them to yield as the K/V grows, the last
    // kept first ([`host_grow`]): every yield done is this split. A split with an arena serves
    // its paged ids from it through a host segment fixed at load, so its K/V stays charged at
    // the cap.
    if plan.host.grow.armed() {
        if arena > 0 {
            plan.host.grow.hold = GrowHold::Arena;
        } else {
            let grow: Vec<GrowLayer> = layers
                .iter()
                .zip(&picks)
                .map(|(l, (on, off))| GrowLayer {
                    served: l.ids.len() as u64,
                    kept: on.len() as u64,
                    paged: off.len() as u64,
                    unit: l.unit,
                })
                .collect();
            // Every paged expert stays at load where a pool is budgeted: the pool takes the
            // room the floor leaves free, and the window it reserves is idle until a yield.
            let budget = if pool > 0 {
                u64::MAX
            } else {
                plan.host.grow.grow_bytes
            };
            let steps = host_grow::restore_steps(&grow, budget);
            let paged: Vec<(usize, &[u32], u64)> = layers
                .iter()
                .zip(&picks)
                .map(|(l, (_, off))| (l.layer, off.as_slice(), l.unit))
                .collect();
            let (yields, taken) = host_grow::yields_of(&steps, &paged);
            for ((on, off), t) in picks.iter_mut().zip(&taken) {
                on.extend(off.drain(..*t));
            }
            let g = &mut plan.host.grow;
            g.yield_bytes = yields.iter().map(|y| y.bytes).sum();
            g.yields = yields;
            g.hold = GrowHold::Yields;
            g.pool_bytes = pool;
        }
    }
    page_out(plan, &layers, &picks)?;
    // The room binds a split plan: its headroom is what the room leaves
    // past the arena (`room` here) and the plan's host need.
    plan.host.headroom_bytes = workstation::HostNeed::of(plan, 0).headroom(room);
    Ok(())
}
