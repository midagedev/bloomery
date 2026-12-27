//! GPU gate for Qwen3.8's plan (b′) with its expert tier served by a tier
//! node (`docs/contrib/dgx-spark.md` 9.5 items 5 and 6): node 0, a process
//! that loads the stage with `BLOOMERY_TIER_NODES` set, and node 1, a
//! `tier_server` beside this binary, over the loopback channel. Both run on
//! this machine's first card; the tier's page is one `/dev/shm` file both
//! processes map.
//!
//! - Census: node 1's census, read over the channel by the function the
//!   load plans its tier cards from (`node_cards`), is the tier card the
//!   plan sizes: the plan's tier card takes the free bytes node 1 sent. The
//!   plan is plan (b′) on this card (stage) and node 1's (tier) under the
//!   largest whole-GiB card budget up to [`TOP_GIB`] that puts a tier expert
//!   on every layer and a host expert on a layer before the last.
//! - Open: invalid layer or column counts and an overflowing block route
//!   are refused by name. Node 0's open of the plan's tier with one routed
//!   segment's experts swapped for as many others is refused by node 1,
//!   naming the tier's set, and node 1 serves the next connection. A second node 1
//!   serving a copy of the model file whose headers are the file's and
//!   whose one tier segment holds one other byte refuses the plan's tier,
//!   naming the segment's other bytes. The copy is the shard that segment
//!   is in, the smallest such shard, under `$BLOOMERY_DATA`, beside links to
//!   the other shards; it is removed after.
//! - Bind: a symlink under the tier page's name is refused after a valid
//!   open; its target is unchanged after disconnect and the server's drain.
//! - Bits: the history (`q38_history`) on node 0 with the tier on node 1,
//!   every token and logits row bit for bit the same plan's history in one
//!   process, the tier a card of that process. Structure: node 0's stage
//!   graphs hold the
//!   one-process load's nodes; the tier's graphs of the step and of each
//!   verify width, captured on node 1, hold the resident or host executor's
//!   nodes per layer and the fault copy; each chain fed and captured once and replayed by
//!   every later pass. Precondition: node 1 holds the tier's experts and
//!   every tier layer was sent a routed slot.
//! - Prompt: node 0, with the tier on node 1, runs one prompt call of [`PROMPT`] ids
//!   from a clear: a tier load runs it as a ubatch through the host tier's batch
//!   port, whose view of the slot map routes nothing to a tier on a node (it runs
//!   no block), so the batch's host serves node 1's experts. The call ends, its
//!   last logits row is finite and its argmax is an id of the row.
//! - Fed bits: node 1 started with no model file (no `-m`, no
//!   `$BLOOMERY_REF_MODEL`) says so in its census, and node 0 feeds it its
//!   tier's rows from its own file over the channel at open
//!   (`bloomery_gpu::host::node::load`); node 0's history over that tier is
//!   the one-process history bit for bit, as the node with a file's is. Node 1
//!   prints its fed open, and exits 0 once node 0 closes the load. Under
//!   `--host` the plan's paged tier is refused by name on a node with no file.
//! - Fed loss: node 1 killed once it prints its fed open, node 0's load fails
//!   naming the load request; node 0 killed there, node 1 exits within
//!   [`LOST_BOUND_S`] naming the loss while node 0 fed the tier's rows.
//! - Lost node 1: node 1 killed after the history, node 0's next step fails
//!   within the go deadline and its grace naming the node and the lost card,
//!   the host tier is poisoned as a lost card, and the next step and a reset
//!   are refused.
//! - Stopped node 1: node 1 stopped before node 0 asks a step of it, node
//!   0's step fails within the bound at its wait for the tier, naming the
//!   node, the layers it served short of those sent it, and the lost card,
//!   and node 0 keeps its failed load. Node 1 is then continued: it takes the
//!   step's enqueue frames, whose pass node 0 never ends, and exits within
//!   [`LOST_BOUND_S`] naming the loss as that pass not ended, its words
//!   released and its stream drained.
//! - Lost node 0: node 0 asks a step of node 1 through a relay in this
//!   process that holds the step's first enqueue frame; node 0's stage runs
//!   to its first wait on the tier or on its own host leg. Node 0 is then
//!   killed (its channel ends) or stopped (its channel holds, and with it the
//!   host leg its stage waits on), and the relay delivers the frame, which
//!   opens a pass on node 1 (precondition: node 1 names that pass not ended
//!   in its loss). Killed, node 1 ends at the channel's end; stopped, at the
//!   pass's deadline. Either way it releases its words, drains its stream and
//!   exits naming the loss within [`LOST_BOUND_S`]. A stopped node 0 is then
//!   continued: its held step fails, naming the node's release and the lost
//!   card, and returns no token from the rows node 1 served after it.
//! - Lend: the residency machine under `mid-p0-s1` with `BLOOMERY_NODE_LEND=1`
//!   (the fresh load below leaves it unset, the default, which lends over its
//!   map: a tier of this process with the card's copy of its places) lends a
//!   tier expert to the stage card. A reseed names, in each tier
//!   layer, the layer's first tier expert in the place of the seed's last
//!   card expert, so the machine lends it at once (the clause needs no
//!   skewed router). Node 0 with the tier on a fresh node 1 and the same plan
//!   in one process (the tier a card of that process) each count the lent
//!   experts (precondition: one in every layer the seed gave a card slot a
//!   tier expert and two or more slots), hold the card's copy of the tier's
//!   places to the map's view (`SlotMap::check_tier_copies`), and run the
//!   history: the two runs are bit for bit each other's. A reseed back to the
//!   load's seed then returns every lent expert to its tier (none lent in any
//!   layer, the copy of the places the view again) and the history again is
//!   the two tiers' bit for bit each other's and bit for bit the history of a
//!   lending load that was only ever reseeded to the seed (nothing lent to
//!   begin with): the recall leaves no state of what was lent, so the machine
//!   lends again in the second history exactly as a fresh one does (each
//!   lending load must have lent over its second history). That fresh load,
//!   and the lent run, are held to the run of a machine that lends nothing
//!   (`BLOOMERY_NODE_LEND=0`) within the residency's stream rule (`GREEDY_MARGIN`: the greedy ids
//!   equal or parted first at a near tie, every logits row before that within
//!   the band), not bit for bit: the fresh load must have lent (its map says
//!   how many), and a lend moves a tier expert to the card, which changes
//!   nothing (the tier's rows join the card's in slot order), but the expert it
//!   displaces from the card goes to the host, whose routed sum joins the
//!   card's as one partial, so the one-card sum's association changes. The
//!   band is too wide to say that is the only change, so the fresh and the
//!   lendless load record, after each step, the experts the rule counted over
//!   it with whether the host computed each before and after, and whether it
//!   was lent: the fresh load's rows before the first step (or verify window,
//!   whose unkept rows the rule does not count) that routes an expert the host
//!   computes in one load and not in the other, or one that moved during it,
//!   are the lendless load's bit for bit, and some of those steps routed a lent
//!   expert, so a lent expert computes what the tier computed.
//!   Each lent expert's bytes are in no resident page, so the machine hands
//!   them to the page cache when it issues the admit (a read-ahead hint, the
//!   map and the landing boundary untouched): after the reseed to the lent
//!   order the machine hinted exactly the lent experts the map names, once
//!   each and none failed, the bytes hinted are the bytes it moved to the
//!   card (whole pages over each run), every lending history hinted at
//!   least one, and the load that lends nothing hinted none.
//! - Seat (`--seat`, a run of its own): `bloomery-serve-qwen38 --place bp --plan` beside this
//!   binary, with `BLOOMERY_TIER_NODES` naming a node of another host: a listener on this
//!   machine's non-loopback address that sends the census of a card no process here sees and
//!   answers nothing else. The seat plans plan (b′) on this machine's card and the node's, and
//!   ends zero, printing a `plan place=bp` record, without holding the node's card (a card of
//!   another host is not in this process's census, `generate::Place::tier_specs_here`). A
//!   loopback node, as every clause above runs, cannot pin that: its card is this process's
//!   own, held or not. The plan runs under the environment's `BLOOMERY_CARD_BUDGET` (the
//!   fixture's), else [`SEAT_BUDGET`]. FAIL-first: the seat holding `card_specs()[1..]` ends 1 naming the
//!   card as not in view.
//!
//! `--host` lowers an equal partition of expert ids into the loaded map.
//! The functional gate's loopback server has 20 GiB of host room; measurements
//! use the caller's host room. The same plan's local CPU tier is the byte
//! oracle; the node must have no resident device weights and must report
//! nonzero NVMe fills.
//! `--history <gib> <out>` saves a history for an off-host comparison.
//!
//! Node 0 runs as a child of this binary (`--node0`, `--hold0`) with the
//! lever set; this process holds no load while a child does.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_qwen38_nodes", gate::run())
}

#[cfg(feature = "gpu")]
#[path = "shared/q38_history.rs"]
mod q38_history;

#[cfg(feature = "gpu")]
#[path = "shared/qwen38_place.rs"]
#[allow(
    dead_code,
    reason = "the gate builds plan (b′)'s machine; the module's other half serves the CLI and the seat"
)]
mod q38place;

#[cfg(feature = "gpu")]
#[path = "shared/node_proc.rs"]
#[allow(
    dead_code,
    reason = "the gate starts, signals, kills and reaps its children; the lines left after an exit serve another gate"
)]
mod node_proc;

#[cfg(feature = "gpu")]
mod gate {
    use std::cell::RefCell;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket};
    use std::num::NonZeroU64;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use super::node_proc::{Proc, tier_server, tier_server_command};
    use app::Session;
    use bloomery_gpu::GpuError;
    use bloomery_gpu::arch::qwen3moe::NODE_FAMILY;
    use bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for;
    use bloomery_gpu::arch::qwen3moe::{Body38, Qwen38Model, SplitWalk};
    use bloomery_gpu::host::PoisonKind;
    use bloomery_gpu::host::lane::LaneStats;
    use bloomery_gpu::host::node::wire::{In, MAX_FRAME, Out as Payload, Tag};
    use bloomery_gpu::host::node::{NodeCensus, NodeOpen, TierNode, node_cards};
    use bloomery_gpu::host::slots::{Slot, SlotMap};
    use bloomery_gpu::host::step::Chain;
    use bloomery_gpu::host::swap::{NODE_LEND, Residency};
    use bloomery_gpu::host::tier::{ReplyRows, TierAct, TierCard, TierOpen, TierSet, TierShape};
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::{
        GREEDY_MARGIN, GateError, checks_failed, data_dir, prose_ids, ref_model_path, verdict,
    };
    use bloomery_gpu_gates::{record, tier};
    use bloomery_levers::{
        CARD_BUDGET, CARD_DONTNEED, HOST_LOCK, HOST_POPULATE, HostCfg, Levers, TIER_NODES,
    };
    use gguf::Split;
    use model::arch::qwen35moe::place::{
        Experts, PlaceError, PlanInputs, machine_bp_on, tier_batch,
    };
    use model::placement::devices::{DeviceInfo, spec_of_device};
    use model::placement::nodes::{NodeBudget, NodesError, Terms};
    use model::placement::workstation::{self, CardSpec, HostRead};
    use model::placement::{Machine, PlacementError, Plan, PlanLevers};
    use runtime::{Out, Target, Want};

    use crate::q38_history::{self, PROMPT, Run, same, tier_graphs_and_chains, tier_layers};
    use crate::q38place;

    const NAME: &str = "gate_qwen38_nodes";
    /// The stores' positions, `gate_qwen38_twocard`'s.
    const CTX: usize = 3072;
    /// The largest card budget the plan search tries, GiB: node 0's stage
    /// and node 1's tier share this machine's first card, so two budgets
    /// must fit that device; smaller cards search lower budgets.
    const TOP_GIB: u64 = 16;
    const GATE_HOST_ROOM: u64 = 20 << 30;
    /// The go deadline and the grace a lost node is named within, plus room;
    /// for a lost node 0, node 1's drain deadline too.
    const LOST_BOUND_S: f64 = 45.0;
    /// How long node 0's stage runs its held step before node 0 is killed or
    /// stopped: room for it to reach its first wait.
    const HOLD: Duration = Duration::from_millis(500);
    /// How long the seat's `--plan` run may take.
    const SEAT_BOUND: Duration = Duration::from_secs(600);
    /// The card budget the seat's plan runs under when the environment names none: below the
    /// file's experts, so the tier card holds some, and past the least the seat plans a card
    /// at.
    const SEAT_BUDGET: &str = "16G";
    /// The line node 0 prints before the step the relay holds.
    const ARMED: &str = "armed: the next step waits for a line on stdin";
    /// The line node 0 prints with the held step's result.
    const HELD: &str = "held step: ";

    enum Mode {
        Gate,
        Measure {
            arm: String,
            gib: u64,
        },
        MeasureNode0 {
            gib: u64,
        },
        /// Node 0 of the bits and lost node 1 clauses: the plan under `gib`,
        /// its run written to `out`, node 1's process `server` killed after.
        Node0 {
            gib: u64,
            out: PathBuf,
            server: u32,
        },
        History {
            gib: u64,
            out: PathBuf,
        },
        Decode {
            gib: u64,
            tokens: usize,
            out: PathBuf,
        },
        /// The seat's plan with a tier on a node of another host ([`seat`]).
        Seat,
        /// A node 0 that holds its stage's stream and asks a step.
        Hold0 {
            gib: u64,
        },
        /// A load of the lend clause: its tier on node 1 or a card of this
        /// process, the run written to `out` (`LendArm`).
        Lend {
            arm: LendArm,
            gib: u64,
            out: PathBuf,
        },
    }

    /// Which load of the lend clause a [`Mode::Lend`] is.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum LendArm {
        /// The tier on node 1, the machine lending.
        Node,
        /// The tier a card of this process, the machine lending.
        Local,
        /// The tier a card of this process, the machine lending nothing.
        Base,
        /// The tier a card of this process, the machine lending, reseeded to
        /// the seed alone: nothing lent to it before its history.
        Fresh,
    }

    impl LendArm {
        /// What the arm's load has [`NODE_LEND`] at: the fresh load leaves it
        /// unset, the default, which lends over this load's map.
        fn asks(self) -> Option<bool> {
            match self {
                LendArm::Base => Some(false),
                LendArm::Fresh => None,
                LendArm::Node | LendArm::Local => Some(true),
            }
        }

        fn word(self) -> &'static str {
            match self {
                LendArm::Node => "node",
                LendArm::Local => "local",
                LendArm::Base => "base",
                LendArm::Fresh => "fresh",
            }
        }
    }

    fn parse_args(args: &[String]) -> Result<(Mode, bool), GateError> {
        const USAGE: &str = "usage: gate_qwen38_nodes [--host] (node 0 modes, run by the gate: --node0 \
                             <gib> <out> <server pid> | --hold0 <gib>) or --measure \
                             <local|node> <gib> or --decode0 <gib> <tokens> <out> or --history <gib> <out> or --lend <node|local|base|fresh> <gib> <out> or --seat";
        let host = args.first().is_some_and(|a| a == "--host");
        let args = if host { &args[1..] } else { args };
        let gib = |s: &str, max: u64| -> Result<u64, GateError> {
            let n = s
                .parse::<u64>()
                .map_err(|e| format!("{s:?}: {e}: {USAGE}"))?;
            if n == 0 || n > max {
                return Err(format!("budget must be in 1..={max} GiB").into());
            }
            Ok(n)
        };
        let mode = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            [] => Mode::Gate,
            ["--node0", g, out, server] => Mode::Node0 {
                gib: gib(g, TOP_GIB)?,
                out: PathBuf::from(out),
                server: server
                    .parse()
                    .map_err(|e| format!("{server:?}: {e}: {USAGE}"))?,
            },
            ["--history", g, out] => Mode::History {
                gib: gib(g, TOP_GIB)?,
                out: PathBuf::from(out),
            },
            ["--decode0", g, tokens, out] => {
                let tokens: usize = tokens
                    .parse()
                    .map_err(|e| format!("{tokens:?}: {e}: {USAGE}"))?;
                if tokens == 0 || tokens > CTX - PROMPT {
                    return Err(
                        format!("decode tokens must be in 1..={}: {USAGE}", CTX - PROMPT).into(),
                    );
                }
                Mode::Decode {
                    gib: gib(g, u64::MAX >> 30)?,
                    tokens,
                    out: PathBuf::from(out),
                }
            }
            ["--hold0", g] => Mode::Hold0 {
                gib: gib(g, TOP_GIB)?,
            },
            ["--seat"] => Mode::Seat,
            [
                "--lend",
                arm @ ("node" | "local" | "base" | "fresh"),
                g,
                out,
            ] => Mode::Lend {
                arm: match arm {
                    "node" => LendArm::Node,
                    "local" => LendArm::Local,
                    "fresh" => LendArm::Fresh,
                    _ => LendArm::Base,
                },
                gib: gib(g, TOP_GIB)?,
                out: PathBuf::from(out),
            },
            ["--measure", arm @ ("local" | "node"), g] => Mode::Measure {
                arm: arm.to_string(),
                gib: gib(g, TOP_GIB)?,
            },
            ["--measure-node0", g] => Mode::MeasureNode0 {
                gib: gib(g, TOP_GIB)?,
            },
            _ => return Err(USAGE.into()),
        };
        if host && matches!(mode, Mode::Decode { .. }) {
            return Err("--host is not supported with --decode0; use --history".into());
        }
        if host && matches!(mode, Mode::Seat) {
            return Err("--host is not supported with --seat: it starts no load".into());
        }
        Ok((mode, host))
    }

    /// What every mode reads: the file, its plan inputs, the ubatch and the
    /// ids.
    struct Common {
        path: PathBuf,
        inputs: PlanInputs,
        host: HostCfg,
        ub: usize,
        ids: Vec<u32>,
        node_host: bool,
    }

    impl Common {
        fn new(levers: &Levers) -> Result<Common, GateError> {
            let path = ref_model_path()?;
            let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            // The plans' budgets are the gate's own search's ([`plan_under`] up to
            // [`TOP_GIB`]): a caller's budget lever is not read, so one that
            // disagrees with the fixture's header is refused here as every other
            // gate refuses it.
            tier::plan_levers(&split, levers, 0)?;
            let inputs = PlanInputs::describe(&split)?;
            let ub = ubatch_for(CTX)?;
            let ids = prose_ids("qwen4exp", PROMPT + 32)?;
            Ok(Common {
                path,
                inputs,
                host: levers.host(),
                ub,
                ids,
                node_host: false,
            })
        }

        /// Plan (b′)'s machine: this process's first card the stage, `node`
        /// the tier.
        fn machine(&self, node: CardSpec) -> Result<Machine, GateError> {
            let own = bloomery_gpu::census()?;
            let stage = own.first().ok_or("this process sees no card")?;
            let layers = self.inputs.stack();
            let ub = self.ub as u64;
            Ok(machine_bp_on(
                (spec_of_device(stage), node),
                layers,
                ub,
                None,
                tier_batch(&self.inputs.spec, ub),
            ))
        }

        /// Plan (b′)'s machine as a node 0 load lays it out: the placement
        /// `Place::on_host` resolves with `BLOOMERY_TIER_NODES` set, its tier
        /// card on the node the placement plans it on
        /// (`q38place::machine_bp38`).
        fn machine_placed(&self) -> Result<Machine, GateError> {
            let ub = self.ub as u64;
            q38place::machine_bp38(
                Place::parse("0+1")?.on_host()?,
                self.inputs.stack(),
                ub,
                None,
                tier_batch(&self.inputs.spec, ub),
            )
        }

        /// A load of `plan` with the residency off, its session over [`CTX`]
        /// positions.
        fn open(&self, plan: &Plan<'_>) -> Result<Session<Body38>, GateError> {
            self.open_under(plan, Residency::Off)
        }

        /// A load of `plan` under `residency`, its session over [`CTX`]
        /// positions.
        fn open_under(
            &self,
            plan: &Plan<'_>,
            residency: Residency,
        ) -> Result<Session<Body38>, GateError> {
            let t0 = Instant::now();
            let file = Split::open(&self.path)
                .map_err(|e| format!("open {}: {e}", self.path.display()))?;
            let m = Body38::open_placed_residency(
                file,
                plan,
                &self.inputs,
                0,
                self.host,
                self.ub,
                residency,
                bloomery_levers::ChurnHosting::Hosted,
                1,
            )?;
            let t = m
                .body(NAME)?
                .hybrid()
                .tiers()
                .first()
                .ok_or("the load holds no tier")?;
            let at = t.node().map_or_else(
                || "this process".to_string(),
                |a| format!("the node at {a}"),
            );
            println!(
                "load in {:.1} s: stage {} B, tier {} experts ({} B) on {at}",
                t0.elapsed().as_secs_f64(),
                m.resident_bytes(),
                t.set().experts(),
                t.resident_bytes()
            );
            let mut s = Session::from_model(m, u32::try_from(CTX)?);
            s.model_mut()
                .body_parts(NAME)?
                .2
                .set_split_walk(SplitWalk::Off)?;
            Ok(s)
        }
    }

    /// The plans' context and prompt ubatch: [`CTX`] and the load's ubatch at it.
    fn plan_shape() -> Result<(u64, u64), GateError> {
        Ok((CTX as u64, u64::try_from(ubatch_for(CTX)?)?))
    }

    /// Plan (b′) on `machine` under `gib` GiB a card: the plan, or why it is
    /// not the gate's: budgets past the shared device's usable bytes, a
    /// layer with no tier expert, an idle tier, or no host leg before the
    /// last layer (a stopped node 0 strands its card only at a host leg, so
    /// the stopped clause needs one ahead of a tier layer).
    fn plan_under<'a>(
        c: &'a Common,
        machine: &'a Machine,
        gib: u64,
    ) -> Result<Result<Plan<'a>, String>, GateError> {
        let levers = PlanLevers {
            card_budget_bytes: Some(gib << 30).into(),
            ..PlanLevers::default()
        };
        let inputs = &c.inputs;
        let planned = if c.node_host {
            let half = inputs.model.experts / 2;
            inputs.plan_nodes(
                machine,
                plan_shape()?,
                &levers,
                &[half, inputs.model.experts - half],
            )
        } else {
            inputs.plan_with(machine, plan_shape()?, &levers, Experts::Card)
        };
        match planned {
            Ok(plan) => {
                let tier = plan.tier_n_l.first().ok_or("plan (b′) holds no tier")?;
                if let Some(l) = tier.iter().position(|&n| n == 0) {
                    return Ok(Err(format!("layer {l} holds no tier expert")));
                }
                let host = (0..tier.len())
                    .map(|l| plan.host_experts(l))
                    .collect::<Result<Vec<u64>, _>>()?;
                Ok(
                    if host[..host.len().saturating_sub(1)].iter().all(|&n| n == 0) {
                        Err(format!(
                            "no layer before the last holds a host expert (host experts a layer \
                         {host:?})"
                        ))
                    } else {
                        Ok(plan)
                    },
                )
            }
            Err(e) => Ok(Err(plan_refusal(e, gib)?)),
        }
    }

    fn plan_refusal(error: PlaceError, gib: u64) -> Result<String, GateError> {
        match error {
            PlaceError::Placement(PlacementError::IdleTier { .. }) => {
                Ok("the tier holds no expert".to_string())
            }
            PlaceError::Placement(PlacementError::DeviceTwice { .. }) => Ok(error.to_string()),
            e => Err(format!("plan (b′) under {gib} GiB: {e}").into()),
        }
    }

    /// `run` written to `path` for the gate to read back ([`read_run`]).
    fn write_run(run: &Run, path: &Path) -> Result<(), GateError> {
        let mut o = Payload::default();
        o.u32s(&run.tokens).u64s(
            &run.stage_nodes
                .iter()
                .map(|&n| n as u64)
                .collect::<Vec<_>>(),
        );
        o.len(run.logits.len());
        for row in &run.logits {
            o.u32s(&row.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        std::fs::write(path, o.done()).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The run [`write_run`] wrote to `path`; a file of another form is
    /// refused by name.
    fn read_run(path: &Path) -> Result<Run, GateError> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut i = In::new(&b);
        let run = (|| {
            let tokens = i.u32s("tokens")?;
            let stage_nodes = i
                .u64s("stage nodes")?
                .into_iter()
                .map(|n| usize::try_from(n).map_err(|_| format!("a node count {n}")))
                .collect::<Result<Vec<_>, _>>()?;
            let rows = i.len("logits rows")?;
            let logits = (0..rows)
                .map(|_| {
                    Ok(i.u32s("a logits row")?
                        .into_iter()
                        .map(f32::from_bits)
                        .collect())
                })
                .collect::<Result<Vec<Vec<f32>>, String>>()?;
            i.end()?;
            Ok::<_, String>(Run {
                tokens,
                logits,
                stage_nodes,
                landed: 0,
            })
        })();
        run.map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The tier's structure after a history ([`tier_graphs_and_chains`]),
    /// and the precondition that the tier serves experts and every tier
    /// layer was sent a routed slot.
    fn tier_structure(s: &mut Session<Body38>, layers: &[usize]) -> Result<bool, GateError> {
        let body = s.model_mut().body_parts(NAME)?.2;
        let tier = body
            .hybrid_mut()
            .tiers_mut()
            .first_mut()
            .ok_or("the load holds no tier")?;
        let (fills, bytes) = tier.host_fills()?;
        let host = tier.resident_bytes() == 0;
        let paging = !host || tier.node().is_none() || (fills > 0 && bytes > 0);
        println!(
            "paging: host tier {host}, NVMe fills {fills}, file bytes {bytes}: {}",
            verdict(paging)
        );
        let ok = tier_graphs_and_chains(tier, layers.len()) && paging;
        let st = tier.stats();
        let first = tier.set().layers().start;
        let hits = |l: usize| st.layer_hits.get(l - first).copied().unwrap_or(0);
        let missing: Vec<usize> = layers.iter().copied().filter(|&l| hits(l) == 0).collect();
        // PIN(2026-10-17): host tiers hold no device weights; graph and paging checks cover their execution.
        let pre = missing.is_empty() && tier.set().experts() > 0;
        println!(
            "precondition: the tier holds {} experts ({} B) and every tier layer was sent a \
             routed slot (missing {missing:?}): {}",
            tier.set().experts(),
            tier.resident_bytes(),
            verdict(pre)
        );
        Ok(ok && pre)
    }

    /// Node 1's command: [`tier_server_command`] with `host_room` as its host
    /// room when one is given.
    fn node1_command(model: Option<&Path>, host_room: Option<u64>) -> Result<Command, GateError> {
        let mut cmd = tier_server_command(model)?;
        if let Some(room) = host_room {
            cmd.env(bloomery_levers::HOST_ROOM, room.to_string());
        }
        Ok(cmd)
    }

    /// Node 1: a tier server on a free loopback port, serving `model` when
    /// one is given, and its address.
    fn node1(
        model: Option<&Path>,
        host_room: Option<u64>,
    ) -> Result<(Proc, SocketAddr), GateError> {
        tier_server(node1_command(model, host_room)?, "node 1")
    }

    /// Node 0 as a child of this binary in `mode`'s arguments, with the
    /// lever naming `addr`.
    fn node0(args: &[String], addr: SocketAddr, host: bool) -> Result<Proc, GateError> {
        let mut cmd = Command::new(std::env::current_exe()?);
        if host {
            cmd.arg("--host");
        }
        cmd.args(args).env(TIER_NODES, addr.to_string());
        Proc::spawn(cmd, "node 0")
    }

    /// The tier card of the node at `addr` as the load plans it
    /// ([`node_cards`]), and the free bytes its census sent.
    fn node_card(addr: SocketAddr) -> Result<(CardSpec, u64), GateError> {
        let cards = node_cards(&[addr])?;
        let (census, spec) = cards.first().ok_or("no tier card for one node")?;
        for d in &census.devices {
            println!(
                "census of node 1: device {} {:?}, total {} B, free {} B, integrated {}",
                d.ordinal, d.name, d.total_bytes, d.free_bytes, d.integrated
            );
        }
        let free = census.devices.first().map_or(0, |d| d.free_bytes);
        Ok((*spec, free))
    }

    fn census_specs(addr: SocketAddr) -> Result<(CardSpec, CardSpec, u64), GateError> {
        let (spec, free) = node_card(addr)?;
        let own = bloomery_gpu::census()?;
        let stage = spec_of_device(own.first().ok_or("this process sees no card")?);
        Ok((stage, spec, free))
    }

    /// The census clause: node 1's census over the channel, and the plan of
    /// its card; the plan and its budget.
    fn census_plan<'a>(
        c: &'a Common,
        machine: &'a mut Option<Machine>,
        addr: SocketAddr,
    ) -> Result<(Plan<'a>, u64, bool), GateError> {
        let (stage, spec, free) = census_specs(addr)?;
        let machines = workstation::plan_node_tiers(
            c.inputs.model.layers,
            stage,
            &[spec],
            tier_batch(&c.inputs.spec, c.ub as u64),
        )?;
        if machines.len() != 2 {
            return Err("the census plan omitted a node".into());
        }
        let stage_plan = c.inputs.plan_with(
            &machines[0],
            plan_shape()?,
            &PlanLevers::default(),
            Experts::Card,
        )?;
        let terms = Terms::of(&stage_plan, u64::from(c.inputs.spec.hidden));
        let mut budgets = vec![NodeBudget::of(&stage_plan)];
        for remote in &machines[1..] {
            budgets.push(NodeBudget::routed(
                &c.inputs.model,
                remote,
                model::placement::accepts::routed_rule(model::arch::qwen35moe::place::PROGRAM),
            ));
        }
        let mut independent = match (machines[0].unified(), &terms) {
            (Some(_), Ok(terms)) => terms.experts == c.inputs.model.experts,
            (None, Err(NodesError::NotUnified(0))) => true,
            (_, Err(e)) => return Err(format!("the census terms: {e}").into()),
            (None, Ok(_)) => return Err("a discrete node acquired unified terms".into()),
        };
        for ((m, budget), spec) in machines.iter().zip(&budgets).zip([stage, spec]) {
            independent &= m.nodes.len() == 1
                && m.tiers.is_empty()
                && m.cards[0].device == spec.device
                && m.cards[0].free_bytes == spec.free_bytes
                && m.unified() == workstation::unified_of(&spec);
            match (m.unified(), budget) {
                (Some(_), Ok(budget)) => independent &= budget.node() == &m.nodes[0],
                (None, Err(NodesError::NotUnified(0))) => {}
                (_, Err(e)) => return Err(format!("the census budget: {e}").into()),
                (None, Ok(_)) => return Err("a discrete node acquired a unified budget".into()),
            }
        }
        println!(
            "census: independent node budgets {budgets:?}, terms {terms:?}: {}",
            verdict(independent)
        );
        let m = machine.insert(c.machine(spec)?);
        let m: &'a Machine = m;
        let tier = m
            .tiers
            .first()
            .ok_or("plan (b′)'s machine holds no tier card")?;
        let mut ok = independent && tier.free_bytes == Some(free);
        println!(
            "census: the plan's tier card {:?} takes the free bytes node 1 sent ({:?} = {free} B): \
             {}",
            tier.name,
            tier.free_bytes,
            verdict(ok)
        );
        for gib in (1..=TOP_GIB).rev() {
            match plan_under(c, m, gib)? {
                Err(why) => println!("budget {gib} GiB: {why}; next"),
                Ok(plan) => {
                    let held = |v: &[u64]| {
                        (
                            v.iter().copied().min().unwrap_or(0),
                            v.iter().copied().max().unwrap_or(0),
                        )
                    };
                    println!(
                        "plan (b′) under {gib} GiB a card: stage {} experts (a layer {:?}), tier \
                         {} experts (a layer {:?}) on {} layers, host {} experts",
                        plan.cards[0].experts,
                        held(&plan.n_l),
                        plan.cards.get(1).map_or(0, |c| c.experts),
                        held(plan.tier_n_l.first().map_or(&[][..], Vec::as_slice)),
                        tier_layers(&plan).len(),
                        plan.host.experts
                    );
                    ok &= plan.cards.get(1).is_some_and(|c| c.experts > 0);
                    return Ok((plan, gib, ok));
                }
            }
        }
        Err(format!("no budget up to {TOP_GIB} GiB puts a tier expert on every layer").into())
    }

    /// The plan a node 0 child loads: the placement `Place::on_host` resolves
    /// with `BLOOMERY_TIER_NODES` set, its tier node 1's device at `addr`,
    /// under `gib`.
    fn child_plan<'a>(
        c: &'a Common,
        machine: &'a mut Option<Machine>,
        addr: SocketAddr,
        gib: u64,
    ) -> Result<Plan<'a>, GateError> {
        let (spec, _) = node_card(addr)?;
        let m: &'a Machine = machine.insert(c.machine_placed()?);
        let tier = m.tiers.first().ok_or("the placement holds no tier")?;
        if tier.device.map(|d| d.uuid) != spec.device.map(|d| d.uuid) {
            return Err("the placement did not select node 1's device".into());
        }
        plan_under(c, m, gib)?.map_err(|why| format!("under {gib} GiB: {why}").into())
    }

    /// The plan's tier as node 0 opens it on a node, its rows from `file`
    /// and its shape a placeholder: a clause whose open the family reaches
    /// sets the plan's ([`family_open`]).
    fn tier_open(plan: &Plan<'_>, file: &Split) -> Result<NodeOpen, GateError> {
        let t = TierOpen::of_machine(plan.machine)?
            .into_iter()
            .next()
            .ok_or("the plan holds no tier card")?;
        let n_expert = usize::try_from(plan.model.experts)?;
        let map = SlotMap::of_plan_tiers(plan, 0, &[t.card], 0..plan.model.layers, n_expert)?;
        Ok(NodeOpen {
            nvme: None,
            family: NODE_FAMILY.word.to_string(),
            name: t.name,
            device: t.device,
            card: t.card,
            rows: NodeOpen::rows_of(plan, file, t.card, false)?,
            set: TierSet::of_map(&map, 0)?,
            shape: TierShape {
                hidden: 1,
                n_used: 1,
                rows: 1,
                act: TierAct::F32,
                reply: ReplyRows::Whole,
            },
            cols: 1,
            layers: plan.model.layers,
            block: (0, 0),
        })
    }

    /// [`tier_open`]'s `open` as the family takes it on the node at `addr`: the
    /// plan's shape, a block of one column and the node's own projection.
    fn family_open(
        c: &Common,
        plan: &Plan<'_>,
        mut open: NodeOpen,
        addr: SocketAddr,
    ) -> Result<NodeOpen, GateError> {
        open.shape.hidden = usize::try_from(c.inputs.spec.hidden)?;
        open.shape.n_used = usize::try_from(plan.model.experts_used)?;
        open.block = (
            1,
            usize::try_from(model::arch::qwen35moe::place::tier_route_scratch_bytes(1))?,
        );
        open.project(plan, &TierNode::census_of(addr)?)?;
        Ok(open)
    }

    /// The open clause: the plan's tier as node 0 opens it on the node at
    /// `addr`: invalid allocation bounds are refused, then one routed
    /// segment's experts swapped for as many others not in the set is
    /// refused naming the set. Each refusal leaves the server accepting.
    fn swapped_open(
        c: &Common,
        plan: &Plan<'_>,
        file: &Split,
        addr: SocketAddr,
    ) -> Result<bool, GateError> {
        let mut open = tier_open(plan, file)?;
        open.shape.hidden = usize::try_from(c.inputs.spec.hidden)?;
        open.shape.n_used = usize::try_from(plan.model.experts_used)?;
        for (field, value) in [
            ("layers", 0),
            ("layers", usize::MAX),
            ("columns", 0),
            ("columns", model::ops::DEFER_MAX_COLS + 1),
            ("block", usize::MAX),
            (
                "block",
                usize::MAX / open.shape.n_used / size_of::<u32>() + 1,
            ),
        ] {
            let mut bad = open.clone();
            match field {
                "layers" => bad.layers = value,
                "columns" => bad.cols = value,
                "block" => bad.block.0 = value,
                _ => unreachable!(),
            }
            bad.rows.clear();
            bad.set = TierSet::new(0..0, open.set.n_expert(), vec![])?;
            let r = TierNode::open(addr, &bad).map(drop);
            let ok = matches!(&r, Err(GpuError::Shape { detail, .. }) if detail.contains(field));
            println!(
                "{} open: node 1 refused {field}={value} with {r:?}",
                if ok { "ok" } else { "FAIL" }
            );
            if !ok {
                return Ok(false);
            }
        }
        let n_expert = u32::try_from(plan.model.experts)?;
        let row = open
            .rows
            .iter_mut()
            .find(|r| r.experts.as_ref().is_some_and(|e| !e.is_empty()))
            .ok_or("the tier card holds no routed segment")?;
        let held = row.experts.take().unwrap_or_default();
        let others: Vec<u32> = (0..n_expert)
            .filter(|e| !held.contains(e))
            .take(held.len())
            .collect();
        println!("open: {} experts {held:?} sent as {others:?}", row.name);
        row.experts = Some(others);
        let r = TierNode::open(addr, &open).map(drop);
        let ok = matches!(&r, Err(e) if e.to_string().contains("its set"));
        println!(
            "{} open: node 1 answered the swapped segment with {r:?}",
            if ok { "ok" } else { "FAIL" }
        );
        Ok(ok)
    }

    /// One server frame, bounded as the node protocol's frames are.
    fn node_frame(s: &mut TcpStream) -> Result<Vec<u8>, GateError> {
        let mut len = [0u8; 4];
        s.read_exact(&mut len)?;
        let len = u32::from_le_bytes(len) as usize;
        if !(1..=MAX_FRAME).contains(&len) {
            return Err(format!("node 1 sent a frame of {len} bytes").into());
        }
        let mut frame = vec![0u8; len];
        s.read_exact(&mut frame)?;
        Ok(frame)
    }

    /// Send one request and read its reply on the clause's bounded stream.
    fn node_reply(s: &mut TcpStream, tag: Tag, body: &[u8]) -> Result<Vec<u8>, GateError> {
        send_frame(s, tag, body)?;
        node_frame(s)
    }

    /// A valid open followed by a bind to a symlink is refused; after the
    /// channel ends without Close, the target's bytes are still its own.
    fn symlink_bind(c: &Common, plan: &Plan<'_>, file: &Split) -> Result<bool, GateError> {
        use std::os::unix::fs::OpenOptionsExt;

        let (mut n1, addr) = node1(None, c.node_host.then_some(GATE_HOST_ROOM))?;
        let open = family_open(c, plan, tier_open(plan, file)?, addr)?;
        let target = std::env::temp_dir().join(format!("{NAME}-{}.target", std::process::id()));
        let alias =
            Path::new("/dev/shm").join(format!("bloomery-tier-{}-symlink", std::process::id()));
        let before = vec![0x5Au8; 1 << 20];
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&target)?;
        let mut linked = false;
        let r = (|| -> Result<bool, GateError> {
            f.write_all(&before)?;
            drop(f);
            std::os::unix::fs::symlink(&target, &alias)?;
            linked = true;

            let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(60))?;
            s.set_read_timeout(Some(Duration::from_secs(600)))?;
            s.set_write_timeout(Some(Duration::from_secs(60)))?;
            let census = node_frame(&mut s)?;
            if census[0] != Tag::Census as u8 {
                return Err("bind: node 1 sent no census".into());
            }
            let mut payload = Payload::default();
            open.write(&mut payload)?;
            let opened = node_reply(&mut s, Tag::Open, payload.done())?;
            if opened[0] != Tag::Ok as u8 {
                return Err(format!("bind: node 1 refused the valid open: {opened:?}").into());
            }
            payload.clear();
            bloomery_gpu::host::node::write_file_bind(&alias, before.len(), 1, 0, &mut payload)?;
            let reply = node_reply(&mut s, Tag::Bind, payload.done())?;
            let refused = reply[0] == Tag::Err as u8
                && String::from_utf8_lossy(&reply[1..]).contains(alias.to_string_lossy().as_ref());
            s.shutdown(Shutdown::Both)?;
            drop(s);
            let ended = n1.wait_within(Duration::from_secs(60))?;
            let drained = ended.is_some_and(|s| !s.success())
                && n1
                    .stderr()
                    .contains("the tier held no page and its stream drained");
            if ended.is_none() {
                return Err("bind: node 1 did not end after disconnect".into());
            }
            let unchanged = std::fs::read(&target)? == before;
            let ok = refused && drained && unchanged;
            println!(
                "{} bind: symlink refused {refused}, disconnected server drained {drained}, \
                 target unchanged {unchanged}",
                if ok { "ok" } else { "FAIL" }
            );
            Ok(ok)
        })();
        let mut errors = Vec::new();
        for path in [linked.then_some(alias.as_path()), Some(target.as_path())]
            .into_iter()
            .flatten()
        {
            if let Err(e) = std::fs::remove_file(path) {
                errors.push(format!("remove {}: {e}", path.display()));
            }
        }
        if errors.is_empty() {
            r
        } else {
            if let Err(e) = r {
                errors.insert(0, format!("bind: {e}"));
            }
            Err(errors.join("; ").into())
        }
    }

    /// The open clause on other bytes: a copy of `file` under
    /// `$BLOOMERY_DATA` whose one tier segment's first byte is flipped, its
    /// headers `file`'s, served by a second node 1; the plan's tier opened
    /// on it loads, is refused naming the segment's other bytes, and leaves
    /// that node 1 answering the next connection.
    fn other_bytes_open(c: &Common, plan: &Plan<'_>, file: &Split) -> Result<bool, GateError> {
        let open = tier_open(plan, file)?;
        let hashed = open.rows.iter().try_fold(0u64, |sum, r| {
            let held = match &r.experts {
                Some(ids) => u64::try_from(ids.len())? * (r.file_bytes / plan.model.experts),
                None => r.file_bytes,
            };
            Ok::<_, GateError>(sum + held)
        })?;
        println!(
            "open: the tier's {} rows hold {hashed} file bytes, which each node hashes",
            open.rows.len()
        );
        let size = |s: usize| {
            file.shard_path(s)
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(u64::MAX, |m| m.len())
        };
        let (row, first) = open
            .rows
            .iter()
            .filter_map(|r| Some((r, *r.experts.as_ref()?.first()?)))
            .min_by_key(|(r, _)| size(r.shard))
            .ok_or("the tier card holds no routed segment")?;
        let (s, info) = file
            .find(&row.name)
            .ok_or("the tier's tensor is not in the file")?;
        let g = file.shard(s).ok_or("the tier's shard is not in the file")?;
        let per = info.nbytes / plan.model.experts;
        let at = g.data_base() + info.offset + u64::from(first) * per;
        let dir = data_dir().join(format!("{NAME}-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let made = (|| -> Result<PathBuf, GateError> {
            let mut paths = Vec::new();
            for i in 0..file.shard_count() {
                let src = file.shard_path(i).ok_or("a shard with no path")?;
                let dst = dir.join(src.file_name().ok_or("a shard path with no name")?);
                if i == s {
                    std::fs::copy(src, &dst)?;
                    let mut f = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(&dst)?;
                    let mut b = [0u8; 1];
                    f.seek(SeekFrom::Start(at))?;
                    f.read_exact(&mut b)?;
                    f.seek(SeekFrom::Start(at))?;
                    f.write_all(&[!b[0]])?;
                } else {
                    std::os::unix::fs::symlink(std::fs::canonicalize(src)?, &dst)?;
                }
                paths.push(dst);
            }
            println!(
                "open: {} expert {first}: byte {at} of shard {s} flipped in a copy of its {} B \
                 under {}",
                row.name,
                size(s),
                dir.display()
            );
            paths
                .into_iter()
                .next()
                .ok_or_else(|| "a file of no shard".into())
        })();
        let mut goes_on = false;
        let r = made.and_then(|copy| {
            let (_n1, addr) = node1(Some(&copy), c.node_host.then_some(GATE_HOST_ROOM))?;
            let whole = family_open(c, plan, open.clone(), addr)?;
            let r = TierNode::open(addr, &whole).map(drop);
            // A node 1 that ended with the refused open answers no census.
            let next = TierNode::census_of(addr).map(drop);
            println!("open: node 1 on the copy answered the connection after it with {next:?}");
            goes_on = next.is_ok();
            Ok(r)
        });
        let r = remove_open_copy(&dir, r)?;
        let ok = goes_on
            && matches!(&r, Err(e) if e.to_string().contains("hold other bytes")
                && e.to_string().contains(&row.name));
        println!(
            "{} open: node 1 on the copy answered the plan's tier with {r:?}",
            if ok { "ok" } else { "FAIL" }
        );
        Ok(ok)
    }

    /// Remove the copy and keep both failures when the open and cleanup fail.
    fn remove_open_copy(
        dir: &Path,
        r: Result<Result<(), bloomery_gpu::GpuError>, GateError>,
    ) -> Result<Result<(), bloomery_gpu::GpuError>, GateError> {
        if let Err(e) = std::fs::remove_dir_all(dir) {
            let open = match &r {
                Err(e) => Some(e.to_string()),
                Ok(open) => open.as_ref().err().map(ToString::to_string),
            };
            let cleanup = format!("remove {}: {e}", dir.display());
            return Err(match open {
                Some(open) => format!("open: {open}; {cleanup}"),
                None => cleanup,
            }
            .into());
        }
        r
    }

    /// The address `BLOOMERY_TIER_NODES` names, the one a child reads.
    fn lever_addr() -> Result<SocketAddr, GateError> {
        match bloomery_levers::tier_nodes()?[..] {
            [a] => Ok(a),
            ref a => Err(format!("{TIER_NODES} names {} addresses, the gate one", a.len()).into()),
        }
    }

    /// The plan a history load runs: the tier on the node at `addr`, or a card
    /// of this process.
    fn history_plan<'a>(
        c: &'a Common,
        machine: &'a mut Option<Machine>,
        addr: Option<SocketAddr>,
        gib: u64,
    ) -> Result<Plan<'a>, GateError> {
        if let Some(addr) = addr {
            return child_plan(c, machine, addr, gib);
        }
        let own = bloomery_gpu::census()?;
        let card = own.first().ok_or("no local tier card")?;
        let m = machine.insert(c.machine(spec_of_device(card))?);
        plan_under(c, m, gib)?.map_err(|why| format!("under {gib} GiB: {why}").into())
    }

    /// Save the local or remote history, check its structure, and optionally
    /// kill the loopback server for the lost-node clause.
    fn run_history(
        c: &Common,
        gib: u64,
        out: &Path,
        server: Option<u32>,
    ) -> Result<bool, GateError> {
        let nodes = bloomery_levers::tier_nodes()?;
        let addr = match nodes.as_slice() {
            [] => None,
            [addr] => Some(*addr),
            _ => return Err("the history needs exactly one tier".into()),
        };
        let mut machine = None;
        let plan = history_plan(c, &mut machine, addr, gib)?;
        let capacity = if c.node_host {
            let resident = c.inputs.plan_with(
                plan.machine,
                plan_shape()?,
                &PlanLevers {
                    card_budget_bytes: Some(gib << 30).into(),
                    ..PlanLevers::default()
                },
                Experts::Card,
            )?;
            let tier = &plan.cards[1];
            let before = &resident.cards[1];
            let ok = tier.experts > before.experts && tier.expert_bytes == 0;
            println!(
                "capacity: the node owns {} experts against the resident tier's {}, with {} B \
                 charged as resident tier weights: {}",
                tier.experts,
                before.experts,
                tier.expert_bytes,
                verdict(ok)
            );
            ok
        } else {
            true
        };
        let layers = tier_layers(&plan);
        let mut s = c.open(&plan)?;
        let on = s
            .model()
            .body(NAME)?
            .hybrid()
            .tiers()
            .first()
            .and_then(TierCard::node);
        let mut ok = capacity && on == addr;
        println!(
            "node 0: the tier is served by the node at {on:?}: {}",
            verdict(ok)
        );
        let run = q38_history::history(&mut s, &c.ids, |_| Ok(()))?;
        write_run(&run, out)?;
        ok &= tier_structure(&mut s, &layers)?;
        if addr.is_some() {
            ok &= node_prompt(&mut s, &c.ids[..PROMPT])?;
        }
        if let Some(server) = server {
            ok &= lost_node1(
                s.model_mut(),
                &c.ids,
                addr.ok_or("no server address")?,
                server,
            )?;
        }
        Ok(ok)
    }

    /// From a clear, `ids` as one prompt call (a tier load runs every prompt as
    /// a ubatch through the host tier's batch port, which routes nothing to a
    /// tier on a node: the batch's host serves its experts): the call ends,
    /// its last logits row is finite and its argmax is an id of the row.
    fn node_prompt(s: &mut Session<Body38>, ids: &[u32]) -> Result<bool, GateError> {
        s.clear()?;
        let Out::Logits { argmax, row } = s.prompt(ids, Want::Logits)? else {
            return Err("a prompt call asked for its logits gave the argmax alone".into());
        };
        let ok = row.iter().all(|v| v.is_finite()) && (argmax as usize) < row.len();
        println!(
            "node 0: a prompt call of {} ids, the batch's host serving the node's experts, read \
             argmax {argmax} over {} logits, finite and in range: {}",
            ids.len(),
            row.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// Node 1 killed: the next step fails naming the node and the lost card
    /// within the bound, the poison is a lost card, the next step and a
    /// reset are refused.
    fn lost_node1(
        m: &mut Qwen38Model,
        ids: &[u32],
        addr: SocketAddr,
        server: u32,
    ) -> Result<bool, GateError> {
        m.reset()?;
        m.step(&ids[..4])?;
        let s = Command::new("kill")
            .args(["-KILL", &server.to_string()])
            .status()?;
        println!("lost node 1: kill -KILL {server}: {s}");
        let t0 = Instant::now();
        let r = m.step(&[ids[4]]);
        let secs = t0.elapsed().as_secs_f64();
        let node = addr.to_string();
        let mut ok = match &r {
            Err(e)
                if e.to_string().contains("the card is lost")
                    && e.to_string().contains(&node)
                    && secs < LOST_BOUND_S =>
            {
                println!("ok lost node 1: the step fails in {secs:.1} s naming the lost node: {e}");
                true
            }
            other => {
                println!(
                    "FAIL lost node 1: after {secs:.1} s the step gave {other:?}, want the lost \
                     card at {node}"
                );
                false
            }
        };
        let kind = m.body(NAME)?.hybrid().last_poison().map(|p| p.mark().kind);
        if kind != Some(PoisonKind::CardLost) {
            println!("FAIL lost node 1: the host tier's poison is {kind:?}, want CardLost");
            ok = false;
        }
        match m.step(&[ids[4]]) {
            Err(e) => println!("ok lost node 1: the next step is refused: {e}"),
            Ok(_) => {
                println!("FAIL lost node 1: the next step ran");
                ok = false;
            }
        }
        match m.reset() {
            Err(e) if e.to_string().contains("the card is lost") => {
                println!("ok lost node 1: a reset is refused by the lost card's poison: {e}");
            }
            other => {
                println!("FAIL lost node 1: a reset gave {other:?}, want the lost card's refusal");
                ok = false;
            }
        }
        Ok(ok)
    }

    /// `--hold0`: node 0, its step chain captured, waits for a line on
    /// stdin and runs one more step, whose first enqueue frame the relay
    /// holds when node 0 is reached through it; this process is killed or
    /// stopped inside it. It keeps its load after the step until the gate
    /// kills it.
    fn run_hold0(c: &Common, gib: u64) -> Result<(), GateError> {
        let addr = lever_addr()?;
        let mut machine = None;
        let plan = child_plan(c, &mut machine, addr, gib)?;
        let mut s = c.open(&plan)?;
        let m = s.model_mut();
        m.reset()?;
        // The stage's step chain is captured and replayed; the node tier's
        // passes are fed, and each sends node 1 its layers' enqueue frames
        // and ends with an end frame, so the held step's first enqueue opens
        // a pass.
        for &id in &c.ids[..3] {
            m.step(&[id])?;
        }
        println!("{ARMED}");
        std::io::stdin().read_line(&mut String::new())?;
        let r = m.step(&[c.ids[3]]);
        println!("{HELD}{r:?}");
        std::io::stdin().read_line(&mut String::new())?;
        Err("the held step returned: a node 0 the gate stops ends by its kill".into())
    }

    /// The tier's progress and the layers asked of it, as node 1 names them
    /// in its loss: "the tier past P of the A layers asked of it".
    fn progress(err: &str) -> Option<(u64, u64)> {
        let at = err.find("the tier past ")? + "the tier past ".len();
        let mut words = err[at..].split_whitespace();
        let past = words.next()?.parse().ok()?;
        let asked = words.nth(2)?.parse().ok()?;
        Some((past, asked))
    }

    /// The layers of the pass node 0 had not ended, as node 1 names them in
    /// its loss: "N of them in a pass node 0 has not ended"; `None` when it
    /// names no such pass.
    fn open_pass(err: &str) -> Option<u64> {
        let at = err.find(" of them in a pass node 0 has not ended")?;
        err[..at].split_whitespace().next_back()?.parse().ok()
    }

    /// What node 1 names as its loss when node 0 opened a pass and sent
    /// neither a layer nor the pass's end past the go deadline and its grace.
    const PASS_NOT_ENDED: &str = "node 0 sent no layer or end of the pass";

    /// The frame the relay holds once armed: the first a step sends node 1,
    /// the first of its pass's listed layers, the rest queued behind it.
    const HELD_FRAME: Tag = Tag::Enqueue;

    /// A relay between node 0 and node 1 that holds node 0's next
    /// [`HELD_FRAME`] once armed: node 0's stage runs its step to the first
    /// wait the tier or its own host leg must answer, and node 1 takes the
    /// step's first layer only when the gate forwards the frame. Each
    /// connection node 0 opens gets its own connection to node 1; node 1's
    /// bytes pass unread.
    struct Relay {
        addr: SocketAddr,
        armed: Arc<AtomicBool>,
        held: Receiver<()>,
        release: Sender<bool>,
    }

    impl Relay {
        fn start(to: SocketAddr) -> Result<Relay, GateError> {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let addr = listener.local_addr()?;
            let armed = Arc::new(AtomicBool::new(false));
            let (held_tx, held) = mpsc::channel();
            let (release, release_rx) = mpsc::channel();
            let release_rx = Arc::new(Mutex::new(release_rx));
            let flag = Arc::clone(&armed);
            std::thread::spawn(move || {
                for down in listener.incoming() {
                    let (Ok(down), Ok(up)) = (down, TcpStream::connect(to)) else {
                        return;
                    };
                    let (Ok(mut from), Ok(mut back)) = (up.try_clone(), down.try_clone()) else {
                        return;
                    };
                    std::thread::spawn(move || {
                        drop(std::io::copy(&mut from, &mut back));
                        drop(back.shutdown(Shutdown::Both));
                    });
                    let (flag, held, release) =
                        (Arc::clone(&flag), held_tx.clone(), Arc::clone(&release_rx));
                    std::thread::spawn(move || relay_up(down, up, &flag, &held, &release));
                }
            });
            Ok(Relay {
                addr,
                armed,
                held,
                release,
            })
        }
    }

    /// Node 0's frames to node 1, in order; the first [`HELD_FRAME`] after
    /// the relay is armed is held until the gate releases it, and node 1's
    /// side is closed after it when the release says so (node 0 killed).
    fn relay_up(
        mut down: TcpStream,
        mut up: TcpStream,
        armed: &AtomicBool,
        held: &Sender<()>,
        release: &Mutex<Receiver<bool>>,
    ) {
        loop {
            let Ok(frame) = node_frame(&mut down) else {
                drop(up.shutdown(Shutdown::Write));
                return;
            };
            let len = u32::try_from(frame.len())
                .expect("node_frame bounds its length below u32::MAX")
                .to_le_bytes();
            let mut close = false;
            if frame.first().copied() == Some(HELD_FRAME as u8)
                && armed.swap(false, Ordering::SeqCst)
            {
                if held.send(()).is_err() {
                    return;
                }
                close = release
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .recv()
                    .unwrap_or(true);
            }
            if up
                .write_all(&len)
                .and_then(|()| up.write_all(&frame))
                .is_err()
            {
                return;
            }
            if close {
                drop(up.shutdown(Shutdown::Write));
                return;
            }
        }
    }

    /// Node 0 asks a step of node 1 through the relay, which holds the
    /// step's first enqueue frame; node 0 is then ended by `sig` and the
    /// frame forwarded, opening a pass node 0 does not end: node 1 exits
    /// within the bound, naming the loss and that pass, its go words released
    /// and its stream drained.
    fn lost_node0(gib: u64, sig: &str, what: &str, host: bool) -> Result<bool, GateError> {
        let (mut n1, addr) = node1(None, host.then_some(GATE_HOST_ROOM))?;
        let relay = Relay::start(addr)?;
        let mut n0 = node0(&["--hold0".to_string(), gib.to_string()], relay.addr, host)?;
        n0.wait_line(ARMED, Duration::from_secs(600))?;
        relay.armed.store(true, Ordering::SeqCst);
        n0.say("step\n")?;
        relay
            .held
            .recv_timeout(Duration::from_secs(120))
            .map_err(|e| {
                format!("lost node 0 ({what}): node 0 sent no {HELD_FRAME:?} frame: {e}")
            })?;
        std::thread::sleep(HOLD);
        n0.signal(sig)?;
        relay
            .release
            .send(sig == "-KILL")
            .map_err(|e| format!("lost node 0 ({what}): the relay ended: {e}"))?;
        let t0 = Instant::now();
        let status = n1.wait_within(Duration::from_secs_f64(LOST_BOUND_S))?;
        let secs = t0.elapsed().as_secs_f64();
        let mut cont = true;
        if sig != "-KILL" {
            n0.signal("-CONT")?;
            let held = n0
                .wait_line(HELD, Duration::from_secs(120))
                .unwrap_or_else(|e| e.to_string());
            cont = held.contains("Err(")
                && held.contains("released the tier's words")
                && held.contains("the card is lost");
            println!(
                "{} lost node 0 ({what}): continued, node 0's held step gave {held}",
                if cont { "ok" } else { "FAIL" }
            );
            n0.signal("-KILL")?;
        }
        n0.wait_within(Duration::from_secs(60))?;
        let err = n1.stderr();
        let named = err.contains("node 0 at") && err.contains("is lost");
        let (past, asked) = progress(&err).unwrap_or((0, 0));
        let pass = open_pass(&err).unwrap_or(0);
        let mid = pass > 0;
        println!(
            "precondition: node 1 was past {past} of the {asked} layers node 0 asked of it, {pass} \
             of them in a pass node 0 had not ended, when node 0 was {what}: {}",
            verdict(mid)
        );
        let released = err.contains("the tier released its words and its stream drained");
        let ok = status.is_some_and(|s| !s.success()) && named && released && mid;
        println!(
            "{} lost node 0 ({what}): node 1 ended {status:?} {secs:.1} s after, the loss named \
             {named}, its words released and its stream drained {released}",
            if ok { "ok" } else { "FAIL" }
        );
        Ok(ok && cont)
    }

    /// Node 1 stopped before node 0 asks a step of it: node 0's step fails
    /// at its wait for the tier, which signalled nothing more for the layer
    /// sent it, naming the node and the lost card, node 0 keeping its failed
    /// load. Node 1 is then continued: it takes the step's enqueue frames,
    /// whose pass node 0 never ends, and exits within the bound naming the
    /// loss as that pass not ended, its words released and its stream
    /// drained.
    fn stopped_node1(gib: u64, host: bool) -> Result<bool, GateError> {
        let (mut n1, addr) = node1(None, host.then_some(GATE_HOST_ROOM))?;
        let mut n0 = node0(&["--hold0".to_string(), gib.to_string()], addr, host)?;
        n0.wait_line(ARMED, Duration::from_secs(600))?;
        n1.signal("-STOP")?;
        n0.say("step\n")?;
        let t0 = Instant::now();
        let held = n0
            .wait_line(HELD, Duration::from_secs_f64(LOST_BOUND_S))
            .unwrap_or_else(|e| e.to_string());
        let secs = t0.elapsed().as_secs_f64();
        let failed = held.contains("Err(")
            && held.contains("signalled nothing more")
            && held.contains("the card is lost")
            && held.contains(&addr.to_string());
        println!(
            "{} stopped node 1: node 0's step gave, in {secs:.1} s: {held}",
            if failed { "ok" } else { "FAIL" }
        );
        n1.signal("-CONT")?;
        let t0 = Instant::now();
        let status = n1.wait_within(Duration::from_secs_f64(LOST_BOUND_S))?;
        let secs = t0.elapsed().as_secs_f64();
        let err = n1.stderr();
        let named = err.contains("node 0 at") && err.contains("is lost");
        let pass = err.contains(PASS_NOT_ENDED) && open_pass(&err).is_some_and(|n| n > 0);
        let released = err.contains("the tier released its words and its stream drained");
        let ended = status.is_some_and(|s| !s.success()) && named && pass && released;
        println!(
            "{} stopped node 1: continued with node 0's failed load held, node 1 ended {status:?} \
             {secs:.1} s after, the loss named {named}, as the pass node 0 did not end {pass}, its \
             words released and its stream drained {released}",
            if ended { "ok" } else { "FAIL" }
        );
        n0.signal("-KILL")?;
        n0.wait_within(Duration::from_secs(60))?;
        Ok(failed && ended)
    }

    /// Remove a saved run; an early node failure may have written none.
    fn remove_run(path: &Path) -> std::io::Result<()> {
        match std::fs::remove_file(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            r => r,
        }
    }

    /// Node 1 with no model file: a [`node1`] whose command names none and
    /// whose environment holds no `$BLOOMERY_REF_MODEL`.
    fn fileless_node1(c: &Common) -> Result<(Proc, SocketAddr), GateError> {
        let mut cmd = node1_command(None, c.node_host.then_some(GATE_HOST_ROOM))?;
        cmd.env_remove(gguf::v41::REF_ENV);
        tier_server(cmd, "node 1 (no file)")
    }

    /// The fed bits clause (module header): node 0's history over the tier of
    /// a node with no model file, against `want`, the one-process history;
    /// under `--host`, the paged tier's refusal by name.
    fn fed_history(c: &Common, gib: u64, want: &Run) -> Result<bool, GateError> {
        let (mut n1, addr) = fileless_node1(c)?;
        let out = std::env::temp_dir().join(format!("{NAME}-{}-fed.run", std::process::id()));
        let args = [
            "--history".to_string(),
            gib.to_string(),
            out.display().to_string(),
        ];
        let mut n0 = node0(&args, addr, c.node_host)?;
        let status = n0
            .wait_within(Duration::from_secs(1800))?
            .ok_or("node 0 over the fed node did not end within 1800 s")?;
        if c.node_host {
            let refused = !status.success() && n0.stderr().contains("a paged tier reads");
            println!(
                "fed: node 0's paged tier on a node with no file ended {status}, refused by name: {}",
                verdict(refused)
            );
            drop(n1.kill());
            return Ok(refused);
        }
        let fed = n1.wait_line("fed open: ", Duration::from_secs(5)).is_ok();
        println!(
            "fed: node 1 printed its fed open: {}; node 0 ended {status}",
            verdict(fed)
        );
        let mut ok = fed && status.success();
        if !status.success() {
            println!("node 0 stderr: {}", n0.stderr());
        }
        match read_run(&out) {
            Ok(got) => ok &= same("node 0 and the fed node 1", want, &got),
            Err(e) => {
                println!("FAIL node 0 and the fed node 1: no run read back: {e}");
                ok = false;
            }
        }
        remove_run(&out).map_err(|e| format!("remove {}: {e}", out.display()))?;
        let ended = n1.wait_within(Duration::from_secs_f64(LOST_BOUND_S))?;
        let clean = ended.is_some_and(|s| s.success());
        println!(
            "fed: node 1 ended {ended:?} once node 0 closed the load: {}",
            verdict(clean)
        );
        Ok(ok && clean)
    }

    /// The fed loss clause (module header): node 1 killed while node 0 feeds
    /// it, then node 0 killed there.
    fn fed_lost(c: &Common, gib: u64) -> Result<bool, GateError> {
        if c.node_host {
            println!("fed loss: a paged tier is not fed (the fed bits clause holds its refusal)");
            return Ok(true);
        }
        let out = std::env::temp_dir().join(format!("{NAME}-{}-fedlost.run", std::process::id()));
        let args = [
            "--history".to_string(),
            gib.to_string(),
            out.display().to_string(),
        ];
        let bound = Duration::from_secs_f64(LOST_BOUND_S);

        let (mut n1, addr) = fileless_node1(c)?;
        let mut n0 = node0(&args, addr, c.node_host)?;
        n1.wait_line("fed open: ", Duration::from_secs(600))?;
        n1.kill()?;
        let status = n0.wait_within(bound + Duration::from_secs(60))?;
        let err = n0.stderr();
        let node1_lost = status.is_some_and(|s| !s.success()) && err.contains("the load request");
        println!(
            "fed loss: node 1 killed mid-feed, node 0 ended {status:?} naming the load request: {}",
            verdict(node1_lost)
        );
        if !node1_lost {
            println!("node 0 stderr: {err}");
        }

        let (mut n1, addr) = fileless_node1(c)?;
        let mut n0 = node0(&args, addr, c.node_host)?;
        n1.wait_line("fed open: ", Duration::from_secs(600))?;
        n0.kill()?;
        let status = n1.wait_within(bound)?;
        let err = n1.stderr();
        let node0_lost =
            status.is_some_and(|s| !s.success()) && err.contains("while it fed the tier's rows");
        println!(
            "fed loss: node 0 killed mid-feed, node 1 ended {status:?} within {LOST_BOUND_S} s \
             naming the feed: {}",
            verdict(node0_lost)
        );
        if !node0_lost {
            println!("node 1 stderr: {err}");
        }
        drop(remove_run(&out));
        Ok(node1_lost && node0_lost)
    }

    /// The residency the lend clause's loads run under: no pinned seed expert,
    /// one spare slot a layer.
    const LEND_RESIDENCY: Residency = Residency::mid(0, 1);

    /// The reseed orders of the lend clause, per layer of the machine, each
    /// naming every id: `seed` the card set as the load seeded it, then the
    /// other ids ascending; `lent` the same with the layer's first tier expert
    /// in the place of the seed's last card expert (the one it ranks after),
    /// for a layer with a tier expert and two or more card slots, else the
    /// seed.
    struct LendOrders {
        seed: Vec<Vec<u32>>,
        lent: Vec<Vec<u32>>,
        /// The layers whose `lent` order names a tier expert.
        layers: Vec<usize>,
    }

    fn lend_orders(s: &Session<Body38>) -> Result<LendOrders, GateError> {
        let m = s.model();
        let hybrid = m.body(NAME)?.hybrid();
        let slots = hybrid.slots();
        let machine = hybrid.swap().ok_or("the load runs no residency machine")?;
        let n = u32::try_from(slots.n_expert())?;
        let mut out = LendOrders {
            seed: Vec::new(),
            lent: Vec::new(),
            layers: Vec::new(),
        };
        for l in slots.layers() {
            let card = machine.seed(l)?;
            let mut seed = card.clone();
            seed.extend((0..n).filter(|id| !card.contains(id)));
            let tier = (0..n).find(|&id| matches!(slots.slot(l, id), Some(Slot::Tier { .. })));
            let lent = match (tier, card.split_last()) {
                (Some(t), Some((&last, head))) if !head.is_empty() => {
                    out.layers.push(l);
                    let mut v = head.to_vec();
                    v.extend([t, last]);
                    let named = v.clone();
                    v.extend((0..n).filter(|id| !named.contains(id)));
                    v
                }
                _ => seed.clone(),
            };
            out.seed.push(seed);
            out.lent.push(lent);
        }
        Ok(out)
    }

    /// The experts lent to the stage card in each of `layers`, from the map.
    fn lent_in(s: &Session<Body38>, layers: &[usize]) -> Result<Vec<usize>, GateError> {
        let slots = s.model().body(NAME)?.hybrid().slots();
        layers
            .iter()
            .map(|&l| slots.lent_in(l).map_err(GateError::from))
            .collect()
    }

    /// The map and the cards agree on where the tier's experts run: the card
    /// copy of each tier's places is the map's view, and the tier's set is the
    /// homes the map holds. Printed as `what`.
    fn lend_tables(s: &Session<Body38>, what: &str) -> Result<bool, GateError> {
        let m = s.model();
        let hybrid = m.body(NAME)?.hybrid();
        let slots = hybrid.slots();
        let checked = slots.check_tier_copies(m.gpu().stream());
        let tier = hybrid.tiers().first().ok_or("the load holds no tier")?;
        let homes = TierSet::of_map(slots, 0)? == *tier.set();
        let ok = checked.as_ref().is_ok_and(|&n| n > 0) && homes;
        match &checked {
            Ok(n) => println!(
                "lend {what}: the card's copy of the tier's places is the map's view over {n} \
                 tier cards, the tier's set the map's homes {homes}: {}",
                verdict(ok)
            ),
            Err(e) => println!("FAIL lend {what}: {e}"),
        }
        Ok(ok)
    }

    /// The experts lent to the stage card in every layer of the map.
    fn lent_total(s: &Session<Body38>) -> Result<usize, GateError> {
        let slots = s.model().body(NAME)?.hybrid().slots();
        let mut total = 0;
        for l in slots.layers() {
            total += slots.lent_in(l)?;
        }
        Ok(total)
    }

    /// What the machine's read-ahead hints and promotions stood at: its lane
    /// counters and the bytes it moved to the stage card.
    struct Hints {
        lane: LaneStats,
        moved: u64,
    }

    /// The bound on the wait for the machine's hint threads to finish what
    /// they were handed.
    const HINT_BOUND: Duration = Duration::from_secs(10);

    /// The machine's [`Hints`] once its hint threads have finished every hint
    /// handed to them (each done or failed), or after [`HINT_BOUND`].
    fn hints_of(s: &Session<Body38>) -> Result<Hints, GateError> {
        let machine = s
            .model()
            .body(NAME)?
            .hybrid()
            .swap()
            .ok_or("the load runs no residency machine")?;
        let t0 = Instant::now();
        loop {
            let lane = machine.lane_stats();
            if lane.advised + lane.advise_failed >= lane.advise_sent || t0.elapsed() > HINT_BOUND {
                return Ok(Hints {
                    lane,
                    moved: machine.moved_bytes().0,
                });
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The hint line of the lend clause (module doc): the machine's hints
    /// since `base`. `lent` is the experts the map names lent, which the
    /// machine issued one admit each for: exactly that many were hinted, and
    /// their bytes are the bytes it moved to the card to within the pages the
    /// runs round out to; `None` (a history) is at least one hint, a load that
    /// lends nothing exactly none. Every hint done, none failed.
    fn lend_hints(
        s: &Session<Body38>,
        arm: LendArm,
        what: &str,
        base: &Hints,
        lent: Option<usize>,
    ) -> Result<bool, GateError> {
        // The most pages a run rounds out to over the 3 runs of an expert.
        const PAGE_SLACK: u64 = 3 * 2 * 4096;
        let now = hints_of(s)?;
        let sent = now.lane.advise_sent - base.lane.advise_sent;
        let done = now.lane.advised - base.lane.advised;
        let failed = now.lane.advise_failed - base.lane.advise_failed;
        let bytes = now.lane.advised_bytes - base.lane.advised_bytes;
        let moved = now.moved - base.moved;
        let count = match (arm, lent) {
            (LendArm::Base, _) => sent == 0,
            (_, Some(n)) => sent == n as u64,
            (_, None) => sent > 0,
        };
        let covered = match (arm, lent) {
            (LendArm::Base, _) | (_, None) => true,
            (_, Some(n)) => bytes >= moved && bytes - moved <= n as u64 * PAGE_SLACK && moved > 0,
        };
        let ok = count && covered && failed == 0 && done == sent;
        println!(
            "lend {} {what}: the machine hinted {sent} lent experts ({bytes} B; it moved {moved} B \
             to the card), {done} done, {failed} failed, the map names {lent:?}: {}",
            arm.word(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// What a history's steps and verify windows routed, as the lend clause's
    /// exactness line reads it ([`Recorder`]).
    #[derive(Debug, Default, PartialEq)]
    struct Routed {
        windows: Vec<RoutedWindow>,
    }

    /// One step or verify window: the rows the run held after it, and the
    /// experts the rule counted over it. The rule counts the rows a window
    /// keeps, so a window's other rows route experts that are not here.
    #[derive(Debug, PartialEq)]
    struct RoutedWindow {
        rows: usize,
        picks: Vec<Pick>,
    }

    /// An expert the rule counted over a window, with whether the host
    /// computed it, and whether it was lent to the card, before the window
    /// and after it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Pick {
        layer: usize,
        id: u32,
        host: [bool; 2],
        lent: [bool; 2],
    }

    /// The map's states a [`Recorder`] compares across a window, `layer
    /// index * experts + id`.
    struct Seen {
        usage: Vec<u64>,
        host: Vec<bool>,
        lent: Vec<bool>,
    }

    impl Seen {
        fn of(s: &Session<Body38>) -> Result<Seen, GateError> {
            let hybrid = s.model().body(NAME)?.hybrid();
            let slots = hybrid.slots();
            let usage = hybrid
                .swap()
                .ok_or("the load runs no residency machine")?
                .rule()
                .usage()
                .to_vec();
            let n = u32::try_from(slots.n_expert())?;
            if usage.len() != slots.layers().len() * slots.n_expert() {
                return Err("the rule's layers are not the map's".into());
            }
            let (mut host, mut lent) = (Vec::new(), Vec::new());
            for l in slots.layers() {
                for id in 0..n {
                    host.push(matches!(slots.slot(l, id), Some(Slot::Host)));
                    lent.push(slots.is_lent(l, id));
                }
            }
            Ok(Seen { usage, host, lent })
        }
    }

    /// A [`Routed`] built over a history: [`Recorder::new`] right after the
    /// history's clear, [`Recorder::note`] after each step and window.
    struct Recorder {
        routed: Routed,
        seen: Seen,
    }

    impl Recorder {
        fn new(s: &Session<Body38>) -> Result<Recorder, GateError> {
            Ok(Recorder {
                routed: Routed::default(),
                seen: Seen::of(s)?,
            })
        }

        fn note(&mut self, s: &Session<Body38>, rows: usize) -> Result<(), GateError> {
            let now = Seen::of(s)?;
            let slots = s.model().body(NAME)?.hybrid().slots();
            let n = slots.n_expert();
            let mut picks = Vec::new();
            for (i, layer) in slots.layers().enumerate() {
                for id in 0..n {
                    let k = i * n + id;
                    if now.usage[k] != self.seen.usage[k] {
                        picks.push(Pick {
                            layer,
                            id: u32::try_from(id)?,
                            host: [self.seen.host[k], now.host[k]],
                            lent: [self.seen.lent[k], now.lent[k]],
                        });
                    }
                }
            }
            self.routed.windows.push(RoutedWindow { rows, picks });
            self.seen = now;
            Ok(())
        }
    }

    /// Where a lend load's [`Routed`] is written.
    fn routed_of(out: &Path) -> PathBuf {
        let mut name = out.as_os_str().to_owned();
        name.push(".routed");
        PathBuf::from(name)
    }

    /// `routed` written to `path` for the gate to read back
    /// ([`read_routed`]): per window its rows, then each pick as its layer,
    /// its id and its four flags.
    fn write_routed(routed: &Routed, path: &Path) -> Result<(), GateError> {
        let mut o = Payload::default();
        o.len(routed.windows.len());
        for w in &routed.windows {
            o.len(w.rows);
            let mut words = Vec::with_capacity(3 * w.picks.len());
            for p in &w.picks {
                let flags = [p.host[0], p.host[1], p.lent[0], p.lent[1]]
                    .iter()
                    .enumerate()
                    .fold(0u32, |f, (bit, &on)| f | (u32::from(on) << bit));
                words.extend([u32::try_from(p.layer)?, p.id, flags]);
            }
            o.u32s(&words);
        }
        std::fs::write(path, o.done()).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The routing [`write_routed`] wrote to `path`; a file of another form
    /// is refused by name.
    fn read_routed(path: &Path) -> Result<Routed, GateError> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut i = In::new(&b);
        let routed = (|| {
            let n = i.len("windows")?;
            let windows = (0..n)
                .map(|_| {
                    let rows = i.len("a window's rows")?;
                    let words = i.u32s("a window's picks")?;
                    if words.len() % 3 != 0 {
                        return Err(format!("a window's picks are {} words", words.len()));
                    }
                    let picks = words
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|w| -> Result<Pick, String> {
                            let bit = |b: u32| (w[2] >> b) & 1 != 0;
                            Ok(Pick {
                                layer: usize::try_from(w[0])
                                    .map_err(|_| format!("a layer {}", w[0]))?,
                                id: w[1],
                                host: [bit(0), bit(1)],
                                lent: [bit(2), bit(3)],
                            })
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    Ok(RoutedWindow { rows, picks })
                })
                .collect::<Result<Vec<_>, String>>()?;
            i.end()?;
            Ok::<_, String>(Routed { windows })
        })();
        routed.map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// Where two histories' routing first may part, and whether it ran a
    /// lent expert before.
    #[derive(Debug, PartialEq)]
    struct Parting {
        /// The rows before the first step or verify window that may route an
        /// expert the host computes in one history and not in the other, or
        /// one that moved between the host and the card during it; all the
        /// rows when no step does.
        row: usize,
        /// The steps before it that routed an expert lent to the card over the
        /// whole step, in the first history.
        lent_steps: usize,
    }

    /// Whether the routing of one step of `on` and of `off` may part: an
    /// expert counted by one and not the other, or one the host computes
    /// before or after the step in one and not in the other, or one that
    /// moved between the host and the card over it.
    fn parts(on: &RoutedWindow, off: &RoutedWindow) -> bool {
        let sorted = |w: &RoutedWindow| {
            let mut v: Vec<Pick> = w.picks.clone();
            v.sort_by_key(|p| (p.layer, p.id));
            v
        };
        let (a, b) = (sorted(on), sorted(off));
        a.len() != b.len()
            || a.iter().zip(&b).any(|(p, q)| {
                (p.layer, p.id) != (q.layer, q.id) || p.host != q.host || p.host[0] != p.host[1]
            })
    }

    /// The [`Parting`] of `on`'s routing against `off`'s, refused by name when
    /// the two histories' steps and windows do not line up.
    fn split_of(on: &Routed, off: &Routed) -> Result<Parting, String> {
        let lined = on.windows.len() == off.windows.len()
            && on
                .windows
                .iter()
                .zip(&off.windows)
                .all(|(a, b)| a.rows == b.rows);
        if !lined {
            return Err("the two histories' steps and windows do not line up".into());
        }
        let (mut row, mut lent_steps) = (0, 0);
        for (a, b) in on.windows.iter().zip(&off.windows) {
            // A step adds one row; a verify window several, and the rule counts
            // only those it keeps.
            if a.rows != row + 1 || parts(a, b) {
                break;
            }
            lent_steps += usize::from(a.picks.iter().any(|p| p.lent == [true, true]));
            row = a.rows;
        }
        Ok(Parting { row, lent_steps })
    }

    /// The first row of logits that parts between `a` and `b` in a bit.
    fn first_row_apart(a: &Run, b: &Run) -> Option<usize> {
        a.logits.iter().zip(&b.logits).position(|(x, y)| {
            x.len() != y.len() || x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits())
        })
    }

    /// Whether the rows before `split` are bit for bit the same (`apart` the
    /// first row that is not) and a lent expert was routed over them.
    fn exact(split: &Parting, apart: Option<usize>) -> bool {
        split.lent_steps > 0 && apart.is_none_or(|a| a >= split.row)
    }

    /// The lend clause's exactness line (module doc): `on` against `off`,
    /// each with the routing it recorded.
    fn lend_exact(what: &str, on: (&Run, &Routed), off: (&Run, &Routed)) -> bool {
        let split = match split_of(on.1, off.1) {
            Ok(s) => s,
            Err(e) => {
                println!("FAIL {what}: {e}");
                return false;
            }
        };
        let apart = first_row_apart(on.0, off.0);
        let ok = exact(&split, apart);
        println!(
            "{} {what}: the {} rows before the first step that may route an expert the host \
             computes in one load and not in the other are bit for bit the lendless run's (first \
             row apart {apart:?}), {} of those steps routed a lent expert",
            if ok { "ok" } else { "FAIL" },
            split.row,
            split.lent_steps
        );
        ok
    }

    /// One load of the lend clause (`--lend <arm> <gib> <out>`, the module
    /// doc's Lend): the plan under `gib` GiB opened under [`LEND_RESIDENCY`],
    /// the machine lending by [`NODE_LEND`] (the base load has it `0`, the
    /// local and node loads `1`, the fresh load unset, the default; any other
    /// pairing is refused here). The base
    /// and the fresh load are reseeded to the seed alone and write their
    /// history to `out` and its routing ([`Routed`]) to `out`'s `.routed`; the
    /// fresh load's machine must have lent over it, and the places' copy is
    /// the map's view at its end. A load the clause lends to (`Local`, `Node`)
    /// is reseeded to the lent order, its lent experts counted, the places'
    /// copy held to the view, its history written to `out`; then reseeded back
    /// to the seed, no expert lent in any layer, the copy held again, its
    /// history written to `out`'s `.back`, the machine having lent again over
    /// it.
    fn lend_run(c: &Common, arm: LendArm, gib: u64, out: &Path) -> Result<bool, GateError> {
        let lends = arm != LendArm::Base;
        let asked = bloomery_levers::node_lend()?;
        if asked != arm.asks() {
            return Err(format!(
                "{NODE_LEND} is {asked:?} in the {} arm of the lend clause, which asks {:?}",
                arm.word(),
                arm.asks()
            )
            .into());
        }
        let addr = (arm == LendArm::Node).then(lever_addr).transpose()?;
        let mut machine = None;
        let plan = history_plan(c, &mut machine, addr, gib)?;
        let mut s = c.open_under(&plan, LEND_RESIDENCY)?;
        let orders = lend_orders(&s)?;
        fn refs(v: &[Vec<u32>]) -> Vec<&[u32]> {
            v.iter().map(Vec::as_slice).collect()
        }
        let mut ok = true;
        let reseed = |s: &mut Session<Body38>, v: &[Vec<u32>]| -> Result<(), GateError> {
            s.residency_reseed(&refs(v))?
                .ok_or("the load runs no residency machine")?;
            Ok(())
        };
        let lent_layers = &orders.layers;
        let hint0 = hints_of(&s)?;
        if matches!(arm, LendArm::Node | LendArm::Local) {
            let pre = !lent_layers.is_empty();
            println!(
                "lend {}: the lent order names a tier expert in {} layers of the seed: {}",
                arm.word(),
                lent_layers.len(),
                verdict(pre)
            );
            ok &= pre;
            reseed(&mut s, &orders.lent)?;
            let lent = lent_in(&s, lent_layers)?;
            let every = lent.iter().all(|&n| n == 1);
            let total = lent_total(&s)?;
            let only = total == lent_layers.len();
            println!(
                "lend {}: after the reseed {} experts are lent, one in each of the {} layers \
                 asked: {}",
                arm.word(),
                total,
                lent_layers.len(),
                verdict(every && only)
            );
            ok &= every && only;
            ok &= lend_tables(&s, &format!("{} after the reseed", arm.word()))?;
            ok &= lend_hints(&s, arm, "after the reseed", &hint0, Some(total))?;
        } else {
            reseed(&mut s, &orders.seed)?;
        }
        let run = if matches!(arm, LendArm::Base | LendArm::Fresh) {
            let rec = RefCell::new(None::<Recorder>);
            let run = q38_history::history_with(
                &mut s,
                &c.ids,
                |s| {
                    *rec.borrow_mut() = Some(Recorder::new(s)?);
                    Ok(())
                },
                |s, rows| {
                    rec.borrow_mut()
                        .as_mut()
                        .ok_or("the history ran a step before its clear")?
                        .note(s, rows)
                },
            )?;
            let rec = rec
                .into_inner()
                .ok_or("the history ended without its clear")?;
            write_routed(&rec.routed, &routed_of(out))?;
            run
        } else {
            q38_history::history(&mut s, &c.ids, |_| Ok(()))?
        };
        write_run(&run, out)?;
        if lends {
            ok &= lend_tables(&s, &format!("{} after the history", arm.word()))?;
        }
        ok &= lend_hints(&s, arm, "after the history", &hint0, (!lends).then_some(0))?;
        if arm == LendArm::Fresh {
            let n = lent_total(&s)?;
            println!(
                "lend fresh: the machine lent {n} experts over the history: {}",
                verdict(n > 0)
            );
            ok &= n > 0;
        }
        if !matches!(arm, LendArm::Node | LendArm::Local) {
            return Ok(ok);
        }
        reseed(&mut s, &orders.seed)?;
        let total = lent_total(&s)?;
        println!(
            "lend {}: after the reseed back {total} experts are lent: {}",
            arm.word(),
            verdict(total == 0)
        );
        ok &= total == 0;
        ok &= lend_tables(&s, &format!("{} after the reseed back", arm.word()))?;
        let hint1 = hints_of(&s)?;
        let again = q38_history::history(&mut s, &c.ids, |_| Ok(()))?;
        write_run(&again, &back_of(out))?;
        let n = lent_total(&s)?;
        println!(
            "lend {}: the machine lent {n} experts again over the second history: {}",
            arm.word(),
            verdict(n > 0)
        );
        ok &= n > 0;
        ok &= lend_tables(&s, &format!("{} after the second history", arm.word()))?;
        ok &= lend_hints(&s, arm, "after the second history", &hint1, None)?;
        Ok(ok)
    }

    /// Where a lend load's history after the reseed back is written.
    fn back_of(out: &Path) -> PathBuf {
        let mut name = out.as_os_str().to_owned();
        name.push(".back");
        PathBuf::from(name)
    }

    /// The top-1 logit's margin over the second in `row`.
    fn top_margin(row: &[f32]) -> Option<f32> {
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &x in row {
            if x > a {
                (a, b) = (x, a);
            } else if x > b {
                b = x;
            }
        }
        (b > f32::NEG_INFINITY).then_some(a - b)
    }

    /// `on` against `off`, runs of machines that move experts between the
    /// card and the host, whose sums run in another order: the greedy ids
    /// equal or first parted at `on`'s near tie (its top-1 margin there below
    /// [`GREEDY_MARGIN`]), every logits row before that within it.
    fn within_stream_rule(what: &str, on: &Run, off: &Run) -> bool {
        let parted = on.tokens.iter().zip(&off.tokens).position(|(a, b)| a != b);
        let upto = parted.unwrap_or(on.logits.len().min(off.logits.len()));
        let dmax = on
            .logits
            .iter()
            .zip(&off.logits)
            .take(upto)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0f32, f32::max);
        let margin = parted.and_then(|i| on.logits.get(i).and_then(|r| top_margin(r)));
        let ids = on.tokens.len() == off.tokens.len()
            && parted.is_none_or(|_| margin.is_some_and(|m| m < GREEDY_MARGIN));
        let ok = ids && dmax < GREEDY_MARGIN && on.stage_nodes == off.stage_nodes;
        println!(
            "{} {what}: {} tokens, ids parted at {parted:?} (margin {margin:?}), the largest \
             logit difference before it {dmax:.4}, stage graph nodes {:?} and {:?}",
            if ok { "ok" } else { "FAIL" },
            on.tokens.len(),
            on.stage_nodes,
            off.stage_nodes
        );
        ok
    }

    /// The lend clause (module doc): the base load, the fresh lending load, and
    /// the lending load with its tier a card of its process and the one with
    /// its tier on a fresh node 1, one child each, their runs held to each
    /// other.
    fn lend_clause(c: &Common, gib: u64) -> Result<bool, GateError> {
        const ARMS: [LendArm; 4] = [LendArm::Base, LendArm::Fresh, LendArm::Local, LendArm::Node];
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let path = |arm: LendArm| dir.join(format!("{NAME}-lend-{}-{pid}.run", arm.word()));
        let (mut n1, addr) = node1(None, c.node_host.then_some(GATE_HOST_ROOM))?;
        let mut pass = true;
        for arm in ARMS {
            let mut cmd = Command::new(std::env::current_exe()?);
            if c.node_host {
                cmd.arg("--host");
            }
            cmd.args(["--lend", arm.word(), &gib.to_string()])
                .arg(path(arm));
            match arm {
                LendArm::Base => {
                    cmd.env(NODE_LEND, "0");
                }
                LendArm::Fresh => {
                    cmd.env_remove(NODE_LEND);
                }
                LendArm::Node | LendArm::Local => {
                    cmd.env(NODE_LEND, "1");
                }
            }
            if arm == LendArm::Node {
                cmd.env(TIER_NODES, addr.to_string());
            }
            let mut child = Proc::spawn(cmd, "lend")?;
            let status = child
                .wait_within(Duration::from_secs(1800))?
                .ok_or_else(|| format!("the {} load did not end within 1800 s", arm.word()))?;
            println!(
                "lend {} ended {status}: its clauses {}",
                arm.word(),
                verdict(status.success())
            );
            pass &= status.success();
        }
        n1.kill()?;
        let read = |arm: LendArm, back: bool| -> Result<Run, GateError> {
            let out = path(arm);
            read_run(&if back { back_of(&out) } else { out })
        };
        let runs = (|| -> Result<_, GateError> {
            Ok((
                read(LendArm::Base, false)?,
                read(LendArm::Fresh, false)?,
                read(LendArm::Local, false)?,
                read(LendArm::Local, true)?,
                read(LendArm::Node, false)?,
                read(LendArm::Node, true)?,
                read_routed(&routed_of(&path(LendArm::Base)))?,
                read_routed(&routed_of(&path(LendArm::Fresh)))?,
            ))
        })();
        match runs {
            Ok((base, fresh, local, local_back, node, node_back, base_routed, fresh_routed)) => {
                pass &= same("lend: the tier on node 1 and in one process", &local, &node);
                pass &= same(
                    "lend: the recalled run on node 1 and in one process",
                    &local_back,
                    &node_back,
                );
                pass &= same(
                    "lend: the recalled run and a lending load nothing was lent to",
                    &fresh,
                    &node_back,
                );
                pass &=
                    within_stream_rule("lend: the lent run against the lendless run", &node, &base);
                pass &= within_stream_rule(
                    "lend: a lending load nothing was lent to against the lendless run",
                    &fresh,
                    &base,
                );
                pass &= lend_exact(
                    "lend: a lending load nothing was lent to against the lendless run, by routing",
                    (&fresh, &fresh_routed),
                    (&base, &base_routed),
                );
            }
            Err(e) => {
                println!("FAIL lend: a run could not be read back: {e}");
                pass = false;
            }
        }
        for arm in ARMS {
            let out = path(arm);
            for f in [out.clone(), back_of(&out), routed_of(&out)] {
                if f.exists() {
                    remove_run(&f).map_err(|e| format!("remove {}: {e}", f.display()))?;
                }
            }
        }
        Ok(pass)
    }

    fn gate(c: &Common) -> Result<(), GateError> {
        let mut pass = true;
        tier::sc("census: node 1's census over the channel is the plan's tier card")?;
        let (mut n1, addr) = node1(None, c.node_host.then_some(GATE_HOST_ROOM))?;
        let mut machine = None;
        let (plan, gib, census_ok) = census_plan(c, &mut machine, addr)?;
        pass &= census_ok;
        let layers = tier_layers(&plan);

        let file = Split::open(&c.path).map_err(|e| format!("open {}: {e}", c.path.display()))?;
        tier::sc("open: node 1 refuses a segment of other experts than the tier's set")?;
        pass &= swapped_open(c, &plan, &file, addr)?;
        tier::sc("open: node 1 refuses a copy of the file whose tier segment holds other bytes")?;
        pass &= other_bytes_open(c, &plan, &file)?;
        tier::sc(
            "bind: node 1 refuses a symlink and leaves its target unchanged after disconnect",
        )?;
        pass &= symlink_bind(c, &plan, &file)?;
        drop(file);

        tier::sc("bits: node 0 with the tier on node 1 = one process, bit for bit")?;
        let mut one = c.open(&plan)?;
        let want = q38_history::history(&mut one, &c.ids, |_| Ok(()))?;
        pass &= tier_structure(&mut one, &layers)?;
        drop(one);
        let out = std::env::temp_dir().join(format!("{NAME}-{}.run", std::process::id()));
        let args = [
            "--node0".to_string(),
            gib.to_string(),
            out.display().to_string(),
            n1.id().to_string(),
        ];
        let mut n0 = node0(&args, addr, c.node_host)?;
        let status = n0
            .wait_within(Duration::from_secs(1800))?
            .ok_or("node 0 did not end within 1800 s")?;
        let node0_ok = status.success();
        println!("node 0 ended {status}: its clauses {}", verdict(node0_ok));
        pass &= node0_ok;
        match read_run(&out) {
            Ok(got) => {
                pass &= same("node 0 and node 1", &want, &got);
                let stage = got.stage_nodes == want.stage_nodes;
                println!(
                    "structure: node 0's stage graphs hold {:?} nodes, the one-process load's {:?}: {}",
                    got.stage_nodes,
                    want.stage_nodes,
                    verdict(stage)
                );
                pass &= stage;
            }
            Err(e) => {
                println!("FAIL node 0 and node 1: no run read back: {e}");
                pass = false;
            }
        }
        remove_run(&out).map_err(|e| format!("remove {}: {e}", out.display()))?;
        let killed = n1.wait_within(Duration::from_secs(60))?;
        println!("node 1 ended {killed:?} (killed by node 0's lost node clause)");

        tier::sc(
            "lend: a tier expert lent to the stage card by the residency, node 1 = one process; \
             recalled, the lendless run",
        )?;
        pass &= lend_clause(c, gib)?;

        tier::sc("fed bits: node 1 with no model file, fed its rows by node 0 = one process")?;
        pass &= fed_history(c, gib, &want)?;
        tier::sc("fed loss: either node lost while node 0 feeds the rows ends the other by name")?;
        pass &= fed_lost(c, gib)?;

        tier::sc("stopped node 1: node 0's step fails; continued, node 1 ends")?;
        pass &= stopped_node1(gib, c.node_host)?;
        tier::sc("lost node 0: killed, node 1 releases its words and drains")?;
        pass &= lost_node0(gib, "-KILL", "killed", c.node_host)?;
        tier::sc("lost node 0: stopped, node 1 releases its words; continued, its step fails")?;
        pass &= lost_node0(gib, "-STOP", "stopped", c.node_host)?;

        let (ran, deferred) = tier::tally();
        println!(
            "clauses: {ran} ran, {deferred} left to the real tier (deferred(real) lines above)"
        );
        if !pass {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }

    fn measure(c: &Common, gib: u64, decode: Option<(usize, &Path)>) -> Result<(), GateError> {
        let nodes = bloomery_levers::tier_nodes()?;
        let (arm, machine, at) = match nodes.as_slice() {
            [] => {
                let own = bloomery_gpu::census()?;
                let card = own.first().ok_or("no local tier card")?;
                ("local", c.machine(spec_of_device(card))?, None)
            }
            [addr] => ("node", c.machine_placed()?, Some(*addr)),
            _ => return Err("tier cost needs exactly one tier".into()),
        };
        let plan = if decode.is_some() {
            c.inputs.plan_with(
                &machine,
                plan_shape()?,
                &PlanLevers {
                    card_budget_bytes: Some(gib << 30).into(),
                    ..PlanLevers::default()
                },
                Experts::Card,
            )?
        } else {
            plan_under(c, &machine, gib)?.map_err(|why| format!("under {gib} GiB: {why}"))?
        };
        let identity = format!(
            "ctx={CTX} ub={} stage={:?} tier={:?} host={} host_bytes={}",
            c.ub, plan.n_l, plan.tier_n_l, plan.host.experts, plan.host.expert_bytes
        );
        let mut s = c.open(&plan)?;
        let loaded_at = s
            .model()
            .body(NAME)?
            .hybrid()
            .tiers()
            .first()
            .ok_or("no loaded tier")?
            .node();
        if loaded_at != at {
            return Err(format!("{arm} loaded tier at {loaded_at:?}").into());
        }
        let warm = q38_history::history(&mut s, &c.ids, |_| Ok(()))?;
        if !tier_structure(&mut s, &tier_layers(&plan))? {
            return Err("tier structure or routing precondition failed".into());
        }
        let apps = Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
            .output()?;
        if !apps.status.success() {
            return Err(format!("nvidia-smi: {}", String::from_utf8_lossy(&apps.stderr)).into());
        }
        let gpu_processes = std::str::from_utf8(&apps.stdout)?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        let expected = if at.is_some() {
            let local = Command::new("nvidia-smi")
                .args(["--query-gpu=uuid", "--format=csv,noheader,nounits"])
                .output()?;
            if !local.status.success() {
                return Err(
                    format!("nvidia-smi: {}", String::from_utf8_lossy(&local.stderr)).into(),
                );
            }
            let device = machine.tiers[0]
                .device
                .ok_or("the tier census has no device UUID")?;
            let uuid = bloomery_gpu_gates::gpu_census::gpu_uuid(&device.uuid);
            if std::str::from_utf8(&local.stdout)?
                .lines()
                .any(|line| line.trim() == uuid.as_str())
            {
                2
            } else {
                1
            }
        } else {
            1
        };
        if gpu_processes != expected {
            return Err(
                format!("{arm} needs {expected} GPU processes, saw {gpu_processes}").into(),
            );
        }
        s.clear()?;
        let n = decode.map_or(96, |(n, _)| n);
        let mut timed = Run {
            tokens: Vec::with_capacity(PROMPT + n),
            ..Run::default()
        };
        let step = |s: &mut Session<Body38>, run: &mut Run, id| -> Result<u32, GateError> {
            if decode.is_none() {
                q38_history::step(s, run, id)
            } else {
                let next = runtime::Target::step(s, id, runtime::Want::Argmax)?.argmax();
                run.tokens.push(next);
                Ok(next)
            }
        };
        let mut next = 0;
        for &id in &c.ids[..PROMPT] {
            next = step(&mut s, &mut timed, id)?;
        }
        let counts = |s: &Session<Body38>| -> Result<(u64, u64, Vec<Vec<u64>>), GateError> {
            Ok(s.model().body(NAME)?.hybrid().tiers().iter().fold(
                (0, 0, Vec::new()),
                |(issued, control, mut hits), t| {
                    let stats = t.stats();
                    hits.push(stats.layer_hits);
                    (
                        issued + stats.issued,
                        control + stats.control_round_trips,
                        hits,
                    )
                },
            ))
        };
        let before = counts(&s)?;
        let start = Instant::now();
        for _ in 0..n {
            next = step(&mut s, &mut timed, next)?;
        }
        let elapsed = start.elapsed().as_secs_f64();
        let ms = elapsed * 1000.0;
        let after = counts(&s)?;
        let mut read_terms = None;
        let mut wire = Vec::new();
        if decode.is_some() {
            read_terms = Some(Terms::of(&plan, u64::from(c.inputs.spec.hidden))?);
            let tiers = s.model().body(NAME)?.hybrid().tiers();
            for tier in tiers {
                let layout = tier.page_layout(tiers.len())?;
                wire.push((tier.cols(), layout.wire_bytes(Chain::Step.cols())));
            }
        }
        record::Record::new(&record::TIER_COST)
            .w("arm", arm)
            .w("plan", identity)
            .list("history", &warm.tokens)
            .list("tokens", &timed.tokens)
            .u("prompt", PROMPT)
            .u("decode", n)
            .f("tg_tps", n as f64 * 1000.0 / ms)
            .f("step_ms", ms / n as f64)
            .u("gpu_processes", gpu_processes)
            .u("budget_gib", gib)
            .f("elapsed_s", elapsed)
            .u("control_round_trips", after.1 - before.1)
            .u("handoffs", after.0 - before.0)
            .w("read_terms", format!("{read_terms:?}"))
            .w("wire", format!("{wire:?}"))
            .w("hits_before", format!("{:?}", before.2))
            .w("hits_after", format!("{:?}", after.2))
            .print();
        if let Some((_, out)) = decode {
            write_run(&timed, out)?;
            write_run(&warm, &out.with_extension("history.run"))?;
        }
        Ok(())
    }

    /// The card the stand-in node of another host sends in its census.
    const OTHER_HOST_CARD: &str = "NVIDIA tier node card (census stand-in)";

    /// One frame as the node protocol writes it: its length counting the tag, the tag, the body.
    fn send_frame(s: &mut TcpStream, tag: Tag, body: &[u8]) -> Result<(), GateError> {
        s.write_all(&u32::try_from(body.len() + 1)?.to_le_bytes())?;
        s.write_all(&[tag as u8])?;
        s.write_all(body)?;
        Ok(())
    }

    /// A tier node of another host as far as a plan reads one: a listener that sends the census
    /// of a card no process of this machine sees, and answers each request with an empty `Ok`.
    struct OtherHostNode {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl OtherHostNode {
        /// The node listening on `ip` and a free port, until it is dropped.
        fn start(ip: IpAddr) -> Result<OtherHostNode, GateError> {
            let card = DeviceInfo {
                ordinal: 0,
                name: OTHER_HOST_CARD.to_owned(),
                total_bytes: 32 << 30,
                free_bytes: 30 << 30,
                integrated: false,
                granule_bytes: NonZeroU64::new(2 << 20),
                compute_capability: None,
                uuid: [0x5a; 16],
                pci_bus: "0000:ff:00.0".to_owned(),
                held_by: None,
            };
            let census = NodeCensus {
                devices: vec![card],
                host_room: (256 << 30, HostRead::Given),
                arena_given: None,
                file: true,
            };
            let mut body = Payload::default();
            census.write(&mut body);
            let body = body.done().to_vec();
            let listener = TcpListener::bind((ip, 0))?;
            listener.set_nonblocking(true)?;
            let addr = listener.local_addr()?;
            let stop = Arc::new(AtomicBool::new(false));
            let stopped = Arc::clone(&stop);
            let thread = std::thread::spawn(move || {
                while !stopped.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut s, _)) => {
                            // A connection that ends or errs is the plan's census read done.
                            drop(Self::converse(&mut s, &body));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        Err(_) => break,
                    }
                }
            });
            Ok(OtherHostNode {
                addr,
                stop,
                thread: Some(thread),
            })
        }

        /// The census, then an `Ok` to each frame until the peer ends.
        fn converse(s: &mut TcpStream, census: &[u8]) -> Result<(), GateError> {
            s.set_nonblocking(false)?;
            s.set_read_timeout(Some(Duration::from_secs(5)))?;
            send_frame(s, Tag::Census, census)?;
            loop {
                node_frame(s)?;
                send_frame(s, Tag::Ok, &[])?;
            }
        }
    }

    impl Drop for OtherHostNode {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(t) = self.thread.take() {
                drop(t.join());
            }
        }
    }

    /// This machine's address on the route to another host: what a node of another host would
    /// be reached at, and not a loopback address.
    fn lan_ip() -> Result<IpAddr, GateError> {
        let probe = UdpSocket::bind("0.0.0.0:0")?;
        // A datagram socket's connect only picks the route; nothing is sent (TEST-NET-1).
        probe
            .connect("192.0.2.1:9")
            .map_err(|e| format!("this machine has no route off its host: {e}"))?;
        let ip = probe.local_addr()?.ip();
        if ip.is_loopback() {
            return Err(format!("this machine's route off its host starts at {ip}").into());
        }
        Ok(ip)
    }

    /// `--seat` (module header): the Qwen3.8 seat plans plan (b′) with its tier card on a node of
    /// another host, and does not hold that card here.
    fn seat(levers: &Levers) -> Result<(), GateError> {
        let model = ref_model_path()?;
        let node = OtherHostNode::start(lan_ip()?)?;
        println!(
            "{NAME} --seat: a node of another host on {} sends the census of {OTHER_HOST_CARD:?}",
            node.addr
        );
        let mut cmd = Command::new(bloomery_gpu_gates::beside("bloomery-serve-qwen38")?);
        cmd.args(["--place", "bp", "--plan"])
            .env("BLOOMERY_REF_MODEL", &model)
            .env(TIER_NODES, node.addr.to_string())
            .env(bloomery_levers::TIER_LINK, "tcp")
            .env(bloomery_levers::DRAFT, "off");
        if !levers.card_budget().is_set() {
            cmd.env(CARD_BUDGET, SEAT_BUDGET);
        }
        let mut seat = Proc::spawn(cmd, "seat")?;
        let end = Instant::now() + SEAT_BOUND;
        loop {
            match seat.next_line(end.saturating_duration_since(Instant::now())) {
                Ok(_) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    return Err(
                        format!("the seat did not end within {} s", SEAT_BOUND.as_secs()).into(),
                    );
                }
            }
        }
        let status = seat
            .wait_within(Duration::from_secs(10))?
            .ok_or("the seat closed its output and did not exit")?;
        let err = seat.stderr();
        let plan = err.lines().find(|l| l.starts_with("plan place=bp "));
        let ok = status.success()
            && plan.is_some_and(|l| l.contains(" tier="))
            && !err.contains("is not in view");
        println!(
            "{} seat: --place bp --plan with the tier on another host: {status}, plan record {plan:?}{}",
            if ok { "ok" } else { "FAIL" },
            if ok {
                String::new()
            } else {
                format!("; stderr {err:?}")
            }
        );
        if ok { Ok(()) } else { Err(checks_failed()) }
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[
            CARD_BUDGET,
            HOST_POPULATE,
            HOST_LOCK,
            CARD_DONTNEED,
            bloomery_gpu::arch::qwen3moe::ubatch::UBATCH_ENV,
        ])?;
        record::at_main(NAME, record::GATE_QWEN38_NODES);
        let (mode, host) = parse_args(&std::env::args().skip(1).collect::<Vec<_>>())?;
        if matches!(mode, Mode::Seat) {
            return seat(&levers);
        }
        let mut c = Common::new(&levers)?;
        c.node_host = host;
        match mode {
            Mode::Gate => {
                if !bloomery_levers::tier_nodes()?.is_empty() {
                    return Err(
                        format!("{TIER_NODES} is set: the gate sets it for its node 0").into(),
                    );
                }
                gate(&c)
            }
            Mode::Node0 { gib, out, server } => {
                if run_history(&c, gib, &out, Some(server))? {
                    Ok(())
                } else {
                    Err(checks_failed())
                }
            }
            Mode::History { gib, out } => {
                if run_history(&c, gib, &out, None)? {
                    Ok(())
                } else {
                    Err(checks_failed())
                }
            }
            Mode::Decode { gib, tokens, out } => measure(&c, gib, Some((tokens, &out))),
            Mode::Seat => unreachable!("--seat returned before the common inputs"),
            Mode::Hold0 { gib } => run_hold0(&c, gib),
            Mode::Lend { arm, gib, out } => {
                if lend_run(&c, arm, gib, &out)? {
                    Ok(())
                } else {
                    Err(checks_failed())
                }
            }
            Mode::Measure { arm, gib } => {
                if !bloomery_levers::tier_nodes()?.is_empty() {
                    return Err(
                        format!("unset {TIER_NODES}: the harness owns its loopback node").into(),
                    );
                }
                if arm == "local" {
                    measure(&c, gib, None)
                } else {
                    let room = bloomery_levers::nvtier_levers()?.host_room;
                    let (_server, addr) = node1(None, room)?;
                    let mut child = node0(
                        &["--measure-node0".into(), gib.to_string()],
                        addr,
                        c.node_host,
                    )?;
                    let line = child.wait_line("tier cost ", Duration::from_secs(900))?;
                    if !child
                        .wait_within(Duration::from_secs_f64(LOST_BOUND_S))?
                        .is_some_and(|s| s.success())
                    {
                        return Err("tier cost child did not exit successfully".into());
                    }
                    println!("{line}");
                    Ok(())
                }
            }
            Mode::MeasureNode0 { gib } => {
                lever_addr()?;
                measure(&c, gib, None)
            }
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn node_host_room_is_explicit_or_inherited() {
            for room in [None, Some(0), Some(super::GATE_HOST_ROOM), Some(32 << 30)] {
                let cmd = super::node1_command(None, room).unwrap();
                let actual = cmd
                    .get_envs()
                    .find(|(name, _)| *name == bloomery_levers::HOST_ROOM)
                    .map(|(_, value)| value.unwrap().to_str().unwrap());
                let expected = room.map(|bytes| bytes.to_string());
                assert_eq!(actual, expected.as_deref());
            }
        }

        #[test]
        fn host_modes_never_ignore_the_requested_tier() {
            for args in [
                vec![],
                vec!["--node0", "1", "out", "1"],
                vec!["--hold0", "1"],
                vec!["--lend", "node", "1", "out"],
                vec!["--history", "1", "out"],
                vec!["--measure", "local", "1"],
                vec!["--measure", "node", "1"],
                vec!["--measure-node0", "1"],
                vec!["--decode0", "1", "1", "out"],
            ] {
                let args: Vec<String> = args.into_iter().map(String::from).collect();
                let (resident, host) = super::parse_args(&args).unwrap();
                assert!(!host);
                let mut hosted = vec!["--host".to_string()];
                hosted.extend(args);
                let parsed = super::parse_args(&hosted);
                if matches!(resident, super::Mode::Decode { .. }) {
                    let error = parsed.err().expect("--host --decode0 must be refused");
                    assert_eq!(
                        error.to_string(),
                        "--host is not supported with --decode0; use --history"
                    );
                } else {
                    let (mode, host) = parsed.unwrap();
                    assert!(host);
                    assert_eq!(
                        std::mem::discriminant(&mode),
                        std::mem::discriminant(&resident)
                    );
                }
            }
        }

        use super::{
            Command, Duration, Instant, NAME, PlaceError, PlacementError, Proc, census_plan,
            plan_refusal, remove_open_copy, remove_run,
        };
        use bloomery_gpu::GpuError;
        use bloomery_gpu_gates::GateError;

        #[test]
        #[ignore = "needs a remote tier server and the model on both nodes"]
        fn hw_a_refused_remote_replay_resets_to_its_fresh_history() -> Result<(), GateError> {
            let levers = bloomery_levers::at_main(&[
                super::CARD_BUDGET,
                super::HOST_POPULATE,
                super::HOST_LOCK,
                super::CARD_DONTNEED,
                bloomery_gpu::arch::qwen3moe::ubatch::UBATCH_ENV,
            ])?;
            let c = super::Common::new(&levers)?;
            let addr = super::lever_addr()?;
            assert!(
                !addr.ip().is_loopback(),
                "the regression needs separate nodes"
            );
            let mut machine = None;
            let (plan, _, independent) = super::census_plan(&c, &mut machine, addr)?;
            assert!(independent, "the node budgets must use their own census");
            let mut s = c.open(&plan)?;
            let mut fresh = super::q38_history::history(&mut s, &c.ids, |_| Ok(()))?;
            let layers = super::tier_layers(&plan);
            assert!(super::tier_structure(&mut s, &layers)?);
            let ready = s.model().body(NAME)?.hybrid().tiers()[0]
                .stats()
                .control_round_trips;
            s.model_mut()
                .body_parts(NAME)?
                .2
                .hybrid_mut()
                .plant_refusal("remote replay refusal");
            let error = s
                .model_mut()
                .step(&[c.ids[0]])
                .expect_err("a planted refusal");
            assert!(
                error.to_string().contains("remote replay refusal"),
                "{error}"
            );
            assert!(!matches!(error, GpuError::Unsettled { .. }), "{error}");
            let before = s.model().body(NAME)?.hybrid().tiers()[0]
                .stats()
                .control_round_trips;
            // PIN(2026-11-25): a listed pass sends its layers at its start, before the refused first
            // service, so the release reads one enqueue reply a tier layer before its own.
            assert_eq!(
                before - ready,
                1 + layers.len() as u64,
                "the listed pass's enqueues and one remote release"
            );
            s.clear()?;
            let after = s.model().body(NAME)?.hybrid().tiers()[0]
                .stats()
                .control_round_trips;
            // PIN(2026-11-25): the refused pass's end, sent after the release and read by the
            // reset's first request.
            assert_eq!(
                after - before,
                5,
                "the refused pass's end, three reset phases and one fault clear"
            );
            let mut recovered = super::q38_history::Run::default();
            super::q38_history::step(&mut s, &mut recovered, c.ids[0])?;
            fresh.tokens.truncate(1);
            fresh.logits.truncate(1);
            assert!(super::q38_history::same(
                "first decode after refusal reset",
                &fresh,
                &recovered
            ));
            Ok(())
        }

        // PIN(2026-10-23): the census clause runs with model and corpus fixtures in gate-gpu-qwen38-nodes.
        #[test]
        #[ignore = "needs the Qwen model and corpus files"]
        fn hw_census_clause_requires_the_remote_census() -> Result<(), GateError> {
            let levers = bloomery_levers::at_main(&[
                super::CARD_BUDGET,
                super::HOST_POPULATE,
                super::HOST_LOCK,
                super::CARD_DONTNEED,
                bloomery_gpu::arch::qwen3moe::ubatch::UBATCH_ENV,
            ])?;
            let c = super::Common::new(&levers)?;
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("an address");
            let addr = listener.local_addr().expect("the address");
            drop(listener);
            let Err(err) = census_plan(&c, &mut None, addr) else {
                panic!("the plan requires the remote census");
            };
            assert!(
                err.to_string().contains(&format!("the node at {addr}:")),
                "no local census replaces the remote: {err}"
            );
            Ok(())
        }

        #[test]
        fn children_die_with_the_gate_parent() -> Result<(), GateError> {
            // A nonmatching skip filter distinguishes the helper subprocess.
            const CHILD_MODE: &str = "q38_gate_parent_child";
            if std::env::args().any(|a| a == CHILD_MODE) {
                let mut cmd = Command::new("sleep");
                cmd.arg("120");
                let running = Proc::spawn(cmd, "node 0")?;
                let mut cmd = Command::new("sleep");
                cmd.arg("120");
                let stopped = Proc::spawn(cmd, "node 1")?;
                stopped.signal("-STOP")?;
                println!("children: {} {}", running.id(), stopped.id());
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            let mut cmd = Command::new(std::env::current_exe()?);
            cmd.args([
                "--exact",
                "gate::tests::children_die_with_the_gate_parent",
                "--nocapture",
                "--format=terse",
                "--skip",
                CHILD_MODE,
            ]);
            let mut parent = Proc::spawn(cmd, "gate parent")?;
            let line = parent.wait_line("children: ", Duration::from_secs(10))?;
            let pids = line["children: ".len()..]
                .split_whitespace()
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(pids.len(), 2, "{line}");
            parent.kill()?;
            let ended = parent.wait_within(Duration::from_secs(10))?;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut alive = pids;
            while !alive.is_empty() && Instant::now() < deadline {
                alive.retain(
                    |pid| match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
                        Ok(stat) => !stat
                            .rsplit_once(") ")
                            .is_some_and(|(_, tail)| tail.starts_with(['Z', 'X'])),
                        Err(e) => e.kind() != std::io::ErrorKind::NotFound,
                    },
                );
                if !alive.is_empty() {
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
            for pid in &alive {
                let status = Command::new("kill")
                    .args(["-KILL", &pid.to_string()])
                    .status()?;
                assert!(status.success(), "cleanup child {pid}: {status}");
            }
            assert!(ended.is_some(), "the gate parent did not exit");
            assert!(
                alive.is_empty(),
                "children outlived the gate parent: {alive:?}"
            );
            Ok(())
        }

        #[test]
        fn child_never_executes_after_parent_dies_before_registration() -> Result<(), GateError> {
            use std::os::unix::process::CommandExt;

            const CHILD_MODE: &str = "q38_gate_before_registration";
            if std::env::args().any(|a| a == CHILD_MODE) {
                let task = std::fs::read_link("/proc/thread-self")?;
                println!("children file: /proc/{}/children", task.display());
                let mut cmd = Command::new("echo");
                cmd.arg("server executed")
                    .stderr(std::process::Stdio::null());
                let stop = || {
                    // SAFETY: raise stops only this child.
                    if unsafe { libc::raise(libc::SIGSTOP) } != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                };
                // SAFETY: stop calls only async-signal-safe raise and allocates nothing.
                unsafe { cmd.pre_exec(stop) };
                bloomery_gpu_gates::die_with_parent(&mut cmd);
                return Err(format!("server executed: {}", cmd.status()?).into());
            }
            let mut cmd = Command::new(std::env::current_exe()?);
            cmd.args([
                "--exact",
                "gate::tests::child_never_executes_after_parent_dies_before_registration",
                "--nocapture",
                "--format=terse",
                "--skip",
                CHILD_MODE,
            ]);
            let mut parent = Proc::spawn(cmd, "gate parent")?;
            let mut child = None;
            let result = (|| -> Result<(), GateError> {
                let line = parent.wait_line("children file: ", Duration::from_secs(10))?;
                let children = &line["children file: ".len()..];
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut stopped = false;
                while Instant::now() < deadline {
                    let pids = std::fs::read_to_string(children)?;
                    if let Some(pid) = pids.split_whitespace().next() {
                        child = Some(pid.parse::<u32>()?);
                        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"))?;
                        if stat
                            .rsplit_once(") ")
                            .is_some_and(|(_, tail)| tail.starts_with('T'))
                        {
                            stopped = true;
                            break;
                        }
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                if !stopped {
                    return Err("the child did not stop before registration".into());
                }
                parent.kill()?;
                if parent.wait_within(Duration::from_secs(10))?.is_none() {
                    return Err("the gate parent did not exit".into());
                }
                let pid = child.ok_or("the gate parent did not fork")?;
                let status = Command::new("kill")
                    .args(["-CONT", &pid.to_string()])
                    .status()?;
                if !status.success() {
                    return Err(format!("continue child {pid}: {status}").into());
                }
                let output = parent.next_line(Duration::from_secs(5));
                if !matches!(output, Err(std::sync::mpsc::RecvTimeoutError::Disconnected)) {
                    return Err(
                        format!("the server executed or kept stdout open: {output:?}").into(),
                    );
                }
                Ok(())
            })();
            if let Some(pid) = child {
                let alive = match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
                    Ok(stat) => !stat
                        .rsplit_once(") ")
                        .is_some_and(|(_, tail)| tail.starts_with(['Z', 'X'])),
                    Err(e) => e.kind() != std::io::ErrorKind::NotFound,
                };
                if alive {
                    let status = Command::new("kill")
                        .args(["-KILL", &pid.to_string()])
                        .status()?;
                    assert!(status.success(), "cleanup child {pid}: {status}");
                }
            }
            result
        }

        #[test]
        fn plan_refusals_retry_only_budget_candidates() {
            for (error, retry) in [
                (
                    PlacementError::DeviceTwice {
                        card: "shared".into(),
                        cards: 2,
                        budgets: 32 << 30,
                        usable: 31 << 30,
                    }
                    .into(),
                    true,
                ),
                (
                    PlacementError::IdleTier {
                        card: "tier".into(),
                        tier: 0,
                    }
                    .into(),
                    true,
                ),
                (PlaceError::Positions { ctx_max: 0 }, false),
            ] {
                let why = match &error {
                    PlaceError::Placement(PlacementError::IdleTier { .. }) => {
                        "the tier holds no expert".to_string()
                    }
                    _ => error.to_string(),
                };
                match plan_refusal(error, 16) {
                    Ok(reason) => assert!(retry && reason == why, "{reason}"),
                    Err(e) => {
                        assert!(!retry, "{e}");
                        assert_eq!(e.to_string(), format!("plan (b′) under 16 GiB: {why}"));
                    }
                }
            }
        }

        #[test]
        fn run_cleanup_accepts_only_missing_files() {
            let dir = std::env::temp_dir().join(format!("{NAME}-cleanup-{}", std::process::id()));
            std::fs::create_dir(&dir).expect("the cleanup directory");
            let out = dir.join("node0.run");
            remove_run(&out).expect("an early node failure wrote no run");
            std::fs::write(&out, b"a saved run").expect("the saved run");
            remove_run(&out).expect("the saved run removed");
            assert!(!out.exists());
            assert!(remove_run(&dir).is_err(), "a directory is not a run file");
            std::fs::remove_dir(&dir).expect("the cleanup directory removed");
        }

        #[test]
        fn copy_cleanup_keeps_the_open_error() {
            let path =
                std::env::temp_dir().join(format!("{NAME}-copy-cleanup-{}", std::process::id()));
            std::fs::write(&path, b"a file, not a directory").expect("the cleanup blocker");
            for (r, open) in [
                (Err("copy setup refused".into()), Some("copy setup refused")),
                (
                    Ok(Err(GpuError::Shape {
                        what: "open",
                        detail: "tier refused".into(),
                    })),
                    Some("tier refused"),
                ),
                (Ok(Ok(())), None),
            ] {
                let err = remove_open_copy(&path, r)
                    .expect_err("a file cannot be removed as a directory")
                    .to_string();
                assert!(
                    err.contains(&format!("remove {}:", path.display())),
                    "{err}"
                );
                if let Some(open) = open {
                    assert!(err.contains(open), "{err}");
                }
            }
            std::fs::remove_file(&path).expect("the cleanup blocker removed");
            std::fs::create_dir(&path).expect("the copied model directory");
            let opened = remove_open_copy(
                &path,
                Ok(Err(GpuError::Shape {
                    what: "open",
                    detail: "tier refused".into(),
                })),
            )
            .expect("the copy removed");
            assert!(
                opened
                    .expect_err("the open refusal kept")
                    .to_string()
                    .contains("tier refused")
            );
            assert!(!path.exists());
        }

        #[test]
        fn lend_exactness_reads_the_first_step_that_may_part() {
            use super::{
                Parting, Pick, Routed, RoutedWindow, Run, exact, first_row_apart, split_of,
            };
            let still = [false, false];
            let pick = |layer, id, host: [bool; 2], lent: [bool; 2]| Pick {
                layer,
                id,
                host,
                lent,
            };
            let third = |host: [bool; 2]| RoutedWindow {
                rows: 3,
                picks: vec![pick(0, 3, host, still)],
            };
            let steps = |third: RoutedWindow| Routed {
                windows: vec![
                    RoutedWindow {
                        rows: 1,
                        picks: vec![pick(0, 1, still, still)],
                    },
                    RoutedWindow {
                        rows: 2,
                        picks: vec![pick(0, 7, still, [true, true])],
                    },
                    third,
                ],
            };
            // The third step routes an expert the host computes in one history
            // and the card in the other: two rows come before it, and one step
            // before it routed a lent expert.
            let split = split_of(&steps(third([true, true])), &steps(third(still))).unwrap();
            assert_eq!(
                split,
                Parting {
                    row: 2,
                    lent_steps: 1
                }
            );
            // The host computes it in both and it moved in neither: nothing parts.
            let together = split_of(&steps(third([true, true])), &steps(third([true, true])));
            assert_eq!(
                together.unwrap(),
                Parting {
                    row: 3,
                    lent_steps: 1
                }
            );
            // It moved over the step in both: that step may part them.
            let moved = split_of(&steps(third([false, true])), &steps(third([false, true])));
            assert_eq!(moved.unwrap().row, 2);
            // An expert lent only after its step was computed on the tier.
            let late = Routed {
                windows: vec![RoutedWindow {
                    rows: 1,
                    picks: vec![pick(0, 7, still, [false, true])],
                }],
            };
            assert_eq!(split_of(&late, &late).unwrap().lent_steps, 0);
            // A verify window ends the steps, whatever the rule counted over it.
            let window = |rows| Routed {
                windows: vec![
                    RoutedWindow {
                        rows: 1,
                        picks: vec![],
                    },
                    RoutedWindow {
                        rows,
                        picks: vec![],
                    },
                ],
            };
            assert_eq!(split_of(&window(3), &window(3)).unwrap().row, 1);
            // Histories whose steps do not line up are refused.
            assert!(split_of(&window(3), &window(2)).is_err());
            assert!(split_of(&window(3), &Routed::default()).is_err());

            let rows = |apart: Option<usize>| Run {
                logits: (0..4)
                    .map(|r| vec![0.0, if Some(r) == apart { 1.5 } else { 1.0 }])
                    .collect(),
                ..Run::default()
            };
            assert_eq!(first_row_apart(&rows(None), &rows(None)), None);
            assert_eq!(first_row_apart(&rows(Some(2)), &rows(None)), Some(2));
            // Rows apart at the first step that may part them, or none: exact.
            assert!(exact(&split, first_row_apart(&rows(Some(2)), &rows(None))));
            assert!(exact(&split, None));
            // A row apart before it (a lent expert computed another thing), or no
            // lent expert routed before it (the rows prove nothing): not.
            assert!(!exact(&split, first_row_apart(&rows(Some(1)), &rows(None))));
            assert!(!exact(
                &Parting {
                    row: 2,
                    lent_steps: 0
                },
                None
            ));
        }
    }
}
