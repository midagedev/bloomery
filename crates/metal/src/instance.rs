use core::fmt;
use std::sync::{Mutex, PoisonError};

use crate::geom::{Geometry, KernelRefused};
use models::shape::{self, AttnShape, GqaInst, MoeShape, RouterBody, RouterInst, ShapeRefused};
use models::{DeltaKind, Ffn, GdnGate, Mixer, ModelSpec, OutGate, RopeMode};

/// One instance: the axes its kernels are compiled at, under a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    /// The instance's name: the stem of the sources `build.rs` writes for
    /// it, and how a refusal names it. [`UNREGISTERED`] for an instance made
    /// at open for a shape no row registers.
    pub name: &'static str,
    pub key: Key,
    /// The cargo feature a build whose host is this instance ([`HOST`]) is
    /// made with; none for the default build's and for a row of
    /// [`Instance::own_kernels`], which no build hosts.
    pub host_feature: Option<&'static str>,
    /// Whether a model session opens files at this instance: false for a row
    /// only the kernel gate compiles, whose family has no session yet.
    pub opens: bool,
    /// Whether the row's family brings its own attention, router and expert
    /// kernels: its session (`arch::<family>`) launches kernels that read the
    /// family's own geometry, so its unit compiles the shared decode flash,
    /// router and experts at their unlaunched axes ([`Instance::attn_built`],
    /// [`Instance::ffn_built`]), as a dense FFN's unit compiles its router; its
    /// flash row serves no file through [`Key::of`], and it is no build's host.
    pub own_kernels: bool,
}

/// The axes an instance's kernels are compiled at: what a file's shape is
/// matched on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    /// The residual width: the router's K, a trip count its lanes unroll.
    pub hidden: u32,
    pub ffn: FfnAxes,
    pub attn: AttnAxes,
    /// The gated delta net's axes; none for a file of no delta layer.
    pub delta: Option<DeltaAxes>,
}

/// The FFN every layer of a file has: an instance compiles one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnAxes {
    /// A routed FFN: the router's picks, then the experts they name.
    Routed(MoeAxes),
    /// A dense FFN of `ff` values: the experts' launches at one slot, expert
    /// 0 of a one-expert stack, at weight 1, and no router.
    Dense { ff: u32 },
}

/// A routed layer's axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeAxes {
    /// The router row of the shape table ([`shape::ROUTERS`]): its rule (a
    /// gated shared expert is one more router row and one more slot) and
    /// the experts it routes over, which a lane holds in registers.
    pub router: RouterInst,
    /// Routed experts a token keeps: the router's picks and the experts'
    /// id slots.
    pub top_k: u32,
    /// One expert's values: the pair's rows and the fold's K. A run-time K
    /// would put a division and a modulo on the fold's address path.
    pub expert_ff: u32,
}

/// An attention layer's axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnAxes {
    /// The flash row: the head and value widths, which size the lanes'
    /// register vectors, the group, and whether the flash cuts a window. The
    /// Qwen instances' rows are the shape table's ([`shape::GQA`]); LFM3's is
    /// this backend's own.
    pub row: GqaInst,
    pub n_head: u32,
    pub n_kv: u32,
    /// Values the rope turns in each head.
    pub rot: u32,
    /// `attn_q` writes a gate beside each head's query.
    pub q_gate: bool,
    /// The output gate is one value a query head from a projection of its own
    /// (`OutGate::ProjHead`): exclusive with `q_gate`.
    pub head_gate: bool,
    /// Every query and key head is RMS-normed by the file's gains before its
    /// rope (`BLOOMERY_ATTN_QK_NORM`): a layer with no q/k norm applies none.
    pub qk_norm: bool,
    /// The rope pairs the neighbours `2i, 2i + 1` (GGUF's NORM pairing,
    /// `BLOOMERY_ATTN_PAIRS_NORM`), not the NEOX halves `i, i + rot / 2`.
    pub norm_pairs: bool,
}

/// A gated delta layer's axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaAxes {
    pub value_heads: u32,
    /// Values per key and value head.
    pub head_cols: u32,
    /// Taps of the causal conv.
    pub conv_taps: u32,
    /// True for a sigmoid output gate (`qwen4exp`), false for SiLU (`qwen35moe`).
    pub sigmoid_gate: bool,
}

/// The routed FFN of the 256-expert row: the gated softmax router over 256
/// experts and the shared expert, eight picks of 512 values.
const GATED_ROUTED: MoeAxes = MoeAxes {
    router: shape::router_row(RouterBody::Qwen35moe, 256),
    top_k: 8,
    expert_ff: 512,
};

/// The routed axes an instance of a dense FFN, or of a family that brings its
/// own kernels, compiles the router's and the experts' kernels at: every
/// instance's translation unit holds them, and no layer of its files launches
/// them.
const ROUTER_UNLAUNCHED: MoeAxes = GATED_ROUTED;

/// Qwen3.6-35B-A3B's gated delta net.
const QWEN35_GDN: DeltaAxes = DeltaAxes {
    value_heads: 32,
    head_cols: 128,
    conv_taps: 4,
    sigmoid_gate: false,
};

/// Qwen4-35B-A3B's gated delta net: identical head geometry with a sigmoid output gate.
const QWEN4_GDN: DeltaAxes = DeltaAxes {
    value_heads: 32,
    head_cols: 128,
    conv_taps: 4,
    sigmoid_gate: true,
};

/// The delta axes an instance of no delta layer compiles its delta kernels
/// at: every instance's translation unit holds them, and no layer of its
/// files launches them.
const DELTA_UNLAUNCHED: DeltaAxes = QWEN35_GDN;

/// The attention axes an instance of a family that brings its own kernels
/// compiles the decode flash at: Qwen3.6's, which no layer of its files
/// launches.
const ATTN_UNLAUNCHED: AttnAxes = QWEN35MOE_A3B.key.attn;

/// A gated delta net of 48 value heads: three to each of 16 key heads, the
/// value heads as an axis beside Qwen3.6's 32.
const GDN_48: DeltaAxes = DeltaAxes {
    value_heads: 48,
    head_cols: 128,
    conv_taps: 4,
    sigmoid_gate: false,
};

/// Qwen3.6-35B-A3B's shape (`qwen35moe`): the gated softmax router over 256
/// experts and the shared expert, the gated query, the gated delta net.
pub const QWEN35MOE_A3B: Instance = Instance {
    name: "qwen35moe_a3b",
    key: Key {
        hidden: 2048,
        ffn: FfnAxes::Routed(GATED_ROUTED),
        attn: AttnAxes {
            row: match shape::gqa_row(256, 16 / 2) {
                Some(r) => r,
                None => panic!("the shape table has no GQA row for this head at this group"),
            },
            n_head: 16,
            n_kv: 2,
            rot: 64,
            q_gate: true,
            head_gate: false,
            qk_norm: true,
            norm_pairs: false,
        },
        delta: Some(QWEN35_GDN),
    },
    host_feature: None,
    opens: true,
    own_kernels: false,
};

/// Qwen3-30B-A3B's shape (`qwen3moe`): the softmax router over 128 experts
/// and no shared expert, the plain query of head 128 turned whole, no delta
/// layer.
pub const QWEN3MOE_A3B: Instance = Instance {
    name: "qwen3moe_a3b",
    key: Key {
        hidden: 2048,
        ffn: FfnAxes::Routed(MoeAxes {
            router: shape::router_row(RouterBody::Softmax, 128),
            top_k: 8,
            expert_ff: 768,
        }),
        attn: AttnAxes {
            row: match shape::gqa_row(128, 32 / 4) {
                Some(r) => r,
                None => panic!("the shape table has no GQA row for this head at this group"),
            },
            n_head: 32,
            n_kv: 4,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: true,
            norm_pairs: false,
        },
        delta: None,
    },
    host_feature: Some("host-qwen3moe-a3b"),
    opens: true,
    own_kernels: false,
};

/// Qwen3.6's shape with the delta net of [`GDN_48`]: the kernel gate's row of
/// the value-head axis, where every other axis is the one its clauses have a
/// fixture for.
pub const QWEN35MOE_GDN48: Instance = Instance {
    name: "qwen35moe_gdn48",
    key: Key {
        delta: Some(GDN_48),
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-qwen35moe-gdn48"),
    opens: true,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention layers of a dense Qwen3.8-27B: 24 heads
/// over 4 key heads of 256 values, six query heads a key head. The kernel
/// gate's row of a group size that is not eight; every other axis is the one
/// its clauses have a fixture for.
pub const QWEN35MOE_GQA6: Instance = Instance {
    name: "qwen35moe_gqa6",
    key: Key {
        attn: AttnAxes {
            row: match shape::gqa_row(256, 24 / 4) {
                Some(r) => r,
                None => panic!("the shape table has no GQA row for this head at this group"),
            },
            n_head: 24,
            n_kv: 4,
            rot: 64,
            q_gate: true,
            head_gate: false,
            qk_norm: true,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-qwen35moe-gqa6"),
    opens: true,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention layers of a 9B-class model: 16 heads
/// over 4 key heads of 256 values, four query heads a key head.
pub const QWEN35MOE_GQA4: Instance = Instance {
    name: "qwen35moe_gqa4",
    key: Key {
        attn: AttnAxes {
            row: match shape::gqa_row(256, 16 / 4) {
                Some(r) => r,
                None => panic!("the shape table has no GQA row for this head at this group"),
            },
            n_head: 16,
            n_kv: 4,
            rot: 64,
            q_gate: true,
            head_gate: false,
            qk_norm: true,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-qwen35moe-gqa4"),
    opens: true,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention layers of LFM3-1.7B: 16 heads over 4
/// key heads of 128 values turned whole (four query heads a key head), a
/// window each layer's launch names, and the output gate one value a head from
/// a projection of its own. The kernel gate's row of the window, per-head gate
/// and head-128 group-4 axes; every other axis is the one its clauses have a
/// fixture for. A file of LFM3-1.7B selects this row's flash ([`Key::of`]);
/// its dense FFN and short convs have no row, so it opens an instance made
/// at open.
pub const LFM3_ATTN: Instance = Instance {
    name: "lfm3_attn",
    key: Key {
        attn: AttnAxes {
            row: GqaInst {
                head: 128,
                value: 128,
                pack: 4,
                group: shape::GroupRule::One,
                window: true,
                sinks: false,
                value_scale: false,
                at: "metal/kernels/attention.metal (a window word, a per-head gate buffer)",
            },
            n_head: 16,
            n_kv: 4,
            rot: 128,
            q_gate: false,
            head_gate: true,
            qk_norm: true,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-lfm3-attn"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention layers of a dense Llama: 32 heads over
/// 8 key heads of 128 values turned whole (four query heads a key head), no
/// q/k head norm and the rope pairing neighbours (GGUF's NORM), over the same
/// flash row a windowed layer takes (a Llama layer's launch names no window).
/// The kernel gate's row of the prologue's two axes; every other axis is the
/// one its clauses have a fixture for. A file of Llama-3.1-8B selects this
/// row's flash ([`Key::of`]); its dense FFN has no row, so it opens an
/// instance made at open.
pub const LLAMA_ATTN: Instance = Instance {
    name: "llama_attn",
    key: Key {
        attn: AttnAxes {
            row: LFM3_ATTN.key.attn.row,
            n_head: 32,
            n_kv: 8,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: true,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-llama-attn"),
    opens: false,
    own_kernels: false,
};

/// A flash row of this backend's kernels at `head` values: one threadgroup of
/// `group` SIMD groups a key head, no window, sinks or value multiplier, the
/// kernel the row's `at` names.
const fn flash_row(head: u32, group: u32, at: &'static str) -> GqaInst {
    GqaInst {
        head,
        value: head,
        pack: group,
        group: shape::GroupRule::One,
        window: false,
        sinks: false,
        value_scale: false,
        at,
    }
}

/// Qwen3.6's shape with the attention layers of Qwen3-1.7B: 16 heads over 8
/// key heads of 128 values turned whole by NEOX pairs after the q and k head
/// norms (two query heads a key head), a plain query. The kernel gate's row of
/// a group of two at head 128; every other axis is the one its clauses have a
/// fixture for. A file of Qwen3-0.6B or Qwen3-1.7B selects this row's flash
/// ([`Key::of`]); its dense FFN has no row, so it opens an instance made at
/// open.
pub const QWEN3_ATTN_GQA2: Instance = Instance {
    name: "qwen3_attn_gqa2",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                128,
                2,
                "metal/kernels/attention.metal (two SIMD groups a key head)",
            ),
            n_head: 16,
            n_kv: 8,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: true,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-qwen3-attn-gqa2"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention layers of Llama-3.2-3B: 24 heads over 8
/// key heads of 128 values turned whole, no q/k head norm and the rope pairing
/// neighbours (three query heads a key head). The kernel gate's row of a group
/// of three at head 128; every other axis is the one its clauses have a
/// fixture for. A file of Llama-3.2-3B selects this row's flash ([`Key::of`]);
/// its dense FFN has no row, so it opens an instance made at open.
pub const LLAMA_ATTN_GQA3: Instance = Instance {
    name: "llama_attn_gqa3",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                128,
                3,
                "metal/kernels/attention.metal (three SIMD groups a key head)",
            ),
            n_head: 24,
            n_kv: 8,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: true,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-llama-attn-gqa3"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention layers of Llama-3.2-1B: 32 heads over 8
/// key heads of 64 values turned whole, no q/k head norm and the rope pairing
/// neighbours (four query heads a key head). The kernel gate's row of the
/// head-64 axis, where a lane holds two values; every other axis is the one
/// its clauses have a fixture for. A file of Llama-3.2-1B selects this row's
/// flash ([`Key::of`]); its dense FFN has no row, so it opens an instance made
/// at open.
pub const LLAMA_ATTN_H64: Instance = Instance {
    name: "llama_attn_h64",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                64,
                4,
                "metal/kernels/attention.metal (four SIMD groups a key head, two values a lane)",
            ),
            n_head: 32,
            n_kv: 8,
            rot: 64,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: true,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-llama-attn-h64"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention flash of Qwen2.5-14B: 40 heads over 8
/// key heads of 128 values turned whole, five query heads a key head, with
/// no q/k head norm and the NEOX halves. A threadgroup of the 8 key heads'
/// five SIMD groups is 1280 threads, past the thread limit the split flash
/// declares its maximum for, so this row runs the kernel the compiler
/// allocates alone. The kernel gate's row of a group of five at head 128.
pub const NEOX_ATTN_GQA5: Instance = Instance {
    name: "neox_attn_gqa5",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                128,
                5,
                "metal/kernels/attention.metal (five SIMD groups a key head)",
            ),
            n_head: 40,
            n_kv: 8,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-neox-attn-gqa5"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention flash of Qwen2.5-1.5B: 12 heads over 2
/// key heads of 128 values turned whole, six query heads a key head, with
/// no q/k head norm and the NEOX halves. The kernel gate's row of a group
/// of six at head 128.
pub const NEOX_ATTN_GQA6: Instance = Instance {
    name: "neox_attn_gqa6",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                128,
                6,
                "metal/kernels/attention.metal (six SIMD groups a key head)",
            ),
            n_head: 12,
            n_kv: 2,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-neox-attn-gqa6"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention flash of Qwen2.5-7B: 28 heads over 4
/// key heads of 128 values turned whole, seven query heads a key head, with
/// no q/k head norm and the NEOX halves. The kernel gate's row of a group
/// of seven at head 128.
pub const NEOX_ATTN_GQA7: Instance = Instance {
    name: "neox_attn_gqa7",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                128,
                7,
                "metal/kernels/attention.metal (seven SIMD groups a key head)",
            ),
            n_head: 28,
            n_kv: 4,
            rot: 128,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-neox-attn-gqa7"),
    opens: false,
    own_kernels: false,
};

/// Qwen3.6's shape with the attention flash of Qwen2.5-0.5B: 14 heads over 2
/// key heads of 64 values turned whole, seven query heads a key head and two
/// values a lane, with no q/k head norm and the NEOX halves. The kernel gate's
/// row of a group of seven at head 64.
pub const NEOX_ATTN_H64_GQA7: Instance = Instance {
    name: "neox_attn_h64_gqa7",
    key: Key {
        attn: AttnAxes {
            row: flash_row(
                64,
                7,
                "metal/kernels/attention.metal (seven SIMD groups a key head, two values a lane)",
            ),
            n_head: 14,
            n_kv: 2,
            rot: 64,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: false,
        },
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-neox-attn-h64-gqa7"),
    opens: false,
    own_kernels: false,
};

/// Inkling 2 Mini's shape: 24 query heads over 8 key heads of 128 values, a
/// relative-position bias attention that folds a per-query sink and gathers a
/// learned bias row by key distance, a window a layer's launch names, no rope
/// at all (the entries never read a rope table), the output gate one value a
/// channel on a projection of its own (`OutGate::Proj`, a kernel of this
/// backend rather than an axis the flash reads), and 128 sigmoid-biased
/// experts of 1152 values at the top 8 over a hidden of 2304. The flash row
/// is this backend's own, as LFM3's is: the decode attention's kernel
/// refuses a row with sinks and no bias path exists, so the family's flash
/// is `metal/kernels/rel_flash.metal`, compiled at the group of three.
///
/// The family brings its own kernels ([`Instance::own_kernels`]): the shared
/// decode flash, router and experts refuse its sinks, its biased sigmoid rule
/// and its expert width of 1152, so its unit compiles them at their
/// unlaunched axes and its session (`arch::inkling2`) launches its own — the
/// rel-bias flash, the normed mix, the loop controller, the residual short
/// conv, the qk clip epilogue, the NVFP4 mat-vec, the sigmoid router and the
/// situ pair (`kernels::inkling2`), which read the family's geometry — and
/// the shared ones it takes carry their shapes in launch words. Its FFN axis's
/// router row is the shape table's own 128-expert top-8
/// [`RouterBody::BiasedSigmoid`] row.
pub const INKLING2_MINI: Instance = Instance {
    name: "inkling2_mini",
    key: Key {
        hidden: 2304,
        ffn: FfnAxes::Routed(MoeAxes {
            // The table's own 128-expert top-8 sigmoid row.
            router: shape::router_row_k(RouterBody::BiasedSigmoid, 128, 8),
            top_k: 8,
            expert_ff: 1152,
        }),
        attn: AttnAxes {
            row: GqaInst {
                head: 128,
                value: 128,
                pack: GROUP,
                group: shape::GroupRule::One,
                window: true,
                sinks: true,
                value_scale: false,
                at: "metal/kernels/rel_flash.metal (a bias row, a per-query \
                      sink column, a window word)",
            },
            n_head: 24,
            n_kv: 8,
            rot: 0,
            q_gate: false,
            head_gate: false,
            qk_norm: false,
            norm_pairs: false,
        },
        delta: None,
    },
    host_feature: None,
    opens: true,
    own_kernels: true,
};

/// Query heads a key head of Inkling 2's attention.
const GROUP: u32 = 3;

/// Qwen4-35B-A3B's shape (`qwen4exp`): identical router, experts, GQA and
/// delta head geometry to [`QWEN35MOE_A3B`], with a sigmoid delta output gate.
pub const QWEN4_35B_A3B: Instance = Instance {
    name: "qwen4_35b_a3b",
    key: Key {
        delta: Some(QWEN4_GDN),
        ..QWEN35MOE_A3B.key
    },
    host_feature: Some("host-qwen4-35b-a3b"),
    opens: false,
    own_kernels: false,
};

/// Every instance `build.rs` writes and compiles. A shape with no row here
/// is compiled at open when every kernel family takes its geometry
/// ([`select`]), from the source; a row here is the route to its metallib
/// (its router row in the shape table first).
pub const REGISTERED: &[Instance] = &[
    QWEN35MOE_A3B,
    QWEN4_35B_A3B,
    QWEN3MOE_A3B,
    QWEN35MOE_GDN48,
    QWEN35MOE_GQA6,
    QWEN35MOE_GQA4,
    LFM3_ATTN,
    LLAMA_ATTN,
    QWEN3_ATTN_GQA2,
    LLAMA_ATTN_GQA3,
    LLAMA_ATTN_H64,
    NEOX_ATTN_GQA5,
    NEOX_ATTN_GQA6,
    NEOX_ATTN_GQA7,
    NEOX_ATTN_H64_GQA7,
    INKLING2_MINI,
];

/// The name of an instance made at open for a shape no row registers. No
/// registered instance has it.
pub const UNREGISTERED: &str = "unregistered";

/// A shape no instance registers (no row of [`REGISTERED`] has a dense FFN: a dense file opens an
/// instance made at open) that the e2e gate holds all the same: the gate's row of this name opens a
/// real folder in its stored bits (a four-layer cut of it, or the whole folder where it is small, as
/// LFM3-1.7B's), every layer kind of the folder in it, and holds its logits to the frozen reference's in
/// f32 and its server clauses to the plain session's (`gate_metal_qwen35moe_e2e --row NAME`). A cut and
/// the whole folder read one [`Key`]: a key holds the axes of a layer, not its count. The row opens the
/// file and fails when the key of what it opened is not this entry's, so an entry here is the shape the
/// gate ran and no other. The key holds no weight type: `bits` says which one the row ran, and a start
/// names it beside the row, so a folder of another width reads that the shape was checked at this one.
///
/// A row does not check every path of a server: the clauses that skip on it or fail on it are this
/// entry's too ([`Gated::not_passing`]), and a start names them beside the row (PIN(2026-12-08): the
/// first table said a row "checked" a shape whose restore clauses skipped, and whose prompt-cache
/// clause was red). The gate holds the entry to its own run: a full run of the row ends in the clause
/// `gated`, red where a clause that does not pass is not named here, or one named here passes
/// ([`Gated::agrees_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gated {
    /// The `--row` of `gate_metal_qwen35moe_e2e`.
    pub row: &'static str,
    pub key: Key,
    /// The width of the folder's projection weights the row opened.
    pub bits: u8,
    /// The row opens the whole folder, not a four-layer cut of it.
    pub whole: bool,
    /// The gate's MTP clauses ([`MTP_CLAUSES`]) run on this row: its gate run names a sidecar folder
    /// (`--mtp SIDECAR`). Where it is false they skip because the gate names none for the row, not
    /// because none exists (the hub lists `Qwen3.5-4B-MTP-4bit` and `Qwen3.5-9B-MTP-4bit`, read
    /// 2026-12-08): the draft is not checked on that row.
    pub mtp: bool,
    /// The verify pass serves the row's file, so the lookup draft's clauses ([`LOOKUP_CLAUSES`]) and
    /// the restore clauses ([`RESTORE_CLAUSES`]) run. Where it is false `--draft lookup` is refused at
    /// the start, and they skip.
    pub lookup: bool,
    /// The other clauses of the row's gate that skip on it, by name.
    pub skips: &'static [&'static str],
    /// The clauses that fail on it at its last run (the row is red until they pass).
    pub red: &'static [&'static str],
}

/// The clauses of the e2e gate that say nothing of a path a server walks: a row skips them for what its
/// file lacks (a router, a prepared split, a deep pin), and a start does not name them.
pub const INSTRUMENT: &[&str] = &["p_profile", "m_mlx_folder", "m_logits_deep"];

/// The clauses over a recurrent store (a delta layer's state, a conv ring). A row whose file holds none
/// skips them and a start does not name them; on a recurrent row (`Row::recurrent`) they pass, so a skip
/// there is a disagreement ([`Gated::agrees_with`]).
pub const NO_STORE: &[&str] = &["q_state", "q_mark", "q_mark_cut"];

/// The gate's clauses over the MTP draft.
pub const MTP_CLAUSES: &[&str] = &["v_mtp", "v_mtp_serve", "v_mtp_point", "k_cache_mtp"];

/// The gate's clauses over the verify pass and the lookup draft.
pub const LOOKUP_CLAUSES: &[&str] = &[
    "v_forced",
    "v_count",
    "v_segments",
    "v_lookup",
    "v_lookup_serve",
    "v_cut",
    "k_cache_lookup",
];

/// The gate's clauses over a sequence saved and restored beside a draft.
pub const RESTORE_CLAUSES: &[&str] = &[
    "v_restore_serve",
    "v_restore_to_plain",
    "v_restore_from_plain",
];

/// The paths a start names for the clauses that do not pass, and the clauses of each, in the order a
/// start prints them.
const PATHS: &[(&str, &[&str])] = &[
    (
        "the prompt cache, cache files and slot files through the server's routes",
        &["k_cache"],
    ),
    ("the lookup draft", LOOKUP_CLAUSES),
    (
        "a slot or cache file restored beside a draft",
        RESTORE_CLAUSES,
    ),
    ("the MTP draft", MTP_CLAUSES),
    (
        "several slots that take the session in turns",
        &["v_slots_turns"],
    ),
];

impl Gated {
    /// Every clause of the row's gate that does not pass on it, with whether it fails (`true`) or
    /// skips: the families its flags turn off, the clauses named in `skips`, and those in `red`.
    #[must_use]
    pub fn not_passing(&self) -> Vec<(&'static str, bool)> {
        let mut out: Vec<(&'static str, bool)> = Vec::new();
        if !self.mtp {
            out.extend(MTP_CLAUSES.iter().map(|c| (*c, false)));
        }
        if !self.lookup {
            out.extend(LOOKUP_CLAUSES.iter().map(|c| (*c, false)));
            out.extend(RESTORE_CLAUSES.iter().map(|c| (*c, false)));
        }
        out.extend(self.skips.iter().map(|c| (*c, false)));
        out.extend(self.red.iter().map(|c| (*c, true)));
        out
    }

    /// What a start says this row does not check: each path with the clauses of it that do not pass,
    /// by name (`name [red]` where the clause fails). `None` where every clause that matters passes.
    #[must_use]
    pub fn not_checked(&self) -> Option<String> {
        let all = self.not_passing();
        let groups: Vec<String> = PATHS
            .iter()
            .filter_map(|(path, clauses)| {
                let names: Vec<String> = all
                    .iter()
                    .filter(|(name, _)| clauses.contains(name))
                    .map(|(name, red)| {
                        if *red {
                            format!("{name} [red]")
                        } else {
                            (*name).to_owned()
                        }
                    })
                    .collect();
                (!names.is_empty()).then(|| format!("{path} ({})", names.join(", ")))
            })
            .collect();
        (!groups.is_empty()).then(|| groups.join("; "))
    }

    /// Holds the row's entry to a full run of its gate: `observed` is every clause of the run that did
    /// not pass, with whether it failed. Clauses of [`INSTRUMENT`] are no path of a server, those of
    /// [`NO_STORE`] are left out where the row holds no recurrent store (`recurrent` false: the file has
    /// none to walk), and the MTP clauses are left out of both sides where no sidecar was named
    /// (`sidecar` false), as a row with one runs them only then. `Ok` says what agreed.
    ///
    /// # Errors
    /// Names each clause the entry and the run disagree on: one that does not pass and is not named
    /// here as it ended, and one named here that passes or ends the other way.
    pub fn agrees_with(
        &self,
        observed: &[(&str, bool)],
        sidecar: bool,
        recurrent: bool,
    ) -> Result<String, String> {
        let keep = |name: &str| {
            !INSTRUMENT.contains(&name)
                && (recurrent || !NO_STORE.contains(&name))
                && (sidecar || !MTP_CLAUSES.contains(&name))
        };
        let want: Vec<(&str, bool)> = self
            .not_passing()
            .into_iter()
            .filter(|(name, _)| keep(name))
            .collect();
        let seen: Vec<(&str, bool)> = observed
            .iter()
            .copied()
            .filter(|(name, _)| keep(name))
            .collect();
        let word = |red: bool| if red { "fails" } else { "skips" };
        let mut off: Vec<String> = Vec::new();
        for (name, red) in &seen {
            if !want.contains(&(*name, *red)) {
                off.push(format!(
                    "{name} {} and `GATED` row {} does not say so",
                    word(*red),
                    self.row
                ));
            }
        }
        for (name, red) in &want {
            if !seen.contains(&(*name, *red)) {
                off.push(format!(
                    "`GATED` row {} says {name} {} and it does not",
                    self.row,
                    word(*red)
                ));
            }
        }
        if off.is_empty() {
            Ok(format!(
                "the clauses that do not pass are the ones the start names: {}",
                self.not_checked().unwrap_or_else(|| "none".to_owned())
            ))
        } else {
            Err(off.join("; "))
        }
    }
}

/// An entry of a four-layer cut of a 4-bit folder whose verify pass serves it, with no MTP sidecar and
/// every other clause passing; a row says what it differs by.
const fn cut4(row: &'static str, key: Key) -> Gated {
    Gated {
        row,
        key,
        bits: 4,
        whole: false,
        mtp: false,
        lookup: true,
        skips: &[],
        red: &[],
    }
}

/// The key of Qwen3.5's dense trunk at `hidden` values and a dense SwiGLU of `ff`: 16 heads over 4 key
/// heads of 256 values with the gated query ([`QWEN35MOE_GQA4`]'s attention) beside the gated delta
/// net of 32 value heads ([`QWEN35_GDN`]).
const fn qwen35_dense(hidden: u32, ff: u32) -> Key {
    Key {
        hidden,
        ffn: FfnAxes::Dense { ff },
        attn: QWEN35MOE_GQA4.key.attn,
        delta: Some(QWEN35_GDN),
    }
}

/// The key of a dense Qwen3 (a group of four over 8 key heads of 128 values, a head norm, the NEOX
/// pairs: the flash row of [`LLAMA_ATTN`]'s group and width, with the norm and the NEOX halves) at
/// `hidden` values and `ff`.
const fn qwen3_dense(hidden: u32, ff: u32) -> Key {
    Key {
        hidden,
        ffn: FfnAxes::Dense { ff },
        attn: AttnAxes {
            qk_norm: true,
            norm_pairs: false,
            ..LLAMA_ATTN.key.attn
        },
        delta: None,
    }
}

/// The shapes the e2e gate holds on a real folder, by row. A file whose key is one of these says so at
/// its start ([`shape_note`]) in place of "no gate checked its output". Each entry's key was proved by
/// its row's open on the second Mac (`clause open`), and a unit test reads each one off the layer
/// description of its folder's config.
///
/// - `qwen35d4`, `kestrel`: Qwen3.5-4B (hidden 2560, ff 9216, the head the embedding table) and the
///   Kestrel-4B-Coder fine-tune of it, which has its tensor table to the byte: one key, two rows, as
///   the weights' values are no axis of a key and a fine-tune's logits are its own. The cuts are
///   `qwen35d4-mlx` and `kestrel-mlx`. Both run every restore clause (the 4B row skipped two until
///   the clauses held the save to the positions the server's walk leaves, which are one more than the
///   request's ids where the last draft pass keeps an id past its last, 2026-12-08).
/// - `qwen35d9`, `qwen35d9q8`: Qwen3.5-9B (hidden 4096, ff 12288, a head of its own) at 4 and at 8
///   bits: one key, two rows, as the weights' type is no axis of a key and reaches different
///   mat-vec and GEMM kernels. The cuts are `qwen35d9-mlx` and `qwen35d9q8-mlx`. The 4-bit row skips the
///   three restore clauses and the 8-bit row the two prompt-cache clauses (`row.rs`'s
///   `QWEN35D9_SKIPS`, `QWEN35D9Q8_SKIPS`): the pair covers the shape, neither covers its folder.
/// - `qwen2`: Qwen2.5-Coder-7B-Instruct (hidden 3584, ff 18944, 28 heads over 4 of 128 with a
///   bias on q, k and v, no head norm, the NORM pairing the folder's map gives the rope): the cut is
///   `qwen2-mlx`. The verify pass does not serve it, so its lookup and restore clauses skip.
/// - `qwen38d`: Qwen3.8-27B (hidden 5120, ff 17408, three delta layers of 48 value heads and an
///   attention layer of 24 heads over 4 of 256 with the gated query); `qwen3` and `qwen3t`: Qwen3-8B
///   (4096, 12288) and Qwen3-4B-Instruct-2507 (2560, 9728), 32 heads over 8 of 128 with a head norm;
///   `llama`: Llama-3.1-8B-Instruct (4096, 14336, 32 over 8 of 128, no head norm, NORM pairs); `lfm3`:
///   LFM3-1.7B (2048, 7680), a short conv beside its attention layers, on the whole folder. The
///   rows predate this table (2026-12-08 adds them, so that no verified shape's start says that no
///   gate checked it). Llama's and LFM3's verify pass does not serve them; Qwen3's two restore clauses,
///   red on main before this table (the save held 160 positions where the walk held 159: the gate's
///   request walk let a draft pass keep an id past the request's last), pass since that walk was
///   fixed (2026-12-08), so no row is `red`. `qwen38d` runs its MTP clauses
///   where the sidecar folder is there (`just lab-metal-e2e`), and skips `v_slots_turns`: its cut
///   picks the same ids for both prompts (`row.rs`).
pub const GATED: &[Gated] = &[
    cut4("qwen35d4", qwen35_dense(2560, 9216)),
    cut4("kestrel", qwen35_dense(2560, 9216)),
    Gated {
        skips: RESTORE_CLAUSES,
        ..cut4("qwen35d9", qwen35_dense(4096, 12288))
    },
    Gated {
        bits: 8,
        skips: &["k_cache", "k_cache_lookup"],
        ..cut4("qwen35d9q8", qwen35_dense(4096, 12288))
    },
    Gated {
        lookup: false,
        ..cut4(
            "qwen2",
            Key {
                hidden: 3584,
                ffn: FfnAxes::Dense { ff: 18944 },
                // The MLX folder's map turns the rope as GGUF's NORM pairing (`RopeMode::NormTail`),
                // which the open reads off the file: the first run of this row refused the NEOX axes
                // (2026-12-08), so the entry holds the axes the folder opens at.
                attn: AttnAxes {
                    norm_pairs: true,
                    ..NEOX_ATTN_GQA7.key.attn
                },
                delta: None,
            },
        )
    },
    Gated {
        mtp: true,
        skips: &["v_slots_turns"],
        ..cut4(
            "qwen38d",
            Key {
                hidden: 5120,
                ffn: FfnAxes::Dense { ff: 17_408 },
                attn: QWEN35MOE_GQA6.key.attn,
                delta: Some(GDN_48),
            },
        )
    },
    cut4("qwen3", qwen3_dense(4096, 12_288)),
    cut4("qwen3t", qwen3_dense(2560, 9_728)),
    Gated {
        lookup: false,
        ..cut4(
            "llama",
            Key {
                hidden: 4096,
                ffn: FfnAxes::Dense { ff: 14_336 },
                attn: LLAMA_ATTN.key.attn,
                delta: None,
            },
        )
    },
    Gated {
        whole: true,
        lookup: false,
        ..cut4(
            "lfm3",
            Key {
                hidden: 2048,
                ffn: FfnAxes::Dense { ff: 7680 },
                attn: LFM3_ATTN.key.attn,
                delta: None,
            },
        )
    },
];

/// The rows of the e2e gate that hold a file of `key`: every entry of [`GATED`] with this key (two
/// rows of one key hold the same shape over two sets of weights).
pub fn gated_rows(key: &Key) -> impl Iterator<Item = &'static Gated> {
    GATED.iter().filter(move |g| g.key == *key)
}

/// The gated entry of the row `name`.
#[must_use]
pub fn gated(name: &str) -> Option<&'static Gated> {
    GATED.iter().find(|g| g.row == name)
}

/// What a start says of the shape it opened, when it is not a registered instance's: for a shape no
/// row of [`GATED`] holds, that no gate checked its output; for one that is held, the rows that
/// checked it, at the width of weights each ran and what each opened, then for each row the paths
/// whose clauses skip or fail on it, by name ([`Gated::not_checked`]): a row "checked" a shape only
/// where its clauses passed. A registered instance says nothing.
#[must_use]
pub fn shape_note(instance: &Instance) -> Option<String> {
    if instance.name != UNREGISTERED {
        return None;
    }
    let rows: Vec<&Gated> = gated_rows(&instance.key).collect();
    let named = |g: &Gated| format!("{} ({}-bit)", g.row, g.bits);
    // What each row does not check, a sentence a row.
    let gaps = rows
        .iter()
        .filter_map(|g| {
            g.not_checked()
                .map(|gap| format!("Not checked on row {}: {gap}", named(g)))
        })
        .collect::<Vec<_>>();
    let gaps = if gaps.is_empty() {
        String::new()
    } else {
        format!(". {}", gaps.join(". "))
    };
    // A key's rows open alike: a unit test holds that every row of a key agrees on `whole`.
    Some(match rows.as_slice() {
        [] => format!(
            "metal: {instance}: no registered instance holds this shape, so no gate checked its output"
        ),
        [g] => format!(
            "metal: {instance}: no registered instance holds this shape; the e2e gate's row {} checked it, on {}{gaps}",
            named(g),
            if g.whole {
                "the whole folder"
            } else {
                "a four-layer cut of its folder"
            }
        ),
        rows => format!(
            "metal: {instance}: no registered instance holds this shape; the e2e gate's rows {} checked it, on {}{gaps}",
            rows.iter()
                .map(|g| named(g))
                .collect::<Vec<_>>()
                .join(" and "),
            if rows[0].whole {
                "their whole folders"
            } else {
                "four-layer cuts of their folders"
            }
        ),
    })
}

/// The instance the host is written at: the launches' grids and the
/// buffers' lengths read its axes as constants (`kernels::*_geom`), so the
/// kernels refuse a library of any other (`Kernels::with_geometry`). A
/// build picks it by feature: Qwen3.6's by default, Qwen3-30B-A3B's under
/// `host-qwen3moe-a3b`, the 48-value-head delta net's under
/// `host-qwen35moe-gdn48`, the six-query-head group's under
/// `host-qwen35moe-gqa6`, the four-query-head group's under `host-qwen35moe-gqa4`,
/// the windowed, per-head gated head-128 attention's under `host-lfm3-attn`,
/// the norm-free neighbour-paired head-128 attention's under `host-llama-attn`
/// (a group of four), `host-llama-attn-gqa3` (three) and, at head 64,
/// `host-llama-attn-h64` (four), the head-normed NEOX head-128 attention of two
/// query heads a key head under `host-qwen3-attn-gqa2`, and the norm-free NEOX
/// attention of Qwen2 under `host-neox-attn-gqa5`, `host-neox-attn-gqa6` and
/// `host-neox-attn-gqa7` (head 128, groups of five, six and seven) and
/// `host-neox-attn-h64-gqa7` (head 64, seven).
#[cfg(not(any(
    feature = "host-qwen3moe-a3b",
    feature = "host-qwen4-35b-a3b",
    feature = "host-qwen35moe-gdn48",
    feature = "host-qwen35moe-gqa6",
    feature = "host-qwen35moe-gqa4",
    feature = "host-lfm3-attn",
    feature = "host-llama-attn",
    feature = "host-qwen3-attn-gqa2",
    feature = "host-llama-attn-gqa3",
    feature = "host-neox-attn-gqa5",
    feature = "host-neox-attn-gqa6",
    feature = "host-neox-attn-gqa7",
    feature = "host-llama-attn-h64",
    feature = "host-neox-attn-h64-gqa7"
)))]
pub const HOST: Instance = QWEN35MOE_A3B;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-qwen35moe-gqa6")]
pub const HOST: Instance = QWEN35MOE_GQA6;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-qwen35moe-gqa4")]
pub const HOST: Instance = QWEN35MOE_GQA4;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-lfm3-attn")]
pub const HOST: Instance = LFM3_ATTN;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-llama-attn")]
pub const HOST: Instance = LLAMA_ATTN;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-qwen3-attn-gqa2")]
pub const HOST: Instance = QWEN3_ATTN_GQA2;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-llama-attn-gqa3")]
pub const HOST: Instance = LLAMA_ATTN_GQA3;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-llama-attn-h64")]
pub const HOST: Instance = LLAMA_ATTN_H64;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-neox-attn-gqa5")]
pub const HOST: Instance = NEOX_ATTN_GQA5;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-neox-attn-gqa6")]
pub const HOST: Instance = NEOX_ATTN_GQA6;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-neox-attn-gqa7")]
pub const HOST: Instance = NEOX_ATTN_GQA7;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-neox-attn-h64-gqa7")]
pub const HOST: Instance = NEOX_ATTN_H64_GQA7;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-qwen3moe-a3b")]
pub const HOST: Instance = QWEN3MOE_A3B;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-qwen4-35b-a3b")]
pub const HOST: Instance = QWEN4_35B_A3B;

/// The instance the host is written at (see the default build's).
#[cfg(feature = "host-qwen35moe-gdn48")]
pub const HOST: Instance = QWEN35MOE_GDN48;

impl Key {
    /// The routed axes; none for a dense FFN.
    #[must_use]
    pub const fn routed(&self) -> Option<MoeAxes> {
        match self.ffn {
            FfnAxes::Routed(m) => Some(m),
            FfnAxes::Dense { .. } => None,
        }
    }

    /// Whether the FFN is dense.
    #[must_use]
    pub const fn is_dense(&self) -> bool {
        matches!(self.ffn, FfnAxes::Dense { .. })
    }
}

impl Instance {
    /// The delta axes this instance's delta kernels are compiled at: its
    /// own, or [`DELTA_UNLAUNCHED`] when its files have no delta layer.
    #[must_use]
    pub const fn delta_built(&self) -> DeltaAxes {
        match self.key.delta {
            Some(d) => d,
            None => DELTA_UNLAUNCHED,
        }
    }

    /// The routed axes this instance's router kernels are compiled at: its
    /// own, or [`ROUTER_UNLAUNCHED`] when its files have a dense FFN or its
    /// family brings its own kernels.
    #[must_use]
    pub const fn router_built(&self) -> MoeAxes {
        match self.ffn_built() {
            FfnAxes::Routed(m) => m,
            FfnAxes::Dense { .. } => ROUTER_UNLAUNCHED,
        }
    }

    /// The FFN axes this instance's router and expert kernels are compiled
    /// at: its own, or [`ROUTER_UNLAUNCHED`]'s routed axes when its family
    /// brings its own kernels.
    #[must_use]
    pub const fn ffn_built(&self) -> FfnAxes {
        if self.own_kernels {
            FfnAxes::Routed(ROUTER_UNLAUNCHED)
        } else {
            self.key.ffn
        }
    }

    /// The attention axes this instance's decode flash is compiled at: its
    /// own, or [`ATTN_UNLAUNCHED`] when its family brings its own kernels.
    #[must_use]
    pub const fn attn_built(&self) -> AttnAxes {
        if self.own_kernels {
            ATTN_UNLAUNCHED
        } else {
            self.key.attn
        }
    }
}

impl fmt::Display for Instance {
    /// A registered instance by its name, an unregistered one by its shape.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.name == UNREGISTERED {
            write!(f, "an unregistered shape ({})", self.key)
        } else {
            f.write_str(self.name)
        }
    }
}

/// Why a file has no instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The shape table has no row for a layer: its own refusal.
    Row { layer: usize, why: ShapeRefused },
    /// A layer of a kind no instance compiles.
    Kind { layer: usize, what: &'static str },
    /// A layer whose axes are not those of the earlier layers of its kind:
    /// an instance compiles each kind at one shape.
    Layers { layer: usize, what: &'static str },
    /// No layer of a kind every instance compiles: an FFN or attention.
    Missing { what: &'static str },
    /// The file's axes are no registered instance's.
    NoInstance { key: Key },
    /// The file's axes are no registered instance's, and a kernel cannot take
    /// them, so there is nothing to compile. The key is boxed: it would make
    /// every `Refused` as large as the key.
    Geometry { key: Box<Key>, why: KernelRefused },
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hidden {}; ", self.hidden)?;
        match &self.ffn {
            FfnAxes::Routed(m) => write!(
                f,
                "router {:?} of {} experts{}, top {}, expert ff {}",
                m.router.body,
                m.router.experts,
                if m.router.rule.gated {
                    " and a gated shared expert"
                } else {
                    ""
                },
                m.top_k,
                m.expert_ff,
            )?,
            FfnAxes::Dense { ff } => write!(f, "a dense FFN of ff {ff}")?,
        }
        let a = &self.attn;
        write!(
            f,
            "; attention {}/{} heads of {} (value {}), rope {}{}{}{}; ",
            a.n_head,
            a.n_kv,
            a.row.head,
            a.row.value,
            a.rot,
            if a.q_gate {
                ", a gated query"
            } else if a.head_gate {
                ", a per-head output gate"
            } else {
                ""
            },
            if a.qk_norm { "" } else { ", no head norm" },
            if a.norm_pairs { ", NORM pairs" } else { "" },
        )?;
        match &self.delta {
            Some(d) => write!(
                f,
                "delta {} value heads of {}, conv {}",
                d.value_heads, d.head_cols, d.conv_taps
            ),
            None => f.write_str("no delta layer"),
        }
    }
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refused::Row { layer, why } => write!(f, "layer {layer}: {why}"),
            Refused::Kind { layer, what } => {
                write!(f, "layer {layer}: {what}, which no instance compiles")
            }
            Refused::Layers { layer, what } => write!(
                f,
                "layer {layer}: its {what} is not an earlier layer's; an instance compiles one"
            ),
            Refused::Missing { what } => {
                write!(f, "no {what} layer; every instance compiles one")
            }
            Refused::NoInstance { key } => {
                write!(f, "no instance is built for {key}; the instances are")?;
                for (i, inst) in REGISTERED.iter().enumerate() {
                    let sep = if i == 0 { " " } else { "; " };
                    write!(f, "{sep}{} ({})", inst.name, inst.key)?;
                }
                Ok(())
            }
            Refused::Geometry { key, why } => {
                write!(
                    f,
                    "no instance is built for {key}, and no kernel takes it: {why}"
                )
            }
        }
    }
}

impl std::error::Error for Refused {}

/// Sets `slot` to `axes`, or holds it to the earlier layer's.
fn agree<T: PartialEq>(
    slot: &mut Option<T>,
    axes: T,
    layer: usize,
    what: &'static str,
) -> Result<(), Refused> {
    match slot {
        None => {
            *slot = Some(axes);
            Ok(())
        }
        Some(s) if *s == axes => Ok(()),
        Some(_) => Err(Refused::Layers { layer, what }),
    }
}

/// The flash rows the registered instances compile (a row of
/// [`Instance::own_kernels`] compiles the unlaunched axes, not its own), in the order
/// [`shape::select_gqa_in`] prefers them: a row of one block a group ahead of
/// a packed row, a wider pack ahead of a narrower, each row once. The shape
/// table's own rows ([`shape::GQA`]) are the card's; a row here is a kernel
/// of this backend.
fn served_rows() -> Vec<GqaInst> {
    let mut rows: Vec<GqaInst> = Vec::new();
    for inst in REGISTERED.iter().filter(|i| !i.own_kernels) {
        let row = inst.key.attn.row;
        if !rows.contains(&row) {
            rows.push(row);
        }
    }
    rows.sort_by_key(|r| {
        (
            r.group == shape::GroupRule::Packs,
            core::cmp::Reverse(r.pack),
        )
    });
    rows
}

/// Synthesize a dynamic Metal GQA flash row when no pre-registered row matches,
/// for any shape Metal's parameterized attention kernels support (`head ∈ {64, 128, 256}`,
/// `value_dim == head`, `gqa ∈ 1..=8`, no sinks/select/value_scale, with or without window).
/// [`Geometry::check`] (`attention_geom::holds`) still enforces every kernel invariant.
fn dynamic_gqa_row(g: &models::Gqa) -> Option<GqaInst> {
    if g.head_dim != g.value_dim
        || !matches!(g.head_dim, 64 | 128 | 256)
        || g.kv_heads == 0
        || !g.heads.is_multiple_of(g.kv_heads)
        || g.sinks
        || g.select.is_some()
        || g.value_scale.is_some()
    {
        return None;
    }
    let gqa = g.heads / g.kv_heads;
    if !(1..=8).contains(&gqa) {
        return None;
    }
    Some(GqaInst {
        head: g.head_dim,
        value: g.value_dim,
        pack: gqa,
        group: shape::GroupRule::One,
        window: g.window.is_some(),
        sinks: false,
        value_scale: false,
        at: "metal dynamic attention",
    })
}

/// Synthesize a dynamic Metal router row when no static CUDA router row matches,
/// for any routed MoE whose scoring rule Metal's router kernel implements
/// (`Score::Softmax`, no bias, `RouterNorm::SelectedSum`).
/// [`Geometry::check`] (`router_geom::holds` + `experts_geom::holds`) still
/// enforces every kernel invariant.
fn dynamic_router_row(m: &models::Moe) -> Option<RouterInst> {
    let rule = MoeShape::of(m).rule;
    if !matches!(rule.score, models::Score::Softmax)
        || rule.bias
        || !matches!(rule.norm, models::RouterNorm::SelectedSum)
        || m.top_k == 0
        || m.experts < m.top_k
    {
        return None;
    }
    Some(RouterInst {
        body: if rule.gated {
            RouterBody::Qwen35moe
        } else {
            RouterBody::Softmax
        },
        rule,
        norm_arg: false,
        experts: m.experts,
        top_k_min: m.top_k,
        top_k_max: m.top_k,
        at: "metal dynamic router",
    })
}

impl Key {
    /// The axes of a file of `hidden` values a row whose layers are
    /// `layers`: each routed layer's router row through the shape table's
    /// own lookup ([`shape::select_router`]), each attention layer's flash
    /// row from the rows the registered instances compile
    /// ([`shape::select_gqa_in`]), the rest as the description states them. A
    /// short conv layer has no axis. A file's layers are all routed or all
    /// dense: an instance compiles one FFN.
    ///
    /// # Errors
    ///
    /// [`Refused`] naming the layer when no flash row of this backend serves
    /// it, the shape table has no router row for it, it is of a kind no
    /// instance compiles, or its axes are not the earlier layers' of its
    /// kind; and naming the kind when the file has no FFN or no attention
    /// layer. A file of no delta layer has no delta axes.
    pub fn of<'a>(
        hidden: u32,
        layers: impl IntoIterator<Item = (&'a Mixer, &'a Ffn)>,
    ) -> Result<Key, Refused> {
        let (mut ffn_axes, mut attn, mut delta) = (None, None, None);
        let flash = served_rows();
        for (layer, (mixer, ffn)) in layers.into_iter().enumerate() {
            match mixer {
                Mixer::Gqa(g) => {
                    if g.out_gate == OutGate::Proj {
                        return Err(Refused::Kind {
                            layer,
                            what: "an attention output gate of a value a channel on its own \
                                   projection",
                        });
                    }
                    let row = match shape::select_gqa_in(&flash, AttnShape::of(g)) {
                        Ok(row) => row,
                        Err(why) => dynamic_gqa_row(g).ok_or(Refused::Row { layer, why })?,
                    };
                    let axes = AttnAxes {
                        row,
                        n_head: g.heads,
                        n_kv: g.kv_heads,
                        rot: g.rope.dims,
                        q_gate: g.out_gate == OutGate::Packed,
                        head_gate: g.out_gate == OutGate::ProjHead,
                        qk_norm: g.qk_norm,
                        // GGUF's NORM pairing; IMROPE turns as NEOX does at a
                        // text-only position, which is every position here.
                        norm_pairs: matches!(g.rope.mode, RopeMode::NormTail),
                    };
                    agree(&mut attn, axes, layer, "attention")?;
                }
                Mixer::ShortConv(_) => {}
                Mixer::DeltaRule(d)
                    if matches!(
                        d.kind,
                        DeltaKind::Gdn {
                            gate: GdnGate::Silu | GdnGate::Sigmoid,
                            ..
                        }
                    ) =>
                {
                    let sigmoid_gate = matches!(
                        d.kind,
                        DeltaKind::Gdn {
                            gate: GdnGate::Sigmoid,
                            ..
                        }
                    );
                    let axes = DeltaAxes {
                        value_heads: d.v_heads,
                        head_cols: d.d,
                        conv_taps: d.conv,
                        sigmoid_gate,
                    };
                    agree(&mut delta, axes, layer, "gated delta net")?;
                }
                Mixer::DeltaRule(_) => {
                    return Err(Refused::Kind {
                        layer,
                        what: "a delta rule other than the gated delta net with a SiLU or sigmoid gate",
                    });
                }
                other => {
                    return Err(Refused::Kind {
                        layer,
                        what: other.what(),
                    });
                }
            }
            let axes = match ffn {
                Ffn::Moe(m) => {
                    let router = match shape::select_router(MoeShape::of(m)) {
                        Ok(row) => row,
                        Err(why) => dynamic_router_row(m).ok_or(Refused::Row { layer, why })?,
                    };
                    FfnAxes::Routed(MoeAxes {
                        router,
                        top_k: m.top_k,
                        expert_ff: m.expert_ff,
                    })
                }
                Ffn::Dense { ff, .. } => FfnAxes::Dense { ff: *ff },
            };
            agree(&mut ffn_axes, axes, layer, "FFN")?;
        }
        Ok(Key {
            hidden,
            ffn: ffn_axes.ok_or(Refused::Missing { what: "FFN" })?,
            attn: attn.ok_or(Refused::Missing { what: "attention" })?,
            delta,
        })
    }
}

/// The registered instance of `key`.
///
/// # Errors
///
/// [`Refused::NoInstance`] naming `key` and every registered instance when
/// none has it: never the nearest row.
pub fn of_key(key: Key) -> Result<&'static Instance, Refused> {
    registered(&key).ok_or(Refused::NoInstance { key })
}

/// The registered instance of `key`, if any.
fn registered(key: &Key) -> Option<&'static Instance> {
    REGISTERED.iter().find(|inst| inst.key == *key)
}

/// The instances made at open, one per key: a cache, so a key selected twice
/// in a process (the plan's check, then the open's) is one instance for the
/// life of the process.
static OPENED: Mutex<Vec<&'static Instance>> = Mutex::new(Vec::new());

/// The instance a file of `key` runs: the registered instance of its key,
/// else an instance made at open when every kernel family takes the key's
/// geometry ([`Geometry::check`]). The library of an instance made at open
/// is compiled from the source.
///
/// # Errors
///
/// [`Refused::Geometry`] naming the kernel family, the axis and its value
/// when a kernel cannot take the geometry: never the nearest row.
pub fn open_key(key: Key) -> Result<&'static Instance, Refused> {
    if let Some(inst) = registered(&key) {
        return Ok(inst);
    }
    let made = Instance {
        name: UNREGISTERED,
        key,
        host_feature: None,
        opens: true,
        own_kernels: false,
    };
    Geometry::of(&made)
        .check()
        .map_err(|why| Refused::Geometry {
            key: Box::new(key),
            why,
        })?;
    let mut opened = OPENED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(inst) = opened.iter().find(|inst| inst.key == key) {
        return Ok(inst);
    }
    let inst: &'static Instance = Box::leak(Box::new(made));
    opened.push(inst);
    Ok(inst)
}

/// The instance a file described by `spec` runs ([`Key::of`], [`open_key`]).
///
/// # Errors
///
/// [`Refused`] when the file's shape has no row in the shape table, is of a
/// kind no kernel runs, or has a geometry no kernel takes.
pub fn select(spec: &ModelSpec) -> Result<&'static Instance, Refused> {
    open_key(Key::of(
        spec.hidden,
        spec.layers.iter().map(|l| (&l.mixer, &l.ffn)),
    )?)
}

#[cfg(test)]
mod tests {
    use models::shape::{Refusal, Shape};
    use models::{
        Act, DeltaRule, GdnGate, Gqa, KHeadMap, Moe, Rope, RopeMode, Router, RouterNorm, Score,
        Shared, ShortConv,
    };

    use super::*;

    /// A Qwen3.6-35B-A3B attention layer, as its reader describes it.
    fn gqa(heads: u32, kv_heads: u32, head_dim: u32, rot: u32) -> Mixer {
        gqa_gated(heads, kv_heads, head_dim, rot, OutGate::Packed)
    }

    /// An attention layer of `out_gate`.
    fn gqa_gated(heads: u32, kv_heads: u32, head_dim: u32, rot: u32, out_gate: OutGate) -> Mixer {
        gqa_axes(
            heads,
            kv_heads,
            head_dim,
            rot,
            out_gate,
            RopeMode::Neox,
            true,
        )
    }

    /// An attention layer of `out_gate`, rope mode and head norm: the axes a
    /// description states that [`Key::of`] reads.
    fn gqa_axes(
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        rot: u32,
        out_gate: OutGate,
        mode: RopeMode,
        qk_norm: bool,
    ) -> Mixer {
        Mixer::Gqa(Gqa {
            heads,
            kv_heads,
            head_dim,
            value_dim: head_dim,
            rope: Rope {
                mode,
                dims: rot,
                base: 10_000_000.0,
                yarn: None,
                factors: false,
            },
            qk_norm,
            o_norm: false,
            out_gate,
            select: None,
            window: None,
            sinks: false,
            value_scale: None,
        })
    }

    fn gdn(v_heads: u32) -> Mixer {
        Mixer::DeltaRule(DeltaRule {
            kind: DeltaKind::Gdn {
                khead_map: KHeadMap::Tiled,
                gate: GdnGate::Silu,
            },
            k_heads: 16,
            v_heads,
            d: 128,
            conv: 4,
        })
    }

    /// A routed FFN of `experts` softmax-normalized experts, a gated shared
    /// expert when `shared`.
    fn moe(experts: u32, top_k: u32, expert_ff: u32, shared: bool) -> Ffn {
        Ffn::Moe(Moe {
            experts,
            top_k,
            expert_ff,
            latent: None,
            pre_exp_norm: false,
            post_exp_norm: None,
            sum_norm: false,
            act: Act::SwiGlu { limit: None },
            router: Router {
                score: Score::Softmax,
                bias: false,
                norm: RouterNorm::SelectedSum,
                scale: 1.0,
                hash: false,
                groups: None,
            },
            shared: shared.then_some(Shared {
                ff: expert_ff,
                act: Act::SwiGlu { limit: None },
                sigmoid_gate: true,
                out_norm: None,
            }),
        })
    }

    /// A dense SwiGLU FFN of `ff` values.
    fn dense_ffn(ff: u32) -> Ffn {
        Ffn::Dense {
            ff,
            act: Act::SwiGlu { limit: None },
        }
    }

    /// Qwen3.6's four kinds of layer as its fixture keeps them: delta,
    /// attention, delta, attention.
    fn qwen36() -> Vec<(Mixer, Ffn)> {
        let ffn = || moe(256, 8, 512, true);
        vec![
            (gdn(32), ffn()),
            (gqa(16, 2, 256, 64), ffn()),
            (gdn(32), ffn()),
            (gqa(16, 2, 256, 64), ffn()),
        ]
    }

    /// Qwen3-30B-A3B's layers as its fixture keeps them: four of plain
    /// head-128 attention over 128 routed experts and no shared one.
    fn qwen3_30b() -> Vec<(Mixer, Ffn)> {
        (0..4)
            .map(|_| {
                (
                    gqa_gated(32, 4, 128, 128, OutGate::None),
                    moe(128, 8, 768, false),
                )
            })
            .collect()
    }

    fn key(hidden: u32, layers: &[(Mixer, Ffn)]) -> Result<Key, Refused> {
        Key::of(hidden, layers.iter().map(|(m, f)| (m, f)))
    }

    #[test]
    fn the_registered_rows_are_the_shape_tables() {
        for inst in REGISTERED {
            let m = inst
                .key
                .routed()
                .expect("a registered row is a routed FFN's");
            let s = MoeShape {
                rule: m.router.rule,
                experts: m.router.experts,
                top_k: m.top_k,
            };
            assert_eq!(
                shape::select_router(s),
                Ok(m.router),
                "{}: the router row is the one the table selects at its picks",
                inst.name
            );
            assert_ne!(
                inst.name, UNREGISTERED,
                "the name is an instance made at open's"
            );
            let named = REGISTERED.iter().filter(|i| i.name == inst.name).count();
            let keyed = REGISTERED.iter().filter(|i| i.key == inst.key).count();
            assert_eq!(
                (named, keyed),
                (1, 1),
                "{}: one row a name and a key",
                inst.name
            );
        }
        assert!(
            REGISTERED.contains(&HOST),
            "the host's instance is registered"
        );
        // A row of a family that brings its own kernels is no build's host:
        // the host's shims are the shared kernels' geometry.
        let hosts: Vec<&Instance> = REGISTERED.iter().filter(|i| !i.own_kernels).collect();
        for inst in REGISTERED.iter().filter(|i| i.own_kernels) {
            assert!(
                inst.host_feature.is_none() && *inst != HOST,
                "{}: a row of its family's own kernels hosts no build",
                inst.name
            );
        }
        let features: Vec<_> = hosts.iter().map(|i| i.host_feature).collect();
        for (i, f) in features.iter().enumerate() {
            assert!(
                !features[..i].contains(f),
                "{}: one build a host instance",
                hosts[i].name
            );
        }
        let manifest = include_str!("../Cargo.toml");
        for f in features.iter().flatten() {
            assert!(
                manifest.lines().any(|l| l.starts_with(&format!("{f} = "))),
                "{f}: a feature of this crate"
            );
        }
    }

    #[test]
    fn each_shape_selects_its_instance() {
        assert_eq!(
            key(2048, &qwen36()).and_then(of_key),
            Ok(&QWEN35MOE_A3B),
            "Qwen3.6's layers"
        );
        assert_eq!(
            key(2048, &qwen3_30b()).and_then(of_key),
            Ok(&QWEN3MOE_A3B),
            "Qwen3-30B-A3B's layers"
        );
        let gdn48: Vec<_> = qwen36()
            .into_iter()
            .map(|(m, f)| match m {
                Mixer::DeltaRule(_) => (gdn(48), f),
                _ => (m, f),
            })
            .collect();
        assert_eq!(
            key(2048, &gdn48).and_then(of_key),
            Ok(&QWEN35MOE_GDN48),
            "Qwen3.6's layers with 48 delta value heads"
        );
        assert_eq!(QWEN3MOE_A3B.key.delta, None, "no delta layer");
        assert_eq!(
            QWEN3MOE_A3B.delta_built(),
            QWEN35MOE_A3B.delta_built(),
            "an instance of no delta layer compiles the delta kernels at Qwen3.6's axes"
        );
        // A gated query on Qwen3-30B's attention, or its 30B layers with a
        // gated shared expert: no instance.
        let mut gated = qwen3_30b();
        gated[2].0 = gqa_gated(32, 4, 128, 128, OutGate::Packed);
        let got = key(2048, &gated);
        assert_eq!(
            got,
            Err(Refused::Layers {
                layer: 2,
                what: "attention"
            }),
            "one gated layer among plain ones"
        );
        let all_gated: Vec<_> = qwen3_30b()
            .into_iter()
            .map(|(_, f)| (gqa_gated(32, 4, 128, 128, OutGate::Packed), f))
            .collect();
        let got = key(2048, &all_gated).and_then(of_key);
        let Err(e @ Refused::NoInstance { .. }) = &got else {
            panic!("a gated head-128 query: {got:?}");
        };
        assert!(
            e.to_string().contains("a gated query; no delta layer"),
            "{e}"
        );
    }

    #[test]
    fn a_shape_with_no_instance_is_refused_by_name() {
        let layers = qwen36();
        let got = key(2048, &layers).and_then(of_key);
        assert_eq!(
            got,
            Ok(&QWEN35MOE_A3B),
            "Qwen3.6's layers select its instance"
        );

        // Every axis an instance compiles, moved alone: no instance, named.
        let wide = layers
            .iter()
            .map(|(m, _)| (m.clone(), moe(256, 8, 768, true)))
            .collect::<Vec<_>>();
        let narrow = layers
            .iter()
            .map(|(m, f)| match m {
                Mixer::Gqa(_) => (gqa(16, 2, 256, 128), f.clone()),
                _ => (m.clone(), f.clone()),
            })
            .collect::<Vec<_>>();
        let delta = layers
            .iter()
            .map(|(m, f)| match m {
                Mixer::DeltaRule(_) => (gdn(64), f.clone()),
                _ => (m.clone(), f.clone()),
            })
            .collect::<Vec<_>>();
        // Qwen3-30B-A3B's attention: the head-128 row of eight, which the
        // table has and no instance compiles.
        let head128 = layers
            .iter()
            .map(|(m, f)| match m {
                Mixer::Gqa(_) => (gqa(32, 4, 128, 128), f.clone()),
                _ => (m.clone(), f.clone()),
            })
            .collect::<Vec<_>>();
        for (case, hidden, layers, names) in [
            ("hidden", 4096, &layers, "hidden 4096;"),
            ("expert ff", 2048, &wide, "expert ff 768;"),
            ("rope", 2048, &narrow, "rope 128,"),
            ("delta heads", 2048, &delta, "delta 64 value heads"),
            ("head 128", 2048, &head128, "attention 32/4 heads of 128"),
        ] {
            let got = key(hidden, layers).and_then(of_key);
            let Err(e @ Refused::NoInstance { .. }) = &got else {
                panic!("{case}: {got:?} is not the named refusal");
            };
            let text = e.to_string();
            assert!(
                text.starts_with("no instance is built for")
                    && text.contains(names)
                    && text.contains(QWEN35MOE_A3B.name),
                "{case}: {text}"
            );
        }

        // PIN(2026-12-08): A 128-expert gated Softmax router moved from `Refusal::RouterWidth`
        // to `dynamic_router_row` (validated by `Geometry::check()`), so mixing it with 256-expert
        // layer 0 now refuses as a layer FFN mismatch instead of a missing static CUDA table row.
        let mut mixed_moe = layers.clone();
        mixed_moe[1].1 = moe(128, 8, 768, true);
        assert_eq!(
            key(2048, &mixed_moe),
            Err(Refused::Layers {
                layer: 1,
                what: "FFN"
            }),
            "two routed FFN shapes in one file"
        );
        // A router rule no Metal kernel or static table row serves (Softmax with
        // selection bias) is still refused at the layer that asked.
        let mut no_row = layers.clone();
        if let Ffn::Moe(m) = &mut no_row[1].1 {
            m.router.bias = true;
        }
        let got = key(2048, &no_row);
        let Err(Refused::Row { layer: 1, why }) = &got else {
            panic!("a biased softmax router: {got:?}");
        };
        assert!(
            matches!(why.shape, Shape::Moe(_))
                && got
                    .as_ref()
                    .unwrap_err()
                    .to_string()
                    .starts_with("layer 1: router"),
            "{why}"
        );
        let mut odd = layers.clone();
        odd[3].0 = gqa(16, 4, 256, 64);
        assert_eq!(
            key(2048, &odd),
            Err(Refused::Layers {
                layer: 3,
                what: "attention"
            }),
            "two attention shapes in one file"
        );
        let no_delta: Vec<_> = layers
            .iter()
            .filter(|(m, _)| matches!(m, Mixer::Gqa(_)))
            .cloned()
            .collect();
        let got = key(2048, &no_delta).and_then(of_key);
        let Err(e @ Refused::NoInstance { key: refused }) = &got else {
            panic!("Qwen3.6's attention with no delta layer: {got:?}");
        };
        assert!(
            refused.delta.is_none()
                && e.to_string()
                    .contains("of 256 (value 256), rope 64, a gated query; no delta layer"),
            "a file of no delta layer: {e}"
        );
        let delta_only: Vec<_> = layers
            .iter()
            .filter(|(m, _)| matches!(m, Mixer::DeltaRule(_)))
            .cloned()
            .collect();
        assert_eq!(
            key(2048, &delta_only),
            Err(Refused::Missing { what: "attention" }),
            "a file of no attention layer"
        );
        let mut dense = layers;
        dense[2].1 = dense_ffn(512);
        assert_eq!(
            key(2048, &dense),
            Err(Refused::Layers {
                layer: 2,
                what: "FFN"
            }),
            "a dense layer among routed ones: an instance compiles one FFN"
        );
    }

    /// Qwen3.8-27B's four kinds of layer as its fixture keeps them: three
    /// delta layers of 48 value heads and one attention layer of 24 heads over
    /// 4, each with a dense FFN of 17,408 values.
    fn qwen38_27b() -> Vec<(Mixer, Ffn)> {
        let mut layers: Vec<(Mixer, Ffn)> = (0..3).map(|_| (gdn(48), dense_ffn(17_408))).collect();
        layers.push((gqa(24, 4, 256, 64), dense_ffn(17_408)));
        layers
    }

    #[test]
    fn a_dense_file_is_one_ffn_axis_and_opens_an_instance_made_at_open() {
        let layers = qwen38_27b();
        let key = key(5120, &layers).expect("the shape table has its rows");
        assert_eq!(key.ffn, FfnAxes::Dense { ff: 17_408 });
        assert!(key.is_dense() && key.routed().is_none());
        assert!(of_key(key).is_err(), "no row registers a dense FFN");
        let text = key.to_string();
        assert!(
            text.starts_with("hidden 5120; a dense FFN of ff 17408; attention 24/4 heads of 256"),
            "{text}"
        );
        let opened = open_key(key).expect("every kernel takes the 27B's geometry");
        assert_eq!(opened.name, UNREGISTERED);
        assert_eq!(opened.key, key);
        let g = Geometry::of(opened);
        assert_eq!(g.check(), Ok(()));
        let e = g.experts;
        assert_eq!(
            (e.slots, e.routed_ids, e.has_shared, e.k, e.dense),
            (1, 1, false, 17_408, true),
            "one slot, expert 0, no shared slot"
        );
        assert_eq!(
            opened.router_built(),
            QWEN35MOE_A3B.router_built(),
            "an instance of a dense FFN compiles the router kernels at Qwen3.6's axes"
        );
        // Every routed row keeps the geometry it had: none is dense.
        for inst in REGISTERED {
            assert!(!Geometry::of(inst).experts.dense, "{}", inst.name);
        }
    }

    #[test]
    fn a_routed_layer_among_dense_ones_is_refused_by_name() {
        let mut layers = qwen38_27b();
        layers[1].1 = moe(256, 8, 512, true);
        assert_eq!(
            key(5120, &layers),
            Err(Refused::Layers {
                layer: 1,
                what: "FFN"
            }),
            "a routed layer among dense ones"
        );
        layers[1].1 = dense_ffn(8192);
        assert_eq!(
            key(5120, &layers),
            Err(Refused::Layers {
                layer: 1,
                what: "FFN"
            }),
            "two dense widths in one file"
        );
    }

    #[test]
    fn a_layer_the_kernels_read_otherwise_is_refused_by_name() {
        // The key records a query gate as present or absent; a gate on a
        // projection of its own is neither.
        let own: Vec<_> = qwen3_30b()
            .into_iter()
            .map(|(_, f)| (gqa_gated(32, 4, 128, 128, OutGate::Proj), f))
            .collect();
        assert_eq!(
            key(2048, &own),
            Err(Refused::Kind {
                layer: 0,
                what: "an attention output gate of a value a channel on its own projection"
            })
        );
        // Mixing SiLU and Sigmoid delta gates across layers is refused as a
        // layer mismatch, and a grouped key-head map is refused by kind.
        let mut sigmoid = qwen36();
        sigmoid[0].0 = Mixer::DeltaRule(DeltaRule {
            kind: DeltaKind::Gdn {
                khead_map: KHeadMap::Tiled,
                gate: GdnGate::Sigmoid,
            },
            k_heads: 16,
            v_heads: 32,
            d: 128,
            conv: 4,
        });
        assert_eq!(
            key(2048, &sigmoid),
            Err(Refused::Layers {
                layer: 2,
                what: "gated delta net",
            })
        );
        let mut kda = qwen36();
        kda[0].0 = Mixer::DeltaRule(DeltaRule {
            kind: DeltaKind::KdaFullGate {
                gate: models::KdaGate::Softplus,
            },
            k_heads: 16,
            v_heads: 32,
            d: 128,
            conv: 4,
        });
        assert_eq!(
            key(2048, &kda),
            Err(Refused::Kind {
                layer: 0,
                what: "a delta rule other than the gated delta net with a SiLU or sigmoid gate"
            })
        );
    }

    #[test]
    fn a_shape_no_row_registers_opens_when_every_kernel_takes_it() {
        for inst in REGISTERED {
            assert_eq!(
                *open_key(inst.key).expect("a registered key opens"),
                *inst,
                "{}: a registered key opens its row",
                inst.name
            );
        }
        // Qwen3.6's layers at another hidden width: no row, and the kernels
        // take it.
        let wide = key(4096, &qwen36()).expect("the shape table has its rows");
        assert!(of_key(wide).is_err(), "no row has hidden 4096");
        let opened = open_key(wide).expect("every kernel takes hidden 4096");
        assert_eq!(opened.name, UNREGISTERED);
        assert_eq!(opened.key, wide);
        assert_eq!(opened.host_feature, None);
        assert!(
            core::ptr::eq(opened, open_key(wide).expect("opens again")),
            "one instance a key"
        );
        assert!(
            opened
                .to_string()
                .starts_with("an unregistered shape (hidden 4096;"),
            "{opened}"
        );
        assert_eq!(Geometry::of(opened).check(), Ok(()));
    }

    #[test]
    fn a_shape_no_kernel_takes_is_refused_by_name() {
        // Hidden 3136 is no multiple of the router's 1024.
        let odd = key(3136, &qwen36()).expect("the shape table has its rows");
        let got = open_key(odd);
        let Err(Refused::Geometry { key, why }) = &got else {
            panic!("hidden 3136: {got:?}");
        };
        assert_eq!(**key, odd);
        assert_eq!(
            (why.kernel, why.axis, why.value.as_str()),
            ("router", "hidden", "3136")
        );
        let text = got.unwrap_err().to_string();
        assert!(
            text.starts_with("no instance is built for hidden 3136;")
                && text.ends_with(
                    "router: hidden is 3136; it must be a multiple of 1024 \
                     (a float4 a lane over 256 threads)"
                ),
            "{text}"
        );
    }

    /// LFM3-1.7B's attention layer: 16 heads over 4 of 128 values, NeoX over
    /// the whole head, an output gate of a value a head from a projection of
    /// its own. A sliding layer cuts a window and turns at its own θ; a full
    /// layer's rope divides by the file's factors.
    fn lfm3_attention(sliding: bool) -> Mixer {
        Mixer::Gqa(Gqa {
            heads: 16,
            kv_heads: 4,
            head_dim: 128,
            value_dim: 128,
            rope: Rope {
                mode: RopeMode::Neox,
                dims: 128,
                base: if sliding { 10_000.0 } else { 1_000_000.0 },
                yarn: None,
                factors: !sliding,
            },
            qk_norm: true,
            o_norm: false,
            out_gate: OutGate::ProjHead,
            select: None,
            window: sliding.then_some(256),
            sinks: false,
            value_scale: None,
        })
    }

    /// LFM3-1.7B's layers as its reader describes them: two short convs, a
    /// full attention layer, a short conv, a sliding one, each over a dense
    /// FFN of 7680 values.
    fn lfm3() -> Vec<(Mixer, Ffn)> {
        let conv = || Mixer::ShortConv(ShortConv { taps: 7 });
        [
            conv(),
            conv(),
            lfm3_attention(false),
            conv(),
            lfm3_attention(true),
        ]
        .into_iter()
        .map(|m| (m, dense_ffn(7680)))
        .collect()
    }

    /// LFM3-1.7B's layers select this backend's flash row for it: a short conv
    /// layer has no axis, the full and the sliding attention layers agree on
    /// one (the window and the rope's factors are a layer's, not the row's),
    /// and the row is `LFM3_ATTN`'s, named by its kernel's file. No row
    /// registers the dense FFN beside it, so the key opens an instance made at
    /// open. Mutant: `Key::of` keeps the refusals of the per-head gate, of
    /// rope factors or of a short conv, or selects over `shape::GQA`.
    #[test]
    fn lfm3_layers_select_the_lfm3_attn_row_and_open_an_instance_made_at_open() {
        let layers = lfm3();
        let k = key(2048, &layers).expect("this backend's rows serve LFM3's attention");
        assert_eq!(k.attn.row, LFM3_ATTN.key.attn.row);
        assert_eq!(k.attn, LFM3_ATTN.key.attn);
        assert!(k.attn.head_gate && !k.attn.q_gate);
        assert!(
            k.attn.row.window && k.attn.row.at.starts_with("metal/kernels/attention.metal"),
            "{}",
            k.attn.row.at
        );
        assert_eq!(k.ffn, FfnAxes::Dense { ff: 7680 });
        assert_eq!(k.delta, None);
        assert!(of_key(k).is_err(), "no row registers a dense FFN");
        let opened = open_key(k).expect("every kernel takes LFM3's geometry");
        assert_eq!(opened.name, UNREGISTERED);
        assert_eq!(opened.key, k);
        assert!(opened.opens);
        let g = Geometry::of(opened);
        assert_eq!(g.check(), Ok(()));
        assert_eq!(
            (g.experts.slots, g.experts.k, g.experts.dense),
            (1, 7680, true),
            "one dense slot of the file's ff"
        );
        // The short convs alone have no attention layer to select a row for.
        let conv_only: Vec<_> = layers
            .iter()
            .filter(|(m, _)| matches!(m, Mixer::ShortConv(_)))
            .cloned()
            .collect();
        assert_eq!(
            key(2048, &conv_only),
            Err(Refused::Missing { what: "attention" })
        );
    }

    /// Each registered instance's attention shape selects its own flash row:
    /// the order the rows are preferred in picks the pack of four for four
    /// query heads a key head and the pack of two for six, as the card's table
    /// does. Mutant: `served_rows` sorts the packed rows by ascending pack.
    #[test]
    fn each_registered_attention_selects_its_own_row() {
        // A row of a family that brings its own kernels serves no file
        // through `Key::of` (`inkling2s_router_row_is_the_tables`).
        for inst in REGISTERED.iter().filter(|i| !i.own_kernels) {
            let a = inst.key.attn;
            let gate = if a.q_gate {
                OutGate::Packed
            } else if a.head_gate {
                OutGate::ProjHead
            } else {
                OutGate::None
            };
            // The pairing of a head norm's axes: NEOX for the normed rows,
            // and the pairing the row states where it norms none.
            let mode = if a.norm_pairs {
                RopeMode::NormTail
            } else {
                RopeMode::Neox
            };
            let layers = vec![(
                gqa_axes(a.n_head, a.n_kv, a.row.head, a.rot, gate, mode, a.qk_norm),
                dense_ffn(512),
            )];
            let got = key(inst.key.hidden, &layers).expect("a registered row's own shape");
            assert_eq!(got.attn, a, "{}", inst.name);
        }
    }

    /// A dense Llama's layers select the head-128 group-4 flash row with the
    /// no-norm, neighbour-paired axes ([`LLAMA_ATTN`]'s attention), and the
    /// file's key opens an instance made at open at them: no row registers a
    /// dense FFN. Mutant: `Key::of` reading the q/k norm or the rope mode of
    /// no layer.
    #[test]
    fn llama_layers_select_the_norm_free_neighbour_paired_row() {
        let llama = |mode: RopeMode, qk_norm: bool| {
            let layers: Vec<(Mixer, Ffn)> = (0..2)
                .map(|_| {
                    (
                        gqa_axes(32, 8, 128, 128, OutGate::None, mode, qk_norm),
                        dense_ffn(14_336),
                    )
                })
                .collect();
            key(4096, &layers).expect("the description reads")
        };
        let k = llama(RopeMode::NormTail, false);
        assert_eq!(k.attn, LLAMA_ATTN.key.attn);
        assert!(!k.attn.qk_norm && k.attn.norm_pairs);
        assert!(of_key(k).is_err(), "no row registers a dense FFN");
        let opened = open_key(k).expect("every kernel takes Llama's geometry");
        assert_eq!(opened.name, UNREGISTERED);
        assert_eq!(opened.key.attn, LLAMA_ATTN.key.attn);
        // The axes leave the display only where they leave the default, and
        // the refusal names them.
        let text = Refused::NoInstance { key: k }.to_string();
        assert!(
            text.contains(
                "a dense FFN of ff 14336; attention 32/8 heads of 128 (value 128), \
                           rope 128, no head norm, NORM pairs; no delta layer"
            ),
            "{text}"
        );
    }

    /// The gated shapes are the keys their real folders read: the layers of Qwen3.5-4B (three delta
    /// layers and an attention layer over a dense FFN of 9216 at hidden 2560), Qwen3.5-9B (the same at
    /// 12288 and 4096), Qwen2.5-Coder-7B (28 heads over 4 of 128, the NORM pairing the folder's map
    /// gives its rope, no head norm, ff 18944 at 3584), Qwen3.8-27B, Qwen3-8B and Qwen3-4B-2507,
    /// Llama-3.1-8B and LFM3-1.7B select them through `Key::of` (the widths are the committed config
    /// fixtures' under `crates/hf/tests/fixtures/quant-configs`), no registered row holds any of them,
    /// and a row is named once. The 9B's two rows hold one key, the 4B's two rows hold one, and the
    /// rows of one key agree on what they open. Mutant: an entry whose hidden, ff, group, delta or
    /// head-norm axis is edited by one.
    #[test]
    fn the_gated_shapes_are_the_keys_the_real_folders_read() {
        let qwen35 = |hidden: u32, ff: u32| {
            let layers: Vec<(Mixer, Ffn)> = (0..4)
                .map(|l| {
                    let mixer = if l % 4 == 3 {
                        gqa(16, 4, 256, 64)
                    } else {
                        gdn(32)
                    };
                    (mixer, dense_ffn(ff))
                })
                .collect();
            key(hidden, &layers).expect("the description reads")
        };
        let gqa_dense = |hidden: u32, ff: u32, heads: u32, kv: u32, head: u32, mode, qk_norm| {
            let layers: Vec<(Mixer, Ffn)> = (0..4)
                .map(|_| {
                    (
                        gqa_axes(heads, kv, head, head, OutGate::None, mode, qk_norm),
                        dense_ffn(ff),
                    )
                })
                .collect();
            key(hidden, &layers).expect("the description reads")
        };
        let qwen2 = gqa_dense(3584, 18944, 28, 4, 128, RopeMode::NormTail, false);
        let qwen38 = key(5120, &qwen38_27b()).expect("the description reads");
        let lfm3 = key(2048, &lfm3()).expect("the description reads");
        let want = [
            ("qwen35d4", qwen35(2560, 9216)),
            ("kestrel", qwen35(2560, 9216)),
            ("qwen35d9", qwen35(4096, 12288)),
            ("qwen35d9q8", qwen35(4096, 12288)),
            ("qwen2", qwen2),
            ("qwen38d", qwen38),
            (
                "qwen3",
                gqa_dense(4096, 12_288, 32, 8, 128, RopeMode::Neox, true),
            ),
            (
                "qwen3t",
                gqa_dense(2560, 9_728, 32, 8, 128, RopeMode::Neox, true),
            ),
            (
                "llama",
                gqa_dense(4096, 14_336, 32, 8, 128, RopeMode::NormTail, false),
            ),
            ("lfm3", lfm3),
        ];
        assert_eq!(GATED.len(), want.len());
        for (row, k) in want {
            let g = gated(row).unwrap_or_else(|| panic!("{row}: no gated entry"));
            assert_eq!(g.key, k, "{row}");
            assert!(
                of_key(k).is_err(),
                "{row}: no registered row holds a dense FFN"
            );
            let opened = open_key(k).expect("every kernel takes the shape");
            assert_eq!(opened.name, UNREGISTERED, "{row}");
        }
        let mut rows: Vec<&str> = GATED.iter().map(|g| g.row).collect();
        rows.sort_unstable();
        rows.dedup();
        assert_eq!(rows.len(), GATED.len(), "a row is named once");
        let rows = |row: &str| {
            gated_rows(&gated(row).unwrap().key)
                .map(|g| g.row)
                .collect::<Vec<_>>()
        };
        assert_eq!(rows("qwen35d9q8"), ["qwen35d9", "qwen35d9q8"]);
        assert_eq!(rows("kestrel"), ["qwen35d4", "kestrel"]);
        assert_eq!(rows("lfm3"), ["lfm3"]);
        for g in GATED {
            for other in gated_rows(&g.key) {
                assert_eq!(
                    other.whole, g.whole,
                    "{} and {} open alike",
                    g.row, other.row
                );
            }
        }
        assert_eq!(
            gated("qwen35d9q8").map(|g| g.bits),
            Some(8),
            "the 9B's 8-bit row says its width"
        );
        assert_eq!(gated("qwen35d9").map(|g| g.bits), Some(4));
        assert_eq!(gated_rows(&QWEN35MOE_A3B.key).count(), 0);
        let mut other = gated("qwen35d4").unwrap().key;
        other.hidden += 1;
        assert_eq!(
            gated_rows(&other).count(),
            0,
            "one axis off is no gated shape"
        );
        let mut norm = gated("qwen3").unwrap().key;
        norm.attn.qk_norm = false;
        assert_eq!(
            gated_rows(&norm).count(),
            0,
            "Qwen3 without its head norm is no gated shape"
        );
    }

    /// A start's note on the shape it opened: none for a registered instance; for a gated shape the
    /// row that held it (with the width of its weights, and whether it opened a cut or the whole
    /// folder) and, row by row, each path whose clauses skip or fail on that row, by name (PIN(2026-12-08):
    /// the first table said "checked" of rows whose restore or prompt-cache clauses did not pass); the
    /// old words for a shape no row holds. Mutant: the note ignores the gated table, says a gate
    /// checked a shape it does not hold, leaves out the width, or leaves out what a row does not check.
    #[test]
    fn a_start_says_which_row_checked_a_shape_and_what_it_did_not() {
        const MTP: &str = "the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp)";
        const LOOKUP: &str = "the lookup draft (v_forced, v_count, v_segments, v_lookup, v_lookup_serve, v_cut, k_cache_lookup)";
        let note = |row: &str| shape_note(open_key(gated(row).unwrap().key).unwrap());
        assert_eq!(shape_note(&QWEN35MOE_A3B), None);
        let said = note("qwen35d4").expect("an instance made at open says what holds it");
        assert!(
            said.starts_with("metal: an unregistered shape (hidden 2560; a dense FFN of ff 9216;"),
            "{said}"
        );
        assert!(!said.contains("no gate checked"), "{said}");
        let tail = |said: &str| {
            said.split_once("no registered instance holds this shape; ")
                .unwrap()
                .1
                .to_owned()
        };
        assert_eq!(
            tail(&said),
            format!(
                "the e2e gate's rows qwen35d4 (4-bit) and kestrel (4-bit) checked it, on four-layer cuts of their folders. \
                 Not checked on row qwen35d4 (4-bit): {MTP}. \
                 Not checked on row kestrel (4-bit): {MTP}"
            )
        );
        assert_eq!(
            tail(&note("qwen35d9").unwrap()),
            format!(
                "the e2e gate's rows qwen35d9 (4-bit) and qwen35d9q8 (8-bit) checked it, on four-layer cuts of their folders. \
                 Not checked on row qwen35d9 (4-bit): a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); {MTP}. \
                 Not checked on row qwen35d9q8 (8-bit): the prompt cache, cache files and slot files through the server's routes (k_cache); the lookup draft (k_cache_lookup); {MTP}"
            )
        );
        assert_eq!(
            tail(&note("qwen2").unwrap()),
            format!(
                "the e2e gate's row qwen2 (4-bit) checked it, on a four-layer cut of its folder. \
                 Not checked on row qwen2 (4-bit): {LOOKUP}; a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); {MTP}"
            )
        );
        assert_eq!(
            tail(&note("qwen3").unwrap()),
            format!(
                "the e2e gate's row qwen3 (4-bit) checked it, on a four-layer cut of its folder. \
                 Not checked on row qwen3 (4-bit): {MTP}"
            )
        );
        assert_eq!(
            tail(&note("lfm3").unwrap()),
            format!(
                "the e2e gate's row lfm3 (4-bit) checked it, on the whole folder. \
                 Not checked on row lfm3 (4-bit): {LOOKUP}; a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); {MTP}"
            )
        );
        assert_eq!(
            tail(&note("qwen38d").unwrap()),
            "the e2e gate's row qwen38d (4-bit) checked it, on a four-layer cut of its folder. \
             Not checked on row qwen38d (4-bit): several slots that take the session in turns (v_slots_turns)",
            "its MTP clauses pass with the sidecar, so the start does not name them"
        );
        let mut loose = gated("qwen35d4").unwrap().key;
        loose.ffn = FfnAxes::Dense { ff: 9472 };
        let said = shape_note(open_key(loose).unwrap()).expect("a note");
        assert!(said.ends_with("so no gate checked its output"), "{said}");
    }

    /// A gated row's entry is held to the row's own run, and a page holds the same words: every clause
    /// an entry names belongs to a path a start can print, none is named twice, and a full run whose
    /// skipped and failed clauses are exactly the entry's (the instrument clauses aside, the MTP clauses
    /// left out where no sidecar was named) agrees. Mutant: a clause the run skips and the entry lacks,
    /// one the entry names that passes, a skip written as a failure, an MTP clause compared without
    /// its sidecar, or the entry's `lookup` flag turned.
    #[test]
    fn a_gated_entry_agrees_with_the_run_it_describes_and_with_nothing_else() {
        for g in GATED {
            let all = g.not_passing();
            let mut names: Vec<&str> = all.iter().map(|(n, _)| *n).collect();
            names.sort_unstable();
            let before = names.len();
            names.dedup();
            assert_eq!(names.len(), before, "{}: a clause is named twice", g.row);
            for (name, _) in &all {
                assert!(
                    PATHS.iter().any(|(_, clauses)| clauses.contains(name)),
                    "{}: {name} is in no path a start prints",
                    g.row
                );
                assert!(!INSTRUMENT.contains(name), "{}: {name}", g.row);
            }
            // The run: the entry's clauses, and the clauses no path of a server rides on.
            let mut run: Vec<(&str, bool)> = all.clone();
            run.extend(INSTRUMENT.iter().map(|c| (*c, false)));
            g.agrees_with(&run, true, false)
                .unwrap_or_else(|e| panic!("{}: {e}", g.row));
            // A run with no sidecar leaves the MTP clauses out of both sides.
            let no_mtp: Vec<(&str, bool)> = run
                .iter()
                .copied()
                .filter(|(n, _)| !MTP_CLAUSES.contains(n))
                .collect();
            g.agrees_with(&no_mtp, false, false)
                .unwrap_or_else(|e| panic!("{} with no sidecar: {e}", g.row));
            // The same run read as one with a sidecar: its MTP clauses are then missing (or, on a
            // row that runs them, the run has them skip).
            assert_eq!(
                g.agrees_with(&no_mtp, true, false).is_err(),
                !g.mtp,
                "{}: a run with the sidecar names the MTP clauses of a row that has none",
                g.row
            );
            // A clause the entry names that passes is stale.
            if let Some((gone, _)) = all.first() {
                let rest: Vec<(&str, bool)> =
                    run.iter().copied().filter(|(n, _)| n != gone).collect();
                let e = g.agrees_with(&rest, true, false).unwrap_err();
                assert!(
                    e.contains(&format!("says {gone}")) && e.contains("and it does not"),
                    "{e}"
                );
            }
        }
        let d9 = gated("qwen35d9").unwrap();
        // A clause that skips and the entry does not say.
        let mut run = d9.not_passing();
        run.push(("v_cut", false));
        let e = d9.agrees_with(&run, true, false).unwrap_err();
        assert!(
            e.contains("v_cut skips and `GATED` row qwen35d9 does not say so"),
            "{e}"
        );
        // A skip the entry says is a failure, and a failure it says is a skip: an entry with two red
        // clauses (the `qwen3` row's until 2026-12-08; no row is red now) and its own run read the
        // other way round.
        let q3 = Gated {
            red: &["v_restore_serve", "v_restore_to_plain"],
            ..cut4("qwen3", qwen3_dense(4096, 12_288))
        };
        let swapped: Vec<(&str, bool)> = q3
            .not_passing()
            .into_iter()
            .map(|(n, red)| (n, if MTP_CLAUSES.contains(&n) { red } else { !red }))
            .collect();
        assert!(q3.agrees_with(&swapped, true, false).is_err());
        assert!(
            q3.agrees_with(&q3.not_passing(), true, false).is_ok(),
            "the entry's two restore clauses are red"
        );
        // The instrument clauses say nothing: a run that skips them is no disagreement.
        let mut with = d9.not_passing();
        with.push(("p_profile", false));
        assert!(d9.agrees_with(&with, true, false).is_ok());
        // The recurrent-store clauses are no disagreement on a row with no store, and one on a row that has
        // one: there they pass, so a skip is a path the start does not name.
        let mut no_store = d9.not_passing();
        no_store.extend(NO_STORE.iter().map(|c| (*c, false)));
        assert!(d9.agrees_with(&no_store, true, false).is_ok());
        let e = d9.agrees_with(&no_store, true, true).unwrap_err();
        assert!(
            e.contains("q_state skips and `GATED` row qwen35d9 does not say so"),
            "{e}"
        );
    }

    /// The page names what each gate row does not check in the words a start prints: `docs/mac.md`'s
    /// table of the gate's rows has a line a `GATED` entry, with the width its row ran and what it
    /// opened, and the cell is [`Gated::not_checked`] (a row that checks every path says `nothing`).
    /// Mutant: a row left out of the page, or a clause named there that the entry does not name.
    #[test]
    fn the_page_names_what_each_gate_row_does_not_check() {
        let page =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/mac.md"))
                .expect("docs/mac.md");
        for g in GATED {
            let line = page
                .lines()
                .find(|l| l.starts_with(&format!("| `{}` |", g.row)))
                .unwrap_or_else(|| panic!("docs/mac.md: no line for the gate row {}", g.row));
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            assert_eq!(cells[2], format!("{}-bit", g.bits), "{}", g.row);
            assert_eq!(
                cells[3],
                if g.whole {
                    "whole folder"
                } else {
                    "four-layer cut"
                },
                "{}",
                g.row
            );
            match g.not_checked() {
                Some(words) => assert_eq!(cells[4], words, "{}", g.row),
                None => assert!(cells[4].starts_with("nothing"), "{}: {}", g.row, cells[4]),
            }
        }
        let rows = page
            .lines()
            .filter(|l| {
                l.starts_with("| `")
                    && l.contains("-bit |")
                    && (l.contains("| four-layer cut |") || l.contains("| whole folder |"))
            })
            .count();
        assert_eq!(
            rows,
            GATED.len(),
            "the page's table and `GATED` name the same rows"
        );
    }

    /// The dense small models' attention shapes select the row of their own
    /// group and width, and each file's key opens an instance made at open at
    /// them (no row registers a dense FFN): Qwen3-0.6B and Qwen3-1.7B's
    /// 16 heads over 8 of 128 (a group of two, head norms, NEOX), Llama-3.2-3B's
    /// 24 over 8 of 128 (a group of three, NORM pairs, no head norm) and
    /// Llama-3.2-1B's 32 over 8 of 64 (a group of four, a lane of two values).
    /// Mutant: `served_rows` leaves a registered row out, or `Key::of` reads
    /// the rows of the card's table.
    #[test]
    fn the_small_dense_models_select_the_rows_of_their_group_and_width() {
        type Case = (&'static str, Instance, (u32, u32, u32, u32), RopeMode, bool);
        let cases: [Case; 4] = [
            (
                "Qwen3-0.6B",
                QWEN3_ATTN_GQA2,
                (1024, 3072, 16, 128),
                RopeMode::Neox,
                true,
            ),
            (
                "Qwen3-1.7B",
                QWEN3_ATTN_GQA2,
                (2048, 6144, 16, 128),
                RopeMode::Neox,
                true,
            ),
            (
                "Llama-3.2-3B",
                LLAMA_ATTN_GQA3,
                (3072, 8192, 24, 128),
                RopeMode::NormTail,
                false,
            ),
            (
                "Llama-3.2-1B",
                LLAMA_ATTN_H64,
                (2048, 8192, 32, 64),
                RopeMode::NormTail,
                false,
            ),
        ];
        for (name, inst, (hidden, ff, heads, head), mode, qk_norm) in cases {
            let a = inst.key.attn;
            let layers: Vec<(Mixer, Ffn)> = (0..2)
                .map(|_| {
                    (
                        gqa_axes(heads, 8, head, head, OutGate::None, mode, qk_norm),
                        dense_ffn(ff),
                    )
                })
                .collect();
            let k = key(hidden, &layers).expect("this backend's rows serve the attention");
            assert_eq!(k.attn, a, "{name}");
            assert!(of_key(k).is_err(), "{name}: no row registers a dense FFN");
            let opened = open_key(k).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(opened.name, UNREGISTERED, "{name}");
            assert_eq!(opened.key.attn, a, "{name}");
            assert_eq!(Geometry::of(opened).check(), Ok(()), "{name}");
            assert!(
                a.row.at.starts_with("metal/kernels/attention.metal") && !a.row.window,
                "{name}: {}",
                a.row.at
            );
        }
    }

    /// The attention of Qwen2.5 (NEOX pairs, no head norm) selects the flash
    /// row of its group and width and opens an instance made at open at the
    /// rows' own attention axes (no row registers a dense FFN): 40 heads over 8
    /// of 128 (Qwen2.5-14B, a group of five), 12 over 2 (1.5B, six), 28 over 4
    /// (7B, seven) and 14 over 2 of 64 (0.5B, seven at head 64). Mutant:
    /// `served_rows` leaves out the group of five, six or seven, or `Key::of`
    /// reads the rope mode of no layer. A dense FFN launches no router: its
    /// router compiles at `UNLAUNCHED_K`, so the hidden width meets none of
    /// the router's rules.
    #[test]
    fn qwen2_attention_selects_its_row_and_opens_with_the_raw_neox_prologue() {
        const HIDDEN: u32 = 2048;
        let cases = [
            ("Qwen2.5-14B", 40, 8, 128, NEOX_ATTN_GQA5),
            ("Qwen2.5-1.5B", 12, 2, 128, NEOX_ATTN_GQA6),
            ("Qwen2.5-7B", 28, 4, 128, NEOX_ATTN_GQA7),
            ("Qwen2.5-0.5B", 14, 2, 64, NEOX_ATTN_H64_GQA7),
        ];
        for (name, heads, kv, head, inst) in cases {
            let layers = vec![(
                gqa_axes(heads, kv, head, head, OutGate::None, RopeMode::Neox, false),
                dense_ffn(8960),
            )];
            let k = key(HIDDEN, &layers).expect("this backend's rows serve the group");
            assert_eq!(k.attn, inst.key.attn, "{name}");
            assert!(!k.attn.qk_norm && !k.attn.norm_pairs, "{name}");
            assert!(of_key(k).is_err(), "{name}: no row registers a dense FFN");
            let opened = open_key(k).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(opened.name, UNREGISTERED, "{name}");
            assert_eq!(Geometry::of(opened).check(), Ok(()), "{name}");
        }
    }

    /// PIN(2026-12-08): Unregistered GQA groups that Metal's parameterized
    /// attention kernels support (`head ∈ {64, 128, 256}`, `gqa ∈ 1..=8`, e.g.
    /// Llama-2-7B 32/32 MHA and SmolLM2-135M 9/3 head 64) moved from static
    /// `Refusal::GqaGroup` to `dynamic_gqa_row` + `Geometry::check()`, while
    /// unsupported groups (`gqa > 8`) remain refused by name.
    #[test]
    fn dynamic_gqa_groups_supported_by_kernels_open_while_unsupported_refuse() {
        for (hidden, heads, kv, head) in [(4096u32, 32u32, 32u32, 128u32), (576, 9, 3, 64)] {
            let layers = vec![(
                gqa_axes(
                    heads,
                    kv,
                    head,
                    head,
                    OutGate::None,
                    RopeMode::NormTail,
                    false,
                ),
                dense_ffn(1536),
            )];
            let k = key(hidden, &layers).expect("dynamic GQA key");
            let inst = open_key(k).expect("dynamic GQA opens");
            assert_eq!(inst.name, UNREGISTERED);
            assert_eq!(inst.key.attn.n_head, heads);
            assert_eq!(inst.key.attn.n_kv, kv);
            assert_eq!(inst.key.attn.row.pack, heads / kv);
        }
        // Group > 8 is outside Metal's attention kernel limit (PREFILL_ROWS = 8) and refused.
        let wide_group = vec![(
            gqa_axes(16, 1, 128, 128, OutGate::None, RopeMode::NormTail, false),
            dense_ffn(1536),
        )];
        match key(2048, &wide_group) {
            Err(Refused::Row {
                layer: 0,
                why:
                    ShapeRefused {
                        why: Refusal::GqaGroup { group: 16, .. },
                        ..
                    },
            }) => {}
            got => panic!("gqa=16 should be refused, got {got:?}"),
        }
    }

    /// Unsupported head widths (160) and sinks are still refused by name;
    /// windowed layers over supported `(head, gqa)` synthesize a dynamic
    /// windowed key, and arbitrary-expert-count Softmax MoEs synthesize a
    /// dynamic router key validated by `Geometry::check()`.
    #[test]
    fn unsupported_flash_features_refuse_while_windowed_and_dynamic_moe_open() {
        let refused = |layers: &[(Mixer, Ffn)]| match key(2048, layers) {
            Err(Refused::Row { layer: 0, why }) => why.why,
            got => panic!("not a row's refusal at layer 0: {got:?}"),
        };
        let wide: Vec<_> = qwen3_30b()
            .into_iter()
            .map(|(_, f)| (gqa_gated(16, 2, 160, 128, OutGate::None), f))
            .collect();
        // PIN(2026-11-02): head 64 joined the served widths with its row (`llama_attn_h64`).
        assert_eq!(
            refused(&wide),
            Refusal::HeadWidth {
                served: vec![64, 128, 256]
            }
        );
        let edit = |apply: fn(&mut Gqa)| -> Vec<(Mixer, Ffn)> {
            qwen3_30b()
                .into_iter()
                .map(|(mut m, f)| {
                    if let Mixer::Gqa(g) = &mut m {
                        apply(g);
                    }
                    (m, f)
                })
                .collect()
        };
        // PIN(2026-12-08): Windowed attention over a supported (head=128, gqa=8) moved from
        // `Refusal::Window` to `dynamic_gqa_row` because Metal's attention kernels already
        // accept a runtime sliding-window argument (`window: true`) validated by `Geometry::check()`.
        let win_k = key(2048, &edit(|g| g.window = Some(256))).expect("windowed dynamic key");
        assert!(win_k.attn.row.window);
        let win_inst = open_key(win_k).expect("windowed dynamic instance opens");
        assert_eq!(win_inst.name, UNREGISTERED);

        // Sinks are still refused by name (no Metal kernel implements softmax sinks).
        assert_eq!(refused(&edit(|g| g.sinks = true)), Refusal::Sinks);

        // PIN(2026-12-08): Arbitrary Softmax/SelectedSum expert counts (e.g. 64 experts, top-4)
        // moved from static `Refusal::RouterWidth` to `dynamic_router_row` + `Geometry::check()`.
        let moe64 = vec![(
            gqa_gated(16, 2, 128, 128, OutGate::None),
            moe(64, 4, 512, false),
        )];
        let moe_k = key(2048, &moe64).expect("64-expert dynamic key");
        let moe_inst = open_key(moe_k).expect("64-expert dynamic instance opens");
        assert_eq!(moe_inst.name, UNREGISTERED);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dynamic_mha_smollm_and_64exp_moe_compile_on_metal_gpu() {
        use crate::device::MetalDevice;
        use crate::kernels::Kernels;
        use crate::library::Library;

        let device = MetalDevice::open(&LLAMA_ATTN).expect("metal device");
        let cases = [
            // Llama-2-7B MHA (gqa = 1, head = 128)
            (
                4096u32,
                vec![(
                    gqa_axes(32, 32, 128, 128, OutGate::None, RopeMode::NormTail, false),
                    dense_ffn(11008),
                )],
            ),
            // SmolLM2-135M (gqa = 3, head = 64)
            (
                576u32,
                vec![(
                    gqa_axes(9, 3, 64, 64, OutGate::None, RopeMode::NormTail, false),
                    dense_ffn(1536),
                )],
            ),
            // Arbitrary 64-expert top-4 MoE with windowed attention
            (
                2048u32,
                vec![(
                    {
                        let mut m = gqa_gated(16, 2, 128, 128, OutGate::None);
                        if let Mixer::Gqa(g) = &mut m {
                            g.window = Some(256);
                        }
                        m
                    },
                    moe(64, 4, 512, false),
                )],
            ),
        ];
        for (hidden, layers) in cases {
            let k = key(hidden, &layers).expect("dynamic key");
            let inst = open_key(k).expect("dynamic instance");
            let lib = Library::compile(device.handle(), inst).expect("runtime Metal compile");
            Kernels::from_library(&lib).expect("build pipelines from dynamic metallib");
        }
    }

    /// Inkling 2's router row is the table's own 128-expert top-8
    /// `BiasedSigmoid` row, the row the table selects at its picks, and the
    /// attention axes beside it are the family's own flash row, not the
    /// decode attention's. The row is registered and opens its family's
    /// files; its family brings its own kernels, so its unit compiles the
    /// shared flash, router and experts at their unlaunched axes, which the
    /// geometry check takes, and its flash row serves no other file.
    ///
    /// Mutant: `own_kernels: false` on the row (the build compiles the
    /// shared kernels at its sinks and its sigmoid rule, which they refuse).
    /// The inkling2 row's attention axes read through a call, so the test's
    /// assertions are not constants of the row itself.
    fn inkling2_axes() -> AttnAxes {
        INKLING2_MINI.key.attn
    }

    /// The inkling2 row read through a call, for the fields outside its
    /// attention axes.
    fn inkling2_row() -> Instance {
        INKLING2_MINI
    }

    #[test]
    fn inkling2s_router_row_is_the_tables() {
        let m = inkling2_row()
            .key
            .routed()
            .expect("the inkling2 row is a routed FFN's");
        assert!(m.router.runs(m.router.rule), "the row runs its rule");
        let got = shape::select_router(MoeShape {
            rule: m.router.rule,
            experts: m.router.experts,
            top_k: m.top_k,
        })
        .expect("the table carries the row");
        assert_eq!(got, m.router, "the table's selection is the row");
        assert!(REGISTERED.contains(&INKLING2_MINI), "the row is registered");
        let row = inkling2_row();
        assert!(row.own_kernels, "the family brings its own kernels");
        assert_eq!(
            crate::geom::Geometry::of(&row).check(),
            Ok(()),
            "the unit compiles the shared kernels at their unlaunched axes"
        );
        assert_eq!(row.attn_built(), ATTN_UNLAUNCHED);
        assert_eq!(row.router_built(), ROUTER_UNLAUNCHED);
        assert!(
            !served_rows().contains(&row.key.attn.row),
            "its flash row serves no file through Key::of"
        );
        let a = inkling2_axes();
        assert_eq!(
            (a.n_head, a.n_kv, a.row.head, a.rot, a.row.pack),
            (24, 8, 128, 0, 3)
        );
        assert!(a.row.window && a.row.sinks && !a.row.value_scale);
        assert!(!a.q_gate && !a.head_gate && !a.qk_norm && !a.norm_pairs);
        assert_eq!(inkling2_row().key.hidden, 2304);
        assert_eq!((m.top_k, m.expert_ff), (8, 1152));
        assert!(
            inkling2_row().opens,
            "the family's session opens its files at the row"
        );
    }
}
