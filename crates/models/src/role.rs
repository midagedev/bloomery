//! What a tensor does in a decode step.

use std::fmt;

/// What a tensor does in a decode step; the role decides its device.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Role {
    /// Attention, its compressor and its indexer: on the layer's card.
    Attention,
    /// The value and score projections of an indexer that pools its keys, read as Q8_0 planes only:
    /// on the layer's card, an f32 or bf16 one requantized to those planes at load.
    IndexPool,
    /// The per-head key and value matrices of a latent mixer (`attn_k_b`, `attn_v_b`) where a per-head
    /// product reads them as Q8_0 planes only: on the layer's card, an f32 or bf16 one requantized to
    /// those planes at load.
    LatentHeads,
    /// Hyper-connection mixing: on the layer's card.
    HyperConnection,
    /// The down and the up of a hyper-connection mix that goes through a rank bottleneck, read as
    /// Q8_0 planes: on the layer's card, a bf16 or q6_K one requantized to those planes at load. No
    /// file is described with it; a load that asks for the planes gives it to those matrices.
    HyperBottleneck,
    /// The router weight and its selection bias: on the layer's card.
    Router,
    /// The pre-FFN norm: on the layer's card.
    FfnNorm,
    /// The shared expert: on the layer's card.
    SharedExpert,
    /// A dense FFN's gate, up and down (a layer without a router): on the
    /// layer's card.
    DenseFfn,
    /// Engram weights every token reads in full: on the layer's card.
    EngramDense,
    /// An engram gate's gain vectors (`engram_k`, `engram_q`), which the card
    /// multiplies by and no gemv reads: on the layer's card as f32 values,
    /// whatever type the file stores them in.
    EngramGain,
    /// The gate a looped trunk damps a walk by, one row the card dots with the running row: on the
    /// layer's card as f32 values, whatever type the file stores it in.
    DampGate,
    /// An engram table: on NVMe, a few rows gathered per token.
    EngramTable,
    /// The engram's hash constants a publisher stores as tensors
    /// (`engram_{token_map,primes,offsets,multipliers}`): read once from the
    /// header when the hash is built, never loaded.
    EngramHash,
    /// A hash router's token table (`ffn_gate_tid2eid`): on the host, the one
    /// row of expert ids a token's id selects gathered per token.
    HashTable,
    /// A routed expert stack: split by the expert rule between the layer's card and the host.
    RoutedExperts,
    /// The token embedding: on the host, one row gathered per token — or
    /// whole on the first card when the plan's [`Card::token_embedding`] says so.
    TokenEmbedding,
    /// The output head and its norm: on the head card.
    Head,
    /// In the file, never read by text decode: a tensor of the decode graph's
    /// own layers that no step reads.
    Unread,
    /// In the file, never loaded: weights of a graph this engine does not run
    /// (a multi-token-prediction head's `nextn.*`, `*.mtp.*`). Its layer, if
    /// any, may lie past the model's layers; no stage is asked for it.
    Unused,
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Role::Attention => "attn",
            Role::IndexPool => "index_pool",
            Role::LatentHeads => "latent_heads",
            Role::HyperConnection => "hc",
            Role::HyperBottleneck => "hc_bottleneck",
            Role::Router => "router",
            Role::FfnNorm => "ffn_norm",
            Role::SharedExpert => "shexp",
            Role::DenseFfn => "dense_ffn",
            Role::EngramDense => "engram_dense",
            Role::EngramGain => "engram_gain",
            Role::DampGate => "damp_gate",
            Role::EngramTable => "engram_table",
            Role::EngramHash => "engram_hash",
            Role::HashTable => "hash_table",
            Role::RoutedExperts => "routed",
            Role::TokenEmbedding => "token_embd",
            Role::Head => "head",
            Role::Unread => "unread",
            Role::Unused => "unused",
        })
    }
}
