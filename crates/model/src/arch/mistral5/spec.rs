//! The layer pattern and the blocks it states. `hybrid_layer_pattern` is 72 sublayers: `M` (a
//! Gated DeltaProduct mixer) and `*` (a sparse multi-query attention mixer) start a block, and
//! the feed-forward sublayer that follows it, `-` (dense) or `E` (a latent mixture of experts),
//! belongs to it; a mixer followed by another mixer (or by the pattern's end) has no
//! feed-forward block. The checkpoint numbers its tensors by sublayer, with one quirk: a block's
//! mixer tensors and its MoE tensors both sit under the mixer's index (the `E` index holds
//! nothing), while a dense block's feed-forward tensors sit under the `-`'s own index. The
//! header numbers blocks instead ([`super::names`]).

/// A block's token mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// `M`: Gated DeltaProduct, a linear-attention recurrence with several delta updates a token.
    Gdp,
    /// `*`: multi-query attention over the keys a DSA indexer selects.
    Dsa,
}

/// A block's feed-forward part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    /// The block ends with its mixer.
    None,
    /// `-`: squared-ReLU over the hidden row, up and down.
    Dense,
    /// `E`: the routed latent experts and a shared expert.
    Moe,
}

/// One block of the trunk, with the sublayer indices its pattern characters stand at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: Mixer,
    pub ffn: Ffn,
    /// The mixer character's sublayer index.
    pub mixer_at: usize,
    /// The feed-forward character's sublayer index; `None` for [`Ffn::None`].
    pub ffn_at: Option<usize>,
}

impl Block {
    /// The checkpoint's `layers.{n}` that holds the mixer's tensors: the mixer's own sublayer.
    #[must_use]
    pub fn mixer_layer(&self) -> usize {
        self.mixer_at
    }

    /// The checkpoint's `layers.{n}` that holds the feed-forward tensors (and the norm and the
    /// residual connection beside them): a MoE block's under the mixer's index, a dense block's
    /// under the `-`'s own; `None` for a block with no feed-forward part.
    #[must_use]
    pub fn ffn_layer(&self) -> Option<usize> {
        match self.ffn {
            Ffn::None => None,
            Ffn::Moe => Some(self.mixer_at),
            Ffn::Dense => self.ffn_at,
        }
    }
}

/// What a checkpoint `layers.{n}` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    /// The mixer of block `b`, and its MoE tensors if its feed-forward block is one.
    Mixer(usize),
    /// The dense feed-forward block of block `b`.
    Dense(usize),
    /// An `E` sublayer: its tensors are the mixer's, so it holds none.
    Empty,
}

/// The pattern refused by name.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct LayoutError(pub String);

/// The blocks of one pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    blocks: Vec<Block>,
    owners: Vec<Owner>,
}

impl Layout {
    /// The blocks `pattern` states. A character that is none of `M`, `*`, `-` and `E`, a
    /// feed-forward character that follows no mixer or a second one, and an empty pattern are
    /// refused naming the sublayer.
    pub fn parse(pattern: &str) -> Result<Layout, LayoutError> {
        let bad = |at: usize, c: char, what: &str| {
            LayoutError(format!("layer pattern sublayer {at} is {c:?}: {what}"))
        };
        let mut blocks: Vec<Block> = Vec::new();
        let mut owners = Vec::new();
        for (at, c) in pattern.chars().enumerate() {
            match c {
                'M' | '*' => {
                    let mixer = if c == 'M' { Mixer::Gdp } else { Mixer::Dsa };
                    owners.push(Owner::Mixer(blocks.len()));
                    blocks.push(Block {
                        mixer,
                        ffn: Ffn::None,
                        mixer_at: at,
                        ffn_at: None,
                    });
                }
                '-' | 'E' => {
                    let Some(block) = blocks.last_mut() else {
                        return Err(bad(at, c, "a feed-forward sublayer before any mixer"));
                    };
                    if block.ffn != Ffn::None {
                        return Err(bad(at, c, "a second feed-forward sublayer in one block"));
                    }
                    block.ffn_at = Some(at);
                    if c == '-' {
                        block.ffn = Ffn::Dense;
                        owners.push(Owner::Dense(blocks.len() - 1));
                    } else {
                        block.ffn = Ffn::Moe;
                        owners.push(Owner::Empty);
                    }
                }
                _ => {
                    return Err(bad(at, c, "not one of M, *, - and E"));
                }
            }
        }
        if blocks.is_empty() {
            return Err(LayoutError("layer pattern is empty".to_string()));
        }
        Ok(Layout { blocks, owners })
    }

    /// The pattern string this layout was parsed from.
    #[must_use]
    pub fn pattern(&self) -> String {
        let mut out = vec![' '; self.owners.len()];
        for b in &self.blocks {
            out[b.mixer_at] = match b.mixer {
                Mixer::Gdp => 'M',
                Mixer::Dsa => '*',
            };
            if let Some(at) = b.ffn_at {
                out[at] = if b.ffn == Ffn::Dense { '-' } else { 'E' };
            }
        }
        out.into_iter().collect()
    }

    /// The blocks, in order.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// The sublayers the pattern has.
    #[must_use]
    pub fn sublayers(&self) -> usize {
        self.owners.len()
    }

    /// What the checkpoint's `layers.{n}` holds; `None` past the pattern.
    #[must_use]
    pub fn owner(&self, n: usize) -> Option<Owner> {
        self.owners.get(n).copied()
    }

    /// How many blocks have each feed-forward kind: none, dense and MoE.
    #[must_use]
    pub fn ffn_counts(&self) -> [usize; 3] {
        let mut n = [0; 3];
        for b in &self.blocks {
            n[b.ffn as usize] += 1;
        }
        n
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// `params.json`'s `hybrid_layer_pattern` of the released Nano.
    pub(crate) const NANO: &str =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    #[test]
    fn the_released_pattern_is_40_blocks() {
        let l = Layout::parse(NANO).unwrap();
        assert_eq!(l.sublayers(), 72);
        assert_eq!(l.pattern(), NANO);
        assert_eq!(l.blocks().len(), 40);
        // 8 mixers with no feed-forward block, 4 dense, 28 MoE: the design's counts, from the
        // pattern string (the design read 32 `M`, 8 `*`, 28 `E` and 4 `-`).
        assert_eq!(l.ffn_counts(), [8, 4, 28]);
        let gdp = l.blocks().iter().filter(|b| b.mixer == Mixer::Gdp).count();
        assert_eq!(gdp, 32);
        assert_eq!(l.blocks().len() - gdp, 8);
    }

    /// The checkpoint's sublayer index scheme, checked on the first blocks: `M-` (the dense
    /// block's tensors at the `-`'s index 1), `M-`, `M` alone at 4, `*E` (the MoE under the
    /// mixer's 5, nothing at the `E`'s 6) and `ME`.
    #[test]
    fn tensors_sit_under_the_mixer_or_the_dense_sublayer() {
        let l = Layout::parse(NANO).unwrap();
        let b = l.blocks();
        assert_eq!((b[0].mixer_layer(), b[0].ffn_layer()), (0, Some(1)));
        assert_eq!((b[1].mixer_layer(), b[1].ffn_layer()), (2, Some(3)));
        assert_eq!((b[2].mixer_layer(), b[2].ffn_layer()), (4, None));
        assert_eq!((b[3].mixer_layer(), b[3].ffn_layer()), (5, Some(5)));
        assert_eq!((b[4].mixer_layer(), b[4].ffn_layer()), (7, Some(7)));
        assert_eq!(l.owner(1), Some(Owner::Dense(0)));
        assert_eq!(l.owner(5), Some(Owner::Mixer(3)));
        assert_eq!(l.owner(6), Some(Owner::Empty));
        assert_eq!(l.owner(72), None);
        // The dense blocks of the checkpoint sit at 1, 3, 69 and 71.
        let dense: Vec<usize> = (0..72)
            .filter(|&n| matches!(l.owner(n), Some(Owner::Dense(_))))
            .collect();
        assert_eq!(dense, [1, 3, 69, 71]);
    }

    #[test]
    fn a_pattern_it_does_not_know_is_refused_by_sublayer() {
        let e = Layout::parse("M-M*EMX").unwrap_err().to_string();
        assert_eq!(
            e,
            "layer pattern sublayer 6 is 'X': not one of M, *, - and E"
        );
        let e = Layout::parse("-M").unwrap_err().to_string();
        assert!(
            e.contains("sublayer 0") && e.contains("before any mixer"),
            "{e}"
        );
        let e = Layout::parse("ME-").unwrap_err().to_string();
        assert!(
            e.contains("sublayer 2") && e.contains("second feed-forward"),
            "{e}"
        );
        assert!(Layout::parse("").unwrap_err().to_string().contains("empty"));
    }
}
