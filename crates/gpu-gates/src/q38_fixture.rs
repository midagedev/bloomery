//! What the three Qwen3.8 whole-model gates (`gate_qwen4exp_e2e`, `gate_qwen4exp_mtp`,
//! `gate_qwen38_twocard`) read from the file they open instead of carrying the real file's
//! numbers: its layer kinds from the file's description and the captured graphs' node counts from
//! those kinds. The tier the gates run in, the card a plan is made on and the plan's card budget
//! belong to `crate::tier`; a gate prints each derived value beside the literal it replaced there
//! (`tier::witness`).

use crate::GateError;
use model::placement::kernels::narrow::Beside;

/// The live raw keys of Qwen3.8's unfinished pool, or None for a malformed ring.
#[cfg(feature = "gpu")]
pub fn key_ring_live(ring: &[u16], pos: usize) -> Option<Vec<u16>> {
    use bloomery_gpu::qsa::{DIM, POOL, RING_ROWS};
    (ring.len() == RING_ROWS * DIM).then(|| {
        (pos / POOL * POOL..pos)
            .flat_map(|p| {
                let s = p % RING_ROWS * DIM;
                ring[s..s + DIM].iter().copied()
            })
            .collect()
    })
}

/// Launches of the embedding row.
const EMBED_LAUNCHES: usize = 1;
/// Launches of a delta layer: its two mixes' 3 each, the mixer's 7 (q·k·v, z, β·α, the conv, the
/// delta step, the gated norm, the output projection) and the block's 9 (the router, the handoff,
/// the go, the shared expert's four, the wait, the gated sum).
const GDN_LAYER_LAUNCHES: usize = 6 + 7 + 9;
/// Launches a captured step goes without on a delta layer: its conv and delta step are one.
/// PIN(2026-12-23): `linear::conv_step`, the step's alone (a verify's rows run the two).
const GDN_STEP_FOLD: usize = 1;
/// Launches of a selecting layer: the same 6 and 9 around the mixer's 13.
/// PIN(2026-10-30): the selected flash's merge applies the out gate, so the mixer runs 13 launches
/// (14 before).
const QSA_LAYER_LAUNCHES: usize = 6 + 13 + 9;
/// Launches of the PLE site: the combine, key and value, the gate and the conv.
const PLE_SITE_LAUNCHES: usize = 5;
/// Launches of the head: its mix's three, the gemv and the argmax; a K-quant `output` quantizes
/// its input rows to q8_1 first, and a Q5_K one copies its token-major logits past one row
/// ([`Shape::head`]), one more each.
const HEAD_LAUNCHES: usize = 5;
/// Nodes a step's or a verify's PLE rows' arrival adds at the PLE site: the wait on the host's
/// flag (a batch memory operation) and the copy of the rows from the host's staging
/// ([`Shape::arrivals`]).
const ARRIVAL_NODES: usize = 2;
/// Launches the card leg adds on a card layer: the normed rows' q8_1, the gate·up, the card
/// slots' q8_1, the down and the card sum.
const CARD_LEG_LAUNCHES: usize = 5;

/// The layer kinds a file's description names: what a gate's structure clause is written against,
/// and the only source it reads them from (never the loaded body).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The trunk's layers.
    pub n_layer: usize,
    /// The selecting layers (the description's attention layers), in order.
    pub qsa: Vec<usize>,
    /// `ple.layers`: the layer the PLE site sits on; `None` when the file lists no site.
    pub ple_layer: Option<usize>,
    /// `ple.image_token_id`: the placeholder the file's PLE hash refuses as an input.
    pub image_token: Option<u32>,
    /// The launches the head's `output` type adds to a captured walk: the one tensor type, with
    /// the dense sites' ([`Shape::by_name`]), the node count depends on. [`Shape::with_head`]
    /// states it, which the header's values alone do not.
    pub head: Head,
    /// The launches the dense sites' q8_1 projections add to a captured walk (a K-quant site
    /// quantizes its input rows first, and past one row a row-major launch copies its result
    /// token-major): at one row and at more than one. [`Shape::with_by_name`] states them, which
    /// the header's values alone do not; zero on a file whose dense sites read the f32 rows or q8
    /// blocks of 32.
    pub by_name: ByName,
    /// The launches a captured walk goes without where the file's types and widths have the form
    /// that runs several as one. [`Shape::with_folds`] states them; none on a file without.
    pub folds: Folds,
}

/// The launches a file's forms save ([`Shape::folds`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Folds {
    /// The mixes whose norm and down are one launch, the head's among them: one less each in a
    /// step on the f32 arm.
    pub enters: usize,
    /// A selecting layer's BF16 input sites past the first (the indexer's key and query, with k
    /// and v or alone), which one launch runs at every row count.
    pub wide: usize,
    /// What a step on the f32 arm goes without past [`Folds::wide`] where a selecting layer's five
    /// input sites are one launch.
    pub joined: usize,
    /// The layers whose routed down, slots' sum and shared add are one launch where the load runs
    /// them without a host leg: one less there in a step and in a verify.
    pub downs: Vec<usize>,
    /// Of [`Folds::downs`], the ones whose gate·up routes the row itself: one less there in a
    /// step on the f32 arm.
    pub routes: Vec<usize>,
    /// Of [`Folds::downs`], the ones whose gate·up reads the router's ids and leaves its rows in
    /// q8_1 where the device is a discrete one: the handoff and the quantizer less there in a
    /// verify.
    pub fused: Vec<usize>,
}

/// The extra launches of a file's by-name dense projections ([`Shape::by_name`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByName {
    /// A captured step's, over every layer.
    pub one: usize,
    /// A captured verify's over every layer, where the device reads its rows side by side.
    pub rows: usize,
    /// What a verify of more rows than the device reads side by side adds to them: its Q4_K and Q6_K
    /// launches write row-major and copy, where these write token-major.
    pub copies: usize,
}

/// The extra launches of a file's head over a projection of f32 rows ([`Shape::head`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Head {
    /// A K-quant `output` quantizes its input rows to q8_1 first: one more launch at any row count.
    pub quantizes: bool,
    /// A Q5_K `output` writes token-major logits, which a copy interleaves past one row: one more
    /// launch at more than one row.
    pub copies_rows: bool,
}

impl Shape {
    /// The shape of a description's layers: `n_layer` of them, `qsa` of which select.
    ///
    /// # Errors
    /// A file with no layer, a selecting layer past the layers or listed out of order, or a PLE
    /// site past the layers.
    pub fn from_layers(
        n_layer: usize,
        qsa: Vec<usize>,
        ple_layer: Option<usize>,
        image_token: Option<u32>,
    ) -> Result<Shape, GateError> {
        if n_layer == 0 {
            return Err("the description holds no layer".into());
        }
        if qsa.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(format!("the selecting layers {qsa:?} are not in order").into());
        }
        if qsa.last().is_some_and(|&l| l >= n_layer) {
            return Err(
                format!("the selecting layers {qsa:?} are past the {n_layer} layers").into(),
            );
        }
        if ple_layer.is_some_and(|l| l >= n_layer) {
            return Err(format!("the PLE site {ple_layer:?} is past the {n_layer} layers").into());
        }
        Ok(Shape {
            n_layer,
            qsa,
            ple_layer,
            image_token,
            head: Head::default(),
            by_name: ByName::default(),
            folds: Folds::default(),
        })
    }

    /// `self` for a file whose forms save `folds`.
    #[must_use]
    pub fn with_folds(self, folds: Folds) -> Shape {
        Shape { folds, ..self }
    }

    /// `self` for a file whose dense sites add `by_name` launches.
    #[must_use]
    pub fn with_by_name(self, by_name: ByName) -> Shape {
        Shape { by_name, ..self }
    }

    /// `self` for a file whose head adds `head` launches.
    #[must_use]
    pub fn with_head(self, head: Head) -> Shape {
        Shape { head, ..self }
    }

    /// Selecting layers.
    #[must_use]
    pub fn n_qsa(&self) -> usize {
        self.qsa.len()
    }

    /// Delta layers.
    #[must_use]
    pub fn n_gdn(&self) -> usize {
        self.n_layer - self.qsa.len()
    }

    /// The captured decode step's nodes on the f32 arm: [`Shape::nodes_decode_narrow`] less what
    /// its entering mixes ([`Folds::enters`]) and joined input sites ([`Folds::joined`]) save.
    #[must_use]
    pub fn nodes_decode(&self) -> usize {
        self.nodes_decode_narrow() - self.folds.enters - self.folds.joined
    }

    /// The captured decode step's nodes on the narrow arm, its packings aside: a walk's launches
    /// less each delta layer's conv, which the step's delta launch runs.
    #[must_use]
    pub fn nodes_decode_narrow(&self) -> usize {
        self.nodes_walk() + self.by_name.one - self.n_gdn() * GDN_STEP_FOLD
    }

    /// The launches a step and a verify share: the embedding row, each layer's less its joined
    /// BF16 sites' ([`Folds::wide`]), the PLE site's and its rows' arrival, and the head's.
    fn nodes_walk(&self) -> usize {
        EMBED_LAUNCHES
            + self.n_gdn() * GDN_LAYER_LAUNCHES
            + self.n_qsa() * QSA_LAYER_LAUNCHES
            + self.ple_layer.map_or(0, |_| PLE_SITE_LAUNCHES)
            + self.arrivals() * ARRIVAL_NODES
            + HEAD_LAUNCHES
            + usize::from(self.head.quantizes)
            - self.folds.wide
    }

    /// The stream memory-operation batches of a captured step's layers: each layer's go and wait
    /// (the PLE rows' arrival adds one more, [`Shape::arrivals`]).
    #[must_use]
    pub fn memops(&self) -> usize {
        2 * self.n_layer
    }

    /// The stream memory-operation batches of a captured step or verify under a card plan that
    /// puts every routed expert of `hostless` layers on the card, on a load with no residency
    /// machine and no route trace: each other layer's go and wait (the `hostless` layers run
    /// without the host leg).
    #[must_use]
    pub fn memops_card(&self, hostless: usize) -> usize {
        assert!(
            hostless <= self.n_layer,
            "{hostless} hostless layers of {} layers",
            self.n_layer
        );
        2 * (self.n_layer - hostless)
    }

    /// The captured verify's nodes at 2 rows and more that the device reads side by side: a walk's launches (a
    /// delta layer's joined β·α projection is one launch at every row count, its conv and its delta
    /// step one each), the by-name launches of more than one row and the head's row copy.
    #[must_use]
    pub fn nodes_verify(&self) -> usize {
        self.nodes_walk() + self.by_name.rows + usize::from(self.head.copies_rows)
    }

    /// The copies of a captured verify of `rows` rows past [`Shape::nodes_verify`]'s
    /// ([`ByName::copies`]) on a device of `beside` (`Gpu::beside`): none at the counts it reads side
    /// by side.
    #[must_use]
    pub fn by_name_copies(&self, rows: usize, beside: Beside) -> usize {
        if rows > beside.rows() {
            self.by_name.copies
        } else {
            0
        }
    }

    /// Of the layers `hostless` names, the ones whose down runs the join and the shared add
    /// ([`Folds::downs`]): the launches a card plan's step and verify go without there.
    #[must_use]
    pub fn folded_downs(&self, hostless: &[usize]) -> usize {
        hostless
            .iter()
            .filter(|l| self.folds.downs.contains(l))
            .count()
    }

    /// Of the layers `hostless` names, the ones whose gate·up routes the row
    /// ([`Folds::routes`]): the launches a card plan's step of the f32 arm goes without there.
    #[must_use]
    pub fn folded_routes(&self, hostless: &[usize]) -> usize {
        hostless
            .iter()
            .filter(|l| self.folds.routes.contains(l))
            .count()
    }

    /// Of the layers `hostless` names, the ones whose gate·up of two rows or more is the handoff's
    /// and the quantizer's launch too ([`Folds::fused`]), none on an integrated device: a card
    /// plan's verify launches no handoff on them.
    #[must_use]
    pub fn fused_gate_ups(&self, hostless: &[usize], integrated: bool) -> usize {
        if integrated {
            return 0;
        }
        hostless
            .iter()
            .filter(|l| self.folds.fused.contains(l))
            .count()
    }

    /// The PLE rows' arrivals of a captured step or verify: one on a file with a PLE site. Each
    /// is one batch memory operation and one copy among the call's nodes.
    #[must_use]
    pub fn arrivals(&self) -> usize {
        usize::from(self.ple_layer.is_some())
    }

    /// The nodes one more busy slot adds to a captured pass of several slots' rows over an f16
    /// cache: the embedding row, the PLE conv and the parked rows' copy. Every layer's other
    /// launches bound to a sequence (a delta layer's conv and delta step, a selecting layer's
    /// pool, key append, selection, q/k append and selected flash) and the indexer key's
    /// projection run once over every slot's rows.
    #[must_use]
    pub fn nodes_slot(&self) -> usize {
        EMBED_LAUNCHES + usize::from(self.ple_layer.is_some()) + 1
    }

    /// The captured step's nodes under a card plan that puts routed experts on `card_layers`
    /// layers.
    #[must_use]
    pub fn nodes_decode_card(&self, card_layers: usize) -> usize {
        self.nodes_decode() + CARD_LEG_LAUNCHES * card_layers
    }

    /// The captured verify's nodes under that plan.
    #[must_use]
    pub fn nodes_verify_card(&self, card_layers: usize) -> usize {
        self.nodes_verify() + CARD_LEG_LAUNCHES * card_layers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real file's description (48 layers, every fourth one selecting, the PLE site on layer 1)
    /// gives the literals the gates carried; the fixture's (4 layers, every second one selecting,
    /// the site on layer 2) gives the counts its derivation names. Mutant: any launch constant or
    /// a count off by one.
    #[test]
    fn the_description_gives_the_real_files_literals_and_the_fixtures_counts() {
        let every_fourth = (0..12).map(|i| 4 * i + 3).collect();
        let real = Shape::from_layers(48, every_fourth, Some(1), Some(248_056)).expect("real");
        assert_eq!((real.n_qsa(), real.n_gdn()), (12, 36));
        assert_eq!(real.nodes_decode(), 1141 - 36);
        assert_eq!(real.memops(), 96);
        assert_eq!(real.nodes_verify(), 1141);
        assert_eq!(real.nodes_slot(), 3);
        assert_eq!(real.nodes_decode_card(48), 1381 - 36);
        assert_eq!(real.nodes_verify_card(48), 1381);
        assert_eq!((real.memops_card(0), real.memops_card(48)), (96, 0));
        let fix = Shape::from_layers(4, vec![1, 3], Some(2), Some(248_056)).expect("fixture");
        assert_eq!((fix.n_qsa(), fix.n_gdn()), (2, 2));
        assert_eq!(fix.nodes_decode(), 1 + 2 * 21 + 2 * 28 + 5 + 2 + 5);
        assert_eq!(fix.nodes_decode(), 111);
        assert_eq!(fix.nodes_verify(), 113);
        assert_eq!(fix.nodes_slot(), 3);
        assert_eq!(fix.nodes_decode_card(4), 131);
        assert_eq!(fix.nodes_verify_card(4), 133);
        let kq = fix.clone().with_head(Head {
            quantizes: true,
            copies_rows: false,
        });
        assert_eq!(kq.nodes_decode(), 112);
        assert_eq!(kq.nodes_verify(), 114);
        assert_eq!(kq.nodes_decode_card(4), 132);
        assert_eq!(kq.nodes_slot(), fix.nodes_slot());
        // A Q5_K head also copies its token-major logits past one row: the decode step at one
        // row is the K-quant head's, the verify one launch more.
        let q5 = fix.clone().with_head(Head {
            quantizes: true,
            copies_rows: true,
        });
        assert_eq!(q5.nodes_decode(), 112);
        assert_eq!(q5.nodes_verify(), 115);
        assert_eq!(q5.nodes_verify_card(4), 135);
        assert_eq!(q5.nodes_slot(), fix.nodes_slot());
        // Dense sites that read q8_1 rows: a delta layer's q·k·v, z and output and the shared
        // expert's gate and up (five sites) and a selecting layer's six and the same two (eight)
        // quantize once a launch; past one row a Q3_K site copies token-major too, and past the rows
        // the device reads side by side a Q4_K and a Q6_K one.
        let by = fix.clone().with_by_name(ByName {
            one: 2 * 5 + 2 * 8,
            rows: 2 * 5 + 2 * 8 + 3,
            copies: 4,
        });
        assert_eq!(by.nodes_decode(), 111 + 26);
        assert_eq!(by.nodes_verify(), 113 + 26 + 3);
        let copies = |rows, beside| by.by_name_copies(rows, beside);
        assert_eq!(
            [(4, Beside::OneBank), (8, Beside::TwoBanks)].map(|(n, b)| copies(n, b)),
            [0, 0]
        );
        assert_eq!(
            [(5, Beside::OneBank), (2, Beside::Never)].map(|(n, b)| copies(n, b)),
            [4, 4]
        );
        assert_eq!(by.nodes_slot(), 3);
        assert_eq!(by.nodes_decode_card(4), 131 + 26);
        // Mixes that enter in one launch (eight less the PLE site's layer's, and the head's) and
        // the selecting layers' five sites in one save in the step alone; their two BF16 sites in
        // one save in every walk; a joined down saves in both, on the layers without a host leg.
        let folds = Folds {
            enters: 8,
            wide: 2,
            joined: 2 * 3,
            downs: vec![0, 1, 3],
            routes: vec![0, 3],
            fused: vec![1, 3],
        };
        let folded = fix.with_folds(folds);
        assert_eq!(folded.nodes_decode(), 111 - 16);
        assert_eq!(folded.nodes_decode_narrow(), 111 - 2);
        assert_eq!(folded.nodes_verify(), 113 - 2);
        assert_eq!(folded.folded_routes(&[0, 1, 2]), 1);
        assert_eq!(folded.folded_downs(&[1, 2, 3]), 2);
        assert_eq!(folded.fused_gate_ups(&[0, 1, 2], false), 1);
        assert_eq!(folded.fused_gate_ups(&[0, 1, 2], true), 0);
        assert_eq!(folded.folded_downs(&[]), 0);
    }

    /// A description no gate can read a shape from is a named error, and a file with no PLE site
    /// has no site's launches.
    #[test]
    fn a_description_without_a_shape_is_refused_and_no_site_adds_no_launches() {
        assert!(Shape::from_layers(0, Vec::new(), None, None).is_err());
        assert!(Shape::from_layers(4, vec![1, 4], None, None).is_err());
        assert!(Shape::from_layers(4, vec![3, 1], None, None).is_err());
        assert!(Shape::from_layers(4, vec![1, 3], Some(4), None).is_err());
        let bare = Shape::from_layers(4, vec![1, 3], None, None).expect("no site");
        assert_eq!(bare.nodes_decode(), 104);
        assert_eq!(bare.nodes_slot(), 2);
        assert_eq!((bare.nodes_verify(), bare.arrivals()), (106, 0));
    }
}
