//! Host-side dispatch of the single-card Qwen generative seat. The seat takes a file by the program
//! that runs its description's layers (`placement::accepts::program_of`), never by its
//! architecture string: a dense trunk the Qwen3.5 body runs uses the existing Body35, whatever the
//! trunk is called. A file that declares a decision type keeps its own seat, even when it shares
//! that backbone.

use crate::GateError;
use crate::model_file::refuse_decision_model;
use bloomery_levers::{BonusPick, PassWeights, Qwen35Tile};
use gguf::Split;
use model::arch::models::shape::gqa_row;
use model::arch::models::{Ffn, ModelSpec};
use model::arch::qwen35moe::place::PlanInputs;
use model::placement::accepts::{Program, program_of};

/// `BLOOMERY_QWEN38_HC=q8_0` (`q8`) on the plan inputs of a qwen4exp file
/// ([`PlanInputs::bottlenecks_in_q8`]): every plan and the load made from `inputs` hold the
/// matrices in Q8_0 planes. Nothing with the lever off.
///
/// # Errors
/// The lever set on a file that holds none of the matrices in bf16.
pub fn hold_bottlenecks(inputs: &mut PlanInputs, q8: bool) -> Result<(), GateError> {
    if q8 && inputs.bottlenecks_in_q8() == 0 {
        return Err(
            "BLOOMERY_QWEN38_HC=q8_0 requantizes the BF16 downs and ups of the layers' \
             hyper-connections; this file holds none in BF16"
                .into(),
        );
    }
    Ok(())
}

/// The families of the Qwen generative seat's two bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// The qwen3moe body's files.
    Qwen3moe,
    /// The Qwen3.5 body on a trunk with a routed feed-forward block.
    Qwen35moe,
    /// The Qwen3.5 body on a trunk whose every feed-forward block is dense.
    Qwen35,
}

impl Family {
    /// The seat's family of the file `split` holds: its description's program, and for the
    /// Qwen3.5 body whether every feed-forward block is dense. A file that declares a decision
    /// type (`<arch>.decision.type`: Clef's layout carries its head beside the trunk), a file with
    /// no description and one no program of the seat runs are refused by name.
    ///
    /// # Errors
    /// The refusal, naming the file's architecture and why the seat takes none of it.
    pub fn of(split: &Split) -> Result<Self, GateError> {
        let arch = split.architecture().unwrap_or("<missing>");
        refuse_decision_model(split)?;
        let spec = model::arch::spec(split)
            .map_err(|e| format!("a {arch} file has no description to serve: {e}"))?
            .spec;
        let program = program_of(spec.arch);
        Self::of_spec(&spec).ok_or_else(|| {
            format!(
                "a {arch} file is run by {}, and the Qwen generative seat serves the files of \
                 the {} and {} programs",
                program.map_or("no program", Program::name),
                Program::Qwen3moeBody.name(),
                Program::Qwen35Body.name()
            )
            .into()
        })
    }

    /// The seat's family of the description `spec`: its program, and for the Qwen3.5 body whether
    /// every feed-forward block is dense ([`Family::of`] reads a file's); `None` for a description
    /// no program of the seat runs.
    #[must_use]
    pub fn of_spec(spec: &ModelSpec) -> Option<Self> {
        Self::pick(program_of(spec.arch), dense(spec))
    }

    /// The family of a description whose layers `program` runs, `dense` its feed-forward blocks.
    fn pick(program: Option<Program>, dense: bool) -> Option<Self> {
        match program? {
            Program::Qwen3moeBody => Some(Self::Qwen3moe),
            Program::Qwen35Body if dense => Some(Self::Qwen35),
            Program::Qwen35Body => Some(Self::Qwen35moe),
            _ => None,
        }
    }

    /// The family's word, for refusals that name what the seat serves; the records print the
    /// file's own architecture string.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen3moe => "qwen3moe",
            Self::Qwen35moe => "qwen35moe",
            Self::Qwen35 => "qwen35",
        }
    }
}

/// Whether every layer's feed-forward block of `spec` is dense: a trunk with no routed expert.
fn dense(spec: &ModelSpec) -> bool {
    spec.layers
        .iter()
        .all(|l| matches!(l.ffn, Ffn::Dense { .. }))
}

/// Body35's decode flash from the file's head shape: the pairs' layout (the
/// 27B's 24 query heads over 4 KV heads) opens on its scalar pass, whose
/// tensor-core one `BLOOMERY_QWEN35_FLASH=rows` picks after the load; the
/// group-of-eight and quad entries on their tensor-core one.
pub fn decode_mma(head: usize, group: usize) -> Result<bool, GateError> {
    let row = gqa_row(u32::try_from(head)?, u32::try_from(group)?)
        .ok_or_else(|| format!("no Qwen decode flash for head {head}, group {group}"))?;
    Ok(row.pack != 2)
}

/// The least rows of a pass `BLOOMERY_QWEN35_TILE` unset puts on the BF16 tile: the least verify of
/// a proposal of two ids. A pass of two rows costs its two gemvs no more than the tile's one read. A dense
/// block's products that read a few rows side by side, up to four, go there from five rows on
/// (`narrow::by_name_or_tile`).
pub const TILE_FROM: usize = 3;

/// Which passes of a Body35 load run their low-bit sites on the BF16 tile, and by whose word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePick {
    /// The passes of at least `rows` rows; `set` where the lever names them, and then the model's
    /// setter refuses a load the tile does not serve.
    From { rows: usize, set: bool },
    /// Every pass on its gemvs, and why; `None` on a load that verifies no long round.
    Gemv(Option<&'static str>),
}

/// What [`tile_pick`] reads of a load.
#[derive(Clone, Copy, Debug)]
pub struct TileLoad {
    /// A draft proposes two ids a round or more, on one slot: a pass of several slots' rows would tie a
    /// request's text to its neighbours'.
    pub long_rounds: bool,
    /// A layer of the trunk routes experts: a row rounded another way can move a pick, and what that
    /// costs is not the dense trunk's divergence.
    pub routed: bool,
    /// The sites the tile reads.
    pub sites: usize,
}

/// [`TilePick`] of `asked`: the lever's word where it is set, else the passes of [`TILE_FROM`] rows
/// on where the load verifies long rounds of a dense trunk that has a site the tile reads.
#[must_use]
pub fn tile_pick(asked: Qwen35Tile, load: TileLoad) -> TilePick {
    match asked {
        Qwen35Tile::From(rows) => TilePick::From { rows, set: true },
        Qwen35Tile::Off => TilePick::Gemv(Some("set")),
        Qwen35Tile::Unset if !load.long_rounds => TilePick::Gemv(None),
        Qwen35Tile::Unset if load.routed => TilePick::Gemv(Some(
            "unset: the trunk routes experts, and a row rounded on the tile can move a pick",
        )),
        Qwen35Tile::Unset if load.sites == 0 => {
            TilePick::Gemv(Some("unset: no site of a type the BF16 tile reads"))
        }
        Qwen35Tile::Unset => TilePick::From {
            rows: TILE_FROM,
            set: false,
        },
    }
}

/// The words a load line ends with for what the long prompts read of a low-bit matrix (`read`, as the body gives it):
/// ` pass_weights=fp8`, and ` pass_weights_why=no-room` behind the file's values of an unset lever (`named` is its word).
/// Behind a word whose copies keep routed experts off the cards, their count (`moved`,
/// `model::arch::qwen35moe::place::prompt_twin_cost`): ` pass_weights_moved=55`.
#[must_use]
pub fn pass_words(
    (weights, why): (PassWeights, Option<&'static str>),
    named: Option<PassWeights>,
    moved: u64,
) -> String {
    let why = why.filter(|_| named.is_none());
    let why = why.map_or(String::new(), |why| format!(" pass_weights_why={why}"));
    let moved = (moved > 0).then(|| format!(" pass_weights_moved={moved}"));
    format!(
        " pass_weights={}{why}{}",
        weights.as_str(),
        moved.unwrap_or_default()
    )
}

/// The load line of a resident bonus on a qwen4exp file's router: `pick` over the `layers` it steers,
/// 0 where the card holds every expert or none. Nothing without a bonus.
#[must_use]
pub fn bonus_line(pick: BonusPick, layers: usize) -> Option<String> {
    let lo = pick.lambda?;
    let hi = pick.lambda_hi.map_or(String::new(), |hi| format!(":{hi}"));
    Some(format!(
        "load route_bonus={lo}{hi} route_bonus_layers={layers}"
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        Family, Program, TileLoad, TilePick, bonus_line, decode_mma, pass_words, tile_pick,
    };
    use crate::model_file::test_header;
    use bloomery_levers::BonusAsk;
    use bloomery_levers::PassWeights::{File, Int8};
    use bloomery_levers::Qwen35Tile;
    use gguf::Value;

    /// The load line says the word, why an unset lever reads the file's values, and the experts a
    /// word's planes moved.
    #[test]
    fn the_load_line_names_the_word_its_why_and_its_cost() {
        let said = [
            pass_words((Int8, None), None, 0),
            pass_words((Int8, None), Some(Int8), 55),
            pass_words((File, Some("no-room")), None, 0),
            pass_words((File, Some("no-room")), Some(File), 0),
        ];
        let want = [
            " pass_weights=int8",
            " pass_weights=int8 pass_weights_moved=55",
            " pass_weights=file pass_weights_why=no-room",
            " pass_weights=file",
        ];
        assert_eq!(said, want);
    }

    /// A file of Clef's layout carries its decision type in its header, and the seat refuses it
    /// before it reads a description.
    #[test]
    fn a_file_that_declares_a_decision_type_is_not_the_seats() {
        let keys = vec![(
            "clef.decision.type".to_owned(),
            Value::String("clef".into()),
        )];
        let path = std::env::temp_dir().join(format!(
            "bloomery-qwen-seat-decision-{}.gguf",
            std::process::id()
        ));
        let split = test_header(&path, "clef", keys);
        let err = Family::of(&split).unwrap_err().to_string();
        drop(split);
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            err,
            "a clef file declares clef.decision.type = clef: a decision model is the decide seat's, not generation"
        );
    }

    /// Unset, a drafted load of one slot verifies a dense trunk on the tile from three rows on; a load
    /// with no long round, a trunk that routes and a file the tile reads nothing of keep their gemvs,
    /// the last two with a reason. A set word stands whatever the load is.
    #[test]
    fn an_unset_tile_is_three_rows_under_a_draft() {
        let load = |long_rounds, routed, sites| TileLoad {
            long_rounds,
            routed,
            sites,
        };
        let unset = |long, routed, sites| tile_pick(Qwen35Tile::Unset, load(long, routed, sites));
        assert_eq!(
            unset(true, false, 304),
            TilePick::From {
                rows: 3,
                set: false
            }
        );
        assert_eq!(unset(false, false, 304), TilePick::Gemv(None));
        assert_eq!(unset(false, true, 304), TilePick::Gemv(None));
        assert!(matches!(
            unset(true, true, 304),
            TilePick::Gemv(Some(why)) if why.contains("routes experts")
        ));
        assert_eq!(
            unset(true, false, 0),
            TilePick::Gemv(Some("unset: no site of a type the BF16 tile reads"))
        );
        for at in [
            load(true, false, 304),
            load(true, true, 304),
            load(false, false, 304),
            load(true, false, 0),
        ] {
            assert_eq!(tile_pick(Qwen35Tile::Off, at), TilePick::Gemv(Some("set")));
            assert_eq!(
                tile_pick(Qwen35Tile::From(2), at),
                TilePick::From { rows: 2, set: true }
            );
        }
    }

    #[test]
    fn a_bonus_says_itself_and_none_says_nothing() {
        let line = |ask: BonusAsk| bonus_line(ask.pick(0.0, None), 48);
        assert_eq!(
            line(BonusAsk::Lambda(0.5)).as_deref(),
            Some("load route_bonus=0.5 route_bonus_layers=48")
        );
        assert_eq!(
            line(BonusAsk::Ramp { lo: 0.1, hi: 0.7 }).as_deref(),
            Some("load route_bonus=0.1:0.7 route_bonus_layers=48")
        );
        assert_eq!(line(BonusAsk::Off), None);
    }

    #[test]
    fn the_seat_takes_a_program_and_leaves_the_others() {
        let by = |p, dense| Family::pick(Some(p), dense);
        assert_eq!(by(Program::Qwen3moeBody, false), Some(Family::Qwen3moe));
        assert_eq!(by(Program::Qwen35Body, false), Some(Family::Qwen35moe));
        assert_eq!(by(Program::Qwen35Body, true), Some(Family::Qwen35));
        for other in [
            Program::Deepseek41Chain,
            Program::Qwen38Body,
            Program::Glm5nextBody,
            Program::NemotronHBody,
        ] {
            assert_eq!(by(other, false), None, "{}", other.name());
        }
        assert_eq!(Family::pick(None, true), None);
    }

    #[test]
    fn head_shape_selects_the_existing_flash() {
        assert!(!decode_mma(256, 6).unwrap());
        assert!(decode_mma(256, 8).unwrap());
        assert!(decode_mma(256, 4).unwrap());
        assert!(decode_mma(256, 3).is_err());
    }
}
