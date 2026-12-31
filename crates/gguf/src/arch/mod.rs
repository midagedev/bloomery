//! The header facts of the architectures whose files the common readers take
//! facts from under more than one spelling: one file a model, looked up by the
//! file's `general.architecture`. The mechanism is [`crate::facts`] and
//! [`crate::engram`]; a model adds its table here.

use crate::GgmlType;
use crate::engram::{Companion, EngramFacts};
use crate::facts::Fact;

pub mod bailingmoe3;
pub mod deepseek41;
pub mod ergo;
pub mod ernie55;
pub mod exaone_moe;
pub mod hy_v4_flash;
pub mod kimi_k3;
pub mod nemochonk;

/// The Engram facts of architecture `arch`; `None` for an architecture whose
/// files carry no Engram table.
#[must_use]
pub fn engram_facts(arch: &str) -> Option<&'static EngramFacts> {
    match arch {
        deepseek41::ARCH => Some(&deepseek41::ENGRAM),
        hy_v4_flash::ARCH => Some(&hy_v4_flash::ENGRAM),
        _ => None,
    }
}

/// The Engram companion of every architecture that has one: what a setting
/// given before any model is open is held to.
pub(crate) fn companions() -> impl Iterator<Item = &'static Companion> {
    [&deepseek41::ENGRAM, &hy_v4_flash::ENGRAM]
        .into_iter()
        .map(|f| &f.companion)
}

/// The types a tensor of stem `stem` may carry in a file of architecture `arch`
/// (the stem as that architecture's own table spells it); `None` for a stem no
/// file of the architecture holds and for an architecture whose files carry no
/// type table, whose every type is then the classifier's to judge, not a
/// table's. A reader that serves more than one architecture holds every tensor
/// to the file's own table through this one call, so no reader grows a
/// per-architecture branch.
#[must_use]
pub fn allowed_types(arch: &str, stem: &str) -> Option<&'static [GgmlType]> {
    match arch {
        bailingmoe3::ARCH => bailingmoe3::allowed_types(stem),
        ergo::ARCH => ergo::allowed_types(stem),
        ernie55::ARCH => ernie55::allowed_types(stem),
        exaone_moe::ARCH => exaone_moe::allowed_types(stem),
        hy_v4_flash::ARCH => hy_v4_flash::allowed_types(stem),
        kimi_k3::ARCH | kimi_k3::ARCH_K31 => kimi_k3::allowed_types(stem),
        _ => None,
    }
}

/// The fact that counts the equal row groups of the block-diagonal 2-D tensor of stem `stem` in a file of
/// architecture `arch`: group `g` of the tensor's rows reads input slice `g`, and a reader that needs one value per
/// input slice (the importance matrix's) takes one per group. `None` for a tensor that is not block diagonal and for
/// an architecture that has none.
#[must_use]
pub fn row_groups_fact(arch: &str, stem: &str) -> Option<&'static Fact> {
    match arch {
        deepseek41::ARCH => deepseek41::row_groups_fact(stem),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{allowed_types, bailingmoe3, ergo, ernie55, exaone_moe, hy_v4_flash, kimi_k3};

    /// The one call routes each architecture word to its own stem table (both Kimi words to the same one) and holds
    /// an architecture with no table, or a stem it lacks, to `None`.
    #[test]
    fn allowed_types_routes_by_architecture_word() {
        let stem = "ffn_gate_exps.weight";
        assert_eq!(
            allowed_types(kimi_k3::ARCH, stem),
            kimi_k3::allowed_types(stem)
        );
        assert_eq!(
            allowed_types(kimi_k3::ARCH_K31, stem),
            kimi_k3::allowed_types(stem)
        );
        assert!(allowed_types(kimi_k3::ARCH, stem).is_some());
        assert_eq!(
            allowed_types(exaone_moe::ARCH, stem),
            exaone_moe::allowed_types(stem)
        );
        assert_eq!(
            allowed_types(hy_v4_flash::ARCH, stem),
            hy_v4_flash::allowed_types(stem)
        );
        assert!(allowed_types(hy_v4_flash::ARCH, stem).is_some());
        assert_eq!(
            allowed_types(ernie55::ARCH, stem),
            ernie55::allowed_types(stem)
        );
        assert!(allowed_types(ernie55::ARCH, stem).is_some());
        assert_eq!(
            allowed_types(bailingmoe3::ARCH, stem),
            bailingmoe3::allowed_types(stem)
        );
        assert!(allowed_types(bailingmoe3::ARCH, stem).is_some());
        assert_eq!(allowed_types(ergo::ARCH, stem), ergo::allowed_types(stem));
        // Ergo has no gate stack: its routed blocks are an up and a down stack alone.
        assert_eq!(allowed_types(ergo::ARCH, stem), None);
        assert_eq!(
            allowed_types(ergo::ARCH, "ffn_up_exps.weight"),
            Some(
                &[
                    crate::GgmlType::MXFP4,
                    crate::GgmlType::IQ1_S,
                    crate::GgmlType::IQ2_XXS,
                    crate::GgmlType::Q3_K
                ][..]
            )
        );
        assert_eq!(allowed_types("no-such-arch", stem), None);
        assert_eq!(allowed_types(kimi_k3::ARCH, "no.such.stem"), None);
    }
}
