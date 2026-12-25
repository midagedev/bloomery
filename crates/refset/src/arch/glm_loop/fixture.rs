//! The family of the fixture tier: the writer's sets of the cut folder (`fixture cut`, its first shard
//! [`crate::fixture::first_shard`]), under the `fx_` prefix. The identity is the fixture's: the first shard and the
//! `# fixture` line ([`crate::family::Identity::FixtureManifest`]), so a set of the vendor's folder is stale for it by its
//! `# model` line, and a set of another generation of the cut by its `# fixture` line.

use super::{ARCH, BUILD};
use crate::RefError;
use crate::family::{Build, Family, Identity};

/// `short` on the fixture.
pub const SHORT: &str = "fx_ref_glm54_short";
/// `mid` on the fixture.
pub const MID: &str = "fx_ref_glm54_mid";
/// `mid` at `index_topk` 64 on the fixture.
pub const MID_K64: &str = "fx_ref_glm54_mid_k64";
/// `long` on the fixture.
pub const LONG: &str = "fx_ref_glm54_long";

/// The fixture cut the tree runs, as the family's `runs`.
fn runs() -> Result<String, RefError> {
    crate::fixture::first_shard(ARCH)
}

/// The fixture tier's family.
pub static TF: Family = Family {
    name: "fx-tf-glm54",
    sets: &[SHORT, MID, MID_K64, LONG],
    resolve: None,
    recipe: "bash tools/ref/glm54-dump.sh <cut folder> <set directory>",
    identity: Identity::FixtureManifest,
    arch: Some(ARCH),
    build: Some(Build::Is(BUILD)),
    runs: Some(runs),
    draft_runs: None,
    consumers: &[],
};
