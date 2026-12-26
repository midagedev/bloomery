//! The family of the fixture tier: the writer's sets of the cut folder (`fixture cut`, its first shard
//! [`crate::fixture::first_shard`]), under the `fx_` prefix. The identity is the fixture's: the first shard and the
//! `# fixture` line ([`crate::family::Identity::FixtureManifest`]), so a set of the publisher's folder is stale for it by its
//! `# model` line, and a set of another generation of the cut by its `# fixture` line.

use super::{ARCH, BUILD};
use crate::RefError;
use crate::family::{Build, Family, Identity};

/// `short` on the fixture.
pub const SHORT: &str = "fx_ref_ling33_short";
/// `mid` on the fixture.
pub const MID: &str = "fx_ref_ling33_mid";
/// `mid` at `index_topk` 64 on the fixture.
pub const MID_K64: &str = "fx_ref_ling33_mid_k64";
/// `mid` at a SwiGLU limit of 1 on the fixture.
pub const MID_C1: &str = "fx_ref_ling33_mid_c1";
/// `long` on the fixture.
pub const LONG: &str = "fx_ref_ling33_long";

/// The fixture cut the tree runs, as the family's `runs`.
fn runs() -> Result<String, RefError> {
    crate::fixture::first_shard(ARCH)
}

/// The fixture tier's family.
pub static TF: Family = Family {
    name: "fx-tf-ling33",
    sets: &[SHORT, MID, MID_K64, MID_C1, LONG],
    resolve: None,
    recipe: "bash tools/ref/ling33-dump.sh <cut folder> <set directory>",
    identity: Identity::FixtureManifest,
    arch: Some(ARCH),
    build: Some(Build::Is(BUILD)),
    runs: Some(runs),
    draft_runs: None,
    consumers: &[],
};
