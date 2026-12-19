//! A family of reference sets: one kind of set the gates read, where its sets
//! live, the recipe that writes them, which line of a set states the model
//! file it was dumped from, the ik build it must name, and the gates that
//! read it. A family's readers check a set against its row before any
//! comparison: a set of another file is [`RefError::Stale`], naming the set,
//! the file it states and the file the tree runs. Each architecture's
//! families and the table of all of them are [`crate::arch`]'s.
//!
//! The identity every writer emits is the full path of the model's first
//! shard, as the dumper was given it. The two V4.1 files name their shards
//! alike, so a basename cannot tell them apart; their directories differ.
//! A fixture file is regenerated in place at one path, so the sets dumped from
//! it carry a second identity line, `# fixture` ([`crate::fixture`]). That
//! line states the file's content, so a fixture set's identity is its file
//! name and that line: a copy of the fixture file at another root (another
//! machine's) runs the sets dumped on the original.

use crate::RefError;
use std::path::{Path, PathBuf};

/// Where a set states what it was dumped from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Identity {
    /// `# model\t<path>` in the set's `MANIFEST.tsv` (`dump_ref`).
    Manifest,
    /// `# model\t<path>` and `# draft_model\t<path>` (`dump_draft`).
    ManifestAndDraft,
    /// `# model\t<path>` in an MTP draft set's `MANIFEST.tsv` (`dump_mtp`):
    /// the target file, which carries the NextN block; with
    /// `# draft_model\t<path>` too for a family whose draft is a file of its
    /// own (`Family::draft_runs`).
    MtpManifest,
    /// [`Identity::Manifest`] of a set dumped on a fixture file: `# model\t<path>`
    /// names [`crate::fixture::first_shard`], and `# fixture` equals
    /// [`crate::fixture::line`] of that file.
    FixtureManifest,
    /// [`Identity::MtpManifest`] of a set dumped on a fixture file: `# model`
    /// and `# fixture` as [`Identity::FixtureManifest`]'s, and
    /// `# draft_model\t<path>` too for a family whose draft is a file of its
    /// own.
    FixtureMtpManifest,
    /// `model=<path>` in the `# argmax_ref` line heading the tsv (`argmax_ref`).
    ArgmaxHeader,
    /// `  model <path>` in the run's log, `<tag>.log` beside `<tag>.kld`
    /// (`tools/ref/ik-ppl.sh`).
    RunLog,
    /// `# checkpoint\t<repo>@<revision>\t<dir>`: the checkpoint's revision,
    /// which the family pins.
    Checkpoint { revision: &'static str },
    /// `# model\t<path>` in a fork comparison set's `MANIFEST.tsv`
    /// (`tools/ref/vision/visref.sh`), `# build` naming the fork's commit, and
    /// `# rows\t<vision set>\t<repo>@<revision>`: the checkpoint the image
    /// rows came from, whose revision the family pins.
    ForkManifest { rows_revision: &'static str },
    /// `# model\t<path>` in an image-input set's `MANIFEST.tsv` (`tools/ref/clefvis/dump_mtmd.cpp`): the node dumps'
    /// identity, then the checks of [`crate::clefvis::ClefvisSet`] for the kind of set the variant names and the seat's
    /// profile (the `# clefvis` line, the mmproj file and its sha256, the rows the kind needs).
    Clefvis(crate::clefvis::Kind, &'static crate::clefvis::Profile),
    /// `# model\t<path>` in a `tools/ref/emb2/` set's `MANIFEST.tsv`: the node dumps' identity, then the checks of
    /// [`crate::emb2::Emb2Set`] for the kind of set the variant names and the profile's files (the `# emb2` and
    /// `# device` lines, the model file's and the mmproj's path and sha256).
    Emb2(crate::emb2::Kind, &'static crate::emb2::Profile),
    /// `# vocabulary\t<path>` in a tokenizer set's `MANIFEST.tsv`
    /// (`crates/tokenizer/tools/oracle.sh`), with `# tokenizer` and
    /// `# libllama` naming the reference executable and library by md5: the
    /// family's `build` pins both ([`crate::tokenizer::build_id`]).
    Vocabulary,
    /// `# model\t<path>` in a dequant set's `DEQUANT.tsv`
    /// (`tools/ref/dump-dequant.sh`), with `# dequant_ref` and `# libggml`
    /// naming the harness and ggml's library by md5: the family's `build`
    /// pins both ([`crate::dequant::build_id`]).
    DequantManifest,
    /// `# model` (the synthetic rows), `# build` (mainline's commit) and `# harness` (the md5 of the source) in a quant
    /// set's `QUANT.tsv` (`tools/ref/quant-oracle.sh`): the family's `build` pins the commit and `harness` the source
    /// ([`crate::quant`]).
    QuantManifest { harness: &'static str },
    /// `# model`, `# build` and `# arch` in a last-position logits set's
    /// `MANIFEST.tsv` (`tools/ref/nemotron_ref.cpp`). A prompt row is read by
    /// the `# prompt columns` line; `logits` is that prompt's last position.
    NemotronLogits,
    /// `# model\t<repo>@<revision>/<quant>` (the reference GGUF), `# checkpoint\t<repo>@<revision>`
    /// (the Hugging Face checkpoint, which the family pins) and `# harness\t<md5>` (the writer's
    /// source, the family's `build`) in a map oracle's `MANIFEST.tsv` ([`crate::hfmap`]).
    HfMap { checkpoint: &'static str },
    /// [`Identity::NemotronLogits`] of a set dumped on a fixture file: `# model`
    /// names [`crate::fixture::first_shard`], and `# fixture` equals
    /// [`crate::fixture::line`] of that file.
    FixtureNemotronLogits,
    /// `# model\t<path>` and `# draft_model\t<path>` in a llama.cpp draft-calls
    /// set's `MANIFEST.tsv` (`tools/ref/dump-ml4-dspark.sh`), with `# build` naming the
    /// tree's commit and patch and `# arch` the target's: the draft's calls on each
    /// prompt and the rows it was fed ([`crate::lcppdspark`]).
    LcppDsparkCalls,
    /// `# model\t<path>`, `# arch`, `# build` (the dumper) and one `file\t<name>\t<sha256>` row a file in a tap set's
    /// `MANIFEST.tsv` (`tools/ref/mistral5/freeze-taps.sh`): a reference's taps frozen as safetensors and JSON, each file's
    /// hash checked at open ([`crate::arch::mistral5::TapSet`]).
    Taps,
}

impl Identity {
    /// Whether a set of this identity is dumped on a fixture file and carries its `# fixture` line.
    #[must_use]
    pub fn on_fixture(self) -> bool {
        matches!(
            self,
            Identity::FixtureManifest
                | Identity::FixtureMtpManifest
                | Identity::FixtureNemotronLogits
        )
    }
}

/// The ik build a family's sets must name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    /// The pin itself.
    Is(&'static str),
    /// The pin, `+` and a patch: a tree patched on top of the pin and named
    /// after it (the draft tree's `db517b69+dsv41-draft <patch>`).
    Patched(&'static str),
}

impl Build {
    /// Whether `build`, a set's `# build` or its run's head, is this one.
    #[must_use]
    pub fn names(self, build: &str) -> bool {
        match self {
            Build::Is(pin) => build == pin,
            Build::Patched(pin) => build
                .strip_prefix(pin)
                .and_then(|p| p.strip_prefix('+'))
                .is_some_and(|patch| !patch.is_empty()),
        }
    }

    /// What a set must name, as a refusal prints it.
    #[must_use]
    pub fn want(self) -> String {
        match self {
            Build::Is(pin) => pin.to_string(),
            Build::Patched(pin) => format!("{pin}+<patch>"),
        }
    }
}

/// One family of reference sets.
#[derive(Debug)]
pub struct Family {
    /// The family's name, as `refset-check` prints it.
    pub name: &'static str,
    /// The sets in place, under [`crate::data_dir`]; a directory for a
    /// manifest family, the file (greedy) or the run's tag path (KLD)
    /// otherwise.
    pub sets: &'static [&'static str],
    /// The name a set takes for the file the tree runs, when that differs
    /// from its base name (the V4.1 node dumps' suffix, [`gguf::v41::set`]).
    pub resolve: Option<fn(&str) -> String>,
    /// The recipe that writes a set of the family.
    pub recipe: &'static str,
    /// Where a set states what it was dumped from.
    pub identity: Identity,
    /// The `# arch` every set must carry, for a manifest family.
    pub arch: Option<&'static str>,
    /// The build every set must name: ik's, or for a fork comparison
    /// family the fork's commit.
    pub build: Option<Build>,
    /// The model file the tree runs, for a family whose identity is a file.
    /// It can fail: a fixture family's file is found by a directory listing,
    /// which finds none or several.
    pub runs: Option<fn() -> Result<String, RefError>>,
    /// The draft file the tree runs, for [`Identity::ManifestAndDraft`],
    /// [`Identity::LcppDsparkCalls`] and an [`Identity::MtpManifest`] or
    /// [`Identity::FixtureMtpManifest`] family whose draft is its own file.
    pub draft_runs: Option<fn() -> Result<String, RefError>>,
    /// The gate recipes that read the family.
    pub consumers: &'static [&'static str],
}

impl Family {
    /// The path of set `name` of this family under the data directory.
    #[must_use]
    pub fn path(&self, name: &str) -> PathBuf {
        self.path_in(&crate::data_dir(), name)
    }

    /// The path of set `name` of this family under `data_dir`: the one place a set's name is resolved.
    /// A fixture family's sets of a fixture variant ([`crate::fixture::variant_of`] the file the tree
    /// runs) carry the variant's tag ([`crate::fixture::variant_set_name`]); with no fixture file to
    /// ask, or a base fixture, the name is the family's own, and [`Family::runs`] refuses by name
    /// what the file is not.
    #[must_use]
    pub fn path_in(&self, data_dir: &Path, name: &str) -> PathBuf {
        let name = self.resolve.map_or_else(|| name.to_string(), |f| f(name));
        let variant = if self.identity.on_fixture() {
            self.runs()
                .ok()
                .and_then(|file| crate::fixture::variant_of(Path::new(&file)).ok().flatten())
        } else {
            None
        };
        data_dir.join(match variant {
            Some(tag) => crate::fixture::variant_set_name(&tag, &name),
            None => name,
        })
    }

    /// The paths of the sets in place.
    #[must_use]
    pub fn in_place(&self) -> Vec<PathBuf> {
        self.sets.iter().map(|s| self.path(s)).collect()
    }

    /// The model file the tree runs, for a family whose identity is a file.
    pub fn runs(&self) -> Result<String, RefError> {
        match self.runs {
            Some(f) => f(),
            None => Err(RefError::Missing {
                path: PathBuf::new(),
                what: format!("the {} family names no model file", self.name),
            }),
        }
    }

    /// `dumped_from`, the model file set `set` states in its `line`, against
    /// the file the tree runs: [`RefError::Stale`] unless the two paths are
    /// the same string. A set that states none is stale too — nothing says
    /// which file it came from. A fixture identity ([`Identity::on_fixture`])
    /// takes a path of the run file's file name: its content is the
    /// `# fixture` line, which every reader of a fixture identity checks next
    /// ([`Family::check_fixture`]).
    pub fn check_file(
        &self,
        set: &Path,
        line: &str,
        dumped_from: Option<&str>,
    ) -> Result<(), RefError> {
        let runs = self.runs()?;
        if !self.identity.on_fixture() {
            return check_same(set, line, dumped_from, &runs);
        }
        let same_name =
            |path: &str| file_name(path).is_some() && file_name(path) == file_name(&runs);
        match dumped_from {
            Some(stated) if stated == runs || same_name(stated) => Ok(()),
            Some(stated) => Err(RefError::Stale {
                set: set.display().to_string(),
                dumped_from: format!(
                    "{stated} (a fixture set: its file name is not the run file's)"
                ),
                runs,
            }),
            None => check_same(set, line, None, &runs),
        }
    }

    /// The draft model `set` states, against the draft file the tree runs.
    /// A fixture identity ([`Identity::on_fixture`]) takes a path of the
    /// draft file's file name: the draft of a fixture file is part of the
    /// same fixture content, whose `# fixture` line the set's checks read
    /// ([`Family::check_fixture`]).
    pub fn check_draft(&self, set: &Path, dumped_from: Option<&str>) -> Result<(), RefError> {
        let runs = self.draft_runs.ok_or_else(|| RefError::Missing {
            path: set.to_path_buf(),
            what: format!("the {} family names no draft file", self.name),
        })?()?;
        if !self.identity.on_fixture() {
            return check_same(set, "# draft_model", dumped_from, &runs);
        }
        let same_name =
            |path: &str| file_name(path).is_some() && file_name(path) == file_name(&runs);
        match dumped_from {
            Some(stated) if stated == runs || same_name(stated) => Ok(()),
            Some(stated) => Err(RefError::Stale {
                set: set.display().to_string(),
                dumped_from: format!(
                    "{stated} (a fixture set: its file name is not the run draft file's)"
                ),
                runs,
            }),
            None => check_same(set, "# draft_model", None, &runs),
        }
    }

    /// `stated`, the text after the tab of the `# fixture` line set `set`
    /// carries, against the fixture file the tree runs
    /// ([`crate::fixture::line`] of [`Family::runs`]): [`RefError::Stale`]
    /// unless the two lines are the same string, naming both. A set that states
    /// none is stale too — nothing says which generation of the fixture it came
    /// from. A family whose identity is not a fixture one takes any set.
    pub fn check_fixture(&self, set: &Path, stated: Option<&str>) -> Result<(), RefError> {
        if !self.identity.on_fixture() {
            return Ok(());
        }
        let runs = self.runs()?;
        crate::fixture::check_stated(set, stated, Path::new(&runs)).map_err(|e| match e {
            RefError::Stale {
                set,
                dumped_from,
                runs: line,
            } => RefError::Stale {
                set,
                dumped_from,
                runs: format!("{line} (the fixture line of {runs})"),
            },
            e => e,
        })
    }

    /// `build`, the ik build set `set` names, against the family's
    /// ([`Build::names`]): [`RefError::Foreign`] otherwise. A family without
    /// a pin takes any build.
    pub fn check_build(&self, set: &Path, build: Option<&str>) -> Result<(), RefError> {
        let Some(pin) = self.build else {
            return Ok(());
        };
        if build.is_some_and(|b| pin.names(b)) {
            return Ok(());
        }
        Err(RefError::Foreign {
            set: set.display().to_string(),
            family: self.name,
            field: "build",
            got: build.unwrap_or("(no build line)").to_string(),
            want: pin.want(),
        })
    }

    /// `stated`, the checkpoint set `set` names (`<repo>@<revision>`),
    /// against the revision an [`Identity::Checkpoint`] family pins:
    /// [`RefError::Stale`] unless the revision after `@` is that one.
    pub fn check_revision(&self, set: &Path, stated: Option<&str>) -> Result<(), RefError> {
        let Identity::Checkpoint { revision } = self.identity else {
            return Err(RefError::Missing {
                path: set.to_path_buf(),
                what: format!("the {} family pins no checkpoint", self.name),
            });
        };
        let named = stated.and_then(|s| s.rsplit_once('@')).map(|(_, r)| r);
        if named == Some(revision) {
            return Ok(());
        }
        Err(RefError::Stale {
            set: set.display().to_string(),
            dumped_from: stated.map_or_else(
                || "an unstated checkpoint (the set has no # checkpoint line)".to_string(),
                str::to_string,
            ),
            runs: revision.to_string(),
        })
    }

    /// `arch`, the architecture set `set` names, against the family's: a set
    /// of a manifest family must name it.
    pub fn check_arch(&self, set: &Path, arch: Option<&str>) -> Result<(), RefError> {
        match self.arch {
            Some(want) if arch != Some(want) => Err(RefError::Foreign {
                set: set.display().to_string(),
                family: self.name,
                field: "arch",
                got: arch.unwrap_or("(no # arch line)").to_string(),
                want: want.to_string(),
            }),
            _ => Ok(()),
        }
    }
}

/// What a set states it was dumped from, once its family's check passed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    /// The model file (or, for a checkpoint family, the checkpoint) it states.
    pub dumped_from: String,
    /// The draft file, for [`Identity::ManifestAndDraft`], [`Identity::LcppDsparkCalls`]
    /// and an MTP family with one.
    pub draft: Option<String>,
    /// The ik build it names, where the family's sets record one.
    pub build: Option<String>,
}

impl Family {
    /// The set at `path` checked against this family through the family's
    /// reader: a directory for a manifest family, the tsv for
    /// [`Identity::ArgmaxHeader`], and for [`Identity::RunLog`] the base's
    /// `.kld` file or its tag's path. A manifest set of a family whose
    /// reader checks the set's whole content ([`crate::arch::check_inputs`])
    /// is held to it too. The error is the reader's or the check's.
    pub fn check_set(&self, path: &Path) -> Result<Provenance, RefError> {
        let stated = |s: Option<&str>| s.unwrap_or("-").to_string();
        match self.identity {
            Identity::Manifest | Identity::FixtureManifest => {
                let man = crate::ik::RefManifest::open(path, self)?;
                crate::arch::check_inputs(self, path, &man)?;
                Ok(Provenance {
                    dumped_from: stated(man.header.model()),
                    draft: None,
                    build: man.build,
                })
            }
            Identity::ManifestAndDraft => {
                let set = crate::dsref::Dsref::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: set.draft_model,
                    build: set.build,
                })
            }
            Identity::MtpManifest | Identity::FixtureMtpManifest => {
                let set = crate::mtpref::MtpSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: set.draft_model,
                    build: set.build,
                })
            }
            Identity::ArgmaxHeader => {
                crate::greedy::check(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(crate::greedy::dumped_from(path)?.as_deref()),
                    draft: None,
                    build: None,
                })
            }
            Identity::RunLog => {
                let tag_path = if path.extension().is_some_and(|e| e == "kld") {
                    path.with_extension("")
                } else {
                    path.to_path_buf()
                };
                let tag = tag_path
                    .file_name()
                    .and_then(|t| t.to_str())
                    .ok_or_else(|| RefError::Missing {
                        path: path.to_path_buf(),
                        what: format!("{} names no run", path.display()),
                    })?;
                let kld = tag_path.with_file_name(format!("{tag}.kld"));
                let run = crate::kld::check(&kld, tag, self)?;
                Ok(Provenance {
                    dumped_from: stated(run.model.as_deref()),
                    draft: None,
                    build: run.head,
                })
            }
            Identity::ForkManifest { .. } => {
                let set = crate::visref::VisrefSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: None,
                    build: set.build,
                })
            }
            Identity::Clefvis(..) => {
                let set = crate::clefvis::ClefvisSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.man.header.model()),
                    draft: None,
                    build: set.man.build,
                })
            }
            Identity::Emb2(..) => {
                let set = crate::emb2::Emb2Set::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.man.header.model()),
                    draft: None,
                    build: set.man.build,
                })
            }
            Identity::Checkpoint { .. } => {
                let set = crate::vision::VisionSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.checkpoint.as_deref()),
                    draft: None,
                    build: None,
                })
            }
            Identity::Vocabulary => {
                let set = crate::tokenizer::TokenizerSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.vocabulary.as_deref()),
                    draft: None,
                    build: set.build(),
                })
            }
            Identity::DequantManifest => {
                let set = crate::dequant::DequantSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: None,
                    build: set.build(),
                })
            }
            Identity::QuantManifest { .. } => {
                let set = crate::quant::QuantSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: None,
                    build: set.build,
                })
            }
            Identity::HfMap { .. } => {
                let set = crate::hfmap::HfMapSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: None,
                    build: set.harness,
                })
            }
            Identity::NemotronLogits | Identity::FixtureNemotronLogits => {
                let set = crate::nemotron::LogitsSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: None,
                    build: set.build,
                })
            }
            Identity::Taps => {
                let set = crate::arch::mistral5::TapSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: None,
                    build: set.build,
                })
            }
            Identity::LcppDsparkCalls => {
                let set = crate::lcppdspark::DsparkSet::open(path, self)?;
                Ok(Provenance {
                    dumped_from: stated(set.model.as_deref()),
                    draft: set.draft_model,
                    build: set.build,
                })
            }
        }
    }
}

/// The last component of `path`, `None` for a path that ends in none.
fn file_name(path: &str) -> Option<&std::ffi::OsStr> {
    Path::new(path).file_name()
}

/// [`RefError::Stale`] unless `dumped_from` is `runs`.
pub(crate) fn check_same(
    set: &Path,
    line: &str,
    dumped_from: Option<&str>,
    runs: &str,
) -> Result<(), RefError> {
    if dumped_from == Some(runs) {
        return Ok(());
    }
    Err(RefError::Stale {
        set: set.display().to_string(),
        dumped_from: dumped_from.map_or_else(
            || format!("an unstated file (the set has no {line} line)"),
            str::to_string,
        ),
        runs: runs.to_string(),
    })
}
