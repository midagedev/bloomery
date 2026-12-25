//! One set of the family, read by name and size: the header lines, the rows, the dumped positions and the form of each list.
//! [`check_inputs`] holds a set to the recipe its name states; a gate reads through [`GlmSet`] after it.

use crate::RefError;
use crate::arch::prompt_tables::{self, Greedy, Top};
use crate::ik::{Layout, RefManifest, RowKind, ref_ints, ref_tensor_of_in};

/// The last positions the final norm and the logits are dumped at.
pub const LAST_ROWS: usize = 4;

/// What a set's name fixes of its content (`RECIPE` of `tools/ref/glm54_ref.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub tokens: usize,
    pub index_topk: usize,
    /// Greedy steps dumped to `greedy.tsv`, 0 for a set without the table.
    pub greedy: usize,
}

/// The recipe of the set named `set`, with or without the `fx_` prefix.
#[must_use]
pub fn recipe(set: &str) -> Option<Recipe> {
    let name = set
        .strip_prefix("fx_")
        .unwrap_or(set)
        .strip_prefix("ref_glm54_")?;
    let (tokens, index_topk, greedy) = match name {
        "short" => (120, 2048, 16),
        "mid" => (600, 2048, 0),
        "mid_k64" => (600, 64, 0),
        "long" => (2300, 2048, 0),
        _ => return None,
    };
    Some(Recipe {
        tokens,
        index_topk,
        greedy,
    })
}

/// The loop's shape, the `# regions` line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regions {
    pub prelude: usize,
    pub body: usize,
    pub coda: usize,
    pub cycles: usize,
}

impl Regions {
    /// The layer visits of one forward.
    #[must_use]
    pub fn slots(self) -> usize {
        self.prelude + self.cycles * self.body + self.coda
    }

    /// Whether slot `s` is a visit of the loop's second or a later walk, which runs no indexer.
    #[must_use]
    pub fn later_walk(self, s: usize) -> bool {
        s >= self.prelude + self.body && s < self.prelude + self.cycles * self.body
    }
}

/// The dumped positions of an `n`-id prompt: the first two, the window's and the selection's boundaries, and the last
/// [`LAST_ROWS`] (`dumped_positions` of the writer).
#[must_use]
pub fn dumped_positions(n: usize, window: usize, index_topk: usize) -> Vec<usize> {
    let bounds = [window, index_topk]
        .into_iter()
        .flat_map(|b| [b.saturating_sub(1), b, b + 1]);
    let mut p: Vec<usize> = [0, 1]
        .into_iter()
        .chain(bounds)
        .chain(n.saturating_sub(LAST_ROWS)..n)
        .filter(|&p| p < n)
        .collect();
    p.sort_unstable();
    p.dedup();
    p
}

/// A read set: its header held, its dumped positions checked. The row readers take the writer's names.
#[derive(Debug)]
pub struct GlmSet<'a> {
    man: &'a RefManifest,
    /// The prompt, `# tokens`.
    pub tokens: &'a [u32],
    pub index_topk: usize,
    pub window: usize,
    pub regions: Regions,
    pub hidden: usize,
    pub vocab: usize,
    /// Experts a layer holds, and the experts a token routes to.
    pub experts: usize,
    pub experts_per_token: usize,
    /// The slots that run an indexer, ascending.
    pub full_slots: Vec<usize>,
    /// The slots whose layer routes, ascending.
    pub moe_slots: Vec<usize>,
    /// The dumped positions, ascending.
    pub positions: Vec<usize>,
}

/// The text after the tab of the manifest's `# <key>` line.
fn line<'m>(man: &'m RefManifest, key: &str) -> Result<&'m str, RefError> {
    let head = format!("# {key}\t");
    man.header
        .other
        .iter()
        .find_map(|l| l.strip_prefix(head.as_str()))
        .ok_or_else(|| {
            RefError::missing(
                &man.dir,
                format!("{}: no `# {key}` line", man.dir.display()),
            )
        })
}

/// The numbers of the `# <key>` line, split on tabs and commas.
fn numbers(man: &RefManifest, key: &str) -> Result<Vec<usize>, RefError> {
    let text = line(man, key)?;
    text.split(['\t', ','])
        .map(|v| {
            v.parse().map_err(|_| {
                RefError::malformed(
                    man.dir.display(),
                    format!("`# {key}` {text:?}: {v:?} is not a number"),
                )
            })
        })
        .collect()
}

fn number(man: &RefManifest, key: &str) -> Result<usize, RefError> {
    match numbers(man, key)?.as_slice() {
        &[v] => Ok(v),
        v => Err(RefError::malformed(
            man.dir.display(),
            format!("`# {key}` holds {} numbers, want one", v.len()),
        )),
    }
}

impl<'a> GlmSet<'a> {
    /// The header of the set `man` and its `positions` row. Refused by name: a missing header line, a slot list that is not
    /// ascending or names a slot past the loop's, an indexer on a later walk, and positions other than
    /// [`dumped_positions`] of the header.
    pub fn read(man: &'a RefManifest) -> Result<GlmSet<'a>, RefError> {
        let bad = |what: String| RefError::malformed(man.dir.display(), what);
        let tokens = prompt_tables::tokens(man)?;
        if man.header.tokens_count != Some(tokens.len() as u64) || tokens.is_empty() {
            return Err(bad(format!(
                "`# tokens` holds {} ids, `# tokens_count` {:?}",
                tokens.len(),
                man.header.tokens_count
            )));
        }
        let regions = match numbers(man, "regions")?.as_slice() {
            &[prelude, body, coda, cycles] => Regions {
                prelude,
                body,
                coda,
                cycles,
            },
            v => return Err(bad(format!("`# regions` holds {v:?}, want four numbers"))),
        };
        let mut set = GlmSet {
            man,
            tokens,
            index_topk: number(man, "index_topk")?,
            window: number(man, "swa_window")?,
            regions,
            hidden: number(man, "hidden")?,
            vocab: number(man, "vocab")?,
            experts: number(man, "experts")?,
            experts_per_token: number(man, "experts_per_token")?,
            full_slots: numbers(man, "full_slots")?,
            moe_slots: numbers(man, "moe_slots")?,
            positions: Vec::new(),
        };
        if set.index_topk == 0 || set.hidden == 0 || set.experts_per_token == 0 {
            return Err(bad(format!(
                "index_topk {}, hidden {}, experts_per_token {}: none may be 0",
                set.index_topk, set.hidden, set.experts_per_token
            )));
        }
        for (key, slots) in [
            ("full_slots", &set.full_slots),
            ("moe_slots", &set.moe_slots),
        ] {
            if slots.windows(2).any(|w| w[0] >= w[1]) || slots.iter().any(|&s| s >= regions.slots())
            {
                return Err(bad(format!(
                    "`# {key}` {slots:?} is not an ascending list below {} slots",
                    regions.slots()
                )));
            }
        }
        if let Some(s) = set.full_slots.iter().find(|&&s| regions.later_walk(s)) {
            return Err(bad(format!(
                "`# full_slots` names slot {s}, a later walk's, which runs no indexer"
            )));
        }
        set.positions = dumped_positions(tokens.len(), set.window, set.index_topk);
        let got = set.int_row("positions", set.positions.len(), 1, "IN")?;
        if got
            .iter()
            .map(|&p| i64::from(p))
            .ne(set.positions.iter().map(|&p| p as i64))
        {
            return Err(bad(format!(
                "positions {got:?}, the recipe of the header gives {:?}",
                set.positions
            )));
        }
        Ok(set)
    }

    /// An f32 row of `ne0` values in each of `ne1` rows, its file read and finite.
    fn f32_row(&self, name: &str, ne0: usize, ne1: usize, op: &str) -> Result<Vec<f32>, RefError> {
        let row = self.man.tensor(name, 0)?;
        row.expect(name, "f32", [ne0 as u64, ne1 as u64, 1, 1], op)?;
        ref_tensor_of_in(&self.man.dir, row)
    }

    /// The integers of an i32 row of `ne0` by `ne1`, from its `.i32` twin.
    fn int_row(&self, name: &str, ne0: usize, ne1: usize, op: &str) -> Result<Vec<i32>, RefError> {
        let row = self.man.tensor(name, 0)?;
        row.expect(name, "i32", [ne0 as u64, ne1 as u64, 1, 1], op)?;
        let v = ref_ints(self.man, name, 0, RowKind::Tensor, Layout::Flat)?;
        if v.len() != ne0 * ne1 {
            return Err(RefError::malformed(
                self.man.dir.display(),
                format!(
                    "{name}: the integer twin holds {} values, the row {ne0} x {ne1}",
                    v.len()
                ),
            ));
        }
        v.into_iter()
            .map(|x| {
                i32::try_from(x).map_err(|_| {
                    RefError::malformed(self.man.dir.display(), format!("{name}: {x} is no i32"))
                })
            })
            .collect()
    }

    fn per_position(&self, name: &str, ne0: usize, op: &str) -> Result<Vec<f32>, RefError> {
        self.f32_row(name, ne0, self.positions.len(), op)
    }

    /// The embedded rows at the dumped positions.
    pub fn embd(&self) -> Result<Vec<f32>, RefError> {
        self.per_position("embd", self.hidden, "GET_ROWS")
    }

    /// The residual after slot `slot`'s layer.
    pub fn l_out(&self, slot: usize) -> Result<Vec<f32>, RefError> {
        self.per_position(&format!("l_out-{slot}"), self.hidden, "ADD")
    }

    /// Walk `cycle`'s damp gate, one value a position of the whole prompt.
    pub fn loop_beta(&self, cycle: usize) -> Result<Vec<f32>, RefError> {
        self.f32_row(
            &format!("loop_beta-{cycle}"),
            self.tokens.len(),
            1,
            "SIGMOID",
        )
    }

    /// Walk `cycle`'s committed exit `x + beta (h - x)` at the dumped positions.
    pub fn loop_exit(&self, cycle: usize) -> Result<Vec<f32>, RefError> {
        self.per_position(&format!("loop_exit-{cycle}"), self.hidden, "ADD")
    }

    /// A row of `min(index_topk, n)` ids a dumped position: the first `min(index_topk, p + 1)` are the list of `p`,
    /// ascending and at most `p`, the rest -1.
    fn lists(&self, name: &str) -> Result<Vec<Vec<u32>>, RefError> {
        let k = self.index_topk.min(self.tokens.len());
        let flat = self.int_row(name, k, self.positions.len(), "TOP_K")?;
        flat.chunks(k)
            .zip(&self.positions)
            .map(|(row, &p)| {
                let (ids, pad) = row.split_at(self.index_topk.min(p + 1));
                let ascending = ids.windows(2).all(|w| w[0] < w[1]);
                let visible = ids.iter().all(|&i| usize::try_from(i).is_ok_and(|i| i <= p));
                if !ascending || !visible || pad.iter().any(|&i| i != -1) {
                    return Err(RefError::malformed(
                        self.man.dir.display(),
                        format!("{name}: position {p}'s row {row:?} is not an ascending list of ids up to {p}, then -1"),
                    ));
                }
                Ok(ids.iter().map(|&i| i.unsigned_abs()).collect())
            })
            .collect()
    }

    /// Full layer `slot`'s list at each dumped position.
    pub fn top_k(&self, slot: usize) -> Result<Vec<Vec<u32>>, RefError> {
        self.lists(&format!("indexer_top_k-{slot}"))
    }

    /// Full layer `slot`'s score gap between its list's last row and the first left out, -1 where nothing is left out.
    pub fn margin(&self, slot: usize) -> Result<Vec<f32>, RefError> {
        self.f32_row(
            &format!("indexer_margin-{slot}"),
            self.positions.len(),
            1,
            "SUB",
        )
    }

    /// Slot `slot`'s routed experts and their weights, `experts_per_token` a dumped position, the ids ascending.
    pub fn moe(&self, slot: usize) -> Result<(Vec<u32>, Vec<f32>), RefError> {
        let k = self.experts_per_token;
        let name = format!("ffn_moe_topk-{slot}");
        let ids = self.int_row(&name, k, self.positions.len(), "ARGSORT")?;
        let bad = |w: &str| RefError::malformed(self.man.dir.display(), format!("{name}: {w}"));
        for row in ids.chunks(k) {
            let in_range = row
                .iter()
                .all(|&e| usize::try_from(e).is_ok_and(|e| e < self.experts));
            if !in_range || row.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad(&format!(
                    "{row:?} is not an ascending list of experts below {}",
                    self.experts
                )));
            }
        }
        let weights = self.per_position(&format!("ffn_moe_weights-{slot}"), k, "ROUTE")?;
        Ok((ids.into_iter().map(i32::unsigned_abs).collect(), weights))
    }

    /// The final-normed rows of the last positions.
    pub fn result_norm(&self) -> Result<Vec<f32>, RefError> {
        self.f32_row("result_norm", self.hidden, self.last_rows(), "RMS_NORM")
    }

    /// The logits of the last positions.
    pub fn result_output(&self) -> Result<Vec<f32>, RefError> {
        self.f32_row("result_output", self.vocab, self.last_rows(), "MUL_MAT")
    }

    fn last_rows(&self) -> usize {
        LAST_ROWS.min(self.tokens.len())
    }

    /// The id the next-token layer embeds at each position.
    pub fn mtp_next(&self) -> Result<Vec<u32>, RefError> {
        let v = self.int_row("mtp_next", self.tokens.len(), 1, "IN")?;
        v.into_iter()
            .map(|i| {
                u32::try_from(i).map_err(|_| {
                    RefError::malformed(
                        self.man.dir.display(),
                        format!("mtp_next: {i} is no token id"),
                    )
                })
            })
            .collect()
    }

    /// The next-token layer's output after its shared head norm, at the dumped positions.
    pub fn mtp_norm(&self) -> Result<Vec<f32>, RefError> {
        self.per_position("mtp_norm", self.hidden, "RMS_NORM")
    }

    /// The target head over [`Self::mtp_norm`] at the last positions.
    pub fn mtp_output(&self) -> Result<Vec<f32>, RefError> {
        self.f32_row("mtp_output", self.vocab, self.last_rows(), "MUL_MAT")
    }

    /// The next-token layer's list at each dumped position.
    pub fn mtp_top_k(&self) -> Result<Vec<Vec<u32>>, RefError> {
        self.lists("mtp_top_k")
    }

    /// [`Self::margin`] of the next-token layer's list.
    pub fn mtp_margin(&self) -> Result<Vec<f32>, RefError> {
        self.f32_row("mtp_margin", self.positions.len(), 1, "SUB")
    }

    /// The last position's top logits.
    pub fn topk_table(&self) -> Result<Vec<Top>, RefError> {
        prompt_tables::topk(self.man)
    }

    /// The greedy continuation of a set that holds one.
    pub fn greedy(&self) -> Result<Greedy, RefError> {
        prompt_tables::greedy(self.man)
    }

    /// The names of the rows a set of this header holds.
    fn row_names(&self) -> Vec<String> {
        let mut names: Vec<String> = [
            "positions",
            "embd",
            "result_norm",
            "result_output",
            "mtp_next",
            "mtp_norm",
            "mtp_output",
            "mtp_top_k",
            "mtp_margin",
        ]
        .map(str::to_string)
        .into();
        names.extend((0..self.regions.slots()).map(|s| format!("l_out-{s}")));
        for c in 0..self.regions.cycles {
            names.extend([format!("loop_beta-{c}"), format!("loop_exit-{c}")]);
        }
        for s in &self.full_slots {
            names.extend([format!("indexer_top_k-{s}"), format!("indexer_margin-{s}")]);
        }
        for s in &self.moe_slots {
            names.extend([format!("ffn_moe_topk-{s}"), format!("ffn_moe_weights-{s}")]);
        }
        names
    }

    /// The set against `recipe`: the prompt's length and `index_topk`, every row by name with no row beside them, every
    /// file read at its size, the lists' form, the gates in [0, 1], the next-token layer's ids, and the two tables.
    pub fn check(&self, recipe: Recipe) -> Result<(), RefError> {
        let bad = |what: String| RefError::malformed(self.man.dir.display(), what);
        if (self.tokens.len(), self.index_topk) != (recipe.tokens, recipe.index_topk) {
            return Err(bad(format!(
                "{} ids at index_topk {}, the set's recipe is {} ids at index_topk {}",
                self.tokens.len(),
                self.index_topk,
                recipe.tokens,
                recipe.index_topk
            )));
        }
        let mut held: Vec<(&str, u32)> = self
            .man
            .tensors
            .iter()
            .map(|r| (r.name.as_str(), r.occurrence))
            .collect();
        held.sort_unstable();
        let mut want = self.row_names();
        want.sort_unstable();
        if let Some(name) = want
            .iter()
            .find(|n| held.binary_search(&(n.as_str(), 0)).is_err())
        {
            return Err(RefError::missing(
                &self.man.dir,
                format!("{}: no row `{name}`", self.man.dir.display()),
            ));
        }
        if held.len() != want.len() {
            return Err(bad(format!(
                "{} rows, the header's slots make {}",
                held.len(),
                want.len()
            )));
        }
        self.embd()?;
        for s in 0..self.regions.slots() {
            self.l_out(s)?;
        }
        for c in 0..self.regions.cycles {
            if let Some(b) = self
                .loop_beta(c)?
                .into_iter()
                .find(|b| !(0.0..=1.0).contains(b))
            {
                return Err(bad(format!("loop_beta-{c} holds {b}, no sigmoid value")));
            }
            self.loop_exit(c)?;
        }
        for &s in &self.full_slots {
            self.top_k(s)?;
            self.margin(s)?;
        }
        for &s in &self.moe_slots {
            self.moe(s)?;
        }
        self.result_norm()?;
        self.result_output()?;
        self.mtp_norm()?;
        self.mtp_output()?;
        self.mtp_top_k()?;
        self.mtp_margin()?;
        self.check_tables(recipe)
    }

    /// `topk.tsv`, `greedy.tsv` where the recipe continues, and `mtp_next`: the next prompt id at each position, the
    /// prompt's own argmax at the last.
    fn check_tables(&self, recipe: Recipe) -> Result<(), RefError> {
        let bad = |what: String| RefError::malformed(self.man.dir.display(), what);
        let first = self
            .topk_table()?
            .first()
            .map(|t| t.id)
            .ok_or_else(|| bad("topk.tsv holds no row".to_string()))?;
        if recipe.greedy > 0 {
            let g = self.greedy()?;
            if g.ids.len() != recipe.greedy {
                return Err(bad(format!(
                    "{} greedy steps, the recipe has {}",
                    g.ids.len(),
                    recipe.greedy
                )));
            }
        }
        let want: Vec<u32> = self.tokens.iter().skip(1).copied().chain([first]).collect();
        let next = self.mtp_next()?;
        if next != want {
            let at = next
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(bad(format!(
                "mtp_next[{at}] is {}, want {} (the prompt shifted by one, then the argmax)",
                next[at], want[at]
            )));
        }
        Ok(())
    }
}

/// The whole content of the set `set` of the family, read from `man`, held to its recipe.
pub fn check_inputs(man: &RefManifest, set: &str) -> Result<(), RefError> {
    let recipe = recipe(set).ok_or_else(|| {
        RefError::malformed(man.dir.display(), format!("no recipe for the set {set}"))
    })?;
    GlmSet::read(man)?.check(recipe)
}
