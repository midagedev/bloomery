//! One set of the family, read by name and size: the header lines, the rows, the dumped positions and the form of each
//! layer's picks. [`check_inputs`] holds a set to the recipe its name states; a gate reads through [`LingSet`] after it.

use crate::RefError;
use crate::arch::prompt_tables::{self, Greedy, Top};
use crate::arch::set_rows::{f32_row, int_row, number, numbers};
use crate::ik::RefManifest;

/// The last positions the final norm and the logits are dumped at.
pub const LAST_ROWS: usize = 4;
/// The first positions dumped.
const FIRST_ROWS: usize = 5;
/// The positions dumped at the end of the prompt, and around the selection's first bite on each side of it.
const TAIL_ROWS: usize = 8;
const AROUND: usize = 4;
/// The publisher's SwiGLU limit, on the experts and the shared expert of the released model's last layers.
pub const LIMIT: f32 = 10.0;

/// What a set's name fixes of its content (`RECIPE` of `tools/ref/ling33_ref.py`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recipe {
    pub tokens: usize,
    pub index_topk: usize,
    /// Greedy steps dumped to `greedy.tsv`, 0 for a set without the table.
    pub greedy: usize,
    /// The SwiGLU limit of every layer that has one: [`LIMIT`], or a smaller one that stands in for it so that the clamp
    /// bites, as the header's `# swiglu_cut` then shows.
    pub limit: f32,
}

/// The recipe of the set named `set`, with or without the `fx_` prefix.
#[must_use]
pub fn recipe(set: &str) -> Option<Recipe> {
    let name = set
        .strip_prefix("fx_")
        .unwrap_or(set)
        .strip_prefix("ref_ling33_")?;
    let (tokens, index_topk, greedy, limit) = match name {
        "short" => (120, 2048, 16, LIMIT),
        "mid" => (600, 2048, 0, LIMIT),
        "mid_k64" => (600, 64, 0, LIMIT),
        "mid_c1" => (600, 2048, 0, 1.0),
        "long" => (2300, 2048, 0, LIMIT),
        _ => return None,
    };
    Some(Recipe {
        tokens,
        index_topk,
        greedy,
        limit,
    })
}

/// The dumped positions of an `n`-id prompt: the first [`FIRST_ROWS`], the [`AROUND`] on each side of the first position
/// whose selection can leave a pool out (`(index_topk / ratio + 1) * ratio - 1`) and the last [`TAIL_ROWS`]
/// (`dumped_positions` of the writer).
#[must_use]
pub fn dumped_positions(n: usize, index_topk: usize, ratio: usize) -> Vec<usize> {
    let edge = (index_topk / ratio + 1) * ratio - 1;
    let mut p: Vec<usize> = (0..FIRST_ROWS)
        .chain(edge.saturating_sub(AROUND)..=edge + AROUND)
        .chain(n.saturating_sub(TAIL_ROWS)..n)
        .filter(|&p| p < n)
        .collect();
    p.sort_unstable();
    p.dedup();
    p
}

/// A routed layer's picks at each dumped position.
#[derive(Debug)]
pub struct Routes {
    /// `experts_per_token` ids a position, ascending.
    pub ids: Vec<u32>,
    /// The weights in that order.
    pub weights: Vec<f32>,
    /// The group gap and the pick gap of each position, -1 where there is no such gap.
    pub margins: Vec<f32>,
}

/// A read set: its header held, its dumped positions checked. The row readers take the writer's names.
#[derive(Debug)]
pub struct LingSet<'a> {
    man: &'a RefManifest,
    /// The prompt, `# tokens`.
    pub tokens: &'a [u32],
    pub index_topk: usize,
    /// Tokens a CSA pool holds.
    pub index_ratio: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    /// The layers whose mixer is CSA, ascending.
    pub csa_layers: Vec<usize>,
    /// The layers that route, ascending.
    pub moe_layers: Vec<usize>,
    /// Experts a layer holds, and the experts a token routes to.
    pub experts: usize,
    pub experts_per_token: usize,
    /// Each layer's SwiGLU limit on its routed experts, 0 for none (`# swiglu_clamp_exp`).
    pub clamp: Vec<f32>,
    /// Each layer's SwiGLU limit on its shared expert, 0 for none (`# swiglu_clamp_shexp`).
    pub clamp_shared: Vec<f32>,
    /// The dumped positions, ascending.
    pub positions: Vec<usize>,
}

impl<'a> LingSet<'a> {
    /// The header of the set `man` and its `positions` row. Refused by name: a missing header line, a size that is 0, a
    /// layer list that is not ascending or names a layer past `# layers`, and positions other than [`dumped_positions`] of
    /// the header.
    pub fn read(man: &'a RefManifest) -> Result<LingSet<'a>, RefError> {
        let bad = |what: String| RefError::malformed(man.dir.display(), what);
        let tokens = prompt_tables::tokens(man)?;
        if man.header.tokens_count != Some(tokens.len() as u64) || tokens.is_empty() {
            return Err(bad(format!(
                "`# tokens` holds {} ids, `# tokens_count` {:?}",
                tokens.len(),
                man.header.tokens_count
            )));
        }
        let mut set = LingSet {
            man,
            tokens,
            index_topk: number(man, "index_topk")?,
            index_ratio: number(man, "index_ratio")?,
            hidden: number(man, "hidden")?,
            vocab: number(man, "vocab")?,
            layers: number(man, "layers")?,
            csa_layers: numbers(man, "csa_layers")?,
            moe_layers: numbers(man, "moe_layers")?,
            experts: number(man, "experts")?,
            experts_per_token: number(man, "experts_per_token")?,
            clamp: numbers(man, "swiglu_clamp_exp")?,
            clamp_shared: numbers(man, "swiglu_clamp_shexp")?,
            positions: Vec::new(),
        };
        for (key, limits) in [
            ("swiglu_clamp_exp", &set.clamp),
            ("swiglu_clamp_shexp", &set.clamp_shared),
        ] {
            if limits.len() != set.layers || limits.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
                return Err(bad(format!(
                    "`# {key}` {limits:?} is not a limit a layer of {} layers",
                    set.layers
                )));
            }
        }
        if set.index_ratio == 0
            || set.index_topk == 0
            || !set.index_topk.is_multiple_of(set.index_ratio)
        {
            return Err(bad(format!(
                "index_topk {} is not a positive multiple of index_ratio {}",
                set.index_topk, set.index_ratio
            )));
        }
        if set.hidden == 0 || set.layers == 0 || set.experts_per_token == 0 {
            return Err(bad(format!(
                "hidden {}, layers {}, experts_per_token {}: none may be 0",
                set.hidden, set.layers, set.experts_per_token
            )));
        }
        if set.experts_per_token > set.experts {
            return Err(bad(format!(
                "experts_per_token {} of {} experts",
                set.experts_per_token, set.experts
            )));
        }
        for (key, layers) in [
            ("csa_layers", &set.csa_layers),
            ("moe_layers", &set.moe_layers),
        ] {
            if layers.windows(2).any(|w| w[0] >= w[1]) || layers.iter().any(|&l| l >= set.layers) {
                return Err(bad(format!(
                    "`# {key}` {layers:?} is not an ascending list below {} layers",
                    set.layers
                )));
            }
        }
        set.positions = dumped_positions(tokens.len(), set.index_topk, set.index_ratio);
        let got = int_row(set.man, "positions", set.positions.len(), 1, "IN")?;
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

    /// Complete pools a position's selection may keep. The rows of its unfinished pool are kept outside the count.
    #[must_use]
    pub fn budget(&self) -> usize {
        self.index_topk / self.index_ratio
    }

    /// The width of an `indexer_pools` row.
    #[must_use]
    pub fn pool_width(&self) -> usize {
        self.budget().min(self.tokens.len() / self.index_ratio)
    }

    fn per_position(&self, name: &str, ne0: usize, op: &str) -> Result<Vec<f32>, RefError> {
        f32_row(self.man, name, ne0, self.positions.len(), op)
    }

    /// The embedded rows at the dumped positions.
    pub fn embd(&self) -> Result<Vec<f32>, RefError> {
        self.per_position("embd", self.hidden, "GET_ROWS")
    }

    /// Layer `l`'s mixer output, before the residual.
    pub fn attn_out(&self, l: usize) -> Result<Vec<f32>, RefError> {
        self.per_position(&format!("attn_out-{l}"), self.hidden, "MUL_MAT")
    }

    /// The residual after layer `l`.
    pub fn l_out(&self, l: usize) -> Result<Vec<f32>, RefError> {
        self.per_position(&format!("l_out-{l}"), self.hidden, "ADD")
    }

    /// Layer `l`'s routed experts, their weights and their two gaps.
    pub fn routes(&self, l: usize) -> Result<Routes, RefError> {
        let k = self.experts_per_token;
        let name = format!("ffn_moe_topk-{l}");
        let ids = int_row(self.man, &name, k, self.positions.len(), "ARGSORT")?;
        let bad = |name: &str, w: String| {
            RefError::malformed(self.man.dir.display(), format!("{name}: {w}"))
        };
        for row in ids.chunks(k) {
            let in_range = row
                .iter()
                .all(|&e| usize::try_from(e).is_ok_and(|e| e < self.experts));
            if !in_range || row.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad(
                    &name,
                    format!(
                        "{row:?} is not an ascending list of experts below {}",
                        self.experts
                    ),
                ));
            }
        }
        let wname = format!("ffn_moe_weights-{l}");
        let weights = self.per_position(&wname, k, "ROUTE")?;
        if let Some(w) = weights.iter().find(|w| **w <= 0.0) {
            return Err(bad(&wname, format!("{w} is no routing weight")));
        }
        let mname = format!("ffn_moe_margin-{l}");
        let margins = self.per_position(&mname, 2, "SUB")?;
        if let Some(m) = margins.iter().find(|m| **m < 0.0 && **m != -1.0) {
            return Err(bad(&mname, format!("{m} is no gap and not -1")));
        }
        Ok(Routes {
            ids: ids.into_iter().map(i32::unsigned_abs).collect(),
            weights,
            margins,
        })
    }

    /// The complete pools layer `l`'s selection keeps at each dumped position, ascending. The position's own pool is one
    /// of those that compete once its last row is there; unfinished, its rows are kept beside the list and are in none.
    pub fn pools(&self, l: usize) -> Result<Vec<Vec<u32>>, RefError> {
        let k = self.pool_width();
        let name = format!("indexer_pools-{l}");
        let flat = int_row(self.man, &name, k, self.positions.len(), "TOP_K")?;
        flat.chunks(k)
            .zip(&self.positions)
            .map(|(row, &p)| {
                let full = (p + 1) / self.index_ratio;
                let (ids, pad) = row.split_at(self.budget().min(full));
                let ascending = ids.windows(2).all(|w| w[0] < w[1]);
                let complete = ids.iter().all(|&i| usize::try_from(i).is_ok_and(|i| i < full));
                if !ascending || !complete || pad.iter().any(|&i| i != -1) {
                    return Err(RefError::malformed(
                        self.man.dir.display(),
                        format!("{name}: position {p}'s row {row:?} is not an ascending list of pools below {full}, then -1"),
                    ));
                }
                Ok(ids.iter().map(|&i| i.unsigned_abs()).collect())
            })
            .collect()
    }

    /// Layer `l`'s score gap between the last pool kept and the first left out at each dumped position, -1 where every
    /// complete pool is kept.
    pub fn pool_margin(&self, l: usize) -> Result<Vec<f32>, RefError> {
        let name = format!("indexer_margin-{l}");
        let margins = f32_row(self.man, &name, self.positions.len(), 1, "SUB")?;
        for (&m, &p) in margins.iter().zip(&self.positions) {
            let out = (p + 1) / self.index_ratio > self.budget();
            if (out && m < 0.0) || (!out && m != -1.0) {
                return Err(RefError::malformed(
                    self.man.dir.display(),
                    format!(
                        "{name}: position {p} holds {m}, {} is left out there",
                        if out { "a pool" } else { "nothing" }
                    ),
                ));
            }
        }
        Ok(margins)
    }

    /// The final-normed rows of the last positions.
    pub fn result_norm(&self) -> Result<Vec<f32>, RefError> {
        f32_row(
            self.man,
            "result_norm",
            self.hidden,
            self.last_rows(),
            "RMS_NORM",
        )
    }

    /// The logits of the last positions.
    pub fn result_output(&self) -> Result<Vec<f32>, RefError> {
        f32_row(
            self.man,
            "result_output",
            self.vocab,
            self.last_rows(),
            "MUL_MAT",
        )
    }

    fn last_rows(&self) -> usize {
        LAST_ROWS.min(self.tokens.len())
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
        let mut names: Vec<String> = ["positions", "embd", "result_norm", "result_output"]
            .map(str::to_string)
            .into();
        for l in 0..self.layers {
            names.extend([format!("attn_out-{l}"), format!("l_out-{l}")]);
        }
        for l in &self.moe_layers {
            names.extend([
                format!("ffn_moe_topk-{l}"),
                format!("ffn_moe_weights-{l}"),
                format!("ffn_moe_margin-{l}"),
            ]);
        }
        for l in &self.csa_layers {
            names.extend([format!("indexer_pools-{l}"), format!("indexer_margin-{l}")]);
        }
        names
    }

    /// Refused by name unless the model was loaded with the limits the set was written at: each layer's routed experts'
    /// (`swiglu_clamp_exp`) and shared expert's (`swiglu_clamp_shexp`), 0 for none. A gate holds its hparams to this.
    pub fn check_limits(&self, clamp: &[f32], clamp_shared: &[f32]) -> Result<(), RefError> {
        for (key, set, model) in [
            ("swiglu_clamp_exp", &self.clamp, clamp),
            ("swiglu_clamp_shexp", &self.clamp_shared, clamp_shared),
        ] {
            if set.as_slice() != model {
                return Err(RefError::malformed(
                    self.man.dir.display(),
                    format!("`# {key}` {set:?} is the set's, the model was loaded with {model:?}"),
                ));
            }
        }
        Ok(())
    }

    /// Every limit of the set is `limit`, and there is one. A limit below [`LIMIT`] must also have cut values of every
    /// kind on every routed layer that holds it (`# swiglu_cut`: the layer, then the routed experts' gate and up values
    /// cut and the shared expert's), or the set tests nothing.
    fn check_recipe_limit(&self, limit: f32) -> Result<(), RefError> {
        let bad = |what: String| RefError::malformed(self.man.dir.display(), what);
        let held: Vec<f32> = self
            .clamp
            .iter()
            .chain(&self.clamp_shared)
            .copied()
            .filter(|&v| v > 0.0)
            .collect();
        if held.is_empty() || held.iter().any(|&v| v != limit) {
            return Err(bad(format!(
                "SwiGLU limits {:?} and {:?}, the set's recipe holds {limit} wherever there is one",
                self.clamp, self.clamp_shared
            )));
        }
        if limit >= LIMIT {
            return Ok(());
        }
        let cut: Vec<u64> = numbers(self.man, "swiglu_cut")?;
        let limited: Vec<usize> = self
            .moe_layers
            .iter()
            .copied()
            .filter(|&l| self.clamp[l] > 0.0 || self.clamp_shared[l] > 0.0)
            .collect();
        let named: Vec<usize> = cut.iter().step_by(5).map(|&l| l as usize).collect();
        if cut.len() != 5 * limited.len() || named != limited {
            return Err(bad(format!(
                "`# swiglu_cut` {cut:?} is not five numbers for each of the layers {limited:?}"
            )));
        }
        if let Some(row) = cut.chunks(5).find(|row| row[1..].contains(&0)) {
            return Err(bad(format!(
                "`# swiglu_cut` {row:?}: the limit {limit} cuts no value of one kind on layer {}",
                row[0]
            )));
        }
        Ok(())
    }

    /// The set against `recipe`: the prompt's length, `index_topk` and SwiGLU limit, every row by name with no row beside
    /// them, every file read at its size, the picks' form, and the two tables.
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
        self.check_recipe_limit(recipe.limit)?;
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
                "{} rows, the header's layers make {}",
                held.len(),
                want.len()
            )));
        }
        self.embd()?;
        for l in 0..self.layers {
            self.attn_out(l)?;
            self.l_out(l)?;
        }
        for &l in &self.moe_layers {
            self.routes(l)?;
        }
        for &l in &self.csa_layers {
            self.pools(l)?;
            self.pool_margin(l)?;
        }
        self.result_norm()?;
        self.result_output()?;
        self.topk_table()?;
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
        Ok(())
    }
}

/// The whole content of the set `set` of the family, read from `man`, held to its recipe.
pub fn check_inputs(man: &RefManifest, set: &str) -> Result<(), RefError> {
    let recipe = recipe(set).ok_or_else(|| {
        RefError::malformed(man.dir.display(), format!("no recipe for the set {set}"))
    })?;
    LingSet::read(man)?.check(recipe)
}
