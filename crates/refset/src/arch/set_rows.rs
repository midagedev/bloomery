//! The header lines and typed rows of a set, as the reader of one family's sets takes them: a `# <key>` line's text and
//! numbers, and a `tensor` row's values under its name, shape, type and op. Every failure names the set and the line or row.

use crate::RefError;
use crate::ik::{Layout, RefManifest, RowKind, ref_ints, ref_tensor_of_in};

/// The text after the tab of the manifest's `# <key>` line.
pub(crate) fn line<'m>(man: &'m RefManifest, key: &str) -> Result<&'m str, RefError> {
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
pub(crate) fn numbers<T: std::str::FromStr>(
    man: &RefManifest,
    key: &str,
) -> Result<Vec<T>, RefError> {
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

/// The one number of the `# <key>` line.
pub(crate) fn number<T: std::str::FromStr + Copy>(
    man: &RefManifest,
    key: &str,
) -> Result<T, RefError> {
    match numbers(man, key)?.as_slice() {
        &[v] => Ok(v),
        v => Err(RefError::malformed(
            man.dir.display(),
            format!("`# {key}` holds {} numbers, want one", v.len()),
        )),
    }
}

/// An f32 row of `ne0` values in each of `ne1` rows, its file read and finite.
pub(crate) fn f32_row(
    man: &RefManifest,
    name: &str,
    ne0: usize,
    ne1: usize,
    op: &str,
) -> Result<Vec<f32>, RefError> {
    let row = man.tensor(name, 0)?;
    row.expect(name, "f32", [ne0 as u64, ne1 as u64, 1, 1], op)?;
    ref_tensor_of_in(&man.dir, row)
}

/// The integers of an i32 row of `ne0` by `ne1`, from its `.i32` twin.
pub(crate) fn int_row(
    man: &RefManifest,
    name: &str,
    ne0: usize,
    ne1: usize,
    op: &str,
) -> Result<Vec<i32>, RefError> {
    let row = man.tensor(name, 0)?;
    row.expect(name, "i32", [ne0 as u64, ne1 as u64, 1, 1], op)?;
    let v = ref_ints(man, name, 0, RowKind::Tensor, Layout::Flat)?;
    if v.len() != ne0 * ne1 {
        return Err(RefError::malformed(
            man.dir.display(),
            format!(
                "{name}: the integer twin holds {} values, the row {ne0} x {ne1}",
                v.len()
            ),
        ));
    }
    v.into_iter()
        .map(|x| {
            i32::try_from(x).map_err(|_| {
                RefError::malformed(man.dir.display(), format!("{name}: {x} is no i32"))
            })
        })
        .collect()
}
