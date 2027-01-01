//! The per-layer n-gram table's rows, decoded on the host a row at a time from the file's bytes.
//!
//! A row is `embedding_length_per_layer_input` values (96) in the type the file writes: Tencent's
//! files hold ggml's scale-less F8_E4M3 (96 B a row, every row in units the writer dropped),
//! llama.cpp's converter IQ4_NL (three 32-value blocks, 54 B a row) in the table's own units, and
//! ISTA-DASLab's Hy4.1-flash set BF16 (192 B a row), in a file of its own beside the model. The
//! engram delta norms a gathered row by its root mean square before anything else reads it
//! (llama.cpp's `build_engram`: `ggml_rms_norm(rows, 1.1920929e-07)`), so a positive factor on a row
//! leaves the delta's input as it was, but for the epsilon: a row of a real table has a mean square
//! of 0.25 and up in its own units (10,334 rows read of the converted Hy4.1-flash file), 2e6 times
//! the epsilon. Every form takes the one path.
//!
//! The table is larger than most hosts' memory (35.6 GB to 126.7 GB): a row is read from the file's
//! mapping where the hash points, never copied whole.

use gguf::arch::hy_v4_flash::allowed_types;
use gguf::{GgmlType, Split};

use super::names::ENGRAM_TABLE;
use crate::placement::PlacementError;

/// How the table's rows lie in the file: their type, values, bytes and count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableRows {
    ty: GgmlType,
    width: usize,
    row_bytes: usize,
    rows: usize,
}

/// A refusal of the table, by its name.
fn refused(detail: String) -> PlacementError {
    PlacementError::Tensor {
        name: ENGRAM_TABLE.to_string(),
        detail,
    }
}

impl TableRows {
    /// The table of `file`: `rows` rows of `width` values. Another shape, a type the family's table
    /// does not list, one that reads a tensor scale and a row that is not whole blocks are refused by
    /// the table's name.
    ///
    /// # Errors
    /// As above, and a file with no table.
    pub fn of(file: &Split, width: usize, rows: u64) -> Result<TableRows, PlacementError> {
        let (_, t) = file
            .find(ENGRAM_TABLE)
            .ok_or_else(|| refused("is not in the file".to_string()))?;
        if t.dims != [width as u64, rows] {
            return Err(refused(format!(
                "is {:?}, not {rows} rows of {width} values",
                t.dims
            )));
        }
        let listed = allowed_types(ENGRAM_TABLE).is_some_and(|l| l.contains(&t.ty));
        let row_bytes =
            t.ty.blck_size()
                .zip(t.ty.type_size())
                .and_then(|(blck, size)| {
                    let width = width as u64;
                    let bytes = (width / blck).checked_mul(size)?;
                    usize::try_from(bytes)
                        .ok()
                        .filter(|_| width.is_multiple_of(blck))
                });
        match (row_bytes, usize::try_from(rows)) {
            (Some(row_bytes), Ok(rows)) if listed && t.ty.dequants_alone() => Ok(TableRows {
                ty: t.ty,
                width,
                row_bytes,
                rows,
            }),
            _ => Err(refused(format!(
                "is {}, of which the host decodes no row of {width} values",
                t.ty
            ))),
        }
    }

    /// The table's type in the file.
    #[must_use]
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// Bytes of one row.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Row `row` of `table` (the tensor's bytes) decoded into `out`, one row wide.
    ///
    /// # Errors
    /// A row past the table, and an `out` of another width.
    pub fn read(&self, table: &[u8], row: usize, out: &mut [f32]) -> Result<(), PlacementError> {
        if row >= self.rows {
            return Err(refused(format!(
                "has {} rows, and row {row} was asked",
                self.rows
            )));
        }
        let src = row
            .checked_mul(self.row_bytes)
            .and_then(|at| table.get(at..)?.get(..self.row_bytes))
            .ok_or_else(|| refused(format!("ends before row {row}")))?;
        if out.len() != self.width {
            return Err(refused(format!(
                "has rows of {} values, and {} were asked",
                self.width,
                out.len()
            )));
        }
        gguf::dequant_row(self.ty, src, out).map_err(|e| refused(format!("row {row}: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::TableRows;
    use crate::arch::hy4::names::ENGRAM_TABLE;
    use gguf::GgmlType::{self, BF16, F8E4M3, F8E4M3_ROWS, IQ4_NL};
    use gguf::write::{Layout, TensorDecl};
    use gguf::{Split, Value};

    /// A header-only file with one table of `ty` rows.
    fn table_file(tag: &str, ty: GgmlType, dims: [u64; 2]) -> Split {
        let per_row = ty.type_size().unwrap() * (dims[0] / ty.blck_size().unwrap());
        let decl = TensorDecl {
            name: ENGRAM_TABLE.to_string(),
            dims: dims.to_vec(),
            type_id: ty.file_id(),
            nbytes: per_row * dims[1],
        };
        let kv = [(
            "general.architecture".to_string(),
            Value::String(super::super::ARCH.to_string()),
        )];
        let layout = Layout::new(&kv, vec![decl]).expect("the header lays out");
        let path = std::env::temp_dir().join(format!(
            "bloomery-hy4-table-{tag}-{}.gguf",
            std::process::id()
        ));
        Split::header_only(path, &layout).expect("the header-only split opens")
    }

    /// Values both types hold exactly: a code of IQ4_NL's 16-value grid and an E4M3 byte each.
    const EXACT: [(f32, u8, u8); 5] = [
        (1.0, 8, 0x38),
        (13.0, 9, 0x55),
        (-10.0, 7, 0xD2),
        (-22.0, 6, 0xDB),
        (-104.0, 1, 0xED),
    ];

    /// Value `i` of row `r`: which of [`EXACT`].
    fn pick(r: usize, i: usize) -> (f32, u8, u8) {
        EXACT[(i * 7 + i / 5 + r) % EXACT.len()]
    }

    const W: usize = 96;
    const ROWS: usize = 3;
    /// The unit of the IQ4_NL table's rows: the F8 rows hold the same values times 128.
    const UNIT: f32 = 1.0 / 128.0;

    /// The one table in both types: IQ4_NL blocks in the table's units (the f16 scale, then 16 bytes
    /// whose low nibbles are the first 16 values and high nibbles the next), and F8_E4M3 bytes.
    fn both() -> (Vec<u8>, Vec<u8>) {
        let (mut nl, mut f8) = (Vec::new(), Vec::new());
        for r in 0..ROWS {
            for b in 0..W / 32 {
                nl.extend_from_slice(&gguf::quant::f32_to_f16_bits(UNIT).to_le_bytes());
                nl.extend(
                    (0..16).map(|j| pick(r, b * 32 + j).1 | (pick(r, b * 32 + j + 16).1 << 4)),
                );
            }
            f8.extend((0..W).map(|i| pick(r, i).2));
        }
        (nl, f8)
    }

    /// `x` over its root mean square as the delta's first op norms a gathered row.
    fn normed(x: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        x.iter().map(|v| v / (ms + 1.192_092_9e-7).sqrt()).collect()
    }

    /// Every row of an IQ4_NL table is read at its own 54 bytes and every row of an F8_E4M3 one at
    /// its 96, the last included, as the values the file holds; the two differ by the factor the F8
    /// writer dropped, and after the delta's norm they are the same rows (to 1e-6, the epsilon's
    /// share at a mean square of 0.14). A BF16 table's rows are its values at 192 bytes each. Mutant: the row read at the width's bytes (`row * 96`), or
    /// the IQ4_NL table decoded as F8 bytes.
    #[test]
    fn a_table_in_real_units_norms_to_the_same_rows() {
        let (nl, f8) = both();
        let of = |ty| TableRows::of(&table_file("both", ty, [96, 3]), W, 3).expect("a table");
        let (tn, t8) = (of(IQ4_NL), of(F8E4M3));
        assert_eq!((tn.row_bytes(), t8.row_bytes()), (54, 96));
        // The same rows in BF16, two bytes a value: the values themselves.
        let bf = of(BF16);
        assert_eq!(bf.row_bytes(), 192);
        let words: Vec<u8> = (0..ROWS)
            .flat_map(|r| (0..W).map(move |i| pick(r, i).0))
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        for r in 0..ROWS {
            let mut a = [0.0f32; W];
            bf.read(&words, r, &mut a).expect("a BF16 row");
            assert!((0..W).all(|i| a[i] == pick(r, i).0), "row {r}: {a:?}");
        }
        assert_eq!((nl.len(), f8.len()), (54 * ROWS, 96 * ROWS));
        for r in 0..ROWS {
            let (mut a, mut b) = ([0.0f32; W], [0.0f32; W]);
            tn.read(&nl, r, &mut a).expect("an IQ4_NL row");
            t8.read(&f8, r, &mut b).expect("an F8 row");
            for i in 0..W {
                let v = pick(r, i).0;
                assert_eq!((a[i], b[i]), (v * UNIT, v), "row {r} value {i}");
            }
            for (i, (x, y)) in normed(&a).iter().zip(normed(&b)).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-6 * y.abs(),
                    "row {r} value {i}: {x} and {y}"
                );
            }
        }
    }

    /// The table is refused by its name for a type the family's table does not list (bloomery's
    /// scaled F8 rows, a Q8_0 one), another width, another row count and no table at all; a row past
    /// the table, bytes that end before the row and a row slot of another width are refused where the
    /// row is read. Mutant: the row bound dropped (the row past the end is named as ended bytes).
    #[test]
    fn a_table_this_family_does_not_hold_is_refused_by_name() {
        let said = |tag: &str, ty, dims, width, rows| {
            let e = TableRows::of(&table_file(tag, ty, dims), width, rows).expect_err(tag);
            let e = e.to_string();
            assert!(e.contains(ENGRAM_TABLE), "{tag}: {e}");
            e
        };
        assert!(said("rows", F8E4M3_ROWS, [96, 3], 96, 3).contains("decodes no row"));
        assert!(said("q8", GgmlType::Q8_0, [96, 3], 96, 3).contains("q8_0"));
        assert!(said("width", IQ4_NL, [64, 3], 96, 3).contains("not 3 rows of 96"));
        assert!(said("count", IQ4_NL, [96, 3], 96, 4).contains("not 4 rows of 96"));
        let t = TableRows::of(&table_file("ends", IQ4_NL, [96, 3]), W, 3).expect("a table");
        let (nl, _) = both();
        let mut out = [0.0f32; W];
        let e = t.read(&nl, 3, &mut out).expect_err("past").to_string();
        assert!(e.contains("has 3 rows, and row 3 was asked"), "{e}");
        let e = t
            .read(&nl[..161], 2, &mut out)
            .expect_err("cut")
            .to_string();
        assert!(e.contains("ends before row 2"), "{e}");
        let e = t
            .read(&nl, 0, &mut out[..95])
            .expect_err("slot")
            .to_string();
        assert!(e.contains("95 were asked"), "{e}");
    }
}
