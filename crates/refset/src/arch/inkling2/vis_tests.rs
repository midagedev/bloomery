//! The Inkling 2 Mini image-input families: a set of each of the three kinds the dump writes, read by name, and each way a set is
//! refused — its identity (the projector's digest, the build), its layout against the family's, and rows whose shape disagrees
//! with the grid the set's own lines state. The reader's layout switches are the set's own lines, so the other seats' sets stay
//! what they were.

use super::vis::{self, IMAGE_PAD_ID, LCPP_BUILD, MMPROJ, MMPROJ_SHA256};
use crate::RefError;
use crate::clefvis::testkit::{
    CHAT, Head, IMAGE_COLUMNS, finish, put, put_ints, refusal, scratch, write,
};
use crate::clefvis::{
    ClefvisSet, EMBD, INKLING_BLOCKS, INKLING_EMBEDDINGS, INKLING_LAYER_OUT, INKLING_PATCH_EMBD,
    INKLING_PRE_LN, INKLING_PROJECTED, INKLING_WIDTH, Kind, PositionKind, ProjectorKind,
    TOWER_ARCH, inkling_block_row, inkling_tap_names,
};
use crate::family::{Family, Identity};
use std::path::Path;

const PROJECTOR: &str = "# projector\tinkling2v\tpatch_size 20\tspatial_merge_size 2\talign 40\timage_min_pixels 1600\timage_max_pixels 6553600";

/// A 130x90 image planned 160x120: a 4x3 grid of 12 tokens of 40 pixels a side, 48 patches of 20, advancing the decoder by 12.
const IMAGE: &str = "# image\tg\taa\tbb\t130\t90\t160\t120\t4\t3\t12\t12";

/// The patches of the image, the rows of a node that carries the class row, and the text width.
const PATCHES: u64 = 48;
const ROWS: u64 = PATCHES + 1;
const TOKENS: u64 = 12;
const N_EMBD: u64 = 2304;

fn family(kind: Kind) -> &'static Family {
    crate::arch::all()
        .find(|f| f.identity == Identity::Clefvis(kind, &vis::PROFILE))
        .unwrap_or_else(|| panic!("{kind:?}: no family of the inkling2v seat in the table"))
}

fn head(kind: Kind) -> Head<'static> {
    // the chat-ids set names the text model, the tower sets the projector
    let model = if kind == Kind::ChatIds {
        super::MODEL
    } else {
        MMPROJ
    };
    Head {
        kind: kind.as_str(),
        model,
        build: LCPP_BUILD,
        arch: if kind == Kind::ChatIds {
            super::ARCH
        } else {
            TOWER_ARCH
        },
        mmproj: MMPROJ,
        mmproj_sha: MMPROJ_SHA256,
        complete: true,
    }
}

fn lines(extra: &[&str]) -> Vec<String> {
    let mut v = vec![PROJECTOR.to_string()];
    v.extend(extra.iter().map(|l| (*l).to_string()));
    v
}

/// Set A: the 160x120 canvas of the one image.
fn preproc(dir: &Path) {
    let mut rows = Vec::new();
    put(dir, &mut rows, "g/inp_raw", [160, 120, 3, 1], 0.5);
    finish(
        dir,
        &head(Kind::Preproc),
        &lines(&[IMAGE_COLUMNS, IMAGE]),
        &rows,
    );
}

/// How a set B's rows are shaped: the rows of `patch_embd`, of the nodes that carry the class row, and the scope its
/// `# tap_effect` states.
struct Taps {
    scope: &'static str,
    patch_embd_rows: u64,
    class_rows: u64,
    projected_width: u64,
}

const FULL: Taps = Taps {
    scope: "full",
    patch_embd_rows: PATCHES,
    class_rows: ROWS,
    projected_width: N_EMBD,
};

fn taps(dir: &Path, t: &Taps) {
    let mut rows = Vec::new();
    if t.scope == "full" {
        for node in inkling_tap_names() {
            let ne = match node.as_str() {
                INKLING_PATCH_EMBD => [INKLING_WIDTH, t.patch_embd_rows, 1, 1],
                INKLING_PROJECTED => [t.projected_width, TOKENS, 1, 1],
                _ => [INKLING_WIDTH, t.class_rows, 1, 1],
            };
            put(dir, &mut rows, &format!("g/{node}"), ne, 1.0);
        }
    }
    put(
        dir,
        &mut rows,
        &format!("g/{EMBD}"),
        [N_EMBD, TOKENS, 1, 1],
        2.0,
    );
    let effect = format!(
        "# tap_effect\tg\tembd values {}\tdiffering 0\tmax_abs_diff 0\ttaps {}",
        N_EMBD * TOKENS,
        t.scope
    );
    finish(
        dir,
        &head(Kind::Taps),
        &lines(&[IMAGE_COLUMNS, IMAGE, &effect]),
        &rows,
    );
}

/// Set E of the prompt `[11, 12, <12 image-pad ids>, 13, 14]`: the image advances the decoder by its 12 rows.
fn chat_ids(dir: &Path, pad_at: Option<usize>) {
    let mut ids = vec![11, 12];
    ids.extend(std::iter::repeat_n(IMAGE_PAD_ID as i32, TOKENS as usize));
    ids.extend([13, 14]);
    if let Some(i) = pad_at {
        ids[i] = IMAGE_PAD_ID as i32;
    }
    let mut rows = Vec::new();
    put_ints(dir, &mut rows, "ids", &ids);
    let count = format!("# tokens_count\t{}", ids.len());
    let pad = format!("# image_pad_id\t{IMAGE_PAD_ID}");
    finish(
        dir,
        &head(Kind::ChatIds),
        &lines(&[
            "# positions\tnormal",
            &count,
            &pad,
            "# span columns\tindex image at len nx ny n_pos start_pos end_pos",
            "# span\t0\tg\t2\t12\t4\t3\t12\t2\t14",
            IMAGE_COLUMNS,
            IMAGE,
            CHAT,
            "# prompt\tq",
            "# prompt_sha256\t00",
        ]),
        &rows,
    );
}

fn ok(r: Result<ClefvisSet, RefError>) -> ClefvisSet {
    r.unwrap_or_else(|e| panic!("{e}"))
}

fn replace(dir: &Path, from: &str, to: &str) {
    let path = dir.join("MANIFEST.tsv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let new = text.replace(from, to);
    assert_ne!(new, text, "the edit changed nothing");
    write(&path, new.as_bytes());
}

/// A set of each kind reads by name: the grid of 40-pixel tokens, the 27 nodes of the layout (`patch_embd` of the patches, a block
/// node of the class row and the patches, `projected` as tokens), the embeddings, and the `<|unused_200054|>` token's id.
#[test]
fn an_inkling2v_set_of_each_kind_reads_by_name() {
    let dir = scratch("ink-reads");
    preproc(&dir);
    let set = ok(ClefvisSet::open(&dir, family(Kind::Preproc)));
    assert_eq!(set.projector.kind, ProjectorKind::Inkling2v);
    assert_eq!(set.projector.kind.positions(), PositionKind::Normal);
    assert_eq!((set.projector.align, set.projector.merge), (40, 2));
    assert_eq!(set.projector.image_min_pixels, Some(1600));
    assert_eq!(set.projector.image_max_pixels, Some(4096 * 1600));
    let image = set.image("g").unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        (
            image.best_w,
            image.best_h,
            image.nx,
            image.n_tokens,
            image.n_pos
        ),
        (160, 120, 4, 12, 12)
    );
    assert_eq!(
        set.inp_raw("g").unwrap_or_else(|e| panic!("{e}")).len(),
        160 * 120 * 3
    );

    taps(&dir, &FULL);
    let set = ok(ClefvisSet::open(&dir, family(Kind::Taps)));
    let want = inkling_tap_names();
    assert_eq!(want.len(), 3 + INKLING_BLOCKS as usize + 1);
    for node in want.iter().map(String::as_str).chain([EMBD]) {
        let (row, v) = set.tap("g", node).unwrap_or_else(|e| panic!("{node}: {e}"));
        assert_eq!(v.len() as u64, row.ne.iter().product::<u64>(), "{node}");
    }
    let rows = |node: &str| set.tap("g", node).expect("tap").0.ne;
    assert_eq!(rows("patch_embd")[..2], [1024, 48]);
    assert_eq!(rows("embeddings")[..2], [1024, 49]);
    assert_eq!(rows("pre_ln")[..2], [1024, 49]);
    assert_eq!(rows("layer_out-22")[..2], [1024, 49]);
    assert_eq!(rows("projected")[..2], [2304, 12]);
    assert_eq!(rows("embd")[..2], [2304, 12]);
    let e = set.tap("g", "ln1-0").expect_err("a Qwen node").to_string();
    assert!(e.contains("g/ln1-0"), "{e}");
    assert_eq!(IMAGE_PAD_ID, 200_054);

    chat_ids(&dir, None);
    let set = ok(ClefvisSet::open(&dir, family(Kind::ChatIds)));
    assert_eq!(set.n_ids().expect("ids"), 16);
    assert_eq!(set.ids().expect("ids")[2], IMAGE_PAD_ID);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The tap names are the 27 the dumper asks for, in the order it writes them.
#[test]
fn the_tower_is_tapped_at_27_nodes_in_the_dumpers_order() {
    let names = inkling_tap_names();
    assert_eq!(names.len(), 27);
    assert_eq!(
        names[..4],
        [
            INKLING_PATCH_EMBD,
            INKLING_EMBEDDINGS,
            INKLING_PRE_LN,
            "layer_out-0"
        ]
    );
    assert_eq!(names[25], format!("{INKLING_LAYER_OUT}-22"));
    assert_eq!(names[26], INKLING_PROJECTED);
    assert_eq!(ProjectorKind::Inkling2v.full_taps(), names);
}

/// The sets of every kind the seat writes are in the table once, under the seat's own names; the card run's taps family holds the
/// CPU twin and the chat ids' only its one request.
#[test]
fn the_table_holds_the_three_kinds_the_inkling2v_seat_writes() {
    for (kind, sets) in [
        (Kind::Preproc, &["ref_inkling2_vis_preproc"][..]),
        (
            Kind::Taps,
            &["ref_inkling2_vis_taps", "ref_inkling2_vis_taps.cpu"][..],
        ),
        (Kind::ChatIds, &["ref_inkling2_vis_chatids_i1"][..]),
    ] {
        let n = crate::arch::all()
            .filter(|f| f.identity == Identity::Clefvis(kind, &vis::PROFILE))
            .count();
        assert_eq!(n, 1, "{kind:?}: {n} families");
        let f = family(kind);
        assert_eq!(f.sets, sets, "{}", f.name);
        assert_eq!(f.name, format!("inkling2-vis-{}", kind.as_str()));
        let (arch, runs) = if kind == Kind::ChatIds {
            (super::ARCH, super::MODEL)
        } else {
            (TOWER_ARCH, MMPROJ)
        };
        assert_eq!(f.arch, Some(arch));
        assert_eq!(f.runs().unwrap_or_else(|e| panic!("{e}")), runs);
        assert!(super::FAMILIES.iter().any(|g| std::ptr::eq(*g, f)));
    }
}

/// A node of the wrong row count or width is refused by its name and what it should be: the patch rows with the class row, a
/// block node without it, and `projected` of another width.
#[test]
fn a_node_of_the_wrong_shape_is_refused_by_name() {
    let dir = scratch("ink-rows");
    taps(
        &dir,
        &Taps {
            patch_embd_rows: ROWS,
            ..FULL
        },
    );
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains("g/patch_embd is [1024, 49, 1, 1], want [1024, 48, 1, 1]"),
        "{e}"
    );
    taps(
        &dir,
        &Taps {
            class_rows: PATCHES,
            ..FULL
        },
    );
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains(
            "g/embeddings is [1024, 48, 1, 1], want [1024, 49, 1, 1] (the class row and 48 patches)"
        ),
        "{e}"
    );
    taps(
        &dir,
        &Taps {
            projected_width: INKLING_WIDTH,
            ..FULL
        },
    );
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains("g/projected is [1024, 12, 1, 1], want [2304, 12, 1, 1]"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A tower of this layout has no output-end nodes: a set that states `taps final` is refused by name, and one with the embeddings
/// only reads.
#[test]
fn the_scopes_of_the_layout() {
    let dir = scratch("ink-scope");
    taps(
        &dir,
        &Taps {
            scope: "inp_raw only",
            ..FULL
        },
    );
    let set = ok(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(set.tap("g", INKLING_PATCH_EMBD).is_err());
    assert!(set.tap("g", EMBD).is_ok());
    taps(&dir, &FULL);
    replace(&dir, "taps full", "taps final");
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains("g: taps final, a inkling2v tower has no output-end nodes: it is tapped in full or its embeddings only"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A set of another layout, or of another file, build or digest, is not this seat's.
#[test]
fn a_set_of_another_identity_is_refused() {
    let dir = scratch("ink-identity");
    taps(&dir, &FULL);
    replace(&dir, "# projector\tinkling2v", "# projector\tglm5v");
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains("projector \"glm5v\", the inkling2-vis-taps family wants inkling2v"),
        "{e}"
    );

    taps(&dir, &FULL);
    replace(&dir, MMPROJ_SHA256, &"0".repeat(64));
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains(&format!(
            "sha256 {}, the tree runs mmproj {MMPROJ} sha256 {MMPROJ_SHA256}",
            "0".repeat(64)
        )),
        "{e}"
    );

    taps(&dir, &FULL);
    replace(
        &dir,
        &format!("# build\t{LCPP_BUILD}"),
        "# build\t36a73916e",
    );
    let e = refusal(ClefvisSet::open(&dir, family(Kind::Taps)));
    assert!(
        e.contains(&format!(
            "build \"36a73916e\", the inkling2-vis-taps family wants {LCPP_BUILD}"
        )),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The image-pad id fills the span and nothing else: a pad id outside it is refused with its position.
#[test]
fn the_pad_id_outside_a_span_is_refused() {
    let dir = scratch("ink-pad");
    chat_ids(&dir, Some(15));
    let e = refusal(ClefvisSet::open(&dir, family(Kind::ChatIds)));
    assert!(
        e.contains(&format!(
            "ids[15] is {IMAGE_PAD_ID}: the image-pad id {IMAGE_PAD_ID} fills the spans and nothing else"
        )),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The raster row of a patch maps to its merge-block row: a bijection on a grid, the 2x2 blocks contiguous and in raster order.
#[test]
fn the_raster_to_block_row_map_is_a_bijection_over_2x2_blocks() {
    let (cols, rows) = (6usize, 4usize);
    let mut seen = vec![false; cols * rows];
    for y in 0..rows {
        for x in 0..cols {
            let b = inkling_block_row(cols, y, x);
            assert!(!seen[b], "block row {b} twice");
            seen[b] = true;
        }
    }
    assert!(seen.iter().all(|s| *s));
    // the first block holds patches (0,0) (0,1) (1,0) (1,1), the second the next two columns
    assert_eq!(
        [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(y, x)| inkling_block_row(cols, y, x)),
        [0, 1, 2, 3]
    );
    assert_eq!(inkling_block_row(cols, 0, 2), 4);
    // the second block row starts after the three blocks of the first
    assert_eq!(inkling_block_row(cols, 2, 0), 12);
    assert_eq!(inkling_block_row(cols, 3, 5), 23);
}

/// A grid of an odd number of columns has no 2x2 blocks: refused by name.
#[test]
#[should_panic(expected = "a patch grid is an even number of columns wide")]
fn an_odd_patch_grid_has_no_block_order() {
    let _ = inkling_block_row(5, 0, 0);
}
