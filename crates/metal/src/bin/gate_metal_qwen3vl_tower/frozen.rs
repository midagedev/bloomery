//! The frozen arm: the fixture tier's tap set of the Qwen3.6 seat (`fx_ref_qwen35moe_vis_taps`
//! and its CPU twin, llama.cpp mainline's mtmd tower on the synthetic projector,
//! `refset::arch::qwen35moe::vis::fx`) against this tower on the same projector, tap by tap.
//! The set holds the output end of the tower — `norm_b-27` (the final norm's output, our `vit`)
//! and `embd` (the final embeddings) — of each test image; by default the arm runs the
//! `free-*` images, whose sizes are multiples of 32 and need no resize, so the pixels the
//! reference saw are the pixels this tower sees whatever the resize rules are (`--all-images`
//! runs every image of the set: a tap off there is the preprocessing's before the tower's).
//!
//! Per image: the plan equals the set's; `vit` and `embd` within [`K_TAP`] times the larger of
//! the reference's CPU-twin distance, the bf16 rounding floor and our own sensitivity (the same
//! encode with the last bit of one patch value in sixteen flipped); then the merger alone on
//! the reference's own `norm_b-27` rows, a teacher-forced step, within [`K_TAP`] times the larger
//! of the floor and the step's own sensitivity. The sets are read from `$BLOOMERY_DATA` (the
//! box's `/root/bloomery-data` by default); a set that is not there fails the arm by name.

use bloomery_metal::device::MetalDevice;
use bloomery_metal::vision::Encoder;
use refset::arch::qwen35moe::vis::fx;
use refset::clefvis::{ClefvisSet, TapScope};
use vision::Patches;
use vision::arch::qwen3vl::Hparams;

use super::taps::{Collect, K_TAP, band_check, dist_f32, floor, nudge, nudge_f32, sens};

/// The paths the two sets are read from, under the data directory.
pub fn set_paths() -> (std::path::PathBuf, std::path::PathBuf) {
    let data = refset::data_dir();
    let [set, twin] = fx::TAPS.sets else {
        unreachable!("the fixture taps family holds a set and its twin")
    };
    (fx::TAPS.path_in(&data, set), fx::TAPS.path_in(&data, twin))
}

pub fn run(
    enc: &mut Encoder,
    device: &MetalDevice,
    hp: &Hparams,
    all_images: bool,
    load: &dyn Fn(&Hparams, &str) -> Result<Patches, String>,
) -> Result<usize, String> {
    let (set_dir, twin_dir) = set_paths();
    for dir in [&set_dir, &twin_dir] {
        if !dir.is_dir() {
            return Err(format!(
                "the set is not in place: reads {} and its CPU twin {} under $BLOOMERY_DATA (else /root/bloomery-data); copy the box's /root/bloomery-data/{} and /root/bloomery-data/{} there",
                set_dir.display(),
                twin_dir.display(),
                fx::TAPS.sets[0],
                fx::TAPS.sets[1]
            ));
        }
    }
    let set = ClefvisSet::open(&set_dir, &fx::TAPS).map_err(|e| e.to_string())?;
    let twin = ClefvisSet::open(&twin_dir, &fx::TAPS).map_err(|e| e.to_string())?;
    println!(
        "frozen set {} ({} images, device {}), twin {} (device {}); the projector pinned {}",
        set_dir.display(),
        set.images.len(),
        set.card,
        twin_dir.display(),
        twin.card,
        fx::MMPROJ_BF16_SHA256
    );
    let names: Vec<&str> = set
        .images
        .iter()
        .map(|i| i.name.as_str())
        .filter(|n| all_images || n.starts_with("free-"))
        .collect();
    if names.is_empty() {
        return Err(format!(
            "the set holds no image whose name opens with `free-` ({:?})",
            set.images.iter().map(|i| &i.name).collect::<Vec<_>>()
        ));
    }
    let (mut ok, mut taps) = (true, 0);
    for name in names {
        let info = set.image(name).map_err(|e| e.to_string())?;
        let patches = load(hp, name)?;
        let grid = (patches.n_vit_h, patches.n_vit_w);
        let plan = (info.ny * 2, info.nx * 2) == grid;
        println!(
            "image {name}: {}x{} patches, {} tokens; the plan equals the set's ({}x{} tokens): {}",
            grid.0,
            grid.1,
            grid.0 * grid.1 / 4,
            info.nx,
            info.ny,
            verdict(plan)
        );
        ok &= plan;
        let scope = set.tap_effect_of(name).map_err(|e| e.to_string())?.scope;
        let carries_vit = matches!(scope, TapScope::Full | TapScope::Final);
        let want: std::collections::HashSet<String> = if carries_vit {
            ["vit"].into_iter().map(str::to_string).collect()
        } else {
            std::collections::HashSet::new()
        };
        let mut sink = Collect::new(want, true);
        let rows = enc
            .encode_tapped(device, &patches, &mut sink)
            .map_err(|e| e.to_string())?
            .rows()
            .to_vec();
        // The sensitivity run: the same encode with one patch value in sixteen nudged.
        let mut noisy = patches.clone();
        nudge(&mut noisy.bf16);
        let mut nsink = sink.again();
        let nudged_rows = enc
            .encode_tapped(device, &noisy, &mut nsink)
            .map_err(|e| e.to_string())?
            .rows()
            .to_vec();
        let (_, ref_embd) = set.tap(name, "embd").map_err(|e| e.to_string())?;
        let (_, twin_embd) = twin.tap(name, "embd").map_err(|e| e.to_string())?;
        let embd_sens = sens(&nudged_rows, &rows);
        taps += 1;
        ok &= band_check(
            name,
            "embd",
            &rows,
            &ref_embd,
            dist_f32(&twin_embd, &ref_embd).rms_rel,
            floor(&ref_embd),
            Some(embd_sens),
        );
        if !carries_vit {
            println!(
                "image {name}: the set carries {EMBD} only (scope {scope:?}); the norm's output is not compared"
            );
            continue;
        }
        let ours = sink.widened("vit")?.to_vec();
        let (_, ref_vit) = set.tap(name, "norm_b-27").map_err(|e| e.to_string())?;
        let (_, twin_vit) = twin.tap(name, "norm_b-27").map_err(|e| e.to_string())?;
        let vit_sens = sens(&nsink.widened("vit")?, &ours);
        taps += 1;
        ok &= band_check(
            name,
            "norm_b-27",
            &ours,
            &ref_vit,
            dist_f32(&twin_vit, &ref_vit).rms_rel,
            floor(&ref_vit),
            Some(vit_sens),
        );
        // Teacher-forced: the merger alone on the reference's own rows. The twin's distance at
        // a late tap measures the amplification over every block before it, which a step fed the
        // reference's own input does not carry, so the step's control is its own sensitivity.
        let forced = enc
            .forced_tail(device, grid, &ref_vit)
            .map_err(|e| e.to_string())?
            .rows()
            .to_vec();
        let mut nudged_vit = ref_vit.clone();
        nudge_f32(&mut nudged_vit);
        let nudged_forced = enc
            .forced_tail(device, grid, &nudged_vit)
            .map_err(|e| e.to_string())?
            .rows()
            .to_vec();
        taps += 1;
        ok &= band_check(
            name,
            "forced.merger",
            &forced,
            &ref_embd,
            0.0,
            floor(&ref_embd),
            Some(sens(&nudged_forced, &forced)),
        );
    }
    if ok {
        Ok(taps)
    } else {
        Err(format!(
            "a tap of the frozen set is outside its band (the tap lines above); K_TAP {K_TAP}"
        ))
    }
}

/// `embd`, the set's spelling of the final embeddings.
const EMBD: &str = "embd";

fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}
