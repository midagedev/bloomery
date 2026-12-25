//! A DFly2.1 checkpoint folder of seeded weights for a Hy4 file that is not the released draft's
//! target (the fixture, whose five layers hold none of the layers that draft reads): the released
//! config's form at a small feed-forward, query and correction width, one draft layer over the
//! file's last sparse layer. Its layers are noise and its correction outweighs every logit, so each
//! block proposes the ids it was written with ([`Says`]): a target left to itself keeps almost none
//! of them, and one whose request raises those ids keeps them.

use std::path::{Path, PathBuf};

use bloomery_gpu_gates::GateError;
use hf::dspark::hy4;
use model::arch::hy4::hparams::Hparams;
use serde_json::json;

/// The widths the released draft holds at 1024, 9216 and 3072.
const Q_LORA: usize = 256;
const FF: usize = 256;
const INTER: usize = 256;
/// The block's rows, and the id its rows past the first are fed.
const BLOCK: usize = 8;
const MASK_ID: u32 = 120_009;

/// What every block proposes, whatever its target's rows hold: `first` in its first `at` ids,
/// `then` in the rest.
#[derive(Clone, Copy)]
pub struct Says {
    pub first: u32,
    pub then: u32,
    pub at: usize,
}

/// The correction's tensors under which a block proposes `says`: equal gate and up rows make each
/// gated product `silu(g) * g`, never negative, the down product sums them, the out product adds
/// the sum to one id and takes it from the other, and the slot's scale turns the sign.
fn aimed(name: &str, shape: &[usize], says: Says) -> Option<Vec<f32>> {
    let n = shape.iter().product::<usize>();
    match name.strip_prefix(hy4::PREFIX)? {
        "logit_correction.down_proj.weight" => Some(vec![1.0; n]),
        "logit_correction.out_proj.weight" => {
            // The other ids' rows are small, not zero: a run of zeros reads as a file not filled.
            let mut o: Vec<f32> = (0..n).map(|i| [1e-4, -1e-4][i % 2]).collect();
            for (id, v) in [(says.first, 1.0), (says.then, -1.0)] {
                o[id as usize * shape[1]..][..shape[1]].fill(v);
            }
            Some(o)
        }
        "logit_correction.slot_scale" => {
            let sign = |c| if c < says.at { 1.0 } else { -1.0 };
            Some((0..n).map(sign).collect())
        }
        _ => None,
    }
}

fn bf16(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

/// The folder `dir/dfly-seeded` written for the file of `hp` and `vocab`, its blocks proposing
/// `says`.
pub fn write(dir: &Path, hp: &Hparams, vocab: usize, says: Says) -> Result<PathBuf, GateError> {
    let out = dir.join("dfly-seeded");
    std::fs::create_dir_all(&out)?;
    let layer = (0..hp.n_layer)
        .rfind(|&l| hp.dsa(l))
        .ok_or("the file has no sparse layer")?;
    let config = json!({
        "model_type": hy4::TARGET,
        "dfly_sample_from_anchor": true, "dfly_context_local_window": null,
        "dfly_attn_causal": true, "dfly_attn_post_proj_norm": true,
        "dfly_mtp_fusion": "fuse012", "dfly_mlp_type": "dense",
        "dfly_enable_logit_correction": true, "dfly_enable_confidence_head": true,
        "dfly_confidence_head_with_lc": true, "dfly_enable_ihc": false,
        "dfly_has_own_lm_head": false, "dfly_enable_hidden_correction": false,
        "dfly_target_kv_layers": [layer], "dfly_target_index_layer": [layer],
        "dfly_num_hidden_layers": 1, "dfly_block_size": BLOCK,
        "dfly_logit_correction_num_slots": BLOCK - 1, "dfly_logit_correction_rank": 128,
        "dfly_logit_correction_intermediate_size": INTER, "dfly_intermediate_size": FF,
        "dfly_mask_token_id": MASK_ID, "dfly_rms_norm_eps": 1e-5,
        "dfly_target_index_topk": hp.indexer.top_k,
        "text_config": {
            "hidden_size": hp.n_embd, "vocab_size": vocab, "q_lora_rank": Q_LORA,
            "kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 192,
            "v_head_dim": 256, "num_attention_heads": 32,
            "rope_parameters": { "deepseek_sparse_attention": { "rope_theta": 1e7 } },
        },
    })
    .to_string();
    std::fs::write(out.join("config.json"), &config)?;
    let d = hy4::read(&config).map_err(|e| format!("the seeded draft's config: {e}"))?;
    let tensors = hy4::tensors(&d);
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut raw: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(name, shape)| {
            if let Some(v) = aimed(name.as_str(), shape, says) {
                return v.into_iter().flat_map(bf16).collect();
            }
            // A gain near one, a matrix whose rows sum to about one.
            let (mean, spread) = match shape[..] {
                [_, n] => (0.0, 1.0 / (n as f32).sqrt()),
                _ => (1.0, 0.1),
            };
            (0..shape.iter().product::<usize>())
                .flat_map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let unit = (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                    bf16(mean + spread * unit)
                })
                .collect()
        })
        .collect();
    let of = |name: &str| {
        tensors
            .iter()
            .position(|(n, _)| n.strip_prefix(hy4::PREFIX) == Some(name))
            .ok_or_else(|| format!("the draft's form has no {name}"))
    };
    let gate = raw[of("logit_correction.gate_proj.weight")?].clone();
    raw[of("logit_correction.up_proj.weight")?] = gate;
    let rows: Vec<_> = tensors
        .iter()
        .zip(&raw)
        .map(|((name, shape), raw)| (name.as_str(), "BF16", shape.as_slice(), raw.as_slice()))
        .collect();
    std::fs::write(out.join("model.safetensors"), safetensors::write(&rows))?;
    Ok(out)
}
