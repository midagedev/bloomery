//! Muse Glimmer 1.5's composition over the common owners: the head-128 GQA binding (32 query
//! heads over 2 key heads, a 2,048-key window ring roped in NORM or rotate-half pairs on three
//! layers in four, a NoPE plane of every position on the fourth, a per-head q/k norm and a
//! projection-written output gate), the sandwich joins (`GatedJoin::of_sandwich`), the dense
//! SwiGLU block by name and the softcapped head, whole on one card over the common placement
//! plan. The step walks a token through the by-name gemvs ([`body`]'s chain, [`step`]); a prompt
//! walks units of up to [`PASS_ROWS`] rows over the same sites, each weight read once for the unit's
//! rows on the wide arms ([`pass`]), and a verify of up to [`VERIFY_ROWS`] drafted rows one such unit
//! with every row through the head ([`rows`]), which also holds the taps a block draft reads. The next
//! rows of up to eight resident sequences walk as one such unit too, each over its own stores
//! ([`slots`]). Device-linked consumers build this crate with `cargo oxide`.

pub mod body;
mod half;
pub mod host;
pub mod pass;
pub mod prefill;
pub mod rows;
pub mod seq;
pub mod slots;
mod step;
pub mod stream;
mod wide;

pub use body::{
    GlimmerBody, GlimmerModel, PromptArms, Seq, StepInput, Tap, TapKind, attention_narrow_held,
    attention_take_arm_sites, pass_take_arm_sites, pass_take_ffn_fused, pass_take_ffn_w4a16,
    pass_take_joins, rows_wide, set_attention_fp4, set_attention_narrow, set_attention_tiles,
    set_pass_dense, set_pass_join, set_prompt_arms, set_rows_exact, set_slots_exact, set_taps,
    take_taps,
};
pub use host::{HostHead, HostSeq, HostShape, attach as attach_host};
pub use pass::{
    PASS_ROWS, PASS_ROWS_MAX, PassShape, attach_shaped as attach_pass_shaped, dense_fallback,
    pass_bytes_of, prompt_on_card, prompt_tapped, unit_rows,
};
pub use prefill::{
    PrefillMode, pass_shape, prefill_inputs_shaped, prefill_mode, prompt, prompt_steps,
};
pub use rows::{VERIFY_ROWS, draft_tap_width, draft_taps, set_draft_taps};
pub use seq::{
    GlimmerSeq, SavedAsync, seq_bytes, seq_lane, seq_mark, seq_prompt_end, seq_resume,
    seq_resume_prefix, seq_save, seq_save_async, seq_save_bytes,
};
pub use slots::{pass_graphs, price_slots};
pub use stream::{STREAM_ROWS, attach as attach_stream, stream_bytes};
pub use wide::DenseArm;
