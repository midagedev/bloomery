//! The ids of one image turn of the Mistral 5 family: the file's chat template over the file's tekken vocabulary, each `[IMG]`
//! expanded into the image's grid as mistral-common writes it. `generate_mistral5_image` runs these ids (the product's prompt) and
//! `gate_mistral5_vision` compares them with the reference's `prompt_ids`, so the template, the tokenizer and the expansion are
//! checked together and not each by its own fixture.

use std::path::Path;

use bloomery_gpu_gates::GateError;
use serde_json::json;
use vision::arch::pixtral::mistral_common as mc;

/// The tekken file of the checkpoint folder.
pub fn tekken_of(folder: &Path) -> Result<tokenizer::Tekken, GateError> {
    let at = folder.join("tekken.json");
    Ok(tokenizer::Tekken::read_file(&at).map_err(|e| format!("{}: {e}", at.display()))?)
}

/// `[BOS][MODEL_SETTINGS]…[/MODEL_SETTINGS][INST]` + the image's ids + `question` + `[/INST]`, for one user turn holding `question`
/// and one image of `grid` = (columns, rows). The template puts the image before the text whatever the content order.
pub fn image_prompt(
    tok: &tokenizer::Tokenizer,
    question: &str,
    grid: (usize, usize),
) -> Result<Vec<u32>, GateError> {
    let template = jinja::ChatTemplate::parse(models::mistral5::CHAT_TEMPLATE)
        .map_err(|e| format!("the chat template: {e:?}"))?;
    let request = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": "file"}},
    ]}]});
    let text = template
        .render(request.as_object().ok_or("a request object")?)
        .map_err(|e| format!("the chat template: {e}"))?;
    Ok(mc::expand(&tok.encode(&text, false, true), &[grid])?)
}
