//! The chat-template spellings of the tool-call and reasoning formats: one table of each, keyed by
//! the format. A reader of an architecture string several model families share asks it which
//! format a file's own template teaches ([`ToolFormat::of_template`],
//! [`ReasoningFormat::of_template`]); a format with no row here is named by its family's reader.

use crate::function_xml::{CALL_OPEN, FUNCTION_OPEN, PARAM_OPEN};
use crate::{ReasoningFormat, ToolFormat};

/// The tool formats a template alone can name, each with the markup every call of it spells: the
/// first row whose markers all appear in the template is the template's.
const TOOLS: &[(ToolFormat, &[&str])] = &[
    (ToolFormat::QwenXml, &[CALL_OPEN, FUNCTION_OPEN, PARAM_OPEN]),
    (ToolFormat::Mistral, &["[TOOL_CALLS]", "[ARGS]"]),
    (
        ToolFormat::Inkling,
        &["<|message_model|>", "<|content_invoke_tool_json|>"],
    ),
];

/// The reasoning formats a template alone can name: the one whose opening tag the template writes.
const SPANS: &[ReasoningFormat] = &[
    ReasoningFormat::THINK,
    ReasoningFormat::INKLING,
    ReasoningFormat::ERGO,
];

/// The tool format `template` teaches; `None`: no markup of a row.
pub(crate) fn tool_of(template: &str) -> Option<ToolFormat> {
    TOOLS
        .iter()
        .find(|(_, markers)| markers.iter().all(|marker| template.contains(marker)))
        .map(|&(format, _)| format)
}

/// The reasoning format `template` opens a span of; `None`: no span of a row.
pub(crate) fn span_of(template: &str) -> Option<ReasoningFormat> {
    SPANS
        .iter()
        .copied()
        .find(|format| template.contains(format.think().0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The span a template names: the one whose opening tag the template writes, and none where
    /// the template opens no span. Amazon Ergo's own template (the fixture cut's and the mixed
    /// file's `tokenizer.chat_template`, byte for byte) names `<ctrl1>` … `<ctrl2>`, which a file's
    /// description then carries to the serving seat's think tags. FAIL-first: the row left out
    /// names none for the template.
    #[test]
    fn a_template_names_the_span_whose_opener_it_writes() {
        assert_eq!(
            ReasoningFormat::of_template("<think>"),
            Some(ReasoningFormat::THINK)
        );
        assert_eq!(
            ReasoningFormat::INKLING.think(),
            ("<|content_thinking|>", "<|end_message|>")
        );
        let ergo = include_str!("../../serve/tests/fixtures/ergo-chat-template.jinja");
        assert_eq!(
            ReasoningFormat::of_template(ergo),
            Some(ReasoningFormat::ERGO)
        );
        assert_eq!(ReasoningFormat::ERGO.think(), ("<ctrl1>", "<ctrl2>"));
        assert_eq!(ReasoningFormat::of_template("no span here"), None);
    }
}
