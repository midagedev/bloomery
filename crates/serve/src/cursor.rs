//! Pure KV-cursor continuation primitives for `/v1/responses` (`previous_response_id`).
//!
//! WHY: A prefix skeleton may hold only roles, flags, counts, tool names, and call ids — never
//! message text, reasoning text, or argument values — so the server manages KV-state keys without
//! retaining conversation transcripts.
//!
//! Round 1 scope: content-free prefix skeleton ([`PrefixSkeleton`]), skeleton tail renderer
//! ([`render_tail`]), continuation record ([`CursorRecord`]), and process-lifetime runtime
//! mismatch guard ([`MismatchGuard`]). The wired store, lifecycle state machine, eviction, and
//! tombstones return in Round 2 where they are exercised through the HTTP route.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "2026-12-14: cursor1 round 1 ships pure primitives before round 2 route wiring"
    )
)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use jinja::{ChatTemplate, TemplateError};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use thiserror::Error;

use crate::media::Held;

/// Optional pure message-preparation callback run on the message slice before rendering
/// (e.g., [`crate::v41::prepare_messages`]).
pub(crate) type TailPreparation = fn(&mut [Value]) -> Result<(), String>;

/// Opaque identifier of a saved KV state in `PromptCache` (`Entry::id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct KvKey(pub(crate) u64);

/// Position count in tokens, distinct from byte counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TokenCount(pub(crate) usize);

impl TokenCount {
    /// Raw token count as `usize`.
    #[must_use]
    pub(crate) const fn get(self) -> usize {
        self.0
    }
}

/// SHA-256 digest of a token sequence (with media spans), real rendered prefix text, or render
/// configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Digest(pub(crate) [u8; 32]);

impl Digest {
    /// Computes the SHA-256 digest of a held token sequence and its image spans.
    #[must_use]
    pub(crate) fn of_held(held: &Held) -> Self {
        let mut h = Sha256::new();
        h.update(b"bloomery.cursor.held.v1\0");
        h.update((held.ids.len() as u64).to_le_bytes());
        for &id in &held.ids {
            h.update(id.to_le_bytes());
        }
        h.update((held.media.len() as u64).to_le_bytes());
        for span in &held.media {
            h.update((span.at as u64).to_le_bytes());
            h.update((span.len as u64).to_le_bytes());
            h.update(span.key.0);
        }
        Self(h.finalize().into())
    }

    /// Computes the SHA-256 digest of a real rendered bare prefix string.
    ///
    /// Used on full-transcript rebuilds/audits to verify prefix-text identity; never compared
    /// against the dummy skeleton prefix render.
    #[must_use]
    pub(crate) fn of_prefix_text(text: &str) -> Self {
        let mut h = Sha256::new();
        h.update(b"bloomery.cursor.prefix_text.v1\0");
        h.update((text.len() as u64).to_le_bytes());
        h.update(text.as_bytes());
        Self(h.finalize().into())
    }

    /// Computes the SHA-256 fingerprint of prefix-affecting render fields
    /// (`instructions`, `tools`, `reasoning`, `chat_template_kwargs`, `text`, etc.).
    #[must_use]
    pub(crate) fn of_render_fields(body: &Map<String, Value>) -> Self {
        let mut h = Sha256::new();
        h.update(b"bloomery.cursor.render.v1\0");
        for key in [
            "instructions",
            "tools",
            "reasoning",
            "reasoning_effort",
            "chat_template_kwargs",
            "text",
            "response_format",
            "tool_choice",
        ] {
            h.update(key.as_bytes());
            h.update([0]);
            match body.get(key) {
                Some(v) if !v.is_null() => {
                    h.update([1]);
                    let s = v.to_string();
                    h.update((s.len() as u64).to_le_bytes());
                    h.update(s.as_bytes());
                }
                _ => h.update([0]),
            }
        }
        Self(h.finalize().into())
    }
}

/// Tail continuation policy for a model family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TailPolicy {
    /// Rewind to the end of the bare prefix prompt, canonically re-render the last assistant
    /// message plus new messages, and prefill only that tail. Token-identical to full rendering.
    #[default]
    Rewrite,
    /// Append rendered new messages directly after the generated assistant tokens.
    Append,
}

/// Errors returned by cursor skeleton extraction, tail rendering, and runtime stability checks.
#[derive(Debug, Error)]
pub(crate) enum CursorError {
    /// Continuation requires at least one prefix message before the tail.
    #[error("cursor continuation requires a non-empty prefix skeleton")]
    EmptyPrefix,
    /// Continuation requires at least one tail message.
    #[error("cursor continuation requires at least one tail message")]
    EmptyTail,
    /// An input message or tool call is malformed (missing role, missing tool-call name, etc.).
    #[error("messages[{index}]: {detail}")]
    InvalidMessage { index: usize, detail: String },
    /// A family request preparation hook refused the messages.
    #[error("chat preparation failed: {0}")]
    Prepare(String),
    /// The chat template failed to render.
    #[error("chat template render failed: {0}")]
    Template(#[from] TemplateError),
    /// Appending the tail changed the rendered skeleton prefix (template is not prefix-stable
    /// for this transition).
    #[error(
        "template render of skeleton prefix + tail does not begin with the bare skeleton prefix"
    )]
    PrefixUnstable,
    /// The runtime mismatch guard detected a cursor-vs-full token mismatch earlier in this
    /// process and disabled cursor continuation for `family` for the process lifetime.
    #[error("cursor continuation disabled for family {family:?} after runtime token mismatch")]
    FamilyMarkedUnstable { family: String },
}

// ------------------------------------------------------------------ skeleton

/// Role of one turn in a [`PrefixSkeleton`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SkeletonRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
    /// Family-specific role (e.g., `root`, `latest_reminder`, `function`).
    Other(String),
}

impl SkeletonRole {
    /// Parses a role string into [`SkeletonRole`].
    #[must_use]
    pub(crate) fn from_str_role(role: &str) -> Self {
        match role {
            "system" => SkeletonRole::System,
            "developer" => SkeletonRole::Developer,
            "user" => SkeletonRole::User,
            "assistant" => SkeletonRole::Assistant,
            "tool" => SkeletonRole::Tool,
            other => SkeletonRole::Other(other.to_owned()),
        }
    }

    /// Role spelling passed back to Jinja templates.
    #[must_use]
    pub(crate) fn as_str(&self) -> &str {
        match self {
            SkeletonRole::System => "system",
            SkeletonRole::Developer => "developer",
            SkeletonRole::User => "user",
            SkeletonRole::Assistant => "assistant",
            SkeletonRole::Tool => "tool",
            SkeletonRole::Other(s) => s.as_str(),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            SkeletonRole::Other(s) => s.len(),
            SkeletonRole::System
            | SkeletonRole::Developer
            | SkeletonRole::User
            | SkeletonRole::Assistant
            | SkeletonRole::Tool => 0,
        }
    }
}

/// Content-free `(optional id, function_name)` stub for a historical tool call (no arguments).
///
/// Only holds the call id (when supplied) and function name — never argument values. Required by
/// templates that scan earlier assistant turns to resolve a `tool` message's function name from
/// `tool_call_id` (Inkling 2, Muse Spark) and by MiniMax M3.1 (which requires a preceding
/// assistant tool call before any `tool` message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CallStub {
    pub(crate) id: Option<String>,
    pub(crate) name: String,
}

impl CallStub {
    fn heap_bytes(&self) -> usize {
        self.id.as_ref().map_or(0, String::len) + self.name.len()
    }
}

/// Content-free classification of an assistant turn's reasoning field.
///
/// Distinguishes whitespace-only reasoning (truthy in Jinja `if reasoning` on `qwen3`/`hy4`/
/// `solar`/`lfm3`, but empty after `| trim` on `nemotron*`) without retaining any reasoning text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReasoningKind {
    /// Absent or empty string `""`.
    #[default]
    None,
    /// Non-empty whitespace-only string (e.g. `" \n"`).
    WhitespaceOnly,
    /// Non-whitespace reasoning text, embedded `</think>`, or a `thinking` content part.
    NonEmpty,
}

/// Content-free structural summary of one past message in a conversation prefix.
///
/// Holds only roles, flags, counts, tool names, and call ids — never message text, reasoning
/// text, or argument values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SkeletonTurn {
    pub(crate) role: SkeletonRole,
    /// `true` for a `user` message whose trimmed text is wrapped in `<tool_response>...</tool_response>`
    /// (Qwen3-family and Raon `last_query_index` scan).
    pub(crate) tool_response_user: bool,
    /// Classification of this assistant turn's reasoning presence (`None`, `WhitespaceOnly`, or
    /// `NonEmpty`). Used to detect retroactive thinking stripping across both raw-truthiness
    /// templates (`qwen3`, `hy4`, `solar`, `lfm3`) and trimmed-length templates (`nemotron*`).
    pub(crate) reasoning: ReasoningKind,
    /// `true` when the message's text content had leading or trailing whitespace (`text !=
    /// text.trim()`), including whitespace-only strings. Required by `nemotron-bolt` and
    /// `nemotron-super`, which trim tool-call assistant content while `include_content` is true
    /// but omit `| trim` when history thinking is truncated.
    pub(crate) has_edge_whitespace: bool,
    /// Number of image parts in this turn (Qwen3.8/Qwen3.6/HY4 `add_vision_id` counter and
    /// `media::flatten_with`'s `first_image` index).
    pub(crate) images: u32,
    /// Number of video parts in this turn (Qwen3.8/Qwen3.6/HY4 `add_vision_id` counter).
    pub(crate) videos: u32,
    /// `(id, name)` stubs of tool calls (no arguments); non-empty iff the assistant turn emitted
    /// at least one tool call.
    pub(crate) call_stubs: Vec<CallStub>,
    /// Real `tool_call_id` on a `tool` turn (when present). Preserved without content so templates
    /// that scan all messages for matching `tool_call_id` (`inkling2-mini`, `inkling2-small`,
    /// `musespark`, `lfm3`) detect prefix mutation if a tail reuses an earlier call id.
    pub(crate) tool_call_id: Option<String>,
    /// Real `name` on a `tool` turn (only when explicitly present on the message; never fabricated,
    /// so unnamed tool turns still exercise the template's `tool_call_id` resolution path).
    pub(crate) tool_name: Option<String>,
}

impl SkeletonTurn {
    /// Extracts a content-free [`SkeletonTurn`] from one OpenAI chat message object.
    ///
    /// # Errors
    /// Returns [`CursorError::InvalidMessage`] if `message` is not an object with a string `role`,
    /// or if `tool_calls` is malformed or contains a call without a non-empty string `name`.
    pub(crate) fn from_message(index: usize, message: &Value) -> Result<Self, CursorError> {
        let Some(obj) = message.as_object() else {
            return Err(CursorError::InvalidMessage {
                index,
                detail: "message must be a JSON object".to_owned(),
            });
        };
        let Some(role_str) = obj.get("role").and_then(Value::as_str) else {
            return Err(CursorError::InvalidMessage {
                index,
                detail: "message is missing a string 'role'".to_owned(),
            });
        };
        let role = SkeletonRole::from_str_role(role_str);
        let (images, videos, text_for_checks) = scan_content(obj.get("content"));
        let has_edge_whitespace = text_for_checks != text_for_checks.trim();
        let tool_response_user = role == SkeletonRole::User && {
            let trimmed = text_for_checks.trim();
            trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")
        };
        let mut call_stubs = Vec::new();
        match obj.get("tool_calls") {
            None | Some(Value::Null) => {}
            Some(Value::Array(calls)) => {
                call_stubs.reserve(calls.len());
                for (call_idx, c) in calls.iter().enumerate() {
                    call_stubs.push(extract_call_stub(index, call_idx, c)?);
                }
            }
            Some(_) => {
                return Err(CursorError::InvalidMessage {
                    index,
                    detail: "'tool_calls' must be an array or null".to_owned(),
                });
            }
        }
        let (tool_call_id, tool_name) = if role == SkeletonRole::Tool {
            let tcid = match obj.get("tool_call_id").or_else(|| obj.get("id")) {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(CursorError::InvalidMessage {
                        index,
                        detail: "'tool_call_id' must be a string".to_owned(),
                    });
                }
            };
            let tname = match obj.get("name") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                Some(Value::String(_)) => None,
                Some(_) => {
                    return Err(CursorError::InvalidMessage {
                        index,
                        detail: "'name' must be a string".to_owned(),
                    });
                }
            };
            (tcid, tname)
        } else {
            (None, None)
        };
        let reasoning = if role == SkeletonRole::Assistant {
            classify_reasoning(obj, &text_for_checks)
        } else {
            ReasoningKind::None
        };
        Ok(SkeletonTurn {
            role,
            tool_response_user,
            reasoning,
            has_edge_whitespace,
            images,
            videos,
            call_stubs,
            tool_call_id,
            tool_name,
        })
    }

    /// Whether this turn emitted any tool calls.
    #[must_use]
    pub(crate) fn has_tool_calls(&self) -> bool {
        !self.call_stubs.is_empty()
    }

    /// Materializes a minimal dummy chat message JSON object for template rendering.
    ///
    /// Contains no real user or assistant text. Non-empty placeholder `"x"` satisfies templates
    /// that forbid empty message content (such as Mistral Large 4).
    #[must_use]
    pub(crate) fn to_message(&self) -> Value {
        let mut obj = Map::new();
        obj.insert(
            "role".to_owned(),
            Value::String(self.role.as_str().to_owned()),
        );
        let placeholder = if self.has_edge_whitespace { " x " } else { "x" };
        let content = if self.tool_response_user {
            Value::String("<tool_response></tool_response>".to_owned())
        } else if self.images > 0 || self.videos > 0 {
            let mut parts = Vec::with_capacity(self.images as usize + self.videos as usize + 1);
            for _ in 0..self.images {
                parts.push(json!({ "type": "image" }));
            }
            for _ in 0..self.videos {
                parts.push(json!({ "type": "video" }));
            }
            parts.push(json!({ "type": "text", "text": placeholder }));
            Value::Array(parts)
        } else {
            Value::String(placeholder.to_owned())
        };
        obj.insert("content".to_owned(), content);

        if self.role == SkeletonRole::Assistant {
            match self.reasoning {
                ReasoningKind::None => {}
                ReasoningKind::WhitespaceOnly => {
                    obj.insert(
                        "reasoning_content".to_owned(),
                        Value::String(" ".to_owned()),
                    );
                }
                ReasoningKind::NonEmpty => {
                    obj.insert(
                        "reasoning_content".to_owned(),
                        Value::String("r".to_owned()),
                    );
                }
            }
            if !self.call_stubs.is_empty() {
                let calls: Vec<Value> = self
                    .call_stubs
                    .iter()
                    .map(|s| {
                        let id = s.id.as_deref().unwrap_or("_");
                        json!({
                            "id": id,
                            "type": "function",
                            "function": { "name": s.name, "arguments": {} }
                        })
                    })
                    .collect();
                obj.insert("tool_calls".to_owned(), Value::Array(calls));
            }
        } else if self.role == SkeletonRole::Tool {
            if let Some(id) = &self.tool_call_id {
                obj.insert("tool_call_id".to_owned(), Value::String(id.clone()));
            }
            if let Some(name) = &self.tool_name {
                obj.insert("name".to_owned(), Value::String(name.clone()));
            }
        }

        Value::Object(obj)
    }

    fn byte_estimate(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.role.heap_bytes()
            + self.tool_call_id.as_ref().map_or(0, String::len)
            + self.tool_name.as_ref().map_or(0, String::len)
            + self
                .call_stubs
                .iter()
                .map(|c| std::mem::size_of::<CallStub>() + c.heap_bytes())
                .sum::<usize>()
    }
}

fn classify_reasoning(obj: &Map<String, Value>, text_for_checks: &str) -> ReasoningKind {
    if text_for_checks.contains("</think>")
        || text_for_checks.contains("</ernie:think>")
        || text_for_checks.contains("</mm:think>")
        || has_thinking_part(obj.get("content"))
    {
        return ReasoningKind::NonEmpty;
    }
    let mut saw_ws = false;
    for key in ["reasoning_content", "reasoning", "thoughts", "thinking"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            if !s.trim().is_empty() {
                return ReasoningKind::NonEmpty;
            }
            saw_ws = true;
        }
    }
    if saw_ws {
        ReasoningKind::WhitespaceOnly
    } else {
        ReasoningKind::None
    }
}

fn has_thinking_part(content: Option<&Value>) -> bool {
    let Some(Value::Array(parts)) = content else {
        return false;
    };
    parts.iter().any(|p| {
        p.get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t == "thinking")
    })
}

fn extract_call_stub(
    msg_index: usize,
    call_index: usize,
    call: &Value,
) -> Result<CallStub, CursorError> {
    let Some(obj) = call.as_object() else {
        return Err(CursorError::InvalidMessage {
            index: msg_index,
            detail: format!("tool_calls[{call_index}] must be a JSON object"),
        });
    };
    let id = match obj.get("id").or_else(|| obj.get("tool_call_id")) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(CursorError::InvalidMessage {
                index: msg_index,
                detail: format!("tool_calls[{call_index}].id must be a string"),
            });
        }
    };
    let func = match obj.get("function") {
        None | Some(Value::Null) => obj,
        Some(Value::Object(f)) => f,
        Some(_) => {
            return Err(CursorError::InvalidMessage {
                index: msg_index,
                detail: format!("tool_calls[{call_index}].function must be a JSON object"),
            });
        }
    };
    let Some(name) = func
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        return Err(CursorError::InvalidMessage {
            index: msg_index,
            detail: format!("tool_calls[{call_index}] is missing a non-empty string 'name'"),
        });
    };
    Ok(CallStub {
        id,
        name: name.to_owned(),
    })
}

/// Scans `content` for media counts and collects minimal text needed only for marker detection.
fn scan_content(content: Option<&Value>) -> (u32, u32, String) {
    match content {
        Some(Value::String(s)) => (0, 0, s.clone()),
        Some(Value::Array(parts)) => {
            let mut images: u32 = 0;
            let mut videos: u32 = 0;
            let mut text = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    text.push_str(s);
                    continue;
                }
                let Some(o) = p.as_object() else {
                    continue;
                };
                let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
                if o.contains_key("image")
                    || o.contains_key("image_url")
                    || matches!(ty, "image" | "image_url" | "input_image")
                {
                    images = images.saturating_add(1);
                } else if o.contains_key("video")
                    || o.contains_key("video_url")
                    || matches!(ty, "video" | "video_url" | "input_video")
                {
                    videos = videos.saturating_add(1);
                } else if let Some(t) = o.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                }
            }
            (images, videos, text)
        }
        _ => (0, 0, String::new()),
    }
}

/// Content-free structural skeleton of a conversation prefix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefixSkeleton {
    turns: Vec<SkeletonTurn>,
}

impl PrefixSkeleton {
    /// Extracts a content-free [`PrefixSkeleton`] from a slice of OpenAI chat messages.
    ///
    /// # Errors
    /// Returns [`CursorError::InvalidMessage`] if any message is malformed.
    pub(crate) fn from_messages(messages: &[Value]) -> Result<Self, CursorError> {
        let mut turns = Vec::with_capacity(messages.len());
        for (i, msg) in messages.iter().enumerate() {
            turns.push(SkeletonTurn::from_message(i, msg)?);
        }
        Ok(PrefixSkeleton { turns })
    }

    /// Appends structural summaries for `messages` onto this skeleton without reading prior text.
    ///
    /// # Errors
    /// Returns [`CursorError::InvalidMessage`] if any new message is malformed.
    pub(crate) fn extend_from_messages(&mut self, messages: &[Value]) -> Result<(), CursorError> {
        let base = self.turns.len();
        self.turns.reserve(messages.len());
        for (i, msg) in messages.iter().enumerate() {
            self.turns.push(SkeletonTurn::from_message(base + i, msg)?);
        }
        Ok(())
    }

    /// Appends one pre-extracted [`SkeletonTurn`].
    pub(crate) fn push(&mut self, turn: SkeletonTurn) {
        self.turns.push(turn);
    }

    /// Number of prefix turns represented.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.turns.len()
    }

    /// Whether the skeleton holds zero turns.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    /// Borrowed slice of turns.
    #[must_use]
    pub(crate) fn turns(&self) -> &[SkeletonTurn] {
        &self.turns
    }

    /// Role of the last turn in the prefix, if any.
    #[must_use]
    pub(crate) fn last_role(&self) -> Option<&SkeletonRole> {
        self.turns.last().map(|t| &t.role)
    }

    /// Total number of images across all prefix turns (for `add_vision_id` and `first_image`).
    #[must_use]
    pub(crate) fn image_count(&self) -> usize {
        self.turns.iter().map(|t| t.images as usize).sum()
    }

    /// Total number of videos across all prefix turns (for `add_vision_id`).
    #[must_use]
    pub(crate) fn video_count(&self) -> usize {
        self.turns.iter().map(|t| t.videos as usize).sum()
    }

    /// Whether any `assistant` turn appears after the last real `user` query in the prefix.
    ///
    /// On templates that strip `<think>` before the last user message, appending a new real
    /// `user` message retroactively alters such an earlier assistant turn.
    #[must_use]
    pub(crate) fn has_assistant_after_last_user(&self) -> bool {
        let last_user = self
            .turns
            .iter()
            .rposition(|t| t.role == SkeletonRole::User && !t.tool_response_user);
        let start = last_user.map_or(0, |i| i + 1);
        self.turns[start..]
            .iter()
            .any(|t| t.role == SkeletonRole::Assistant)
    }

    /// Whether any `assistant` turn with reasoning appears after the last real `user` query.
    #[must_use]
    pub(crate) fn has_reasoning_after_last_user(&self) -> bool {
        let last_user = self
            .turns
            .iter()
            .rposition(|t| t.role == SkeletonRole::User && !t.tool_response_user);
        let start = last_user.map_or(0, |i| i + 1);
        self.turns[start..]
            .iter()
            .any(|t| t.role == SkeletonRole::Assistant && t.reasoning != ReasoningKind::None)
    }

    /// Materializes the skeleton as minimal dummy messages for template rendering.
    #[must_use]
    pub(crate) fn to_messages(&self) -> Vec<Value> {
        self.turns.iter().map(SkeletonTurn::to_message).collect()
    }

    /// Approximate memory footprint in bytes for metadata accounting.
    #[must_use]
    pub(crate) fn byte_estimate(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .turns
                .iter()
                .map(SkeletonTurn::byte_estimate)
                .sum::<usize>()
    }
}

// ------------------------------------------------------------------ tail render

/// Parameters for one pure [`render_tail`] call.
pub(crate) struct TailRender<'a> {
    pub(crate) template: &'a ChatTemplate,
    /// Optional pure family preparation hook (e.g., `crate::v41::prepare_messages`).
    pub(crate) preparation: Option<TailPreparation>,
    /// Template variables besides `messages` and `add_generation_prompt`.
    pub(crate) vars: &'a Map<String, Value>,
    /// Whether the tail render appends the generation prompt.
    pub(crate) add_generation_prompt: bool,
}

/// Renders `skeleton(prefix) + tail` and strips the rendered bare `skeleton(prefix)` prefix,
/// returning only the rendered tail starting at the `rewrite` boundary.
///
/// # Errors
/// Returns [`CursorError::EmptyPrefix`] or [`CursorError::EmptyTail`] on empty inputs,
/// [`CursorError::Prepare`] or [`CursorError::Template`] if rendering fails, and
/// [`CursorError::PrefixUnstable`] if appending `tail` retroactively mutated the rendered
/// skeleton prefix.
pub(crate) fn render_tail(
    skeleton: &PrefixSkeleton,
    tail: &[Value],
    opts: &TailRender<'_>,
) -> Result<String, CursorError> {
    if skeleton.is_empty() {
        return Err(CursorError::EmptyPrefix);
    }
    if tail.is_empty() {
        return Err(CursorError::EmptyTail);
    }
    let skel_msgs = skeleton.to_messages();
    let prefix_rendered = render_messages(skel_msgs.clone(), false, opts)?;
    let mut combined = skel_msgs;
    combined.extend(tail.iter().cloned());
    let full_rendered = render_messages(combined, opts.add_generation_prompt, opts)?;
    full_rendered
        .strip_prefix(&prefix_rendered)
        .map(str::to_owned)
        .ok_or(CursorError::PrefixUnstable)
}

/// Renders the tail only if `guard` has not permanently marked the served family unstable.
///
/// # Errors
/// Returns [`CursorError::FamilyMarkedUnstable`] if a prior sampled audit detected a mismatch,
/// or any [`CursorError`] returned by [`render_tail`].
pub(crate) fn render_tail_guarded(
    guard: &MismatchGuard,
    skeleton: &PrefixSkeleton,
    tail: &[Value],
    opts: &TailRender<'_>,
) -> Result<String, CursorError> {
    guard.check_enabled()?;
    render_tail(skeleton, tail, opts)
}

/// Renders `messages` with `opts`, running `opts.preparation` first if present.
fn render_messages(
    mut messages: Vec<Value>,
    add_generation_prompt: bool,
    opts: &TailRender<'_>,
) -> Result<String, CursorError> {
    let mut vars = opts.vars.clone();
    vars.insert(
        "add_generation_prompt".to_owned(),
        Value::Bool(add_generation_prompt),
    );
    if let Some(prep) = opts.preparation {
        prep(&mut messages).map_err(CursorError::Prepare)?;
    }
    vars.insert("messages".to_owned(), Value::Array(messages));
    Ok(opts.template.render(&vars)?)
}

// ------------------------------------------------------------------ cursor record

/// Content-free continuation record kept per completed/incomplete response id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CursorRecord {
    /// Wire cursor id (`resp_<32 hex>`).
    pub(crate) id: String,
    /// Parent response id (`previous_response_id` that produced this response).
    pub(crate) parent: Option<String>,
    /// `PromptCache` key for the bare end-of-prompt checkpoint (the `rewrite` reuse point).
    pub(crate) prompt_kv: KvKey,
    /// Optional `PromptCache` key for the end-of-answer checkpoint (for `append` reuse).
    pub(crate) answer_kv: Option<KvKey>,
    /// Token count at the bare end-of-prompt boundary (`prompt_kv`).
    pub(crate) prompt_tokens: TokenCount,
    /// Token count at the end of generation (`answer_kv`).
    pub(crate) answer_tokens: TokenCount,
    /// SHA-256 of the token ids + media spans at `prompt_kv`.
    pub(crate) prompt_ids_hash: Digest,
    /// SHA-256 of the token ids + media spans at `answer_kv`, if saved.
    pub(crate) answer_ids_hash: Option<Digest>,
    /// SHA-256 of the real rendered bare prefix text at `prompt_kv` (verified only against a real
    /// bare prefix render on full-transcript rebuilds/audits, never against dummy skeleton text).
    pub(crate) prefix_text_hash: Digest,
    /// Optional client-supplied prefix digest verified on continuation.
    pub(crate) prefix_digest: Option<String>,
    /// SHA-256 fingerprint of prefix-affecting render options (`instructions`, `tools`, etc.).
    pub(crate) render_fingerprint: Digest,
    /// Active tail policy for this response's model family.
    pub(crate) tail_policy: TailPolicy,
    /// Content-free skeleton of the bare prompt prefix `P` at `prompt_kv`.
    pub(crate) skeleton: PrefixSkeleton,
    /// Content-free skeleton of this response's own assistant turn `A`, used to advance the
    /// child's `skeleton` when a continuation builds on this record.
    pub(crate) last_assistant: SkeletonTurn,
    /// Whether the underlying KV checkpoint(s) are pinned in `PromptCache`.
    pub(crate) pinned: bool,
}

impl CursorRecord {
    /// Approximate memory footprint in bytes for metadata accounting.
    #[must_use]
    pub(crate) fn byte_estimate(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.id.len()
            + self.parent.as_ref().map_or(0, String::len)
            + self.prefix_digest.as_ref().map_or(0, String::len)
            + self.skeleton.byte_estimate()
            + self.last_assistant.byte_estimate()
    }

    /// Returns the `PromptCache` key active for this record's [`TailPolicy`].
    #[must_use]
    pub(crate) fn reuse_kv(&self) -> KvKey {
        match self.tail_policy {
            TailPolicy::Rewrite => self.prompt_kv,
            TailPolicy::Append => self.answer_kv.unwrap_or(self.prompt_kv),
        }
    }

    /// Returns whether `kv` is referenced by this record (either prompt or answer checkpoint).
    #[must_use]
    pub(crate) fn references_kv(&self, kv: KvKey) -> bool {
        self.prompt_kv == kv || self.answer_kv == Some(kv)
    }

    /// Checks whether a real rendered bare prefix text matches [`Self::prefix_text_hash`].
    #[must_use]
    pub(crate) fn matches_real_prefix_text(&self, real_bare_prefix: &str) -> bool {
        Digest::of_prefix_text(real_bare_prefix) == self.prefix_text_hash
    }

    /// Builds the child turn's prefix skeleton (`self.skeleton + [self.last_assistant] + new_items`).
    ///
    /// # Errors
    /// Returns [`CursorError::InvalidMessage`] if any item in `new_messages` is malformed.
    pub(crate) fn next_skeleton(
        &self,
        new_messages: &[Value],
    ) -> Result<PrefixSkeleton, CursorError> {
        let mut next = self.skeleton.clone();
        next.push(self.last_assistant.clone());
        next.extend_from_messages(new_messages)?;
        Ok(next)
    }
}

// ------------------------------------------------------------------ runtime mismatch guard

/// Result of comparing cursor-path tail tokens against a full-transcript render's tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AuditOutcome {
    /// Cursor tail tokens equal `&full_tokens[prefix_tokens..]` exactly.
    Matched,
    /// Cursor tail tokens diverged from the full render. The guard has permanently marked the
    /// served family unstable for the process lifetime; the caller MUST answer from `full_tokens`
    /// and log `log_line`.
    Mismatch {
        family: String,
        prefix_tokens: usize,
        full_len: usize,
        cursor_tail_len: usize,
        first_diff_pos: usize,
        log_line: String,
    },
}

/// Process-lifetime guard that detects any skeleton-tail or BPE-boundary divergence on sampled
/// full-transcript requests (rebuilds and clients that send full input).
///
/// On the first mismatch, this guard flips `unstable` permanently for the process lifetime and
/// returns [`AuditOutcome::Mismatch`] with a named log line so callers answer from the full render
/// and never produce a silent wrong prompt.
#[derive(Debug)]
pub(crate) struct MismatchGuard {
    family: String,
    sample_every: u64,
    seen: AtomicU64,
    unstable: AtomicBool,
}

impl MismatchGuard {
    /// Creates a guard for `family` sampling 1 in `sample_every` eligible full-transcript requests
    /// (`1` audits every eligible request; `0` disables periodic sampling while still allowing
    /// explicit audits on rebuilds).
    #[must_use]
    pub(crate) fn new(family: impl Into<String>, sample_every: u64) -> Self {
        Self {
            family: family.into(),
            sample_every,
            seen: AtomicU64::new(0),
            unstable: AtomicBool::new(false),
        }
    }

    /// Name of the served template/model family.
    #[must_use]
    pub(crate) fn family(&self) -> &str {
        &self.family
    }

    /// Whether a mismatch has permanently disabled cursor continuation for this process.
    #[must_use]
    pub(crate) fn is_unstable(&self) -> bool {
        self.unstable.load(Ordering::Acquire)
    }

    /// Refuses continuation once the family has been marked unstable.
    ///
    /// # Errors
    /// Returns [`CursorError::FamilyMarkedUnstable`] if [`Self::is_unstable`] is `true`.
    pub(crate) fn check_enabled(&self) -> Result<(), CursorError> {
        if self.is_unstable() {
            return Err(CursorError::FamilyMarkedUnstable {
                family: self.family.clone(),
            });
        }
        Ok(())
    }

    /// Deterministic sampling decision for an eligible full-transcript request.
    #[must_use]
    pub(crate) fn should_audit(&self) -> bool {
        if self.is_unstable() || self.sample_every == 0 {
            return false;
        }
        let n = self.seen.fetch_add(1, Ordering::Relaxed);
        n.is_multiple_of(self.sample_every)
    }

    /// Compares `cursor_tail_tokens` against `&full_tokens[prefix_tokens..]`.
    ///
    /// On mismatch, permanently marks the family unstable for the process lifetime and returns
    /// [`AuditOutcome::Mismatch`] with the exact first differing token position and log message.
    #[must_use]
    pub(crate) fn audit_tokens(
        &self,
        full_tokens: &[u32],
        prefix_tokens: usize,
        cursor_tail_tokens: &[u32],
    ) -> AuditOutcome {
        if let Some(expected_tail) = full_tokens.get(prefix_tokens..)
            && expected_tail == cursor_tail_tokens
        {
            return AuditOutcome::Matched;
        }
        let first_diff_pos = match full_tokens.get(prefix_tokens..) {
            None => full_tokens.len(),
            Some(expected_tail) => {
                let offset = expected_tail
                    .iter()
                    .zip(cursor_tail_tokens.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or_else(|| expected_tail.len().min(cursor_tail_tokens.len()));
                prefix_tokens + offset
            }
        };
        self.unstable.store(true, Ordering::Release);
        let log_line = format!(
            "cursor_guard: family={} marked unstable for process lifetime \
             (prefix_tokens={}, full_len={}, cursor_tail_len={}, first_diff_pos={}); \
             answering from full render",
            self.family,
            prefix_tokens,
            full_tokens.len(),
            cursor_tail_tokens.len(),
            first_diff_pos
        );
        AuditOutcome::Mismatch {
            family: self.family.clone(),
            prefix_tokens,
            full_len: full_tokens.len(),
            cursor_tail_len: cursor_tail_tokens.len(),
            first_diff_pos,
            log_line,
        }
    }
}

#[cfg(test)]
#[path = "cursor_tests.rs"]
mod tests;
