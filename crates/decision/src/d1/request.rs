use crate::Error;
use crate::json::Json;
use crate::label::MAX_LABELS;
use crate::release::d1::RULES;
use crate::request::{
    Kind, MAX_IMAGES, Question, parse_questions, read_media_array, request_state,
    take_message_media,
};

/// A d1 SystemOne request, with one state and its ordered questions and media.
#[derive(Debug)]
pub struct Request {
    pub(super) state: Json,
    pub(super) questions: Vec<Question>,
    pub(super) media: Vec<String>,
}

impl Request {
    /// Validate a d1-2B request. A null state is admitted, and files (images or videos) are taken
    /// before the media in message content.
    pub fn from_json(body: &Json) -> Result<Self, Error> {
        let state = request_state(body)?;
        let questions = parse_questions(body, &RULES)?;
        for question in &questions {
            if question
                .instructions
                .as_ref()
                .and_then(|v| v.get("type"))
                .and_then(Json::as_str)
                == Some("input_audio")
            {
                return Err(Error::Question {
                    id: question.id.clone(),
                    what: "spoken instructions require lfm3-d1-omni".into(),
                });
            }
            if let Some(Json::Object(options)) = &question.criteria
                && question.kind == Kind::Choice
                && options.len() > MAX_LABELS
            {
                return Err(Error::Question {
                    id: question.id.clone(),
                    what: format!(
                        "too many options ({}), d1 supports at most {MAX_LABELS}",
                        options.len()
                    ),
                });
            }
        }
        let has_videos = match body.get("videos") {
            None | Some(Json::Null) => false,
            Some(Json::Array(items)) => !items.is_empty(),
            Some(Json::Object(items)) => !items.is_empty(),
            Some(_) => true,
        };
        if has_videos {
            return Err(Error::Request(
                "\"videos\" is not supported; send video in \"files\" or a video_url part".into(),
            ));
        }
        let mut media = Vec::new();
        let mut load = |value: &Json| {
            let url = value
                .as_str()
                .filter(|url| url.starts_with("data:"))
                .ok_or_else(|| {
                    Error::Request(
                        "d1 media must be data URLs (data:image/... or data:video/...)".into(),
                    )
                })?;
            if media.len() >= MAX_IMAGES {
                return Err(Error::Request(format!(
                    "too many media files, the maximum is {MAX_IMAGES}"
                )));
            }
            media.push(url.to_owned());
            Ok(())
        };
        for key in ["files", "images"] {
            read_media_array(body, key, &mut load)?;
        }
        let state = take_message_media(state, |part| {
            match part.get("type").and_then(Json::as_str) {
                Some(key @ ("image_url" | "video_url")) => {
                    if let Some(url) = part.get(key) {
                        load(url.get("url").unwrap_or(url))?;
                        return Ok(true);
                    }
                }
                Some("input_audio") if part.get("input_audio").is_some() => {
                    return Err(Error::NotSupported(
                        "d1-2B supports image and video input".into(),
                    ));
                }
                _ => {}
            }
            Ok(false)
        })?;
        Ok(Self {
            state,
            questions,
            media,
        })
    }

    /// The media data URLs, in the same order as the prompt's media placeholders.
    #[must_use]
    pub fn media(&self) -> &[String] {
        &self.media
    }
}
