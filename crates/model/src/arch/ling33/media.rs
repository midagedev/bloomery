//! The media placeholders of a Ling 3.3 vocabulary. The checkpoint puts an image's or a video's rows
//! where its placeholder ids stand, and this workspace serves the text decoder alone: the id fed as
//! text would read an embedding the model never trained as a word. A program checks its ids here and
//! refuses one by name.

use gguf::arch::bailingmoe3::MEDIA_TOKENS;
use gguf::{Split, Value};

use crate::arch::TOKENS;
use crate::placement::PlacementError;

/// The media placeholders a file's vocabulary holds: each id with its token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaTokens([(u32, &'static str); MEDIA_TOKENS.len()]);

/// A media placeholder among the ids of a text prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("id {id} at position {at} is {token}, a media placeholder; this program runs text alone")]
pub struct MediaId {
    pub id: u32,
    pub at: usize,
    pub token: &'static str,
}

impl MediaTokens {
    /// The ids `split`'s vocabulary gives [`MEDIA_TOKENS`]; a vocabulary without one is refused by the
    /// token's name.
    pub fn read(split: &Split) -> Result<MediaTokens, PlacementError> {
        let bad = |detail: String| PlacementError::Metadata {
            key: TOKENS.to_owned(),
            detail,
        };
        let Some(Value::Array(tokens)) = split.value(TOKENS) else {
            return Err(bad("is absent or not a list".to_owned()));
        };
        let mut out = MEDIA_TOKENS.map(|t| (0, t));
        for (id, token) in &mut out {
            // The placeholders are the vocabulary's last tokens.
            let at = tokens
                .iter()
                .rposition(|t| t.as_str() == Some(token))
                .ok_or_else(|| bad(format!("holds no {token}, a Ling 3.3 media placeholder")))?;
            *id = u32::try_from(at)
                .map_err(|_| bad(format!("holds {token} past an id's 32 bits")))?;
        }
        Ok(MediaTokens(out))
    }

    /// The placeholders' ids: what a draft ends a proposal before.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().map(|&(id, _)| id)
    }

    /// `ids` held to text: the first media placeholder among them is refused by name.
    pub fn check(&self, ids: &[u32]) -> Result<(), MediaId> {
        for (at, &id) in ids.iter().enumerate() {
            if let Some(&(_, token)) = self.0.iter().find(|(media, _)| *media == id) {
                return Err(MediaId { id, at, token });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released vocabulary's ids (`config.json`: `image_token_id` 157157, `video_token_id` 156909
    /// and the four ends).
    fn released() -> MediaTokens {
        MediaTokens([
            (157_157, MEDIA_TOKENS[0]),
            (157_158, MEDIA_TOKENS[1]),
            (157_159, MEDIA_TOKENS[2]),
            (157_160, MEDIA_TOKENS[3]),
            (157_161, MEDIA_TOKENS[4]),
            (156_909, MEDIA_TOKENS[5]),
        ])
    }

    /// A text of any other id passes; each placeholder is refused with its id, place and token.
    #[test]
    fn a_media_placeholder_is_refused_by_name() {
        let media = released();
        assert_eq!(
            media.check(&[0, 156_891, 156_895, 157_156, 157_162]),
            Ok(())
        );
        for (id, token) in media.0 {
            let e = media.check(&[5, 7, id]).unwrap_err();
            assert_eq!((e.id, e.at, e.token), (id, 2, token));
            let said = e.to_string();
            assert!(
                said.contains(token) && said.contains(&id.to_string()),
                "{said}"
            );
        }
    }

    /// A vocabulary without the placeholders is no Ling 3.3 one.
    #[test]
    fn a_vocabulary_without_the_placeholders_is_refused_by_name() {
        let split = super::super::fixture::header::file(
            "media",
            &super::super::fixture::header::released(),
        );
        let e = MediaTokens::read(&split).unwrap_err().to_string();
        assert!(e.contains(TOKENS) && e.contains("<|image_pad|>"), "{e}");
    }
}
