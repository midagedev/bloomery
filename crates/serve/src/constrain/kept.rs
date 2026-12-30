//! The programs of the tools a server's requests bring: an agent sends the same
//! ones with each turn, and they are compiled for the first.

use std::sync::Mutex;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::schema::{self, Ask, Asked};
use super::{Constraint, Refusal};
use crate::api::relock;
use crate::embed_cache::Cache;

/// The bytes the programs kept may hold: a thousand tools of thirty arguments take
/// 17 MB, a hundred of twenty 1.5 MB.
pub(crate) const KEPT_BYTES: usize = 64 << 20;

/// What watched requests ([`Asked`]) were answered with last, by their tools'
/// JSON, for one vocabulary, call format and pair of think tags: a server's.
pub(crate) struct Kept(Mutex<Cache<Asked>>);

impl Kept {
    /// Keeps `limit` bytes of programs at most, those used last.
    pub(crate) fn new(limit: usize) -> Kept {
        Kept(Mutex::new(Cache::new(limit, |asked| {
            let unheld = asked.unheld.as_ref().map_or(0, String::len);
            size_of::<([u8; 32], Asked)>()
                + unheld
                + asked.constraint.as_ref().map_or(0, Constraint::bytes)
        })))
    }

    /// [`schema::request`], a watched call's program from those kept where its
    /// tools are the bytes of an earlier request's. It is compiled with nothing
    /// locked, so requests that bring one set at once may each compile it.
    pub(crate) fn request(&self, o: &Map<String, Value>, ask: &Ask<'_>) -> Result<Asked, Refusal> {
        schema::request(o, ask, |tools, ask| {
            let key = Sha256::digest(tools.to_string()).into();
            if let Some(asked) = relock(&self.0).get(&key) {
                return Ok(asked);
            }
            let asked = schema::watch(tools, ask)?;
            relock(&self.0).insert(key, asked.clone());
            Ok(asked)
        })
    }

    /// The bytes its programs are charged.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        relock(&self.0).bytes()
    }
}

/// [`Kept::request`] with nothing kept.
#[cfg(test)]
pub(crate) fn request(o: &Map<String, Value>, ask: &Ask<'_>) -> Result<Asked, Refusal> {
    schema::request(o, ask, schema::watch)
}
