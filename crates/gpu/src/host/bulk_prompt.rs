//! What a family's walks of whole layers ([`super::bulk_layers`]) say of themselves, the same way for every
//! family that runs them: the load line's words of the lever that arms them ([`arm_words`]), what they took
//! ([`BulkTook`]), and why a long call ran otherwise, said once ([`Went`]).

use std::time::Duration;

use super::bulk::BulkStats;
use crate::GpuError;

/// What the walks of whole layers since the last reading took.
#[derive(Clone, Copy, Debug, Default)]
pub struct BulkTook {
    pub ids: usize,
    pub walks: usize,
    /// The host's walls until the first copy was asked for, over the walks, and until the lent slots' way
    /// back was asked for.
    pub open: Duration,
    pub walk: Duration,
    pub back: Duration,
    /// What the copy lane did, the way back with it.
    pub lane: BulkStats,
}

/// Why long calls stopped running as the widest walks of whole layers, and whether that was said.
#[derive(Debug, Default)]
pub struct Went(Option<(String, bool)>);

impl Went {
    /// What the call that comes runs as, where it is not the widest walks: kept as first said until a call
    /// runs as they do again.
    pub fn note(&mut self, why: Option<String>) {
        match why {
            None => self.0 = None,
            Some(why) => {
                self.0.get_or_insert((why, false));
            }
        }
    }

    /// The reason, the first time it is asked for.
    pub fn say(&mut self) -> Option<String> {
        let (why, said) = self.0.as_mut()?;
        (!std::mem::replace(said, true)).then(|| why.clone())
    }
}

/// The load line's words of `BLOOMERY_BULK_PROMPT` as `set` asks (unset, on wherever the load can), `fit`
/// making the walks: their sizes, or why the load cannot. A `fit` that fails where nothing was asked leaves
/// the load without them, the line naming it.
///
/// # Errors
/// By name as `what`: `on` where the load cannot, and a `fit` that fails there.
pub fn arm_words(
    what: &'static str,
    set: Option<bool>,
    fit: impl FnOnce() -> Result<Result<String, String>, GpuError>,
) -> Result<String, GpuError> {
    if set == Some(false) {
        return Ok("bulk_prompt=off (set)".to_owned());
    }
    let made = match fit() {
        Err(e) if set.is_none() => Err(e.to_string()),
        made => made?,
    };
    match made {
        Ok(words) => {
            let why = if set.is_some() { "set" } else { "default" };
            Ok(format!("bulk_prompt=on ({why}) {words}"))
        }
        Err(why) if set.is_some() => Err(GpuError::shape(
            what,
            format!("{}=on: {why}", bloomery_levers::BULK_PROMPT),
        )),
        Err(why) => Ok(format!("bulk_prompt=off ({why})")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reason is said once, kept over the calls that share it, and said again once a call has run as the
    /// widest walks. Mutant: `note` replacing the reason says it every call.
    #[test]
    fn a_reason_is_said_once_until_the_walks_run_again() {
        let mut went = Went::default();
        assert_eq!(went.say(), None);
        went.note(Some("short".to_owned()));
        went.note(Some("shorter".to_owned()));
        assert_eq!(went.say().as_deref(), Some("short"));
        went.note(Some("short".to_owned()));
        assert_eq!(went.say(), None);
        went.note(None);
        went.note(Some("short".to_owned()));
        assert_eq!(went.say().as_deref(), Some("short"));
    }

    /// Unset, a load that cannot says why and stands; `on` there is an error, and `off` makes nothing.
    /// Mutant: `made?` in front of the match refuses the unset load.
    #[test]
    fn the_lever_arms_where_the_load_can_and_refuses_by_name_where_it_was_asked() {
        let cannot = || Ok(Err("no slots".to_owned()));
        let fails = || Err(GpuError::state("fit", "room"));
        let words = |set, fit: &dyn Fn() -> _| arm_words("test", set, fit);
        let on = |set| words(set, &|| Ok(Ok("least=1".to_owned()))).expect("arms");
        assert_eq!(on(None), "bulk_prompt=on (default) least=1");
        assert_eq!(on(Some(true)), "bulk_prompt=on (set) least=1");
        assert_eq!(on(Some(false)), "bulk_prompt=off (set)");
        assert_eq!(
            words(None, &cannot).expect("stands"),
            "bulk_prompt=off (no slots)"
        );
        assert!(
            words(None, &fails)
                .expect("stands")
                .starts_with("bulk_prompt=off (")
        );
        let refused = words(Some(true), &cannot).expect_err("asked").to_string();
        assert!(
            refused.contains("BLOOMERY_BULK_PROMPT=on: no slots"),
            "{refused}"
        );
        assert!(words(Some(true), &fails).is_err());
        assert!(words(Some(false), &|| panic!("made")).is_ok());
    }
}
