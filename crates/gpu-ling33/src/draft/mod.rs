//! What a block draft (DSpark) adds to the body: the verify of its drafted ids ([`pass`]), the rows it reads
//! of the body's layers ([`features`]) and its own layers on the card ([`layers`]).

pub mod features;
pub mod layers;
pub mod pass;
pub(crate) mod walk;
