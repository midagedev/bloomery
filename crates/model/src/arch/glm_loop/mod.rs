//! `glm_loop`: GLM-5.4 (754B), a looped text decoder. Seventy-eight stored layers run as a hundred and six slots: a prelude, a
//! loop region walked twice and a coda. Every layer is MLA with a query latent, its positions picked by a lightning indexer
//! (a shared-indexer layer reusing the latest full layer's top-k); the second walk of a loop layer attends the first walk's
//! rows of that layer, by the first walk's list, beside a window of its own latest rows, one softmax over both. A scalar gate
//! a walk damps what the region adds. The first layers are dense, the rest route a sigmoid top-8 of 256 beside one shared
//! expert.
//!
//! The tensor names are `names`.

pub mod names;
