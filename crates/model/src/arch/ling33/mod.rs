//! `bailingmoe3`: Ling 3.3 Flash, a text decoder of 72 layers. Every eighth layer is a gated latent
//! attention over the pools of four positions its indexer keeps (the checkpoint's compressed sparse
//! attention, CSA); the others are Kimi delta attention (KDA) with one full-rank projection each for
//! the decay and the output gate. The first four layers are dense and the rest route a sigmoid top-8
//! of 512 experts, taken from the best 4 of 8 groups, beside one shared expert; the last eight clamp
//! their activations. There is no next-token layer.
//!
//! The file's keys (`hparams`), every tensor's role (`roles`), the tensor names a step reads
//! (`names`), what a load moves in a tensor's rows (`rows`), the typed description (`spec`), the
//! by-position buffers the plan sizes (`place`), the block draft that ships beside it (`dspark`), a prompt call's card buffers and its expert stream's
//! (`batch`, `stream`), the host tier's view of a routed layer (`host`), the media tokens a text program refuses (`media`)
//! and the cut the gates open (`fixture`).
//!
//! The file is in llama.cpp's form alone: `conversion/bailingmoe3.py` and
//! `src/models/bailingmoe3.cpp` of XylolabsInc/llama.cpp, branch `ling-3.3`, 360f850 (**F** in this
//! module's docs). The checkpoint's own forward is `modeling_bailing_moe_v3_3.py` (**M**).

pub use gguf::arch::bailingmoe3::ARCH;

pub mod batch;
pub mod dspark;
pub mod fixture;
pub mod host;
pub mod hparams;
pub mod media;
pub mod names;
pub mod place;
pub mod roles;
pub mod rows;
pub mod spec;
pub mod stream;
