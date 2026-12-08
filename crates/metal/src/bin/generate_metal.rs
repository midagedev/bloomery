//! `generate_metal` — the qwen35moe session's decode CLI on Metal: a
//! qwen35moe file opened on this Mac's device, greedy, one token a step, the
//! generated text streamed as ids are picked. The flags spell what the CUDA
//! family's `generate_qwen3moe` spells where the meaning is the same.
//!
//!     generate_metal [-m PATH | --hf REPO]
//!                    (--prompt <text> | --tokens a,b,c) [-n N] [--ctx C]
//!                    [--print-ids] [--ignore-eos] [--repeat N] [--profile [N]]
//!                    [--profile-layers] [--step-times [N]] [--prefill batch|steps]
//!                    [--pass-times U] [--logits-hash [N]] [--draft lookup|mtp]
//!                    [--mtp SIDECAR [--mtp-hidden pre|post] [--draft-step-times [N]]]
//!     generate_metal [-m PATH | --hf REPO] --mtp SIDECAR --mtp-check DIR/FAMILY [--ctx C]
//!     generate_metal [-m PATH | --hf REPO] --mmproj FILE --image FILE --prompt <text> [-n N]
//!     generate_metal [-m PATH | --hf REPO] --plan [--ctx C]
//!
//! The model is a GGUF file's first shard or a checkpoint folder (an MLX
//! folder as downloaded, no `prepare`), named by `-m PATH`, by `--hf REPO`
//! (fetched into the cache, `bloomery_metal::model_arg`) or by
//! `$BLOOMERY_REF_MODEL`, as the CUDA CLIs read it. It is named once: a
//! path beside `--hf`, `-m` or `--hf` twice, and a flag that differs from the
//! variable are each a named error and exit 2. The file opens once, for the
//! tokenizer, the plan's check and the session.
//!
//! Defaults: N 32, C the smaller of 4096 and the file's `context_length`, cut
//! to the largest cache whose session fits the device's free bytes (stderr,
//! and `--plan`'s line after `plan: ctx=`, name the cut). A
//! flag given twice takes its last value, but `-m` and `--hf` (above).
//! `--prompt` tokenizes the text with the file's own vocabulary (`tokenizer`,
//! the specials the header asks for, no chat template — the CUDA CLI runs
//! none either; a server's seat runs the file's). The generation stops at
//! the count, at an end-of-generation id of the vocabulary's own set, or at
//! the cache's last row; the summary lines say which.
//!
//! `--ignore-eos` (off by default) stops nothing at an end-of-generation id:
//! the run goes on to the count or the cache's last row, and its ids hold the
//! end-of-generation ids the model picks. The picks are the device's argmax,
//! as without the flag, not a mask over the vocabulary's logits as the CUDA
//! CLIs' `--ignore-eos` takes them: a run's ids through its first
//! end-of-generation id equal the run without the flag. A decode timed at a
//! depth of real text then is not cut short; the summary prints
//! `ignore_eos=true`.
//!
//! `--draft lookup` (off by default) runs the loop
//! over the lookup draft (`runtime::Speculative` of `runtime::Lookup` behind
//! the width chooser, `runtime::width::Choosing`, as the CUDA family runs it):
//! a pass proposes the one id the context's n-grams name and the chooser
//! verifies it with the token at the position in one pass of two rows
//! (`Session::verify_rows`), keeping the rows the session's own argmax agrees
//! with, or runs one step in its place while the verify's wall over the
//! step's says the proposals keep too few rows to repay it; a pass with no
//! verified proposal is one host-fed step (a chained step's token ahead would
//! be dropped by a verify that follows). `BLOOMERY_MTP_WIDTH=cost` (unset, as
//! the CUDA family's) is the chooser deciding by the walls it reads off the
//! host clock; `BLOOMERY_MTP_WIDTH=fixed` verifies every proposal, the
//! same-binary arm. The ids are the plain run's, bit for bit, in
//! both modes (a verify row is the bits of the step at its position), so
//! `--print-ids` of the runs is one compare. The file's layers must be ones the
//! verify pass serves (a dense A4 FFN, attention and delta layers:
//! `Session::verify_serves`); any other file is refused by name before the
//! run. `BLOOMERY_MTP_WIDTH` set beside no `--draft` is refused by name.
//!
//! `--draft mtp` (using `--mtp SIDECAR` or an unambiguous sibling MTP sidecar
//! discovered by header/config) is the same loop over the MTP draft the
//! sidecar opened: `runtime::mtp::MtpDraft` with the session as its host behind
//! the same chooser, the draft layer proposing the one id it predicts from the
//! target's last hidden row (`--mtp-hidden`'s reading of it). The prompt
//! call walks the draft over each unit as it completes, so its steps run with no token
//! ahead. The ids are the plain run's, bit for bit, whatever the draft
//! proposes; `--draft mtp` without `--mtp` refuses at open when no unambiguous
//! sibling sidecar is found. Each run's summary
//! block adds, after `stop=`:
//!
//!     draft=<lookup|mtp> draft_width=<cost|fixed> draft_proposals=<passes that
//!     verified a proposal> draft_accepted=<drafts the argmax kept>
//!     draft_accept_rate=<draft_accepted over draft_proposals, `none` with no
//!     proposal> draft_partial=<proposals that kept one row> draft_steps=<passes that
//!     verified no proposal: none was made, or the gate was closed>
//!     draft_verify_ms=<the verify passes' mean wall>
//!     draft_verify_after_verify_ms=<that of those that follow a verify>
//!     draft_verify_after_step_ms=<that of those that follow a step, which waits
//!     out the token the step ran ahead> draft_step_ms=<the step passes' mean
//!     wall> draft_verify_over_step=<the verify-after-verify wall over the step
//!     wall>
//!     draft_gate=<under cost: 0 when the chooser's gate ended closed, 1
//!     open> draft_closed=<the passes the chooser ran with the gate closed,
//!     its probes among them> draft_costs=<the step's and the verify's cost
//!     median in ms, `-` while fewer than four readings> draft_a=<the mean
//!     acceptance of a proposal's id, the chooser's calibration of it>
//!     draft_rates=<the gate's rate of the step and of the verify, positions
//!     a millisecond>
//!     discarded_ahead=<tokens a chain step ran ahead that a verify dropped,
//!     the session's count so far; the drafts' own steps run none>
//!
//! `--profile [N]` with `--draft lookup` or `mtp` adds the verify's own profile after the
//! step's, N verifies of two rows each way, each verify keeping both rows. The
//! `vprof` lines are the step profile's, a command buffer a group, waited: the
//! groups' GPU time and bytes a verify (`--profile-layers` a layer each), the
//! delta layers' out projection a group a row. The `vtimes` lines are the
//! verify as the session runs it, one command buffer, stamped on the host and
//! the GPU: how many buffers, the host's waits, the wall split into `lead` (the
//! call to the first buffer's GPU start: the whole verify's encode comes
//! first), `gpu` (the buffers' seconds), `gaps` (the GPU's idle between
//! buffers, none for one) and `tail`, the buffers a slow host held up
//! (`host_late`), the host's encode, and what the buffer encoded (`encoded`: the
//! groups, dispatches and barriers). `vcompare` sets the groups' sum beside the
//! buffers' sum and the wall.
//!
//! The two means leave out the run's first pass, which carries what the prompt
//! left behind; a kind with no pass past it prints `none`. They are
//! development-loop numbers, as the walls above are.
//!
//! `--repeat N` (default 1) runs the prompt N times on the one open, the
//! session reset before each run after the first (the reset the server's
//! target takes). Each run streams its own output; with N above 1 each run's
//! summary block opens with `run=K`, and the open's lines print once, with
//! the first run's. A greedy run from a reset session picks the first run's
//! ids: a run whose ids differ ends the process with a named error, exit 1,
//! and prints no summary block.
//!
//! The text streams through the tokenizer's decoder, so a multi-byte
//! character split across pieces prints once, complete; `--print-ids`
//! prints the generated ids as one comma-separated stdout line instead (the
//! `--tokens` spelling, so a run's output feeds back as an input), for
//! gates. The summary lines go to stderr, `key=value` one a line:
//!
//!     model=<path> gemm_path=<simdgroup|tensor: the prompt pass's GEMMs,
//!     the device's matrix-unit rule's pick> open_s=<the open's wall>
//!     open_load_s=<the plan read and the weights copied> open_rows_ms=<the
//!     rows arena allocated> open_residency_ms=<the residency set's commit>
//!     open_pipelines_ms=<the pipelines built> device_allocated_bytes=<the
//!     driver's live device bytes after the open> rows_arena_bytes=<the rows
//!     arena's bytes> prompt_ids=<count>
//!     prompt_s=<the prompt's wall> prompt_tok_s=<rate> decode_tokens=<count>
//!     decode_passes=<count> decode_s=<the loop's wall> decode_tok_s=<rate>
//!     stop=<eog|length|ctx> decode_first_ms=<the loop's first pass>
//!     decode_rest_ms=<the mean of the others> resident_bytes=<the
//!     residency set's bytes> residency_requests=<its requests>
//!
//! The decode rate is the loop's tokens over its wall: generated token 0
//! comes from the prompt call and is in `decode_tokens`, not in the rate (a plain
//! pass keeps one token, so there it is the passes over the wall). A
//! run of one token has no pass, and its rate prints `none`.
//!
//! `--pass-times U[,U…]` times, for each U, the ops of one pass of U prompt
//! ids, each on a command buffer of its own waited before the next, as
//! per-class sums, beside the wall of the same pass as the prompt runs it
//! (`pass_wall`); then the wall of one checkpoint after a pass of the last U
//! and of the whole prompt's call from position 0, both warm.
//!
//! `--prefill steps` feeds the prompt a decode step an id, the same-binary arm
//! of the default (`batch`: the prompt in passes of up to
//! [`Session::pass_rows`] ids, a short one by steps). The session opens its
//! rows arena either way.
//!
//! `--profile [N]` (default N 32; `--profile-layers` implies it) steps N
//! more tokens after the summary, each group of each token on a command
//! buffer of its own with its GPU seconds and its bytes read, and prints a
//! `prof` line a group kind (and a layer, under `--profile-layers`), then
//! the total beside the run's own decode ms a token, so the gap between the
//! groups' GPU time and the real step shows.
//!
//! `--step-times [N]` (default N 32) steps N more tokens in each mode —
//! host-fed, chain, ahead, one id throughout — and prints one `step_times`
//! line a mode: the host's encode µs a token, its GPU start against the host
//! clock at the commit, the GPU's own µs, and the host's µs from the GPU end
//! to the settle's return. What the phases say of a mode the sum against the
//! step's wall does: a host-fed step pays all four serially, a chain or
//! ahead step encodes the next token under the current one's GPU time.
//!
//! An Inkling 2 folder runs both flags too, with its own lines: `step
//! encoded` (the groups, dispatches and barriers one plain step encoded, held
//! to the paper's by the e2e gate's `k_count`), `prof op=` a group kind over
//! the token's visits, `prof class=` the weight kinds against the rest,
//! `prof med` the same by each group's median over the tokens (a stretch of
//! slow tokens moves the mean, and a run is read only where its profile sum
//! is near the real step's GPU time), and, under `--step-times`, the one
//! host-fed mode (`step_times mode=host`, then `step_times_host`: the buffers
//! a token runs in, the host before the first commit, the card's idle between
//! a token's buffers and between two tokens, the wall and the period).
//!
//! An Inkling 2 folder takes `--repeat`, `--logits-hash`, `--pass-times`,
//! `--prefill steps` and `--ids` with `--logits-dump` as the other families
//! do, each run's block the plain run's lines. There `--logits-hash` runs
//! once a run of `--repeat`, after the run's block: `--repeat 3
//! --logits-hash` prints three hash lists whose equality is the runs' bit
//! contract. `--pass-times` prints the pass's groups a kind (`pass_times
//! op=`, the dispatches tagged as `arch::inkling2::pass` names them) and
//! `pass_times total_ms`, beside the pass's own wall. The profile and the
//! step clock step on from where the last hash run stood.
//!
//! `--logits-hash [N]` (default N 32) runs the prompt once more from a reset
//! session and N − 1 more tokens host-fed, each token's logits read back,
//! and prints one `logits_hash` line a token on stderr: its index, its pick
//! and the FNV-1a 64 of the logits row's f32 little-endian bytes. The run
//! and every other mode read no logits back. Two builds whose kernels give
//! the same bits print the same lines, so a bit-identical change's end to
//! end proof is one compare of the two lists (`grep '^logits_hash '`).
//!
//! `--ids FILE --logits-dump FILE` (a `qwen4exp` or an `inkling2` file) is
//! the quality instrument of a model file: every sequence of FILE (one a line, the
//! `--tokens` spelling; a blank line or one opening with `#` is skipped) runs
//! teacher-forced through a reset session, one step a position, each
//! position's logits row read back. The dump takes one `seq` line a sequence
//! (its ids as run) and one `pos` line a position: `pos <sequence> <position>
//! id=<argmax> lse=<the row's log-sum-exp> top=<id>:<logit>`, the 32 largest
//! (a tie by the smaller id). The row is the one after the id of that position,
//! so it predicts the next. `--extend-to N` goes on past a sequence's last id
//! with the session's own picks to N ids, past any end-of-generation id;
//! `--ids-out FILE` writes the sequences as run, so a second file scores the
//! same ids. `tools/logits-kld.py` reads two dumps: top-1 agreement and
//! KL(first ‖ second), by position bucket.
//!
//! The wall and rate lines are development-loop numbers: no lease, no
//! witness, this Mac whatever else it runs. The `prof` lines are too: the
//! profiled token runs one command buffer a group, waited, which the real
//! step's single buffer does not.
//!
//! `--mtp SIDECAR` opens the MTP draft layer of a Qwen3.5-family file beside the
//! session (`mlx-community/Qwen3.8-27B-MTP-4bit`: a folder holding the
//! sidecar's `config.json` and `model.safetensors`); the main file's open, its
//! counts and its decode are the run's without the flag, and the line
//! `mtp_open weight_bytes=… kv_bytes=… allocated_bytes=…` names what the
//! sidecar added. A sidecar of another model is refused by name before a run.
//! `--draft-step-times [N]` (default 32; needs `--mtp`) runs N draft steps
//! after the run, each its own command buffer at one position over the hidden
//! row of a settled step, and prints one `draft_step_times` line with the GPU
//! and wall medians of the steps after three warm-ups. `--mtp-hidden pre|post`
//! (default post) names whether the draft joins the row before the target's
//! output norm or after it; the time does not depend on it.
//!
//! `--mtp-check DIR/FAMILY` (with `--mtp`; no prompt) runs the draft step against the
//! reference dump `tools/mlx-logits.py mtp-dump … --out DIR` wrote (`DIR/FAMILY.txt` and
//! `.f32`): each reading of the hidden row (pre and post the target's output norm) with the
//! reference's own hidden rows injected, its logits held to the band derived in
//! `arch::qwen3moe::mtp_check`, the clause that tells the readings apart, and each reading's
//! agreement with the session's own next pick on the dump's ids. One `PASS`/`FAIL` line a
//! clause and `INFO` lines for the agreement; exit 1 when a clause failed.
//!
//! `--plan` reads the file's header and tensor table alone (no weight byte, no
//! device buffer) and prints, on stdout, what the open would find: the
//! description, the room the device and the host report beside the bytes the
//! open would make buffers of, every refusal the open's checks meet (not the
//! first alone) — the room rule's among them, a load whose bytes pass the
//! device's free bytes — and a last line, `plan: opens` (exit 0) or
//! `plan: refused, N items` (exit 3). A file whose data section is cut short
//! is read as a header alone. A folder or file the open refuses before the plan can check it is a
//! named error and exit 3; a header the plan cannot read is a named error and
//! exit 64; a repo it cannot fetch is a named error and exit 1. `--hf` fetches
//! what the cache lacks before the plan reads it. It takes no generation flag.
//!
//! A bad flag or a bad value is a named error and exit 2; a refusal of the
//! device, the session or the tokenizer, or a fault the device raised, is a
//! named error and exit 1 — never a partial result presented as success.
//! The body is macOS only; elsewhere it refuses and exits 78.
//!
//! A build with `--features encode-trace` also takes `--encode-trace FILE`:
//! the run after the open (the prompt's passes and the decode steps) writes
//! every dispatch, binding and commit/wait/event it asks of Metal to FILE
//! (`bloomery_metal::trace`), which `metal_scan --compare-trace` compares.

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    cli::run()
}

#[cfg(target_os = "macos")]
mod cli {
    use std::io::Write as _;
    #[cfg(feature = "encode-trace")]
    use std::path::PathBuf;
    use std::process::ExitCode;
    use std::time::{Duration, Instant};

    use bloomery_metal::agent::fit;
    use bloomery_metal::arch::qwen3moe::{
        check,
        count::{GroupKind, KINDS},
        generate::{Generated, greedy, greedy_lookup, greedy_mtp},
        mtp_check, plan,
        session::{
            CHECKPOINT_EVERY, DraftTimes, MarkCopies, Op, PassOut, PassSample, ProfileGroup,
            Session, StateOut, StepMode, VerifyTrace,
        },
    };
    use bloomery_metal::device::MetalDevice;
    use bloomery_metal::encode::EncodeCount;
    use bloomery_metal::kernels::{HiddenRow, PASS_ROWS};
    use bloomery_metal::model_arg;
    use bloomery_metal::session::prompt::Family;
    use hf::source::Source;
    use model_hf::ModelFile;
    use runtime::prompt::PrefillMode;
    use runtime::width::Mode as WidthMode;
    use runtime::{Out, Target, Verify, Want};

    /// The model file, as the CUDA generate CLIs name it.
    const MODEL_ENV: &str = "BLOOMERY_REF_MODEL";

    /// The model's path flags; `--hf` is the repo's.
    const PATH_FLAGS: &[&str] = &["-m"];

    /// The model the flags and `MODEL_ENV` name, or why there is none; the repo is fetched
    /// by the run, not here.
    fn model_source() -> Result<Source, String> {
        let env = match std::env::var(MODEL_ENV) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(format!("{MODEL_ENV}: {e}")),
        };
        model_arg::named(
            &value_flags()?,
            PATH_FLAGS,
            env.as_deref(),
            &format!("-m PATH or --hf REPO, or set {MODEL_ENV}"),
        )
    }

    /// The cache rows' default cap.
    const CTX_DEFAULT: usize = 4096;

    const USAGE: &str = "\
generate_metal [-m PATH | --hf REPO] (--prompt <text> | --tokens a,b,c) [-n N] [--ctx C] [--print-ids] [--ignore-eos] [--repeat N] [--profile [N]] [--profile-layers] [--step-times [N]] [--prefill batch|steps] [--pass-times U[,U…]] [--logits-hash [N]] [--draft lookup|mtp] [--mtp SIDECAR [--mtp-hidden pre|post] [--draft-step-times [N]]]
generate_metal [-m PATH | --hf REPO] --mtp SIDECAR --mtp-check DIR/FAMILY [--ctx C]
generate_metal [-m PATH | --hf REPO] --ids FILE --logits-dump FILE [--extend-to N] [--ids-out FILE] [--ctx C]
generate_metal [-m PATH | --hf REPO] --mmproj FILE --image FILE --prompt <text> [-n N] [--ctx C] [--print-ids] [--repeat N]
generate_metal [-m PATH | --hf REPO] --plan [--ctx C]
  the model is a GGUF file (its first shard) or a checkpoint folder, named by -m,
  by --hf (fetched into the cache) or by $BLOOMERY_REF_MODEL; defaults N 32, --ctx the smaller of 4096
  and the file's context_length, cut to the largest that fits the device's free bytes; --plan reads the header alone and prints
  every refusal the open would make, the bytes it would allocate and the
  room (exit 0 opens, 3 refused, 64 a header it cannot read); --print-ids prints the ids, not the text;
  --ignore-eos stops nothing at an end-of-generation id (the picks stay the device's argmax, unmasked);
  --repeat N runs the prompt N times on one open, each run with its own summary block;
  --draft lookup runs the loop over the lookup draft, two rows a verify, the same ids as
  the plain run and the accept counts and the verify's wall beside the step's printed,
  --draft mtp over the MTP draft layer (`--mtp SIDECAR`, or an unambiguous sibling sidecar);
  BLOOMERY_MTP_WIDTH=cost (unset) lets the width chooser verify a proposal only while its kept rows
  repay the verify's wall, =fixed verifies every proposal (it needs --draft);
  --profile [N] (default 32) steps N more tokens after the summary, each
  group's GPU time and bytes printed (with --draft, N two-row verifies
  after them, each group's, then each buffer's and the gaps between);
  --profile-layers adds a layer each;
  --step-times [N] (default 32) steps N more tokens in each mode, the step
  clock's phases a mode printed; --prefill steps feeds the prompt a step an
  id, batch (the default) in passes; --pass-times U[,U…] times the ops of one
  pass of the first U prompt ids, one command buffer at a time, beside the
  pass's own wall; --logits-hash [N] (default 32) runs the prompt again and
  N − 1 tokens host-fed, one logits_hash line a token (FNV-1a 64 of its logits);
  --mtp SIDECAR opens the MTP draft layer's folder beside the model, --draft-step-times [N]
  (default 32) times N draft steps over it, --mtp-hidden pre|post (default post) names the hidden
  row the draft joins; --mtp-check DIR/FAMILY runs the draft step against the reference dump of
  tools/mlx-logits.py mtp-dump (no prompt);
  --ids FILE --logits-dump FILE (a qwen4exp or inkling2 file): every sequence of FILE teacher-forced, one step a
  position, each position's argmax, log-sum-exp and top-32 (id, logit) written to the dump;
  --extend-to N goes on with the session's own picks to N ids; --ids-out FILE writes the ids as run;
  --mmproj FILE --image FILE (a qwen4exp file): the image's rows from the projector's tower in one user turn
  before the --prompt text, the turn rendered by the file's chat template with thinking off; each run
  prints its image line (grid, tokens, key, encoded or kept) beside the summary";

    /// The flags that take a value.
    const VALUE_FLAGS: &[&str] = &[
        "-m",
        "--hf",
        "--prompt",
        "--tokens",
        "-n",
        "--ctx",
        "--prefill",
        "--pass-times",
        "--repeat",
        "--draft",
        "--mtp",
        "--mtp-hidden",
        "--mtp-check",
        "--ids",
        "--logits-dump",
        "--extend-to",
        "--ids-out",
        "--mmproj",
        "--image",
        #[cfg(feature = "encode-trace")]
        "--encode-trace",
    ];
    /// The flags that stand alone.
    const BARE_FLAGS: [&str; 5] = [
        "--print-ids",
        "--ignore-eos",
        "--help",
        "--profile-layers",
        "--plan",
    ];
    /// The profile tokens' default count, and the step-times' per mode.
    const PROFILE_DEFAULT: usize = 32;

    /// What named the prompt: the text the tokenizer encodes, or the ids as
    /// given. The tokenizer's own failures are the run's, not the usage
    /// parse's, so it opens after the flags are read.
    enum Prompt {
        Text(String),
        Ids(Vec<u32>),
        /// `--ids FILE`: the teacher-forced sequences ([`Args::ids`]), not a prompt.
        Sequences,
    }

    /// The draft a run's loop proposes with: none, the lookup's or the MTP
    /// layer's.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Draft {
        None,
        Lookup,
        Mtp,
    }

    impl Draft {
        /// The draft `--draft`'s value names, or why it names none.
        fn from_name(s: &str) -> Result<Draft, String> {
            match s {
                "lookup" => Ok(Draft::Lookup),
                "mtp" => Ok(Draft::Mtp),
                _ => Err(format!("--draft {s}: lookup or mtp")),
            }
        }

        /// The name the run's summary prints.
        fn name(self) -> &'static str {
            match self {
                Draft::None => "none",
                Draft::Lookup => "lookup",
                Draft::Mtp => "mtp",
            }
        }
    }

    /// What `--profile` asked: how many tokens to step past the summary,
    /// and whether a layer's line prints beside each kind's.
    struct Profile {
        n: usize,
        layers: bool,
    }

    struct Args {
        prompt: Prompt,
        n: usize,
        ctx: Option<usize>,
        print_ids: bool,
        /// `--ignore-eos`: no stop at an end-of-generation id.
        ignore_eos: bool,
        /// `--repeat N`: the runs on one open, at least one.
        repeat: usize,
        profile: Option<Profile>,
        /// `--step-times [N]`: the step clock's tokens a mode.
        step_times: Option<usize>,
        /// `--logits-hash [N]`: the tokens whose logits are hashed.
        logits_hash: Option<usize>,
        prefill: PrefillMode,
        /// Whether `--prefill` was given: an unset default never asks a file
        /// the pass does not serve for passes.
        prefill_named: bool,
        /// `--draft lookup|mtp`: the loop proposes with that draft.
        draft: Draft,
        /// `BLOOMERY_MTP_WIDTH`: the width chooser's mode behind the draft;
        /// `Cost` unset, as the CUDA family's.
        width: WidthMode,
        /// `BLOOMERY_METAL_MX8`: the layout an Inkling 2 file's MXFP8 coda
        /// stacks load in; `None` unset (the quads).
        mx8: Option<&'static str>,
        /// `--mtp SIDECAR`: the MTP draft layer's folder, opened beside the model.
        mtp: Option<std::path::PathBuf>,
        /// `--mtp-hidden pre|post`: the hidden row the draft joins.
        mtp_hidden: HiddenRow,
        /// `--mtp-check DIR/FAMILY`: the reference dump the draft step is held to.
        mtp_check: Option<std::path::PathBuf>,
        /// `--draft-step-times [N]`: the draft steps timed past the run.
        draft_step_times: Option<usize>,
        /// `--pass-times U[,U…]`: the rows of each pass whose ops are timed
        /// alone.
        pass_times: Option<Vec<usize>>,
        /// `--ids FILE`: the teacher-forced sequences, one a line.
        ids: Option<std::path::PathBuf>,
        /// `--logits-dump FILE`: with `--ids`, each position's argmax,
        /// log-sum-exp and top-32 (id, logit).
        logits_dump: Option<std::path::PathBuf>,
        /// `--extend-to N`: with `--ids`, a sequence goes on with the
        /// session's own picks to N ids.
        extend_to: Option<usize>,
        /// `--ids-out FILE`: with `--ids`, the sequences as run.
        ids_out: Option<std::path::PathBuf>,
        /// `--mmproj FILE --image FILE`: the encoder file and the image a qwen4exp prompt
        /// carries.
        image: Option<(std::path::PathBuf, std::path::PathBuf)>,
        /// Whether `-n` stood on the command line (the ids run takes no count).
        n_asked: bool,
        /// `--encode-trace FILE`: where the run's encode trace is written.
        #[cfg(feature = "encode-trace")]
        encode_trace: Option<PathBuf>,
        model: Source,
    }

    /// Every value flag with its value, in order. The walk takes each value
    /// flag's next argument as its value, so a value is never read as a flag; a
    /// value flag without its value is refused by name.
    fn value_flags() -> Result<Vec<(String, String)>, String> {
        let mut args = std::env::args().skip(1);
        let mut out = Vec::new();
        while let Some(a) = args.next() {
            if !VALUE_FLAGS.contains(&a.as_str()) {
                continue;
            }
            let value = args.next().ok_or_else(|| format!("{a} needs a value"))?;
            out.push((a, value));
        }
        Ok(out)
    }

    /// Every value of flag `name`, in order.
    fn flags(name: &str) -> Result<Vec<String>, String> {
        Ok(value_flags()?
            .into_iter()
            .filter(|(flag, _)| flag == name)
            .map(|(_, value)| value)
            .collect())
    }

    /// The last value of flag `name`, if it was given.
    fn flag(name: &str) -> Result<Option<String>, String> {
        Ok(flags(name)?.pop())
    }

    /// Comma-separated ids, as the CUDA CLIs parse them.
    fn ids_of(s: &str) -> Result<Vec<u32>, String> {
        s.split(',')
            .map(|v| v.trim().parse::<u32>())
            .collect::<Result<_, _>>()
            .map_err(|e| format!("--tokens {s}: {e}"))
    }

    /// The flags that stand alone or take a count.
    const COUNT_FLAGS: [&str; 4] = [
        "--profile",
        "--step-times",
        "--logits-hash",
        "--draft-step-times",
    ];

    /// The flag words among the arguments, in order, each with the count it
    /// took. A value flag's value is skipped, never read as a flag; a count
    /// flag eats the next argument only when that one names a count.
    fn flag_words() -> Vec<(String, Option<usize>)> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut words = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if VALUE_FLAGS.contains(&a.as_str()) {
                i += 2;
                continue;
            }
            let count = COUNT_FLAGS
                .contains(&a.as_str())
                .then(|| args.get(i + 1).and_then(|v| v.parse::<usize>().ok()))
                .flatten();
            words.push((a.clone(), count));
            i += if count.is_some() { 2 } else { 1 };
        }
        words
    }

    /// A flag this CLI does not know, if one sits among the arguments.
    fn unknown_flag() -> Option<String> {
        flag_words()
            .into_iter()
            .map(|(a, _)| a)
            .find(|a| !COUNT_FLAGS.contains(&a.as_str()) && !BARE_FLAGS.contains(&a.as_str()))
    }

    /// Whether the bare flag `name` stands among the flag words.
    fn has_flag(name: &str) -> bool {
        flag_words().iter().any(|(a, _)| a == name)
    }

    /// The count flag `name`'s count, its default when it stands alone; the
    /// last one wins, as for every flag.
    fn count_flag(name: &str) -> Option<usize> {
        flag_words()
            .into_iter()
            .rfind(|(a, _)| a == name)
            .map(|(_, n)| n.unwrap_or(PROFILE_DEFAULT))
    }

    fn parse(width: Option<&str>) -> Result<Args, String> {
        if let Some(name) = unknown_flag() {
            return Err(format!("{name} is not a flag of this CLI"));
        }
        if has_flag("--help") {
            print!("{USAGE}");
            std::process::exit(0);
        }
        let text = flag("--prompt")?;
        let tokens = flag("--tokens")?;
        if text.is_some() && tokens.is_some() {
            return Err("give --prompt or --tokens, not both".into());
        }
        let mtp_check = flag("--mtp-check")?.map(std::path::PathBuf::from);
        let ids = flag("--ids")?.map(std::path::PathBuf::from);
        if ids.is_some() && (text.is_some() || tokens.is_some()) {
            return Err("give --ids or one of --prompt and --tokens, not both".into());
        }
        let logits_dump = flag("--logits-dump")?.map(std::path::PathBuf::from);
        let extend_to = match flag("--extend-to")? {
            None => None,
            Some(s) => {
                let n: usize = s.parse().map_err(|e| format!("--extend-to {s}: {e}"))?;
                if n == 0 {
                    return Err(
                        "--extend-to 0: a sequence of no ids; drop the flag to run the ids as given"
                            .into(),
                    );
                }
                Some(n)
            }
        };
        let ids_out = flag("--ids-out")?.map(std::path::PathBuf::from);
        let image = match (flag("--mmproj")?, flag("--image")?) {
            (Some(m), Some(i)) => Some((std::path::PathBuf::from(m), std::path::PathBuf::from(i))),
            (None, None) => None,
            _ => return Err("--mmproj and --image go together".into()),
        };
        if image.is_some() && (ids.is_some() || tokens.is_some()) {
            return Err("--image takes a --prompt text: the turn is rendered around it".into());
        }
        if ids.is_none() {
            for (on, name) in [
                (logits_dump.is_some(), "--logits-dump"),
                (extend_to.is_some(), "--extend-to"),
                (ids_out.is_some(), "--ids-out"),
            ] {
                if on {
                    return Err(format!(
                        "{name} needs --ids FILE, the teacher-forced sequences"
                    ));
                }
            }
        }
        let prompt = match (&text, &tokens, &ids) {
            (_, _, Some(_)) => Prompt::Sequences,
            (Some(t), _, _) => Prompt::Text(t.clone()),
            (_, Some(s), _) => Prompt::Ids(ids_of(s)?),
            // The check runs the dump's ids, not a prompt.
            _ if mtp_check.is_some() => Prompt::Ids(vec![0]),
            _ => return Err("give one of --prompt or --tokens".to_string()),
        };
        let n_flag = flag("-n")?;
        let n_asked = n_flag.is_some();
        let n_gen: usize = match n_flag {
            None => 32,
            Some(s) => s.parse().map_err(|e| format!("-n {s}: {e}"))?,
        };
        if n_gen == 0 {
            return Err(
                "-n 0: a generation of 0 tokens: token 0 comes out of the prompt call".into(),
            );
        }
        let ctx = ctx_flag()?;
        let print_ids = has_flag("--print-ids");
        let ignore_eos = has_flag("--ignore-eos");
        let repeat: usize = match flag("--repeat")? {
            None => 1,
            Some(s) => s.parse().map_err(|e| format!("--repeat {s}: {e}"))?,
        };
        if repeat == 0 {
            return Err("--repeat 0: no run at all; drop the flag to run once".into());
        }
        #[cfg(feature = "encode-trace")]
        let encode_trace = flag("--encode-trace")?.map(PathBuf::from);
        #[cfg(feature = "encode-trace")]
        if repeat > 1 && encode_trace.is_some() {
            return Err("--repeat beside --encode-trace: the trace holds one run".into());
        }
        // `--profile-layers` alone implies the profile.
        let profile_n = count_flag("--profile");
        let layers = has_flag("--profile-layers");
        let profile = match (profile_n, layers) {
            (Some(n), l) => {
                if n == 0 {
                    return Err(format!(
                        "--profile {n}: a profile of no tokens; drop the flag to run none"
                    ));
                }
                Some(Profile { n, layers: l })
            }
            (None, true) => Some(Profile {
                n: PROFILE_DEFAULT,
                layers: true,
            }),
            (None, false) => None,
        };
        let step_times = count_flag("--step-times");
        if step_times == Some(0) {
            return Err(
                "--step-times 0: a step-times run of no tokens; drop the flag to run none".into(),
            );
        }
        let logits_hash = count_flag("--logits-hash");
        if logits_hash == Some(0) {
            return Err(
                "--logits-hash 0: a hash list of no tokens; drop the flag to run none".into(),
            );
        }
        let pass_times = match flag("--pass-times")? {
            None => None,
            Some(s) => {
                let mut us = Vec::new();
                for v in s.split(',') {
                    let u: usize = v
                        .trim()
                        .parse()
                        .map_err(|e| format!("--pass-times {s}: {e}"))?;
                    if u <= PASS_ROWS {
                        return Err(format!(
                            "--pass-times {u}: a pass holds more than {PASS_ROWS} rows"
                        ));
                    }
                    us.push(u);
                }
                Some(us)
            }
        };
        let (prefill, prefill_named) = match flag("--prefill")? {
            None => (PrefillMode::Batch, false),
            Some(s) => (
                PrefillMode::from_name(&s)
                    .ok_or_else(|| format!("--prefill {s}: batch or steps"))?,
                true,
            ),
        };
        let draft = match flag("--draft")? {
            None => Draft::None,
            Some(s) => Draft::from_name(&s)?,
        };
        if let Some(w) = width
            && draft == Draft::None
        {
            return Err(format!(
                "{}={w}: it picks the width a drafted window verifies; give --draft lookup or mtp",
                bloomery_levers::MTP_WIDTH
            ));
        }
        let width = WidthMode::of(width)
            .map_err(|_| format!("{}: cost or fixed", bloomery_levers::MTP_WIDTH))?;
        let mtp = flag("--mtp")?.map(std::path::PathBuf::from);
        let mtp_hidden = match flag("--mtp-hidden")?.as_deref() {
            None | Some("post") => HiddenRow::Post,
            Some("pre") => HiddenRow::Pre,
            Some(s) => return Err(format!("--mtp-hidden {s}: pre or post")),
        };
        let draft_step_times = count_flag("--draft-step-times");
        if draft_step_times == Some(0) {
            return Err(
                "--draft-step-times 0: a draft timing of no steps; drop the flag to run none"
                    .into(),
            );
        }
        if mtp.is_none()
            && (draft_step_times.is_some()
                || flag("--mtp-hidden")?.is_some()
                || mtp_check.is_some())
        {
            return Err(
                "--draft-step-times, --mtp-hidden and --mtp-check need --mtp SIDECAR".into(),
            );
        }
        let model = model_source()?;
        Ok(Args {
            prompt,
            n: n_gen,
            ctx,
            print_ids,
            ignore_eos,
            repeat,
            profile,
            step_times,
            logits_hash,
            prefill,
            prefill_named,
            draft,
            width,
            mx8: None,
            mtp,
            mtp_hidden,
            mtp_check,
            draft_step_times,
            pass_times,
            ids,
            logits_dump,
            extend_to,
            ids_out,
            image,
            n_asked,
            #[cfg(feature = "encode-trace")]
            encode_trace,
            model,
        })
    }

    /// The `--ctx` value: absent, or a count of at least one row.
    fn ctx_flag() -> Result<Option<usize>, String> {
        match flag("--ctx")? {
            None => Ok(None),
            Some(s) => {
                let c: usize = s.parse().map_err(|e| format!("--ctx {s}: {e}"))?;
                if c == 0 {
                    return Err(format!("--ctx {s}: a cache of no rows"));
                }
                Ok(Some(c))
            }
        }
    }

    /// The generated text as it completes: the tokenizer's streaming
    /// decoder, flushed a piece.
    struct Stream<'a> {
        decoder: Option<tokenizer::Decoder<'a>>,
    }

    impl Stream<'_> {
        fn id(&mut self, id: u32) {
            let Some(d) = self.decoder.as_mut() else {
                return;
            };
            if let Some(piece) = d.push(id) {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }
        }

        fn finish(&mut self) {
            if let Some(rest) = self.decoder.as_mut().and_then(|d| d.finish()) {
                print!("{rest}");
            }
            let _ = std::io::stdout().flush();
        }
    }

    /// One accumulator of a kind's (or a kind and layer's) profiled groups.
    #[derive(Clone, Copy, Default)]
    struct Acc {
        groups: u64,
        /// The dispatches the groups held, for a family whose samples count
        /// them (zero otherwise, and the line then prints none).
        dispatches: u64,
        gpu_s: f64,
        bytes: u64,
    }

    /// The `prof` lines after a run's summary: `p.n` more tokens stepped,
    /// each group on a command buffer of its own, its GPU seconds and its
    /// bytes read, one line a kind and (under `p.layers`) a layer, then the
    /// total beside the run's own decode ms a token. The ids stop nothing
    /// here: the profile steps on, whatever the run stopped at, until the
    /// count or the cache's last row.
    fn profile_run(
        s: &mut Session,
        p: &Profile,
        mut id: u32,
        decode_ms: Option<f64>,
    ) -> Result<(), String> {
        let rows = s.ctx() - s.pos() as usize;
        if rows == 0 {
            return Err(format!(
                "prof: the cache holds no row past position {}; give --ctx more rows",
                s.pos()
            ));
        }
        let steps = p.n.min(rows);
        let layers = s.layer_count();
        // One accumulator a kind and layer (the head's and the embed's sit
        // at `layers`), filled in place: the first token sizes it, the rest
        // allocate nothing.
        let mut acc: Vec<Acc> = vec![Acc::default(); KINDS.len() * (layers + 1)];
        let mut samples: Vec<ProfileGroup> = Vec::new();
        let mut ids: Vec<Vec<u32>> = Vec::with_capacity(layers);
        for _ in 0..steps {
            let pos = s.pos();
            id = s
                .step_profile(id, &mut samples)
                .map_err(|e| e.to_string())?
                .id;
            let probe = s.probe().map_err(|e| e.to_string())?;
            ids.clear();
            for l in 0..layers {
                ids.push(probe.router_ids(l).map_err(|e| e.to_string())?);
            }
            for g in &samples {
                let none: &[u32] = &[];
                let routed = match g.kind {
                    GroupKind::GateUp | GroupKind::Down => &ids[g.layer.unwrap_or(0)],
                    _ => none,
                };
                let bytes = s
                    .group_bytes(g, pos, routed)
                    .map_err(|e| e.to_string())?
                    .total();
                let a = &mut acc[kind_index(g.kind) * (layers + 1) + g.layer.unwrap_or(layers)];
                a.groups += 1;
                a.gpu_s += g.gpu_s;
                a.bytes += bytes;
            }
        }
        eprintln!(
            "prof tokens={steps} at {}..={} (development-loop numbers: one command buffer a \
             group, waited; the real step's single buffer is not this)",
            s.pos() - steps as u32,
            s.pos() - 1
        );
        let total = print_acc("prof", &walk_kind_names(), &acc, layers, steps, p.layers);
        eprintln!(
            "prof total groups={:.2} gpu_ms={:.3} bytes={:.0} gbps={:.1} decode_ms={}",
            total.groups as f64 / steps as f64,
            total.gpu_s / steps as f64 * 1e3,
            total.bytes as f64 / steps as f64,
            if total.gpu_s > 0.0 {
                total.bytes as f64 / total.gpu_s / 1e9
            } else {
                0.0
            },
            decode_ms.map_or_else(|| "none".to_owned(), |ms| format!("{ms:.3}")),
        );
        Ok(())
    }

    /// The kinds' names of the walk this module times, in the token's walk order.
    fn walk_kind_names() -> Vec<&'static str> {
        KINDS.iter().map(|k| k.name()).collect()
    }

    /// The lines of an accumulated profile, `per` tokens (or verifies) deep:
    /// one `{tag} op=` line a kind and, under `with_layers`, a line a layer of
    /// the kind, the kinds (`kinds`, a family's names in the token's walk
    /// order; `acc` holds one row of `layers + 1` accumulators a kind). The
    /// total of the kinds, as the caller prints it.
    fn print_acc(
        tag: &str,
        kinds: &[&str],
        acc: &[Acc],
        layers: usize,
        per: usize,
        with_layers: bool,
    ) -> Acc {
        let kind_total = |ki: usize| -> Acc {
            let mut t = Acc::default();
            for l in 0..=layers {
                let a = &acc[ki * (layers + 1) + l];
                t.groups += a.groups;
                t.dispatches += a.dispatches;
                t.gpu_s += a.gpu_s;
                t.bytes += a.bytes;
            }
            t
        };
        let line = |op: &str, layer: Option<usize>, a: &Acc| {
            let n = per as f64;
            let at = layer.map_or_else(String::new, |l| format!(" layer={l}"));
            let dispatches = if a.dispatches > 0 {
                format!(" dispatches={:.2}", a.dispatches as f64 / n)
            } else {
                String::new()
            };
            eprintln!(
                "{tag} op={op}{at} groups={:.2}{dispatches} gpu_ms={:.3} bytes={:.0} gbps={:.1}",
                a.groups as f64 / n,
                a.gpu_s / n * 1e3,
                a.bytes as f64 / n,
                if a.gpu_s > 0.0 {
                    a.bytes as f64 / a.gpu_s / 1e9
                } else {
                    0.0
                },
            );
        };
        let mut total = Acc::default();
        for (ki, name) in kinds.iter().enumerate() {
            let t = kind_total(ki);
            if t.groups == 0 {
                continue;
            }
            line(name, None, &t);
            total.groups += t.groups;
            total.dispatches += t.dispatches;
            total.gpu_s += t.gpu_s;
            total.bytes += t.bytes;
            if with_layers {
                for l in 0..layers {
                    let a = &acc[ki * (layers + 1) + l];
                    if a.groups != 0 {
                        line(name, Some(l), a);
                    }
                }
            }
        }
        total
    }

    /// The rows of a profiled verify: the lookup draft's two.
    const VERIFY_PROFILE_ROWS: usize = 2;

    /// The `vprof` and `vtimes` lines after the step profile of a
    /// `--draft lookup` run: `p.n` verifies of two rows with every group on a
    /// command buffer of its own (the groups' GPU seconds and bytes, as the
    /// step's `prof` lines), then `p.n` verifies as the session runs them
    /// (one command buffer), the buffer stamped on the host and the GPU: the
    /// buffers, the host's waits, the GPU's gaps between buffers and the
    /// host's encode, with the wall split by what ran in it, and what the
    /// buffer encoded; one `vcompare` line sets the groups' sum beside the
    /// buffers' and the wall.
    /// Each verify keeps both rows, so the session stands two positions on
    /// each; the second row's id is the first's. A group's bytes are the step
    /// group's at the verify's first position: the weights once, so a group
    /// the verify runs a row at a time (a delta out projection the M-row
    /// head-normed entry does not serve) counts each launch's.
    fn profile_verify_run(s: &mut Session, p: &Profile, mut id: u32) -> Result<(), String> {
        let m = VERIFY_PROFILE_ROWS;
        let rows = s.ctx() - s.pos() as usize;
        let n = p.n.min(rows / (2 * m));
        if n == 0 {
            return Err(format!(
                "vprof: the cache holds {rows} rows past position {}, fewer than two sets of \
                 {m}-row verifies need; give --ctx more rows",
                s.pos()
            ));
        }
        let layers = s.layer_count();
        let first = s.pos();
        let mut acc: Vec<Acc> = vec![Acc::default(); KINDS.len() * (layers + 1)];
        let mut groups: Vec<ProfileGroup> = Vec::new();
        let mut picks = [0u32; VERIFY_PROFILE_ROWS];
        let mut ids: Vec<Vec<u32>> = Vec::with_capacity(layers);
        for _ in 0..n {
            let pos = s.pos();
            s.verify_profile(&[id; VERIFY_PROFILE_ROWS], &mut picks, &mut groups)
                .map_err(|e| e.to_string())?;
            Verify::commit(s, m).map_err(|e| e.to_string())?;
            let probe = s.probe().map_err(|e| e.to_string())?;
            ids.clear();
            for l in 0..layers {
                ids.push(probe.router_ids(l).map_err(|e| e.to_string())?);
            }
            for g in &groups {
                let none: &[u32] = &[];
                let routed = match g.kind {
                    GroupKind::GateUp | GroupKind::Down => &ids[g.layer.unwrap_or(0)],
                    _ => none,
                };
                let bytes = s
                    .group_bytes(g, pos, routed)
                    .map_err(|e| e.to_string())?
                    .total();
                let a = &mut acc[kind_index(g.kind) * (layers + 1) + g.layer.unwrap_or(layers)];
                a.groups += 1;
                a.gpu_s += g.gpu_s;
                a.bytes += bytes;
            }
            id = picks[m - 1];
        }
        let mid = s.pos();
        let mut trace = VerifyTrace::default();
        let mut encoded: Option<EncodeCount> = None;
        let (mut waits, mut sums) = (0u64, [0.0f64; 10]);
        let (mut gap_max, mut encode_max) = (f64::NEG_INFINITY, 0.0f64);
        for _ in 0..n {
            s.verify_traced(&[id; VERIFY_PROFILE_ROWS], &mut picks, &mut trace)
                .map_err(|e| e.to_string())?;
            Verify::commit(s, m).map_err(|e| e.to_string())?;
            let t = trace.summary().ok_or("a traced verify stamped no buffer")?;
            waits += trace.waits;
            for (sum, v) in sums.iter_mut().zip([
                t.wall,
                t.lead,
                t.gpu,
                t.gaps,
                t.tail,
                t.host_late as f64,
                t.host_late_s,
                t.encode,
                t.overlapped as f64,
                t.buffers as f64,
            ]) {
                *sum += v;
            }
            gap_max = gap_max.max(t.gap_max);
            encode_max = encode_max.max(t.encode_max);
            if encoded.is_some_and(|c| c != trace.count) {
                return Err("the traced verifies encoded different counts".into());
            }
            encoded = Some(trace.count);
            id = picks[m - 1];
        }
        let nf = n as f64;
        eprintln!(
            "vprof verifies={n} rows={m} at {first}..={} (development-loop numbers: one command \
             buffer a group, waited; the real verify's buffers are not this; bytes are the step \
             group's at the verify's first position, the weights once a launch)",
            mid - 1
        );
        let total = print_acc("vprof", &walk_kind_names(), &acc, layers, n, p.layers);
        let ops_s = total.gpu_s / nf;
        eprintln!(
            "vprof total groups={:.2} gpu_ms={:.3} bytes={:.0} gbps={:.1}",
            total.groups as f64 / nf,
            ops_s * 1e3,
            total.bytes as f64 / nf,
            if total.gpu_s > 0.0 {
                total.bytes as f64 / total.gpu_s / 1e9
            } else {
                0.0
            },
        );
        let [
            wall,
            lead,
            gpu,
            gaps,
            tail,
            late,
            late_s,
            encode,
            overlapped,
            buffers,
        ] = sums.map(|v| v / nf);
        eprintln!(
            "vtimes verifies={n} rows={m} at {mid}..={} (development-loop numbers: the verify as \
             the session runs it, one command buffer, waited once)",
            s.pos() - 1
        );
        eprintln!(
            "vtimes buffers={buffers:.0} host_waits={:.2} wall_ms={:.3} lead_ms={:.3} \
             gpu_ms={:.3} gaps_ms={:.3} tail_ms={:.3} (wall = lead + gpu + gaps + tail)",
            waits as f64 / nf,
            wall * 1e3,
            lead * 1e3,
            gpu * 1e3,
            gaps * 1e3,
            tail * 1e3
        );
        eprintln!(
            "vtimes gap_us_mean={:.1} gap_us_max={:.1} overlapped={overlapped:.2} \
             host_late={late:.2} host_late_ms={:.3} encode_us_mean={:.1} encode_us_max={:.1} \
             encode_ms={:.3}",
            gaps / (buffers - 1.0).max(1.0) * 1e6,
            gap_max * 1e6,
            late_s * 1e3,
            encode / buffers * 1e6,
            encode_max * 1e6,
            encode * 1e3
        );
        let c = encoded.ok_or("no traced verify ran")?;
        eprintln!(
            "vtimes encoded groups={} dispatches={} barriers={}",
            c.groups, c.dispatches, c.barriers
        );
        eprintln!(
            "vcompare ops_gpu_ms={:.3} buffers_gpu_ms={:.3} wall_ms={:.3} buffers_over_ops={:.3} \
             wall_over_ops={:.3}",
            ops_s * 1e3,
            gpu * 1e3,
            wall * 1e3,
            gpu / ops_s,
            wall / ops_s
        );
        Ok(())
    }

    /// `kind`'s place in [`KINDS`].
    fn kind_index(kind: GroupKind) -> usize {
        KINDS
            .iter()
            .position(|k| *k == kind)
            .unwrap_or_else(|| panic!("generate_metal: the kind {kind:?} sits in no kind table"))
    }

    /// Timed runs of each `--pass-times` measurement, after one warm run.
    const PASS_TIMES_RUNS: usize = 3;

    /// The pass over the first `u` ids of the prompt with every op on a
    /// command buffer of its own, waited before the next is committed: the
    /// op's GPU seconds are its own and never a queued buffer's overlap. One
    /// warm pass and `PASS_TIMES_RUNS` timed ones from position 0, each op's
    /// median; the sums per class print as lines, in milliseconds. Then the
    /// same pass as the prompt runs it, its host wall from the call to its
    /// return, the median of `PASS_TIMES_RUNS` after a warm one, beside the
    /// ops' sum: the gap is what the pass pays outside its ops' own GPU
    /// time. The session is reset before each pass and after the last.
    fn pass_times_run(s: &mut Session, prompt: &[u32], u: usize) -> Result<(), String> {
        if prompt.len() < u {
            return Err(format!(
                "--pass-times {u}: the prompt holds {} ids",
                prompt.len()
            ));
        }
        let ids = &prompt[..u];
        let mut runs: Vec<Vec<PassSample>> = Vec::new();
        for run in 0..=PASS_TIMES_RUNS {
            s.reset().map_err(|e| e.to_string())?;
            let mut samples = Vec::new();
            s.pass_profile(ids, PassOut::Last, &mut samples)
                .map_err(|e| e.to_string())?;
            if run > 0 {
                runs.push(samples);
            }
        }
        s.reset().map_err(|e| e.to_string())?;
        let n = runs[0].len();
        if runs.iter().any(|r| r.len() != n) {
            return Err("the timed passes ran different op counts".into());
        }
        let mut classes: Vec<(&str, f64)> = [
            "gemm",
            "route",
            "experts",
            "delta",
            "conv",
            "attention",
            "embed_head",
        ]
        .into_iter()
        .map(|c| (c, 0.0))
        .collect();
        let mut total = 0.0;
        for i in 0..n {
            let mut t: Vec<f64> = runs.iter().map(|r| r[i].gpu_s).collect();
            let med = median(&mut t);
            let class = match runs[0][i].op {
                Op::AttnIn(_)
                | Op::AttnOut(_)
                | Op::DeltaIn(_)
                | Op::DeltaOut(_)
                | Op::ConvIn(_)
                | Op::ConvOut(_) => "gemm",
                Op::Route(_) => "route",
                Op::Experts(_) => "experts",
                Op::DeltaCore(_) => "delta",
                Op::ConvCore(_) => "conv",
                Op::AttnCore(_) => "attention",
                Op::Embed | Op::Head => "embed_head",
            };
            if let Some(c) = classes.iter_mut().find(|c| c.0 == class) {
                c.1 += med;
            }
            total += med;
        }
        eprintln!(
            "pass_times rows={u} ops={n} runs={PASS_TIMES_RUNS} (median per op, one buffer at a time)"
        );
        for (c, t) in &classes {
            eprintln!(
                "pass_times class={c} ms={:.2} share={:.1}%",
                t * 1e3,
                t / total * 100.0
            );
        }
        eprintln!(
            "pass_times total_ms={:.2} rows_per_s={:.0}",
            total * 1e3,
            u as f64 / total
        );
        let mut walls = Vec::new();
        for run in 0..=PASS_TIMES_RUNS {
            s.reset().map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            s.pass(ids, PassOut::Last, StateOut::default())
                .map_err(|e| e.to_string())?;
            if run > 0 {
                walls.push(t0.elapsed().as_secs_f64());
            }
        }
        s.reset().map_err(|e| e.to_string())?;
        let wall = median(&mut walls);
        eprintln!(
            "pass_wall rows={u} wall_ms={:.2} ops_gpu_ms={:.2} gap_ms={:.2} gap_per_op_us={:.1}",
            wall * 1e3,
            total * 1e3,
            (wall - total) * 1e3,
            (wall - total) / n as f64 * 1e6
        );
        Ok(())
    }

    /// The median of `v`, which holds at least one value.
    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// The fixed work around a pass, warm, over any family's session: one
    /// checkpoint's wall after a pass of the first `u` ids, and the whole
    /// prompt's call from position 0 (`Target::prompt`: its passes and its
    /// checkpoints), each the median of `PASS_TIMES_RUNS` after a warm one.
    /// `checkpoint_bytes` is what one checkpoint of the session copies. The
    /// session is reset before each and after the last.
    fn call_times_run<T>(
        s: &mut T,
        prompt: &[u32],
        u: usize,
        checkpoint_bytes: u64,
    ) -> Result<(), String>
    where
        T: Target + Family<Error = <T as Target>::Error>,
    {
        let text = |e: <T as Target>::Error| e.to_string();
        let (mut takes, mut calls) = (Vec::new(), Vec::new());
        for run in 0..=PASS_TIMES_RUNS {
            s.reset().map_err(text)?;
            Family::pass(s, &prompt[..u], PassOut::Last, StateOut::default()).map_err(text)?;
            let t0 = Instant::now();
            Family::checkpoint(s).map_err(text)?;
            let take = t0.elapsed().as_secs_f64();
            s.reset().map_err(text)?;
            let t0 = Instant::now();
            Target::prompt(s, prompt, Want::Argmax).map_err(text)?;
            let call = t0.elapsed().as_secs_f64();
            if run > 0 {
                takes.push(take);
                calls.push(call);
            }
        }
        s.reset().map_err(text)?;
        eprintln!(
            "call_times rows={u} checkpoint_ms={:.2} checkpoint_bytes={checkpoint_bytes} prompt_ids={} prompt_warm_ms={:.2}",
            median(&mut takes) * 1e3,
            prompt.len(),
            median(&mut calls) * 1e3
        );
        Ok(())
    }

    /// One plain run's summary block, the generic path's line names: the
    /// prompt's wall and rate, the decode's tokens, passes, wall and rate, why
    /// the run stopped, and the first pass's wall beside the mean of the rest.
    /// `run` is the run's place when `--repeat` asked for several, and opens
    /// the block. Every family's run prints these ([`print_run`] adds what a
    /// drafted or an ignoring run carries).
    fn print_plain_run(out: &Generated, prompt_ids: usize, run: Option<usize>) {
        let prompt_s = out.prompt_wall.as_secs_f64();
        let decode_s = out.decode_wall.as_secs_f64();
        if let Some(run) = run {
            eprintln!("run={run}");
        }
        eprintln!("prompt_s={prompt_s:.3}");
        eprintln!("prompt_tok_s={:.1}", prompt_ids as f64 / prompt_s);
        eprintln!("decode_tokens={}", out.tokens());
        eprintln!("decode_passes={}", out.passes);
        eprintln!("decode_s={decode_s:.3}");
        if out.tokens() > 1 && decode_s > 0.0 {
            eprintln!(
                "decode_tok_s={:.1}",
                out.tokens().saturating_sub(1) as f64 / decode_s
            );
        } else {
            eprintln!("decode_tok_s=none");
        }
        eprintln!("stop={}", out.stop.name());
        if let Some((first, rest)) = out.pass_walls.split_first() {
            eprintln!("decode_first_ms={:.2}", first.as_secs_f64() * 1e3);
            if !rest.is_empty() {
                let mean = rest.iter().map(Duration::as_secs_f64).sum::<f64>() / rest.len() as f64;
                eprintln!("decode_rest_ms={:.2}", mean * 1e3);
            }
        }
    }

    /// The ids each position's line of `--logits-dump` carries.
    const TOP: usize = 32;

    /// A session the teacher-forced dump (`--ids FILE --logits-dump FILE`)
    /// steps: what the families that take it share. Each feeds its ids a
    /// step each and reads the position's logits row back.
    trait Forced {
        /// The architecture the family's files name.
        const ARCH: &'static str;
        /// Empty caches at position 0.
        fn reset(&mut self) -> Result<(), String>;
        /// One step of `id` at the next position: its pick.
        fn step(&mut self, id: u32) -> Result<u32, String>;
        /// The last step's logits row over the cut.
        fn logits_row(&mut self) -> Result<&[f32], String>;
        /// The vocabulary rows the head picks over.
        fn vocab_cut(&self) -> usize;
    }

    /// A session a family's run opened: the device, the session, its cache
    /// rows and the open's wall.
    struct Opened<S> {
        device: MetalDevice,
        session: S,
        ctx: usize,
        open_s: f64,
    }

    /// `--ids FILE --logits-dump FILE`: every sequence of the file teacher-forced through a reset
    /// session (`open`'s), one step a position, each position's row read back and its line
    /// written. `--extend-to` goes on past a sequence's last id with the session's own picks;
    /// `--ids-out` writes the sequences as run. A generation flag beside `--ids` names what
    /// this run does not do, and is refused.
    fn ids_run<S: Forced>(
        a: &Args,
        path: &std::path::Path,
        file: ModelFile,
        open: impl FnOnce(&ModelFile) -> Result<Opened<S>, String>,
    ) -> Result<(), String> {
        let ids_path = a.ids.as_deref().ok_or("--ids FILE names the sequences")?;
        let dump_path = a
            .logits_dump
            .as_deref()
            .ok_or("--ids needs --logits-dump FILE: each position's pick and top-32 go there")?;
        if let Some(flag) = ids_refused(a) {
            return Err(format!(
                "an --ids run feeds the file's ids a step each and reads logits back: it takes no {flag}"
            ));
        }
        let mut sequences = read_ids(ids_path)?;
        let Opened {
            device: _device,
            mut session,
            ctx,
            open_s,
        } = open(&file)?;
        drop(file);
        check_sequences(a, ids_path, &sequences, session.vocab_cut(), ctx)?;
        let dump_at = |e: std::io::Error| format!("--logits-dump {}: {e}", dump_path.display());
        let mut dump = std::io::BufWriter::new(std::fs::File::create(dump_path).map_err(dump_at)?);
        writeln!(
            dump,
            "# logits-dump 1 arch={} model={} vocab={} top={TOP} sequences={} extend_to={:?} ctx={ctx}",
            S::ARCH,
            path.display(),
            session.vocab_cut(),
            sequences.len(),
            a.extend_to
        )
        .map_err(dump_at)?;
        let t0 = Instant::now();
        let (mut positions, mut extended) = (0usize, 0usize);
        for (k, ids) in sequences.iter_mut().enumerate() {
            let given = ids.len();
            let last = run_to(a, given);
            let t1 = Instant::now();
            let lines = dump_sequence(k, ids, last, &mut session)?;
            writeln!(
                dump,
                "seq {k} n={} given={given} ids={}",
                ids.len(),
                id_list(ids)
            )
            .map_err(dump_at)?;
            dump.write_all(lines.as_bytes()).map_err(dump_at)?;
            positions += last;
            extended += usize::from(ids.len() > given);
            eprintln!(
                "ids_seq k={k} n={} given={given} steps_s={:.3}",
                ids.len(),
                t1.elapsed().as_secs_f64()
            );
        }
        dump.flush().map_err(dump_at)?;
        if let Some(out) = &a.ids_out {
            write_ids_out(out, &sequences)?;
        }
        eprintln!("# development-loop numbers: no lease, no witness");
        eprintln!("model={}", path.display());
        eprintln!("ctx={ctx}");
        eprintln!("open_s={open_s:.3}");
        eprintln!(
            "logits_dump sequences={} positions={} extended_sequences={} top={TOP} dump_s={:.3} file={}",
            sequences.len(),
            positions,
            extended,
            t0.elapsed().as_secs_f64(),
            dump_path.display()
        );
        Ok(())
    }

    /// The generation flag beside `--ids` that the run does not take, if one stands.
    fn ids_refused(a: &Args) -> Option<&'static str> {
        [
            (a.draft != Draft::None, "--draft"),
            (a.mtp.is_some(), "--mtp"),
            (a.mtp_check.is_some(), "--mtp-check"),
            (a.pass_times.is_some(), "--pass-times"),
            (a.profile.is_some(), "--profile"),
            (a.step_times.is_some(), "--step-times"),
            (a.prefill != PrefillMode::Batch, "--prefill"),
            (a.logits_hash.is_some(), "--logits-hash"),
            (a.draft_step_times.is_some(), "--draft-step-times"),
            (a.repeat > 1, "--repeat"),
            (a.print_ids, "--print-ids"),
            (a.ignore_eos, "--ignore-eos"),
            (a.n_asked, "-n"),
        ]
        .into_iter()
        .find_map(|(on, flag)| on.then_some(flag))
    }

    /// The ids a sequence of `given` runs: as given, or `--extend-to`'s count where that is more.
    fn run_to(a: &Args, given: usize) -> usize {
        a.extend_to.map_or(given, |n| n.max(given))
    }

    /// Before the first step: every sequence as it will run fits the cache, and each of its ids is the
    /// vocabulary's.
    fn check_sequences(
        a: &Args,
        ids_path: &std::path::Path,
        sequences: &[Vec<u32>],
        vocab: usize,
        ctx: usize,
    ) -> Result<(), String> {
        for (k, ids) in sequences.iter().enumerate() {
            if run_to(a, ids.len()) > ctx {
                return Err(format!(
                    "--ids {} sequence {k}: {} ids pass the cache's {ctx} rows",
                    ids_path.display(),
                    run_to(a, ids.len())
                ));
            }
            if let Some(&id) = ids.iter().find(|&&id| id as usize >= vocab) {
                return Err(format!(
                    "--ids {} sequence {k}: id {id} is outside the vocabulary's {vocab} ids",
                    ids_path.display()
                ));
            }
        }
        Ok(())
    }

    /// One sequence's `pos` lines: `last` steps from a reset session, `ids` fed a step each and, past the ids the
    /// file gave, grown by the session's own picks.
    fn dump_sequence<S: Forced>(
        k: usize,
        ids: &mut Vec<u32>,
        last: usize,
        session: &mut S,
    ) -> Result<String, String> {
        session.reset()?;
        let mut lines = String::new();
        for p in 0..last {
            let pick = session.step(ids[p])?;
            let row = session.logits_row()?;
            let (lse, top) = top_of(row);
            if top[0].0 != pick {
                return Err(format!(
                    "sequence {k} position {p}: the session's pick {pick} is not the row's largest, id {} (logit {})",
                    top[0].0, top[0].1
                ));
            }
            lines.push_str(&pos_line(k, p, pick, lse, &top));
            lines.push('\n');
            if p + 1 < last && p + 1 == ids.len() {
                // the extension: the session's own pick is the next id
                ids.push(pick);
            }
        }
        Ok(lines)
    }

    /// `--ids-out`: the sequences as run, one a line in the `--tokens` spelling.
    fn write_ids_out(path: &std::path::Path, sequences: &[Vec<u32>]) -> Result<(), String> {
        let lists = sequences.iter().map(|ids| id_list(ids)).collect::<Vec<_>>();
        let text = format!("{}\n", lists.join("\n"));
        std::fs::write(path, text).map_err(|e| format!("--ids-out {}: {e}", path.display()))
    }

    /// The sequences of the ids file: one a line in the `--tokens` spelling (ids separated by commas or blanks); a
    /// blank line or one opening with `#` carries none. A word that is not an id is refused by its line and itself.
    fn read_ids(path: &std::path::Path) -> Result<Vec<Vec<u32>>, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("--ids {}: {e}", path.display()))?;
        let mut out = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let ids = ids_of_line(line)
                .map_err(|e| format!("--ids {} line {}: {e}", path.display(), i + 1))?;
            if !ids.is_empty() {
                out.push(ids);
            }
        }
        if out.is_empty() {
            return Err(format!("--ids {}: no sequence in the file", path.display()));
        }
        Ok(out)
    }

    /// One line's ids; a blank line or one opening with `#` is none.
    fn ids_of_line(line: &str) -> Result<Vec<u32>, String> {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            return Ok(Vec::new());
        }
        line.split([',', ' ', '\t'])
            .filter(|w| !w.is_empty())
            .map(|w| {
                w.parse::<u32>()
                    .map_err(|e| format!("{w:?} is not an id: {e}"))
            })
            .collect()
    }

    /// The ids in the `--tokens` spelling, a comma between them.
    fn id_list(ids: &[u32]) -> String {
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    }

    /// The row's log-sum-exp and its [`TOP`] largest (id, logit), a tie by the smaller id; a row shorter than that
    /// gives all of it.
    #[must_use]
    fn top_of(row: &[f32]) -> (f32, Vec<(u32, f32)>) {
        let Some(&first) = row.first() else {
            return (f32::NEG_INFINITY, Vec::new());
        };
        let max = row.iter().copied().fold(first, f32::max);
        let sum: f64 = row.iter().map(|&x| f64::from(x - max).exp()).sum();
        let mut pairs: Vec<(f32, u32)> = row
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, i as u32))
            .collect();
        let at = TOP.min(pairs.len());
        pairs.select_nth_unstable_by(at - 1, |x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        pairs[..at].sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        (
            max + (sum as f32).ln(),
            pairs[..at].iter().map(|&(l, i)| (i, l)).collect(),
        )
    }

    /// One position's `pos` line of the dump.
    #[must_use]
    fn pos_line(k: usize, p: usize, pick: u32, lse: f32, top: &[(u32, f32)]) -> String {
        let mut s = format!("pos {k} {p} id={pick} lse={lse} top=");
        for (i, &(id, l)) in top.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&format!("{id}:{l}"));
        }
        s
    }

    #[cfg(test)]
    mod dump_tests {
        use super::{TOP, ids_of_line, pos_line, top_of};

        #[test]
        fn a_line_is_ids_in_the_tokens_spelling_or_no_sequence() {
            assert_eq!(
                ids_of_line("1,2, 3").unwrap(),
                [1, 2, 3],
                "commas and blanks separate ids"
            );
            assert!(
                ids_of_line("  ").unwrap().is_empty()
                    && ids_of_line("# a comment").unwrap().is_empty(),
                "a blank line and one opening with # carry no sequence"
            );
            let e = ids_of_line("1 x,2").unwrap_err();
            assert!(e.contains("\"x\" is not an id"), "{e}");
        }

        /// The top is the row's largest first, a tie by the smaller id, beside the row's log-sum-exp.
        /// Mutant (red at the tie): the id comparison dropped or reversed.
        #[test]
        fn the_top_is_the_largest_first_and_a_tie_by_the_smaller_id() {
            let (lse, top) = top_of(&[0.5, 2.0, 2.0, -1.0, 2.0]);
            assert_eq!(
                top.iter().map(|t| t.0).collect::<Vec<_>>(),
                [1, 2, 4, 0, 3],
                "three equal logits by id, then the rest"
            );
            let want = (0.5f64.exp() + 3.0 * 2.0f64.exp() + (-1.0f64).exp()).ln();
            assert!(
                (f64::from(lse) - want).abs() < 1e-5,
                "the log-sum-exp over the whole row: {lse} against {want}"
            );
            let (lse, top) = top_of(&[]);
            assert!(
                top.is_empty() && lse == f32::NEG_INFINITY,
                "no row gives no ids"
            );
            let (_, top) = top_of(&[3.0; TOP + 5]);
            assert_eq!(
                top.len(),
                TOP,
                "the TOP ids of a longer row, each 3.0: by id"
            );
        }

        #[test]
        fn a_position_line_names_its_sequence_position_pick_and_top() {
            let s = pos_line(3, 7, 11, 1.5, &[(11, 1.5), (4, 0.25)]);
            assert_eq!(s, "pos 3 7 id=11 lse=1.5 top=11:1.5 4:0.25");
        }
    }

    /// `--mtp-check`: the dump at `stem` (`DIR/FAMILY`) read, the draft step held
    /// to it, one line a clause; an error when a clause failed.
    fn mtp_check_run(s: &mut Session, stem: &std::path::Path) -> Result<(), String> {
        let family = stem
            .file_name()
            .and_then(|f| f.to_str())
            .ok_or_else(|| format!("--mtp-check {}: no family name", stem.display()))?;
        let dir = stem.parent().unwrap_or_else(|| std::path::Path::new("."));
        let dump = mtp_check::read(dir, family)?;
        if dump.ids.len() > s.ctx() {
            return Err(format!(
                "--mtp-check: the dump holds {} ids and the cache {} rows; give --ctx more rows",
                dump.ids.len(),
                s.ctx()
            ));
        }
        let checked = mtp_check::check(s, &dump)?;
        for line in &checked.lines {
            eprintln!("{line}");
        }
        if checked.ok {
            Ok(())
        } else {
            Err("mtp_check: a clause failed".into())
        }
    }

    /// The `draft_step_times` line: `n` draft steps past the run, each its own
    /// command buffer and wait at the position of one settled host-fed step over
    /// that step's hidden row, three warm-up steps first. Development-loop
    /// numbers, like the summary's: the GPU time is the buffer's own stamps, the
    /// wall the host's from encode to the settled wait.
    fn draft_step_times_run(
        s: &mut Session,
        n: usize,
        id: u32,
        hidden: HiddenRow,
    ) -> Result<(), String> {
        const WARM: usize = 3;
        // A settled host-fed step leaves the residual the draft joins.
        s.step(id, StepMode::HostFed).map_err(|e| e.to_string())?;
        s.tap_mtp_hidden().map_err(|e| e.to_string())?;
        let pos = s.pos() - 1;
        let t = s
            .draft_step_times(id, pos, hidden, WARM + n)
            .map_err(|e| e.to_string())?;
        let (gpu, wall) = (&t.gpu_ms[WARM..], &t.wall_ms[WARM..]);
        let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        eprintln!(
            "draft_step_times hidden={} pos={pos} steps={n} gpu_ms_median={:.3} gpu_ms_min={:.3} \
             wall_ms_median={:.3} wall_ms_min={:.3} (development-loop numbers: no lease, no \
             witness)",
            if hidden == HiddenRow::Post {
                "post"
            } else {
                "pre"
            },
            DraftTimes::median(gpu),
            min(gpu),
            DraftTimes::median(wall),
            min(wall),
        );
        Ok(())
    }

    /// The `step_times` lines: `n` tokens in each mode past the run —
    /// host-fed and chain greedy, ahead on one id throughout, so every token
    /// ahead is kept — the step clock's phases averaged a mode and printed
    /// as one line, then the count. The lines are development-loop numbers,
    /// like the summary's: the three runs sit at three depths, a mode's
    /// attention reading a few keys more than the mode before it.
    fn step_times_run(s: &mut Session, n: usize, id: u32) -> Result<(), String> {
        let rows = s.ctx() - s.pos() as usize;
        let per = n.min(rows / 3);
        if per == 0 {
            return Err(format!(
                "step_times: {rows} rows past position {} hold no token of each of the three \
                 modes; give --ctx more rows",
                s.pos()
            ));
        }
        s.start_step_clock();
        let mut pick = id;
        for _ in 0..per {
            pick = s
                .step(pick, StepMode::HostFed)
                .map_err(|e| e.to_string())?
                .id;
        }
        for _ in 0..per {
            pick = s.step(pick, StepMode::Chain).map_err(|e| e.to_string())?.id;
        }
        for _ in 0..per {
            s.step(id, StepMode::Ahead { next: Some(id) })
                .map_err(|e| e.to_string())?;
        }
        let clock = s.step_clock().ok_or("the step clock did not run")?;
        for mode in [
            StepMode::HostFed,
            StepMode::Chain,
            StepMode::Ahead { next: None },
        ] {
            let name = match mode {
                StepMode::HostFed => "host",
                StepMode::Chain => "chain",
                StepMode::Ahead { .. } => "ahead",
            };
            let p = clock.phase(mode);
            eprintln!(
                "step_times mode={name} steps={} encode_us={:.1} start_us={:.1} gpu_us={:.1} \
                 wake_us={:.1}",
                p.steps, p.encode_us, p.start_us, p.gpu_us, p.wake_us,
            );
        }
        eprintln!(
            "step_times {per} tokens each of host, chain and ahead (development-loop numbers: \
             no lease, no witness)"
        );
        Ok(())
    }

    pub(super) fn run() -> ExitCode {
        // `BLOOMERY_MTP_WIDTH` and `BLOOMERY_METAL_MX8` are the lever rows this
        // CLI acts on; startup refuses a retired name that is set, and a bare
        // `--levers` prints the table.
        let levers = match bloomery_levers::at_main_with_flags(
            &[bloomery_levers::MTP_WIDTH, bloomery_levers::METAL_MX8],
            has_flag,
        ) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("generate_metal: {e}");
                return ExitCode::from(1);
            }
        };
        if has_flag("--plan") {
            return plan_run();
        }
        let a = match parse(levers.mtp_width()) {
            Ok(a) => Args {
                mx8: levers.metal_mx8(),
                ..a
            },
            Err(e) => {
                eprintln!("generate_metal: {e}");
                return ExitCode::from(2);
            }
        };
        match generate(&a) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("generate_metal: {e}");
                ExitCode::from(1)
            }
        }
    }

    /// `--plan`: the header's plan on stdout, the code it ends with. It takes
    /// `--ctx`, the model's flags and no other flag but `--help`, which
    /// `parse` answers first in a generation run: a flag that would do
    /// nothing here is refused by name.
    fn plan_run() -> ExitCode {
        if let Some(name) = unknown_flag() {
            eprintln!("generate_metal: {name} is not a flag of this CLI");
            return ExitCode::from(2);
        }
        if has_flag("--help") {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        let other = std::env::args().skip(1).find(|a| {
            (VALUE_FLAGS.contains(&a.as_str()) && !["--ctx", "-m", "--hf"].contains(&a.as_str()))
                || (BARE_FLAGS.contains(&a.as_str()) && a != "--plan")
                || COUNT_FLAGS.contains(&a.as_str())
        });
        if let Some(name) = other {
            eprintln!("generate_metal: --plan reads the header alone; {name} is a generation flag");
            return ExitCode::from(2);
        }
        let ctx = match ctx_flag() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("generate_metal: {e}");
                return ExitCode::from(2);
            }
        };
        let source = match model_source() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("generate_metal: {e}");
                return ExitCode::from(2);
            }
        };
        let model = match model_arg::resolve(&source) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("generate_metal: --plan: {e}");
                return ExitCode::from(1);
            }
        };
        match plan_of(&model.path, ctx) {
            Ok(printed) => {
                for line in &printed.lines {
                    println!("{line}");
                }
                ExitCode::from(printed.code)
            }
            Err(e) => {
                eprintln!("generate_metal: --plan: {e}");
                ExitCode::from(e.code())
            }
        }
    }

    fn plan_of(
        model: &std::path::Path,
        ctx: Option<usize>,
    ) -> Result<plan::Printed, plan::OpenError> {
        let header = plan::open_plan_header(model)?;
        if ink2::is_arch(header.split().architecture()) {
            return bloomery_metal::arch::inkling2::plan::plan_of(model, &header, ctx, CTX_DEFAULT)
                .map_err(plan::OpenError::Unreadable);
        }
        if header.split().architecture() == Some(qwen4::ARCH) {
            return bloomery_metal::arch::qwen4exp::plan::plan_of(model, &header, ctx, CTX_DEFAULT)
                .map_err(plan::OpenError::Unreadable);
        }
        // The census is read once: the cut of an unasked count, the room item and the device
        // line the plan prints all hold to the one figure.
        let device = plan::device_room();
        let free = match &device {
            Ok(d) => Ok(d.free),
            Err(e) => Err(e.clone()),
        };
        let (ctx, unasked) = match ctx {
            Some(c) => (c, None),
            None => {
                let u = plan::unasked_ctx_at(
                    header.split(),
                    CTX_DEFAULT,
                    model,
                    free.as_ref().ok().copied(),
                )
                .map_err(plan::OpenError::Unreadable)?;
                (u.ctx, Some(u))
            }
        };
        let outcome = check::check_room(header.split(), ctx, free);
        let mut printed = plan::render(
            model,
            header.data,
            ctx,
            &outcome,
            &device,
            &plan::HostMemory::probe(),
        );
        printed.note_cut(unasked);
        Ok(printed)
    }

    /// A repeated run's ids against the first run's, which a greedy run of the
    /// same prompt from a reset session reproduces: a difference is named by
    /// its run and its first index.
    fn same_ids(first: &[u32], got: &[u32], run: usize) -> Result<(), String> {
        if first == got {
            return Ok(());
        }
        let at = first
            .iter()
            .zip(got)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| first.len().min(got.len()));
        let show = |ids: &[u32]| {
            ids.get(at)
                .map_or_else(|| String::from("none"), u32::to_string)
        };
        Err(format!(
            "--repeat: run {run}'s ids differ from run 1's at index {at} (id {} against {}; {} ids against {})",
            show(got),
            show(first),
            got.len(),
            first.len()
        ))
    }

    /// The summary lines of one run: the prompt's and the decode's walls and
    /// rates, why the run stopped and the residency's request count. `run` is
    /// the run's place when `--repeat` asked for several, and opens the block.
    fn print_run(
        out: &Generated,
        prompt_ids: usize,
        run: Option<usize>,
        ignore_eos: bool,
        draft: Draft,
        session: &Session,
    ) {
        let prompt_s = out.prompt_wall.as_secs_f64();
        let decode_s = out.decode_wall.as_secs_f64();
        if let Some(run) = run {
            eprintln!("run={run}");
        }
        eprintln!("prompt_s={prompt_s:.3}");
        eprintln!("prompt_tok_s={:.1}", prompt_ids as f64 / prompt_s);
        eprintln!("decode_tokens={}", out.tokens());
        eprintln!("decode_passes={}", out.passes);
        eprintln!("decode_s={decode_s:.3}");
        if out.passes == 0 {
            eprintln!("decode_tok_s=none");
        } else {
            // The tokens the loop produced, which a pass of the draft may keep
            // two of; a plain pass keeps one, so the two counts are equal there.
            eprintln!(
                "decode_tok_s={:.1}",
                out.tokens().saturating_sub(1) as f64 / decode_s
            );
        }
        if ignore_eos {
            eprintln!("ignore_eos=true");
        }
        eprintln!("stop={}", out.stop.name());
        if let Some((first, rest)) = out.pass_walls.split_first() {
            eprintln!("decode_first_ms={:.2}", first.as_secs_f64() * 1e3);
            if !rest.is_empty() {
                let mean = rest.iter().map(Duration::as_secs_f64).sum::<f64>() / rest.len() as f64;
                eprintln!("decode_rest_ms={:.2}", mean * 1e3);
            }
        }
        if draft != Draft::None {
            print_draft(out, session, draft);
        }
        eprintln!("residency_requests={}", session.residency().requests);
    }

    /// The `draft_*` lines of a `--draft` run: what its passes were
    /// ([`Generated::tally`]), the verify's mean wall beside the step's and
    /// the width chooser's account ([`Generated::width`]).
    fn print_draft(out: &Generated, session: &Session, draft: Draft) {
        print_draft_stats(out, draft);
        eprintln!("discarded_ahead={}", session.stats().discarded);
    }

    fn print_draft_stats(out: &Generated, draft: Draft) {
        let t = out.tally();
        let ms = |d: Option<Duration>| {
            d.map_or_else(
                || "none".to_string(),
                |d| format!("{:.2}", d.as_secs_f64() * 1e3),
            )
        };
        eprintln!("draft={}", draft.name());
        if let Some(w) = &out.width {
            eprintln!("draft_width={}", w.mode.word());
        }
        eprintln!("draft_proposals={}", t.proposals);
        eprintln!("draft_accepted={}", t.accepted);
        if t.proposals == 0 {
            eprintln!("draft_accept_rate=none");
        } else {
            eprintln!(
                "draft_accept_rate={:.3}",
                t.accepted as f64 / t.proposals as f64
            );
        }
        eprintln!("draft_partial={}", t.partial);
        eprintln!("draft_steps={}", t.steps);
        eprintln!("draft_verify_ms={}", ms(t.verify_wall));
        eprintln!(
            "draft_verify_after_verify_ms={}",
            ms(t.verify_after_verify_wall)
        );
        eprintln!(
            "draft_verify_after_step_ms={}",
            ms(t.verify_after_step_wall)
        );
        eprintln!("draft_step_ms={}", ms(t.step_wall));
        match (t.verify_after_verify_wall, t.step_wall) {
            (Some(v), Some(s)) if !s.is_zero() => {
                eprintln!(
                    "draft_verify_over_step={:.3}",
                    v.as_secs_f64() / s.as_secs_f64()
                );
            }
            _ => eprintln!("draft_verify_over_step=none"),
        }
        if let Some(c) = out.width.as_ref().and_then(|w| w.counted.as_ref()) {
            let list = |v: &[Option<f64>], places: usize| {
                v.iter()
                    .map(|x| x.map_or_else(|| "-".to_string(), |x| format!("{x:.places$}")))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let a: Vec<Option<f64>> = c.gate.a.iter().map(|&a| Some(a)).collect();
            eprintln!("draft_gate={}", c.gate.width);
            eprintln!("draft_closed={}", c.tally.closed);
            eprintln!("draft_costs={}", list(&c.gate.costs, 2));
            eprintln!("draft_a={}", list(&a, 3));
            eprintln!("draft_rates={}", list(&c.gate.rates, 6));
        }
    }

    /// The Inkling 2 family's run: plain greedy steps (a prompt runs as steps,
    /// or as passes of rows) over its own session, with the run's numbers on
    /// stderr, through the CLI's own instruments: `--repeat`, `--logits-hash`,
    /// `--pass-times` and the teacher-forced dump.
    mod ink2 {
        use std::time::Instant;

        use bloomery_metal::arch::inkling2::{
            ProfileGroup, Session,
            count::{KINDS, Kind},
            generate::{Generated, greedy},
        };
        use bloomery_metal::device::MetalDevice;
        use bloomery_metal::kernels::NvfpLayout;
        use bloomery_metal::session::pass::PassOut;
        use model_hf::ModelFile;

        use super::{
            Acc, Args, CTX_DEFAULT, Draft, Opened, PASS_TIMES_RUNS, Profile, Prompt, Stream,
            call_times_run, fit, ids_run, logits_hash_run, median, print_acc, print_plain_run,
            same_ids,
        };

        /// The architecture the family's files name.
        pub use bloomery_metal::arch::inkling2::{ARCH, is_arch};

        /// The session of `file` at the run's cache rows, the open's checks and the room
        /// rule among them: the device, the session, its rows and the open's wall.
        fn open(
            a: &Args,
            path: &std::path::Path,
            file: &ModelFile,
        ) -> Result<Opened<Session>, String> {
            let judged =
                fit::at_open(file.header(), path, a.ctx, CTX_DEFAULT).map_err(|e| e.message)?;
            if let Some(note) = judged.note() {
                eprintln!("generate_metal: {note}");
            }
            let ctx = judged.ctx();
            let instance = Session::instance_of(file, ctx).map_err(|e| e.to_string())?;
            let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
            let mx8 = NvfpLayout::mx8_of(a.mx8)
                .map_err(|e| format!("{}={e}", bloomery_levers::METAL_MX8))?;
            let t0 = Instant::now();
            let session = Session::open_judged(&device, device.library(), file, mx8, &judged)
                .map_err(|e| e.to_string())?;
            Ok(Opened {
                device,
                session,
                ctx,
                open_s: t0.elapsed().as_secs_f64(),
            })
        }

        /// The teacher-forced dump steps this family's session: a step whose pick is the
        /// row's largest, the row read after it.
        impl super::Forced for Session {
            const ARCH: &'static str = ARCH;

            fn reset(&mut self) -> Result<(), String> {
                Session::reset(self).map_err(|e| e.to_string())
            }

            fn step(&mut self, id: u32) -> Result<u32, String> {
                Session::step_counted(self, id)
                    .map(|s| s.id)
                    .map_err(|e| e.to_string())
            }

            fn logits_row(&mut self) -> Result<&[f32], String> {
                Session::logits_row(self).map_err(|e| e.to_string())
            }

            fn vocab_cut(&self) -> usize {
                Session::vocab_cut(self)
            }
        }

        pub fn generate(a: &Args, path: &std::path::Path, file: ModelFile) -> Result<(), String> {
            if a.ids.is_some() {
                return ids_run(a, path, file, |file| open(a, path, file));
            }
            let other = [
                (a.draft != Draft::None, "--draft"),
                (a.mtp.is_some(), "--mtp"),
                (a.mtp_check.is_some(), "--mtp-check"),
                (a.draft_step_times.is_some(), "--draft-step-times"),
            ];
            if let Some((_, flag)) = other.iter().find(|(on, _)| *on) {
                return Err(format!(
                    "an {ARCH} file runs plain greedy steps: {flag} is another family's"
                ));
            }
            // The tokenizer is opened only where the run reads it: a text
            // prompt, a text stream, or the end-of-generation set.
            let needs = matches!(a.prompt, Prompt::Text(_)) || !a.print_ids || !a.ignore_eos;
            let tok = if needs {
                Some(file.tokenizer().map_err(|e| e.to_string())?)
            } else {
                None
            };
            let prompt = match (&a.prompt, &tok) {
                (Prompt::Text(t), Some(tok)) => tok.encode(t, true, false),
                (Prompt::Ids(v), _) => v.clone(),
                (Prompt::Text(_), None) => return Err("a text prompt with no tokenizer".into()),
                (Prompt::Sequences, _) => unreachable!("--ids is routed above"),
            };
            if prompt.is_empty() {
                return Err("the prompt has no ids".into());
            }
            let Opened {
                device,
                mut session,
                ctx,
                open_s,
            } = open(a, path, &file)?;
            drop(file);
            // How a prompt call feeds its ids: passes (the default) or a step each.
            // A file the pass does not serve opens on steps, and the unset
            // default leaves it there; a named mode is asked for and may be refused.
            if a.prefill_named {
                session.set_prefill(a.prefill).map_err(|e| e.to_string())?;
            }
            let allocated = device.allocated_bytes().map_err(|e| e.to_string())?;
            let eog: &[u32] = match (&tok, a.ignore_eos) {
                (Some(tok), false) => tok.eog(),
                _ => &[],
            };
            // One run of the prompt, its text or ids on stdout as they are picked.
            let run_once = |session: &mut Session| -> Result<Generated, String> {
                let mut stream = Stream {
                    decoder: tok
                        .as_ref()
                        .filter(|_| !a.print_ids)
                        .map(|tok| tokenizer::Decoder::new(tok, true)),
                };
                let out = greedy(session, &prompt, a.n, eog, |id| stream.id(id))
                    .map_err(|e| e.to_string())?;
                if a.print_ids {
                    let ids: Vec<String> = out.ids.iter().map(u32::to_string).collect();
                    println!("{}", ids.join(","));
                } else {
                    stream.finish();
                    println!();
                }
                Ok(out)
            };
            eprintln!("# development-loop numbers: no lease, no witness");
            eprintln!("model={}", path.display());
            eprintln!("ctx={ctx}");
            eprintln!("mx8={}", a.mx8.unwrap_or("quads"));
            eprintln!("open_s={open_s:.3}");
            eprintln!("device_allocated_bytes={allocated}");
            eprintln!("planned_bytes={}", session.bytes().held().requested);
            eprintln!("prompt_ids={}", prompt.len());
            eprintln!("repeat={}", a.repeat);
            // Each run prints its block, and under `--logits-hash` its own hash
            // list: the runs of a repeat are held to the first's ids, and their
            // hashes compared by the caller.
            let mut first_ids = Vec::new();
            let mut out = None;
            for run in 1..=a.repeat {
                if run > 1 {
                    session.reset().map_err(|e| e.to_string())?;
                }
                let ran = run_once(&mut session)?;
                if run > 1 {
                    same_ids(&first_ids, &ran.ids, run)?;
                } else {
                    first_ids = ran.ids.clone();
                }
                print_plain_run(&ran, prompt.len(), (a.repeat > 1).then_some(run));
                if let Some(n) = a.logits_hash {
                    logits_hash_run(&mut session, &prompt, n)?;
                }
                out = Some(ran);
            }
            let out = out.ok_or("a run of no token: the loop ran once at least")?;
            let decode_s = out.decode_wall.as_secs_f64();
            // The id the profile and the step clock step on from, wherever the
            // last hash run left the session.
            let id = *out
                .ids
                .last()
                .ok_or("a profile or step clock of no token: the run picked none")?;
            if a.profile.is_some() || a.step_times.is_some() {
                // The plain step's own tally, the paper's count held against it.
                let c = session.step_counted(id).map_err(|e| e.to_string())?.count;
                eprintln!(
                    "step encoded groups={} dispatches={} barriers={}",
                    c.groups, c.dispatches, c.barriers
                );
            }
            if let Some(p) = &a.profile {
                let decode_ms = (out.tokens() > 1 && decode_s > 0.0)
                    .then(|| decode_s / out.tokens().saturating_sub(1) as f64 * 1e3);
                profile_run(&mut session, p, id, decode_ms)?;
            }
            if let Some(n) = a.step_times {
                step_times_run(&mut session, n, id)?;
            }
            if let Some(us) = &a.pass_times {
                pass_times_run(&mut session, &prompt, us)?;
            }
            Ok(())
        }

        /// `--pass-times U[,U…]` over this family's pass: for each `u`, the
        /// pass of the first `u` prompt ids with every group on a command
        /// buffer of its own, waited before the next is committed ([`Session::pass_profile`];
        /// one warm pass and `PASS_TIMES_RUNS` timed ones from position 0,
        /// each group's median, summed a kind as the `prof op=` lines are),
        /// beside the wall of the same pass as the prompt runs it. Then the
        /// fixed work around a pass of the last `u` ([`call_times_run`]). The
        /// session is reset before each pass and after the last.
        fn pass_times_run(s: &mut Session, prompt: &[u32], us: &[usize]) -> Result<(), String> {
            let cap = s.pass_rows();
            for &u in us {
                if u > cap {
                    return Err(format!(
                        "--pass-times {u}: a pass of this file holds at most {cap} rows"
                    ));
                }
                pass_times_one(s, prompt, u)?;
            }
            if let Some(&u) = us.last() {
                call_times_run(s, prompt, u, s.checkpoint_bytes())?;
            }
            Ok(())
        }

        /// The timed passes of `u` rows, and the pass's own wall.
        fn pass_times_one(s: &mut Session, prompt: &[u32], u: usize) -> Result<(), String> {
            if prompt.len() < u {
                return Err(format!(
                    "--pass-times {u}: the prompt holds {} ids",
                    prompt.len()
                ));
            }
            let ids = &prompt[..u];
            let mut runs: Vec<Vec<ProfileGroup>> = Vec::new();
            for run in 0..=PASS_TIMES_RUNS {
                s.reset().map_err(|e| e.to_string())?;
                let mut samples = Vec::new();
                s.pass_profile(ids, &mut samples)
                    .map_err(|e| e.to_string())?;
                if run > 0 {
                    runs.push(samples);
                }
            }
            s.reset().map_err(|e| e.to_string())?;
            let n = runs[0].len();
            if runs.iter().any(|r| r.len() != n) {
                return Err("the timed passes ran different group counts".into());
            }
            let visits = s.checked().visits.len();
            let mut acc: Vec<Acc> = vec![Acc::default(); KINDS.len() * (visits + 1)];
            for i in 0..n {
                let mut t: Vec<f64> = runs.iter().map(|r| r[i].gpu_s).collect();
                let med = median(&mut t);
                let g = runs[0][i];
                let a = &mut acc[kind_index(g.kind) * (visits + 1) + g.visit.unwrap_or(visits)];
                a.groups += 1;
                a.dispatches += u64::from(g.dispatches);
                a.gpu_s += med;
                a.bytes += g.bytes.total();
            }
            let total = acc.iter().fold(Acc::default(), |t, a| Acc {
                groups: t.groups + a.groups,
                dispatches: t.dispatches + a.dispatches,
                gpu_s: t.gpu_s + a.gpu_s,
                bytes: t.bytes + a.bytes,
            });
            eprintln!(
                "pass_times rows={u} ops={n} runs={PASS_TIMES_RUNS} (median per op, one buffer at a time)"
            );
            print_acc("pass_times", &kind_names(), &acc, visits, 1, false);
            eprintln!(
                "pass_times total_ms={:.2} rows_per_s={:.0}",
                total.gpu_s * 1e3,
                if total.gpu_s > 0.0 {
                    u as f64 / total.gpu_s
                } else {
                    f64::INFINITY
                }
            );
            let mut walls = Vec::new();
            for run in 0..=PASS_TIMES_RUNS {
                s.reset().map_err(|e| e.to_string())?;
                let t0 = Instant::now();
                s.pass(ids, PassOut::Last).map_err(|e| e.to_string())?;
                if run > 0 {
                    walls.push(t0.elapsed().as_secs_f64());
                }
            }
            s.reset().map_err(|e| e.to_string())?;
            let wall = median(&mut walls);
            eprintln!(
                "pass_wall rows={u} wall_ms={:.2} ops_gpu_ms={:.2} gap_ms={:.2} gap_per_op_us={:.1}",
                wall * 1e3,
                total.gpu_s * 1e3,
                (wall - total.gpu_s) * 1e3,
                (wall - total.gpu_s) / n as f64 * 1e6
            );
            Ok(())
        }

        /// The kinds' names, in the token's walk order.
        fn kind_names() -> Vec<&'static str> {
            KINDS.iter().map(|k| k.name()).collect()
        }

        /// A kind's place in [`KINDS`].
        fn kind_index(kind: Kind) -> usize {
            KINDS
                .iter()
                .position(|k| *k == kind)
                .expect("every kind is in KINDS")
        }

        /// The `prof` lines after the run's summary: `p.n` more tokens, each
        /// group of each on a command buffer of its own, waited; one line a
        /// kind (and, under `p.layers`, a visit), the weight-streaming kinds
        /// and the others summed as the two classes, then the total beside
        /// the run's own decode ms a token. The visit is the line's `layer`;
        /// the head's groups sit at the visit count.
        fn profile_run(
            s: &mut Session,
            p: &Profile,
            mut id: u32,
            decode_ms: Option<f64>,
        ) -> Result<(), String> {
            let rows = s.ctx() - s.pos() as usize;
            if rows == 0 {
                return Err(format!(
                    "prof: the cache holds no row past position {}; give --ctx more rows",
                    s.pos()
                ));
            }
            let steps = p.n.min(rows);
            let visits = s.checked().visits.len();
            let mut acc: Vec<Acc> = vec![Acc::default(); KINDS.len() * (visits + 1)];
            let mut samples: Vec<ProfileGroup> = Vec::new();
            let mut encoded = None;
            // Every group's samples over the tokens, in the token's order: the
            // median is printed beside the mean, which a stretch of slow tokens
            // moves.
            let mut each: Vec<Vec<f64>> = Vec::new();
            for _ in 0..steps {
                let stepped = s
                    .step_profile(id, &mut samples)
                    .map_err(|e| e.to_string())?;
                id = stepped.id;
                encoded = Some(stepped.count);
                if each.is_empty() {
                    each.resize_with(samples.len(), || Vec::with_capacity(steps));
                }
                for (e, g) in each.iter_mut().zip(&samples) {
                    e.push(g.gpu_s);
                }
                for g in &samples {
                    let a = &mut acc[kind_index(g.kind) * (visits + 1) + g.visit.unwrap_or(visits)];
                    a.groups += 1;
                    a.dispatches += u64::from(g.dispatches);
                    a.gpu_s += g.gpu_s;
                    a.bytes += g.bytes.total();
                }
            }
            eprintln!(
                "prof tokens={steps} at {}..={} (development-loop numbers: one command buffer a \
                 group, waited; the real step's single buffer is not this)",
                s.pos() - steps as u32,
                s.pos() - 1
            );
            if let Some(c) = encoded {
                eprintln!(
                    "prof encoded groups={} dispatches={} barriers={}",
                    c.groups, c.dispatches, c.barriers
                );
            }
            let total = print_acc("prof", &kind_names(), &acc, visits, steps, p.layers);
            let class = |name: &str, weights: bool| {
                let mut t = Acc::default();
                for k in KINDS.iter().filter(|k| k.streams_weights() == weights) {
                    for v in 0..=visits {
                        let a = &acc[kind_index(*k) * (visits + 1) + v];
                        t.groups += a.groups;
                        t.dispatches += a.dispatches;
                        t.gpu_s += a.gpu_s;
                        t.bytes += a.bytes;
                    }
                }
                let n = steps as f64;
                eprintln!(
                    "prof class={name} groups={:.2} dispatches={:.2} gpu_ms={:.3} bytes={:.0} \
                     gbps={:.1}",
                    t.groups as f64 / n,
                    t.dispatches as f64 / n,
                    t.gpu_s / n * 1e3,
                    t.bytes as f64 / n,
                    if t.gpu_s > 0.0 {
                        t.bytes as f64 / t.gpu_s / 1e9
                    } else {
                        0.0
                    },
                );
            };
            class("weights", true);
            class("small", false);
            // A group's median over the tokens, summed by kind (the kinds of
            // the last token's groups name each group's kind).
            let mut med = vec![0.0f64; KINDS.len()];
            for (e, g) in each.iter_mut().zip(&samples) {
                e.sort_by(f64::total_cmp);
                med[kind_index(g.kind)] += e[e.len() / 2];
            }
            for (k, name) in kind_names().iter().enumerate() {
                eprintln!("prof med op={name} gpu_ms={:.3}", med[k] * 1e3);
            }
            let weights_med: f64 = KINDS
                .iter()
                .filter(|k| k.streams_weights())
                .map(|k| med[kind_index(*k)])
                .sum();
            let med_total: f64 = med.iter().sum();
            eprintln!(
                "prof med class=weights gpu_ms={:.3} class=small gpu_ms={:.3} total gpu_ms={:.3}",
                weights_med * 1e3,
                (med_total - weights_med) * 1e3,
                med_total * 1e3,
            );
            eprintln!(
                "prof total groups={:.2} dispatches={:.2} gpu_ms={:.3} bytes={:.0} gbps={:.1} \
                 decode_ms={}",
                total.groups as f64 / steps as f64,
                total.dispatches as f64 / steps as f64,
                total.gpu_s / steps as f64 * 1e3,
                total.bytes as f64 / steps as f64,
                if total.gpu_s > 0.0 {
                    total.bytes as f64 / total.gpu_s / 1e9
                } else {
                    0.0
                },
                decode_ms.map_or_else(|| "none".to_owned(), |ms| format!("{ms:.3}")),
            );
            Ok(())
        }

        /// The `step_times` lines: `n` host-fed tokens past the run, the step
        /// clock's phases averaged as the common line (`mode=host`: the host's
        /// whole encode, the first buffer's GPU start after its commit, the
        /// card's busy µs in the token's buffers, the host's µs from the last
        /// end to the wait's return) and the terms the family adds: the
        /// buffers a token runs in, the host before the first commit, the
        /// card's idle between a token's buffers and between two tokens (the
        /// host-fed gap), the step's wall and the run's period a token.
        fn step_times_run(s: &mut Session, n: usize, id: u32) -> Result<(), String> {
            let rows = s.ctx() - s.pos() as usize;
            let per = n.min(rows);
            if per == 0 {
                return Err(format!(
                    "step_times: the cache holds no row past position {}; give --ctx more rows",
                    s.pos()
                ));
            }
            s.start_step_clock();
            let mut pick = id;
            let t0 = Instant::now();
            for _ in 0..per {
                pick = s.step(pick).map_err(|e| e.to_string())?;
            }
            let period_us = t0.elapsed().as_secs_f64() / per as f64 * 1e6;
            let clock = s.step_clock().ok_or("the step clock did not run")?;
            let p = clock.phase();
            let t = clock.terms();
            eprintln!(
                "step_times mode=host steps={} encode_us={:.1} start_us={:.1} gpu_us={:.1} \
                 wake_us={:.1}",
                p.steps, p.encode_us, p.start_us, p.gpu_us, p.wake_us,
            );
            eprintln!(
                "step_times_host steps={} chunks={:.1} pre_us={:.1} gap_us={:.1} \
                 between_us={:.1} wall_us={:.1} period_us={period_us:.1}",
                t.steps, t.chunks, t.pre_us, t.gap_us, t.between_us, t.wall_us,
            );
            eprintln!(
                "step_times {per} host-fed tokens (development-loop numbers: no lease, no witness)"
            );
            Ok(())
        }
    }

    /// The Qwen4 (`qwen4exp`) family's run on Metal: batched prompt prefill and
    /// greedy decode over its own session, with host-resident PLE embeddings.
    mod qwen4 {
        use std::time::Instant;

        use bloomery_metal::arch::qwen4exp::{
            ARCH as QWEN4_ARCH, Session,
            generate::{Generated, greedy, greedy_lookup, greedy_mtp},
        };
        use bloomery_metal::device::MetalDevice;
        use bloomery_metal::session::media::{ImageCall, Staged};
        use bloomery_metal::vision::seat::{self, Seat, TextSide};
        use model_hf::ModelFile;
        use vision::arch::qwen3vl::media::{IMAGE_TOKEN_ID, VISION_END_ID};
        use vision::media::MediaModel;

        use super::{
            Args, CTX_DEFAULT, Draft, Opened, Prompt, Stream, fit, ids_run, print_draft_stats,
            print_plain_run,
        };

        pub const ARCH: &str = QWEN4_ARCH;

        /// The session of `file` at the run's cache rows, the open's checks and the room
        /// rule among them: the device, the session, its rows and the open's wall.
        fn open(
            a: &Args,
            path: &std::path::Path,
            file: &ModelFile,
        ) -> Result<Opened<Session>, String> {
            // An image run's seat takes its bytes from the device's room first.
            let beside = match &a.image {
                Some((mmproj, _)) => seat::device_bytes(mmproj, seat::default_limits())?,
                None => 0,
            };
            let judged = fit::at_open_beside(file.header(), path, a.ctx, CTX_DEFAULT, beside, 1)
                .map_err(|e| e.message)?;
            if let Some(note) = judged.note() {
                eprintln!("generate_metal: {note}");
            }
            let ctx = judged.ctx();
            let instance = Session::instance_of(file, ctx).map_err(|e| e.to_string())?;
            let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            let session = Session::open(&device, device.library(), path, ctx, Some(&judged))
                .map_err(|e| e.to_string())?;
            Ok(Opened {
                device,
                session,
                ctx,
                open_s: t0.elapsed().as_secs_f64(),
            })
        }

        /// The teacher-forced dump steps this family's session: a step whose pick is the
        /// row's largest, the row read after it.
        impl super::Forced for Session {
            const ARCH: &'static str = QWEN4_ARCH;

            fn reset(&mut self) -> Result<(), String> {
                Session::reset(self).map_err(|e| e.to_string())
            }

            fn step(&mut self, id: u32) -> Result<u32, String> {
                Session::step_counted(self, id)
                    .map(|s| s.id)
                    .map_err(|e| e.to_string())
            }

            fn logits_row(&mut self) -> Result<&[f32], String> {
                Session::logits_row(self).map_err(|e| e.to_string())
            }

            fn vocab_cut(&self) -> usize {
                Session::vocab_cut(self)
            }
        }

        pub fn generate(a: &Args, path: &std::path::Path, file: ModelFile) -> Result<(), String> {
            if a.ids.is_some() {
                return ids_run(a, path, file, |file| open(a, path, file));
            }
            let other = [
                (a.mtp_check.is_some(), "--mtp-check"),
                (a.pass_times.is_some(), "--pass-times"),
                (a.logits_hash.is_some(), "--logits-hash"),
                (a.draft_step_times.is_some(), "--draft-step-times"),
            ];
            if let Some((_, flag)) = other.iter().find(|(on, _)| *on) {
                return Err(format!("a {ARCH} file does not take {flag} on Metal"));
            }
            if a.draft != Draft::None && a.image.is_some() {
                return Err("--draft with --image is not supported in generate_metal".into());
            }
            if a.mtp.is_some() && a.draft != Draft::Mtp {
                return Err("--mtp requires --draft mtp".into());
            }
            let needs = matches!(a.prompt, Prompt::Text(_)) || !a.print_ids || !a.ignore_eos;
            let tok = if needs || a.image.is_some() {
                Some(file.tokenizer().map_err(|e| e.to_string())?)
            } else {
                None
            };
            let template = match &a.image {
                None => None,
                Some(_) => Some(
                    file.header()
                        .value("tokenizer.chat_template")
                        .and_then(|v| v.as_str())
                        .ok_or("--image: the file carries no tokenizer.chat_template to render the turn by")?
                        .to_owned(),
                ),
            };
            let mut prompt = match (&a.prompt, &tok) {
                (Prompt::Text(t), Some(tok)) => tok.encode(t, true, false),
                (Prompt::Ids(v), _) => v.clone(),
                (Prompt::Text(_), None) => return Err("a text prompt with no tokenizer".into()),
                (Prompt::Sequences, _) => unreachable!("--ids is routed above"),
            };
            if prompt.is_empty() {
                return Err("the prompt has no ids".into());
            }
            let Opened {
                device,
                mut session,
                ctx,
                open_s,
            } = open(a, path, &file)?;
            drop(file);
            let allocated = device.allocated_bytes().map_err(|e| e.to_string())?;
            if a.draft == Draft::Mtp {
                let opened = session
                    .open_mtp(a.mtp.as_deref())
                    .map_err(|e| e.to_string())?;
                let with = device.allocated_bytes().map_err(|e| e.to_string())?;
                eprintln!(
                    "mtp_open weight_bytes={} kv_bytes={} allocated_bytes={with}",
                    opened.weight_bytes, opened.kv_bytes
                );
            }
            // With an image: the seat on the device, the image prepared, the turn rendered and
            // its image token expanded to the image's span.
            let mut picture = match (&a.image, &tok, &template, &a.prompt) {
                (Some((mmproj, image)), Some(tok), Some(template), Prompt::Text(t)) => {
                    let p = Picture::open(device, &mut session, tok, template, t, mmproj, image)?;
                    prompt.clone_from(&p.ids);
                    Some(p)
                }
                (None, ..) => {
                    drop(device);
                    None
                }
                _ => return Err("--image takes a --prompt text".into()),
            };
            let eog: &[u32] = match (&tok, a.ignore_eos) {
                (Some(tok), false) => tok.eog(),
                _ => &[],
            };
            // One run of the prompt, its text or ids on stdout as they are picked.
            let mut run_once = |session: &mut Session| -> Result<Generated, String> {
                let mut stream = Stream {
                    decoder: tok
                        .as_ref()
                        .filter(|_| !a.print_ids)
                        .map(|tok| tokenizer::Decoder::new(tok, true)),
                };
                let out = match picture.as_mut() {
                    None => match a.draft {
                        Draft::None => greedy(session, &prompt, a.n, eog, |id| stream.id(id)),
                        Draft::Lookup => {
                            greedy_lookup(session, &prompt, a.n, eog, a.width, |id| stream.id(id))
                        }
                        Draft::Mtp => {
                            greedy_mtp(session, &prompt, a.n, eog, a.width, |id| stream.id(id))
                        }
                    }
                    .map_err(|e| e.to_string())?,
                    Some(p) => {
                        let calls = p.calls()?;
                        let mut staged = Staged::new(session, calls);
                        greedy(&mut staged, &prompt, a.n, eog, |id| stream.id(id))
                            .map_err(|e| e.to_string())?
                    }
                };
                if a.print_ids {
                    let ids: Vec<String> = out.ids.iter().map(u32::to_string).collect();
                    println!("{}", ids.join(","));
                } else {
                    stream.finish();
                    if a.repeat > 1 {
                        println!();
                    }
                }
                Ok(out)
            };
            eprintln!("# development-loop numbers: no lease, no witness");
            eprintln!("model={}", path.display());
            eprintln!("ctx={ctx}");
            eprintln!("open_s={open_s:.3}");
            eprintln!("device_allocated_bytes={allocated}");
            if let Ok(bytes) = session.bytes() {
                eprintln!("planned_bytes={}", bytes.held().requested);
            }
            eprintln!("prompt_ids={}", prompt.len());
            eprintln!("repeat={}", a.repeat);
            let first = (a.repeat > 1).then_some(1);
            let mut out = run_once(&mut session)?;
            print_plain_run(&out, prompt.len(), first);
            if a.draft != Draft::None {
                print_draft_stats(&out, a.draft);
            }
            let first_ids = out.ids.clone();
            for run in 2..=a.repeat {
                session.reset().map_err(|e| e.to_string())?;
                out = run_once(&mut session)?;
                super::same_ids(&first_ids, &out.ids, run)?;
                print_plain_run(&out, prompt.len(), Some(run));
                if a.draft != Draft::None {
                    print_draft_stats(&out, a.draft);
                }
            }
            Ok(())
        }

        /// An image prompt's parts: the seat (the tower on the device), the image prepared, and
        /// the turn's ids with the image's span in them at `at`.
        struct Picture {
            seat: Seat,
            prepared: vision::Prepared,
            ids: Vec<u32>,
            at: usize,
        }

        impl Picture {
            /// The seat of `mmproj` held against `session`'s file, which is made to take images;
            /// `image` decoded and prepared; `text` after it in one user turn, rendered by
            /// `template` and tokenized with `tok`. One line says the image's plan and the walls.
            fn open(
                device: MetalDevice,
                session: &mut Session,
                tok: &tokenizer::Tokenizer,
                template: &str,
                text: &str,
                mmproj: &std::path::Path,
                image: &std::path::Path,
            ) -> Result<Picture, String> {
                session
                    .enable_media(IMAGE_TOKEN_ID, Some(VISION_END_ID))
                    .map_err(|e| e.to_string())?;
                let c = session.checked();
                let text_side = TextSide {
                    n_embd: c.hidden,
                    sections: c.rope_sections,
                    ple_image: Some(c.ple_image),
                };
                let token =
                    |id: u32| Some(String::from_utf8_lossy(tok.piece(id, true)).into_owned());
                let t0 = Instant::now();
                let seat = seat::open(device, mmproj, seat::default_limits(), &text_side, &token)?;
                let mmproj_s = t0.elapsed().as_secs_f64();
                let at_image =
                    |e: &dyn std::fmt::Display| format!("--image {}: {e}", image.display());
                let bytes = std::fs::read(image).map_err(|e| at_image(&e))?;
                let rgb = vision::Rgb8::from_bytes(&bytes).map_err(|e| at_image(&e))?;
                let t1 = Instant::now();
                let prepared = seat.media.prepare(&rgb).map_err(|e| at_image(&e))?;
                let prep_ms = t1.elapsed().as_secs_f64() * 1e3;
                let rendered = seat::one_turn(template, text, 1)?;
                let turn = tok.encode(&rendered, true, true);
                let (ids, starts) = seat::expand(&turn, &[prepared.span_len])?;
                let plan = prepared.grid().map_err(|e| e.to_string())?.plan;
                eprintln!(
                    "image={} {}x{} plan={}x{} tokens={} span_at={} mmproj_open_s={mmproj_s:.3} \
                     preprocess_ms={prep_ms:.1}",
                    image.display(),
                    rgb.width,
                    rgb.height,
                    plan.best_w,
                    plan.best_h,
                    prepared.span_len,
                    starts[0]
                );
                Ok(Picture {
                    seat,
                    prepared,
                    ids,
                    at: starts[0],
                })
            }

            /// The image's rows for one run: the tower's (kept rows on a repeat), and one line
            /// saying which.
            fn calls(&mut self) -> Result<Vec<ImageCall>, String> {
                let before = self.seat.tower.counts();
                let patches = self.prepared.grid().map_err(|e| e.to_string())?;
                let rows = self
                    .seat
                    .tower
                    .rows(patches)
                    .map_err(|e| format!("the tower: {e}"))?;
                let after = self.seat.tower.counts();
                let (nx, ny) = rows.grid();
                if after.encodes > before.encodes {
                    eprintln!(
                        "image_rows={nx}x{ny} key={} encoded encode_ms={:.1}",
                        rows.key().short(),
                        after.encode_ms - before.encode_ms
                    );
                } else {
                    eprintln!("image_rows={nx}x{ny} key={} kept", rows.key().short());
                }
                Ok(vec![ImageCall { at: self.at, rows }])
            }
        }
    }

    fn generate(a: &Args) -> Result<(), String> {
        let model = model_arg::resolve(&a.model)?;
        let file = ModelFile::open(&model.path).map_err(|e| e.to_string())?;
        if file.header().architecture() == Some(qwen4::ARCH) {
            return qwen4::generate(a, &model.path, file);
        }
        if a.image.is_some() {
            return Err(format!(
                "--mmproj and --image take a {} file on Metal; this file's family takes no image here",
                qwen4::ARCH
            ));
        }
        if ink2::is_arch(file.header().architecture()) {
            return ink2::generate(a, &model.path, file);
        }
        if let Some(p) = &a.ids {
            return Err(format!(
                "--ids {}: the teacher-forced dump runs a {} or an {} file; this file's family has it not",
                p.display(),
                qwen4::ARCH,
                ink2::ARCH
            ));
        }
        if let Some(w) = a.mx8 {
            return Err(format!(
                "{}={w}: it picks the layout of an {} file's MXFP8 coda; this file is another family's",
                bloomery_levers::METAL_MX8,
                ink2::ARCH
            ));
        }
        // The tokenizer decodes what the run streams and owns the
        // end-of-generation set, so every run opens it, whatever named the
        // prompt.
        let tok = file.tokenizer().map_err(|e| e.to_string())?;
        let prompt = match &a.prompt {
            Prompt::Text(t) => tok.encode(t, true, false),
            Prompt::Ids(v) => v.clone(),
            Prompt::Sequences => unreachable!("--ids is refused above"),
        };
        if prompt.is_empty() {
            return Err("the prompt has no ids".into());
        }
        // The cache rows: the asked count, else the smaller of the default cap and the file's
        // `context_length`, cut to the largest whose session fits the device's room.
        let judged =
            fit::at_open(file.header(), &model.path, a.ctx, CTX_DEFAULT).map_err(|e| e.message)?;
        if let Some(note) = judged.note() {
            eprintln!("generate_metal: {note}");
        }
        let ctx = judged.ctx();
        // The library is the instance the file's shape selects, by the check `--plan` prints.
        let instance = Session::instance_of_model(&file, ctx).map_err(|e| e.to_string())?;
        if let Some(note) = bloomery_metal::instance::shape_note(instance) {
            eprintln!("{note}");
        }
        if let Some(note) = file.left_out() {
            eprintln!("metal: {note}");
        }
        let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let arch_name = file.header().architecture().unwrap_or("unnamed").to_owned();
        let mut session = Session::open_judged(
            &device,
            device.library(),
            &file,
            CHECKPOINT_EVERY,
            MarkCopies::OnFirstMark,
            &judged,
        )
        .map_err(|e| e.to_string())?;
        if session.trust_tier() == model::arch::TrustTier::CapabilityMatched {
            eprintln!(
                "metal: trust=capability-matched (arch={arch_name} admitted by GGUF capabilities; no family gate verified its output)"
            );
        }
        let mtp_path = a.mtp.clone().or_else(|| {
            (a.draft == Draft::Mtp)
                .then(|| file.discover_mtp())
                .flatten()
                .inspect(|p| eprintln!("generate_metal: discovered MTP sidecar {}", p.display()))
        });
        if a.draft == Draft::Mtp && mtp_path.is_none() {
            return Err(
                "--draft mtp: no --mtp SIDECAR given and no unambiguous sibling MTP sidecar found"
                    .into(),
            );
        }
        // The session holds its own buffers: the file's mapping is not kept for the run.
        drop(file);
        session.set_prefill(a.prefill);
        let open_s = t0.elapsed().as_secs_f64();
        #[cfg(feature = "encode-trace")]
        if a.encode_trace.is_some() {
            bloomery_metal::trace::start();
        }
        // The driver's own `currentAllocatedSize` is the one count of the
        // live device buffers this process holds; the arena keeps no sum of
        // its own.
        let allocated = device.allocated_bytes().map_err(|e| e.to_string())?;
        if let Some(path) = &mtp_path {
            let opened = session.open_mtp(path).map_err(|e| e.to_string())?;
            let with = device.allocated_bytes().map_err(|e| e.to_string())?;
            eprintln!(
                "mtp_open weight_bytes={} kv_bytes={} allocated_bytes={with}",
                opened.weight_bytes, opened.kv_bytes
            );
            session
                .set_mtp_reading(a.mtp_hidden)
                .map_err(|e| e.to_string())?;
        }
        if let Some(stem) = &a.mtp_check {
            return mtp_check_run(&mut session, stem);
        }
        // The picks stop at the vocabulary's end-of-generation set unless the run ignores it.
        let eog: &[u32] = if a.ignore_eos { &[] } else { tok.eog() };
        // One run of the prompt, its text or ids on stdout as they are picked.
        let run_once = |session: &mut Session| -> Result<Generated, String> {
            let mut stream = Stream {
                decoder: (!a.print_ids).then(|| tokenizer::Decoder::new(&tok, true)),
            };
            let out = match a.draft {
                Draft::None => greedy(session, &prompt, a.n, eog, |id| stream.id(id)),
                Draft::Lookup => {
                    greedy_lookup(session, &prompt, a.n, eog, a.width, |id| stream.id(id))
                }
                Draft::Mtp => greedy_mtp(session, &prompt, a.n, eog, a.width, |id| stream.id(id)),
            }
            .map_err(|e| e.to_string())?;
            #[cfg(feature = "encode-trace")]
            if let Some(path) = &a.encode_trace {
                let mut text = bloomery_metal::trace::finish();
                text.push_str(&format!(
                    "# run prompt_ids={} decode_tokens={} gemm_path={}\n",
                    prompt.len(),
                    out.tokens(),
                    device.library().gemm_path().name()
                ));
                std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if a.print_ids {
                let ids: Vec<String> = out.ids.iter().map(u32::to_string).collect();
                println!("{}", ids.join(","));
            } else {
                stream.finish();
                if a.repeat > 1 {
                    println!();
                }
            }
            Ok(out)
        };
        let mut out = run_once(&mut session)?;
        eprintln!("# development-loop numbers: no lease, no witness");
        eprintln!("model={}", model.path.display());
        eprintln!("gemm_path={}", device.library().gemm_path().name());
        eprintln!("open_s={open_s:.3}");
        let split = session.open_split();
        eprintln!("open_load_s={:.3}", split.load.as_secs_f64());
        eprintln!("open_rows_ms={:.2}", split.rows.as_secs_f64() * 1e3);
        eprintln!(
            "open_residency_ms={:.2}",
            split.residency.as_secs_f64() * 1e3
        );
        eprintln!(
            "open_pipelines_ms={:.2}",
            split.pipelines.as_secs_f64() * 1e3
        );
        eprintln!("device_allocated_bytes={allocated}");
        let resident = session.residency();
        eprintln!("resident_bytes={}", resident.bytes);
        eprintln!("rows_arena_bytes={}", session.rows_arena_bytes());
        eprintln!("prompt_ids={}", prompt.len());
        let first = (a.repeat > 1).then_some(1);
        print_run(&out, prompt.len(), first, a.ignore_eos, a.draft, &session);
        let first_ids = out.ids.clone();
        for run in 2..=a.repeat {
            session.reset().map_err(|e| e.to_string())?;
            out = run_once(&mut session)?;
            same_ids(&first_ids, &out.ids, run)?;
            print_run(
                &out,
                prompt.len(),
                Some(run),
                a.ignore_eos,
                a.draft,
                &session,
            );
        }
        let decode_s = out.decode_wall.as_secs_f64();
        if let Some(p) = &a.profile {
            let id = *out
                .ids
                .last()
                .ok_or("a profile of no token: the run picked none")?;
            let decode_ms = (out.passes > 0).then(|| decode_s / out.passes as f64 * 1e3);
            profile_run(&mut session, p, id, decode_ms)?;
            if a.draft != Draft::None {
                let id = *out
                    .ids
                    .last()
                    .ok_or("a verify profile of no token: the run picked none")?;
                profile_verify_run(&mut session, p, id)?;
            }
        }
        if let Some(us) = &a.pass_times {
            for &u in us {
                pass_times_run(&mut session, &prompt, u)?;
            }
            if let Some(&u) = us.last() {
                let checkpoint_bytes = session.checkpoint_bytes();
                call_times_run(&mut session, &prompt, u, checkpoint_bytes)?;
            }
        }
        if let Some(n) = a.step_times {
            let id = *out
                .ids
                .last()
                .ok_or("a step-times run of no token: the run picked none")?;
            step_times_run(&mut session, n, id)?;
        }
        if let Some(n) = a.draft_step_times {
            let id = *out
                .ids
                .last()
                .ok_or("a draft-step-times run of no token: the run picked none")?;
            draft_step_times_run(&mut session, n, id, a.mtp_hidden)?;
        }
        if let Some(n) = a.logits_hash {
            logits_hash_run(&mut session, &prompt, n)?;
        }
        Ok(())
    }

    /// FNV-1a 64 over `row`'s f32 little-endian bytes.
    fn fnv1a(row: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in row.iter().flat_map(|v| v.to_le_bytes()) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// `--logits-hash N`, over any family's session: the prompt from a reset
    /// session, then `n − 1` tokens host-fed, each fed the pick before it,
    /// one `logits_hash` line a token. The steps are the target's
    /// `Want::Logits` calls: the row is the token's own, read after its step
    /// settled. The tokens must fit the cache.
    fn logits_hash_run<T>(s: &mut T, prompt: &[u32], n: usize) -> Result<(), String>
    where
        T: Target,
    {
        let rows = u64::try_from(prompt.len().saturating_add(n - 1))
            .expect("a prompt's ids and a hash count fit a u64");
        if rows > u64::from(s.ctx()) {
            return Err(format!(
                "--logits-hash {n}: the prompt's {} ids and {} more tokens pass the cache's {} rows",
                prompt.len(),
                n - 1,
                s.ctx()
            ));
        }
        s.reset().map_err(|e| e.to_string())?;
        let out = Target::prompt(s, prompt, Want::Logits).map_err(|e| e.to_string())?;
        let mut id = logits_line(0, &out)?;
        for k in 1..n {
            let out = Target::step(s, id, Want::Logits).map_err(|e| e.to_string())?;
            id = logits_line(k, &out)?;
        }
        eprintln!(
            "logits_hash {n} tokens of {} prompt ids, host-fed",
            prompt.len()
        );
        Ok(())
    }

    /// Token `k`'s line, and its pick, the next token's id.
    fn logits_line(k: usize, out: &Out<'_>) -> Result<u32, String> {
        let Out::Logits { argmax, row } = out else {
            return Err("--logits-hash: the target read no logits row back".into());
        };
        eprintln!("logits_hash k={k} id={argmax} fnv1a={:016x}", fnv1a(row));
        Ok(*argmax)
    }

    #[cfg(test)]
    mod repeat_tests {
        use super::same_ids;

        #[test]
        fn a_repeat_whose_ids_differ_is_refused_by_name() {
            let first = [7, 8, 9];
            same_ids(&first, &[7, 8, 9], 2).expect("equal ids pass");
            let diff = same_ids(&first, &[7, 5, 9], 3).expect_err("a differing id");
            assert!(
                diff.contains("run 3's ids differ from run 1's at index 1"),
                "{diff}"
            );
            let short = same_ids(&first, &[7, 8], 2).expect_err("a shorter run");
            assert!(
                short.contains("at index 2 (id none against 9; 2 ids against 3)"),
                "{short}"
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("generate_metal: refused: the Metal CLI runs on macOS only");
    std::process::ExitCode::from(78)
}
