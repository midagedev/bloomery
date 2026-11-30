//! The recall draft's constructor, for the seats whose body verifies eight
//! rows (the qwen3 seat's `Body35` and the Inkling 2 seat) and, for a body that
//! also walks a wide window (the Inkling 2 seat, `BLOOMERY_RECALL_WIDE`), the
//! wide window's. It sits in a file of its own, which only the binary that
//! serves those seats includes: the draft's window is `RECALL_ROWS` rows (or the
//! wide one's), a body whose window holds fewer does not compile it
//! ([`runtime::Draft::FITS`]), and the per-model binaries of the V4.1 and qwen38
//! seats include the table and the served draft without this.

use app::{Keep, Prompt, RowsLog, Session};
use bloomery_gpu::model::{Rollback, Rows, Slots};
use bloomery_gpu_gates::GateError;
use runtime::width::Mode as WidthMode;
use runtime::{Recall, Widths, Window};

use super::drafted::{History, HistoryDrafts};
use super::served::ServedDraft;

/// The rows a recall pass verifies on a body whose pass holds eight rows
/// ([`runtime::Verify::MAX_ROWS`]): the token at the target's position and the
/// recall draft's seven proposed ids. A seat names this pair beside the
/// body's own limit, so a body of fewer rows fails to compile where it
/// would drive it ([`runtime::Draft::FITS`]), and the draft word is refused there by
/// name.
pub(super) const RECALL_ROWS: usize = 8;

/// The most ids a recall proposal holds on a body of [`RECALL_ROWS`] rows.
pub(super) const RECALL_WIDTH: usize = RECALL_ROWS - 1;

impl<B> ServedDraft<B>
where
    B: Prompt + Keep + Slots + 'static,
    B::Seq: 'static,
{
    /// The recall draft on each of `slots` resident slots of `s`: `W` proposed
    /// ids a pass, `M` = `W` + 1 rows a window. The window is the captured
    /// verify's [`RECALL_ROWS`] rows ([`RECALL_WIDTH`] ids), or on a body that
    /// walks a wide window (`BLOOMERY_RECALL_WIDE`) 9 to the body's
    /// [`Rows::WINDOW_ROWS`], verified as one wide pass ([`Rows::verify_wide`])
    /// beside the captured verifies of 2 to 8 rows. As
    /// [`ServedDraft::lookup`] opens the lookup: each behind a width chooser
    /// of `mode`, each served slot's verify pass captured now (`log` told of
    /// each); `history` the body's token history, where it keeps one. The
    /// chooser rates the widths the window keys ([`runtime::width::Choosing::on_window`]:
    /// 1 to 7 ids and `W`), so a proposal the draft makes of fewer ids than `W`
    /// runs the widest captured verify that holds it. A seat whose body's pass
    /// holds fewer rows than the window refuses the draft word by name instead,
    /// and a window wider than the body walks does not compile
    /// ([`runtime::Draft::FITS`]).
    pub fn recall<const W: usize, const M: usize>(
        s: &mut Session<B>,
        slots: usize,
        mode: WidthMode,
        log: &mut impl RowsLog,
        history: Option<History<Session<B>>>,
    ) -> Result<Self, GateError>
    where
        B: Rows + Rollback,
        Window<M>: Widths,
    {
        let table = HistoryDrafts::open::<Recall<W>, M>(
            s,
            slots,
            mode,
            log,
            history,
            Recall::served,
            Recall::<W>::RULE,
        )?;
        Ok(Self::of_history(table))
    }
}
