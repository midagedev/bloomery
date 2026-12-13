//! The live view's frames: a compact furnace header (the animated hearth beside
//! the wordmark, model, uptime and live state; status badge, seat, address and
//! load time), a row of tabs, the open tab's lines, and a keycap footer. A
//! frame is built from a copy of the server's state ([`Now`]), what the start
//! fixed ([`Fixed`]), and the view's navigation state ([`ViewState`]).
//!
//! Only what the server has numbers for is drawn: a tab, a tile, a bar or a
//! column whose source is missing is left off, and the tiles left fill their
//! rows. Placement is there only for a start that noted its records (the
//! start screen's facts), Records only for one that noted any.

use std::net::SocketAddr;
use std::time::{Duration, Instant, SystemTime};

use crate::screen::{
    self, BOLD, Facts, HOST, INK, LABEL, MARGIN, Marks, ORANGE, RED, Rgb, SLATE, Style, TRACK,
    Text, UNDERLINE, YELLOW,
};
use crate::worker::rate;

use super::parts::{
    self, BoxTitle, GAP, MUTED, SAGE, SKY, Tile, TileBottom, accent, commas, dot_glyph, fmt_rate,
    footer_key, highlight_row, muted, paint, pointer_glyph, rule,
};
use super::ring::{Ending, Finished};

/// What a slot is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Idle,
    /// A request runs its prompt: it has generated nothing yet.
    Prefill,
    /// A request generates.
    Decode,
    /// An action (a slot save or restore, a residency reset) holds it.
    Held,
}

/// A slot as one frame copied it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) phase: Phase,
    /// The positions it holds.
    pub(crate) n_past: usize,
    /// The request it runs, and the tokens that request generated so far.
    pub(crate) task: u64,
    pub(crate) n_decoded: usize,
}

/// The server's state: serving, stopping, or ended by a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Ready,
    Stopping,
    Failed,
}

/// A copy of the server's state, taken for one frame.
#[derive(Clone)]
pub(crate) struct Now {
    pub(crate) status: Status,
    pub(crate) slots: Vec<Slot>,
    /// Each decoding slot's rate over the last frames ([`rates`]), tokens a
    /// second; empty on the first frame.
    pub(crate) rates: Vec<Option<f64>>,
    /// Requests waiting for a slot.
    pub(crate) queued: usize,
    /// The positions the slots can hold in all.
    pub(crate) room: usize,
    /// The prompt and generation throughput since start, tokens a second.
    pub(crate) prompt_rate: f64,
    pub(crate) decode_rate: f64,
    /// Prompt tokens the cache kept instead of evaluating, and prompt tokens
    /// evaluated, since start.
    pub(crate) cached: u64,
    pub(crate) evaluated: u64,
    /// The requests that ended, newest first.
    pub(crate) requests: Vec<Finished>,
}

/// Navigation and visual state held by the live view across frames.
#[derive(Clone, Default)]
pub(crate) struct ViewState {
    pub(crate) tab: usize,
    pub(crate) scroll: usize,
    pub(crate) req_selected: usize,
    /// Sequence id of the inspected request when scrolled off row 0, so new
    /// arrivals do not shift the breakdown onto an older request.
    pub(crate) req_pinned: Option<u64>,
    pub(crate) paused: bool,
    pub(crate) help: bool,
    pub(crate) tick: u64,
    pub(crate) log_follow: bool,
    pub(crate) decode_history: Vec<f64>,
    pub(crate) logs_count: usize,
    pub(crate) logs: Vec<String>,
    pub(crate) logs_dropped: usize,
    pub(crate) notice: Option<String>,
}

/// One rendered terminal frame together with its clamped navigation offsets.
pub(crate) struct Frame {
    pub(crate) ansi: String,
    pub(crate) scroll: usize,
    pub(crate) req_selected: usize,
    pub(crate) req_pinned: Option<u64>,
}

/// What the start fixed: the address, the model, whether requests need an
/// API key, when the view started, the record lines the start noted and the
/// screen's facts of them, the routes the Connect tab lists.
pub(crate) struct Fixed {
    pub(crate) addr: SocketAddr,
    pub(crate) model: String,
    pub(crate) keyed: bool,
    pub(crate) since: Instant,
    pub(crate) records: Vec<String>,
    pub(crate) facts: Option<Facts>,
    pub(crate) routes: Vec<(&'static str, &'static str)>,
}

/// A tab of the view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tab {
    Overview,
    Placement,
    Requests,
    Records,
    Logs,
    Connect,
}

impl Tab {
    fn name(self) -> &'static str {
        match self {
            Tab::Overview => "Overview",
            Tab::Placement => "Placement",
            Tab::Requests => "Requests",
            Tab::Records => "Records",
            Tab::Logs => "Logs",
            Tab::Connect => "Connect",
        }
    }
}

impl Fixed {
    /// The tabs that have something to show, in order.
    pub(crate) fn tabs(&self) -> Vec<Tab> {
        let placed = self
            .facts
            .as_ref()
            .is_some_and(|f| f.split.is_some() || f.rows.iter().any(|(l, _)| *l != "loaded"));
        [
            (Tab::Overview, true),
            (Tab::Placement, placed),
            (Tab::Requests, true),
            (Tab::Records, !self.records.is_empty()),
            (Tab::Logs, true),
            (Tab::Connect, true),
        ]
        .into_iter()
        .filter_map(|(t, there)| there.then_some(t))
        .collect()
    }

    pub(crate) fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Plain-text `curl` snippet for clipboard copy on the Connect tab,
    /// derived from [`screen::try_lines`] so the command has one owner.
    pub(crate) fn curl_command(&self) -> String {
        let plain = Style {
            color: false,
            truecolor: false,
            utf8: false,
        };
        screen::try_lines(&self.url(), false, plain)
            .into_iter()
            .map(|l| {
                let s = l.trim();
                let s = s.strip_prefix("$ ").unwrap_or(s);
                s.strip_suffix(" \\").unwrap_or(s).to_owned()
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The value of the start's fact row `label`, as shown.
    fn row(&self, label: &str, style: Style) -> Option<String> {
        let f = self.facts.as_ref()?;
        let (_, v) = f.rows.iter().find(|(l, _)| *l == label)?;
        Some(screen::plain(v, style))
    }
}

/// The widest the view draws, in columns.
const WIDEST: usize = 140;
/// The rows from which the header draws the animated hearth beside the title.
const TALL: usize = 24;
/// The Overview's column of bars beside its requests.
const BARS: usize = 42;
/// The Connect tab's column of endpoints beside its commands.
const ROUTES: usize = 44;
/// The narrowest column of the Placement tab's sections when two share a row.
const SECTION: usize = 36;
/// The rows the Overview tab lists of the requests that ended.
const RECENT: usize = 5;

/// The frame of `state.tab` at `columns` × `rows`, returning the ANSI frame
/// and clamped navigation offsets.
pub(crate) fn frame(
    now: &Now,
    fixed: &Fixed,
    state: &ViewState,
    style: Style,
    columns: usize,
    rows: usize,
) -> Frame {
    if columns < usize::from(screen::MIN_COLUMNS) || rows == 0 {
        return Frame {
            ansi: "\x1b[H\x1b[Jterminal too small\r\n".to_owned(),
            scroll: state.scroll,
            req_selected: state.req_selected,
            req_pinned: state.req_pinned,
        };
    }
    let tabs = fixed.tabs();
    let tab = tabs[state.tab.min(tabs.len() - 1)];
    let padded = columns > LABEL + MARGIN.len();
    let margin = if padded { MARGIN } else { "" };
    let full = columns.min(WIDEST);
    let right_pad = if columns >= 72 { MARGIN.len() } else { 0 };
    let inner = full.saturating_sub(margin.len() + right_pad);
    let fit = |lines: Vec<String>| -> Vec<String> {
        lines
            .into_iter()
            .flat_map(|l| {
                screen::wrap_painted(&format!("{margin}{l}"), columns, false)
                    .split('\n')
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .collect()
    };

    let tall = rows >= TALL && inner >= 48;
    let mut top = header(now, fixed, state, style, inner, tall);
    let log_badge = state.logs_count.max(state.logs.len());
    top.extend(tab_row(&tabs, tab, log_badge, style, inner));
    top.push(String::new());
    let mut top = fit(top);

    let (req_selected, req_pinned) = resolve_request_selection(&now.requests, state);

    let footer_hint = |pos: Option<(usize, usize, usize)>| -> Vec<String> {
        let tight = pos.is_some() && inner <= 84;
        let keys = if state.help {
            vec![
                footer_key("?", "close help", style),
                footer_key("Esc", "close help", style),
                footer_key("Ctrl+C", "stop", style),
            ]
        } else {
            let mut k = vec![footer_key(&format!("1-{}", tabs.len()), "views", style)];
            if !tight {
                k.push(footer_key(
                    if style.utf8 { "←→" } else { "h l" },
                    "tab",
                    style,
                ));
            }
            k.push(footer_key(
                if style.utf8 { "↑↓" } else { "j k" },
                if tab == Tab::Requests {
                    "select"
                } else {
                    "scroll"
                },
                style,
            ));
            match tab {
                Tab::Logs => k.push(footer_key(
                    "f",
                    if state.log_follow {
                        "unfollow"
                    } else {
                        "follow"
                    },
                    style,
                )),
                Tab::Connect => {
                    k.push(footer_key("c", "curl", style));
                    k.push(footer_key("C", "url", style));
                }
                _ => k.push(footer_key(
                    "p",
                    if state.paused { "resume" } else { "pause" },
                    style,
                )),
            }
            k.push(footer_key("?", "help", style));
            k.push(footer_key("q", "close", style));
            k
        };
        let mut out = vec![rule(inner, style)];
        let rows_of_keys = screen::key_rows_gap(&keys, inner, 2);
        if let Some((first, last, total)) = pos {
            let label = if tab == Tab::Requests && !state.help {
                format!("#{first} / {total}")
            } else {
                format!("{first}-{last} / {total}")
            };
            let range = paint(&label, &muted(style));
            if let Some((last_row, earlier)) = rows_of_keys.split_last() {
                out.extend(earlier.iter().map(|t| t.painted.clone()));
                out.extend(parts::spread(last_row, &range, inner));
            }
        } else {
            out.extend(rows_of_keys.into_iter().map(|t| t.painted));
        }
        fit(out)
    };

    let base_bottom = footer_hint(None);
    while top.len() + base_bottom.len() + 1 > rows && top.len() > 2 {
        top.remove(0);
    }
    let room = rows.saturating_sub(top.len() + base_bottom.len());

    let (body, scroll, total_for_bar, req_table_offset) = if state.help {
        let card = help_card(style, inner, room);
        let fitted = fit(card);
        (fitted, 0, 0, 0)
    } else if tab == Tab::Requests {
        let (lines, req_scroll, total_rows, header_rows) = requests(
            &now.requests,
            req_selected,
            state.scroll,
            room,
            style,
            inner,
        );
        (fit(lines), req_scroll, total_rows, header_rows)
    } else {
        let lines = fit(match tab {
            Tab::Overview => overview(now, fixed, state, style, inner),
            Tab::Placement => placement(fixed, style, inner),
            Tab::Records => records(fixed, style, inner),
            Tab::Logs => logs(state, style, inner),
            Tab::Connect => connect(fixed, style, inner),
            Tab::Requests => unreachable!("handled above"),
        });
        let max_scroll = lines.len().saturating_sub(room.max(1));
        let sc = if tab == Tab::Logs && state.log_follow {
            max_scroll
        } else {
            state.scroll.min(max_scroll)
        };
        let total = lines.len();
        (lines, sc, total, 0)
    };

    let (shown, pos) = if tab == Tab::Requests && !state.help {
        let mut s: Vec<String> = body.into_iter().take(room).collect();
        while s.len() < room {
            s.push(String::new());
        }
        if right_pad > 0 && req_table_offset < s.len() {
            let table_slice = &mut s[req_table_offset..];
            if total_for_bar > table_slice.len() {
                parts::with_scrollbar(table_slice, total_for_bar, scroll, full, style);
            }
        }
        let pos_range =
            (total_for_bar > 0).then_some((req_selected + 1, req_selected + 1, total_for_bar));
        (s, pos_range)
    } else {
        let ov = !state.help && body.len() > room && room > 0;
        let pos_range = ov.then(|| {
            let first = scroll + 1;
            let last = (scroll + room).min(body.len());
            (first, last, body.len())
        });
        let mut s: Vec<String> = body.iter().skip(scroll).take(room).cloned().collect();
        while s.len() < room {
            s.push(String::new());
        }
        if ov && right_pad > 0 {
            parts::with_scrollbar(&mut s, body.len(), scroll, full, style);
        }
        (s, pos_range)
    };

    let bottom = if pos.is_some() {
        let candidate = footer_hint(pos);
        if candidate.len() == base_bottom.len() {
            candidate
        } else {
            base_bottom
        }
    } else {
        base_bottom
    };

    let mut lines = top;
    lines.extend(shown);
    lines.extend(bottom);
    lines.truncate(rows.max(1));
    let mut out = String::from("\x1b[H");
    out.push_str(&lines.join("\x1b[K\n"));
    out.push_str("\x1b[K\x1b[J");
    Frame {
        ansi: out,
        scroll,
        req_selected,
        req_pinned,
    }
}

/// Resolves the selected request row: when pinned to an older request's
/// sequence id, follows that request across new arrivals; row 0 stays unpinned
/// so it follows the newest request.
fn resolve_request_selection(done: &[Finished], state: &ViewState) -> (usize, Option<u64>) {
    if done.is_empty() {
        return (0, None);
    }
    let idx = match state.req_pinned {
        Some(seq) => done
            .iter()
            .position(|f| f.seq == seq)
            .unwrap_or(done.len() - 1),
        None => state.req_selected.min(done.len() - 1),
    };
    let pinned = (idx > 0 && done[idx].seq > 0).then_some(done[idx].seq);
    (idx, pinned)
}

/// Each slot's rate from `before` to `after`, `took` apart: the tokens its
/// request generated in between, `None` for a slot that did not decode one
/// request in both.
pub(crate) fn rates(before: &[Slot], after: &[Slot], took: Duration) -> Vec<Option<f64>> {
    let secs = took.as_secs_f64();
    after
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let b = before.get(i)?;
            let same = b.phase == Phase::Decode && a.phase == Phase::Decode && b.task == a.task;
            #[allow(clippy::cast_precision_loss, reason = "a display rate to one decimal")]
            (same && a.n_decoded > b.n_decoded && secs > 0.0)
                .then(|| (a.n_decoded - b.n_decoded) as f64 / secs)
        })
        .collect()
}

/// Left-aligned hearth header: the 3-row mini furnace on the left (breathing
/// gently while slots generate, glowing embers while idle) beside the title,
/// model, status badge, seat, address, load time and live indicator.
fn header(
    now: &Now,
    fixed: &Fixed,
    state: &ViewState,
    style: Style,
    inner: usize,
    tall: bool,
) -> Vec<String> {
    let dot = Marks::of(style).dot;
    let active = now
        .slots
        .iter()
        .any(|s| matches!(s.phase, Phase::Prefill | Phase::Decode));
    let (badge_word, badge_bg) = match now.status {
        Status::Ready => ("READY", SAGE),
        Status::Stopping => ("STOPPING", ORANGE),
        Status::Failed => ("FAILED", RED),
    };
    let live_color = match now.status {
        Status::Failed => RED,
        Status::Stopping => ORANGE,
        Status::Ready if active => YELLOW,
        Status::Ready => SAGE,
    };

    let build_text_rows = |w: usize| -> Vec<String> {
        let mut title = paint(
            "BLOOMERY",
            &format!("{}{}", style.code(BOLD), style.fg(YELLOW)),
        );
        title.push("  ", "");
        title.push(&screen::plain(&fixed.model, style), style.code(BOLD));

        let mut right_top = paint(
            &format!("up {} {dot} ", uptime(fixed.since.elapsed())),
            &muted(style),
        );
        if state.paused {
            let mark = format!("{} PAUSED", dot_glyph(true, style));
            right_top.push(&mark, &format!("{}{}", style.code(BOLD), style.fg(ORANGE)));
        } else {
            let live_mark = format!("{} LIVE", dot_glyph(true, style));
            right_top.push(
                &live_mark,
                &format!("{}{}", style.code(BOLD), style.fg(live_color)),
            );
        }

        let mut status = screen::badge_with(badge_word, badge_bg, style);
        if let Some(f) = &fixed.facts {
            status.push("  ", "");
            status.push(&screen::plain(&f.seat, style), style.code(BOLD));
        }
        status.push("  ", "");
        status.push(
            &fixed.url(),
            &format!(
                "{}{}{}",
                style.code(BOLD),
                style.code(UNDERLINE),
                style.fg(YELLOW)
            ),
        );

        let right_bottom = if let Some(msg) = &state.notice {
            let check = if style.utf8 { "✓" } else { "*" };
            paint(
                &format!("{check} {msg}"),
                &format!("{}{}", style.code(BOLD), style.fg(SAGE)),
            )
        } else {
            fixed
                .row("loaded", style)
                .map(|l| paint(&format!("loaded {l}"), &muted(style)))
                .unwrap_or_default()
        };

        let mut rows = parts::spread(&title, &right_top, w);
        rows.extend(parts::spread(&status, &right_bottom, w));
        rows
    };

    if !tall {
        let mut rows = build_text_rows(inner);
        rows.push(String::new());
        return rows;
    }

    let furnace = screen::blocks(&screen::hearth_state(active, state.tick), style);
    let fw = 5usize;
    let gap = 2usize;
    let rw = inner.saturating_sub(fw + gap);
    let text_rows = build_text_rows(rw);
    let total_rows = furnace.len().max(text_rows.len());
    let mut out = Vec::with_capacity(total_rows + 1);
    for i in 0..total_rows {
        let f_line = furnace.get(i).map_or("", String::as_str);
        let pad = " ".repeat((fw + gap).saturating_sub(parts::shown(f_line)));
        match text_rows.get(i) {
            Some(r) => out.push(format!("{f_line}{pad}{r}")),
            None => out.push(f_line.to_owned()),
        }
    }
    // Always keep one breathing line below the furnace base before the tab pills.
    out.push(String::new());
    out
}

/// The tabs in rows of `inner` columns, the open one highlighted cleanly over
/// a calm border rule.
fn tab_row(tabs: &[Tab], open: Tab, log_count: usize, style: Style, inner: usize) -> Vec<String> {
    let mut rows = vec![Text::default()];
    for (i, t) in tabs.iter().enumerate() {
        let num = format!("{}", i + 1);
        let name = if *t == Tab::Logs && log_count > 0 {
            format!("Logs ({log_count})")
        } else {
            t.name().to_owned()
        };
        let chip = match (*t == open, style.color) {
            (true, true) => {
                let on = format!("{}{}{}", style.bg(YELLOW), style.fg(INK), style.code(BOLD));
                paint(&format!(" {num} {name} "), &on)
            }
            (true, false) => paint(&format!("[{num} {name}]"), ""),
            (false, true) => {
                let mut c = paint(&format!(" {num} "), &muted(style));
                c.push(&format!("{name} "), "");
                c
            }
            (false, false) => paint(&format!(" {num} {name} "), ""),
        };
        let at = rows.last().map_or(0, |r| screen::width(&r.shown));
        if at > 0 && at + 1 + screen::width(&chip.shown) > inner {
            rows.push(Text::default());
        } else if at > 0
            && let Some(row) = rows.last_mut()
        {
            row.push(" ", "");
        }
        if let Some(row) = rows.last_mut() {
            row.append(&chip);
        }
    }
    let mut out: Vec<String> = rows.into_iter().map(|r| r.painted).collect();
    out.push(rule(inner, style));
    out
}

/// The seat's states, the metric tiles (with decode sparkline), the per-slot
/// live telemetry panel, and the experts bar beside recent requests.
fn overview(
    now: &Now,
    fixed: &Fixed,
    state: &ViewState,
    style: Style,
    inner: usize,
) -> Vec<String> {
    let mut out = seat(now, fixed, style, inner);
    out.push(String::new());
    out.extend(parts::tiles(&tiles(now, fixed, state, style), inner, style));
    if !now.slots.is_empty() {
        out.push(String::new());
        out.extend(slots_panel(now, style, inner));
    }
    out.push(String::new());
    let exp = expert_bar(fixed, style, BARS);
    let recent_w = if !exp.is_empty() && inner >= BARS + GAP + 60 {
        inner - BARS - GAP
    } else {
        inner
    };
    let table = recent(&now.requests, recent_w, style);
    let wide = table.iter().map(|l| parts::shown(l)).max().unwrap_or(0);
    if !exp.is_empty() && inner >= BARS + GAP + wide {
        out.extend(parts::beside(&exp, BARS, &table));
    } else if !exp.is_empty() {
        out.extend(expert_bar(fixed, style, inner));
        out.push(String::new());
        out.extend(recent(&now.requests, inner, style));
    } else {
        out.extend(table);
    }
    out
}

/// Live per-slot telemetry inside a rounded titled card: each slot's phase,
/// context utilization bar, generated token count, and real-time decode rate.
fn slots_panel(now: &Now, style: Style, w: usize) -> Vec<String> {
    let dot = Marks::of(style).dot;
    let inside = w.saturating_sub(4).max(1);
    let n_slots = now.slots.len().max(1);
    let active_n = now
        .slots
        .iter()
        .filter(|s| !matches!(s.phase, Phase::Idle))
        .count();
    let held: usize = now.slots.iter().map(|s| s.n_past).sum();
    let slot_cap = (now.room / n_slots).max(1);
    let pct = percent(held as u64, now.room as u64)
        .map(|p| format!(" ({p})"))
        .unwrap_or_default();
    let right_tag = format!(
        "{active_n}/{n_slots} active {dot} ctx {} / {}{pct}",
        commas(held as u64),
        commas(now.room as u64)
    );

    // Show active slots first, capping visible rows at 6 so large pools stay tidy.
    let mut order: Vec<usize> = (0..now.slots.len()).collect();
    if order.len() > 6 {
        order.sort_by_key(|&i| matches!(now.slots[i].phase, Phase::Idle));
    }
    let shown_count = order.len().min(6);
    let hidden = order.len().saturating_sub(shown_count);
    let cap_str = commas(slot_cap as u64);
    let count_w = cap_str.len();

    let dim = muted(style);
    let mut lines = Vec::with_capacity(shown_count + usize::from(hidden > 0));
    for &idx in &order[..shown_count] {
        let s = now.slots[idx];
        let r = now.rates.get(idx).copied().flatten();
        let (phase_label, phase_color, active) = match s.phase {
            Phase::Decode => ("DECODE ", YELLOW, true),
            Phase::Prefill => ("PREFILL", ORANGE, true),
            Phase::Held => ("HELD   ", ORANGE, true),
            Phase::Idle => ("IDLE   ", MUTED, false),
        };
        let mut row = paint(&format!("#{idx:<2} "), &dim);
        let g = dot_glyph(active, style);
        if style.color {
            let pcode = if active {
                format!("{}{}", style.code(BOLD), style.fg(phase_color))
            } else {
                dim.clone()
            };
            row.push(g, &style.fg(phase_color));
            row.push(&format!(" {phase_label}"), &pcode);
        } else {
            row.push(&format!("{g} {phase_label}"), "");
        }

        let past_str = commas(s.n_past as u64);
        let ctx_label = format!("  {past_str:>count_w$} / {cap_str}");
        row.push(&ctx_label, if s.n_past > 0 { "" } else { &dim });

        let pct_str = percent(s.n_past as u64, slot_cap as u64)
            .map_or_else(|| "  0.0%".to_owned(), |p| format!("{p:>6}"));
        let out_str = match s.phase {
            Phase::Decode => format!("{:>6} out", commas(s.n_decoded as u64)),
            Phase::Prefill => format!("{:>10}", "prompt"),
            Phase::Held => format!("{:>10}", "held"),
            Phase::Idle => format!("{:>10}", "-"),
        };
        let rate_str = match (s.phase, r) {
            (Phase::Decode, Some(tps_v)) => format!("{:>6} t/s", fmt_rate(tps_v)),
            (Phase::Decode | Phase::Prefill, None) => format!("{:>10}", "running"),
            _ => format!("{:>10}", "-"),
        };

        let fixed_tail = 2 + screen::width(&pct_str) + 2 + 10 + 2 + 10;
        let used_head = screen::width(&row.shown);
        if inside > used_head + fixed_tail + 8 {
            let bar_w = inside - used_head - fixed_tail - 2;
            let bar_color = match s.phase {
                Phase::Decode => YELLOW,
                Phase::Prefill | Phase::Held => ORANGE,
                Phase::Idle if s.n_past > 0 => SLATE,
                Phase::Idle => TRACK,
            };
            row.push("  ", "");
            row.append(&parts::meter(
                s.n_past as u64,
                slot_cap as u64,
                bar_w,
                bar_color,
                style,
            ));
        }
        row.push(&format!("  {pct_str}"), &dim);
        row.push(
            &format!("  {out_str}"),
            if s.phase == Phase::Decode { "" } else { &dim },
        );
        let rate_code = if r.is_some() && style.color {
            format!("{}{}", style.code(BOLD), style.fg(YELLOW))
        } else {
            dim.clone()
        };
        row.push(&format!("  {rate_str}"), &rate_code);
        lines.push(row.painted);
    }
    if hidden > 0 {
        lines.push(paint(&format!("+{hidden} more idle slots"), &muted(style)).painted);
    }
    parts::boxed_titled(
        &lines,
        Some(BoxTitle {
            left: "Slots",
            right: Some(&right_tag),
            color: Some(ORANGE),
        }),
        w,
        style,
    )
}

/// The seat's states in a row, with semantic status dots so Decode, Prefill,
/// Queued, Idle and Fault read apart at a glance; placement at the right end.
fn seat(now: &Now, fixed: &Fixed, style: Style, inner: usize) -> Vec<String> {
    let many = now.slots.len() > 1;
    let busy = now
        .slots
        .iter()
        .any(|s| matches!(s.phase, Phase::Prefill | Phase::Decode | Phase::Held));
    let mut chips: Vec<(String, bool, Rgb, bool)> = Vec::new();
    for (name, phase, color) in [
        ("Decode", Phase::Decode, YELLOW),
        ("Prefill", Phase::Prefill, ORANGE),
        ("Held", Phase::Held, ORANGE),
        ("Idle", Phase::Idle, if busy { MUTED } else { SAGE }),
    ] {
        let n = now.slots.iter().filter(|s| s.phase == phase).count();
        if phase == Phase::Held && n == 0 {
            continue;
        }
        let label = if many && n > 0 {
            format!("{name} {n}")
        } else {
            name.to_owned()
        };
        let emphasize = n > 0 && !(phase == Phase::Idle && busy);
        chips.push((label, n > 0, color, emphasize));
    }
    let queued = match now.queued {
        0 => "Queued".to_owned(),
        n => format!("Queued {n}"),
    };
    chips.push((queued, now.queued > 0, SKY, now.queued > 0));
    chips.push((
        "Fault".to_owned(),
        now.status == Status::Failed,
        RED,
        now.status == Status::Failed,
    ));

    let mut row = paint("Seat", &accent(style));
    for (label, on, c, bold) in chips {
        row.push("  ", "");
        let glyph = dot_glyph(on, style);
        if on {
            let dot_code = if style.color {
                style.fg(c)
            } else {
                String::new()
            };
            let text_code = if bold {
                format!("{}{}", style.code(BOLD), style.fg(c))
            } else {
                muted(style)
            };
            if style.color {
                row.push(glyph, &dot_code);
                row.push(&format!(" {label}"), &text_code);
            } else {
                row.push(&format!("[{label}]"), "");
            }
        } else {
            row.push(&format!("{glyph} {label}"), &muted(style));
        }
    }
    let place = fixed
        .row("place", style)
        .map(|p| paint(&format!("place {p}"), &muted(style)))
        .unwrap_or_default();
    parts::spread(&row, &place, inner)
}

/// The tiles there are numbers for: decode (with live sparkline) and prefill,
/// the card's memory, the host's and the tier card's experts, the prompt
/// cache, the NVMe tier.
fn tiles(now: &Now, fixed: &Fixed, state: &ViewState, style: Style) -> Vec<Tile> {
    let dot = Marks::of(style).dot;
    let decoding: Vec<f64> = now.rates.iter().flatten().copied().collect();
    let last = now.requests.first().map(|f| &f.timings);
    let (value, unit, tag, note, value_color) = match (decoding.len(), last) {
        (0, Some(t)) if t.predicted_n > 0 => (
            fmt_rate(rate(t.predicted_n as u64, t.predicted_ms)),
            " tok/s".to_owned(),
            Some("last".to_owned()),
            if now.decode_rate > 0.0 {
                format!("last request {dot} {} avg", fmt_rate(now.decode_rate))
            } else {
                "last request".to_owned()
            },
            None,
        ),
        (0, _) => (
            "idle".to_owned(),
            String::new(),
            None,
            "no request has ended".to_owned(),
            Some(MUTED),
        ),
        (n, _) => (
            fmt_rate(decoding.iter().sum::<f64>()),
            " tok/s".to_owned(),
            Some(if n == 1 {
                "now".to_owned()
            } else {
                format!("{n} slots")
            }),
            if now.decode_rate > 0.0 {
                format!("live {dot} {} avg", fmt_rate(now.decode_rate))
            } else {
                "live".to_owned()
            },
            Some(YELLOW),
        ),
    };
    let decode_bottom = if !state.decode_history.is_empty() {
        Some(TileBottom::Sparkline(state.decode_history.clone(), YELLOW))
    } else {
        Some(TileBottom::Meter(0, 1, TRACK))
    };
    let mut out = vec![Tile {
        title: "Decode",
        tag,
        value,
        unit,
        note,
        bottom: decode_bottom,
        value_color,
    }];

    let prompted = now.cached.saturating_add(now.evaluated);
    let prompt = now
        .requests
        .iter()
        .map(|f| &f.timings)
        .find(|t| t.prompt_n > 0 && t.prompt_ms > 0.0);
    let (value, unit, tag, note, value_color) = match prompt {
        Some(t) => (
            fmt_rate(rate(t.prompt_n as u64, t.prompt_ms)),
            " tok/s".to_owned(),
            Some(format!("{} tok", commas(t.prompt_n as u64))),
            if now.prompt_rate > 0.0 {
                format!("last prompt {dot} {} avg", fmt_rate(now.prompt_rate))
            } else {
                "last prompt".to_owned()
            },
            Some(ORANGE),
        ),
        None => (
            "none yet".to_owned(),
            String::new(),
            None,
            "no prompt has run".to_owned(),
            Some(MUTED),
        ),
    };
    let prefill_bottom = if prompted > 0 {
        Some(TileBottom::Meter(now.evaluated, prompted, ORANGE))
    } else {
        Some(TileBottom::Meter(0, 1, TRACK))
    };
    out.push(Tile {
        title: "Prefill",
        tag,
        value,
        unit,
        note,
        bottom: prefill_bottom,
        value_color,
    });

    let facts = fixed.facts.as_ref();
    let sizes = facts.map(|f| f.sizes).unwrap_or_default();
    let split = facts.and_then(|f| f.split);
    if let Some(resident) = sizes.resident {
        let (value, unit, tag) = match sizes.card_total {
            Some(t) => {
                let res_num = screen::gib(resident);
                let res_short = res_num.strip_suffix(" GiB").unwrap_or(&res_num).to_owned();
                (
                    res_short,
                    format!(" / {}", screen::gib(t)),
                    percent(resident, t),
                )
            }
            None => (screen::gib(resident), String::new(), None),
        };
        out.push(Tile {
            title: "Card memory",
            tag,
            value,
            unit,
            note: split.map_or_else(
                || "resident".to_owned(),
                |s| format!("{} experts resident", commas(s.card)),
            ),
            bottom: sizes
                .card_total
                .map(|t| TileBottom::Meter(resident, t, YELLOW)),
            value_color: None,
        });
    }
    if let Some(s) = split {
        let total = s.card.saturating_add(s.tier).saturating_add(s.host);
        out.push(Tile {
            title: "Host experts",
            tag: percent(s.host, total),
            value: commas(s.host),
            unit: " experts".to_owned(),
            note: sizes.host.map_or_else(
                || format!("of {} total", commas(total)),
                |b| format!("{} in RAM", screen::gib(b)),
            ),
            bottom: Some(TileBottom::Meter(s.host, total, HOST)),
            value_color: None,
        });
        if s.tier > 0 {
            out.push(Tile {
                title: "Tier card",
                tag: percent(s.tier, total),
                value: commas(s.tier),
                unit: " experts".to_owned(),
                note: format!("of {} total", commas(total)),
                bottom: Some(TileBottom::Meter(s.tier, total, RED)),
                value_color: None,
            });
        }
    }

    let cache_pct = percent(now.cached, prompted);
    out.push(Tile {
        title: "Prompt cache",
        tag: cache_pct,
        value: commas(now.cached),
        unit: " reused".to_owned(),
        note: match sizes.cache_ram {
            Some(0) => "no prompt cache".to_owned(),
            Some(r) => format!("{} in RAM", screen::gib(r)),
            None => "prompt tokens since start".to_owned(),
        },
        bottom: Some(if prompted > 0 {
            TileBottom::Meter(now.cached, prompted, SKY)
        } else {
            TileBottom::Meter(0, 1, TRACK)
        }),
        value_color: (now.cached > 0).then_some(SKY),
    });

    if let (Some(paged), Some(note)) = (sizes.paged, fixed.row("nvme", style)) {
        let (value, unit, value_color) = match paged {
            0 => ("off".to_owned(), String::new(), Some(MUTED)),
            p => (screen::gib(p), " paged".to_owned(), Some(ORANGE)),
        };
        out.push(Tile {
            title: "NVMe tier",
            tag: None,
            value,
            unit,
            note,
            bottom: Some(TileBottom::Meter(0, 1, TRACK)),
            value_color,
        });
    }
    out
}

/// Where the plan put the routed experts, a label line over a heat bar `w`
/// cells wide.
fn expert_bar(fixed: &Fixed, style: Style, w: usize) -> Vec<String> {
    let dot = Marks::of(style).dot;
    let Some(s) = fixed.facts.as_ref().and_then(|f| f.split) else {
        return Vec::new();
    };
    let Some(cells) = screen::expert_cells(s, w, style) else {
        return Vec::new();
    };
    let total = s.card.saturating_add(s.tier).saturating_add(s.host);
    let shares: Vec<String> = [("card", s.card), ("tier", s.tier), ("host", s.host)]
        .into_iter()
        .filter(|&(_, n)| n > 0)
        .filter_map(|(name, n)| Some(format!("{name} {}", percent(n, total)?)))
        .collect();
    let experts = paint("Experts", &accent(style));
    let share_text = paint(&shares.join(&format!(" {dot} ")), &muted(style));
    let mut out = parts::spread(&experts, &share_text, w);
    out.push(cells.painted);
    out
}

/// A value of a request that ended, as a table's column shows it.
#[derive(Clone, Copy)]
enum Cell {
    Time,
    Status,
    Prompt,
    Reused,
    Output,
    Prefill,
    Decode,
    Engine,
}

/// Semantic colour of how a request ended.
fn ending_color(ending: Ending) -> Rgb {
    match ending {
        Ending::Done("stop") => SAGE,
        Ending::Done(_) => ORANGE,
        Ending::ClientClosed | Ending::EngineError | Ending::Error => RED,
        Ending::Stopped => MUTED,
    }
}

/// `done` as a table of `cols` under dimmed column titles and a calm hairline
/// rule, with semantic status dots and optional cursor highlight.
fn table(
    done: &[Finished],
    cols: &[(&str, usize, Cell)],
    rule_w: usize,
    selected: Option<usize>,
    style: Style,
) -> Vec<String> {
    let place = |text: &str, w: usize, cell: Cell| match cell {
        Cell::Time | Cell::Status => format!("{text:<w$}"),
        _ => format!("{text:>w$}"),
    };
    let pointer_prefix = selected.is_some();
    let mut head = Text::default();
    if pointer_prefix {
        head.push("  ", "");
    }
    for (i, &(title, w, cell)) in cols.iter().enumerate() {
        let gap = if i > 0 { "  " } else { "" };
        head.push(&format!("{gap}{}", place(title, w, cell)), &muted(style));
    }
    let span = screen::width(&head.shown).max(rule_w);
    let mut out = vec![head.painted, rule(span, style)];
    let dim = muted(style);
    for (row_idx, f) in done.iter().enumerate() {
        let is_sel = selected == Some(row_idx);
        let t = &f.timings;
        let mut row = Text::default();
        if pointer_prefix {
            if is_sel {
                row.push(
                    &format!("{} ", pointer_glyph(style)),
                    &format!("{}{}", style.code(BOLD), style.fg(YELLOW)),
                );
            } else {
                row.push("  ", "");
            }
        }
        for (i, &(_, w, cell)) in cols.iter().enumerate() {
            if i > 0 {
                row.push("  ", "");
            }
            match cell {
                Cell::Time => row.push(
                    &place(&clock(f.at), w, cell),
                    if is_sel { "" } else { &dim },
                ),
                Cell::Status => {
                    let c = ending_color(f.ending);
                    let raw = f.ending.as_str();
                    if style.color {
                        let glyph = dot_glyph(!matches!(f.ending, Ending::Stopped), style);
                        let label = format!("{glyph} {raw}");
                        let pad = w.saturating_sub(screen::width(&label));
                        row.push(glyph, &style.fg(c));
                        row.push(&format!(" {raw}{}", " ".repeat(pad)), &style.fg(c));
                    } else {
                        row.push(&place(raw, w, cell), "");
                    }
                }
                Cell::Prompt => row.push(&place(&commas(t.n_prompt as u64), w, cell), ""),
                Cell::Reused => {
                    let code = if t.cache_n > 0 && style.color {
                        style.fg(SKY)
                    } else {
                        dim.clone()
                    };
                    row.push(&place(&commas(t.cache_n as u64), w, cell), &code);
                }
                Cell::Output => row.push(&place(&commas(t.predicted_n as u64), w, cell), ""),
                Cell::Prefill => row.push(&place(&tps(t.prompt_n, t.prompt_ms), w, cell), ""),
                Cell::Decode => {
                    let text = tps(t.predicted_n, t.predicted_ms);
                    let code = if text != "-" && style.color {
                        format!("{}{}", style.code(BOLD), style.fg(YELLOW))
                    } else {
                        dim.clone()
                    };
                    row.push(&place(&text, w, cell), &code);
                }
                Cell::Engine => row.push(
                    &place(&secs(t.cache_ms + t.prompt_ms + t.predicted_ms), w, cell),
                    if is_sel { "" } else { &dim },
                ),
            }
        }
        if is_sel {
            out.push(highlight_row(&row.painted, span, style));
        } else {
            out.push(row.painted);
        }
    }
    out
}

/// `n` tokens over `ms` as a rate to one decimal, `-` for none.
fn tps(n: usize, ms: f64) -> String {
    let r = rate(n as u64, ms);
    if r > 0.0 { fmt_rate(r) } else { "-".to_owned() }
}

/// `ms` in seconds to one decimal.
fn secs(ms: f64) -> String {
    format!("{:.1} s", ms / 1e3)
}

/// The last [`RECENT`] requests that ended, under their heading.
fn recent(done: &[Finished], w: usize, style: Style) -> Vec<String> {
    let mut out = vec![paint("Recent requests", &accent(style)).painted];
    if done.is_empty() {
        out.push(paint("no request has ended yet", &muted(style)).painted);
        return out;
    }
    out.extend(table(
        &done[..done.len().min(RECENT)],
        &[
            ("TIME", 8, Cell::Time),
            ("STATUS", 15, Cell::Status),
            ("PROMPT", 7, Cell::Prompt),
            ("REUSED", 7, Cell::Reused),
            ("OUTPUT", 7, Cell::Output),
            ("TOK/S", 7, Cell::Decode),
            ("TOTAL", 7, Cell::Engine),
        ],
        w,
        None,
        style,
    ));
    out
}

/// Interactive Requests view: summary header, pinned breakdown card for the
/// selected request at the top, and a scrollable cursor-highlighted request
/// table below. Returns `(lines, clamped_scroll, total_requests, table_start_row)`.
fn requests(
    done: &[Finished],
    selected: usize,
    scroll: usize,
    room: usize,
    style: Style,
    inner: usize,
) -> (Vec<String>, usize, usize, usize) {
    let dot = Marks::of(style).dot;
    let mut summary = paint("Requests", &accent(style));
    if done.is_empty() {
        summary.push("  no request has ended yet", &muted(style));
        return (vec![summary.painted], 0, 0, 0);
    }
    let count = |keep: &dyn Fn(Ending) -> bool| done.iter().filter(|f| keep(f.ending)).count();
    let counts = [
        (count(&|e| matches!(e, Ending::Done(_))), "done", SAGE),
        (
            count(&|e| e == Ending::ClientClosed),
            "closed by client",
            RED,
        ),
        (
            count(&|e| matches!(e, Ending::EngineError | Ending::Error)),
            "failed",
            RED,
        ),
        (count(&|e| e == Ending::Stopped), "stopped", MUTED),
    ];
    summary.push(&format!("  last {}: ", done.len()), &muted(style));
    let mut first = true;
    for (n, what, c) in counts {
        if n == 0 {
            continue;
        }
        if !first {
            summary.push(&format!(" {dot} "), &muted(style));
        }
        first = false;
        summary.push(&format!("{n} {what}"), &style.fg(c));
    }

    let sel = selected.min(done.len() - 1);
    let mut out = vec![summary.painted, String::new()];
    out.extend(request_detail(sel, &done[sel], style, inner));
    out.push(String::new());

    // Keep the selected row visible inside the remaining viewport rows.
    let table_start_row = out.len() + 2;
    let table_room = room.saturating_sub(table_start_row).max(1);
    let mut win_start = scroll.min(done.len().saturating_sub(table_room));
    if sel < win_start {
        win_start = sel;
    } else if sel >= win_start + table_room {
        win_start = sel + 1 - table_room;
    }
    let win_end = (win_start + table_room).min(done.len());
    out.extend(table(
        &done[win_start..win_end],
        &[
            ("TIME", 8, Cell::Time),
            ("PROMPT", 7, Cell::Prompt),
            ("REUSED", 7, Cell::Reused),
            ("OUTPUT", 7, Cell::Output),
            ("PREFILL T/S", 11, Cell::Prefill),
            ("DECODE T/S", 10, Cell::Decode),
            ("ENGINE", 8, Cell::Engine),
            ("STATUS", 15, Cell::Status),
        ],
        inner,
        Some(sel - win_start),
        style,
    ));
    (out, win_start, done.len(), table_start_row)
}

/// The selected request's engine time split into cache lookup, prefill and
/// decode, as a crisp stacked bar with percentages inside a rounded titled box.
fn request_detail(index: usize, f: &Finished, style: Style, w: usize) -> Vec<String> {
    let inside = w.saturating_sub(4).max(1);
    let dot = Marks::of(style).dot;
    let t = &f.timings;
    let total_ms = t.cache_ms + t.prompt_ms + t.predicted_ms;
    let label = if index == 0 {
        format!("Latest {} {dot} {}", clock(f.at), f.ending.as_str())
    } else {
        format!(
            "Selected #{} {dot} {} {dot} {}",
            index + 1,
            clock(f.at),
            f.ending.as_str()
        )
    };
    let title_right = format!("engine {}", secs(total_ms));
    let mut lines = Vec::new();
    let glyphs = match (style.utf8, style.color) {
        (true, true) => ["█", "█", "█"],
        (true, false) => ["░", "▓", "█"],
        (false, _) => [".", "=", "#"],
    };
    let spans = [
        (t.cache_ms, SKY, "cache lookup".to_owned()),
        (
            t.prompt_ms,
            ORANGE,
            format!("prefill {} new", commas(t.prompt_n as u64)),
        ),
        (
            t.predicted_ms,
            YELLOW,
            format!("decode {} tok", commas(t.predicted_n as u64)),
        ),
    ];
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a share of a bar: whole microseconds, a negative time as none"
    )]
    let micros = spans.each_ref().map(|(ms, ..)| (ms.max(0.0) * 1e3) as u64);
    let total_us: u64 = micros.iter().copied().sum();
    if let Some(cells) = screen::bar_cells(micros, inside) {
        let mut bar = Text::default();
        for ((n, glyph), (_, c, _)) in cells.iter().zip(glyphs).zip(&spans) {
            bar.push(&glyph.repeat(*n), &style.fg(*c));
        }
        lines.push(bar.painted);
    }
    let legend: Vec<Text> = spans
        .iter()
        .zip(glyphs)
        .zip(micros)
        .map(|(((ms, c, what), glyph), us)| {
            let mut l = paint(glyph, &style.fg(*c));
            l.push(&format!(" {what} "), "");
            let share = percent(us, total_us)
                .map(|p| format!(" ({p})"))
                .unwrap_or_default();
            l.push(&format!("{}{share}", secs(*ms)), &muted(style));
            l
        })
        .collect();
    lines.extend(
        screen::key_rows(&legend, inside)
            .into_iter()
            .map(|l| l.painted),
    );
    let said = format!(
        "{} of {} prompt tokens came from the prompt cache and {} ran through prefill.",
        commas(t.cache_n as u64),
        commas(t.n_prompt as u64),
        commas(t.prompt_n as u64),
    );
    lines.extend(
        screen::wrap(&said, inside, Marks::of(style).dot)
            .iter()
            .map(|l| paint(l, &muted(style)).painted),
    );
    parts::boxed_titled(
        &lines,
        Some(BoxTitle {
            left: &label,
            right: Some(&title_right),
            color: Some(ORANGE),
        }),
        w,
        style,
    )
}

/// Where the plan put the routed experts as one bar across the width, a
/// legend, then the start's sections in rounded titled cards side by side.
fn placement(fixed: &Fixed, style: Style, inner: usize) -> Vec<String> {
    let Some(f) = &fixed.facts else {
        return Vec::new();
    };
    let dot = Marks::of(style).dot;
    let mut out = Vec::new();
    if let Some(s) = f.split
        && let Some(cells) = screen::expert_cells(s, inner, style)
    {
        let total = s.card.saturating_add(s.tier).saturating_add(s.host);
        let head = paint("Where the plan put the routed experts", &accent(style));
        let place = fixed
            .row("place", style)
            .map(|p| format!("place {p} {dot} "))
            .unwrap_or_default();
        let right = paint(&format!("{place}{} experts", commas(total)), &muted(style));
        out.extend(parts::spread(&head, &right, inner));
        out.push(cells.painted);
        let mut legend: Vec<Text> = screen::parts(style)
            .into_iter()
            .zip([("card", s.card), ("tier card", s.tier), ("host", s.host)])
            .map(|((glyph, _, c), (name, n))| {
                if n == 0 {
                    return paint(&format!("{glyph} {name} none"), &muted(style));
                }
                let mut l = paint(glyph, &style.fg(c));
                let share = percent(n, total).map(|p| format!(" ({p})"));
                l.push(
                    &format!(" {name} {}{}", commas(n), share.unwrap_or_default()),
                    "",
                );
                l
            })
            .collect();
        legend.extend(f.sizes.paged.map(|p| match p {
            0 => paint("nvme none", &muted(style)),
            p => paint(&format!("nvme {} paged", screen::gib(p)), ""),
        }));
        out.extend(
            screen::key_rows(&legend, inner)
                .into_iter()
                .map(|l| l.painted),
        );
    }
    let two = inner >= 2 * SECTION + GAP;
    let cw = if two { (inner - GAP) / 2 } else { inner };
    let inside = cw.saturating_sub(4).max(1);
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (name, values) in &f.sections {
        let side = if two && ["nvme", "context"].contains(name) {
            &mut right
        } else {
            &mut left
        };
        if !side.is_empty() {
            side.push(String::new());
        }
        let mut rows = Vec::new();
        for (label, value) in values {
            let value = screen::plain(value, style);
            rows.extend(
                screen::row_lines(label, &value, inside, style, dot)
                    .into_iter()
                    .map(|t| t.painted),
            );
        }
        side.extend(parts::boxed_titled(
            &rows,
            Some(BoxTitle {
                left: name,
                right: None,
                color: Some(ORANGE),
            }),
            cw,
            style,
        ));
    }
    if !left.is_empty() || !right.is_empty() {
        out.push(String::new());
    }
    out.extend(parts::beside(&left, cw, &right));
    if let Some(unread) = fixed.row("unread", style) {
        out.push(String::new());
        out.extend(
            screen::row_lines("unread", &unread, inner, style, dot)
                .into_iter()
                .map(|t| t.painted),
        );
    }
    out
}

/// Syntax-highlights a structured startup record line: bold `ORANGE` kind,
/// muted `SKY` keys before `=`, and bright values.
fn paint_record(piece: &str, is_first: bool, kind_len: usize, style: Style) -> String {
    if !style.color {
        return piece.to_owned();
    }
    let mut out = Text::default();
    let rest = if is_first && kind_len > 0 && kind_len <= piece.len() {
        let (head, tail) = piece.split_at(kind_len);
        out.push(head, &format!("{}{}", style.code(BOLD), style.fg(ORANGE)));
        tail
    } else {
        piece
    };
    let mut first_tok = true;
    for tok in rest.split(' ') {
        if !first_tok {
            out.push(" ", "");
        }
        first_tok = false;
        if let Some((k, v)) = tok.split_once('=')
            && !k.is_empty()
            && k.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            out.push(k, &style.fg(SKY));
            out.push("=", &muted(style));
            out.push(v, "");
        } else if tok.starts_with("http://") || tok.starts_with("https://") {
            out.push(tok, &style.fg(YELLOW));
        } else {
            out.push(tok, "");
        }
    }
    out.painted
}

/// The record lines the start printed, syntax-highlighted inside a rounded
/// titled box.
fn records(fixed: &Fixed, style: Style, inner: usize) -> Vec<String> {
    let inside = inner.saturating_sub(4).max(1);
    let dot = Marks::of(style).dot;
    let mut lines = Vec::new();
    for r in &fixed.records {
        let r = screen::plain(r, style);
        let kind = r.split(' ').next().map_or(0, str::len);
        let cont_w = inside.saturating_sub(2).max(1);
        for (i, piece) in screen::wrap(&r, if kind > 0 { inside } else { cont_w }, dot)
            .into_iter()
            .enumerate()
        {
            if i == 0 {
                lines.push(paint_record(&piece, true, kind, style));
            } else {
                let indented = format!("  {}", paint_record(&piece, false, 0, style));
                lines.push(indented);
            }
        }
    }
    let count_tag = format!("{} lines, as printed on stderr", fixed.records.len());
    parts::boxed_titled(
        &lines,
        Some(BoxTitle {
            left: "Records",
            right: Some(&count_tag),
            color: Some(ORANGE),
        }),
        inner,
        style,
    )
}

/// Live stderr captured while the view is open, with line numbers, subtle
/// severity coloring and auto-follow indicator.
fn logs(state: &ViewState, style: Style, inner: usize) -> Vec<String> {
    let dot = Marks::of(style).dot;
    let inside = inner.saturating_sub(4).max(1);
    let follow_tag = if state.log_follow {
        "follow ON (f)"
    } else {
        "follow OFF (f)"
    };
    let right_tag = format!(
        "{} lines {dot} {follow_tag}",
        commas(state.logs.len() as u64)
    );
    let mut lines = Vec::new();
    if state.logs_dropped > 0 {
        lines.push(
            paint(
                &format!(
                    "({} earlier lines dropped; keeping the newest lines)",
                    commas(state.logs_dropped as u64)
                ),
                &style.fg(ORANGE),
            )
            .painted,
        );
    }
    if state.logs.is_empty() {
        lines.push(
            paint(
                "no stderr output while the live view is open",
                &muted(style),
            )
            .painted,
        );
    } else {
        let num_w = (state.logs.len() + state.logs_dropped)
            .to_string()
            .len()
            .max(3);
        let text_w = inside.saturating_sub(num_w + 2).max(1);
        for (i, raw) in state.logs.iter().enumerate() {
            let clean = screen::plain(raw, style);
            let lower = clean.to_ascii_lowercase();
            let tint = if lower.contains("error")
                || lower.contains("panic")
                || lower.contains("fault")
                || lower.contains("failed")
            {
                Some(RED)
            } else if lower.contains("warn") || lower.contains("timeout") {
                Some(ORANGE)
            } else {
                None
            };
            let lineno = state.logs_dropped + i + 1;
            for (part_i, piece) in screen::wrap(&clean, text_w, dot).into_iter().enumerate() {
                let prefix = if part_i == 0 {
                    paint(&format!("{lineno:>num_w$}  "), &muted(style)).painted
                } else {
                    " ".repeat(num_w + 2)
                };
                let body_text = match tint {
                    Some(c) if style.color => paint(&piece, &style.fg(c)).painted,
                    _ => paint_record(&piece, false, 0, style),
                };
                lines.push(format!("{prefix}{body_text}"));
            }
        }
    }
    parts::boxed_titled(
        &lines,
        Some(BoxTitle {
            left: "Live stderr",
            right: Some(&right_tag),
            color: Some(ORANGE),
        }),
        inner,
        style,
    )
}

/// The routes and who can reach them; beside them (or under them when
/// narrow) a command that tries the server and what a client needs.
fn connect(fixed: &Fixed, style: Style, inner: usize) -> Vec<String> {
    let two = inner >= ROUTES + GAP + 50;
    let (lw, rw) = if two {
        (ROUTES, inner - ROUTES - GAP)
    } else {
        (inner, inner)
    };
    let l_in = lw.saturating_sub(4).max(1);
    let r_in = rw.saturating_sub(4).max(1);
    let dot = Marks::of(style).dot;
    let rows = |pairs: &[(&str, String)], w: usize| -> Vec<String> {
        pairs
            .iter()
            .flat_map(|(label, value)| screen::row_lines(label, value, w, style, dot))
            .map(|t| t.painted)
            .collect()
    };
    let model = screen::plain(&fixed.model, style);

    let mut ep_lines = Vec::new();
    for (method, path) in &fixed.routes {
        let code = if *method == "POST" {
            format!("{}{}", style.code(BOLD), style.fg(YELLOW))
        } else {
            style.fg(SKY)
        };
        let mut l = paint(&format!("{method:<6}"), &code);
        l.push(path, "");
        ep_lines.push(l.painted);
    }
    let mut left = parts::boxed_titled(
        &ep_lines,
        Some(BoxTitle {
            left: "endpoints",
            right: Some(&format!("{}", fixed.routes.len())),
            color: Some(ORANGE),
        }),
        lw,
        style,
    );

    let ip = fixed.addr.ip();
    let bind = if ip.is_loopback() {
        format!("{ip}, this machine only")
    } else if ip.is_unspecified() {
        format!("{ip}, every interface")
    } else {
        ip.to_string()
    };
    let key = if fixed.keyed {
        "required"
    } else {
        "not checked"
    };
    let mut access_lines = rows(
        &[
            ("bind", bind),
            ("API key", key.to_owned()),
            ("model id", model.clone()),
        ],
        l_in,
    );
    let mut hint = Vec::new();
    if ip.is_loopback() {
        hint.push("Start with --host 0.0.0.0 to reach the server from another machine.");
    }
    if !fixed.keyed {
        hint.push("Set --api-key to require a key.");
    }
    if !hint.is_empty() {
        access_lines.push(String::new());
        access_lines.extend(
            screen::wrap(&hint.join(" "), l_in, dot)
                .iter()
                .map(|l| paint(l, &muted(style)).painted),
        );
    }
    left.push(String::new());
    left.extend(parts::boxed_titled(
        &access_lines,
        Some(BoxTitle {
            left: "access",
            right: None,
            color: Some(ORANGE),
        }),
        lw,
        style,
    ));

    let url = fixed.url();
    let tries: Vec<String> = screen::try_lines(&url, false, style)
        .iter()
        .flat_map(|l| {
            screen::wrap_painted(l, r_in, true)
                .split('\n')
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect();
    let mut right = parts::boxed_titled(
        &tries,
        Some(BoxTitle {
            left: "Try it",
            right: Some("c copy"),
            color: Some(ORANGE),
        }),
        rw,
        style,
    );
    right.push(String::new());
    let key = if fixed.keyed {
        "a key set with --api-key"
    } else {
        "any text; the server does not check it"
    };
    let clients = rows(
        &[
            ("base URL", format!("{url}/v1")),
            ("API key", key.to_owned()),
            ("model", model),
        ],
        r_in,
    );
    right.extend(parts::boxed_titled(
        &clients,
        Some(BoxTitle {
            left: "OpenAI-compatible clients",
            right: Some("C copy URL"),
            color: Some(ORANGE),
        }),
        rw,
        style,
    ));

    if two {
        parts::beside(&left, lw, &right)
    } else {
        left.push(String::new());
        left.extend(right);
        left
    }
}

/// Centered keyboard shortcuts reference overlay (`?`).
fn help_card(style: Style, inner: usize, room: usize) -> Vec<String> {
    let card_w = inner.min(72);
    let rows_spec: &[(&str, &[(&str, &str)])] = &[
        (
            "Navigation",
            &[
                ("1-6", "Jump directly to a view tab"),
                ("Tab / l / ->", "Next tab"),
                ("Shift+Tab / h / <-", "Previous tab"),
            ],
        ),
        (
            "Scroll & Inspect",
            &[
                ("j / k / arrows", "Scroll page, or select row in Requests"),
                ("PgUp / PgDn", "Half-page scroll (also Ctrl+U / Ctrl+D)"),
                ("g / G", "Jump to top / bottom (re-enables Logs follow)"),
            ],
        ),
        (
            "Actions",
            &[
                ("p / Space", "Pause or resume live updates"),
                ("f", "Toggle live auto-follow in Logs"),
                ("c / C", "Copy curl snippet / base URL in Connect"),
                ("?", "Toggle this shortcuts overlay"),
                ("q / Esc", "Close live view (server keeps serving)"),
                ("Ctrl+C", "Stop server cleanly"),
            ],
        ),
    ];
    let mut lines = Vec::new();
    let key_w = 21usize;
    let key_code = format!("{}{}", style.code(BOLD), style.fg(YELLOW));
    let dim = muted(style);
    for (sec_i, (section, pairs)) in rows_spec.iter().enumerate() {
        if sec_i > 0 {
            lines.push(String::new());
        }
        lines.push(paint(section, &accent(style)).painted);
        for &(k, desc) in *pairs {
            let k_shown = if style.utf8 {
                k.replace("->", "→").replace("<-", "←")
            } else {
                k.to_owned()
            };
            let mut line = Text::default();
            for (pi, part) in k_shown.split(" / ").enumerate() {
                if pi > 0 {
                    line.push(" / ", &dim);
                }
                line.push(part, &key_code);
            }
            let pad = key_w.saturating_sub(screen::width(&line.shown));
            line.push(&" ".repeat(pad.max(2)), "");
            line.push(desc, "");
            lines.push(line.painted);
        }
    }
    let card = parts::boxed_titled(
        &lines,
        Some(BoxTitle {
            left: "Keyboard shortcuts",
            right: Some("? or Esc to close"),
            color: Some(YELLOW),
        }),
        card_w,
        style,
    );
    let left_pad = " ".repeat(inner.saturating_sub(card_w) / 2);
    let top_pad = room.saturating_sub(card.len()) / 2;
    let mut out = vec![String::new(); top_pad];
    for l in card {
        out.push(format!("{left_pad}{l}"));
    }
    out
}

/// `part` of `whole` as a percentage to one decimal, `None` of nothing.
fn percent(part: u64, whole: u64) -> Option<String> {
    #[allow(clippy::cast_precision_loss, reason = "a display share to one decimal")]
    (whole > 0).then(|| format!("{:.1}%", 100.0 * part as f64 / whole as f64))
}

/// `d` in hours and minutes, or seconds below a minute.
fn uptime(d: Duration) -> String {
    let s = d.as_secs();
    match (s / 3600, s / 60 % 60) {
        (0, 0) => format!("{s} s"),
        (0, m) => format!("{m} m"),
        (h, m) => format!("{h} h {m} m"),
    }
}

/// `at` as the local time of day, `HH:MM:SS`; dashes for a time the clock
/// cannot name.
fn clock(at: SystemTime) -> String {
    let Ok(t) = os::local_time(at) else {
        return "--:--:--".to_owned();
    };
    format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant, SystemTime};

    use super::super::ring::{Ending, Finished, KEPT, Ring};
    use super::{Fixed, Now, Phase, Slot, Status, Tab, ViewState, WIDEST, frame, rates};
    use crate::genloop::Timings;
    use crate::screen::{self, Marks, Style, width};

    const START: &str = include_str!("../../tests/fixtures/screen-start.log");

    fn style(color: bool, utf8: bool) -> Style {
        Style {
            color,
            truecolor: color,
            utf8,
        }
    }

    fn finished(i: usize, ending: Ending) -> Finished {
        Finished {
            seq: 0,
            at: SystemTime::now(),
            timings: Timings {
                prompt_n: 100 + i,
                prompt_ms: 50.0,
                predicted_n: 10,
                predicted_ms: 500.0,
                cache_n: 7,
                n_prompt: 107 + i,
                ..Timings::default()
            },
            ending,
        }
    }

    fn fixed(records: &[&str], s: Style) -> Fixed {
        let records: Vec<String> = records.iter().map(|&r| r.to_owned()).collect();
        Fixed {
            addr: "127.0.0.1:8080".parse().unwrap(),
            model: "DeepSeek-V4.1".to_owned(),
            keyed: false,
            since: Instant::now(),
            facts: screen::facts(&records, Marks::of(s)),
            records,
            routes: crate::api::LISTED.to_vec(),
        }
    }

    fn now() -> Now {
        let mut ring = Ring::default();
        ring.push(finished(0, Ending::Done("stop")));
        ring.push(finished(1, Ending::ClientClosed));
        Now {
            status: Status::Ready,
            slots: vec![
                slot(Phase::Decode, 4812, 1, 812),
                slot(Phase::Prefill, 0, 2, 0),
                slot(Phase::Idle, 0, 0, 0),
            ],
            rates: vec![Some(31.3), None, None],
            queued: 1,
            room: 3 * 8192,
            prompt_rate: 812.04,
            decode_rate: 23.44,
            cached: 9,
            evaluated: 27,
            requests: ring.newest_first(),
        }
    }

    fn slot(phase: Phase, n_past: usize, task: u64, n_decoded: usize) -> Slot {
        Slot {
            phase,
            n_past,
            task,
            n_decoded,
        }
    }

    fn state(tab: usize, scroll: usize) -> ViewState {
        ViewState {
            tab,
            scroll,
            req_selected: 0,
            req_pinned: None,
            paused: false,
            help: false,
            tick: 0,
            log_follow: true,
            decode_history: Vec::new(),
            logs_count: 0,
            logs: Vec::new(),
            logs_dropped: 0,
            notice: None,
        }
    }

    /// A slot's rate counts only the tokens one request generated in both
    /// frames: not a prompt's, not another request's that took the slot.
    #[test]
    fn rates_count_only_one_requests_tokens() {
        let before = [
            slot(Phase::Decode, 100, 1, 40),
            slot(Phase::Prefill, 0, 2, 0),
            slot(Phase::Decode, 900, 3, 300),
            slot(Phase::Idle, 0, 0, 0),
        ];
        let after = [
            slot(Phase::Decode, 150, 1, 90),
            slot(Phase::Decode, 512, 2, 1),
            slot(Phase::Decode, 1800, 4, 400),
            slot(Phase::Idle, 0, 0, 0),
        ];
        let got = rates(&before, &after, Duration::from_millis(500));
        assert_eq!(got, vec![Some(100.0), None, None, None]);
    }

    /// Each tab's frame holds its own rows and fits the terminal: every line
    /// within the columns, no more lines than the rows; without colour no
    /// escape but the cursor's, in ASCII no byte past it.
    #[test]
    fn frames_show_each_tab_within_the_terminal() {
        let lines: Vec<&str> = START.lines().collect();
        let s = style(false, false);
        let f = fixed(&lines, s);
        for (columns, rows) in [(0, 24), (3, 24), (80, 0)] {
            let got = frame(&now(), &f, &state(0, 7), s, columns, rows);
            assert_eq!(got.ansi, "\x1b[H\x1b[Jterminal too small\r\n");
            assert_eq!(got.scroll, 7, "a resize preserves the scroll position");
        }
        assert!(
            !frame(&now(), &f, &state(0, 0), s, 4, 1)
                .ansi
                .contains("terminal too small")
        );
        let tops = |text: &str| -> Vec<usize> {
            text.lines()
                .filter(|l| ["╭", "+-"].iter().any(|c| l.trim_start().starts_with(c)))
                .map(|l| width(l.trim()))
                .collect()
        };
        for (s, cols, rows) in [
            (style(true, true), 120, 38),
            (style(false, true), 80, 24),
            (style(false, false), 60, 30),
            (style(true, true), 20, 12),
        ] {
            let f = fixed(&lines, s);
            let tabs = f.tabs();
            assert_eq!(
                tabs,
                [
                    Tab::Overview,
                    Tab::Placement,
                    Tab::Requests,
                    Tab::Records,
                    Tab::Logs,
                    Tab::Connect
                ]
            );
            let full = cols.min(WIDEST);
            let right_pad = if cols >= 72 { 2 } else { 0 };
            let expected_inner = full - 2 - right_pad;
            for (i, tab) in tabs.iter().enumerate() {
                let got = frame(&now(), &f, &state(i, 0), s, cols, rows).ansi;
                let text = screen::strip_escapes(&got);
                let shown: Vec<&str> = text.split('\n').collect();
                assert!(
                    shown.len() <= rows,
                    "{tab:?} {cols}x{rows}: {} lines",
                    shown.len()
                );
                for l in &shown {
                    assert!(width(l) <= cols, "{tab:?} {cols}: {l:?}");
                }
                if !s.color {
                    assert!(!got.contains("\x1b[38"), "colour in {tab:?}");
                }
                if !s.utf8 {
                    assert!(got.is_ascii(), "{tab:?}: {got}");
                }
                if cols < 60 {
                    continue;
                }
                let all = frame(&now(), &f, &state(i, 0), s, cols, 400).ansi;
                let all = screen::strip_escapes(&all);
                if *tab == Tab::Overview {
                    let tile_rows = tops(&all);
                    assert!(
                        !tile_rows.is_empty() && tile_rows.iter().all(|&w| w == expected_inner),
                        "{tile_rows:?} vs {expected_inner}\n{all}"
                    );
                }
                let compact: String = all.chars().filter(|c| !c.is_whitespace()).collect();
                let want: &[&str] = match tab {
                    Tab::Overview => &[
                        "BLOOMERY",
                        "LIVE",
                        "loadedin41.2s",
                        "Decode1",
                        "Prefill1",
                        "Queued1",
                        "31.3tok/s",
                        "23.4avg",
                        "2,020.0tok/s",
                        "45.0/47.5GiB",
                        "Hostexperts",
                        "199.3GiBinRAM",
                        "9reused",
                        "25.0%",
                        "NVMetier",
                        "4,812/24,576",
                        "card17.4%",
                        "clientclosed",
                    ],
                    Tab::Placement => &[
                        "Wheretheplanput",
                        "card2,668(17.4%)",
                        "tiercardnone",
                        "nvmenone",
                        "deviceA6000cuda0",
                        "resident45.0GiBof47.5GiB",
                        "budgetnone",
                        "shadow1.2GiB",
                        "ctx_max32768",
                        "slots2slots",
                    ],
                    Tab::Requests => &[
                        "PREFILLT/S",
                        "2,000.0",
                        "20.0",
                        "stop",
                        "clientclosed",
                        "Latest",
                        "cachelookup",
                        "7of108prompttokens",
                    ],
                    Tab::Records => &["10lines,asprintedonstderr", "listeningon"],
                    Tab::Logs => &["Lives", "followON(f)"],
                    Tab::Connect => &[
                        "/v1/chat/completions",
                        "POST",
                        "/metrics",
                        "Hello",
                        "thismachineonly",
                        "notchecked",
                        "OpenAI-compatibleclients",
                    ],
                };
                for w in want {
                    assert!(compact.contains(w), "{tab:?} {cols}: no {w}\n{all}");
                }
            }
        }

        // Help overlay and paused mode stay inside bounds and honour ASCII / no-color.
        for (s, cols, rows) in [(style(true, true), 120, 38), (style(false, false), 60, 24)] {
            let f = fixed(&lines, s);
            let mut st = state(0, 0);
            st.paused = true;
            st.help = true;
            let got = frame(&now(), &f, &st, s, cols, rows).ansi;
            assert!(got.contains("PAUSED"), "paused badge missing:\n{got}");
            assert!(got.contains("Keyboard shortcuts"), "help overlay missing");
            if !s.color {
                assert!(!got.contains("\x1b[38"), "colour in help overlay");
            }
            if !s.utf8 {
                assert!(got.is_ascii(), "non-ASCII in help overlay:\n{got}");
            }
            for l in screen::strip_escapes(&got).split('\n') {
                assert!(width(l) <= cols, "help line too wide: {l:?}");
            }
        }

        let s = style(false, true);
        let bare = fixed(&[], s);
        assert_eq!(
            bare.tabs(),
            [Tab::Overview, Tab::Requests, Tab::Logs, Tab::Connect]
        );
        let got = frame(&now(), &bare, &state(0, 0), s, 120, 400).ansi;
        let got = screen::strip_escapes(&got);
        for gone in [
            "Card memory",
            "Host experts",
            "NVMe",
            "Experts",
            "placement",
        ] {
            assert!(!got.contains(gone), "{gone} without a record:\n{got}");
        }
        assert_eq!(
            tops(&got),
            [116, 116],
            "three tiles in one full row plus slots panel:\n{got}"
        );
    }

    /// Requests selection pins the inspector to the chosen request's sequence
    /// identity across new arrivals and clamps when the index is past the ring.
    #[test]
    fn requests_selection_inspects_chosen_row_and_clamps() {
        let s = style(true, true);
        let f = fixed(&[], s);
        let req_tab = f.tabs().iter().position(|t| *t == Tab::Requests).unwrap();
        let mut st = state(req_tab, 0);
        st.req_selected = 99;
        let mut n = now();
        let got = frame(&n, &f, &st, s, 120, 30);
        assert_eq!(got.req_selected, 1, "clamps to last request index");
        assert_eq!(got.req_pinned, Some(n.requests[1].seq));
        let plain = screen::strip_escapes(&got.ansi);
        assert!(plain.contains("Selected #2"), "{plain}");
        assert!(plain.contains("#2 / 2"), "{plain}");

        // A new request arrives at index 0: selection stays pinned to the same
        // older request (now at index 2) instead of drifting to another row.
        st.req_selected = got.req_selected;
        st.req_pinned = got.req_pinned;
        let pinned_prompt = n.requests[1].timings.prompt_n;
        let mut ring = Ring::default();
        ring.push(finished(0, Ending::Done("stop")));
        ring.push(finished(1, Ending::ClientClosed));
        ring.push(finished(2, Ending::Done("length")));
        n.requests = ring.newest_first();
        let shifted = frame(&n, &f, &st, s, 120, 30);
        assert_eq!(shifted.req_selected, 2, "follows pinned request to index 2");
        assert_eq!(
            n.requests[shifted.req_selected].timings.prompt_n,
            pinned_prompt
        );
    }

    /// A body longer than the room scrolls: the start clamps to the last
    /// screenful, and the footer names the visible range.
    #[test]
    fn a_long_tab_scrolls_and_names_what_is_below() {
        let s = style(false, true);
        let lines: Vec<&str> = START.lines().collect();
        let f = fixed(&lines, s);
        let records = f.tabs().iter().position(|t| *t == Tab::Records).unwrap();
        let got = frame(&now(), &f, &state(records, 0), s, 98, 16);
        assert_eq!(got.scroll, 0);
        assert!(got.ansi.contains("1-"), "{}", got.ansi);
        let got = frame(&now(), &f, &state(records, usize::MAX), s, 98, 16);
        assert!(got.scroll > 0 && got.scroll < usize::MAX);
        assert!(got.ansi.contains(" / "), "{}", got.ansi);
    }

    /// The ring keeps the newest [`KEPT`] requests, newest first.
    #[test]
    fn the_ring_keeps_the_newest() {
        let mut ring = Ring::default();
        for i in 0..KEPT + 5 {
            ring.push(finished(i, Ending::Done("stop")));
        }
        let kept = ring.newest_first();
        assert_eq!(kept.len(), KEPT);
        assert_eq!(kept[0].timings.prompt_n, 100 + KEPT + 4);
        assert_eq!(kept[KEPT - 1].timings.prompt_n, 100 + 5);
    }
}
