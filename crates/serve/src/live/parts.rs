//! The pieces the live view's tabs are drawn with: rounded titled boxes, rows
//! of tiles that fill the width, fractional meters, sparklines, vertical
//! scrollbars, spread lines, and side-by-side columns. They take and give
//! painted lines and count a line's columns without its escapes.

use crate::screen::{
    self, BOLD, CREAM, DIM, ORANGE, RESET, Rgb, SLATE, Style, TRACK, Text, YELLOW,
};

/// The columns between two columns of a tab.
pub(crate) const GAP: usize = 3;
/// The narrowest a tile is drawn when several share a row, and the columns
/// between two tiles.
const TILE: usize = 27;
const TILE_GAP: usize = 1;

/// Calm semantic palette additions harmonized with Bloomery's warm forge theme.
pub(crate) const SAGE: Rgb = Rgb(0x6E, 0xCF, 0x8E);
pub(crate) const SKY: Rgb = Rgb(0x7A, 0xB8, 0xF5);
pub(crate) const BORDER: Rgb = Rgb(0x3B, 0x45, 0x5C);
pub(crate) const SURFACE: Rgb = Rgb(0x1B, 0x22, 0x33);
pub(crate) const MUTED: Rgb = Rgb(0x88, 0x92, 0xA8);

/// Optional title and right-side tag embedded into a box's top border.
pub(crate) struct BoxTitle<'a> {
    pub(crate) left: &'a str,
    pub(crate) right: Option<&'a str>,
    pub(crate) color: Option<Rgb>,
}

/// The columns the painted line `painted` takes on a terminal.
pub(crate) fn shown(painted: &str) -> usize {
    screen::width(&screen::strip_escapes(painted))
}

/// `text` in `w` columns: whole when it fits, else cut and ended with `…`
/// (`...` in ASCII).
pub(crate) fn clip(text: &str, w: usize, style: Style) -> String {
    if screen::width(text) <= w {
        return text.to_owned();
    }
    let more = if style.utf8 { "…" } else { "..." };
    let room = w.saturating_sub(screen::width(more));
    let mut used = 0;
    let mut out: String = text
        .chars()
        .take_while(|&c| {
            used += screen::char_width(c);
            used <= room
        })
        .collect();
    if w >= screen::width(more) {
        out.push_str(more);
    }
    out
}

/// `text` painted with `code`.
pub(crate) fn paint(text: &str, code: &str) -> Text {
    let mut t = Text::default();
    t.push(text, code);
    t
}

/// A heading's escape: bold in the warm forge accent.
pub(crate) fn accent(style: Style) -> String {
    format!("{}{}", style.code(BOLD), style.fg(ORANGE))
}

/// Calm frame border escape: muted slate-blue in color mode, empty otherwise.
pub(crate) fn border(style: Style) -> String {
    if style.color {
        style.fg(BORDER)
    } else {
        String::new()
    }
}

/// Secondary label escape: crisp readable muted tone in color mode, empty otherwise.
pub(crate) fn muted(style: Style) -> String {
    if style.color {
        style.fg(MUTED)
    } else {
        String::new()
    }
}

/// A horizontal hairline rule `w` columns wide.
pub(crate) fn rule(w: usize, style: Style) -> String {
    let ch = if style.utf8 { "─" } else { "-" };
    paint(&ch.repeat(w), &border(style)).painted
}

/// Inserts ASCII comma thousands separators into a string of ASCII digits.
fn group_digits(digits: &str) -> String {
    let len = digits.len();
    if len <= 3 {
        return digits.to_owned();
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Formats `n` with ASCII comma thousands separators (`12,692`).
pub(crate) fn commas(n: u64) -> String {
    group_digits(&n.to_string())
}

/// Formats a floating-point rate to one decimal with comma grouping (`2,020.0`).
pub(crate) fn fmt_rate(v: f64) -> String {
    let formatted = format!("{v:.1}");
    let Some((int_part, frac)) = formatted.split_once('.') else {
        return formatted;
    };
    let (sign, digits) = int_part
        .strip_prefix('-')
        .map_or(("", int_part), |d| ("-", d));
    format!("{sign}{}.{frac}", group_digits(digits))
}

/// `lines` in a rounded box `w` columns wide with optional top-border title
/// and right-aligned tag; lines wider than the interior wrap cleanly.
pub(crate) fn boxed_titled(
    lines: &[String],
    title: Option<BoxTitle<'_>>,
    w: usize,
    style: Style,
) -> Vec<String> {
    let [tl, tr, bl, br, h, v] = if style.utf8 {
        ["╭", "╮", "╰", "╯", "─", "│"]
    } else {
        ["+", "+", "+", "+", "-", "|"]
    };
    let bc = border(style);
    let edge = |s: &str| paint(s, &bc).painted;
    let span = w.saturating_sub(2);
    let inside = w.saturating_sub(4);

    let top = match title {
        Some(t) if span >= 4 => {
            let mut row = Text::default();
            row.push(tl, &bc);
            row.push(h, &bc);
            let right_text = t.right.filter(|r| !r.is_empty());
            let right_need = right_text.map_or(0, |r| screen::width(r) + 3);
            let left_budget = span.saturating_sub(2).saturating_sub(if right_need > 0 {
                right_need + 1
            } else {
                0
            });
            let left_clipped = clip(t.left, left_budget.max(1), style);
            let left_label = format!(" {left_clipped} ");
            let left_code = match t.color {
                Some(c) => format!("{}{}", style.code(BOLD), style.fg(c)),
                None => muted(style),
            };
            let mut used = 1;
            if left_budget > 0 && used + screen::width(&left_label) <= span {
                row.push(&left_label, &left_code);
                used += screen::width(&left_label);
            }
            if let Some(r) = right_text {
                let r_label = format!(" {r} ");
                let r_w = screen::width(&r_label);
                if used + 1 + r_w < span {
                    let gap = span - used - r_w - 1;
                    row.push(&h.repeat(gap), &bc);
                    row.push(&r_label, &muted(style));
                    row.push(h, &bc);
                    used = span;
                }
            }
            if used < span {
                row.push(&h.repeat(span - used), &bc);
            }
            row.push(tr, &bc);
            row.painted
        }
        _ => edge(&format!("{tl}{}{tr}", h.repeat(span))),
    };

    let mut out = vec![top];
    for line in lines {
        for l in screen::wrap_painted(line, inside.max(1), false).split('\n') {
            let pad = " ".repeat(inside.saturating_sub(shown(l)));
            out.push(format!(
                "{} {l}{}{pad} {}",
                edge(v),
                style.code(RESET),
                edge(v)
            ));
        }
    }
    out.push(edge(&format!("{bl}{}{br}", h.repeat(span))));
    out
}

/// A sleek hairline bar of `n` cells with half-cell precision (`━╸─` in UTF-8,
/// `=-` in ASCII), lighting the share `part` of `whole` in `c`.
pub(crate) fn meter(part: u64, whole: u64, n: usize, c: Rgb, style: Style) -> Text {
    if n == 0 {
        return Text::default();
    }
    let clamped = if whole == 0 { 0 } else { part.min(whole) };
    let mut t = Text::default();
    if style.utf8 {
        let halves = if whole == 0 {
            0
        } else {
            let num = u128::from(clamped) * (n as u128 * 2) + u128::from(whole) / 2;
            usize::try_from(num / u128::from(whole))
                .unwrap_or(n * 2)
                .min(n * 2)
        };
        let full = halves / 2;
        let half = halves % 2 == 1;
        let empty = n.saturating_sub(full + usize::from(half));
        if full > 0 {
            t.push(&"━".repeat(full), &style.fg(c));
        }
        if half {
            t.push("╸", &style.fg(c));
        }
        if empty > 0 {
            let code = if style.color {
                style.fg(TRACK)
            } else {
                String::new()
            };
            t.push(&"─".repeat(empty), &code);
        }
    } else {
        let lit = if whole == 0 {
            0
        } else {
            let num = u128::from(clamped) * (n as u128) + u128::from(whole) / 2;
            usize::try_from(num / u128::from(whole)).unwrap_or(n).min(n)
        };
        if lit > 0 {
            t.push(&"=".repeat(lit), &style.fg(c));
        }
        if n > lit {
            t.push(&"-".repeat(n - lit), &style.fg(TRACK));
        }
    }
    t
}

/// A live sparkline of `samples` over `w` columns, right-aligned so new values
/// scroll smoothly in from the right along a quiet bottom axis.
pub(crate) fn sparkline(samples: &[f64], w: usize, color: Rgb, style: Style) -> Text {
    if w == 0 {
        return Text::default();
    }
    // Cap at `▇` (7/8 height) so adjacent peaks keep clean horizontal rhythm
    // and never touch text on the line above.
    const UTF8: [&str; 7] = ["▁", "▂", "▃", "▄", "▅", "▆", "▇"];
    const ASCII: [&str; 7] = [".", "_", "-", ":", "=", "+", "#"];
    let glyphs = if style.utf8 { UTF8 } else { ASCII };
    let tail = if samples.len() > w {
        &samples[samples.len() - w..]
    } else {
        samples
    };
    let peak = tail.iter().copied().fold(0.0_f64, f64::max);
    let pad = w - tail.len();
    let mut t = Text::default();
    if pad > 0 {
        let base = if style.utf8 { "▁" } else { "." };
        t.push(&base.repeat(pad), &style.fg(TRACK));
    }
    for &v in tail {
        if peak <= 0.0 || v <= 0.0 {
            let base = if style.utf8 { "▁" } else { "." };
            t.push(base, &style.fg(TRACK));
            continue;
        }
        let ratio = (v / peak).clamp(0.0, 1.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "ratio is clamped to 0.0..=1.0 so scaled index fits 0..=6"
        )]
        let level = ((ratio * 6.0).round() as usize).min(6);
        let c = if color == YELLOW {
            // Warm forge ramp: higher peaks glow brighter gold/cream.
            if level >= 6 {
                CREAM
            } else if level >= 3 {
                YELLOW
            } else {
                ORANGE
            }
        } else {
            color
        };
        t.push(glyphs[level], &style.fg(c));
    }
    t
}

/// Optional bottom visual inside a metric tile.
pub(crate) enum TileBottom {
    Meter(u64, u64, Rgb),
    Sparkline(Vec<f64>, Rgb),
}

/// What a tile shows: its title, optional right tag on the top border,
/// primary value with muted unit suffix, note line, and optional bottom visual.
pub(crate) struct Tile {
    pub(crate) title: &'static str,
    pub(crate) tag: Option<String>,
    pub(crate) value: String,
    pub(crate) unit: String,
    pub(crate) note: String,
    pub(crate) bottom: Option<TileBottom>,
    pub(crate) value_color: Option<Rgb>,
}

/// `all` in rounded titled boxes over `w` columns, balanced into symmetric
/// rows: 3 per row for 5–6 tiles when 3 fit, else up to 4 per row, else 2,
/// else 1; each row's boxes share its full width.
pub(crate) fn tiles(all: &[Tile], w: usize, style: Style) -> Vec<String> {
    if all.is_empty() {
        return Vec::new();
    }
    let fits = |k: usize| k * TILE + (k - 1) * TILE_GAP <= w;
    let per = if (all.len() == 5 || all.len() == 6) && fits(3) {
        3
    } else if all.len() >= 4 && fits(4) {
        4
    } else if all.len() == 3 && fits(3) {
        3
    } else if all.len() >= 2 && fits(2) {
        2
    } else {
        1
    };
    let mut out = Vec::new();
    for row in all.chunks(per) {
        let room = w.saturating_sub((row.len() - 1) * TILE_GAP);
        let has_bottom = row.iter().any(|t| t.bottom.is_some());
        let boxes: Vec<Vec<String>> = row
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let bw = room / row.len() + usize::from(i < room % row.len());
                tile(t, bw, has_bottom, style)
            })
            .collect();
        for i in 0..boxes[0].len() {
            let line: Vec<&str> = boxes.iter().map(|b| b[i].as_str()).collect();
            out.push(line.join(&" ".repeat(TILE_GAP)));
        }
    }
    out
}

/// One tile in a rounded titled box `w` columns wide, its bottom line kept
/// (blank without one) when any sibling in the row has one.
fn tile(t: &Tile, w: usize, has_bottom: bool, style: Style) -> Vec<String> {
    let inside = w.saturating_sub(4);
    let mut val = Text::default();
    let val_code = match t.value_color {
        Some(c) => format!("{}{}", style.code(BOLD), style.fg(c)),
        None => style.code(BOLD).to_owned(),
    };
    let combined = format!("{}{}", t.value, t.unit);
    if screen::width(&combined) <= inside {
        val.push(&t.value, &val_code);
        if !t.unit.is_empty() {
            val.push(&t.unit, &muted(style));
        }
    } else {
        val.push(&clip(&combined, inside, style), &val_code);
    }
    let mut lines = vec![
        val.painted,
        paint(&clip(&t.note, inside, style), &muted(style)).painted,
    ];
    if has_bottom {
        lines.push(match &t.bottom {
            Some(TileBottom::Meter(part, whole, c)) => {
                meter(*part, *whole, inside, *c, style).painted
            }
            Some(TileBottom::Sparkline(samples, c)) => {
                sparkline(samples, inside, *c, style).painted
            }
            None => String::new(),
        });
    }
    boxed_titled(
        &lines,
        Some(BoxTitle {
            left: t.title,
            right: t.tag.as_deref(),
            color: None,
        }),
        w,
        style,
    )
}

/// `left` with `right` at the end of a line `w` columns wide; `right` on a
/// line of its own when the two do not fit one.
pub(crate) fn spread(left: &Text, right: &Text, w: usize) -> Vec<String> {
    let (l, r) = (screen::width(&left.shown), screen::width(&right.shown));
    if r == 0 {
        return vec![left.painted.clone()];
    }
    if l + GAP + r <= w {
        let mut line = left.clone();
        line.pad(w - r);
        line.append(right);
        return vec![line.painted];
    }
    vec![left.painted.clone(), right.painted.clone()]
}

/// The lines of `left`, each at most `lw` columns, with those of `right`
/// beside them [`GAP`] columns on.
pub(crate) fn beside(left: &[String], lw: usize, right: &[String]) -> Vec<String> {
    (0..left.len().max(right.len()))
        .map(|i| {
            let l = left.get(i).map_or("", String::as_str);
            match right.get(i) {
                Some(r) => format!("{l}{}{r}", " ".repeat(lw + GAP - shown(l).min(lw))),
                None => l.to_owned(),
            }
        })
        .collect()
}

/// Overlays a sleek 1-column vertical scrollbar at column `width - 1` on each
/// visible body row when `total > room`.
pub(crate) fn with_scrollbar(
    shown_lines: &mut [String],
    total: usize,
    scroll: usize,
    width: usize,
    style: Style,
) {
    let room = shown_lines.len();
    if total <= room || room == 0 || width < 16 {
        return;
    }
    let thumb_h = ((room * room) / total).max(1).min(room);
    let max_scroll = total.saturating_sub(room).max(1);
    let max_top = room.saturating_sub(thumb_h);
    let thumb_top = (scroll * max_top + max_scroll / 2) / max_scroll;
    let (thumb_ch, track_ch) = if style.utf8 {
        ("┃", "│")
    } else {
        ("#", "|")
    };
    let thumb_code = if style.color {
        style.fg(SLATE)
    } else {
        String::new()
    };
    let track_code = border(style);
    let target = width - 1;
    for (i, line) in shown_lines.iter_mut().enumerate() {
        let is_thumb = i >= thumb_top && i < thumb_top + thumb_h;
        let cur = shown(line);
        if cur >= target {
            continue;
        }
        let pad = " ".repeat(target - cur);
        let mark = if is_thumb {
            paint(thumb_ch, &thumb_code).painted
        } else {
            paint(track_ch, &track_code).painted
        };
        line.push_str(&pad);
        line.push_str(&mark);
    }
}

/// Pads `line` (of painted text) to `w` columns with a subtle surface
/// background, used for selected rows in interactive lists.
pub(crate) fn highlight_row(line: &str, w: usize, style: Style) -> String {
    let used = shown(line);
    let pad = " ".repeat(w.saturating_sub(used));
    if !style.color {
        return format!("{line}{pad}");
    }
    let bg = style.bg(SURFACE);
    let rebg = line.replace(RESET, &format!("{RESET}{bg}"));
    format!("{bg}{rebg}{pad}{RESET}")
}

/// Status dot glyph: filled when `active`, hollow otherwise (ASCII `*`/`o`).
pub(crate) fn dot_glyph(active: bool, style: Style) -> &'static str {
    match (style.utf8, active) {
        (true, true) => "●",
        (true, false) => "○",
        (false, true) => "*",
        (false, false) => "o",
    }
}

/// Selection pointer glyph (`▸` in UTF-8, `>` in ASCII).
pub(crate) fn pointer_glyph(style: Style) -> &'static str {
    if style.utf8 { "▸" } else { ">" }
}

/// A compact inline keycap + dimmed label for footer rows (` q ` `close`).
pub(crate) fn footer_key(name: &str, what: &str, style: Style) -> Text {
    if style.color {
        screen::key(name, what, style)
    } else {
        let mut t = paint(name, "");
        t.push(&format!(" {what}"), style.code(DIM));
        t
    }
}
