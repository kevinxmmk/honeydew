// Copyright (C) 2026 The Honeydew contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//! Harmor Style's editor view: the layout and the painting of the rack
//! editor, and nothing else. The logic (mouse, drags, menus) lives in
//! [`super::editor`]; the sound lives in `harmor-style`.
//!
//! The editor is deliberately small: one fixed size, eight controls, a
//! partial display and a voice indicator. The partial bars show
//! [`harmor_style::partial_profile`] for the current formant shift — the
//! same amplitudes the engine plays, so what is drawn is what sounds.
//! The voice dots show the notes the engine is sounding right now.

use os_plugkit::vals::Vals;
use os_theme::Palette;
use os_ui::{Canvas, Font, Rect};

/// The editor's size in its own pixels: what CLAP's `gui.get_size`
/// reports, so the rack card keeps this aspect.
pub const W: u32 = 640;
pub const H: u32 = 360;

/// The parameter ids in the order the host's automation menu lists them
/// (the same order as `crate::plugins::harmor_style::PARAMS`).
pub const PARAM_ORDER: [&str; 8] = [
    "pitch", "formant", "attack", "decay", "sustain", "release", "cutoff", "volume",
];

/// The index of parameter `id` in [`PARAM_ORDER`], for the host link's
/// "Create automation clip".
pub fn param_index(id: &str) -> Option<usize> {
    PARAM_ORDER.iter().position(|&p| p == id)
}

const TITLE: Font = Font::new(16);
const LABEL: Font = Font::new(10);
const SMALL: Font = Font::new(9);
const HINT_FONT: Font = Font::new(10);

/// A knob's drag: this many logical pixels for its whole range.
pub const KNOB_PX: f32 = 250.0;
/// Ctrl: this much finer.
pub const FINE: f32 = 1.0 / 20.0;
/// The wheel moves this part of the range per notch.
pub const WHEEL_PART: f32 = 1.0 / 32.0;

/// A control the editor can hit: a knob or a fader, by parameter id.
/// A fader also carries its travel in logical pixels (its drag range).
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    Knob(&'static str),
    Fader(&'static str, f32),
}

impl Target {
    /// The parameter id this control edits.
    pub fn id(&self) -> &'static str {
        match self {
            Target::Knob(id) | Target::Fader(id, _) => id,
        }
    }
}

/// The display name of parameter `id`, for hints and menus.
pub fn param_name(id: &str) -> &'static str {
    match id {
        "pitch" => "Pitch Shift",
        "formant" => "Formant Shift",
        "attack" => "Attack",
        "decay" => "Decay",
        "sustain" => "Sustain",
        "release" => "Release",
        "cutoff" => "Cutoff",
        "volume" => "Volume",
        _ => "?",
    }
}

/// A painted control's hit area.
#[derive(Clone, Debug)]
pub struct Hit {
    pub t: Target,
    pub r: Rect,
}

/// The editor's view state: where the mouse is, what is pressed.
#[derive(Clone, Debug, Default)]
pub struct ViewState {
    pub mouse: Option<(f32, f32)>,
    pub pressed: Option<Target>,
}

/// What the view paints: the parameter values, the partial profile for
/// the current formant, and the notes sounding now.
pub struct Model<'a> {
    pub vals: &'a Vals,
    /// [`harmor_style::partial_profile`] for the current formant shift.
    pub profile: Vec<f32>,
    /// The sounding notes as bit `k % 64` of word `k / 64` for key `k`,
    /// as [`crate::HarmorStyleParams::playing`] holds them.
    pub playing: [u64; 2],
}

struct KnobDef {
    id: &'static str,
    cx: f32,
    cy: f32,
    r: f32,
    bipolar: bool,
    caption: &'static str,
}

const KNOBS: &[KnobDef] = &[
    KnobDef {
        id: "pitch",
        cx: 68.0,
        cy: 206.0,
        r: 26.0,
        bipolar: true,
        caption: "Pitch Shift",
    },
    KnobDef {
        id: "formant",
        cx: 164.0,
        cy: 206.0,
        r: 26.0,
        bipolar: true,
        caption: "Formant Shift",
    },
    KnobDef {
        id: "cutoff",
        cx: 484.0,
        cy: 206.0,
        r: 26.0,
        bipolar: false,
        caption: "Cutoff",
    },
];

struct FaderDef {
    id: &'static str,
    x: f32,
    top: f32,
    bot: f32,
    bipolar: bool,
    label: &'static str,
}

const FADERS: &[FaderDef] = &[
    FaderDef {
        id: "attack",
        x: 258.0,
        top: 164.0,
        bot: 262.0,
        bipolar: false,
        label: "A",
    },
    FaderDef {
        id: "decay",
        x: 306.0,
        top: 164.0,
        bot: 262.0,
        bipolar: false,
        label: "D",
    },
    FaderDef {
        id: "sustain",
        x: 354.0,
        top: 164.0,
        bot: 262.0,
        bipolar: false,
        label: "S",
    },
    FaderDef {
        id: "release",
        x: 402.0,
        top: 164.0,
        bot: 262.0,
        bipolar: false,
        label: "R",
    },
    FaderDef {
        id: "volume",
        x: 576.0,
        top: 164.0,
        bot: 262.0,
        bipolar: false,
        label: "Vol",
    },
];

/// A MIDI note's name (C4 for key 60).
pub fn note_name(note: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    format!(
        "{}{}",
        NAMES[usize::from(note % 12)],
        i32::from(note) / 12 - 1
    )
}

/// The sounding notes in `playing`, lowest first, at most `n`.
pub fn playing_notes(playing: [u64; 2], n: usize) -> Vec<u8> {
    let mut notes = Vec::new();
    for k in 0..128u8 {
        if playing[usize::from(k / 64)] & (1 << (k % 64)) != 0 {
            notes.push(k);
            if notes.len() >= n {
                break;
            }
        }
    }
    notes
}

struct Ui<'a> {
    c: &'a mut Canvas,
    t: &'a Palette,
    m: &'a Model<'a>,
    st: &'a ViewState,
    hits: Vec<Hit>,
}

impl<'a> Ui<'a> {
    fn pressed(&self, t: &Target) -> bool {
        self.st.pressed.as_ref() == Some(t)
    }

    fn hit(&mut self, r: Rect, t: Target) {
        self.hits.push(Hit { t, r });
    }
}

/// Paint the editor and return its controls' hit areas. `hint` is drawn
/// in the hint bar when the host does not show it.
pub fn paint(c: &mut Canvas, t: &Palette, m: &Model, st: &ViewState, hint: &str) -> Vec<Hit> {
    let mut ui = Ui {
        c,
        t,
        m,
        st,
        hits: Vec::new(),
    };
    ui.c.begin_frame(None);
    ui.c.clear(t.window_body);
    header(&mut ui);
    spectrum(&mut ui);
    card(
        &mut ui,
        Rect::span(16.0, 208.0, 136.0, 300.0),
        "PITCH & FORMANT",
    );
    card(&mut ui, Rect::span(224.0, 416.0, 136.0, 300.0), "ENVELOPE");
    card(
        &mut ui,
        Rect::span(432.0, 624.0, 136.0, 300.0),
        "FILTER & OUTPUT",
    );
    for k in KNOBS {
        knob(&mut ui, k);
    }
    for f in FADERS {
        fader(&mut ui, f);
    }
    let lh = ui.c.line_height(HINT_FONT);
    let text = if hint.is_empty() {
        "Drag a knob or fader to edit — right-click a control for Reset, Copy value and automation."
    } else {
        hint
    };
    ui.c.text_clip(
        HINT_FONT,
        16.0,
        (330.0 - lh / 2.0).round(),
        W as f32 - 32.0,
        t.text_dim,
        text,
    );
    ui.hits
}

fn header(ui: &mut Ui) {
    let lh = ui.c.line_height(TITLE);
    ui.c.text(
        TITLE.bold(),
        16.0,
        (22.0 - lh / 2.0).round(),
        ui.t.text,
        "HARMOR STYLE",
    );
    let notes = playing_notes(ui.m.playing, 8);
    let count = ui.m.playing.iter().map(|w| w.count_ones()).sum::<u32>();
    let label = if notes.is_empty() {
        "no voices".to_string()
    } else {
        let names: Vec<String> = notes.iter().map(|&n| note_name(n)).collect();
        format!(
            "{} voice{} · {}",
            count,
            if count == 1 { "" } else { "s" },
            names.join(" ")
        )
    };
    let w = ui.c.text_width(LABEL, &label);
    let label_lh = ui.c.line_height(LABEL);
    ui.c.text(
        LABEL,
        W as f32 - 16.0 - w,
        (22.0 - label_lh / 2.0).round(),
        ui.t.text_dim,
        &label,
    );
    // Eight voice dots: one lit per sounding voice, up to eight.
    let lit = count.min(8) as usize;
    for i in 0..8 {
        let cx = W as f32 - 24.0 - w - 16.0 - (7 - i) as f32 * 14.0;
        let col = if i < lit {
            ui.t.accent
        } else {
            ui.t.sunken_dark
        };
        ui.c.fill_circle(cx, 22.0, 4.0, col);
    }
}

fn card(ui: &mut Ui, r: Rect, heading: &str) {
    ui.c.fill_rrect(r, 6.0, ui.t.sunken);
    ui.c.stroke_rrect(r, 6.0, 1.0, ui.t.toolbar_line);
    let lh = ui.c.line_height(LABEL);
    ui.c.text_center(
        LABEL.bold(),
        Rect::new(r.x, r.y + 8.0, r.w, lh),
        ui.t.text_dim,
        heading,
    );
}

fn spectrum(ui: &mut Ui) {
    let r = Rect::new(16.0, 44.0, W as f32 - 32.0, 76.0);
    ui.c.fill_rrect(r, 6.0, ui.t.sunken);
    ui.c.stroke_rrect(r, 6.0, 1.0, ui.t.toolbar_line);
    ui.c.text(SMALL, r.x + 8.0, r.y + 6.0, ui.t.text_dim, "PARTIALS");
    let max = ui.m.profile.iter().fold(0.0f32, |m, &v| m.max(v)).max(1e-6);
    let n = ui.m.profile.len().max(1);
    let plot = Rect::new(r.x + 8.0, r.y + 20.0, r.w - 16.0, r.h - 28.0);
    let gap = 2.0;
    let bw = (plot.w - gap * (n as f32 - 1.0)) / n as f32;
    for (i, &mag) in ui.m.profile.iter().enumerate() {
        let h = (mag / max).sqrt() * plot.h;
        let x = plot.x + i as f32 * (bw + gap);
        if h > 0.5 {
            ui.c.fill_rrect(
                Rect::new(x, plot.bottom() - h, bw, h),
                1.0,
                if i == 0 { ui.t.accent } else { ui.t.accent_dim },
            );
        }
    }
    ui.c.line(
        plot.x,
        plot.bottom(),
        plot.right(),
        plot.bottom(),
        1.0,
        ui.t.toolbar_line,
    );
}

/// A knob: a 270° track from bottom-left around the top to bottom-right,
/// the value's arc in accent, a pointer, and caption + value under it.
fn knob(ui: &mut Ui, k: &KnobDef) {
    let target = Target::Knob(k.id);
    let hr = Rect::new(
        k.cx - k.r - 3.0,
        k.cy - k.r - 3.0,
        2.0 * k.r + 6.0,
        2.0 * k.r + 6.0,
    );
    let n = ui.m.vals.norm(k.id);
    // 135° to 405° (clockwise, y down): bottom-left, over the top, to bottom-right.
    let start = std::f32::consts::FRAC_PI_4 * 3.0;
    let sweep = std::f32::consts::PI * 1.5;
    let track_col = if ui.pressed(&target) {
        ui.t.button_hi
    } else {
        ui.t.button
    };
    ui.c.arc(k.cx, k.cy, k.r, start, sweep, 3.0, track_col);
    // The value's arc: from the middle for a bipolar knob, else from the start.
    let (v_start, v_sweep) = if k.bipolar {
        (start + sweep * 0.5, sweep * (n - 0.5))
    } else {
        (start, sweep * n)
    };
    if v_sweep.abs() > 0.001 {
        ui.c.arc(k.cx, k.cy, k.r, v_start, v_sweep, 3.0, ui.t.accent);
    }
    let a = start + sweep * n;
    let (px, py) = (k.cx + (k.r - 5.0) * a.cos(), k.cy + (k.r - 5.0) * a.sin());
    ui.c.line(k.cx, k.cy, px, py, 2.0, ui.t.text);
    ui.c.fill_circle(k.cx, k.cy, k.r - 9.0, ui.t.toolbar);
    ui.c.stroke_circle(k.cx, k.cy, k.r - 9.0, 1.0, ui.t.toolbar_line);
    let lh = ui.c.line_height(LABEL);
    ui.c.text_center(
        LABEL,
        Rect::new(k.cx - 50.0, k.cy + k.r + 6.0, 100.0, lh),
        ui.t.text_dim,
        k.caption,
    );
    ui.c.text_center(
        SMALL,
        Rect::new(k.cx - 50.0, k.cy + k.r + 6.0 + lh, 100.0, lh),
        ui.t.text,
        &ui.m.vals.text(k.id),
    );
    ui.hit(hr, target);
}

/// A vertical fader: a slot, a fill up to the handle (from the middle
/// when bipolar), the handle, and label + value.
fn fader(ui: &mut Ui, f: &FaderDef) {
    let target = Target::Fader(f.id, f.bot - f.top);
    let hr = Rect::new(f.x - 11.0, f.top - 8.0, 22.0, f.bot - f.top + 16.0);
    let n = ui.m.vals.norm(f.id);
    let at = |v: f32| f.bot - (f.bot - f.top) * v.clamp(0.0, 1.0);
    ui.c.fill_rrect(
        Rect::new(f.x - 3.0, f.top - 4.0, 6.0, f.bot - f.top + 8.0),
        3.0,
        ui.t.sunken_dark,
    );
    let y = at(n);
    let from = if f.bipolar { at(0.5) } else { f.bot };
    if (from - y).abs() > 1.0 {
        ui.c.fill_rrect(
            Rect::new(f.x - 1.5, y.min(from), 3.0, (from - y).abs()),
            1.0,
            ui.t.accent.with_alpha(190),
        );
    }
    let handle_col = if ui.pressed(&target) {
        ui.t.accent
    } else {
        ui.t.button_hi
    };
    ui.c.fill_rrect(Rect::new(f.x - 9.0, y - 4.0, 18.0, 8.0), 2.0, handle_col);
    let lh = ui.c.line_height(LABEL);
    ui.c.text_center(
        LABEL,
        Rect::new(f.x - 20.0, f.top - 10.0 - lh, 40.0, lh),
        ui.t.text_dim,
        f.label,
    );
    ui.c.text_center(
        SMALL,
        Rect::new(f.x - 24.0, f.bot + 8.0, 48.0, lh),
        ui.t.text,
        &ui.m.vals.text(f.id),
    );
    ui.hit(hr, target);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_names_and_playing_bits() {
        assert_eq!(note_name(60), "C4");
        assert_eq!(note_name(61), "C#4");
        assert_eq!(note_name(69), "A4");
        assert_eq!(note_name(0), "C-1");
        assert_eq!(playing_notes([0, 0], 8), Vec::<u8>::new());
        assert_eq!(playing_notes([1 | 1 << 60, 1], 8), vec![0, 60, 64]);
        assert_eq!(playing_notes([u64::MAX, 0], 3), vec![0, 1, 2]);
    }

    #[test]
    fn parameter_order_matches_the_documented_table() {
        assert_eq!(
            PARAM_ORDER,
            [
                "pitch", "formant", "attack", "decay", "sustain", "release", "cutoff", "volume"
            ]
        );
        assert_eq!(param_index("pitch"), Some(0));
        assert_eq!(param_index("volume"), Some(7));
        assert_eq!(param_index("nope"), None);
    }
}
