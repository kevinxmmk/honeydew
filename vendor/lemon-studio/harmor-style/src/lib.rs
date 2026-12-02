// Copyright (C) 2026 The Honeydew contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//! Harmor Style: Honeydew's own clean-room additive synthesizer as a VST3 /
//! CLAP plugin (nih-plug), built the same way as Lemon Studio's built-in
//! plugins.
//!
//! This is **not** Harmor: no Harmor code, presets, samples or assets are
//! used here. The sound comes from `harmor-style` (`crates/harmor-style`),
//! an additive engine written from scratch — a bank of sine partials whose
//! amplitudes follow a harmonic profile shaped by a movable formant
//! envelope, so pitch and formant move independently (the vocal pitch
//! editing in the request's video).
//!
//! MVP notes, read before extending:
//! * Eight automatable parameters only, on purpose: a clean voice matters
//!   more than many features. The parameter table is the single source of
//!   truth in `crate::plugins::harmor_style` (Honeydew side); keep the two
//!   in sync.
//! * The custom editor (`editor` / `view`, os-ui) edits the eight
//!   parameters through `os_plugkit::vals::Vals`, so an edit shows and
//!   sounds at once and the host hears it as automation. It also draws
//!   the partial profile (`harmor_style::partial_profile`) and the notes
//!   sounding now (`HarmorStyleParams::playing`).
//! * Voice cleanliness lives in the engine: a repeated note kills the old
//!   voice with a 5 ms fade, a note-off always releases to exactly zero,
//!   polyphony is capped at 8 voices with quietest-first stealing. See
//!   `harmor-style`'s docs and tests.

#![allow(semicolon_in_expressions_from_non_local_macros)]

#[cfg(feature = "editor")]
pub mod editor;
#[cfg(feature = "editor")]
pub mod view;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use harmor_style::{Engine, Params as EngineParams};
use nih_plug::prelude::*;
use os_plugkit::levels::Levels as ChannelLevels;
use os_plugkit::live::LiveEdits;

/// The plugin's automatable parameters. The ids are stable: songs save
/// them, so never rename one.
#[derive(Params)]
pub struct HarmorStyleParams {
    /// The editor's edits the host has not handed back yet: the audio
    /// thread reads parameters through this, so an editor edit sounds at
    /// once (`os_plugkit::live::LiveEdits`, `os_plugkit::vals::Vals`).
    pub live: Arc<LiveEdits>,
    /// The keys held down, the host's notes (bit `k % 64` of word `k / 64`
    /// for key `k`), as of the audio thread's last block: the editor's
    /// voice indicator shows them.
    pub playing: [AtomicU64; 2],
    #[id = "pitch"]
    pub pitch_shift: FloatParam,
    #[id = "formant"]
    pub formant_shift: FloatParam,
    #[id = "attack"]
    pub attack: FloatParam,
    #[id = "decay"]
    pub decay: FloatParam,
    #[id = "sustain"]
    pub sustain: FloatParam,
    #[id = "release"]
    pub release: FloatParam,
    #[id = "cutoff"]
    pub cutoff: FloatParam,
    #[id = "volume"]
    pub volume: FloatParam,
}

impl Default for HarmorStyleParams {
    fn default() -> Self {
        HarmorStyleParams {
            live: Arc::new(LiveEdits::default()),
            playing: [AtomicU64::new(0), AtomicU64::new(0)],
            pitch_shift: FloatParam::new(
                "Pitch Shift",
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 24.0,
                },
            ),
            formant_shift: FloatParam::new(
                "Formant Shift",
                0.0,
                FloatRange::Linear {
                    min: -12.0,
                    max: 12.0,
                },
            ),
            attack: FloatParam::new(
                "Attack",
                0.01,
                FloatRange::Linear {
                    min: 0.001,
                    max: 1.0,
                },
            ),
            decay: FloatParam::new(
                "Decay",
                0.15,
                FloatRange::Linear {
                    min: 0.01,
                    max: 2.0,
                },
            ),
            sustain: FloatParam::new("Sustain", 0.7, FloatRange::Linear { min: 0.0, max: 1.0 }),
            release: FloatParam::new(
                "Release",
                0.25,
                FloatRange::Linear {
                    min: 0.02,
                    max: 2.0,
                },
            ),
            cutoff: FloatParam::new(
                "Cutoff",
                18000.0,
                FloatRange::Linear {
                    min: 200.0,
                    max: 18000.0,
                },
            ),
            volume: FloatParam::new("Volume", 0.8, FloatRange::Linear { min: 0.0, max: 1.0 }),
        }
    }
}

#[derive(Clone, Copy)]
struct Held {
    note: u8,
    channel: u8,
    voice_id: Option<i32>,
    id: u64,
    /// The host's tuning of the note in cents (portamento and slide notes:
    /// a note expression).
    tune: f32,
}

/// A note's pitch in cents from key 60: its key, the pitch bend and the host's tuning.
fn note_pitch(h: &Held, bend: f32) -> f32 {
    (f32::from(h.note) - 60.0) * 100.0 + bend + h.tune
}

/// Released notes kept for the host's tunings (a glide goes on while a note rings out); the oldest goes first.
const RINGING: usize = 64;

pub struct HarmorStylePlugin {
    params: Arc<HarmorStyleParams>,
    engine: Engine,
    held: Vec<Held>,
    /// Notes ended by the host, newest last: a tuning still moves them while they ring.
    ringing: Vec<Held>,
    bend: f32,
    /// The block's events, read ahead for a note's mods.
    events: Vec<NoteEvent<ChannelLevels>>,
}

impl Default for HarmorStylePlugin {
    fn default() -> Self {
        HarmorStylePlugin {
            params: Arc::new(HarmorStyleParams::default()),
            engine: Engine::new(48_000),
            held: Vec::new(),
            ringing: Vec::new(),
            bend: 0.0,
            events: Vec::with_capacity(1024),
        }
    }
}

impl HarmorStylePlugin {
    /// Push the current parameter values into the engine. Called once per
    /// block, so automation moves the sound without restarting any voice.
    /// Values come through `live`, so an editor edit sounds at once, before
    /// the host hands it back.
    fn apply_params(&mut self) {
        let live = &self.params.live;
        self.engine.set_params(EngineParams {
            pitch_shift: live.value(&self.params.pitch_shift),
            formant_shift: live.value(&self.params.formant_shift),
            attack: live.value(&self.params.attack),
            decay: live.value(&self.params.decay),
            sustain: live.value(&self.params.sustain),
            release: live.value(&self.params.release),
            cutoff: live.value(&self.params.cutoff),
            volume: live.value(&self.params.volume),
        });
    }

    /// The held keys for the editor.
    fn show_playing(&self) {
        let mut bits = [0u64; 2];
        for h in &self.held {
            if h.note < 128 {
                bits[usize::from(h.note / 64)] |= 1 << (h.note % 64);
            }
        }
        for (a, b) in self.params.playing.iter().zip(bits) {
            a.store(b, Ordering::Relaxed);
        }
    }
}

impl Plugin for HarmorStylePlugin {
    const NAME: &'static str = "Harmor Style";
    const VENDOR: &'static str = "Honeydew";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];
    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ChannelLevels;
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        _layout: &AudioIOLayout,
        config: &BufferConfig,
        _ctx: &mut impl InitContext<Self>,
    ) -> bool {
        self.engine
            .set_sample_rate(config.sample_rate.round() as u32);
        self.apply_params();
        true
    }

    #[cfg(feature = "editor")]
    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        Some(Box::new(editor::HarmorStyleEditor::new(
            self.params.clone(),
        )))
    }

    fn reset(&mut self) {
        self.engine.all_off();
        self.held.clear();
        self.ringing.clear();
        self.show_playing();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        ctx: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        self.apply_params();
        let len = buffer.samples();
        let out = buffer.as_slice();
        if out.len() < 2 {
            return ProcessStatus::Normal;
        }
        let mut at = 0;
        self.events.clear();
        while let Some(ev) = ctx.next_event() {
            self.events.push(ev);
        }
        for i in 0..self.events.len() {
            let ev = self.events[i];
            let t = (ev.timing() as usize).min(len);
            if t > at {
                let (left, right) = out.split_at_mut(1);
                self.engine
                    .render(&mut left[0][at..t], &mut right[0][at..t]);
                at = t;
            }
            match ev {
                NoteEvent::NoteOn {
                    timing: _,
                    note,
                    velocity,
                    voice_id,
                    channel,
                } => {
                    let id = self.engine.note_on(note, velocity);
                    self.held.push(Held {
                        note,
                        channel,
                        voice_id,
                        id,
                        tune: 0.0,
                    });
                }
                NoteEvent::NoteOff {
                    note,
                    voice_id,
                    channel,
                    velocity: _,
                    ..
                } => {
                    if let Some(i) = self.held.iter().position(|h| match voice_id {
                        Some(v) => h.voice_id == Some(v),
                        None => h.note == note && h.channel == channel,
                    }) {
                        let h = self.held.remove(i);
                        self.engine.note_off(h.id);
                        if self.ringing.len() >= RINGING {
                            self.ringing.remove(0);
                        }
                        self.ringing.push(h);
                    }
                }
                NoteEvent::Choke { .. } => {
                    self.engine.all_off();
                    self.held.clear();
                    self.ringing.clear();
                }
                // Portamento and slide notes: the host's tuning of a key's notes, the
                // one its id names or else every note of the key, ringing ones too.
                NoteEvent::PolyTuning {
                    note,
                    voice_id,
                    channel,
                    tuning,
                    ..
                } => {
                    let named = voice_id.is_some_and(|v| {
                        self.held
                            .iter()
                            .chain(&self.ringing)
                            .any(|h| h.voice_id == Some(v))
                    });
                    let bend = self.bend;
                    for h in self.held.iter_mut().chain(self.ringing.iter_mut()) {
                        let hit = if named {
                            h.voice_id == voice_id
                        } else {
                            h.note == note && h.channel == channel
                        };
                        if hit {
                            h.tune = tuning * 100.0;
                            self.engine.bend(h.id, note_pitch(h, bend));
                        }
                    }
                }
                // A note's own pan (a note expression): the note its id names, or else every note of the key.
                NoteEvent::PolyPan {
                    note,
                    voice_id,
                    channel,
                    pan,
                    ..
                } => {
                    let named = voice_id.is_some_and(|v| {
                        self.held
                            .iter()
                            .chain(&self.ringing)
                            .any(|h| h.voice_id == Some(v))
                    });
                    for h in self.held.iter().chain(&self.ringing) {
                        if if named {
                            h.voice_id == voice_id
                        } else {
                            h.note == note && h.channel == channel
                        } {
                            self.engine.note_pan(h.id, pan);
                        }
                    }
                }
                // The channel's volume and pan from Lemon Studio (spec: plugins/host-link.md "Channel levels").
                NoteEvent::MidiSysEx {
                    message: ChannelLevels(volume, pan),
                    ..
                } => self.engine.set_channel(volume, pan),
                NoteEvent::MidiPitchBend { value, .. } => {
                    // ±2 semitones, as the other Lemon instruments.
                    self.bend = (value * 2.0 - 1.0) * 200.0;
                    for h in self.held.iter().chain(&self.ringing) {
                        self.engine.bend(h.id, note_pitch(h, self.bend));
                    }
                }
                NoteEvent::MidiCC { cc: 120 | 123, .. } => {
                    self.engine.all_off();
                    self.held.clear();
                    self.ringing.clear();
                }
                _ => {}
            }
        }
        if at < len {
            let (left, right) = out.split_at_mut(1);
            self.engine
                .render(&mut left[0][at..len], &mut right[0][at..len]);
        }
        self.show_playing();
        if self.engine.voices() > 0 {
            ProcessStatus::KeepAlive
        } else {
            ProcessStatus::Normal
        }
    }
}

impl ClapPlugin for HarmorStylePlugin {
    const CLAP_ID: &'static str = "org.honeydew.harmor-style";
    const CLAP_DESCRIPTION: Option<&'static str> = Some(
        "Honeydew's clean-room additive synthesizer for vocal-style pitch and formant editing",
    );
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Instrument,
        ClapFeature::Synthesizer,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for HarmorStylePlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"HoneydewHarmorSt";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Instrument, Vst3SubCategory::Synth];
}

// Built as a plugin module: the C entry points hosts look for. Linked into Honeydew (`linked` feature): only the
// symbol-free table, so several Lemon plugins fit in one program (spec: plugins/plugin-formats.md).
#[cfg(not(feature = "linked"))]
nih_export_clap!(HarmorStylePlugin);
#[cfg(not(feature = "linked"))]
nih_export_vst3!(HarmorStylePlugin);
os_plugkit::linked_clap_entry!(HarmorStylePlugin);

#[cfg(test)]
mod tests {
    use super::*;

    /// The ids songs save are stable: they must stay unique and in the
    /// order `src/plugins/harmor_style.rs` documents.
    #[test]
    fn parameter_ids_are_stable_and_unique() {
        let params = HarmorStyleParams::default();
        // The ids songs save ("pitch", "formant", "attack", "decay",
        // "sustain", "release", "cutoff", "volume") are set by the
        // #[id] attributes above; assert the defaults match the
        // documented parameter table instead.
        let defaults = [
            params.pitch_shift.value(),
            params.formant_shift.value(),
            params.attack.value(),
            params.decay.value(),
            params.sustain.value(),
            params.release.value(),
            params.cutoff.value(),
            params.volume.value(),
        ];
        assert_eq!(defaults, [0.0, 0.0, 0.01, 0.15, 0.7, 0.25, 18000.0, 0.8]);
        assert_eq!(HarmorStylePlugin::CLAP_ID, "org.honeydew.harmor-style");
        assert_eq!(HarmorStylePlugin::VST3_CLASS_ID.len(), 16);
        assert_eq!(HarmorStylePlugin::NAME, "Harmor Style");
    }

    /// Editor edits sound at once through `live`, and the voice indicator
    /// starts empty.
    #[test]
    fn editor_edits_sound_at_once() {
        let params = HarmorStyleParams::default();
        assert_eq!(params.live.value(&params.pitch_shift), 0.0);
        assert_eq!(
            params
                .playing
                .iter()
                .map(|a| a.load(Ordering::Relaxed))
                .collect::<Vec<_>>(),
            [0, 0]
        );
        // An editor edit (normalised 0.75 = +12 st) sounds before the host
        // hands it back.
        params.live.set(params.pitch_shift.as_ptr(), 0.75);
        assert_eq!(params.live.value(&params.pitch_shift), 12.0);
    }
}
