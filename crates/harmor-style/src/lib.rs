// Copyright (C) 2026 The Honeydew contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//! Harmor Style: a clean-room additive synthesizer engine for Honeydew.
//!
//! This is **not** Harmor, and it contains no code, presets, samples or
//! assets from Harmor or FL Studio Mobile. It is a synthesizer written from
//! scratch in the style of an additive / resynthesis synth: a bank of sine
//! partials whose amplitudes follow a harmonic profile shaped by a movable
//! formant envelope, so pitch and formant can move independently — the part
//! of the Harmor workflow the video in the request shows (editing a vocal's
//! pitch).
//!
//! # Design priorities (in this order)
//!
//! 1. **Clean, clear sound.** One voice's partials are normalised by the sum
//!    of their amplitudes, the master is soft-clipped, and every output is
//!    clamped and flushed (no NaN, no denormals, no DC build-up).
//! 2. **No stacking in the piano roll.** A note-on for a pitch that is
//!    already sounding kills the old voice with a short (5 ms) fade instead
//!    of layering a second voice on top of it. A note-off always enters a
//!    release that reaches exactly zero and frees the voice. Polyphony is
//!    capped (8 voices); when the cap is hit, the quietest released voice
//!    (or the oldest voice) is stolen with the same short fade — never an
//!    abrupt cut, never a stuck note.
//! 3. **Few features, done well.** Eight automatable parameters only
//!    (pitch shift, formant shift, ADSR, cutoff, volume). Complexity was
//!    deliberately left out in favour of a voice that ends cleanly.
//!
//! # Next phase (not built here)
//!
//! Vocal correction in the style of NewTone (flattening / levelling a vocal's
//! pitch) is the planned next phase. The seam for it is [`analyze_pitch_track`]:
//! it returns a time-stamped pitch curve (`frequency_hz` + `confidence` per
//! window) that a future correction stage can quantise / flatten before the
//! partials are resynthesised. Nothing in this crate needs a big rework to
//! add that stage: it consumes [`PitchPoint`]s and produces a corrected
//! pitch curve, which the engine already applies per voice
//! ([`Engine::bend`]).
//!
//! Time-varying resynthesis *is* built here (Phase 2): [`analyze_partial_tracks`]
//! follows partials frame by frame and [`resynthesize`] plays the resulting
//! [`PartialTrack`]s back with per-sample interpolation, so a vocal's partials
//! can move in frequency and amplitude over time instead of being frozen in
//! one window.

use std::f32::consts::{FRAC_PI_4, TAU};

/// Number of sine partials in the additive bank.
pub const MAX_PARTIALS: usize = 64;
/// Maximum simultaneous voices. Kept small on purpose: it bounds how much
/// can ever pile up in the piano roll.
pub const MAX_VOICES: usize = 8;
/// How long a killed / stolen voice takes to fade out (seconds). Short
/// enough to be inaudible as a tail, long enough to never click.
pub const KILL_FADE_SECS: f32 = 0.005;

/// The synth's parameters. All of them are automatable in the plugin
/// wrapper (`vendor/lemon-studio/harmor-style`); the names and ranges here
/// are the single source of truth, mirrored in
/// `src/plugins/harmor_style.rs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Pitch shift in semitones (-24..+24). Moves the fundamental and every
    /// partial together; the formant peaks do not move with it.
    pub pitch_shift: f32,
    /// Formant shift in semitones (-12..+12). Moves the formant peaks
    /// (the spectral envelope) without moving the pitch.
    pub formant_shift: f32,
    /// Envelope attack, seconds (0.001..1.0).
    pub attack: f32,
    /// Envelope decay, seconds (0.01..2.0).
    pub decay: f32,
    /// Envelope sustain level (0..1).
    pub sustain: f32,
    /// Envelope release, seconds (0.02..2.0).
    pub release: f32,
    /// One-pole low-pass cutoff, Hz (200..18000).
    pub cutoff: f32,
    /// Master volume (0..1).
    pub volume: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            pitch_shift: 0.0,
            formant_shift: 0.0,
            attack: 0.01,
            decay: 0.15,
            sustain: 0.7,
            release: 0.25,
            cutoff: 18000.0,
            volume: 0.8,
        }
    }
}

impl Params {
    /// Clamp every field to its range.
    pub fn clamped(self) -> Self {
        Params {
            pitch_shift: self.pitch_shift.clamp(-24.0, 24.0),
            formant_shift: self.formant_shift.clamp(-12.0, 12.0),
            attack: self.attack.clamp(0.001, 1.0),
            decay: self.decay.clamp(0.01, 2.0),
            sustain: self.sustain.clamp(0.0, 1.0),
            release: self.release.clamp(0.02, 2.0),
            cutoff: self.cutoff.clamp(200.0, 18000.0),
            volume: self.volume.clamp(0.0, 1.0),
        }
    }
}

/// A MIDI note number as a frequency in Hz (A4 = 440 Hz).
pub fn note_frequency(note: u8) -> f32 {
    440.0 * 2.0f32.powf((f32::from(note) - 69.0) / 12.0)
}

/// The formant envelope: how loud partial `harmonic` is, before the
/// harmonic falloff. Two broad vocal-like peaks (around the 3rd and 9th
/// partials) over a floor, so the sound stays vocal even when the peaks
/// move. `formant_ratio` is `2^(formant_shift_semitones / 12)`: the peaks
/// are evaluated at `harmonic / formant_ratio`, which moves them without
/// moving the pitch.
fn formant_gain(harmonic: f32, formant_ratio: f32) -> f32 {
    let x = (harmonic / formant_ratio).max(0.5);
    let log = x.log2();
    let peak = |center: f32, width: f32, gain: f32| {
        let d = (log - center.log2()) / width;
        gain * (-d * d).exp()
    };
    // The floor keeps the fundamental prominent (a clear voice needs its
    // fundamental to dominate); the peaks add the vocal colour on top.
    (0.5 + peak(3.0, 0.6, 0.6) + peak(9.0, 0.8, 0.4)).min(1.3)
}

/// The base amplitude of a partial before the formant envelope: a
/// saw-like `1 / n` falloff, so the fundamental dominates and the sound
/// stays clear instead of harsh.
fn base_amplitude(harmonic: f32) -> f32 {
    1.0 / harmonic
}

/// The partial amplitudes the engine plays for a formant shift, normalised
/// so they sum to 1.0: the same profile [`Voice::retune`] loads, and the
/// editor draws as its spectrum / partial display. One source of truth, so
/// what the editor shows is what the synth sounds like. `count` is capped
/// at [`MAX_PARTIALS`].
pub fn partial_profile(formant_shift: f32, count: usize) -> Vec<f32> {
    let count = count.min(MAX_PARTIALS);
    let ratio = 2.0f32.powf(formant_shift.clamp(-12.0, 12.0) / 12.0);
    let mut amps: Vec<f32> = (0..count)
        .map(|n| {
            let harmonic = (n + 1) as f32;
            base_amplitude(harmonic) * formant_gain(harmonic, ratio)
        })
        .collect();
    let sum = amps.iter().sum::<f32>().max(1e-6);
    for amp in &mut amps {
        *amp /= sum;
    }
    amps
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// An ADSR envelope that always ends: release decays exponentially to
/// exactly zero and the voice is freed, so a note can never ring on
/// forever and pile up under the next note.
#[derive(Clone, Debug)]
struct Adsr {
    stage: Stage,
    level: f32,
    attack: f32,
    decay: f32,
    sustain: f32,
    release: f32,
    sample_rate: f32,
}

impl Adsr {
    fn new(sample_rate: f32) -> Self {
        Adsr {
            stage: Stage::Idle,
            level: 0.0,
            attack: 0.01,
            decay: 0.15,
            sustain: 0.7,
            release: 0.25,
            sample_rate,
        }
    }

    fn set_params(&mut self, p: &Params) {
        self.attack = p.attack;
        self.decay = p.decay;
        self.sustain = p.sustain;
        self.release = p.release;
    }

    fn note_on(&mut self) {
        self.stage = Stage::Attack;
    }

    fn note_off(&mut self) {
        if self.stage != Stage::Idle {
            self.stage = Stage::Release;
        }
    }

    /// Advance one sample and return the current level.
    fn next(&mut self) -> f32 {
        match self.stage {
            Stage::Idle => 0.0,
            Stage::Attack => {
                let step = 1.0 / (self.attack.max(0.001) * self.sample_rate);
                self.level += step;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = Stage::Decay;
                }
                self.level
            }
            Stage::Decay => {
                // Exponential approach to sustain; ~95% there after `decay`.
                let tau = (self.decay.max(0.005) / 3.0) * self.sample_rate;
                let k = 1.0 - (-1.0 / tau).exp();
                self.level += (self.sustain - self.level) * k;
                if (self.level - self.sustain).abs() < 0.002 {
                    self.level = self.sustain;
                    if self.sustain < 0.002 {
                        // Sustain at zero is silence: free the voice instead
                        // of holding a dead voice forever.
                        self.level = 0.0;
                        self.stage = Stage::Idle;
                    } else {
                        self.stage = Stage::Sustain;
                    }
                }
                self.level
            }
            Stage::Sustain => self.sustain,
            Stage::Release => {
                let tau = (self.release.max(0.01) / 3.0) * self.sample_rate;
                let k = 1.0 - (-1.0 / tau).exp();
                self.level *= 1.0 - k;
                if self.level < 0.0005 {
                    self.level = 0.0;
                    self.stage = Stage::Idle;
                }
                self.level
            }
        }
    }

    fn is_idle(&self) -> bool {
        self.stage == Stage::Idle
    }

    fn level(&self) -> f32 {
        self.level
    }
}

/// One sounding note: 64 phase-continuous sine partials, an ADSR envelope
/// and a one-pole low-pass. Phases are accumulators, so a pitch or formant
/// change never restarts a partial mid-cycle (no clicks, no phase jumps).
struct Voice {
    id: u64,
    note: u8,
    /// The note's frequency before pitch shift / bend.
    base_freq: f32,
    /// Current fundamental after pitch shift and bend.
    freq: f32,
    /// Pitch offset in cents from the note (bend / slide).
    pitch_cents: f32,
    velocity: f32,
    pan: f32,
    phases: [f32; MAX_PARTIALS],
    /// Per-partial amplitudes for the current formant setting.
    amps: [f32; MAX_PARTIALS],
    /// Sum of `amps`: the partials are divided by it, so one voice peaks
    /// near 1.0 no matter the formant setting.
    amp_sum: f32,
    env: Adsr,
    filter_coeff: f32,
    filter_state: f32,
    /// True while the voice is being killed (retrigger / steal): it keeps
    /// rendering while `fade` falls to zero, then it is freed.
    dying: bool,
    fade: f32,
    fade_step: f32,
}

impl Voice {
    fn new(id: u64, note: u8, velocity: f32, params: &Params, sample_rate: f32) -> Self {
        let mut voice = Voice {
            id,
            note,
            base_freq: note_frequency(note),
            freq: 0.0,
            pitch_cents: 0.0,
            velocity: velocity.clamp(0.0, 1.0),
            pan: 0.0,
            phases: [0.0; MAX_PARTIALS],
            amps: [0.0; MAX_PARTIALS],
            amp_sum: 1.0,
            env: Adsr::new(sample_rate),
            filter_coeff: 1.0,
            filter_state: 0.0,
            dying: false,
            fade: 1.0,
            fade_step: 1.0 / (KILL_FADE_SECS * sample_rate),
        };
        voice.env.set_params(params);
        voice.retune(params);
        voice.env.note_on();
        voice
    }

    /// Recompute frequency, partial amplitudes and filter from the current
    /// parameters (called when the params or the bend change).
    fn retune(&mut self, params: &Params) {
        self.freq = self.base_freq
            * 2.0f32.powf(params.pitch_shift / 12.0)
            * 2.0f32.powf(self.pitch_cents / 1200.0);
        let profile = partial_profile(params.formant_shift, MAX_PARTIALS);
        self.amps.copy_from_slice(&profile);
        self.amp_sum = self.amps.iter().sum::<f32>().max(1e-6);
        let cutoff = params.cutoff.clamp(200.0, 18000.0);
        self.filter_coeff = 1.0 - (-TAU * cutoff / self.env.sample_rate).exp();
    }

    /// Start the short fade-out used for retrigger / voice stealing.
    fn kill(&mut self) {
        if !self.dying {
            self.dying = true;
            self.fade = 1.0;
        }
    }

    /// Render this voice into `left` / `right` (same length). Returns true
    /// when the voice is finished and may be freed: its envelope is idle,
    /// or its kill fade has reached zero.
    fn render_into(&mut self, left: &mut [f32], right: &mut [f32], sample_rate: f32) -> bool {
        for j in 0..left.len() {
            let env = self.env.next();
            if self.env.is_idle() {
                // No tail left in the filter either: the voice ends exactly
                // at zero, so nothing leaks into the next note.
                self.filter_state = 0.0;
            }
            if self.dying {
                self.fade -= self.fade_step;
                if self.fade <= 0.0 {
                    self.fade = 0.0;
                }
            }
            let mut s = 0.0f32;
            for n in 0..MAX_PARTIALS {
                let harmonic = (n + 1) as f32;
                self.phases[n] += self.freq * harmonic / sample_rate;
                if self.phases[n] >= 1.0 {
                    self.phases[n] -= 1.0;
                }
                s += self.amps[n] * (self.phases[n] * TAU).sin();
            }
            s /= self.amp_sum;
            s *= env * self.velocity;
            self.filter_state += self.filter_coeff * (s - self.filter_state);
            let out = self.filter_state * self.fade;
            let angle = (self.pan + 1.0) * FRAC_PI_4;
            left[j] += out * angle.cos();
            right[j] += out * angle.sin();
        }
        self.env.is_idle() || (self.dying && self.fade <= 0.0)
    }
}

/// The additive synth engine: voice management plus the master stage.
///
/// Voice rules (the clean-sound guarantee):
/// * a note-on for a pitch that is already sounding kills the old voice
///   with a 5 ms fade — it never layers a second voice on the same pitch;
/// * a note-off always releases to exactly zero and frees the voice;
/// * at most [`MAX_VOICES`] non-dying voices sound at once; stealing takes
///   the quietest released voice first, else the oldest, always with the
///   5 ms fade — never an abrupt cut, never a stuck note.
pub struct Engine {
    sample_rate: f32,
    params: Params,
    voices: Vec<Voice>,
    next_id: u64,
    channel_volume: f32,
    channel_pan: f32,
}

impl Engine {
    /// Create an engine. `sample_rate` is in Hz (e.g. 48000).
    pub fn new(sample_rate: u32) -> Self {
        Engine {
            sample_rate: sample_rate.max(1) as f32,
            params: Params::default(),
            voices: Vec::new(),
            next_id: 1,
            channel_volume: 1.0,
            channel_pan: 0.0,
        }
    }

    /// Change the sample rate. Existing voices keep their phase (no click);
    /// their envelopes and kill fades follow the new rate.
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        self.sample_rate = sample_rate.max(1) as f32;
        for voice in &mut self.voices {
            voice.env.sample_rate = self.sample_rate;
            voice.fade_step = 1.0 / (KILL_FADE_SECS * self.sample_rate);
            voice.retune(&self.params);
        }
    }

    /// Apply new parameters (called once per audio block by the host).
    /// Retunes every sounding voice without restarting any partial.
    pub fn set_params(&mut self, params: Params) {
        self.params = params.clamped();
        for voice in &mut self.voices {
            voice.env.set_params(&self.params);
            voice.retune(&self.params);
        }
    }

    /// The current parameters.
    pub fn params(&self) -> Params {
        self.params
    }

    /// Start a note. Returns the voice id the host uses to end / bend it.
    /// A note that is already sounding is killed first (short fade), so a
    /// repeated note in the piano roll never doubles up.
    pub fn note_on(&mut self, note: u8, velocity: f32) -> u64 {
        for voice in self.voices.iter_mut() {
            if voice.note == note && !voice.dying {
                voice.kill();
            }
        }
        let live = self.voices.iter().filter(|v| !v.dying).count();
        if live >= MAX_VOICES {
            self.steal_one();
        }
        let id = self.next_id;
        self.next_id += 1;
        self.voices.push(Voice::new(
            id,
            note,
            velocity,
            &self.params,
            self.sample_rate,
        ));
        id
    }

    /// Steal one voice, with the kill fade: the quietest released voice
    /// first, otherwise the oldest sounding voice.
    fn steal_one(&mut self) {
        let mut best: Option<usize> = None;
        let mut best_level = f32::MAX;
        for (i, voice) in self.voices.iter().enumerate() {
            if voice.dying {
                continue;
            }
            let releasing = voice.env.stage == Stage::Release;
            let level = voice.env.level();
            let score = if releasing { level } else { level + 10.0 };
            if score < best_level {
                best_level = score;
                best = Some(i);
            }
        }
        if let Some(i) = best {
            self.voices[i].kill();
        }
    }

    /// End a note: it enters its release and is freed when the release
    /// reaches zero. Unknown ids are ignored.
    pub fn note_off(&mut self, id: u64) {
        if let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) {
            voice.env.note_off();
        }
    }

    /// Retune a sounding voice by `pitch_cents` from its note (pitch bend
    /// and piano-roll slides). Phase-continuous: no click.
    pub fn bend(&mut self, id: u64, pitch_cents: f32) {
        if let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) {
            voice.pitch_cents = pitch_cents;
            voice.retune(&self.params);
        }
    }

    /// Pan one voice (-1 left .. +1 right).
    pub fn note_pan(&mut self, id: u64, pan: f32) {
        if let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) {
            voice.pan = pan.clamp(-1.0, 1.0);
        }
    }

    /// The channel's volume (0..1) and pan (-1..+1), as the host sends them.
    pub fn set_channel(&mut self, volume: f32, pan: f32) {
        self.channel_volume = volume.clamp(0.0, 1.0);
        self.channel_pan = pan.clamp(-1.0, 1.0);
    }

    /// Stop everything with the short kill fade (panic / all-sound-off):
    /// fast, but still click-free.
    pub fn all_off(&mut self) {
        for voice in self.voices.iter_mut() {
            voice.kill();
        }
    }

    /// Alias for [`Engine::all_off`].
    pub fn panic(&mut self) {
        self.all_off();
    }

    /// Number of voices still sounding (including releasing and fading
    /// ones). The host uses this to decide whether to keep the plugin alive.
    pub fn voices(&self) -> usize {
        self.voices.len()
    }

    /// Render `left` / `right` (same length; the shorter length wins).
    /// Writes silence when no voice is sounding. The master is
    /// soft-clipped, so even a full piano roll cannot hard-clip.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        let len = left.len().min(right.len());
        for (l, r) in left.iter_mut().zip(right.iter_mut()).take(len) {
            *l = 0.0;
            *r = 0.0;
        }
        let mut i = 0;
        while i < self.voices.len() {
            let done =
                self.voices[i].render_into(&mut left[..len], &mut right[..len], self.sample_rate);
            if done {
                self.voices.remove(i);
            } else {
                i += 1;
            }
        }
        let angle = (self.channel_pan + 1.0) * FRAC_PI_4;
        let (gl, gr) = (
            angle.cos() * self.channel_volume * self.params.volume,
            angle.sin() * self.channel_volume * self.params.volume,
        );
        for j in 0..len {
            left[j] = flush(soft_clip(left[j] * gl));
            right[j] = flush(soft_clip(right[j] * gr));
        }
    }
}

/// Gentle soft clip: near-linear below ~0.7, saturating smoothly above it,
/// so a loud chord rounds off instead of hard-clipping.
fn soft_clip(x: f32) -> f32 {
    x.tanh().clamp(-1.0, 1.0)
}

/// Flush denormals and non-finite values to exact zero.
fn flush(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-18 {
        0.0
    } else {
        x
    }
}

/// The spectrum of a sound: the magnitude and phase of its first partials
/// at a given fundamental. Produced by [`analyze_partials`] — a simple
/// windowed DFT, run offline (not on the audio thread).
#[derive(Clone, Debug, PartialEq)]
pub struct PartialSpectrum {
    pub fundamental_hz: f32,
    /// Linear magnitudes, one per partial (partial 1 is the fundamental).
    pub magnitudes: Vec<f32>,
    /// Phases in radians, one per partial.
    pub phases: Vec<f32>,
}

/// Analyse `samples` (mono) and return the magnitudes / phases of its
/// first `count` partials at `fundamental_hz`.
///
/// This is deliberately simple — a Hann-windowed DFT at the harmonic
/// frequencies — and it is the hook for vocal resynthesis: a sample's
/// partials can be loaded into the engine's partial table. The time-varying
/// version is [`analyze_partial_tracks`]: it runs this analysis once per
/// frame and follows each partial across frames.
pub fn analyze_partials(
    samples: &[f32],
    sample_rate: u32,
    fundamental_hz: f32,
    count: usize,
) -> PartialSpectrum {
    let count = count.min(MAX_PARTIALS);
    let mut spectrum = PartialSpectrum {
        fundamental_hz,
        magnitudes: vec![0.0; count],
        phases: vec![0.0; count],
    };
    if samples.is_empty() || sample_rate == 0 || fundamental_hz <= 0.0 || count == 0 {
        return spectrum;
    }
    let n = samples.len();
    let mut win_sum = 0.0f32;
    let mut windowed = Vec::with_capacity(n);
    for (i, &x) in samples.iter().enumerate() {
        let w = 0.5 - 0.5 * ((TAU * i as f32) / n as f32).cos();
        win_sum += w;
        windowed.push(x * w);
    }
    if win_sum <= 0.0 {
        return spectrum;
    }
    let sr = sample_rate as f32;
    for p in 0..count {
        let freq = fundamental_hz * (p + 1) as f32;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &x) in windowed.iter().enumerate() {
            let phase = TAU * freq * i as f32 / sr;
            re += x * phase.cos();
            im -= x * phase.sin();
        }
        spectrum.magnitudes[p] = 2.0 * (re * re + im * im).sqrt() / win_sum;
        spectrum.phases[p] = im.atan2(re);
    }
    spectrum
}

/// One point of a pitch curve: the estimated fundamental at `time_secs`,
/// with `confidence` 0..1. Produced by [`analyze_pitch_track`].
///
/// This is the seam for the planned next phase (vocal correction in the
/// style of NewTone): a correction stage will take these points, flatten /
/// quantise the curve, and the engine already applies a corrected pitch
/// per voice through [`Engine::bend`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PitchPoint {
    pub time_secs: f32,
    pub frequency_hz: f32,
    /// 0 = no pitch found, 1 = a very clean periodic signal.
    pub confidence: f32,
}

/// Estimate a pitch curve for `samples` (mono) by autocorrelation, one
/// point per hop. Offline analysis only — it is too heavy for the audio
/// thread. Returns an empty track for empty input.
pub fn analyze_pitch_track(
    samples: &[f32],
    sample_rate: u32,
    window_secs: f32,
    hop_secs: f32,
) -> Vec<PitchPoint> {
    use std::cmp::Ordering;
    let mut track = Vec::new();
    if samples.is_empty() || sample_rate == 0 {
        return track;
    }
    let sr = sample_rate as f32;
    let window = ((window_secs * sr) as usize).clamp(256, 8192);
    let hop = ((hop_secs * sr) as usize).clamp(128, window);
    // Search 50..1000 Hz.
    let min_lag = (sr / 1000.0).max(1.0) as usize;
    let max_lag = (sr / 50.0) as usize;
    let mut start = 0usize;
    while start + window <= samples.len() {
        let win = &samples[start..start + window];
        let mean = win.iter().sum::<f32>() / win.len() as f32;
        let energy: f32 = win.iter().map(|x| (x - mean) * (x - mean)).sum();
        let time_secs = (start as f32 + window as f32 / 2.0) / sr;
        if energy < 1e-8 {
            track.push(PitchPoint {
                time_secs,
                frequency_hz: 0.0,
                confidence: 0.0,
            });
            start += hop;
            continue;
        }
        let top = max_lag.min(window - 1);
        let mut corrs = Vec::with_capacity(top.saturating_sub(min_lag) + 1);
        for lag in min_lag..=top {
            let mut corr = 0.0f32;
            for i in 0..window - lag {
                corr += (win[i] - mean) * (win[i + lag] - mean);
            }
            corrs.push(corr / energy);
        }
        let mut frequency_hz = 0.0f32;
        let mut confidence = 0.0f32;
        if let Some((best_i, &best)) = corrs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        {
            let mut lag = (min_lag + best_i) as f32;
            if best_i > 0 && best_i + 1 < corrs.len() {
                let (a, b, c) = (corrs[best_i - 1], corrs[best_i], corrs[best_i + 1]);
                let denom = a - 2.0 * b + c;
                if denom.abs() > 1e-9 {
                    lag += 0.5 * (a - c) / denom;
                }
            }
            if lag > 0.0 {
                frequency_hz = sr / lag;
            }
            confidence = best.clamp(0.0, 1.0);
        }
        track.push(PitchPoint {
            time_secs,
            frequency_hz,
            confidence,
        });
        start += hop;
    }
    track
}

/// One sample of a tracked partial: its frequency and amplitude at
/// `time_secs`. Produced by [`analyze_partial_tracks`], consumed by
/// [`resynthesize`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackPoint {
    pub time_secs: f32,
    pub frequency_hz: f32,
    pub amplitude: f32,
}

/// One partial followed across the frames of an analysis: a sine that
/// moves in frequency and amplitude over time, instead of a single frozen
/// spectrum. A track is born when a partial appears in a frame, follows
/// the nearest partial in the next frames (frequency continuity), and
/// ends when it is not found for two frames in a row.
///
/// This is the time-varying resynthesis data (Phase 2). It is deliberately
/// capped at [`MAX_PARTIALS`] tracks and pruned to partials that carry
/// real energy, so the analysis stays cheap and the resynthesis stays
/// clean: weak, flickering partials are dropped rather than resynthesised
/// as noise.
#[derive(Clone, Debug, PartialEq)]
pub struct PartialTrack {
    /// The harmonic this track started as (1 = the fundamental). A track
    /// keeps its birth harmonic even as its frequency glides.
    pub harmonic: usize,
    /// One point per frame the track covers, in time order.
    pub points: Vec<TrackPoint>,
}

impl PartialTrack {
    /// The track's first / last time, or 0.0 for an empty track.
    pub fn start_secs(&self) -> f32 {
        self.points.first().map_or(0.0, |p| p.time_secs)
    }

    pub fn end_secs(&self) -> f32 {
        self.points.last().map_or(0.0, |p| p.time_secs)
    }

    /// The loudest amplitude the track ever reaches.
    pub fn max_amplitude(&self) -> f32 {
        self.points.iter().fold(0.0f32, |m, p| m.max(p.amplitude))
    }

    /// The track's frequency at `time_secs`, linearly interpolated
    /// between its points; held at the ends.
    pub fn frequency_at(&self, time_secs: f32) -> f32 {
        self.value_at(time_secs, |p| p.frequency_hz)
    }

    /// The track's amplitude at `time_secs`, linearly interpolated between
    /// its points. Zero before the track starts, and ramping to zero over
    /// [`KILL_FADE_SECS`] after its last point, so a track never starts or
    /// ends mid-cycle with a click.
    pub fn amplitude_at(&self, time_secs: f32) -> f32 {
        let Some(first) = self.points.first() else {
            return 0.0;
        };
        let Some(last) = self.points.last() else {
            return 0.0;
        };
        if time_secs < first.time_secs {
            return 0.0;
        }
        if time_secs > last.time_secs {
            let past = time_secs - last.time_secs;
            if past >= KILL_FADE_SECS {
                return 0.0;
            }
            return last.amplitude * (1.0 - past / KILL_FADE_SECS);
        }
        self.value_at(time_secs, |p| p.amplitude)
    }

    fn value_at(&self, time_secs: f32, pick: fn(&TrackPoint) -> f32) -> f32 {
        let Some(first) = self.points.first() else {
            return 0.0;
        };
        if self.points.len() == 1 || time_secs <= first.time_secs {
            return pick(first);
        }
        let Some(last) = self.points.last() else {
            return 0.0;
        };
        if time_secs >= last.time_secs {
            return pick(last);
        }
        for w in self.points.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            if time_secs >= a.time_secs && time_secs <= b.time_secs {
                let span = (b.time_secs - a.time_secs).max(1e-6);
                let t = (time_secs - a.time_secs) / span;
                return pick(a) * (1.0 - t) + pick(b) * t;
            }
        }
        pick(last)
    }
}

/// A partial being tracked across frames: its points so far, the frame it
/// was last seen in, and its last frequency (for the continuity match).
struct TrackBuilder {
    harmonic: usize,
    points: Vec<TrackPoint>,
    last_frame: usize,
    last_freq: f32,
    /// Already matched to a partial in the frame being processed.
    used: bool,
}

/// Analyse `samples` (mono) frame by frame and follow its partials across
/// frames, returning one [`PartialTrack`] per partial that carries real
/// energy (at most [`MAX_PARTIALS`]).
///
/// Each frame is a Hann-windowed DFT at the harmonics of that frame's
/// fundamental ([`analyze_partials`]); the fundamental itself comes from
/// [`analyze_pitch_track`] when it is confident, else from
/// `fundamental_hz`. A partial joins the open track whose last frequency
/// is nearest to it (within 8% of its frequency, at least 8 Hz); a partial
/// with no track near it starts a new one. A track survives one missed
/// frame (a brief dropout), then closes. Tracks shorter than two frames
/// and tracks quieter than 1% of the loudest are dropped.
///
/// Offline analysis only — it is too heavy for the audio thread. Returns
/// an empty list for empty input.
pub fn analyze_partial_tracks(
    samples: &[f32],
    sample_rate: u32,
    fundamental_hz: f32,
    window_secs: f32,
    hop_secs: f32,
) -> Vec<PartialTrack> {
    let mut tracks = Vec::new();
    if samples.is_empty() || sample_rate == 0 || fundamental_hz <= 0.0 {
        return tracks;
    }
    let sr = sample_rate as f32;
    let window = ((window_secs * sr) as usize).clamp(256, 8192);
    let hop = ((hop_secs * sr) as usize).clamp(128, window);
    let pitch = analyze_pitch_track(samples, sample_rate, window_secs, hop_secs);
    let mut open: Vec<TrackBuilder> = Vec::new();
    let mut frame = 0usize;
    let mut start = 0usize;
    while start + window <= samples.len() {
        let time_secs = (start as f32 + window as f32 / 2.0) / sr;
        let f0 = pitch
            .get(frame)
            .filter(|p| p.confidence > 0.3 && p.frequency_hz > 0.0)
            .map_or(fundamental_hz, |p| p.frequency_hz);
        let spectrum = analyze_partials(
            &samples[start..start + window],
            sample_rate,
            f0,
            MAX_PARTIALS,
        );
        let frame_max = spectrum.magnitudes.iter().fold(0.0f32, |m, &v| m.max(v));
        // Strongest partials first, so a loud partial claims its track
        // before a quiet neighbour can steal it.
        let mut order: Vec<usize> = (0..spectrum.magnitudes.len()).collect();
        order.sort_by(|&a, &b| {
            spectrum.magnitudes[b]
                .partial_cmp(&spectrum.magnitudes[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for b in open.iter_mut() {
            b.used = false;
        }
        for &p in &order {
            let amp = spectrum.magnitudes[p];
            if amp < 0.005 || amp < 0.01 * frame_max {
                continue;
            }
            let freq = f0 * (p + 1) as f32;
            let tol = (0.08 * freq).max(8.0);
            let mut best: Option<usize> = None;
            let mut best_diff = f32::MAX;
            for (i, b) in open.iter().enumerate() {
                if b.used || frame.saturating_sub(b.last_frame) > 1 {
                    continue;
                }
                let diff = (b.last_freq - freq).abs();
                if diff <= tol && diff < best_diff {
                    best_diff = diff;
                    best = Some(i);
                }
            }
            let point = TrackPoint {
                time_secs,
                frequency_hz: freq,
                amplitude: amp,
            };
            match best {
                Some(i) => {
                    open[i].used = true;
                    open[i].points.push(point);
                    open[i].last_frame = frame;
                    open[i].last_freq = freq;
                }
                None => open.push(TrackBuilder {
                    harmonic: p + 1,
                    points: vec![point],
                    last_frame: frame,
                    last_freq: freq,
                    used: true,
                }),
            }
        }
        // Close tracks that missed two frames in a row; the rest stay open.
        let mut kept: Vec<TrackBuilder> = Vec::new();
        for b in open {
            if frame.saturating_sub(b.last_frame) > 1 {
                if b.points.len() >= 2 {
                    tracks.push(PartialTrack {
                        harmonic: b.harmonic,
                        points: b.points,
                    });
                }
            } else {
                kept.push(b);
            }
        }
        open = kept;
        start += hop;
        frame += 1;
    }
    for b in open {
        if b.points.len() >= 2 {
            tracks.push(PartialTrack {
                harmonic: b.harmonic,
                points: b.points,
            });
        }
    }
    // Prune the quietest: only partials that carry real energy survive,
    // and never more than the engine's partial bank.
    let loudest = tracks
        .iter()
        .map(|t| t.max_amplitude())
        .fold(0.0f32, |m, v| m.max(v));
    tracks.retain(|t| t.max_amplitude() >= 0.01 * loudest);
    tracks.sort_by(|a, b| {
        b.max_amplitude()
            .partial_cmp(&a.max_amplitude())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    tracks.truncate(MAX_PARTIALS);
    tracks.sort_by_key(|t| t.harmonic);
    tracks
}

/// Resynthesise `tracks` (see [`analyze_partial_tracks`]) as mono audio:
/// one phase-continuous sine per track, its frequency and amplitude
/// interpolated between the track's points every sample, so frame changes
/// never click. A track's phase starts at zero, so it fades in from
/// silence; its amplitude ramps to zero after its last point
/// ([`PartialTrack::amplitude_at`]).
///
/// The whole buffer gets a 5 ms fade at both ends, and the output is
/// peak-guarded to 1.0 (scaled down only when it would exceed it), so a
/// resynthesis can never hard-clip. Returns an empty buffer for empty
/// tracks, a zero sample rate or a non-positive duration.
pub fn resynthesize(tracks: &[PartialTrack], sample_rate: u32, duration_secs: f32) -> Vec<f32> {
    if tracks.is_empty() || sample_rate == 0 || duration_secs <= 0.0 {
        return Vec::new();
    }
    let sr = sample_rate as f32;
    let n = (duration_secs * sr) as usize;
    let mut out = vec![0.0f32; n];
    let mut phases = vec![0.0f32; tracks.len()];
    for (i, o) in out.iter_mut().enumerate() {
        let t = i as f32 / sr;
        let mut s = 0.0f32;
        for (k, track) in tracks.iter().enumerate() {
            let amp = track.amplitude_at(t);
            if amp <= 0.0 {
                continue;
            }
            let freq = track.frequency_at(t);
            if freq <= 0.0 {
                continue;
            }
            phases[k] += freq / sr;
            if phases[k] >= 1.0 {
                phases[k] -= 1.0;
            }
            s += amp * (phases[k] * TAU).sin();
        }
        *o = s;
    }
    // 5 ms fades at both ends: the buffer starts and ends at zero.
    let fade = ((KILL_FADE_SECS * sr) as usize).min(n / 2);
    for i in 0..fade {
        let g = i as f32 / fade as f32;
        out[i] *= g;
        out[n - 1 - i] *= g;
    }
    let peak = out.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if peak > 1.0 {
        let g = 1.0 / peak;
        for v in &mut out {
            *v *= g;
        }
    }
    for v in &mut out {
        *v = flush(*v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    fn render_secs(engine: &mut Engine, secs: f32) -> (Vec<f32>, Vec<f32>) {
        let n = (secs * SR as f32) as usize;
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        engine.render(&mut left, &mut right);
        (left, right)
    }

    fn peak(buf: &[f32]) -> f32 {
        buf.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    }

    #[test]
    fn silence_when_no_voices() {
        let mut engine = Engine::new(SR);
        let (left, right) = render_secs(&mut engine, 0.1);
        assert!(left.iter().all(|&v| v == 0.0));
        assert!(right.iter().all(|&v| v == 0.0));
        assert_eq!(engine.voices(), 0);
    }

    #[test]
    fn note_on_renders_finite_nonzero() {
        let mut engine = Engine::new(SR);
        engine.note_on(69, 1.0);
        let (left, right) = render_secs(&mut engine, 0.2);
        assert!(left.iter().chain(&right).all(|v| v.is_finite()));
        assert!(peak(&left) > 0.05, "a held note must be audible");
        assert!(engine.voices() > 0);
    }

    #[test]
    fn note_off_release_reaches_silence_and_frees_the_voice() {
        let mut engine = Engine::new(SR);
        let id = engine.note_on(69, 1.0);
        render_secs(&mut engine, 0.1);
        engine.note_off(id);
        // Release (0.25 s default) plus margin: the voice must be gone.
        let (left, _) = render_secs(&mut engine, 2.0);
        let tail = &left[left.len() - 4800..];
        assert!(
            tail.iter().all(|&v| v == 0.0),
            "release must end at exact zero"
        );
        assert_eq!(engine.voices(), 0, "the voice must be freed after release");
    }

    #[test]
    fn retrigger_same_note_does_not_double_up() {
        let mut engine = Engine::new(SR);
        engine.note_on(69, 1.0);
        let (single, _) = render_secs(&mut engine, 0.1);
        let single_peak = peak(&single);
        // Same pitch again: the old voice is killed with a short fade, so
        // the peak must stay near one voice, not two.
        engine.note_on(69, 1.0);
        let (again, _) = render_secs(&mut engine, 0.1);
        let again_peak = peak(&again);
        assert!(
            again_peak <= single_peak * 1.15 + 0.02,
            "retrigger peaked at {again_peak}, single voice at {single_peak}"
        );
        assert_eq!(engine.voices(), 1, "only one voice may sound per pitch");
    }

    #[test]
    fn many_simultaneous_notes_stay_bounded() {
        let mut engine = Engine::new(SR);
        for note in 48..64 {
            engine.note_on(note, 1.0);
        }
        let (left, right) = render_secs(&mut engine, 0.2);
        assert!(left.iter().chain(&right).all(|v| v.is_finite()));
        assert!(
            peak(&left) <= 1.0 && peak(&right) <= 1.0,
            "master must not hard-clip"
        );
        assert!(engine.voices() <= MAX_VOICES, "polyphony is capped");
    }

    #[test]
    fn voice_stealing_keeps_voice_count_bounded() {
        let mut engine = Engine::new(SR);
        for note in 40..60 {
            engine.note_on(note, 1.0);
        }
        render_secs(&mut engine, 0.1);
        assert!(engine.voices() <= MAX_VOICES);
        // And the engine still sounds: stealing must not silence everything.
        let (left, _) = render_secs(&mut engine, 0.05);
        assert!(peak(&left) > 0.01);
    }

    #[test]
    fn pitch_shift_up_an_octave_doubles_the_fundamental() {
        let mut engine = Engine::new(SR);
        let params = Params {
            pitch_shift: 12.0,
            ..Params::default()
        };
        engine.set_params(params);
        engine.note_on(69, 1.0); // A4, 440 Hz -> 880 Hz
        let (left, _) = render_secs(&mut engine, 0.25);
        // The strongest component must be at 880 Hz, not at 440 Hz.
        let at_880 = analyze_partials(&left, SR, 880.0, 4);
        let at_440 = analyze_partials(&left, SR, 440.0, 4);
        assert!(
            at_880.magnitudes[0] > at_440.magnitudes[0] * 2.0,
            "880 Hz ({:?}) must dominate 440 Hz ({:?}) after +12 semitones",
            at_880.magnitudes,
            at_440.magnitudes
        );
        assert!(at_880.magnitudes[0] > 0.03);
        assert!(at_880.magnitudes[0] > at_880.magnitudes[1]);
    }

    #[test]
    fn formant_shift_changes_spectrum_without_moving_pitch() {
        let render_with = |formant: f32| {
            let mut engine = Engine::new(SR);
            let params = Params {
                formant_shift: formant,
                ..Params::default()
            };
            engine.set_params(params);
            engine.note_on(69, 1.0);
            let (left, _) = render_secs(&mut engine, 0.25);
            analyze_partials(&left, SR, 440.0, 12)
        };
        let flat = render_with(0.0);
        let shifted = render_with(12.0);
        // The fundamental stays the strongest in both cases (pitch did not move).
        assert!(flat.magnitudes[0] > flat.magnitudes[1]);
        assert!(shifted.magnitudes[0] > shifted.magnitudes[1]);
        // But the balance between the 3rd and 9th partials moves with the formants.
        let ratio = |m: &[f32]| m[2] / m[8].max(1e-6);
        assert!(
            (ratio(&flat.magnitudes) - ratio(&shifted.magnitudes)).abs() > 0.05,
            "formant shift must reshape the spectrum: {} vs {}",
            ratio(&flat.magnitudes),
            ratio(&shifted.magnitudes)
        );
    }

    #[test]
    fn analyze_sine_extracts_the_fundamental() {
        let n = (SR as f32 * 0.25) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.5 * (TAU * 440.0 * i as f32 / SR as f32).sin())
            .collect();
        let spectrum = analyze_partials(&samples, SR, 440.0, 4);
        assert!(
            (spectrum.magnitudes[0] - 0.5).abs() < 0.05,
            "{:?}",
            spectrum.magnitudes
        );
        assert!(spectrum.magnitudes[1] < 0.05);
        assert!(spectrum.magnitudes[2] < 0.05);
    }

    #[test]
    fn pitch_track_finds_a_sine() {
        let n = (SR as f32 * 0.3) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.5 * (TAU * 440.0 * i as f32 / SR as f32).sin())
            .collect();
        let track = analyze_pitch_track(&samples, SR, 0.05, 0.025);
        assert!(!track.is_empty());
        for point in &track {
            assert!(point.confidence > 0.5, "{point:?}");
            assert!(
                (point.frequency_hz - 440.0).abs() < 15.0,
                "expected ~440 Hz, got {:?}",
                point.frequency_hz
            );
        }
    }

    #[test]
    fn partial_profile_is_normalised_and_fundamental_led() {
        let profile = partial_profile(0.0, 16);
        assert_eq!(profile.len(), 16);
        let sum: f32 = profile.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "profile must sum to 1, got {sum}");
        assert!(profile[0] > profile[1], "the fundamental must dominate");
        assert!(
            profile.windows(2).all(|w| w[0] >= w[1] * 0.9),
            "{profile:?}"
        );
        let shifted = partial_profile(12.0, 16);
        assert!(
            (profile[2] / profile[8] - shifted[2] / shifted[8]).abs() > 0.01,
            "formant shift must reshape the profile"
        );
    }

    #[test]
    fn partial_tracking_follows_a_gliding_sine() {
        // A sine gliding 440 -> 660 Hz over 0.5 s: one track must follow it.
        let secs = 0.5f32;
        let n = (SR as f32 * secs) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                // A true linear chirp: the phase is the integral of the
                // gliding frequency, so the pitch really moves 440 -> 660 Hz.
                let t = i as f32 / SR as f32;
                0.5 * (TAU * (440.0 * t + 220.0 * t * t)).sin()
            })
            .collect();
        let tracks = analyze_partial_tracks(&samples, SR, 440.0, 0.05, 0.025);
        assert!(!tracks.is_empty(), "a gliding sine must produce tracks");
        let track = tracks
            .iter()
            .max_by(|a, b| {
                a.max_amplitude()
                    .partial_cmp(&b.max_amplitude())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        assert_eq!(track.harmonic, 1, "the loudest track is the fundamental");
        assert!(
            track.points.len() >= 5,
            "need several frames: {:?}",
            track.points.len()
        );
        let first = track.points.first().unwrap();
        let last = track.points.last().unwrap();
        assert!(
            (first.frequency_hz - 440.0).abs() < 40.0,
            "track must start near 440 Hz, got {}",
            first.frequency_hz
        );
        assert!(
            (last.frequency_hz - 660.0).abs() < 60.0,
            "track must end near 660 Hz, got {}",
            last.frequency_hz
        );
        for p in &track.points {
            assert!(
                (p.amplitude - 0.5).abs() < 0.15,
                "amplitude must stay near 0.5, got {:?}",
                p.amplitude
            );
        }
    }

    #[test]
    fn partial_tracks_have_no_sudden_jumps() {
        // Two steady sines: each track's frequency must move smoothly.
        let n = (SR as f32 * 0.4) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / SR as f32;
                0.4 * (TAU * 440.0 * t).sin() + 0.3 * (TAU * 880.0 * t).sin()
            })
            .collect();
        let tracks = analyze_partial_tracks(&samples, SR, 440.0, 0.05, 0.025);
        assert!(
            tracks.len() >= 2,
            "two sines must give two tracks: {}",
            tracks.len()
        );
        for track in &tracks {
            for w in track.points.windows(2) {
                let ratio = w[1].frequency_hz / w[0].frequency_hz.max(1e-6);
                assert!(
                    (0.9..1.1).contains(&ratio),
                    "track {} jumped {} -> {} Hz",
                    track.harmonic,
                    w[0].frequency_hz,
                    w[1].frequency_hz
                );
            }
        }
    }

    #[test]
    fn resynthesis_has_no_clicks_at_frame_boundaries() {
        let tracks = vec![
            PartialTrack {
                harmonic: 1,
                points: (0..20)
                    .map(|i| TrackPoint {
                        time_secs: i as f32 * 0.025,
                        frequency_hz: 440.0 + i as f32 * 11.0,
                        amplitude: 0.5,
                    })
                    .collect(),
            },
            PartialTrack {
                harmonic: 2,
                points: (0..20)
                    .map(|i| TrackPoint {
                        time_secs: i as f32 * 0.025,
                        frequency_hz: 880.0 + i as f32 * 22.0,
                        amplitude: 0.25,
                    })
                    .collect(),
            },
        ];
        let out = resynthesize(&tracks, SR, 0.5);
        assert_eq!(out.len(), (SR as f32 * 0.5) as usize);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(peak(&out) <= 1.0, "resynthesis must never hard-clip");
        assert!(peak(&out) > 0.2, "resynthesis must be audible");
        // No clicks: the steepest sample-to-sample step of these sines
        // (649 Hz at 0.5, 1298 Hz at 0.25) is ~0.085/sample at 48 kHz; a
        // discontinuity from a frame change would be far larger.
        let max_step = out
            .windows(2)
            .fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
        assert!(max_step < 0.12, "max step {max_step} looks like a click");
        // Edge fades: the buffer starts and ends at exactly zero, and
        // stays small through the first/last few samples.
        assert_eq!(out[0], 0.0);
        assert_eq!(out[out.len() - 1], 0.0);
        assert!(out[..12].iter().all(|&v| v.abs() < 0.05));
        assert!(out[out.len() - 12..].iter().all(|&v| v.abs() < 0.05));
    }

    #[test]
    fn resynthesis_of_many_partials_stays_bounded() {
        // 64 partials at once (a full bank): still finite, still <= 1.0.
        let tracks: Vec<PartialTrack> = (1..=64)
            .map(|h| PartialTrack {
                harmonic: h,
                points: vec![
                    TrackPoint {
                        time_secs: 0.0,
                        frequency_hz: 110.0 * h as f32,
                        amplitude: 0.5 / h as f32,
                    },
                    TrackPoint {
                        time_secs: 0.5,
                        frequency_hz: 110.0 * h as f32,
                        amplitude: 0.5 / h as f32,
                    },
                ],
            })
            .collect();
        let out = resynthesize(&tracks, SR, 0.5);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(peak(&out) <= 1.0);
        assert!(peak(&out) > 0.05);
    }

    #[test]
    fn piano_roll_retrigger_release_and_polyphony_still_hold() {
        // The Phase 1 voice rules, re-pinned after the resynthesis work:
        // retrigger kills, release ends at zero, polyphony stays capped.
        let mut engine = Engine::new(SR);
        for _ in 0..20 {
            engine.note_on(69, 1.0);
            let (buf, _) = render_secs(&mut engine, 0.02);
            assert!(buf.iter().all(|v| v.is_finite()));
        }
        assert_eq!(
            engine.voices(),
            1,
            "retriggering one pitch leaves one voice"
        );
        for note in 40..60 {
            engine.note_on(note, 1.0);
        }
        let (left, right) = render_secs(&mut engine, 0.2);
        assert!(peak(&left) <= 1.0 && peak(&right) <= 1.0);
        assert!(engine.voices() <= MAX_VOICES);
        for _ in 0..2 {
            render_secs(&mut engine, 1.0);
        }
        // Everything released by now must have freed its voice; sounding
        // voices (still held) are at most the cap, and the output is clean.
        let (tail, _) = render_secs(&mut engine, 0.05);
        assert!(tail.iter().all(|v| v.is_finite()));
        assert!(engine.voices() <= MAX_VOICES);
    }

    #[test]
    fn envelope_reaches_sustain_then_releases() {
        let mut adsr = Adsr::new(SR as f32);
        let params = Params::default();
        adsr.set_params(&params);
        adsr.note_on();
        for _ in 0..(SR as usize * 2) {
            let _ = adsr.next();
        }
        assert!((adsr.level() - params.sustain).abs() < 0.01);
        adsr.note_off();
        for _ in 0..(SR as usize * 2) {
            let _ = adsr.next();
        }
        assert_eq!(adsr.level(), 0.0);
        assert!(adsr.is_idle());
    }
}
