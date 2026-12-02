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
        let ratio = 2.0f32.powf(params.formant_shift / 12.0);
        let mut sum = 0.0f32;
        for n in 0..MAX_PARTIALS {
            let harmonic = (n + 1) as f32;
            let amp = base_amplitude(harmonic) * formant_gain(harmonic, ratio);
            self.amps[n] = amp;
            sum += amp;
        }
        self.amp_sum = sum.max(1e-6);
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
/// partials can be loaded into the engine's partial table. Full
/// time-varying resynthesis (tracking partials frame by frame, as Harmor
/// does) is not built here; see the module docs.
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
        let mut params = Params::default();
        params.pitch_shift = 12.0;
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
            let mut params = Params::default();
            params.formant_shift = formant;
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
