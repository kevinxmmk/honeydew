# Harmor Style (DSP engine)

A clean-room additive synthesizer engine for Honeydew. This is **not**
Harmor, and it contains no code, presets, samples or assets from Harmor or
FL Studio Mobile. It is written from scratch: a bank of 64 sine partials
whose amplitudes follow a harmonic falloff shaped by a movable formant
envelope, so pitch and formant move independently — the part of the
Harmor workflow used to edit a vocal's pitch.

## Priorities

1. **Clean, clear sound.** One voice's partials are normalised by the sum
   of their amplitudes, the master is soft-clipped (`tanh`), and every
   output is clamped and flushed (no NaN, no denormals, no DC build-up).
   Phase accumulators keep every partial phase-continuous across pitch
   and formant changes, so there are no clicks.
2. **No stacking in the piano roll.**
   - A note-on for a pitch that is already sounding kills the old voice
     with a 5 ms fade — it never layers a second voice on the same pitch.
   - A note-off always enters a release that reaches exactly zero and
     frees the voice; a voice can never ring on under the next note.
   - Polyphony is capped at 8 voices. Stealing takes the quietest
     released voice first, otherwise the oldest, always with the 5 ms
     fade — never an abrupt cut, never a stuck note.
   - If you hear overlap, it is a bug in this file: the tests in
     `src/lib.rs` pin all three rules down.
3. **Few features, done well.** Eight parameters only: pitch shift,
   formant shift, ADSR, cutoff, volume. Complexity was left out on
   purpose in favour of a voice that ends cleanly.

## Parameters

| Param | Range | Default | Notes |
|---|---|---|---|
| Pitch shift | -24..+24 st | 0 | Moves fundamental + all partials |
| Formant shift | -12..+12 st | 0 | Moves the formant peaks only |
| Attack | 0.001..1 s | 0.01 s | |
| Decay | 0.01..2 s | 0.15 s | Exponential approach to sustain |
| Sustain | 0..1 | 0.7 | Sustain at 0 frees the voice |
| Release | 0.02..2 s | 0.25 s | Exponential, ends at exactly 0 |
| Cutoff | 200..18000 Hz | 18000 Hz | One-pole low-pass per voice |
| Volume | 0..1 | 0.8 | Master, before the soft clip |

## Vocal analysis (offline)

- `analyze_partials` — Hann-windowed DFT at the harmonic frequencies.
  The hook for vocal resynthesis: a sample's partials can be loaded into
  the engine's partial table.
- `analyze_partial_tracks` — the same analysis once per frame, with each
  partial followed across frames by frequency continuity (one missed
  frame tolerated). Returns `PartialTrack`s (frequency + amplitude over
  time), capped at 64 tracks and pruned to partials that carry real
  energy.
- `resynthesize` — plays `PartialTrack`s back as phase-continuous
  sines, interpolating frequency and amplitude every sample, with 5 ms
  edge fades and a peak guard at 1.0, so frame changes never click.
- `analyze_pitch_track` — autocorrelation pitch curve (`PitchPoint`:
  time, frequency, confidence). This is the seam for the planned next
  phase, vocal correction in the style of NewTone: a correction stage
  will take these points, flatten / quantise the curve, and the engine
  already applies a corrected pitch per voice through `Engine::bend`.
  That correction is *not* built here.
- `partial_profile` — the normalised partial amplitudes for a formant
  shift: the single source of truth for the engine's voice amplitudes
  and for the editor's spectrum display.

## Tests

`cargo test -p harmor-style` — silence with no voices, finite non-zero
output, release to exact zero, retrigger without doubling, bounded
output with 16 simultaneous notes, voice-stealing cap, pitch shift
doubling the fundamental, formant reshaping the spectrum without moving
the pitch, sine analysis, pitch tracking, envelope stages, plus the
Phase 2 tests: partial-profile normalisation, tracking a gliding sine,
track continuity without sudden jumps, click-free resynthesis at frame
boundaries, bounded resynthesis of a full 64-partial bank, and the
piano-roll rules (retrigger / release / polyphony cap) re-pinned.
