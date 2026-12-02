//! Harmor Style: Honeydew's own clean-room additive synthesizer, as the app
//! sees it.
//!
//! This is **not** Harmor: no Harmor code, presets, samples or assets are
//! used anywhere. The sound comes from `harmor-style`
//! (`crates/harmor-style`), an additive engine written from scratch, hosted
//! through Lemon Studio's CLAP host like the other built-in plugins
//! (`vendor/lemon-studio/harmor-style`, registered in
//! [`super::builtin`]).
//!
//! # Why this module exists
//!
//! The plugin itself lives in its own crate, so the app reads its name, id
//! and editor from the CLAP descriptor at run time ([`super::builtin`]).
//! This module is the single source of truth for the things the app needs
//! to know *without* instantiating the plugin: its identity, its
//! automatable parameter table (ids, ranges, defaults — kept in sync with
//! `HarmorStyleParams` in the plugin crate; the ids are what songs save, so
//! never rename one), and the rack-card sections the editor draws.
//!
//! # Editor
//!
//! The plugin has a custom os-ui editor (`vendor/lemon-studio/harmor-style`,
//! `editor` / `view`, 640x360): the eight parameters as knobs and faders,
//! the partial profile (`harmor_style::partial_profile`) drawn as a
//! spectrum, and the notes sounding now as a voice indicator. Edits go
//! through `os_plugkit::vals::Vals`, so they show and sound at once and
//! the host hears them as automation; the parameter ids below are what
//! songs save, so never rename one.
//!
//! # Vocal analysis
//!
//! The vocal analysis (`harmor_style::analyze_partials`,
//! `harmor_style::analyze_pitch_track`) runs offline, not in the audio
//! thread. Full time-varying resynthesis is built in the engine
//! (`harmor_style::analyze_partial_tracks`, `harmor_style::resynthesize`).
//!
//! # Next phase (not built here)
//!
//! Vocal correction in the style of NewTone (flattening / levelling a
//! vocal's pitch) will consume the pitch curve from
//! `harmor_style::analyze_pitch_track` (`harmor_style::PitchPoint`) and
//! apply the corrected curve per voice through `Engine::bend`. Nothing in
//! this module needs to change for that: it only adds a correction stage
//! between the analysis and the engine.

/// The plugin's display name, as the Modules browser lists it under SYNTH.
pub const NAME: &str = "Harmor Style";

/// Its CLAP plugin id (`clap:` + this is the uid its modules save).
pub const CLAP_ID: &str = "org.honeydew.harmor-style";

/// Its VST3 copy's class id, by which an installed copy is known.
pub const VST3_CLASS_ID: &[u8; 16] = b"HoneydewHarmorSt";

/// Whether the plugin has a custom editor. True since Phase 2: the rack
/// card shows the os-ui editor (`harmor_style_plugin::view::W` x `::H`)
/// instead of the fallback size.
pub const HAS_EDITOR: bool = true;

/// One automatable parameter: the row the Modules browser / automation
/// lanes show, and the value the engine applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamSpec {
    /// The stable id songs save (`#[id]` in the plugin crate).
    pub id: &'static str,
    pub name: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    pub unit: &'static str,
}

/// The parameter table, in the plugin's parameter order.
pub const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        id: "pitch",
        name: "Pitch Shift",
        min: -24.0,
        max: 24.0,
        default: 0.0,
        unit: "st",
    },
    ParamSpec {
        id: "formant",
        name: "Formant Shift",
        min: -12.0,
        max: 12.0,
        default: 0.0,
        unit: "st",
    },
    ParamSpec {
        id: "attack",
        name: "Attack",
        min: 0.001,
        max: 1.0,
        default: 0.01,
        unit: "s",
    },
    ParamSpec {
        id: "decay",
        name: "Decay",
        min: 0.01,
        max: 2.0,
        default: 0.15,
        unit: "s",
    },
    ParamSpec {
        id: "sustain",
        name: "Sustain",
        min: 0.0,
        max: 1.0,
        default: 0.7,
        unit: "",
    },
    ParamSpec {
        id: "release",
        name: "Release",
        min: 0.02,
        max: 2.0,
        default: 0.25,
        unit: "s",
    },
    ParamSpec {
        id: "cutoff",
        name: "Cutoff",
        min: 200.0,
        max: 18000.0,
        default: 18000.0,
        unit: "Hz",
    },
    ParamSpec {
        id: "volume",
        name: "Volume",
        min: 0.0,
        max: 1.0,
        default: 0.8,
        unit: "",
    },
];

/// The rack card's sections, in order, for the future editor: pitch and
/// formant first (the vocal editing in the request), then the envelope,
/// then filter and output.
pub const CARD_SECTIONS: &[&str] = &["Pitch & Formant", "Envelope", "Filter & Output"];

/// The spec for the parameter named `id`, if there is one.
pub fn param(id: &str) -> Option<&'static ParamSpec> {
    PARAMS.iter().find(|p| p.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parameter table is the contract with the plugin crate and with
    /// saved songs: ids unique, in order, defaults inside their ranges.
    #[test]
    fn the_parameter_table_is_a_contract() {
        assert_eq!(PARAMS.len(), 8);
        let mut ids = std::collections::HashSet::new();
        for p in PARAMS {
            assert!(ids.insert(p.id), "duplicate param id: {}", p.id);
            assert!(p.min < p.max, "{}: empty range", p.id);
            assert!(
                (p.min..=p.max).contains(&p.default),
                "{}: default {} outside {}..{}",
                p.id,
                p.default,
                p.min,
                p.max
            );
        }
        assert_eq!(
            PARAMS.iter().map(|p| p.id).collect::<Vec<_>>(),
            [
                "pitch", "formant", "attack", "decay", "sustain", "release", "cutoff", "volume"
            ]
        );
        assert_eq!(param("pitch").unwrap().name, "Pitch Shift");
        assert_eq!(param("nope"), None);
        assert_eq!(CLAP_ID, "org.honeydew.harmor-style");
        assert_eq!(VST3_CLASS_ID.len(), 16);
        assert!(HAS_EDITOR, "the Phase 2 editor must be on");
    }
}
