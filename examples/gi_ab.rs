//! GI's settings for an A/B run of a voxel example: `HELIO_GI_<KEY>`, the
//! `gi` settings group's setting in capitals (`HELIO_GI_QUALITY=probes`,
//! `HELIO_GI_PIXEL_REUSE=0`, `HELIO_GI_RADIANCE_CACHE_CELL_ANGLE=80`,
//! `HELIO_GI_REFLECTIONS=off`), over the example's own GI settings. The
//! choices are GI's (`helio_pass_gi::GiSettings::with_choices`).

/// `settings` with the run's choices of GI over them.
pub fn gi_settings(settings: helio_pass_gi::GiSettings) -> helio_pass_gi::GiSettings {
    settings
        .with_choices(|key| std::env::var(format!("HELIO_GI_{}", key.to_ascii_uppercase())).ok())
}
