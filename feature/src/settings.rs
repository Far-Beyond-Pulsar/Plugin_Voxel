//! The voxel feature's host settings, described once (as
//! `helio_settings` describes the renderer's): engines build their settings
//! UI and read the values back through it.

use helio_settings::{choice, integer, number, pick, Group};
use helio_settings::{following, quality_preset};

/// Voxel worlds' host settings ([`crate::VoxelSettings`]): which chunks are
/// generated and kept and the time generation gets
/// ([`crate::chunks::ResidencyConfig`]), what a world may hold
/// ([`crate::chunks::Capacity`]) and how its surfaces are lit
/// ([`crate::chunks::LightingConfig`]). A host lists it with its other
/// settings groups (`helio_settings::GROUPS`).
pub static VOXELS: Group = Group {
    key: "voxels",
    title: "Voxels",
    description: "Voxel world detail, streaming, generation budgets, memory limits and lighting",
    settings: &[
        following(quality_preset!(Number: 2.0, 1.5, 1.0, 0.75), number(
            "lod_pixels",
            "Detail (pixels a cell)",
            "Detail",
            (0.25, 16.0, 0.25),
            1.0,
            "Pixels a voxel may cover on screen before a finer level is wanted (twice as many in a smooth world)",
        )),
        number(
            "view_distance_km",
            "View Distance (km)",
            "Detail",
            (1.0, 100_000.0, 1.0),
            400.0,
            "Kilometres chunks are planned out to",
        ),
        number(
            "prefetch_seconds",
            "Prefetch",
            "Motion",
            (0.0, 8.0, 0.1),
            0.5,
            "Seconds ahead along the motion that chunks are planned",
        ),
        integer(
            "footprints_per_frame",
            "Footprints per Frame",
            "Generation",
            (1, 65_536),
            256,
            "Chunk footprints generated a frame at most",
        ),
        number(
            "generate_ms",
            "Generation Budget (ms)",
            "Generation",
            (0.0, 100.0, 0.25),
            3.0,
            "GPU milliseconds of generation a frame at 60 fps; 0: unbounded",
        ),
        number(
            "frame_ms",
            "Frame Budget (ms)",
            "Generation",
            (0.0, 1000.0, 0.5),
            0.0,
            "Milliseconds a frame may take: generation grows into what the frame leaves; 0: the display's frame time",
        ),
        following(quality_preset!(Text: "1024", "2048", "3072", "4096"), pick(
            "memory_mb",
            "Voxel Memory",
            "Memory",
            &[
                choice("512", "512 MiB"),
                choice("1024", "1 GiB"),
                choice("2048", "2 GiB"),
                choice("3072", "3 GiB"),
                choice("4096", "4 GiB"),
                choice("8192", "8 GiB"),
            ],
            "2048",
            "Most GPU memory the terrain takes. It starts small and grows as views need it; a \
             view that wants more draws every cell a little larger instead. The device's buffer \
             limits may lower it. Changing it loads the voxel worlds again",
        )),
        following(quality_preset!(Text: "1", "2", "4", "8"), pick(
            "sky_rays",
            "Sky Occlusion Quality",
            "Lighting",
            &[
                choice("1", "Very Low (1 ray)"),
                choice("2", "Low (2 rays)"),
                choice("4", "Medium (4 rays)"),
                choice("8", "High (8 rays)"),
                choice("16", "Ultra (16 rays)"),
            ],
            "4",
            "Rays a sky occlusion sample casts each frame (one sample a 4x4 pixel block): more \
             rays are less noisy and cost more. The terrain casts them only where global \
             illumination is off or set to its probes alone; with rays from every pixel it \
             already holds this occlusion",
        )),
        number(
            "sky_range_cells",
            "Sky Ray Reach (cells)",
            "Lighting",
            (8.0, 256.0, 8.0),
            48.0,
            "How far sky occlusion rays walk, in cells of the surface they leave. Where global \
             illumination resolves occlusion nearer than this, the rays stop there",
        ),
        number(
            "sky_history_frames",
            "Sky Occlusion History (frames)",
            "Lighting",
            (8.0, 128.0, 4.0),
            64.0,
            "Most frames sky occlusion samples accumulate: more are smoother, and slower to \
             follow changes",
        ),
        number(
            "sun_turn_mrad",
            "Sun Shadow Update Angle (mrad)",
            "Lighting",
            (1.0, 4.5, 0.25),
            2.0,
            "How far the sun may turn from the one the terrain's sun shadow pages were traced \
             for before they are traced again. Larger costs less under a moving sun (about half \
             at twice the angle) and lets shadows be off by up to that angle",
        ),
        number(
            "sun_moving_coarseness",
            "Moving Sun Shadow Coarseness (levels)",
            "Lighting",
            (0.0, 2.0, 1.0),
            0.0,
            "While the sun moves, the terrain's sun shadow pages are read this many levels \
             coarser: each level has a quarter of the pages to trace again, and shadow edges \
             are softer by a factor of two until the sun rests. 0 keeps them as sharp as \
             under a still sun",
        ),
    ],
};
