//! What a scene publishes of its voxel volumes each frame, and what a volume's
//! owner asks of the drawn world: plain data, which whoever draws reads and
//! answers. Without a renderer nothing is asked and nothing is answered.
use crate::body::VoxelBody;
use crate::grid::Surface;
use crate::planet::Planet;
use crate::terrain::TerrainAppearance;
use crate::volume::{VolumeTransform, VoxelVolume};
use glam::{DQuat, DVec3, Vec3};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The voxel volumes a scene shows, as its content publishes them each frame
/// (a Pulsar voxel terrain's runtime, a Helio example host) under
/// `helio_pass_voxel_planet::engine::VOXEL_FRAME`. The pass draws them from the active camera's eye.
#[derive(Clone)]
pub struct PlanetFrame {
    /// The volumes shown: a planet, moons, planes, small free volumes. The
    /// first is the primary one (foliage grows on it, GI probes trace it).
    pub volumes: Vec<VolumeFrame>,
    /// Direction towards the sun (world frame).
    pub sun: Vec3,
}

impl PlanetFrame {
    /// A frame of one world at the origin (its own frame is the world's).
    pub fn single(planet: Arc<Planet>, sun: Vec3) -> Self {
        Self {
            volumes: vec![VolumeFrame::new(VoxelVolume::new(
                0,
                planet,
                VolumeTransform::IDENTITY,
            ))],
            sun,
        }
    }

    /// The frame's first volume's world, if any.
    pub fn planet(&self) -> Option<&Arc<Planet>> {
        self.volumes.first().map(|v| &v.volume.planet)
    }
}

/// A volume of a frame: the world and where it is, how it looks, and what
/// its owner asks of the drawn world.
#[derive(Clone)]
pub struct VolumeFrame {
    pub volume: VoxelVolume,
    /// The owner's art settings (none: the terrain generator's own).
    pub appearance: Option<Arc<TerrainAppearance>>,
    /// The scene materials its voxel materials show (one entry a material
    /// that shows any).
    pub textures: Arc<[MaterialTextures]>,
    /// What the owner asks of the drawn world, and where the answers go.
    pub requests: VolumeRequests,
}

impl VolumeFrame {
    pub fn new(volume: VoxelVolume) -> Self {
        Self {
            volume,
            appearance: None,
            textures: Arc::default(),
            requests: VolumeRequests::default(),
        }
    }
}

/// The free voxel bodies a scene shows (asteroids, pieces that broke off),
/// published each frame beside its volumes under
/// `helio_pass_voxel_planet::bodies::VOXEL_BODIES`.
#[derive(Clone, Default)]
pub struct BodiesFrame {
    /// Whose materials the bodies show ([`BodyInstance::look`]).
    pub looks: Vec<BodyLook>,
    pub bodies: Vec<BodyInstance>,
    /// Bodies may come at any moment (the game runs, and its ground breaks):
    /// what draws them gets ready, so the first is seen when it comes. Smooth
    /// where any may be.
    pub expects: Option<Surface>,
    /// The shapes of those about to come.
    pub coming: Vec<Arc<VoxelBody>>,
}

impl BodiesFrame {
    /// Whether there is nothing to draw, nor to get ready for.
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty() && self.expects.is_none()
    }

    /// Bodies with this surface may come at any moment ([`Self::expects`]).
    pub fn expect(&mut self, surface: Surface) {
        if self.expects != Some(Surface::Smooth) {
            self.expects = Some(surface);
        }
    }

    /// Whether any body is smooth, or may be.
    pub fn smooth(&self) -> bool {
        self.expects == Some(Surface::Smooth)
            || self.bodies.iter().any(|body| body.shape.is_smooth())
            || self.coming.iter().any(|shape| shape.is_smooth())
    }
}

/// How bodies look: as [`VolumeFrame`]'s fields of these names.
#[derive(Clone, Default)]
pub struct BodyLook {
    pub appearance: Option<Arc<TerrainAppearance>>,
    pub textures: Arc<[MaterialTextures]>,
}

/// A body where it is this frame.
#[derive(Clone)]
pub struct BodyInstance {
    /// The same body from frame to frame: its motion is from where the last
    /// frame had it.
    pub id: u64,
    /// Its cells. Bodies may share them; one that is dug publishes its own.
    pub shape: Arc<VoxelBody>,
    /// Of [`BodiesFrame::looks`].
    pub look: u32,
    /// Its frame's origin in the world, its turn and its size (1: the
    /// shape's own).
    pub position: DVec3,
    pub rotation: DQuat,
    pub scale: f64,
    /// The authored coordinate space it is in (0: the world).
    pub space: u32,
}

/// No scene material: the voxel material's own colour.
pub const NO_MATERIAL_ROW: u32 = u32::MAX;

/// What one face of a voxel material shows of the scene's materials.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialFace {
    /// Its row of the materials' table ([`NO_MATERIAL_ROW`]: none).
    pub row: u32,
    /// Its mean colour (linear): the terrain's colour wherever its textures
    /// are not read. None: the voxel material's own.
    pub colour: Option<[f32; 3]>,
}

/// The scene materials a voxel material shows, on devices with texture
/// binding arrays (`helio_pass_voxel_planet::chunks::scene`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialTextures {
    /// The voxel material.
    pub material: u32,
    /// Its top, side and bottom faces. A face showing the top's row is of
    /// the same ground: it varies over the land with it.
    pub faces: [MaterialFace; 3],
    /// The side of a texture in the world (metres, to the nearest whole
    /// number of voxels; 0: one voxel, a block's face). Textures run on
    /// across voxels, so a world of small voxels shows its surfaces at
    /// their size, not a texture a voxel.
    pub tile_m: f32,
    /// Whether patches of the ground about half a texture wide each show
    /// another part of it, so its marks do not repeat in rows. Not for what
    /// has a pattern of its own (planks, bricks).
    pub scatter: bool,
}

/// A volume owner's questions about the drawn world, published with every
/// frame until answered: each is answered once, into `answers`.
#[derive(Clone, Default)]
pub struct VolumeRequests {
    /// The drawn surface under rays from a camera's eye.
    pub picks: Vec<PickRequest>,
    /// The owner's inbox.
    pub answers: Option<Arc<VolumeAnswers>>,
}

/// A request for the first terrain hit drawn along a ray from a camera's
/// eye (world frame), answered a frame or two later by the pass whose
/// camera is at that eye ([`PickResult`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickRequest {
    pub id: u64,
    pub origin: DVec3,
    pub direction: DVec3,
}

/// The answer to a [`PickRequest`]: the first terrain hit along that
/// pixel's ray as drawn, or `None` (sky, loading, a mesh in front:
/// terrain behind meshes is not traced).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickResult {
    pub id: u64,
    pub hit: Option<PickHit>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    /// The volume hit (`VoxelVolume::id`); `cell` is in its frame.
    pub volume: u64,
    /// From the eye along the pixel's ray.
    pub distance: f64,
    /// The level cell drawn there: at level 0 the exact voxel.
    pub cell: crate::grid::Cell,
    pub level: u32,
    /// How the ray entered the cell: `2 axis + 1` stepping up axis (i, j,
    /// k), `2 axis` stepping down it (`Hit::axis` and its side in chunk_draw.wgsl); `None`
    /// when it started inside. See [`crate::Planet::drawn_hit`].
    pub entered: Option<u32>,
    /// The material drawn there: the cell's own where edits set it, else
    /// its leaf's surface or subsurface material.
    pub material: u32,
}

/// A volume owner's inbox: the pass pushes answers, the owner takes them.
#[derive(Default)]
pub struct VolumeAnswers {
    picks: Mutex<Vec<PickResult>>,
    drawn: AtomicBool,
}

impl VolumeAnswers {
    /// A renderer has ground of the volume to draw. That stays so: another
    /// view of it may still wait for its own.
    pub fn set_drawn(&self) {
        self.drawn.store(true, Ordering::Relaxed);
    }

    /// Whether the volume's ground has been on a screen.
    pub fn is_drawn(&self) -> bool {
        self.drawn.load(Ordering::Relaxed)
    }

    pub fn push(&self, answer: PickResult) {
        self.picks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(answer);
    }

    pub fn take(&self) -> Vec<PickResult> {
        std::mem::take(
            &mut *self
                .picks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }
}
