//! A terrain's biomes: an optional table of places in the climate, each with
//! its own material rules and strengths for the layers of the stack
//! ([`crate::layers::TerrainLayers::biomes`]; `docs/biomes.md`). Mirrored by
//! `shaders/biomes.wgsl`, bit for bit.
//!
//! A place's climate is its **sea-level** temperature and moisture (the
//! height-adjusted one would depend on the shape the biomes make), moved by
//! border noise. The nearest biome wins; those within a blend width of it
//! share the ground: their layer strengths are averaged and their materials
//! mingle cell by cell.
use crate::exact;
use crate::landform::{rule_material, CellGround, PackedRule, LAYERS};
use crate::layers::{LayerKind, MaterialRule};
use crate::noise::{hash3, noise, scale};
use crate::planet_maps::{self, MapView, PlanetMaps};
use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use serde::{Deserialize, Serialize};

/// Biomes a table may have.
pub const BIOMES: usize = 32;
/// Material rules a biome may have.
pub const BIOME_RULES: usize = 4;
/// Strongest a biome makes a layer.
pub const STRONGEST: f64 = 4.0;
/// Degrees that weigh as much as the whole range of moisture.
pub const DEGREES_PER_MOISTURE: f64 = 50.0;
/// Climate units in the whole range of moisture.
const UNIT: i32 = 4_096;
/// A layer strength of 1 (Q8).
pub(crate) const FULL: i32 = 256;

/// One biome of a [`Biomes`] table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Biome {
    pub name: String,
    /// Moisture at its centre, 0 (dry) to 1 (wet).
    pub moisture: f64,
    /// Annual mean temperature at sea level at its centre (°C).
    pub temperature_c: f64,
    /// Its ground, tried in order before the terrain's own materials (at
    /// most [`BIOME_RULES`]).
    pub rules: Vec<MaterialRule>,
    /// The layers of the stack that are stronger or weaker here; the others
    /// are as authored.
    pub strengths: Vec<LayerStrength>,
}

/// How strong one layer of the stack is in a biome.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerStrength {
    /// The layer's place in `layers`, from 0.
    pub layer: u32,
    /// 1 as authored, 0 none. Warp, Continents and Rivers layers shape the
    /// whole world and ignore it.
    pub strength: f64,
}

impl Default for LayerStrength {
    fn default() -> Self {
        Self {
            layer: 0,
            strength: 1.0,
        }
    }
}

impl Default for Biome {
    fn default() -> Self {
        Self {
            name: String::new(),
            moisture: 0.5,
            temperature_c: 15.0,
            rules: Vec::new(),
            strengths: Vec::new(),
        }
    }
}

/// A terrain's biome table. Without biomes a terrain is as if it had no
/// table.
///
/// Blend widths and border noise are in climate units: 1 is the whole range
/// of moisture, or [`DEGREES_PER_MOISTURE`] degrees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Biomes {
    /// At most [`BIOMES`].
    pub list: Vec<Biome>,
    /// How far materials of neighbouring biomes mingle.
    pub material_blend: f64,
    /// How far the shape of neighbouring biomes passes from one to the
    /// other.
    pub shape_blend: f64,
    /// How far noise moves the borders.
    pub border_noise: f64,
    /// The size of the border noise's bends (km).
    pub border_noise_km: f64,
    /// The size of the patches that mingling materials come in (m).
    pub patch_m: f64,
}

impl Default for Biomes {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            material_blend: 0.04,
            shape_blend: 0.1,
            border_noise: 0.03,
            border_noise_km: 2.0,
            patch_m: 12.0,
        }
    }
}

impl Biomes {
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub(crate) fn validate(&self, layers: usize) -> Result<(), String> {
        if self.is_empty() {
            return Ok(());
        }
        if self.list.len() > BIOMES {
            return Err(format!("a terrain has at most {BIOMES} biomes"));
        }
        let unit = 0.0..=1.0;
        if ![self.material_blend, self.shape_blend, self.border_noise]
            .iter()
            .all(|v| unit.contains(v))
        {
            return Err("biome blend widths and border noise are 0 to 1".into());
        }
        if !(self.border_noise_km.is_finite() && self.border_noise_km > 0.0) {
            return Err("the biomes' border noise needs a positive size".into());
        }
        if !(self.patch_m.is_finite() && self.patch_m > 0.0) {
            return Err("the biomes' patches need a positive size".into());
        }
        for (i, b) in self.list.iter().enumerate() {
            let name = &b.name;
            if name.is_empty() || self.list[..i].iter().any(|o| &o.name == name) {
                return Err(format!("biome {i} needs a name of its own"));
            }
            if !unit.contains(&b.moisture) || !(-100.0..=100.0).contains(&b.temperature_c) {
                return Err(format!(
                    "biome {name:?} lies outside the climate: moisture 0 to 1, -100 to 100 °C"
                ));
            }
            if b.rules.len() > BIOME_RULES {
                return Err(format!(
                    "biome {name:?} has more than {BIOME_RULES} material rules"
                ));
            }
            for (index, rule) in b.rules.iter().enumerate() {
                rule.validate(index)
                    .map_err(|e| format!("biome {name:?}: {e}"))?;
            }
            for (i, s) in b.strengths.iter().enumerate() {
                if s.layer as usize >= layers {
                    return Err(format!("biome {name:?} has a strength for a missing layer"));
                }
                if b.strengths[..i].iter().any(|o| o.layer == s.layer) {
                    return Err(format!("biome {name:?} names a layer's strength twice"));
                }
                if !(0.0..=STRONGEST).contains(&s.strength) {
                    return Err(format!("biome {name:?}: strengths are 0 to {STRONGEST}"));
                }
            }
        }
        Ok(())
    }

    /// The table as the interpreter reads it. `layers` gives, for each layer
    /// of the compiled stack in order, its place in the authored stack and
    /// its kind.
    pub(crate) fn pack(
        &self,
        layers: &[(usize, LayerKind)],
        pack: impl Fn(&MaterialRule) -> PackedRule,
    ) -> BiomeConstants {
        let mut out = BiomeConstants::zeroed();
        if self.is_empty() {
            return out;
        }
        let units = |v: f64| (v * f64::from(UNIT)).round() as i32;
        let shift = exact::log2(self.border_noise_km * 1_000.0 / crate::grid::DOMAIN_UNIT)
            .round()
            .clamp(1.0, 30.0) as i32;
        out.head = [
            self.list.len().min(BIOMES) as i32,
            units(self.material_blend).max(1),
            // A sharp change of shape is a wall: at least a hundredth.
            units(self.shape_blend).max(UNIT / 100),
            units(self.border_noise),
        ];
        // The patches' lattice; their ragged edges are two octaves finer.
        let patch = exact::log2(self.patch_m / crate::grid::DOMAIN_UNIT)
            .round()
            .clamp(3.0, 30.0) as i32;
        out.noise = [shift, patch, 0, 0];
        for (b, biome) in self.list.iter().take(BIOMES).enumerate() {
            let mut strengths = [FULL; LAYERS];
            for (slot, &(authored, kind)) in layers.iter().take(LAYERS).enumerate() {
                use LayerKind::*;
                if !matches!(kind, Warp | Continents | Rivers) {
                    let own = biome
                        .strengths
                        .iter()
                        .find(|s| s.layer as usize == authored);
                    let s = own.map_or(1.0, |s| s.strength);
                    strengths[slot] = (s.clamp(0.0, STRONGEST) * f64::from(FULL)).round() as i32;
                }
            }
            out.biomes[b] = PackedBiome {
                place: [
                    units(biome.moisture),
                    units(biome.temperature_c / DEGREES_PER_MOISTURE),
                    biome.rules.len().min(BIOME_RULES) as i32,
                    0,
                ],
                strengths: bytemuck::cast(strengths),
            };
            for (r, rule) in biome.rules.iter().take(BIOME_RULES).enumerate() {
                out.rules[b * BIOME_RULES + r] = pack(rule);
            }
        }
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedBiome {
    /// Moisture and temperature (climate units), rule count.
    pub place: [i32; 4],
    /// Strength (Q8) of each layer of the compiled stack.
    pub strengths: [[i32; 4]; 2],
}

/// `BiomeTable` of `biomes.wgsl`: the terrain uniform's last part.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BiomeConstants {
    /// Biome count (0: no table), material and shape blend widths, border
    /// noise (climate units).
    pub head: [i32; 4],
    /// The border noise's lattice shift.
    pub noise: [i32; 4],
    pub biomes: [PackedBiome; BIOMES],
    pub rules: [PackedRule; BIOMES * BIOME_RULES],
}

/// The sea-level climate at `p`: temperature (1/128 °C) and moisture (Q16).
/// Without `maps` it is the terrain's uniform one (`header`).
fn sea_climate(
    header: &[[i32; 4]; planet_maps::MAP_HEADER],
    maps: Option<MapView>,
    p: IVec3,
) -> (i32, i32) {
    match maps {
        Some(m) => planet_maps::climate(m, p, 0),
        None => (header[2][1], header[2][2]),
    }
}

/// The length of `(x, y)`: a square root, the same on every machine.
fn length(x: f64, y: f64) -> f64 {
    (x * x + y * y).sqrt()
}

fn isqrt(v: u32) -> u32 {
    let (mut rest, mut root, mut bit) = (v, 0u32, 1u32 << 30);
    while bit != 0 {
        if rest >= root + bit {
            rest -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

impl BiomeConstants {
    pub fn count(&self) -> usize {
        (self.head[0].max(0) as usize).min(BIOMES)
    }

    /// Each biome's share of the climate `(temperature, moisture)` at `p`,
    /// blended over `blend`, and their sum (positive).
    fn shares(&self, climate: (i32, i32), p: IVec3, seed: u32, blend: i32) -> ([i32; BIOMES], i32) {
        let shift = self.noise[0] as u32;
        let amplitude = self.head[3];
        let u = (climate.1 >> 4) + scale(noise(p, shift, seed ^ 0x8F1B_BCDC), amplitude);
        let v = ((climate.0 * 41) >> 6) + scale(noise(p, shift, seed ^ 0xCA62_C1D6), amplitude);
        let count = self.count();
        let mut distance = [0i32; BIOMES];
        let mut nearest = i32::MAX;
        for (d, biome) in distance.iter_mut().zip(&self.biomes[..count]) {
            let du = (u - biome.place[0]).clamp(-4 * UNIT, 4 * UNIT);
            let dv = (v - biome.place[1]).clamp(-4 * UNIT, 4 * UNIT);
            *d = isqrt((du * du + dv * dv) as u32) as i32;
            nearest = nearest.min(*d);
        }
        let mut shares = [0i32; BIOMES];
        let mut total = 0;
        for (s, &d) in shares.iter_mut().zip(&distance[..count]) {
            *s = (blend - (d - nearest)).max(0);
            total += *s;
        }
        (shares, total.max(1))
    }

    /// How strong each layer of the compiled stack is at `p` (Q8).
    pub(crate) fn strengths(
        &self,
        header: &[[i32; 4]; planet_maps::MAP_HEADER],
        maps: Option<MapView>,
        p: IVec3,
        seed: u32,
    ) -> [i32; LAYERS] {
        if self.count() == 0 {
            return [FULL; LAYERS];
        }
        let climate = sea_climate(header, maps, p);
        let (shares, total) = self.shares(climate, p, seed, self.head[2]);
        let mut sum = [0i32; LAYERS];
        for (share, biome) in shares.iter().zip(&self.biomes[..self.count()]) {
            if *share > 0 {
                let strengths: &[i32; LAYERS] = bytemuck::cast_ref(&biome.strengths);
                for (sum, s) in sum.iter_mut().zip(strengths) {
                    *sum += share * s;
                }
            }
        }
        sum.map(|s| s / total)
    }

    /// The biome that leads at `p`: its place in the table.
    pub(crate) fn leading(
        &self,
        header: &[[i32; 4]; planet_maps::MAP_HEADER],
        maps: Option<MapView>,
        p: IVec3,
        seed: u32,
    ) -> Option<usize> {
        if self.count() == 0 {
            return None;
        }
        let climate = sea_climate(header, maps, p);
        let (shares, _) = self.shares(climate, p, seed, 1);
        shares.iter().position(|&s| s > 0)
    }

    /// The material the biome of the cell at `p` gives it, if one of its
    /// rules holds. Where biomes blend, each cell takes one of them by its
    /// share.
    pub(crate) fn material(&self, maps: MapView, p: IVec3, cell: &CellGround) -> Option<u32> {
        if self.count() == 0 {
            return None;
        }
        let climate = planet_maps::climate(maps, p, 0);
        let (shares, total) = self.shares(climate, p, cell.seed, self.head[1]);
        let biome = self.patch(&shares[..self.count()], total, p, cell.seed)?;
        let count = (self.biomes[biome].place[2].max(0) as usize).min(BIOME_RULES);
        (0..count).find_map(|r| {
            let index = biome * BIOME_RULES + r;
            // Salted past the terrain's own rules.
            rule_material(
                &self.rules[index],
                (index + crate::landform::RULES) as u32,
                p,
                cell,
                maps,
            )
        })
    }

    /// The biome whose ground the cell at `p` takes where they mingle: each
    /// one's share is weighed by noise of its own, so that the ground comes
    /// in patches with ragged edges, and one that has no share never shows.
    fn patch(&self, shares: &[i32], total: i32, p: IVec3, seed: u32) -> Option<usize> {
        // One biome alone needs no noise.
        if let Some(alone) = shares.iter().position(|&s| s == total) {
            return Some(alone);
        }
        let shift = self.noise[1] as u32;
        // A few cells of grain soften the patches' edges.
        let grain = (hash3(p.x, p.y, p.z, seed ^ 0x8ED1_B54A) & 4095) as i32 - 2048;
        let mut best = None;
        for (b, &share) in shares.iter().enumerate() {
            if share == 0 {
                continue;
            }
            let own = seed ^ (b as u32 + 1).wrapping_mul(0x9E37_79B9);
            let wide = noise(p, shift, own);
            let fine = noise(p, shift - 2, own ^ 0x68E3_1DA4) / 2;
            let grain = if b % 2 == 0 { grain } else { -grain };
            let weight = (65_536 + 2 * (wide + fine) + grain).clamp(4_096, 131_072) >> 8;
            let score = share * weight;
            if best.is_none_or(|(most, _)| score > most) {
                best = Some((score, b));
            }
        }
        best.map(|(_, b)| b)
    }

    /// The least and most strength of compiled layer `l` over the biomes
    /// (Q8).
    pub(crate) fn range(&self, l: usize) -> (i32, i32) {
        let each = self.biomes[..self.count()]
            .iter()
            .map(|b| b.strengths[l / 4][l % 4]);
        each.fold(None, |r: Option<(i32, i32)>, s| {
            Some(r.map_or((s, s), |(lo, hi)| (lo.min(s), hi.max(s))))
        })
        .unwrap_or((FULL, FULL))
    }

    /// The most biomes that share a place's shape at once.
    fn most_shared(&self) -> usize {
        let places = &self.biomes[..self.count()];
        let blend = self.head[2];
        let bounds = |k: usize| {
            let lo = places.iter().map(|b| b.place[k]).min().unwrap_or(0) - blend;
            let hi = places.iter().map(|b| b.place[k]).max().unwrap_or(0) + blend;
            (lo, hi)
        };
        let ((u0, u1), (v0, v1)) = (bounds(0), bounds(1));
        const STEPS: i32 = 96;
        let mut most = 1;
        for i in 0..=STEPS {
            for j in 0..=STEPS {
                let u = u0 + (u1 - u0) * i / STEPS;
                let v = v0 + (v1 - v0) * j / STEPS;
                let d =
                    |b: &PackedBiome| length(f64::from(u - b.place[0]), f64::from(v - b.place[1]));
                let nearest = places.iter().map(d).fold(f64::MAX, f64::min);
                let shared = places
                    .iter()
                    .filter(|b| d(b) - nearest < f64::from(blend))
                    .count();
                most = most.max(shared);
            }
        }
        most
    }

    /// How fast (of 1 per domain unit) the strengths may pass from one
    /// biome's to another's: by the border noise and the maps' climate.
    pub(crate) fn steepness(&self, maps: Option<&PlanetMaps>) -> f64 {
        if self.count() < 2 {
            return 0.0;
        }
        // Noise turns by at most 8 per lattice spacing (`bound_margins`).
        let bends = f64::from(self.head[3]) * 8.0 / 2f64.powi(self.noise[0]);
        let climate = maps.map_or(0.0, PlanetMaps::climate_steepness);
        let climate_units = bends * std::f64::consts::SQRT_2 + climate * f64::from(UNIT);
        2.0 * self.most_shared() as f64 * climate_units / f64::from(self.head[2].max(1))
    }
}

impl PlanetMaps {
    /// How far the climate turns per domain unit at most, moisture and
    /// temperature together, in whole moisture ranges.
    fn climate_steepness(&self) -> f64 {
        if self.header[0][0] & planet_maps::FLAG_CLIMATE == 0 {
            return 0.0;
        }
        let n = self.header[0][1];
        let side = (n + 2 * planet_maps::GHOST) as usize;
        let channels = |w: u32| {
            (
                f64::from(w >> 16) / 65_536.0,
                f64::from(w as u16 as i16) / (128.0 * DEGREES_PER_MOISTURE),
            )
        };
        let mut most = 0.0f64;
        for face in self.tables.chunks_exact(side * side) {
            for y in 0..side - 1 {
                for x in 0..side - 1 {
                    let here = channels(face[y * side + x]);
                    for other in [face[y * side + x + 1], face[(y + 1) * side + x]] {
                        let o = channels(other);
                        most = most.max(length(o.0 - here.0, o.1 - here.1));
                    }
                }
            }
        }
        // Texels near a cube's corners are narrower than at its centres.
        most * std::f64::consts::SQRT_2 / (self.cube().texel_du() * 0.6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Grid;
    use crate::layers::{Climate, TerrainLayers};
    use crate::terrain::{material, Column, Spots, TerrainField};

    fn grid() -> Grid {
        Grid::new(6_371_000.0, 0.1).unwrap()
    }

    fn columns(grid: &Grid, count: usize) -> Vec<Column> {
        let mut spots = Spots::new(grid, 40, count, 0x9E37_79B9_7F4A_7C15);
        (0..count)
            .map(|_| {
                let (face, i, j) = spots.column();
                Column {
                    face,
                    i,
                    j,
                    level: 0,
                }
            })
            .collect()
    }

    /// The preset at one biome's climate everywhere, without border noise.
    fn only(name: &str) -> TerrainLayers {
        let mut stack = TerrainLayers::many_biomes();
        let at = stack
            .biomes
            .list
            .iter()
            .position(|b| b.name == name)
            .unwrap();
        stack.biomes.list = vec![stack.biomes.list[at].clone()];
        stack.climate = Climate::uniform(45.0, 1.0);
        stack
    }

    /// Heights and surface materials of the same columns.
    fn ground(stack: &TerrainLayers, grid: &Grid) -> Vec<(i32, u32)> {
        let field = stack.field(grid, 7).unwrap();
        columns(grid, 400)
            .into_iter()
            .map(|c| {
                let height = field.height(c);
                let p = grid.domain_point(c.face, c.i, c.j, c.level);
                let surface = field.surface(c, height);
                let layer = height.div_euclid(grid.layer_mm() as i32) - 1;
                (
                    height,
                    field.ground_material(p, surface, height, 0, 0, layer),
                )
            })
            .collect()
    }

    /// A table that changes no layer and has no rules makes the ground of no
    /// table, and an empty one is not even written to the settings.
    #[test]
    fn a_table_that_says_nothing_changes_nothing() {
        let plain = TerrainLayers::earth();
        let mut said = plain.clone();
        said.biomes.list = ["dry", "wet"]
            .iter()
            .enumerate()
            .map(|(i, name)| Biome {
                name: (*name).into(),
                moisture: i as f64,
                ..Biome::default()
            })
            .collect();
        let grid = grid();
        assert_eq!(ground(&plain, &grid), ground(&said, &grid));
        assert!(!serde_json::to_string(&plain).unwrap().contains("biomes"));
        assert!(plain.field(&grid, 7).unwrap().biome(IVec3::ONE).is_none());
    }

    /// The sample planet shows every one of its biomes, the sand desert with
    /// its dunes among them.
    #[test]
    fn a_planet_shows_all_its_biomes() {
        let grid = grid();
        let field = TerrainLayers::many_biomes().field(&grid, 7).unwrap();
        let mut spots = Spots::new(&grid, 2_000, 20_000, 0x2545_F491_4F6C_DD1D);
        let mut seen = std::collections::BTreeMap::new();
        for _ in 0..20_000 {
            let (face, i, j) = spots.column();
            let name = field.biome(grid.domain_point(face, i, j, 0)).unwrap();
            *seen.entry(name.to_owned()).or_insert(0) += 1;
        }
        eprintln!("biomes on the sample planet: {seen:?}");
        assert_eq!(seen.len(), 20, "{seen:?}");
    }

    /// A biome's rules give its ground, and its strengths its shape: sand
    /// only in the sand desert, and salt flats flatter than the highlands.
    #[test]
    fn biomes_have_their_own_ground_and_shape() {
        let grid = grid();
        let id = |name| material::from_name(name).unwrap();
        let spread = |g: &[(i32, u32)]| {
            let h = g.iter().map(|c| c.0);
            h.clone().max().unwrap() - h.min().unwrap()
        };
        let share = |g: &[(i32, u32)], m: u32| {
            g.iter().filter(|c| c.1 & material::ID == m).count() as f64 / g.len() as f64
        };
        let salt = ground(&only("Salt flats"), &grid);
        let alpine = ground(&only("Alpine meadow"), &grid);
        let desert = ground(&only("Sand desert"), &grid);
        assert!(share(&salt, id("Anorthosite")) > 0.5);
        assert!(share(&alpine, id("Grass")) > 0.5);
        assert!(share(&desert, id("Sand")) > 0.9);
        assert!(
            spread(&salt) < spread(&alpine),
            "{} {}",
            spread(&salt),
            spread(&alpine)
        );
        assert_ne!(
            salt.iter().map(|c| c.0).collect::<Vec<_>>(),
            alpine.iter().map(|c| c.0).collect::<Vec<_>>()
        );
    }

    /// Where two grounds mingle they come in patches, not cell by cell: two
    /// cells side by side are nearly always the same, and both show.
    #[test]
    fn mingled_ground_comes_in_patches() {
        let mut stack = TerrainLayers::many_biomes();
        let only: Vec<Biome> = stack
            .biomes
            .list
            .iter()
            .filter(|b| b.name == "Sand desert" || b.name == "Salt flats")
            .cloned()
            .collect();
        stack.biomes.list = only;
        stack.biomes.material_blend = 1.0;
        stack.biomes.border_noise = 0.0;
        stack.climate = Climate::uniform(45.0, 1.0);
        let grid = grid();
        let field = stack.field(&grid, 7).unwrap();
        let sand = material::from_name("Sand").unwrap();
        let (mut cells, mut sandy, mut alike) = (0, 0, 0);
        for run in 0..200 {
            let (i, j) = (100_000 + run * 7_919, 200_000 + run * 104_729);
            let mut before = None;
            for step in 0..200 {
                let p = grid.domain_point(0, i + step, j, 0);
                let is_sand = field.ground_material(p, 0, 0, 0, 0, 0) & material::ID == sand;
                cells += 1;
                sandy += i32::from(is_sand);
                alike += i32::from(before.replace(is_sand).is_none_or(|b| b == is_sand));
            }
        }
        let share = f64::from(sandy) / f64::from(cells);
        assert!((0.1..0.9).contains(&share), "sand {share}");
        let alike = f64::from(alike) / f64::from(cells);
        assert!(alike > 0.9, "neighbours alike {alike}");
    }

    /// Coarse levels bound the finer ground where biomes change its shape.
    #[test]
    fn bounds_cover_the_ground_between_biomes() {
        let mut between = TerrainLayers::many_biomes();
        between.climate = Climate::uniform(33.0, 0.6);
        between.biomes.shape_blend = 0.05;
        between.biomes.border_noise = 0.2;
        between.biomes.border_noise_km = 0.2;
        for stack in [TerrainLayers::many_biomes(), between] {
            let grid = grid();
            let field = stack.field(&grid, 7).unwrap();
            let bounds = field.bound_margins();
            let mut spots = Spots::new(&grid, 12, 3_000, 0x2545_F491_4F6C_DD1D);
            for _ in 0..3_000 {
                let level = 1 + spots.below(12) as u32;
                let (face, fi, fj) = spots.column();
                let (i, j) = (fi >> level, fj >> level);
                let at = |i, j, level| field.height(Column { face, i, j, level });
                let top = at(i, j, level).div_euclid(grid.layer_mm() as i32) >> level;
                let finest = i64::from(at(fi, fj, 0));
                let cell = i64::from(grid.layer_mm() as i32) << level;
                let margin = bounds[level as usize];
                let range = i64::from(top - margin) * cell..=i64::from(top + margin) * cell;
                assert!(
                    range.contains(&finest),
                    "level {level}: {finest} outside {range:?}"
                );
            }
        }
    }

    #[test]
    fn tables_that_cannot_be_are_refused() {
        let stack = TerrainLayers::many_biomes();
        assert_eq!(stack.validate(), Ok(()));
        let refused = |f: &dyn Fn(&mut Biomes)| {
            let mut s = stack.clone();
            f(&mut s.biomes);
            assert!(s.validate().is_err());
        };
        refused(&|b| b.list = vec![b.list[0].clone(); 2]);
        refused(&|b| {
            let one = b.list[0].clone();
            b.list = (0..=BIOMES)
                .map(|i| Biome {
                    name: i.to_string(),
                    ..one.clone()
                })
                .collect();
        });
        refused(&|b| b.list[0].rules = vec![MaterialRule::new("Sand"); BIOME_RULES + 1]);
        refused(&|b| b.list[0].strengths[0].layer = 64);
        refused(&|b| b.list[0].strengths[0].strength = 5.0);
        refused(&|b| b.list[0].moisture = 2.0);
        refused(&|b| b.shape_blend = f64::NAN);
        refused(&|b| b.patch_m = 0.0);
    }

    #[test]
    fn integer_square_roots() {
        for v in (0..100_000u32).chain([u32::MAX, 1 << 30, 536_870_912]) {
            assert_eq!(isqrt(v), (f64::from(v)).sqrt() as u32, "{v}");
        }
    }
}
