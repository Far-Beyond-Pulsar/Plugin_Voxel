//! Pictures of the default planet (Earth's stack) from its columns alone:
//! the whole planet, regions from above and views from the ground, as PNGs in
//! OUT_DIR (a folder that exists; default here).
//!
//! cargo run -p helio-voxel-world --release --example planet_map -- OUT_DIR [PICTURE ...]
//!
//! `global.png` is the planet (equirectangular; sea by depth, land by
//! surface material, lit from the north-west), `climate.png` its climate at
//! the ground: moisture from brown (dry) to green (wet), cold toward white.
//! Each `PICTURE` adds one:
//!
//! - `map:LAT,LON,KM`: `KM` kilometres of ground from above, river
//!   channels in blue;
//! - `relief:LAT,LON,KM`: the same ground coloured by height, from the
//!   lowest (green) to the highest (white), with its streams up to a hundred kilometres;
//! - `view:LAT,LON,YAW,UP`: what an eye `UP` metres over the ground sees
//!   toward `YAW` degrees from north, to the horizon, water in the seas and
//!   river channels.
//!
//! `HELIO_PLANET_MAP_LAYERS=<json>` pictures another layer stack (Earth's
//! settings JSON, e.g. with another climate), `HELIO_PLANET_MAP_SEED`
//! another planet than 7's, `HELIO_PLANET_MAP_RADIUS` one of another size
//! (metres); `HELIO_PLANET_MAP_GLOBAL=0` leaves the planet
//! itself out.
use glam::{DVec3, IVec3};
use helio_voxel_world::grid::{face_of, Grid, DOMAIN_UNIT};
use helio_voxel_world::landform::RIVER_BED;
use helio_voxel_world::layers::TerrainLayers;
use helio_voxel_world::noise::{noise_fine, FINE_ONE};
use helio_voxel_world::terrain::{self, material, Column, TerrainField};
use rayon::prelude::*;
use std::path::Path;

const SUN: DVec3 = DVec3::new(-0.62, 0.42, 0.66);

struct World {
    grid: Grid,
    field: Box<dyn TerrainField>,
}

/// The ground at a point of the planet.
struct Ground {
    height: f64,
    material: u32,
    channel: bool,
    at: IVec3,
}

impl World {
    fn column(&self, d: DVec3, level: u32) -> Column {
        let g = &self.grid;
        let face = face_of(d);
        let c = g.face_coords(face, d * g.radius()).expect("face");
        let last = g.cells() - 1;
        Column {
            face,
            i: (c[0] as i32).clamp(0, last) >> level,
            j: (c[1] as i32).clamp(0, last) >> level,
            level,
        }
    }
    fn height(&self, d: DVec3, level: u32) -> f64 {
        f64::from(self.field.height(self.column(d, level))) / 1000.0
    }
    /// The ground of a slope (rise over run).
    fn ground(&self, d: DVec3, level: u32, slope: f64) -> Ground {
        let c = self.column(d, level);
        let h = self.field.height(c);
        let surface = self.field.surface(c, h) & 0xff;
        let top = terrain::top_cells(&self.grid, h, level);
        let at = self.grid.volume_point(c.face, c.i, c.j, top - 1, level);
        let material =
            self.field
                .ground_material(at, surface, h, 0, (slope * 8.0) as i32, (top - 1) << level)
                & material::ID;
        Ground {
            height: f64::from(h) / 1000.0,
            material,
            channel: surface == RIVER_BED,
            at,
        }
    }
    /// The coarsest level whose cells are at most `size` metres wide.
    fn level_for(&self, size: f64) -> u32 {
        (0..self.grid.levels())
            .rev()
            .find(|&l| self.grid.level_size(l) <= size)
            .unwrap_or(0)
    }
}

/// Linear colour of a ground material at a point: in patches of a couple of
/// hundred metres and of tens where the material varies, as the renderer
/// shades it.
fn colour(m: u32, at: IVec3) -> DVec3 {
    static TABLE: std::sync::OnceLock<Vec<[DVec3; 3]>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let materials = terrain::TerrainAppearance::default().materials;
        materials
            .iter()
            .map(|m| {
                let [r, g, b, _] = m.colour;
                m.patches
                    .unwrap_or([[r, g, b]; 3])
                    .map(|c| DVec3::from_array(c.map(f64::from)).powf(2.2))
            })
            .collect()
    });
    let noise = |shift: u32| f64::from(noise_fine(at, shift, shift)) / f64::from(FINE_ONE);
    let t = 1.0 + (noise(14) + 0.5 * noise(11)).clamp(-1.0, 1.0);
    let [dry, middle, lush] = table[m as usize];
    if t < 1.0 {
        dry.lerp(middle, t)
    } else {
        middle.lerp(lush, t - 1.0)
    }
}

const WATER: DVec3 = DVec3::new(0.02, 0.07, 0.14);

fn srgb(c: DVec3) -> [u8; 3] {
    // A filmic shoulder: bright snow keeps its shading.
    let c = c * (DVec3::ONE + c / 4.0) / (DVec3::ONE + c);
    (c.clamp(DVec3::ZERO, DVec3::ONE).powf(1.0 / 2.2) * 255.0)
        .to_array()
        .map(|v| v as u8)
}

fn direction(lat: f64, lon: f64) -> DVec3 {
    DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
}

/// East and north at `d`.
fn compass(d: DVec3) -> (DVec3, DVec3) {
    let east = d.cross(DVec3::Y).normalize_or(DVec3::X);
    (east, east.cross(d))
}

/// What a map's land is coloured by.
#[derive(Clone, Copy, PartialEq)]
enum Paint {
    Materials,
    Heights,
}

/// Ground from above, `pixel` metres a pixel, lit from the north-west with
/// slopes `steeper` times as steep.
fn map(
    world: &World,
    [w, h]: [usize; 2],
    pixel: f64,
    steeper: f64,
    paint: Paint,
    at: &(dyn Fn(f64, f64) -> DVec3 + Sync),
) -> Vec<u8> {
    let level = world.level_for(pixel / 2.0);
    let heights: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|n| world.height(at((n % w) as f64 + 0.5, (n / w) as f64 + 0.5), level) as f32)
        .collect();
    let height = |x: usize, y: usize| f64::from(heights[y.min(h - 1) * w + x.min(w - 1)].max(0.0));
    let (low, high) = heights
        .iter()
        .filter(|h| **h > 0.0)
        .fold((f32::MAX, 1.0f32), |(l, h), &v| (l.min(v), h.max(v)));
    if paint == Paint::Heights {
        println!("  land from {low:.0} to {high:.0} m");
    }
    let sun = DVec3::new(-0.55, -0.55, 0.62).normalize();
    (0..w * h)
        .into_par_iter()
        .flat_map_iter(|n| {
            let (x, y) = (n % w, n / w);
            let dx = (height(x + 1, y) - height(x.saturating_sub(1), y)) / (2.0 * pixel);
            let dy = (height(x, y + 1) - height(x, y.saturating_sub(1))) / (2.0 * pixel);
            let g = world.ground(at(x as f64 + 0.5, y as f64 + 0.5), level, dx.hypot(dy));
            let normal = DVec3::new(-dx * steeper, -dy * steeper, 1.0).normalize();
            let light = 0.25 + 1.3 * normal.dot(sun).max(0.0);
            srgb(if g.height < 0.0 {
                WATER * (0.6 + 3.0 * (1.0 + g.height / 4_000.0).clamp(0.0, 1.0))
            } else if paint == Paint::Heights {
                // The streams' own tiles are too many for a wide map.
                let [flow, _, near, _] = if pixel < 150.0 {
                    world.field.drainage(g.at, 0)
                } else {
                    [0; 4]
                };
                if flow > 0 && f64::from(near) * DOMAIN_UNIT < pixel * f64::from(flow) * 0.12 {
                    WATER * 2.0
                } else {
                    let t = (g.height as f32 - low) / (high - low).max(1.0);
                    let tint = [
                        DVec3::new(0.10, 0.25, 0.08),
                        DVec3::new(0.45, 0.42, 0.15),
                        DVec3::new(0.38, 0.17, 0.07),
                        DVec3::new(0.9, 0.9, 0.9),
                    ];
                    let i = (t * 3.0).clamp(0.0, 2.999) as usize;
                    tint[i].lerp(tint[i + 1], f64::from(t) * 3.0 - i as f64) * light
                }
            } else if g.channel {
                WATER * 2.0
            } else {
                colour(g.material, g.at) * light
            })
        })
        .collect()
}

/// What an eye `up` metres over the ground at `d` sees toward `yaw`: every
/// column of pixels marches the ground outward and draws what rises over
/// what it has drawn.
fn view(world: &World, [w, h]: [usize; 2], d: DVec3, yaw: f64, up: f64) -> Vec<u8> {
    let radius = world.grid.radius();
    let eye = radius + world.height(d, 0).max(0.0) + up;
    let (east, north) = compass(d);
    let focal = w as f64 * 0.5 / (35f64).to_radians().tan();
    // The horizon a little over the middle.
    let horizon = h as f64 * 0.42;
    let columns: Vec<Vec<[u8; 3]>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let side = (x as f64 + 0.5 - w as f64 * 0.5) / focal;
            let turn = yaw + side.atan();
            let along = north * turn.cos() + east * turn.sin();
            let across = along.cross(d);
            let sun_local = DVec3::new(SUN.x, SUN.z, SUN.y).normalize();
            let sun = (east * sun_local.x + north * sun_local.y + d * sun_local.z).normalize();
            let sky = |y: f64| {
                let t = ((horizon - y) / horizon).clamp(0.0, 1.0);
                DVec3::new(0.55, 0.68, 0.82).lerp(DVec3::new(0.12, 0.27, 0.6), t.sqrt())
            };
            let mut out: Vec<[u8; 3]> = (0..h).map(|y| srgb(sky(y as f64))).collect();
            let mut drawn = h as f64;
            let mut distance = up.max(1.0) * 0.4;
            while distance < 220_000.0 && drawn > 0.0 {
                let pixel = distance / focal;
                let level = world.level_for(pixel);
                let point = |s: f64, t: f64| {
                    let a = (distance + t) / radius;
                    (d * a.cos() + along * a.sin() + across * (s / radius)).normalize()
                };
                let here = point(0.0, 0.0);
                let ground = world.height(here, level).max(0.0);
                let a = distance / radius;
                let (rise, depth) = (
                    (radius + ground) * a.cos() - eye,
                    (radius + ground) * a.sin() * side.atan().cos(),
                );
                let y = horizon - rise / depth * focal;
                if y < drawn {
                    let e = (pixel * 1.5).max(0.6);
                    let slope = [
                        (world.height(point(e, 0.0), level) - world.height(point(-e, 0.0), level))
                            / (2.0 * e),
                        (world.height(point(0.0, e), level) - world.height(point(0.0, -e), level))
                            / (2.0 * e),
                    ];
                    let g = world.ground(here, level, slope[0].hypot(slope[1]));
                    let tangent = (along * a.cos() - d * a.sin()).normalize();
                    let water = g.height <= 0.0 || g.channel;
                    let normal = if water {
                        here
                    } else {
                        (here - across * slope[0] - tangent * slope[1]).normalize()
                    };
                    // The ground toward the sun hides it.
                    let mut lit = 1.0f64;
                    let (flat, lift) = (sun - here * sun.dot(here), sun.dot(here));
                    let mut t = pixel.max(1.0) * 3.0;
                    while t < 12_000.0 && lit > 0.0 {
                        let q = (here * radius + flat * t).normalize();
                        let over = ground + 0.5 + lift * t - world.height(q, level.max(3));
                        lit = lit.min(over / (t * 0.02) + 1.0);
                        t *= 1.6;
                    }
                    let direct = normal.dot(sun).max(0.0) * lit.clamp(0.0, 1.0);
                    let base = if water {
                        WATER * 1.6
                    } else {
                        colour(g.material, g.at)
                    };
                    let ambient = DVec3::new(0.30, 0.38, 0.52) * (0.6 + 0.4 * normal.dot(here));
                    let shaded = base * (DVec3::new(2.6, 2.35, 2.0) * direct + ambient);
                    let haze = 1.0 - (-distance / 45_000.0).exp();
                    let c = srgb(shaded.lerp(DVec3::new(0.52, 0.64, 0.78), haze));
                    let from = y.max(0.0).ceil() as usize;
                    for v in &mut out[from..drawn.ceil() as usize] {
                        *v = c;
                    }
                    drawn = y.max(0.0);
                }
                distance +=
                    (pixel * if up > 200.0 { 1.0 } else { 0.8 } * (distance / up).clamp(1.0, 4.0))
                        .max(0.1);
            }
            out
        })
        .collect();
    (0..w * h).flat_map(|n| columns[n % w][n / w]).collect()
}

fn save(path: &Path, img: &[u8], [w, h]: [usize; 2]) {
    image::save_buffer(path, img, w as u32, h as u32, image::ColorType::Rgb8).expect("png");
    println!("wrote {}", path.display());
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().unwrap_or(".".into()));
    let setting = |name: &str| std::env::var(format!("HELIO_PLANET_MAP_{name}")).ok();
    let stack: TerrainLayers = setting("LAYERS")
        .map(|json| serde_json::from_str(&json).expect("layer stack JSON"))
        .unwrap_or_default();
    let seed = setting("SEED").map_or(7, |s| s.parse().expect("a seed"));
    let started = std::time::Instant::now();
    let radius = setting("RADIUS").map_or(6_371_000.0, |s| s.parse().expect("a radius in metres"));
    let grid = Grid::new(radius, 0.1).expect("the planet's grid");
    let field = stack.field(&grid, seed).expect("the stack's field");
    println!("field in {:.2} s", started.elapsed().as_secs_f64());
    if let Some(maps) = field.maps() {
        println!("maps: {:?}", maps.stats);
        for (lat, lon, height) in maps.summits(8) {
            println!("high ground at {lat:.2},{lon:.2}: {height:.0} m");
        }
    }
    let world = World {
        grid,
        field: Box::new(field),
    };
    let radius = grid.radius();
    if setting("GLOBAL").map_or(true, |v| v != "0") {
        let size = [1024usize, 512];
        let at = |x: f64, y: f64| {
            direction(
                (0.5 - y / size[1] as f64) * std::f64::consts::PI,
                x / size[0] as f64 * std::f64::consts::TAU,
            )
        };
        let pixel = std::f64::consts::TAU * radius / size[0] as f64;
        save(
            &out.join("global.png"),
            &map(&world, size, pixel, 8.0, Paint::Materials, &at),
            size,
        );
        let level = world.level_for(pixel / 4.0);
        // Moisture over land, in tenths, by the way.
        let climate: Vec<([u8; 3], Option<usize>)> = (0..size[0] * size[1])
            .into_par_iter()
            .map(|n| {
                let d = at((n % size[0]) as f64 + 0.5, (n / size[0]) as f64 + 0.5);
                let g = world.ground(d, level, 0.0);
                if g.height < 0.0 {
                    return ([30, 60, 120], None);
                }
                let (t, m) = world.field.climate(g.at, (g.height * 1000.0) as i32);
                let wet = f64::from(m) / 65_535.0;
                let land = DVec3::new(190.0 - 140.0 * wet, 150.0 + 20.0 * wet, 90.0 - 40.0 * wet);
                let cold = ((5.0 - f64::from(t) / 128.0) / 25.0).clamp(0.0, 1.0);
                (
                    land.lerp(DVec3::splat(245.0), cold)
                        .to_array()
                        .map(|v| v as u8),
                    Some(((m * 10) >> 16) as usize),
                )
            })
            .collect();
        let img: Vec<u8> = climate.iter().flat_map(|c| c.0).collect();
        save(&out.join("climate.png"), &img, size);
        let mut tenths = [0usize; 10];
        for t in climate.iter().filter_map(|c| c.1) {
            tenths[t] += 1;
        }
        println!("land moisture by tenths: {tenths:?}");
    }
    for (n, picture) in args.enumerate() {
        let started = std::time::Instant::now();
        let (kind, numbers) = picture
            .split_once(':')
            .expect("map:..., relief:... or view:...");
        let v: Vec<f64> = numbers
            .split(',')
            .map(|x| x.trim().parse().expect("a number"))
            .collect();
        let centre = direction(v[0].to_radians(), v[1].to_radians());
        let (img, size) = match kind {
            "map" | "relief" => {
                let paint = if kind == "map" {
                    Paint::Materials
                } else {
                    Paint::Heights
                };
                let size = [900usize, 900];
                let pixel = v[2] * 1000.0 / size[0] as f64;
                let (east, north) = compass(centre);
                let at = |x: f64, y: f64| {
                    let (x, y) = (x - size[0] as f64 * 0.5, size[1] as f64 * 0.5 - y);
                    (centre * radius + (east * x + north * y) * pixel).normalize()
                };
                (map(&world, size, pixel, 1.5, paint, &at), size)
            }
            "view" => {
                let size = [1280usize, 640];
                (view(&world, size, centre, v[2].to_radians(), v[3]), size)
            }
            other => panic!("{other}: a map, a relief or a view"),
        };
        println!(
            "{picture} (ground {:.0} m) in {:.2} s",
            world.height(centre, 5),
            started.elapsed().as_secs_f64()
        );
        save(&out.join(format!("{kind}_{n}.png")), &img, size);
    }
}
