//! Terrain rule graphs (`.terrainrules`): which material the ground gets,
//! drawn as nodes ("grass on flat ground, rock on slopes").
//!
//! A graph is **compiled into the generator's material rules**
//! ([`VoxelMaterialRule`], the "Rules" style), which the processor and the
//! graphics card already evaluate. A graph so costs a world nothing that its
//! rules do not, and both sides agree bit for bit.
//!
//! Two kinds of value flow through it:
//!
//! - **Ground** (which material a cell gets): a [`NodeKind::Material`], or a
//!   [`NodeKind::Paint`], which takes one ground where a condition holds and
//!   another elsewhere. The graph's output takes a ground.
//! - **Conditions** (where something holds): slope, height, depth and so on,
//!   joined by [`NodeKind::All`] and [`NodeKind::Any`].
//!
//! Compiling turns the conditions into an ordered list in which the first
//! rule that holds wins, at most [`RULES`] long. Ground that no rule
//! reaches gets the graph's last plain material, or else the terrain's rock.
//!
//! A terrain names a graph in its stack
//! ([`VoxelTerrainStack::rule_graph`](crate::VoxelTerrainStack)). The file is
//! read once and kept until [`file_changed`] says it was written again.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use engine_fs::virtual_fs;
use serde::{Deserialize, Serialize};

use crate::materials::VoxelMaterialRef;
use crate::{VoxelMaterialRule, VoxelPresence};

/// The ending of a rule graph's file.
pub const EXTENSION: &str = "terrainrules";
/// The file format's version.
pub const VERSION: u32 = 1;
/// Material rules a terrain holds.
pub const RULES: usize = helio_voxel_world::landform::RULES;
/// Terms a node may expand to before compiling gives up: past this a graph
/// is far beyond [`RULES`] anyway, and crossing lists grows fast.
const TERMS: usize = 4 * RULES;
/// The longest chain of nodes followed. Each is a call of its own, and a file
/// can chain any number.
const MOST_DEEP: usize = 64;

pulsar_world_registry::asset_path_type! {
    /// A terrain rule graph, project-relative. Its picker is the plugin's
    /// editor crate's.
    pub VoxelRuleGraphPath, editor = elsewhere, extensions = ["terrainrules"]
}

/// A terrain rule graph, as its file holds it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerrainRuleGraph {
    pub version: u32,
    pub output: Output,
    pub nodes: BTreeMap<String, Node>,
}

/// Where the graph ends: the ground it takes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Output {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// Where it is drawn.
    pub at: [f32; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Where it is drawn.
    #[serde(default)]
    pub at: [f32; 2],
    #[serde(flatten)]
    pub kind: NodeKind,
}

/// Whether a condition wants the thing there or not there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum There {
    #[default]
    Only,
    Never,
}

impl From<There> for VoxelPresence {
    fn from(there: There) -> Self {
        match there {
            There::Only => Self::Only,
            There::Never => Self::Never,
        }
    }
}

/// What a node is. Every range includes its ends.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeKind {
    // ── Ground ──────────────────────────────────────────────────────────────
    /// One material.
    Material {
        #[serde(default)]
        material: VoxelMaterialRef,
    },
    /// `then` where `condition` holds, `otherwise` elsewhere. With no
    /// condition, `then` everywhere it reaches. With no `otherwise`, the
    /// ground is left to what follows: the terrain's rock at the end.
    Paint {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        condition: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        then: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        otherwise: Option<String>,
    },

    // ── Conditions ──────────────────────────────────────────────────────────
    /// Ground slope in degrees (0 flat, 90 a wall).
    Slope { min: f64, max: f64 },
    /// Height of the column above the datum (m).
    Height { min: f64, max: f64 },
    /// Depth below the column's top (m): 0 is the exposed surface.
    Depth { min: f64, max: f64 },
    /// Moisture of the climate, 0 (dry) to 1 (wet).
    Moisture { min: f64, max: f64 },
    /// Annual mean temperature (°C).
    Temperature { min: f64, max: f64 },
    /// Erosion, -1 (gully floors) to 1 (the ribs between gullies).
    Erosion { min: f64, max: f64 },
    /// The channels of a Rivers layer.
    RiverBeds {
        #[serde(default)]
        there: There,
    },
    /// The sand of a Dunes layer.
    Dunes {
        #[serde(default)]
        there: There,
    },
    /// Blobs `size_km` across covering `share` of the ground.
    Patches { size_km: f64, share: f64 },
    /// Bands `thickness_m` thick, every other one.
    Strata {
        thickness_m: f64,
        #[serde(default)]
        odd: bool,
    },
    /// Single cells, `share` of them.
    Specks { share: f64 },
    /// Where every connected condition holds.
    All {
        #[serde(default)]
        of: Vec<String>,
    },
    /// Where any connected condition holds.
    Any {
        #[serde(default)]
        of: Vec<String>,
    },
}

impl NodeKind {
    /// Whether the node gives ground (else a condition).
    pub fn is_ground(&self) -> bool {
        matches!(self, Self::Material { .. } | Self::Paint { .. })
    }

    /// The nodes it takes from.
    pub fn inputs(&self) -> Vec<&str> {
        match self {
            Self::Paint {
                condition,
                then,
                otherwise,
            } => [condition, then, otherwise]
                .into_iter()
                .filter_map(|input| input.as_deref())
                .collect(),
            Self::All { of } | Self::Any { of } => of.iter().map(String::as_str).collect(),
            _ => Vec::new(),
        }
    }
}

/// What is wrong with a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// The output takes nothing.
    NothingConnected,
    /// A Paint node has no ground to paint with.
    NoGround,
    /// An All or Any node has no condition connected.
    NoCondition,
    /// A wire comes from a node that gives the other kind of value.
    WrongKind,
    /// A node is made of itself.
    Circle,
    /// A range whose low end is above its high end, or a number that is none.
    BadValue,
    /// Two Patches, Strata or Specks that differ cannot both hold in one rule.
    TwoOfAKind,
    /// The graph makes more rules than a terrain holds.
    TooManyRules,
}

impl std::fmt::Display for Why {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NothingConnected => f.write_str("nothing is connected to the output"),
            Self::NoGround => f.write_str("a Paint node has nothing to paint with"),
            Self::NoCondition => f.write_str("an All or Any node has no condition connected"),
            Self::WrongKind => f.write_str("a condition is wired as ground, or ground as one"),
            Self::Circle => f.write_str("a node is made of itself"),
            Self::BadValue => f.write_str("a range is empty or not a number"),
            Self::TwoOfAKind => {
                f.write_str("two different Patches, Strata or Specks cannot both hold in one place")
            }
            Self::TooManyRules => write!(f, "it makes more than {RULES} material rules"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// The node at fault; none for the output.
    pub node: Option<String>,
    pub why: Why,
}

/// A graph as the generator takes it.
#[derive(Clone, Debug, PartialEq)]
pub struct Compiled {
    /// Tried in order.
    pub rules: Vec<VoxelMaterialRule>,
    /// The ground where no rule holds; none keeps the terrain's rock.
    pub rock: Option<VoxelMaterialRef>,
}

type Terms = Result<Vec<VoxelMaterialRule>, Problem>;

/// Whether `rule` holds everywhere, whatever it paints.
fn is_everywhere(rule: &VoxelMaterialRule) -> bool {
    *rule
        == VoxelMaterialRule {
            material: rule.material,
            ..VoxelMaterialRule::default()
        }
}

/// Where both hold: `None` if nowhere, an error if one rule cannot say it.
/// The material is `b`'s.
fn both(a: &VoxelMaterialRule, b: &VoxelMaterialRule) -> Result<Option<VoxelMaterialRule>, Why> {
    let any = VoxelMaterialRule::default();
    let mut rule = b.clone();
    let mut empty = false;
    macro_rules! range {
        ($min:ident, $max:ident) => {
            rule.$min = a.$min.max(b.$min);
            rule.$max = a.$max.min(b.$max);
            empty |= rule.$min > rule.$max;
        };
    }
    range!(min_height_m, max_height_m);
    range!(min_slope, max_slope);
    range!(min_depth_m, max_depth_m);
    range!(min_moisture, max_moisture);
    range!(min_temperature_c, max_temperature_c);
    range!(min_erosion, max_erosion);
    for (out, one, other) in [
        (&mut rule.river_bed, a.river_bed, b.river_bed),
        (&mut rule.dunes, a.dunes, b.dunes),
    ] {
        *out = match (one, other) {
            (VoxelPresence::Any, x) | (x, VoxelPresence::Any) => x,
            (x, y) if x == y => x,
            _ => {
                empty = true;
                one
            }
        };
    }
    if a.patch_km != any.patch_km {
        if b.patch_km != any.patch_km && (a.patch_km, a.patch_share) != (b.patch_km, b.patch_share)
        {
            return Err(Why::TwoOfAKind);
        }
        (rule.patch_km, rule.patch_share) = (a.patch_km, a.patch_share);
    }
    if a.band_m != any.band_m {
        if b.band_m != any.band_m && a.band_m != b.band_m {
            return Err(Why::TwoOfAKind);
        }
        // The same bands, odd and even: nowhere.
        empty |= b.band_m != any.band_m && a.odd_bands != b.odd_bands;
        (rule.band_m, rule.odd_bands) = (a.band_m, a.odd_bands);
    }
    if a.speck_share != any.speck_share {
        if b.speck_share != any.speck_share && a.speck_share != b.speck_share {
            return Err(Why::TwoOfAKind);
        }
        rule.speck_share = a.speck_share;
    }
    Ok((!empty).then_some(rule))
}

impl TerrainRuleGraph {
    /// Where a new graph starts: snow on high ground, grass and soil on flat
    /// ground, stone on slopes and below.
    pub fn starter() -> Self {
        use NodeKind::*;
        let material = |name: &str| Material {
            material: name.parse().expect("a built-in material"),
        };
        let paint = |condition: &str, then: &str, otherwise: &str| Paint {
            condition: Some(condition.into()),
            then: Some(then.into()),
            otherwise: Some(otherwise.into()),
        };
        let nodes = [
            ("snow", [640.0, -60.0], material("Snow")),
            (
                "high",
                [0.0, 0.0],
                Height {
                    min: 1_500.0,
                    max: 100_000.0,
                },
            ),
            ("top", [0.0, 120.0], Depth { min: 0.0, max: 0.5 }),
            (
                "snowy",
                [320.0, 40.0],
                All {
                    of: vec!["high".into(), "top".into()],
                },
            ),
            (
                "flat",
                [0.0, 300.0],
                Slope {
                    min: 0.0,
                    max: 35.0,
                },
            ),
            (
                "turf",
                [320.0, 240.0],
                All {
                    of: vec!["flat".into(), "top".into()],
                },
            ),
            ("grass", [640.0, 200.0], material("Grass")),
            ("shallow", [0.0, 480.0], Depth { min: 0.0, max: 1.5 }),
            (
                "soil",
                [320.0, 430.0],
                All {
                    of: vec!["flat".into(), "shallow".into()],
                },
            ),
            ("dirt", [640.0, 340.0], material("Dirt")),
            ("stone", [640.0, 480.0], material("Stone")),
            ("paint_soil", [960.0, 400.0], paint("soil", "dirt", "stone")),
            (
                "paint_grass",
                [1280.0, 240.0],
                paint("turf", "grass", "paint_soil"),
            ),
            (
                "paint_snow",
                [1600.0, 80.0],
                paint("snowy", "snow", "paint_grass"),
            ),
        ];
        Self {
            version: VERSION,
            output: Output {
                from: Some("paint_snow".into()),
                at: [1920.0, 100.0],
            },
            nodes: nodes
                .into_iter()
                .map(|(id, at, kind)| (id.to_owned(), Node { at, kind }))
                .collect(),
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let graph: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if graph.version > VERSION {
            return Err(format!(
                "it is of version {}; this engine reads up to {VERSION}",
                graph.version
            ));
        }
        Ok(graph)
    }

    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = virtual_fs::read_file(path).map_err(|e| e.to_string())?;
        Self::parse(&String::from_utf8_lossy(&bytes))
    }

    pub fn to_text(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default() + "\n"
    }

    /// The material rules the graph describes. Nodes that the output does not
    /// reach are not looked at.
    pub fn compile(&self) -> Result<Compiled, Problem> {
        let from = self
            .output
            .from
            .as_deref()
            .filter(|id| self.nodes.contains_key(*id));
        let Some(from) = from else {
            return Err(Problem {
                node: None,
                why: Why::NothingConnected,
            });
        };
        let mut compiler = Compiler {
            graph: self,
            done: HashMap::new(),
            open: HashSet::new(),
        };
        let mut rules = compiler.ground(from, None)?;
        // What follows a rule that holds everywhere is never reached; that
        // rule itself is the ground "where no rule holds".
        let mut rock = None;
        if let Some(at) = rules.iter().position(is_everywhere) {
            rock = Some(rules[at].material);
            rules.truncate(at);
        }
        // Trailing rules of that same ground say nothing.
        while rules.last().is_some_and(|rule| Some(rule.material) == rock) {
            rules.pop();
        }
        if rules.len() > RULES {
            return Err(Problem {
                node: None,
                why: Why::TooManyRules,
            });
        }
        Ok(Compiled { rules, rock })
    }
}

struct Compiler<'a> {
    graph: &'a TerrainRuleGraph,
    /// What each node came to: a node wired into many places is read once.
    done: HashMap<&'a str, Vec<VoxelMaterialRule>>,
    open: HashSet<&'a str>,
}

impl<'a> Compiler<'a> {
    /// The node `id`, asked for by `by` (the output: none).
    fn node(&self, id: &str, by: Option<&str>) -> Result<(&'a str, &'a Node), Problem> {
        match self.graph.nodes.get_key_value(id) {
            Some((id, node)) => Ok((id.as_str(), node)),
            None => Err(Problem {
                node: by.map(str::to_owned),
                why: Why::NoCondition,
            }),
        }
    }

    /// The ordered rules of a ground node.
    fn ground(&mut self, id: &str, by: Option<&str>) -> Terms {
        let (id, node) = self.node(id, by)?;
        if !node.kind.is_ground() {
            return Err(problem(by, Why::WrongKind));
        }
        self.expand(id, node)
    }

    /// The places a condition node holds, as rules of which any holds.
    fn condition(&mut self, id: &str, by: &str) -> Terms {
        let (id, node) = self.node(id, Some(by))?;
        if node.kind.is_ground() {
            return Err(problem(Some(by), Why::WrongKind));
        }
        self.expand(id, node)
    }

    fn expand(&mut self, id: &'a str, node: &'a Node) -> Terms {
        if let Some(done) = self.done.get(id) {
            return Ok(done.clone());
        }
        if !self.open.insert(id) {
            return Err(problem(Some(id), Why::Circle));
        }
        if self.open.len() > MOST_DEEP {
            return Err(problem(Some(id), Why::TooManyRules));
        }
        let terms = self.expand_new(id, &node.kind)?;
        self.open.remove(id);
        if terms.len() > TERMS {
            return Err(problem(Some(id), Why::TooManyRules));
        }
        self.done.insert(id, terms.clone());
        Ok(terms)
    }

    fn expand_new(&mut self, id: &'a str, kind: &'a NodeKind) -> Terms {
        let any = VoxelMaterialRule::default();
        let range = |min: f64, max: f64| {
            if min.is_finite() && max.is_finite() && min <= max {
                Ok((min, max))
            } else {
                Err(problem(Some(id), Why::BadValue))
            }
        };
        let size = |value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(value)
            } else {
                Err(problem(Some(id), Why::BadValue))
            }
        };
        let share = |value: f64| {
            range(value, 1.0)
                .and_then(|_| range(0.0, value))
                .map(|r| r.1)
        };
        let one = |rule: VoxelMaterialRule| Ok(vec![rule]);
        match kind {
            NodeKind::Material { material } => one(VoxelMaterialRule {
                material: *material,
                ..any
            }),
            NodeKind::Paint {
                condition,
                then,
                otherwise,
            } => {
                let Some(then) = then else {
                    return Err(problem(Some(id), Why::NoGround));
                };
                let places = match condition {
                    Some(condition) => self.condition(condition, id)?,
                    None => vec![any],
                };
                let ground = self.ground(then, Some(id))?;
                // In the ground's order first: it is its first rule that
                // holds which wins, wherever the condition holds.
                let mut rules = Vec::new();
                for below in &ground {
                    for place in &places {
                        if let Some(rule) =
                            both(place, below).map_err(|why| problem(Some(id), why))?
                        {
                            push_new(&mut rules, rule);
                        }
                    }
                }
                if let Some(otherwise) = otherwise {
                    for rule in self.ground(otherwise, Some(id))? {
                        push_new(&mut rules, rule);
                    }
                }
                Ok(rules)
            }
            NodeKind::Slope { min, max } => {
                let (min, max) = range(*min, *max)?;
                // Rise over run, as the rules hold it; a wall has no end.
                let rise = |degrees: f64| {
                    if degrees >= 89.9 {
                        any.max_slope
                    } else {
                        degrees.max(0.0).to_radians().tan()
                    }
                };
                one(VoxelMaterialRule {
                    min_slope: rise(min),
                    max_slope: rise(max),
                    ..any
                })
            }
            NodeKind::Height { min, max } => {
                let (min_height_m, max_height_m) = range(*min, *max)?;
                one(VoxelMaterialRule {
                    min_height_m,
                    max_height_m,
                    ..any
                })
            }
            NodeKind::Depth { min, max } => {
                let (min_depth_m, max_depth_m) = range(*min, *max)?;
                one(VoxelMaterialRule {
                    min_depth_m,
                    max_depth_m,
                    ..any
                })
            }
            NodeKind::Moisture { min, max } => {
                let (min_moisture, max_moisture) = range(*min, *max)?;
                one(VoxelMaterialRule {
                    min_moisture,
                    max_moisture,
                    ..any
                })
            }
            NodeKind::Temperature { min, max } => {
                let (min_temperature_c, max_temperature_c) = range(*min, *max)?;
                one(VoxelMaterialRule {
                    min_temperature_c,
                    max_temperature_c,
                    ..any
                })
            }
            NodeKind::Erosion { min, max } => {
                let (min_erosion, max_erosion) = range(*min, *max)?;
                one(VoxelMaterialRule {
                    min_erosion,
                    max_erosion,
                    ..any
                })
            }
            NodeKind::RiverBeds { there } => one(VoxelMaterialRule {
                river_bed: (*there).into(),
                ..any
            }),
            NodeKind::Dunes { there } => one(VoxelMaterialRule {
                dunes: (*there).into(),
                ..any
            }),
            NodeKind::Patches { size_km, share: s } => one(VoxelMaterialRule {
                patch_km: size(*size_km)?,
                patch_share: share(*s)?,
                ..any
            }),
            NodeKind::Strata { thickness_m, odd } => one(VoxelMaterialRule {
                band_m: size(*thickness_m)?,
                odd_bands: *odd,
                ..any
            }),
            NodeKind::Specks { share: s } => one(VoxelMaterialRule {
                speck_share: share(*s)?,
                ..any
            }),
            NodeKind::All { of } => {
                if of.is_empty() {
                    return Err(problem(Some(id), Why::NoCondition));
                }
                let mut held = vec![any];
                for input in of {
                    let terms = self.condition(input, id)?;
                    let mut crossed = Vec::new();
                    for a in &held {
                        for b in &terms {
                            if let Some(rule) = both(a, b).map_err(|why| problem(Some(id), why))? {
                                push_new(&mut crossed, rule);
                            }
                        }
                    }
                    if crossed.len() > TERMS {
                        return Err(problem(Some(id), Why::TooManyRules));
                    }
                    held = crossed;
                }
                Ok(held)
            }
            NodeKind::Any { of } => {
                if of.is_empty() {
                    return Err(problem(Some(id), Why::NoCondition));
                }
                let mut held = Vec::new();
                for input in of {
                    for rule in self.condition(input, id)? {
                        push_new(&mut held, rule);
                    }
                    if held.len() > TERMS {
                        return Err(problem(Some(id), Why::TooManyRules));
                    }
                }
                Ok(held)
            }
        }
    }
}

fn problem(node: Option<&str>, why: Why) -> Problem {
    Problem {
        node: node.map(str::to_owned),
        why,
    }
}

/// Add `rule` unless it is there: a second one is never reached.
fn push_new(rules: &mut Vec<VoxelMaterialRule>, rule: VoxelMaterialRule) {
    if !rules.contains(&rule) {
        rules.push(rule);
    }
}

// ── The files terrains name ─────────────────────────────────────────────────

type Loaded = Result<Arc<Compiled>, String>;

/// What each file came to, by its absolute path.
static FILES: LazyLock<Mutex<HashMap<PathBuf, Loaded>>> = LazyLock::new(Default::default);
/// Counts the files that were written again.
static REVISION: AtomicU64 = AtomicU64::new(0);

fn files() -> std::sync::MutexGuard<'static, HashMap<PathBuf, Loaded>> {
    FILES.lock().unwrap_or_else(|p| p.into_inner())
}

/// The rules of the graph in `path`, a project-relative file: read and
/// compiled once, kept until [`file_changed`].
pub fn compiled(path: &str) -> Loaded {
    let project = engine_state::get_project_path().ok_or("no project is open")?;
    let file = Path::new(&project).join(path);
    if let Some(loaded) = files().get(&file) {
        return loaded.clone();
    }
    let loaded = TerrainRuleGraph::read(&file)
        .and_then(|graph| {
            graph.compile().map_err(|problem| match &problem.node {
                Some(node) => format!("node {node:?}: {}", problem.why),
                None => problem.why.to_string(),
            })
        })
        .map(Arc::new)
        .map_err(|why| format!("the terrain rule graph {path}: {why}"));
    files().insert(file, loaded.clone());
    loaded
}

/// The file at the absolute `path` was written: a graph kept from it is read
/// again. Returns whether there was one.
pub fn file_changed(path: &Path) -> bool {
    let is_graph = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(EXTENSION));
    if !is_graph {
        return false;
    }
    // Case and separators of the path that was written may differ from the
    // one a terrain was built with: read every graph again.
    files().clear();
    REVISION.fetch_add(1, Ordering::Release);
    true
}

/// Changes when a graph's file does: terrains then ask for their worlds again.
pub fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}

/// Put the rules of the graph a terrain's settings name (`rule_graph`) in
/// their place. Settings that name none are as they were.
pub(crate) fn apply(settings: String) -> Result<String, String> {
    // Most settings name none: no parse for those.
    if !settings.contains("\"rule_graph\"") {
        return Ok(settings);
    }
    let mut value: serde_json::Value =
        serde_json::from_str(&settings).map_err(|e| e.to_string())?;
    let Some(object) = value.as_object_mut() else {
        return Ok(settings);
    };
    let Some(path) = object.remove("rule_graph") else {
        return Ok(settings);
    };
    let path = path.as_str().unwrap_or_default().to_owned();
    if !path.is_empty() {
        let compiled = compiled(&path)?;
        let to_json =
            |value| serde_json::to_value(value).map_err(|e: serde_json::Error| e.to_string());
        object.insert("materials".into(), "Rules".into());
        object.insert(
            "rules".into(),
            serde_json::to_value(&compiled.rules).map_err(|e| e.to_string())?,
        );
        if let Some(rock) = compiled.rock {
            object.insert("rock".into(), to_json(rock)?);
        }
    }
    Ok(value.to_string())
}

#[cfg(test)]
mod tests;
