//! A terrain rule graph on the shared graph canvas.
//!
//! [`show`] makes the canvas' graph from the file's, and [`read`] takes back
//! what became of it, whatever was done: dragging, wiring, deleting, pasting.
//! The canvas holds no fact of its own. Values go from the left to the right
//! and end in the output.

use std::collections::BTreeSet;

use graphy::{
    Compatibility, Connection, ConnectionType, DataType, GraphDescription, NodeInstance,
    PinInstance, PinRef, Position, TypeResolver,
};
use graphy_gpui::canvas::GpuiProfile;
use graphy_gpui::profile::default_can_connect;
use graphy_gpui::{CatalogEntry, DragMatch, GraphProfile};
use graphy_render::geom::{Color, rgba};
use graphy_render::presenter::{NodePresentation, PinStyle, Presenter};
use graphy_render::{PinShape, PinSide};
use rust_i18n::t;
use serde_json::{Value as Json, json};
use voxel_component::rule_graph::{Node, NodeKind, TerrainRuleGraph, There};

pub const OUTPUT: &str = "output";
const OUT: &str = "out";
/// The pin that takes one more condition.
const MORE: &str = "more";
const GROUND: &str = "ground";
const CONDITION: &str = "condition";
const THEN: &str = "then";
const OTHERWISE: &str = "otherwise";

/// What can be added, in the order the picker lists them.
pub const DEFINITIONS: [&str; 14] = [
    "material",
    "paint",
    "slope",
    "height",
    "depth",
    "all",
    "any",
    "moisture",
    "temperature",
    "erosion",
    "river_beds",
    "dunes",
    "patches",
    "strata",
];

/// A new node of `definition`, with settings that change something.
pub fn made(definition: &str) -> Option<NodeKind> {
    use NodeKind::*;
    Some(match definition {
        "material" => Material {
            material: Default::default(),
        },
        "paint" => Paint {
            condition: None,
            then: None,
            otherwise: None,
        },
        "slope" => Slope {
            min: 0.0,
            max: 35.0,
        },
        "height" => Height {
            min: 1_000.0,
            max: 100_000.0,
        },
        "depth" => Depth { min: 0.0, max: 0.5 },
        "all" => All { of: Vec::new() },
        "any" => Any { of: Vec::new() },
        "moisture" => Moisture { min: 0.5, max: 1.0 },
        "temperature" => Temperature {
            min: -1_000.0,
            max: 0.0,
        },
        "erosion" => Erosion {
            min: -1.0,
            max: -0.3,
        },
        "river_beds" => RiverBeds { there: There::Only },
        "dunes" => Dunes { there: There::Only },
        "patches" => Patches {
            size_km: 0.1,
            share: 0.3,
        },
        "strata" => Strata {
            thickness_m: 2.0,
            odd: false,
        },
        "specks" => Specks { share: 0.1 },
        _ => return None,
    })
}

pub fn definition(kind: &NodeKind) -> &'static str {
    use NodeKind::*;
    match kind {
        Material { .. } => "material",
        Paint { .. } => "paint",
        Slope { .. } => "slope",
        Height { .. } => "height",
        Depth { .. } => "depth",
        All { .. } => "all",
        Any { .. } => "any",
        Moisture { .. } => "moisture",
        Temperature { .. } => "temperature",
        Erosion { .. } => "erosion",
        RiverBeds { .. } => "river_beds",
        Dunes { .. } => "dunes",
        Patches { .. } => "patches",
        Strata { .. } => "strata",
        Specks { .. } => "specks",
    }
}

pub fn title(definition: &str) -> String {
    let key = format!("RuleGraph.Node.{definition}");
    t!(key.as_str()).into_owned()
}

fn about(definition: &str) -> String {
    let key = format!("RuleGraph.About.{definition}");
    t!(key.as_str()).into_owned()
}

/// What a node says under its title.
fn summary(kind: &NodeKind) -> String {
    use NodeKind::*;
    let range = |min: f64, max: f64, unit: &str| format!("{min} – {max}{unit}");
    let there = |there: There| {
        let key = match there {
            There::Only => "RuleGraph.Only",
            There::Never => "RuleGraph.Never",
        };
        t!(key).into_owned()
    };
    match kind {
        Material { material } => material.to_string(),
        Paint { .. } | All { .. } | Any { .. } => String::new(),
        Slope { min, max } => range(*min, *max, "°"),
        Height { min, max } => range(*min, *max, " m"),
        Depth { min, max } => range(*min, *max, " m"),
        Moisture { min, max } => range(*min, *max, ""),
        Temperature { min, max } => range(*min, *max, " °C"),
        Erosion { min, max } => range(*min, *max, ""),
        RiverBeds { there: t } | Dunes { there: t } => there(*t),
        Patches { size_km, share } => format!("{size_km} km, {:.0}%", share * 100.0),
        Strata { thickness_m, .. } => format!("{thickness_m} m"),
        Specks { share } => format!("{:.0}%", share * 100.0),
    }
}

fn wire(from: &str, to: &str, pin: impl Into<String>) -> Connection {
    Connection::new(from, OUT, to, pin.into(), ConnectionType::Data)
}

fn value_of(kind: &NodeKind) -> &'static str {
    if kind.is_ground() { GROUND } else { CONDITION }
}

fn node(id: &str, node: &Node, bad: &BTreeSet<String>) -> NodeInstance {
    let at = Position::new(f64::from(node.at[0]), f64::from(node.at[1]));
    let definition = definition(&node.kind);
    let mut shown = NodeInstance::new(id, definition, at);
    match &node.kind {
        NodeKind::Paint { .. } => {
            shown.add_input_pin(CONDITION, DataType::typed(CONDITION));
            shown.add_input_pin(THEN, DataType::typed(GROUND));
            shown.add_input_pin(OTHERWISE, DataType::typed(GROUND));
        }
        NodeKind::All { of } | NodeKind::Any { of } => {
            for at in 0..of.len() {
                shown.add_input_pin(format!("in{at}"), DataType::typed(CONDITION));
            }
            shown.add_input_pin(MORE, DataType::typed(CONDITION));
        }
        _ => {}
    }
    shown.add_output_pin(OUT, DataType::typed(value_of(&node.kind)));
    let mut say = |key: &str, value: Json| drop(shown.properties.insert(key.into(), value));
    say("node", serde_json::to_value(node).unwrap_or_default());
    say("title", json!(title(definition)));
    say("about", json!(summary(&node.kind)));
    say("bad", json!(bad.contains(id)));
    shown
}

/// The canvas' graph of `graph`, marking the nodes in `bad`.
pub fn show(graph: &TerrainRuleGraph, bad: &BTreeSet<String>) -> GraphDescription {
    let mut shown = GraphDescription::new("terrain-rules");
    let at = graph.output.at.map(f64::from);
    let mut output = NodeInstance::new(OUTPUT, OUTPUT, Position::new(at[0], at[1]));
    output.add_input_pin(GROUND, DataType::typed(GROUND));
    let mut say = |key: &str, value: Json| drop(output.properties.insert(key.into(), value));
    say("title", json!(title(OUTPUT)));
    say("bad", json!(bad.contains(OUTPUT)));
    shown.nodes.insert(OUTPUT.into(), output);
    let is_there = |from: &&str| graph.nodes.contains_key(*from);
    if let Some(from) = graph.output.from.as_deref().filter(is_there) {
        shown.connections.push(wire(from, OUTPUT, GROUND));
    }
    for (id, held) in &graph.nodes {
        shown.nodes.insert(id.clone(), node(id, held, bad));
        match &held.kind {
            NodeKind::Paint {
                condition,
                then,
                otherwise,
            } => {
                for (from, pin) in [(condition, CONDITION), (then, THEN), (otherwise, OTHERWISE)] {
                    if let Some(from) = from.as_deref().filter(is_there) {
                        shown.connections.push(wire(from, id, pin));
                    }
                }
            }
            NodeKind::All { of } | NodeKind::Any { of } => {
                for (at, from) in of.iter().enumerate() {
                    if is_there(&from.as_str()) {
                        shown.connections.push(wire(from, id, format!("in{at}")));
                    }
                }
            }
            _ => {}
        }
    }
    shown
}

/// Make `graph` what the canvas holds now.
pub fn read(shown: &GraphDescription, graph: &mut TerrainRuleGraph) {
    let at = |node: &NodeInstance| [node.position.x as f32, node.position.y as f32];
    graph.nodes.clear();
    for (id, node) in &shown.nodes {
        let held = node.properties.get("node").cloned();
        let held = held.and_then(|held| serde_json::from_value::<Node>(held).ok());
        if let Some(mut held) = held {
            held.at = at(node);
            match &mut held.kind {
                NodeKind::Paint {
                    condition,
                    then,
                    otherwise,
                } => (*condition, *then, *otherwise) = (None, None, None),
                NodeKind::All { of } | NodeKind::Any { of } => of.clear(),
                _ => {}
            }
            graph.nodes.insert(id.clone(), held);
        }
    }
    if let Some(output) = shown.nodes.get(OUTPUT) {
        graph.output.at = at(output);
    }
    graph.output.from = None;
    // Wires that go through a bend of the canvas' own come from what is
    // behind it.
    let source = |wire: &Connection| {
        let mut from = wire.source_node.clone();
        for _ in 0..shown.nodes.len() {
            if graph.nodes.contains_key(&from) {
                return Some(from);
            }
            let behind = shown.connections.iter().find(|w| w.target_node == from)?;
            from = behind.source_node.clone();
        }
        None
    };
    let mut wires: Vec<_> = shown
        .connections
        .iter()
        .filter_map(|wire| {
            Some((
                source(wire)?,
                wire.target_node.as_str(),
                wire.target_pin.as_str(),
            ))
        })
        .collect();
    // Conditions of All and Any keep their order, one more goes last.
    let order = |pin: &str| {
        let at = pin
            .strip_prefix("in")
            .and_then(|at| at.parse::<usize>().ok());
        at.unwrap_or(usize::MAX)
    };
    wires.sort_by_key(|(_, to, pin)| (*to, order(pin)));
    for (from, to, pin) in wires {
        if to == OUTPUT {
            graph.output.from = Some(from);
            continue;
        }
        let Some(node) = graph.nodes.get_mut(to) else {
            continue;
        };
        match &mut node.kind {
            NodeKind::Paint {
                condition,
                then,
                otherwise,
            } => match pin {
                CONDITION => *condition = Some(from),
                THEN => *then = Some(from),
                OTHERWISE => *otherwise = Some(from),
                _ => {}
            },
            NodeKind::All { of } | NodeKind::Any { of } if !of.contains(&from) => of.push(from),
            _ => {}
        }
    }
}

/// An id no node has yet.
pub fn free_id(graph: &TerrainRuleGraph, definition: &str) -> String {
    (1..)
        .map(|n| format!("{definition}_{n}"))
        .find(|id| !graph.nodes.contains_key(id))
        .unwrap_or_default()
}

/// Add a node at `at`, wired to the pin a wire was drawn from: an output
/// feeds the new node, an input is fed by it. Returns its id.
pub fn add(
    graph: &mut TerrainRuleGraph,
    definition: &str,
    at: [f32; 2],
    wired: Option<(&str, &str)>,
) -> Option<String> {
    let mut kind = made(definition)?;
    let id = free_id(graph, definition);
    // Drawn from an output: the new node takes it.
    if let Some((from, OUT)) = wired
        && let Some(source) = graph.nodes.get(from)
    {
        let ground = source.kind.is_ground();
        match &mut kind {
            NodeKind::Paint {
                condition, then, ..
            } => {
                let pin = if ground { then } else { condition };
                *pin = Some(from.to_owned());
            }
            NodeKind::All { of } | NodeKind::Any { of } if !ground => of.push(from.to_owned()),
            _ => {}
        }
    }
    let ground = kind.is_ground();
    graph.nodes.insert(id.clone(), Node { at, kind });
    // Drawn from an input: the new node feeds it, if it gives the right kind.
    match wired {
        Some((OUTPUT, _)) if ground => graph.output.from = Some(id.clone()),
        Some((to, pin)) if pin != OUT => {
            if let Some(node) = graph.nodes.get_mut(to) {
                match &mut node.kind {
                    NodeKind::Paint {
                        condition,
                        then,
                        otherwise,
                    } => match pin {
                        CONDITION if !ground => *condition = Some(id.clone()),
                        THEN if ground => *then = Some(id.clone()),
                        OTHERWISE if ground => *otherwise = Some(id.clone()),
                        _ => {}
                    },
                    NodeKind::All { of } | NodeKind::Any { of } if !ground => of.push(id.clone()),
                    _ => {}
                }
            }
        }
        _ => {}
    }
    Some(id)
}

fn accent(definition: &str) -> Color {
    match made(definition) {
        Some(kind) if kind.is_ground() => rgba(0x6F, 0xA8, 0x6F, 1.0),
        Some(NodeKind::All { .. } | NodeKind::Any { .. }) => rgba(0xC0, 0x84, 0xFC, 1.0),
        Some(_) => rgba(0x3A, 0xA7, 0xD9, 1.0),
        None => rgba(0x8B, 0x8B, 0x8B, 1.0),
    }
}

/// Everything that can be added.
pub fn catalog() -> Vec<CatalogEntry> {
    let entry = |definition: &&str| {
        let kind = made(definition)?;
        let inputs = match &kind {
            NodeKind::Paint { .. } => vec![CONDITION, GROUND, GROUND],
            NodeKind::All { .. } | NodeKind::Any { .. } => vec![CONDITION],
            _ => Vec::new(),
        };
        let group = if kind.is_ground() {
            t!("RuleGraph.Group.Ground")
        } else {
            t!("RuleGraph.Group.Condition")
        };
        Some(CatalogEntry {
            definition: (*definition).to_owned(),
            title: title(definition),
            category: group.into_owned(),
            description: about(definition),
            color: Some(accent(definition)),
            inputs: Some(inputs.into_iter().map(DataType::typed).collect()),
            ..CatalogEntry::default()
        })
    };
    DEFINITIONS
        .iter()
        .chain(&["specks"])
        .filter_map(entry)
        .collect()
}

/// Ground goes into ground, conditions into conditions.
struct Resolver;

impl TypeResolver for Resolver {
    fn compatibility(&self, from: &DataType, to: &DataType) -> Compatibility {
        if from == to {
            Compatibility::Exact
        } else {
            Compatibility::Incompatible(t!("RuleGraph.WrongKind").into_owned())
        }
    }
}

struct Nodes;

fn text<'a>(node: &'a NodeInstance, key: &str) -> &'a str {
    let text = node.properties.get(key).and_then(Json::as_str);
    text.unwrap_or_default()
}

fn pin_name(pin: &str) -> String {
    match pin {
        CONDITION => t!("RuleGraph.Pin.Condition").into_owned(),
        THEN => t!("RuleGraph.Pin.Then").into_owned(),
        OTHERWISE => t!("RuleGraph.Pin.Otherwise").into_owned(),
        GROUND => t!("RuleGraph.Pin.Ground").into_owned(),
        MORE => "+".to_owned(),
        _ => String::new(),
    }
}

impl Presenter for Nodes {
    fn node(&self, node: &NodeInstance) -> NodePresentation {
        let bad = node
            .properties
            .get("bad")
            .and_then(Json::as_bool)
            .unwrap_or_default();
        let accent = if bad {
            rgba(0xEF, 0x44, 0x44, 1.0)
        } else {
            accent(&node.node_type)
        };
        let mut card = NodePresentation::card(text(node, "title"), accent);
        card.subtitle = Some(text(node, "about").to_owned()).filter(|about| !about.is_empty());
        card.icon = bad.then_some('!');
        card.header_output = (!node.outputs.is_empty()).then_some(0);
        let chars = |text: &str| text.chars().count() as f32;
        let about = card.subtitle.as_deref().unwrap_or_default();
        card.min_width = (chars(&card.title) * 7.5 + chars(about) * 6.5 + 64.0).max(140.0);
        card
    }

    fn pin(&self, _: &NodeInstance, pin: &PinInstance, _: PinSide) -> PinStyle {
        let condition = *pin.data_type() == DataType::typed(CONDITION);
        PinStyle {
            shape: PinShape::Circle,
            ringed: false,
            color: if pin.id == MORE {
                rgba(0x71, 0x71, 0x7A, 1.0)
            } else if condition {
                rgba(0x3A, 0xA7, 0xD9, 1.0)
            } else {
                rgba(0x6F, 0xA8, 0x6F, 1.0)
            },
        }
    }

    fn pin_label(&self, _: &NodeInstance, pin: &PinInstance, side: PinSide) -> String {
        match side {
            PinSide::Output => String::new(),
            PinSide::Input => pin_name(&pin.id),
        }
    }

    fn pin_tooltip(&self, _: &NodeInstance, pin: &PinInstance, _: PinSide) -> Option<String> {
        (pin.id == MORE).then(|| t!("RuleGraph.Pin.More").into_owned())
    }
}

/// What the canvas asks about rule graphs.
pub struct RuleProfile {
    pub catalog: Vec<CatalogEntry>,
}

impl GraphProfile for RuleProfile {
    fn id(&self) -> &str {
        "terrain-rules"
    }

    fn presenter(&self) -> &dyn Presenter {
        &Nodes
    }

    fn type_resolver(&self) -> &dyn TypeResolver {
        &Resolver
    }

    fn can_connect(
        &self,
        graph: &GraphDescription,
        from: &PinRef,
        to: &PinRef,
    ) -> Result<(), String> {
        default_can_connect(&Resolver, graph, from, to)?;
        let (mut seen, mut open) = (BTreeSet::new(), vec![from.node.as_str()]);
        while let Some(at) = open.pop() {
            if at == to.node {
                return Err(t!("RuleGraph.Circle").into_owned());
            }
            if seen.insert(at) {
                let wires = graph.connections.iter().filter(|w| w.target_node == at);
                open.extend(wires.map(|wire| wire.source_node.as_str()));
            }
        }
        Ok(())
    }

    fn catalog(&self) -> Vec<CatalogEntry> {
        self.catalog.clone()
    }

    fn drag_match(&self, entry: &CatalogEntry, from: &DataType) -> Option<DragMatch> {
        let inputs = entry.inputs.as_deref().unwrap_or_default();
        let gives = made(&entry.definition).map(|kind| DataType::typed(value_of(&kind)));
        // Dragged from an output it goes into the node, from an input the
        // node goes into it.
        (inputs.contains(from) || gives.as_ref() == Some(from)).then_some(DragMatch::Exact)
    }

    fn is_deletable(&self, node: &NodeInstance) -> bool {
        node.id != OUTPUT
    }
}

impl GpuiProfile for RuleProfile {}

#[cfg(test)]
mod tests {
    use voxel_component::rule_graph::TerrainRuleGraph;

    use super::*;

    #[test]
    fn a_graph_survives_the_canvas() {
        let graph = TerrainRuleGraph::starter();
        let shown = show(&graph, &BTreeSet::new());
        let mut back = graph.clone();
        read(&shown, &mut back);
        assert_eq!(back, graph);

        // A node taken away leaves its pins empty.
        let mut less = shown;
        less.nodes.remove("flat");
        less.connections
            .retain(|w| w.source_node != "flat" && w.target_node != "flat");
        read(&less, &mut back);
        let NodeKind::All { of } = &back.nodes["turf"].kind else {
            panic!("{back:?}");
        };
        assert_eq!(of, &["top"]);
    }

    #[test]
    fn a_node_added_from_a_pin_is_wired_to_it() {
        let mut graph = TerrainRuleGraph::default();
        let paint = add(&mut graph, "paint", [0.0; 2], Some((OUTPUT, GROUND))).unwrap();
        assert_eq!(graph.output.from.as_ref(), Some(&paint));
        let slope = add(&mut graph, "slope", [0.0; 2], Some((&paint, CONDITION))).unwrap();
        let grass = add(&mut graph, "material", [0.0; 2], Some((&paint, THEN))).unwrap();
        let NodeKind::Paint {
            condition, then, ..
        } = &graph.nodes[&paint].kind
        else {
            panic!("{graph:?}");
        };
        assert_eq!(
            (condition.as_ref(), then.as_ref()),
            (Some(&slope), Some(&grass))
        );
        // From an output: the new node takes it.
        let any = add(&mut graph, "any", [0.0; 2], Some((&slope, OUT))).unwrap();
        assert_eq!(graph.nodes[&any].kind.inputs(), [slope.as_str()]);
        assert!(graph.compile().is_ok());
    }

    #[test]
    fn ground_and_conditions_do_not_mix_and_no_circles() {
        let profile = RuleProfile { catalog: catalog() };
        let shown = show(&TerrainRuleGraph::starter(), &BTreeSet::new());
        let can = |from: &str, to: &str, pin: &str| {
            profile
                .can_connect(&shown, &PinRef::new(from, OUT), &PinRef::new(to, pin))
                .is_ok()
        };
        assert!(can("grass", "paint_soil", THEN));
        assert!(!can("flat", "paint_soil", THEN), "a condition is no ground");
        assert!(!can("paint_snow", "paint_soil", OTHERWISE), "a circle");
    }
}
