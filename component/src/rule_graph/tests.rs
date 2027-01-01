use super::*;
use crate::VoxelTerrainStack;
use helio_voxel_world::layers::TerrainLayers;

fn node(kind: NodeKind) -> Node {
    Node { at: [0.0; 2], kind }
}

fn material(name: &str) -> NodeKind {
    NodeKind::Material {
        material: name.parse().unwrap(),
    }
}

fn paint(condition: Option<&str>, then: &str, otherwise: Option<&str>) -> NodeKind {
    NodeKind::Paint {
        condition: condition.map(Into::into),
        then: Some(then.into()),
        otherwise: otherwise.map(Into::into),
    }
}

fn graph(output: &str, nodes: Vec<(&str, NodeKind)>) -> TerrainRuleGraph {
    TerrainRuleGraph {
        version: VERSION,
        output: Output {
            from: Some(output.into()),
            at: [0.0; 2],
        },
        nodes: nodes
            .into_iter()
            .map(|(id, kind)| (id.to_owned(), node(kind)))
            .collect(),
    }
}

/// The names of the compiled rules' materials, then of the rock.
fn materials(compiled: &Compiled) -> (Vec<String>, Option<String>) {
    (
        compiled
            .rules
            .iter()
            .map(|r| r.material.to_string())
            .collect(),
        compiled.rock.map(|rock| rock.to_string()),
    )
}

#[test]
fn grass_on_flat_ground_rock_on_slopes() {
    let graph = graph(
        "paint",
        vec![
            (
                "flat",
                NodeKind::Slope {
                    min: 0.0,
                    max: 45.0,
                },
            ),
            ("grass", material("Grass")),
            ("rock", material("Stone")),
            ("paint", paint(Some("flat"), "grass", Some("rock"))),
        ],
    );
    let compiled = graph.compile().unwrap();
    assert_eq!(
        materials(&compiled),
        (vec!["Grass".into()], Some("Stone".into()))
    );
    assert!((compiled.rules[0].max_slope - 1.0).abs() < 1.0e-9);
}

#[test]
fn a_condition_narrows_everything_painted_under_it() {
    // In the cold: snow on flat ground, else ice. Elsewhere grass.
    let graph = graph(
        "biome",
        vec![
            (
                "cold",
                NodeKind::Temperature {
                    min: -100.0,
                    max: 0.0,
                },
            ),
            (
                "flat",
                NodeKind::Slope {
                    min: 0.0,
                    max: 30.0,
                },
            ),
            ("snow", material("Snow")),
            ("ice", material("Ice")),
            ("grass", material("Grass")),
            ("tundra", paint(Some("flat"), "snow", Some("ice"))),
            ("biome", paint(Some("cold"), "tundra", Some("grass"))),
        ],
    );
    let compiled = graph.compile().unwrap();
    assert_eq!(
        materials(&compiled),
        (vec!["Snow".into(), "Ice".into()], Some("Grass".into()))
    );
    for rule in &compiled.rules {
        assert_eq!(rule.max_temperature_c, 0.0);
    }
}

#[test]
fn any_makes_a_rule_each_and_all_meets_ranges() {
    let graph = graph(
        "paint",
        vec![
            (
                "high",
                NodeKind::Height {
                    min: 100.0,
                    max: 900.0,
                },
            ),
            (
                "low",
                NodeKind::Height {
                    min: -50.0,
                    max: 5.0,
                },
            ),
            (
                "either",
                NodeKind::Any {
                    of: vec!["high".into(), "low".into()],
                },
            ),
            (
                "some",
                NodeKind::Height {
                    min: 0.0,
                    max: 200.0,
                },
            ),
            (
                "held",
                NodeKind::All {
                    of: vec!["either".into(), "some".into()],
                },
            ),
            ("sand", material("Sand")),
            ("paint", paint(Some("held"), "sand", None)),
        ],
    );
    let compiled = graph.compile().unwrap();
    let heights: Vec<_> = compiled
        .rules
        .iter()
        .map(|r| (r.min_height_m, r.max_height_m))
        .collect();
    assert_eq!(heights, [(100.0, 200.0), (0.0, 5.0)]);
    assert_eq!(compiled.rock, None);
}

#[test]
fn problems_name_the_node() {
    let problem = |graph: TerrainRuleGraph| graph.compile().unwrap_err();
    let at = |node: &str, why| Problem {
        node: Some(node.into()),
        why,
    };
    assert_eq!(
        problem(TerrainRuleGraph::default()).why,
        Why::NothingConnected
    );
    assert_eq!(
        problem(graph("p", vec![("p", paint(None, "p", None))])),
        at("p", Why::Circle)
    );
    let patches = |size_km| NodeKind::Patches {
        size_km,
        share: 0.5,
    };
    let two = graph(
        "p",
        vec![
            ("a", patches(1.0)),
            ("b", patches(2.0)),
            (
                "both",
                NodeKind::All {
                    of: vec!["a".into(), "b".into()],
                },
            ),
            ("m", material("Sand")),
            ("p", paint(Some("both"), "m", None)),
        ],
    );
    assert_eq!(problem(two), at("both", Why::TwoOfAKind));
    let backwards = graph(
        "p",
        vec![
            ("a", NodeKind::Height { min: 2.0, max: 1.0 }),
            ("m", material("Sand")),
            ("p", paint(Some("a"), "m", None)),
        ],
    );
    assert_eq!(problem(backwards), at("a", Why::BadValue));
    let crossed = graph(
        "p",
        vec![("m", material("Sand")), ("p", paint(Some("m"), "m", None))],
    );
    assert_eq!(problem(crossed), at("p", Why::WrongKind));

    // One rule past what a terrain holds.
    let mut many = graph("p0", vec![("stone", material("Stone"))]);
    for i in 0..=RULES {
        let height = format!("h{i}");
        let min = i as f64 * 10.0;
        many.nodes.insert(
            height.clone(),
            node(NodeKind::Height {
                min,
                max: min + 5.0,
            }),
        );
        many.nodes.insert("sand".into(), node(material("Sand")));
        let next = if i == RULES {
            "stone".to_owned()
        } else {
            format!("p{}", i + 1)
        };
        many.nodes.insert(
            format!("p{i}"),
            node(paint(Some(&height), "sand", Some(&next))),
        );
    }
    assert_eq!(many.compile().unwrap_err().why, Why::TooManyRules);
}

/// The graph a new file starts as compiles to rules the generator takes, and
/// survives its file.
#[test]
fn the_starter_graph_is_a_terrain_the_generator_takes() {
    let starter = TerrainRuleGraph::starter();
    assert_eq!(
        TerrainRuleGraph::parse(&starter.to_text()).unwrap(),
        starter
    );
    let compiled = starter.compile().unwrap();
    assert_eq!(
        materials(&compiled),
        (
            vec!["Snow".into(), "Grass".into(), "Dirt".into()],
            Some("Stone".into())
        )
    );
    let mut stack = serde_json::to_value(VoxelTerrainStack::earth()).unwrap();
    stack["materials"] = "Rules".into();
    stack["rules"] = serde_json::to_value(&compiled.rules).unwrap();
    let layers: TerrainLayers = serde_json::from_value(stack).unwrap();
    layers.validate().unwrap();
}

#[test]
fn settings_that_name_no_graph_are_as_they_were() {
    let plain = serde_json::to_value(VoxelTerrainStack::earth())
        .unwrap()
        .to_string();
    let applied = apply(plain.clone()).unwrap();
    let parse = |text: &str| serde_json::from_str::<TerrainLayers>(text).unwrap();
    assert_eq!(parse(&applied), parse(&plain));
}

/// A new graph opens with every node in view: cards are up to 260 wide and
/// 100 high, and none lies on another.
#[test]
fn the_starter_graph_has_room_for_every_node() {
    let graph = TerrainRuleGraph::starter();
    let places: Vec<[f32; 2]> = graph
        .nodes
        .values()
        .map(|node| node.at)
        .chain([graph.output.at])
        .collect();
    for (n, a) in places.iter().enumerate() {
        for b in &places[n + 1..] {
            let apart = (a[0] - b[0]).abs() >= 260.0 || (a[1] - b[1]).abs() >= 100.0;
            assert!(apart, "{a:?} and {b:?}");
        }
    }
}

#[test]
fn a_chain_of_any_length_is_refused_not_followed() {
    let names: Vec<String> = (0..100_000).map(|n| format!("n{n}")).collect();
    let mut nodes: Vec<(&str, NodeKind)> = names
        .windows(2)
        .map(|pair| {
            let of = vec![pair[1].as_str().into()];
            (pair[0].as_str(), NodeKind::All { of })
        })
        .collect();
    let slope = NodeKind::Slope {
        min: 0.0,
        max: 45.0,
    };
    nodes.push((names[99_999].as_str(), slope));
    nodes.push(("rock", material("Stone")));
    nodes.push(("paint", paint(Some("n0"), "rock", None)));
    let refused = graph("paint", nodes).compile().map(|_| ());
    assert_eq!(refused.unwrap_err().why, Why::TooManyRules);
}

#[test]
fn damaged_copies_of_a_terrain_rule_graph_never_crash_the_reader() {
    let valid = TerrainRuleGraph::starter().to_text().into_bytes();
    let mut damaged = pulsar_fuzz::json(&valid);
    damaged.extend(pulsar_fuzz::bytes(&valid, 200));
    pulsar_fuzz::survives(&damaged, |file| {
        if let Ok(graph) = TerrainRuleGraph::parse(&String::from_utf8_lossy(file)) {
            let _ = graph.to_text();
        }
    });
}
