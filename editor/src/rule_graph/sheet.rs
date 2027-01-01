//! The settings of one node, as the form beside the canvas shows them: the
//! shared property editors do the editing.

use engine_class_derive::engine_class;
use voxel_component::rule_graph::{NodeKind, There};
use voxel_component::{VoxelMaterialRef, VoxelPresence};

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[derive(PartialEq)]
pub struct NodeSheet {
    #[property]
    pub material: VoxelMaterialRef,
    #[property(min = -1000000.0, max = 1000000.0, step = 1.0)]
    pub min: f64,
    #[property(min = -1000000.0, max = 1000000.0, step = 1.0)]
    pub max: f64,
    #[property(min = 0.001, max = 10000.0, step = 0.01, label = "Patch size (km)")]
    pub size_km: f64,
    /// Of the ground covered, 0 to 1.
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub share: f64,
    #[property(min = 0.1, max = 10000.0, step = 0.1, label = "Band (m)")]
    pub thickness_m: f64,
    #[property(label = "Odd bands")]
    pub odd: bool,
    /// "Any" is "Only" here.
    #[property(label = "Where")]
    pub there: VoxelPresence,
}

impl Default for NodeSheet {
    fn default() -> Self {
        Self {
            material: VoxelMaterialRef::default(),
            min: 0.0,
            max: 0.0,
            size_km: 0.1,
            share: 0.5,
            thickness_m: 2.0,
            odd: false,
            there: VoxelPresence::Only,
        }
    }
}

impl NodeSheet {
    pub fn of(kind: &NodeKind) -> Self {
        let mut sheet = Self::default();
        match kind {
            NodeKind::Material { material } => sheet.material = *material,
            NodeKind::Slope { min, max }
            | NodeKind::Height { min, max }
            | NodeKind::Depth { min, max }
            | NodeKind::Moisture { min, max }
            | NodeKind::Temperature { min, max }
            | NodeKind::Erosion { min, max } => (sheet.min, sheet.max) = (*min, *max),
            NodeKind::RiverBeds { there } | NodeKind::Dunes { there } => {
                sheet.there = VoxelPresence::from(*there)
            }
            NodeKind::Patches { size_km, share } => {
                (sheet.size_km, sheet.share) = (*size_km, *share)
            }
            NodeKind::Strata { thickness_m, odd } => {
                (sheet.thickness_m, sheet.odd) = (*thickness_m, *odd)
            }
            NodeKind::Specks { share } => sheet.share = *share,
            NodeKind::Paint { .. } | NodeKind::All { .. } | NodeKind::Any { .. } => {}
        }
        sheet
    }

    /// Write the settings that `kind` has into it.
    pub fn apply(&self, kind: &mut NodeKind) {
        let there = if self.there == VoxelPresence::Never {
            There::Never
        } else {
            There::Only
        };
        match kind {
            NodeKind::Material { material } => *material = self.material,
            NodeKind::Slope { min, max }
            | NodeKind::Height { min, max }
            | NodeKind::Depth { min, max }
            | NodeKind::Moisture { min, max }
            | NodeKind::Temperature { min, max }
            | NodeKind::Erosion { min, max } => (*min, *max) = (self.min, self.max),
            NodeKind::RiverBeds { there: t } | NodeKind::Dunes { there: t } => *t = there,
            NodeKind::Patches { size_km, share } => (*size_km, *share) = (self.size_km, self.share),
            NodeKind::Strata { thickness_m, odd } => {
                (*thickness_m, *odd) = (self.thickness_m, self.odd)
            }
            NodeKind::Specks { share } => *share = self.share,
            NodeKind::Paint { .. } | NodeKind::All { .. } | NodeKind::Any { .. } => {}
        }
    }

    /// Whether the form of `kind` has the property.
    pub fn shows(kind: &NodeKind, property: &str) -> bool {
        match kind {
            NodeKind::Material { .. } => property == "material",
            NodeKind::Slope { .. }
            | NodeKind::Height { .. }
            | NodeKind::Depth { .. }
            | NodeKind::Moisture { .. }
            | NodeKind::Temperature { .. }
            | NodeKind::Erosion { .. } => property == "min" || property == "max",
            NodeKind::RiverBeds { .. } | NodeKind::Dunes { .. } => property == "there",
            NodeKind::Patches { .. } => property == "size_km" || property == "share",
            NodeKind::Strata { .. } => property == "thickness_m" || property == "odd",
            NodeKind::Specks { .. } => property == "share",
            NodeKind::Paint { .. } | NodeKind::All { .. } | NodeKind::Any { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_goes_into_the_sheet_and_back() {
        for definition in super::super::canvas::DEFINITIONS {
            let kind = super::super::canvas::made(definition).unwrap();
            let mut back = super::super::canvas::made(definition).unwrap();
            NodeSheet::of(&kind).apply(&mut back);
            assert_eq!(back, kind, "{definition}");
        }
    }
}
