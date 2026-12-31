//! Each `ae_abi::engine` id names the SDK type the host services and the
//! client look up by it: both are `name_id` of the type name, so a renamed
//! type or constant fails here instead of as a missing component at runtime.

use ae_abi::engine;
use ae_sdk::{Component, Event, aim, catalog, life, nav, rotation, script, shots, spatial};

fn component<T: Component>(id: u64) {
    assert_eq!(T::ID, id, "component {}", T::NAME);
    assert_eq!(ae_abi::name_id(T::NAME), id, "component {}", T::NAME);
}

fn event<T: Event>(id: u64) {
    assert_eq!(T::ID, id, "event {}", T::NAME);
    assert_eq!(ae_abi::name_id(T::NAME), id, "event {}", T::NAME);
}

#[test]
fn engine_ids_match_the_sdk_types() {
    component::<nav::Position>(engine::POSITION);
    component::<nav::Body>(engine::BODY);
    component::<nav::Ground>(engine::GROUND);
    component::<nav::NavAgent>(engine::NAV_AGENT);
    component::<nav::NavMode>(engine::NAV_MODE);
    component::<nav::Goal>(engine::GOAL);
    component::<nav::Team>(engine::TEAM);
    component::<nav::Sensor>(engine::SENSOR);
    event::<nav::MoveOrder>(engine::MOVE_ORDER);
    event::<nav::TerrainEdit>(engine::TERRAIN_EDIT);
    event::<nav::TerrainCrater>(engine::TERRAIN_CRATER);
    event::<nav::NavRepaired>(engine::NAV_REPAIRED);
    event::<nav::OrderPoint>(engine::ORDER_POINT);
    event::<nav::CostOverlay>(engine::COST_OVERLAY);
    event::<nav::MapStart>(engine::MAP_START);
    event::<nav::MapProp>(engine::MAP_PROP);
    component::<nav::Obstacle>(engine::OBSTACLE);
    event::<nav::Crushed>(engine::CRUSHED);
    event::<nav::Push>(engine::PUSH);
    event::<catalog::SpawnRequest>(engine::SPAWN_REQUEST);
    component::<catalog::Def>(engine::DEF);
    component::<script::Script>(engine::SCRIPT);
    component::<script::Callins>(engine::CALLINS);
    component::<aim::Orientation>(engine::ORIENTATION);
    component::<aim::Weapons>(engine::WEAPONS);
    component::<life::Dying>(engine::DYING);
    component::<rotation::RotationSnap>(engine::ROTATION_SNAP);
    component::<spatial::Volume>(engine::VOLUME);
    component::<spatial::Cover>(engine::COVER);
    component::<shots::Shot>(engine::SHOT);
    component::<shots::ShotMotion>(engine::SHOT_MOTION);
    event::<shots::ShotImpact>(engine::SHOT_IMPACT);
}
