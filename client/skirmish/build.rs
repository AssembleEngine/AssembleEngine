//! Compiles the module's shaders and their variants (the engine's list,
//! moved with them) with the SDK's helper.

fn main() {
    let mut s = ae_render_sdk::build::Shaders::new("shaders");
    s = s.variant("tonemap.frag", "tonemap_lights.frag", "LIGHT_STATS");
    s = s.variant("lights_cluster.comp", "lights_cluster_stats.comp", "LIGHT_STATS");
    s = s.variant("cbt_prepare.comp", "cbt_prepare_mirror.comp", "MIRROR");
    s = s.variant("cbt_update.comp", "cbt_update_mirror.comp", "MIRROR");
    s = s.variant("terrain.vert", "terrain_mirror.vert", "MIRROR");
    s = s.variant("terrain.frag", "terrain_mirror.frag", "MIRROR");
    s = s.variant("units_models_cull.comp", "units_models_cull_mirror.comp", "MIRROR");
    s = s.variant("units_models.vert", "units_models_mirror.vert", "MIRROR");
    s = s.variant("units_models_opaque.frag", "units_models_opaque_mirror.frag", "MIRROR");
    s = s.variant("units_models_masked.frag", "units_models_masked_mirror.frag", "MIRROR");
    s = s.variant("water.frag", "water_reflect.frag", "REFLECT");
    // The shading from the visibility buffer, in compute (RESOLVE's
    // `#pragma shader_stage(compute)`), and its classify pass.
    s = s.variant("terrain.frag", "terrain_resolve.comp", "RESOLVE");
    s = s.variant(
        "terrain.frag",
        "terrain_refract_owner_resolve.comp",
        "WATER_REFRACT_OWNER,RESOLVE",
    );
    // MSAA (`msaa=N`): the classify pass and the shading read the
    // multisampled visibility buffer and depth.
    s = s.variant("visibility_classify.comp", "visibility_classify_ms.comp", "MSAA");
    s = s.variant("terrain.frag", "terrain_resolve_ms.comp", "RESOLVE,MSAA");
    s = s.variant(
        "terrain.frag",
        "terrain_refract_owner_resolve_ms.comp",
        "WATER_REFRACT_OWNER,RESOLVE,MSAA",
    );
    s = s.variant("water.frag", "water_refract.frag", "REFRACT");
    s = s.variant("water.frag", "water_full.frag", "REFRACT,REFLECT");
    s = s.variant("water.vert", "water_mesh.vert", "WATER_MESH");
    s = s.variant("water_wall.vert", "water_wall_waves.vert", "WATER_MESH");
    s = s.variant("water_wall.frag", "water_wall_waves.frag", "WATER_MESH");
    s = s.variant("sun_mask.comp", "sun_mask_debug.comp", "SHADOW_DEBUG");
    s = s.variant("water_underwater.frag", "water_underwater_waves.frag", "WATER_MESH");
    s = s.variant("particles_sim.comp", "particles_sim_water.comp", "WATER_SPLIT");
    s = s.variant("particles_spawn.comp", "particles_spawn_water.comp", "WATER_SPLIT");
    s = s.variant("particles.vert", "particles_underwater.vert", "WATER_SPLIT");
    s = s.variant(
        "particles_packets.comp",
        "particles_packets_checker.comp",
        "CHECKERBOARD",
    );
    s = s.variant("particles_packets.comp", "particles_packets_quad.comp", "QUAD");
    s = s.variant(
        "particles_packets.comp",
        "particles_packets_quad_oit.comp",
        "QUAD,SPLIT",
    );
    s = s.variant(
        "particles_packets.comp",
        "particles_packets_dense.comp",
        "EFFECT_OIT,SPLIT",
    );
    s = s.variant(
        "particles_packets.comp",
        "particles_packets_light.comp",
        "EFFECT_OIT,SPLIT,SHORT_LISTS",
    );
    for effect in ["rays", "bolts", "rockets", "flares", "sparks", "sweep", "fires"] {
        s = s.variant(&format!("{effect}.frag"), &format!("{effect}_oit.frag"), "EFFECT_OIT");
    }
    s = s.variant("particles_packets.comp", "particles_packets_oit.comp", "EFFECT_OIT");
    s = s.variant(
        "particles_packets.comp",
        "particles_packets_checker_oit.comp",
        "CHECKERBOARD,EFFECT_OIT",
    );
    s = s.variant(
        "particles_packets_scene.frag",
        "particles_packets_scene_oit.frag",
        "EFFECT_OIT",
    );
    s = s.variant("water.frag", "water_mesh.frag", "WATER_MESH");
    s = s.variant("water.frag", "water_mesh_reflect.frag", "WATER_MESH,REFLECT");
    s = s.variant("water.frag", "water_mesh_refract.frag", "WATER_MESH,REFRACT");
    s = s.variant("water.frag", "water_mesh_full.frag", "WATER_MESH,REFRACT,REFLECT");
    s = s.variant("water_volume.frag", "water_volume_waves.frag", "WATER_MESH");
    s = s.variant("water.frag", "water_rich_refract.frag", "REFRACT,RICH");
    s = s.variant("water.frag", "water_rich_full.frag", "REFRACT,REFLECT,RICH");
    s = s.variant("water.frag", "water_mesh_rich_refract.frag", "WATER_MESH,REFRACT,RICH");
    s = s.variant(
        "water.frag",
        "water_mesh_rich_full.frag",
        "WATER_MESH,REFRACT,REFLECT,RICH",
    );
    // Each water surface again with its lights walked once a quad
    // (`water.lights.quad`), for devices with quad operations in fragments.
    for (name, defines) in [
        ("water", ""),
        ("water_reflect", "REFLECT,"),
        ("water_refract", "REFRACT,"),
        ("water_full", "REFRACT,REFLECT,"),
        ("water_rich_refract", "REFRACT,RICH,"),
        ("water_rich_full", "REFRACT,REFLECT,RICH,"),
        ("water_mesh", "WATER_MESH,"),
        ("water_mesh_reflect", "WATER_MESH,REFLECT,"),
        ("water_mesh_refract", "WATER_MESH,REFRACT,"),
        ("water_mesh_full", "WATER_MESH,REFRACT,REFLECT,"),
        ("water_mesh_rich_refract", "WATER_MESH,REFRACT,RICH,"),
        ("water_mesh_rich_full", "WATER_MESH,REFRACT,REFLECT,RICH,"),
    ] {
        s = s.variant(
            "water.frag",
            &format!("{name}_quad.frag"),
            &format!("{defines}LIGHTS_QUAD"),
        );
    }
    s = s.variant("cbt_prepare.comp", "cbt_prepare_water.comp", "WATER_MESH");
    s = s.variant("cbt_reduce.comp", "cbt_reduce_water.comp", "WATER_MESH");
    s = s.variant("cbt_update.comp", "water_lod_error.comp", "WATER_MESH");
    s = s.variant("units_models_cull.comp", "units_models_cull_sub.comp", "SUB");
    s = s.variant("units_lights.comp", "units_lights_sub.comp", "SUB");
    s = s.variant("units_models.vert", "units_models_wave.vert", "RIDE_WAVES");
    s = s.variant("units_models.vert", "units_models_wave_sub.vert", "RIDE_WAVES,SUB");
    s = s.variant("units_models.vert", "units_models_sub.vert", "SUB");
    s = s.variant("units_models_opaque.frag", "units_models_opaque_sub.frag", "SUB");
    s = s.variant("units_models_masked.frag", "units_models_masked_sub.frag", "SUB");
    s = s.variant("units_models_shadow.vert", "units_models_shadow_sub.vert", "SUB");
    s = s.variant(
        "units_models_shadow_masked.vert",
        "units_models_shadow_masked_sub.vert",
        "SUB",
    );
    s = s.variant(
        "units_models_shadow.vert",
        "units_models_shadow_wave.vert",
        "RIDE_WAVES",
    );
    s = s.variant(
        "units_models_shadow.vert",
        "units_models_shadow_wave_sub.vert",
        "RIDE_WAVES,SUB",
    );
    s = s.variant(
        "units_models_shadow_masked.vert",
        "units_models_shadow_masked_wave.vert",
        "RIDE_WAVES",
    );
    s = s.variant(
        "units_models_shadow_masked.vert",
        "units_models_shadow_masked_wave_sub.vert",
        "RIDE_WAVES,SUB",
    );
    s = s.variant(
        "units_models.vert",
        "units_models_mirror_wave.vert",
        "MIRROR,RIDE_WAVES",
    );
    // The depth prepass's vertex variants (position only, and what the
    // alpha mask reads): one per camera variant.
    s = s.variant("terrain.vert", "terrain_prepass.vert", "PREPASS");
    s = s.variant("prepass_terrain.frag", "prepass_wire.frag", "WIRE");
    for (name, defines) in [
        ("", ""),
        ("_wave", "RIDE_WAVES,"),
        ("_sub", "SUB,"),
        ("_wave_sub", "RIDE_WAVES,SUB,"),
    ] {
        // The models' (PULL: non-indexed, the triangle the surface), opaque
        // and masked.
        for (kind, more) in [
            ("prepass_pull", "PREPASS,PULL"),
            ("prepass_masked_pull", "PREPASS,PREPASS_MASKED,PULL"),
        ] {
            s = s.variant(
                "units_models.vert",
                &format!("units_models{name}_{kind}.vert"),
                &format!("{defines}{more}"),
            );
        }
        // The models' shading from the visibility buffer.
        s = s.variant(
            "units_models_opaque.frag",
            &format!("units_models{name}_resolve.comp"),
            &format!("{defines}RESOLVE"),
        );
        s = s.variant(
            "units_models_opaque.frag",
            &format!("units_models{name}_resolve_ms.comp"),
            &format!("{defines}RESOLVE,MSAA"),
        );
    }
    s.compile();
}
