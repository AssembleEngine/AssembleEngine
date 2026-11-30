//! Skirmish's scene renderer (render contract version 5): the whole scene,
//! declared as one frame graph that ends at `display`. The engine gives it
//! the ground, the units' instance stream, the camera and the content it
//! loads; everything drawn is declared and recorded here.
//!
//! One file per feature, each an `add_*` function over the graph and the
//! callbacks of its passes.

use ae_render_sdk::scene::*;

struct Scene;

impl SceneModule for Scene {
    fn declare(env: &Env, g: &mut Graph<Self>, _previous: Option<Self>) -> Option<Self> {
        let display = g.image(DISPLAY_NAME, display_spec(env.width, env.height), Class::Transient);
        g.add_pass(Pass::raster("sky").color_clear(display, [0.0, 0.0, 0.0, 1.0]));
        Some(Scene)
    }
}

ae_render_sdk::scene_module!(Scene);
