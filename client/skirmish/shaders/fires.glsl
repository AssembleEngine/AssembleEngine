// A fire (src/fx.rs `Fire`) where fires_place.comp put it. Its gas is left
// behind as the armour moves: it burns from its foot by `bend` to its tip.
struct PlacedFire {
    vec4 foot;   // the world; w: how long it is, metres
    vec4 up;     // from the foot to the tip; w: 1 under water
    vec4 bend;   // how far off that line its middle is; w: the unit's size
    vec4 out_;   // off the armour, turning with the joint
    vec4 along;  // across that
};
// How far its box reaches below its foot and beside it, in half widths.
const float FIRE_BELOW = 1.0;
const float FIRE_WIDE = 1.6;
// Its look (src/effects.rs `FireLook`).
const uint FIRE_FLAMES = 0u, FIRE_FLESH = 1u;
// How far down blood runs from a wound, in the wound's sizes.
const float FIRE_RUNS = 2.4;
