// A unit's placement: a point of its local frame (x forward, y up, z to
// the side; in body radii) in the world.
vec3 place(Unit unit, vec3 local) {
    return unit.pos + rotate(unit.rot, local) * unit.size;
}
