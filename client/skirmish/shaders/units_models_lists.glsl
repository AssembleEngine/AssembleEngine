// The instance count of model command k.
uint countWord(uint k) { return 4u + 5u * k + 1u; }

// The first of the class's commands at `level` in classCommands.
uint levelCommands(ModelClass mc, uint level) { return mc.cmd.x + level * mc.cmd.y; }

// The level the camera draws a unit of class mc at, `pixels` pixels a
// fitted unit (its drawn size over its distance): the coarsest whose error
// covers at most u.lod.x pixels (the errors grow with the level).
uint pickLevel(ModelClass mc, float pixels) {
    uint level = 0u;
    for (uint k = 1u; k < mc.levels.x && mc.lodError[k - 1u] * pixels <= u.lod.x; k++) {
        level = k;
    }
    return level;
}

// The level of a unit the camera does not see: the coarsest (the full one
// with the levels off, u.lod.x 0).
uint unseenLevel(ModelClass mc) { return u.lod.x > 0.0 ? mc.levels.x - 1u : 0u; }

// Unit i into its class's region of list l (0: the camera's, k + 1:
// clipmap k's) at `level`, counted in each of that level's commands of
// that list.
void append(uint i, ModelClass mc, uint level, uint l) {
    uint shift = l * u.counts.w;
    uint at = levelCommands(mc, level);
    uint first = classCommands[at];
    uint slot = atomicAdd(cmdWords[countWord(first + shift)], 1u);
    for (uint k = 1u; k < mc.cmd.y; k++) {
        atomicAdd(cmdWords[countWord(classCommands[at + k] + shift)], 1u);
    }
    visible[draws[first].visibleBase + l * u.counts.y + slot] = i;
    queuePose(i);
}
