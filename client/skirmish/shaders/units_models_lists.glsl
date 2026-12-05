// The instance count of model command k.
uint countWord(uint k) { return 4u + 5u * k + 1u; }

// The first of the class's commands at `level` in classCommands.
uint levelCommands(ModelClass mc, uint level) { return mc.cmd.x + level * mc.cmd.y; }

// Level k's error (k >= 1, fitted units) and level k's triangles.
float lodErrorAt(ModelClass mc, uint k) { return mc.lodError[(k - 1u) >> 2u][(k - 1u) & 3u]; }
uint lodTrianglesAt(ModelClass mc, uint k) { return mc.lodTriangles[k >> 2u][k & 3u]; }

// The level the camera draws a unit of class mc at, `pixels` pixels a
// fitted unit (its footprint radius on the screen): the coarsest whose
// error covers at most u.lod.x pixels (the errors grow with the level), or
// coarser while the level before has more triangles than the budget
// (u.lod.z triangles a pixel of the unit's box, (2 pixels)^2; 0: no
// budget). With u.lod.x 0 every unit draws at the full level.
uint pickLevel(ModelClass mc, float pixels) {
    if (u.lod.x <= 0.0) {
        return 0u;
    }
    float budget = u.lod.z * 4.0 * pixels * pixels;
    uint level = 0u;
    for (uint k = 1u; k < mc.levels.x; k++) {
        bool fits = lodErrorAt(mc, k) * pixels <= u.lod.x;
        bool over = u.lod.z > 0.0 && float(lodTrianglesAt(mc, k - 1u)) > budget;
        if (!(fits || over)) {
            break;
        }
        level = k;
    }
    return level;
}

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
