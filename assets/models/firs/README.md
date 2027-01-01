# The standard firs

The sources of the engine's package `packages/standard` (`ae-standard`): three fir trees of 0 A.D., as the Recoil engine has them
(CC BY-SA 3.0; `packages/standard/LICENSE.md` has the authors and what was changed). `ae-tool map-import` made these glTF files
from Recoil's `.s3o` models and textures on 2027-01-01, in the way it makes a map's own trees (`docs/recoil-maps.md` § Trees):

```sh
for t in a b c; do
  ae-tool model convert --levels assets/models/firs/standard_fir_tree_$t.glb \
      packages/standard/models/props/standard_fir_tree_$t.aemodel
done
```

The glTF files have the plants' colours as the importer fitted them that day. To make them anew, put Recoil's `objects3d/fir_tree_{smallest,small,large}.s3o` and
`unittextures/tree_fir_tall_5_*.dds` (from its `base/springcontent.sdz`) into an unpacked map that places features of those names, and run
`ae-tool map-import --gltf DIR` on it.

The conversion above reproduces the committed `.aemodel` files byte for byte (`cargo test -p ae_gltf --test content -- --ignored`).
