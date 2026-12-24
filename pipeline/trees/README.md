# Trees

`sh rebuild.sh <work_dir> <python>` rebuilds `public/models/trees.glb` and `public/textures/tree_impostor*`.
The Python needs numpy, pillow and scipy. It reuses the cards in `<work_dir>/cards`; delete them after a change to
`twigs.py`. `python review.py <work_dir>` writes `docs/review/trees/`. `python measure.py <work_dir>` compares the LODs.

## Integration

`view/tree-material.js` and `view/impostor.js` are the reference shaders (WebGL). Port them to TSL.

`trees.glb`
- 33 nodes `<variant>_lod0..2` (8 spruces, 2 snags, 1 maple), all at the origin, Y up, origin at the ground. One shared material, one draw call each.
- `COLOR_0` is data: r occlusion, g snow load, b wind phase, a wind weight. GLTFLoader turns it into a tint and the
  trunk (a = 0) disappears under the alpha test. Set `material.vertexColors = false` and read `geometry.attributes.color`.
- Maps: base colour (sRGB, needles and wood without snow), tangent normal, and the occlusion map with r = card
  occlusion, g = translucency, b = snow depth, which thins to the rim. three.js loads the last one as `material.aoMap`.
- Snow colour is a shader constant. `white = smoothstep(0, 0.3, depth - (1 - load))`, and 0 on a face seen from below.
  The game scales `load` per tree and takes some off the sun side.
- lod1 grows every branch of lod0 with one whole-bough card (`fan_a`, `fan_b`). lod2 casts shadows only.
- Set the anisotropy of the base colour map. GLTFLoader leaves it at 1, and boughs seen edge-on then blur into plates.
- In lod0, `build.py` puts the snow meshes first and then the crown from the outside in, so that the depth test rejects
  what lies behind.
- In lod0 the snow on spruces is a mesh: domed clumps with gaps (`Spruce.mound`). Find it by its texture region
  (`uv.x > 0.9375 && uv.y < 0.5`, the opaque snow column). There `COLOR_0.g` is 1 minus the height above the bough in
  metres, and `COLOR_0.a` is the distance from the rim (0 at the rim, 1 at the crest). `forest.ts` lowers the mesh by the
  height as the load drops, crumbles the rim with the snow normal map, and shrinks each clump into its crest at the lod0
  border. Do not dither it there: white over dark needles shows as grey patches. Discard its back faces.
- The snow meshes cast no shadow. The lod1 geometry casts the shadow of near trees, at a third of the cost of lod0.
- `Spruce.build(0, 1.0)` without `solid` still grows lod0 with pad cards. It is the ruler for lod1 and lod2, and the
  source of the impostors: `build.py` writes it to `<atlas>/bake/trees.glb`, and `bake.mjs` reads it there.
- The outline of a spruce comes from `rough` (uneven growth), `asym`, `gaps`, `taper`, `bow` (bent top), `cut` (broken
  top) and `stems` (extra tops). A lone long bough near the ground comes from the same noise; it is intended.
- In lod1, snow pads are separate cards raised over the needle cards (`0.5 < uv.x < 0.875 && 0.5 < uv.y < 0.75`). Discard
  them where the snow does not show. `atlas.py` gives them rounded normals and frayed rims from their outline.
- Do not flip the normal on back faces. The vertex normals already point out of the crown.
- Use a Standard material at roughness 0.65 for needles and 1 for snow. Limit `specularF90` to 0.05: with the default value, the bent
  normals reflect the sky at grazing angles and the near cards become grey plates.
- The atlas needles have the measured albedo of spruce, about (0.057, 0.062, 0.029) linear. `forest.ts` uses it as it is, with a small tint for each tree and each branch.
- A Lambert material ignores `scene.environmentNode`, so the trees get no sky light and go black.
- Alpha test 0.5. Foliage and pads keep their coverage in a normal mip chain (`atlas.py` prints it). The bare twigs (`uv.x > 0.5 && uv.y > 0.75`) need
  `alpha *= 1 + 0.09 * mipLevel`.

Impostors (`tree_impostors.json`)
- The atlas is 16 tiles of 200 pixels wide. Its height follows the variants, so read both sides from `atlas`.
- `views` holds the top-left pixel of 16 tiles: azimuths 0..315 at elevation 0, then at 35. Azimuth 0 looks toward -Z
  (camera on +Z). Azimuth 90 has the camera on +X.
- `size` is the quad in metres. Its middle is `centre` metres above the ground. `pivots` is the tree foot in tile UV
  (v down), one per elevation.
- Albedo is needles and wood with occlusion, without snow. Normal is object space; alpha is the snow cover at a load
  of 0.72 (`BAKED_LOAD`). The bake uses lod0 with pad cards. Scale it with the load of the tree, then mix the snow colour in.
- The quad needs the shadow of its own crown. `forest.ts` takes it from the baked normal and moves the shadow
  lookup toward the sun by the crown radius.
- Show one view at a time, with a short dithered change between two views. A wide blend averages the detail away.
- Albedo and normal need `premultiplyAlpha = false` and `flipY = false`.
- `foliage` is 1 where the backlight transmission term applies.

## In the game (`src/world/forest.ts`)

- `drift` gives each stand an age and each patch a share of dead trees, so that neighbours match and stands differ.
  `extra.z` holds the variant plus half the reach: tall trees keep lod0 and lod1 for longer (`reachOf`, and `shift` in
  `scatter.ts`; the two must agree).
- `foot` draws a snow well, a low rim and needle litter at each near trunk. It follows `terrain.surface`.
- `cast` draws the shadow of thinly spread trees from 75 m to 800 m, where the shadow maps are too coarse for them.
