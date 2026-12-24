# Village data contract

Inputs, all in world coordinates or on the world grid of docs/DESIGN.md:
- `.cache/build/buildings.json`: 510 real footprints `{id, footprint:[[x,z]...], delta, height}`. `delta` is the vertical
  offset that the terrain pipeline applied to this building.
- `.cache/build/height_1m.npy`: final snow surface, float32 [4096,4096], row = z + 2048, column = x + 2048, cell centres at +0.5.
- `.cache/geo/v_mns_05.npy`, `v_mnt_05.npy`: LiDAR surface and ground at 0.5 m, 3072 x 3072, x from -148 to 1388, z from
  -1938 (row 0) to -402. `.cache/geo/mns_1m.npy`, `mnt_1m.npy`: the same for the whole map at 1 m.
  True roof height = surface model + the building's `delta`.
- `public/data/world.json` `line`: the racing line `[x, z, ground y]`.

Outputs:
- `public/models/village_shell.glb`: static shells merged per 128 m cell, node name `cell_<ix>_<iz>` with
  ix = floor((x + 2048) / 128), iz = floor((z + 2048) / 128). Vertex positions are world coordinates minus the cell origin
  (node translation holds the origin). Primitives by material name: `wall`, `trim`, `roofsnow`, `roof`.
  TEXCOORD_0 is in metres (u along the wall, v up from the building's floor 0). COLOR_0: r = ambient occlusion,
  g = random value per building, b = cladding index / 8, a = distance to the nearest top edge / 4 m, clamped.
- `public/models/village_kit.glb`: facade modules, node names `<module>_lod0` and `<module>_lod1`, origin at the wall plane
  at floor level in the middle of the bay, facing +Z outward, metres. Material names from a small shared set.
- `public/data/village_kit.bin`: Float32 records [x, y, z, yaw, sx, sy, buildingId, seed], grouped by module.
- `public/data/village_panes.bin`: Float32 records [x, y, z, yaw, width, height, buildingId, kind]. One record for each glass
  pane, centre of the glass, yaw of the outward normal (yaw 0 looks to +Z). The game draws all glass itself with an interior
  shader and lights each pane separately. This is the most important output: these are the windows that the player wakes.
- `public/data/village_roofs.bin`: Uint16 raster at 0.5 m over x in [0, 1100), z in [-1260, -440) (row 0 at z = -1260,
  2200 columns, 1640 rows), value = round((y - 1050) / 0.025), 0 where there is no roof. It must match the visible
  top of the roof snow, because the player skis on it.
- `public/data/village.json`: `{modules:{name:{offset,count}}, buildings:[{id, style, floors, base, top, footprint, name?}], panes}`.
- `public/textures/clad_<name>_{albedo,normal}.webp`: tileable, 1024, 3 m per repeat unless the JSON says otherwise. The red and
  green channels of the normal map hold the slope. The blue channel holds a random value per board, so the shader derives z itself.
