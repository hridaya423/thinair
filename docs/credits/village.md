# Village

| Asset | Source | Licence |
|---|---|---|
| `models/village_shell.glb`, `data/village_*` | Building shapes from the BD TOPO footprints and the LiDAR HD surface model of IGN, https://geoservices.ign.fr | Licence Ouverte / Etalab 2.0. Credit: IGN |
| `models/village_kit.glb` | Facade modules modelled for this game (`pipeline/village/kit.py`) | |
| `textures/clad_*` | Poly Haven scans Wood Planks Grey, Weathered Plank Siding, Weathered Planks, Raw Plank Wall, Wood Shutter, Brown Planks 09, Weathered Brown Planks, Concrete Wall 006, White Rough Plaster, https://polyhaven.com | CC0 1.0 |

Build tool: `meshoptimizer` (MIT, https://github.com/zeux/meshoptimizer) compresses the shell. The game decodes it with the
`MeshoptDecoder` that ships with three.js (MIT).
