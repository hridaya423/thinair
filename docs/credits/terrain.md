# Terrain, textures and data

| Asset | Source | Licence |
|---|---|---|
| `height.bin`, `trees.bin`, `mask.webp`, `sky.webp` | IGN LiDAR HD (MNT, MNS, MNH) and BD TOPO, https://geoservices.ign.fr, area of Avoriaz and Morzine. Heights modified for the game. | Licence Ouverte / Etalab 2.0. Credit: IGN |
| `snow_load.bin` | Wind exposure and downhill redistribution calculated from the modified IGN heights by `pipeline/snow/drifts.py`. The shelter estimate draws on the [Winstral parameter](https://chm.readthedocs.io/en/develop/api/classWinstral.html). | IGN, Licence Ouverte / Etalab 2.0 |
| `far1.bin` to `far3.bin`, `farA.webp` to `farCh.webp` | swissALTIRegio 10 m elevation model, Federal Office of Topography swisstopo. Heights modified near the game area. https://www.swisstopo.admin.ch/en/height-model-swissaltiregio | swisstopo open government data. Credit: © swisstopo |
| Forest cover in `farA.webp` to `farC.webp` | ESA WorldCover 10 m 2021 v200, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium, https://esa-worldcover.org | CC BY 4.0 |
| `rock_strata_*` | "Cliff Side", Poly Haven, https://polyhaven.com/a/cliff_side | CC0 |
| `rock_face_*` | "Dry Riverbed Rock", Poly Haven, https://polyhaven.com/a/dry_riverbed_rock | CC0 |
| `rock_cliff_*` | Made for this game (pipeline/rock/cliff.py) from the two scans above, with beds, joints, blocks and gullies added | |
| `models/boulders.glb`, `textures/boulder_*.avif` | Poly Haven scans Rock Face 01, Rock Face 02, Mountainside, Namaqualand Cliff 02, Boulder 01, Namaqualand Boulder 02, 03 and 05, Rock Moss Set 02. Meshes decimated, colour shifted to limestone grey. https://polyhaven.com | CC0 |
| `snow_crust.jpg` | "Snow 02", Poly Haven, https://polyhaven.com/a/snow_02 | CC0 |
| `snow_wind.jpg` | "Snow 006", ambientCG, https://ambientcg.com/view?id=Snow006 | CC0 |
| `snow_chop.jpg` | "Snow 012", ambientCG, https://ambientcg.com/view?id=Snow012 | CC0 |
| `piste_race.avif`, `piste_porridge.avif`, `piste_trodden.avif`, `piste_ploughed.avif` | Simulated for this game: skiers, boots, a groomer and frost on a 12 m patch of snow (pipeline/snow/piste.py) | |
| `wall_cut.avif`, `wall_old.avif`, `wall_dirt.avif` | Simulated for this game: snow layers, blower arcs, melt cups and dirt lines (pipeline/snow/wall.py) | |
| `sky.bin`, `snow_detail.avif`, `noise.webp`, `cloud.bin` | Made for this game (pipeline/sky, pipeline/textures) | |

## Spring exposure

The exposed shoulders reuse the Poly Haven CC0 scans listed above. Cliff Side supplies bedding, Dry Riverbed Rock supplies gravel, and Mountainside, Rock Face 02, Namaqualand Cliff 02 and Namaqualand Boulder 02 form the outcrops. The grass, snow edges and meltwater shading are procedural work for this game.

## Snow reference photographs

Studied by eye only. No pixel of them ships or was copied into a texture. All are on Wikimedia Commons, where each file page states its licence: "Black ice by the shore in Holländaryd 1", "Black ice river", NOAA "Arct0056" (sastrugi), "05 MORA BackcountrySkiing - 30270774897", "2015-01-01 11-28-58" and "11-41-49" (Wildhaus, Switzerland), "Cloud 9 at dusk, Falls Creek", "Silbertal snow grooming track, 01ASD", "Birthday fresh tracks (3416556360)", "AzuBowl", "Bilder vom Skigebiet Davos 26", "Pistenraupe präpariert Loipengarten Vesser".
