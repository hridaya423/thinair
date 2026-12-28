<div align="center">

# THIN AIR

A WebGPU speedriding game set in the French Alps.

[**Play in your browser**](https://thinair.hridya.tech) &nbsp; · &nbsp; [Controls](#playing) &nbsp; · &nbsp; [How it's built](#how-its-built) &nbsp; · &nbsp; [♡ Sponsor Hridya](https://github.com/sponsors/hridaya423)

[![First-person view launching on skis under a speed wing above Avoriaz](docs/screens/launch.jpg)](https://thinair.hridya.tech)

</div>

Thin Air is a 2.65 km race down Avoriaz, from a start hut above the village to a frozen lake in the valley. You leave the gate on skis under a small wing alongside one rival. Follow their smoke or cut across the roofs, then drop off the cliff rim ahead of an avalanche.

The closer you stay to the mountain, the faster you go. Skimming the snow, a wall, or a roof charges your wing, and you spend that boost coming out of a turn or along the flat finish. Hit a landing too hard and the speed is gone.

## Playing

Open **[thinair.hridya.tech](https://thinair.hridya.tech)** in a WebGPU browser. Desktop Chrome or Edge with hardware acceleration works best; the first visit downloads about 248 MB of terrain, models, textures, and audio.

You can ride solo, chase your personal best, or race one of three rivals to unlock their kit: **Easy** (blue, `1:52`), **Medium** (red, `1:32`), and **Difficult** (black, `1:18`). Your first run opens with two short practice steps so you can get used to the controls. Press **Enter** to skip them, or choose **How to ride** any time to run them again.

| Action | Keyboard | Gamepad |
|---|---|---|
| Hold at the gate, release on green | **Space** | A |
| Steer | **A** / **D** or **←** / **→** | Left stick |
| Tuck or dive | **W** or **↑** | Stick forward |
| Brake or climb | **S** or **↓** | Stick back |
| Load a jump, release at the lip | **Space** | A |
| Roll during a hard airborne turn | **Space** | A |
| Boost | **E** or **Shift** | B, X, or RB |
| Restart / retry slowest section | **R** / **T** | Y / LB |
| Pause / photo mode / mute | **Esc** / **P** / **M** | Start (pause) |

To fly with a mouse, choose **Use mouse** in the hut. Hold the left button to launch or jump, push forward to dive, pull back to climb, and right-click to boost. Pressing any steering key switches back to the keyboard.

Once you finish a run, press **T** to practice the section where you lost the most time, or choose **Share run** to send a friend your ghost.

## How it's built

| [![Flying low over the gondolas and village rooftops](docs/screens/rooftops.jpg)](docs/screens/rooftops.jpg) | [![Dropping off the cliff rim above a sea of clouds](docs/screens/rim.jpg)](docs/screens/rim.jpg) |
|:---|:---|
| Low through the village, over the gondolas or across the roofs. | Dropping off the cliff rim above the clouds. |

The valley starts with real IGN LiDAR and building data for Avoriaz and Morzine, reshaped for the race, while swisstopo elevation carries the surrounding peaks into Switzerland. Across the mountain, slope and wind exposure feed a two-metre snow grid that the terrain, trees, tracks, and spray all share. Each ski reacts to its own load on the snow.

The three rivals follow recorded runs flown by the game's autopilot. You can read their line from the coloured smoke they leave behind, and watch their wingtips flex as they shift weight in the harness. The sky, shadows, and window reflections all share the same weather, right down to the frozen lake where the avalanche rolls across its own reflection.

<details>
<summary><strong>Beyond the finish line (spoilers)</strong></summary>

![Powder rolling over the finish banner on the frozen lake](docs/screens/runout.jpg)

![The valley at night under the aurora](docs/screens/night.jpg)

</details>

## Run locally

Everything the game needs, including all assets, is in the repo. You need Node.js 22 or newer.

```sh
git clone https://github.com/hridaya423/thinair.git
cd thinair
npm ci
npm run dev
```

Open [localhost:5231](http://localhost:5231). On Windows, you can double-click `play.cmd` to build the game and launch Chrome on the high-performance GPU.

<details>
<summary><strong>Developer commands and project map</strong></summary>

| Command | Purpose |
|---|---|
| `npm run dev` | Start the dev server on `http://localhost:5231` |
| `npm run preview` | Serve the latest build at `http://localhost:5231/play/` (also works over a forwarded port) |
| `npm run check` | Run tests for replays, flight, collisions, ski contact, snow depth, scenery, and frame pacing |
| `npm run flow` | Play through the first lesson and a race against the dev server, checking restarts, GPU memory, and errors |
| `node tools/cover.mjs` | Render both loading covers from the opening camera against the dev server |
| `npm run pulse` | Ride the course with three bots and print pacing stats (events per second, gaps, air time) |
| `npm run rivals` | Regenerate the three rival runs after changing flight physics, terrain, trees, or props |
| `npm run dump` | Export colliders from the running game to `tools/extras.json` after moving a prop |
| `npm run interface` | Rebuild the in-game credits page from its source files |
| `python pipeline/snow/drifts.py` | Rebuild wind-blown snow depth from the heightmap (needs NumPy and SciPy) |
| `python pipeline/sky/air.py drift` | Find exposed ridges, roofs, and trees for blowing snow plumes (needs NumPy, SciPy, and Pillow) |

`pulse`, `rivals`, `interface`, and `check` require [Bun](https://bun.sh).

If you change the terrain heights, run both snow scripts above. The terrain, trees, and skis all read the two-metre snow grid in `public/data/snow_load.bin`, falling back to uniform coverage if the file is missing. Snow depth affects ski flex, vibration, tracks, and spray, while race times and saved replays still use the original riding surface. If you move roofs, trees, or distant peaks, rebuild `public/data/sky_drift.bin` with the second script so airborne snow plumes line up; without it, plumes are skipped.

| Folder | Contents |
|---|---|
| `src/rider` | Flight and ski physics, wing, body, camera |
| `src/game` | Race logic, ghosts, start gate, avalanche, input |
| `src/world` | Terrain, course, village, forest, avalanche, sky, lights |
| `src/engine` | Render pipeline, motion vectors, quality tiers |
| `src/audio`, `src/ui` | Sound mixer, score, interface |
| `pipeline` | Blender and Python scripts that generate the assets |

</details>

## Credits

Built by [Hridya Agrawal](https://github.com/hridaya423) with Three.js, WebGPU, and Blender. Notes on the [game design](docs/GAME.md), [art direction](docs/DESIGN.md), and [asset credits](docs/credits) are in `docs/`.

Terrain includes modified IGN LiDAR HD and BD TOPO data under Licence Ouverte 2.0, elevation data © swisstopo, and ESA WorldCover 2021. The race soundtrack is [*Firn Line*](https://suno.com/song/7a602a2a-a46f-4292-b725-efa5a8f5bb26), distributed with permission; see [music.md](docs/credits/music.md) for the full music credits.

If you'd like to support more browser games and graphics experiments, you can **[♡ sponsor Hridya on GitHub](https://github.com/sponsors/hridaya423)**.
