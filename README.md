<div align="center">

# THIN AIR

**Two skis. One wing. A mountain coming apart behind you.**

[**Play in your browser**](https://thinair.hridya.tech) &nbsp; · &nbsp; [First run](#first-run) &nbsp; · &nbsp; [Under the snow](#under-the-snow) &nbsp; · &nbsp; [♡ Sponsor Hridya](https://github.com/sponsors/hridaya423)

[![A speedrider takes off over the snow with the resort below](docs/screens/launch.jpg)](https://thinair.hridya.tech)

*Avoriaz, French Alps &nbsp; / &nbsp; 2.65 km from gate to lake &nbsp; / &nbsp; First-person speedriding in WebGPU*

</div>

The hut doors swing open. Your rival gets a clean start. You can follow their smoke through the trench or pull up early and cut across the roofs. Both routes lead to the same cliff.

**The fastest line is the one that almost touches the mountain.** Skim a wall, brush the treetops or fly a handspan above the snow to charge your wing. Spend that charge on the way out of a turn. Land too hard and the speed disappears.

## First run

Open **[thinair.hridya.tech](https://thinair.hridya.tech)** in a WebGPU-capable browser. Desktop Chrome or Edge with hardware acceleration is recommended. The first visit loads about 248 MB of terrain, models, textures and audio.

Choose a rival or ride solo. Two quick practice steps let you try the controls before the clock starts. Press **Enter** to skip, or choose **How to ride** to revisit them.

| Easy · blue | Medium · red | Difficult · black |
| :---: | :---: | :---: |
| **1:52** | **1:32** | **1:18** |

| Move | Keyboard | Gamepad |
|---|---|---|
| Hold at the gate, release on green | **Space** | A |
| Steer | **A** / **D** or **←** / **→** | Left stick |
| Tuck or dive | **W** | Stick forward |
| Brake or climb | **S** | Stick back |
| Load a jump, release at the lip | **Space** | A |
| Roll during a hard airborne turn | **Space** | A |
| Boost | **E** or **Shift** | B, X or RB |
| Restart / retry your slowest section | **R** / **T** | Y / LB |
| Pause / photo mode / mute | **Esc** / **P** / **M** | Start to pause |

Prefer a mouse? Select **Use mouse** in the hut. Hold the left button to start. Move forward to dive and back to climb. A steering key switches you back to the keyboard.

**After the finish**, press **T** to practice the section where you lost the most time. Beat a rival to unlock their kit, chase your personal best, or use **Share run** to send a friend your ghost.

## Under the snow

| [![A low pass over the gondolas](docs/screens/rooftops.jpg)](docs/screens/rooftops.jpg) | [![The last ridge above a sea of clouds](docs/screens/rim.jpg)](docs/screens/rim.jpg) |
|:---|:---|
| **The village** · Thread the gondolas or take the roofs. | **The rim** · The ground drops away. Dive. |

- **A real valley.** The route starts with IGN LiDAR and building data from Avoriaz and Morzine. The terrain is reshaped for the race. The surrounding mountains extend into Switzerland.
- **A shared snow surface.** Wind exposure and slope feed a two-metre snow grid. The trees, skis, tracks and spray all read it. Each ski reacts to its own load.
- **A rider you can study.** The three rivals follow recorded runs by the game’s autopilot. Watch the wing tips flex and the rider shift weight in the harness.
- **Light that travels.** The sky, shadows and window reflections share the weather. On the lake, the avalanche rolls over its own reflection.

<details>
<summary><strong>Beyond the finish line · spoilers</strong></summary>

![Powder rolls over the banner on the lake](docs/screens/runout.jpg)

![The valley under the aurora](docs/screens/night.jpg)

</details>

## Run locally

Use Node.js 22 or newer. The game assets are included.

```sh
git clone https://github.com/hridaya423/thinair.git
cd thinair
npm ci
npm run dev
```

Open [localhost:5231](http://localhost:5231). On Windows, double-click `play.cmd` to build the game and launch Chrome with the high-performance GPU.

<details>
<summary><strong>Developer commands and project map</strong></summary>

| Command | Purpose |
|---|---|
| `npm run dev` | Dev server on http://localhost:5231 |
| `npm run preview` | Serves the last build at http://localhost:5231/play/, also for another computer through a forwarded port |
| `npm run check` | Tests for replays, flight, collisions, ski contact, snow depth, scenery and frame pacing |
| `npm run flow` | Plays the first lesson and a race, then checks restarts, GPU memory and errors. Needs the dev server |
| `node tools/cover.mjs` | Renders both loading covers from the opening camera on the dev server |
| `npm run pulse` | Rides the course with three bots and prints the rhythm: events per second, gaps, air time |
| `npm run rivals` | Makes the three rivals again. Run it after a change of flight, track, trees or props |
| `npm run dump` | Writes the colliders of the running game to `tools/extras.json`. Run it after you move a prop |
| `npm run interface` | Writes the credits page from its sources |
| `python pipeline/snow/drifts.py` | Rebuilds wind-blown snow from the height map. Requires NumPy and SciPy |
| `python pipeline/sky/air.py drift` | Finds exposed ridges, roofs and trees for windblown snow. Requires NumPy, SciPy and Pillow |

`pulse`, `rivals`, `interface` and `check` need [Bun](https://bun.sh).

After changing the terrain heights, run both snow commands above. The terrain, trees and skis share a two-metre snow grid in `public/data/snow_load.bin`. Missing snow data falls back to uniform coverage. Rebuild `public/data/sky_drift.bin` with the second command if the roofs, trees or distant peaks change. Without it the game skips the airborne plumes.
Snow depth affects ski flex, vibration, tracks and spray. Race times and saved replays use the original riding surface.

| Folder | Content |
|---|---|
| `src/rider` | Flight and ski physics, wing, body, camera |
| `src/game` | Race, ghosts, start gate, avalanche hunt, input |
| `src/world` | Terrain, course, village, forest, avalanche, sky, lights |
| `src/engine` | Render pipeline, motion vectors, quality tiers |
| `src/audio`, `src/ui` | Sound mixer and score, interface |
| `pipeline` | Blender and Python scripts that build every asset |

</details>

## Credits and support

Built by [Hridya Agrawal](https://github.com/hridaya423) with Three.js, WebGPU and Blender. [Game design](docs/GAME.md) · [Art direction](docs/DESIGN.md) · [Asset credits and licences](docs/credits)

Terrain includes modified IGN LiDAR HD and BD TOPO data under Licence Ouverte 2.0, elevation data © swisstopo, and ESA WorldCover 2021. The race soundtrack is [*Firn Line*](https://suno.com/song/7a602a2a-a46f-4292-b725-efa5a8f5bb26), distributed with permission. See the [music credits](docs/credits/music.md).

**[♡ Sponsor Hridya on GitHub](https://github.com/sponsors/hridaya423)** if you’d like to support more browser games and graphics experiments.
