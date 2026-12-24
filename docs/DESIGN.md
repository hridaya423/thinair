# WHITEOUT: design contract

One track. One descent of about 75 seconds. Skis, a small wing, an emptied resort at the last light of winter.

## The idea

The torchlight descent is a real alpine tradition: on a winter night, skiers carry flames down the dark mountain.
In WHITEOUT the resort of La Veille has been emptied and you ride the last descent alone. Your wing is the torch.
Fly close and the wing fills with light. Windows, lamps and chairlifts wake as you pass. When you Call, a wave of
light and sound leaves the wing, and the mountain answers with a choir. Every window that you light stays lit.

At the end you fall through the cloud, land on the frozen lake, and turn around. Everything you touched is burning
on the mountain above you. That view is the score.

The combo meter is a choir. The light meter is the wing. The score screen is the mountain.

## Expert plan (field: action-game direction)

1. Expert moves nobody asked for: tune the verb in a grey box before art; instant restart under 300 ms; make the
   score something the player sees in the world; remove every fail state that does not teach; end on the verb.
2. Raw material: IGN LiDAR HD at 1 m for the real mountain (Avoriaz, Hauts-Forts, Prodains), BD TOPO building
   footprints and lift lines, LiDAR surface model for the true roof shapes and every tree, all 4725 frames of the
   reference film, real field recordings.
3. Methods: energy-based flight model, 120 Hz fixed step, WebGPU and TSL with compute particles, clipmap terrain,
   cascaded shadows, GTAO, temporal AA, vertical-layer adaptive score quantized to the bar.
4. External check: an autopilot bot that rides the whole line and reports windows, crashes, frame times and memory;
   frame-time budget on the RTX 4070 Ti (p95 under 16.7 ms at 1440p) and on the integrated GPU (playable tier);
   side-by-side stills against reference frames; earshot readings for audio; blind critique by a fresh reviewer.

## World frame

- Units are metres. Y up. +X east, -Z north. Y is true altitude.
- `x = E - 990448`, `z = -(N - 6571798)` where E, N are Lambert-93.
- Play area: x and z in [-2048, 2048]. Heightmap 4096 x 4096 at 1 m. Row 0 is north (z = -2048), column 0 is west.
- Key places (x, z, altitude): summit (1352, 1648, 2466), upper lakes (1250, -200, 1790), village (700, -900, 1820),
  cliff rim (0, -800, 1700), valley lake (-1450, -480, 1160).
- Models: metres, Y up, forward is -Z, origin at the contact point, GLB, no brand marks.

## Direction change, 2026-12-22 (from the player's brief)

This section wins over anything older in this file.

- The whole game is first-person and photoreal. It must look like helmet-camera footage. There is no third-person view.
- A run takes 60 to 90 seconds, start to finish, against the clock. The ghost of the fastest run rides with you.
- The core feeling is the change between ski and flight. On snow: scrape, rumble, vibration, music with a pulse. At
  take-off everything stops except the wind, the stomach drops, and the ground falls away. At touch-down it all returns.
- Momentum is real. Height, speed and drag are one energy budget. Nothing pushes the player.
- Any route is legal. Only the finish line counts. The gorge, the roofs, the tunnel and the arches are all open.
- Two reasons to go again: a faster time, and the windows that are still dark. Windows that wake stay awake for ever.

## Run

Distances are along `world.json` line. Start 1868 m, finish 4520 m: 2650 m, about 75 s for a good first run.

| place | s | light |
|---|---|---|
| North face above the resort, all of it in view | 1868 | sun behind the left shoulder, 20 deg, so the wing shadow runs ahead on the snow |
| Lift line and tunnel | 2200 | 14 deg |
| Resort: street, roofs, towers, bell, footbridge | 2700 | 9 deg, gold |
| The rim, 147 percent, then the gorge with torn cloud | 3480 | 5 deg, straight ahead |
| Forest slope | 3900 | 2 deg, ember |
| Lake, finish, stop, turn around | 4520 | dusk falls in seconds, stars, every woken window burns on the cliff |

## Verbs

- Steer, tuck (weight forward), brake and flare (pull). Hold to load the legs, release to pop.
- In the air: roll and loop. Touch a wall to ride it. Touch a cable to grind it.
- Call: all light leaves the wing at once and wakes everything around. The mountain answers.

## Systems

- Light (0..1): fills when you fly low, skim walls, pass posts, touch roofs, grind, do tricks. It glows in the wing, and
  so on the snow, the walls and your gloves.
- Voices (1..8): each different risky act adds one voice to the choir. The choir belongs to the air, the pulse to the snow.
- Wake radius: 11 to 30 m with light. Call radius: 60 to 220 m.
- Crash: white, then back on the line in 0.6 s with the clock still running.
- Ghosts: the course record that ships with the game was found by the offline optimizer in `tools/`. The player's own best
  replaces it when it is faster. A run can be shared as a link.

## Look

- Reference: docs/reference/*.md. White wing with vermilion leading edge, dark shingle towers with burnt-orange panels,
  pillow snow, near-black spruce, cold blue shadow against warm light.
- The rider is ochre and charcoal. The wing glows from inside like a paper lantern.
- Never use brand names, logos or real people.

## Files

- `src/` TypeScript game. `public/data/` binary world data. `public/models/` GLB. `public/audio/` audio.
- `pipeline/` offline scripts that make the data (Python and Blender). `tools/` launch, playtest, capture.
- Licences for every external asset go to `CREDITS.md` with source URL and licence.
