# THIN AIR: the game

This file wins over `DESIGN.md` where they differ. Written 2026-12-22 after the player's verdict: the picture is strong
and the game is not there. Reference for feel: "No Flat Ground" by Split82 (first-person urban downhill, 28 seconds).

## Verdict on the old game

- The line ran down the widest slope and the widest street. The nearest object was 20 m away for most of the run.
- Nothing asked for a decision. Nobody raced the player. Light, voices, calls, landmarks and windows were five systems
  that nobody could name after one run.
- The reference has a wall one metre away on both sides, a decision every second, hands and bars that move through half
  the frame, a crash after two seconds of sleep, a retry in an instant, and names to beat.

## The name

THIN AIR. It means two things: the altitude, and the gap between you and the mountain.
The code folder stays `whiteout`.

## The one rule

**The thinner the air, the faster you go.** The gap is the distance from the rider to the nearest surface: the snow, a
wall, a roof, a pole, a branch. A small gap at speed fills the wing with light. The light is stored speed. Release it and
the wing throws you forward, and a wave of light runs over the mountain and wakes the windows.

- One number in the game matters more than all others: the gap, in metres. A near miss shows its own number (`0.4`)
  on the side where it happened. No "nice", no "awesome". The number is the praise.
- Snow is the ground of the rhythm. Press on the way down, release at the lip, touch the next slope softly. A soft touch
  keeps the speed, a hard one burns it.
- **Close is not contact.** A wall that you touch pays nothing, grinds the speed down and shakes the view (`SCRAPE` in `src/rider/flight.ts`).
- **A clean bend throws you out.** Lean into a bend with speed and without touching the wall: the edge loads (`CARVE`). Straighten at the exit
  and it kicks, up to 4.6 m/s. Late turners scrape and lose it. No key and no meter: it is what good steering gives. Swinging on a straight gives nothing.
  With everything right except steering, a simulated player needs 94 to 113 s. With average steering, 73 to 79 s.
- Verbs: steer, dive or lift, press and pop, release the light. Four, and each one has one key.
- **Low is fast, high is slow, a hard landing is slow.** A lip throws you 35 to 80 m through the air (snow can push a rider up, it cannot pull him down).
  Without a key you float over the thin air and lose about ten seconds in a run. If you hold the dive key all the time, you hit the snow hard and lose
  fifteen. The fast way is the rhythm: dive after the lip, let go before the snow. The numbers are `HOME`, `THIN` and `DRAG` in `src/rider/flight.ts`.

## Eight choices

The third review said: "I can win a kit here without ever choosing a line." So at eight places something stands in the middle of the line.
Position, size and free lanes are in `src/world/hurdles.ts`. The colliders, the pictures, the simulated riders and the guide all read this file.

| s | what stands there | the choice |
|---|---|---|
| 2060 | lift pylon 7 in the trench, padded in red | left or right, each side is 5 m wide |
| 2146 | pylon 8, 2.3 s later in the opposite bend | the fast line is left of 7 and right of 8, so you change sides |
| 2300 | barn with open gates | through it, close to two walls, or past it |
| 2752 | frozen village fountain | left or right |
| 3010 | the last post bus, stuck across the street | over it from the ramp, or around either end. The jump fills a fifth of the light |
| 3365 | straw bales | around them, or through: they burst, and one strike costs 30% of the speed, however many bales it breaks |
| 3735 | ice pillar under an ice arch | left or right |
| 4060 | fallen spruce | under it on the right, over the low end on the left |

- **The reward follows the deed.** "Over the last bus" and its light come after the far edge of the bus, and only for a rider who kept 92% of the speed of the run-up (`LEAP`). Two blue boards on the bus show the ways around it above the ramp.
- **Costs grow, they do not jump.** A landing costs nothing below 13 m/s into the snow and 20% from 18 m/s (`HARD`). A clipped roof edge costs 30% (`LEDGE`).
- **A rider who lets go stays on the mountain.** After 1.6 s without steering outside the road, the wing turns home (`IDLE`). After 5 s without any key he stands up in the wind, so he still comes last.
- The guide helps only a rider who steers: it pulls towards the gap on the side that the player leans to (`CHOICE` in `src/game/ride.ts`). Without hands nobody
  helps, and the pylon ends the run of luck.
- Round things forgive: only a hit near the middle is a crash. Everything else is a push, a sound and lost speed.
- Dye on the snow opens to the free lanes 30 to 40 m before each choice.

## The race

There is no story, no voice and no subtitle. The player decided this on 2026-12-23: "do we even need ANY voice in the game?" A race explains itself.

**You race one person.** On 2026-12-23 the player said: "who are all these people? Shouldn't I only race with one other person?" So one rival leaves the
start line with you. He has the colour of his wing and a gap in seconds. He leaves a ribbon of smoke in that colour, so his line stays in
the air after he is gone (`src/world/smoke.ts`). A rival you passed can catch up if you lose time.
The recorded clock keeps running during an overtake. The rival checks the next stretch for room and gives you up to 2.2 metres to pass.
At a squeeze, the rider yields a little along the recorded path to avoid moving through a wall. Contact within 1.8 metres nudges both riders
and their wings lean apart (`src/game/shoulder.ts`). You can ride through your own ghost.

There are three ways to ride (`Mode` in `src/game/game.ts`):

- **Race a rival.** The title shows three levels: Easy, Medium and Difficult. Each one is a button, so one press starts the race. The first level that you
  have not beaten is lit. Beat a level and you can wear its gloves, sleeves, skis and wing.
- **Race your best.** Your own best run rides with you.
- **Ride alone.** Nobody on the mountain. The splits still compare with your best run. The results show your time without a verdict.

| level | time | wing | who can beat it |
|---|---|---|---|
| Easy | 112 s | blue | a simulated learner about half of the time |
| Medium | 92 s | red | a simulated good player about half of the time |
| Difficult | 78 s | black with yellow | not the simulated expert (79 s at best), only the machine |

On 2026-12-24 the player said: "I would rather just have race easy med difficult instead of all these named bots." The ten names and their looks are gone.
The colours follow the signs of ski runs. The levels are in `src/game/riders.ts`, the times in `PLAN` in `tools/rivals.ts`. The simulated pilot flies a different recorded line for each level. Reaction time, pitch and braking vary with the pilot. The generator rejects collisions and requires at least 40% of each run
to be within four metres of the terrain. Regenerate the tapes with `npm run rivals` after changing the flight model or the course.

**Two keys are not enough.** The player also said: "all I have to do is keep Shift and W pressed." `bun tools/skill.ts` rides the course with simulated people
who have a reaction time and press keys. W and Shift all the time must be slower than Easy by 20 s or more, also with steering. Four rules make this true: a hard turn
burns speed (`GRIP.scrub`), a dive into the snow burns speed, a wall stops you, and one full bar of light gives more than many small pushes (`BURN.gain`).

**Solid things are solid.** Contacts come from the triangles of the visible models (`src/world/course/contacts.ts`), not from separate boxes.

**The bell** under the footbridge at 3238, 2 m right of the middle: a wingtip rings it and fills a third of the light.

**Each part is its own duel.** The course has six parts. At the end of a part, a line under the gap shows what you won or lost there against the rival (`part` in `src/ui/ui.ts`).
So a rider who is 15 s behind can still win the forest. The rival's time never changes. When he passes you, the screen says so.

After a run the results show the time gap over the whole course, count the parts that you won, and name the part and the obstacle that cost the most time. `Retry it` starts before that part and shows the gain when it ends
(`src/game/retake.ts`). A run can be sent as a link. Then you are the one that somebody else chases.

## The run (65 to 95 s)

| s | beat | what it asks |
|---|---|---|
| 1868 | A lantern lights the closed doors. On the first run, try steering and changing speed before the clock starts. Hold Space to open the doors. Three lamps light in sequence, then turn green together. | Try A and D, then W and S. Hold Space and release on green for a boost. |
| 1880 | The face: three lips, each larger | pop, soft touch, pop |
| 1990 | The trench: a road cut through deep snow, walls of 5 to 9 m, S-bends, one split | hold the wall, choose the narrow side |
| 2235 | Lip over the lift station | roof touch |
| 2400 | Funnel and tunnel | thread it |
| 2480 | The resort opens below, banked left turn | carry the speed |
| 2650 | The street: towers, gantry, low cabins, footbridge | dodge, skim, choose roof or street |
| 2925 | The big jump over the street | keep it low |
| 3480 | The rim. The ground is gone | dive |
| 3530 | The canyon wall | stay close to the rock |
| 3900 | The forest lane and the forest drop | slalom |
| 4270 | The flat run to the lake, a gate every half second | spend all the light |
| 4520 | Finish, stop, turn around: the mountain that you lit | |

Targets, measured by `tools/pulse.ts` on a middling bot run:
- An event (gate, lip, touch, near miss, pass, turn) at least every 1.2 s, never a hole longer than 3 s.
- The gap is under 5 m for 60 percent of the run.
- Eight or more landings on snow. A good rider is in the air for about 80 percent of the time, and three quarters of it under 5 m.
- From the key press for a retry to the start: under 0.3 s. The start sequence itself: 1.2 s.

## What every second must have

1. Something close. 2. Something moving. 3. Something to decide. 4. A sound that answers.

## Goggles

The goggles frame the opening and pause menus. Smaller windows keep the choices below the lens so they stay easy to read and tap.

- The first frame already shows the name in clear ice, the goggles and the reflected mountain. The frost melts while the game loads. Camera movement is independent of loading speed.
- At the title, the reflection becomes a live view of the course. Menu clicks preserve keyboard steering. Choose **Use mouse** in the hut to switch.
- As you put on the goggles, the reflection fades to the view from inside the hut. **How to ride** repeats the two practice steps before a solo run. Enter skips practice.
- Pause: the same glass. The menu is part of the lens.
- Crash: snow packs the lens and slides off.
- Finish: the mountain at night, with the windows that you woke and torches along your line.

## Look

Everything in `DESIGN.md` about photorealism stays. New: strong colour on the rider and on the course (blue dye on the
snow, vermilion nets, flags, the wings of the field), because colour near the eye is what makes speed readable.

## What the masters say, and what we do with it

| source | what they found | our rule |
|---|---|---|
| [Burnout 3, Alpine track](https://blog.playstation.com/archive/2017/08/31/classic-levels-deconstructed-burnout-3-takedowns-blistering-alpine-track) (Alex Ward, Chris Walley) | Boost adds about 10 percent of speed and feels like 50. The view widens, the roadside is thick with detail, the frame rate is 60. "A bad racing game is one where you bounce around the walls all the time." | The burn is felt first (view, sound, hands, light) and is modest in numbers. Poles, nets and walls every 10 to 15 m. A wall is something that you skim, so it slides you on. |
| [Neon White, one level in 50 versions](https://gameinformer.com/feature/2022/11/25/how-a-neon-white-level-is-made) (Esposito, Honor, Piccollo) | "If you're ever confused on what to do, the game doesn't feel good." Most of the work was to remove ambiguity. Each object needs an obvious purpose at the moment when you meet it. The first run must be clear and the perfect run must feel good too. Two planks showed the way to a hidden route and made the level. | Blue dye shows the road and each lip. Nothing on the course without a purpose. Each expert route gets its "two planks": one flag, one old ski track that leads off. |
| [Neon White on collectibles](https://www.gamedeveloper.com/business/-neon-white-and-designing-for-player-creativity) | Gifts appear only after the first finish and give a rest from the clock. The seven simplest abilities stayed, the clever ones were cut. | Dark windows and landmarks never appear in the first run's interface. Four verbs. No fifth. |
| [Celeste and forgiveness](https://maddymakesgames.com/articles/celeste_and_forgiveness/index.html) (Maddy Thorson) | Every window is a little wider than it looks, always in the player's favour. "It wants you to succeed." | A pop works 0.12 s after the lip and a press works 0.15 s before the landing. A corner clipped by less than 0.5 m pushes you past it. The near-miss number is honest, the collision is 15 cm kinder than the picture. |
| [Principles of virtual sensation](https://www.gamedeveloper.com/design/principles-of-virtual-sensation) (Steve Swink) | Predictable results, few clear states, a low floor and a high ceiling, impact with a satisfying end. | Two states, snow and air, and one key moves you between them. The first visible answer to a key comes within 50 ms. |
| [Racetrack design](https://34bigthings.com/a-word-on-racetrack-design/) (Red:Out) | Alternate vertigo (the ride has you) with contest (you have the ride). Leave time to recover. | Hard bends, then a flight, then hard bends. Never two of a kind in a row. |
| Superflight | Close to the rock is the score, contact is the end. | Close is speed, contact with the snow is the beat. |

## The moment: the mountain goes

The resort is empty because the slope above the canyon will not hold. That is why nobody else rides today.

- **The rim, s 3500.** You drop over the edge and touch the big slope. A crack runs out from under your skis, left and right, faster than you.
  The whole slope lets go. Slabs as large as houses break and slide beside you. From here to the lake an avalanche hunts you.
- **The canyon and the forest.** You feel it before you see it: the ground hum, snow dust that overtakes you on both sides, blocks that
  jump past, trees that bow. The faster you ride, the further it falls back. Slow down and the world turns white.
- **The lake.** You cross the line, you stop, you turn around. The cloud comes out of the forest, rolls over the ice and takes you.
  White. Silence. One breath in the goggles. Then the snow dust sinks, glittering, and behind it is no longer day: the
  mountain stands in the dusk, and every window that you woke is burning.
- The whiteout hides the change from day to dusk, and it is the reason for the old name of the project.
- When you are caught, it is not a game over: 0.6 s of white, and you are out in front of it again.
