# Score

100 BPM, 4/4, concert pitch A = 440. One bar is 2.4 s. One loop is 16 bars, 38.4 s exactly (1,843,200 samples at 48 kHz).
D minor for the mountain, D major for the valley. All loop stems of a section start on the same sample and loop seamlessly:
render two passes and keep the second, so that tails wrap around.

Character: a small human voice in a very large space, then many. Slow harmony, quick pulse. Air, wood, felt, breath.
Models for the feeling, never to copy: sacred choral writing, nordic chamber minimalism, the restraint of the best
exploration-game scores. No trailer drums, no synth pads that say "epic", no clichés.

## Loop A harmony (sections I, II and III share it, so the choir works over all three)
1-2 Dm9 | 3-4 Bbmaj9 | 5-6 Fadd9/A | 7 Csus2 | 8 C | 9-10 Gm9 | 11 Dm/F | 12 Bb | 13-14 Ebmaj7#11 | 15 Asus4 | 16 A

## The eight voices (note:beats, bars separated by |, r = rest)
The game adds these one at a time as the player builds a chain. Any first N of them must sound complete.

1 soprano solo, the theme:
A4:2 D5:1 E5:1 | F5:3 E5:1 | D5:4 | r:1 D5:1 E5:1 F5:1 | G5:2 F5:1 E5:1 | C5:3 D5:1 | D5:4 | E5:3 r:1 | Bb4:2 D5:1 F5:1 | A5:3 G5:1 | F5:2 E5:1 D5:1 | D5:2 C5:1 Bb4:1 | G4:1 Bb4:1 D5:1 A5:1 | A5:2 G5:1 F5:1 | E5:4 | D5:2 C#5:2
2 altos:
F4:4 | F4:2 E4:2 | F4:4 | D4:2 F4:2 | A4:4 | A4:2 G4:2 | G4:4 | G4:4 | G4:4 | Bb4:2 A4:2 | A4:4 | F4:4 | D4:2 G4:2 | Bb4:2 A4:2 | A4:4 | A4:2 G4:2
3 tenors:
C4:4 | D4:2 C4:2 | A3:2 Bb3:2 | C4:4 | C4:4 | E4:2 C4:2 | D4:2 E4:2 | C4:4 | D4:4 | F4:2 D4:2 | D4:4 | D4:2 Eb4:2 | D4:4 | Eb4:2 D4:2 | D4:4 | E4:4
4 basses:
D3:8 | Bb2:8 | A2:8 | C3:8 | G2:8 | F2:4 | Bb2:4 | Eb3:8 | A2:8
5 high sopranos, very soft, far away:
r:4 | A5:4 | F5:4 | A5:4 | C6:4 | A5:4 | G5:4 | r:2 G5:2 | r:4 | Bb5:4 | A5:4 | F5:4 | G5:2 Bb5:2 | D6:4 | A5:4 | A5:2 G5:2
6 altos, moving quarter notes, the pulse of breath:
D4 E4 F4 E4 | D4 E4 F4 A4 | D4 F4 D4 C4 | D4 F4 G4 F4 | C4 F4 G4 F4 | C4 F4 G4 A4 | D4 G4 E4 D4 | C4 E4 G4 E4 | D4 G4 A4 G4 | D4 G4 Bb4 A4 | D4 F4 A4 F4 | D4 F4 Bb4 A4 | Bb3 Eb4 G4 A4 | Bb3 Eb4 G4 Bb4 | D4 E4 A4 E4 | C#4 E4 A4 E4
7 tenors, the answering line, a little proud:
A3:4 | A3:2 D4:2 | D4:4 | F4:2 C4:2 | F4:4 | F4:2 E4:2 | D4:4 | E4:2 G4:2 | Bb3:4 | G4:2 D4:2 | A3:4 | F4:2 Bb3:2 | Bb3:4 | A4:2 G4:2 | D4:4 | E4:2 C#4:2
8 low basses, the floor of the mountain:
D2:8 | F2:8 | C3:8 | G2:8 | D3:8 | D2:4 | F2:4 | Eb2:8 | E2:8

## Orchestra stems over loop A
- I summit: `s1_bed` (bowed low strings harmonics, breath, one far horn on long notes), `s1_felt` (felt piano, sparse,
  answers the gaps in the theme).
- II lift: `s2_bed` (warm sustained strings), `s2_pulse` (spiccato or col legno eighth notes with harp, light and quick,
  accents that push over the bar line), `s2_low` (soft low drum and pizzicato bass, heartbeat, not trailer).
- III village: `s3_bed` (full strings with horns that swell into bars 5, 9 and 13), `s3_pulse` (sixteenth-note string
  ostinato, joyful and driving, harp and glockenspiel glints), `s3_low` (low strings, frame drum, deep drum on 1 and the
  "and" of 3, growing across the loop), `s3_lift` (violins an octave above the theme in long legato, used only at high energy).

## IV whiteout
`s4_air`: 38.4 s loop. One very soft cluster D-E-A in high voices and glassy string harmonics. Almost nothing.

## V valley, D major, half-time feeling, same clock
1-2 Dadd9 | 3 Bm7 | 4 Gmaj9 | 5-6 D/F# | 7 Em9 | 8 Asus4 | 9-10 Gmaj9 | 11 D/F# | 12 Bm7 | 13 Em9 | 14 Asus4 | 15-16 Dadd9
- `s5_felt`: felt piano, slow broken chords, much space.
- `s5_cello`: solo cello, the theme in major:
A3:2 D4:1 E4:1 | F#4:3 E4:1 | D4:4 | r:1 D4:1 E4:1 F#4:1 | A4:3 G4:1 | F#4:2 D4:2 | E4:4 | D4:2 C#4:2 | B3:2 D4:1 F#4:1 | A4:3 G4:1 | F#4:4 | D4:4 | G4:2 F#4:1 E4:1 | D4:2 E4:2 | D4:8
- `s5_hum`: full choir, closed mouth, four-part chords, pianissimo.

## One-shots
- `answer_1..8`: the mountain's answer to the Call. Full choir on "ah" with low brass and a deep soft drum, one for each chord
  of loop A in this order: Dm9, Bbmaj9, Fadd9/A, C, Gm9, Dm/F, Ebmaj7#11, A. Attack in 80 ms, bloom for 0.6 s, long decay in
  a stone cathedral, 6 s. This is the voice of the mountain. It must raise the hair on the neck.
- `finale`: 30 s, D major. The whole choir and orchestra answer once. Bars: D | G/D | A/D | Bm | Em7 | A | D | D, theme on
  top in octaves, bells on the last chord, then 10 s of tail into silence.
- `call`: one solo voice sings A4-D5-E5 quickly on an open vowel (0.9 s) with a long far echo.
- `ignite_00..14`: single bright notes for windows that wake: harp doubled with glockenspiel and a trace of glass, notes
  D5 E5 F5 G5 A5 Bb5 C6 D6 E6 F6 G6 A6 Bb6 C7 D7, 2 s each, mono, dry.

## Delivery
public/audio/music/*.ogg (Vorbis or Opus in ogg at high quality, 48 kHz). The eight voices, `call` and ignite notes are mono.
Everything else is stereo. Loop stems peak at -3 dBFS or lower and are balanced against each other so that all of section III
plus eight voices sums to about -14 LUFS with true peak under -1 dBTP when each stem plays at unity gain.
