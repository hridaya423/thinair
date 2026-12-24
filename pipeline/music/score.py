"""The written score (parsed from docs/SCORE.md) and the harmony it rests on."""

import re
from pathlib import Path

BPM = 100
BEAT = 60 / BPM
BAR = 4 * BEAT
BARS = 16
LOOP_SECONDS = BARS * BAR
SCORE_FILE = Path(__file__).resolve().parents[2] / "docs" / "SCORE.md"

PITCH_CLASS = {"C": 0, "C#": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}

# Voice 6, bar 16: the written C#4 on beat 1 sits a minor ninth under the soprano's suspended D5.
# The third now arrives on beat 3, together with the soprano's C#5.
CORRECTIONS = {("6", 16): "D4 E4 C#4 E4"}

# Loop A, one entry per bar: (chord name, answer index, bass pitch class, chord tones from the root up)
LOOP_A = [
    ("Dm9", 0, "D", "D F A C E"), ("Dm9", 0, "D", "D F A C E"),
    ("Bbmaj9", 1, "Bb", "Bb D F A C"), ("Bbmaj9", 1, "Bb", "Bb D F A C"),
    ("Fadd9/A", 2, "A", "F A C G"), ("Fadd9/A", 2, "A", "F A C G"),
    ("Csus2", 3, "C", "C D G"), ("C", 3, "C", "C E G"),
    ("Gm9", 4, "G", "G Bb D F A"), ("Gm9", 4, "G", "G Bb D F A"),
    ("Dm/F", 5, "F", "D F A"), ("Bb", 1, "Bb", "Bb D F"),
    ("Ebmaj7#11", 6, "Eb", "Eb G Bb D A"), ("Ebmaj7#11", 6, "Eb", "Eb G Bb D A"),
    ("Asus4", 7, "A", "A D E"), ("A", 7, "A", "A C# E"),
]
ANSWERS = ["Dm9", "Bbmaj9", "Fadd9/A", "C", "Gm9", "Dm/F", "Ebmaj7#11", "A"]
IGNITE = [74, 76, 77, 79, 81, 82, 84, 86, 88, 89, 91, 93, 94, 96, 98]


def midi(name):
    m = re.fullmatch(r"([A-G][#b]?)(-?\d)", name)
    return 12 * (int(m[2]) + 1) + PITCH_CLASS[m[1]]


def pc(name):
    return PITCH_CLASS[name]


def parse_line(text, corrections=None):
    """'A4:2 D5:1 | r:4 | ...' -> [(midi or None, start beat, beats)]. A token without ':' lasts one beat."""
    notes, beat, bar = [], 0.0, 1
    for cell in text.split("|"):
        tokens = (corrections or {}).get(bar, cell).split()
        length = 0.0
        for token in tokens:
            name, _, beats = token.partition(":")
            beats = float(beats or 1)
            notes.append((None if name == "r" else midi(name), beat + length, beats))
            length += beats
        if length % 4:
            raise ValueError(f"bar {bar} has {length} beats: {cell}")
        beat += length
        bar += int(length // 4)
    if beat != 4 * BARS:
        raise ValueError(f"line has {beat} beats, expected {4 * BARS}: {text}")
    return notes


def written_lines():
    """The eight voices and the valley cello, as [(midi, start beat, beats)] including rests."""
    text = SCORE_FILE.read_text(encoding="utf-8").splitlines()
    voices, cello = {}, None
    for i, line in enumerate(text):
        head = re.match(r"^([1-8]) [a-z ]+.*:$", line)
        if head:
            fix = {bar: cell for (voice, bar), cell in CORRECTIONS.items() if voice == head[1]}
            voices[int(head[1])] = parse_line(text[i + 1], fix)
        if line.startswith("- `s5_cello`"):
            cello = parse_line(text[i + 1])
    if len(voices) != 8 or cello is None:
        raise ValueError("docs/SCORE.md: could not find all eight voices and the cello line")
    return voices, cello


def sounding(notes):
    return [n for n in notes if n[0] is not None]


if __name__ == "__main__":
    voices, cello = written_lines()
    for number, notes in sorted(voices.items()):
        pitches = [p for p, _, _ in sounding(notes)]
        print(number, len(pitches), "notes", min(pitches), "-", max(pitches))
    print("cello", len(sounding(cello)), "notes")
    assert [a for _, a, _, _ in LOOP_A] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 1, 6, 6, 7, 7]
