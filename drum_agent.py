"""AI Drummer Agent.

Tell it a song and it plays the drum beat using the same synthesized DrumCV
sounds, with a synced on-screen pad visualization (no camera needed).

Patterns are 16 steps = one bar of 16th notes.  'x' = hit, '-' = rest.
Instrument names must match drum_engine.DRUM_SOUNDS keys.
"""

import time
import difflib

import cv2
import numpy as np

from drum_engine import Mixer, DRUM_SOUNDS

# =====================================
# SONG LIBRARY
# =====================================
#                K=kick S=snare H=hat O=openhat C=clap R=crash T=tom

SONGS = {
    "we will rock you": {
        "bpm": 82, "aliases": ["queen", "rock you", "stomp stomp clap"],
        "pattern": {
            "KICK":  "x-x-----x-x-----",
            "CLAP":  "----x-------x---",
        },
    },
    "basic rock": {
        "bpm": 120, "aliases": ["rock", "rock beat", "straight rock"],
        "pattern": {
            "HAT":   "x-x-x-x-x-x-x-x-",
            "KICK":  "x-------x-------",
            "SNARE": "----x-------x---",
        },
    },
    "billie jean": {
        "bpm": 117, "aliases": ["michael jackson", "billy jean", "mj"],
        "pattern": {
            "HAT":   "x-x-x-x-x-x-x-x-",
            "KICK":  "x------x--x-----",
            "SNARE": "----x-------x---",
        },
    },
    "four on the floor": {
        "bpm": 124, "aliases": ["house", "dance", "edm", "techno"],
        "pattern": {
            "KICK":  "x---x---x---x---",
            "HAT":   "--x---x---x---x-",
            "CLAP":  "----x-------x---",
        },
    },
    "disco": {
        "bpm": 120, "aliases": ["funk", "70s", "groove"],
        "pattern": {
            "KICK":  "x---x---x---x---",
            "OPEN":  "--x---x---x---x-",
            "SNARE": "----x-------x---",
        },
    },
    "hip hop": {
        "bpm": 90, "aliases": ["boom bap", "rap", "trap-ish", "hiphop"],
        "pattern": {
            "HAT":   "x-x-x-x-x-x-x-x-",
            "KICK":  "x-----x-x-------",
            "SNARE": "----x-------x---",
        },
    },
    "metal": {
        "bpm": 160, "aliases": ["double kick", "thrash", "fast"],
        "pattern": {
            "KICK":  "x-x-x-x-x-x-x-x-",
            "SNARE": "----x-------x---",
            "CRASH": "x-------x-------",
        },
    },
    "we will rock you fill": {
        "bpm": 100, "aliases": ["tom fill", "fill", "drum fill"],
        "pattern": {
            "TOM":   "x-x-x-x-x-x-x-x-",
            "SNARE": "x---x---x---x---",
            "CRASH": "x---------------",
        },
    },
}


def find_song(query):
    """Fuzzy-match a user query to a song key. Returns (key, song) or (None, None)."""
    q = query.strip().lower()
    if not q:
        return None, None
    # build lookup of every name/alias -> key
    lookup = {}
    for key, song in SONGS.items():
        lookup[key] = key
        for a in song.get("aliases", []):
            lookup[a] = key
    # exact / substring first
    for name, key in lookup.items():
        if q == name:
            return key, SONGS[key]
    for name, key in lookup.items():
        if q in name or name in q:
            return key, SONGS[key]
    # fuzzy
    match = difflib.get_close_matches(q, list(lookup), n=1, cutoff=0.6)
    if match:
        key = lookup[match[0]]
        return key, SONGS[key]
    return None, None


# =====================================
# VISUALIZATION  (drum pads, no camera)
# =====================================

VW, VH = 980, 560
PADS = [
    {"name": "CRASH", "x": 160, "y": 200, "color": (60, 200, 255)},
    {"name": "HAT",   "x": 400, "y": 170, "color": (120, 255, 120)},
    {"name": "OPEN",  "x": 640, "y": 170, "color": (120, 220, 120)},
    {"name": "TOM",   "x": 850, "y": 200, "color": (255, 180, 60)},
    {"name": "SNARE", "x": 400, "y": 400, "color": (80, 120, 255)},
    {"name": "CLAP",  "x": 640, "y": 400, "color": (220, 120, 255)},
    {"name": "KICK",  "x": 160, "y": 400, "color": (90, 90, 255)},
]
PAD_R = 78


def text(img, s, pos, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def play_song(mixer, key, song):
    pattern = song["pattern"]
    bpm = song["bpm"]
    step_dur = (60.0 / bpm) / 4.0     # 16th note
    flash = {p["name"]: 0.0 for p in PADS}

    print(f"\n🥁 Playing: {key.upper()}  ({bpm} BPM)   [Q = stop, +/- = tempo]")

    step = 0
    next_t = time.perf_counter()
    win = "AI Drummer"
    cv2.namedWindow(win)

    while True:
        now = time.perf_counter()

        # advance the sequencer
        if now >= next_t:
            for inst, patt in pattern.items():
                if patt[step % len(patt)] == "x":
                    vel = 1.0 if step % 4 == 0 else 0.82
                    mixer.trigger(DRUM_SOUNDS[inst], vel)
                    flash[inst] = 1.0
            step += 1
            next_t += step_dur

        # ---- draw ----
        canvas = np.full((VH, VW, 3), 18, np.uint8)
        cv2.rectangle(canvas, (0, 0), (VW, 60), (35, 35, 35), -1)
        text(canvas, f"AI Drummer  -  {key.upper()}", (20, 42), 0.9, (0, 220, 255), 2)
        text(canvas, f"{bpm} BPM", (VW - 170, 42), 0.8)

        for pad in PADS:
            f = flash[pad["name"]]
            col = tuple(int(c + (255 - c) * f) for c in pad["color"])
            r = int(PAD_R + 14 * f)
            cv2.circle(canvas, (pad["x"], pad["y"]), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (pad["x"], pad["y"]), r, (230, 230, 230), 2, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(pad["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            text(canvas, pad["name"], (pad["x"] - tw // 2, pad["y"] + 5), 0.6)
            flash[pad["name"]] = max(0.0, f - 0.14)

        # step grid at the bottom
        gx, gy, cell = 60, 500, 52
        for s in range(16):
            on = s == (step - 1) % 16
            color = (0, 230, 255) if on else (90, 90, 90)
            x = gx + s * cell
            cv2.rectangle(canvas, (x, gy), (x + cell - 6, gy + 30), color, -1 if on else 1)
            if s % 4 == 0:
                cv2.line(canvas, (x - 3, gy - 6), (x - 3, gy + 36), (160, 160, 160), 1)

        cv2.imshow(win, canvas)
        k = cv2.waitKey(8) & 0xFF
        if k == ord("q"):
            break
        elif k in (ord("="), ord("+")):
            bpm = min(220, bpm + 4); step_dur = (60.0 / bpm) / 4.0
        elif k == ord("-"):
            bpm = max(50, bpm - 4); step_dur = (60.0 / bpm) / 4.0

    cv2.destroyWindow(win)


# =====================================
# AGENT LOOP
# =====================================

def main():
    mixer = Mixer()
    mixer.start()

    print("=" * 52)
    print(" 🥁  AI DRUMMER AGENT")
    print("=" * 52)
    print(" Tell me a song and I'll play the beat.")
    print(" I know:")
    for key in SONGS:
        print(f"   - {key}")
    print(" Type a song name (fuzzy ok), 'list', or 'quit'.")
    print("=" * 52)

    try:
        while True:
            query = input("\n🎵 What should I play? > ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            if query.lower() in ("list", "help", "?"):
                for key, s in SONGS.items():
                    print(f"   - {key}  ({s['bpm']} BPM)")
                continue

            key, song = find_song(query)
            if song is None:
                print(f"   🤔 I don't know '{query}'. Playing a basic rock beat instead.")
                key, song = "basic rock", SONGS["basic rock"]
            else:
                print(f"   ✅ Matched -> {key}")

            play_song(mixer, key, song)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        mixer.stop()
        cv2.destroyAllWindows()
        print("\n👋 Drummer signing off.")


if __name__ == "__main__":
    main()
