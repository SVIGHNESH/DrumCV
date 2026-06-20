import cv2
import mediapipe as mp
import numpy as np
import time
import os
import math
import threading
import urllib.request

import sounddevice as sd

# =====================================
# DOWNLOAD HAND MODEL
# =====================================

model_path = "hand_landmarker.task"

if not os.path.exists(model_path):
    print("Downloading MediaPipe Hand Model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)

# =====================================
# DRUM ENGINE  (shared synthesis + mixer)
# =====================================

from drum_engine import Mixer, DRUM_SOUNDS, SR, BLOCK

mixer = Mixer()
mixer.start()

# =====================================
# MEDIAPIPE SETUP
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    num_hands=2,
    running_mode=VisionRunningMode.IMAGE,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
TRIGGER_TIPS = [8, 12]   # index + middle fingertips = "drumsticks"

# =====================================
# CAMERA
# =====================================

def open_camera(max_index=5):
    """Find the first camera index that actually yields a frame.

    Override with the CAMERA_INDEX env var if auto-detect picks the wrong one.
    """
    forced = os.environ.get("CAMERA_INDEX")
    candidates = [int(forced)] if forced is not None else range(max_index)
    for idx in candidates:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Using camera index {idx}")
                return cap
        cap.release()
    raise RuntimeError(
        "No working camera found. Plug one in, or set CAMERA_INDEX=<n>.")


cap = open_camera()
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

W, H = 1280, 720

# =====================================
# DRUM PADS  (circular pads in a grid)
# =====================================

PAD_R = 105
PADS = [
    {"name": "CRASH", "x": W // 6,       "y": 250, "color": (60, 200, 255), "key": "1"},
    {"name": "HAT",   "x": W // 2,       "y": 230, "color": (120, 255, 120), "key": "2"},
    {"name": "OPEN",  "x": 5 * W // 6,   "y": 250, "color": (120, 220, 120), "key": "3"},
    {"name": "TOM",   "x": W // 6,       "y": 510, "color": (255, 180, 60), "key": "4"},
    {"name": "SNARE", "x": W // 2,       "y": 540, "color": (80, 120, 255), "key": "5"},
    {"name": "CLAP",  "x": 5 * W // 6,   "y": 510, "color": (220, 120, 255), "key": "6"},
    {"name": "KICK",  "x": W // 2,       "y": 540, "color": (80, 120, 255), "key": "0"},
]
# Note: KICK overlaps SNARE center on purpose -> use key "0" / foot-less; kept
# as a keyboard-only pad so the 6 visible pads stay uncluttered.
VISIBLE_PADS = [p for p in PADS if p["name"] != "KICK"]

# =====================================
# STATE
# =====================================

particles = []
flashes = {}                 # pad name -> flash level 0..1
prev_inside = {}             # (hand_idx, tip) -> pad name currently hovered
prev_tip = {}               # (hand_idx, tip) -> (x, y) for velocity
fps_t = time.time()
fps = 0.0

print("=" * 46)
print(" AI VIRTUAL DRUM KIT ")
print("=" * 46)
print(" Play   : strike pads with index/middle fingers")
print(" 1-6,0  : trigger pads from keyboard")
print(" - / =  : volume down / up")
print(" q      : quit")
print("=" * 46)


def spawn_particles(cx, cy, color, n=14):
    for _ in range(n):
        ang = np.random.uniform(0, 2 * np.pi)
        spd = np.random.uniform(2.0, 7.0)
        particles.append({
            "x": float(cx), "y": float(cy),
            "vx": math.cos(ang) * spd, "vy": math.sin(ang) * spd,
            "life": 1.0, "color": color,
        })


def hud(frame, text, pos, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def hit_pad(pad, velocity=1.0):
    mixer.trigger(DRUM_SOUNDS[pad["name"]], velocity)
    flashes[pad["name"]] = 1.0
    spawn_particles(pad["x"], pad["y"], pad["color"])


# =====================================
# MAIN LOOP
# =====================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

        now = time.time()
        fingertips = []
        seen_tips = set()

        if results.hand_landmarks:
            for hi, hand in enumerate(results.hand_landmarks):
                pts = [(int(lm.x * W), int(lm.y * H)) for lm in hand]

                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (0, 180, 255), 2, cv2.LINE_AA)
                for (px, py) in pts:
                    cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)

                for tip in TRIGGER_TIPS:
                    key = (hi, tip)
                    seen_tips.add(key)
                    px, py = pts[tip]
                    fingertips.append((px, py))

                    # velocity from downward speed since last frame
                    vx, vy = prev_tip.get(key, (px, py))
                    dy = py - vy
                    velocity = float(np.clip(0.55 + dy / 45.0, 0.45, 1.0))
                    prev_tip[key] = (px, py)

                    # which pad is the tip over?
                    over = None
                    for pad in VISIBLE_PADS:
                        if (px - pad["x"]) ** 2 + (py - pad["y"]) ** 2 < PAD_R ** 2:
                            over = pad["name"]
                            break

                    # trigger only when a tip newly enters a pad (a strike)
                    if over and prev_inside.get(key) != over:
                        pad = next(p for p in VISIBLE_PADS if p["name"] == over)
                        hit_pad(pad, velocity)
                    prev_inside[key] = over

        # forget tips that disappeared
        for key in list(prev_inside):
            if key not in seen_tips:
                prev_inside.pop(key, None)
                prev_tip.pop(key, None)

        # ---- draw pads ----
        overlay = frame.copy()
        for pad in VISIBLE_PADS:
            flash = flashes.get(pad["name"], 0.0)
            base = pad["color"]
            col = tuple(int(c + (255 - c) * flash) for c in base)
            r = int(PAD_R + 18 * flash)
            cv2.circle(overlay, (pad["x"], pad["y"]), r, col, -1, cv2.LINE_AA)
            cv2.circle(frame, (pad["x"], pad["y"]), r, col, 4, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        for pad in VISIBLE_PADS:
            (tw, th), _ = cv2.getTextSize(pad["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            hud(frame, pad["name"], (pad["x"] - tw // 2, pad["y"] + 5), 0.8)
            hud(frame, f"[{pad['key']}]", (pad["x"] - 14, pad["y"] + 35), 0.55, (220, 220, 220), 1)
            flashes[pad["name"]] = max(0.0, flashes.get(pad["name"], 0.0) - 0.12)

        # ---- fingertip glow ----
        for (px, py) in fingertips:
            cv2.circle(frame, (px, py), 18, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 6, (0, 255, 255), -1, cv2.LINE_AA)

        # ---- particles ----
        alive = []
        for p in particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += 0.25
            p["life"] -= 0.04
            if p["life"] > 0:
                rr = int(7 * p["life"]) + 1
                c = tuple(int(ch * p["life"]) for ch in p["color"])
                cv2.circle(frame, (int(p["x"]), int(p["y"])), rr, c, -1, cv2.LINE_AA)
                alive.append(p)
        particles = alive

        # ---- HUD ----
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-3))
        fps_t = now
        cv2.rectangle(frame, (0, 0), (W, 60), (20, 20, 20), -1)
        hud(frame, "AI Virtual Drum Kit", (20, 42), 1.0, (0, 220, 255), 3)
        hud(frame, f"Vol: {int(mixer.master * 100)}%", (W - 320, 38), 0.7)
        hud(frame, f"FPS: {int(fps)}", (W - 150, 38), 0.7)

        cv2.imshow("AI Virtual Drum Kit", frame)

        # ---- keyboard ----
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("-"):
            mixer.master = max(0.0, mixer.master - 0.05)
        elif key in (ord("="), ord("+")):
            mixer.master = min(1.5, mixer.master + 0.05)
        elif key != 255:
            ch = chr(key)
            pad = next((p for p in PADS if p["key"] == ch), None)
            if pad:
                hit_pad(pad, 1.0)

cap.release()
cv2.destroyAllWindows()
mixer.stop()
