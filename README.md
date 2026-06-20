# AI Virtual Drum Kit

Play drums in the air with your hands. Uses your webcam + MediaPipe hand
tracking, with synthesized percussion (numpy + sounddevice). Your index and
middle fingertips act as drumsticks — strike a pad to trigger it.

## Features
- 6 on-screen pads: Crash, Closed Hat, Open Hat, Tom, Snare, Clap (+ Kick on key `0`)
- All sounds synthesized in numpy — no audio files needed
- Polyphonic mixer: overlapping hits ring out naturally
- Velocity-sensitive: faster downward strikes hit harder
- Hand skeleton overlay, pad flash, particle bursts, HUD

## Requirements
- Python 3.9+
- A webcam
- **PortAudio** system library (needed by `sounddevice`):
  - Arch: `sudo pacman -S portaudio`
  - Debian/Ubuntu: `sudo apt install libportaudio2`
  - macOS: `brew install portaudio`
  - Windows: bundled with the wheel — nothing to install

## Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python drum.py
```

The MediaPipe hand model (`hand_landmarker.task`) downloads automatically on
first run.

## Camera selection
Auto-detects the first working camera. Force one with:
```bash
CAMERA_INDEX=1 python drum.py     # Windows: set CAMERA_INDEX=1
```

## Controls
| Key     | Action                |
|---------|-----------------------|
| `1`-`6` | Trigger pads          |
| `0`     | Kick drum             |
| `-` `=` | Volume down / up      |
| `q`     | Quit                  |

To re-hit a pad with your hand, move the fingertip out and strike again
(triggering happens on entry, like a real drum hit).
