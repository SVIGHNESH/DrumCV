"""Shared drum synthesis + real-time mixer.

Used by both the live CV drum app (drum.py) and the auto-drummer agent
(drum_agent.py). All sounds are synthesized with numpy - no audio files.
"""

import threading
import numpy as np
import sounddevice as sd

SR = 44100
BLOCK = 256
_rng = np.random.default_rng(7)


def _norm(sig, peak=0.9):
    m = np.max(np.abs(sig))
    if m > 0:
        sig = sig / m * peak
    fade = min(int(SR * 0.005), len(sig))
    if fade:
        sig[-fade:] *= np.linspace(1, 0, fade)
    return sig.astype(np.float32)


def make_kick():
    n = int(SR * 0.45)
    t = np.arange(n) / SR
    freq = 50 + 110 * np.exp(-t * 35)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) * np.exp(-t * 7)
    sig += np.exp(-t * 200) * 0.6           # click attack
    return _norm(sig)


def make_snare():
    n = int(SR * 0.22)
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 22)
    noise = _rng.uniform(-1, 1, n) * np.exp(-t * 28)
    return _norm(0.5 * tone + 0.8 * noise)


def make_hihat(closed=True):
    dur = 0.05 if closed else 0.35
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = _rng.uniform(-1, 1, n)
    bright = np.diff(noise, prepend=0.0)     # cheap high-pass
    decay = 120 if closed else 9
    return _norm(bright * np.exp(-t * decay))


def make_tom():
    n = int(SR * 0.4)
    t = np.arange(n) / SR
    freq = 80 + 60 * np.exp(-t * 18)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    return _norm(np.sin(phase) * np.exp(-t * 9))


def make_clap():
    n = int(SR * 0.25)
    t = np.arange(n) / SR
    noise = _rng.uniform(-1, 1, n)
    env = np.zeros(n)
    for off in (0.0, 0.01, 0.02):           # 3 quick bursts
        s = int(off * SR)
        env[s:] += np.exp(-(t[:n - s]) * 60)
    env += np.exp(-t * 12) * 0.5
    bright = np.diff(noise, prepend=0.0)
    return _norm(bright * env)


def make_crash():
    n = int(SR * 1.1)
    t = np.arange(n) / SR
    noise = _rng.uniform(-1, 1, n)
    shimmer = np.zeros(n)
    for f in (3500, 5200, 7100, 9000):       # metallic partials
        shimmer += np.sin(2 * np.pi * f * t)
    bright = np.diff(noise, prepend=0.0)
    sig = (bright + 0.3 * shimmer) * np.exp(-t * 3.0)
    return _norm(sig)


class Mixer:
    """Polyphonic one-shot mixer over a sounddevice output stream."""

    MAX_VOICES = 32

    def __init__(self):
        self.playing = []
        self.lock = threading.Lock()
        self.master = 0.8
        self.stream = sd.OutputStream(
            samplerate=SR, channels=1, blocksize=BLOCK,
            dtype="float32", callback=self._callback)

    def _callback(self, outdata, frames, t, status):
        mix = np.zeros(frames, dtype=np.float32)
        with self.lock:
            keep = []
            for item in self.playing:
                buf, pos = item
                chunk = buf[pos:pos + frames]
                mix[:len(chunk)] += chunk
                item[1] += frames
                if item[1] < len(buf):
                    keep.append(item)
            self.playing = keep
        np.clip(mix * self.master, -1.0, 1.0, out=mix)
        outdata[:, 0] = mix

    def trigger(self, buf, velocity=1.0):
        with self.lock:
            if len(self.playing) >= self.MAX_VOICES:
                self.playing.pop(0)
            self.playing.append([buf * velocity, 0])

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()


# Built once on import (cheap) - the drum sample bank.
DRUM_SOUNDS = {
    "KICK":  make_kick(),
    "SNARE": make_snare(),
    "HAT":   make_hihat(closed=True),
    "OPEN":  make_hihat(closed=False),
    "TOM":   make_tom(),
    "CLAP":  make_clap(),
    "CRASH": make_crash(),
}
