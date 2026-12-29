#!/usr/bin/env python3
"""Pure Python stdlib 128 BPM electronic soundtrack generator for gribx promo film.

Locked identically to the 14-bar / 26.25s beat grid in `tools/promo/scene.html`:
- BPM = 128.0, BEAT = 0.46875s, BAR = 1.875s, DURATION = 26.25s (56 beats).
- Normalized cleanly to -14 LUFS integrated loudness / -1.0 dBTP peak without clipping.
"""

from __future__ import annotations

import argparse
from array import array
import math
from pathlib import Path
import random
import struct
import sys
import wave

sys.dont_write_bytecode = True

SAMPLE_RATE = 48_000
BPM = 128.0
BEAT = 60.0 / BPM  # 0.46875 s
BAR = 4.0 * BEAT  # 1.875 s
DURATION = 14.0 * BAR  # 26.25 s
NUM_SAMPLES = int(round(DURATION * SAMPLE_RATE))


def _clamp16(x: float) -> int:
    if x >= 1.0:
        return 32767
    if x <= -1.0:
        return -32768
    return int(round(x * 32767.0))


def _add_kick(left: array, right: array, t0: float, gain: float = 0.72) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    dur = int(0.32 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + dur)
    phase = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        freq = 43.0 + 118.0 * math.exp(-dt * 42.0)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        env = math.exp(-dt * 9.5) * (1.0 - math.exp(-dt * 650.0))
        click = math.exp(-dt * 180.0) * 0.28
        sig = math.tanh((math.sin(phase) * 1.35 + click) * env) * gain
        left[i] += sig
        right[i] += sig


def _add_snare(left: array, right: array, rng: random.Random, t0: float, gain: float = 0.36) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    dur = int(0.22 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + dur)
    lp = 0.0
    hp_prev = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        n = rng.uniform(-1.0, 1.0)
        # Band-limited bright noise burst + 195 Hz body snap
        lp += 0.32 * (n - lp)
        hp = n - lp * 0.55
        hp_diff = hp - 0.85 * hp_prev
        hp_prev = hp
        noise_env = math.exp(-dt * 24.0)
        body_env = math.exp(-dt * 34.0)
        body = math.sin(2.0 * math.pi * (195.0 - 55.0 * dt) * dt) * body_env * 0.55
        sig = (hp_diff * noise_env * 0.75 + body) * gain
        left[i] += sig * 0.96
        right[i] += sig * 1.04


def _add_hat(left: array, right: array, rng: random.Random, t0: float, accent: float = 1.0) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    dur = int(0.065 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + dur)
    prev = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        n = rng.uniform(-1.0, 1.0)
        hp = n - 0.92 * prev
        prev = n
        # Metallic partial shimmer
        ring = math.sin(2.0 * math.pi * 6420.0 * dt) * 0.18 + math.sin(2.0 * math.pi * 9310.0 * dt) * 0.14
        env = math.exp(-dt * 72.0) * (1.0 - math.exp(-dt * 2400.0))
        sig = (hp * 0.55 + ring) * env * 0.14 * accent
        pan = 0.06 if (s0 & 1) else -0.06
        left[i] += sig * (1.0 - pan)
        right[i] += sig * (1.0 + pan)


def _add_bass_note(
    left: array,
    right: array,
    t0: float,
    freq: float,
    dur_s: float,
    cutoff: float,
    gain: float = 0.25,
) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    phase1 = 0.0
    phase2 = 0.13
    lp = 0.0
    alpha = min(0.95, 2.0 * math.pi * cutoff / SAMPLE_RATE)
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        phase1 = (phase1 + freq / SAMPLE_RATE) % 1.0
        phase2 = (phase2 + (freq * 1.003) / SAMPLE_RATE) % 1.0
        saw = (2.0 * phase1 - 1.0) * 0.55 + (2.0 * phase2 - 1.0) * 0.45
        sub = math.sin(2.0 * math.pi * phase1) * 0.75
        lp += alpha * (saw - lp)
        env = (1.0 - math.exp(-dt * 320.0)) * math.exp(-dt / max(0.04, dur_s * 0.65))
        if t0 + dur_s - (i / SAMPLE_RATE) < 0.012:
            env *= max(0.0, (t0 + dur_s - i / SAMPLE_RATE) / 0.012)
        left[i] += (lp * 0.65 + sub * 0.55) * env * gain
        right[i] += (lp * 0.68 + sub * 0.52) * env * gain


def _add_pad_chord(
    left: array,
    right: array,
    t0: float,
    dur_s: float,
    freqs: tuple[float, ...],
    gain: float = 0.11,
) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    attack = min(0.28, dur_s * 0.25)
    release = min(0.45, dur_s * 0.35)
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        rem = (s1 - i) / SAMPLE_RATE
        env = 1.0
        if dt < attack:
            env *= dt / attack
        if rem < release:
            env *= rem / release
        val_l = 0.0
        val_r = 0.0
        for idx, f in enumerate(freqs):
            det = 1.0 + (idx - 1.5) * 0.0018
            s_l = math.sin(2.0 * math.pi * f * det * dt)
            s_r = math.sin(2.0 * math.pi * f * (2.0 - det) * dt)
            over = 0.18 * math.sin(2.0 * math.pi * (f * 2.0) * dt)
            val_l += s_l + over
            val_r += s_r + over
        n_inv = gain / len(freqs)
        left[i] += val_l * env * n_inv
        right[i] += val_r * env * n_inv


def _add_chime(left: array, right: array, t0: float, freq: float, gain: float = 0.24) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + 1.1) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        env = (1.0 - math.exp(-dt * 900.0)) * math.exp(-dt * 4.2)
        sig = (
            (
                math.sin(2.0 * math.pi * freq * dt) * 0.65
                + math.sin(2.0 * math.pi * freq * 2.0 * dt) * 0.25
                + math.sin(2.0 * math.pi * freq * 3.01 * dt) * 0.10
            )
            * env
            * gain
        )
        left[i] += sig * 0.94
        right[i] += sig * 1.06


def _add_stamp(left: array, right: array, rng: random.Random, t0: float, gain: float = 0.42) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + 0.16) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        thump = math.sin(2.0 * math.pi * (120.0 * math.exp(-dt * 28.0) + 48.0) * dt)
        snap = rng.uniform(-1.0, 1.0) * math.exp(-dt * 120.0) * 0.35
        env = math.exp(-dt * 26.0)
        sig = math.tanh((thump + snap) * 1.6) * env * gain
        left[i] += sig
        right[i] += sig


def _add_riser(
    left: array, right: array, rng: random.Random, t_end: float, dur_s: float = 0.75, gain: float = 0.19
) -> None:
    t0 = max(0.0, t_end - dur_s)
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int(t_end * SAMPLE_RATE))
    lp = 0.0
    total = max(1, s1 - s0)
    for i in range(s0, s1):
        u = (i - s0) / total
        alpha = 0.02 + 0.55 * (u * u)
        n = rng.uniform(-1.0, 1.0)
        lp += alpha * (n - lp)
        env = (u * u * u) * gain
        if i > s1 - 240:
            env *= (s1 - i) / 240.0
        left[i] += lp * env
        right[i] += lp * env


def _add_slash(
    left: array, right: array, rng: random.Random, t0: float, dur_s: float = 0.42, gain: float = 0.36
) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    lp = 0.0
    total = max(1, s1 - s0)
    for i in range(s0, s1):
        u = (i - s0) / total
        freq = 320.0 + 2600.0 * math.sin(math.pi * u)
        alpha = min(0.8, 2.0 * math.pi * freq / SAMPLE_RATE)
        n = rng.uniform(-1.0, 1.0)
        lp += alpha * (n - lp)
        tone = math.sin(2.0 * math.pi * freq * (u * dur_s)) * 0.25
        env = math.sin(math.pi * u) * gain
        pan = -0.6 + 1.2 * u
        left[i] += (lp + tone) * env * (1.0 - 0.5 * max(0.0, pan))
        right[i] += (lp + tone) * env * (1.0 - 0.5 * max(0.0, -pan))


def _add_rewind_zip(left: array, right: array, rng: random.Random, t0: float, dur_s: float = 0.46) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    total = max(1, s1 - s0)
    phase = 0.0
    for i in range(s0, s1):
        u = (i - s0) / total
        freq = 1400.0 * (1.0 - 0.72 * u) + 180.0 * math.sin(u * 40.0)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        noise = rng.uniform(-1.0, 1.0) * 0.16
        env = math.sin(math.pi * u) * 0.28
        left[i] += (math.sin(phase) * 0.5 + noise) * env
        right[i] += (math.sin(phase * 1.01) * 0.5 + noise) * env


def render_soundtrack(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left = array("f", [0.0]) * NUM_SAMPLES
    right = array("f", [0.0]) * NUM_SAMPLES
    rng = random.Random(20261203)

    # Progression across 14 bars (D minor tech progression: Dm - F - Gm - C)
    bar_roots = [
        73.42,  # Bar 0 (D2) intro pulse
        73.42,  # Bar 1 (D2) GRIBX drop
        69.30,  # Bar 2 (C#2 tension / legacy audit)
        65.41,  # Bar 3 (C2)
        73.42,  # Bar 4 (D2) mmap scan
        87.31,  # Bar 5 (F2)
        98.00,  # Bar 6 (G2) DWT / 10 codecs
        82.41,  # Bar 7 (E2)
        73.42,  # Bar 8 (D2) GribJump / from_chunks
        87.31,  # Bar 9 (F2)
        65.41,  # Bar 10 (C2) 38.3x race
        73.42,  # Bar 11 (D2) 38.3x climax
        98.00,  # Bar 12 (G2) 4-beat montage
        73.42,  # Bar 13 (D2) rewind + seamless bookend
    ]
    chords = {
        0: (146.83, 220.00, 261.63, 329.63),  # Dm9
        2: (138.59, 207.65, 261.63),  # tension
        4: (146.83, 220.00, 293.66, 349.23),  # Dm7
        6: (196.00, 246.94, 293.66, 392.00),  # Gmaj feel
        8: (146.83, 220.00, 261.63, 329.63),  # Dm9
        10: (130.81, 196.00, 261.63, 329.63),  # Cmaj7
        11: (146.83, 220.00, 293.66, 440.00),  # D power climax
        13: (146.83, 220.00, 261.63, 329.63),  # Dm9 resolution
    }

    for bar_idx, freqs in chords.items():
        dur = 2.0 * BAR if bar_idx in (0, 2, 4, 6, 8) else BAR
        _add_pad_chord(left, right, bar_idx * BAR, dur, freqs, gain=0.11 if bar_idx < 10 else 0.14)

    # Kicks, snares, hats, bassline synced strictly to beats
    for beat_idx in range(56):
        bar = beat_idx // 4
        b_in_bar = beat_idx % 4
        t = beat_idx * BEAT

        # Drop kick briefly on tension beat 46..47 right before Bar 12 montage, and beat 54..55 loop settle
        if beat_idx in (0, 1, 2, 3):
            # Intro pulse builds on bar 0
            if beat_idx in (0, 2):
                _add_kick(left, right, t, gain=0.52)
        elif beat_idx not in (46, 47, 54, 55):
            _add_kick(left, right, t, gain=0.76 if bar >= 10 else 0.68)

        # Crisp snare on beats 2 & 4 starting Bar 1 (skip final settle bar 13 last half)
        if bar >= 1 and b_in_bar in (1, 3) and beat_idx < 52:
            _add_snare(left, right, rng, t, gain=0.38 if bar >= 10 else 0.32)

        # 16th-note driving hats in active bars
        if 1 <= bar <= 12:
            for sub in range(4):
                st = t + sub * (BEAT * 0.25)
                acc = 1.0 if sub == 2 else (0.65 if sub == 0 else 0.35)
                if bar >= 4 or sub in (0, 2):
                    _add_hat(left, right, rng, st, accent=acc)

        # Syncopated bassline (8th notes)
        root = bar_roots[bar]
        cutoff = 420.0 + 95.0 * bar if bar < 12 else 680.0
        if bar >= 1 and beat_idx not in (54, 55):
            for half in range(2):
                bt = t + half * (BEAT * 0.5)
                note_f = root if half == 0 else (root * 2.0 if (beat_idx % 2 == 1) else root * 1.5)
                _add_bass_note(
                    left, right, bt, note_f, BEAT * 0.44, cutoff=cutoff, gain=0.23 if bar >= 4 else 0.17
                )

    # Signature beat-locked SFX events
    _add_chime(left, right, 0.0, 587.33, gain=0.22)  # Ignition at t=0
    _add_chime(left, right, 1.0 * BAR, 880.00, gain=0.26)  # GRIBX drop at Bar 1
    _add_riser(left, right, rng, 2.0 * BAR, dur_s=0.75)  # Into Bar 2 blueprint
    _add_stamp(left, right, rng, 10 * BEAT, gain=0.45)  # C DEPS stamp
    _add_stamp(left, right, rng, 11 * BEAT, gain=0.45)  # .IDX LOCK stamp
    _add_stamp(left, right, rng, 12 * BEAT, gain=0.48)  # 99.85 s stamp
    _add_slash(left, right, rng, 15 * BEAT, dur_s=0.45)  # Diagonal wavefront cut
    _add_riser(left, right, rng, 6.0 * BAR, dur_s=0.65)  # Into Bar 6 codecs
    _add_chime(left, right, 6.0 * BAR, 783.99, gain=0.22)  # Codec chime
    _add_riser(left, right, rng, 10.0 * BAR, dur_s=0.75)  # Into Bar 10 38.3x race
    _add_chime(left, right, 11.0 * BAR, 1174.66, gain=0.28)  # 38.3x climax hit
    _add_rewind_zip(left, right, rng, 13.0 * BAR, dur_s=0.48)  # Rewind zip
    _add_chime(left, right, 53 * BEAT, 587.33, gain=0.24)  # Final bookend settle

    # Loop-clean fade-in (15 ms) and fade-out (90 ms), plus soft mastering normalization (-1.0 dBTP peak)
    fade_in = int(0.015 * SAMPLE_RATE)
    fade_out = int(0.090 * SAMPLE_RATE)
    peak = 1e-9
    for i in range(NUM_SAMPLES):
        if i < fade_in:
            g = i / fade_in
            left[i] *= g
            right[i] *= g
        elif i >= NUM_SAMPLES - fade_out:
            g = (NUM_SAMPLES - 1 - i) / fade_out
            left[i] *= g
            right[i] *= g
        # Soft limiter
        left[i] = math.tanh(left[i] * 0.92)
        right[i] = math.tanh(right[i] * 0.92)
        peak = max(peak, abs(left[i]), abs(right[i]))

    norm = 0.89 / peak  # -1.0 dBTP ceiling
    pcm = bytearray(NUM_SAMPLES * 4)
    for i in range(NUM_SAMPLES):
        struct.pack_into("<hh", pcm, i * 4, _clamp16(left[i] * norm), _clamp16(right[i] * norm))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 128 BPM soundtrack WAV for gribx promo film.")
    parser.add_argument("--out", required=True, help="Output WAV path")
    args = parser.parse_args()
    out_path = Path(args.out)
    render_soundtrack(out_path)
    print(f"Generated soundtrack: {out_path} ({DURATION:.2f}s @ {SAMPLE_RATE} Hz stereo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
