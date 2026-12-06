"""v2.0 Studio-Grade Acoustic & Orchestral DSP Instruments (NumPy + SciPy).

Features:
- Two-stage coupled-string piano decay + wooden soundboard resonance + felt hammer intimacy
- Expressive Solo Violin & Chinese Erhu with formant body resonance, messa di voce bow swell & portamento slides
- Multi-rank Cathedral Pipe Organ for Zimmer-style cinematic depth
- Guzheng plucked dispersion with bridge brilliance & wooden body
- Dizi bamboo flute with chiff breath, portamento & delayed vibrato
- 6-voice stereo Orchestral Strings Ensemble, Solo Cello, French Horn, Nylon Guitar, Ethereal Pad, Epic Percussion
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt

BUILTIN_INSTRUMENTS: Dict[str, Tuple[str, str]] = {
    "concert_piano": ("音乐会三角钢琴 (双阶段共鸣)", "钢琴 / 久石让 / 治愈"),
    "felt_piano": ("柔音毛毡钢琴 (坂本龙一质感)", "新古典 / 坂本龙一"),
    "solo_violin": ("独奏小提琴 (滑音+弓压呼吸)", "新古典 / 电影感"),
    "solo_cello": ("独奏大提琴 (深沉木质共鸣)", "管弦乐 / 坂本龙一"),
    "strings_ensemble": ("管弦乐弦乐群 (6声部宽立体声)", "管弦乐 / 电影感"),
    "guzheng": ("古筝 (刮奏泛音+桐木箱体)", "古风 / 民乐"),
    "erhu": ("二胡 (真实滑音+深情揉弦)", "古风 / 民乐主奏"),
    "dizi": ("竹笛 / 箫 (气声起音+延迟颤音)", "古风 / 民乐主奏"),
    "french_horn": ("圆号 / 史诗铜管群", "管弦乐 / 汉斯·季默"),
    "pipe_organ": ("管风琴 / 史诗深沉低频", "电影感 / 星际穿越"),
    "nylon_guitar": ("尼龙指弹吉他", "轻音乐 / 民谣"),
    "ethereal_pad": ("空灵电影氛围铺底", "电影感 / 氛围"),
    "epic_percussion": ("史诗打击 / 中国大鼓 / 定音鼓", "打击乐"),
}


def midi_to_hz(midi_pitch: float) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0))


def _bandpass(sig: np.ndarray, low_hz: float, high_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    lo = max(20.0, min(low_hz, nyq * 0.90)) / nyq
    hi = max(lo + 0.01, min(high_hz, nyq * 0.95)) / nyq
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _lowpass(sig: np.ndarray, cutoff_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    fc = max(30.0, min(cutoff_hz, nyq * 0.95)) / nyq
    sos = butter(order, fc, btype="lowpass", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _highpass(sig: np.ndarray, cutoff_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    fc = max(20.0, min(cutoff_hz, nyq * 0.92)) / nyq
    sos = butter(order, fc, btype="highpass", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    p = max(-1.0, min(1.0, pan))
    angle = (p + 1.0) * (np.pi * 0.25)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.stack([left, right], axis=-1).astype(np.float32)


def _apply_release(sig: np.ndarray, hold_samples: int, release_samples: int) -> np.ndarray:
    n = sig.shape[0]
    if hold_samples >= n:
        return sig
    env = np.ones(n, dtype=np.float32)
    rel_len = min(release_samples, n - hold_samples)
    if rel_len > 0:
        t = np.linspace(0.0, 1.0, rel_len, dtype=np.float32)
        env[hold_samples : hold_samples + rel_len] = (0.5 * (1.0 + np.cos(np.pi * t))) ** 1.45
    if hold_samples + rel_len < n:
        env[hold_samples + rel_len :] = 0.0
    if sig.ndim == 2:
        return sig * env[:, None]
    return sig * env


def _build_pitch_glide(
    f0: float,
    t: np.ndarray,
    slide_from: Optional[int],
    default_scoop_cents: float = 0.0,
    glide_tau: float = 0.048,
) -> np.ndarray:
    """Create natural expressive pitch glide curve (portamento from slide_from or subtle scoop)."""
    if slide_from is not None:
        f_start = midi_to_hz(slide_from)
        ratio = np.clip(f_start / max(20.0, f0), 0.5, 2.0)
        return 1.0 + (ratio - 1.0) * np.exp(-t / max(0.025, glide_tau))
    if abs(default_scoop_cents) > 0.1:
        ratio = 2.0 ** (default_scoop_cents / 1200.0)
        return 1.0 + (ratio - 1.0) * np.exp(-t / 0.036)
    return np.ones_like(t, dtype=np.float32)


def _messa_di_voce(t: np.ndarray, dur_sec: float, atk_sec: float) -> np.ndarray:
    """Expressive human bow/breath dynamic arc: smooth swell in, emotional peak, gentle taper."""
    env = np.ones_like(t, dtype=np.float32)
    atk = np.clip(t / max(0.015, atk_sec), 0.0, 1.0) ** 1.25
    # Subtle expressive swell across sustained phrase (peaks ~45% through note)
    progress = np.clip(t / max(0.15, dur_sec), 0.0, 1.0)
    swell = 0.84 + 0.24 * np.sin(np.pi * (progress ** 0.85))
    return (env * atk * swell).astype(np.float32)


def _synth_piano(
    pitch: int, dur_sec: float, velocity: int, sr: int, felt: bool = False
) -> np.ndarray:
    """v2.0 Concert Grand & Sakamoto Felt Piano:
    - Real two-stage coupled-string decay (prompt sound + singing aftersound)
    - Wooden spruce soundboard resonance body
    - Authentic felt hammer thump & mechanical intimacy on felt_piano
    - Natural keyboard stereo width + sympathetic octave bloom
    """
    f0 = midi_to_hz(pitch)
    vel = max(0.06, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.42

    # Two-stage piano decay: fast prompt decay + long warm singing aftersound
    tau_after = max(0.95, min(6.8, 5.2 * ((60.0 / max(26.0, float(pitch))) ** 1.2)))
    tau_prompt = tau_after * 0.22
    if felt:
        tau_after *= 0.88

    release_sec = 0.72 if not felt else 0.92
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    B = 0.000095 * (2.0 ** ((pitch - 60) / 22.0))
    max_harm = 12 if not felt else 6
    brightness = (0.38 + 0.92 * (vel ** 1.2)) * (0.48 if felt else 1.0)

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)
    key_pan = float(np.clip((pitch - 60) / 42.0, -0.38, 0.38))

    for k in range(1, max_harm + 1):
        fk = f0 * k * np.sqrt(1.0 + B * k * k)
        if fk >= sr * 0.44:
            break
        roll = (1.0 / (k ** (1.32 if not felt else 2.05))) * (brightness ** (0.36 * (k - 1)))
        if k == 2:
            roll *= 0.82
        elif k == 3:
            roll *= 0.56
        elif k == 4:
            roll *= 0.42

        # Coupled-string dual exponential decay (prompt + aftersound)
        k_scale = 1.0 + 0.44 * ((k - 1) ** 1.32)
        env = 0.58 * np.exp(-t / (tau_prompt / k_scale)) + 0.42 * np.exp(-t / (tau_after / (1.0 + 0.25 * (k - 1))))

        # Triple-string subtle chorus beating (gives real acoustic warmth!)
        det_a = 1.00042 if (k % 2 == 1) else 0.99958
        det_b = 0.99974 if (k % 2 == 1) else 1.00026
        ph0 = (k * 1.31 + pitch * 0.27) % (2.0 * np.pi)
        w1 = np.sin(2.0 * np.pi * fk * t + ph0)
        w2 = np.sin(2.0 * np.pi * fk * det_a * t + ph0 * 0.6)
        w3 = np.sin(2.0 * np.pi * fk * det_b * t + ph0 * 1.3)

        left += (0.46 * w1 + 0.34 * w2 + 0.20 * w3) * env * roll
        right += (0.46 * w1 + 0.20 * w2 + 0.34 * w3) * env * roll

    # Soft hammer attack envelope
    atk_sec = 0.0035 if not felt else 0.013
    atk_n = max(16, int(atk_sec * sr))
    atk_env = np.linspace(0.0, 1.0, atk_n, dtype=np.float32) ** (0.65 if not felt else 0.95)
    left[:atk_n] *= atk_env
    right[:atk_n] *= atk_env

    # Authentic acoustic hammer/felt wood transient
    rng = np.random.default_rng(pitch * 101 + velocity * 7)
    n_len = min(n_samples, int(0.045 * sr))
    raw_n = rng.standard_normal(n_len).astype(np.float32)
    if felt:
        # Intimate Nils Frahm / Sakamoto soft felt thud (warm woody 90-380 Hz)
        thump = _bandpass(raw_n, 85.0, 390.0, sr, order=2)
        thump *= np.exp(-np.arange(n_len, dtype=np.float32) / (0.011 * sr)) * (0.20 * (0.35 + 0.65 * vel))
        left[:n_len] += thump
        right[:n_len] += thump
    else:
        click = _bandpass(raw_n, 550.0, 2400.0, sr, order=2)
        click *= np.exp(-np.arange(n_len, dtype=np.float32) / (0.0055 * sr)) * (0.075 * vel_curve)
        left[:n_len] += click
        right[:n_len] += click

    # Spruce soundboard warm chest body resonance (130-320 Hz gentle richness)
    mono_body = _bandpass(0.5 * (left + right), 130.0, 340.0, sr, order=2) * (0.22 if felt else 0.14)
    left = left + mono_body
    right = right + mono_body

    if felt:
        # Silky felt-cloth high rolloff
        fc = 1400.0 + 2100.0 * vel
        left = _lowpass(left, fc, sr, order=2)
        right = _lowpass(right, fc, sr, order=2)

    stereo = np.stack([left, right], axis=-1)
    angle = (key_pan + 1.0) * (np.pi * 0.25)
    stereo[:, 0] *= float(np.cos(angle) * 1.38)
    stereo[:, 1] *= float(np.sin(angle) * 1.38)

    hold_samples = int(dur_sec * sr)
    stereo = _apply_release(stereo, hold_samples, int(release_sec * sr))
    return (stereo * (0.36 * vel_curve)).astype(np.float32)


def _synth_solo_violin(
    pitch: int,
    dur_sec: float,
    velocity: int,
    sr: int,
    slide_from: Optional[int] = None,
) -> np.ndarray:
    """Expressive Solo Violin (Sakamoto / Einaudi / Max Richter / Hisaishi):
    - Stradivarius body formant modeling (275 Hz air, 510 Hz main wood, 2500 Hz bridge hill)
    - Smooth portamento legato slide + delayed singing vibrato (5.6 Hz)
    - Messa di voce bow swell + realistic subtle rosin texture
    """
    f0 = midi_to_hz(pitch)
    vel = max(0.10, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.18

    release_sec = 0.28
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    glide = _build_pitch_glide(f0, t, slide_from, default_scoop_cents=-10.0, glide_tau=0.055)
    vib_depth = np.clip((t - 0.16) / 0.30, 0.0, 1.0)
    vib = 1.0 + 0.0075 * vib_depth * np.sin(2.0 * np.pi * 5.6 * t)
    inst_freq = f0 * glide * vib
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)

    sig = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 14):
        fk = f0 * k
        if fk >= sr * 0.42:
            break
        # Violin acoustic formant curve: warm A0/B1 wood + singing 2.2-3.2kHz bridge hill
        formant = 1.0
        if 240 <= fk <= 580:
            formant *= 1.38
        elif 1900 <= fk <= 3300:
            formant *= 1.28
        elif fk > 4800:
            formant *= 0.55
        w = (formant / (k ** 1.06)) * ((0.58 + 0.45 * vel) ** (0.25 * (k - 1)))
        sig += w * np.sin(phase * k + 0.18 * k)

    atk_sec = min(0.14, max(0.045, dur_sec * 0.22))
    env = _messa_di_voce(t, dur_sec, atk_sec)
    # Subtle amplitude vibrato coupled with pitch vibrato
    env *= (1.0 + 0.06 * vib_depth * np.sin(2.0 * np.pi * 5.6 * t + 0.5))

    # Realistic delicate bow-hair rosin air
    rng = np.random.default_rng(pitch * 211 + velocity)
    rosin = _bandpass(rng.standard_normal(n_samples).astype(np.float32), 1800.0, 5800.0, sr, order=2)
    rosin_env = np.exp(-t / 0.06) * 0.055 + 0.016 * env

    mono = _lowpass(sig * env + rosin * rosin_env, 3200.0 + 2600.0 * vel, sr, order=2)
    hold_samples = int(dur_sec * sr)
    mono = _apply_release(mono, hold_samples, int(release_sec * sr))
    return _pan_stereo(mono * (0.31 * vel_curve), pan=-0.16)


def _synth_erhu(
    pitch: int,
    dur_sec: float,
    velocity: int,
    sr: int,
    slide_from: Optional[int] = None,
) -> np.ndarray:
    """Chinese Erhu (二胡): soulful sliding portamento, wide singing vibrato & python-skin formants."""
    f0 = midi_to_hz(pitch)
    vel = max(0.10, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.15

    release_sec = 0.24
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    # Signature Erhu expressive upward slide (上滑音) or explicit legato portamento!
    glide = _build_pitch_glide(f0, t, slide_from, default_scoop_cents=-42.0, glide_tau=0.072)
    # Expressive delayed Chinese vibrato (揉弦 — wider & deeply vocal)
    vib_depth = np.clip((t - 0.14) / 0.26, 0.0, 1.0)
    vib_lfo = np.sin(2.0 * np.pi * 5.3 * t)
    vib = 1.0 + 0.0125 * vib_depth * vib_lfo
    phase = 2.0 * np.pi * np.cumsum(f0 * glide * vib) / float(sr)

    sig = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 13):
        fk = f0 * k
        if fk >= sr * 0.42:
            break
        # Characteristic Erhu vocal-like singing formants (~680 Hz, ~1350 Hz, ~2700 Hz)
        f_boost = 1.0
        if 520 <= fk <= 920:
            f_boost = 1.55
        elif 1150 <= fk <= 1750:
            f_boost = 1.42
        elif 2400 <= fk <= 3200:
            f_boost = 1.18
        elif fk < 320:
            f_boost = 0.72
        w = (f_boost / (k ** 1.05)) * ((0.60 + 0.42 * vel) ** (0.24 * (k - 1)))
        sig += w * np.sin(phase * k)

    atk_sec = min(0.13, max(0.05, dur_sec * 0.22))
    env = _messa_di_voce(t, dur_sec, atk_sec)
    env *= (1.0 + 0.09 * vib_depth * vib_lfo)

    # Delicate bow friction
    rng = np.random.default_rng(pitch * 241 + velocity)
    bow_n = _bandpass(rng.standard_normal(n_samples).astype(np.float32), 1400.0, 4800.0, sr, order=2)
    mono = _lowpass(sig * env + bow_n * (0.022 * env + 0.045 * np.exp(-t / 0.05)), 3000.0 + 2200.0 * vel, sr, order=2)

    # Add focused singing resonance body
    body = _bandpass(mono, 600.0, 1800.0, sr, order=2) * 0.32
    mono = mono + body

    hold_samples = int(dur_sec * sr)
    mono = _apply_release(mono, hold_samples, int(release_sec * sr))
    return _pan_stereo(mono * (0.30 * vel_curve), pan=0.06)


def _synth_guzheng(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Chinese Guzheng (古筝): sparkling plucked string + subtle pitch shimmer + paulownia wooden body."""
    f0 = midi_to_hz(pitch)
    vel = max(0.1, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.25

    decay = max(1.2, min(4.6, 3.4 * ((60.0 / max(36.0, float(pitch))) ** 0.85)))
    release_sec = 0.75
    total_sec = max(dur_sec, 0.5) + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    pitch_bend = 1.0 + 0.0072 * vel * np.exp(-t / 0.038)
    vib_env = np.clip((t - 0.22) / 0.35, 0.0, 1.0)
    vibrato = 1.0 + 0.0022 * vib_env * np.sin(2.0 * np.pi * 4.7 * t)
    inst_phase_base = 2.0 * np.pi * f0 * np.cumsum(pitch_bend * vibrato) / float(sr)

    sig_l = np.zeros(n_samples, dtype=np.float32)
    sig_r = np.zeros(n_samples, dtype=np.float32)
    pick_pos = 0.17

    for k in range(1, 15):
        fk = f0 * k
        if fk >= sr * 0.44:
            break
        comb = abs(np.sin(k * np.pi * pick_pos)) + 0.15
        amp = (comb / (k ** 1.12)) * ((0.55 + 0.7 * vel) ** (0.28 * (k - 1)))
        tau = decay / (1.0 + 0.35 * ((k - 1) ** 1.25))
        env = np.exp(-t / tau)
        phase = inst_phase_base * k * (1.0 + 0.00018 * k * k)
        w = np.sin(phase) * env * amp
        if k % 2 == 0:
            sig_l += w * 0.57
            sig_r += w * 0.43
        else:
            sig_l += w * 0.43
            sig_r += w * 0.57

    rng = np.random.default_rng(pitch * 131 + velocity)
    p_len = min(n_samples, int(0.018 * sr))
    pluck = rng.standard_normal(p_len).astype(np.float32)
    pluck *= np.exp(-np.arange(p_len, dtype=np.float32) / (0.0028 * sr))
    pluck = _bandpass(pluck, 1800.0, 6200.0, sr, order=2) * (0.21 * vel_curve)
    sig_l[:p_len] += pluck
    sig_r[:p_len] += pluck

    atk = max(12, int(0.0025 * sr))
    ramp = np.linspace(0.0, 1.0, atk, dtype=np.float32)
    sig_l[:atk] *= ramp
    sig_r[:atk] *= ramp

    body = _bandpass(0.5 * (sig_l + sig_r), 180.0, 520.0, sr, order=2) * 0.28
    stereo = np.stack([sig_l + body, sig_r + body], axis=-1)

    hold_samples = int(max(dur_sec, 0.55) * sr)
    stereo = _apply_release(stereo, hold_samples, int(release_sec * sr))
    return (stereo * (0.40 * vel_curve)).astype(np.float32)


def _synth_dizi(
    pitch: int,
    dur_sec: float,
    velocity: int,
    sr: int,
    slide_from: Optional[int] = None,
) -> np.ndarray:
    """Chinese Bamboo Flute / Xiao (竹笛 / 箫): breath chiff + legato slide + lyrical vibrato."""
    f0 = midi_to_hz(pitch)
    vel = max(0.12, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.15

    release_sec = 0.26
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    vib_depth = np.clip((t - 0.16) / 0.28, 0.0, 1.0)
    vib_lfo = np.sin(2.0 * np.pi * 5.2 * t)
    glide = _build_pitch_glide(f0, t, slide_from, default_scoop_cents=-24.0, glide_tau=0.042)
    inst_freq = f0 * glide * (1.0 + 0.0085 * vib_depth * vib_lfo)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)

    harm_weights = [1.0, 0.44 * (0.6 + 0.5 * vel), 0.19 * vel, 0.075 * vel, 0.03 * vel]
    tone = np.zeros(n_samples, dtype=np.float32)
    for idx, w in enumerate(harm_weights, start=1):
        if f0 * idx >= sr * 0.44:
            break
        tone += w * np.sin(phase * idx)

    amp_env = _messa_di_voce(t, dur_sec, min(0.085, max(0.04, dur_sec * 0.18)))
    amp_env *= (1.0 + 0.07 * vib_depth * vib_lfo)
    tone *= amp_env

    rng = np.random.default_rng(pitch * 173 + velocity)
    raw_noise = rng.standard_normal(n_samples).astype(np.float32)
    breath = _bandpass(raw_noise, max(500.0, f0 * 0.85), min(6800.0, f0 * 4.5 + 1800.0), sr, order=2)
    chiff_env = np.exp(-t / 0.045) * 0.15 + 0.040 * amp_env
    mono = tone + breath * chiff_env

    hold_samples = int(dur_sec * sr)
    mono = _apply_release(mono, hold_samples, int(release_sec * sr))
    return _pan_stereo(mono * (0.33 * vel_curve), pan=0.05)


def _synth_strings_ensemble(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Lush 6-voice Stereo Orchestral Strings Ensemble with expressive bow swell."""
    f0 = midi_to_hz(pitch)
    vel = max(0.1, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.2

    release_sec = 0.52
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    voices = [
        (-8.5, -0.68, 5.1, 0.2),
        (-4.0, -0.36, 5.4, 1.4),
        (-1.2, -0.10, 4.9, 2.7),
        (1.5, 0.12, 5.3, 3.8),
        (4.5, 0.38, 5.0, 5.0),
        (8.8, 0.68, 5.5, 0.9),
    ]

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)
    vib_env = np.clip((t - 0.20) / 0.38, 0.0, 1.0)

    for cents, v_pan, v_rate, v_ph in voices:
        vf = f0 * (2.0 ** (cents / 1200.0))
        vib = 1.0 + 0.0045 * vib_env * np.sin(2.0 * np.pi * v_rate * t + v_ph)
        ph = 2.0 * np.pi * vf * np.cumsum(vib) / float(sr)
        voice_sig = np.zeros(n_samples, dtype=np.float32)
        for k in range(1, 11):
            if vf * k >= sr * 0.42:
                break
            w = (1.0 / (k ** 1.18)) * ((0.56 + 0.46 * vel) ** (0.28 * (k - 1)))
            voice_sig += w * np.sin(ph * k + v_ph * k * 0.37)

        angle = (v_pan + 1.0) * (np.pi * 0.25)
        left += voice_sig * np.cos(angle)
        right += voice_sig * np.sin(angle)

    left /= len(voices)
    right /= len(voices)

    atk_sec = min(0.28, max(0.06, dur_sec * 0.28))
    env = _messa_di_voce(t, dur_sec, atk_sec)

    cutoff = 1750.0 + 2750.0 * vel
    left = _lowpass(left * env, cutoff, sr, order=2)
    right = _lowpass(right * env, cutoff, sr, order=2)

    stereo = np.stack([left, right], axis=-1)
    hold_samples = int(dur_sec * sr)
    stereo = _apply_release(stereo, hold_samples, int(release_sec * sr))
    return (stereo * (0.40 * vel_curve)).astype(np.float32)


def _synth_solo_cello(
    pitch: int,
    dur_sec: float,
    velocity: int,
    sr: int,
    slide_from: Optional[int] = None,
) -> np.ndarray:
    """Warm Solo Cello with woody body formants, legato slide & expressive bow swell."""
    f0 = midi_to_hz(pitch)
    vel = max(0.12, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.2

    release_sec = 0.32
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    glide = _build_pitch_glide(f0, t, slide_from, default_scoop_cents=-8.0 if dur_sec > 0.9 else 0.0, glide_tau=0.055)
    vib_env = np.clip((t - 0.16) / 0.30, 0.0, 1.0)
    vib = 1.0 + 0.0058 * vib_env * np.sin(2.0 * np.pi * 5.0 * t)
    ph = 2.0 * np.pi * f0 * np.cumsum(glide * vib) / float(sr)

    sig = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 13):
        fk = f0 * k
        if fk >= sr * 0.42:
            break
        body_boost = 1.42 if (105 <= fk <= 560) else 1.0
        w = body_boost / (k ** 1.12)
        sig += w * np.sin(ph * k)

    atk_sec = 0.042 if dur_sec < 0.7 else 0.13
    env = _messa_di_voce(t, dur_sec, atk_sec) if dur_sec >= 0.7 else np.minimum(1.0, (t / atk_sec) ** 1.1)

    atk_n = min(n_samples, max(24, int(atk_sec * sr)))
    rng = np.random.default_rng(pitch * 79 + velocity)
    rosin = _bandpass(rng.standard_normal(atk_n).astype(np.float32), 700.0, 2600.0, sr, order=2)
    sig[:atk_n] += rosin * (0.055 * vel) * np.linspace(1.0, 0.0, atk_n, dtype=np.float32)

    sig = _lowpass(sig * env, 1550.0 + 2100.0 * vel, sr, order=2)
    hold_samples = int(dur_sec * sr)
    sig = _apply_release(sig, hold_samples, int(release_sec * sr))
    return _pan_stereo(sig * (0.34 * vel_curve), pan=-0.14)


def _synth_french_horn(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Cinematic French Horn / Brass Section with dynamic harmonic bloom."""
    f0 = midi_to_hz(pitch)
    vel = max(0.12, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.25

    release_sec = 0.42
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    atk_base = min(0.18, max(0.05, dur_sec * 0.22))
    env_fund = _messa_di_voce(t, dur_sec, atk_base)

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    for det_cents, pan_v in ((-3.8, -0.28), (3.8, 0.28)):
        vf = f0 * (2.0 ** (det_cents / 1200.0))
        v_sig = np.zeros(n_samples, dtype=np.float32)
        for k in range(1, 10):
            fk = vf * k
            if fk >= sr * 0.42:
                break
            k_atk = atk_base * (1.0 + 0.45 * (k - 1))
            k_env = np.clip(t / max(0.02, k_atk), 0.0, 1.0) ** 1.5
            w = (1.0 / (k ** 1.08)) * ((0.52 + 0.55 * vel) ** (0.4 * (k - 1)))
            v_sig += w * k_env * np.sin(2.0 * np.pi * fk * t)
        angle = (pan_v + 1.0) * (np.pi * 0.25)
        left += v_sig * np.cos(angle)
        right += v_sig * np.sin(angle)

    left = _lowpass(left * env_fund * 0.5, 1250.0 + 1850.0 * vel, sr, order=2)
    right = _lowpass(right * env_fund * 0.5, 1250.0 + 1850.0 * vel, sr, order=2)

    stereo = np.stack([left, right], axis=-1)
    hold_samples = int(dur_sec * sr)
    stereo = _apply_release(stereo, hold_samples, int(release_sec * sr))
    return (stereo * (0.36 * vel_curve)).astype(np.float32)


def _synth_pipe_organ(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Cathedral Pipe Organ (Interstellar / Hans Zimmer massive warm sub + principal ranks)."""
    f0 = midi_to_hz(pitch)
    vel = max(0.12, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.15

    release_sec = 0.55
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    # Ranks: 16' sub-octave, 8' diapason, 4' octave, 2-2/3' twelfth, 2' super-octave
    ranks = [
        (0.5, 0.52),
        (1.0, 1.00),
        (2.0, 0.58 * vel),
        (3.0, 0.26 * vel),
        (4.0, 0.20 * vel),
        (6.0, 0.09 * vel),
    ]
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)
    for mult, w in ranks:
        fr = f0 * mult
        if fr < 26.0 or fr >= sr * 0.42:
            continue
        # Subtle pipe tuning spread between left & right organ facades
        left += w * np.sin(2.0 * np.pi * fr * 0.9994 * t + mult)
        right += w * np.sin(2.0 * np.pi * fr * 1.0006 * t + mult * 1.7)

    # Gentle wind-chest attack & breath
    atk_n = min(n_samples, max(48, int(0.11 * sr)))
    env = np.ones(n_samples, dtype=np.float32)
    env[:atk_n] = np.linspace(0.0, 1.0, atk_n, dtype=np.float32) ** 1.2

    rng = np.random.default_rng(pitch * 163 + velocity)
    air = _bandpass(rng.standard_normal(n_samples).astype(np.float32), 200.0, 2200.0, sr, order=2) * (0.015 * env)

    left = _lowpass(left * env + air, 1800.0 + 2400.0 * vel, sr, order=2)
    right = _lowpass(right * env + air, 1800.0 + 2400.0 * vel, sr, order=2)
    stereo = np.stack([left, right], axis=-1)
    hold_samples = int(dur_sec * sr)
    stereo = _apply_release(stereo, hold_samples, int(release_sec * sr))
    return (stereo * (0.28 * vel_curve)).astype(np.float32)


def _synth_nylon_guitar(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Warm Fingerpicked Nylon Acoustic Guitar."""
    f0 = midi_to_hz(pitch)
    vel = max(0.1, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.3

    decay = max(0.75, min(2.8, 2.2 * ((55.0 / max(36.0, float(pitch))) ** 0.8)))
    release_sec = 0.35
    total_sec = max(dur_sec, 0.35) + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    sig = np.zeros(n_samples, dtype=np.float32)
    pick_pos = 0.24
    for k in range(1, 10):
        fk = f0 * k
        if fk >= sr * 0.44:
            break
        comb = abs(np.sin(k * np.pi * pick_pos)) + 0.12
        amp = (comb / (k ** 1.45)) * ((0.55 + 0.5 * vel) ** (0.35 * (k - 1)))
        tau = decay / (1.0 + 0.5 * ((k - 1) ** 1.3))
        sig += amp * np.exp(-t / tau) * np.sin(2.0 * np.pi * fk * t)

    atk = max(16, int(0.004 * sr))
    sig[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)

    rng = np.random.default_rng(pitch * 53 + velocity)
    p_len = min(n_samples, int(0.015 * sr))
    pluck = _bandpass(rng.standard_normal(p_len).astype(np.float32), 400.0, 1900.0, sr, order=2)
    pluck *= np.exp(-np.arange(p_len, dtype=np.float32) / (0.003 * sr)) * (0.10 * vel)
    sig[:p_len] += pluck

    sig = _lowpass(sig, 2600.0 + 1600.0 * vel, sr, order=2)
    hold_samples = int(max(dur_sec, 0.4) * sr)
    sig = _apply_release(sig, hold_samples, int(release_sec * sr))
    return _pan_stereo(sig * (0.38 * vel_curve), pan=0.14)


def _synth_ethereal_pad(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Lush Evolving Cinematic / Neoclassical Atmospheric Pad."""
    f0 = midi_to_hz(pitch)
    vel = max(0.1, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.15

    release_sec = 0.95
    total_sec = dur_sec + release_sec
    n_samples = max(64, int(total_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    lfo_l = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.27 * t)
    lfo_r = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.31 * t + 1.5)

    left = (
        0.55 * np.sin(2.0 * np.pi * f0 * 0.9985 * t)
        + 0.25 * np.sin(2.0 * np.pi * f0 * 2.001 * t) * (0.6 + 0.4 * lfo_l)
        + 0.12 * np.sin(2.0 * np.pi * f0 * 1.498 * t)
        + 0.08 * np.sin(2.0 * np.pi * f0 * 3.002 * t) * lfo_l
    ).astype(np.float32)
    right = (
        0.55 * np.sin(2.0 * np.pi * f0 * 1.0015 * t + 0.7)
        + 0.25 * np.sin(2.0 * np.pi * f0 * 1.999 * t + 1.2) * (0.6 + 0.4 * lfo_r)
        + 0.12 * np.sin(2.0 * np.pi * f0 * 1.501 * t + 0.4)
        + 0.08 * np.sin(2.0 * np.pi * f0 * 2.998 * t + 2.0) * lfo_r
    ).astype(np.float32)

    atk_n = min(n_samples, max(64, int(min(0.45, dur_sec * 0.35) * sr)))
    env = np.ones(n_samples, dtype=np.float32)
    env[:atk_n] = np.linspace(0.0, 1.0, atk_n, dtype=np.float32) ** 1.5

    stereo = np.stack([left * env, right * env], axis=-1)
    hold_samples = int(dur_sec * sr)
    stereo = _apply_release(stereo, hold_samples, int(release_sec * sr))
    return (stereo * (0.26 * vel_curve)).astype(np.float32)


def _synth_epic_percussion(pitch: int, dur_sec: float, velocity: int, sr: int) -> np.ndarray:
    """Synthesized Taiko / Chinese Big Drum / Orchestral Timpani / Rim / Shaker / Crash."""
    vel = max(0.1, min(1.0, velocity / 127.0))
    vel_curve = vel ** 1.3
    rng = np.random.default_rng(pitch * 199 + velocity)

    if pitch <= 37:
        total_sec = 1.55
        n = int(total_sec * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        freq = 46.0 + 74.0 * np.exp(-t / 0.045)
        ph = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        body = (
            0.82 * np.sin(ph) * np.exp(-t / 0.40)
            + 0.28 * np.sin(ph * 1.58) * np.exp(-t / 0.16)
            + 0.14 * np.sin(ph * 2.13) * np.exp(-t / 0.09)
        )
        slap = _bandpass(rng.standard_normal(n).astype(np.float32), 180.0, 1600.0, sr, order=2)
        slap *= np.exp(-t / 0.022) * 0.34
        mono = np.tanh((body + slap) * 1.25) * (0.64 * vel_curve)
        return _pan_stereo(mono, pan=0.0)

    elif pitch in (38, 39, 40):
        total_sec = 0.45
        n = int(total_sec * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        wood = (
            np.sin(2.0 * np.pi * 420.0 * t) * np.exp(-t / 0.025)
            + 0.6 * np.sin(2.0 * np.pi * 780.0 * t) * np.exp(-t / 0.015)
        )
        snap = _bandpass(rng.standard_normal(n).astype(np.float32), 900.0, 5200.0, sr, order=2)
        snap *= np.exp(-t / 0.055) * 0.55
        mono = (wood * 0.55 + snap) * (0.48 * vel_curve)
        return _pan_stereo(mono, pan=-0.12)

    elif pitch in (42, 44, 46):
        total_sec = 0.18
        n = int(total_sec * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        sh = _highpass(rng.standard_normal(n).astype(np.float32), 4500.0, sr, order=2)
        env = np.sin(np.pi * np.clip(t / 0.09, 0.0, 1.0)) * np.exp(-t / 0.045)
        mono = sh * env * (0.20 * vel_curve)
        return _pan_stereo(mono, pan=0.22)

    elif pitch in (49, 51, 55, 57):
        total_sec = 3.0
        n = int(total_sec * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        noise_l = _highpass(rng.standard_normal(n).astype(np.float32), 2800.0, sr, order=2)
        noise_r = _highpass(rng.standard_normal(n).astype(np.float32), 2800.0, sr, order=2)
        metal = np.zeros(n, dtype=np.float32)
        for mf in (540.0, 811.0, 1183.0, 1790.0, 2610.0, 3940.0):
            metal += np.sin(2.0 * np.pi * mf * t) * np.exp(-t / 0.80)
        env = (1.0 - np.exp(-t / 0.015)) * np.exp(-t / 1.15)
        left = (noise_l * 0.6 + metal * 0.08) * env * (0.32 * vel_curve)
        right = (noise_r * 0.6 + metal * 0.08) * env * (0.32 * vel_curve)
        return np.stack([left, right], axis=-1).astype(np.float32)

    else:
        total_sec = 1.35
        n = int(total_sec * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        base_hz = midi_to_hz(max(36, min(52, pitch)))
        freq = base_hz * (1.0 + 0.14 * np.exp(-t / 0.035))
        ph = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        kettle = (
            0.78 * np.sin(ph) * np.exp(-t / 0.45)
            + 0.34 * np.sin(ph * 1.50) * np.exp(-t / 0.24)
            + 0.18 * np.sin(ph * 1.98) * np.exp(-t / 0.14)
        )
        mallet = _bandpass(rng.standard_normal(n).astype(np.float32), 160.0, 900.0, sr, order=2)
        mallet *= np.exp(-t / 0.018) * 0.26
        mono = (kettle + mallet) * (0.56 * vel_curve)
        return _pan_stereo(mono, pan=-0.18 if pitch < 44 else 0.18)


def synthesize_builtin_note(
    instrument_id: str,
    pitch: int,
    dur_sec: float,
    velocity: int,
    sr: int = 44100,
    slide_from: Optional[int] = None,
) -> np.ndarray:
    """Synthesize a single stereo note for any built-in instrument."""
    dur_sec = max(0.05, float(dur_sec))
    if instrument_id == "concert_piano":
        return _synth_piano(pitch, dur_sec, velocity, sr, felt=False)
    if instrument_id == "felt_piano":
        return _synth_piano(pitch, dur_sec, velocity, sr, felt=True)
    if instrument_id == "solo_violin":
        return _synth_solo_violin(pitch, dur_sec, velocity, sr, slide_from=slide_from)
    if instrument_id == "erhu":
        return _synth_erhu(pitch, dur_sec, velocity, sr, slide_from=slide_from)
    if instrument_id == "guzheng":
        return _synth_guzheng(pitch, dur_sec, velocity, sr)
    if instrument_id == "dizi":
        return _synth_dizi(pitch, dur_sec, velocity, sr, slide_from=slide_from)
    if instrument_id == "strings_ensemble":
        return _synth_strings_ensemble(pitch, dur_sec, velocity, sr)
    if instrument_id == "solo_cello":
        return _synth_solo_cello(pitch, dur_sec, velocity, sr, slide_from=slide_from)
    if instrument_id == "french_horn":
        return _synth_french_horn(pitch, dur_sec, velocity, sr)
    if instrument_id == "pipe_organ":
        return _synth_pipe_organ(pitch, dur_sec, velocity, sr)
    if instrument_id == "nylon_guitar":
        return _synth_nylon_guitar(pitch, dur_sec, velocity, sr)
    if instrument_id == "ethereal_pad":
        return _synth_ethereal_pad(pitch, dur_sec, velocity, sr)
    if instrument_id == "epic_percussion":
        return _synth_epic_percussion(pitch, dur_sec, velocity, sr)
    return _synth_piano(pitch, dur_sec, velocity, sr, felt=False)
