"""Studio DSP effects, Concert Hall Convolution Reverb, Mastering & ITU-R BS.1770 LUFS metering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

from ..models import MasterSettings, TrackEQ


@dataclass
class LoudnessReport:
    """Distribution loudness & dynamics report."""

    integrated_lufs: float
    true_peak_dbtp: float
    rms_db: float
    crest_factor_db: float
    duration_sec: float
    clipping_samples: int
    streaming_ready: bool
    summary: str


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(val: float) -> float:
    return float(20.0 * math.log10(max(1e-9, abs(val))))


def _biquad_shelf(sr: int, freq: float, gain_db: float, shelf_type: str = "low", slope: float = 0.85):
    """Audio EQ Cookbook biquad shelf filter coefficients (b, a)."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(freq, sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 / 2.0) * math.sqrt(max(1e-6, (A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0))
    sqA = 2.0 * math.sqrt(A) * alpha

    if shelf_type == "low":
        b0 = A * ((A + 1) - (A - 1) * cos_w0 + sqA)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
        b2 = A * ((A + 1) - (A - 1) * cos_w0 - sqA)
        a0 = (A + 1) + (A - 1) * cos_w0 + sqA
        a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
        a2 = (A + 1) + (A - 1) * cos_w0 - sqA
    else:
        b0 = A * ((A + 1) + (A - 1) * cos_w0 + sqA)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
        b2 = A * ((A + 1) + (A - 1) * cos_w0 - sqA)
        a0 = (A + 1) - (A - 1) * cos_w0 + sqA
        a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
        a2 = (A + 1) - (A - 1) * cos_w0 - sqA

    return np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64), np.array(
        [1.0, a1 / a0, a2 / a0], dtype=np.float64
    )


def _biquad_peak(sr: int, freq: float, gain_db: float, q: float = 0.9):
    """Audio EQ Cookbook peaking EQ filter coefficients."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(freq, sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    return np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64), np.array(
        [1.0, a1 / a0, a2 / a0], dtype=np.float64
    )


def apply_3band_eq(stereo: np.ndarray, eq: TrackEQ, sr: int) -> np.ndarray:
    """Apply fast C-accelerated 3-band stereo parametric EQ."""
    out = stereo.astype(np.float64, copy=True)
    if abs(eq.low_gain_db) > 0.05:
        b, a = _biquad_shelf(sr, 160.0, eq.low_gain_db, "low")
        out[:, 0] = lfilter(b, a, out[:, 0])
        out[:, 1] = lfilter(b, a, out[:, 1])
    if abs(eq.mid_gain_db) > 0.05:
        b, a = _biquad_peak(sr, 1200.0, eq.mid_gain_db, q=0.85)
        out[:, 0] = lfilter(b, a, out[:, 0])
        out[:, 1] = lfilter(b, a, out[:, 1])
    if abs(eq.high_gain_db) > 0.05:
        b, a = _biquad_shelf(sr, 5500.0, eq.high_gain_db, "high")
        out[:, 0] = lfilter(b, a, out[:, 0])
        out[:, 1] = lfilter(b, a, out[:, 1])
    return out.astype(np.float32)


def apply_pan_and_gain(stereo: np.ndarray, volume_db: float, pan: float) -> np.ndarray:
    """Apply volume gain and stereo balance pan."""
    gain = db_to_lin(volume_db)
    p = max(-1.0, min(1.0, pan))
    left_gain = gain * math.cos((p + 1.0) * math.pi * 0.25) * math.sqrt(2.0)
    right_gain = gain * math.sin((p + 1.0) * math.pi * 0.25) * math.sqrt(2.0)
    out = np.empty_like(stereo, dtype=np.float32)
    out[:, 0] = stereo[:, 0] * left_gain
    out[:, 1] = stereo[:, 1] * right_gain
    return out


_IR_CACHE: Dict[Tuple[int, float, float], np.ndarray] = {}


def _get_concert_hall_ir(sr: int, room_size: float, damping: float) -> np.ndarray:
    """Generate a lush, decorrelated stereo Concert Hall Impulse Response (cached)."""
    key = (sr, round(room_size, 2), round(damping, 2))
    if key in _IR_CACHE:
        return _IR_CACHE[key]

    rt60 = 0.75 + 3.4 * max(0.1, min(1.0, room_size))
    ir_len = int((rt60 * 1.15) * sr)
    t = np.arange(ir_len, dtype=np.float32) / float(sr)

    rng = np.random.default_rng(202607)
    noise_l = rng.standard_normal(ir_len).astype(np.float32)
    noise_r = rng.standard_normal(ir_len).astype(np.float32)

    # Pre-delay (22 ms) + smooth late reflection bloom
    predelay_n = int(0.022 * sr)
    decay = np.exp(-6.907755 * t / rt60).astype(np.float32)
    bloom = np.clip((t - 0.015) / 0.065, 0.0, 1.0) ** 1.3

    tail_l = noise_l * decay * bloom
    tail_r = noise_r * decay * bloom

    # Early reflections (authentic hall wall taps)
    early_taps = [
        (0.014, 0.42, 0.28),
        (0.023, 0.25, 0.38),
        (0.034, 0.32, 0.20),
        (0.047, 0.18, 0.30),
        (0.061, 0.22, 0.24),
        (0.078, 0.16, 0.18),
    ]
    for delay_s, gl, gr in early_taps:
        idx = int(delay_s * sr)
        if idx < ir_len:
            tail_l[idx] += gl
            tail_r[idx] += gr

    # High-frequency air absorption / damping + clean sub low-cut
    cutoff = 11000.0 - 7800.0 * max(0.05, min(0.95, damping))
    sos_lp = butter(2, min(cutoff, sr * 0.45) / (sr * 0.5), btype="lowpass", output="sos")
    sos_hp = butter(2, 120.0 / (sr * 0.5), btype="highpass", output="sos")

    ir_l = sosfilt(sos_hp, sosfilt(sos_lp, tail_l)).astype(np.float32)
    ir_r = sosfilt(sos_hp, sosfilt(sos_lp, tail_r)).astype(np.float32)

    # Shift by pre-delay
    ir_l = np.roll(ir_l, predelay_n)
    ir_r = np.roll(ir_r, predelay_n)
    ir_l[:predelay_n] = 0.0
    ir_r[:predelay_n] = 0.0

    # Normalize IR energy so wet level is predictable across room sizes
    rms = float(np.sqrt(np.mean(ir_l ** 2 + ir_r ** 2) * 0.5)) + 1e-8
    norm = 0.11 / (rms * math.sqrt(rt60))
    ir = np.stack([ir_l * norm, ir_r * norm], axis=-1).astype(np.float32)
    _IR_CACHE[key] = ir
    return ir


def apply_concert_hall_reverb(
    send_stereo: np.ndarray, sr: int, room_size: float, damping: float
) -> np.ndarray:
    """Fast FFT convolution stereo concert hall reverb."""
    if send_stereo.shape[0] == 0 or float(np.max(np.abs(send_stereo))) < 1e-7:
        return np.zeros_like(send_stereo, dtype=np.float32)
    ir = _get_concert_hall_ir(sr, room_size, damping)
    wet_l = fftconvolve(send_stereo[:, 0], ir[:, 0], mode="full")[: send_stereo.shape[0]]
    wet_r = fftconvolve(send_stereo[:, 1], ir[:, 1], mode="full")[: send_stereo.shape[0]]
    return np.stack([wet_l, wet_r], axis=-1).astype(np.float32)


def apply_ping_pong_delay(
    send_stereo: np.ndarray, sr: int, bpm: float, delay_beats: float, feedback: float
) -> np.ndarray:
    """Warm tempo-synced stereo ping-pong delay."""
    if send_stereo.shape[0] == 0 or float(np.max(np.abs(send_stereo))) < 1e-7:
        return np.zeros_like(send_stereo, dtype=np.float32)
    delay_sec = max(0.08, delay_beats * 60.0 / max(30.0, bpm))
    delay_n = max(1, int(delay_sec * sr))
    fb = max(0.0, min(0.75, feedback))

    # Warm analog low-pass on delay input
    sos_lp = butter(2, min(4200.0, sr * 0.42) / (sr * 0.5), btype="lowpass", output="sos")
    src = np.stack(
        [sosfilt(sos_lp, send_stereo[:, 0]), sosfilt(sos_lp, send_stereo[:, 1])], axis=-1
    ).astype(np.float32)

    out = np.zeros_like(send_stereo, dtype=np.float32)
    mono_in = 0.5 * (src[:, 0] + src[:, 1])
    gain = 0.62
    for tap in range(1, 9):
        offset = tap * delay_n
        if offset >= out.shape[0] or gain < 0.01:
            break
        ch = 0 if (tap % 2 == 1) else 1
        other = 1 - ch
        out[offset:, ch] += mono_in[: out.shape[0] - offset] * gain
        out[offset:, other] += mono_in[: out.shape[0] - offset] * (gain * 0.25)
        gain *= fb
    return out


def apply_stereo_width(stereo: np.ndarray, width: float) -> np.ndarray:
    """Mid/Side stereo width processing (1.0 = original, >1.0 = wider)."""
    w = max(0.0, min(1.8, width))
    if abs(w - 1.0) < 0.01:
        return stereo
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1]) * w
    return np.stack([mid + side, mid - side], axis=-1).astype(np.float32)


def apply_analog_warmth(stereo: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Studio analog tape saturation & silky air sheen (parallel warm harmonics)."""
    amt = max(0.0, min(1.0, amount))
    if amt < 0.02 or stereo.shape[0] == 0:
        return stereo

    # Gentle asymmetric tape saturation in parallel (adds warm 2nd & 3rd harmonics)
    drive = 1.0 + 1.35 * amt
    x = stereo.astype(np.float64)
    bias = 0.03 * amt
    sat = (np.tanh((x + bias) * drive) - math.tanh(bias * drive)) / max(1.0, math.tanh(drive))
    blended = x * (1.0 - 0.34 * amt) + sat * (0.34 * amt)

    # Subtle studio air shelf (+1.4 dB @ 10.5 kHz scaled by amt) & warm low-mid body (+0.8 dB @ 220 Hz)
    b_air, a_air = _biquad_shelf(sr, 10500.0, 1.4 * amt, "high", slope=0.75)
    b_body, a_body = _biquad_peak(sr, 220.0, 0.8 * amt, q=0.7)
    for ch in range(2):
        blended[:, ch] = lfilter(b_body, a_body, blended[:, ch])
        blended[:, ch] = lfilter(b_air, a_air, blended[:, ch])

    return blended.astype(np.float32)


def apply_bus_compressor(stereo: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Smooth soft-knee mastering glue compressor."""
    amt = max(0.0, min(1.0, amount))
    if amt < 0.02 or stereo.shape[0] == 0:
        return stereo

    threshold_db = -10.0 - 10.0 * amt
    ratio = 1.5 + 2.5 * amt
    knee_db = 6.0

    # Fast RMS envelope in 5ms blocks
    block = max(16, int(0.005 * sr))
    n = stereo.shape[0]
    pad = (-n) % block
    if pad:
        padded = np.pad(stereo, ((0, pad), (0, 0)))
    else:
        padded = stereo
    blocks = padded.reshape(-1, block, 2)
    blk_rms = np.sqrt(np.mean(blocks ** 2, axis=(1, 2))) + 1e-8

    # Smooth attack/release envelope via 1-pole filter (~20ms attack / ~140ms release approx)
    sos_env = butter(1, min(14.0, (sr / block) * 0.4) / ((sr / block) * 0.5), btype="lowpass", output="sos")
    env = np.maximum(1e-8, sosfilt(sos_env, blk_rms))
    env_db = 20.0 * np.log10(env)

    # Soft-knee gain reduction calculation
    over_db = env_db - threshold_db
    gr_db = np.zeros_like(env_db)
    in_knee = (over_db > -knee_db * 0.5) & (over_db < knee_db * 0.5)
    above = over_db >= knee_db * 0.5
    gr_db[in_knee] = (1.0 / ratio - 1.0) * ((over_db[in_knee] + knee_db * 0.5) ** 2) / (2.0 * knee_db)
    gr_db[above] = (1.0 / ratio - 1.0) * over_db[above]

    # Gentle makeup gain
    makeup_db = -float(np.percentile(gr_db, 25)) * 0.55
    gain_blk = 10.0 ** ((gr_db + makeup_db) / 20.0)
    gain_samples = np.repeat(gain_blk, block)[:n].astype(np.float32)
    return (stereo * gain_samples[:, None]).astype(np.float32)


def measure_loudness(stereo: np.ndarray, sr: int) -> LoudnessReport:
    """Compute ITU-R BS.1770 K-weighted Integrated LUFS & 4x oversampled True Peak."""
    n = stereo.shape[0]
    dur = n / float(sr) if sr > 0 else 0.0
    if n < 64:
        return LoudnessReport(-70.0, -70.0, -70.0, 0.0, dur, 0, False, "音频为空")

    # Stage 1: High-shelf +4 dB @ 1681 Hz (ITU-R BS.1770 K-weighting)
    b1, a1 = _biquad_shelf(sr, 1681.97, 4.0, "high", slope=1.0)
    # Stage 2: High-pass RLB @ 38 Hz
    sos_hp = butter(2, 38.0 / (sr * 0.5), btype="highpass", output="sos")

    kw = np.empty_like(stereo, dtype=np.float64)
    for ch in range(2):
        s1 = lfilter(b1, a1, stereo[:, ch].astype(np.float64))
        kw[:, ch] = sosfilt(sos_hp, s1)

    # 400ms blocks with 75% overlap (100ms hop)
    win = max(64, int(0.4 * sr))
    hop = max(32, int(0.1 * sr))
    block_powers = []
    for start in range(0, max(1, n - win + 1), hop):
        seg = kw[start : start + win]
        if seg.shape[0] < win // 2:
            break
        # Stereo channel sum of mean-square powers
        p = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        block_powers.append(p)

    if not block_powers:
        lufs = -70.0
    else:
        bp = np.array(block_powers, dtype=np.float64)
        blk_lufs = -0.691 + 10.0 * np.log10(np.maximum(1e-12, bp))
        # Absolute gate (-70 LUFS)
        abs_valid = bp[blk_lufs > -70.0]
        if abs_valid.size == 0:
            lufs = -70.0
        else:
            ungated = -0.691 + 10.0 * np.log10(float(np.mean(abs_valid)))
            # Relative gate (-10 LU below ungated)
            rel_valid = abs_valid[(-0.691 + 10.0 * np.log10(abs_valid)) > (ungated - 10.0)]
            mean_p = float(np.mean(rel_valid)) if rel_valid.size > 0 else float(np.mean(abs_valid))
            lufs = -0.691 + 10.0 * math.log10(max(1e-12, mean_p))

    # 4x oversampled True Peak estimate
    if n <= sr * 360:
        tp_l = float(np.max(np.abs(resample_poly(stereo[:, 0], 4, 1))))
        tp_r = float(np.max(np.abs(resample_poly(stereo[:, 1], 4, 1))))
        tp = max(tp_l, tp_r)
    else:
        tp = float(np.max(np.abs(stereo)))
    tp_db = lin_to_db(tp)

    rms = float(np.sqrt(np.mean(stereo.astype(np.float64) ** 2)))
    rms_db = lin_to_db(rms)
    crest = max(0.0, tp_db - rms_db)
    clip_cnt = int(np.sum(np.abs(stereo) >= 0.9999))

    ready = (-18.0 <= lufs <= -9.0) and (tp_db <= -0.3) and (clip_cnt == 0)
    if ready:
        summary = f"符合流媒体发行标准（{lufs:.1f} LUFS，真峰值 {tp_db:.1f} dBTP，零削波）"
    elif tp_db > -0.3 or clip_cnt > 0:
        summary = f"峰值偏高（{tp_db:.1f} dBTP），建议开启母带限幅器防止平台转码失真"
    else:
        summary = f"当前响度 {lufs:.1f} LUFS，可开启母带响度标准化至 -14 LUFS"

    return LoudnessReport(
        integrated_lufs=round(lufs, 2),
        true_peak_dbtp=round(tp_db, 2),
        rms_db=round(rms_db, 2),
        crest_factor_db=round(crest, 2),
        duration_sec=round(dur, 2),
        clipping_samples=clip_cnt,
        streaming_ready=ready,
        summary=summary,
    )


def apply_mastering_chain(
    stereo: np.ndarray, sr: int, settings: MasterSettings
) -> Tuple[np.ndarray, LoudnessReport]:
    """Full mastering chain: DC filter -> Stereo Width -> Bus Glue Comp -> LUFS Target -> Lookahead Limiter."""
    if stereo.shape[0] == 0:
        return stereo, measure_loudness(stereo, sr)

    # Clean sub-sonic DC rumble below 24 Hz
    sos_dc = butter(2, 24.0 / (sr * 0.5), btype="highpass", output="sos")
    out = np.stack([sosfilt(sos_dc, stereo[:, 0]), sosfilt(sos_dc, stereo[:, 1])], axis=-1).astype(np.float32)

    out = apply_stereo_width(out, settings.stereo_width)
    out = apply_analog_warmth(out, sr, getattr(settings, "analog_warmth", 0.35))

    if settings.enable_mastering:
        out = apply_bus_compressor(out, sr, settings.comp_amount)

        # Measure current integrated LUFS & apply gentle gain towards streaming target
        pre_report = measure_loudness(out, sr)
        if pre_report.integrated_lufs > -60.0:
            needed_db = max(-18.0, min(18.0, settings.target_lufs - pre_report.integrated_lufs))
            out = out * db_to_lin(needed_db)

        # Transparent lookahead peak limiter + soft saturation safety ceiling
        ceiling = db_to_lin(settings.true_peak_ceiling_db)
        peak_env = np.maximum(np.abs(out[:, 0]), np.abs(out[:, 1]))
        # 5ms sliding max lookahead window
        win = max(8, int(0.005 * sr))
        # Fast vectorized block peak envelope + smoothing
        pad = (-out.shape[0]) % win
        pe_pad = np.pad(peak_env, (0, pad))
        blk_max = np.max(pe_pad.reshape(-1, win), axis=1)
        # Lookahead: include next block peak
        if blk_max.size > 1:
            blk_max[:-1] = np.maximum(blk_max[:-1], blk_max[1:])
        gain_blk = np.where(blk_max > ceiling, ceiling / np.maximum(blk_max, 1e-8), 1.0)
        # Smooth release across blocks so limiting never pumps
        for i in range(1, gain_blk.size):
            if gain_blk[i] > gain_blk[i - 1]:
                gain_blk[i] = gain_blk[i - 1] * 0.82 + gain_blk[i] * 0.18
        gain_s = np.repeat(gain_blk, win)[: out.shape[0]].astype(np.float32)
        out = out * gain_s[:, None]

        # Final micro true-peak ceiling guard (soft clip only extreme inter-sample overs)
        soft_lim = ceiling * 0.985
        out = np.where(
            np.abs(out) > soft_lim,
            np.sign(out) * (soft_lim + (ceiling - soft_lim) * np.tanh((np.abs(out) - soft_lim) / max(1e-5, ceiling - soft_lim))),
            out,
        ).astype(np.float32)

    # Smooth 15ms fade-in and 80ms fade-out to avoid start/end pops
    fi = min(out.shape[0], int(0.015 * sr))
    fo = min(out.shape[0], int(0.080 * sr))
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    report = measure_loudness(out, sr)
    return out, report
