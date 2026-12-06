"""Deep Audio & MIDI Song Distillation Engine (PureTone AI Distiller).

Extracts a complete, structured `SongDNA` from ANY imported song (.mp3, .wav, .flac, .m4a, .ogg, .mid):
- Exact BPM, Time Signature (4/4 vs 3/4), and 16-step Bar Groove Accent Profile + Swing
- Musical Key & Scale (Major, Minor, Pentatonic Major/Minor, Dorian, Lydian) via 12-bin Chroma correlation
- Bar-by-Bar Detected Chord Progression + Learned Markov Chord Transition Matrix
- Section-by-Section Energy, Spectral Brightness, Density & Emotion Arc
- Instrument & Acoustic Timbre Lineup Detection (Piano / Felt Piano / Strings / Violin / Cello / Guzheng / Dizi / Erhu / Organ / Horn / Guitar / Percussion)
- Melodic Pitch Register, Interval Transition Profile & Phrase Breathing Ratio
- Acoustic Space & Mastering Profile (Reverb Room Size, Stereo Width, Warmth, Target LUFS)
"""

from __future__ import annotations

import json
import math
import subprocess
import wave
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfilt, stft

from ..dsp.effects import measure_loudness
from ..midi_io import import_midi
from ..theory import CHORD_INTERVALS, NOTE_NAMES_SHARP, SCALES, midi_to_name


@dataclass
class DistilledSection:
    name: str
    start_bar: int
    bars: int
    energy: float        # 0.15..1.0
    brightness: float    # 0.1..1.0
    density: float       # 0.1..1.0
    emotion: str
    imagery: str
    chords: List[str] = field(default_factory=list)


@dataclass
class SongDNA:
    """Complete distilled musical & acoustic DNA of a reference song."""

    source_name: str
    duration_sec: float
    bpm: float
    time_sig_num: int
    time_sig_den: int
    root_note: int                          # 0..11
    scale_name: str                         # major, minor, pentatonic_minor, etc.
    groove_16: List[float]                  # 16-step normalized rhythmic accent profile per bar
    swing_ratio: float                      # 0.50 (straight) .. 0.64 (swung)
    detected_chords: List[str]              # Bar-by-bar detected chord symbols
    chord_transitions: Dict[str, List[str]] # Learned Markov transitions for original re-generation
    melody_low_midi: int
    melody_high_midi: int
    melody_density: float                   # Average notes per bar
    step_vs_leap_ratio: float               # Fraction of stepwise melodic motion (0..1)
    instruments: Dict[str, str]             # Role -> instrument_id (melody, chords, counter, bass, pad, percussion)
    instrument_scores: Dict[str, float]     # Confidence 0..1 for display
    has_percussion: bool
    reverb_room_size: float
    reverb_wet: float
    stereo_width: float
    analog_warmth: float
    rubato_amount: float
    target_lufs: float
    sections: List[DistilledSection] = field(default_factory=list)
    summary_zh: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_compact_prompt_json(self) -> str:
        """Compact JSON summary suitable for optional external LLM composition."""
        compact = {
            "source": self.source_name,
            "bpm": self.bpm,
            "time_signature": f"{self.time_sig_num}/{self.time_sig_den}",
            "key": f"{NOTE_NAMES_SHARP[self.root_note]} {self.scale_name}",
            "instruments": self.instruments,
            "has_percussion": self.has_percussion,
            "melody_range_midi": [self.melody_low_midi, self.melody_high_midi],
            "melody_notes_per_bar": round(self.melody_density, 2),
            "reverb_room": round(self.reverb_room_size, 2),
            "sections": [
                {
                    "name": s.name,
                    "bars": s.bars,
                    "energy": round(s.energy, 2),
                    "brightness": round(s.brightness, 2),
                    "density": round(s.density, 2),
                    "emotion": s.emotion,
                    "sample_chords": s.chords[:8],
                }
                for s in self.sections
            ],
        }
        return json.dumps(compact, ensure_ascii=False, indent=2)


# ---------------- Audio Decoding (WAV native + FFmpeg for MP3/FLAC/M4A/OGG) ----------------

def load_audio_stereo(filepath: str | Path, target_sr: int = 22050, max_sec: float = 240.0) -> Tuple[np.ndarray, int]:
    """Decode any audio file (.wav, .mp3, .flac, .m4a, .ogg, .aac) to stereo float32 via ffmpeg or wave."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"找不到音频文件：{path}")

    # Try ffmpeg first (handles MP3/FLAC/M4A/OGG/AAC/24-bit WAV cleanly in one shot)
    try:
        cmd = [
            "ffmpeg",
            "-v", "error",
            "-t", str(int(max_sec)),
            "-i", str(path),
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "2",
            "-ar", str(target_sr),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode == 0 and len(proc.stdout) >= 16:
            raw = np.frombuffer(proc.stdout, dtype="<f4")
            n_frames = len(raw) // 2
            return raw[: n_frames * 2].reshape(n_frames, 2).copy(), target_sr
    except Exception:
        pass

    # Fallback: native Python WAV reader (16-bit / 24-bit PCM)
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            max_frames = int(min(wf.getnframes(), max_sec * sr))
            raw_b = wf.readframes(max_frames)
        if sw == 2:
            arr = np.frombuffer(raw_b, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw_b, dtype=np.uint8).reshape(-1, 3)
            padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
            padded[:, 1:4] = b
            arr = (padded.view("<i4").ravel() >> 8).astype(np.float32) / 8388608.0
        else:
            raise ValueError(f"不支持的 WAV 位深 ({sw*8}-bit)，请确保已安装 ffmpeg。")
        if n_ch == 1:
            stereo = np.stack([arr, arr], axis=-1)
        else:
            stereo = arr.reshape(-1, n_ch)[:, :2]
        # Simple decimation if sr == 44100 and target_sr == 22050
        if sr >= target_sr * 2:
            step = sr // target_sr
            return stereo[::step].astype(np.float32), sr // step
        return stereo.astype(np.float32), sr

    raise RuntimeError(f"无法解码 {path.name}（需要 ffmpeg 来读取 MP3/FLAC/M4A 等压缩音频）。")


# ---------------- Core MIR Feature Extractors ----------------

def _compute_chromagram(mono: np.ndarray, sr: int, n_fft: int = 4096, hop: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT magnitude, time axis, and 12-bin pitch-class Chromagram (shape: 12 x T)."""
    freqs, times, Z = stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    mag = np.abs(Z).astype(np.float32)

    # Map FFT bins (55 Hz .. 4200 Hz) to 12 pitch classes (C=0 .. B=11)
    chroma = np.zeros((12, mag.shape[1]), dtype=np.float32)
    valid = (freqs >= 55.0) & (freqs <= 4200.0)
    v_freqs = freqs[valid]
    v_mag = mag[valid] ** 1.6  # Emphasize tonal peaks over broadband noise
    midi_bins = np.round(69.0 + 12.0 * np.log2(v_freqs / 440.0)).astype(np.int32)
    pcs = midi_bins % 12
    for pc in range(12):
        mask = (pcs == pc)
        if np.any(mask):
            chroma[pc] = np.sum(v_mag[mask], axis=0)

    # Normalize each frame safely
    col_norm = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma = chroma / col_norm
    return mag, times.astype(np.float32), chroma


def _estimate_bpm_and_meter(mag: np.ndarray, times: np.ndarray, sr: int, hop: int) -> Tuple[float, int, List[float], float]:
    """Estimate BPM, time signature (4/4 vs 3/4), 16-step bar groove profile, and swing ratio."""
    # Spectral flux onset strength
    diff = np.maximum(0.0, np.diff(np.log1p(mag * 10.0), axis=1))
    onset = np.mean(diff, axis=0)
    onset = np.maximum(0.0, onset - np.median(onset))
    fps = sr / float(hop)

    if len(onset) < int(fps * 4):
        return 78.0, 4, [1.0 if i % 4 == 0 else 0.45 for i in range(16)], 0.50

    # Autocorrelation over musical tempo lags (54..152 BPM)
    ac = np.correlate(onset - np.mean(onset), onset - np.mean(onset), mode="full")[len(onset) - 1 :]
    ac = ac / (ac[0] + 1e-8)

    best_bpm = 78.0
    best_score = -1e9
    for bpm_cand in np.linspace(56.0, 148.0, 185):
        lag = int(round(fps * 60.0 / bpm_cand))
        if lag < 2 or lag * 2 >= len(ac):
            continue
        # Combine 1-beat, 2-beat, and half-beat autocorrelation with gentle human tempo prior around 75-95 BPM
        s = ac[lag] + 0.55 * ac[min(len(ac) - 1, lag * 2)] + 0.25 * ac[max(1, lag // 2)]
        prior = math.exp(-((bpm_cand - 84.0) / 42.0) ** 2) * 0.14
        score = float(s) + prior
        if score > best_score:
            best_score = score
            best_bpm = float(bpm_cand)

    # Tempo octave-folding: prefer musical human tempo (62..118 BPM) over 2x double-time harmonic!
    if best_bpm > 122.0:
        half_lag = int(round(fps * 60.0 / (best_bpm * 0.5)))
        full_lag = int(round(fps * 60.0 / best_bpm))
        if half_lag < len(ac) and full_lag < len(ac) and ac[half_lag] >= ac[full_lag] * 0.78:
            best_bpm *= 0.5

    bpm = round(best_bpm, 1)
    beat_frames = fps * 60.0 / bpm

    # Compare 3-beat vs 4-beat bar periodicity for 3/4 vs 4/4 detection
    lag3 = int(round(beat_frames * 3))
    lag4 = int(round(beat_frames * 4))
    score3 = float(ac[lag3]) if lag3 < len(ac) else 0.0
    score4 = float(ac[lag4]) if lag4 < len(ac) else 0.0
    ts_num = 3 if (score3 > score4 * 1.18 and score3 > 0.12) else 4

    # Fold onset curve into 16-step per-bar groove vector
    bar_frames = beat_frames * ts_num
    groove = np.zeros(16, dtype=np.float64)
    counts = np.zeros(16, dtype=np.float64)
    for fi, val in enumerate(onset):
        phase = (fi % bar_frames) / bar_frames
        step = min(15, int(phase * 16))
        groove[step] += float(val)
        counts[step] += 1.0
    groove = groove / np.maximum(1.0, counts)
    g_max = float(np.max(groove)) + 1e-8
    groove_norm = [round(float(v / g_max), 3) for v in groove]

    # Estimate swing ratio from off-beat timing bias
    even_e = sum(groove_norm[i] for i in range(0, 16, 2))
    odd_e = sum(groove_norm[i] for i in range(1, 16, 2))
    swing = round(max(0.50, min(0.60, 0.50 + 0.06 * (odd_e / max(0.1, even_e + odd_e)))), 3)
    return bpm, ts_num, groove_norm, swing


def _detect_key_and_scale(chroma: np.ndarray) -> Tuple[int, str]:
    """Krumhansl-Schmuckler + modal scale template correlation across all 12 keys & 6 scales."""
    mean_c = np.mean(chroma, axis=1)
    mean_c = mean_c / (np.linalg.norm(mean_c) + 1e-8)

    # Classic perceptual key profiles + modal templates
    maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
    min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)
    pent_maj = np.array([6.0, 0.4, 3.8, 0.4, 4.5, 0.8, 0.4, 5.2, 0.4, 4.0, 0.4, 0.8], dtype=np.float32)
    pent_min = np.array([6.0, 0.4, 0.8, 4.6, 0.4, 3.8, 0.4, 5.1, 0.8, 0.4, 4.1, 0.4], dtype=np.float32)
    dor_prof = np.array([6.0, 1.0, 3.6, 4.8, 1.0, 3.6, 1.0, 5.0, 1.2, 4.0, 3.6, 1.0], dtype=np.float32)
    lyd_prof = np.array([6.0, 1.0, 3.6, 1.0, 4.6, 1.0, 4.0, 5.2, 1.0, 3.6, 1.0, 3.4], dtype=np.float32)

    profiles = {
        "major": maj_prof,
        "minor": min_prof,
        "pentatonic_major": pent_maj,
        "pentatonic_minor": pent_min,
        "dorian": dor_prof,
        "lydian": lyd_prof,
    }

    best_root = 0
    best_scale = "major"
    best_corr = -1e9
    total_c = float(np.sum(mean_c)) + 1e-8
    for sc_name, prof in profiles.items():
        p_norm = (prof - np.mean(prof)) / (np.std(prof) + 1e-8)
        for root in range(12):
            shifted = np.roll(p_norm, root)
            c_norm = (mean_c - np.mean(mean_c)) / (np.std(mean_c) + 1e-8)
            corr = float(np.dot(c_norm, shifted)) / 12.0  # True Pearson r in [-1, 1]
            if sc_name in ("major", "minor"):
                corr += 0.08
            elif sc_name in ("pentatonic_major", "pentatonic_minor"):
                sc_pcs = {(root + iv) % 12 for iv in SCALES[sc_name][1]}
                in_pent_ratio = sum(float(mean_c[pc]) for pc in sc_pcs) / total_c
                if in_pent_ratio < 0.86:
                    corr -= 0.30
            if corr > best_corr:
                best_corr = corr
                best_root = root
                best_scale = sc_name
    return best_root, best_scale


def _detect_bar_chords(chroma: np.ndarray, times: np.ndarray, bpm: float, ts_num: int, root_note: int, scale_name: str) -> Tuple[List[str], Dict[str, List[str]]]:
    """Detect the chord symbol for every bar via chroma template matching + build Markov transition map."""
    bar_sec = ts_num * (60.0 / max(30.0, bpm))
    total_sec = float(times[-1]) if len(times) > 0 else 16.0
    n_bars = max(8, min(64, int(round(total_sec / bar_sec))))

    # Build rich chord templates (major, minor, maj7, m7, add9, sus4) across all 12 roots
    templates: List[Tuple[str, np.ndarray]] = []
    scale_pcs = {(root_note + iv) % 12 for iv in SCALES.get(scale_name, SCALES["major"])[1]}
    qual_specs = [
        ("", [0, 4, 7], 1.04),
        ("m", [0, 3, 7], 1.04),
        ("maj7", [0, 4, 7, 11], 1.02),
        ("m7", [0, 3, 7, 10], 1.02),
        ("add9", [0, 4, 7, 2], 1.00),
        ("m6", [0, 3, 7, 9], 0.99),
        ("sus4", [0, 5, 7], 0.98),
    ]
    for r in range(12):
        r_name = NOTE_NAMES_SHARP[r]
        for q_suf, ivs, bonus in qual_specs:
            vec = np.zeros(12, dtype=np.float32)
            for idx_i, iv in enumerate(ivs):
                vec[(r + iv) % 12] = 1.25 if idx_i == 0 else (1.0 if idx_i < 3 else 0.72)
            # Diatonic plausibility bonus (while still allowing borrowed ivm6!)
            in_sc_ratio = sum(1 for iv in ivs if (r + iv) % 12 in scale_pcs) / len(ivs)
            is_borrowed_iv = (r == (root_note + 5) % 12 and q_suf in ("m", "m6"))
            weight = bonus * (0.86 + 0.16 * in_sc_ratio + (0.08 if is_borrowed_iv else 0.0))
            vec = (vec / (np.linalg.norm(vec) + 1e-8)) * weight
            templates.append((f"{r_name}{q_suf}", vec))

    chords: List[str] = []
    for b in range(n_bars):
        t0, t1 = b * bar_sec, (b + 1) * bar_sec
        mask = (times >= t0) & (times < t1)
        if not np.any(mask):
            chords.append(chords[-1] if chords else NOTE_NAMES_SHARP[root_note])
            continue
        bar_c = np.mean(chroma[:, mask], axis=1)
        bar_c = bar_c / (np.linalg.norm(bar_c) + 1e-8)
        best_sym = NOTE_NAMES_SHARP[root_note]
        best_sc = -1e9
        for sym, vec in templates:
            sc = float(np.dot(bar_c, vec))
            if sc > best_sc:
                best_sc = sc
                best_sym = sym
        chords.append(best_sym)

    # Build Markov transition table from detected progression
    transitions: Dict[str, List[str]] = defaultdict(list)
    for i in range(len(chords) - 1):
        transitions[chords[i]].append(chords[i + 1])
    if len(chords) >= 2:
        transitions[chords[-1]].append(chords[0])
    return chords, dict(transitions)


def _detect_instruments_and_space(
    stereo: np.ndarray,
    mag: np.ndarray,
    sr: int,
    n_fft: int,
    scale_name: str,
) -> Tuple[Dict[str, str], Dict[str, float], bool, float, float, float, float]:
    """Infer instrument lineup, percussion presence, reverb room size, stereo width & warmth from spectral/HPSS DNA."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mean_spec = np.mean(mag, axis=1) + 1e-8

    # Harmonic vs Percussive Separation via median filtering on spectrogram!
    harm_mag = median_filter(mag, size=(1, 15))
    perc_mag = median_filter(mag, size=(15, 1))
    harm_e = float(np.mean(harm_mag ** 2)) + 1e-9
    perc_e = float(np.mean(perc_mag ** 2)) + 1e-9
    perc_ratio = perc_e / (harm_e + perc_e)

    def band_ratio(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(mean_spec[m] ** 2) / (np.sum(mean_spec ** 2) + 1e-9))

    sub_b = band_ratio(30, 120)
    low_b = band_ratio(120, 350)
    mid_b = band_ratio(350, 1500)
    hi_mid_b = band_ratio(1500, 4200)
    air_b = band_ratio(4200, 10000)

    # Attack transient sharpness (high for Piano / Guzheng / Guitar; low for Strings / Organ / Flute)
    env_t = np.mean(mag, axis=0)
    flux_pos = np.maximum(0.0, np.diff(env_t))
    attack_sharpness = float(np.percentile(flux_pos, 95) / (np.mean(env_t) + 1e-6))

    # Spectral centroid (Hz) -> bright vs warm/felt
    centroid = float(np.sum(freqs * mean_spec) / np.sum(mean_spec))

    # Stereo width from Mid/Side RMS ratio
    mid_s = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side_s = 0.5 * (stereo[:, 0] - stereo[:, 1])
    side_ratio = float(np.sqrt(np.mean(side_s ** 2)) / (np.sqrt(np.mean(mid_s ** 2)) + 1e-7))
    stereo_width = round(max(0.95, min(1.38, 0.92 + side_ratio * 0.75)), 2)

    # Reverb tail richness estimate from frame-to-frame energy decay smoothness
    frame_rms = np.sqrt(np.mean(mag ** 2, axis=0))
    smoothness = float(np.corrcoef(frame_rms[:-1], frame_rms[1:])[0, 1]) if len(frame_rms) > 4 else 0.85
    reverb_room = round(max(0.55, min(0.92, 0.50 + max(0.0, smoothness - 0.65) * 1.25)), 2)
    reverb_wet = round(max(0.24, min(0.46, 0.22 + (reverb_room - 0.55) * 0.55)), 2)
    analog_warmth = round(max(0.25, min(0.65, 0.60 - (centroid - 900.0) / 4500.0)), 2)

    # Score candidate instrument families cleanly
    is_pent = scale_name in ("pentatonic_major", "pentatonic_minor")
    scores = {
        "felt_piano": min(1.0, max(0.1, 0.45 + 0.35 * (attack_sharpness > 0.28) + 0.30 * (centroid < 1500))),
        "concert_piano": min(1.0, max(0.1, 0.40 + 0.40 * (attack_sharpness > 0.32) + 0.25 * (centroid >= 1400))),
        "strings_ensemble": min(1.0, max(0.1, 0.35 + 0.45 * (smoothness > 0.82) + 0.25 * (mid_b + hi_mid_b > 0.35))),
        "solo_violin": min(1.0, max(0.1, 0.25 + 0.45 * (hi_mid_b > 0.16) + 0.25 * (smoothness > 0.78))),
        "solo_cello": min(1.0, max(0.1, 0.35 + 0.45 * (low_b > 0.22) + 0.20 * (smoothness > 0.75))),
        "guzheng": min(1.0, max(0.05, (0.55 if is_pent else 0.12) + 0.30 * (attack_sharpness > 0.35) + 0.15 * (air_b > 0.05))),
        "erhu": min(1.0, max(0.05, (0.52 if is_pent else 0.10) + 0.30 * (hi_mid_b > 0.15) + 0.15 * (smoothness > 0.80))),
        "dizi": min(1.0, max(0.05, (0.48 if is_pent else 0.12) + 0.28 * (air_b > 0.06))),
        "pipe_organ": min(1.0, max(0.05, 0.18 + 0.52 * (sub_b > 0.16) + 0.25 * (smoothness > 0.88))),
        "french_horn": min(1.0, max(0.05, 0.15 + 0.45 * (sub_b + low_b > 0.42) + 0.25 * (mid_b > 0.30))),
        "nylon_guitar": min(1.0, max(0.05, 0.20 + 0.35 * (attack_sharpness > 0.36) + 0.25 * (low_b > 0.25 and air_b < 0.05))),
    }
    has_perc = (perc_ratio > 0.28) or (sub_b > 0.18 and attack_sharpness > 0.45)

    # Assemble cohesive multi-track ensemble lineup from detected acoustic DNA
    if is_pent and sub_b < 0.16:
        lead = "erhu" if scores["erhu"] >= scores["dizi"] else "dizi"
        accomp = "guzheng"
        counter = "dizi" if lead == "erhu" else "solo_violin"
        bass = "solo_cello"
        pad = "strings_ensemble"
    elif (scores["pipe_organ"] >= 0.70 and sub_b > 0.14) or (has_perc and sub_b > 0.15):
        lead = "strings_ensemble"
        accomp = "concert_piano"
        counter = "french_horn"
        bass = "solo_cello"
        pad = "pipe_organ"
    elif attack_sharpness >= 0.26:
        lead = "felt_piano" if centroid < 1550 else "concert_piano"
        accomp = "felt_piano" if lead == "concert_piano" else "nylon_guitar" if scores["nylon_guitar"] > 0.65 else "felt_piano"
        counter = "solo_violin" if scores["solo_violin"] >= 0.50 else "solo_cello"
        bass = "solo_cello"
        pad = "strings_ensemble"
    else:
        lead = "solo_violin" if hi_mid_b > 0.15 else "felt_piano"
        accomp = "felt_piano"
        counter = "solo_cello"
        bass = "solo_cello"
        pad = "strings_ensemble"

    instruments = {
        "melody": lead,
        "chords": accomp,
        "counter": counter,
        "bass": bass,
        "pad": pad,
    }
    if has_perc:
        instruments["percussion"] = "epic_percussion"

    top_scores = {k: round(v, 2) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])[:6]}
    return instruments, top_scores, has_perc, reverb_room, reverb_wet, stereo_width, analog_warmth


def _extract_melody_dna_and_sections(
    mag: np.ndarray,
    times: np.ndarray,
    sr: int,
    n_fft: int,
    bpm: float,
    ts_num: int,
    bar_chords: List[str],
) -> Tuple[int, int, float, float, List[DistilledSection]]:
    """Track dominant melodic register/motion and segment song into emotional sections."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_mask = (freqs >= 260.0) & (freqs <= 1600.0)
    m_freqs = freqs[mel_mask]
    m_mag = mag[mel_mask]

    # Dominant melodic pitch per frame (only frames above energy threshold)
    frame_max = np.max(m_mag, axis=0)
    thresh = np.percentile(frame_max, 45)
    pitches: List[int] = []
    for t_i in range(0, m_mag.shape[1], 3):
        if frame_max[t_i] < thresh:
            continue
        f_dom = float(m_freqs[int(np.argmax(m_mag[:, t_i]))])
        if f_dom > 50.0:
            p = int(round(69.0 + 12.0 * math.log2(f_dom / 440.0)))
            if 55 <= p <= 90:
                pitches.append(p)

    if len(pitches) >= 10:
        low_m = max(58, int(np.percentile(pitches, 15)))
        high_m = min(88, max(low_m + 12, int(np.percentile(pitches, 88))))
        diffs = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1) if pitches[i + 1] != pitches[i]]
        step_ratio = float(sum(1 for d in diffs if d <= 3) / max(1, len(diffs)))
    else:
        low_m, high_m, step_ratio = 62, 82, 0.72

    # Compute per-bar energy, brightness & onset density to segment song into 4-6 natural acts
    bar_sec = ts_num * (60.0 / max(30.0, bpm))
    n_bars = len(bar_chords)
    frame_e = np.sqrt(np.mean(mag ** 2, axis=0))
    centroid_t = np.sum(freqs[:, None] * mag, axis=0) / (np.sum(mag, axis=0) + 1e-8)
    flux_t = np.pad(np.mean(np.maximum(0.0, np.diff(np.log1p(mag * 8.0), axis=1)), axis=0), (1, 0))

    bar_e = np.zeros(n_bars, dtype=np.float32)
    bar_b = np.zeros(n_bars, dtype=np.float32)
    bar_d = np.zeros(n_bars, dtype=np.float32)
    for bi in range(n_bars):
        mask = (times >= bi * bar_sec) & (times < (bi + 1) * bar_sec)
        if np.any(mask):
            bar_e[bi] = float(np.mean(frame_e[mask]))
            bar_b[bi] = float(np.mean(centroid_t[mask]))
            bar_d[bi] = float(np.mean(flux_t[mask]))

    def norm01(arr: np.ndarray, lo: float = 0.20, hi: float = 0.96) -> np.ndarray:
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-6:
            return np.full_like(arr, 0.55)
        return lo + (hi - lo) * ((arr - mn) / (mx - mn))

    ne = norm01(bar_e, 0.22, 0.96)
    nb = norm01(bar_b, 0.25, 0.88)
    nd = norm01(bar_d, 0.24, 0.90)

    # Group bars into 4-bar / 8-bar cohesive sections (cap at ~28-36 bars for crisp generated song structure)
    target_bars = min(36, max(20, (n_bars // 4) * 4))
    chunk_sizes = [4, 8, 8, 4, 4] if target_bars <= 28 else [4, 8, 8, 4, 8, 4]
    # Scale chunk sampling across the whole reference song so we capture its ENTIRE arc from Intro to Outro!
    sections: List[DistilledSection] = []
    cur_out_bar = 0
    total_out = sum(chunk_sizes)
    names = ["Intro · 序幕", "A · 主题展开", "B · 情绪推升", "Bridge · 过渡呼吸", "Climax · 高潮绽放", "Outro · 尾奏余韵"]

    for idx, sz in enumerate(chunk_sizes):
        src_start = int((cur_out_bar / total_out) * n_bars)
        src_end = max(src_start + 1, int(((cur_out_bar + sz) / total_out) * n_bars))
        e_val = float(np.mean(ne[src_start:src_end]))
        b_val = float(np.mean(nb[src_start:src_end]))
        d_val = float(np.mean(nd[src_start:src_end]))

        # Assign intuitive emotion & imagery distilled directly from acoustic metrics
        if idx == 0:
            emo, img = ("孤寂静谧" if b_val < 0.5 else "清新微光"), "蒸馏自原曲序幕，轻声留白引入主题"
        elif idx == len(chunk_sizes) - 1:
            emo, img = "释然余韵", "蒸馏自原曲尾奏，温柔下行渐慢消散"
        elif e_val >= 0.78:
            emo = "史诗震撼" if b_val < 0.52 else "激昂爆发"
            img = "蒸馏自原曲高潮段，全员织体与旋律攀升绽放"
        elif e_val <= 0.42:
            emo, img = "静默喘息", "蒸馏自原曲安静桥段，留白呼吸轻声独白"
        else:
            emo = "忧伤心碎" if b_val < 0.45 else ("希望升腾" if b_val > 0.65 else "温柔怀旧")
            img = "蒸馏自原曲主歌推进，海浪般温柔流动与对位回应"

        seg_chords = [bar_chords[(src_start + k) % len(bar_chords)] for k in range(sz)]
        sec_name = names[idx] if idx < len(names) else f"段落 {idx + 1}"
        if len(chunk_sizes) == 5 and idx == 4:
            sec_name = "Outro · 尾奏余韵"
        sections.append(
            DistilledSection(
                name=sec_name,
                start_bar=cur_out_bar,
                bars=sz,
                energy=round(e_val, 2),
                brightness=round(b_val, 2),
                density=round(d_val, 2),
                emotion=emo,
                imagery=img,
                chords=seg_chords,
            )
        )
        cur_out_bar += sz

    mel_density = round(2.2 + 3.2 * float(np.mean(nd)), 2)
    return low_m, high_m, mel_density, round(step_ratio, 2), sections


# ---------------- Public Distillation Entry Point ----------------

def distill_song(filepath: str | Path) -> SongDNA:
    """Distill ANY audio (.mp3/.wav/.flac/.m4a/.ogg) or MIDI (.mid) file into complete SongDNA."""
    path = Path(filepath)
    if path.suffix.lower() in (".mid", ".midi"):
        return _distill_midi_file(path)

    stereo, sr = load_audio_stereo(path, target_sr=22050, max_sec=240.0)
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    dur_sec = stereo.shape[0] / float(sr)

    n_fft, hop = 4096, 512
    mag, times, chroma = _compute_chromagram(mono, sr, n_fft=n_fft, hop=hop)
    bpm, ts_num, groove_16, swing = _estimate_bpm_and_meter(mag, times, sr, hop)
    root_note, scale_name = _detect_key_and_scale(chroma)
    bar_chords, chord_trans = _detect_bar_chords(chroma, times, bpm, ts_num, root_note, scale_name)
    instruments, inst_scores, has_perc, rev_room, rev_wet, width, warmth = _detect_instruments_and_space(
        stereo, mag, sr, n_fft, scale_name
    )
    low_m, high_m, mel_dens, step_ratio, sections = _extract_melody_dna_and_sections(
        mag, times, sr, n_fft, bpm, ts_num, bar_chords
    )

    loud_rep = measure_loudness(stereo, sr)
    target_lufs = round(max(-16.0, min(-11.5, loud_rep.integrated_lufs if loud_rep.integrated_lufs > -40 else -14.0)), 1)
    rubato = round(0.55 if not has_perc and bpm < 88 else 0.35, 2)

    key_txt = f"{NOTE_NAMES_SHARP[root_note]} {SCALES[scale_name][0].split('(')[0].strip()}"
    top_chords = " → ".join(bar_chords[:8])
    summary = (
        f"速度 {bpm:.0f} BPM ({ts_num}/4 拍) | 调式 {key_txt} | 音域 {midi_to_name(low_m)}–{midi_to_name(high_m)}\n"
        f"识别核心和声：{top_chords}\n"
        f"声场特征：混响空间 {int(rev_room*100)}% · 立体声宽度 {int(width*100)}% · 温暖度 {int(warmth*100)}% · 目标响度 {target_lufs} LUFS"
    )
    return SongDNA(
        source_name=path.stem,
        duration_sec=round(dur_sec, 1),
        bpm=bpm,
        time_sig_num=ts_num,
        time_sig_den=4,
        root_note=root_note,
        scale_name=scale_name,
        groove_16=groove_16,
        swing_ratio=swing,
        detected_chords=bar_chords,
        chord_transitions=chord_trans,
        melody_low_midi=low_m,
        melody_high_midi=high_m,
        melody_density=mel_dens,
        step_vs_leap_ratio=step_ratio,
        instruments=instruments,
        instrument_scores=inst_scores,
        has_percussion=has_perc,
        reverb_room_size=rev_room,
        reverb_wet=rev_wet,
        stereo_width=width,
        analog_warmth=warmth,
        rubato_amount=rubato,
        target_lufs=target_lufs,
        sections=sections,
        summary_zh=summary,
    )


def _distill_midi_file(path: Path) -> SongDNA:
    """Distill a multi-track .mid file directly into exact symbolic SongDNA."""
    proj = import_midi(path)
    all_notes = [n for tr in proj.tracks for n in tr.notes if tr.role != "percussion"]
    pc_hist = np.zeros(12, dtype=np.float32)
    for n in all_notes:
        pc_hist[n.pitch % 12] += max(0.25, n.duration)
    root, scale_name = _detect_key_and_scale(pc_hist[:, None])

    # Extract instruments directly from MIDI tracks
    instruments: Dict[str, str] = {"melody": "felt_piano", "chords": "concert_piano", "bass": "solo_cello", "pad": "strings_ensemble"}
    has_perc = any(tr.role == "percussion" for tr in proj.tracks)
    for tr in proj.tracks:
        if tr.role in ("melody", "chords", "bass", "pad", "counter"):
            instruments[tr.role] = tr.instrument
    if has_perc:
        instruments["percussion"] = "epic_percussion"

    # Extract 16-step groove from all note starts
    groove = np.zeros(16, dtype=np.float64)
    for n in all_notes:
        step = min(15, int(((n.start % 4.0) / 4.0) * 16))
        groove[step] += n.velocity / 127.0
    g_max = float(np.max(groove)) + 1e-8
    groove_16 = [round(float(v / g_max), 3) for v in groove]

    mel_notes = proj.tracks[0].sorted_notes() if proj.tracks else all_notes
    pitches = [n.pitch for n in mel_notes] or [64, 72]
    low_m, high_m = max(56, int(np.percentile(pitches, 15))), min(88, int(np.percentile(pitches, 88)))
    diffs = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
    step_ratio = round(sum(1 for d in diffs if d <= 3) / max(1, len(diffs)), 2)

    # Infer bar chords from notes per bar
    total_bars = max(16, min(36, proj.total_bars()))
    bar_chords: List[str] = []
    for b in range(total_bars):
        b_pcs = Counter()
        for n in all_notes:
            if b * 4.0 <= n.start < (b + 1) * 4.0:
                b_pcs[n.pitch % 12] += n.duration
        if b_pcs:
            r_pc = b_pcs.most_common(1)[0][0]
            has_m3 = b_pcs[(r_pc + 3) % 12] > b_pcs[(r_pc + 4) % 12]
            bar_chords.append(f"{NOTE_NAMES_SHARP[r_pc]}{'m' if has_m3 else ''}")
        else:
            bar_chords.append(bar_chords[-1] if bar_chords else NOTE_NAMES_SHARP[root])

    trans: Dict[str, List[str]] = defaultdict(list)
    for i in range(len(bar_chords) - 1):
        trans[bar_chords[i]].append(bar_chords[i + 1])

    sections = [
        DistilledSection("Intro · 序幕", 0, 4, 0.30, 0.45, 0.35, "孤寂静谧", "MIDI 蒸馏序幕", bar_chords[:4]),
        DistilledSection("A · 主题", 4, 8, 0.58, 0.55, 0.58, "温柔怀旧", "MIDI 蒸馏主题", bar_chords[4:12] or bar_chords[:8]),
        DistilledSection("B · 高潮", 12, 8, 0.86, 0.70, 0.80, "希望升腾", "MIDI 蒸馏高潮", bar_chords[12:20] or bar_chords[:8]),
        DistilledSection("Outro · 尾奏", 20, 4, 0.26, 0.40, 0.30, "释然余韵", "MIDI 蒸馏尾奏", bar_chords[-4:]),
    ]
    return SongDNA(
        source_name=path.stem,
        duration_sec=round(proj.duration_seconds(), 1),
        bpm=proj.bpm,
        time_sig_num=proj.time_sig_num,
        time_sig_den=proj.time_sig_den,
        root_note=root,
        scale_name=scale_name,
        groove_16=groove_16,
        swing_ratio=0.52,
        detected_chords=bar_chords,
        chord_transitions=dict(trans),
        melody_low_midi=low_m,
        melody_high_midi=high_m,
        melody_density=round(len(mel_notes) / max(1, total_bars), 2),
        step_vs_leap_ratio=step_ratio,
        instruments=instruments,
        instrument_scores={v: 0.9 for v in instruments.values()},
        has_percussion=has_perc,
        reverb_room_size=0.80,
        reverb_wet=0.34,
        stereo_width=1.15,
        analog_warmth=0.38,
        rubato_amount=0.45,
        target_lufs=-14.0,
        sections=sections,
        summary_zh=f"MIDI 精准蒸馏 | {proj.bpm:.0f} BPM | {NOTE_NAMES_SHARP[root]} {scale_name} | {len(proj.tracks)} 音轨",
    )
