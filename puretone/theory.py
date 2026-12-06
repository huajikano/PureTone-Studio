"""v2.0 Masterpiece Music Theory, Slash-Chord Harmony, Counterpoint & Composition Engine.

Supports 5 curated instrumental archetypes inspired by top modern instrumentalists:
- sakamoto_neoclassical: Ryuichi Sakamoto / intimate felt piano, modal mixture (IV->iv), quartal color & solo strings dialogue
- healing_piano: Joe Hisaishi / Yiruma lyrical grand piano, wide 10th broken chords, descending slash bass & solo violin
- einaudi_minimal: Ludovico Einaudi / Max Richter hypnotic arpeggio builds, hushed breakdown & cathartic climax
- guofeng: Master Chinese instrumental fusion with Erhu portamento, Dizi dialogue, Guzheng glissandos & Chinese drum
- cinematic: Hans Zimmer / Interstellar cathedral pipe organ, cello ostinato, heroic French horn & epic percussion
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .models import MasterSettings, Note, Project, SectionMarker, Track, TrackEQ

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_ZH = ["C", "C#/Db", "D", "D#/Eb", "E", "F", "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B"]

SCALES: Dict[str, Tuple[str, List[int]]] = {
    "major": ("大调 (Major · 温暖明亮)", [0, 2, 4, 5, 7, 9, 11]),
    "minor": ("自然小调 (Minor · 忧郁深情)", [0, 2, 3, 5, 7, 8, 10]),
    "pentatonic_major": ("五声宫调式 (古风明亮 · 宫商角徵羽)", [0, 2, 4, 7, 9]),
    "pentatonic_minor": ("五声羽调式 (古风婉约 · 羽宫商角徵)", [0, 3, 5, 7, 10]),
    "dorian": ("多利亚调式 (Dorian · 史诗神秘)", [0, 2, 3, 5, 7, 9, 10]),
    "lydian": ("利底亚调式 (Lydian · 梦幻电影感)", [0, 2, 4, 6, 7, 9, 11]),
}

STYLES: Dict[str, Dict[str, object]] = {
    "sakamoto_neoclassical": {
        "label": "坂本龙一 / 新古典印象派 (毛毡钢琴+弦乐对话)",
        "default_bpm": 68.0,
        "default_root": 5,  # F major / D minor warmth
        "default_scale": "major",
        "description": "柔音毛毡钢琴(延音踏板) + 独奏大提琴 + 独奏小提琴复调对话 + 离调借用和声(IV→iv)",
    },
    "healing_piano": {
        "label": "久石让 / 治愈系钢琴 (十度分解+小提琴)",
        "default_bpm": 76.0,
        "default_root": 0,  # C major
        "default_scale": "major",
        "description": "音乐会三角钢琴 + 毛毡宽跨度分解和弦 + 独奏小提琴对位 + 温暖弦乐铺底",
    },
    "einaudi_minimal": {
        "label": "Einaudi / 极简电影推进 (催眠琶音+情绪爆发)",
        "default_bpm": 92.0,
        "default_root": 9,  # A minor
        "default_scale": "minor",
        "description": "三角钢琴极简主题 + 连续催眠琶音织体 + 独奏小提琴/大提琴层层叠进 + 静默喘息桥段",
    },
    "guofeng": {
        "label": "国风大师 / 民乐融合 (二胡滑音+竹笛+古筝刮奏)",
        "default_bpm": 76.0,
        "default_root": 9,  # A pentatonic minor
        "default_scale": "pentatonic_minor",
        "description": "深情二胡(真实滑音) + 悠扬竹笛呼应 + 古筝流水/刮奏 + 东方弦乐 + 中国大鼓",
    },
    "cinematic": {
        "label": "汉斯·季默 / 史诗管弦与管风琴 (星际穿越感)",
        "default_bpm": 86.0,
        "default_root": 2,  # D minor
        "default_scale": "minor",
        "description": "大教堂管风琴深沉低频 + 管弦弦乐群 + 圆号铜管 + 大提琴律动 + 史诗定音鼓",
    },
}

CHORD_INTERVALS: Dict[str, List[int]] = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "dom7": [0, 4, 7, 10],
    "maj9": [0, 4, 7, 11, 14],
    "m9": [0, 3, 7, 10, 14],
    "m6": [0, 3, 7, 9],
    "minmaj7": [0, 3, 7, 11],
    "add9": [0, 4, 7, 14],
    "madd9": [0, 3, 7, 14],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "quartal": [0, 5, 10, 14],
    "5": [0, 7, 12],
    "dim": [0, 3, 6],
}


@dataclass
class ChordSpec:
    offset: int                   # chord root semitones from project root
    quality: str                  # key in CHORD_INTERVALS
    roman: str                    # display roman numeral
    bass_offset: Optional[int] = None  # optional slash-chord bass semitones from project root

    def symbol(self, root_note: int) -> str:
        pc = (root_note + self.offset) % 12
        name = NOTE_NAMES_SHARP[pc]
        q_map = {
            "maj": "",
            "min": "m",
            "maj7": "maj7",
            "min7": "m7",
            "dom7": "7",
            "maj9": "maj9",
            "m9": "m9",
            "m6": "m6",
            "minmaj7": "m(maj7)",
            "add9": "add9",
            "madd9": "m(add9)",
            "sus2": "sus2",
            "sus4": "sus4",
            "quartal": "11",
            "5": "5",
            "dim": "dim",
        }
        sym = f"{name}{q_map.get(self.quality, '')}"
        if self.bass_offset is not None and (self.bass_offset % 12) != (self.offset % 12):
            bass_pc = (root_note + self.bass_offset) % 12
            sym += f"/{NOTE_NAMES_SHARP[bass_pc]}"
        return sym

    def bass_midi(self, root_note: int, base_octave: int = 2) -> int:
        bo = self.bass_offset if self.bass_offset is not None else self.offset
        pc = (root_note + bo) % 12
        pitch = 12 * (base_octave + 1) + pc
        # Keep bass in warm resonant register C2..E3 (36..52)
        while pitch < 36:
            pitch += 12
        while pitch > 52:
            pitch -= 12
        return pitch

    def midi_pitches(self, root_note: int, base_octave: int = 3) -> List[int]:
        base = 12 * (base_octave + 1) + ((root_note + self.offset) % 12)
        return [base + iv for iv in CHORD_INTERVALS.get(self.quality, [0, 4, 7])]


PROGRESSIONS: Dict[str, Dict[str, List[ChordSpec]]] = {
    "sakamoto_neoclassical": {
        "坂本离调诗意 (I-V/7-vi9-I/5-IVmaj7-ivm6-I/3-Vsus4)": [
            ChordSpec(0, "maj9", "Imaj9"),
            ChordSpec(7, "add9", "V/7", bass_offset=11),
            ChordSpec(9, "m9", "vi9"),
            ChordSpec(0, "add9", "I/5", bass_offset=7),
            ChordSpec(5, "maj7", "IVmaj7"),
            ChordSpec(5, "m6", "ivm6"),          # Modal mixture! Heartbreaking borrowed minor IV
            ChordSpec(0, "maj7", "I/3", bass_offset=4),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
        "圣诞快乐劳伦斯色彩 (IVmaj7-V/4-iii7-vi9-ii9-ivm6-Iadd9-Vsus4)": [
            ChordSpec(5, "maj7", "IVmaj7"),
            ChordSpec(7, "add9", "V/IV", bass_offset=5),
            ChordSpec(4, "min7", "iii7"),
            ChordSpec(9, "m9", "vi9"),
            ChordSpec(2, "m9", "ii9"),
            ChordSpec(5, "minmaj7", "iv(maj7)"),
            ChordSpec(0, "add9", "Iadd9"),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
        "印象派四度呼吸 (Imaj9-ii11-IVmaj7-ivm6)": [
            ChordSpec(0, "maj9", "Imaj9"),
            ChordSpec(2, "quartal", "ii11"),
            ChordSpec(5, "maj9", "IVmaj9"),
            ChordSpec(5, "m6", "ivm6"),
        ],
    },
    "healing_piano": {
        "久石让电影感 (IVmaj7-V/4-iii7-vi9-ii7-V-Imaj7-I/3)": [
            ChordSpec(5, "maj7", "IVmaj7"),
            ChordSpec(7, "add9", "V/IV", bass_offset=5),
            ChordSpec(4, "min7", "iii7"),
            ChordSpec(9, "m9", "vi9"),
            ChordSpec(2, "min7", "ii7"),
            ChordSpec(7, "sus4", "Vsus4"),
            ChordSpec(0, "maj7", "Imaj7"),
            ChordSpec(0, "add9", "I/3", bass_offset=4),
        ],
        "卡农下行低音 (I-V/7-vi7-iii/5-IVmaj7-I/3-ii7-Vsus4)": [
            ChordSpec(0, "add9", "Iadd9"),
            ChordSpec(7, "maj", "V/7", bass_offset=11),
            ChordSpec(9, "min7", "vi7"),
            ChordSpec(4, "min7", "iii/5", bass_offset=7),
            ChordSpec(5, "maj7", "IVmaj7"),
            ChordSpec(0, "add9", "I/3", bass_offset=4),
            ChordSpec(2, "min7", "ii7"),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
        "日系治愈 (IVmaj7-Vadd9-iii7-vi7)": [
            ChordSpec(5, "maj7", "IVmaj7"),
            ChordSpec(7, "add9", "Vadd9"),
            ChordSpec(4, "min7", "iii7"),
            ChordSpec(9, "min7", "vi7"),
        ],
        "Yiruma 温柔循环 (vi9-IVmaj7-Iadd9-V/7)": [
            ChordSpec(9, "m9", "vi9"),
            ChordSpec(5, "maj7", "IVmaj7"),
            ChordSpec(0, "add9", "Iadd9"),
            ChordSpec(7, "add9", "V/7", bass_offset=11),
        ],
    },
    "einaudi_minimal": {
        "Experience 推进循环 (i-bVI-bIII-bVII)": [
            ChordSpec(0, "madd9", "i"),
            ChordSpec(8, "maj7", "bVI"),
            ChordSpec(3, "add9", "bIII"),
            ChordSpec(10, "sus2", "bVII"),
        ],
        "下行咏叹调 (i-v/b7-bVImaj7-bIII/5-iv7-i/b3-ii-Vsus4)": [
            ChordSpec(0, "min", "i"),
            ChordSpec(7, "min", "v/b7", bass_offset=10),
            ChordSpec(8, "maj7", "bVI"),
            ChordSpec(3, "maj", "bIII/5", bass_offset=7),
            ChordSpec(5, "min7", "iv7"),
            ChordSpec(0, "min", "i/b3", bass_offset=3),
            ChordSpec(2, "min7", "ii7"),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
        "光之黎明 (i-bVII-bVI-Vsus4)": [
            ChordSpec(0, "m9", "i9"),
            ChordSpec(10, "add9", "bVII"),
            ChordSpec(8, "maj7", "bVImaj7"),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
    },
    "guofeng": {
        "烟雨江南 · 羽调式 (i-bVII-bVI-Vsus4)": [
            ChordSpec(0, "madd9", "i(羽)"),
            ChordSpec(10, "sus2", "bVII(徵)"),
            ChordSpec(8, "maj7", "bVI(角)"),
            ChordSpec(7, "sus4", "Vsus4(商)"),
        ],
        "兰亭水墨 · 下行国风 (i-bIII/b7-bVI-bIII/5-iv7-i/b3-bVII-i)": [
            ChordSpec(0, "min7", "i"),
            ChordSpec(3, "add9", "bIII/b7", bass_offset=10),
            ChordSpec(8, "maj7", "bVI"),
            ChordSpec(3, "sus2", "bIII/5", bass_offset=7),
            ChordSpec(5, "min7", "iv7"),
            ChordSpec(0, "madd9", "i/b3", bass_offset=3),
            ChordSpec(10, "sus2", "bVII"),
            ChordSpec(0, "sus2", "i"),
        ],
        "江湖侠气 · 沧海 (i-bVI-bVII-i)": [
            ChordSpec(0, "min7", "i"),
            ChordSpec(8, "add9", "bVI"),
            ChordSpec(10, "sus2", "bVII"),
            ChordSpec(0, "sus2", "i"),
        ],
        "青瓷宫调 · 悠然 (I-V/7-vi-iii-IV-I/3-ii7-Vsus4)": [
            ChordSpec(0, "add9", "I(宫)"),
            ChordSpec(7, "sus2", "V/7", bass_offset=11),
            ChordSpec(9, "min7", "vi(羽)"),
            ChordSpec(4, "min7", "iii(角)"),
            ChordSpec(5, "maj7", "IV"),
            ChordSpec(0, "add9", "I/3", bass_offset=4),
            ChordSpec(2, "min7", "ii(商)"),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
    },
    "cinematic": {
        "星际穿越 · 管风琴史诗 (bVImaj7-bVII-i-bIII/5)": [
            ChordSpec(8, "maj7", "bVImaj7"),
            ChordSpec(10, "add9", "bVII"),
            ChordSpec(0, "madd9", "i"),
            ChordSpec(3, "add9", "bIII/5", bass_offset=7),
        ],
        "盗梦空间 Time 循环 (i-v-bVII-IV-bVI-bIII-bVII-Vsus4)": [
            ChordSpec(0, "madd9", "i"),
            ChordSpec(7, "min", "v"),
            ChordSpec(10, "add9", "bVII"),
            ChordSpec(5, "maj", "IV"),
            ChordSpec(8, "maj7", "bVI"),
            ChordSpec(3, "add9", "bIII"),
            ChordSpec(10, "sus2", "bVII"),
            ChordSpec(7, "sus4", "Vsus4"),
        ],
        "汉斯·季默史诗 (i-bVI-bIII-bVII)": [
            ChordSpec(0, "madd9", "i"),
            ChordSpec(8, "maj7", "bVI"),
            ChordSpec(3, "add9", "bIII"),
            ChordSpec(10, "5", "bVII"),
        ],
    },
}


def midi_to_name(pitch: int) -> str:
    octave = (pitch // 12) - 1
    return f"{NOTE_NAMES_SHARP[pitch % 12]}{octave}"


def get_scale_pcs(root_note: int, scale_name: str) -> List[int]:
    _, intervals = SCALES.get(scale_name, SCALES["major"])
    return sorted({(root_note + iv) % 12 for iv in intervals})


def is_in_scale(pitch: int, root_note: int, scale_name: str) -> bool:
    return (pitch % 12) in get_scale_pcs(root_note, scale_name)


def snap_to_scale(pitch: int, root_note: int, scale_name: str) -> int:
    pcs = set(get_scale_pcs(root_note, scale_name))
    if (pitch % 12) in pcs:
        return pitch
    for delta in (1, -1, 2, -2, 3, -3):
        cand = pitch + delta
        if 0 <= cand <= 127 and (cand % 12) in pcs:
            return cand
    return pitch


def get_scale_pitches(root_note: int, scale_name: str, low_midi: int, high_midi: int) -> List[int]:
    pcs = set(get_scale_pcs(root_note, scale_name))
    return [p for p in range(low_midi, high_midi + 1) if (p % 12) in pcs]


def humanize_notes(
    notes: Sequence[Note],
    timing_jitter_beats: float = 0.018,
    velocity_jitter: int = 7,
    rng: Optional[random.Random] = None,
) -> List[Note]:
    """Apply subtle musical timing micro-offsets, beat-accent shaping & velocity breathing."""
    r = rng or random.Random()
    out: List[Note] = []
    for n in notes:
        beat_in_bar = n.start % 4.0
        accent = 0
        if abs(beat_in_bar) < 0.06:
            accent = 5
        elif abs(beat_in_bar - 2.0) < 0.06:
            accent = 2
        elif abs(beat_in_bar % 1.0 - 0.5) < 0.08:
            accent = -4

        dt = r.gauss(0.0, timing_jitter_beats * 0.55)
        dt = max(-timing_jitter_beats, min(timing_jitter_beats, dt))
        new_start = max(0.0, n.start + dt)
        dv = r.randint(-velocity_jitter, velocity_jitter) + accent
        new_vel = max(18, min(124, n.velocity + dv))
        out.append(
            Note(
                pitch=n.pitch,
                start=round(new_start, 4),
                duration=n.duration,
                velocity=new_vel,
                slide_from=n.slide_from,
            )
        )
    return out


# ---------------- Harmony & Voicing Helpers ----------------

def _chord_tone_candidates(chord: ChordSpec, root_note: int, low: int, high: int) -> List[int]:
    base_pcs = {(root_note + chord.offset + iv) % 12 for iv in CHORD_INTERVALS.get(chord.quality, [0, 4, 7])}
    return [p for p in range(low, high + 1) if (p % 12) in base_pcs]


def _nearest_pitch(target: int, candidates: List[int]) -> int:
    if not candidates:
        return target
    return min(candidates, key=lambda p: (abs(p - target), p))


def _voice_lead_chord(chord: ChordSpec, root_note: int, center: int = 60, max_voices: int = 4) -> List[int]:
    """Smooth close/open chord voicing clustered musically around `center`."""
    ivs = CHORD_INTERVALS.get(chord.quality, [0, 4, 7])
    c_root_pc = (root_note + chord.offset) % 12
    voiced: List[int] = []
    for iv in ivs[:max_voices]:
        pc = (c_root_pc + iv) % 12
        # Find octave nearest center
        best = min(range(center - 14, center + 15), key=lambda p: abs(p - center) if p % 12 == pc else 999)
        if best not in voiced:
            voiced.append(best)
    return sorted(voiced)


# ---------------- Accompaniment Texture Generators ----------------

def _generate_sakamoto_piano_accomp(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    energy: float,
    is_sparse: bool,
) -> List[Note]:
    """Intimate impressionist rolled chords & open-5th/9th Sakamoto left-hand breathing."""
    notes: List[Note] = []
    base_vel = int(42 + 30 * energy)
    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        bass = c.bass_midi(root_note, base_octave=2)
        voicing = _voice_lead_chord(c, root_note, center=58, max_voices=4)
        # Ensure voicing stays above bass
        voicing = [p + 12 if p <= bass + 4 else p for p in voicing]

        if is_sparse:
            # Soft rolled chord on beat 1, gentle inner echo on beat 3
            notes.append(Note(bass, bar_beat, 3.85, base_vel))
            for idx, p in enumerate(voicing[:3]):
                notes.append(Note(p, bar_beat + 0.045 * (idx + 1), 3.7, max(28, base_vel - 7)))
            if len(voicing) >= 2:
                notes.append(Note(voicing[-1], bar_beat + 2.5, 1.4, max(26, base_vel - 12)))
        else:
            # Flowing poetic accompaniment with delicate syncopated breath (strict chord tones for slash chords!)
            notes.append(Note(bass, bar_beat, 3.85, base_vel + 2))
            mid_cands = _chord_tone_candidates(c, root_note, bass + 4, bass + 11)
            mid_tone = _nearest_pitch(bass + 7, mid_cands) if mid_cands else voicing[0]
            notes.append(Note(mid_tone, bar_beat + 0.5, 3.2, base_vel - 8))
            notes.append(Note(voicing[0], bar_beat + 1.0, 2.7, base_vel - 6))
            if len(voicing) >= 2:
                notes.append(Note(voicing[1], bar_beat + 1.5, 2.2, base_vel - 10))
            if len(voicing) >= 3:
                notes.append(Note(voicing[2], bar_beat + 2.0, 1.85, base_vel - 5))
            notes.append(Note(voicing[-1], bar_beat + 3.0, 0.95, base_vel - 9))
            if energy >= 0.72 and len(voicing) >= 2:
                notes.append(Note(voicing[1], bar_beat + 3.5, 0.48, base_vel - 12))
    return notes


def _generate_hisaishi_wide_arp(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    energy: float,
    is_sparse: bool,
) -> List[Note]:
    """Wide-span 10th broken-chord piano pattern (Joe Hisaishi / Yiruma signature, slash-chord safe)."""
    notes: List[Note] = []
    base_vel = int(42 + 30 * energy)
    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        bass = c.bass_midi(root_note, base_octave=2)
        c_tones_mid = _chord_tone_candidates(c, root_note, bass + 5, bass + 18)
        c_tones_hi = _chord_tone_candidates(c, root_note, bass + 12, min(68, bass + 24))
        fifth = _nearest_pitch(bass + 7, c_tones_mid) if c_tones_mid else (bass + 7)
        octave = _nearest_pitch(bass + 12, c_tones_mid) if c_tones_mid else (bass + 12)
        tenth = _nearest_pitch(bass + 16, c_tones_hi) if c_tones_hi else (bass + 16)
        ninth = _nearest_pitch(bass + 14, c_tones_hi) if c_tones_hi else tenth

        if is_sparse:
            seq = [(0.0, bass, 3.8, 0), (0.5, fifth, 3.2, -7), (1.0, tenth, 2.7, -4), (2.5, octave, 1.4, -10)]
        else:
            seq = [
                (0.0, bass, 3.85, 4),
                (0.5, fifth, 1.4, -7),
                (1.0, tenth, 1.6, -4),
                (1.5, octave, 1.2, -10),
                (2.0, ninth if energy > 0.55 else tenth, 1.5, -5),
                (2.5, tenth, 1.1, -7),
                (3.0, octave, 0.9, -9),
                (3.5, fifth, 0.5, -11),
            ]
        for off, p, dur, dv in seq:
            notes.append(Note(max(33, min(68, p)), bar_beat + off, dur, max(24, min(108, base_vel + dv))))
    return notes


def _generate_einaudi_ostinato(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    energy: float,
    density: str = "eighth",  # "sparse" | "eighth" | "sixteenth"
) -> List[Note]:
    """Hypnotic Ludovico Einaudi minimalist rolling arpeggio engine."""
    notes: List[Note] = []
    base_vel = int(48 + 38 * energy)
    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        bass = c.bass_midi(root_note, base_octave=2)
        voicing = _voice_lead_chord(c, root_note, center=60, max_voices=4)
        while len(voicing) < 3:
            voicing.append(voicing[-1] + 5)

        # Deep grounding bass pulse
        notes.append(Note(bass, bar_beat, 3.85, min(112, base_vel + 8)))
        if energy >= 0.68:
            notes.append(Note(bass + 12, bar_beat + 2.0, 1.85, base_vel))

        if density == "sparse":
            pattern = [voicing[0], voicing[1], voicing[2], voicing[1]]
            for step, p in enumerate(pattern):
                notes.append(Note(p, bar_beat + step * 1.0, 1.35, base_vel - 6))
        elif density == "eighth":
            # Driving 3+3+2 rhythmic grouping (Einaudi signature pulse!)
            pattern = [
                voicing[0], voicing[1], voicing[2],
                voicing[0], voicing[1], voicing[2],
                voicing[1], voicing[2],
            ]
            accents = [4, -6, -3, 3, -6, -3, 2, -5]
            for step, (p, acc) in enumerate(zip(pattern, accents)):
                notes.append(Note(p, bar_beat + step * 0.5, 0.65, max(26, base_vel + acc)))
        else:
            # Swirling 16th-note climax ostinato
            ext = voicing + [voicing[0] + 12]
            pattern = [ext[0], ext[1], ext[2], ext[3], ext[2], ext[1], ext[0], ext[2]] * 2
            for step, p in enumerate(pattern):
                acc = 6 if step % 4 == 0 else (-5 if step % 2 == 1 else -1)
                notes.append(Note(p, bar_beat + step * 0.25, 0.36, max(28, min(115, base_vel + acc))))
    return notes


def _generate_guzheng_master(
    chords: List[ChordSpec],
    root_note: int,
    scale_name: str,
    start_bar: int,
    energy: float,
    rng: random.Random,
    gliss_on_first_bar: bool = True,
) -> List[Note]:
    """Authentic Guzheng flowing water arpeggios + iconic pentatonic GuaZou (刮奏) sweep."""
    notes: List[Note] = []
    scale_pool = get_scale_pitches(root_note, scale_name, 48, 84)
    base_vel = int(50 + 36 * energy)

    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        bass = c.bass_midi(root_note, base_octave=2)
        notes.append(Note(bass + 12 if bass < 43 else bass, bar_beat, 2.2, min(108, base_vel + 6)))

        # Pentatonic GuaZou glissando sweep leading into phrase boundary
        if (gliss_on_first_bar and bar_i == 0) or (bar_i % 4 == 3 and energy >= 0.52):
            sweep_start = bar_beat + (3.15 if bar_i % 4 == 3 else 0.0)
            sweep_pitches = [p for p in scale_pool if 55 <= p <= 81]
            if len(sweep_pitches) >= 6:
                chosen = sweep_pitches[:8] if bar_i == 0 else sweep_pitches[-8:]
                for si, sp in enumerate(chosen):
                    notes.append(
                        Note(
                            sp,
                            round(sweep_start + si * 0.085, 4),
                            0.9,
                            max(34, min(112, base_vel - 14 + si * 4)),
                        )
                    )

        tones = _chord_tone_candidates(c, root_note, 52, 76)
        if not tones:
            tones = scale_pool[:5]
        # Flowing harp/guzheng water pattern
        step_beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5] if energy >= 0.45 else [0.0, 1.0, 2.0, 3.0]
        for idx, sb in enumerate(step_beats):
            if bar_i == 0 and gliss_on_first_bar and sb < 0.7:
                continue
            if bar_i % 4 == 3 and energy >= 0.52 and sb >= 3.0:
                continue
            p = tones[idx % len(tones)]
            if idx in (2, 6) and p + 12 <= 82 and rng.random() < 0.45:
                p += 12
            vel = base_vel + (4 if idx % 4 == 0 else -7)
            notes.append(Note(p, bar_beat + sb, 1.15, max(28, min(112, vel))))
    return notes


def _generate_strings_pad(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    energy: float,
    register: int = 60,
) -> List[Note]:
    notes: List[Note] = []
    vel = int(42 + 40 * energy)
    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        voiced = _voice_lead_chord(c, root_note, center=register, max_voices=3)
        for p in voiced:
            notes.append(Note(p, bar_beat, 3.92, vel))
    return notes


def _generate_pipe_organ_bed(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    energy: float,
) -> List[Note]:
    """Massive cathedral pipe organ pedals + open 5th chordal pillars (Interstellar style)."""
    notes: List[Note] = []
    vel = int(46 + 52 * energy)
    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        bass = c.bass_midi(root_note, base_octave=2)
        notes.append(Note(bass, bar_beat, 3.94, min(116, vel + 6)))
        notes.append(Note(bass + 12, bar_beat, 3.94, vel))
        if energy >= 0.65:
            notes.append(Note(bass + 19, bar_beat, 3.94, max(36, vel - 8)))
    return notes


def _generate_cello_ostinato(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    energy: float,
) -> List[Note]:
    notes: List[Note] = []
    vel = int(52 + 42 * energy)
    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        bass = c.bass_midi(root_note, base_octave=2)
        cands = _chord_tone_candidates(c, root_note, bass + 4, bass + 10)
        fifth = _nearest_pitch(bass + 7, cands) if cands else (bass + 7)
        if energy < 0.48:
            notes.append(Note(bass, bar_beat, 3.85, vel - 4))
        elif energy < 0.74:
            for beat in (0.0, 1.0, 2.0, 3.0):
                p = bass if beat in (0.0, 2.0) else fifth
                notes.append(Note(p, bar_beat + beat, 0.92, vel + (6 if beat == 0.0 else -6)))
        else:
            # Driving 8th-note Zimmer ostinato
            for step in range(8):
                p = bass if step % 4 != 3 else fifth
                v = vel + (10 if step in (0, 3, 6) else -8)
                notes.append(Note(p, bar_beat + step * 0.5, 0.44, max(32, min(120, v))))
    return notes


def _generate_epic_percussion(bars: int, start_bar: int, energy: float, style: str) -> List[Note]:
    notes: List[Note] = []
    if energy < 0.36:
        return notes
    for bar_i in range(bars):
        b = (start_bar + bar_i) * 4.0
        if style == "guofeng":
            if bar_i == 0 and energy >= 0.62:
                notes.append(Note(49, b, 2.0, int(52 + 26 * energy)))
            if bar_i % 2 == 0 or energy >= 0.72:
                notes.append(Note(36, b, 1.0, int(62 + 32 * energy)))
            if energy >= 0.68:
                notes.append(Note(38, b + 2.0, 0.4, int(46 + 24 * energy)))
                if bar_i % 2 == 1:
                    notes.append(Note(36, b + 3.0, 0.8, int(56 + 26 * energy)))
        else:  # cinematic
            if bar_i == 0 and energy >= 0.74:
                notes.append(Note(49, b, 2.5, int(68 + 30 * energy)))
            if energy < 0.64:
                notes.append(Note(36, b, 1.2, int(66 + 22 * energy)))
                if bar_i % 2 == 1:
                    notes.append(Note(43, b + 2.5, 0.8, int(58 + 20 * energy)))
            else:
                notes.append(Note(36, b, 1.0, int(86 + 28 * energy)))
                notes.append(Note(42, b + 0.5, 0.2, 46))
                notes.append(Note(43, b + 1.5, 0.6, int(66 + 24 * energy)))
                notes.append(Note(38, b + 2.0, 0.4, int(68 + 26 * energy)))
                notes.append(Note(36, b + 2.5, 0.8, int(76 + 26 * energy)))
                notes.append(Note(45, b + 3.0, 0.6, int(66 + 24 * energy)))
                if bar_i == bars - 1:
                    for k in range(4):
                        notes.append(Note(43, b + 2.0 + k * 0.5, 0.45, 70 + k * 10))
    return notes


# ---------------- Expressive A-A'-B-C Iconic Motif Melody & Clash-Free Counterpoint ----------------

# Each 2-bar hook is a list of (beat_offset_in_2bars, duration_beats, scale_step_offset_from_anchor)
# Designed with real musical phrasing: singing peaks, breathing rests, and clear resolutions.
STYLE_HOOKS: Dict[str, List[List[Tuple[float, float, int]]]] = {
    "sakamoto_neoclassical": [
        # Poetic longing arch (inspired by Merry Christmas Mr. Lawrence / Aqua)
        [(0.0, 1.5, 0), (1.5, 0.5, 1), (2.0, 1.5, 2), (3.5, 0.5, 1), (4.0, 2.5, 0), (6.5, 1.0, -1)],
        # Delicate sighing descent with wide silence
        [(0.5, 1.0, 2), (1.5, 1.5, 1), (3.0, 1.0, 0), (4.0, 3.0, -1)],
        # Floating impressionist 4th/5th suspension
        [(0.0, 2.0, 0), (2.0, 1.0, 3), (3.0, 1.0, 2), (4.0, 2.0, 1), (6.0, 1.5, 0)],
    ],
    "healing_piano": [
        # Lyrical Hisaishi/Yiruma singing motif
        [(0.0, 1.0, 0), (1.0, 0.5, 1), (1.5, 1.0, 2), (2.5, 1.5, 4), (4.0, 1.0, 3), (5.0, 1.0, 2), (6.0, 1.8, 1)],
        # Tender bell-like rising question & gentle turn
        [(0.5, 0.5, 0), (1.0, 1.0, 2), (2.0, 0.5, 3), (2.5, 1.5, 2), (4.0, 1.5, 1), (5.5, 0.5, 2), (6.0, 1.8, 0)],
        # Nostalgic summer breeze arch
        [(0.0, 1.5, 2), (1.5, 0.5, 3), (2.0, 1.0, 4), (3.0, 1.0, 2), (4.0, 2.0, 1), (6.0, 1.8, 0)],
    ],
    "einaudi_minimal": [
        # Hypnotic soaring minimalist motif
        [(0.0, 1.5, 0), (1.5, 1.5, 2), (3.0, 1.0, 1), (4.0, 1.5, 2), (5.5, 1.5, 4), (7.0, 1.0, 3)],
        # Insistent emotional pulse climbing upwards
        [(0.0, 1.0, 0), (1.0, 1.0, 1), (2.0, 2.0, 2), (4.0, 1.0, 2), (5.0, 1.0, 3), (6.0, 1.9, 4)],
    ],
    "guofeng": [
        # Classic pentatonic longing cry (Erhu/Dizi)
        [(0.0, 1.5, 0), (1.5, 0.5, 1), (2.0, 1.0, 2), (3.0, 1.0, 1), (4.0, 2.0, 0), (6.0, 1.6, -1)],
        # Flowing Jiangnan graceful turn
        [(0.0, 1.0, 2), (1.0, 0.5, 3), (1.5, 0.5, 2), (2.0, 1.5, 1), (3.5, 0.5, 0), (4.0, 3.2, 1)],
        # Noble sword & moonlight leap
        [(0.0, 2.0, 0), (2.0, 1.0, 3), (3.0, 1.0, 2), (4.0, 1.5, 1), (5.5, 0.5, 0), (6.0, 1.8, -1)],
    ],
    "cinematic": [
        # Noble Zimmer sweeping horizon theme
        [(0.0, 2.0, 0), (2.0, 1.0, 2), (3.0, 1.0, 1), (4.0, 3.6, 0)],
        # Heroic rising brass/strings call
        [(0.0, 1.5, 0), (1.5, 0.5, 1), (2.0, 2.0, 3), (4.0, 2.0, 2), (6.0, 1.8, 1)],
    ],
}


def _generate_poetic_melody(
    style: str,
    root_note: int,
    scale_name: str,
    chords: List[ChordSpec],
    start_bar: int,
    energy: float,
    rng: random.Random,
    register_shift: int = 0,
    motif_seed_steps: Optional[List[int]] = None,
    use_slides: bool = False,
) -> Tuple[List[Note], List[int]]:
    """Generate a memorable A-A'-B-C period melody anchored cleanly to chord tones."""
    low_m = 64 + register_shift
    high_m = 85 + register_shift
    scale_pool = get_scale_pitches(root_note, scale_name, low_m, high_m)
    if not scale_pool:
        scale_pool = list(range(64, 86))

    hooks = STYLE_HOOKS.get(style, STYLE_HOOKS["healing_piano"])
    if motif_seed_steps is not None and len(motif_seed_steps) == 1:
        hook_idx = motif_seed_steps[0] % len(hooks)
    else:
        hook_idx = rng.randrange(len(hooks))
    base_hook = hooks[hook_idx]

    notes: List[Note] = []
    prev_pitch: Optional[int] = None
    base_vel = int(66 + 34 * energy)
    mid_idx = len(scale_pool) // 2

    # Process in 2-bar thematic phrases (forming A - A' - B - C across 8 bars!)
    n_bars = len(chords)
    for phrase_idx in range(0, n_bars, 2):
        phrase_slot = (phrase_idx // 2) % 4  # 0=A, 1=A', 2=B (lift!), 3=C (resolve!)
        c0 = chords[phrase_idx]
        c1 = chords[min(n_bars - 1, phrase_idx + 1)]
        phrase_start_beat = (start_bar + phrase_idx) * 4.0

        # Pick musical anchor pitch in scale_pool (chord tone of bar 0, lifted on B!)
        lift_semis = 0 if phrase_slot in (0, 1) else (5 if phrase_slot == 2 else 2)
        target_center = scale_pool[min(len(scale_pool) - 1, max(0, mid_idx + (2 if phrase_slot == 2 else 0)))]
        c0_tones = _chord_tone_candidates(c0, root_note, low_m + lift_semis // 2, high_m)
        anchor_pitch = _nearest_pitch(target_center, c0_tones) if c0_tones else target_center
        anchor_idx = scale_pool.index(anchor_pitch) if anchor_pitch in scale_pool else mid_idx

        # Slightly vary C (phrase_slot == 3) to land on a calm, resonant resolution
        if phrase_slot == 3:
            phrase_events = [(0.0, 1.5, 1), (1.5, 1.0, 0), (2.5, 1.5, -1), (4.0, 3.3, 0)]
        else:
            phrase_events = base_hook

        for ei, (off, dur, step) in enumerate(phrase_events):
            if phrase_idx + int(off // 4.0) >= n_bars:
                break
            cur_chord = c0 if off < 4.0 else c1
            is_last_note = (ei == len(phrase_events) - 1)
            idx = max(0, min(len(scale_pool) - 1, anchor_idx + step))
            pitch = scale_pool[idx]

            # Snap strong downbeats, final resolution tones, AND any dissonant avoid-notes cleanly onto chord tones!
            ctones = _chord_tone_candidates(cur_chord, root_note, low_m, high_m)
            chord_pcs = {(root_note + cur_chord.offset + iv) % 12 for iv in CHORD_INTERVALS.get(cur_chord.quality, [0, 4, 7])}
            bass_pc = (root_note + (cur_chord.bass_offset if cur_chord.bass_offset is not None else cur_chord.offset)) % 12
            ref_pcs = chord_pcs | {bass_pc}
            is_semitone_clash = any((pitch - rp) % 12 in (1, 11) for rp in ref_pcs)

            if (abs(off % 4.0) < 0.05 or is_last_note or is_semitone_clash) and ctones:
                # Prefer chord tones that don't clash a semitone with the bass note either
                clean_ctones = [ct for ct in ctones if (ct - bass_pc) % 12 not in (1, 11)]
                pitch = _nearest_pitch(pitch, clean_ctones or ctones)

            # Phrase-level expressive dynamic curve (swells naturally into B, softens on C)
            slot_boost = {0: 0, 1: 3, 2: 11, 3: -6}.get(phrase_slot, 0)
            vel = max(42, min(116, base_vel + slot_boost + (5 if abs(off % 4.0) < 0.05 else -4)))
            if phrase_slot == 3 and is_last_note:
                vel = max(38, vel - 10)

            # Expressive portamento slide for Erhu / Violin / Dizi
            slide_from: Optional[int] = None
            if use_slides and prev_pitch is not None and dur >= 0.85:
                diff = pitch - prev_pitch
                if 2 <= abs(diff) <= 7 and rng.random() < 0.65:
                    slide_from = prev_pitch
                elif ei == 0 and rng.random() < 0.40:
                    slide_from = max(50, pitch - 2)

            notes.append(
                Note(
                    pitch=pitch,
                    start=phrase_start_beat + off,
                    duration=dur,
                    velocity=vel,
                    slide_from=slide_from,
                )
            )
            prev_pitch = pitch

    return notes, [hook_idx]


def _has_dissonant_clash(pitch: int, start: float, dur: float, ref_notes: Sequence[Note]) -> bool:
    """Check if a counterpoint note clashes a harsh minor 2nd / major 7th against simultaneous melody."""
    end = start + dur
    for rn in ref_notes:
        if rn.start < end - 0.1 and rn.end > start + 0.1:
            iv = abs(pitch - rn.pitch) % 12
            if iv in (1, 11):
                return True
    return False


def _generate_counterpoint_dialogue(
    chords: List[ChordSpec],
    root_note: int,
    scale_name: str,
    start_bar: int,
    energy: float,
    low_m: int,
    high_m: int,
    rng: random.Random,
    use_slides: bool = True,
    melody_ref: Sequence[Note] = (),
) -> List[Note]:
    """Weave a lush, clash-free solo cello/violin/dizi counter-melody."""
    notes: List[Note] = []
    scale_pool = get_scale_pitches(root_note, scale_name, low_m, high_m)
    if not scale_pool:
        return notes

    vel = int(46 + 34 * energy)
    prev_pitch: Optional[int] = None

    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        tones = _chord_tone_candidates(c, root_note, low_m, high_m)
        if not tones:
            tones = scale_pool

        def pick_clean(preferred_target: int, st: float, dr: float) -> int:
            ordered = sorted(tones, key=lambda p: abs(p - preferred_target))
            for cand in ordered:
                if not _has_dissonant_clash(cand, st, dr, melody_ref):
                    return cand
            return ordered[0]

        if bar_i % 2 == 0:
            st, dr = bar_beat + 1.5, 2.35
            p1 = pick_clean(tones[len(tones) // 2], st, dr)
            slide = prev_pitch if (use_slides and prev_pitch is not None and 2 <= abs(p1 - prev_pitch) <= 7) else None
            notes.append(Note(p1, st, dr, vel, slide_from=slide))
            prev_pitch = p1
        else:
            st1, dr1 = bar_beat, 1.85
            st2, dr2 = bar_beat + 2.0, 1.9
            p1 = pick_clean((prev_pitch or tones[0]) + 2, st1, dr1)
            p2 = pick_clean(p1 - 2, st2, dr2)
            slide1 = prev_pitch if (use_slides and prev_pitch is not None and abs(p1 - prev_pitch) <= 7) else None
            slide2 = p1 if (use_slides and 1 <= abs(p2 - p1) <= 5) else None
            notes.append(Note(p1, st1, dr1, vel + 3, slide_from=slide1))
            notes.append(Note(p2, st2, dr2, max(34, vel - 6), slide_from=slide2))
            prev_pitch = p2
    return notes


# ---------------- Full Multi-Track Project Generator ----------------

def generate_project(
    style: str = "sakamoto_neoclassical",
    title: str = "",
    root_note: Optional[int] = None,
    scale_name: Optional[str] = None,
    bpm: Optional[float] = None,
    progression_name: Optional[str] = None,
    structure_preset: str = "standard",
    seed: Optional[int] = None,
) -> Project:
    """Generate a v2.0 masterpiece-grade multi-track instrumental arrangement skeleton."""
    if style not in STYLES:
        style = "sakamoto_neoclassical"
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    info = STYLES[style]

    root = int(info["default_root"]) if root_note is None else (root_note % 12)
    scale = str(info["default_scale"]) if scale_name is None else scale_name
    tempo = float(info["default_bpm"]) if bpm is None else float(bpm)

    progs = PROGRESSIONS[style]
    if progression_name and progression_name in progs:
        chord_cycle = progs[progression_name]
    else:
        chord_cycle = next(iter(progs.values()))

    # Section blueprints with dramatic macro-dynamic arcs & breathing breakdowns
    if structure_preset == "short":
        blueprint = [
            ("Intro · 序章微光", 4, 0.28),
            ("A · 主题诉说", 8, 0.56),
            ("B · 情绪升华", 8, 0.86),
            ("Outro · 余韵渐慢", 4, 0.24),
        ]
    elif structure_preset == "epic":
        blueprint = [
            ("Intro · 孤寂引子", 4, 0.26),
            ("A · 主题初现", 8, 0.54),
            ("B · 情感推进", 8, 0.78),
            ("Bridge · 静默喘息", 4, 0.34),   # Hushed breath before climax!
            ("Climax · 终极绽放", 8, 0.96),
            ("Outro · 归于宁静", 4, 0.22),
        ]
    else:  # standard (28 bars, rich arc)
        blueprint = [
            ("Intro · 序幕呼吸", 4, 0.28),
            ("A · 主题叙事", 8, 0.55),
            ("B · 高潮绽放", 8, 0.88),
            ("Bridge · 静谧独白", 4, 0.38),
            ("Outro · 渐慢尾奏", 4, 0.24),
        ]

    def tile_chords(n_bars: int) -> List[ChordSpec]:
        return [chord_cycle[i % len(chord_cycle)] for i in range(n_bars)]

    default_story_map: Dict[str, List[Tuple[str, str]]] = {
        "sakamoto_neoclassical": [
            ("孤寂静谧", "冬夜细雨滴落窗台，高音微光轻声试探，多留白呼吸"),
            ("温柔怀旧", "旧日回忆缓缓浮现，柔音钢琴倾诉，大提琴温暖低语"),
            ("忧伤释放", "压抑的情感涌上心头，小提琴与弦乐层层交织升腾"),
            ("静默喘息", "世界骤然安静，只有钢琴独白在雪夜里轻声叹息"),
            ("释然余韵", "落雪无声渐远，最后一个和弦慢慢融化在夜色中"),
        ],
        "healing_piano": [
            ("清新微光", "清晨阳光透过树叶洒下，晶莹琴声像微风与露珠"),
            ("温暖治愈", "夏末微风拂过海面，十度流水琴声温柔陪伴"),
            ("希望飞翔", "冲破云层看见蔚蓝晴空，小提琴与弦乐群明亮升腾"),
            ("温柔回望", "夕阳晚霞染红天际，只剩钢琴轻声回味旧梦"),
            ("宁静余韵", "晚风渐息，繁星初现，旋律慢慢归于宁静"),
        ],
        "einaudi_minimal": [
            ("静谧微光", "黎明前的微光，极简钢琴孤单而坚定地低声律动"),
            ("坚定启程", "时间脚步加速，催眠琶音如潮汐与脉搏稳步推进"),
            ("激昂爆发", "破晓光芒冲破黑暗，全员弦乐与小提琴澎湃攀升"),
            ("静默喘息", "风暴前的骤停，只有钢琴清澈的呼吸与留白"),
            ("释然余韵", "曙光铺满大地，余韵温柔缓缓渐慢消散"),
        ],
        "guofeng": [
            ("烟雨空灵", "江南薄雾竹林，孤单远山竹笛与古筝轻拨水波"),
            ("婉约思念", "小桥流水烟雨青瓷，二胡深情滑音娓娓倾诉"),
            ("侠意激昂", "云海翻涌江湖壮阔，二胡竹笛呼应，古筝刮奏与大鼓齐鸣"),
            ("残月独白", "夜色寂静残月如钩，竹笛与古筝留白轻叹"),
            ("山水余韵", "扁舟远去水墨留白，琴声余韵消散在山谷"),
        ],
        "cinematic": [
            ("苍茫神秘", "无垠宇宙深空微光，孤寂钢琴脉冲与深沉管风琴低鸣"),
            ("命运启程", "星舰穿越星云，大提琴急促律动如心跳稳步加速"),
            ("史诗震撼", "冲出虫洞看见璀璨星海，管风琴、圆号与弦乐群全员震撼齐鸣"),
            ("失重漂浮", "星际静默失重漂浮，远方微光中只有管风琴与钢琴低语"),
            ("永恒余韵", "归于宇宙永恒宁静，宽广和弦在星海深处缓缓渐远"),
        ],
    }
    story_lines = default_story_map.get(style, default_story_map["sakamoto_neoclassical"])

    sections: List[SectionMarker] = []
    cur_bar = 0
    for idx_s, (sec_name, n_bars, energy) in enumerate(blueprint):
        sc = tile_chords(n_bars)
        emo, img = story_lines[min(idx_s, len(story_lines) - 1)]
        sections.append(
            SectionMarker(
                name=sec_name,
                start_bar=cur_bar,
                bars=n_bars,
                chords=[c.symbol(root) for c in sc],
                energy=energy,
                emotion=emo,
                imagery=img,
            )
        )
        cur_bar += n_bars

    default_titles = {
        "sakamoto_neoclassical": "冬日雨迹 · Rain in Winter",
        "healing_piano": "夏末微风 · Late Summer Breeze",
        "einaudi_minimal": "晨曦微光 · Dawn Arpeggio",
        "guofeng": "烟雨青瓷 · Misty Celadon",
        "cinematic": "星海彼岸 · Beyond the Horizon",
    }

    # Construct tracks with stage depth (pan, EQ, reverb sends, sustain pedal) & mastering preset
    tracks: List[Track] = []
    if style == "sakamoto_neoclassical":
        t_mel = Track(
            name="主奏 · 坂本柔音毛毡钢琴",
            instrument="felt_piano",
            role="melody",
            color="#58A6FF",
            volume_db=-2.2,
            pan=-0.04,
            reverb_send=0.44,
            delay_send=0.06,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=-0.5, mid_gain_db=0.0, high_gain_db=0.0),
        )
        t_acc = Track(
            name="和声 · 毛毡延音伴奏",
            instrument="felt_piano",
            role="chords",
            color="#A371F7",
            volume_db=-4.5,
            pan=0.06,
            reverb_send=0.48,
            delay_send=0.04,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=0.0, mid_gain_db=-1.5, high_gain_db=-1.5),
        )
        t_cello = Track(
            name="复调 · 独奏大提琴对话",
            instrument="solo_cello",
            role="counter",
            color="#F0883E",
            volume_db=-4.0,
            pan=-0.26,
            reverb_send=0.46,
            delay_send=0.04,
            eq=TrackEQ(low_gain_db=0.5, mid_gain_db=0.5, high_gain_db=-1.0),
        )
        t_violin = Track(
            name="高潮 · 独奏小提琴咏叹",
            instrument="solo_violin",
            role="counter",
            color="#3FB950",
            volume_db=-3.2,
            pan=0.28,
            reverb_send=0.50,
            delay_send=0.08,
            eq=TrackEQ(low_gain_db=-3.0, mid_gain_db=0.0, high_gain_db=0.5),
        )
        t_pad = Track(
            name="氛围 · 远场弦乐微光",
            instrument="strings_ensemble",
            role="pad",
            color="#79C0FF",
            volume_db=-6.0,
            pan=0.0,
            reverb_send=0.58,
            delay_send=0.05,
            eq=TrackEQ(low_gain_db=-2.0, mid_gain_db=-1.5, high_gain_db=0.5),
        )
        tracks = [t_mel, t_acc, t_cello, t_violin, t_pad]
        master = MasterSettings(
            reverb_room_size=0.82,
            reverb_damping=0.48,
            reverb_wet=0.34,
            delay_beats=0.75,
            delay_feedback=0.22,
            stereo_width=1.14,
            comp_amount=0.22,
            analog_warmth=0.48,
            rubato_amount=0.62,
            target_lufs=-14.0,
        )

    elif style == "healing_piano":
        t_mel = Track(
            name="主旋律 · 音乐会三角钢琴",
            instrument="concert_piano",
            role="melody",
            color="#58A6FF",
            volume_db=-2.0,
            pan=-0.04,
            reverb_send=0.44,
            delay_send=0.08,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=-1.5, mid_gain_db=0.0, high_gain_db=0.0),
        )
        t_acc = Track(
            name="织体 · 十度宽跨度分解",
            instrument="felt_piano",
            role="chords",
            color="#A371F7",
            volume_db=-4.5,
            pan=0.06,
            reverb_send=0.48,
            delay_send=0.06,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=0.0, mid_gain_db=-1.5, high_gain_db=-1.5),
        )
        t_violin = Track(
            name="对位 · 独奏小提琴",
            instrument="solo_violin",
            role="counter",
            color="#3FB950",
            volume_db=-3.0,
            pan=0.26,
            reverb_send=0.48,
            delay_send=0.10,
            eq=TrackEQ(low_gain_db=-3.0, mid_gain_db=0.0, high_gain_db=0.5),
        )
        t_strings = Track(
            name="铺底 · 温暖弦乐群",
            instrument="strings_ensemble",
            role="pad",
            color="#79C0FF",
            volume_db=-5.5,
            pan=0.0,
            reverb_send=0.56,
            delay_send=0.05,
            eq=TrackEQ(low_gain_db=-2.0, mid_gain_db=-1.5, high_gain_db=0.5),
        )
        t_cello = Track(
            name="低音 · 大提琴托底",
            instrument="solo_cello",
            role="bass",
            color="#D29922",
            volume_db=-5.0,
            pan=-0.22,
            reverb_send=0.42,
            delay_send=0.0,
            eq=TrackEQ(low_gain_db=1.0, mid_gain_db=-0.5, high_gain_db=-1.5),
        )
        tracks = [t_mel, t_acc, t_violin, t_strings, t_cello]
        master = MasterSettings(
            reverb_room_size=0.78,
            reverb_damping=0.44,
            reverb_wet=0.32,
            delay_beats=0.75,
            delay_feedback=0.25,
            stereo_width=1.14,
            comp_amount=0.26,
            analog_warmth=0.38,
            rubato_amount=0.50,
            target_lufs=-14.0,
        )

    elif style == "einaudi_minimal":
        t_mel = Track(
            name="主题 · 三角钢琴旋律",
            instrument="concert_piano",
            role="melody",
            color="#58A6FF",
            volume_db=-2.0,
            pan=-0.05,
            reverb_send=0.44,
            delay_send=0.10,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=-1.0, mid_gain_db=0.0, high_gain_db=0.5),
        )
        t_ost = Track(
            name="律动 · Einaudi 催眠琶音",
            instrument="felt_piano",
            role="arp",
            color="#A371F7",
            volume_db=-4.8,
            pan=0.08,
            reverb_send=0.46,
            delay_send=0.12,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=-0.5, mid_gain_db=-1.5, high_gain_db=-1.5),
        )
        t_violin = Track(
            name="高潮 · 独奏小提琴",
            instrument="solo_violin",
            role="counter",
            color="#3FB950",
            volume_db=-2.5,
            pan=0.26,
            reverb_send=0.48,
            delay_send=0.08,
            eq=TrackEQ(low_gain_db=-2.5, mid_gain_db=0.5, high_gain_db=0.8),
        )
        t_cello = Track(
            name="脉冲 · 大提琴低音线",
            instrument="solo_cello",
            role="bass",
            color="#F0883E",
            volume_db=-4.0,
            pan=-0.24,
            reverb_send=0.42,
            delay_send=0.0,
            eq=TrackEQ(low_gain_db=1.2, mid_gain_db=0.0, high_gain_db=-1.0),
        )
        t_strings = Track(
            name="大合奏 · 管弦弦乐群",
            instrument="strings_ensemble",
            role="pad",
            color="#79C0FF",
            volume_db=-5.0,
            pan=0.0,
            reverb_send=0.56,
            delay_send=0.06,
            eq=TrackEQ(low_gain_db=-1.5, mid_gain_db=-1.0, high_gain_db=0.8),
        )
        tracks = [t_mel, t_ost, t_violin, t_cello, t_strings]
        master = MasterSettings(
            reverb_room_size=0.84,
            reverb_damping=0.38,
            reverb_wet=0.35,
            delay_beats=0.5,
            delay_feedback=0.28,
            stereo_width=1.18,
            comp_amount=0.32,
            analog_warmth=0.36,
            rubato_amount=0.42,
            target_lufs=-14.0,
        )

    elif style == "guofeng":
        t_erhu = Track(
            name="主奏 · 深情二胡 (滑音)",
            instrument="erhu",
            role="melody",
            color="#F78166",
            volume_db=2.0,
            pan=-0.08,
            reverb_send=0.42,
            delay_send=0.12,
            eq=TrackEQ(low_gain_db=-3.0, mid_gain_db=1.0, high_gain_db=1.0),
        )
        t_dizi = Track(
            name="对答 · 悠扬竹笛",
            instrument="dizi",
            role="counter",
            color="#56D364",
            volume_db=-6.5,
            pan=0.22,
            reverb_send=0.48,
            delay_send=0.18,
            eq=TrackEQ(low_gain_db=-3.5, mid_gain_db=0.5, high_gain_db=1.2),
        )
        t_guzheng = Track(
            name="织体 · 流水古筝 (刮奏)",
            instrument="guzheng",
            role="arp",
            color="#E3B341",
            volume_db=0.5,
            pan=-0.16,
            reverb_send=0.38,
            delay_send=0.12,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=-1.0, mid_gain_db=0.5, high_gain_db=1.5),
        )
        t_strings = Track(
            name="氛围 · 东方弦乐铺底",
            instrument="strings_ensemble",
            role="pad",
            color="#79C0FF",
            volume_db=-11.5,
            pan=0.0,
            reverb_send=0.58,
            delay_send=0.05,
            eq=TrackEQ(low_gain_db=-1.5, mid_gain_db=-1.5, high_gain_db=0.5),
        )
        t_cello = Track(
            name="低音 · 温暖大提琴",
            instrument="solo_cello",
            role="bass",
            color="#BC8CFF",
            volume_db=-11.0,
            pan=-0.22,
            reverb_send=0.34,
            delay_send=0.0,
            eq=TrackEQ(low_gain_db=1.0, mid_gain_db=-0.5, high_gain_db=-1.5),
        )
        t_perc = Track(
            name="打击 · 中国大鼓",
            instrument="epic_percussion",
            role="percussion",
            color="#FF7B72",
            volume_db=-8.5,
            pan=0.0,
            reverb_send=0.48,
            delay_send=0.04,
            eq=TrackEQ(low_gain_db=1.5, mid_gain_db=-1.0, high_gain_db=0.0),
        )
        tracks = [t_erhu, t_dizi, t_guzheng, t_strings, t_cello, t_perc]
        master = MasterSettings(
            reverb_room_size=0.84,
            reverb_damping=0.40,
            reverb_wet=0.36,
            delay_beats=0.75,
            delay_feedback=0.30,
            stereo_width=1.18,
            comp_amount=0.28,
            analog_warmth=0.40,
            rubato_amount=0.52,
            target_lufs=-14.0,
        )

    else:  # cinematic (Hans Zimmer / Interstellar)
        t_mel = Track(
            name="主旋律 · 管弦弦乐群",
            instrument="strings_ensemble",
            role="melody",
            color="#58A6FF",
            volume_db=-1.5,
            pan=-0.08,
            reverb_send=0.48,
            delay_send=0.08,
            eq=TrackEQ(low_gain_db=-2.0, mid_gain_db=0.5, high_gain_db=1.5),
        )
        t_organ = Track(
            name="震撼 · 大教堂管风琴",
            instrument="pipe_organ",
            role="pad",
            color="#D2A8FF",
            volume_db=-5.5,
            pan=0.0,
            reverb_send=0.56,
            delay_send=0.06,
            eq=TrackEQ(low_gain_db=1.5, mid_gain_db=-1.0, high_gain_db=0.0),
        )
        t_horn = Track(
            name="史诗铜管 · 圆号主题",
            instrument="french_horn",
            role="counter",
            color="#F0883E",
            volume_db=-4.0,
            pan=0.18,
            reverb_send=0.52,
            delay_send=0.10,
            eq=TrackEQ(low_gain_db=-1.5, mid_gain_db=0.5, high_gain_db=0.0),
        )
        t_cello = Track(
            name="律动 · 大提琴 Ostinato",
            instrument="solo_cello",
            role="bass",
            color="#A371F7",
            volume_db=-5.0,
            pan=-0.20,
            reverb_send=0.40,
            delay_send=0.0,
            eq=TrackEQ(low_gain_db=1.0, mid_gain_db=0.0, high_gain_db=-1.0),
        )
        t_piano = Track(
            name="脉冲 · 电影钢琴",
            instrument="concert_piano",
            role="chords",
            color="#3FB950",
            volume_db=-5.5,
            pan=0.10,
            reverb_send=0.50,
            delay_send=0.12,
            sustain_pedal=True,
            eq=TrackEQ(low_gain_db=-2.0, mid_gain_db=-1.5, high_gain_db=-1.0),
        )
        t_perc = Track(
            name="史诗打击 · 定音鼓与大鼓",
            instrument="epic_percussion",
            role="percussion",
            color="#FF7B72",
            volume_db=-7.5,
            pan=0.0,
            reverb_send=0.52,
            delay_send=0.04,
            eq=TrackEQ(low_gain_db=2.0, mid_gain_db=-0.5, high_gain_db=0.5),
        )
        tracks = [t_mel, t_organ, t_horn, t_cello, t_piano, t_perc]
        master = MasterSettings(
            reverb_room_size=0.90,
            reverb_damping=0.34,
            reverb_wet=0.40,
            delay_beats=0.5,
            delay_feedback=0.26,
            stereo_width=1.24,
            comp_amount=0.38,
            analog_warmth=0.42,
            rubato_amount=0.38,
            target_lufs=-14.0,
        )

    # Populate each section with macro-dynamic contrast & musical dialogues
    motif_steps: Optional[List[int]] = None
    for sec in sections:
        sec_chords = tile_chords(sec.bars)
        is_intro = "Intro" in sec.name
        is_outro = "Outro" in sec.name
        is_bridge = "Bridge" in sec.name
        is_quiet = is_intro or is_outro or is_bridge
        is_climax = sec.energy >= 0.80

        if style == "sakamoto_neoclassical":
            t_acc.notes.extend(
                _generate_sakamoto_piano_accomp(sec_chords, root, sec.start_bar, sec.energy, is_sparse=is_quiet)
            )
            if not is_intro and not is_outro:
                mel, motif_steps = _generate_poetic_melody(
                    style, root, scale, sec_chords, sec.start_bar, sec.energy, rng,
                    register_shift=5 if is_climax else 0,
                    motif_seed_steps=motif_steps if not is_climax else None,
                )
                t_mel.notes.extend(mel)
            else:
                # Iconic sparse high bell-like piano sighs in Intro & Outro
                for bi in range(0, sec.bars, 2):
                    tones = _chord_tone_candidates(sec_chords[bi], root, 72, 86)
                    if tones:
                        t_mel.notes.append(Note(tones[-1], (sec.start_bar + bi) * 4.0 + 2.0, 2.8, 48))

            # Cello enters intimately on A, Bridge, B, Climax (clash-checked against melody)
            if not is_intro:
                t_cello.notes.extend(
                    _generate_counterpoint_dialogue(
                        sec_chords, root, scale, sec.start_bar, sec.energy * 0.9, 45, 60, rng,
                        use_slides=True, melody_ref=t_mel.notes
                    )
                )
            # Solo violin soars on high-emotion B / Climax
            if is_climax or (sec.energy >= 0.72):
                t_violin.notes.extend(
                    _generate_counterpoint_dialogue(
                        sec_chords, root, scale, sec.start_bar, sec.energy, 70, 86, rng,
                        use_slides=True, melody_ref=t_mel.notes
                    )
                )
            if sec.energy >= 0.50:
                t_pad.notes.extend(_generate_strings_pad(sec_chords, root, sec.start_bar, sec.energy * 0.8, register=58))

        elif style == "healing_piano":
            t_acc.notes.extend(
                _generate_hisaishi_wide_arp(sec_chords, root, sec.start_bar, sec.energy, is_sparse=is_quiet)
            )
            if not is_intro and not is_outro:
                mel, motif_steps = _generate_poetic_melody(
                    style, root, scale, sec_chords, sec.start_bar, sec.energy, rng,
                    register_shift=7 if is_climax else 0,
                    motif_seed_steps=motif_steps if not is_climax else None,
                )
                t_mel.notes.extend(mel)
            else:
                for bi in range(0, sec.bars, 2):
                    tones = _chord_tone_candidates(sec_chords[bi], root, 72, 86)
                    if tones:
                        t_mel.notes.append(Note(tones[-1], (sec.start_bar + bi) * 4.0 + 1.5, 2.5, 52))
            if sec.energy >= 0.52:
                t_strings.notes.extend(_generate_strings_pad(sec_chords, root, sec.start_bar, sec.energy * 0.85, register=60))
                t_cello.notes.extend(_generate_cello_ostinato(sec_chords, root, sec.start_bar, min(0.45, sec.energy)))
            if is_climax or (sec.energy >= 0.75):
                t_violin.notes.extend(
                    _generate_counterpoint_dialogue(
                        sec_chords, root, scale, sec.start_bar, sec.energy, 70, 86, rng,
                        use_slides=True, melody_ref=t_mel.notes
                    )
                )

        elif style == "einaudi_minimal":
            # Dramatic density build: Intro sparse -> A 8th -> B 8th/16th -> Bridge sudden hush -> Climax 16th!
            if is_quiet:
                dens = "sparse"
            elif is_climax:
                dens = "sixteenth"
            else:
                dens = "eighth"
            t_ost.notes.extend(_generate_einaudi_ostinato(sec_chords, root, sec.start_bar, sec.energy, density=dens))

            if not is_intro:
                mel, motif_steps = _generate_poetic_melody(
                    style, root, scale, sec_chords, sec.start_bar, sec.energy, rng,
                    register_shift=7 if is_climax else 0,
                    motif_seed_steps=motif_steps,
                )
                t_mel.notes.extend(mel)
            if not is_quiet and sec.energy >= 0.50:
                t_cello.notes.extend(_generate_cello_ostinato(sec_chords, root, sec.start_bar, sec.energy))
            if sec.energy >= 0.72:
                t_violin.notes.extend(
                    _generate_counterpoint_dialogue(
                        sec_chords, root, scale, sec.start_bar, sec.energy, 70, 86, rng,
                        use_slides=True, melody_ref=t_mel.notes
                    )
                )
                t_strings.notes.extend(_generate_strings_pad(sec_chords, root, sec.start_bar, sec.energy * 0.9, register=58))

        elif style == "guofeng":
            t_guzheng.notes.extend(
                _generate_guzheng_master(
                    sec_chords, root, scale, sec.start_bar, sec.energy, rng, gliss_on_first_bar=(not is_outro)
                )
            )
            if not is_intro and not is_outro:
                # Erhu sings the aching main theme with authentic slides!
                mel, motif_steps = _generate_poetic_melody(
                    style, root, scale, sec_chords, sec.start_bar, sec.energy, rng,
                    register_shift=5 if is_climax else 0,
                    motif_seed_steps=motif_steps if not is_climax else None,
                    use_slides=True,
                )
                t_erhu.notes.extend(mel)
                # Dizi answers in poetic high register during B, Bridge & Climax
                if is_bridge or sec.energy >= 0.68:
                    t_dizi.notes.extend(
                        _generate_counterpoint_dialogue(
                            sec_chords, root, scale, sec.start_bar, sec.energy * 0.9, 72, 86, rng,
                            use_slides=True, melody_ref=t_erhu.notes
                        )
                    )
            elif is_intro:
                # Lonely distant Dizi opening call over Guzheng water
                tones = _chord_tone_candidates(sec_chords[0], root, 72, 84)
                if tones:
                    t_dizi.notes.append(Note(tones[0], sec.start_bar * 4.0 + 2.0, 3.2, 56, slide_from=tones[0] - 2))
            if sec.energy >= 0.48:
                t_strings.notes.extend(_generate_strings_pad(sec_chords, root, sec.start_bar, sec.energy * 0.85, register=58))
                t_cello.notes.extend(_generate_cello_ostinato(sec_chords, root, sec.start_bar, min(0.45, sec.energy)))
            t_perc.notes.extend(_generate_epic_percussion(sec.bars, sec.start_bar, sec.energy, style))

        else:  # cinematic (Hans Zimmer)
            t_piano.notes.extend(
                _generate_einaudi_ostinato(
                    sec_chords, root, sec.start_bar, max(0.30, sec.energy * 0.85),
                    density="sparse" if is_quiet else "eighth",
                )
            )
            if sec.energy >= 0.35 or is_outro:
                t_organ.notes.extend(_generate_pipe_organ_bed(sec_chords, root, sec.start_bar, sec.energy))
            if not is_quiet and sec.energy >= 0.46:
                t_cello.notes.extend(_generate_cello_ostinato(sec_chords, root, sec.start_bar, sec.energy))
            if not is_intro and not is_outro:
                mel, motif_steps = _generate_poetic_melody(
                    style, root, scale, sec_chords, sec.start_bar, sec.energy, rng,
                    register_shift=7 if is_climax else 0,
                    motif_seed_steps=motif_steps if not is_climax else None,
                )
                t_mel.notes.extend(mel)
                if sec.energy >= 0.65:
                    for bi, c in enumerate(sec_chords):
                        tones = _chord_tone_candidates(c, root, 50, 65)
                        if tones:
                            p = tones[0] if bi % 2 == 0 else tones[-1]
                            t_horn.notes.append(
                                Note(p, (sec.start_bar + bi) * 4.0, 3.85, int(64 + 34 * sec.energy))
                            )
            t_perc.notes.extend(_generate_epic_percussion(sec.bars, sec.start_bar, sec.energy, style))

    # Apply subtle expressive humanization
    for tr in tracks:
        jit = 0.008 if tr.role == "percussion" else 0.017
        tr.notes = humanize_notes(tr.notes, timing_jitter_beats=jit, velocity_jitter=6, rng=rng)

    return Project(
        title=title.strip() or default_titles.get(style, "未命名纯音乐"),
        composer="原创作者",
        style=style,
        bpm=tempo,
        root_note=root,
        scale_name=scale,
        tracks=tracks,
        sections=sections,
        master=master,
    )


def regenerate_melody_only(project: Project, seed: Optional[int] = None) -> None:
    """Keep chords, accompaniment, meter & structure intact — regenerate ONLY melody via procedural free engine!"""
    dst_mel = next((t for t in project.tracks if t.role == "melody"), None)
    if dst_mel is None:
        return
    if not project.sections:
        fresh = generate_project(
            style=project.style,
            title=project.title,
            root_note=project.root_note,
            scale_name=project.scale_name,
            bpm=project.bpm,
            seed=seed if seed is not None else random.randint(1, 999999),
        )
        src_mel = next((t for t in fresh.tracks if t.role == "melody"), None)
        if src_mel is not None:
            dst_mel.notes = [n.clone() for n in src_mel.notes]
        return

    _sync_section_start_bars(project)
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    bpb = project.beats_per_bar
    use_sl = dst_mel.instrument in ("erhu", "dizi", "solo_violin")
    new_notes: List[Note] = []
    for sec in project.sections:
        sec_chords = [parse_chord_symbol(sym, project.root_note) for sym in sec.chords]
        if not sec_chords:
            sec_chords = [ChordSpec(0, "add9", "I")] * sec.bars
        while len(sec_chords) < sec.bars:
            sec_chords.append(sec_chords[-1])
        d = analyze_section_imagery(sec.emotion, sec.imagery, base_energy=sec.energy, style=project.style)
        d.energy = sec.energy
        mel = _generate_procedural_free_melody(
            d,
            getattr(sec, "brightness", 0.55),
            getattr(sec, "density", 0.55),
            project.root_note,
            project.scale_name,
            sec_chords[: sec.bars],
            sec.start_bar,
            bpb,
            rng,
            use_slides=use_sl,
        )
        new_notes.extend(humanize_notes(mel, timing_jitter_beats=0.015, velocity_jitter=5, rng=rng))
    dst_mel.notes = new_notes


def regenerate_accompaniment_only(project: Project, seed: Optional[int] = None) -> None:
    """Keep your edited melody intact — refresh accompaniment, bass & pad tracks with new inspiration!"""
    progs = list(PROGRESSIONS.get(project.style, PROGRESSIONS["sakamoto_neoclassical"]).keys())
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    chosen_prog = rng.choice(progs)
    fresh = generate_project(
        style=project.style,
        title=project.title,
        root_note=project.root_note,
        scale_name=project.scale_name,
        bpm=project.bpm,
        progression_name=chosen_prog,
        seed=seed if seed is not None else random.randint(1, 999999),
    )
    fresh_by_role = {t.role: t for t in fresh.tracks}
    for tr in project.tracks:
        if tr.role != "melody" and tr.role in fresh_by_role:
            tr.notes = [n.clone() for n in fresh_by_role[tr.role].notes]
    project.sections = fresh.sections


# ---------------- Visual Chord Editor & Melody Auto-Harmonizer ----------------

_NOTE_PC_MAP: Dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4, "E#": 5,
    "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}


def parse_chord_symbol(symbol: str, project_root: int = 0) -> ChordSpec:
    """Parse any chord symbol (e.g. 'Fmaj7', 'Fm6', 'G/B', 'Am9', 'Cm(maj7)', 'Dsus4') into ChordSpec."""
    s = symbol.strip()
    if not s:
        return ChordSpec(0, "add9", "I")

    bass_offset: Optional[int] = None
    if "/" in s:
        main_part, bass_part = s.split("/", 1)
        bp = bass_part.strip()
        if len(bp) >= 2 and bp[1] in ("#", "b", "B"):
            b_key = bp[:2].upper()
        else:
            b_key = bp[:1].upper()
        if b_key in _NOTE_PC_MAP:
            bass_offset = (_NOTE_PC_MAP[b_key] - project_root) % 12
        s = main_part.strip()

    if len(s) >= 2 and s[1] in ("#", "b"):
        root_str = s[:2]
        qual_str = s[2:].strip()
    else:
        root_str = s[:1]
        qual_str = s[1:].strip()

    pc = _NOTE_PC_MAP.get(root_str.upper(), project_root % 12)
    offset = (pc - project_root) % 12

    q_low = qual_str.lower().replace(" ", "")
    qual_lookup = {
        "": "maj",
        "maj": "maj",
        "m": "min",
        "min": "min",
        "maj7": "maj7",
        "m7": "min7",
        "min7": "min7",
        "7": "dom7",
        "dom7": "dom7",
        "maj9": "maj9",
        "m9": "m9",
        "min9": "m9",
        "m6": "m6",
        "min6": "m6",
        "m(maj7)": "minmaj7",
        "mmaj7": "minmaj7",
        "minmaj7": "minmaj7",
        "add9": "add9",
        "m(add9)": "madd9",
        "madd9": "madd9",
        "sus2": "sus2",
        "sus4": "sus4",
        "11": "quartal",
        "quartal": "quartal",
        "5": "5",
        "dim": "dim",
    }
    quality = qual_lookup.get(q_low, "min" if q_low.startswith("m") and not q_low.startswith("maj") else "maj")
    return ChordSpec(offset=offset, quality=quality, roman=symbol.strip(), bass_offset=bass_offset)


def chord_audition_pitches(symbol: str, project_root: int = 0) -> List[int]:
    """Return lush piano voicing MIDI pitches (bass + close upper voicing) to audition a chord symbol."""
    c = parse_chord_symbol(symbol, project_root)
    bass = c.bass_midi(project_root, base_octave=2)
    voicing = _voice_lead_chord(c, project_root, center=60, max_voices=4)
    voicing = [p + 12 if p <= bass + 4 else p for p in voicing]
    return [bass] + voicing


def get_chord_palette(root_note: int, scale_name: str) -> List[Tuple[str, str, str]]:
    """Return curated chord buttons: (symbol, roman_tag, mood_desc) for the Visual Chord Editor."""
    is_minor_family = scale_name in ("minor", "pentatonic_minor", "dorian")
    if is_minor_family:
        specs = [
            (ChordSpec(0, "madd9", "i"), "主小和弦 · 忧郁深沉"),
            (ChordSpec(0, "min7", "i7"), "小七主和弦 · 细腻温柔"),
            (ChordSpec(3, "add9", "bIII"), "关系大调 · 豁然开朗"),
            (ChordSpec(3, "add9", "bIII/5", bass_offset=7), "下行斜线 · 丝滑过渡"),
            (ChordSpec(5, "min7", "iv7"), "下属小七 · 情绪延展"),
            (ChordSpec(7, "min", "v/b7", bass_offset=10), "小五级斜线 · 下行低音"),
            (ChordSpec(7, "sus4", "Vsus4"), "属挂四 · 强烈期待感"),
            (ChordSpec(7, "maj", "V"), "大属和弦 · 经典张力"),
            (ChordSpec(8, "maj7", "bVImaj7"), "降六大七 · 电影史诗感"),
            (ChordSpec(10, "sus2", "bVII"), "降七挂二 · 古风/史诗"),
            (ChordSpec(10, "add9", "bVIIadd9"), "降七加九 · 辽阔史诗"),
            (ChordSpec(2, "min7", "ii7"), "二级和弦 · 过渡桥接"),
        ]
    else:
        specs = [
            (ChordSpec(0, "add9", "Iadd9"), "主加九 · 清澈温暖"),
            (ChordSpec(0, "maj7", "Imaj7"), "主大七 · 浪漫梦幻"),
            (ChordSpec(0, "add9", "I/3", bass_offset=4), "一转低音 · 温柔过渡"),
            (ChordSpec(0, "add9", "I/5", bass_offset=7), "下行低音 · 坂本/卡农"),
            (ChordSpec(2, "m9", "ii9"), "二级九和弦 · 日系抒情"),
            (ChordSpec(4, "min7", "iii7"), "三级小七 · 淡淡忧伤"),
            (ChordSpec(5, "maj7", "IVmaj7"), "四级大七 · 治愈核心"),
            (ChordSpec(5, "m6", "ivm6"), "借用小四 · 坂本心碎感"),
            (ChordSpec(7, "add9", "Vadd9"), "属加九 · 明亮推进"),
            (ChordSpec(7, "maj", "V/7", bass_offset=11), "属斜线 · 卡农下行"),
            (ChordSpec(7, "sus4", "Vsus4"), "属挂四 · 情绪蓄力"),
            (ChordSpec(9, "m9", "vi9"), "六级九和弦 · 故事感"),
        ]
    return [(cs.symbol(root_note), cs.roman, desc) for cs, desc in specs]


def rearrange_accompaniment_from_sections(project: Project, seed: Optional[int] = None) -> None:
    """Re-arrange ALL accompaniment/bass/pad/counter/percussion tracks strictly from project.sections chords.

    Preserves the user's melody track (`role == 'melody'`) 100% untouched!
    """
    if not project.sections:
        return
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    root = project.root_note
    scale = project.scale_name
    style = project.style

    mel_track = next((t for t in project.tracks if t.role == "melody"), None)
    mel_notes = mel_track.notes if mel_track is not None else []

    # Clear all non-melody tracks before regenerating cleanly against the edited chords
    for tr in project.tracks:
        if tr.role != "melody":
            tr.notes = []

    for sec in project.sections:
        sec_chords = [parse_chord_symbol(sym, root) for sym in sec.chords]
        if not sec_chords:
            sec_chords = [ChordSpec(0, "add9", "I")] * sec.bars
        while len(sec_chords) < sec.bars:
            sec_chords.append(sec_chords[-1])
        sec_chords = sec_chords[: sec.bars]

        is_intro = "Intro" in sec.name
        is_outro = "Outro" in sec.name
        is_bridge = "Bridge" in sec.name
        is_quiet = is_intro or is_outro or is_bridge
        is_climax = sec.energy >= 0.80

        for tr in project.tracks:
            if tr.role == "melody":
                continue
            elif tr.role == "chords":
                if style == "sakamoto_neoclassical":
                    tr.notes.extend(
                        _generate_sakamoto_piano_accomp(sec_chords, root, sec.start_bar, sec.energy, is_sparse=is_quiet)
                    )
                elif style == "cinematic":
                    tr.notes.extend(
                        _generate_einaudi_ostinato(
                            sec_chords, root, sec.start_bar, max(0.32, sec.energy * 0.85),
                            density="sparse" if is_quiet else "eighth",
                        )
                    )
                else:
                    tr.notes.extend(
                        _generate_hisaishi_wide_arp(sec_chords, root, sec.start_bar, sec.energy, is_sparse=is_quiet)
                    )
            elif tr.role == "arp":
                if tr.instrument == "guzheng" or style == "guofeng":
                    tr.notes.extend(
                        _generate_guzheng_master(
                            sec_chords, root, scale, sec.start_bar, sec.energy, rng, gliss_on_first_bar=(not is_outro)
                        )
                    )
                else:
                    dens = "sparse" if is_quiet else ("sixteenth" if is_climax else "eighth")
                    tr.notes.extend(
                        _generate_einaudi_ostinato(sec_chords, root, sec.start_bar, sec.energy, density=dens)
                    )
            elif tr.role == "bass":
                if not is_intro and sec.energy >= 0.42:
                    tr.notes.extend(_generate_cello_ostinato(sec_chords, root, sec.start_bar, sec.energy))
            elif tr.role == "pad":
                if tr.instrument == "pipe_organ":
                    if sec.energy >= 0.35 or is_outro:
                        tr.notes.extend(_generate_pipe_organ_bed(sec_chords, root, sec.start_bar, sec.energy))
                elif sec.energy >= 0.48:
                    tr.notes.extend(_generate_strings_pad(sec_chords, root, sec.start_bar, sec.energy * 0.85, register=58))
            elif tr.role == "counter":
                if tr.instrument == "solo_cello":
                    if not is_intro:
                        tr.notes.extend(
                            _generate_counterpoint_dialogue(
                                sec_chords, root, scale, sec.start_bar, sec.energy * 0.9, 45, 60, rng,
                                use_slides=True, melody_ref=mel_notes
                            )
                        )
                elif tr.instrument == "french_horn":
                    if not is_intro and not is_outro and sec.energy >= 0.62:
                        for bi, c in enumerate(sec_chords):
                            tones = _chord_tone_candidates(c, root, 50, 65)
                            if tones:
                                p = tones[0] if bi % 2 == 0 else tones[-1]
                                tr.notes.append(Note(p, (sec.start_bar + bi) * 4.0, 3.85, int(64 + 34 * sec.energy)))
                else:
                    if is_climax or is_bridge or sec.energy >= 0.70:
                        tr.notes.extend(
                            _generate_counterpoint_dialogue(
                                sec_chords, root, scale, sec.start_bar, sec.energy, 70, 86, rng,
                                use_slides=True, melody_ref=mel_notes
                            )
                        )
            elif tr.role == "percussion":
                tr.notes.extend(_generate_epic_percussion(sec.bars, sec.start_bar, sec.energy, style))

    for tr in project.tracks:
        if tr.role != "melody":
            jit = 0.008 if tr.role == "percussion" else 0.015
            tr.notes = humanize_notes(tr.notes, timing_jitter_beats=jit, velocity_jitter=5, rng=rng)


def harmonize_melody_auto(project: Project, seed: Optional[int] = None) -> List[str]:
    """Analyze the user's melody track (e.g. recorded via MIDI keyboard), infer optimal chords per bar,
    update project.sections, and automatically generate matching accompaniment!"""
    mel_track = next((t for t in project.tracks if t.role == "melody"), None)
    if mel_track is None and project.tracks:
        mel_track = project.tracks[0]
    if mel_track is None:
        return []

    root = project.root_note
    palette = get_chord_palette(root, project.scale_name)
    candidates = [(sym, parse_chord_symbol(sym, root)) for sym, _, _ in palette]
    if not candidates:
        return []

    bpb = project.beats_per_bar
    # Ensure sections cover all recorded melody bars
    total_bars = project.total_bars()
    if not project.sections:
        project.sections = [
            SectionMarker(name="A · 原创录制主题", start_bar=0, bars=total_bars, chords=[], energy=0.68)
        ]

    chosen_all: List[str] = []
    prev_sym: Optional[str] = None

    for sec in project.sections:
        new_chords: List[str] = []
        for bi in range(sec.bars):
            bar_idx = sec.start_bar + bi
            b_start = bar_idx * bpb
            b_end = (bar_idx + 1) * bpb
            bar_notes = [n for n in mel_track.notes if n.start < b_end - 0.05 and n.end > b_start + 0.05]

            if not bar_notes:
                # Keep existing chord if bar has no melody notes, else use tonic
                fallback = sec.chords[bi] if bi < len(sec.chords) else candidates[0][0]
                new_chords.append(fallback)
                chosen_all.append(fallback)
                prev_sym = fallback
                continue

            best_sym = candidates[0][0]
            best_score = -1e9
            for sym, cs in candidates:
                chord_pcs = {(root + cs.offset + iv) % 12 for iv in CHORD_INTERVALS.get(cs.quality, [0, 4, 7])}
                score = 0.0
                for n in bar_notes:
                    overlap = min(b_end, n.end) - max(b_start, n.start)
                    weight = max(0.2, overlap) * (1.45 if abs(n.start - b_start) < 0.25 else 1.0)
                    pc = n.pitch % 12
                    if pc in chord_pcs:
                        score += 3.0 * weight
                    elif any((pc - cp) % 12 in (2, 10) for cp in chord_pcs):
                        score += 0.5 * weight  # tasteful 9th/passing tone
                    elif any((pc - cp) % 12 in (1, 11) for cp in chord_pcs):
                        score -= 2.5 * weight  # penalize clash!
                # Prefer smooth harmonic movement (slight penalty for repeating exact same chord back-to-back)
                if sym == prev_sym:
                    score -= 1.2
                # Slight bonus for landing on tonic at final bar of section
                if bi == sec.bars - 1 and cs.offset == 0:
                    score += 1.5
                if score > best_score:
                    best_score = score
                    best_sym = sym

            new_chords.append(best_sym)
            chosen_all.append(best_sym)
            prev_sym = best_sym

        sec.chords = new_chords

    rearrange_accompaniment_from_sections(project, seed=seed)
    return chosen_all


# ---------------- Storyboard: Emotion & Melodic Imagery Compiler ----------------

EMOTION_PRESETS: List[str] = [
    "孤寂静谧",
    "温柔怀旧",
    "忧伤心碎",
    "清新治愈",
    "梦幻空灵",
    "希望升腾",
    "紧张悬疑",
    "激昂爆发",
    "史诗震撼",
    "江湖豪情",
    "静默喘息",
    "释然余韵",
]

QUICK_IMAGERY_TAGS: List[str] = [
    "雨滴落窗·高音晶莹",
    "留白呼吸·轻声独白",
    "海浪潮汐·流水起伏",
    "大提琴低语·深沉脚步",
    "冲破云层·攀升飞翔",
    "夕阳落叶·温柔叹息",
    "只有钢琴·纯净独奏",
    "小提琴高亢·弦乐齐鸣",
    "竹笛古筝·烟雨山水",
    "管风琴星海·史诗震撼",
]

STORYBOARD_PRESETS: Dict[str, List[Tuple[str, int, str, str]]] = {
    "《冬夜听雨》坂本龙一式情绪弧线 (孤独→回忆→心碎释放→独白→雪落)": [
        ("Intro · 窗前微光", 4, "孤寂静谧", "冬夜细雨滴落窗台，高音晶莹如微光，只有钢琴轻声试探，多留白呼吸"),
        ("A · 旧日回忆", 8, "温柔怀旧", "泛黄照片缓缓浮现，海浪般温柔的钢琴流动，大提琴低语回应"),
        ("B · 心碎释怀", 8, "忧伤心碎", "压抑已久的思念冲破云层，小提琴高亢咏叹，弦乐群层层攀升"),
        ("Bridge · 雪夜独白", 4, "静默喘息", "世界骤然安静，只有钢琴纯净独奏，像雪夜里一声轻叹"),
        ("Outro · 落雪无声", 4, "释然余韵", "落叶与白雪渐远，下行温柔收束，余韵消散在夜色中"),
    ],
    "《破晓星海》电影感成长弧线 (微光→启程→风暴→冲破云层→曙光)": [
        ("Intro · 深空微光", 4, "梦幻空灵", "黎明前深空微光闪烁，高音晶莹留白，管风琴远处轻鸣"),
        ("A · 坚定启程", 8, "希望升腾", "迈出坚定脚步，大提琴低语如心跳脉搏，水流般稳定向前推进"),
        ("B · 风暴冲击", 8, "史诗震撼", "风暴来临冲破云层飞翔，管风琴与大鼓震撼齐鸣，小提琴高亢攀升"),
        ("Bridge · 失重喘息", 4, "静默喘息", "穿过云海瞬间失重宁静，只有钢琴与星光微光留白"),
        ("Climax · 破晓绽放", 8, "激昂爆发", "金色曙光铺满星海，全员弦乐齐鸣奔涌向前，气势壮阔"),
        ("Outro · 归于永恒", 4, "释然余韵", "海面恢复平静，夕阳温柔叹息，旋律慢慢渐远"),
    ],
    "《烟雨江南》国风意象分镜 (孤笛→流水→侠意高潮→残月→远舟)": [
        ("Intro · 竹林薄雾", 4, "梦幻空灵", "烟雨竹林薄雾弥漫，高音晶莹留白，竹笛远山清鸣与古筝轻拨"),
        ("A · 青石流水", 8, "温柔怀旧", "小桥流水雨滴青石，古筝流水起伏，二胡深情娓娓倾诉"),
        ("B · 云海江湖", 8, "江湖豪情", "策马云海冲破长空，二胡竹笛交织攀升，古筝刮奏与中国大鼓震撼"),
        ("Bridge · 残月独酌", 4, "孤寂静谧", "残月如钩万籁俱寂，留白呼吸轻声叹息"),
        ("Outro · 扁舟远去", 4, "释然余韵", "一叶扁舟渐行渐远，水墨留白温柔收束"),
    ],
    "《夏日旧梦》久石让治愈弧线 (蝉鸣→微风奔跑→夕阳告别→晚风)": [
        ("Intro · 树影斑驳", 4, "清新治愈", "夏日清晨树叶间阳光斑驳，雨滴晶莹般的高音微光"),
        ("A · 海边微风", 8, "清新治愈", "骑车经过海边公路，海浪流水起伏，温暖轻快向前"),
        ("B · 炽热青春", 8, "希望升腾", "迎着海风冲破云层飞翔，小提琴高亢明亮，弦乐群温暖包裹"),
        ("Bridge · 夕阳告别", 4, "温柔怀旧", "晚霞染红站台，只有钢琴纯净独奏，温柔叹息不舍"),
        ("Outro · 晚风星夜", 4, "释然余韵", "夏夜微风与萤火虫，高音轻声渐远归于宁静"),
    ],
}


@dataclass
class ImageryDirective:
    """Compiled musical parameters derived from a time segment's emotion & melodic imagery."""

    energy: float
    harmony_mood: str      # "keep" | "melancholy" | "warm_hope" | "dreamy" | "epic" | "guofeng"
    contour: str           # "arch" | "raindrop" | "ascending" | "descending" | "wave" | "sparse_bell"
    register_shift: int    # semitones relative to standard melody register
    density: str           # "sparse" | "flowing" | "eighth" | "sixteenth"
    solo_piano_only: bool
    boost_strings: bool
    boost_cello: bool
    boost_violin: bool
    boost_percussion: bool
    summary_zh: str


def analyze_section_imagery(
    emotion: str,
    imagery: str,
    base_energy: float = 0.6,
    style: str = "sakamoto_neoclassical",
) -> ImageryDirective:
    """Semantically compile Chinese/English emotion + melodic imagery into concrete musical decisions."""
    text = f"{emotion} {imagery}".lower()

    def has_any(words: Sequence[str]) -> bool:
        return any(w in text for w in words)

    # 1. Energy & Density
    energy = float(base_energy)
    if has_any(["爆发", "震撼", "风暴", "激昂", "澎湃", "史诗", "齐鸣", "沸腾", "破晓", "绽放", "高潮", "壮阔", "epic", "climax"]):
        energy = max(energy, 0.90)
    elif has_any(["攀升", "推进", "加速", "奔跑", "飞翔", "冲破", "启程", "豪情", "奔涌", "希望", "升腾", "rising"]):
        energy = max(0.68, min(0.86, energy + 0.14))
    elif has_any(["孤寂", "静谧", "寂静", "留白", "喘息", "独白", "骤停", "失重", "残月", "无声", "渐远", "余韵", "安静", "静默", "whisper", "quiet"]):
        energy = min(energy, 0.32)
    elif has_any(["温柔", "怀旧", "微风", "细雨", "回忆", "倾诉", "轻声", "夕阳", "晚霞", "治愈", "warm"]):
        energy = max(0.44, min(0.62, energy))

    # 2. Harmony Mood
    harmony_mood = "keep"
    if has_any(["心碎", "忧伤", "悲伤", "遗憾", "离别", "泪", "哭", "孤独", "孤寂", "冬夜", "叹息", "sad", "melancholy"]):
        harmony_mood = "melancholy"
    elif has_any(["史诗", "震撼", "风暴", "命运", "宇宙", "星海", "苍茫", "远征", "战场", "宏大", "epic"]):
        harmony_mood = "epic"
    elif has_any(["烟雨", "江南", "竹林", "古风", "江湖", "山水", "青瓷", "残月", "扁舟", "古筝", "二胡", "竹笛"]):
        harmony_mood = "guofeng"
    elif has_any(["梦幻", "星光", "飘浮", "云端", "失重", "雾", "萤火", "月光", "空灵", "dreamy"]):
        harmony_mood = "dreamy"
    elif has_any(["温暖", "治愈", "晴空", "阳光", "希望", "微笑", "重逢", "释怀", "破晓", "曙光", "青春", "清新", "hope", "warm"]):
        harmony_mood = "warm_hope"

    # 3. Melodic Contour & Register
    contour = "arch"
    register_shift = 0
    if has_any(["雨滴", "落雪", "晶莹", "露珠", "萤火", "星光", "冰晶", "铃", "斑驳", "raindrop", "sparkle"]):
        contour = "raindrop"
        register_shift = 7
    elif has_any(["冲破", "攀升", "飞翔", "升腾", "破晓", "曙光", "高亢", "绽放", "长空", "ascending"]):
        contour = "ascending"
        register_shift = 5 if energy >= 0.78 else 2
    elif has_any(["叹息", "落叶", "渐远", "消散", "黄昏", "夕阳", "晚霞", "归于", "告别", "坠落", "descending"]):
        contour = "descending"
        register_shift = 0 if energy > 0.35 else 5
    elif has_any(["海浪", "流水", "潮汐", "微风", "涟漪", "奔涌", "水波", "飘荡", "wave"]):
        contour = "wave"
        register_shift = 2
    elif has_any(["留白", "微光", "独白", "寂静", "残月", "空旷", "静止", "sparse"]):
        contour = "sparse_bell"
        register_shift = 5

    # 4. Density & Orchestration Directives
    solo_piano_only = has_any(["只有钢琴", "纯净独奏", "钢琴独奏", "独白", "solo piano"])
    boost_strings = (not solo_piano_only) and (energy >= 0.56 or has_any(["弦乐", "齐鸣", "星海", "云层", "史诗", "包裹", "壮阔"]))
    boost_cello = (not solo_piano_only) and (energy >= 0.44 or has_any(["大提琴", "低语", "深沉", "脚步", "心跳", "脉搏", "回忆"]))
    boost_violin = (not solo_piano_only) and (energy >= 0.72 or has_any(["小提琴", "高亢", "飞翔", "咏叹", "心碎", "哭"]))
    boost_percussion = (not solo_piano_only) and (energy >= 0.65 or has_any(["大鼓", "鼓", "风暴", "雷", "震撼", "江湖", "战"]))

    if energy <= 0.34 or contour == "sparse_bell":
        density = "sparse"
    elif energy >= 0.86:
        density = "sixteenth" if style == "einaudi_minimal" else "eighth"
    elif energy >= 0.62 or contour == "wave":
        density = "eighth"
    else:
        density = "flowing"

    mood_names = {
        "keep": "跟随工程调性",
        "melancholy": "离调心碎/忧郁",
        "warm_hope": "温暖治愈/明亮",
        "dreamy": "梦幻空灵/悬浮",
        "epic": "电影史诗/宽广",
        "guofeng": "五声国风/水墨",
    }
    contour_names = {
        "arch": "歌唱拱形主题",
        "raindrop": "高音晶莹雨滴",
        "ascending": "层层攀升升腾",
        "descending": "温柔下行叹息",
        "wave": "海浪流水起伏",
        "sparse_bell": "极简留白钟声",
    }
    orch_parts = ["钢琴独奏"] if solo_piano_only else []
    if not solo_piano_only:
        if boost_cello:
            orch_parts.append("大提琴")
        if boost_violin:
            orch_parts.append("小提琴")
        if boost_strings:
            orch_parts.append("弦乐/铺底")
        if boost_percussion:
            orch_parts.append("打击乐")
        if not orch_parts:
            orch_parts.append("轻柔主奏")

    summary_zh = (
        f"和声:{mood_names[harmony_mood]} | 旋律:{contour_names[contour]} | "
        f"张力:{int(round(energy * 100))}% | 配器:{'+'.join(orch_parts)}"
    )
    return ImageryDirective(
        energy=energy,
        harmony_mood=harmony_mood,
        contour=contour,
        register_shift=register_shift,
        density=density,
        solo_piano_only=solo_piano_only,
        boost_strings=boost_strings,
        boost_cello=boost_cello,
        boost_violin=boost_violin,
        boost_percussion=boost_percussion,
        summary_zh=summary_zh,
    )


def _chords_for_mood(mood: str, root_note: int, scale_name: str, bars: int) -> List[ChordSpec]:
    """Generate a tailored chord progression matching a segment's compiled harmonic mood."""
    is_minor = scale_name in ("minor", "pentatonic_minor", "dorian")
    if mood == "melancholy":
        cycle = (
            [ChordSpec(0, "madd9", "i"), ChordSpec(8, "maj7", "bVI"), ChordSpec(5, "min7", "iv7"), ChordSpec(7, "sus4", "Vsus4")]
            if is_minor
            else [ChordSpec(5, "maj7", "IVmaj7"), ChordSpec(5, "m6", "ivm6"), ChordSpec(0, "add9", "I/3", bass_offset=4), ChordSpec(9, "m9", "vi9")]
        )
    elif mood == "warm_hope":
        cycle = (
            [ChordSpec(3, "add9", "bIII"), ChordSpec(10, "add9", "bVII"), ChordSpec(8, "maj7", "bVI"), ChordSpec(0, "madd9", "i")]
            if is_minor
            else [ChordSpec(0, "add9", "Iadd9"), ChordSpec(7, "maj", "V/7", bass_offset=11), ChordSpec(9, "m9", "vi9"), ChordSpec(5, "maj7", "IVmaj7")]
        )
    elif mood == "dreamy":
        cycle = [
            ChordSpec(0, "maj9" if not is_minor else "m9", "I9"),
            ChordSpec(2, "quartal", "ii11"),
            ChordSpec(5, "maj7" if not is_minor else "min7", "IV7"),
            ChordSpec(7, "sus2", "Vsus2"),
        ]
    elif mood == "epic":
        cycle = [
            ChordSpec(8, "maj7", "bVImaj7"),
            ChordSpec(10, "add9", "bVII"),
            ChordSpec(0, "madd9" if is_minor else "add9", "I"),
            ChordSpec(3 if is_minor else 7, "add9", "V"),
        ]
    elif mood == "guofeng":
        cycle = [
            ChordSpec(0, "madd9" if is_minor else "add9", "i"),
            ChordSpec(10 if is_minor else 7, "sus2", "bVII"),
            ChordSpec(8 if is_minor else 9, "maj7" if is_minor else "min7", "bVI"),
            ChordSpec(7, "sus4", "Vsus4"),
        ]
    else:
        return []
    return [cycle[i % len(cycle)] for i in range(bars)]


def _generate_imagery_melody(
    directive: ImageryDirective,
    style: str,
    root_note: int,
    scale_name: str,
    chords: List[ChordSpec],
    start_bar: int,
    rng: random.Random,
    use_slides: bool = False,
) -> List[Note]:
    """Generate a melody whose contour, spacing, and register embody the segment's visual imagery."""
    if directive.contour == "arch":
        mel, _ = _generate_poetic_melody(
            style, root_note, scale_name, chords, start_bar, directive.energy, rng,
            register_shift=directive.register_shift, use_slides=use_slides,
        )
        return mel

    low_m = 64 + directive.register_shift
    high_m = min(92, 85 + directive.register_shift)
    scale_pool = get_scale_pitches(root_note, scale_name, low_m, high_m)
    if not scale_pool:
        scale_pool = list(range(64, 86))

    notes: List[Note] = []
    base_vel = int(52 + 44 * directive.energy)
    prev_pitch: Optional[int] = None

    for bar_i, c in enumerate(chords):
        bar_beat = (start_bar + bar_i) * 4.0
        ctones = _chord_tone_candidates(c, root_note, low_m, high_m) or scale_pool
        bass_pc = (root_note + (c.bass_offset if c.bass_offset is not None else c.offset)) % 12
        clean_ct = [p for p in ctones if (p - bass_pc) % 12 not in (1, 11)] or ctones

        if directive.contour == "raindrop":
            # Sparkling high raindrops / snowflakes with crystalline space
            drops = [(0.5, 0.75, -1), (1.5, 0.5, -2), (2.5, 1.1, -1)] if bar_i % 2 == 0 else [(0.0, 1.0, -2), (2.0, 1.6, -3)]
            for off, dur, idx_off in drops:
                p = clean_ct[max(0, min(len(clean_ct) - 1, len(clean_ct) + idx_off))]
                notes.append(Note(p, bar_beat + off, dur, max(38, min(92, base_vel - 8 + rng.randint(-5, 6)))))
        elif directive.contour == "sparse_bell":
            # Wide meditative bell chimes with abundant breathing silence
            if bar_i % 2 == 0:
                p = clean_ct[-1]
                notes.append(Note(p, bar_beat + 1.0, 2.8, max(36, base_vel - 6)))
            else:
                p = clean_ct[len(clean_ct) // 2]
                notes.append(Note(p, bar_beat + 2.0, 1.9, max(34, base_vel - 10)))
        elif directive.contour == "ascending":
            # Soaring emotional climb across bars
            progress = bar_i / max(1, len(chords) - 1)
            target_idx = int(progress * (len(clean_ct) - 1))
            p0 = clean_ct[max(0, target_idx - 1)]
            p1 = clean_ct[min(len(clean_ct) - 1, target_idx)]
            p2 = clean_ct[min(len(clean_ct) - 1, target_idx + 1)]
            seq = [(0.0, 1.5, p0), (1.5, 0.5, p1), (2.0, 1.85, p2)]
            for off, dur, p in seq:
                sl = prev_pitch if (use_slides and prev_pitch is not None and 2 <= abs(p - prev_pitch) <= 7) else None
                v = max(48, min(116, int(base_vel + 12 * progress)))
                notes.append(Note(p, bar_beat + off, dur, v, slide_from=sl))
                prev_pitch = p
        elif directive.contour == "descending":
            # Tender sighing downward cascade (autumn leaves / sunset / fading snow)
            progress = bar_i / max(1, len(chords) - 1)
            hi_i = max(0, int((1.0 - progress * 0.65) * (len(clean_ct) - 1)))
            p0 = clean_ct[hi_i]
            p1 = clean_ct[max(0, hi_i - 1)]
            seq = [(0.0, 1.5, p0), (1.5, 2.3, p1)] if bar_i % 2 == 0 else [(0.5, 1.0, p0), (1.5, 2.4, p1)]
            for off, dur, p in seq:
                sl = prev_pitch if (use_slides and prev_pitch is not None and 2 <= abs(p - prev_pitch) <= 7) else None
                v = max(36, min(104, int(base_vel - 10 * progress)))
                notes.append(Note(p, bar_beat + off, dur, v, slide_from=sl))
                prev_pitch = p
        else:  # "wave" (ocean tide / breeze ebb & flow)
            mid_i = len(clean_ct) // 2
            p_lo = clean_ct[max(0, mid_i - 1)]
            p_md = clean_ct[mid_i]
            p_hi = clean_ct[min(len(clean_ct) - 1, mid_i + 1)]
            seq = [(0.0, 1.0, p_lo), (1.0, 1.0, p_md), (2.0, 1.0, p_hi), (3.0, 0.95, p_md)]
            for off, dur, p in seq:
                sl = prev_pitch if (use_slides and prev_pitch is not None and 2 <= abs(p - prev_pitch) <= 7) else None
                notes.append(Note(p, bar_beat + off, dur, max(44, min(108, base_vel)), slide_from=sl))
                prev_pitch = p
    return notes


# ---------------- v4.0 Template-Free Procedural Melody, Free Meter & Story Decomposer ----------------

def _build_procedural_rhythm_bar(bpb: float, density: float, rng: random.Random, is_cadence: bool = False) -> List[Tuple[float, float]]:
    """Procedurally partition any bar (4/4, 3/4 waltz, 6/8 lullaby) into singing rhythmic cells — zero fixed templates!"""
    if is_cadence:
        if bpb <= 3.1:
            return rng.choice([[(0.0, bpb - 0.15)], [(0.0, 1.0), (1.0, bpb - 1.15)]])
        return rng.choice([[(0.0, bpb - 0.35)], [(0.0, 1.5), (1.5, bpb - 1.7)], [(0.0, 1.0), (1.0, bpb - 1.2)]])

    if density < 0.32:
        # Spacious meditative breathing cells
        if bpb <= 3.1:
            return rng.choice([[(0.0, 2.0), (2.0, 0.9)], [(0.5, 2.2)], [(0.0, 1.5), (1.5, 1.35)]])
        return rng.choice([[(0.0, 2.5), (2.5, 1.3)], [(0.5, 1.5), (2.0, 1.8)], [(0.0, 2.0), (2.5, 1.2)]])

    # Procedural beat subdivision walk filling `bpb` naturally
    events: List[Tuple[float, float]] = []
    pos = 0.5 if (density < 0.65 and rng.random() < 0.25) else 0.0
    durations_pool = [0.5, 1.0, 1.5, 2.0] if density < 0.72 else [0.5, 0.5, 1.0, 1.5]
    while pos < bpb - 0.25:
        rem = bpb - pos
        valid = [d for d in durations_pool if d <= rem + 1e-6]
        if not valid:
            dur = rem
        else:
            dur = rng.choice(valid)
        # Occasional lyrical breathing rest
        if len(events) >= 1 and density < 0.62 and rem > 1.0 and rng.random() < 0.16:
            pos += 0.5
            continue
        events.append((round(pos, 3), round(max(0.4, min(dur, rem - 0.05)), 3)))
        pos += dur
    return events or [(0.0, bpb - 0.15)]


def _generate_procedural_free_melody(
    directive: ImageryDirective,
    brightness: float,
    density: float,
    root_note: int,
    scale_name: str,
    chords: List[ChordSpec],
    start_bar: int,
    bpb: float,
    rng: random.Random,
    use_slides: bool = False,
) -> List[Note]:
    """Infinite template-free procedural melody engine supporting 4/4, 3/4, 6/8 & continuous brightness/density."""
    reg_shift = directive.register_shift + int(round((brightness - 0.5) * 6.0))
    low_m = max(58, 63 + reg_shift)
    high_m = min(92, 84 + reg_shift)
    scale_pool = get_scale_pitches(root_note, scale_name, low_m, high_m) or list(range(62, 86))

    # Build a unique 2-bar procedural rhythmic + intervallic motif for this section
    bar0_r = _build_procedural_rhythm_bar(bpb, density, rng, is_cadence=False)
    bar1_r = _build_procedural_rhythm_bar(bpb, max(0.2, density - 0.12), rng, is_cadence=True)
    motif_events: List[Tuple[float, float]] = list(bar0_r) + [(bpb + off, dur) for off, dur in bar1_r]

    # Build unique contour step curve matching imagery direction
    contour_steps: List[int] = [0]
    cur_step = 0
    for k in range(1, len(motif_events)):
        if directive.contour == "ascending":
            delta = rng.choice([0, 1, 1, 2, -1])
        elif directive.contour == "descending":
            delta = rng.choice([0, -1, -1, -2, 1])
        elif directive.contour == "wave":
            delta = 1 if (k % 4 in (1, 2)) else -1
        elif directive.contour == "raindrop":
            delta = rng.choice([-2, -1, 2, 3, -1])
        else:
            delta = rng.choice([-2, -1, 0, 1, 2, 3]) if k < len(motif_events) - 1 else rng.choice([-2, -1, 0])
        cur_step = max(-4, min(5, cur_step + delta))
        contour_steps.append(cur_step)

    notes: List[Note] = []
    prev_pitch: Optional[int] = None
    base_vel = int(52 + 44 * directive.energy)
    mid_idx = len(scale_pool) // 2
    n_bars = len(chords)

    # Develop the unique procedural motif across A -> A' -> B (lift) -> C (resolve)
    for phrase_idx in range(0, n_bars, 2):
        slot = (phrase_idx // 2) % 4
        c0 = chords[phrase_idx]
        c1 = chords[min(n_bars - 1, phrase_idx + 1)]
        p_start = (start_bar + phrase_idx) * bpb

        lift = 0 if slot in (0, 1) else (3 if slot == 2 else 1)
        anchor_target = scale_pool[max(0, min(len(scale_pool) - 1, mid_idx + lift))]
        c0_tones = _chord_tone_candidates(c0, root_note, low_m, high_m)
        anchor_p = _nearest_pitch(anchor_target, c0_tones) if c0_tones else anchor_target
        anchor_i = scale_pool.index(anchor_p) if anchor_p in scale_pool else mid_idx

        events_use = motif_events
        steps_use = contour_steps
        if slot == 3:
            # Gentle resolving cadence phrase
            cad_r = _build_procedural_rhythm_bar(bpb, max(0.25, density * 0.7), rng, is_cadence=False)
            events_use = cad_r + [(bpb, bpb - 0.25)]
            steps_use = [1 - (i % 3) for i in range(len(events_use) - 1)] + [0]

        for ei, ((off, dur), stp) in enumerate(zip(events_use, steps_use)):
            if phrase_idx + int(off // bpb) >= n_bars:
                break
            cur_c = c0 if off < bpb else c1
            is_last = (ei == len(events_use) - 1)
            idx = max(0, min(len(scale_pool) - 1, anchor_i + stp))
            pitch = scale_pool[idx]

            # Strict avoid-note / semitone clash elimination against chord & bass
            ctones = _chord_tone_candidates(cur_c, root_note, low_m, high_m)
            chord_pcs = {(root_note + cur_c.offset + iv) % 12 for iv in CHORD_INTERVALS.get(cur_c.quality, [0, 4, 7])}
            bass_pc = (root_note + (cur_c.bass_offset if cur_c.bass_offset is not None else cur_c.offset)) % 12
            ref_pcs = chord_pcs | {bass_pc}
            is_clash = any((pitch - rp) % 12 in (1, 11) for rp in ref_pcs)

            if (abs(off % bpb) < 0.05 or is_last or is_clash) and ctones:
                clean = [ct for ct in ctones if (ct - bass_pc) % 12 not in (1, 11)]
                pitch = _nearest_pitch(pitch, clean or ctones)

            slot_boost = {0: 0, 1: 3, 2: 10, 3: -7}.get(slot, 0)
            vel = max(36, min(114, base_vel + slot_boost + (4 if abs(off % bpb) < 0.05 else -4)))
            if slot == 3 and is_last:
                vel = max(34, vel - 10)

            sl = None
            if use_slides and prev_pitch is not None and dur >= 0.8:
                if 2 <= abs(pitch - prev_pitch) <= 7 and rng.random() < 0.62:
                    sl = prev_pitch
            notes.append(Note(pitch=pitch, start=round(p_start + off, 4), duration=dur, velocity=vel, slide_from=sl))
            prev_pitch = pitch

    return notes


def _generate_meter_aware_accomp(
    chords: List[ChordSpec],
    root_note: int,
    start_bar: int,
    bpb: float,
    energy: float,
    density: float,
    role: str,
    instrument: str,
    style: str,
    scale_name: str,
    rng: random.Random,
) -> List[Note]:
    """Generate clean accompaniment/bass/pad for ANY time signature (4/4, 3/4 waltz, 6/8 lullaby)."""
    if abs(bpb - 4.0) < 0.05:
        is_sparse = density < 0.36
        if role == "chords":
            if style == "sakamoto_neoclassical":
                return _generate_sakamoto_piano_accomp(chords, root_note, start_bar, energy, is_sparse=is_sparse)
            elif style == "cinematic":
                return _generate_einaudi_ostinato(chords, root_note, start_bar, energy * 0.85, density="sparse" if is_sparse else "eighth")
            return _generate_hisaishi_wide_arp(chords, root_note, start_bar, energy, is_sparse=is_sparse)
        elif role == "arp":
            if instrument == "guzheng" or style == "guofeng":
                return _generate_guzheng_master(chords, root_note, scale_name, start_bar, energy, rng, gliss_on_first_bar=(not is_sparse))
            dens = "sparse" if is_sparse else ("sixteenth" if density >= 0.82 else "eighth")
            return _generate_einaudi_ostinato(chords, root_note, start_bar, energy, density=dens)
        elif role == "bass":
            return _generate_cello_ostinato(chords, root_note, start_bar, energy)
        elif role == "pad":
            if instrument == "pipe_organ":
                return _generate_pipe_organ_bed(chords, root_note, start_bar, energy)
            return _generate_strings_pad(chords, root_note, start_bar, energy * 0.85, register=58)

    # Native 3/4 Waltz & 6/8 Compound Lullaby accompaniment!
    notes: List[Note] = []
    vel = int(42 + 34 * energy)
    for bar_i, c in enumerate(chords):
        bb = (start_bar + bar_i) * bpb
        bass = c.bass_midi(root_note, base_octave=2)
        voicing = _voice_lead_chord(c, root_note, center=58, max_voices=3)
        voicing = [p + 12 if p <= bass + 4 else p for p in voicing]
        if role in ("chords", "arp"):
            notes.append(Note(bass, bb, bpb - 0.1, vel + 3))
            if density < 0.38:
                for vi, vp in enumerate(voicing):
                    notes.append(Note(vp, bb + 1.0 + vi * 0.03, bpb - 1.15, max(28, vel - 8)))
            elif density < 0.72:
                # Classic Hisaishi Waltz: Bass(1) -> Chord(2) -> Chord(3)
                for p in voicing[:2]:
                    notes.append(Note(p, bb + 1.0, 0.9, vel - 7))
                for p in voicing[-2:]:
                    notes.append(Note(p, bb + 2.0, 0.9, vel - 10))
            else:
                # Flowing 6/8 arpeggio wave across 6 eighth-notes (3.0 beats)
                pool = [bass] + voicing + [voicing[0] + 12]
                for step in range(int(round(bpb * 2))):
                    p = pool[step % len(pool)]
                    notes.append(Note(p, bb + step * 0.5, 0.75, max(28, vel + (4 if step == 0 else -7))))
        elif role == "bass":
            notes.append(Note(bass, bb, bpb - 0.12, vel))
        elif role == "pad":
            for vp in voicing:
                notes.append(Note(vp, bb, bpb - 0.08, max(36, vel - 4)))
    return notes


def decompose_prompt_to_sections(
    prompt: str,
    root_note: int,
    scale_name: str,
    style: str = "free_custom",
) -> Tuple[List[SectionMarker], float, str, Tuple[int, int]]:
    """Turn ANY free-form Chinese or English story/scene description into a custom multi-segment storyboard!

    Returns (sections, suggested_bpm, suggested_scale, (time_sig_num, time_sig_den)).
    """
    import re

    clean = prompt.strip()
    if not clean:
        clean = "微光初现，温柔回忆缓缓展开，情绪推向释怀，最后余韵渐远"

    low_t = clean.lower()
    # Infer time signature
    if any(w in low_t for w in ["华尔兹", "圆舞曲", "旋转", "舞步", "waltz", "3/4"]):
        ts = (3, 4)
    elif any(w in low_t for w in ["摇篮", "海浪", "摇曳", "小船", "6/8", "lullaby"]):
        ts = (6, 8)
    else:
        ts = (4, 4)

    # Infer scale & BPM
    sug_scale = scale_name
    sug_bpm = 74.0
    if any(w in low_t for w in ["古风", "江湖", "烟雨", "竹林", "古寺", "水墨", "残月", "青瓷"]):
        sug_scale = "pentatonic_minor"
        sug_bpm = 74.0
    elif any(w in low_t for w in ["史诗", "星海", "风暴", "战", "震撼", "宿命", "奔跑", "急促"]):
        sug_scale = "minor"
        sug_bpm = 88.0
    elif any(w in low_t for w in ["梦幻", "童话", "云端", "漂浮", "星空", "宇宙"]):
        sug_scale = "lydian"
        sug_bpm = 72.0
    elif any(w in low_t for w in ["阳光", "治愈", "晴空", "微笑", "重逢", "夏日", "希望"]):
        sug_scale = "major"
        sug_bpm = 78.0
    elif any(w in low_t for w in ["雨夜", "孤独", "地铁", "疲惫", "失眠", "雪夜", "思念", "忧伤"]):
        sug_scale = "minor"
        sug_bpm = 68.0

    # Split user narrative into clauses (each clause becomes a custom time segment!)
    raw_clauses = [c.strip() for c in re.split(r"[，。；、！？,.;\n→\->]+", clean) if c.strip()]
    if len(raw_clauses) == 1:
        # Expand a single short theme into a natural 4-act narrative arc around their theme
        theme = raw_clauses[0]
        raw_clauses = [
            f"{theme} · 序幕微光留白",
            f"{theme} · 主题温柔展开",
            f"{theme} · 情绪攀升与绽放",
            f"{theme} · 静谧余韵渐远",
        ]
    elif len(raw_clauses) == 2:
        raw_clauses = [
            f"{raw_clauses[0]} · 序幕轻起",
            raw_clauses[0],
            raw_clauses[1],
            f"{raw_clauses[1]} · 尾声余韵渐远",
        ]
    raw_clauses = raw_clauses[:8]  # Keep clean manageable timeline

    sections: List[SectionMarker] = []
    cur_bar = 0
    n_seg = len(raw_clauses)
    for i, clause in enumerate(raw_clauses):
        is_first = (i == 0)
        is_last = (i == n_seg - 1)
        bars = 4 if (is_first or is_last) else 8
        base_e = 0.30 if is_first else (0.26 if is_last else (0.58 + 0.28 * (i / max(1, n_seg - 2))))
        d = analyze_section_imagery("", clause, base_energy=base_e, style=style)

        # Infer natural brightness & density from narrative clause
        bright = 0.32 if d.harmony_mood == "melancholy" else (0.78 if d.harmony_mood == "warm_hope" else (0.68 if d.harmony_mood == "dreamy" else 0.50))
        dens = 0.28 if d.density == "sparse" else (0.85 if d.density == "sixteenth" else (0.68 if d.density == "eighth" else 0.50))
        emo_label = (
            "孤寂静谧" if is_first and d.energy < 0.4 else
            "释然余韵" if is_last else
            ("史诗震撼" if d.harmony_mood == "epic" else
             "忧伤心碎" if d.harmony_mood == "melancholy" else
             "希望升腾" if d.harmony_mood == "warm_hope" else
             "梦幻空灵" if d.harmony_mood == "dreamy" else "温柔怀旧")
        )
        mood_chords = _chords_for_mood(
            d.harmony_mood if d.harmony_mood != "keep" else ("warm_hope" if bright > 0.6 else "melancholy"),
            root_note, sug_scale, bars,
        )
        sec_title = clause[:10] + ("…" if len(clause) > 10 else "")
        sections.append(
            SectionMarker(
                name=f"第{i + 1}幕 · {sec_title}",
                start_bar=cur_bar,
                bars=bars,
                chords=[c.symbol(root_note) for c in mood_chords],
                energy=round(d.energy, 2),
                emotion=emo_label,
                imagery=clause,
                brightness=round(bright, 2),
                density=round(dens, 2),
            )
        )
        cur_bar += bars

    return sections, sug_bpm, sug_scale, ts


def create_free_project(
    title: str = "",
    story_prompt: str = "",
    lead_instrument: str = "felt_piano",
    accomp_instrument: str = "concert_piano",
    counter_instrument: str = "solo_violin",
    bass_instrument: str = "solo_cello",
    pad_instrument: str = "strings_ensemble",
    include_percussion: bool = False,
    root_note: int = 0,
    scale_name: str = "major",
    bpm: Optional[float] = None,
    time_sig: Tuple[int, int] = (4, 4),
    seed: Optional[int] = None,
) -> Project:
    """Create a 100% template-free project with ANY custom instrument lineup, ANY meter, and ANY story prompt."""
    from .dsp.instruments import BUILTIN_INSTRUMENTS

    sections, sug_bpm, sug_scale, sug_ts = decompose_prompt_to_sections(
        story_prompt, root_note, scale_name, style="free_custom"
    )
    eff_bpm = float(bpm) if bpm is not None else sug_bpm
    eff_scale = scale_name or sug_scale
    eff_ts = time_sig if time_sig != (0, 0) else sug_ts

    def inst_label(iid: str) -> str:
        return BUILTIN_INSTRUMENTS.get(iid, (iid, ""))[0].split("(")[0].strip()

    tracks: List[Track] = []
    if lead_instrument:
        is_piano = lead_instrument in ("felt_piano", "concert_piano")
        tracks.append(
            Track(
                name=f"主奏 · {inst_label(lead_instrument)}",
                instrument=lead_instrument,
                role="melody",
                color="#58A6FF",
                volume_db=-2.0 if is_piano else 0.5,
                pan=-0.04,
                reverb_send=0.44,
                delay_send=0.08,
                sustain_pedal=is_piano or lead_instrument == "guzheng",
                eq=TrackEQ(low_gain_db=-1.0, mid_gain_db=0.0, high_gain_db=0.5),
            )
        )
    if accomp_instrument and accomp_instrument != "none":
        is_p = accomp_instrument in ("felt_piano", "concert_piano")
        tracks.append(
            Track(
                name=f"伴奏织体 · {inst_label(accomp_instrument)}",
                instrument=accomp_instrument,
                role="arp" if accomp_instrument == "guzheng" else "chords",
                color="#A371F7",
                volume_db=-4.5 if is_p else -2.0,
                pan=0.08,
                reverb_send=0.48,
                delay_send=0.06,
                sustain_pedal=is_p or accomp_instrument == "guzheng",
                eq=TrackEQ(low_gain_db=0.0, mid_gain_db=-1.5, high_gain_db=-1.2),
            )
        )
    if counter_instrument and counter_instrument != "none":
        tracks.append(
            Track(
                name=f"复调对位 · {inst_label(counter_instrument)}",
                instrument=counter_instrument,
                role="counter",
                color="#3FB950",
                volume_db=-3.5,
                pan=0.25,
                reverb_send=0.48,
                delay_send=0.08,
                eq=TrackEQ(low_gain_db=-2.5, mid_gain_db=0.0, high_gain_db=0.5),
            )
        )
    if bass_instrument and bass_instrument != "none":
        tracks.append(
            Track(
                name=f"低音支撑 · {inst_label(bass_instrument)}",
                instrument=bass_instrument,
                role="bass",
                color="#F0883E",
                volume_db=-4.5,
                pan=-0.22,
                reverb_send=0.42,
                delay_send=0.0,
                eq=TrackEQ(low_gain_db=1.0, mid_gain_db=0.0, high_gain_db=-1.0),
            )
        )
    if pad_instrument and pad_instrument != "none":
        tracks.append(
            Track(
                name=f"空间铺底 · {inst_label(pad_instrument)}",
                instrument=pad_instrument,
                role="pad",
                color="#79C0FF",
                volume_db=-5.8,
                pan=0.0,
                reverb_send=0.56,
                delay_send=0.06,
                eq=TrackEQ(low_gain_db=-1.5, mid_gain_db=-1.5, high_gain_db=0.5),
            )
        )
    if include_percussion:
        tracks.append(
            Track(
                name="史诗打击 · 鼓组",
                instrument="epic_percussion",
                role="percussion",
                color="#FF7B72",
                volume_db=-7.5,
                pan=0.0,
                reverb_send=0.48,
                delay_send=0.04,
                eq=TrackEQ(low_gain_db=1.5, mid_gain_db=-0.5, high_gain_db=0.5),
            )
        )

    master = MasterSettings(
        reverb_room_size=0.82,
        reverb_damping=0.42,
        reverb_wet=0.35,
        delay_beats=0.75,
        delay_feedback=0.26,
        stereo_width=1.16,
        comp_amount=0.28,
        analog_warmth=0.40,
        rubato_amount=0.48,
        target_lufs=-14.0,
    )
    proj = Project(
        title=title.strip() or (story_prompt.strip()[:12] if story_prompt.strip() else "自由原创纯音乐"),
        composer="原创作者",
        style="free_custom",
        bpm=eff_bpm,
        time_sig_num=eff_ts[0],
        time_sig_den=eff_ts[1],
        root_note=root_note % 12,
        scale_name=eff_scale,
        tracks=tracks,
        sections=sections,
        master=master,
    )
    compose_from_storyboard(proj, update_chords_from_mood=True, seed=seed)
    return proj


def _sync_section_start_bars(project: Project) -> None:
    cur = 0
    for sec in project.sections:
        sec.bars = max(2, int(sec.bars))
        sec.start_bar = cur
        cur += sec.bars


def compose_single_section(
    project: Project,
    sec_idx: int,
    update_chords_from_mood: bool = True,
    seed: Optional[int] = None,
) -> ImageryDirective:
    """Re-compose ONLY the specified time segment using its Emotion, Imagery, Brightness, Density & Lead Spotlight."""
    _sync_section_start_bars(project)
    sec = project.sections[sec_idx]
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    root = project.root_note
    scale = project.scale_name
    style = project.style
    bpb = project.beats_per_bar

    directive = analyze_section_imagery(sec.emotion, sec.imagery, base_energy=sec.energy, style=style)
    # Blend semantic inference smoothly with user's explicit continuous sliders (energy, brightness, density)
    eff_energy = max(0.15, min(1.0, sec.energy))
    eff_bright = max(0.0, min(1.0, getattr(sec, "brightness", 0.55)))
    eff_dens = max(0.0, min(1.0, getattr(sec, "density", 0.55)))
    directive.energy = eff_energy

    # Choose harmonic mood: honor bright/dark slider if text didn't force a specific mood
    eff_mood = directive.harmony_mood
    if eff_mood == "keep":
        if eff_bright <= 0.34:
            eff_mood = "melancholy"
        elif eff_bright >= 0.72:
            eff_mood = "warm_hope"

    if update_chords_from_mood and eff_mood != "keep":
        mood_chords = _chords_for_mood(eff_mood, root, scale, sec.bars)
        if mood_chords:
            sec.chords = [c.symbol(root) for c in mood_chords]
    while len(sec.chords) < sec.bars:
        sec.chords.append(sec.chords[-1] if sec.chords else NOTE_NAMES_SHARP[root % 12])
    sec.chords = sec.chords[: sec.bars]
    sec_chords = [parse_chord_symbol(sym, root) for sym in sec.chords]

    # Remove old notes strictly inside this section's time window
    s_beat = sec.start_bar * bpb
    e_beat = (sec.start_bar + sec.bars) * bpb
    for tr in project.tracks:
        tr.notes = [n for n in tr.notes if not (s_beat - 0.05 <= n.start < e_beat - 0.02)]

    # Support optional per-segment spotlight lead instrument!
    spot_inst = getattr(sec, "lead_instrument", "").strip()
    mel_target_track = next((t for t in project.tracks if t.role == "melody"), None)
    if spot_inst:
        existing_spot = next((t for t in project.tracks if t.instrument == spot_inst), None)
        if existing_spot is not None:
            mel_target_track = existing_spot
        else:
            from .dsp.instruments import BUILTIN_INSTRUMENTS
            nm = BUILTIN_INSTRUMENTS.get(spot_inst, (spot_inst, ""))[0].split("(")[0].strip()
            new_tr = Track(
                name=f"分镜独奏 · {nm}",
                instrument=spot_inst,
                role="spotlight",
                color="#F78166",
                volume_db=-1.5 if spot_inst in ("felt_piano", "concert_piano") else 0.0,
                pan=0.06,
                reverb_send=0.46,
                delay_send=0.08,
                sustain_pedal=spot_inst in ("felt_piano", "concert_piano", "guzheng"),
            )
            project.tracks.append(new_tr)
            mel_target_track = new_tr

    # 1. Generate infinite template-free procedural melody
    mel_notes: List[Note] = []
    if mel_target_track is not None:
        use_sl = mel_target_track.instrument in ("erhu", "dizi", "solo_violin")
        if directive.contour in ("raindrop", "sparse_bell") and abs(bpb - 4.0) < 0.05:
            mel_notes = _generate_imagery_melody(
                directive, style, root, scale, sec_chords, sec.start_bar, rng, use_slides=use_sl
            )
        else:
            mel_notes = _generate_procedural_free_melody(
                directive, eff_bright, eff_dens, root, scale, sec_chords, sec.start_bar, bpb, rng, use_slides=use_sl
            )
        mel_target_track.notes.extend(humanize_notes(mel_notes, timing_jitter_beats=0.015, velocity_jitter=5, rng=rng))

    # 2. Generate accompaniment, bass, pad, counterpoint & percussion guided by directive + meter + continuous sliders
    for tr in project.tracks:
        if tr is mel_target_track or tr.role in ("melody", "spotlight"):
            continue
        new_tr_notes: List[Note] = []
        if tr.role in ("chords", "arp"):
            if directive.solo_piano_only and tr.instrument not in ("felt_piano", "concert_piano"):
                continue
            new_tr_notes = _generate_meter_aware_accomp(
                sec_chords, root, sec.start_bar, bpb, eff_energy, eff_dens, tr.role, tr.instrument, style, scale, rng
            )
        elif tr.role == "bass":
            if directive.boost_cello or eff_energy >= 0.45:
                new_tr_notes = _generate_meter_aware_accomp(
                    sec_chords, root, sec.start_bar, bpb, eff_energy, eff_dens, "bass", tr.instrument, style, scale, rng
                )
        elif tr.role == "pad":
            if directive.boost_strings or eff_energy >= 0.52:
                new_tr_notes = _generate_meter_aware_accomp(
                    sec_chords, root, sec.start_bar, bpb, eff_energy, eff_dens, "pad", tr.instrument, style, scale, rng
                )
        elif tr.role == "counter":
            if tr.instrument == "solo_cello" and (directive.boost_cello or eff_energy >= 0.48):
                new_tr_notes = _generate_counterpoint_dialogue(
                    sec_chords, root, scale, sec.start_bar, eff_energy * 0.9, 45, 60, rng,
                    use_slides=True, melody_ref=mel_notes,
                )
            elif tr.instrument == "french_horn" and eff_energy >= 0.60 and not directive.solo_piano_only:
                for bi, c in enumerate(sec_chords):
                    tones = _chord_tone_candidates(c, root, 50, 65)
                    if tones:
                        p = tones[0] if bi % 2 == 0 else tones[-1]
                        new_tr_notes.append(Note(p, (sec.start_bar + bi) * bpb, bpb - 0.15, int(60 + 34 * eff_energy)))
            elif (directive.boost_violin or eff_energy >= 0.70) and not directive.solo_piano_only:
                new_tr_notes = _generate_counterpoint_dialogue(
                    sec_chords, root, scale, sec.start_bar, eff_energy, 70, 86, rng,
                    use_slides=True, melody_ref=mel_notes,
                )
        elif tr.role == "percussion":
            if directive.boost_percussion and abs(bpb - 4.0) < 0.05:
                new_tr_notes = _generate_epic_percussion(sec.bars, sec.start_bar, eff_energy, style)

        if new_tr_notes:
            jit = 0.008 if tr.role == "percussion" else 0.015
            tr.notes.extend(humanize_notes(new_tr_notes, timing_jitter_beats=jit, velocity_jitter=5, rng=rng))

    return directive


def compose_from_storyboard(
    project: Project,
    update_chords_from_mood: bool = True,
    seed: Optional[int] = None,
) -> List[ImageryDirective]:
    """Re-compose the entire project timeline strictly following every time segment's Emotion, Imagery & Sliders."""
    _sync_section_start_bars(project)
    base_seed = seed if seed is not None else random.randint(1, 999999)
    for tr in project.tracks:
        tr.notes = []
    directives: List[ImageryDirective] = []
    for idx in range(len(project.sections)):
        d = compose_single_section(
            project, idx, update_chords_from_mood=update_chords_from_mood, seed=base_seed + idx * 37
        )
        directives.append(d)
    return directives




