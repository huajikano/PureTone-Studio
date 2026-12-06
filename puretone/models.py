"""Core data models for PureTone Studio (清音工坊)."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Note:
    """Single musical note in beats."""

    pitch: int          # MIDI note number 0..127 (60 = C4)
    start: float        # Start time in beats (quarter notes)
    duration: float     # Duration in beats
    velocity: int = 90  # 1..127
    slide_from: Optional[int] = None  # Optional expressive portamento/glissando start MIDI pitch (Erhu/Violin/Dizi)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def end(self) -> float:
        return self.start + self.duration

    def clone(self) -> "Note":
        return Note(
            pitch=self.pitch,
            start=self.start,
            duration=self.duration,
            velocity=self.velocity,
            slide_from=self.slide_from,
        )


@dataclass
class TrackEQ:
    """3-band EQ parameters in dB."""

    low_gain_db: float = 0.0   # Low-shelf @ 160 Hz
    mid_gain_db: float = 0.0   # Peak @ 1200 Hz
    high_gain_db: float = 0.0  # High-shelf @ 5500 Hz


@dataclass
class Track:
    """A single instrument track in the project."""

    name: str
    instrument: str = "concert_piano"  # Built-in instrument ID or "sf2:<path>::<bank>:<prog>"
    role: str = "melody"               # melody, chords, bass, pad, arp, percussion, counter
    color: str = "#5B9BD5"
    notes: List[Note] = field(default_factory=list)
    volume_db: float = 0.0             # -36..+6 dB
    pan: float = 0.0                   # -1.0 (L) .. +1.0 (R)
    mute: bool = False
    solo: bool = False
    reverb_send: float = 0.28          # 0.0..1.0
    delay_send: float = 0.08           # 0.0..1.0
    sustain_pedal: bool = False        # Bar-synced harmonic sustain pedal (Piano/Harp/Guzheng)
    eq: TrackEQ = field(default_factory=TrackEQ)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def sorted_notes(self) -> List[Note]:
        return sorted(self.notes, key=lambda n: (n.start, n.pitch))

    def total_beats(self) -> float:
        if not self.notes:
            return 0.0
        return max(n.end for n in self.notes)


@dataclass
class SectionMarker:
    """Musical section marker (Intro, A, B, Bridge, Climax, Outro) with emotion, imagery & continuous controls."""

    name: str
    start_bar: int
    bars: int
    chords: List[str] = field(default_factory=list)  # One chord symbol per bar
    energy: float = 0.6       # 0.1..1.0 emotional intensity
    emotion: str = ""         # Emotional tone for this time segment
    imagery: str = ""         # Melodic & visual imagery prompt
    brightness: float = 0.55  # 0.0 (dark/melancholy) .. 1.0 (bright/luminous)
    density: float = 0.55     # 0.0 (sparse/breathing) .. 1.0 (dense/driving)
    lead_instrument: str = "" # Optional spotlight instrument override for this segment


@dataclass
class MasterSettings:
    """Master bus & mastering chain settings."""

    reverb_room_size: float = 0.72     # 0.2..0.95
    reverb_damping: float = 0.42       # 0.1..0.9
    reverb_wet: float = 0.30           # 0.0..0.8
    delay_beats: float = 0.75          # Dotted eighth default
    delay_feedback: float = 0.32       # 0.0..0.75
    stereo_width: float = 1.10         # 0.5..1.6
    comp_amount: float = 0.30          # 0.0..1.0 bus glue compression
    analog_warmth: float = 0.35        # 0.0..1.0 studio tape & air warmth
    rubato_amount: float = 0.45        # 0.0..1.0 expressive tempo breathing & outro ritardando
    target_lufs: float = -14.0         # Streaming release target (-16..-9)
    true_peak_ceiling_db: float = -1.0 # Distribution safe ceiling (-1.0 dBTP)
    enable_mastering: bool = True


@dataclass
class Project:
    """Complete PureTone Studio project."""

    title: str = "未命名纯音乐"
    composer: str = "原创作者"
    style: str = "healing_piano"       # healing_piano | guofeng | cinematic
    bpm: float = 78.0
    time_sig_num: int = 4
    time_sig_den: int = 4
    root_note: int = 0                 # 0=C, 1=C#, ..., 11=B
    scale_name: str = "major"          # major, minor, pentatonic_major, pentatonic_minor, dorian, lydian
    tracks: List[Track] = field(default_factory=list)
    sections: List[SectionMarker] = field(default_factory=list)
    master: MasterSettings = field(default_factory=MasterSettings)

    @property
    def beats_per_bar(self) -> float:
        return float(self.time_sig_num) * (4.0 / float(self.time_sig_den))

    def total_bars(self) -> int:
        section_bars = sum(s.bars for s in self.sections)
        note_beats = max((t.total_beats() for t in self.tracks), default=0.0)
        note_bars = int((note_beats + self.beats_per_bar - 1e-6) // self.beats_per_bar)
        return max(8, section_bars, note_bars)

    def total_beats(self) -> float:
        return self.total_bars() * self.beats_per_bar

    def duration_seconds(self) -> float:
        return self.total_beats() * 60.0 / max(20.0, self.bpm)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Project":
        tracks = []
        for t in data.get("tracks", []):
            notes = [Note(**n) for n in t.get("notes", [])]
            eq_data = t.get("eq", {})
            eq = TrackEQ(**eq_data) if isinstance(eq_data, dict) else TrackEQ()
            t_copy = {k: v for k, v in t.items() if k not in ("notes", "eq")}
            tracks.append(Track(notes=notes, eq=eq, **t_copy))

        sections = [SectionMarker(**s) for s in data.get("sections", [])]
        master_data = data.get("master", {})
        master = MasterSettings(**master_data) if isinstance(master_data, dict) else MasterSettings()

        proj_fields = {
            k: v
            for k, v in data.items()
            if k not in ("tracks", "sections", "master")
        }
        return cls(tracks=tracks, sections=sections, master=master, **proj_fields)

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> "Project":
        path = Path(filepath)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
