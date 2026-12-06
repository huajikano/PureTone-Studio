"""Standard Multi-Track MIDI (.mid) export and import using mido."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import mido

from .models import Note, Project, Track

# Map built-in instruments to General MIDI program numbers (0..127)
GM_PROGRAM_MAP: Dict[str, int] = {
    "concert_piano": 0,      # Acoustic Grand Piano
    "felt_piano": 0,         # Acoustic Grand Piano
    "solo_violin": 40,       # Violin
    "solo_cello": 42,        # Cello
    "strings_ensemble": 48,  # String Ensemble 1
    "guzheng": 107,          # Koto / Guzheng
    "erhu": 110,             # Fiddle / Erhu
    "dizi": 73,              # Flute
    "french_horn": 60,       # French Horn
    "pipe_organ": 19,        # Church Organ
    "nylon_guitar": 24,      # Acoustic Guitar (nylon)
    "ethereal_pad": 89,      # Pad 2 (warm)
    "epic_percussion": 47,   # Timpani / Percussion (Channel 10)
}

REVERSE_GM_MAP: Dict[int, str] = {
    0: "concert_piano",
    1: "concert_piano",
    2: "felt_piano",
    19: "pipe_organ",
    20: "pipe_organ",
    24: "nylon_guitar",
    25: "nylon_guitar",
    40: "solo_violin",
    41: "solo_violin",
    42: "solo_cello",
    43: "solo_cello",
    47: "epic_percussion",
    48: "strings_ensemble",
    49: "strings_ensemble",
    60: "french_horn",
    73: "dizi",
    72: "dizi",
    88: "ethereal_pad",
    89: "ethereal_pad",
    107: "guzheng",
    46: "guzheng",
    110: "erhu",
}

TRACK_COLORS = ["#58A6FF", "#A371F7", "#3FB950", "#E3B341", "#F78166", "#79C0FF", "#F0883E"]


def _ascii_safe(text: str, fallback: str) -> str:
    cleaned = "".join(ch for ch in text if 32 <= ord(ch) <= 126).strip()
    return cleaned if cleaned else fallback


def export_midi(project: Project, filepath: str | Path) -> None:
    """Export Project to a standard Type-1 multi-track MIDI file."""
    tpq = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpq)

    # Meta tempo track
    meta_track = mido.MidiTrack()
    meta_track.append(
        mido.MetaMessage("track_name", name=_ascii_safe(project.title, "PureTone_Project"), time=0)
    )
    meta_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(project.bpm), time=0))
    meta_track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=project.time_sig_num,
            denominator=project.time_sig_den,
            time=0,
        )
    )
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    next_ch = 0
    for idx, tr in enumerate(project.tracks, start=1):
        if tr.role == "percussion" or tr.instrument == "epic_percussion":
            ch = 9  # MIDI Channel 10 (0-indexed 9)
        else:
            if next_ch == 9:
                next_ch = 10
            ch = next_ch % 16
            next_ch += 1

        m_tr = mido.MidiTrack()
        inst_tag = tr.instrument.split("::")[0].replace("sf2:", "SF2_")
        safe_tr_name = _ascii_safe(tr.name, f"Track_{idx}_{inst_tag}")
        m_tr.append(mido.MetaMessage("track_name", name=safe_tr_name, time=0))
        if ch != 9:
            prog = GM_PROGRAM_MAP.get(tr.instrument, 0)
            m_tr.append(mido.Message("program_change", program=prog, channel=ch, time=0))

        # Build sorted absolute tick events: (tick, order, message)
        events: List[Tuple[int, int, mido.Message]] = []
        if tr.sustain_pedal and ch != 9:
            # Bar-synced sustain pedal CC64 press/release for realistic playback in external DAWs
            total_bars = project.total_bars()
            bpb = int(round(project.beats_per_bar))
            for bar_i in range(total_bars):
                t_ped_on = bar_i * bpb * tpq
                t_ped_off = max(t_ped_on + 24, (bar_i + 1) * bpb * tpq - 30)
                events.append((t_ped_on, 0, mido.Message("control_change", control=64, value=127, channel=ch, time=0)))
                events.append((t_ped_off, 2, mido.Message("control_change", control=64, value=0, channel=ch, time=0)))

        for n in tr.notes:
            t_on = max(0, int(round(n.start * tpq)))
            t_off = max(t_on + 12, int(round(n.end * tpq)))
            pitch = max(0, min(127, int(n.pitch)))
            vel = max(1, min(127, int(n.velocity)))
            events.append((t_on, 1, mido.Message("note_on", note=pitch, velocity=vel, channel=ch, time=0)))
            events.append((t_off, 0, mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=0)))

        events.sort(key=lambda e: (e[0], e[1]))
        prev_tick = 0
        for tick, _, msg in events:
            msg.time = max(0, tick - prev_tick)
            m_tr.append(msg)
            prev_tick = tick

        m_tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(m_tr)

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))


def import_midi(filepath: str | Path) -> Project:
    """Import a standard MIDI (.mid) file into a PureTone Project."""
    path = Path(filepath)
    mid = mido.MidiFile(str(path))
    tpq = max(1, mid.ticks_per_beat)
    bpm = 84.0
    tracks: List[Track] = []

    for idx, m_tr in enumerate(mid.tracks):
        abs_tick = 0
        tr_name = ""
        program = 0
        is_drum = False
        active_notes: Dict[Tuple[int, int], Tuple[int, int]] = {}
        notes: List[Note] = []

        for msg in m_tr:
            abs_tick += msg.time
            if msg.is_meta:
                if msg.type == "set_tempo":
                    bpm = round(mido.tempo2bpm(msg.tempo), 1)
                elif msg.type == "track_name" and msg.name.strip():
                    tr_name = msg.name.strip()
                continue

            if msg.type == "program_change":
                program = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.channel == 9:
                    is_drum = True
                active_notes[(msg.channel, msg.note)] = (abs_tick, msg.velocity)
            elif msg.type in ("note_off", "note_on"):
                key = (msg.channel, msg.note)
                if key in active_notes:
                    start_t, vel = active_notes.pop(key)
                    dur_beats = max(0.08, (abs_tick - start_t) / float(tpq))
                    notes.append(
                        Note(
                            pitch=msg.note,
                            start=round(start_t / float(tpq), 4),
                            duration=round(dur_beats, 4),
                            velocity=vel,
                        )
                    )

        if notes:
            inst = "epic_percussion" if is_drum else REVERSE_GM_MAP.get(program, "concert_piano")
            role = "percussion" if is_drum else ("melody" if len(tracks) == 0 else "chords")
            tracks.append(
                Track(
                    name=tr_name or f"MIDI 音轨 {len(tracks) + 1}",
                    instrument=inst,
                    role=role,
                    color=TRACK_COLORS[len(tracks) % len(TRACK_COLORS)],
                    notes=notes,
                    volume_db=-2.0,
                    reverb_send=0.35,
                )
            )

    if not tracks:
        tracks = [Track(name="主旋律 · 音乐会三角钢琴", instrument="concert_piano")]

    return Project(title=path.stem, bpm=bpm, tracks=tracks)
