"""Live External USB MIDI Keyboard + Computer Keyboard Recorder with Metronome & Hardware Sustain Pedal."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

import mido
from PySide6.QtCore import QObject, Signal

from .models import Note


class MidiInputManager(QObject):
    """Thread-safe USB MIDI keyboard / digital piano input listener (via mido + python-rtmidi)."""

    note_on = Signal(int, int)       # pitch (0..127), velocity (1..127)
    note_off = Signal(int)           # pitch (0..127)
    sustain_changed = Signal(bool)   # True = pedal down (CC64 >= 64), False = pedal up
    device_error = Signal(str)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._port = None
        self.current_device: str = ""

    @staticmethod
    def list_devices() -> List[str]:
        try:
            return list(mido.get_input_names())
        except Exception:
            return []

    def open_device(self, device_name: str) -> bool:
        self.close()
        if not device_name:
            return False
        try:
            self._port = mido.open_input(device_name, callback=self._on_midi_msg)
            self.current_device = device_name
            return True
        except Exception as exc:
            self._port = None
            self.current_device = ""
            self.device_error.emit(str(exc))
            return False

    def _on_midi_msg(self, msg: mido.Message) -> None:
        if msg.type == "note_on":
            if msg.velocity > 0:
                self.note_on.emit(int(msg.note), int(msg.velocity))
            else:
                self.note_off.emit(int(msg.note))
        elif msg.type == "note_off":
            self.note_off.emit(int(msg.note))
        elif msg.type == "control_change" and msg.control == 64:
            self.sustain_changed.emit(msg.value >= 64)

    def close(self) -> None:
        if self._port is not None:
            try:
                self._port.close()
            except Exception:
                pass
            self._port = None
        self.current_device = ""


class LiveMidiRecorder:
    """Tracks real-time note events, 1-bar count-in, metronome beats, and hardware CC64 sustain pedal."""

    def __init__(self) -> None:
        self.is_recording: bool = False
        self.bpm: float = 78.0
        self.start_beat: float = 0.0
        self.count_in_beats: float = 4.0
        self.overdub: bool = True
        self._t0: float = 0.0
        self._last_click_step: int = -999

        # pitch -> (start_beat, velocity)
        self._active: Dict[int, Tuple[float, int]] = {}
        self._sustain_down: bool = False
        self._sustained: Set[int] = set()
        self.recorded_notes: List[Note] = []

    def start(
        self,
        start_beat: float,
        bpm: float,
        count_in_beats: float = 4.0,
        overdub: bool = True,
    ) -> None:
        self.is_recording = True
        self.bpm = max(30.0, float(bpm))
        self.start_beat = max(0.0, float(start_beat))
        self.count_in_beats = max(0.0, float(count_in_beats))
        self.overdub = overdub
        self._t0 = time.perf_counter()
        self._last_click_step = -999
        self._active.clear()
        self._sustained.clear()
        self._sustain_down = False
        self.recorded_notes = []

    def elapsed_beats(self, now: Optional[float] = None) -> float:
        t = time.perf_counter() if now is None else now
        return (t - self._t0) * (self.bpm / 60.0)

    def current_record_beat(self, now: Optional[float] = None) -> Tuple[bool, float]:
        """Return (is_in_count_in, beat_value).
        During count-in, beat_value is count-in beat index 0..count_in_beats.
        After count-in, beat_value is absolute project beat >= start_beat.
        """
        eb = self.elapsed_beats(now)
        if eb < self.count_in_beats:
            return True, eb
        return False, self.start_beat + (eb - self.count_in_beats)

    def poll_metronome(self, now: Optional[float] = None) -> Optional[Tuple[bool, int, bool]]:
        """Check if a new metronome beat boundary was crossed.
        Returns (is_count_in, beat_in_bar_1based, is_accent) or None.
        """
        if not self.is_recording:
            return None
        eb = self.elapsed_beats(now)
        step = int(eb)
        if step > self._last_click_step:
            self._last_click_step = step
            is_ci = eb < self.count_in_beats
            beat_in_bar = (step % 4) + 1
            return is_ci, beat_in_bar, (beat_in_bar == 1)
        return None

    def handle_note_on(self, pitch: int, velocity: int, now: Optional[float] = None) -> Optional[float]:
        if not self.is_recording:
            return None
        is_ci, beat = self.current_record_beat(now)
        # Allow tiny early anticipation (up to 0.25 beat before beat 0 of recording)
        if is_ci:
            if self.count_in_beats - beat <= 0.25:
                beat = self.start_beat
            else:
                return None

        # If same pitch was held/sustained, finalize previous first
        if pitch in self._active:
            self._finalize_pitch(pitch, beat)
        self._sustained.discard(pitch)
        self._active[pitch] = (beat, max(16, min(127, int(velocity))))
        return beat

    def handle_note_off(self, pitch: int, now: Optional[float] = None) -> Optional[Note]:
        if not self.is_recording or pitch not in self._active:
            return None
        if self._sustain_down:
            self._sustained.add(pitch)
            return None
        is_ci, beat = self.current_record_beat(now)
        end_beat = self.start_beat + 0.15 if is_ci else beat
        return self._finalize_pitch(pitch, end_beat)

    def handle_sustain(self, is_down: bool, now: Optional[float] = None) -> List[Note]:
        self._sustain_down = is_down
        released: List[Note] = []
        if not is_down and self._sustained:
            is_ci, beat = self.current_record_beat(now)
            end_beat = self.start_beat + 0.15 if is_ci else beat
            for p in list(self._sustained):
                n = self._finalize_pitch(p, end_beat)
                if n is not None:
                    released.append(n)
            self._sustained.clear()
        return released

    def _finalize_pitch(self, pitch: int, end_beat: float) -> Optional[Note]:
        entry = self._active.pop(pitch, None)
        if entry is None:
            return None
        st, vel = entry
        dur = max(0.15, end_beat - st)
        note = Note(pitch=pitch, start=round(st, 4), duration=round(dur, 4), velocity=vel)
        self.recorded_notes.append(note)
        return note

    def stop(self, quantize_grid: float = 0.0, now: Optional[float] = None) -> List[Note]:
        if not self.is_recording:
            return []
        is_ci, beat = self.current_record_beat(now)
        end_beat = self.start_beat + 0.25 if is_ci else beat
        for p in list(self._active.keys()):
            self._finalize_pitch(p, end_beat)
        self._sustained.clear()
        self._sustain_down = False
        self.is_recording = False

        notes = list(self.recorded_notes)
        if quantize_grid > 0.0:
            # Musical soft-quantize (65% pull toward grid — keeps human feel while tightening rhythm!)
            for n in notes:
                snapped = round(n.start / quantize_grid) * quantize_grid
                n.start = round(max(0.0, n.start * 0.35 + snapped * 0.65), 4)
        return notes
