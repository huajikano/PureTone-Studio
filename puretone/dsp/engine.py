"""v2.0 Offline multitrack audio renderer with Rubato Time-Map, Sustain Pedal, Stage Depth & Live Playback."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt

from ..models import Project, SectionMarker, Track
from .effects import (
    LoudnessReport,
    apply_3band_eq,
    apply_concert_hall_reverb,
    apply_mastering_chain,
    apply_pan_and_gain,
    apply_ping_pong_delay,
)
from .instruments import synthesize_builtin_note
from .sf2_loader import SF2Registry


class RubatoTimeMap:
    """Expressive musical tempo curve: phrase breathing, cadence lingering & outro ritardando."""

    def __init__(
        self,
        bpm: float,
        total_beats: float,
        rubato_amount: float = 0.45,
        sections: Optional[List[SectionMarker]] = None,
        beats_per_bar: float = 4.0,
    ) -> None:
        self.bpm = max(20.0, float(bpm))
        self.total_beats = max(4.0, float(total_beats))
        self.rubato_amount = max(0.0, min(1.0, float(rubato_amount)))
        self.beats_per_bar = max(1.0, float(beats_per_bar))

        # Sample beat grid at 8 steps/beat (1/32nd note precision)
        self.steps_per_beat = 8
        n_pts = int(math.ceil((self.total_beats + 8.0) * self.steps_per_beat)) + 1
        self.beat_grid = np.linspace(0.0, (n_pts - 1) / self.steps_per_beat, n_pts, dtype=np.float64)
        base_spb = 60.0 / self.bpm

        if self.rubato_amount < 0.01:
            self.sec_grid = self.beat_grid * base_spb
            return

        # Build instantaneous tempo multiplier at each grid step
        # >1.0 means slower (more seconds per beat), <1.0 means gently pushing forward
        b = self.beat_grid
        amt = self.rubato_amount

        # 1. Gentle 4-bar phrase arch: slight forward push mid-phrase, delicate breath at phrase end
        phrase_len = self.beats_per_bar * 4.0
        phrase_phase = (b % phrase_len) / phrase_len
        # Push slightly faster around 35%-65%, linger softly near 90%-100%
        phrase_mod = -0.028 * np.sin(np.pi * phrase_phase) + 0.042 * np.exp(-((phrase_phase - 0.96) / 0.09) ** 2)

        # 2. Section energy breathing: quiet Bridge/Intro breathes slightly wider, Climax feels slightly more urgent
        sec_mod = np.zeros_like(b)
        if sections:
            for sec in sections:
                s_start = sec.start_bar * self.beats_per_bar
                s_end = (sec.start_bar + sec.bars) * self.beats_per_bar
                mask = (b >= s_start) & (b < s_end)
                if "Outro" in sec.name:
                    # Graceful exponential ritardando across Outro (signature Sakamoto / Hisaishi ending)
                    u = np.clip((b[mask] - s_start) / max(1.0, s_end - s_start), 0.0, 1.0)
                    sec_mod[mask] += 0.24 * (u ** 1.65)
                elif "Bridge" in sec.name:
                    sec_mod[mask] += 0.045
                elif "Intro" in sec.name:
                    sec_mod[mask] += 0.035
                elif sec.energy >= 0.82:
                    sec_mod[mask] -= 0.018
        else:
            # Fallback outro ritardando over final 2 bars
            outro_start = max(0.0, self.total_beats - self.beats_per_bar * 2.5)
            mask = b >= outro_start
            u = np.clip((b[mask] - outro_start) / max(1.0, self.total_beats - outro_start), 0.0, 1.0)
            sec_mod[mask] += 0.20 * (u ** 1.6)

        spb_factor = np.clip(1.0 + amt * (phrase_mod + sec_mod), 0.88, 1.38)
        db = 1.0 / self.steps_per_beat
        dsec = spb_factor * base_spb * db
        self.sec_grid = np.zeros_like(b)
        self.sec_grid[1:] = np.cumsum(0.5 * (dsec[:-1] + dsec[1:]))

    def beat_to_sec(self, beat: float) -> float:
        if beat <= 0.0:
            return 0.0
        if beat >= self.beat_grid[-1]:
            extra = beat - float(self.beat_grid[-1])
            return float(self.sec_grid[-1]) + extra * (60.0 / self.bpm)
        return float(np.interp(beat, self.beat_grid, self.sec_grid))

    def sec_to_beat(self, sec: float) -> float:
        if sec <= 0.0:
            return 0.0
        if sec >= self.sec_grid[-1]:
            extra = sec - float(self.sec_grid[-1])
            return float(self.beat_grid[-1]) + extra * (self.bpm / 60.0)
        return float(np.interp(sec, self.sec_grid, self.beat_grid))


class AudioEngine:
    """Handles dry track caching, rubato + sustain rendering, stage depth, WAV export & live playback."""

    def __init__(self, soundfonts_dir: str | Path) -> None:
        self.sf2 = SF2Registry(soundfonts_dir)
        self._dry_cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

        # Playback state
        self._play_buffer: Optional[np.ndarray] = None
        self._play_sr: int = 44100
        self._play_pos: int = 0
        self._play_bpm: float = 80.0
        self._play_time_map: Optional[RubatoTimeMap] = None
        self._is_playing: bool = False
        self._loop: bool = False
        self._stream = None
        self._audition_voices: List[Tuple[np.ndarray, int]] = []
        self._audition_stream = None

    def _track_cache_key(
        self,
        track: Track,
        bpm: float,
        sr: int,
        total_samples: int,
        rubato_amount: float,
        beats_per_bar: float,
        section_sig: str,
    ) -> str:
        payload = {
            "v": 4,
            "sf2": self.sf2.active_studio_sf2_name() or "dsp",
            "inst": track.instrument,
            "ped": bool(track.sustain_pedal),
            "bpm": round(bpm, 3),
            "rub": round(rubato_amount, 3),
            "bpb": round(beats_per_bar, 2),
            "sec": section_sig,
            "sr": sr,
            "n": total_samples,
            "notes": [
                (n.pitch, round(n.start, 4), round(n.duration, 4), n.velocity, n.slide_from)
                for n in track.sorted_notes()
            ],
        }
        return hashlib.sha1(json.dumps(payload).encode("utf-8")).hexdigest()

    def clear_cache(self) -> None:
        with self._lock:
            self._dry_cache.clear()

    def synthesize_note(
        self,
        instrument_id: str,
        pitch: int,
        dur_sec: float,
        velocity: int,
        sr: int = 44100,
        slide_from: Optional[int] = None,
    ) -> np.ndarray:
        if instrument_id.startswith("sf2:"):
            rendered = self.sf2.render_note(
                instrument_id, pitch, dur_sec, velocity, sr=sr, slide_from=slide_from
            )
            if rendered is not None:
                return rendered
        # Automatically use real studio multi-sampled SF2 when bundled in soundfonts/
        studio_rendered = self.sf2.render_builtin_studio(
            instrument_id, pitch, dur_sec, velocity, sr=sr, slide_from=slide_from
        )
        if studio_rendered is not None:
            return studio_rendered
        return synthesize_builtin_note(
            instrument_id, pitch, dur_sec, velocity, sr=sr, slide_from=slide_from
        )

    def render_track_dry(
        self,
        track: Track,
        project: Project,
        time_map: RubatoTimeMap,
        sr: int,
        total_samples: int,
    ) -> np.ndarray:
        section_sig = "|".join(f"{s.name}:{s.start_bar}:{s.bars}:{s.energy:.2f}" for s in project.sections)
        key = self._track_cache_key(
            track,
            project.bpm,
            sr,
            total_samples,
            project.master.rubato_amount,
            project.beats_per_bar,
            section_sig,
        )
        with self._lock:
            cached = self._dry_cache.get(key)
        if cached is not None:
            return cached

        buf = np.zeros((total_samples, 2), dtype=np.float32)
        bpb = project.beats_per_bar

        # Note synthesis memo within track for identical (pitch, quantized_dur, vel, slide_from)
        note_memo: Dict[Tuple[int, int, int, Optional[int]], np.ndarray] = {}
        sorted_notes = track.sorted_notes()
        for ni, note in enumerate(sorted_notes):
            start_sec = time_map.beat_to_sec(max(0.0, note.start))
            start_idx = int(start_sec * sr)
            if start_idx >= total_samples:
                continue

            eff_end_beat = note.end
            # Smart Sustain Pedal:
            # - For chord/arp accompaniment: ring gracefully across the whole harmonic bar (lift before next chord)
            # - For melody tracks: use half-pedal legato (extend smoothly just past next melody note, never blurring passing tones!)
            if track.sustain_pedal:
                bar_idx = int(max(0.0, note.start) // bpb)
                bar_lift_beat = (bar_idx + 1) * bpb - 0.08
                if track.role == "melody":
                    next_start = None
                    for nxt in sorted_notes[ni + 1 :]:
                        if nxt.start > note.start + 0.08:
                            next_start = nxt.start
                            break
                    target_end = min(bar_lift_beat, (next_start + 0.14) if next_start is not None else bar_lift_beat)
                    if target_end > eff_end_beat:
                        eff_end_beat = target_end
                else:
                    if bar_lift_beat > eff_end_beat:
                        eff_end_beat = bar_lift_beat

            end_sec = time_map.beat_to_sec(eff_end_beat)
            dur_sec = max(0.06, end_sec - start_sec)

            memo_key = (note.pitch, int(round(dur_sec * 60)), note.velocity, note.slide_from)
            nsig = note_memo.get(memo_key)
            if nsig is None:
                nsig = self.synthesize_note(
                    track.instrument,
                    note.pitch,
                    dur_sec,
                    note.velocity,
                    sr=sr,
                    slide_from=note.slide_from,
                )
                note_memo[memo_key] = nsig

            end_idx = min(total_samples, start_idx + nsig.shape[0])
            copy_len = end_idx - start_idx
            if copy_len > 0:
                buf[start_idx:end_idx] += nsig[:copy_len]

        with self._lock:
            if len(self._dry_cache) > 48:
                self._dry_cache.clear()
            self._dry_cache[key] = buf
        return buf

    @staticmethod
    def _apply_stage_depth(stereo: np.ndarray, reverb_send: float, sr: int) -> np.ndarray:
        """Subtle front-to-back acoustic air roll-off for far orchestral layers."""
        if reverb_send < 0.48 or stereo.shape[0] < 64:
            return stereo
        # Farther instruments lose slight ultra-high sparkle due to concert-hall air absorption
        depth = min(1.0, (reverb_send - 0.48) / 0.45)
        cutoff = max(4800.0, 11500.0 - 5200.0 * depth)
        sos = butter(1, min(cutoff, sr * 0.45) / (sr * 0.5), btype="lowpass", output="sos")
        out = np.empty_like(stereo, dtype=np.float32)
        out[:, 0] = sosfilt(sos, stereo[:, 0]).astype(np.float32)
        out[:, 1] = sosfilt(sos, stereo[:, 1]).astype(np.float32)
        return out

    def build_time_map(self, project: Project) -> RubatoTimeMap:
        return RubatoTimeMap(
            bpm=project.bpm,
            total_beats=project.total_beats(),
            rubato_amount=getattr(project.master, "rubato_amount", 0.45),
            sections=project.sections,
            beats_per_bar=project.beats_per_bar,
        )

    def render_project(
        self,
        project: Project,
        sr: int = 44100,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        return_stems: bool = False,
    ) -> Tuple[np.ndarray, LoudnessReport, Dict[str, np.ndarray]]:
        """Render complete multitrack stereo master (+ optional per-track stems)."""
        time_map = self.build_time_map(project)
        tail_sec = 4.2
        total_sec = time_map.beat_to_sec(project.total_beats()) + tail_sec
        total_samples = max(sr, int(total_sec * sr))

        any_solo = any(t.solo for t in project.tracks)
        active_tracks = [
            t for t in project.tracks
            if (t.solo if any_solo else not t.mute) and len(t.notes) > 0
        ]

        mix_dry = np.zeros((total_samples, 2), dtype=np.float32)
        reverb_bus = np.zeros((total_samples, 2), dtype=np.float32)
        delay_bus = np.zeros((total_samples, 2), dtype=np.float32)
        stems: Dict[str, np.ndarray] = {}

        num_active = max(1, len(active_tracks))
        for idx, track in enumerate(active_tracks):
            if progress_cb:
                pct = int(10 + 55 * (idx / num_active))
                progress_cb(pct, f"正在合成音轨：{track.name} ...")

            dry = self.render_track_dry(track, project, time_map, sr, total_samples)
            eqed = apply_3band_eq(dry, track.eq, sr)
            staged = apply_pan_and_gain(eqed, track.volume_db, track.pan)
            staged = self._apply_stage_depth(staged, track.reverb_send, sr)

            mix_dry += staged
            if track.reverb_send > 0.01:
                reverb_bus += staged * float(track.reverb_send)
            if track.delay_send > 0.01:
                delay_bus += staged * float(track.delay_send)
            if return_stems:
                stems[track.name] = staged

        if progress_cb:
            progress_cb(72, "正在渲染音乐厅卷积混响与乒乓延迟...")

        wet_rev = apply_concert_hall_reverb(
            reverb_bus, sr, project.master.reverb_room_size, project.master.reverb_damping
        )
        wet_dly = apply_ping_pong_delay(
            delay_bus, sr, project.bpm, project.master.delay_beats, project.master.delay_feedback
        )

        combined = mix_dry + wet_rev * float(project.master.reverb_wet) + wet_dly * 0.42

        if progress_cb:
            progress_cb(88, "正在进行模拟磁带温暖度、母带动态、响度校准与真峰值限幅...")

        mastered, report = apply_mastering_chain(combined, sr, project.master)

        if progress_cb:
            progress_cb(100, "渲染完成！")

        return mastered, report, stems

    def render_section_preview(
        self,
        project: Project,
        start_beat: float,
        end_beat: float,
        sr: int = 44100,
    ) -> Tuple[np.ndarray, RubatoTimeMap]:
        """Ultra-fast (~1s) studio preview of a single section (start_beat..end_beat)."""
        span_beats = max(4.0, end_beat - start_beat)
        # Build lightweight sliced temporary project starting at beat 0 for instant rendering
        sub_tracks: List[Track] = []
        any_solo = any(t.solo for t in project.tracks)
        for tr in project.tracks:
            if not (tr.solo if any_solo else not tr.mute):
                continue
            sliced_notes = []
            for n in tr.notes:
                if n.start >= start_beat - 0.05 and n.start < end_beat - 0.01:
                    cn = n.clone()
                    cn.start = max(0.0, cn.start - start_beat)
                    cn.duration = min(cn.duration, max(0.1, span_beats - cn.start))
                    sliced_notes.append(cn)
            if sliced_notes:
                sub_tracks.append(
                    Track(
                        name=tr.name,
                        instrument=tr.instrument,
                        role=tr.role,
                        color=tr.color,
                        notes=sliced_notes,
                        volume_db=tr.volume_db,
                        pan=tr.pan,
                        reverb_send=tr.reverb_send,
                        delay_send=tr.delay_send,
                        sustain_pedal=tr.sustain_pedal,
                        eq=tr.eq,
                    )
                )

        sub_proj = Project(
            title=project.title,
            style=project.style,
            bpm=project.bpm,
            time_sig_num=project.time_sig_num,
            time_sig_den=project.time_sig_den,
            root_note=project.root_note,
            scale_name=project.scale_name,
            tracks=sub_tracks,
            sections=[],
            master=project.master,
        )
        time_map = RubatoTimeMap(
            bpm=project.bpm,
            total_beats=span_beats,
            rubato_amount=getattr(project.master, "rubato_amount", 0.45) * 0.5,
            sections=[],
            beats_per_bar=project.beats_per_bar,
        )
        tail_sec = 2.2
        total_sec = time_map.beat_to_sec(span_beats) + tail_sec
        total_samples = max(sr, int(total_sec * sr))

        mix_dry = np.zeros((total_samples, 2), dtype=np.float32)
        reverb_bus = np.zeros((total_samples, 2), dtype=np.float32)
        delay_bus = np.zeros((total_samples, 2), dtype=np.float32)

        for tr in sub_tracks:
            dry = self.render_track_dry(tr, sub_proj, time_map, sr, total_samples)
            eqed = apply_3band_eq(dry, tr.eq, sr)
            staged = apply_pan_and_gain(eqed, tr.volume_db, tr.pan)
            staged = self._apply_stage_depth(staged, tr.reverb_send, sr)
            mix_dry += staged
            if tr.reverb_send > 0.01:
                reverb_bus += staged * float(tr.reverb_send)
            if tr.delay_send > 0.01:
                delay_bus += staged * float(tr.delay_send)

        wet_rev = apply_concert_hall_reverb(
            reverb_bus, sr, project.master.reverb_room_size, project.master.reverb_damping
        )
        wet_dly = apply_ping_pong_delay(
            delay_bus, sr, project.bpm, project.master.delay_beats, project.master.delay_feedback
        )
        combined = mix_dry + wet_rev * float(project.master.reverb_wet) + wet_dly * 0.42
        mastered, _ = apply_mastering_chain(combined, sr, project.master)
        return mastered, time_map

    @staticmethod
    def write_wav(
        filepath: str | Path,
        stereo: np.ndarray,
        sr: int = 44100,
        bit_depth: int = 24,
    ) -> None:
        """Write release-ready uncompressed PCM WAV (16-bit TPDF dithered or 24-bit)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        clipped = np.clip(stereo, -1.0, 1.0)

        if bit_depth == 16:
            rng = np.random.default_rng(42)
            dither = (rng.random(clipped.shape) - rng.random(clipped.shape)) / 32768.0
            pcm16 = np.round(np.clip(clipped + dither, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
        else:
            pcm32 = np.round(clipped * 8388607.0).astype("<i4")
            raw_bytes = pcm32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(3)
                wf.setframerate(sr)
                wf.writeframes(raw_bytes)

    # ---------- Real-time Audio Playback & Audition (sounddevice) ----------

    def audition_note(self, instrument_id: str, pitch: int, velocity: int = 92) -> None:
        """Instantly play a single note for Piano Roll click, PC keyboard, or live MIDI monitoring."""
        dur = 1.05 if instrument_id in ("strings_ensemble", "ethereal_pad", "pipe_organ", "solo_violin", "erhu") else 0.72
        sig = self.synthesize_note(instrument_id, pitch, dur, velocity, sr=44100)
        sig = np.clip(sig * 0.85, -0.95, 0.95).astype(np.float32)
        self._push_audition_buffer(sig)

    def audition_chord(self, instrument_id: str, pitches: List[int], velocity: int = 84) -> None:
        """Gently roll a chord (18ms arpeggio stagger) for instant Chord Editor auditioning."""
        if not pitches:
            return
        sr = 44100
        stagger = int(0.018 * sr)
        rendered = [self.synthesize_note(instrument_id, p, 1.35, velocity, sr=sr) for p in sorted(pitches)[:6]]
        total_n = max(i * stagger + buf.shape[0] for i, buf in enumerate(rendered))
        mix = np.zeros((total_n, 2), dtype=np.float32)
        scale = 0.78 / max(1.0, math.sqrt(len(rendered)))
        for i, buf in enumerate(rendered):
            st = i * stagger
            mix[st : st + buf.shape[0]] += buf * scale
        self._push_audition_buffer(np.clip(mix, -0.95, 0.95).astype(np.float32))

    def play_metronome_click(self, accent: bool = False) -> None:
        """Play a crisp studio woodblock metronome click for live MIDI recording."""
        sr = 44100
        n = int(0.055 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        f0 = 1320.0 if accent else 880.0
        env = np.exp(-t / 0.0085) * (1.0 - np.exp(-t / 0.0008))
        mono = (0.75 * np.sin(2.0 * np.pi * f0 * t) + 0.25 * np.sin(2.0 * np.pi * f0 * 1.92 * t)) * env
        gain = 0.42 if accent else 0.26
        stereo = np.stack([mono * gain, mono * gain], axis=-1).astype(np.float32)
        self._push_audition_buffer(stereo)

    def _push_audition_buffer(self, sig: np.ndarray) -> None:
        try:
            import sounddevice as sd
        except Exception:
            return

        with self._lock:
            self._audition_voices.append((sig, 0))
            if len(self._audition_voices) > 18:
                self._audition_voices = self._audition_voices[-18:]

        if self._audition_stream is None:
            def _cb(outdata, frames, time_info, status):
                outdata.fill(0.0)
                with self._lock:
                    next_voices = []
                    for buf, pos in self._audition_voices:
                        rem = buf.shape[0] - pos
                        if rem <= 0:
                            continue
                        take = min(frames, rem)
                        outdata[:take] += buf[pos : pos + take]
                        if pos + take < buf.shape[0]:
                            next_voices.append((buf, pos + take))
                    self._audition_voices = next_voices
                np.clip(outdata, -0.98, 0.98, out=outdata)

            try:
                self._audition_stream = sd.OutputStream(
                    samplerate=44100, channels=2, dtype="float32", blocksize=512, callback=_cb
                )
                self._audition_stream.start()
            except Exception:
                self._audition_stream = None

    def start_playback(
        self,
        stereo: np.ndarray,
        sr: int,
        bpm: float,
        start_beat: float = 0.0,
        loop: bool = False,
        time_map: Optional[RubatoTimeMap] = None,
    ) -> bool:
        """Start streaming rendered stereo mix via sounddevice."""
        self.stop_playback()
        try:
            import sounddevice as sd
        except Exception:
            return False

        self._play_buffer = stereo.astype(np.float32, copy=False)
        self._play_sr = sr
        self._play_bpm = max(20.0, bpm)
        self._play_time_map = time_map
        self._loop = loop
        if time_map is not None:
            start_sec = time_map.beat_to_sec(max(0.0, start_beat))
        else:
            start_sec = max(0.0, start_beat * 60.0 / self._play_bpm)
        self._play_pos = min(max(0, int(start_sec * sr)), max(0, stereo.shape[0] - 1))
        self._is_playing = True

        def _callback(outdata, frames, time_info, status):
            if not self._is_playing or self._play_buffer is None:
                outdata.fill(0.0)
                return
            buf = self._play_buffer
            total = buf.shape[0]
            pos = self._play_pos
            if pos >= total:
                if self._loop and total > 0:
                    pos = 0
                else:
                    outdata.fill(0.0)
                    self._is_playing = False
                    return
            end = min(total, pos + frames)
            take = end - pos
            outdata[:take] = buf[pos:end]
            if take < frames:
                if self._loop and total > 0:
                    rem = frames - take
                    wrap = min(total, rem)
                    outdata[take : take + wrap] = buf[:wrap]
                    if take + wrap < frames:
                        outdata[take + wrap :].fill(0.0)
                    self._play_pos = wrap
                else:
                    outdata[take:].fill(0.0)
                    self._play_pos = total
                    self._is_playing = False
            else:
                self._play_pos = end

        try:
            self._stream = sd.OutputStream(
                samplerate=sr, channels=2, dtype="float32", blocksize=1024, callback=_callback
            )
            self._stream.start()
            return True
        except Exception:
            self._is_playing = False
            self._stream = None
            return False

    def stop_playback(self) -> None:
        self._is_playing = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def is_playing(self) -> bool:
        return self._is_playing

    def current_beat(self) -> float:
        if self._play_sr <= 0:
            return 0.0
        sec = self._play_pos / float(self._play_sr)
        if self._play_time_map is not None:
            return self._play_time_map.sec_to_beat(sec)
        return sec * self._play_bpm / 60.0

    def shutdown(self) -> None:
        self.stop_playback()
        if self._audition_stream is not None:
            try:
                self._audition_stream.stop()
                self._audition_stream.close()
            except Exception:
                pass
            self._audition_stream = None
