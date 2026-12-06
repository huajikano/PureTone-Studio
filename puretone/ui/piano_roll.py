"""Interactive Piano Roll + Velocity Editor with Scale-Lock, Chord/Section Ruler & Ghost Notes."""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..models import Note, Project, Track
from ..theory import humanize_notes, is_in_scale, midi_to_name, snap_to_scale

BLACK_KEYS = {1, 3, 6, 8, 10}


class PianoRollCanvas(QWidget):
    """Custom painted Piano Roll + Ruler + Keyboard + Velocity Lane."""

    notes_changed = Signal()
    audition_requested = Signal(int, int)  # pitch, velocity
    playhead_seek = Signal(float)          # beat

    MIN_PITCH = 33   # A1
    MAX_PITCH = 96   # C7
    KEY_WIDTH = 66
    RULER_HEIGHT = 48
    VEL_HEIGHT = 76

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.project: Optional[Project] = None
        self.track_index: int = 0

        self.pixels_per_beat: float = 54.0
        self.row_height: float = 16.0
        self.snap_beats: float = 0.5
        self.scale_lock: bool = True
        self.show_ghost_notes: bool = True

        self.playhead_beat: float = 0.0
        self.selected_ids: Set[str] = set()
        self._undo_stack: List[List[Note]] = []

        # Interaction state
        self._mode: Optional[str] = None  # "move" | "resize" | "velocity" | "seek"
        self._active_note: Optional[Note] = None
        self._drag_origin_beat: float = 0.0
        self._drag_origin_pitch: int = 60
        self._drag_orig_notes: List[Tuple[Note, float, int, float]] = []
        self._last_audition_pitch: int = -1

        self._update_canvas_size()

    def set_project(self, project: Project, track_index: int = 0) -> None:
        self.project = project
        self.track_index = max(0, min(track_index, max(0, len(project.tracks) - 1)))
        self.selected_ids.clear()
        self._undo_stack.clear()
        self._update_canvas_size()
        self.update()

    def set_active_track(self, track_index: int) -> None:
        if self.project is None:
            return
        self.track_index = max(0, min(track_index, max(0, len(self.project.tracks) - 1)))
        self.selected_ids.clear()
        self._undo_stack.clear()
        self.update()

    def active_track(self) -> Optional[Track]:
        if self.project is None or not self.project.tracks:
            return None
        if 0 <= self.track_index < len(self.project.tracks):
            return self.project.tracks[self.track_index]
        return self.project.tracks[0]

    def set_playhead(self, beat: float) -> None:
        self.playhead_beat = max(0.0, beat)
        self.update()

    def _num_rows(self) -> int:
        return self.MAX_PITCH - self.MIN_PITCH + 1

    def _grid_height(self) -> float:
        return self._num_rows() * self.row_height

    def _total_beats_view(self) -> float:
        base = self.project.total_beats() if self.project else 32.0
        return max(32.0, base + 8.0)

    def _update_canvas_size(self) -> None:
        w = int(self.KEY_WIDTH + self._total_beats_view() * self.pixels_per_beat + 40)
        h = int(self.RULER_HEIGHT + self._grid_height() + self.VEL_HEIGHT + 8)
        self.setMinimumSize(w, h)
        self.resize(w, h)

    def _beat_to_x(self, beat: float) -> float:
        return self.KEY_WIDTH + beat * self.pixels_per_beat

    def _x_to_beat(self, x: float) -> float:
        return max(0.0, (x - self.KEY_WIDTH) / self.pixels_per_beat)

    def _pitch_to_y(self, pitch: int) -> float:
        return self.RULER_HEIGHT + (self.MAX_PITCH - pitch) * self.row_height

    def _y_to_pitch(self, y: float) -> int:
        row = int((y - self.RULER_HEIGHT) // self.row_height)
        return max(self.MIN_PITCH, min(self.MAX_PITCH, self.MAX_PITCH - row))

    def _snap(self, beat: float) -> float:
        if self.snap_beats <= 0:
            return round(beat, 4)
        return round(beat / self.snap_beats) * self.snap_beats

    def _push_undo(self) -> None:
        tr = self.active_track()
        if tr is None:
            return
        self._undo_stack.append([Note(n.pitch, n.start, n.duration, n.velocity, n.id) for n in tr.notes])
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)

    def undo(self) -> None:
        tr = self.active_track()
        if tr is None or not self._undo_stack:
            return
        tr.notes = self._undo_stack.pop()
        self.selected_ids.clear()
        self.notes_changed.emit()
        self.update()

    def quantize_selected_or_all(self) -> None:
        tr = self.active_track()
        if tr is None or self.snap_beats <= 0:
            return
        self._push_undo()
        targets = [n for n in tr.notes if (not self.selected_ids or n.id in self.selected_ids)]
        for n in targets:
            n.start = max(0.0, self._snap(n.start))
            n.duration = max(self.snap_beats, self._snap(n.duration))
        self.notes_changed.emit()
        self.update()

    def humanize_selected_or_all(self) -> None:
        tr = self.active_track()
        if tr is None:
            return
        self._push_undo()
        if self.selected_ids:
            sel = [n for n in tr.notes if n.id in self.selected_ids]
            others = [n for n in tr.notes if n.id not in self.selected_ids]
            tr.notes = others + humanize_notes(sel, timing_jitter_beats=0.02, velocity_jitter=8)
        else:
            tr.notes = humanize_notes(tr.notes, timing_jitter_beats=0.02, velocity_jitter=8)
        self.notes_changed.emit()
        self.update()

    def transpose_selected_or_all(self, semitones: int) -> None:
        tr = self.active_track()
        if tr is None:
            return
        self._push_undo()
        targets = [n for n in tr.notes if (not self.selected_ids or n.id in self.selected_ids)]
        for n in targets:
            n.pitch = max(21, min(108, n.pitch + semitones))
        self.notes_changed.emit()
        self.update()

    def _hit_test_note(self, pos: QPointF) -> Tuple[Optional[Note], bool]:
        """Return (note, is_right_edge_resize)."""
        tr = self.active_track()
        if tr is None:
            return None, False
        for n in reversed(tr.notes):
            x0 = self._beat_to_x(n.start)
            x1 = self._beat_to_x(n.end)
            y0 = self._pitch_to_y(n.pitch)
            y1 = y0 + self.row_height
            if x0 - 2 <= pos.x() <= x1 + 3 and y0 <= pos.y() <= y1:
                is_edge = (x1 - pos.x()) <= min(10.0, max(5.0, (x1 - x0) * 0.28))
                return n, is_edge
        return None, False

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        rect = self.rect()
        p.fillRect(rect, QColor("#0F131C"))

        grid_top = self.RULER_HEIGHT
        grid_bot = grid_top + self._grid_height()
        vel_top = grid_bot
        vel_bot = vel_top + self.VEL_HEIGHT

        proj = self.project
        root_note = proj.root_note if proj else 0
        scale_name = proj.scale_name if proj else "major"
        total_beats = self._total_beats_view()
        bpb = proj.beats_per_bar if proj else 4.0
        total_bars = int(total_beats // bpb) + 1

        # 1. Pitch Rows + Piano Keyboard
        font_small = QFont("Segoe UI", 8)
        p.setFont(font_small)

        for pitch in range(self.MIN_PITCH, self.MAX_PITCH + 1):
            y = self._pitch_to_y(pitch)
            is_black = (pitch % 12) in BLACK_KEYS
            in_sc = is_in_scale(pitch, root_note, scale_name)

            # Row background with scale-lock highlighting
            if self.scale_lock and in_sc:
                row_col = QColor("#182130") if not is_black else QColor("#151C28")
            else:
                row_col = QColor("#121721") if not is_black else QColor("#0C1018")
            if pitch % 12 == root_note:
                row_col = QColor("#1E2C42")  # Highlight tonic row subtly!

            p.fillRect(QRectF(self.KEY_WIDTH, y, rect.width() - self.KEY_WIDTH, self.row_height), row_col)

            # Horizontal row divider
            p.setPen(QPen(QColor("#202838") if pitch % 12 == 0 else QColor("#171D29"), 1))
            p.drawLine(int(self.KEY_WIDTH), int(y), rect.width(), int(y))

            # Piano key
            key_rect = QRectF(0, y, self.KEY_WIDTH - 1, self.row_height)
            if is_black:
                p.fillRect(key_rect, QColor("#161B22"))
                p.setPen(QColor("#30363D"))
                p.drawRect(key_rect)
                if in_sc and self.scale_lock:
                    p.fillRect(QRectF(self.KEY_WIDTH - 6, y + 3, 4, self.row_height - 6), QColor("#388BFD"))
            else:
                p.fillRect(key_rect, QColor("#DCE3EC") if (not self.scale_lock or in_sc) else QColor("#AEB7C2"))
                p.setPen(QColor("#8B949E"))
                p.drawLine(0, int(y + self.row_height), self.KEY_WIDTH, int(y + self.row_height))
                if pitch % 12 == 0 or pitch % 12 == root_note:
                    p.setPen(QColor("#0D1117"))
                    p.drawText(QRectF(4, y, self.KEY_WIDTH - 10, self.row_height), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, midi_to_name(pitch))
                if in_sc and self.scale_lock:
                    dot_col = QColor("#1F6FEB") if pitch % 12 == root_note else QColor("#3FB950")
                    p.fillRect(QRectF(3, y + 4, 4, self.row_height - 8), dot_col)

        # 2. Vertical Beat & Bar Grid Lines
        step = max(0.25, self.snap_beats) if self.pixels_per_beat >= 36 else 1.0
        b = 0.0
        while b <= total_beats:
            x = self._beat_to_x(b)
            is_bar = abs(b % bpb) < 1e-4
            is_beat = abs(b % 1.0) < 1e-4
            if is_bar:
                pen = QPen(QColor("#303A4D"), 1.2)
            elif is_beat:
                pen = QPen(QColor("#202837"), 1.0)
            else:
                pen = QPen(QColor("#161C28"), 1.0)
            p.setPen(pen)
            p.drawLine(int(x), int(grid_top), int(x), int(vel_bot))
            b += step

        # 3. Ghost Notes from Other Tracks
        active_tr = self.active_track()
        if proj and self.show_ghost_notes:
            for idx, tr in enumerate(proj.tracks):
                if idx == self.track_index or tr.mute:
                    continue
                gc = QColor(tr.color)
                gc.setAlpha(46)
                for n in tr.notes:
                    if not (self.MIN_PITCH <= n.pitch <= self.MAX_PITCH):
                        continue
                    nx = self._beat_to_x(n.start)
                    nw = max(4.0, n.duration * self.pixels_per_beat)
                    ny = self._pitch_to_y(n.pitch) + 2
                    p.fillRect(QRectF(nx, ny, nw, self.row_height - 4), gc)

        # 4. Active Track Notes
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if active_tr is not None:
            base_col = QColor(active_tr.color)
            for n in active_tr.notes:
                if not (self.MIN_PITCH <= n.pitch <= self.MAX_PITCH):
                    continue
                nx = self._beat_to_x(n.start)
                nw = max(6.0, n.duration * self.pixels_per_beat - 1.0)
                ny = self._pitch_to_y(n.pitch) + 1.0
                nh = self.row_height - 2.0

                is_sel = n.id in self.selected_ids
                # Brightness scaled by velocity
                vel_f = 0.55 + 0.45 * (n.velocity / 127.0)
                col = QColor(
                    min(255, int(base_col.red() * vel_f)),
                    min(255, int(base_col.green() * vel_f)),
                    min(255, int(base_col.blue() * vel_f)),
                )
                if is_sel:
                    col = col.lighter(130)

                note_rect = QRectF(nx, ny, nw, nh)
                p.setBrush(QBrush(col))
                p.setPen(QPen(QColor("#FFFFFF") if is_sel else col.darker(150), 1.4 if is_sel else 1.0))
                p.drawRoundedRect(note_rect, 3.0, 3.0)

                if nw >= 28:
                    p.setPen(QColor("#0B0F17") if col.lightness() > 135 else QColor("#F0F6FC"))
                    p.drawText(
                        QRectF(nx + 4, ny, nw - 6, nh),
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                        midi_to_name(n.pitch),
                    )

        # 5. Velocity Editor Lane at Bottom
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.fillRect(QRectF(0, vel_top, rect.width(), self.VEL_HEIGHT + 8), QColor("#121722"))
        p.setPen(QPen(QColor("#30363D"), 1.2))
        p.drawLine(0, int(vel_top), rect.width(), int(vel_top))
        p.setPen(QColor("#8B949E"))
        p.drawText(QRectF(4, vel_top + 6, self.KEY_WIDTH - 8, 22), Qt.AlignmentFlag.AlignCenter, "力度 Vel")

        if active_tr is not None:
            vcol = QColor(active_tr.color)
            for n in active_tr.notes:
                nx = self._beat_to_x(n.start) + 2
                stem_h = (n.velocity / 127.0) * (self.VEL_HEIGHT - 12)
                y_top = vel_bot - stem_h - 4
                is_sel = n.id in self.selected_ids
                p.setPen(QPen(QColor("#FFFFFF") if is_sel else vcol, 3.0))
                p.drawLine(int(nx), int(vel_bot - 4), int(nx), int(y_top))
                p.fillRect(QRectF(nx - 3, y_top - 3, 6, 6), QColor("#FFFFFF") if is_sel else vcol.lighter(125))

        # 6. Top Ruler: Bar Numbers + Section Markers + Chord Symbols
        p.fillRect(QRectF(0, 0, rect.width(), self.RULER_HEIGHT), QColor("#161B22"))
        p.setPen(QColor("#30363D"))
        p.drawLine(0, self.RULER_HEIGHT, rect.width(), self.RULER_HEIGHT)
        p.drawLine(0, 24, rect.width(), 24)
        p.setPen(QColor("#8B949E"))
        p.drawText(QRectF(4, 2, self.KEY_WIDTH - 8, 20), Qt.AlignmentFlag.AlignCenter, "段落 / 小节")
        p.drawText(QRectF(4, 25, self.KEY_WIDTH - 8, 20), Qt.AlignmentFlag.AlignCenter, "和弦进行")

        # Draw section blocks & chords
        if proj and proj.sections:
            sec_palette = ["#1F6FEB", "#238636", "#8957E5", "#D29922", "#DA3633", "#388BFD"]
            for s_idx, sec in enumerate(proj.sections):
                sx0 = self._beat_to_x(sec.start_bar * bpb)
                sw = sec.bars * bpb * self.pixels_per_beat
                sc = QColor(sec_palette[s_idx % len(sec_palette)])
                sc.setAlpha(95)
                p.fillRect(QRectF(sx0, 2, sw - 2, 20), sc)
                p.setPen(QColor("#F0F6FC"))
                p.drawText(QRectF(sx0 + 6, 2, sw - 8, 20), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, sec.name)

                for c_idx, chord_sym in enumerate(sec.chords):
                    cx = self._beat_to_x((sec.start_bar + c_idx) * bpb)
                    cw = bpb * self.pixels_per_beat
                    p.setPen(QColor("#E3B341"))
                    p.drawText(QRectF(cx + 6, 25, cw - 8, 20), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, chord_sym)

        # Bar numbers
        p.setPen(QColor("#8B949E"))
        for bar in range(total_bars):
            bx = self._beat_to_x(bar * bpb)
            p.drawLine(int(bx), 24, int(bx), self.RULER_HEIGHT)
            if not (proj and proj.sections):
                p.drawText(QRectF(bx + 4, 2, 40, 20), Qt.AlignmentFlag.AlignVCenter, f"Bar {bar + 1}")

        # 7. Playhead Line
        px = self._beat_to_x(self.playhead_beat)
        p.setPen(QPen(QColor("#FF7B72"), 2.0))
        p.drawLine(int(px), 0, int(px), int(vel_bot))
        p.fillRect(QRectF(px - 5, 0, 10, 10), QColor("#FF7B72"))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        tr = self.active_track()
        grid_top = self.RULER_HEIGHT
        grid_bot = grid_top + self._grid_height()

        # Top ruler click -> seek playhead
        if pos.y() <= grid_top and pos.x() >= self.KEY_WIDTH:
            beat = self._snap(self._x_to_beat(pos.x()))
            self.playhead_beat = beat
            self._mode = "seek"
            self.playhead_seek.emit(beat)
            self.update()
            return

        # Left keyboard click -> audition pitch
        if pos.x() < self.KEY_WIDTH and grid_top < pos.y() < grid_bot:
            pitch = self._y_to_pitch(pos.y())
            self.audition_requested.emit(pitch, 96)
            return

        if tr is None:
            return

        # Velocity lane click/drag
        if pos.y() >= grid_bot and pos.x() >= self.KEY_WIDTH:
            self._push_undo()
            self._mode = "velocity"
            self._edit_velocity_at(pos)
            return

        # Main Piano Roll Grid
        hit_note, is_edge = self._hit_test_note(pos)
        if event.button() == Qt.MouseButton.RightButton:
            if hit_note is not None:
                self._push_undo()
                tr.notes = [n for n in tr.notes if n.id != hit_note.id]
                self.selected_ids.discard(hit_note.id)
                self.notes_changed.emit()
                self.update()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if hit_note is not None:
                self._push_undo()
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    if hit_note.id in self.selected_ids:
                        self.selected_ids.remove(hit_note.id)
                    else:
                        self.selected_ids.add(hit_note.id)
                elif hit_note.id not in self.selected_ids:
                    self.selected_ids = {hit_note.id}

                self._active_note = hit_note
                self._mode = "resize" if is_edge else "move"
                self._drag_origin_beat = self._x_to_beat(pos.x())
                self._drag_origin_pitch = self._y_to_pitch(pos.y())
                self._drag_orig_notes = [
                    (n, n.start, n.pitch, n.duration)
                    for n in tr.notes
                    if n.id in self.selected_ids
                ]
                self._last_audition_pitch = hit_note.pitch
                self.audition_requested.emit(hit_note.pitch, hit_note.velocity)
                self.update()
            else:
                # Create a new note
                self._push_undo()
                beat = self._snap(self._x_to_beat(pos.x()))
                pitch = self._y_to_pitch(pos.y())
                if self.scale_lock and self.project:
                    pitch = snap_to_scale(pitch, self.project.root_note, self.project.scale_name)
                dur = max(0.25, self.snap_beats)
                new_note = Note(pitch=pitch, start=beat, duration=dur, velocity=92)
                tr.notes.append(new_note)
                self.selected_ids = {new_note.id}
                self._active_note = new_note
                self._mode = "resize"
                self._drag_origin_beat = beat
                self._drag_orig_notes = [(new_note, new_note.start, new_note.pitch, new_note.duration)]
                self.audition_requested.emit(pitch, new_note.velocity)
                self._update_canvas_size()
                self.notes_changed.emit()
                self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._mode == "seek":
            beat = self._snap(self._x_to_beat(pos.x()))
            self.playhead_beat = beat
            self.playhead_seek.emit(beat)
            self.update()
            return

        if self._mode == "velocity":
            self._edit_velocity_at(pos)
            return

        if self._mode == "move" and self._drag_orig_notes:
            cur_beat = self._x_to_beat(pos.x())
            cur_pitch = self._y_to_pitch(pos.y())
            db = self._snap(cur_beat - self._drag_origin_beat)
            dp = cur_pitch - self._drag_origin_pitch
            for n, orig_start, orig_pitch, _ in self._drag_orig_notes:
                n.start = max(0.0, round(orig_start + db, 4))
                new_p = max(self.MIN_PITCH, min(self.MAX_PITCH, orig_pitch + dp))
                if self.scale_lock and self.project and len(self._drag_orig_notes) == 1:
                    new_p = snap_to_scale(new_p, self.project.root_note, self.project.scale_name)
                n.pitch = new_p
            if self._active_note and self._active_note.pitch != self._last_audition_pitch:
                self._last_audition_pitch = self._active_note.pitch
                self.audition_requested.emit(self._active_note.pitch, self._active_note.velocity)
            self.update()
            return

        if self._mode == "resize" and self._active_note is not None:
            cur_beat = self._snap(self._x_to_beat(pos.x()))
            min_d = max(0.125, self.snap_beats * 0.5)
            new_dur = max(min_d, cur_beat - self._active_note.start)
            self._active_note.duration = round(new_dur, 4)
            self.update()
            return

        # Hover cursor feedback
        hit_note, is_edge = self._hit_test_note(pos)
        if hit_note is not None and is_edge:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif hit_note is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._mode in ("move", "resize", "velocity"):
            self._update_canvas_size()
            self.notes_changed.emit()
        self._mode = None
        self._active_note = None
        self._drag_orig_notes = []
        self.update()

    def _edit_velocity_at(self, pos: QPointF) -> None:
        tr = self.active_track()
        if tr is None:
            return
        vel_top = self.RULER_HEIGHT + self._grid_height()
        vel_bot = vel_top + self.VEL_HEIGHT
        ratio = 1.0 - (pos.y() - vel_top) / max(1.0, self.VEL_HEIGHT - 8)
        new_vel = max(16, min(127, int(ratio * 127)))
        click_beat = self._x_to_beat(pos.x())
        tol = max(0.25, 16.0 / self.pixels_per_beat)
        changed = False
        for n in tr.notes:
            if abs(n.start - click_beat) <= tol:
                if not self.selected_ids or n.id in self.selected_ids:
                    n.velocity = new_vel
                    changed = True
        if changed:
            self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        tr = self.active_track()
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and tr and self.selected_ids:
            self._push_undo()
            tr.notes = [n for n in tr.notes if n.id not in self.selected_ids]
            self.selected_ids.clear()
            self.notes_changed.emit()
            self.update()
            return
        if event.matches(event.StandardKey.Undo) if hasattr(event, "StandardKey") else (
            event.key() == Qt.Key.Key_Z and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            self.undo()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            factor = 1.15 if delta > 0 else 0.87
            self.pixels_per_beat = max(24.0, min(160.0, self.pixels_per_beat * factor))
            self._update_canvas_size()
            self.update()
            event.accept()
            return
        super().wheelEvent(event)


class PianoRollWidget(QWidget):
    """Complete Piano Roll panel with toolbar + scrollable canvas."""

    notes_changed = Signal()
    audition_requested = Signal(int, int)
    playhead_seek = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Toolbar
        tb = QHBoxLayout()
        tb.setContentsMargins(8, 6, 8, 2)
        tb.setSpacing(8)

        self.track_title_lbl = QLabel("当前音轨：未选择")
        self.track_title_lbl.setStyleSheet("font-weight: bold; color: #79C0FF;")
        tb.addWidget(self.track_title_lbl)

        tb.addStretch(1)

        tb.addWidget(QLabel("网格吸附:"))
        self.snap_combo = QComboBox()
        self.snap_combo.addItem("1/2 拍 (八分)", 0.5)
        self.snap_combo.addItem("1/4 拍 (十六分)", 0.25)
        self.snap_combo.addItem("1 拍 (四分)", 1.0)
        self.snap_combo.addItem("自由不吸附", 0.0)
        self.snap_combo.currentIndexChanged.connect(self._on_snap_changed)
        tb.addWidget(self.snap_combo)

        self.scale_lock_cb = QCheckBox("调内音高亮/锁音")
        self.scale_lock_cb.setChecked(True)
        self.scale_lock_cb.toggled.connect(self._on_scale_lock)
        tb.addWidget(self.scale_lock_cb)

        self.ghost_cb = QCheckBox("显示其他轨参考影")
        self.ghost_cb.setChecked(True)
        self.ghost_cb.toggled.connect(self._on_ghost_toggle)
        tb.addWidget(self.ghost_cb)

        btn_quant = QPushButton("量化对齐")
        btn_quant.setToolTip("将选中（或全部）音符吸附到当前网格")
        btn_quant.clicked.connect(lambda: self.canvas.quantize_selected_or_all())
        tb.addWidget(btn_quant)

        btn_hum = QPushButton("人性化演奏")
        btn_hum.setToolTip("加入微小时差与力度起伏，消除机械感")
        btn_hum.clicked.connect(lambda: self.canvas.humanize_selected_or_all())
        tb.addWidget(btn_hum)

        btn_oct_up = QPushButton("+8va")
        btn_oct_up.setToolTip("升高一个八度")
        btn_oct_up.clicked.connect(lambda: self.canvas.transpose_selected_or_all(12))
        tb.addWidget(btn_oct_up)

        btn_oct_dn = QPushButton("-8va")
        btn_oct_dn.setToolTip("降低一个八度")
        btn_oct_dn.clicked.connect(lambda: self.canvas.transpose_selected_or_all(-12))
        tb.addWidget(btn_oct_dn)

        btn_undo = QPushButton("撤销")
        btn_undo.clicked.connect(lambda: self.canvas.undo())
        tb.addWidget(btn_undo)

        layout.addLayout(tb)

        # Hint bar
        hint = QLabel("操作提示：左键空白处画音符 | 拖动音符移动 | 拖动右边缘改时值 | 右键删音符 | 底部竖条拖动改力度 | Ctrl+滚轮缩放 | 电脑键盘 Z-M / Q-P 可实时试弹")
        hint.setStyleSheet("color: #8B949E; font-size: 11px; padding: 0 8px;")
        layout.addWidget(hint)

        # Scroll area
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.canvas = PianoRollCanvas()
        self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll, 1)

        self.canvas.notes_changed.connect(self.notes_changed.emit)
        self.canvas.audition_requested.connect(self.audition_requested.emit)
        self.canvas.playhead_seek.connect(self.playhead_seek.emit)

    def _on_snap_changed(self) -> None:
        self.canvas.snap_beats = float(self.snap_combo.currentData())
        self.canvas.update()

    def _on_scale_lock(self, checked: bool) -> None:
        self.canvas.scale_lock = checked
        self.canvas.update()

    def _on_ghost_toggle(self, checked: bool) -> None:
        self.canvas.show_ghost_notes = checked
        self.canvas.update()

    def set_project(self, project: Project, track_index: int = 0) -> None:
        self.canvas.set_project(project, track_index)
        self._refresh_title()
        # Scroll vertically to middle C (C4 = 60)
        y_c4 = int(self.canvas._pitch_to_y(66))
        self.scroll.verticalScrollBar().setValue(max(0, y_c4 - 140))

    def scroll_to_beat(self, beat: float) -> None:
        x = int(self.canvas._beat_to_x(max(0.0, beat))) - self.canvas.KEY_WIDTH - 24
        self.scroll.horizontalScrollBar().setValue(max(0, x))
        self.canvas.set_playhead(beat)

    def set_active_track(self, track_index: int) -> None:
        self.canvas.set_active_track(track_index)
        self._refresh_title()

    def _refresh_title(self) -> None:
        tr = self.canvas.active_track()
        if tr:
            self.track_title_lbl.setText(f"当前编辑音轨：{tr.name}  ({len(tr.notes)} 个音符)")
        else:
            self.track_title_lbl.setText("当前音轨：无")
