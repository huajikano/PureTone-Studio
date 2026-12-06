"""Multi-track sidebar panel with instrument picker (Built-in + SF2), Mute/Solo, Volume & Pan."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..dsp.instruments import BUILTIN_INSTRUMENTS
from ..models import Project, Track

PALETTE = ["#58A6FF", "#A371F7", "#3FB950", "#E3B341", "#F78166", "#79C0FF", "#F0883E", "#56D364"]


class TrackCard(QFrame):
    """Single clickable track strip."""

    selected = Signal(int)
    changed = Signal()
    rename_requested = Signal(int)

    def __init__(
        self,
        index: int,
        track: Track,
        instrument_choices: List[Tuple[str, str]],
        is_selected: bool,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.index = index
        self.track = track
        self.setObjectName("PanelCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        border = "#58A6FF" if is_selected else "#283141"
        bg = "#1D2638" if is_selected else "#161B22"
        self.setStyleSheet(
            f"QFrame#PanelCard {{ background-color: {bg}; border: 1.5px solid {border}; "
            f"border-left: 5px solid {track.color}; border-radius: 7px; }}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(9, 7, 9, 7)
        root.setSpacing(6)

        # Row 1: Name + Mute / Solo
        r1 = QHBoxLayout()
        r1.setSpacing(5)
        self.name_lbl = QLabel(track.name)
        self.name_lbl.setStyleSheet("font-weight: bold; color: #F0F6FC; background: transparent; border: none;")
        r1.addWidget(self.name_lbl, 1)

        cnt_lbl = QLabel(f"{len(track.notes)} 音符")
        cnt_lbl.setStyleSheet("color: #8B949E; font-size: 11px; background: transparent; border: none;")
        r1.addWidget(cnt_lbl)

        self.btn_m = QPushButton("M")
        self.btn_m.setObjectName("MuteBtn")
        self.btn_m.setCheckable(True)
        self.btn_m.setChecked(track.mute)
        self.btn_m.setFixedSize(26, 24)
        self.btn_m.setToolTip("静音 (Mute)")
        self.btn_m.toggled.connect(self._on_mute)
        r1.addWidget(self.btn_m)

        self.btn_s = QPushButton("S")
        self.btn_s.setObjectName("SoloBtn")
        self.btn_s.setCheckable(True)
        self.btn_s.setChecked(track.solo)
        self.btn_s.setFixedSize(26, 24)
        self.btn_s.setToolTip("独奏 (Solo)")
        self.btn_s.toggled.connect(self._on_solo)
        r1.addWidget(self.btn_s)

        self.btn_ped = QPushButton("延")
        self.btn_ped.setCheckable(True)
        self.btn_ped.setChecked(track.sustain_pedal)
        self.btn_ped.setFixedSize(26, 24)
        self.btn_ped.setToolTip("小节同步延音踏板 (Sustain Pedal · 钢琴/古筝推荐开启)")
        self.btn_ped.toggled.connect(self._on_pedal)
        r1.addWidget(self.btn_ped)
        root.addLayout(r1)

        # Row 2: Instrument Selector
        self.inst_combo = QComboBox()
        current_idx = 0
        for i, (inst_id, label) in enumerate(instrument_choices):
            self.inst_combo.addItem(label, inst_id)
            if inst_id == track.instrument:
                current_idx = i
        self.inst_combo.setCurrentIndex(current_idx)
        self.inst_combo.currentIndexChanged.connect(self._on_inst)
        root.addWidget(self.inst_combo)

        # Row 3: Quick Volume & Pan
        r3 = QHBoxLayout()
        r3.setSpacing(6)
        v_lbl = QLabel("音量")
        v_lbl.setStyleSheet("color: #8B949E; font-size: 11px; background: transparent; border: none;")
        r3.addWidget(v_lbl)
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(-24, 6)
        self.vol_slider.setValue(int(round(track.volume_db)))
        self.vol_slider.valueChanged.connect(self._on_vol)
        r3.addWidget(self.vol_slider, 1)

        self.vol_val = QLabel(f"{track.volume_db:+.0f}dB")
        self.vol_val.setFixedWidth(38)
        self.vol_val.setStyleSheet("color: #8B949E; font-size: 11px; background: transparent; border: none;")
        r3.addWidget(self.vol_val)
        root.addLayout(r3)

    def mousePressEvent(self, event) -> None:
        self.selected.emit(self.index)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.rename_requested.emit(self.index)
        super().mouseDoubleClickEvent(event)

    def _on_mute(self, checked: bool) -> None:
        self.track.mute = checked
        self.changed.emit()

    def _on_solo(self, checked: bool) -> None:
        self.track.solo = checked
        self.changed.emit()

    def _on_pedal(self, checked: bool) -> None:
        self.track.sustain_pedal = checked
        self.changed.emit()

    def _on_inst(self) -> None:
        self.track.instrument = str(self.inst_combo.currentData())
        self.changed.emit()

    def _on_vol(self, val: int) -> None:
        self.track.volume_db = float(val)
        self.vol_val.setText(f"{val:+d}dB")
        self.changed.emit()


class TrackPanel(QWidget):
    """Left track management panel."""

    track_selected = Signal(int)
    project_modified = Signal()
    import_sf2_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(265)
        self.setMaximumWidth(340)

        self.project: Optional[Project] = None
        self.selected_index: int = 0
        self.sf2_entries: List[Tuple[str, str]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        title = QLabel("多轨配器列表")
        title.setStyleSheet("font-size: 14px; font-weight: bold; color: #E6EDF3;")
        hdr.addWidget(title)
        hdr.addStretch(1)
        btn_sf2 = QPushButton("+ SF2音色")
        btn_sf2.setToolTip("导入外部 .sf2 SoundFont 真实乐器采样库")
        btn_sf2.clicked.connect(self.import_sf2_requested.emit)
        hdr.addWidget(btn_sf2)
        layout.addLayout(hdr)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.list_container = QWidget()
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 4, 0)
        self.list_layout.setSpacing(7)
        self.list_layout.addStretch(1)
        self.scroll.setWidget(self.list_container)
        layout.addWidget(self.scroll, 1)

        # Bottom Track Actions
        btns = QHBoxLayout()
        btns.setSpacing(6)
        btn_add = QPushButton("+ 新建音轨")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._add_track)
        btns.addWidget(btn_add)

        btn_dup = QPushButton("复制")
        btn_dup.clicked.connect(self._duplicate_track)
        btns.addWidget(btn_dup)

        btn_del = QPushButton("删除")
        btn_del.setObjectName("DangerBtn")
        btn_del.clicked.connect(self._delete_track)
        btns.addWidget(btn_del)
        layout.addLayout(btns)

    def _instrument_choices(self) -> List[Tuple[str, str]]:
        choices = [(k, f"{name} · {cat}") for k, (name, cat) in BUILTIN_INSTRUMENTS.items()]
        choices.extend(self.sf2_entries)
        return choices

    def set_sf2_entries(self, entries: List[Tuple[str, str]]) -> None:
        self.sf2_entries = entries
        self.refresh()

    def set_project(self, project: Project, selected_index: int = 0) -> None:
        self.project = project
        self.selected_index = max(0, min(selected_index, max(0, len(project.tracks) - 1)))
        self.refresh()

    def refresh(self) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if self.project is None:
            return

        choices = self._instrument_choices()
        for idx, tr in enumerate(self.project.tracks):
            card = TrackCard(idx, tr, choices, idx == self.selected_index)
            card.selected.connect(self._on_select)
            card.changed.connect(self.project_modified.emit)
            card.rename_requested.connect(self._rename_track)
            self.list_layout.addWidget(card)
        self.list_layout.addStretch(1)

    def _on_select(self, idx: int) -> None:
        self.selected_index = idx
        self.refresh()
        self.track_selected.emit(idx)

    def _rename_track(self, idx: int) -> None:
        if self.project is None or not (0 <= idx < len(self.project.tracks)):
            return
        tr = self.project.tracks[idx]
        text, ok = QInputDialog.getText(self, "重命名音轨", "输入新的音轨名称：", text=tr.name)
        if ok and text.strip():
            tr.name = text.strip()
            self.refresh()
            self.project_modified.emit()

    def _add_track(self) -> None:
        if self.project is None:
            return
        n = len(self.project.tracks) + 1
        tr = Track(
            name=f"新音轨 {n}",
            instrument="concert_piano",
            color=PALETTE[(n - 1) % len(PALETTE)],
            volume_db=-3.0,
            reverb_send=0.32,
        )
        self.project.tracks.append(tr)
        self.selected_index = len(self.project.tracks) - 1
        self.refresh()
        self.track_selected.emit(self.selected_index)
        self.project_modified.emit()

    def _duplicate_track(self) -> None:
        if self.project is None or not self.project.tracks:
            return
        src = self.project.tracks[self.selected_index]
        dup = Track(
            name=f"{src.name} (副本)",
            instrument=src.instrument,
            role=src.role,
            color=PALETTE[len(self.project.tracks) % len(PALETTE)],
            notes=[n.clone() for n in src.notes],
            volume_db=src.volume_db,
            pan=src.pan,
            reverb_send=src.reverb_send,
            delay_send=src.delay_send,
        )
        self.project.tracks.append(dup)
        self.selected_index = len(self.project.tracks) - 1
        self.refresh()
        self.track_selected.emit(self.selected_index)
        self.project_modified.emit()

    def _delete_track(self) -> None:
        if self.project is None or len(self.project.tracks) <= 1:
            return
        self.project.tracks.pop(self.selected_index)
        self.selected_index = max(0, self.selected_index - 1)
        self.refresh()
        self.track_selected.emit(self.selected_index)
        self.project_modified.emit()
