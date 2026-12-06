"""Visual Chord Progression Editor (可视化和弦进行编辑器) with instant chord audition & auto-arrangement."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..models import Project
from ..theory import (
    PROGRESSIONS,
    chord_audition_pitches,
    get_chord_palette,
    harmonize_melody_auto,
    rearrange_accompaniment_from_sections,
)


class ChordEditorPanel(QWidget):
    """Click any bar's chord chip -> pick from smart palette -> hear instantly -> re-arrange full accompaniment!"""

    chords_applied = Signal()              # Emitted after accompaniment/chords updated
    chord_audition = Signal(list)          # List[int] MIDI pitches to audition
    section_preview_requested = Signal(int)  # section index for 1-second preview

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.project: Optional[Project] = None
        self.selected_sec: int = 0
        self.selected_bar: int = 0  # index within selected_sec
        self._chip_buttons: List[Tuple[int, int, QPushButton]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ---------- Top Action Bar ----------
        top = QHBoxLayout()
        top.setSpacing(8)

        btn_auto_harm = QPushButton("✨ 根据主旋律智能配和弦与伴奏")
        btn_auto_harm.setObjectName("AccentBtn")
        btn_auto_harm.setToolTip("分析你弹奏/录制的或编辑好的主旋律，自动反推最贴合的大师和弦并生成全套伴奏！")
        btn_auto_harm.clicked.connect(self._on_auto_harmonize)
        top.addWidget(btn_auto_harm)

        btn_apply = QPushButton("🎹 按当前和弦重铺全曲伴奏（保留主旋律）")
        btn_apply.setObjectName("PrimaryBtn")
        btn_apply.setToolTip("保留你的主旋律音符不动，让钢琴伴奏/弦乐/大提琴/古筝/管风琴全部按下方和弦重新编配！")
        btn_apply.clicked.connect(self._on_rearrange)
        top.addWidget(btn_apply)

        btn_copy4 = QPushButton("🔁 复制本段前4小节循环")
        btn_copy4.setToolTip("把当前选中段落的前 4 小节和弦循环铺满整个段落")
        btn_copy4.clicked.connect(self._on_copy_first_4)
        top.addWidget(btn_copy4)

        top.addStretch(1)

        top.addWidget(QLabel("套用和弦进行到本段:"))
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(220)
        top.addWidget(self.preset_combo)

        btn_apply_preset = QPushButton("套用")
        btn_apply_preset.clicked.connect(self._on_apply_preset_to_section)
        top.addWidget(btn_apply_preset)
        root.addLayout(top)

        # ---------- Middle: Scrollable Section & Bar Chord Chips ----------
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.sec_container = QWidget()
        self.sec_layout = QVBoxLayout(self.sec_container)
        self.sec_layout.setContentsMargins(0, 0, 6, 0)
        self.sec_layout.setSpacing(10)
        self.sec_layout.addStretch(1)
        self.scroll.setWidget(self.sec_container)
        root.addWidget(self.scroll, 1)

        # ---------- Bottom: Smart Chord Palette + Custom Chord Input ----------
        pal_box = QGroupBox("智能和弦盘（点击任意和弦立即试听并填入选中蓝色小节，自动跳到下一小节）")
        pal_root = QVBoxLayout(pal_box)
        pal_root.setSpacing(8)

        self.sel_info_lbl = QLabel("当前选中：第 1 小节")
        self.sel_info_lbl.setStyleSheet("color: #79C0FF; font-weight: bold;")
        pal_root.addWidget(self.sel_info_lbl)

        self.pal_grid = QGridLayout()
        self.pal_grid.setSpacing(7)
        pal_root.addLayout(self.pal_grid)

        custom_row = QHBoxLayout()
        custom_row.setSpacing(8)
        custom_row.addWidget(QLabel("自定义和弦符号（支持斜线低音与离调，如 Fm6 / G/B / Cm(maj7)）:"))
        self.custom_edit = QLineEdit()
        self.custom_edit.setPlaceholderText("例如：Fmaj7 或 Fm6 或 G/B")
        self.custom_edit.setMaximumWidth(220)
        self.custom_edit.returnPressed.connect(self._on_apply_custom)
        custom_row.addWidget(self.custom_edit)
        btn_cust = QPushButton("填入并试听")
        btn_cust.clicked.connect(self._on_apply_custom)
        custom_row.addWidget(btn_cust)
        custom_row.addStretch(1)
        pal_root.addLayout(custom_row)

        root.addWidget(pal_box)

    def set_project(self, project: Project) -> None:
        self.project = project
        self.selected_sec = 0
        self.selected_bar = 0
        self.refresh()

    def refresh(self) -> None:
        # Rebuild preset dropdown for current style
        self.preset_combo.clear()
        if self.project is None:
            return
        style_progs = PROGRESSIONS.get(self.project.style, PROGRESSIONS["sakamoto_neoclassical"])
        for pname in style_progs.keys():
            self.preset_combo.addItem(pname, pname)

        # Rebuild section cards
        while self.sec_layout.count():
            item = self.sec_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._chip_buttons = []

        if self.selected_sec >= len(self.project.sections):
            self.selected_sec = max(0, len(self.project.sections) - 1)

        for s_idx, sec in enumerate(self.project.sections):
            card = QFrame()
            card.setObjectName("PanelCard")
            card.setStyleSheet(
                "QFrame#PanelCard { background-color: #161B22; border: 1px solid #283141; border-radius: 8px; }"
            )
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 10)
            c_lay.setSpacing(8)

            # Section Header
            hdr = QHBoxLayout()
            hdr.setSpacing(10)
            lbl = QLabel(f"{sec.name}  （第 {sec.start_bar + 1}–{sec.start_bar + sec.bars} 小节）")
            lbl.setStyleSheet("font-weight: bold; color: #F0F6FC; background: transparent; border: none;")
            hdr.addWidget(lbl)

            hdr.addStretch(1)
            e_lbl = QLabel(f"段落张力: {int(round(sec.energy * 100))}%")
            e_lbl.setStyleSheet("color: #8B949E; font-size: 12px; background: transparent; border: none;")
            hdr.addWidget(e_lbl)

            e_sl = QSlider(Qt.Orientation.Horizontal)
            e_sl.setRange(15, 100)
            e_sl.setValue(int(round(sec.energy * 100)))
            e_sl.setFixedWidth(110)

            def _make_energy_cb(section_obj, label_obj):
                def _cb(v: int):
                    section_obj.energy = v / 100.0
                    label_obj.setText(f"段落张力: {v}%")
                return _cb

            e_sl.valueChanged.connect(_make_energy_cb(sec, e_lbl))
            hdr.addWidget(e_sl)

            btn_prev = QPushButton("⚡ 试听本段")
            btn_prev.setStyleSheet("padding: 3px 10px; font-size: 12px;")
            btn_prev.clicked.connect(lambda _=False, idx=s_idx: self.section_preview_requested.emit(idx))
            hdr.addWidget(btn_prev)
            c_lay.addLayout(hdr)

            # Chord Chips Grid (4 bars per row -> super readable musical phrase rows!)
            grid = QGridLayout()
            grid.setSpacing(6)
            while len(sec.chords) < sec.bars:
                sec.chords.append(sec.chords[-1] if sec.chords else "C")

            for b_idx in range(sec.bars):
                sym = sec.chords[b_idx]
                abs_bar = sec.start_bar + b_idx + 1
                btn = QPushButton(f"Bar {abs_bar}\n{sym}")
                btn.setMinimumHeight(46)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _=False, si=s_idx, bi=b_idx: self._select_bar(si, bi, audition=True))
                grid.addWidget(btn, b_idx // 4, b_idx % 4)
                self._chip_buttons.append((s_idx, b_idx, btn))
            c_lay.addLayout(grid)
            self.sec_layout.addWidget(card)

        self.sec_layout.addStretch(1)
        self._rebuild_palette()
        self._update_chip_styles()

    def _rebuild_palette(self) -> None:
        while self.pal_grid.count():
            item = self.pal_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if self.project is None:
            return

        palette = get_chord_palette(self.project.root_note, self.project.scale_name)
        for idx, (sym, roman, desc) in enumerate(palette):
            is_special = ("/" in sym) or ("m6" in sym) or ("sus" in sym)
            btn = QPushButton(f"{sym}   ({roman})\n{desc}")
            btn.setMinimumHeight(46)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            accent = "#A371F7" if is_special else "#388BFD"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: #1B2332; border: 1px solid #30363D; "
                f"border-left: 3px solid {accent}; border-radius: 6px; text-align: left; padding: 4px 8px; font-size: 12px; }}"
                f"QPushButton:hover {{ background-color: #253147; border-color: {accent}; }}"
            )
            btn.clicked.connect(lambda _=False, s=sym: self._assign_chord(s))
            self.pal_grid.addWidget(btn, idx // 4, idx % 4)

    def _update_chip_styles(self) -> None:
        if self.project is None:
            return
        for s_idx, b_idx, btn in self._chip_buttons:
            is_sel = (s_idx == self.selected_sec and b_idx == self.selected_bar)
            if is_sel:
                btn.setStyleSheet(
                    "QPushButton { background-color: #1F6FEB; border: 2px solid #79C0FF; "
                    "color: #FFFFFF; font-weight: bold; border-radius: 6px; font-size: 13px; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background-color: #21262D; border: 1px solid #30363D; "
                    "color: #E6EDF3; border-radius: 6px; font-size: 13px; }"
                    "QPushButton:hover { background-color: #30363D; border-color: #58A6FF; }"
                )

        if 0 <= self.selected_sec < len(self.project.sections):
            sec = self.project.sections[self.selected_sec]
            b = min(self.selected_bar, max(0, sec.bars - 1))
            abs_bar = sec.start_bar + b + 1
            cur_sym = sec.chords[b] if b < len(sec.chords) else "C"
            self.sel_info_lbl.setText(f"当前选中：{sec.name} · 第 {abs_bar} 小节（当前和弦：{cur_sym}）")

    def _select_bar(self, sec_idx: int, bar_idx: int, audition: bool = False) -> None:
        self.selected_sec = sec_idx
        self.selected_bar = bar_idx
        self._update_chip_styles()
        if audition and self.project and 0 <= sec_idx < len(self.project.sections):
            sec = self.project.sections[sec_idx]
            if 0 <= bar_idx < len(sec.chords):
                pitches = chord_audition_pitches(sec.chords[bar_idx], self.project.root_note)
                self.chord_audition.emit(pitches)

    def _assign_chord(self, symbol: str) -> None:
        if self.project is None or not self.project.sections:
            return
        sec = self.project.sections[self.selected_sec]
        if not (0 <= self.selected_bar < len(sec.chords)):
            return
        sec.chords[self.selected_bar] = symbol

        # Update chip button text directly & audition chord
        for s_idx, b_idx, btn in self._chip_buttons:
            if s_idx == self.selected_sec and b_idx == self.selected_bar:
                abs_bar = sec.start_bar + b_idx + 1
                btn.setText(f"Bar {abs_bar}\n{symbol}")
                break

        pitches = chord_audition_pitches(symbol, self.project.root_note)
        self.chord_audition.emit(pitches)

        # Auto-advance cursor to next bar for super fast chord sequencing!
        if self.selected_bar + 1 < sec.bars:
            self.selected_bar += 1
        elif self.selected_sec + 1 < len(self.project.sections):
            self.selected_sec += 1
            self.selected_bar = 0
        self._update_chip_styles()

    def _on_apply_custom(self) -> None:
        txt = self.custom_edit.text().strip()
        if txt:
            self._assign_chord(txt)

    def _on_copy_first_4(self) -> None:
        if self.project is None or not (0 <= self.selected_sec < len(self.project.sections)):
            return
        sec = self.project.sections[self.selected_sec]
        base = sec.chords[: min(4, len(sec.chords))]
        if not base:
            return
        sec.chords = [base[i % len(base)] for i in range(sec.bars)]
        self.refresh()

    def _on_apply_preset_to_section(self) -> None:
        if self.project is None or not (0 <= self.selected_sec < len(self.project.sections)):
            return
        pname = str(self.preset_combo.currentData())
        progs = PROGRESSIONS.get(self.project.style, PROGRESSIONS["sakamoto_neoclassical"])
        if pname not in progs:
            return
        cycle = progs[pname]
        sec = self.project.sections[self.selected_sec]
        sec.chords = [cycle[i % len(cycle)].symbol(self.project.root_note) for i in range(sec.bars)]
        self.refresh()

    def _on_rearrange(self) -> None:
        if self.project is None:
            return
        rearrange_accompaniment_from_sections(self.project)
        self.chords_applied.emit()

    def _on_auto_harmonize(self) -> None:
        if self.project is None:
            return
        harmonize_melody_auto(self.project)
        self.refresh()
        self.chords_applied.emit()
