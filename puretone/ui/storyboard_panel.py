"""v4.0 Template-Free Emotion & Melodic Imagery Storyboard Composer with Interactive Emotion Arc Curve."""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..dsp.instruments import BUILTIN_INSTRUMENTS
from ..models import Project, SectionMarker
from ..theory import (
    EMOTION_PRESETS,
    NOTE_NAMES_SHARP,
    STORYBOARD_PRESETS,
    analyze_section_imagery,
    compose_from_storyboard,
    compose_single_section,
    decompose_prompt_to_sections,
)

MINI_IMAGERY_CHIPS = [
    ("雨滴晶莹", "雨滴晶莹高音微光"),
    ("留白呼吸", "留白呼吸轻声独白"),
    ("海浪起伏", "海浪流水温柔起伏"),
    ("大提琴低语", "大提琴低语温暖回应"),
    ("冲破云层", "冲破云层攀升飞翔"),
    ("小提琴高亢", "小提琴高亢弦乐齐鸣"),
    ("只有钢琴", "只有钢琴纯净独奏"),
    ("夕阳叹息", "夕阳落叶温柔叹息"),
]


def _fmt_time(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = int(round(sec - m * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m:02d}:{s:02d}"


class EmotionArcWidget(QWidget):
    """Custom-painted interactive visual emotional arc across all time segments."""

    segment_clicked = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.project: Optional[Project] = None
        self.selected_idx: int = -1
        self.setFixedHeight(78)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_project(self, project: Optional[Project], selected_idx: int = -1) -> None:
        self.project = project
        self.selected_idx = selected_idx
        self.update()

    def _segment_rects(self) -> List[QRectF]:
        if self.project is None or not self.project.sections:
            return []
        total_bars = max(1, sum(s.bars for s in self.project.sections))
        w = float(self.width() - 16)
        h = float(self.height() - 12)
        rects = []
        x = 8.0
        for s in self.project.sections:
            sw = max(24.0, w * (s.bars / total_bars))
            rects.append(QRectF(x, 6.0, sw, h))
            x += sw
        return rects

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        for idx, r in enumerate(self._segment_rects()):
            if r.contains(pos):
                self.selected_idx = idx
                self.update()
                self.segment_clicked.emit(idx)
                return

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg_rect = QRectF(0, 0, self.width(), self.height())
        p.fillRect(bg_rect, QColor("#0B0F17"))
        p.setPen(QPen(QColor("#222C3E"), 1))
        p.drawRoundedRect(bg_rect.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)

        if self.project is None or not self.project.sections:
            p.setPen(QColor("#6E7681"))
            p.drawText(bg_rect, Qt.AlignmentFlag.AlignCenter, "在上方输入一句话故事或新增时间段，绘制你的情绪弧线")
            return

        rects = self._segment_rects()
        pts: List[QPointF] = []

        for idx, (sec, r) in enumerate(zip(self.project.sections, rects)):
            bright = getattr(sec, "brightness", 0.55)
            # Blend cool indigo (dark) -> cyan/gold (bright)
            c_r = int(45 + 150 * bright)
            c_g = int(85 + 95 * bright)
            c_b = int(210 - 60 * bright)
            fill_col = QColor(c_r, c_g, c_b, 48 if idx == self.selected_idx else 24)
            p.fillRect(r.adjusted(1, 1, -1, -1), fill_col)
            p.setPen(QPen(QColor("#58A6FF" if idx == self.selected_idx else "#222D40"), 1.5 if idx == self.selected_idx else 1.0))
            p.drawRect(r.adjusted(1, 1, -1, -1))

            cy = r.bottom() - 16.0 - sec.energy * (r.height() - 32.0)
            pts.append(QPointF(r.center().x(), cy))

            # Segment title & emotion label
            p.setPen(QColor("#E6EDF3"))
            p.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
            p.drawText(r.adjusted(5, 4, -5, -4), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, sec.name[:10])
            p.setPen(QColor("#8B949E"))
            p.setFont(QFont("Microsoft YaHei UI", 8))
            emo_txt = f"{sec.emotion or '自由'} · {int(round(sec.energy * 100))}%"
            p.drawText(r.adjusted(5, 4, -5, -3), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft, emo_txt)

        # Draw smooth glowing emotional arc curve across segment centers
        if len(pts) >= 2:
            path = QPainterPath(pts[0])
            for i in range(len(pts) - 1):
                mid_x = (pts[i].x() + pts[i + 1].x()) * 0.5
                path.cubicTo(QPointF(mid_x, pts[i].y()), QPointF(mid_x, pts[i + 1].y()), pts[i + 1])

            grad = QLinearGradient(pts[0].x(), 0, pts[-1].x(), 0)
            grad.setColorAt(0.0, QColor("#58A6FF"))
            grad.setColorAt(0.5, QColor("#A371F7"))
            grad.setColorAt(1.0, QColor("#3FB950"))
            p.setPen(QPen(QBrush(grad), 2.5))
            p.drawPath(path)

        for pt in pts:
            p.setBrush(QColor("#79C0FF"))
            p.setPen(QPen(QColor("#0B0F17"), 1.5))
            p.drawEllipse(pt, 4.2, 4.2)


class SegmentCard(QFrame):
    """Editable time-segment card with Timecode, Emotion, Melodic Imagery, Brightness/Density/Energy Sliders & Spotlight."""

    regenerate_section = Signal(int)
    preview_section = Signal(int)
    delete_section = Signal(int)
    visual_changed = Signal()

    def __init__(
        self,
        index: int,
        section: SectionMarker,
        project: Project,
        can_delete: bool,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.index = index
        self.section = section
        self.project = project
        self.setObjectName("PanelCard")

        bright = getattr(section, "brightness", 0.55)
        accent_hex = "#A371F7" if bright < 0.4 else ("#3FB950" if bright > 0.68 else "#58A6FF")
        self.setStyleSheet(
            f"QFrame#PanelCard {{ background-color: #141A25; border: 1px solid #232D3F; "
            f"border-left: 4px solid {accent_hex}; border-radius: 9px; }}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(7)

        # Row 1: Timecode + Name + Bars + Spotlight Instrument + Actions
        r1 = QHBoxLayout()
        r1.setSpacing(8)

        self.time_lbl = QLabel()
        self.time_lbl.setStyleSheet(
            "background-color: #0B0F17; color: #79C0FF; border: 1px solid #263247; "
            "border-radius: 5px; padding: 3px 8px; font-family: Consolas; font-size: 12px; font-weight: bold;"
        )
        r1.addWidget(self.time_lbl)

        self.name_edit = QLineEdit(section.name)
        self.name_edit.setFixedWidth(165)
        self.name_edit.setPlaceholderText("段落名称")
        self.name_edit.textChanged.connect(self._on_name_changed)
        r1.addWidget(self.name_edit)

        self.bars_spin = QSpinBox()
        self.bars_spin.setRange(2, 24)
        self.bars_spin.setSingleStep(2)
        self.bars_spin.setValue(section.bars)
        self.bars_spin.setSuffix(" 小节")
        self.bars_spin.setFixedWidth(84)
        self.bars_spin.valueChanged.connect(self._on_bars_changed)
        r1.addWidget(self.bars_spin)

        lbl_spot = QLabel("本段主奏:")
        lbl_spot.setStyleSheet("color: #8B949E; font-size: 12px; background: transparent; border: none;")
        r1.addWidget(lbl_spot)

        self.spot_combo = QComboBox()
        self.spot_combo.setMinimumWidth(135)
        self.spot_combo.addItem("跟随主旋律轨", "")
        for iid, (nm, _) in BUILTIN_INSTRUMENTS.items():
            if iid != "epic_percussion":
                self.spot_combo.addItem(nm.split("(")[0].strip(), iid)
        s_idx = self.spot_combo.findData(getattr(section, "lead_instrument", ""))
        if s_idx >= 0:
            self.spot_combo.setCurrentIndex(s_idx)
        self.spot_combo.currentIndexChanged.connect(
            lambda: setattr(self.section, "lead_instrument", str(self.spot_combo.currentData() or ""))
        )
        r1.addWidget(self.spot_combo)

        r1.addStretch(1)

        btn_gen_one = QPushButton("⚡ 仅重生成本段")
        btn_gen_one.clicked.connect(lambda: self.regenerate_section.emit(self.index))
        r1.addWidget(btn_gen_one)

        btn_play = QPushButton("▶ 试听")
        btn_play.setObjectName("SuccessBtn")
        btn_play.setStyleSheet("padding: 4px 10px; font-size: 12px;")
        btn_play.clicked.connect(lambda: self.preview_section.emit(self.index))
        r1.addWidget(btn_play)

        if can_delete:
            btn_del = QPushButton("✕")
            btn_del.setObjectName("DangerBtn")
            btn_del.setFixedSize(26, 26)
            btn_del.clicked.connect(lambda: self.delete_section.emit(self.index))
            r1.addWidget(btn_del)

        root.addLayout(r1)

        # Row 2: Emotion + Free Melodic Imagery
        r2 = QHBoxLayout()
        r2.setSpacing(8)
        lbl_e = QLabel("情绪:")
        lbl_e.setStyleSheet("color: #D2A8FF; font-weight: bold; background: transparent; border: none;")
        r2.addWidget(lbl_e)

        self.emo_combo = QComboBox()
        self.emo_combo.setEditable(True)
        self.emo_combo.setMinimumWidth(130)
        for ep in EMOTION_PRESETS:
            self.emo_combo.addItem(ep)
        self.emo_combo.setCurrentText(section.emotion or "温柔怀旧")
        self.emo_combo.currentTextChanged.connect(self._on_text_changed)
        r2.addWidget(self.emo_combo)

        lbl_i = QLabel("旋律意象:")
        lbl_i.setStyleSheet("color: #79C0FF; font-weight: bold; background: transparent; border: none;")
        r2.addWidget(lbl_i)

        self.img_edit = QLineEdit(section.imagery)
        self.img_edit.setPlaceholderText("自由描述画面与旋律走向，如：深夜地铁窗外灯火流逝，孤单钢琴留白，大提琴低声回应...")
        self.img_edit.textChanged.connect(self._on_text_changed)
        r2.addWidget(self.img_edit, 1)
        root.addLayout(r2)

        # Row 3: 3 Continuous Free-Sculpt Sliders (Brightness, Density, Energy)
        r3 = QHBoxLayout()
        r3.setSpacing(14)

        def add_mini_slider(title: str, init_val: int, setter):
            box = QHBoxLayout()
            box.setSpacing(6)
            tl = QLabel(title)
            tl.setStyleSheet("color: #8B949E; font-size: 11px; background: transparent; border: none;")
            vl = QLabel(f"{init_val}%")
            vl.setFixedWidth(32)
            vl.setStyleSheet("color: #79C0FF; font-size: 11px; background: transparent; border: none;")
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(10, 100)
            sl.setValue(init_val)

            def _chg(v: int):
                vl.setText(f"{v}%")
                setter(v / 100.0)
                self._refresh_analysis()
                self.visual_changed.emit()

            sl.valueChanged.connect(_chg)
            box.addWidget(tl)
            box.addWidget(sl, 1)
            box.addWidget(vl)
            r3.addLayout(box, 1)

        add_mini_slider("明暗色彩", int(round(getattr(section, "brightness", 0.55) * 100)), lambda v: setattr(self.section, "brightness", v))
        add_mini_slider("疏密律动", int(round(getattr(section, "density", 0.55) * 100)), lambda v: setattr(self.section, "density", v))
        add_mini_slider("情绪张力", int(round(section.energy * 100)), lambda v: setattr(self.section, "energy", v))
        root.addLayout(r3)

        # Row 4: Quick Imagery Chips + Live Compiler Summary
        r4 = QHBoxLayout()
        r4.setSpacing(5)
        for label, phrase in MINI_IMAGERY_CHIPS[:6]:
            cbtn = QPushButton(f"+{label}")
            cbtn.setStyleSheet(
                "QPushButton { background-color: #1A2232; border: 1px solid #2A3548; color: #B6C2CF; "
                "border-radius: 4px; padding: 2px 6px; font-size: 11px; }"
                "QPushButton:hover { border-color: #58A6FF; color: #FFFFFF; }"
            )
            cbtn.clicked.connect(lambda _=False, ph=phrase: self._append_imagery(ph))
            r4.addWidget(cbtn)
        r4.addStretch(1)
        self.analysis_lbl = QLabel()
        self.analysis_lbl.setStyleSheet("color: #3FB950; font-size: 11px; background: transparent; border: none;")
        r4.addWidget(self.analysis_lbl)
        root.addLayout(r4)

        self.update_timecode()
        self._refresh_analysis()

    def update_timecode(self) -> None:
        sec_per_bar = self.project.beats_per_bar * (60.0 / max(20.0, self.project.bpm))
        t0 = self.section.start_bar * sec_per_bar
        t1 = (self.section.start_bar + self.section.bars) * sec_per_bar
        self.time_lbl.setText(f"{_fmt_time(t0)} – {_fmt_time(t1)}  (Bar {self.section.start_bar + 1}–{self.section.start_bar + self.section.bars})")

    def _on_name_changed(self, txt: str) -> None:
        self.section.name = txt
        self.visual_changed.emit()

    def _on_bars_changed(self, val: int) -> None:
        self.section.bars = int(val)
        self.visual_changed.emit()

    def _append_imagery(self, phrase: str) -> None:
        cur = self.img_edit.text().strip()
        if phrase not in cur:
            self.img_edit.setText(f"{cur}{'，' if cur else ''}{phrase}")

    def _on_text_changed(self) -> None:
        self.section.emotion = self.emo_combo.currentText().strip()
        self.section.imagery = self.img_edit.text().strip()
        self._refresh_analysis()
        self.visual_changed.emit()

    def _refresh_analysis(self) -> None:
        d = analyze_section_imagery(
            self.section.emotion, self.section.imagery, base_energy=self.section.energy, style=self.project.style
        )
        self.analysis_lbl.setText(f"🎵 {d.summary_zh}")


class StoryboardPanel(QWidget):
    """Template-Free Emotion & Melodic Imagery Timeline Composer."""

    storyboard_composed = Signal(str)
    section_preview_requested = Signal(int)
    project_meta_updated = Signal()  # Emitted when free prompt updates BPM / scale / time sig

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.project: Optional[Project] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(8)

        # ---------- Row 1: Template-Free One-Sentence Story-to-Music Input ----------
        prompt_card = QFrame()
        prompt_card.setObjectName("PanelCard")
        pc_lay = QHBoxLayout(prompt_card)
        pc_lay.setContentsMargins(10, 8, 10, 8)
        pc_lay.setSpacing(8)

        lbl_p = QLabel("🪄 自由故事拆解:")
        lbl_p.setStyleSheet("color: #79C0FF; font-weight: bold; background: transparent; border: none;")
        pc_lay.addWidget(lbl_p)

        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText(
            "无需模板！输入任意一句话画面或故事（用逗号分幕），如：深夜末班地铁穿过隧道，想起旧事有些疲惫，出站遇见海边日出彻底释怀"
        )
        self.prompt_edit.returnPressed.connect(self._on_decompose_prompt)
        pc_lay.addWidget(self.prompt_edit, 1)

        btn_decomp = QPushButton("✨ 自由拆解分镜并谱曲")
        btn_decomp.setObjectName("AccentBtn")
        btn_decomp.clicked.connect(self._on_decompose_prompt)
        pc_lay.addWidget(btn_decomp)
        root.addWidget(prompt_card)

        # ---------- Row 2: Visual Emotional Arc Graph ----------
        self.arc_widget = EmotionArcWidget()
        self.arc_widget.segment_clicked.connect(self.section_preview_requested.emit)
        root.addWidget(self.arc_widget)

        # ---------- Row 3: Compact Action Bar ----------
        bar = QHBoxLayout()
        bar.setSpacing(8)

        btn_compose_all = QPushButton("✨ 按下方全曲分镜重新谱曲")
        btn_compose_all.setObjectName("PrimaryBtn")
        btn_compose_all.clicked.connect(self._on_compose_all)
        bar.addWidget(btn_compose_all)

        self.cb_sync_chords = QCheckBox("按情绪自动匹配和弦")
        self.cb_sync_chords.setChecked(True)
        bar.addWidget(self.cb_sync_chords)

        btn_add = QPushButton("+ 新增时间段")
        btn_add.clicked.connect(self._on_add_segment)
        bar.addWidget(btn_add)

        bar.addStretch(1)

        lbl_ref = QLabel("可选参考剧本:")
        lbl_ref.setStyleSheet("color: #8B949E; font-size: 12px;")
        bar.addWidget(lbl_ref)

        self.tpl_combo = QComboBox()
        self.tpl_combo.setMinimumWidth(210)
        for name in STORYBOARD_PRESETS.keys():
            self.tpl_combo.addItem(name.split(" ")[0], name)
        bar.addWidget(self.tpl_combo)

        btn_tpl = QPushButton("载入参考")
        btn_tpl.clicked.connect(self._on_apply_template)
        bar.addWidget(btn_tpl)
        root.addLayout(bar)

        # ---------- Scrollable Segment Cards ----------
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.list_host = QWidget()
        self.list_lay = QVBoxLayout(self.list_host)
        self.list_lay.setContentsMargins(0, 0, 6, 0)
        self.list_lay.setSpacing(8)
        self.list_lay.addStretch(1)
        self.scroll.setWidget(self.list_host)
        root.addWidget(self.scroll, 1)

    def set_project(self, project: Project) -> None:
        self.project = project
        self.refresh()

    def refresh(self) -> None:
        while self.list_lay.count():
            item = self.list_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if self.project is None:
            self.arc_widget.set_project(None)
            return

        cur = 0
        for sec in self.project.sections:
            sec.start_bar = cur
            cur += sec.bars

        self.arc_widget.set_project(self.project)
        can_del = len(self.project.sections) > 1
        for idx, sec in enumerate(self.project.sections):
            card = SegmentCard(idx, sec, self.project, can_delete=can_del)
            card.regenerate_section.connect(self._on_regen_single)
            card.preview_section.connect(self.section_preview_requested.emit)
            card.delete_section.connect(self._on_delete_segment)
            card.visual_changed.connect(self._on_card_visual_changed)
            self.list_lay.addWidget(card)
        self.list_lay.addStretch(1)

    def _on_card_visual_changed(self) -> None:
        if self.project is None:
            return
        cur = 0
        for sec in self.project.sections:
            sec.start_bar = cur
            cur += sec.bars
        for i in range(self.list_lay.count()):
            w = self.list_lay.itemAt(i).widget()
            if isinstance(w, SegmentCard):
                w.update_timecode()
        self.arc_widget.set_project(self.project)

    def _on_decompose_prompt(self) -> None:
        if self.project is None:
            return
        txt = self.prompt_edit.text().strip()
        if not txt:
            return
        sections, sug_bpm, sug_scale, ts = decompose_prompt_to_sections(
            txt, self.project.root_note, self.project.scale_name, style=self.project.style
        )
        self.project.sections = sections
        self.project.bpm = sug_bpm
        self.project.scale_name = sug_scale
        self.project.time_sig_num, self.project.time_sig_den = ts
        compose_from_storyboard(self.project, update_chords_from_mood=True)
        self.refresh()
        self.project_meta_updated.emit()
        self.storyboard_composed.emit(
            f"🪄 已根据你的自由故事拆解为 {len(sections)} 个时间段（{ts[0]}/{ts[1]} 拍 · {int(sug_bpm)} BPM）并完成原创谱曲！"
        )

    def _on_add_segment(self) -> None:
        if self.project is None:
            return
        start_bar = sum(s.bars for s in self.project.sections)
        root_sym = NOTE_NAMES_SHARP[self.project.root_note % 12]
        self.project.sections.append(
            SectionMarker(
                name=f"第{len(self.project.sections) + 1}幕 · 自由段落",
                start_bar=start_bar,
                bars=4,
                chords=[root_sym] * 4,
                energy=0.58,
                emotion="温柔怀旧",
                imagery="微风拂过海面，温柔钢琴与大提琴轻声对话",
                brightness=0.55,
                density=0.52,
            )
        )
        self.refresh()

    def _on_delete_segment(self, idx: int) -> None:
        if self.project is None or len(self.project.sections) <= 1:
            return
        if 0 <= idx < len(self.project.sections):
            self.project.sections.pop(idx)
            self.refresh()

    def _on_apply_template(self) -> None:
        if self.project is None:
            return
        tpl_name = str(self.tpl_combo.currentData())
        rows = STORYBOARD_PRESETS.get(tpl_name)
        if not rows:
            return
        root_sym = NOTE_NAMES_SHARP[self.project.root_note % 12]
        new_secs = []
        cur = 0
        for name, bars, emo, img in rows:
            d = analyze_section_imagery(emo, img, base_energy=0.6, style=self.project.style)
            new_secs.append(
                SectionMarker(
                    name=name,
                    start_bar=cur,
                    bars=bars,
                    chords=[root_sym] * bars,
                    energy=round(d.energy, 2),
                    emotion=emo,
                    imagery=img,
                    brightness=0.35 if d.harmony_mood == "melancholy" else (0.75 if d.harmony_mood == "warm_hope" else 0.55),
                    density=0.30 if d.density == "sparse" else (0.80 if d.density in ("eighth", "sixteenth") else 0.55),
                )
            )
            cur += bars
        self.project.sections = new_secs
        compose_from_storyboard(self.project, update_chords_from_mood=True)
        self.refresh()
        self.storyboard_composed.emit(f"🎬 已载入参考剧本「{tpl_name.split(' ')[0]}」并生成全曲！")

    def _on_regen_single(self, idx: int) -> None:
        if self.project is None or not (0 <= idx < len(self.project.sections)):
            return
        sec = self.project.sections[idx]
        d = compose_single_section(
            self.project, idx, update_chords_from_mood=self.cb_sync_chords.isChecked()
        )
        self.refresh()
        self.storyboard_composed.emit(f"⚡ 已按最新情绪、滑块与意象重生成「{sec.name}」({d.summary_zh})！")

    def _on_compose_all(self) -> None:
        if self.project is None:
            return
        compose_from_storyboard(self.project, update_chords_from_mood=self.cb_sync_chords.isChecked())
        self.refresh()
        self.storyboard_composed.emit("🎬 已使用无模板程序化引擎，按全曲各段情绪与意象重新谱曲！")
