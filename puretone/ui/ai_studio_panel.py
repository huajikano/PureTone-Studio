"""Minimalist 3-Step AI Distillation & Zero-Intervention Auto-Creation Studio Panel.

Step 1: Drop or pick ANY reference song (MP3 / WAV / FLAC / M4A / OGG / MIDI) -> Distill complete SongDNA
Step 2: Click ONE button -> AI autonomously composes, orchestrates, renders 205MB studio SF2 & masters -14 LUFS WAV
Step 3: Instant audition, open folder for streaming release, or 1-click jump into Pro DAW if desired
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..ai.composer import AutoProducedTrack, LLMConfig, auto_produce_from_dna
from ..ai.distiller import SongDNA, distill_song, load_audio_stereo
from ..dsp.engine import AudioEngine
from ..dsp.instruments import BUILTIN_INSTRUMENTS
from ..models import Project
from ..theory import NOTE_NAMES_SHARP, SCALES


class DropZoneFrame(QFrame):
    """Drag-and-drop audio/MIDI drop area."""

    file_dropped = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._set_style(hovered=False)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(6)

        self.icon_lbl = QLabel("🎵 拖入任意参考歌曲到这里，或点击选择文件")
        self.icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #E6EDF3; background: transparent; border: none;")
        lay.addWidget(self.icon_lbl)

        self.sub_lbl = QLabel("支持 MP3 / WAV / FLAC / M4A / OGG / MIDI · AI 将自动深度蒸馏原曲的乐器、节奏律动、和声走向、声场混响与情绪曲线")
        self.sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sub_lbl.setWordWrap(True)
        self.sub_lbl.setStyleSheet("font-size: 12px; color: #8B949E; background: transparent; border: none;")
        lay.addWidget(self.sub_lbl)

    def _set_style(self, hovered: bool) -> None:
        border = "#58A6FF" if hovered else "#30405A"
        bg = "#172236" if hovered else "#101622"
        self.setStyleSheet(
            f"DropZoneFrame {{ background-color: {bg}; border: 2px dashed {border}; border-radius: 12px; }}"
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self._set_style(hovered=True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self._set_style(hovered=False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_style(hovered=False)
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.file_dropped.emit(local)

    def mousePressEvent(self, event) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "导入参考歌曲进行 AI 蒸馏学习",
            "",
            "音频与 MIDI 文件 (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.mid *.midi);;所有文件 (*.*)",
        )
        if fp:
            self.file_dropped.emit(fp)


class DNAVisualizerWidget(QWidget):
    """Compact glowing dual-visualizer: Left = Distilled Emotion Arc, Right = 16-Step Rhythmic Groove Bars."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dna: Optional[SongDNA] = None
        self.setFixedHeight(86)

    def set_dna(self, dna: Optional[SongDNA]) -> None:
        self.dna = dna
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.fillRect(r, QColor("#0B0F17"))
        p.setPen(QPen(QColor("#222C3E"), 1))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)

        if self.dna is None:
            p.setPen(QColor("#6E7681"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "导入参考歌曲后，这里将实时呈现提取出的「情绪张力曲线」与「16 步律动骨架」")
            return

        w, h = float(self.width()), float(self.height())
        split_x = w * 0.62

        # Left side: Emotion & Energy Arc
        p.setPen(QColor("#79C0FF"))
        p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(10, 4, split_x - 16, 16), Qt.AlignmentFlag.AlignLeft, "📈 蒸馏情绪与能量曲线")

        secs = self.dna.sections
        if secs:
            x0, x1 = 14.0, split_x - 16.0
            pts: List[QPointF] = []
            for i, s in enumerate(secs):
                t = i / max(1, len(secs) - 1)
                px = x0 + t * (x1 - x0)
                py = h - 18.0 - s.energy * (h - 42.0)
                pts.append(QPointF(px, py))
                p.setPen(QColor("#8B949E"))
                p.setFont(QFont("Microsoft YaHei UI", 7))
                p.drawText(QRectF(px - 28, h - 16, 56, 14), Qt.AlignmentFlag.AlignCenter, s.emotion[:4])

            if len(pts) >= 2:
                path = QPainterPath(pts[0])
                for i in range(len(pts) - 1):
                    mx = (pts[i].x() + pts[i + 1].x()) * 0.5
                    path.cubicTo(QPointF(mx, pts[i].y()), QPointF(mx, pts[i + 1].y()), pts[i + 1])
                grad = QLinearGradient(x0, 0, x1, 0)
                grad.setColorAt(0.0, QColor("#58A6FF"))
                grad.setColorAt(0.5, QColor("#A371F7"))
                grad.setColorAt(1.0, QColor("#3FB950"))
                p.setPen(QPen(QBrush(grad), 2.4))
                p.drawPath(path)
            for pt in pts:
                p.setBrush(QColor("#79C0FF"))
                p.setPen(QPen(QColor("#0B0F17"), 1.5))
                p.drawEllipse(pt, 3.8, 3.8)

        # Divider
        p.setPen(QPen(QColor("#222C3E"), 1))
        p.drawLine(int(split_x), 8, int(split_x), int(h - 8))

        # Right side: 16-Step Groove Profile
        gx0 = split_x + 12.0
        gw = w - gx0 - 12.0
        p.setPen(QColor("#D2A8FF"))
        p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(gx0, 4, gw, 16), Qt.AlignmentFlag.AlignLeft, f"🥁 16步律动骨架 (摇摆 {int(self.dna.swing_ratio*100)}%)")

        g16 = self.dna.groove_16 or [0.5] * 16
        bar_w = max(4.0, (gw - 15 * 3.0) / 16.0)
        for i, v in enumerate(g16[:16]):
            bx = gx0 + i * (bar_w + 3.0)
            bh = max(4.0, v * (h - 34.0))
            col = QColor("#A371F7") if (i % 4 == 0) else QColor("#388BFD")
            p.fillRect(QRectF(bx, h - 10.0 - bh, bar_w, bh), col)


class DistillWorker(QThread):
    finished_dna = Signal(object)
    failed = Signal(str)

    def __init__(self, filepath: str) -> None:
        super().__init__()
        self.filepath = filepath

    def run(self) -> None:
        try:
            dna = distill_song(self.filepath)
            self.finished_dna.emit(dna)
        except Exception as exc:
            self.failed.emit(str(exc))


class AutoProduceWorker(QThread):
    progress = Signal(int, str)
    finished_tracks = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        engine: AudioEngine,
        dna: SongDNA,
        exports_dir: Path,
        projects_dir: Path,
        count: int,
        creativity: float,
        llm_cfg: Optional[LLMConfig],
    ) -> None:
        super().__init__()
        self.engine = engine
        self.dna = dna
        self.exports_dir = exports_dir
        self.projects_dir = projects_dir
        self.count = count
        self.creativity = creativity
        self.llm_cfg = llm_cfg

    def run(self) -> None:
        try:
            tracks = auto_produce_from_dna(
                self.engine,
                self.dna,
                self.exports_dir,
                self.projects_dir,
                count=self.count,
                creativity=self.creativity,
                llm_cfg=self.llm_cfg,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished_tracks.emit(tracks)
        except Exception as exc:
            self.failed.emit(str(exc))


class AIAutoStudioPanel(QWidget):
    """Ultra-Simple 3-Step Zero-Intervention AI Music Creation Mode."""

    open_in_pro_daw = Signal(object)  # Project -> load into Pro DAW and switch mode
    status_message = Signal(str)

    def __init__(
        self,
        engine: AudioEngine,
        exports_dir: Path,
        projects_dir: Path,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.exports_dir = exports_dir
        self.projects_dir = projects_dir

        self.current_dna: Optional[SongDNA] = None
        self._distill_worker: Optional[DistillWorker] = None
        self._produce_worker: Optional[AutoProduceWorker] = None
        self._produced: List[AutoProducedTrack] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(28, 18, 28, 22)
        root.setSpacing(14)

        # Hero Header
        hero_title = QLabel("🤖 AI 蒸馏 · 全自动纯音乐创作模式")
        hero_title.setStyleSheet("font-size: 20px; font-weight: bold; color: #F0F6FC;")
        root.addWidget(hero_title)

        hero_sub = QLabel("只需导入 1 首你喜欢的参考歌曲，AI 自动学透它的乐器、节奏律动、和声与情绪曲线，一键零干预批量生成可发行 24-bit 无损原创纯音乐。")
        hero_sub.setStyleSheet("color: #8B949E; font-size: 13px;")
        hero_sub.setWordWrap(True)
        root.addWidget(hero_sub)

        # ==================== STEP 1: Import & Distill ====================
        card1 = QFrame()
        card1.setObjectName("PanelCard")
        c1 = QVBoxLayout(card1)
        c1.setContentsMargins(16, 14, 16, 14)
        c1.setSpacing(10)

        s1_hdr = QHBoxLayout()
        l1 = QLabel("第一步 · 导入参考歌曲并深度蒸馏 DNA")
        l1.setStyleSheet("font-size: 15px; font-weight: bold; color: #79C0FF; background: transparent; border: none;")
        s1_hdr.addWidget(l1)
        s1_hdr.addStretch(1)
        self.dna_status_lbl = QLabel("等待导入歌曲...")
        self.dna_status_lbl.setStyleSheet("color: #8B949E; font-size: 12px; background: transparent; border: none;")
        s1_hdr.addWidget(self.dna_status_lbl)
        c1.addLayout(s1_hdr)

        self.drop_zone = DropZoneFrame()
        self.drop_zone.file_dropped.connect(self._start_distill)
        c1.addWidget(self.drop_zone)

        self.dna_info_lbl = QLabel("")
        self.dna_info_lbl.setWordWrap(True)
        self.dna_info_lbl.setVisible(False)
        self.dna_info_lbl.setStyleSheet(
            "background-color: #0D131E; border: 1px solid #243044; border-radius: 7px; "
            "padding: 10px 12px; color: #D2DCE8; line-height: 1.55;"
        )
        c1.addWidget(self.dna_info_lbl)

        self.dna_viz = DNAVisualizerWidget()
        c1.addWidget(self.dna_viz)
        root.addWidget(card1)

        # ==================== STEP 2: One-Click Zero-Intervention AI Produce ====================
        card2 = QFrame()
        card2.setObjectName("PanelCard")
        c2 = QVBoxLayout(card2)
        c2.setContentsMargins(16, 14, 16, 14)
        c2.setSpacing(10)

        l2 = QLabel("第二步 · 交由 AI 全权全自动创作（零人为干预）")
        l2.setStyleSheet("font-size: 15px; font-weight: bold; color: #D2A8FF; background: transparent; border: none;")
        c2.addWidget(l2)

        opts = QHBoxLayout()
        opts.setSpacing(16)

        opts.addWidget(QLabel("自动生成数量:"))
        self.count_combo = QComboBox()
        self.count_combo.addItem("生成 1 首原创母带", 1)
        self.count_combo.addItem("批量生成 3 首供挑选", 3)
        self.count_combo.addItem("批量生成 5 首供挑选", 5)
        self.count_combo.setMinimumWidth(160)
        opts.addWidget(self.count_combo)

        opts.addWidget(QLabel("AI 自由衍生度:"))
        self.sl_creativity = QSlider(Qt.Orientation.Horizontal)
        self.sl_creativity.setRange(15, 85)
        self.sl_creativity.setValue(45)
        self.sl_creativity.setFixedWidth(180)
        self.lbl_creativity = QLabel("45% (神似且原创)")
        self.lbl_creativity.setStyleSheet("color: #79C0FF; background: transparent; border: none;")
        self.sl_creativity.valueChanged.connect(self._on_creativity_changed)
        opts.addWidget(self.sl_creativity)
        opts.addWidget(self.lbl_creativity)
        opts.addStretch(1)
        c2.addLayout(opts)

        # Optional External LLM Drawer
        self.cb_llm = QCheckBox("🧠 接入外部大模型 API 增强创意（可选 · 支持 DeepSeek / OpenAI / 本地 Ollama；不勾选则 100% 离线自动创作）")
        self.cb_llm.toggled.connect(self._toggle_llm_box)
        c2.addWidget(self.cb_llm)

        self.llm_frame = QFrame()
        self.llm_frame.setVisible(False)
        self.llm_frame.setStyleSheet("QFrame { background-color: #0D131E; border: 1px solid #243044; border-radius: 7px; }")
        lf = QHBoxLayout(self.llm_frame)
        lf.setContentsMargins(10, 8, 10, 8)
        lf.setSpacing(8)
        lf.addWidget(QLabel("API Base:"))
        self.llm_base = QLineEdit("https://api.deepseek.com/v1")
        lf.addWidget(self.llm_base, 2)
        lf.addWidget(QLabel("Model:"))
        self.llm_model = QLineEdit("deepseek-chat")
        self.llm_model.setFixedWidth(130)
        lf.addWidget(self.llm_model)
        lf.addWidget(QLabel("API Key:"))
        self.llm_key = QLineEdit()
        self.llm_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.llm_key.setPlaceholderText("Ollama 本地可留空")
        lf.addWidget(self.llm_key, 2)
        c2.addWidget(self.llm_frame)

        # Big CTA Generate Button
        cta_row = QHBoxLayout()
        self.btn_produce = QPushButton("🚀 AI 一键全权创作并导出 24-bit 发行母带")
        self.btn_produce.setObjectName("PrimaryBtn")
        self.btn_produce.setMinimumHeight(44)
        self.btn_produce.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.btn_produce.setEnabled(False)
        self.btn_produce.clicked.connect(self._start_auto_produce)
        cta_row.addWidget(self.btn_produce, 1)

        self.btn_stop_aud = QPushButton("■ 停止试听")
        self.btn_stop_aud.setMinimumHeight(44)
        self.btn_stop_aud.clicked.connect(self.engine.stop_playback)
        cta_row.addWidget(self.btn_stop_aud)
        c2.addLayout(cta_row)

        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        self.pbar.setVisible(False)
        c2.addWidget(self.pbar)

        self.prod_status_lbl = QLabel("提示：先在上方拖入任意参考歌曲，蒸馏完成后即可一键全自动出歌。")
        self.prod_status_lbl.setStyleSheet("color: #8B949E; font-size: 12px; background: transparent; border: none;")
        c2.addWidget(self.prod_status_lbl)
        root.addWidget(card2)

        # ==================== STEP 3: Auto-Generated Ready-to-Publish Songs ====================
        card3 = QFrame()
        card3.setObjectName("PanelCard")
        c3 = QVBoxLayout(card3)
        c3.setContentsMargins(16, 14, 16, 14)
        c3.setSpacing(8)

        s3_hdr = QHBoxLayout()
        l3 = QLabel("第三步 · AI 全自动成品列表（已通过 -14 LUFS 发行质检，零削波）")
        l3.setStyleSheet("font-size: 15px; font-weight: bold; color: #3FB950; background: transparent; border: none;")
        s3_hdr.addWidget(l3)
        s3_hdr.addStretch(1)
        btn_open_dir = QPushButton("📂 打开成品母带文件夹")
        btn_open_dir.clicked.connect(self._open_exports_dir)
        s3_hdr.addWidget(btn_open_dir)
        c3.addLayout(s3_hdr)

        self.results_lay = QVBoxLayout()
        self.results_lay.setSpacing(8)
        self.empty_res_lbl = QLabel("尚未生成成品 — 完成上方两步后，AI 生成的无损母带将直接出现在这里供试听与发布。")
        self.empty_res_lbl.setStyleSheet("color: #6E7681; padding: 10px 4px; background: transparent; border: none;")
        self.results_lay.addWidget(self.empty_res_lbl)
        c3.addLayout(self.results_lay)
        root.addWidget(card3)

        root.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll)

    def _on_creativity_changed(self, val: int) -> None:
        tag = "高度贴近原曲" if val < 35 else ("神似且原创" if val < 65 else "自由灵感衍生")
        self.lbl_creativity.setText(f"{val}% ({tag})")

    def _toggle_llm_box(self, checked: bool) -> None:
        self.llm_frame.setVisible(checked)

    def _start_distill(self, filepath: str) -> None:
        if self._distill_worker is not None and self._distill_worker.isRunning():
            return
        name = Path(filepath).name
        self.dna_status_lbl.setText(f"⏳ 正在深度蒸馏《{name}》...")
        self.dna_status_lbl.setStyleSheet("color: #E3B341; font-size: 12px; background: transparent; border: none;")
        self.btn_produce.setEnabled(False)
        self.status_message.emit(f"正在蒸馏参考歌曲《{name}》的乐器、节奏、和声与情绪曲线...")

        self._distill_worker = DistillWorker(filepath)
        self._distill_worker.finished_dna.connect(self._on_distill_done)
        self._distill_worker.failed.connect(self._on_distill_fail)
        self._distill_worker.start()

    def _on_distill_done(self, dna: SongDNA) -> None:
        self.current_dna = dna
        self.drop_zone.icon_lbl.setText(f"✅ 已完成蒸馏：《{dna.source_name}》（点击或拖入新歌曲可随时更换）")
        self.dna_status_lbl.setText(f"✅ 蒸馏完成 · {dna.bpm:.0f} BPM · {dna.time_sig_num}/{dna.time_sig_den}")
        self.dna_status_lbl.setStyleSheet("color: #3FB950; font-size: 12px; font-weight: bold; background: transparent; border: none;")

        inst_parts = []
        role_zh = {"melody": "主奏", "chords": "伴奏", "counter": "复调", "bass": "低音", "pad": "铺底", "percussion": "打击"}
        for r, iid in dna.instruments.items():
            nm = BUILTIN_INSTRUMENTS.get(iid, (iid, ""))[0].split("(")[0].strip()
            inst_parts.append(f"{role_zh.get(r, r)}: {nm}")

        self.dna_info_lbl.setText(
            f"🧬 蒸馏乐器配器：{'  |  '.join(inst_parts)}\n{dna.summary_zh}"
        )
        self.dna_info_lbl.setVisible(True)
        self.dna_viz.set_dna(dna)

        self.btn_produce.setEnabled(True)
        self.prod_status_lbl.setText("✅ 歌曲 DNA 已就绪！直接点击上方蓝色大按钮，AI 将全权完成作曲、真采样渲染与无损母带导出。")
        self.status_message.emit(f"✅ 参考歌曲《{dna.source_name}》DNA 蒸馏完成！点击按钮即可 AI 全自动出歌。")

    def _on_distill_fail(self, err: str) -> None:
        self.dna_status_lbl.setText(f"❌ 蒸馏失败")
        self.dna_status_lbl.setStyleSheet("color: #FF7B72; font-size: 12px; background: transparent; border: none;")
        self.prod_status_lbl.setText(f"读取参考歌曲出错：{err}")
        self.status_message.emit(f"蒸馏失败：{err}")

    def _start_auto_produce(self) -> None:
        if self.current_dna is None:
            return
        if self._produce_worker is not None and self._produce_worker.isRunning():
            return

        self.engine.stop_playback()
        self.btn_produce.setEnabled(False)
        self.pbar.setVisible(True)
        self.pbar.setValue(3)

        llm_cfg = None
        if self.cb_llm.isChecked():
            llm_cfg = LLMConfig(
                enabled=True,
                api_base=self.llm_base.text().strip(),
                api_key=self.llm_key.text().strip(),
                model=self.llm_model.text().strip(),
            )

        self._produce_worker = AutoProduceWorker(
            engine=self.engine,
            dna=self.current_dna,
            exports_dir=self.exports_dir,
            projects_dir=self.projects_dir,
            count=int(self.count_combo.currentData()),
            creativity=self.sl_creativity.value() / 100.0,
            llm_cfg=llm_cfg,
        )
        self._produce_worker.progress.connect(self._on_prod_progress)
        self._produce_worker.finished_tracks.connect(self._on_prod_done)
        self._produce_worker.failed.connect(self._on_prod_fail)
        self._produce_worker.start()

    def _on_prod_progress(self, pct: int, msg: str) -> None:
        self.pbar.setValue(pct)
        self.prod_status_lbl.setText(msg)
        self.status_message.emit(msg)

    def _on_prod_done(self, tracks: List[AutoProducedTrack]) -> None:
        self.btn_produce.setEnabled(True)
        self.pbar.setVisible(False)
        self._produced = tracks + self._produced
        self._rebuild_results()
        self.prod_status_lbl.setText(f"🎉 已全自动完成 {len(tracks)} 首原创母带！点击下方「▶ 试听」立刻听成品。")
        self.status_message.emit(f"🎉 AI 全自动创作完成（{len(tracks)} 首 24-bit 无损母带已保存至 exports/AI_Auto/）！")

    def _on_prod_fail(self, err: str) -> None:
        self.btn_produce.setEnabled(True)
        self.pbar.setVisible(False)
        self.prod_status_lbl.setText(f"❌ 生成出错：{err}")
        self.status_message.emit(f"AI 生成失败：{err}")

    def _rebuild_results(self) -> None:
        while self.results_lay.count():
            item = self.results_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        for item in self._produced[:10]:
            row_card = QFrame()
            row_card.setStyleSheet(
                "QFrame { background-color: #0D131E; border: 1px solid #243044; border-left: 4px solid #3FB950; border-radius: 7px; }"
            )
            rl = QHBoxLayout(row_card)
            rl.setContentsMargins(12, 9, 12, 9)
            rl.setSpacing(10)

            info = QVBoxLayout()
            t_lbl = QLabel(f"🎵 {item.title}")
            t_lbl.setStyleSheet("font-weight: bold; color: #F0F6FC; font-size: 14px; background: transparent; border: none;")
            info.addWidget(t_lbl)
            meta = QLabel(
                f"{item.ai_backend}  |  时长 {item.report.duration_sec:.1f}s  |  "
                f"{item.report.integrated_lufs:.1f} LUFS  |  真峰值 {item.report.true_peak_dbtp:.1f} dBTP  |  "
                f"24-bit 无损 WAV"
            )
            meta.setStyleSheet("color: #8B949E; font-size: 12px; background: transparent; border: none;")
            info.addWidget(meta)
            rl.addLayout(info, 1)

            btn_play = QPushButton("▶ 试听成品")
            btn_play.setObjectName("SuccessBtn")
            btn_play.clicked.connect(lambda _=False, wp=item.wav_path, bpm=item.project.bpm: self._play_wav(wp, bpm))
            rl.addWidget(btn_play)

            btn_edit = QPushButton("🎛️ 进专业台精修")
            btn_edit.clicked.connect(lambda _=False, pr=item.project: self.open_in_pro_daw.emit(pr))
            rl.addWidget(btn_edit)

            self.results_lay.addWidget(row_card)

    def _play_wav(self, wav_path: Path, bpm: float) -> None:
        try:
            stereo, sr = load_audio_stereo(wav_path, target_sr=44100, max_sec=360.0)
            ok = self.engine.start_playback(stereo, sr, bpm, start_beat=0.0, loop=False)
            if ok:
                self.status_message.emit(f"▶ 正在播放 AI 原创母带：{wav_path.name}")
            else:
                self.status_message.emit("未检测到音频输出设备，可直接打开成品文件夹用系统播放器试听。")
        except Exception as exc:
            self.status_message.emit(f"播放失败：{exc}")

    def _open_exports_dir(self) -> None:
        out = self.exports_dir / "AI_Auto"
        out.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(out))
        except Exception:
            pass
