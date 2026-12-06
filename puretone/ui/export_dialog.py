"""Release-Ready Offline Mastering & Export Dialog (WAV 16/24-bit, Stems, MIDI & LUFS Check)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..dsp.effects import LoudnessReport
from ..dsp.engine import AudioEngine
from ..midi_io import export_midi
from ..models import Project


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return cleaned or "PureTone_Master"


class ExportWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(object, str)  # LoudnessReport, output_dir
    failed = Signal(str)

    def __init__(
        self,
        engine: AudioEngine,
        project: Project,
        out_dir: Path,
        sr: int,
        bit_depth: int,
        do_stems: bool,
        do_midi: bool,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.project = project
        self.out_dir = out_dir
        self.sr = sr
        self.bit_depth = bit_depth
        self.do_stems = do_stems
        self.do_midi = do_midi

    def run(self) -> None:
        try:
            mastered, report, stems = self.engine.render_project(
                self.project,
                sr=self.sr,
                progress_cb=lambda pct, msg: self.progress.emit(min(92, pct), msg),
                return_stems=self.do_stems,
            )
            base = _safe_filename(self.project.title)
            self.out_dir.mkdir(parents=True, exist_ok=True)

            self.progress.emit(94, f"正在写入 {self.bit_depth}-bit / {self.sr}Hz 无损母带 WAV...")
            master_wav = self.out_dir / f"{base}_Master_{self.sr}Hz_{self.bit_depth}bit.wav"
            self.engine.write_wav(master_wav, mastered, sr=self.sr, bit_depth=self.bit_depth)

            if self.do_stems and stems:
                self.progress.emit(96, "正在导出各乐器分轨 WAV (Stems)...")
                stems_dir = self.out_dir / f"{base}_Stems"
                stems_dir.mkdir(parents=True, exist_ok=True)
                for tr_name, st_audio in stems.items():
                    self.engine.write_wav(
                        stems_dir / f"{_safe_filename(tr_name)}.wav",
                        st_audio,
                        sr=self.sr,
                        bit_depth=self.bit_depth,
                    )

            if self.do_midi:
                self.progress.emit(98, "正在导出标准多轨 MIDI 文件...")
                export_midi(self.project, self.out_dir / f"{base}.mid")

            self.progress.emit(100, f"全部导出完成！主文件：{master_wav.name}")
            self.finished_ok.emit(report, str(self.out_dir))
        except Exception as exc:
            self.failed.emit(str(exc))


class ExportDialog(QDialog):
    """Dialog for exporting distribution-grade WAV, Stems, and MIDI."""

    def __init__(
        self,
        engine: AudioEngine,
        project: Project,
        default_export_dir: Path,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("发行级无损母带导出 · Release Master Export")
        self.setMinimumWidth(520)
        self.engine = engine
        self.project = project
        self.worker: Optional[ExportWorker] = None
        self.last_out_dir: Optional[str] = None

        lay = QVBoxLayout(self)
        lay.setSpacing(12)

        desc = QLabel(
            "导出符合网易云音乐人 / 腾讯音乐人 / Spotify / Apple Music 上传规范的无损立体声 WAV 成品，"
            "同时支持分轨 Stems 和多轨 MIDI 备份。"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8B949E;")
        lay.addWidget(desc)

        form = QFormLayout()
        form.setSpacing(10)

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(str(default_export_dir))
        dir_row.addWidget(self.dir_edit, 1)
        btn_browse = QPushButton("选择目录...")
        btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(btn_browse)
        form.addRow("导出文件夹：", dir_row)

        self.sr_combo = QComboBox()
        self.sr_combo.addItem("44,100 Hz (网易云 / QQ音乐 / Spotify 发行标准)", 44100)
        self.sr_combo.addItem("48,000 Hz (影视视频 / 动漫配乐标准)", 48000)
        form.addRow("采样率：", self.sr_combo)

        self.bit_combo = QComboBox()
        self.bit_combo.addItem("24-bit PCM 无损母带 (推荐，高动态精度)", 24)
        self.bit_combo.addItem("16-bit PCM CD 标准 (带 TPDF 抖动防量化失真)", 16)
        form.addRow("位深度：", self.bit_combo)

        self.cb_stems = QCheckBox("同时导出分轨无损 WAV (Stems，方便后续二次混音)")
        self.cb_stems.setChecked(False)
        form.addRow("", self.cb_stems)

        self.cb_midi = QCheckBox("同时导出标准多轨 MIDI (.mid，可导入 FL Studio / Logic / Cubase)")
        self.cb_midi.setChecked(True)
        form.addRow("", self.cb_midi)
        lay.addLayout(form)

        # Progress & Loudness Report Box
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        lay.addWidget(self.pbar)

        self.status_lbl = QLabel("就绪：点击下方按钮开始离线高保真母带渲染。")
        self.status_lbl.setStyleSheet("color: #79C0FF;")
        lay.addWidget(self.status_lbl)

        self.report_box = QGroupBox("发行母带质检报告 (ITU-R BS.1770)")
        r_lay = QVBoxLayout(self.report_box)
        self.report_lbl = QLabel("导出完成后将显示精准响度 (LUFS)、真峰值 (dBTP) 与削波检测结果。")
        self.report_lbl.setWordWrap(True)
        r_lay.addWidget(self.report_lbl)
        lay.addWidget(self.report_box)

        btns = QHBoxLayout()
        self.btn_open_dir = QPushButton("打开导出目录")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_folder)
        btns.addWidget(self.btn_open_dir)

        btns.addStretch(1)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.reject)
        btns.addWidget(btn_close)

        self.btn_export = QPushButton("开始渲染并导出无损母带")
        self.btn_export.setObjectName("SuccessBtn")
        self.btn_export.clicked.connect(self._start_export)
        btns.addWidget(self.btn_export)
        lay.addLayout(btns)

    def _browse_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择导出文件夹", self.dir_edit.text())
        if folder:
            self.dir_edit.setText(folder)

    def _start_export(self) -> None:
        self.btn_export.setEnabled(False)
        self.pbar.setValue(0)
        out_dir = Path(self.dir_edit.text().strip() or "exports")
        self.worker = ExportWorker(
            engine=self.engine,
            project=self.project,
            out_dir=out_dir,
            sr=int(self.sr_combo.currentData()),
            bit_depth=int(self.bit_combo.currentData()),
            do_stems=self.cb_stems.isChecked(),
            do_midi=self.cb_midi.isChecked(),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_done)
        self.worker.failed.connect(self._on_fail)
        self.worker.start()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.pbar.setValue(pct)
        self.status_lbl.setText(msg)

    def _on_done(self, report: LoudnessReport, out_dir: str) -> None:
        self.btn_export.setEnabled(True)
        self.last_out_dir = out_dir
        self.btn_open_dir.setEnabled(True)
        badge = "✅ 已通过流媒体平台发行标准检测" if report.streaming_ready else "⚠️ 请留意响度/峰值提示"
        self.report_lbl.setText(
            f"{badge}\n"
            f"• 综合响度 (Integrated Loudness)：{report.integrated_lufs:.2f} LUFS\n"
            f"• 4倍过采样真峰值 (True Peak)：{report.true_peak_dbtp:.2f} dBTP\n"
            f"• 动态余量 (Crest Factor)：{report.crest_factor_db:.1f} dB  |  削波采样点：{report.clipping_samples}\n"
            f"• 成品时长：{report.duration_sec:.2f} 秒\n"
            f"• 结论：{report.summary}"
        )

    def _on_fail(self, err: str) -> None:
        self.btn_export.setEnabled(True)
        self.status_lbl.setText(f"导出失败：{err}")

    def _open_folder(self) -> None:
        if self.last_out_dir and os.path.isdir(self.last_out_dir):
            os.startfile(self.last_out_dir)
