"""Studio Mixer Console (per-track 3-band EQ, Reverb/Delay sends, Pan, Volume) & Mastering Rack."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..dsp.effects import LoudnessReport
from ..models import Project, Track


class ChannelStrip(QFrame):
    """Vertical studio mixer channel strip for one track."""

    changed = Signal()

    def __init__(self, track: Track, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.track = track
        self.setObjectName("PanelCard")
        self.setFixedWidth(156)
        self.setStyleSheet(
            f"QFrame#PanelCard {{ background-color: #161B22; border: 1px solid #283141; "
            f"border-top: 4px solid {track.color}; border-radius: 7px; }}"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        title = QLabel(track.name)
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: bold; color: #F0F6FC; background: transparent; border: none;")
        lay.addWidget(title)

        def add_slider(label_txt: str, lo: int, hi: int, val: int, unit: str, setter):
            row = QHBoxLayout()
            l1 = QLabel(label_txt)
            l1.setStyleSheet("color: #8B949E; font-size: 11px; background: transparent; border: none;")
            v_lbl = QLabel(f"{val}{unit}")
            v_lbl.setStyleSheet("color: #79C0FF; font-size: 11px; background: transparent; border: none;")
            row.addWidget(l1)
            row.addStretch(1)
            row.addWidget(v_lbl)
            lay.addLayout(row)

            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(val)

            def _on_val(v: int):
                v_lbl.setText(f"{v}{unit}")
                setter(v)
                self.changed.emit()

            sl.valueChanged.connect(_on_val)
            lay.addWidget(sl)

        add_slider("低频 EQ", -12, 12, int(round(track.eq.low_gain_db)), "dB", lambda v: setattr(track.eq, "low_gain_db", float(v)))
        add_slider("中频 EQ", -12, 12, int(round(track.eq.mid_gain_db)), "dB", lambda v: setattr(track.eq, "mid_gain_db", float(v)))
        add_slider("高频 EQ", -12, 12, int(round(track.eq.high_gain_db)), "dB", lambda v: setattr(track.eq, "high_gain_db", float(v)))
        add_slider("混响发送", 0, 100, int(round(track.reverb_send * 100)), "%", lambda v: setattr(track, "reverb_send", v / 100.0))
        add_slider("延迟发送", 0, 100, int(round(track.delay_send * 100)), "%", lambda v: setattr(track, "delay_send", v / 100.0))
        add_slider("声像 Pan", -100, 100, int(round(track.pan * 100)), "", lambda v: setattr(track, "pan", v / 100.0))
        add_slider("音量 Vol", -24, 6, int(round(track.volume_db)), "dB", lambda v: setattr(track, "volume_db", float(v)))
        lay.addStretch(1)


class MixerPanel(QWidget):
    """Complete Mixer Console + Master Effects & Mastering Rack."""

    mixer_changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.project: Optional[Project] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Top: Per-track Channel Strips
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.strip_host = QWidget()
        self.strip_layout = QHBoxLayout(self.strip_host)
        self.strip_layout.setContentsMargins(0, 0, 0, 0)
        self.strip_layout.setSpacing(10)
        self.strip_layout.addStretch(1)
        self.scroll.setWidget(self.strip_host)
        root.addWidget(self.scroll, 1)

        # Bottom: Master Effects + Mastering Rack + Loudness Readout
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        # Spatial FX Box
        fx_box = QGroupBox("空间效果总线 (音乐厅卷积混响 + 乒乓延迟)")
        fx_grid = QGridLayout(fx_box)
        fx_grid.setSpacing(8)
        self.sl_room = self._make_param(fx_grid, 0, "大厅空间大小", 20, 95, 72, "%", self._on_master_ui)
        self.sl_damp = self._make_param(fx_grid, 1, "高频吸收阻尼", 10, 90, 42, "%", self._on_master_ui)
        self.sl_wet = self._make_param(fx_grid, 2, "混响湿声比例", 0, 80, 30, "%", self._on_master_ui)
        self.sl_dfb = self._make_param(fx_grid, 3, "延迟反馈次数", 0, 70, 30, "%", self._on_master_ui)
        bottom.addWidget(fx_box, 1)

        # Mastering Box
        m_box = QGroupBox("发行级母带处理器 (Mastering Rack)")
        m_grid = QGridLayout(m_box)
        m_grid.setSpacing(8)
        self.cb_master = QCheckBox("启用母带响度校准与真峰值防爆音限幅")
        self.cb_master.setChecked(True)
        self.cb_master.toggled.connect(self._on_master_ui)
        m_grid.addWidget(self.cb_master, 0, 0, 1, 3)

        self.sl_width = self._make_param(m_grid, 1, "立体声宽度", 60, 150, 110, "%", self._on_master_ui)
        self.sl_comp = self._make_param(m_grid, 2, "总线胶水压缩", 0, 100, 30, "%", self._on_master_ui)
        self.sl_warmth = self._make_param(m_grid, 3, "模拟磁带温暖度", 0, 100, 38, "%", self._on_master_ui)
        self.sl_rubato = self._make_param(m_grid, 4, "弹性速度 Rubato", 0, 100, 48, "%", self._on_master_ui)

        m_grid.addWidget(QLabel("流媒体目标响度:"), 5, 0)
        self.lufs_combo = QComboBox()
        self.lufs_combo.addItem("-14.0 LUFS (网易云 / QQ音乐 / Spotify 标准)", -14.0)
        self.lufs_combo.addItem("-16.0 LUFS (Apple Music / 轻音乐高动态)", -16.0)
        self.lufs_combo.addItem("-12.0 LUFS (史诗管弦乐 / 强冲击感)", -12.0)
        self.lufs_combo.currentIndexChanged.connect(self._on_master_ui)
        m_grid.addWidget(self.lufs_combo, 5, 1, 1, 2)
        bottom.addWidget(m_box, 1)

        # Loudness Report Card
        rep_box = QGroupBox("最近一次渲染响度质检")
        rep_lay = QVBoxLayout(rep_box)
        self.lufs_lbl = QLabel("综合响度：-- LUFS\n真峰值：-- dBTP\n动态余量：-- dB\n状态：点击顶部「播放/渲染」后更新")
        self.lufs_lbl.setStyleSheet("font-family: Consolas, Microsoft YaHei UI; color: #C9D1D9; line-height: 1.5;")
        rep_lay.addWidget(self.lufs_lbl)
        bottom.addWidget(rep_box, 1)

        root.addLayout(bottom)
        self._block_master = False

    def _make_param(self, grid: QGridLayout, row: int, name: str, lo: int, hi: int, val: int, unit: str, cb):
        grid.addWidget(QLabel(name), row, 0)
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        v_lbl = QLabel(f"{val}{unit}")
        v_lbl.setFixedWidth(44)
        v_lbl.setStyleSheet("color: #79C0FF;")

        def _upd(v: int):
            v_lbl.setText(f"{v}{unit}")
            cb()

        sl.valueChanged.connect(_upd)
        grid.addWidget(sl, row, 1)
        grid.addWidget(v_lbl, row, 2)
        return sl

    def set_project(self, project: Project) -> None:
        self.project = project
        self.refresh()

    def refresh(self) -> None:
        while self.strip_layout.count():
            item = self.strip_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if self.project is None:
            return
        for tr in self.project.tracks:
            strip = ChannelStrip(tr)
            strip.changed.connect(self.mixer_changed.emit)
            self.strip_layout.addWidget(strip)
        self.strip_layout.addStretch(1)

        # Sync master sliders
        self._block_master = True
        m = self.project.master
        self.sl_room.setValue(int(round(m.reverb_room_size * 100)))
        self.sl_damp.setValue(int(round(m.reverb_damping * 100)))
        self.sl_wet.setValue(int(round(m.reverb_wet * 100)))
        self.sl_dfb.setValue(int(round(m.delay_feedback * 100)))
        self.sl_width.setValue(int(round(m.stereo_width * 100)))
        self.sl_comp.setValue(int(round(m.comp_amount * 100)))
        self.sl_warmth.setValue(int(round(getattr(m, "analog_warmth", 0.38) * 100)))
        self.sl_rubato.setValue(int(round(getattr(m, "rubato_amount", 0.45) * 100)))
        self.cb_master.setChecked(m.enable_mastering)
        for i in range(self.lufs_combo.count()):
            if abs(float(self.lufs_combo.itemData(i)) - m.target_lufs) < 0.5:
                self.lufs_combo.setCurrentIndex(i)
                break
        self._block_master = False

    def _on_master_ui(self) -> None:
        if self._block_master or self.project is None:
            return
        m = self.project.master
        m.reverb_room_size = self.sl_room.value() / 100.0
        m.reverb_damping = self.sl_damp.value() / 100.0
        m.reverb_wet = self.sl_wet.value() / 100.0
        m.delay_feedback = self.sl_dfb.value() / 100.0
        m.stereo_width = self.sl_width.value() / 100.0
        m.comp_amount = self.sl_comp.value() / 100.0
        m.analog_warmth = self.sl_warmth.value() / 100.0
        m.rubato_amount = self.sl_rubato.value() / 100.0
        m.enable_mastering = self.cb_master.isChecked()
        m.target_lufs = float(self.lufs_combo.currentData())
        self.mixer_changed.emit()

    def update_loudness_report(self, report: LoudnessReport) -> None:
        badge = "✅ 已达发行标准" if report.streaming_ready else "⚠️ 建议调整"
        self.lufs_lbl.setText(
            f"综合响度：{report.integrated_lufs:.1f} LUFS\n"
            f"真峰值：{report.true_peak_dbtp:.2f} dBTP\n"
            f"动态余量：{report.crest_factor_db:.1f} dB  |  时长：{report.duration_sec:.1f}s\n"
            f"状态：{badge}"
        )
