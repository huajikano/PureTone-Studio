"""Main Workstation Window for PureTone Studio (清音工坊)."""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __app_name__, __version__
from ..dsp.effects import LoudnessReport
from ..dsp.engine import AudioEngine
from ..midi_io import export_midi, import_midi
from ..midi_live import LiveMidiRecorder, MidiInputManager
from ..models import Project
from ..theory import (
    NOTE_NAMES_ZH,
    SCALES,
    STYLES,
    generate_project,
    regenerate_accompaniment_only,
    regenerate_melody_only,
)
from .ai_studio_panel import AIAutoStudioPanel
from .chord_editor import ChordEditorPanel
from .export_dialog import ExportDialog
from .generator_dialog import GeneratorDialog
from .mixer_panel import MixerPanel
from .piano_roll import PianoRollWidget
from .storyboard_panel import StoryboardPanel
from .track_panel import TrackPanel

# Computer keyboard -> MIDI note mapping (2 octaves C4..B5)
PC_KEY_MIDI = {
    Qt.Key.Key_Z: 60,  # C4
    Qt.Key.Key_S: 61,
    Qt.Key.Key_X: 62,  # D4
    Qt.Key.Key_D: 63,
    Qt.Key.Key_C: 64,  # E4
    Qt.Key.Key_V: 65,  # F4
    Qt.Key.Key_G: 66,
    Qt.Key.Key_B: 67,  # G4
    Qt.Key.Key_H: 68,
    Qt.Key.Key_N: 69,  # A4
    Qt.Key.Key_J: 70,
    Qt.Key.Key_M: 71,  # B4
    Qt.Key.Key_Q: 72,  # C5
    Qt.Key.Key_2: 73,
    Qt.Key.Key_W: 74,  # D5
    Qt.Key.Key_3: 75,
    Qt.Key.Key_E: 76,  # E5
    Qt.Key.Key_R: 77,  # F5
    Qt.Key.Key_5: 78,
    Qt.Key.Key_T: 79,  # G5
    Qt.Key.Key_6: 80,
    Qt.Key.Key_Y: 81,  # A5
    Qt.Key.Key_7: 82,
    Qt.Key.Key_U: 83,  # B5
}

GUIDE_HTML = """
<div style="color:#E6EDF3; line-height:1.75; padding:14px; font-family:'Microsoft YaHei UI',sans-serif;">
  <h2 style="color:#58A6FF;">🎵 清音工坊 (PureTone Studio v2.0) · 大师级纯音乐创作与发歌全流程指南</h2>
  <p style="color:#8B949E;">本软件完全离线运行，对标<b>坂本龙一 / 久石让 / Einaudi / 国风大师 / 汉斯·季默</b>纯音乐制作标准，内置 <b>13 种声学物理建模乐器</b>、<b>延音踏板共鸣</b>、<b>弹性速度 Rubato</b> 与 <b>模拟磁带母带链</b>，作品 100% 归你本人版权所有。</p>

  <h3 style="color:#79C0FF;">第一步：快速建立大师级原创骨架</h3>
  <ol>
    <li>点击顶部紫色的 <b>「✨ 智能编曲向导」</b>，在 <b>5 大大师风格</b>（坂本龙一新古典 / 久石让治愈钢琴 / Einaudi 极简推进 / 国风二胡竹笛古筝 / 汉斯·季默管风琴史诗）中选择调式、下行斜线和弦/离调借用和弦进行与曲式结构。</li>
    <li>可以反复点 <b>「换个灵感种子」</b>，也可以在顶部菜单 <b>「风格模板示例」</b> 一键试听 5 首不同风格的示范工程。</li>
  </ol>

  <h3 style="color:#79C0FF;">第二步：在钢琴卷帘中深度原创与人性化打磨</h3>
  <ul>
    <li><b>防跑调秘诀</b>：保持勾选 <b>「调内音高亮/锁音」</b>，背景高亮行全是调内音（古风五声音阶尤为好用），随便点都不会跑调！</li>
    <li><b>延音踏板与呼吸感</b>：左侧每个音轨右侧的 <b>「延」</b> 按钮可一键开关<b>小节同步延音踏板</b>（钢琴/古筝推荐开启），让音符自然融成一片和声云雾。</li>
    <li><b>画出力度起伏</b>：在底部 <b>「力度 Vel」</b> 区域按住拖动，给副歌高潮推高力度、给句尾渐弱，立刻告别“电子机械感”。</li>
    <li><b>电脑键盘试弹</b>：直接按键盘 <code>Z-M</code>（中音区）或 <code>Q-U</code>（高音区）即时试听当前音轨音色（如柔音毛毡钢琴、独奏小提琴、二胡、大教堂管风琴）找灵感。</li>
  </ul>

  <h3 style="color:#79C0FF;">第三步：进阶升级音色（可选外部 SoundFont .sf2 真实采样库）</h3>
  <p>本软件内置了 13 种物理建模/声学乐器（含双阶段共鸣钢琴、带真实滑音与弓压呼吸的独奏小提琴/二胡、大教堂管风琴、古筝刮奏、竹笛等）。若希望进一步叠加录音棚多采样音色，点击左侧 <b>「+ SF2音色」</b> 导入任意免版税/开源 <code>.sf2</code> 文件即可调用！</p>

  <h3 style="color:#79C0FF;">第四步：混音、Rubato 弹性速度与母带质检</h3>
  <ul>
    <li>切换到 <b>「🎚️ 混音台与母带处理」</b> 标签页，调节 <b>「弹性速度 Rubato」</b>（自动为乐句换气与尾奏加入自然渐慢 Ritardando）和 <b>「模拟磁带温暖度」</b>，并用 3 段 EQ 与声像 Pan 拉开独奏近场与弦乐远场的舞台纵深。</li>
    <li>保持开启 <b>「发行级母带处理器」</b>，目标响度默认 <b>-14.0 LUFS</b>（网易云音乐、QQ音乐、Spotify 通用流媒体标准），真峰值限幅在 <b>-1.0 dBTP</b> 以防平台转码爆音。</li>
  </ul>

  <h3 style="color:#3FB950;">第五步：导出无损母带并发布你的歌曲</h3>
  <ol>
    <li>点击右上角绿色 <b>「💿 发行级导出」</b>，选择 <b>44,100 Hz / 24-bit 无损 WAV</b>（同时建议勾选导出 MIDI 存档备份）。</li>
    <li>确认质检报告显示 <b>✅ 已通过流媒体平台发行标准检测</b>（零削波、响度达标）。</li>
    <li><b>上传发行渠道</b>：
      <ul>
        <li>国内平台：注册 <b>网易云音乐人</b>、<b>腾讯音乐人</b>（覆盖 QQ 音乐/酷狗/酷我）、<b>汽水音乐人</b>，上传无损 WAV + 3000×3000px 原创封面，选择曲风「纯音乐 / 轻音乐 / 国风 / 影视配乐」。</li>
        <li>全球发行：可通过 DistroKid / TuneCore / SoundOn 一键分发到 Spotify、Apple Music、YouTube Music。</li>
      </ul>
    </li>
  </ol>
</div>
"""


class RenderPreviewWorker(QThread):
    progress = Signal(int, str)
    rendered = Signal(object, object)  # np.ndarray, LoudnessReport
    failed = Signal(str)

    def __init__(self, engine: AudioEngine, project: Project, sr: int = 44100) -> None:
        super().__init__()
        self.engine = engine
        self.project = project
        self.sr = sr

    def run(self) -> None:
        try:
            audio, report, _ = self.engine.render_project(
                self.project,
                sr=self.sr,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                return_stems=False,
            )
            self.rendered.emit(audio, report)
        except Exception as exc:
            self.failed.emit(str(exc))


class SectionPreviewWorker(QThread):
    """Fast (~1s) background worker to render & preview ONLY the selected section."""

    rendered = Signal(object, object, float)  # np.ndarray, RubatoTimeMap, start_beat
    failed = Signal(str)

    def __init__(self, engine: AudioEngine, project: Project, start_beat: float, end_beat: float) -> None:
        super().__init__()
        self.engine = engine
        self.project = project
        self.start_beat = start_beat
        self.end_beat = end_beat

    def run(self) -> None:
        try:
            audio, tmap = self.engine.render_section_preview(
                self.project, self.start_beat, self.end_beat, sr=44100
            )
            self.rendered.emit(audio, tmap, self.start_beat)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main desktop window of PureTone Studio."""

    def __init__(self, base_dir: Path) -> None:
        super().__init__()
        self.base_dir = base_dir
        self.soundfonts_dir = base_dir / "soundfonts"
        self.projects_dir = base_dir / "projects"
        self.exports_dir = base_dir / "exports"
        for d in (self.soundfonts_dir, self.projects_dir, self.exports_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.engine = AudioEngine(self.soundfonts_dir)
        self.midi_in = MidiInputManager(self)
        self.midi_in.note_on.connect(self._on_live_note_on)
        self.midi_in.note_off.connect(self._on_live_note_off)
        self.midi_in.sustain_changed.connect(self._on_live_sustain)
        self.midi_in.device_error.connect(lambda err: self.status_bar.showMessage(f"MIDI 设备连接提示：{err}"))
        self.recorder = LiveMidiRecorder()
        self.project: Project = generate_project(style="sakamoto_neoclassical", seed=202612)
        self.current_project_path: Optional[Path] = None

        self._rendered_audio: Optional[np.ndarray] = None
        self._audio_dirty: bool = True
        self._render_worker: Optional[RenderPreviewWorker] = None
        self._sec_worker: Optional[SectionPreviewWorker] = None
        self._sec_preview_offset_beat: float = 0.0
        self._selected_section_idx: int = 0
        self._section_btns: List[QPushButton] = []
        self._play_after_render: bool = False
        self._pending_start_beat: float = 0.0
        self._syncing_ui: bool = False

        self.setWindowTitle(f"{__app_name__} v{__version__}")
        self.resize(1380, 860)

        self._build_menu()
        self._build_ui()
        self._scan_sf2()
        self._refresh_midi_devices()
        self._bind_project(self.project)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._play_timer.start()

    def _build_menu(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("文件(&F)")
        act_new = QAction("新建空白工程", self)
        act_new.triggered.connect(self._new_blank_project)
        file_menu.addAction(act_new)

        act_gen = QAction("智能编曲向导...", self)
        act_gen.setShortcut("Ctrl+G")
        act_gen.triggered.connect(self._open_generator)
        file_menu.addAction(act_gen)

        file_menu.addSeparator()
        act_open = QAction("打开工程 (.ptproj)...", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._open_project)
        file_menu.addAction(act_open)

        act_save = QAction("保存工程 (.ptproj)", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self._save_project)
        file_menu.addAction(act_save)

        file_menu.addSeparator()
        act_imp_midi = QAction("导入 MIDI 文件 (.mid)...", self)
        act_imp_midi.triggered.connect(self._import_midi_file)
        file_menu.addAction(act_imp_midi)

        act_exp_midi = QAction("导出多轨 MIDI (.mid)...", self)
        act_exp_midi.triggered.connect(self._export_midi_file)
        file_menu.addAction(act_exp_midi)

        act_exp_wav = QAction("发行级无损母带导出 (WAV)...", self)
        act_exp_wav.setShortcut("Ctrl+E")
        act_exp_wav.triggered.connect(self._open_export_dialog)
        file_menu.addAction(act_exp_wav)

        # Quick Style Templates Menu
        tpl_menu = mb.addMenu("风格模板示例(&T)")
        for style_id, label, seed in [
            ("sakamoto_neoclassical", "🎹 坂本龙一新古典示例：《冬日雨迹》", 202612),
            ("healing_piano", "🌸 久石让治愈钢琴示例：《夏末微风》", 202607),
            ("einaudi_minimal", "🌅 Einaudi 极简推进示例：《晨曦微光》", 309112),
            ("guofeng", "🏮 国风大师民乐示例：《烟雨青瓷》", 884801),
            ("cinematic", "🎻 汉斯·季默管风琴史诗示例：《星海彼岸》", 512026),
        ]:
            act = QAction(label, self)
            act.triggered.connect(lambda _=False, s=style_id, sd=seed: self._load_style_template(s, sd))
            tpl_menu.addAction(act)

        sf_menu = mb.addMenu("音色库(&S)")
        act_sf = QAction("导入外部 SoundFont (.sf2) 音色库...", self)
        act_sf.triggered.connect(self._import_sf2)
        sf_menu.addAction(act_sf)

        act_rescan = QAction("重新扫描 soundfonts/ 目录", self)
        act_rescan.triggered.connect(self._scan_sf2)
        sf_menu.addAction(act_rescan)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # ---------- Mode Switcher + Clean Single-Row Top Header ----------
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(14, 8, 14, 8)
        tb.setSpacing(10)

        self.brand_lbl = QLabel("🎵 清音工坊 · AI 全自动纯音乐工坊")
        self.brand_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #F0F6FC; background: transparent; border: none;")
        tb.addWidget(self.brand_lbl)

        # Pro-mode metadata controls grouped in a clean container (hidden in Simple AI Mode!)
        self.pro_meta_bar = QWidget()
        self.pro_meta_bar.setStyleSheet("background: transparent;")
        pm = QHBoxLayout(self.pro_meta_bar)
        pm.setContentsMargins(0, 0, 0, 0)
        pm.setSpacing(8)

        self.title_edit = QLineEdit()
        self.title_edit.setFixedWidth(200)
        self.title_edit.setPlaceholderText("作品标题")
        self.title_edit.textChanged.connect(self._on_meta_changed)
        pm.addWidget(self.title_edit)

        pm.addWidget(QLabel("速度:"))
        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(40, 180)
        self.bpm_spin.setSuffix(" BPM")
        self.bpm_spin.setFixedWidth(86)
        self.bpm_spin.valueChanged.connect(self._on_meta_changed)
        pm.addWidget(self.bpm_spin)

        pm.addWidget(QLabel("拍号:"))
        self.meter_combo = QComboBox()
        self.meter_combo.addItem("4/4", (4, 4))
        self.meter_combo.addItem("3/4", (3, 4))
        self.meter_combo.addItem("6/8", (6, 8))
        self.meter_combo.setFixedWidth(62)
        self.meter_combo.currentIndexChanged.connect(self._on_meta_changed)
        pm.addWidget(self.meter_combo)

        pm.addWidget(QLabel("调性:"))
        self.root_combo = QComboBox()
        for i, nm in enumerate(NOTE_NAMES_ZH):
            self.root_combo.addItem(nm, i)
        self.root_combo.setFixedWidth(72)
        self.root_combo.currentIndexChanged.connect(self._on_meta_changed)
        pm.addWidget(self.root_combo)

        self.scale_combo = QComboBox()
        for k, (lbl, _) in SCALES.items():
            self.scale_combo.addItem(lbl.split("(")[0].strip(), k)
        self.scale_combo.setFixedWidth(116)
        self.scale_combo.currentIndexChanged.connect(self._on_meta_changed)
        pm.addWidget(self.scale_combo)

        btn_gen = QPushButton("✨ 自由创作台")
        btn_gen.setObjectName("AccentBtn")
        btn_gen.clicked.connect(self._open_generator)
        pm.addWidget(btn_gen)

        btn_export = QPushButton("💿 发行级导出")
        btn_export.setObjectName("SuccessBtn")
        btn_export.clicked.connect(self._open_export_dialog)
        pm.addWidget(btn_export)

        tb.addWidget(self.pro_meta_bar)
        tb.addStretch(1)

        self.sf2_badge = QLabel("🎻 音色引擎检测中...")
        self.sf2_badge.setStyleSheet("color: #3FB950; font-size: 12px; font-weight: 500; padding: 0 6px;")
        tb.addWidget(self.sf2_badge)

        self.btn_mode_switch = QPushButton("🎛️ 切换到专业精细编辑模式")
        self.btn_mode_switch.setToolTip("在「极简 AI 一键全自动模式」和「专业多轨 DAW 精细编辑模式」之间自由切换")
        self.btn_mode_switch.clicked.connect(self._toggle_studio_mode)
        tb.addWidget(self.btn_mode_switch)

        main_lay.addWidget(top_bar)

        # ---------- Dual-Mode Stacked Workspace (Page 0 = Simple AI Auto Mode, Page 1 = Pro DAW) ----------
        self.mode_stack = QStackedWidget()

        # Page 0: Ultra-Simple 3-Step AI Distillation & Zero-Intervention Auto Mode
        self.ai_studio = AIAutoStudioPanel(self.engine, self.exports_dir, self.projects_dir)
        self.ai_studio.open_in_pro_daw.connect(self._open_ai_project_in_pro)
        self.ai_studio.status_message.connect(lambda m: self.status_bar.showMessage(m))
        self.mode_stack.addWidget(self.ai_studio)

        # Page 1: Full Pro DAW Workspace (TrackPanel + Tabs + Bottom Transport Dock)
        pro_page = QWidget()
        pro_lay = QVBoxLayout(pro_page)
        pro_lay.setContentsMargins(0, 0, 0, 0)
        pro_lay.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.track_panel = TrackPanel()
        self.track_panel.track_selected.connect(self._on_track_selected)
        self.track_panel.project_modified.connect(self._mark_dirty)
        self.track_panel.import_sf2_requested.connect(self._import_sf2)
        splitter.addWidget(self.track_panel)

        self.tabs = QTabWidget()
        self.storyboard_panel = StoryboardPanel()
        self.storyboard_panel.storyboard_composed.connect(self._on_storyboard_composed)
        self.storyboard_panel.section_preview_requested.connect(self._preview_section_by_idx)
        self.storyboard_panel.project_meta_updated.connect(self._sync_header_from_project)
        self.tabs.addTab(self.storyboard_panel, "🎬 自由意象分镜")

        # Piano Roll tab with compact Section Navigation Pills built cleanly into the top
        pr_page = QWidget()
        pr_lay = QVBoxLayout(pr_page)
        pr_lay.setContentsMargins(0, 4, 0, 0)
        pr_lay.setSpacing(4)
        self.sec_row = QHBoxLayout()
        self.sec_row.setContentsMargins(10, 2, 10, 2)
        self.sec_row.setSpacing(6)
        sec_hint = QLabel("段落快跳:")
        sec_hint.setStyleSheet("color: #8B949E; font-size: 12px;")
        self.sec_row.addWidget(sec_hint)
        self.sec_pill_container = QHBoxLayout()
        self.sec_pill_container.setSpacing(6)
        self.sec_row.addLayout(self.sec_pill_container)
        self.sec_row.addStretch(1)
        pr_lay.addLayout(self.sec_row)

        self.piano_roll = PianoRollWidget()
        self.piano_roll.notes_changed.connect(self._on_notes_changed)
        self.piano_roll.audition_requested.connect(self._audition_pitch)
        self.piano_roll.playhead_seek.connect(self._on_seek)
        pr_lay.addWidget(self.piano_roll, 1)
        self.tabs.addTab(pr_page, "🎹 钢琴卷帘")

        self.chord_editor = ChordEditorPanel()
        self.chord_editor.chord_audition.connect(self._audition_chord)
        self.chord_editor.chords_applied.connect(self._on_chords_applied)
        self.chord_editor.section_preview_requested.connect(self._preview_section_by_idx)
        self.tabs.addTab(self.chord_editor, "🎼 和弦编辑器")

        self.mixer_panel = MixerPanel()
        self.mixer_panel.mixer_changed.connect(self._mark_dirty)
        self.tabs.addTab(self.mixer_panel, "🎚️ 混音台与母带")

        guide = QTextBrowser()
        guide.setHtml(GUIDE_HTML)
        guide.setStyleSheet("border: none; background-color: #0E121A;")
        self.tabs.addTab(guide, "📖 发歌指南")

        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        pro_lay.addWidget(splitter, 1)

        # ---------- Modern Bottom Studio Transport & Live Recording Dock ----------
        dock = QFrame()
        dock.setObjectName("TransportDock")
        dk = QHBoxLayout(dock)
        dk.setContentsMargins(14, 7, 14, 7)
        dk.setSpacing(8)

        self.btn_play = QPushButton("▶ 播放整曲")
        self.btn_play.setObjectName("PrimaryBtn")
        self.btn_play.setMinimumWidth(104)
        self.btn_play.clicked.connect(self._toggle_play)
        dk.addWidget(self.btn_play)

        self.btn_sec_preview = QPushButton("⚡ 试听本段")
        self.btn_sec_preview.setObjectName("SuccessBtn")
        self.btn_sec_preview.setToolTip("只渲染当前选中段落（约 1–2 秒立即出声），无需等整曲渲染！")
        self.btn_sec_preview.clicked.connect(self._preview_selected_section)
        dk.addWidget(self.btn_sec_preview)

        self.btn_stop = QPushButton("■ 停止")
        self.btn_stop.clicked.connect(self._stop_playback)
        dk.addWidget(self.btn_stop)

        self.btn_rec = QPushButton("🔴 录音")
        self.btn_rec.setCheckable(True)
        self.btn_rec.setToolTip("实时录制外接 USB MIDI 键盘或电脑键盘 (Z-M / Q-U) 到当前选中音轨，带 1 小节预备拍！")
        self.btn_rec.setStyleSheet(
            "QPushButton:checked { background-color: #DA3633; border-color: #FF7B72; color: #FFFFFF; font-weight: bold; }"
        )
        self.btn_rec.clicked.connect(self._toggle_record)
        dk.addWidget(self.btn_rec)

        self.btn_metro = QPushButton("🔔")
        self.btn_metro.setCheckable(True)
        self.btn_metro.setChecked(True)
        self.btn_metro.setFixedWidth(34)
        self.btn_metro.setToolTip("录音节拍器开关")
        dk.addWidget(self.btn_metro)

        self.btn_loop = QPushButton("🔁")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setFixedWidth(34)
        self.btn_loop.setToolTip("循环播放开关")
        dk.addWidget(self.btn_loop)

        self.clock_lbl = QLabel("01:1  |  00:00.0")
        self.clock_lbl.setObjectName("ClockLabel")
        self.clock_lbl.setFixedWidth(142)
        self.clock_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dk.addWidget(self.clock_lbl)

        # Quick Inspiration Buttons
        btn_new_mel = QPushButton("🎲 换旋律")
        btn_new_mel.setToolTip("保留当前和弦与伴奏，用无模板程序化引擎重生成一段全新旋律")
        btn_new_mel.clicked.connect(self._on_regen_melody)
        dk.addWidget(btn_new_mel)

        btn_new_acc = QPushButton("🎹 换伴奏")
        btn_new_acc.setToolTip("保留主旋律，换一组新的和弦进行与伴奏织体")
        btn_new_acc.clicked.connect(self._on_regen_accomp)
        dk.addWidget(btn_new_acc)

        dk.addStretch(1)

        midi_lbl = QLabel("MIDI:")
        midi_lbl.setStyleSheet("color: #8B949E; font-size: 12px;")
        dk.addWidget(midi_lbl)

        self.midi_combo = QComboBox()
        self.midi_combo.setMinimumWidth(160)
        self.midi_combo.setToolTip("选择外接 USB MIDI 键盘 / 电钢琴；未接外设时用电脑键盘 Z-M / Q-U 同样支持录音")
        self.midi_combo.currentIndexChanged.connect(self._on_midi_device_changed)
        dk.addWidget(self.midi_combo)

        btn_midi_ref = QPushButton("刷新")
        btn_midi_ref.setStyleSheet("padding: 4px 8px; font-size: 12px;")
        btn_midi_ref.clicked.connect(self._refresh_midi_devices)
        dk.addWidget(btn_midi_ref)

        pro_lay.addWidget(dock)
        self.mode_stack.addWidget(pro_page)
        main_lay.addWidget(self.mode_stack, 1)

        # Default to Simple 3-Step AI Auto Mode (zero clutter!)
        self._set_studio_mode(pro_mode=False)

        # ---------- Status Bar ----------
        self.status_bar = self.statusBar()
        self.status_pbar = QProgressBar()
        self.status_pbar.setFixedWidth(180)
        self.status_pbar.setRange(0, 100)
        self.status_pbar.setVisible(False)
        self.status_bar.addPermanentWidget(self.status_pbar)
        self.status_bar.showMessage("🤖 极简 AI 全自动模式就绪：拖入任意参考歌曲，即可自动蒸馏 DNA 并一键全自动出歌！")

    def _set_studio_mode(self, pro_mode: bool) -> None:
        self.mode_stack.setCurrentIndex(1 if pro_mode else 0)
        self.pro_meta_bar.setVisible(pro_mode)
        self.brand_lbl.setVisible(not pro_mode)
        if pro_mode:
            self.btn_mode_switch.setText("🤖 返回极简 AI 一键模式")
        else:
            self.btn_mode_switch.setText("🎛️ 切换到专业精细编辑模式")

    def _toggle_studio_mode(self) -> None:
        self._set_studio_mode(pro_mode=(self.mode_stack.currentIndex() == 0))

    def _open_ai_project_in_pro(self, proj: Project) -> None:
        self.current_project_path = None
        self._bind_project(proj)
        self._set_studio_mode(pro_mode=True)
        self.status_bar.showMessage(f"🎛️ 已在专业工作台打开 AI 作品《{proj.title}》，可自由精修任意音符、和弦或混音！")

    def _bind_project(self, project: Project) -> None:
        self.engine.stop_playback()
        self.project = project
        self._rendered_audio = None
        self._audio_dirty = True

        self._sync_header_from_project()

        self._selected_section_idx = min(1, max(0, len(project.sections) - 1))
        self._rebuild_section_pills()
        self.track_panel.set_project(project, 0)
        self.storyboard_panel.set_project(project)
        self.piano_roll.set_project(project, 0)
        self.chord_editor.set_project(project)
        self.mixer_panel.set_project(project)
        self._update_play_button()

    def _sync_header_from_project(self) -> None:
        self._syncing_ui = True
        self.title_edit.setText(self.project.title)
        self.bpm_spin.setValue(int(round(self.project.bpm)))
        m_idx = self.meter_combo.findData((self.project.time_sig_num, self.project.time_sig_den))
        self.meter_combo.setCurrentIndex(m_idx if m_idx >= 0 else 0)
        self.root_combo.setCurrentIndex(self.project.root_note % 12)
        s_idx = self.scale_combo.findData(self.project.scale_name)
        if s_idx >= 0:
            self.scale_combo.setCurrentIndex(s_idx)
        self._syncing_ui = False

    def _rebuild_section_pills(self) -> None:
        while self.sec_pill_container.count():
            item = self.sec_pill_container.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._section_btns = []
        for idx, sec in enumerate(self.project.sections):
            chords_preview = " · ".join(sec.chords[:4])
            btn = QPushButton(f"{sec.name} ({sec.bars}小节)")
            btn.setCheckable(True)
            btn.setChecked(idx == self._selected_section_idx)
            btn.setToolTip(f"第 {sec.start_bar + 1}–{sec.start_bar + sec.bars} 小节\n和弦: {chords_preview}\n点击跳转，再点「⚡ 极速试听本段」1秒试听！")
            btn.setStyleSheet(
                "QPushButton { padding: 4px 10px; font-size: 12px; border-radius: 5px; }"
                "QPushButton:checked { background-color: #1F6FEB; border-color: #79C0FF; color: #FFFFFF; font-weight: bold; }"
            )
            btn.clicked.connect(lambda _=False, i=idx: self._on_section_pill_clicked(i))
            self.sec_pill_container.addWidget(btn)
            self._section_btns.append(btn)

    def _on_section_pill_clicked(self, idx: int) -> None:
        self._selected_section_idx = idx
        for i, b in enumerate(self._section_btns):
            b.setChecked(i == idx)
        if 0 <= idx < len(self.project.sections):
            sec = self.project.sections[idx]
            start_beat = sec.start_bar * self.project.beats_per_bar
            self.piano_roll.scroll_to_beat(start_beat)
            self._pending_start_beat = start_beat
            self._update_clock(start_beat)
            self.status_bar.showMessage(
                f"已定位到「{sec.name}」（第 {sec.start_bar + 1}–{sec.start_bar + sec.bars} 小节）— 点击「⚡ 极速试听本段」约 1 秒即听！"
            )

    def _on_quick_style_switch(self) -> None:
        style_id = str(self.quick_style_combo.currentData())
        proj = generate_project(style=style_id, seed=random.randint(1000, 999999))
        self.current_project_path = None
        self._bind_project(proj)
        self.status_bar.showMessage(f"已一键切换为「{STYLES[style_id]['label']}」：《{proj.title}》，点击「⚡ 极速试听本段」立即试听！")

    def _on_regen_melody(self) -> None:
        regenerate_melody_only(self.project)
        self.track_panel.refresh()
        self.piano_roll.canvas.update()
        self.piano_roll._refresh_title()
        self._mark_dirty()
        self.status_bar.showMessage("🎲 已保留和弦与伴奏，重新生成了抓耳主旋律！点击「⚡ 极速试听本段」1秒试听。")

    def _on_regen_accomp(self) -> None:
        regenerate_accompaniment_only(self.project)
        self._rebuild_section_pills()
        self.storyboard_panel.refresh()
        self.chord_editor.refresh()
        self.track_panel.refresh()
        self.piano_roll.canvas.update()
        self._mark_dirty()
        self.status_bar.showMessage("🎹 已保留主旋律，换了一套全新和弦进行与伴奏织体！点击「⚡ 极速试听本段」试听。")

    def _on_regen_full(self) -> None:
        proj = generate_project(
            style=self.project.style,
            root_note=self.project.root_note,
            scale_name=self.project.scale_name,
            bpm=self.project.bpm,
            seed=random.randint(1000, 999999),
        )
        self.current_project_path = None
        self._bind_project(proj)
        self.status_bar.showMessage(f"🔄 已用新灵感种子重新生成《{proj.title}》！")

    def _preview_selected_section(self) -> None:
        if self._sec_worker is not None and self._sec_worker.isRunning():
            return
        self.engine.stop_playback()
        bpb = self.project.beats_per_bar
        if self.project.sections and 0 <= self._selected_section_idx < len(self.project.sections):
            sec = self.project.sections[self._selected_section_idx]
            start_beat = sec.start_bar * bpb
            end_beat = (sec.start_bar + sec.bars) * bpb
            sec_label = sec.name
        else:
            start_beat = max(0.0, self.piano_roll.canvas.playhead_beat)
            end_beat = min(self.project.total_beats(), start_beat + bpb * 4.0)
            sec_label = "当前 4 小节"

        self.piano_roll.scroll_to_beat(start_beat)
        self.btn_sec_preview.setEnabled(False)
        self.status_bar.showMessage(f"⚡ 正在极速渲染「{sec_label}」...")

        self._sec_worker = SectionPreviewWorker(self.engine, self.project, start_beat, end_beat)
        self._sec_worker.rendered.connect(self._on_sec_preview_done)
        self._sec_worker.failed.connect(self._on_sec_preview_fail)
        self._sec_worker.start()

    def _on_sec_preview_done(self, audio: np.ndarray, tmap, start_beat: float) -> None:
        self.btn_sec_preview.setEnabled(True)
        self._sec_preview_offset_beat = start_beat
        ok = self.engine.start_playback(
            audio, 44100, self.project.bpm, start_beat=0.0, loop=self.btn_loop.isChecked(), time_map=tmap
        )
        if ok:
            self.status_bar.showMessage("⚡ 正在播放选中段落（点击「■ 停止」或按空格暂停）")
        else:
            self.status_bar.showMessage("渲染完成（未检测到音频输出设备，可直接点击「发行级导出」生成 WAV）")
        self._update_play_button()

    def _on_sec_preview_fail(self, err: str) -> None:
        self.btn_sec_preview.setEnabled(True)
        self.status_bar.showMessage(f"段落试听失败：{err}")

    def _on_meta_changed(self) -> None:
        if self._syncing_ui:
            return
        self.project.title = self.title_edit.text().strip() or "未命名纯音乐"
        self.project.bpm = float(self.bpm_spin.value())
        ts = self.meter_combo.currentData()
        if isinstance(ts, tuple) and len(ts) == 2:
            self.project.time_sig_num, self.project.time_sig_den = ts
        self.project.root_note = int(self.root_combo.currentData())
        self.project.scale_name = str(self.scale_combo.currentData())
        self.piano_roll.canvas.update()
        self.storyboard_panel.refresh()
        self.chord_editor.refresh()
        self._mark_dirty()

    def _on_track_selected(self, idx: int) -> None:
        self.piano_roll.set_active_track(idx)

    def _on_notes_changed(self) -> None:
        self.track_panel.refresh()
        self.piano_roll._refresh_title()
        self._mark_dirty()

    def _mark_dirty(self) -> None:
        self._audio_dirty = True
        self._update_play_button()

    def _update_play_button(self) -> None:
        if self.engine.is_playing():
            self.btn_play.setText("⏸ 暂停")
        elif self._audio_dirty or self._rendered_audio is None:
            self.btn_play.setText("▶ 渲染并播放")
        else:
            self.btn_play.setText("▶ 播放试听")

    def _audition_pitch(self, pitch: int, velocity: int) -> None:
        tr = self.piano_roll.canvas.active_track()
        inst = tr.instrument if tr else "concert_piano"
        self.engine.audition_note(inst, pitch, velocity)

    def _audition_chord(self, pitches: list) -> None:
        self.engine.audition_chord("concert_piano", pitches, velocity=84)

    def _on_chords_applied(self) -> None:
        self._rebuild_section_pills()
        self.storyboard_panel.refresh()
        self.track_panel.refresh()
        self.piano_roll.canvas.update()
        self.piano_roll._refresh_title()
        self._mark_dirty()
        self.status_bar.showMessage("🎼 已按最新和弦进行重新编排全曲伴奏（主旋律已完整保留）！点击「⚡ 极速试听本段」立即听效果。")

    def _on_storyboard_composed(self, msg: str) -> None:
        self._rebuild_section_pills()
        self.chord_editor.refresh()
        self.track_panel.refresh()
        self.piano_roll.canvas._update_canvas_size()
        self.piano_roll.canvas.update()
        self.piano_roll._refresh_title()
        self._mark_dirty()
        self.status_bar.showMessage(msg)

    def _preview_section_by_idx(self, idx: int) -> None:
        self._on_section_pill_clicked(idx)
        self._preview_selected_section()

    # ---------- Live USB MIDI + PC Keyboard Recording ----------

    def _refresh_midi_devices(self) -> None:
        prev = self.midi_in.current_device
        self.midi_combo.blockSignals(True)
        self.midi_combo.clear()
        self.midi_combo.addItem("电脑键盘 Z-M / Q-U (未接外设)", "")
        devices = self.midi_in.list_devices()
        target_idx = 0
        for i, name in enumerate(devices, start=1):
            self.midi_combo.addItem(f"🎹 {name}", name)
            if name == prev or (not prev and i == 1):
                target_idx = i
        self.midi_combo.setCurrentIndex(target_idx)
        self.midi_combo.blockSignals(False)
        if target_idx > 0:
            self._on_midi_device_changed()

    def _on_midi_device_changed(self) -> None:
        dev = str(self.midi_combo.currentData() or "")
        if not dev:
            self.midi_in.close()
            self.status_bar.showMessage("MIDI 输入：已切换为电脑键盘模式（按 Z-M / Q-U 可直接试弹和实时录音）")
            return
        if self.midi_in.open_device(dev):
            self.status_bar.showMessage(f"🎹 已连接外部 MIDI 键盘：{dev} — 直接弹奏即可试听，点击「🔴 录音」实时录入钢琴卷帘！")

    def _toggle_record(self) -> None:
        if self.recorder.is_recording:
            self._finish_recording()
            return

        self.engine.stop_playback()
        start_beat = max(0.0, self.piano_roll.canvas.playhead_beat)
        # Snap recording start cleanly to bar boundary for intuitive count-in
        bpb = self.project.beats_per_bar
        start_beat = math.floor(start_beat / bpb) * bpb
        self.piano_roll.scroll_to_beat(start_beat)

        self.recorder.start(
            start_beat=start_beat,
            bpm=self.project.bpm,
            count_in_beats=bpb,
            overdub=True,
        )
        self.btn_rec.setChecked(True)
        self.btn_rec.setText("⏹ 结束录音")
        tr = self.piano_roll.canvas.active_track()
        tr_name = tr.name if tr else "当前音轨"
        self.status_bar.showMessage(f"🔴 预备拍开始（1-2-3-4）... 请准备弹奏录制到「{tr_name}」！")

    def _finish_recording(self) -> None:
        if not self.recorder.is_recording:
            return
        new_notes = self.recorder.stop(quantize_grid=0.25)
        self.btn_rec.setChecked(False)
        self.btn_rec.setText("🔴 录音")

        tr = self.piano_roll.canvas.active_track()
        if tr is not None and new_notes:
            self.piano_roll.canvas._push_undo()
            tr.notes.extend(new_notes)
            self.piano_roll.canvas._update_canvas_size()
            self.piano_roll.canvas.update()
            self.track_panel.refresh()
            self.piano_roll._refresh_title()
            self._mark_dirty()
            self.status_bar.showMessage(
                f"🎙️ 录音完成！已录入 {len(new_notes)} 个音符到「{tr.name}」— 可到「🎼 和弦进行编辑器」一键智能配和弦与伴奏！"
            )
        else:
            self.status_bar.showMessage("录音已结束（未捕获到音符，录音时请弹奏外接 MIDI 键盘或按电脑键盘 Z-M / Q-U）。")

    def _on_live_note_on(self, pitch: int, velocity: int) -> None:
        self._audition_pitch(pitch, velocity)
        if self.recorder.is_recording:
            self.recorder.handle_note_on(pitch, velocity)

    def _on_live_note_off(self, pitch: int) -> None:
        if self.recorder.is_recording:
            note = self.recorder.handle_note_off(pitch)
            if note is not None:
                self.piano_roll.canvas.update()

    def _on_live_sustain(self, is_down: bool) -> None:
        if self.recorder.is_recording:
            self.recorder.handle_sustain(is_down)

    def _on_seek(self, beat: float) -> None:
        self._pending_start_beat = beat
        if self.engine.is_playing() and self._rendered_audio is not None:
            self.engine.start_playback(
                self._rendered_audio,
                44100,
                self.project.bpm,
                start_beat=beat,
                loop=self.btn_loop.isChecked(),
                time_map=self.engine.build_time_map(self.project),
            )

    def _toggle_play(self) -> None:
        if self.engine.is_playing():
            self._pending_start_beat = self.engine.current_beat()
            self.engine.stop_playback()
            self._update_play_button()
            return

        start_beat = self.piano_roll.canvas.playhead_beat
        if start_beat >= self.project.total_beats():
            start_beat = 0.0
            self.piano_roll.canvas.set_playhead(0.0)
        self._pending_start_beat = start_beat

        if not self._audio_dirty and self._rendered_audio is not None:
            self._sec_preview_offset_beat = 0.0
            ok = self.engine.start_playback(
                self._rendered_audio,
                44100,
                self.project.bpm,
                start_beat=start_beat,
                loop=self.btn_loop.isChecked(),
                time_map=self.engine.build_time_map(self.project),
            )
            if not ok:
                QMessageBox.warning(self, "音频播放提示", "未检测到可用系统音频输出设备，但你仍可直接离线导出无损 WAV 文件。")
            self._update_play_button()
            return

        # Render in background thread
        if self._render_worker is not None and self._render_worker.isRunning():
            return
        self._play_after_render = True
        self.btn_play.setEnabled(False)
        self.status_pbar.setVisible(True)
        self.status_pbar.setValue(5)
        self.status_bar.showMessage("正在离线高保真渲染多轨音频与音乐厅混响...")

        self._render_worker = RenderPreviewWorker(self.engine, self.project, sr=44100)
        self._render_worker.progress.connect(self._on_render_progress)
        self._render_worker.rendered.connect(self._on_render_done)
        self._render_worker.failed.connect(self._on_render_fail)
        self._render_worker.start()

    def _on_render_progress(self, pct: int, msg: str) -> None:
        self.status_pbar.setValue(pct)
        self.status_bar.showMessage(msg)

    def _on_render_done(self, audio: np.ndarray, report: LoudnessReport) -> None:
        self._rendered_audio = audio
        self._audio_dirty = False
        self.btn_play.setEnabled(True)
        self.status_pbar.setVisible(False)
        self.mixer_panel.update_loudness_report(report)
        self.status_bar.showMessage(
            f"渲染就绪 | 综合响度 {report.integrated_lufs:.1f} LUFS | 真峰值 {report.true_peak_dbtp:.1f} dBTP | 时长 {report.duration_sec:.1f}s"
        )
        if self._play_after_render:
            self._play_after_render = False
            self._sec_preview_offset_beat = 0.0
            ok = self.engine.start_playback(
                audio,
                44100,
                self.project.bpm,
                start_beat=self._pending_start_beat,
                loop=self.btn_loop.isChecked(),
                time_map=self.engine.build_time_map(self.project),
            )
            if not ok:
                self.status_bar.showMessage("渲染完成（无音频输出设备时可直接点击「发行级导出」生成 WAV）")
        self._update_play_button()

    def _on_render_fail(self, err: str) -> None:
        self.btn_play.setEnabled(True)
        self.status_pbar.setVisible(False)
        self.status_bar.showMessage(f"渲染失败：{err}")
        QMessageBox.critical(self, "渲染错误", err)
        self._update_play_button()

    def _stop_playback(self) -> None:
        if self.recorder.is_recording:
            self._finish_recording()
        self.engine.stop_playback()
        self._pending_start_beat = 0.0
        self.piano_roll.canvas.set_playhead(0.0)
        self._update_clock(0.0)
        self._update_play_button()

    def _on_play_tick(self) -> None:
        if self.recorder.is_recording:
            click = self.recorder.poll_metronome()
            if click is not None:
                is_ci, beat_num, is_accent = click
                if self.btn_metro.isChecked():
                    self.engine.play_metronome_click(accent=is_accent)
                if is_ci:
                    self.status_bar.showMessage(f"🔴 预备拍 {beat_num} / 4 ... 准备弹奏！")
                else:
                    cnt = len(self.recorder.recorded_notes) + len(self.recorder._active)
                    self.status_bar.showMessage(f"🔴 正在实时录音（已捕获 {cnt} 个音符）— 点击「⏹ 结束录音」或「■ 停止」保存")
            is_ci, beat = self.recorder.current_record_beat()
            if not is_ci:
                self.piano_roll.canvas.set_playhead(beat)
                self._update_clock(beat)
            return

        if self.engine.is_playing():
            beat = self._sec_preview_offset_beat + self.engine.current_beat()
            self.piano_roll.canvas.set_playhead(beat)
            self._update_clock(beat)
        else:
            if self.btn_play.text() == "⏸ 暂停":
                self._update_play_button()

    def _update_clock(self, beat: float) -> None:
        bpb = max(1, int(round(self.project.beats_per_bar)))
        bar = int(beat // bpb) + 1
        bt = int(beat % bpb) + 1
        sec = beat * 60.0 / max(20.0, self.project.bpm)
        mins = int(sec // 60)
        rem = sec - mins * 60
        self.clock_lbl.setText(f"{bar:02d}:{bt}  |  {mins:02d}:{rem:04.1f}")

    # ---------- Project / Template / SF2 Actions ----------

    def _open_generator(self) -> None:
        dlg = GeneratorDialog(current_style=self.project.style, parent=self)
        if dlg.exec() and dlg.generated_project is not None:
            self.current_project_path = None
            self._bind_project(dlg.generated_project)
            self.status_bar.showMessage(f"已生成原创骨架：《{self.project.title}》，点击「▶ 渲染并播放」试听！")

    def _load_style_template(self, style_id: str, seed: int) -> None:
        proj = generate_project(style=style_id, seed=seed)
        self.current_project_path = None
        self._bind_project(proj)
        self.status_bar.showMessage(f"已切换模板：《{proj.title}》")

    def _new_blank_project(self) -> None:
        from ..models import Track

        proj = Project(
            title="新建原创纯音乐",
            bpm=78.0,
            tracks=[
                Track(name="主旋律 · 音乐会三角钢琴", instrument="concert_piano", color="#58A6FF"),
                Track(name="伴奏 · 柔音毛毡钢琴", instrument="felt_piano", color="#A371F7", volume_db=-3.0),
            ],
        )
        self.current_project_path = None
        self._bind_project(proj)
        self.status_bar.showMessage("已创建空白工程，可在钢琴卷帘自由画音符创作。")

    def _save_project(self) -> None:
        if self.current_project_path is None:
            default_name = str(self.projects_dir / f"{self.project.title}.ptproj")
            fp, _ = QFileDialog.getSaveFileName(self, "保存工程文件", default_name, "PureTone 工程 (*.ptproj)")
            if not fp:
                return
            self.current_project_path = Path(fp)
        self.project.save(self.current_project_path)
        self.status_bar.showMessage(f"工程已保存：{self.current_project_path.name}")

    def _open_project(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "打开工程文件", str(self.projects_dir), "PureTone 工程 (*.ptproj)")
        if not fp:
            return
        try:
            proj = Project.load(fp)
            self.current_project_path = Path(fp)
            self._bind_project(proj)
            self.status_bar.showMessage(f"已打开工程：{self.current_project_path.name}")
        except Exception as exc:
            QMessageBox.critical(self, "打开失败", str(exc))

    def _import_midi_file(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "导入 MIDI 文件", str(self.base_dir), "MIDI 文件 (*.mid *.midi)")
        if not fp:
            return
        try:
            proj = import_midi(fp)
            self.current_project_path = None
            self._bind_project(proj)
            self.status_bar.showMessage(f"已导入 MIDI：{Path(fp).name}")
        except Exception as exc:
            QMessageBox.critical(self, "导入 MIDI 失败", str(exc))

    def _export_midi_file(self) -> None:
        default_path = str(self.exports_dir / f"{self.project.title}.mid")
        fp, _ = QFileDialog.getSaveFileName(self, "导出标准多轨 MIDI", default_path, "MIDI 文件 (*.mid)")
        if not fp:
            return
        try:
            export_midi(self.project, fp)
            self.status_bar.showMessage(f"已导出 MIDI：{Path(fp).name}")
        except Exception as exc:
            QMessageBox.critical(self, "导出 MIDI 失败", str(exc))

    def _open_export_dialog(self) -> None:
        self.engine.stop_playback()
        dlg = ExportDialog(self.engine, self.project, self.exports_dir, parent=self)
        dlg.exec()

    def _scan_sf2(self) -> None:
        entries = self.engine.sf2.scan()
        self.track_panel.set_sf2_entries(entries)
        studio_name = self.engine.sf2.active_studio_sf2_name()
        if studio_name:
            self.sf2_badge.setText(f"🎻 录音棚真采样引擎: {studio_name}")
            self.status_bar.showMessage(f"已自动启用真实录音棚多采样音色库：{studio_name}（共 {len(entries)} 个采样音色）")
        else:
            self.sf2_badge.setText("🎛️ 内置声学物理建模引擎")
            self.sf2_badge.setStyleSheet("color: #E3B341; font-size: 12px;")

    def _import_sf2(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self, "选择外部 SoundFont (.sf2) 音色库", str(self.soundfonts_dir), "SoundFont 2 (*.sf2)"
        )
        if not fp:
            return
        src = Path(fp)
        dst = self.soundfonts_dir / src.name
        try:
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            self._scan_sf2()
            QMessageBox.information(
                self,
                "SF2 音色库导入成功",
                f"已成功导入「{src.name}」！\n现在可以在左侧任意音轨的音色下拉框中选择 [SF2] 采样音色。",
            )
        except Exception as exc:
            QMessageBox.critical(self, "SF2 导入失败", str(exc))

    # ---------- Virtual PC Keyboard Live Jamming ----------

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not event.isAutoRepeat():
            fw = self.focusWidget()
            if not isinstance(fw, (QLineEdit, QSpinBox)):
                if event.key() == Qt.Key.Key_Space:
                    if self.recorder.is_recording:
                        self._finish_recording()
                    else:
                        self._toggle_play()
                    return
                pitch = PC_KEY_MIDI.get(event.key())
                if pitch is not None:
                    self._on_live_note_on(pitch, 96)
                    return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if not event.isAutoRepeat():
            pitch = PC_KEY_MIDI.get(event.key())
            if pitch is not None:
                self._on_live_note_off(pitch)
                return
        super().keyReleaseEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.midi_in.close()
        self.engine.shutdown()
        super().closeEvent(event)
