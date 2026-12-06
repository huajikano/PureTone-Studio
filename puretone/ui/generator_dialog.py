"""v4.0 Free Creator & Optional Style Inspiration Dialog (完全自由创作 + 自由配器 + 拍号 + 故事拆解)."""

from __future__ import annotations

import random
from typing import Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..dsp.instruments import BUILTIN_INSTRUMENTS
from ..models import Project
from ..theory import NOTE_NAMES_ZH, PROGRESSIONS, SCALES, STYLES, create_free_project, generate_project


class GeneratorDialog(QDialog):
    """Dual-mode creation dialog: Tab 1 = 100% Template-Free Custom Ensemble & Story; Tab 2 = Style Inspiration."""

    def __init__(self, current_style: str = "sakamoto_neoclassical", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("✨ 自由纯音乐创作台 · 无模板配器与故事谱曲")
        self.setMinimumWidth(560)
        self.generated_project: Optional[Project] = None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        self.tabs = QTabWidget()

        # ========== Tab 1: 100% Template-Free Custom Creation ==========
        free_tab = QWidget()
        f_lay = QVBoxLayout(free_tab)
        f_lay.setContentsMargins(12, 12, 12, 12)
        f_lay.setSpacing(10)

        hint1 = QLabel("脱离固定模板限制：写下任意画面故事，自由混搭任意乐器组合、拍号（4/4、3/4 华尔兹、6/8 摇篮曲）与调式！")
        hint1.setWordWrap(True)
        hint1.setStyleSheet("color: #8B949E;")
        f_lay.addWidget(hint1)

        ff = QFormLayout()
        ff.setSpacing(9)

        self.free_title = QLineEdit()
        self.free_title.setPlaceholderText("留空则根据故事自动命名")
        ff.addRow("作品名称：", self.free_title)

        self.free_story = QLineEdit()
        self.free_story.setPlaceholderText("例如：雨夜末班地铁穿过隧道，想起旧日回忆有些不舍，出站看见黎明微光慢慢释怀")
        ff.addRow("故事/画面意象：", self.free_story)

        # Meter + BPM + Key/Scale row
        m_row = QHBoxLayout()
        self.free_meter = QComboBox()
        self.free_meter.addItem("4/4 抒情标准拍", (4, 4))
        self.free_meter.addItem("3/4 华尔兹圆舞曲", (3, 4))
        self.free_meter.addItem("6/8 抒情摇篮/海浪拍", (6, 8))
        self.free_meter.addItem("按故事自动判断拍号", (0, 0))
        m_row.addWidget(self.free_meter, 1)

        self.free_bpm = QSpinBox()
        self.free_bpm.setRange(48, 160)
        self.free_bpm.setValue(74)
        self.free_bpm.setSuffix(" BPM")
        m_row.addWidget(self.free_bpm)
        ff.addRow("拍号与速度：", m_row)

        ks_row = QHBoxLayout()
        self.free_root = QComboBox()
        for i, name in enumerate(NOTE_NAMES_ZH):
            self.free_root.addItem(name, i)
        ks_row.addWidget(self.free_root)

        self.free_scale = QComboBox()
        for k, (label, _) in SCALES.items():
            self.free_scale.addItem(label, k)
        ks_row.addWidget(self.free_scale, 1)
        ff.addRow("调性与音阶：", ks_row)

        def make_inst_combo(default_id: str, allow_none: bool = False) -> QComboBox:
            cb = QComboBox()
            if allow_none:
                cb.addItem("（不启用此声部）", "none")
            for iid, (nm, cat) in BUILTIN_INSTRUMENTS.items():
                if iid == "epic_percussion":
                    continue
                cb.addItem(f"{nm.split('(')[0].strip()} · {cat}", iid)
            idx = cb.findData(default_id)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            return cb

        self.cb_lead = make_inst_combo("felt_piano", allow_none=False)
        self.cb_accomp = make_inst_combo("guzheng", allow_none=True)
        self.cb_counter = make_inst_combo("solo_violin", allow_none=True)
        self.cb_bass = make_inst_combo("solo_cello", allow_none=True)
        self.cb_pad = make_inst_combo("strings_ensemble", allow_none=True)
        self.cb_perc = QCheckBox("加入史诗打击乐 / 中国大鼓轨（高潮段落自动进入）")

        ff.addRow("主奏旋律乐器：", self.cb_lead)
        ff.addRow("伴奏织体乐器：", self.cb_accomp)
        ff.addRow("复调对话乐器：", self.cb_counter)
        ff.addRow("低音支撑乐器：", self.cb_bass)
        ff.addRow("空间铺底乐器：", self.cb_pad)
        ff.addRow("打击乐声部：", self.cb_perc)
        f_lay.addLayout(ff)

        self.tabs.addTab(free_tab, "🎨 完全自由创作（自定义配器与故事）")

        # ========== Tab 2: Optional Style Inspiration Presets ==========
        preset_tab = QWidget()
        p_lay = QVBoxLayout(preset_tab)
        p_lay.setContentsMargins(12, 12, 12, 12)
        p_lay.setSpacing(10)

        hint2 = QLabel("也可以从经典大师风格参考起步，生成后再进「情绪与意象分镜」「和弦编辑器」自由魔改。")
        hint2.setWordWrap(True)
        hint2.setStyleSheet("color: #8B949E;")
        p_lay.addWidget(hint2)

        form = QFormLayout()
        form.setSpacing(9)

        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("留空则自动命名")
        form.addRow("作品名称：", self.title_edit)

        self.style_combo = QComboBox()
        for k, info in STYLES.items():
            self.style_combo.addItem(str(info["label"]), k)
        idx = self.style_combo.findData(current_style)
        if idx >= 0:
            self.style_combo.setCurrentIndex(idx)
        self.style_combo.currentIndexChanged.connect(self._on_style_changed)
        form.addRow("参考风格：", self.style_combo)

        self.desc_lbl = QLabel("")
        self.desc_lbl.setStyleSheet("color: #79C0FF; font-size: 12px;")
        self.desc_lbl.setWordWrap(True)
        form.addRow("默认配器：", self.desc_lbl)

        self.prog_combo = QComboBox()
        form.addRow("和弦进行：", self.prog_combo)

        self.root_combo = QComboBox()
        for i, name in enumerate(NOTE_NAMES_ZH):
            self.root_combo.addItem(name, i)
        form.addRow("主音调性：", self.root_combo)

        self.scale_combo = QComboBox()
        for k, (label, _) in SCALES.items():
            self.scale_combo.addItem(label, k)
        form.addRow("音阶调式：", self.scale_combo)

        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(48, 160)
        self.bpm_spin.setSuffix(" BPM")
        form.addRow("速度 (BPM)：", self.bpm_spin)

        self.struct_combo = QComboBox()
        self.struct_combo.addItem("标准完整结构 (28 小节)", "standard")
        self.struct_combo.addItem("史诗展开结构 (36 小节)", "epic")
        self.struct_combo.addItem("精简试听结构 (24 小节)", "short")
        form.addRow("曲式段落：", self.struct_combo)
        p_lay.addLayout(form)

        self.tabs.addTab(preset_tab, "📚 经典风格参考起步")
        root.addWidget(self.tabs)

        # Seed & Buttons
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("随机种子:"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(1, 999999)
        self.seed_spin.setValue(random.randint(1000, 99999))
        bottom.addWidget(self.seed_spin)

        btn_rand = QPushButton("🎲 换种子")
        btn_rand.clicked.connect(lambda: self.seed_spin.setValue(random.randint(1000, 99999)))
        bottom.addWidget(btn_rand)
        bottom.addStretch(1)

        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        bottom.addWidget(btn_cancel)

        btn_ok = QPushButton("✨ 生成原创纯音乐")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self._on_generate)
        bottom.addWidget(btn_ok)
        root.addLayout(bottom)

        self._on_style_changed()

    def _on_style_changed(self) -> None:
        style = str(self.style_combo.currentData())
        info = STYLES[style]
        self.desc_lbl.setText(str(info["description"]))
        self.bpm_spin.setValue(int(info["default_bpm"]))
        self.root_combo.setCurrentIndex(int(info["default_root"]))
        s_idx = self.scale_combo.findData(str(info["default_scale"]))
        if s_idx >= 0:
            self.scale_combo.setCurrentIndex(s_idx)

        self.prog_combo.clear()
        for pname in PROGRESSIONS[style].keys():
            self.prog_combo.addItem(pname, pname)

    def _on_generate(self) -> None:
        seed = int(self.seed_spin.value())
        if self.tabs.currentIndex() == 0:
            ts = self.free_meter.currentData()
            self.generated_project = create_free_project(
                title=self.free_title.text().strip(),
                story_prompt=self.free_story.text().strip(),
                lead_instrument=str(self.cb_lead.currentData()),
                accomp_instrument=str(self.cb_accomp.currentData()),
                counter_instrument=str(self.cb_counter.currentData()),
                bass_instrument=str(self.cb_bass.currentData()),
                pad_instrument=str(self.cb_pad.currentData()),
                include_percussion=self.cb_perc.isChecked(),
                root_note=int(self.free_root.currentData()),
                scale_name=str(self.free_scale.currentData()),
                bpm=float(self.free_bpm.value()),
                time_sig=ts,
                seed=seed,
            )
        else:
            style = str(self.style_combo.currentData())
            self.generated_project = generate_project(
                style=style,
                title=self.title_edit.text().strip(),
                root_note=int(self.root_combo.currentData()),
                scale_name=str(self.scale_combo.currentData()),
                bpm=float(self.bpm_spin.value()),
                progression_name=str(self.prog_combo.currentData()),
                structure_preset=str(self.struct_combo.currentData()),
                seed=seed,
            )
        self.accept()
