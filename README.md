# 清音工坊 · PureTone Studio

> **100% 离线运行的开源纯音乐创作与发行级母带桌面工作站**  
> An offline, CPU-only Python desktop DAW & storyboard-driven instrumental music workstation with pure-Python SoundFont 2 (`.sf2`) rendering, visual chord editing, live USB MIDI recording, and streaming-ready `-14 LUFS` mastering.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![GUI](https://img.shields.io/badge/UI-PySide6-41CD52)
![License](https://img.shields.io/badge/License-MIT-green)
![Offline](https://img.shields.io/badge/Runtime-100%25%20Offline%20CPU-purple)

---

## 核心特色 (Key Features)

### 0. 🤖 极简 AI 一键蒸馏 & 零干预全自动创作模式（v1.1 默认首页）
- **导入任意参考歌曲深度学习**：支持直接拖入 `MP3 / WAV / FLAC / M4A / OGG / MIDI`，3 秒深度蒸馏原曲的 **BPM、拍号、16 步律动摇摆度、调式与和弦转移概率（Markov）、乐器配器 DNA、声场混响与情绪张力曲线**。
- **零人为干预全自动出歌**：点击一个按钮即可批量生成 1–5 首神似原曲氛围但 **100% 原创不侵权** 的 24-bit `-14 LUFS` 无损发行母带；支持 100% 离线内置 AI，也可选接入 **DeepSeek / OpenAI / 本地 Ollama** 大模型强化创意。
- **极简 / 专业一键双模式**：默认仅展示 3 步极简界面，随时可点右上角切换至「专业精细编辑模式」精修单音符与混音。

### 1. 🎬 自由意象分镜编曲台（告别固定模板）
- **一句话故事拆解谱曲**：输入任意中文/英文画面或故事（如「深夜末班地铁穿过隧道，想起旧事有些疲惫，出站看见海边日出彻底释怀」），自动拆解为多个自定义时间段并实时绘制**情绪张力可视化弧线**。
- **逐段可控连续参数**：每个时间段支持自定义起止小节数、情绪标签、自由旋律意象、**明暗色彩 / 疏密律动 / 情绪张力**三大连续滑块，以及**本段主奏亮点乐器**切换。
- **无模板程序化动机引擎**：动态生成独一无二的旋律与节奏组合，原生支持 **`4/4`、`3/4 华尔兹`、`6/8 摇篮曲`** 拍号，并内置严格半音/避免音碰撞规避。
- **完全自由配器**：在「✨ 自由创作台」中任意混搭主奏、伴奏、复调、低音、铺底与打击乐器，不绑定固定风格预设。

### 2. 🎼 可视化和弦进行编辑器 + 主旋律智能配和弦
- 点击任意小节和弦卡片即可实时琶音试听，通过带情绪标注的**智能和弦盘**（含离调借用 `ivm6` 与下行斜线低音 `V/7`、`I/5`）一键排布和弦并保留主旋律重铺全曲伴奏。
- 支持**「✨ 根据主旋律智能配和弦与伴奏」**：对自录或手写的主旋律逐小节反推最佳和弦并自动生成全套伴奏。

### 3. 🔴 外接 USB MIDI 键盘 & 电脑键盘实时录音
- 基于 `mido + python-rtmidi` 原生支持外接电钢琴 / USB MIDI 键盘（完整捕获真实按键力度与硬件 `CC64` 延音踏板）；无外设时可用电脑键盘 **`Z-M` / `Q-U`** 实时试弹与录制。
- 内置 **1 小节预备拍 + 节拍器 + 65% 柔和人性化对齐**。

### 4. 🎻 纯 Python 零外部 DLL 的录音棚 SoundFont 2 (`.sf2`) 渲染引擎
- 无需安装 FluidSynth DLL，纯 NumPy/SciPy 解析 `.sf2` 全局/局部区域、完整 DAHDSR 包络与力度动态滤波，并额外叠加：
  - **弹性速度 Rubato 与尾奏自然渐慢（Ritardando）**
  - **智能半踏板（主旋律清晰连奏 + 伴奏整小节和声云雾）**
  - **真实采样上的连续滑音（Portamento）** 与 **毛毡钢琴 / 二胡声学塑形**
- 内置 **13 种声学物理建模引擎** 作为零依赖兜底，支持 1–2 秒**极速分段试听**。

### 5. 💿 流媒体发行级母带质检与无损导出
- 每轨 3 段参量 EQ、声像、混响/延迟发送；总线内置 **FFT 音乐厅卷积混响 + 舞台纵深空气衰减 + 模拟磁带温暖度 + 胶水压缩 + M/S 立体声扩展 + 真峰值前瞻限幅器**。
- 自动执行 **ITU-R BS.1770 响度校准（`-14.0 LUFS`，真峰值 `≤ -1.0 dBTP`，零削波）**，一键导出 **44.1kHz/48kHz · 24-bit / 16-bit (TPDF 抖动) 无损 WAV**、**分轨 WAV (Stems)** 及 **含 CC64 延音踏板的标准多轨 MIDI**。

---

## 快速开始 (Quick Start)

### 1. 安装依赖

```bash
git clone https://github.com/huajikano/PureTone-Studio.git
cd PureTone-Studio
pip install -r requirements.txt
```

### 2. 下载免费开源真实录音棚音色库（强烈推荐）

为保持仓库轻量并尊重上游版权，本仓库不包含大体积 `.sf2` 音色文件。运行下方脚本即可从官方开源镜像一键下载：

```bash
# 下载全套（MuseScore_General.sf2 206MB + GeneralUser_GS.sf2 30MB）
python download_soundfonts.py

# 或仅下载轻量版 GeneralUser_GS.sf2 (~30MB)
python download_soundfonts.py --lite
```

> 若跳过下载，软件也可直接通过内置的 13 种物理建模声学 DSP 引擎离线发声。

### 3. 启动桌面工作站

```bash
python main.py
```

Windows 用户也可直接双击 `启动清音工坊.bat` 无黑框启动。

---

## 项目结构 (Project Structure)

```text
PureTone-Studio/
├── main.py                     # PySide6 桌面端入口
├── download_soundfonts.py      # 开源真实录音棚 .sf2 音色一键下载器
├── requirements.txt            # Python 依赖列表
├── 启动清音工坊.bat             # Windows 无黑框启动脚本
└── puretone/
    ├── models.py               # 工程 / 音轨 / 分镜段落 / 音符数据模型
    ├── theory.py               # 无模板程序化旋律、自由故事拆解、和弦反推与声学编曲引擎
    ├── midi_io.py              # 标准多轨 MIDI (.mid) 导入/导出（含 CC64 踏板）
    ├── midi_live.py            # USB MIDI 键盘 / 电脑键盘实时录音与节拍器引擎
    ├── dsp/
    │   ├── sf2_loader.py       # 纯 Python 零 DLL SoundFont 2 解析与表现力渲染引擎
    │   ├── instruments.py      # 13 种内置离线物理建模声学乐器
    │   ├── effects.py          # 3段 EQ、FFT 音乐厅卷积混响、模拟磁带与 LUFS 母带链
    │   └── engine.py           # 多轨渲染、Rubato 时间曲线、智能半踏板与极速分段预览
    └── ui/
        ├── main_window.py      # 现代化深色 DAW 主窗口与底部走带坞
        ├── storyboard_panel.py # 自由意象分镜台与交互式情绪张力弧线
        ├── piano_roll.py       # 锁调防跑调钢琴卷帘与力度曲线编辑器
        ├── chord_editor.py     # 可视化和弦进行编辑器与智能和弦盘
        ├── track_panel.py      # 多轨配器与延音踏板控制栏
        ├── mixer_panel.py      # 录音棚混音台与母带处理器
        ├── generator_dialog.py # 完全自由配器创作台与风格参考向导
        ├── export_dialog.py    # 发行级无损 WAV / Stems / MIDI 导出与质检
        └── theme.py            # Obsidian Dark Studio QSS 主题
```

---

## 开源音色库致谢 (Third-Party SoundFont Credits)

`download_soundfonts.py` 默认拉取的第三方开源音色库均遵循其上游许可证，归原作者所有：
- **MuseScore General SoundFont** — MIT License ([MuseScore / OSUOSL Mirror](https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/))
- **GeneralUser GS** — S. Christian Collins (Free for personal & commercial audio production)

## 开源协议 (License)

本项目源代码基于 **[MIT License](LICENSE)** 开源，你使用本软件创作并导出的纯音乐音频与 MIDI 版权 100% 归创作者本人所有。
