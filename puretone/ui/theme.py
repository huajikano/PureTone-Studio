"""Modern Obsidian Dark Studio QSS theme for PureTone Studio v4.0 (清音工坊)."""

STUDIO_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #0E121A;
    color: #E6EDF3;
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif;
    font-size: 13px;
}

QMenuBar {
    background-color: #0A0D13;
    color: #B6C2CF;
    border-bottom: 1px solid #1E2635;
    padding: 3px 6px;
}
QMenuBar::item {
    padding: 4px 10px;
    border-radius: 5px;
}
QMenuBar::item:selected {
    background-color: #1E283A;
    color: #FFFFFF;
}
QMenu {
    background-color: #141A24;
    border: 1px solid #2A3548;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item {
    padding: 6px 20px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #1F6FEB;
    color: #FFFFFF;
}

QFrame#TopBar {
    background-color: #121722;
    border-bottom: 1px solid #222C3E;
}

QFrame#TransportDock {
    background-color: #101520;
    border-top: 1px solid #253044;
}

QFrame#PanelCard, QGroupBox {
    background-color: #141A25;
    border: 1px solid #232D3F;
    border-radius: 9px;
}

QGroupBox {
    margin-top: 14px;
    padding-top: 12px;
    font-weight: bold;
    color: #8B949E;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #79C0FF;
}

QPushButton {
    background-color: #1C2331;
    color: #E6EDF3;
    border: 1px solid #2D384C;
    border-radius: 6px;
    padding: 5px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #263144;
    border-color: #58A6FF;
}
QPushButton:pressed {
    background-color: #1F6FEB;
}
QPushButton:checked {
    background-color: #1F6FEB;
    border-color: #79C0FF;
    color: #FFFFFF;
}
QPushButton:disabled {
    background-color: #151A24;
    color: #566070;
    border-color: #1E2532;
}

QPushButton#PrimaryBtn {
    background-color: #1F6FEB;
    border: 1px solid #388BFD;
    color: #FFFFFF;
    font-weight: bold;
}
QPushButton#PrimaryBtn:hover {
    background-color: #388BFD;
}

QPushButton#SuccessBtn {
    background-color: #1E7E34;
    border: 1px solid #2EA043;
    color: #FFFFFF;
    font-weight: bold;
}
QPushButton#SuccessBtn:hover {
    background-color: #2EA043;
}

QPushButton#AccentBtn {
    background-color: #6E40C9;
    border: 1px solid #8957E5;
    color: #FFFFFF;
    font-weight: bold;
}
QPushButton#AccentBtn:hover {
    background-color: #8957E5;
}

QPushButton#DangerBtn {
    background-color: #3A1C21;
    border: 1px solid #7C2D36;
    color: #FFA198;
}
QPushButton#DangerBtn:hover {
    background-color: #DA3633;
    color: #FFFFFF;
}

QPushButton#MuteBtn:checked {
    background-color: #B62324;
    border-color: #FF7B72;
    color: #FFFFFF;
}
QPushButton#SoloBtn:checked {
    background-color: #9E6A03;
    border-color: #E3B341;
    color: #FFFFFF;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #0C1017;
    color: #E6EDF3;
    border: 1px solid #2A3446;
    border-radius: 6px;
    padding: 4px 8px;
}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover {
    border-color: #58A6FF;
}
QComboBox:focus, QLineEdit:focus {
    border-color: #79C0FF;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #141A25;
    border: 1px solid #2D384C;
    selection-background-color: #1F6FEB;
    color: #E6EDF3;
}

QTabWidget::pane {
    border: none;
    background-color: #0E121A;
}
QTabBar {
    background-color: #111621;
}
QTabBar::tab {
    background-color: #141A25;
    color: #8B949E;
    padding: 9px 18px;
    margin-right: 3px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    border: 1px solid #222C3E;
    border-bottom: none;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #0E121A;
    color: #FFFFFF;
    font-weight: bold;
    border-top: 2px solid #58A6FF;
}
QTabBar::tab:hover:!selected {
    color: #D2DCE8;
    background-color: #1B2333;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #232D3F;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #388BFD;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #E6EDF3;
    border: 2px solid #388BFD;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #79C0FF;
}

QLabel#ClockLabel {
    background-color: #090C12;
    color: #79C0FF;
    border: 1px solid #243044;
    border-radius: 6px;
    padding: 4px 10px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 13px;
    font-weight: bold;
}

QProgressBar {
    background-color: #0C1017;
    border: 1px solid #2A3446;
    border-radius: 5px;
    text-align: center;
    color: #E6EDF3;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #238636;
    border-radius: 4px;
}

QScrollBar:vertical, QScrollBar:horizontal {
    background: #0C1017;
    width: 10px;
    height: 10px;
    border: none;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #283448;
    border-radius: 5px;
    min-height: 28px;
    min-width: 28px;
}
QScrollBar::handle:hover {
    background: #3D4E6B;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0px;
    height: 0px;
}

QSplitter::handle {
    background-color: #1C2434;
    width: 2px;
}

QStatusBar {
    background-color: #0A0D13;
    color: #8B949E;
    border-top: 1px solid #1E2635;
}
"""
