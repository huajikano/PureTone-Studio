"""Entry point for PureTone Studio (清音工坊) desktop application."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from puretone.ui.main_window import MainWindow
from puretone.ui.theme import STUDIO_QSS


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PureTone Studio")
    app.setStyleSheet(STUDIO_QSS)

    base_dir = Path(__file__).resolve().parent
    window = MainWindow(base_dir)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
