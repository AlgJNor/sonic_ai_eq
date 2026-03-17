"""
SonicAI EQ - Main entry point
Run: python main.py
"""
import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QFontDatabase

from sonicai.window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("SonicAI EQ")
    app.setOrganizationName("SonicAI")
    app.setStyle("Fusion")

    # Global dark stylesheet
    app.setStyleSheet("""
        QToolTip {
            background-color: #1E2330;
            color: #E8EAF0;
            border: 1px solid #2A3040;
            font-size: 11px;
            padding: 4px 8px;
        }
        QScrollBar:vertical {
            background: #111318;
            width: 6px;
            border-radius: 3px;
        }
        QScrollBar::handle:vertical {
            background: #2A3040;
            border-radius: 3px;
            min-height: 20px;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
    """)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
