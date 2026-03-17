"""
widgets/training_panel.py
-------------------------
Training UI: folder import + live genre labelling buttons.
"""
from __future__ import annotations

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QFileDialog, QProgressBar,
                               QScrollArea, QFrame, QGridLayout, QMessageBox)
from PyQt6.QtCore    import Qt, pyqtSignal, QTimer
from PyQt6.QtGui     import QColor


GENRES = [
    "Blues", "Classical", "Country", "Disco", "Electronic",
    "Folk", "Hip-hop", "Jazz", "Metal", "Pop",
    "Reggae", "R&B", "Rock", "Alternative",
]

def _sep():
    f = QFrame(); f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet("color: rgba(255,255,255,0.07);"); return f

def _label(text, size=9, color="#6B7280"):
    l = QLabel(text)
    l.setStyleSheet(f"font-size:{size}px; color:{color}; "
                    f"font-family:'JetBrains Mono',Consolas,monospace;")
    return l


class TrainingPanel(QWidget):
    """
    Signals
    -------
    genre_labelled(str)   — user clicked a genre button (live label)
    scan_requested(str)   — user picked a folder to scan
    retrain_requested()   — enough data, request retrain
    """
    genre_labelled    = pyqtSignal(str)
    scan_requested    = pyqtSignal(str)
    retrain_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: #111318;")
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # ── Header ──────────────────────────────────────────────────
        hdr = QHBoxLayout()
        title = QLabel("Train AI")
        title.setStyleSheet(
            "font-family:'Syne','Segoe UI',sans-serif; font-size:13px;"
            "font-weight:700; color:#E8EAF0;")
        self.status_lbl = _label("No real data yet", 9, "#6B7280")
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self.status_lbl)
        root.addLayout(hdr)

        root.addWidget(_sep())

        # ── Folder import ────────────────────────────────────────────
        root.addWidget(_label("IMPORT FROM FOLDER", 8))
        folder_row = QHBoxLayout()
        self.folder_btn = QPushButton("Choose Music Folder…")
        self.folder_btn.setStyleSheet(self._btn_style("#2A3040"))
        self.folder_btn.clicked.connect(self._pick_folder)
        folder_row.addWidget(self.folder_btn)
        root.addLayout(folder_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setStyleSheet("""
            QProgressBar { background:#1E2330; border-radius:2px; border:none; }
            QProgressBar::chunk { background:#7B2FFF; border-radius:2px; }
        """)
        self.progress_bar.hide()
        root.addWidget(self.progress_bar)

        self.scan_status = _label("", 9, "#9CA3AF")
        root.addWidget(self.scan_status)

        root.addWidget(_sep())

        # ── Live labelling ───────────────────────────────────────────
        root.addWidget(_label("LABEL CURRENT AUDIO", 8))
        root.addWidget(_label("Play a song, then click its genre:", 9, "#9CA3AF"))

        grid = QGridLayout()
        grid.setSpacing(5)
        self._genre_btns: dict[str, QPushButton] = {}
        for i, genre in enumerate(GENRES):
            btn = QPushButton(genre)
            btn.setFixedHeight(28)
            btn.setStyleSheet(self._btn_style("#1E2330"))
            btn.clicked.connect(lambda _, g=genre: self._label_genre(g))
            self._genre_btns[genre] = btn
            grid.addWidget(btn, i // 2, i % 2)
        root.addLayout(grid)

        root.addWidget(_sep())

        # ── Sample counts ────────────────────────────────────────────
        root.addWidget(_label("SAMPLES COLLECTED", 8))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(120)
        scroll.setStyleSheet("QScrollArea{border:none;background:transparent;}")
        self._counts_widget = QWidget()
        self._counts_widget.setStyleSheet("background:transparent;")
        self._counts_layout = QVBoxLayout(self._counts_widget)
        self._counts_layout.setContentsMargins(0,0,0,0)
        self._counts_layout.setSpacing(2)
        scroll.setWidget(self._counts_widget)
        root.addWidget(scroll)

        # ── Retrain button ───────────────────────────────────────────
        self.retrain_btn = QPushButton("Retrain Classifier")
        self.retrain_btn.setFixedHeight(32)
        self.retrain_btn.setStyleSheet(self._btn_style_accent())
        self.retrain_btn.clicked.connect(self.retrain_requested)
        self.retrain_btn.setEnabled(False)
        root.addWidget(self.retrain_btn)

        root.addStretch()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_counts(self, counts: dict[str, int], using_real: bool):
        # Clear
        while self._counts_layout.count():
            item = self._counts_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        total = sum(counts.values())
        for genre, n in sorted(counts.items()):
            row = QLabel(f"{genre}: {n} sample{'s' if n != 1 else ''}")
            col = "#00E5FF" if n >= 3 else "#6B7280"
            row.setStyleSheet(
                f"font-size:10px; color:{col}; "
                f"font-family:'JetBrains Mono',Consolas,monospace;")
            self._counts_layout.addWidget(row)

        if total == 0:
            self.status_lbl.setText("No real data yet")
            self.status_lbl.setStyleSheet(
                "font-size:9px; color:#6B7280; font-family:'JetBrains Mono',Consolas,monospace;")
            self.retrain_btn.setEnabled(False)
        else:
            n_genres = sum(1 for n in counts.values() if n >= 3)
            self.status_lbl.setText(f"{total} samples · {n_genres} genres")
            self.status_lbl.setStyleSheet(
                f"font-size:9px; color:{'#28CA41' if using_real else '#FFBD2E'}; "
                f"font-family:'JetBrains Mono',Consolas,monospace;")
            self.retrain_btn.setEnabled(n_genres >= 2)

    def set_scan_progress(self, done: int, total: int, current: str):
        self.progress_bar.show()
        self.progress_bar.setMaximum(max(total, 1))
        self.progress_bar.setValue(done)
        name = current[:40] + "…" if len(current) > 40 else current
        self.scan_status.setText(f"{done}/{total} — {name}")

    def set_scan_done(self, processed: int, added: int):
        self.progress_bar.hide()
        self.scan_status.setText(
            f"Scan complete: {added} samples added from {processed} files")
        self.scan_status.setStyleSheet(
            "font-size:9px; color:#28CA41; "
            "font-family:'JetBrains Mono',Consolas,monospace;")

    def flash_genre(self, genre: str):
        """Briefly highlight a genre button after labelling."""
        btn = self._genre_btns.get(genre)
        if btn:
            btn.setStyleSheet(self._btn_style("#00E5FF", text="#00E5FF"))
            QTimer.singleShot(600, lambda: btn.setStyleSheet(
                self._btn_style("#1E2330")))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _pick_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Music Folder", "",
            QFileDialog.Option.ShowDirsOnly)
        if folder:
            self.scan_requested.emit(folder)

    def _label_genre(self, genre: str):
        self.genre_labelled.emit(genre)
        self.flash_genre(genre)

    @staticmethod
    def _btn_style(bg="#1E2330", text="#9CA3AF"):
        return f"""
            QPushButton {{
                background:{bg}; border:1px solid rgba(255,255,255,0.08);
                border-radius:5px; color:{text};
                font-size:10px; font-family:'JetBrains Mono',Consolas,monospace;
            }}
            QPushButton:hover {{
                border-color:rgba(0,229,255,0.3); color:#00E5FF;
            }}
            QPushButton:disabled {{ color:#444; border-color:rgba(255,255,255,0.04); }}
        """

    @staticmethod
    def _btn_style_accent():
        return """
            QPushButton {
                background:rgba(0,229,255,0.08); border:1px solid #00E5FF;
                border-radius:5px; color:#00E5FF;
                font-size:11px; font-family:'JetBrains Mono',Consolas,monospace;
            }
            QPushButton:hover { background:rgba(0,229,255,0.15); }
            QPushButton:disabled {
                background:transparent; border-color:rgba(255,255,255,0.08);
                color:#444;
            }
        """