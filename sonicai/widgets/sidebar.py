"""
widgets/sidebar.py
------------------
Left-side panel showing:
  • Now-playing info (track / artist / source badge)
  • AI detection scores (top genres with confidence bars)
  • Auto-EQ toggle
  • Output device selector
"""

from __future__ import annotations

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QComboBox, QFrame, QSizePolicy,
                               QSpacerItem)
from PyQt6.QtCore    import Qt, QTimer, pyqtSignal
from PyQt6.QtGui     import QColor, QFont


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _h_line() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet("color: rgba(255,255,255,0.07);")
    return line


def _section_label(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    lbl.setStyleSheet(
        "font-size: 9px; letter-spacing: 0.18em; color: #6B7280;"
        "font-family: 'JetBrains Mono', Consolas, monospace;")
    return lbl


# ---------------------------------------------------------------------------
# Animated "AI active" dot
# ---------------------------------------------------------------------------

class PulseDot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self._alpha = 255
        self._dir   = -4
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(30)

    def _tick(self):
        self._alpha += self._dir * 5
        if self._alpha <= 80:
            self._dir = 4
        if self._alpha >= 255:
            self._dir = -4
        self.update()

    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter, QBrush
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = QColor(0, 229, 255, self._alpha)
        p.setBrush(QBrush(col))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(1, 1, 6, 6)
        p.end()


# ---------------------------------------------------------------------------
# Genre score row
# ---------------------------------------------------------------------------

class GenreRow(QWidget):
    """One row: genre name + percentage. No custom-painted bar widget."""

    def __init__(self, name: str, confidence: float = 0.0, active: bool = False, parent=None):
        super().__init__(parent)
        self._active = active
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(0)

        self.name_lbl = QLabel(name)
        self.name_lbl.setStyleSheet(
            f"font-size: 11px; font-family: 'JetBrains Mono', Consolas, monospace;"
            f"color: {'#00E5FF' if active else '#9CA3AF'}; background: transparent;")

        self.pct_lbl = QLabel(f"{int(confidence * 100)}%")
        self.pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.pct_lbl.setMinimumWidth(42)
        self.pct_lbl.setStyleSheet(
            f"font-size: 10px; font-family: 'JetBrains Mono', Consolas, monospace;"
            f"color: {'#00E5FF' if active else '#6B7280'}; background: transparent;")

        layout.addWidget(self.name_lbl)
        layout.addStretch()
        layout.addWidget(self.pct_lbl)

        self._set_bg(active)

    def update_confidence(self, confidence: float, active: bool):
        self._active = active
        self.pct_lbl.setText(f"{int(confidence * 100)}%")
        name_col = "#00E5FF" if active else "#9CA3AF"
        pct_col  = "#00E5FF" if active else "#6B7280"
        self.name_lbl.setStyleSheet(
            f"font-size: 11px; font-family: 'JetBrains Mono', Consolas, monospace;"
            f"color: {name_col}; background: transparent;")
        self.pct_lbl.setStyleSheet(
            f"font-size: 10px; font-family: 'JetBrains Mono', Consolas, monospace;"
            f"color: {pct_col}; background: transparent;")
        self._set_bg(active)

    def _set_bg(self, active: bool):
        if active:
            self.setStyleSheet(
                "background: #1E2330; border-radius: 6px;"
                "border: 1px solid rgba(0,229,255,0.2);")
        else:
            self.setStyleSheet("background: transparent; border: none;")


class _ConfBar(QWidget):
    def __init__(self, value: float = 0.0, parent=None):
        super().__init__(parent)
        self._value = value
        self.setFixedHeight(3)

    def set_value(self, v: float):
        self._value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter, QBrush, QLinearGradient
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.setPen(Qt.PenStyle.NoPen)

        # Subtle dark track
        p.setBrush(QBrush(QColor(40, 46, 60)))
        p.drawRoundedRect(0, 0, W, H, 1, 1)

        # Coloured fill — only draw if meaningful
        fill_w = int(W * self._value)
        if fill_w > 2:
            grad = QLinearGradient(0, 0, W, 0)
            grad.setColorAt(0.0, QColor(0, 229, 255, 220))
            grad.setColorAt(1.0, QColor(123, 47, 255, 180))
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(0, 0, fill_w, H, 1, 1)
        p.end()


# ---------------------------------------------------------------------------
# Toggle switch
# ---------------------------------------------------------------------------

class ToggleSwitch(QWidget):
    toggled = pyqtSignal(bool)

    def __init__(self, checked: bool = True, parent=None):
        super().__init__(parent)
        self.setFixedSize(40, 22)
        self._checked = checked
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def is_checked(self) -> bool:
        return self._checked

    def set_checked(self, v: bool):
        self._checked = v
        self.update()

    def mousePressEvent(self, event):
        self._checked = not self._checked
        self.update()
        self.toggled.emit(self._checked)

    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter, QBrush
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        r = H / 2

        # Track
        track_col = QColor(0, 180, 200, 180) if self._checked else QColor(42, 48, 64)
        p.setBrush(QBrush(track_col))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(0, 0, W, H, r, r)

        # Thumb
        margin = 3
        thumb_r = r - margin
        thumb_x = (W - H + margin + thumb_r) if self._checked else (margin + thumb_r - thumb_r)
        thumb_col = QColor(0, 229, 255) if self._checked else QColor(107, 114, 128)
        p.setBrush(QBrush(thumb_col))
        p.drawEllipse(int(thumb_x - thumb_r), margin,
                      int(thumb_r * 2), int(thumb_r * 2))
        p.end()


# ---------------------------------------------------------------------------
# Sidebar widget
# ---------------------------------------------------------------------------

class SidebarWidget(QWidget):
    """
    Signals
    -------
    auto_eq_toggled(bool)   – emitted when Auto-EQ switch changes
    device_changed(str)     – emitted when user picks a different output device
    """

    auto_eq_toggled = pyqtSignal(bool)
    device_changed  = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(210)
        self.setStyleSheet("background: #111318; border-right: 1px solid rgba(255,255,255,0.07);")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ----- Now Playing -----
        np_section = QWidget()
        np_section.setStyleSheet("padding: 12px 14px 8px 14px;")
        np_layout = QVBoxLayout(np_section)
        np_layout.setContentsMargins(0, 0, 0, 0)
        np_layout.setSpacing(6)
        np_layout.addWidget(_section_label("Now Playing"))

        # Card
        card = QWidget()
        card.setStyleSheet(
            "background: #181C23; border-radius: 8px;"
            "border: 1px solid rgba(255,255,255,0.07); padding: 8px 10px;")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(10, 8, 10, 8)
        card_layout.setSpacing(3)

        self.track_lbl = QLabel("No audio detected")
        self.track_lbl.setStyleSheet(
            "font-family: 'Syne', 'Segoe UI', sans-serif; font-size: 13px;"
            "font-weight: 700; color: #E8EAF0; border: none; background: transparent;")

        self.artist_lbl = QLabel("—")
        self.artist_lbl.setStyleSheet(
            "font-size: 10px; color: #6B7280; border: none; background: transparent;"
            "font-family: 'JetBrains Mono', Consolas, monospace;")

        # AI badge
        badge = QWidget()
        badge.setStyleSheet(
            "background: rgba(0,229,255,0.08); border: 1px solid rgba(0,229,255,0.2);"
            "border-radius: 4px; padding: 2px 6px;")
        badge_layout = QHBoxLayout(badge)
        badge_layout.setContentsMargins(6, 2, 6, 2)
        badge_layout.setSpacing(5)
        badge_layout.addWidget(PulseDot())
        self.ai_status_lbl = QLabel("AI Analyzing")
        self.ai_status_lbl.setStyleSheet(
            "font-size: 9px; color: #00E5FF; letter-spacing: 0.08em;"
            "font-family: 'JetBrains Mono', Consolas, monospace; border: none; background: transparent;")
        badge_layout.addWidget(self.ai_status_lbl)

        card_layout.addWidget(self.track_lbl)
        card_layout.addWidget(self.artist_lbl)
        card_layout.addWidget(badge)
        np_layout.addWidget(card)
        root.addWidget(np_section)

        # ----- Genre Detection -----
        det_section = QWidget()
        det_section.setStyleSheet("padding: 6px 14px 6px 14px;")
        det_layout = QVBoxLayout(det_section)
        det_layout.setContentsMargins(0, 0, 0, 0)
        det_layout.setSpacing(5)
        det_layout.addWidget(_section_label("AI Detection"))

        self._genre_rows: dict[str, GenreRow] = {}
        self._genre_container = QWidget()
        self._genre_container.setStyleSheet("background: transparent;")
        self._genre_vbox = QVBoxLayout(self._genre_container)
        self._genre_vbox.setContentsMargins(0, 0, 0, 0)
        self._genre_vbox.setSpacing(3)
        det_layout.addWidget(self._genre_container)
        root.addWidget(det_section)

        root.addItem(QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))

        # ----- Auto-EQ toggle -----
        root.addWidget(_h_line())
        toggle_section = QWidget()
        toggle_section.setStyleSheet("padding: 10px 14px;")
        toggle_layout = QVBoxLayout(toggle_section)
        toggle_layout.setContentsMargins(0, 0, 0, 0)
        toggle_layout.setSpacing(4)

        row = QWidget()
        row.setStyleSheet("background: transparent;")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        ai_lbl = QLabel("Auto-EQ")
        ai_lbl.setStyleSheet("font-size: 11px; color: #E8EAF0;")
        row_layout.addWidget(ai_lbl)
        row_layout.addStretch()
        self.auto_eq_switch = ToggleSwitch(checked=True)
        self.auto_eq_switch.toggled.connect(self._on_toggle)
        row_layout.addWidget(self.auto_eq_switch)
        toggle_layout.addWidget(row)

        self.toggle_sub = QLabel("AI adjusting in real-time")
        self.toggle_sub.setStyleSheet(
            "font-size: 9px; color: #6B7280;"
            "font-family: 'JetBrains Mono', Consolas, monospace;")
        toggle_layout.addWidget(self.toggle_sub)
        root.addWidget(toggle_section)

        # ----- Output device -----
        root.addWidget(_h_line())
        dev_section = QWidget()
        dev_section.setStyleSheet("padding: 8px 14px 12px 14px;")
        dev_layout = QVBoxLayout(dev_section)
        dev_layout.setContentsMargins(0, 0, 0, 0)
        dev_layout.setSpacing(5)
        dev_layout.addWidget(_section_label("Output Device"))
        self.device_combo = QComboBox()
        self.device_combo.setStyleSheet("""
            QComboBox {
                background: #1E2330; border: 1px solid #2A3040;
                border-radius: 6px; color: #E8EAF0; font-size: 10px;
                padding: 4px 8px;
                font-family: 'JetBrains Mono', Consolas, monospace;
            }
            QComboBox::drop-down { border: none; width: 20px; }
            QComboBox QAbstractItemView {
                background: #1E2330; color: #E8EAF0;
                selection-background-color: #2A3040;
            }
        """)
        self.device_combo.currentTextChanged.connect(self.device_changed)
        dev_layout.addWidget(self.device_combo)
        root.addWidget(dev_section)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_now_playing(self, track: str, artist: str):
        self.track_lbl.setText(track or "No audio detected")
        self.artist_lbl.setText(artist or "—")

    def set_ai_status(self, text: str):
        self.ai_status_lbl.setText(text)

    def update_detection(self, scores: dict[str, float]):
        """
        scores: dict of {label_name → confidence 0..1}, already sorted desc.
        Show top 4.
        """
        top4 = list(scores.items())[:4]
        top_name = top4[0][0] if top4 else None

        # Add/update rows — conf is 0..1, display as 0..100
        for name, conf in top4:
            active = (name == top_name)
            # Normalise: if scores were accidentally passed as 0-100 scale, fix
            display_conf = conf if conf <= 1.0 else conf / 100.0
            if name in self._genre_rows:
                self._genre_rows[name].update_confidence(display_conf, active)
            else:
                row = GenreRow(name, display_conf, active)
                self._genre_rows[name] = row
                self._genre_vbox.addWidget(row)

        # Hide rows not in top4 names
        top_names = {n for n, _ in top4}
        for name, row in self._genre_rows.items():
            row.setVisible(name in top_names)

    def set_devices(self, device_names: list[str]):
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for name in device_names:
            self.device_combo.addItem(name)
        self.device_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _on_toggle(self, checked: bool):
        self.toggle_sub.setText(
            "AI adjusting in real-time" if checked else "Manual mode")
        self.ai_status_lbl.setText(
            "AI Analyzing" if checked else "Manual")
        self.auto_eq_toggled.emit(checked)