"""
widgets/eq_widget.py  — EQ curve + 10 band faders
"""
from __future__ import annotations
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QSlider, QSizePolicy)
from PyQt6.QtCore    import Qt, pyqtSignal, QPointF, QRectF
from PyQt6.QtGui     import (QPainter, QColor, QPen, QLinearGradient,
                               QPainterPath, QFont, QBrush)

BG_CURVE   = QColor(24, 28, 35)
GRID_COL   = QColor(255, 255, 255, 12)
ZERO_COL   = QColor(0, 229, 255, 35)
FILL_COL   = QColor(123, 47, 255, 25)

EQ_BANDS_HZ    = [32, 64, 125, 250, 500, 1_000, 2_000, 4_000, 8_000, 16_000]
EQ_BAND_LABELS = ["32", "64", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"]
MIN_DB, MAX_DB = -12.0, 12.0


class EQCurveWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(55)
        self.setMaximumHeight(75)
        self._gains = [0.0] * 10

    def set_gains(self, gains):
        self._gains = list(gains)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, BG_CURVE)

        # Grid
        p.setPen(QPen(GRID_COL, 1))
        for i in range(1, 4):
            p.drawLine(0, int(i*H/4), W, int(i*H/4))
        for i in range(1, 10):
            p.drawLine(int(i*W/10), 0, int(i*W/10), H)

        # Zero line
        p.setPen(QPen(ZERO_COL, 1, Qt.PenStyle.DashLine))
        p.drawLine(0, H//2, W, H//2)

        # Build points
        pts = []
        for i, g in enumerate(self._gains):
            x = (i / (len(self._gains)-1)) * W
            norm = (g - MIN_DB) / (MAX_DB - MIN_DB)
            y = max(3.0, min(H-3.0, H - norm * H))
            pts.append(QPointF(x, y))

        if len(pts) < 2:
            return

        path = QPainterPath()
        path.moveTo(pts[0])
        for i in range(1, len(pts)):
            prev, curr = pts[i-1], pts[i]
            cpx = (prev.x() + curr.x()) / 2
            path.cubicTo(QPointF(cpx, prev.y()), QPointF(cpx, curr.y()), curr)

        fill = QPainterPath(path)
        fill.lineTo(W, H); fill.lineTo(0, H); fill.closeSubpath()
        p.fillPath(fill, QBrush(FILL_COL))

        grad = QLinearGradient(0, 0, W, 0)
        grad.setColorAt(0.0, QColor(0, 229, 255))
        grad.setColorAt(0.5, QColor(123, 47, 255))
        grad.setColorAt(1.0, QColor(255, 77, 109))
        pen = QPen(QBrush(grad), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawPath(path)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(0, 229, 255)))
        for pt in pts:
            p.drawEllipse(pt, 3, 3)
        p.end()


class EQBandWidget(QWidget):
    gain_changed = pyqtSignal(int, float)

    def __init__(self, band_index: int, freq_label: str, parent=None):
        super().__init__(parent)
        self.band_index = band_index
        self._ai_mode   = False
        self._gain_db   = 0.0
        self.setMinimumWidth(36)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 4, 2, 4)
        layout.setSpacing(2)

        self.val_label = QLabel("+0.0")
        self.val_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.val_label.setFixedHeight(16)
        self.val_label.setStyleSheet(
            "font-size: 9px; font-family: 'JetBrains Mono', Consolas, monospace; color: #6B7280;")

        self.slider = QSlider(Qt.Orientation.Vertical)
        self.slider.setRange(int(MIN_DB * 10), int(MAX_DB * 10))
        self.slider.setValue(0)
        self.slider.setTickPosition(QSlider.TickPosition.NoTicks)
        self.slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.slider.setMinimumHeight(100)
        self._apply_style()
        self.slider.valueChanged.connect(self._on_slider)

        freq_lbl = QLabel(freq_label)
        freq_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        freq_lbl.setFixedHeight(13)
        freq_lbl.setStyleSheet(
            "font-size: 8px; font-family: 'JetBrains Mono', Consolas, monospace; color: #6B7280;")

        layout.addWidget(self.val_label)
        layout.addWidget(self.slider, stretch=1)
        layout.addWidget(freq_lbl)

    def set_gain(self, db: float, ai: bool = False):
        self._ai_mode = ai
        self._gain_db = db
        self.slider.blockSignals(True)
        self.slider.setValue(int(db * 10))
        self.slider.blockSignals(False)
        self._update_label(db)
        self._apply_style()

    def _on_slider(self, raw: int):
        db = raw / 10.0
        self._gain_db = db
        self._ai_mode = False
        self._update_label(db)
        self._apply_style()
        self.gain_changed.emit(self.band_index, db)

    def _update_label(self, db: float):
        sign = "+" if db > 0 else ""
        text = f"{sign}{db:.1f}"
        colour = "#00E5FF" if db > 0.05 else "#FF4D6D" if db < -0.05 else "#6B7280"
        self.val_label.setText(text)
        self.val_label.setStyleSheet(
            f"font-size: 9px; font-family: 'JetBrains Mono', Consolas, monospace; color: {colour};")

    def _apply_style(self):
        if self._ai_mode:
            thumb, glow = "#7B2FFF", "rgba(123,47,255,0.5)"
        elif abs(self._gain_db) > 6:
            thumb, glow = "#FF4D6D", "rgba(255,77,109,0.5)"
        else:
            thumb, glow = "#00E5FF", "rgba(0,229,255,0.4)"

        self.slider.setStyleSheet(f"""
            QSlider::groove:vertical {{
                background: #1E2330; border: 1px solid #2A3040;
                width: 4px; border-radius: 2px;
            }}
            QSlider::handle:vertical {{
                background: {thumb}; border: 2px solid #111318;
                width: 18px; height: 18px;
                margin: 0 -7px; border-radius: 9px;
            }}
            QSlider::handle:vertical:hover {{
                width: 22px; height: 22px;
                margin: 0 -9px; border-radius: 11px;
            }}
            QSlider::sub-page:vertical {{
                background: {thumb}; opacity: 0.3; border-radius: 2px;
            }}
        """)


class EQPanel(QWidget):
    band_changed = pyqtSignal(int, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.curve = EQCurveWidget()
        layout.addWidget(self.curve)

        sliders_widget = QWidget()
        sliders_layout = QHBoxLayout(sliders_widget)
        sliders_layout.setContentsMargins(0, 0, 0, 0)
        sliders_layout.setSpacing(2)

        self._bands: list[EQBandWidget] = []
        for i, lbl in enumerate(EQ_BAND_LABELS):
            band = EQBandWidget(i, lbl)
            band.gain_changed.connect(self._on_band_changed)
            self._bands.append(band)
            sliders_layout.addWidget(band)

        layout.addWidget(sliders_widget, stretch=1)

    def set_gains(self, gains: list[float], ai: bool = False):
        for i, g in enumerate(gains):
            self._bands[i].set_gain(g, ai=ai)
        self.curve.set_gains(gains)

    def set_band(self, index: int, gain_db: float, ai: bool = False):
        self._bands[index].set_gain(gain_db, ai=ai)
        self.curve.set_gains(self.get_gains())

    def get_gains(self) -> list[float]:
        return [b._gain_db for b in self._bands]

    def _on_band_changed(self, index: int, gain_db: float):
        self.curve.set_gains(self.get_gains())
        self.band_changed.emit(index, gain_db)