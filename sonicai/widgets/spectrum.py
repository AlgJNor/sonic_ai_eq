"""
widgets/spectrum.py — Real-time spectrum analyser widget
"""
from __future__ import annotations
import numpy as np
from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore    import Qt, QTimer, QRectF
from PyQt6.QtGui     import (QPainter, QColor, QLinearGradient,
                              QPen, QFont, QFontMetrics, QPainterPath)

BG_COLOR   = QColor(10, 11, 14)
GRID_COLOR = QColor(255, 255, 255, 12)
AXIS_COLOR = QColor(80, 86, 96)
PEAK_COLOR = QColor(255, 255, 255, 160)

GRAD_STOPS = [
    (0.00, QColor(0,   229, 255)),
    (0.40, QColor(123,  47, 255)),
    (0.75, QColor(220,  50, 120)),
    (1.00, QColor(255,  77, 109)),
]

# Fewer labels so they all fit comfortably
FREQ_LABELS = [
    (20,    "20"),
    (100,   "100"),
    (500,   "500"),
    (1000,  "1k"),
    (5000,  "5k"),
    (10000, "10k"),
    (20000, "20k"),
]

BAR_COUNT   = 64
SAMPLE_RATE = 44100
BLOCK_SIZE  = 512
PEAK_DECAY  = 0.01
BAR_ALPHA   = 0.85
AXIS_H      = 18   # px for frequency labels at bottom


def _log_bin_edges(n_bars, fft_len, sr, f_min=20.0, f_max=20000.0):
    freqs = np.fft.rfftfreq(fft_len, d=1.0/sr)
    log_edges = np.logspace(np.log10(f_min), np.log10(f_max), n_bars+1)
    edges = []
    for i in range(n_bars):
        lo = int(np.searchsorted(freqs, log_edges[i]))
        hi = int(np.searchsorted(freqs, log_edges[i+1]))
        hi = max(lo+1, min(hi, len(freqs)-1))
        edges.append((lo, hi))
    return edges

_BIN_EDGES = _log_bin_edges(BAR_COUNT, BLOCK_SIZE, SAMPLE_RATE)

def _freq_to_x(f, f_min=20.0, f_max=20000.0):
    return (np.log10(f) - np.log10(f_min)) / (np.log10(f_max) - np.log10(f_min))


class SpectrumWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(80)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

        self._bar_heights = np.zeros(BAR_COUNT, dtype=np.float32)
        self._peaks       = np.zeros(BAR_COUNT, dtype=np.float32)
        self._peak_hold   = np.zeros(BAR_COUNT, dtype=np.float32)
        self._raw_db      = None

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

        self._axis_font = QFont("Consolas", 7)

    def push_spectrum(self, db_magnitudes: np.ndarray):
        self._raw_db = db_magnitudes

    def _tick(self):
        if self._raw_db is not None:
            self._update_bars(self._raw_db)
        self.update()

    def _update_bars(self, db: np.ndarray):
        # Resize bin edges if block size changed
        global _BIN_EDGES
        expected_len = BLOCK_SIZE // 2 + 1
        if len(db) != expected_len:
            n = len(db)
            _BIN_EDGES = _log_bin_edges(BAR_COUNT, (n-1)*2, SAMPLE_RATE)

        norm = (db - (-80.0)) / 80.0
        for i, (lo, hi) in enumerate(_BIN_EDGES):
            hi = min(hi, len(norm)-1)
            bar = float(np.clip(norm[lo:hi+1].mean(), 0.0, 1.0))
            alpha = 0.55 if bar > self._bar_heights[i] else 0.10
            self._bar_heights[i] = alpha*bar + (1-alpha)*self._bar_heights[i]

            if self._bar_heights[i] >= self._peaks[i]:
                self._peaks[i]     = self._bar_heights[i]
                self._peak_hold[i] = 40
            else:
                if self._peak_hold[i] > 0:
                    self._peak_hold[i] -= 1
                else:
                    self._peaks[i] = max(0.0, self._peaks[i] - PEAK_DECAY)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        plot_h = H - AXIS_H

        painter.fillRect(0, 0, W, H, BG_COLOR)

        # Subtle horizontal grid lines only (no dB labels — saves width)
        painter.setPen(QPen(GRID_COLOR, 1))
        for i in range(1, 4):
            y = int(i * plot_h / 4)
            painter.drawLine(0, y, W, y)

        # Bars — with horizontal padding so bars don't touch window edges
        PAD    = 8
        plot_w = W - PAD * 2
        bw     = plot_w / BAR_COUNT
        gap    = max(0.8, bw * 0.10)

        for i in range(BAR_COUNT):
            h_norm = self._bar_heights[i]
            bar_px = max(1.0, h_norm * plot_h)
            x      = PAD + i * bw + gap
            w      = bw - gap * 2
            y_top  = plot_h - bar_px
            t      = i / BAR_COUNT

            col     = self._lerp_colour(t)
            col_top = col.lighter(125)
            col_top.setAlpha(int(255 * BAR_ALPHA))
            col.setAlpha(int(255 * BAR_ALPHA * 0.65))

            grad = QLinearGradient(x, y_top, x, plot_h)
            grad.setColorAt(0.0, col_top)
            grad.setColorAt(1.0, col)

            path = QPainterPath()
            r = min(1.5, w / 3)
            path.addRoundedRect(QRectF(x, y_top, w, bar_px), r, r)
            painter.fillPath(path, grad)

            pk = self._peaks[i]
            if pk > 0.01:
                py = int(plot_h - pk * plot_h)
                pk_col = self._lerp_colour(t)
                pk_col.setAlpha(180)
                painter.setPen(QPen(pk_col, 1.0))
                painter.drawLine(int(x), py, int(x + w), py)

        # Frequency axis labels — drawn last so they sit on top cleanly
        painter.setFont(self._axis_font)
        fm = QFontMetrics(self._axis_font)
        painter.setPen(QPen(AXIS_COLOR))

        PAD = 8
        for freq, label in FREQ_LABELS:
            nx     = _freq_to_x(freq)
            x_px   = int(PAD + nx * (W - PAD * 2))
            tw     = fm.horizontalAdvance(label)
            x_draw = max(PAD, min(W - PAD - tw, x_px - tw // 2))
            painter.drawText(x_draw, plot_h + 2, tw, AXIS_H,
                             Qt.AlignmentFlag.AlignLeft, label)

        painter.end()

    @staticmethod
    def _lerp_colour(t: float) -> QColor:
        t = max(0.0, min(1.0, t))
        for i in range(len(GRAD_STOPS)-1):
            p0, c0 = GRAD_STOPS[i]
            p1, c1 = GRAD_STOPS[i+1]
            if p0 <= t <= p1:
                a = (t-p0)/(p1-p0)
                return QColor(
                    int(c0.red()   + a*(c1.red()   - c0.red())),
                    int(c0.green() + a*(c1.green() - c0.green())),
                    int(c0.blue()  + a*(c1.blue()  - c0.blue())),
                )
        return GRAD_STOPS[-1][1]