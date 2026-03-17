"""
window.py — SonicAI EQ Main Window
"""
from __future__ import annotations
import numpy as np
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QSizePolicy, QFrame,
                               QSpacerItem, QMessageBox, QScrollArea)
from PyQt6.QtCore    import Qt, QTimer, pyqtSignal, QObject, pyqtSlot
from PyQt6.QtGui     import QColor, QPalette, QBrush

from sonicai.widgets  import SpectrumWidget, EQPanel, SidebarWidget
from sonicai.audio_engine import AudioEngine, BLOCK_SIZE
from sonicai.ai_engine    import AIEngine, GenreLabel, extract_features
from sonicai.trainer      import TrainingStore, FolderScanWorker
from sonicai.widgets.training_panel import TrainingPanel


class _Bridge(QObject):
    spectrum_ready  = pyqtSignal(object)
    detection_ready = pyqtSignal(object)


PRESETS: dict[str, list[float]] = {
    "Flat":     [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    "Bass+":    [ 8,  7,  5,  2,  0, -1, -1,  0,  1,  2],
    "Vocal":    [-1,  0,  0,  1,  3,  4,  4,  3,  2,  1],
    "Loudness": [ 5,  4,  2,  0, -1, -2, -1,  1,  3,  5],
    "Treble+":  [-1,  0,  0,  0,  1,  2,  3,  4,  5,  6],
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SonicAI EQ")
        self.resize(1100, 700)
        self.setMinimumSize(900, 600)

        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window,       QColor(10, 11, 14))
        pal.setColor(QPalette.ColorRole.WindowText,   QColor(232, 234, 240))
        pal.setColor(QPalette.ColorRole.Base,         QColor(17, 19, 24))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor(24, 28, 35))
        pal.setColor(QPalette.ColorRole.Text,         QColor(232, 234, 240))
        pal.setColor(QPalette.ColorRole.ButtonText,   QColor(232, 234, 240))
        pal.setColor(QPalette.ColorRole.Button,       QColor(30, 35, 48))
        self.setPalette(pal)

        self._audio       = AudioEngine()
        self._ai          = AIEngine()
        self._store       = TrainingStore()
        self._scan_worker = None
        self._bridge = _Bridge()
        self._auto_eq_enabled = True
        self._active_preset   = "AI Auto"

        self._audio.spectrum_callback = self._on_spectrum_audio_thread
        self._bridge.spectrum_ready.connect(self._on_spectrum_ui)
        self._bridge.detection_ready.connect(self._on_detection_ui)

        self._ai_timer = QTimer(self)
        self._ai_timer.setInterval(500)
        self._ai_timer.timeout.connect(self._poll_ai)
        self._ai_timer.start()

        self._build_ui()
        self._populate_devices()
        self._start_audio()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        central.setStyleSheet("background: #0A0B0E;")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Title bar
        root.addWidget(self._make_title_bar())

        # Middle row
        middle = QWidget()
        mid_layout = QHBoxLayout(middle)
        mid_layout.setContentsMargins(0, 0, 0, 0)
        mid_layout.setSpacing(0)

        self.sidebar = SidebarWidget()
        self.sidebar.auto_eq_toggled.connect(self._on_auto_eq_toggled)
        self.sidebar.device_changed.connect(self._on_device_changed)
        mid_layout.addWidget(self.sidebar)

        # Right panel
        right = QWidget()
        right.setStyleSheet("background: #0A0B0E;")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # Spectrum
        self.spectrum = SpectrumWidget()
        self.spectrum.setFixedHeight(95)
        right_layout.addWidget(self.spectrum)

        div = QFrame()
        div.setFrameShape(QFrame.Shape.HLine)
        div.setFixedHeight(1)
        div.setStyleSheet("background: rgba(255,255,255,0.07); border: none;")
        right_layout.addWidget(div)

        # EQ section — scrollable so nothing gets cut off
        eq_scroll = QScrollArea()
        eq_scroll.setWidgetResizable(True)
        eq_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        eq_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        eq_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        eq_container = QWidget()
        eq_container.setStyleSheet("background: #0A0B0E;")
        eq_layout = QVBoxLayout(eq_container)
        eq_layout.setContentsMargins(18, 12, 18, 12)
        eq_layout.setSpacing(8)

        # Header
        header = QWidget()
        header.setStyleSheet("background: transparent;")
        hdr_layout = QHBoxLayout(header)
        hdr_layout.setContentsMargins(0, 0, 0, 0)
        hdr_layout.setSpacing(8)

        title = QLabel("Equalizer")
        title.setStyleSheet(
            "font-family: 'Syne','Segoe UI',sans-serif; font-size: 15px;"
            "font-weight: 800; color: #E8EAF0;")
        hdr_layout.addWidget(title)
        hdr_layout.addStretch()

        self._preset_btns: dict[str, QPushButton] = {}
        for name in ["Flat", "AI Auto", "Bass+", "Vocal", "Loudness", "Treble+"]:
            btn = self._make_preset_btn(name)
            btn.clicked.connect(lambda _, n=name: self._apply_preset(n))
            self._preset_btns[name] = btn
            hdr_layout.addWidget(btn)

        eq_layout.addWidget(header)

        # EQ panel (curve + 10 sliders)
        self.eq_panel = EQPanel()
        self.eq_panel.band_changed.connect(self._on_band_changed)
        self.eq_panel.setMinimumHeight(220)
        eq_layout.addWidget(self.eq_panel, stretch=1)

        eq_scroll.setWidget(eq_container)
        right_layout.addWidget(eq_scroll, stretch=1)

        self._train_panel = TrainingPanel()
        self._train_panel.setFixedWidth(240)
        self._train_panel.setVisible(False)
        self._train_panel.genre_labelled.connect(self._on_live_label)
        self._train_panel.scan_requested.connect(self._on_scan_requested)
        self._train_panel.retrain_requested.connect(self._on_retrain)
        mid_layout.addWidget(right, stretch=1)
        mid_layout.addWidget(self._train_panel)
        root.addWidget(middle, stretch=1)
        root.addWidget(self._make_status_bar())

    def _make_title_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(32)
        bar.setStyleSheet("background:#111318; border-bottom:1px solid rgba(255,255,255,0.07);")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 10, 0)
        layout.setSpacing(10)

        icon = QLabel("◉")
        icon.setStyleSheet("color:#00E5FF; font-size:12px;")
        layout.addWidget(icon)

        lbl = QLabel("SONICAI EQ")
        lbl.setStyleSheet(
            "font-family:'Syne','Segoe UI',sans-serif; font-size:11px;"
            "font-weight:600; letter-spacing:0.12em; color:#00E5FF;")
        layout.addWidget(lbl)
        layout.addStretch()

        ai_lbl = QLabel("SonicNet v2.4")
        ai_lbl.setStyleSheet(
            "font-size:9px; color:#7B2FFF; font-family:'JetBrains Mono',Consolas,monospace;")
        layout.addWidget(ai_lbl)

        self._train_toggle = QPushButton("Train AI")
        self._train_toggle.setCheckable(True)
        self._train_toggle.setFixedHeight(20)
        self._train_toggle.setStyleSheet(
            "QPushButton{padding:0 8px;border-radius:4px;font-size:9px;"
            "font-family:'JetBrains Mono',Consolas,monospace;"
            "border:1px solid rgba(123,47,255,0.5);color:#7B2FFF;background:transparent;}"
            "QPushButton:checked{background:rgba(123,47,255,0.15);}"
            "QPushButton:hover{border-color:#7B2FFF;}")
        self._train_toggle.toggled.connect(self._toggle_train_panel)
        layout.addWidget(self._train_toggle)

        for col in ["#FF5F57","#FFBD2E","#28CA41"]:
            b = QPushButton()
            b.setFixedSize(12,12)
            b.setStyleSheet(
                f"QPushButton{{background:{col};border-radius:6px;border:none;}}"
                f"QPushButton:hover{{border:1px solid rgba(0,0,0,0.3);}}")
            layout.addWidget(b)
        return bar

    def _make_preset_btn(self, name: str) -> QPushButton:
        btn = QPushButton(name)
        self._style_preset_btn(btn, name == "AI Auto")
        return btn

    @staticmethod
    def _style_preset_btn(btn: QPushButton, active: bool):
        if active:
            btn.setStyleSheet("""
                QPushButton {
                    padding: 4px 11px; border-radius: 4px;
                    font-family: 'JetBrains Mono', Consolas, monospace;
                    font-size: 9px; letter-spacing: 0.06em;
                    border: 1px solid #00E5FF; color: #00E5FF;
                    background: rgba(0,229,255,0.08);
                }
            """)
        else:
            btn.setStyleSheet("""
                QPushButton {
                    padding: 4px 11px; border-radius: 4px;
                    font-family: 'JetBrains Mono', Consolas, monospace;
                    font-size: 9px; letter-spacing: 0.06em;
                    border: 1px solid rgba(255,255,255,0.10); color: #6B7280;
                    background: transparent;
                }
                QPushButton:hover { border-color: rgba(0,229,255,0.35); color: #00E5FF; }
            """)

    def _make_status_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(44)
        bar.setStyleSheet("background:#111318; border-top:1px solid rgba(255,255,255,0.07);")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(14)

        col = QVBoxLayout(); col.setSpacing(1)
        col.addWidget(self._muted_lbl("Output"))
        self.output_lbl = QLabel("Detecting…")
        self.output_lbl.setStyleSheet("font-size:11px; color:#E8EAF0;")
        col.addWidget(self.output_lbl)
        layout.addLayout(col)
        layout.addWidget(self._vsep())

        for ch in ("L","R"):
            c = QVBoxLayout(); c.setSpacing(2)
            c.addWidget(self._muted_lbl(ch))
            m = _LevelMeter(); m.setFixedSize(80, 5)
            setattr(self, f"meter_{ch.lower()}", m)
            c.addWidget(m)
            layout.addLayout(c)

        layout.addWidget(self._vsep())

        self.latency_lbl = QLabel("Latency: —")
        self.latency_lbl.setStyleSheet(
            "font-size:9px; color:#6B7280; font-family:'JetBrains Mono',Consolas,monospace;")
        layout.addWidget(self.latency_lbl)
        layout.addStretch()

        ai_col = "#28CA41" if self._ai.ready else "#FF4D6D"
        ai_status = "AI Ready" if self._ai.ready else "Install scikit-learn"
        self.ai_engine_lbl = QLabel(ai_status)
        self.ai_engine_lbl.setStyleSheet(
            f"font-size:9px; color:{ai_col}; font-family:'JetBrains Mono',Consolas,monospace;")
        layout.addWidget(self.ai_engine_lbl)

        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(80)
        self._meter_timer.timeout.connect(self._tick_meters)
        self._meter_timer.start()
        self._meter_phase = 0.0
        return bar

    @staticmethod
    def _muted_lbl(text):
        l = QLabel(text)
        l.setStyleSheet("font-size:9px; color:#6B7280; font-family:'JetBrains Mono',Consolas,monospace;")
        return l

    @staticmethod
    def _vsep():
        f = QFrame(); f.setFrameShape(QFrame.Shape.VLine)
        f.setFixedHeight(18)
        f.setStyleSheet("color:rgba(255,255,255,0.07);")
        return f

    # ------------------------------------------------------------------
    def _populate_devices(self):
        try:
            devices = AudioEngine.list_devices()
            outputs = [d["name"] for d in devices if d["max_outputs"] > 0]
            self.sidebar.set_devices(outputs)
            if outputs:
                self.output_lbl.setText(outputs[0])
        except Exception:
            self.sidebar.set_devices(["Default Output"])

    def _start_audio(self):
        try:
            self._audio.start()
            self._ai.update_stream_params(self._audio.sample_rate, BLOCK_SIZE)
            self.latency_lbl.setText("Latency: <span style='color:#28CA41'>~2ms</span>")
            self.latency_lbl.setTextFormat(Qt.TextFormat.RichText)
        except RuntimeError as exc:
            QMessageBox.warning(self, "Audio Stream Warning", str(exc))
            self.latency_lbl.setText("Audio: offline (UI demo mode)")

    # ------------------------------------------------------------------
    def _on_spectrum_audio_thread(self, mag):
        self._ai.push_frame(mag)
        self._bridge.spectrum_ready.emit(mag)

    @pyqtSlot(object)
    def _on_spectrum_ui(self, mag):
        self.spectrum.push_spectrum(mag)

    def _poll_ai(self):
        result = self._ai.get_result()
        self._bridge.detection_ready.emit(result)

    @pyqtSlot(object)
    def _on_detection_ui(self, result):
        self.sidebar.update_detection(result.all_scores)
        if not self._ai.audio_active:
            self.sidebar.set_now_playing("No audio detected", "—")
            self.sidebar.set_ai_status("Waiting for audio")
        elif result.label != GenreLabel.UNKNOWN and result.confidence > 0.15:
            self.sidebar.set_now_playing(result.label_name, "System Audio · VB-Cable")
            self.sidebar.set_ai_status(f"{result.label_name} · {int(result.confidence*100)}%")
        else:
            self.sidebar.set_now_playing("Analyzing...", "System Audio · VB-Cable")
            self.sidebar.set_ai_status("Detecting genre...")

        if self._auto_eq_enabled and self._active_preset == "AI Auto":
            self.eq_panel.set_gains(result.eq_gains, ai=True)
            self._audio.set_all_bands(result.eq_gains)

    def _on_auto_eq_toggled(self, enabled: bool):
        self._auto_eq_enabled = enabled
        if enabled:
            self._active_preset = "AI Auto"
            self._refresh_preset_buttons("AI Auto")

    def _on_device_changed(self, name: str):
        self.output_lbl.setText(name)

    def _on_band_changed(self, index: int, gain_db: float):
        self._auto_eq_enabled = False
        self.sidebar.auto_eq_switch.set_checked(False)
        self._audio.set_band(index, gain_db)

    def _apply_preset(self, name: str):
        self._active_preset = name
        self._refresh_preset_buttons(name)
        if name == "AI Auto":
            self._auto_eq_enabled = True
            self.sidebar.auto_eq_switch.set_checked(True)
            return
        self._auto_eq_enabled = False
        self.sidebar.auto_eq_switch.set_checked(False)
        gains = PRESETS.get(name, [0.0]*10)
        self.eq_panel.set_gains(gains, ai=False)
        self._audio.set_all_bands(gains)

    def _refresh_preset_buttons(self, active):
        for name, btn in self._preset_btns.items():
            self._style_preset_btn(btn, name == active)

    def _tick_meters(self):
        import math
        self._meter_phase += 0.12
        l = 0.5 + 0.32 * abs(math.sin(self._meter_phase * 0.9))
        r = 0.5 + 0.30 * abs(math.sin(self._meter_phase * 1.1 + 0.5))
        self.meter_l.set_value(l)
        self.meter_r.set_value(r)

    def _toggle_train_panel(self, visible: bool):
        self._train_panel.setVisible(visible)
        if visible:
            self._train_panel.update_counts(self._store.counts(), self._ai.using_real_data)

    def _on_live_label(self, genre: str):
        feats = self._ai.get_current_features()
        if feats is None:
            return
        self._store.add_sample(genre, feats)
        self._train_panel.update_counts(self._store.counts(), self._ai.using_real_data)
        print(f"[Train] Labelled '{genre}' ({self._store.counts().get(genre,0)} samples)")

    def _on_scan_requested(self, folder: str):
        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.stop()
        self._scan_worker = FolderScanWorker(
            folder=folder, store=self._store, extract_fn=extract_features,
            sr=self._audio.sample_rate, bs=BLOCK_SIZE)
        self._scan_worker.progress.connect(self._train_panel.set_scan_progress)
        self._scan_worker.finished_scan.connect(self._on_scan_done)
        self._scan_worker.error.connect(lambda e: self._train_panel.scan_status.setText(f"Error: {e}"))
        self._scan_worker.start()

    def _on_scan_done(self, processed: int, added: int):
        self._train_panel.set_scan_done(processed, added)
        self._train_panel.update_counts(self._store.counts(), self._ai.using_real_data)
        if self._store.has_enough_data():
            self._on_retrain()

    def _on_retrain(self):
        ok = self._ai.retrain(self._store)
        if ok:
            self._train_panel.update_counts(self._store.counts(), self._ai.using_real_data)
            self.ai_engine_lbl.setText("AI: Real data ✓")
            self.ai_engine_lbl.setStyleSheet(
                "font-size:9px; color:#28CA41; font-family:'JetBrains Mono',Consolas,monospace;")

    def closeEvent(self, event):
        self._ai_timer.stop()
        self._meter_timer.stop()
        self._audio.stop()
        event.accept()


class _LevelMeter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0.0

    def set_value(self, v):
        self._value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter, QBrush, QLinearGradient
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.setBrush(QBrush(QColor(30,35,48))); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(0, 0, W, H, 2, 2)
        fw = int(W * self._value)
        if fw > 0:
            g = QLinearGradient(0,0,W,0)
            g.setColorAt(0.0, QColor(0,229,255))
            g.setColorAt(0.6, QColor(123,47,255))
            g.setColorAt(1.0, QColor(255,77,109))
            p.setBrush(QBrush(g))
            p.drawRoundedRect(0, 0, fw, H, 2, 2)
        p.end()