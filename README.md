# SonicAI EQ

A real-time system-wide equalizer for Windows with a live spectrum visualizer
and AI-powered genre detection that automatically tunes your EQ.

---

## Features

- **10-band parametric EQ** — ±12 dB per band, biquad IIR filters
- **Real-time spectrum visualizer** — 80-bar log-frequency display, ~60 fps
- **AI genre detection** — classifies audio content every 0.5 s; auto-tunes EQ
- **System-wide capture** — routes through all audio from your default output
- **Preset library** — Flat, Bass+, Vocal, Loudness, Treble+, and AI Auto
- **Low latency** — PortAudio WASAPI backend, ~2 ms processing overhead

---

## Quick Start (Windows)

### 1. Install Python 3.10+

Download from https://python.org — make sure to check "Add Python to PATH".

### 2. Install dependencies

Open a terminal in this folder and run:

```
pip install -r requirements.txt
```

### 3. Enable loopback audio (Windows)

SonicAI EQ needs to hear what your speakers are playing.
The easiest method is to install **VB-Cable** (free virtual audio cable):

1. Download from https://vb-audio.com/Cable/
2. Run the installer (requires a reboot)
3. In Windows Sound Settings → set **CABLE Input** as your default output
4. Set **CABLE Output** as your default input (the loopback source)

Alternatively, enable **Stereo Mix** in your sound card's driver settings.

### 4. Run

```
python main.py
```

---

## Controls

| Control | Action |
|---------|--------|
| Drag a band slider | Set that band's gain manually (disables AI auto-EQ) |
| **AI Auto** button | Re-enable AI auto-EQ mode |
| **Flat / Bass+ / Vocal / Loudness / Treble+** | Apply a preset curve |
| Auto-EQ toggle | Enable/disable AI real-time adjustment |
| Output device dropdown | Select which device to monitor |

---

## Architecture

```
main.py
  └─ sonicai/
       ├─ audio_engine.py   ← PortAudio WASAPI loopback capture + IIR EQ
       ├─ ai_engine.py      ← spectral feature extraction + RF classifier
       └─ widgets/
            ├─ spectrum.py  ← 80-bar log spectrum visualizer (QPainter)
            ├─ eq_widget.py ← Bezier EQ curve + 10 band faders
            └─ sidebar.py   ← Now-playing card, genre scores, toggle
```

### Audio pipeline

```
WASAPI Loopback (system output)
        ↓
  sounddevice callback (48 kHz, 1024-frame blocks)
        ↓
  EQProcessor (10 × BiquadFilter in series)
        ↓
  Default output device     +     FFT magnitude → AIEngine / SpectrumWidget
```

### AI pipeline

Every 25 audio blocks (~0.5 s):
1. Extract 14 spectral features from the rolling frame buffer
2. Feed to a RandomForest classifier (80 trees, trained on synthetic data)
3. Map top label → EQ preset gains
4. If Auto-EQ is on, apply gains to the EQ bands

---

## Packaging as a .exe (optional)

```
pip install pyinstaller
pyinstaller --onefile --windowed --name SonicAI_EQ main.py
```

The executable will be in the `dist/` folder.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "Could not open audio stream" | See step 3 above — install VB-Cable |
| No spectrum activity | Make sure audio is actually playing |
| AI always shows "Unknown" | Install scikit-learn: `pip install scikit-learn` |
| High CPU usage | Reduce `BAR_COUNT` in `widgets/spectrum.py` (default 80) |

---

## License

MIT — free to use, modify, and distribute.
