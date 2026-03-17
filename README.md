# SonicAI EQ

A real-time system-wide equalizer for Windows with a live spectrum visualizer,
AI-powered genre detection that automatically tunes your EQ, and a built-in
training system so the AI learns from your actual music library.

---

## Features

- **10-band parametric EQ** — ±12 dB per band, biquad IIR filters via scipy
- **Real-time spectrum visualizer** — 64-bar log-frequency display, ~60 fps
- **AI genre detection** — classifies audio every ~1 s and auto-tunes EQ
- **Self-improving AI** — train on your own music library (MP3/FLAC/WAV) or label songs live; classifier retrains instantly on real data
- **System-wide capture** — routes all audio through VB-Cable loopback
- **Preset library** — Flat, Bass+, Vocal, Loudness, Treble+, and AI Auto
- **Low latency** — 512-sample blocks (~11 ms at 44100 Hz)

---

## Quick Start (Windows)

### 1. Install Python 3.10+

Download from https://python.org — check "Add Python to PATH" during install.

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

For MP3/FLAC folder import (optional but recommended):

```powershell
pip install mutagen soundfile
```

### 3. Set up audio routing with VB-Cable

SonicAI EQ needs to intercept your system audio. Install **VB-Cable** (free):

1. Download from https://vb-audio.com/Cable/
2. Extract the zip and run `VBCABLE_Setup_x64.exe` as Administrator
3. Reboot when prompted
4. Right-click the speaker icon → Sound settings → set **Output** to `CABLE Input (VB-Audio Virtual Cable)`
5. Your audio now routes through the cable — SonicAI EQ captures it, applies EQ, and sends it to your real speakers

### 4. Run

```powershell
python main.py
```

---

## Controls

| Control | Action |
|---------|--------|
| Drag a band slider | Set that band's gain manually (disables AI Auto) |
| **AI Auto** button | Re-enable AI auto-EQ mode |
| **Flat / Bass+ / Vocal / Loudness / Treble+** | Apply a preset curve |
| Auto-EQ toggle (sidebar) | Enable/disable real-time AI adjustment |
| **Train AI** button (title bar) | Open the training panel |

---

## Training the AI

The AI ships with a synthetic fallback classifier. For accurate genre detection,
train it on your actual music using the built-in training panel.

### Option 1 — Folder import

1. Click **Train AI** in the title bar
2. Click **Choose Music Folder** and select your music library
3. The app reads ID3/Vorbis genre tags from your MP3s and FLACs automatically
4. Features are extracted from each file and saved to `sonicai_training_data.json`
5. The classifier retrains automatically once enough data is collected

### Option 2 — Live labelling

1. Play a song through your normal music app (routed via VB-Cable)
2. Open the **Train AI** panel
3. Click the correct genre button — that snapshot of audio features is saved
4. Repeat for several songs per genre
5. Click **Retrain Classifier** — the status bar shows "AI: Real data ✓"

Training data persists across restarts. The more songs you label, the better
the detection becomes.

---

## Architecture

```
main.py
  └─ sonicai/
       ├─ audio_engine.py    ← VB-Cable loopback capture + biquad IIR EQ
       ├─ ai_engine.py       ← 12-feature spectral extractor + RF classifier
       ├─ trainer.py         ← TrainingStore (JSON) + FolderScanWorker (QThread)
       └─ widgets/
            ├─ spectrum.py        ← 64-bar log spectrum visualizer (QPainter)
            ├─ eq_widget.py       ← Bezier EQ curve + 10 band faders
            ├─ sidebar.py         ← Now-playing card, genre scores, AI toggle
            └─ training_panel.py  ← Folder import + live labelling UI
```

### Audio pipeline

```
Music app → CABLE Input (Windows default output)
                  ↓
         VB-Cable carries audio
                  ↓
  sounddevice callback (44100 Hz, 512-sample blocks)
                  ↓
  EQProcessor (10 × BiquadFilter via scipy.lfilter)
                  ↓
  Real speakers/headphones    +    FFT magnitude → AIEngine + SpectrumWidget
```

### AI pipeline

Every ~1 second:
1. Extract 12 ratio-based spectral features from the rolling 2-second buffer
2. Features are level-invariant (ratios, not absolute values) so VB-Cable gain offsets don't affect classification
3. Feed to a RandomForest classifier trained on real labelled data (or synthetic fallback)
4. Smooth scores with exponential moving average for stable display
5. If Auto-EQ is on, apply the genre's EQ preset to the 10 bands

---

## Packaging as a .exe (optional)

```powershell
pip install pyinstaller
pyinstaller --onefile --windowed --name SonicAI_EQ main.py
```

The executable will be in the `dist/` folder.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| No audio / "Could not open audio stream" | Make sure Windows output is set to CABLE Input |
| Audio sounds doubled | Disable "Listen to this device" on Stereo Mix in Recording settings |
| Crackling or glitches | Increase `BLOCK_SIZE` in `audio_engine.py` from 512 to 1024 |
| AI always shows one genre | Open Train AI panel and add real labelled samples |
| High CPU usage | Reduce `BAR_COUNT` in `widgets/spectrum.py` (default 64) |
| App crashes on start | Run in a virtual environment: `python -m venv venv && venv\Scripts\activate` |
| Folder scan finds no files | Install mutagen and soundfile: `pip install mutagen soundfile` |

---

## License

MIT — free to use, modify, and distribute.