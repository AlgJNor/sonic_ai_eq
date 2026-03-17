"""
trainer.py — Real-data training system for SonicAI EQ
======================================================
Two data sources:
  1. MP3/FLAC/WAV folder scan  — reads ID3 genre tags via mutagen,
     decodes audio via soundfile, extracts features, stores samples
  2. Live labelling            — while audio plays through VB-Cable,
     user clicks a genre button → current feature buffer is saved as
     a labelled sample

All samples persist to  sonicai_training_data.json  next to main.py.
The classifier is retrained on the full dataset every time new samples
are added (fast: <1s for <5000 samples).

Public API
----------
TrainingStore   — loads/saves/manages labelled feature samples
TrainingWorker  — QThread that scans a folder in the background
"""
from __future__ import annotations

import os
import json
import time
import threading
import numpy as np
from pathlib import Path
from typing import Optional, Callable

from PyQt6.QtCore import QThread, pyqtSignal, QObject

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

TRAINING_FILE = Path(__file__).parent.parent / "sonicai_training_data.json"
MIN_SAMPLES_PER_CLASS = 3    # need at least this many to train
MIN_CLASSES_TO_TRAIN  = 2    # need at least 2 genres


# ---------------------------------------------------------------------------
# Training data store
# ---------------------------------------------------------------------------

class TrainingStore:
    """
    Holds labelled feature vectors, persists them to JSON.
    Thread-safe via a simple lock.
    """

    def __init__(self, path: Path = TRAINING_FILE):
        self._path    = path
        self._lock    = threading.Lock()
        # { genre_name: [[feat0, feat1, ...], ...] }
        self._samples: dict[str, list[list[float]]] = {}
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_sample(self, genre: str, features: np.ndarray):
        """Add one labelled feature vector."""
        with self._lock:
            if genre not in self._samples:
                self._samples[genre] = []
            self._samples[genre].append(features.tolist())
            self._save()

    def add_samples_bulk(self, genre: str, features_list: list[np.ndarray]):
        """Add many samples at once (used by folder import)."""
        with self._lock:
            if genre not in self._samples:
                self._samples[genre] = []
            for f in features_list:
                self._samples[genre].append(f.tolist())
            self._save()

    def get_dataset(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Returns (X, y, class_names) for sklearn fitting.
        Only includes genres with >= MIN_SAMPLES_PER_CLASS samples.
        Returns (None, None, []) if not enough data.
        """
        with self._lock:
            X, y, names = [], [], []
            for i, (genre, samples) in enumerate(sorted(self._samples.items())):
                if len(samples) >= MIN_SAMPLES_PER_CLASS:
                    for s in samples:
                        X.append(s)
                        y.append(i)
                    names.append(genre)
            if len(names) < MIN_CLASSES_TO_TRAIN:
                return None, None, []
            return np.array(X, dtype=np.float32), np.array(y), names

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {g: len(s) for g, s in self._samples.items()}

    def total_samples(self) -> int:
        return sum(self.counts().values())

    def clear_genre(self, genre: str):
        with self._lock:
            self._samples.pop(genre, None)
            self._save()

    def clear_all(self):
        with self._lock:
            self._samples.clear()
            self._save()

    def has_enough_data(self) -> bool:
        _, _, names = self.get_dataset()
        return len(names) >= MIN_CLASSES_TO_TRAIN

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self):
        try:
            self._path.write_text(
                json.dumps(self._samples, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[TrainingStore] Save failed: {e}")

    def _load(self):
        try:
            if self._path.exists():
                self._samples = json.loads(
                    self._path.read_text(encoding="utf-8"))
                print(f"[TrainingStore] Loaded {self.total_samples()} samples "
                      f"across {len(self._samples)} genres from {self._path.name}")
        except Exception as e:
            print(f"[TrainingStore] Load failed (starting fresh): {e}")
            self._samples = {}


# ---------------------------------------------------------------------------
# Classifier builder (same feature space as ai_engine.py)
# ---------------------------------------------------------------------------

def build_classifier_from_store(store: TrainingStore):
    """
    Train a classifier on the stored samples.
    Returns (pipeline, class_names) or (None, []) if not enough data.
    """
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.utils import shuffle as sk_shuffle
    except ImportError:
        print("[Trainer] scikit-learn not available")
        return None, []

    X, y, names = store.get_dataset()
    if X is None:
        return None, []

    X, y = sk_shuffle(X, y, random_state=42)

    # Data augmentation: add small Gaussian noise to each sample (3x)
    X_aug = [X]
    rng = np.random.default_rng(0)
    for _ in range(3):
        noise = rng.normal(0, 0.02, X.shape).astype(np.float32)
        X_aug.append(np.clip(X + noise, 0, None))
    X_all = np.vstack(X_aug)
    y_all = np.tile(y, 4)

    n_classes = len(names)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=42,
            class_weight="balanced",
        )),
    ])
    pipe.fit(X_all, y_all)
    counts = store.counts()
    print(f"[Trainer] Trained on {len(X)} real samples across {n_classes} genres: "
          + ", ".join(f"{n}({counts.get(n,0)})" for n in names))
    return pipe, names


# ---------------------------------------------------------------------------
# MP3 folder scanner (runs in a QThread)
# ---------------------------------------------------------------------------

class FolderScanWorker(QThread):
    """
    Scans a folder for audio files, reads ID3 genre tags,
    decodes audio, extracts features, stores samples.

    Signals
    -------
    progress(int, int, str)   — (files_done, files_total, current_file)
    sample_added(str, int)    — (genre, total_for_genre)
    finished_scan(int, int)   — (files_processed, samples_added)
    error(str)                — error message
    """
    progress     = pyqtSignal(int, int, str)
    sample_added = pyqtSignal(str, int)
    finished_scan = pyqtSignal(int, int)
    error        = pyqtSignal(str)

    SUPPORTED_EXT = {".mp3", ".flac", ".wav", ".ogg", ".m4a", ".aac"}
    SEGMENT_SEC   = 10    # seconds of audio to analyse per file
    SAMPLE_RATE   = 44100

    def __init__(self, folder: str, store: TrainingStore,
                 extract_fn: Callable, sr: int = 44100, bs: int = 512):
        super().__init__()
        self._folder     = Path(folder)
        self._store      = store
        self._extract_fn = extract_fn
        self._sr         = sr
        self._bs         = bs
        self._stop       = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self._scan()
        except Exception as e:
            self.error.emit(str(e))

    def _scan(self):
        # Collect audio files
        files = [
            f for f in self._folder.rglob("*")
            if f.suffix.lower() in self.SUPPORTED_EXT
        ]
        if not files:
            self.error.emit(f"No audio files found in {self._folder}")
            return

        processed = 0
        added     = 0

        for i, fpath in enumerate(files):
            if self._stop:
                break

            self.progress.emit(i, len(files), fpath.name)

            # Try to read genre tag
            genre = self._read_genre_tag(fpath)
            if not genre:
                continue

            # Decode audio
            audio = self._decode_audio(fpath)
            if audio is None:
                continue

            # Extract features from middle segment
            feats = self._features_from_audio(audio)
            if feats is None:
                continue

            self._store.add_sample(genre, feats)
            added += 1
            processed += 1
            counts = self._store.counts()
            self.sample_added.emit(genre, counts.get(genre, 0))

        self.finished_scan.emit(processed, added)

    def _read_genre_tag(self, path: Path) -> Optional[str]:
        """Read ID3/Vorbis genre tag. Returns cleaned genre string or None."""
        try:
            import mutagen
            from mutagen.mp3  import MP3
            from mutagen.flac import FLAC
            from mutagen.mp4  import MP4
            from mutagen.oggvorbis import OggVorbis

            ext  = path.suffix.lower()
            tags = None

            if ext == ".mp3":
                audio = MP3(path)
                tags  = audio.tags
                if tags:
                    genre = str(tags.get("TCON", "")).strip()
                    # ID3v1 numeric genres like "(17)" → name
                    genre = self._clean_id3_genre(genre)
                    return genre if genre else None

            elif ext == ".flac":
                audio = FLAC(path)
                genre = (audio.get("genre") or audio.get("GENRE") or [""])[0]
                return genre.strip() or None

            elif ext in (".m4a", ".aac"):
                audio = MP4(path)
                genre = (audio.tags or {}).get("\xa9gen", [""])[0]
                return genre.strip() or None

            elif ext == ".ogg":
                audio = OggVorbis(path)
                genre = (audio.get("genre") or [""])[0]
                return genre.strip() or None

            elif ext == ".wav":
                # WAV rarely has genre tags — try filename heuristic
                return self._genre_from_filename(path)

        except Exception:
            pass

        # Last resort: try filename
        return self._genre_from_filename(path)

    @staticmethod
    def _clean_id3_genre(raw: str) -> str:
        """Convert ID3v1 numeric genres like '(17)' to name strings."""
        ID3V1_GENRES = [
            "Blues","Classic Rock","Country","Dance","Disco","Funk","Grunge",
            "Hip-Hop","Jazz","Metal","New Age","Oldies","Other","Pop","R&B",
            "Rap","Reggae","Rock","Techno","Industrial","Alternative","Ska",
            "Death Metal","Pranks","Soundtrack","Euro-Techno","Ambient",
            "Trip-Hop","Vocal","Jazz+Funk","Fusion","Trance","Classical",
            "Instrumental","Acid","House","Game","Sound Clip","Gospel","Noise",
            "AlternRock","Bass","Soul","Punk","Space","Meditative",
            "Instrumental Pop","Instrumental Rock","Ethnic","Gothic","Darkwave",
            "Techno-Industrial","Electronic","Pop-Folk","Eurodance","Dream",
            "Southern Rock","Comedy","Cult","Gangsta","Top 40","Christian Rap",
            "Pop/Funk","Jungle","Native American","Cabaret","New Wave",
            "Psychedelic","Rave","Showtunes","Trailer","Lo-Fi","Tribal",
            "Acid Punk","Acid Jazz","Polka","Retro","Musical","Rock & Roll",
            "Hard Rock",
        ]
        import re
        m = re.match(r'\((\d+)\)', raw)
        if m:
            idx = int(m.group(1))
            return ID3V1_GENRES[idx] if idx < len(ID3V1_GENRES) else raw
        return raw.strip("() ")

    @staticmethod
    def _genre_from_filename(path: Path) -> Optional[str]:
        """
        Heuristic: if folder or filename contains a known genre keyword,
        use that. E.g.  /music/Jazz/song.wav  or  hiphop_beat.mp3
        """
        KNOWN = {
            "blues","classical","country","disco","hiphop","hip-hop","hip_hop",
            "jazz","metal","pop","reggae","rock","electronic","edm","rnb","r&b",
            "folk","soul","funk","punk","alternative","indie","techno","house",
        }
        CANONICAL = {
            "hiphop":"Hip-hop","hip-hop":"Hip-hop","hip_hop":"Hip-hop",
            "rnb":"R&B","r&b":"R&B","blues":"Blues","classical":"Classical",
            "country":"Country","disco":"Disco","jazz":"Jazz","metal":"Metal",
            "pop":"Pop","reggae":"Reggae","rock":"Rock","electronic":"Electronic",
            "edm":"Electronic","folk":"Folk","soul":"Soul","funk":"Funk",
            "punk":"Punk","alternative":"Alternative","indie":"Alternative",
            "techno":"Electronic","house":"Electronic",
        }
        text = (path.stem + " " + path.parent.name).lower()
        for kw in KNOWN:
            if kw in text:
                return CANONICAL.get(kw, kw.capitalize())
        return None

    def _decode_audio(self, path: Path) -> Optional[np.ndarray]:
        """
        Decode audio file to mono float32 array at self._sr.
        Tries soundfile first, then scipy for WAV.
        """
        try:
            import soundfile as sf
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            # Resample if needed (simple: just trim/pad, good enough for features)
            mono = data.mean(axis=1)
            if sr != self._sr:
                # Basic linear interpolation resample
                target_len = int(len(mono) * self._sr / sr)
                mono = np.interp(
                    np.linspace(0, len(mono)-1, target_len),
                    np.arange(len(mono)), mono)
            return mono.astype(np.float32)
        except Exception:
            pass

        # Fallback: scipy for WAV
        if path.suffix.lower() == ".wav":
            try:
                from scipy.io import wavfile
                sr, data = wavfile.read(str(path))
                if data.ndim > 1:
                    data = data.mean(axis=1)
                mono = data.astype(np.float32)
                if mono.max() > 1.0:
                    mono /= 32768.0
                if sr != self._sr:
                    target_len = int(len(mono) * self._sr / sr)
                    mono = np.interp(
                        np.linspace(0, len(mono)-1, target_len),
                        np.arange(len(mono)), mono)
                return mono.astype(np.float32)
            except Exception:
                pass

        return None

    def _features_from_audio(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract feature vector from audio array.
        Takes the middle SEGMENT_SEC seconds for stability.
        """
        try:
            seg_len  = self.SEGMENT_SEC * self._sr
            if len(audio) < seg_len:
                # Too short — use whole file
                segment = audio
            else:
                # Take middle segment
                mid   = len(audio) // 2
                start = max(0, mid - seg_len // 2)
                segment = audio[start:start + seg_len]

            # Build FFT magnitude frames
            hop    = self._bs
            frames = []
            window = np.hanning(self._bs)
            for s in range(0, len(segment) - self._bs, hop):
                chunk  = segment[s:s + self._bs]
                mag    = np.abs(np.fft.rfft(chunk * window)).astype(np.float32)
                frames.append(mag)

            if len(frames) < 10:
                return None

            return self._extract_fn(frames, self._sr, self._bs)
        except Exception as e:
            print(f"[FolderScan] Feature extraction failed: {e}")
            return None