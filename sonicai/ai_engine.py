"""
ai_engine.py — SonicAI EQ Genre Classifier
==========================================
Uses real labelled training data when available (via TrainingStore),
falls back to synthetic baseline only when no real data exists.

The classifier is hot-swappable: call retrain() after adding new samples
and the next analysis call will use the updated model.
"""
from __future__ import annotations
import numpy as np
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional
import threading

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.utils import shuffle as sk_shuffle
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Genre labels & EQ presets
# ---------------------------------------------------------------------------

class GenreLabel(Enum):
    UNKNOWN     = auto()
    BLUES       = auto()
    CLASSICAL   = auto()
    COUNTRY     = auto()
    DISCO       = auto()
    ELECTRONIC  = auto()
    FOLK        = auto()
    HIPHOP      = auto()
    JAZZ        = auto()
    METAL       = auto()
    POP         = auto()
    REGGAE      = auto()
    RNB         = auto()
    ROCK        = auto()
    ALTERNATIVE = auto()

LABEL_NAMES = {
    GenreLabel.UNKNOWN:     "Unknown",
    GenreLabel.BLUES:       "Blues",
    GenreLabel.CLASSICAL:   "Classical",
    GenreLabel.COUNTRY:     "Country",
    GenreLabel.DISCO:       "Disco",
    GenreLabel.ELECTRONIC:  "Electronic",
    GenreLabel.FOLK:        "Folk",
    GenreLabel.HIPHOP:      "Hip-hop",
    GenreLabel.JAZZ:        "Jazz",
    GenreLabel.METAL:       "Metal",
    GenreLabel.POP:         "Pop",
    GenreLabel.REGGAE:      "Reggae",
    GenreLabel.RNB:         "R&B",
    GenreLabel.ROCK:        "Rock",
    GenreLabel.ALTERNATIVE: "Alternative",
}

# Reverse map: display name → label (used when training store names genres)
NAME_TO_LABEL: dict[str, GenreLabel] = {v: k for k, v in LABEL_NAMES.items()}
# Extra aliases from ID3 tags
NAME_TO_LABEL.update({
    "Hip-Hop": GenreLabel.HIPHOP,
    "Hip Hop": GenreLabel.HIPHOP,
    "R&B":     GenreLabel.RNB,
    "Rhythm And Blues": GenreLabel.RNB,
    "Classic Rock": GenreLabel.ROCK,
    "Hard Rock": GenreLabel.ROCK,
    "Death Metal": GenreLabel.METAL,
    "Heavy Metal": GenreLabel.METAL,
    "Electronic": GenreLabel.ELECTRONIC,
    "Electronica": GenreLabel.ELECTRONIC,
    "EDM": GenreLabel.ELECTRONIC,
    "Techno": GenreLabel.ELECTRONIC,
    "House": GenreLabel.ELECTRONIC,
    "Indie": GenreLabel.ALTERNATIVE,
    "Indie Rock": GenreLabel.ALTERNATIVE,
    "Folk": GenreLabel.FOLK,
    "Acoustic": GenreLabel.FOLK,
})

class EQPresetLibrary:
    PRESETS: dict[GenreLabel, list[float]] = {
        GenreLabel.UNKNOWN:     [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        GenreLabel.BLUES:       [ 4,  3,  2,  1,  0,  1,  2,  3,  3,  2],
        GenreLabel.CLASSICAL:   [-2,  0,  1,  2,  1,  0,  1,  2,  4,  4],
        GenreLabel.COUNTRY:     [ 3,  2,  1,  0, -1,  1,  2,  3,  3,  2],
        GenreLabel.DISCO:       [ 5,  5,  3,  1, -1, -1,  0,  2,  4,  4],
        GenreLabel.ELECTRONIC:  [ 7,  7,  4,  1, -2, -2,  0,  1,  4,  5],
        GenreLabel.FOLK:        [ 1,  2,  2,  2,  1,  1,  2,  3,  3,  2],
        GenreLabel.HIPHOP:      [ 9,  8,  5,  2, -1, -2,  0,  2,  2,  2],
        GenreLabel.JAZZ:        [-1,  1,  3,  3,  1,  0,  2,  3,  2,  1],
        GenreLabel.METAL:       [ 6,  5,  3, -1, -2,  0,  2,  5,  5,  4],
        GenreLabel.POP:         [ 3,  4,  2,  0, -2, -1,  1,  3,  5,  4],
        GenreLabel.REGGAE:      [ 6,  5,  3,  2,  0, -1,  0,  1,  2,  2],
        GenreLabel.RNB:         [ 6,  5,  3,  2,  0, -1,  0,  2,  3,  3],
        GenreLabel.ROCK:        [ 4,  3,  2, -1, -2,  1,  3,  5,  4,  3],
        GenreLabel.ALTERNATIVE: [ 3,  2,  1,  0, -1,  1,  2,  4,  4,  3],
    }
    @classmethod
    def get(cls, label: GenreLabel) -> list[float]:
        return list(cls.PRESETS.get(label, cls.PRESETS[GenreLabel.UNKNOWN]))


# ---------------------------------------------------------------------------
# Feature extraction  (12 features, 1/f-robust)
# ---------------------------------------------------------------------------

def extract_features(frames: list[np.ndarray],
                     sample_rate: int,
                     block_size: int) -> np.ndarray:
    if len(frames) < 5:
        return np.zeros(12, dtype=np.float32)

    freqs = np.fft.rfftfreq(block_size, d=1.0 / sample_rate)
    arr   = np.stack(frames).astype(np.float64)
    mean  = arr.mean(axis=0)

    def band_e(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return float((mean[m] ** 2).sum()) + 1e-12

    total  = (mean ** 2).sum() + 1e-12
    sub_e  = band_e(20,   80)
    bass_e = band_e(80,   250)
    lmid_e = band_e(250,  1000)
    mid_e  = band_e(1000, 4000)
    hmid_e = band_e(4000, 8000)

    bass_dominance = (sub_e + bass_e) / total
    mid_dominance  = mid_e / total
    sub_present    = sub_e / (bass_e + 1e-12)
    bass_vs_lmid   = bass_e / (lmid_e + 1e-12)
    lmid_vs_mid    = lmid_e / (mid_e  + 1e-12)
    mid_vs_hmid    = mid_e  / (hmid_e + 1e-12)

    valid  = freqs > 50
    log_f  = np.log10(freqs[valid] + 1e-12)
    log_p  = np.log10(mean[valid] ** 2 + 1e-12)
    slope  = float(np.polyfit(log_f, log_p, 1)[0]) / 10.0 if len(log_f) > 2 else -0.2
    slope  = np.clip(slope, -1.0, 0.0)

    mag_sum  = mean.sum() + 1e-12
    centroid = float((mean * freqs).sum() / mag_sum) / (sample_rate / 2)

    rms   = np.sqrt((arr ** 2).mean(axis=1))
    dyn   = float(rms.std() / (rms.mean() + 1e-12))

    rms_diff     = np.diff(rms)
    attack_ratio = float((rms_diff > 0).mean())

    bass_mask    = (freqs >= 80) & (freqs < 250)
    bass_rms     = np.sqrt((arr[:, bass_mask] ** 2).mean(axis=1))
    bass_consistency = float(1.0 - np.clip(
        bass_rms.std() / (bass_rms.mean() + 1e-12), 0, 1))

    safe     = np.clip(mean, 1e-12, None)
    flatness = float(np.exp(np.mean(np.log(safe))) / safe.mean())

    return np.array([
        bass_dominance, mid_dominance, sub_present,
        bass_vs_lmid, lmid_vs_mid, mid_vs_hmid,
        slope, centroid,
        dyn, attack_ratio, bass_consistency, flatness,
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Synthetic fallback (used only when no real training data exists)
# ---------------------------------------------------------------------------

def _build_synthetic_classifier():
    """Minimal synthetic classifier — only used before any real data is added."""
    if not SKLEARN_AVAILABLE:
        return None, []

    # Very conservative profiles — only strongly distinctive genres
    # to avoid the overfitting we saw with more genres
    profiles = {
        "Hip-hop":   dict(mean=[0.17,0.32,0.00,0.63,0.83,3.41,-0.11,0.33,0.02,0.52,0.90,0.82],
                          std= [0.04,0.05,0.00,0.12,0.14,0.70, 0.03,0.04,0.01,0.05,0.04,0.05]),
        "Classical": dict(mean=[0.02,0.30,0.00,0.16,0.33,1.80,-0.05,0.43,0.23,0.51,0.83,0.97],
                          std= [0.01,0.05,0.00,0.04,0.06,0.45, 0.02,0.04,0.08,0.04,0.06,0.01]),
        "Jazz":      dict(mean=[0.02,0.35,0.00,0.11,0.38,2.32,-0.06,0.41,0.19,0.49,0.86,0.94],
                          std= [0.01,0.05,0.00,0.04,0.07,0.55, 0.03,0.04,0.07,0.05,0.05,0.03]),
        "Rock":      dict(mean=[0.04,0.32,0.00,0.30,0.39,2.34,-0.06,0.42,0.01,0.50,0.91,0.95],
                          std= [0.01,0.05,0.00,0.07,0.07,0.50, 0.02,0.03,0.01,0.04,0.04,0.02]),
        "Pop":       dict(mean=[0.01,0.15,0.00,0.28,0.30,0.72,-0.01,0.49,0.01,0.52,0.94,1.00],
                          std= [0.01,0.03,0.00,0.06,0.06,0.15, 0.02,0.03,0.01,0.04,0.03,0.01]),
        "Reggae":    dict(mean=[0.20,0.30,0.00,0.67,0.99,3.41,-0.11,0.32,0.03,0.52,0.89,0.81],
                          std= [0.04,0.05,0.00,0.13,0.16,0.70, 0.03,0.04,0.02,0.05,0.04,0.05]),
    }

    rng = np.random.default_rng(0)
    X, y, names = [], [], []
    for i, (name, prof) in enumerate(profiles.items()):
        mu  = np.array(prof["mean"], dtype=np.float32)
        sig = np.array(prof["std"],  dtype=np.float32)
        s   = rng.normal(mu, sig, (400, len(mu))).astype(np.float32)
        X.append(s); y.extend([i]*400); names.append(name)

    from sklearn.utils import shuffle as sk_shuffle
    X_all, y_all = sk_shuffle(np.vstack(X), np.array(y), random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=80, max_depth=7,
                                        n_jobs=1, random_state=42)),
    ])
    pipe.fit(X_all, y_all)
    print("[AIEngine] Using synthetic fallback classifier (6 genres)")
    return pipe, names


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    label:      GenreLabel
    label_name: str
    confidence: float
    all_scores: dict[str, float]
    eq_gains:   list[float]


# ---------------------------------------------------------------------------
# AI Engine
# ---------------------------------------------------------------------------

class AIEngine:
    BUFFER_FRAMES  = 172
    ANALYSIS_EVERY = 86

    def __init__(self, sample_rate: int = 44100, block_size: int = 512):
        self._sr    = sample_rate
        self._bs    = block_size
        self._buf:  list[np.ndarray] = []
        self._count = 0
        self._lock  = threading.Lock()

        # Classifier (hot-swappable)
        self._clf        = None
        self._clf_names: list[str] = []   # class index → display name
        self._using_real = False

        self._smoothed: dict[str, float] = {}
        self.audio_active = False
        self._ready = False
        self._last  = DetectionResult(
            GenreLabel.UNKNOWN, "Unknown", 0.0, {},
            EQPresetLibrary.get(GenreLabel.UNKNOWN))

        if SKLEARN_AVAILABLE:
            clf, names = _build_synthetic_classifier()
            if clf is not None:
                self._clf       = clf
                self._clf_names = names
                self._ready     = True
        else:
            print("[AIEngine] scikit-learn not installed")

    def update_stream_params(self, sample_rate: int, block_size: int):
        self._sr = sample_rate
        self._bs = block_size
        self._buf.clear()
        self._smoothed.clear()
        print(f"[AIEngine] Stream: {sample_rate}Hz / {block_size} samples")

    def retrain(self, store) -> bool:
        """
        Retrain on real data from TrainingStore.
        Returns True if successful.
        """
        from sonicai.trainer import build_classifier_from_store
        clf, names = build_classifier_from_store(store)
        if clf is None:
            return False
        with self._lock:
            self._clf        = clf
            self._clf_names  = names
            self._using_real = True
            self._smoothed.clear()
        print(f"[AIEngine] Retrained on real data — {len(names)} genres: {names}")
        return True

    @property
    def ready(self): return self._ready

    @property
    def using_real_data(self): return self._using_real

    def push_frame(self, fft_mag: np.ndarray):
        rms = float(np.sqrt(np.mean(fft_mag ** 2)))
        self.audio_active = rms > 1e-5
        self._buf.append(fft_mag.copy())
        if len(self._buf) > self.BUFFER_FRAMES:
            self._buf.pop(0)
        self._count += 1
        if self._count % self.ANALYSIS_EVERY == 0:
            self._analyse()

    def get_result(self) -> DetectionResult:
        return self._last

    def get_current_features(self) -> Optional[np.ndarray]:
        """Return features for the current buffer (used for live labelling)."""
        if len(self._buf) < 40:
            return None
        return extract_features(self._buf, self._sr, self._bs)

    def _analyse(self):
        if not self._ready or len(self._buf) < 40:
            return
        try:
            feats = extract_features(self._buf, self._sr, self._bs)

            with self._lock:
                clf   = self._clf
                names = self._clf_names

            probs   = clf.predict_proba([feats])[0]
            classes = clf.classes_

            raw: dict[str, float] = {}
            for i, cv in enumerate(classes):
                name = names[int(cv)] if int(cv) < len(names) else f"class_{cv}"
                raw[name] = float(probs[i])

            a = 0.3
            for name, score in raw.items():
                self._smoothed[name] = a*score + (1-a)*self._smoothed.get(name, score)
            # Decay genres no longer in current model
            for name in list(self._smoothed):
                if name not in raw:
                    self._smoothed[name] *= 0.9

            sorted_scores = dict(sorted(
                self._smoothed.items(), key=lambda x: x[1], reverse=True))
            top_name  = next(iter(sorted_scores))
            top_conf  = sorted_scores[top_name]
            top_label = NAME_TO_LABEL.get(top_name, GenreLabel.UNKNOWN)

            self._last = DetectionResult(
                label=top_label, label_name=top_name,
                confidence=top_conf, all_scores=sorted_scores,
                eq_gains=EQPresetLibrary.get(top_label))

            src = "real" if self._using_real else "synth"
            print(f"[AIEngine:{src}] {top_name} {top_conf:.0%}  |  " +
                  "  ".join(f"{k[:5]}:{v:.2f}"
                            for k, v in list(sorted_scores.items())[:4]))

        except Exception as e:
            print(f"[AIEngine] Error: {e}")