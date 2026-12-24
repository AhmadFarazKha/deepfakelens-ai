"""Seeded SYNTHETIC labelled clips for DeepfakeLens AI.

No real video, person, or recording is used. Each clip is feature-level
evidence (lip-aperture series, audio-energy series, eye-aspect-ratio
series at 25 fps, spectral scalars, metadata flags) generated from stated
distributions, so the detector's precision/recall can be measured against
ground truth. Authentic clips include hard cases (heavy recompression,
stripped metadata, noisy room audio, a reader who blinks rarely) and
manipulated clips include hard cases (well-synced dubs, blink-corrected
swaps) so the evaluation is not a trivial perfect score. Numbers measured
here are NOT real-world deepfake accuracy.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

FPS = 25


@dataclass
class Clip:
    clip_id: str
    label: int                 # 1 = manipulated, 0 = authentic
    kind: str                  # scenario name
    lip_aperture: list
    audio_energy: list
    eye_aspect: list
    high_freq_ratio: float
    spectral_flatness: float
    boundary_noise: float
    metadata: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.lip_aperture) / FPS


def _speech_envelope(rng: random.Random, n: int) -> list:
    """Smooth bursty envelope: syllable-like pulses with pauses."""
    out, level, target = [], 0.1, 0.1
    for i in range(n):
        if i % rng.randint(4, 9) == 0:
            target = rng.choice([0.05, 0.15, 0.45, 0.7, 0.9, 1.0])
        level += (target - level) * 0.45
        out.append(max(0.0, level + rng.gauss(0, 0.03)))
    return out


def _shift(series, lag: int, rng: random.Random, noise: float) -> list:
    """Series delayed by `lag` frames (negative = advanced), plus noise."""
    n = len(series)
    out = []
    for i in range(n):
        j = i - lag
        base = series[j] if 0 <= j < n else rng.uniform(0.0, 0.15)
        out.append(max(0.0, base + rng.gauss(0, noise)))
    return out


def _ear_series(rng, n, rate_per_min, interval_cv, baseline=0.30,
                jitter=0.012, flat=False):
    """Eye-aspect-ratio series with blinks at the requested rate/regularity."""
    ear = [baseline + (rng.gauss(0, 0.002) if flat else rng.gauss(0, jitter))
           for _ in range(n)]
    if rate_per_min <= 0:
        return ear
    mean_gap = FPS * 60.0 / rate_per_min
    t = rng.uniform(0.3, 1.0) * mean_gap
    while t < n - 4:
        centre = int(t)
        for k, depth in enumerate([0.55, 0.25, 0.30, 0.65]):
            if centre + k < n:
                ear[centre + k] = baseline * depth + rng.gauss(0, 0.008)
        gap = mean_gap * max(0.25, rng.gauss(1.0, interval_cv))
        t += gap
    return ear


def _meta(rng, provenance_p, stripped_p, encoder_known_p,
          timestamp_bad_p, mismatch_p):
    return {
        "provenance_manifest": rng.random() < provenance_p,
        "metadata_stripped": rng.random() < stripped_p,
        "encoder_known": rng.random() < encoder_known_p,
        "timestamp_inconsistent": rng.random() < timestamp_bad_p,
        "fps_resolution_mismatch": rng.random() < mismatch_p,
    }


def _clip(rng, clip_id, label, kind, *, audio_lag, audio_noise,
          decorrelate=False, mismatch=0.0, blink_rate=(14, 24), blink_cv=(0.35, 0.65),
          flat_eyes=False, hf=(0.10, 0.20), flatness=(0.14, 0.28),
          boundary=(0.06, 0.16), meta=(0.45, 0.30, 0.85, 0.05, 0.04),
          seconds=(8, 14)):
    n = int(rng.uniform(*seconds) * FPS)
    lip = _speech_envelope(rng, n)
    if decorrelate:
        audio = _speech_envelope(rng, n)  # a different voice track entirely
    else:
        audio = _shift(lip, audio_lag, rng, audio_noise)
        if mismatch:  # envelope partly from a different performance/track
            other = _speech_envelope(rng, n)
            audio = [(1 - mismatch) * a + mismatch * b
                     for a, b in zip(audio, other)]
    ear = _ear_series(rng, n, rng.uniform(*blink_rate),
                      rng.uniform(*blink_cv), flat=flat_eyes)
    return Clip(
        clip_id=clip_id, label=label, kind=kind, lip_aperture=lip,
        audio_energy=audio, eye_aspect=ear,
        high_freq_ratio=rng.uniform(*hf),
        spectral_flatness=rng.uniform(*flatness),
        boundary_noise=rng.uniform(*boundary),
        metadata=_meta(rng, *meta))


# --- scenario builders: (label, builder) ------------------------------------
def _authentic_clean(rng, cid):
    return _clip(rng, cid, 0, "authentic_clean",
                 audio_lag=rng.choice([0, 0, 1, -1]), audio_noise=0.06)


def _authentic_recompressed(rng, cid):
    # Messaging-app recompression: spectral artefacts + stripped metadata,
    # but sync/blink/lip-audio stay authentic. Hard false-alarm case.
    return _clip(rng, cid, 0, "authentic_recompressed",
                 audio_lag=rng.choice([0, 1, -1]), audio_noise=0.08, mismatch=0.05,
                 hf=(0.24, 0.40), flatness=(0.32, 0.50),
                 boundary=(0.16, 0.32),
                 meta=(0.05, 0.85, 0.55, 0.08, 0.10))


def _authentic_noisy_room(rng, cid):
    # Reverberant room: audio envelope smeared, correlation drops.
    return _clip(rng, cid, 0, "authentic_noisy_room",
                 audio_lag=rng.choice([1, 2, -1]), audio_noise=0.14, mismatch=0.30)


def _authentic_rare_blinker(rng, cid):
    # Reading from a screen: genuinely low blink rate.
    return _clip(rng, cid, 0, "authentic_rare_blinker",
                 audio_lag=rng.choice([0, 1]), audio_noise=0.07,
                 blink_rate=(4, 8), blink_cv=(0.30, 0.60))


def _fake_lipsync_dub(rng, cid):
    # Voice cloned/dubbed over real video: sync offset is the tell.
    return _clip(rng, cid, 1, "fake_lipsync_dub",
                 audio_lag=rng.choice([3, 4, 5, 6, -3, -4]),
                 audio_noise=0.08, mismatch=0.55,
                 meta=(0.08, 0.55, 0.50, 0.20, 0.12))


def _fake_face_swap(rng, cid):
    # Face swap: sync fine, blink + spectral artefacts are the tells.
    return _clip(rng, cid, 1, "fake_face_swap",
                 audio_lag=rng.choice([0, 1]), audio_noise=0.08,
                 mismatch=0.30, blink_rate=(1, 6), blink_cv=(0.10, 0.30),
                 hf=(0.30, 0.52), flatness=(0.38, 0.65),
                 boundary=(0.28, 0.52),
                 meta=(0.05, 0.65, 0.40, 0.25, 0.15))


def _fake_fully_synthetic(rng, cid):
    return _clip(rng, cid, 1, "fake_fully_synthetic",
                 audio_lag=rng.choice([2, 3, 4]), audio_noise=0.10,
                 decorrelate=rng.random() < 0.6, mismatch=0.50,
                 blink_rate=(16, 22), blink_cv=(0.03, 0.12),
                 hf=(0.28, 0.50), flatness=(0.35, 0.62),
                 boundary=(0.24, 0.48),
                 meta=(0.02, 0.75, 0.30, 0.35, 0.25))


def _fake_hard_polished(rng, cid):
    # Hard fake: editor fixed sync, blink correction applied, light
    # artefacts, provenance forged/stripped. Some of these will be missed;
    # that miss rate is published, not hidden.
    return _clip(rng, cid, 1, "fake_hard_polished",
                 audio_lag=rng.choice([1, 2, 3]), audio_noise=0.08,
                 mismatch=0.50, blink_rate=(7, 13),
                 blink_cv=(0.15, 0.35), hf=(0.22, 0.38),
                 flatness=(0.28, 0.48), boundary=(0.18, 0.34),
                 meta=(0.20, 0.50, 0.60, 0.15, 0.08))


SCENARIOS = {
    "authentic_clean": _authentic_clean,
    "authentic_recompressed": _authentic_recompressed,
    "authentic_noisy_room": _authentic_noisy_room,
    "authentic_rare_blinker": _authentic_rare_blinker,
    "fake_lipsync_dub": _fake_lipsync_dub,
    "fake_face_swap": _fake_face_swap,
    "fake_fully_synthetic": _fake_fully_synthetic,
    "fake_hard_polished": _fake_hard_polished,
}

# Per-split mix: balanced authentic/manipulated, hard cases well represented.
MIX = [("authentic_clean", 34), ("authentic_recompressed", 22),
       ("authentic_noisy_room", 14), ("authentic_rare_blinker", 10),
       ("fake_lipsync_dub", 22), ("fake_face_swap", 24),
       ("fake_fully_synthetic", 16), ("fake_hard_polished", 18)]


def _make_split(rng, prefix, scale):
    clips = []
    for kind, count in MIX:
        for i in range(int(count * scale)):
            clips.append(SCENARIOS[kind](rng, f"{prefix}-{kind}-{i:03d}"))
    rng.shuffle(clips)
    return clips


def generate_dataset(seed: int = 20261224):
    """(validation, test): threshold/weights sanity-checked on validation,
    headline numbers measured once on test. Both SYNTHETIC."""
    rng = random.Random(seed)
    validation = _make_split(rng, "VAL", scale=0.5)   # 80 clips
    test = _make_split(rng, "TEST", scale=1.0)        # 160 clips
    return validation, test


def clip_to_dict(clip: Clip) -> dict:
    return {
        "clip_id": clip.clip_id, "kind": clip.kind,
        "note": "SYNTHETIC feature-level clip (no real video/person)",
        "fps": FPS,
        "lip_aperture": [round(x, 4) for x in clip.lip_aperture],
        "audio_energy": [round(x, 4) for x in clip.audio_energy],
        "eye_aspect": [round(x, 4) for x in clip.eye_aspect],
        "high_freq_ratio": round(clip.high_freq_ratio, 4),
        "spectral_flatness": round(clip.spectral_flatness, 4),
        "boundary_noise": round(clip.boundary_noise, 4),
        "metadata": clip.metadata,
    }


def clip_from_dict(data: dict) -> Clip:
    return Clip(
        clip_id=data.get("clip_id", "user-clip"), label=-1,
        kind=data.get("kind", "user_supplied"),
        lip_aperture=[float(x) for x in data["lip_aperture"]],
        audio_energy=[float(x) for x in data["audio_energy"]],
        eye_aspect=[float(x) for x in data["eye_aspect"]],
        high_freq_ratio=float(data["high_freq_ratio"]),
        spectral_flatness=float(data["spectral_flatness"]),
        boundary_noise=float(data["boundary_noise"]),
        metadata=dict(data.get("metadata", {})))
