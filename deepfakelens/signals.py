"""Transparent per-signal authenticity checks for DeepfakeLens AI.

Input is *feature-level* evidence that a real deployment extracts upstream
(face-landmark tracker -> lip aperture + eye-aspect-ratio series, audio
envelope extractor, FFT of face-crop residuals, container metadata reader).
This module turns that evidence into five auditable suspicion scores in
[0, 1] (0 = looks authentic, 1 = looks manipulated), each with a
human-readable explanation. No black box: every mapping below is a stated
piecewise rule a reviewer can recompute by hand.
"""
from __future__ import annotations

import math
import statistics

FPS = 25.0  # feature series are sampled at 25 frames/second


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _ramp(x: float, good: float, bad: float) -> float:
    """0 at/below `good`, 1 at/above `bad`, linear between (good < bad)."""
    if x <= good:
        return 0.0
    if x >= bad:
        return 1.0
    return (x - good) / (bad - good)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def pearson(a, b) -> float:
    """Pearson correlation; 0.0 for constant/degenerate series."""
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    a, b = a[:n], b[:n]
    ma, mb = _mean(a), _mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) *
                    sum((y - mb) ** 2 for y in b))
    return num / den if den > 1e-12 else 0.0


def cross_correlation_lag(lip, audio, max_lag: int = 8):
    """Best alignment of lip-motion vs audio-energy series.

    Returns (lag_frames, peak_correlation). Positive lag means the audio
    envelope is *delayed* relative to lip motion (audio[t] matches
    lip[t-lag]). Searching lags is the real audio-visual sync measurement:
    a dubbed / lip-synced fake aligns best at a large lag, or not at all.
    """
    best_lag, best_corr = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            pairs_a, pairs_b = lip[:len(lip) - lag or None], audio[lag:]
        else:
            pairs_a, pairs_b = lip[-lag:], audio[:len(audio) + lag or None]
        n = min(len(pairs_a), len(pairs_b))
        if n < 10:
            continue
        corr = pearson(pairs_a[:n], pairs_b[:n])
        if corr > best_corr:
            best_lag, best_corr = lag, corr
    return best_lag, (best_corr if best_corr > -2 else 0.0)


def sync_signal(lip, audio) -> dict:
    """Audio-visual sync offset: authentic speech aligns within ~1 frame."""
    lag, peak = cross_correlation_lag(lip, audio)
    offset_ms = lag * 1000.0 / FPS
    suspicion = _ramp(abs(offset_ms), good=40.0, bad=150.0)
    return {
        "name": "av_sync", "suspicion": round(suspicion, 4),
        "offset_ms": round(offset_ms, 1), "lag_frames": lag,
        "peak_correlation": round(peak, 4),
        "explanation": (
            f"audio envelope aligns best {offset_ms:+.0f} ms vs lip motion "
            f"(authentic speech: within about +/-45 ms)"),
    }


def lip_audio_signal(lip, audio) -> dict:
    """Lip-motion vs audio-energy correlation at the best alignment.

    Even a perfectly re-timed dub cannot make the *shape* of mouth motion
    match a different voice track; authentic speech correlates strongly.
    """
    _, peak = cross_correlation_lag(lip, audio)
    zero = pearson(lip, audio)
    suspicion = 1.0 - _ramp(peak, good=0.30, bad=0.75)
    return {
        "name": "lip_audio_correlation", "suspicion": round(suspicion, 4),
        "peak_correlation": round(peak, 4),
        "zero_lag_correlation": round(zero, 4),
        "explanation": (
            f"lip-motion/audio-energy correlation {peak:.2f} at best "
            f"alignment (authentic speech typically 0.80+)"),
    }


def detect_blinks(ear, threshold: float = 0.16, min_gap: int = 4):
    """Blink onsets = eye-aspect-ratio dips below threshold."""
    onsets, i = [], 0
    while i < len(ear):
        if ear[i] < threshold:
            onsets.append(i)
            i += min_gap
            while i < len(ear) and ear[i] < threshold:
                i += 1
        else:
            i += 1
    return onsets


def blink_signal(ear, duration_s: float) -> dict:
    """Blink / eye-aspect temporal pattern.

    Authentic blinking: roughly 8-35 per minute, irregular intervals,
    lively EAR variance. Classic face-swap failure modes: almost no
    blinks, metronome-regular blinks, or a frozen eye region (flat EAR).
    """
    onsets = detect_blinks(ear)
    rate = len(onsets) / duration_s * 60.0 if duration_s > 0 else 0.0
    intervals = [(b - a) / FPS for a, b in zip(onsets, onsets[1:])]
    cv = (_std(intervals) / _mean(intervals)) if len(intervals) >= 2 \
        and _mean(intervals) > 0 else 0.0
    ear_std = _std(ear)
    # Rate: too few or implausibly many blinks is suspicious.
    if rate < 8:
        rate_s = _ramp(8 - rate, good=0.0, bad=7.0)
    elif rate > 35:
        rate_s = _ramp(rate - 35, good=0.0, bad=25.0)
    else:
        rate_s = 0.0
    # Regularity: only meaningful with >=3 intervals.
    regular_s = (1.0 - _ramp(cv, good=0.08, bad=0.35)) \
        if len(intervals) >= 3 else 0.0
    flat_s = 1.0 - _ramp(ear_std, good=0.008, bad=0.035)
    suspicion = _clamp(0.55 * rate_s + 0.45 * regular_s + 0.35 * flat_s)
    return {
        "name": "blink_pattern", "suspicion": round(suspicion, 4),
        "blink_rate_per_min": round(rate, 1), "blinks": len(onsets),
        "interval_cv": round(cv, 3), "ear_std": round(ear_std, 4),
        "explanation": (
            f"{rate:.0f} blinks/min, interval variability CV {cv:.2f}, "
            f"eye-aspect std {ear_std:.3f} (authentic: 8-35/min, "
            f"irregular, lively)"),
    }


def spectral_signal(high_freq_ratio: float, spectral_flatness: float,
                    boundary_noise: float) -> dict:
    """Spectral / blending artefacts from the face-crop residual FFT.

    Face-swap blending and upsampling leave excess high-frequency energy,
    flatter (more noise-like) spectra, and a noisy blend boundary.
    Heavy recompression of an authentic clip can mimic part of this,
    which is why this signal alone never decides the verdict.
    """
    hf_s = _ramp(high_freq_ratio, good=0.20, bad=0.42)
    flat_s = _ramp(spectral_flatness, good=0.28, bad=0.55)
    bound_s = _ramp(boundary_noise, good=0.16, bad=0.40)
    suspicion = _clamp(0.40 * hf_s + 0.30 * flat_s + 0.30 * bound_s)
    return {
        "name": "spectral_artefacts", "suspicion": round(suspicion, 4),
        "high_freq_ratio": round(high_freq_ratio, 3),
        "spectral_flatness": round(spectral_flatness, 3),
        "boundary_noise": round(boundary_noise, 3),
        "explanation": (
            f"high-frequency energy {high_freq_ratio:.2f}, spectral "
            f"flatness {spectral_flatness:.2f}, blend-boundary noise "
            f"{boundary_noise:.2f}"),
    }


def metadata_signal(meta: dict) -> dict:
    """Metadata / provenance signals (C2PA-style manifest, encoder,
    timestamps). Missing provenance is weak evidence on its own —
    messaging apps strip it from authentic clips too — so it carries the
    smallest fusion weight; *contradictory* metadata is stronger.
    """
    points, reasons = 0.0, []
    if not meta.get("provenance_manifest"):
        points += 0.30
        reasons.append("no provenance manifest")
    if meta.get("metadata_stripped"):
        points += 0.15
        reasons.append("container metadata stripped")
    if not meta.get("encoder_known", True):
        points += 0.20
        reasons.append("unrecognised encoder string")
    if meta.get("timestamp_inconsistent"):
        points += 0.25
        reasons.append("creation/edit timestamps inconsistent")
    if meta.get("fps_resolution_mismatch"):
        points += 0.20
        reasons.append("declared fps/resolution mismatch stream")
    suspicion = _clamp(points)
    return {
        "name": "metadata_provenance", "suspicion": round(suspicion, 4),
        "flags": reasons,
        "explanation": ("; ".join(reasons) if reasons
                        else "provenance manifest present, metadata consistent"),
    }


SIGNAL_NAMES = ["av_sync", "lip_audio_correlation", "blink_pattern",
                "spectral_artefacts", "metadata_provenance"]


def all_signals(clip) -> list[dict]:
    """Run every signal on one clip (duck-typed: see dataset.Clip)."""
    return [
        sync_signal(clip.lip_aperture, clip.audio_energy),
        lip_audio_signal(clip.lip_aperture, clip.audio_energy),
        blink_signal(clip.eye_aspect, clip.duration_s),
        spectral_signal(clip.high_freq_ratio, clip.spectral_flatness,
                        clip.boundary_noise),
        metadata_signal(clip.metadata),
    ]
