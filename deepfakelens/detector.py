"""Transparent evidence fusion + per-signal explainer for DeepfakeLens AI.

Fusion is a noisy-OR over the five signal suspicions:

    score = 1 - prod_i (1 - strength_i * suspicion_i)

Why not a weighted mean? Manipulations are usually visible in only one
or two channels (a dub breaks sync but not blinking; a face swap breaks
blinking/spectra but not sync). A mean dilutes that single strong tell
below any threshold that also clears recompressed authentic clips.
Noisy-OR lets one strong signal raise the score, lets independent weak
signals accumulate, and keeps weak-only evidence (metadata alone, max
contribution 0.25) from ever convicting on its own. Strengths are stated
constants a reviewer can recompute by hand; per-signal contribution in
the explainer is the exact leave-one-out score drop. This is a triage
score for human review, never a sole basis for accusing a person.
"""
from __future__ import annotations

from .signals import all_signals

# Evidence strength per signal (max score that signal alone can produce).
WEIGHTS = {
    "av_sync": 0.55,
    "lip_audio_correlation": 0.50,
    "blink_pattern": 0.42,
    "spectral_artefacts": 0.45,
    "metadata_provenance": 0.12,
}

DEFAULT_THRESHOLD = 0.35


def fuse(signals: list[dict], weights: dict | None = None) -> float:
    w = weights or WEIGHTS
    survival = 1.0
    for s in signals:
        if s["name"] in w:
            survival *= 1.0 - w[s["name"]] * min(1.0, max(0.0, s["suspicion"]))
    return 1.0 - survival


def analyse(clip, threshold: float = DEFAULT_THRESHOLD,
            weights: dict | None = None) -> dict:
    """Full verdict for one clip: score, label, ranked evidence."""
    return analyse_signals(clip.clip_id, clip.kind, all_signals(clip),
                           threshold=threshold, weights=weights)


def analyse_signals(clip_id: str, kind: str, signals: list[dict],
                    threshold: float = DEFAULT_THRESHOLD,
                    weights: dict | None = None) -> dict:
    w = weights or WEIGHTS
    score = fuse(signals, w)
    contributions = []
    for s in signals:
        rest = [x for x in signals if x["name"] != s["name"]]
        contributions.append({
            "signal": s["name"], "suspicion": s["suspicion"],
            "weight": w.get(s["name"], 0.0),
            "contribution": round(score - fuse(rest, w), 4),
            "explanation": s["explanation"]})
    contributions.sort(key=lambda c: -c["contribution"])
    verdict = "MANIPULATED" if score >= threshold else "AUTHENTIC"
    top = contributions[0]
    return {
        "clip_id": clip_id, "kind": kind,
        "score": round(score, 4), "threshold": threshold,
        "verdict": verdict,
        "confidence_band": ("high" if abs(score - threshold) >= 0.25
                            else "medium" if abs(score - threshold) >= 0.10
                            else "borderline — human review"),
        "signals": {s["name"]: s for s in signals},
        "contributions_ranked": contributions,
        "summary": (
            f"{verdict} (score {score:.2f} vs threshold {threshold:.2f}); "
            f"strongest evidence: {top['signal']} — {top['explanation']}"),
        "note": "Triage score for human review; synthetic-data evaluation, "
                "not proof about any real person or clip.",
    }


def leave_one_out_weights(drop: str) -> dict:
    """Fusion strengths with one signal removed (for ablation)."""
    return {k: v for k, v in WEIGHTS.items() if k != drop}
