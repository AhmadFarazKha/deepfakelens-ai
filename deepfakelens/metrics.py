"""Evaluation: precision/recall/F1, false-alarm rate, ROC-style threshold
sweep + AUC, and single-signal vs fusion ablation. Thresholds are tuned on
the validation split only; test numbers are measured once."""
from __future__ import annotations

from .detector import fuse, leave_one_out_weights
from .signals import SIGNAL_NAMES, all_signals


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4)}


def confusion(labels, scores, threshold: float) -> dict:
    tp = sum(1 for y, s in zip(labels, scores) if y == 1 and s >= threshold)
    fp = sum(1 for y, s in zip(labels, scores) if y == 0 and s >= threshold)
    fn = sum(1 for y, s in zip(labels, scores) if y == 1 and s < threshold)
    tn = sum(1 for y, s in zip(labels, scores) if y == 0 and s < threshold)
    out = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, **prf(tp, fp, fn)}
    out["false_alarm_rate"] = round(fp / (fp + tn), 4) if fp + tn else 0.0
    out["accuracy"] = round((tp + tn) / len(labels), 4) if labels else 0.0
    out["threshold"] = round(threshold, 4)
    return out


def best_threshold(labels, scores, grid=None) -> float:
    """Threshold maximising F1 on the given (validation) split."""
    grid = grid or [i / 100 for i in range(5, 96, 1)]
    return max(grid, key=lambda t: (confusion(labels, scores, t)["f1"], -t))


def roc_sweep(labels, scores, points: int = 21) -> list[dict]:
    """TPR/FPR across thresholds (ROC curve data)."""
    rows = []
    for i in range(points):
        t = i / (points - 1)
        c = confusion(labels, scores, t)
        rows.append({"threshold": round(t, 3),
                     "tpr": c["recall"], "fpr": c["false_alarm_rate"]})
    return rows


def auc(labels, scores) -> float:
    """Mann-Whitney AUC: P(random manipulated scores above random authentic)."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def _signals(clips):
    """Signals computed once per clip (ablation reuses them)."""
    return [all_signals(c) for c in clips]


def fusion_scores(clips, weights=None, signals=None):
    signals = signals if signals is not None else _signals(clips)
    return [round(fuse(sig, weights), 4) for sig in signals]


def signal_scores(clips, signal_name: str, signals=None):
    signals = signals if signals is not None else _signals(clips)
    return [next(s["suspicion"] for s in sig if s["name"] == signal_name)
            for sig in signals]


def ablation(validation, test) -> dict:
    """Each single signal alone, leave-one-out fusion, and full fusion.
    Every threshold tuned on validation, measured on test."""
    val_labels = [c.label for c in validation]
    test_labels = [c.label for c in test]
    val_sig, test_sig = _signals(validation), _signals(test)
    rows = {}
    for name in SIGNAL_NAMES:
        t = best_threshold(val_labels,
                           signal_scores(validation, name, val_sig))
        rows[f"only_{name}"] = confusion(
            test_labels, signal_scores(test, name, test_sig), t)
    for name in SIGNAL_NAMES:
        w = leave_one_out_weights(name)
        t = best_threshold(val_labels, fusion_scores(validation, w, val_sig))
        rows[f"fusion_without_{name}"] = confusion(
            test_labels, fusion_scores(test, w, test_sig), t)
    t = best_threshold(val_labels, fusion_scores(validation, signals=val_sig))
    rows["full_fusion"] = confusion(
        test_labels, fusion_scores(test, signals=test_sig), t)
    rows["full_fusion"]["auc"] = auc(
        test_labels, fusion_scores(test, signals=test_sig))
    return rows


def per_kind(clips, scores, threshold: float) -> dict:
    """Catch rate per manipulated kind / clean rate per authentic kind."""
    out = {}
    for kind in sorted({c.kind for c in clips}):
        idx = [i for i, c in enumerate(clips) if c.kind == kind]
        label = clips[idx[0]].label
        correct = sum(1 for i in idx
                      if (scores[i] >= threshold) == bool(label))
        out[kind] = {"n": len(idx), "label": label,
                     "correct": correct,
                     "rate": round(correct / len(idx), 4)}
    return out
