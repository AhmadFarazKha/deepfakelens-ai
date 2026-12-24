"""Pillow-only charts + CLI capture. Every number drawn comes from the
real evaluation run passed in by the CLI."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
BG = (18, 22, 30)
TEXT = (240, 244, 248)
MUTED = (180, 190, 200)
GREEN = (74, 222, 128)
BLUE = (56, 189, 248)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
PURPLE = (192, 132, 252)
ORANGE = (251, 146, 60)
TEAL = (45, 212, 191)
PINK = (244, 114, 182)


def font(size: int):
    for p in _FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _canvas(w=920, h=560, title=""):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((24, 16), title, fill=TEXT, font=font(19))
    return img, d


def _bars(title, rows, footer):
    img, d = _canvas(title=title)
    colours = [BLUE, GREEN, TEAL, AMBER, PURPLE, PINK, ORANGE, RED]
    step = min(52, 440 // max(1, len(rows)))
    for i, (label, value) in enumerate(rows):
        y = 66 + i * step
        colour = colours[i % len(colours)]
        d.text((40, y), label, fill=TEXT, font=font(15))
        d.rectangle([330, y, 330 + value * 430, y + 22], fill=colour)
        d.text((340 + value * 430, y + 1), f"{value:.3f}", fill=colour,
               font=font(16))
    d.text((40, 522), footer, fill=MUTED, font=font(14))
    return img


def ablation_chart(ablation: dict):
    """F1 of each single signal vs full fusion (the fusion proof)."""
    rows = []
    for name in ("av_sync", "lip_audio_correlation", "blink_pattern",
                 "spectral_artefacts", "metadata_provenance"):
        rows.append((f"only {name}", ablation[f"only_{name}"]["f1"]))
    rows.append(("FULL FUSION (5 signals)", ablation["full_fusion"]["f1"]))
    return _bars("Ablation F1: single signals vs fusion (synthetic test)",
                 rows,
                 "thresholds tuned on validation; measured once on test")


def roc_chart(sweep: list, auc_value: float, chosen: dict):
    img, d = _canvas(title="ROC sweep: true-positive vs false-alarm rate "
                           "(synthetic test)")
    x0, y0, size = 140, 500, 420
    d.rectangle([x0, y0 - size, x0 + size, y0], outline=MUTED, width=2)
    d.line([x0, y0, x0 + size, y0 - size], fill=MUTED, width=1)  # chance
    pts = [(x0 + r["fpr"] * size, y0 - r["tpr"] * size) for r in sweep]
    if len(pts) > 1:
        d.line(pts, fill=GREEN, width=3)
    for x, y in pts:
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=GREEN)
    cx = x0 + chosen["false_alarm_rate"] * size
    cy = y0 - chosen["recall"] * size
    d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=AMBER, width=3)
    d.text((x0, y0 + 10), "false-alarm rate ->", fill=MUTED, font=font(14))
    d.text((24, y0 - size), "catch\nrate", fill=MUTED, font=font(14))
    d.text((x0 + size + 40, 120), f"AUC {auc_value:.3f}", fill=GREEN,
           font=font(24))
    d.text((x0 + size + 40, 170),
           f"chosen threshold {chosen['threshold']:.2f}\n"
           f"precision {chosen['precision']:.3f}\n"
           f"recall {chosen['recall']:.3f}\n"
           f"F1 {chosen['f1']:.3f}\n"
           f"false alarms {chosen['fp']}", fill=TEXT, font=font(17))
    d.text((40, 522), "amber ring = operating point (validation-tuned)",
           fill=MUTED, font=font(14))
    return img


def per_kind_chart(per_kind: dict):
    rows = [(k.replace("_", " "), v["rate"])
            for k, v in sorted(per_kind.items())]
    return _bars("Correct rate by clip kind (synthetic test)", rows,
                 "authentic kinds: not flagged; manipulated kinds: caught")


def cli_capture(lines: list, width: int = 1040):
    lh = 24
    img = Image.new("RGB", (width, lh * len(lines) + 36), (12, 15, 20))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 30], fill=(30, 36, 46))
    d.text((12, 6), "deepfakelens — demo run (real output)",
           fill=(200, 210, 220), font=font(15))
    for i, line in enumerate(lines):
        colour = AMBER if line.startswith("$") else (215, 224, 232)
        d.text((14, 38 + i * lh), line, fill=colour, font=font(15))
    return img
