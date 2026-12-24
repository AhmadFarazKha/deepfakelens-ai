"""CLI: `python -m deepfakelens demo` (full evaluation + report) and
`python -m deepfakelens analyse clip.json` (one feature-level clip)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .dataset import clip_from_dict, generate_dataset
from .detector import WEIGHTS, analyse
from .metrics import (ablation, auc, best_threshold, confusion,
                      fusion_scores, per_kind, roc_sweep)
from .visualize import ablation_chart, cli_capture, per_kind_chart, roc_chart

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
SEED = 20261224


def run_demo(out_dir: Path = OUTPUTS, seed: int = SEED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    validation, test = generate_dataset(seed=seed)
    val_labels = [c.label for c in validation]
    test_labels = [c.label for c in test]

    # Threshold tuned on validation only; test measured once.
    threshold = best_threshold(val_labels, fusion_scores(validation))
    val_metrics = confusion(val_labels, fusion_scores(validation), threshold)

    t0 = time.perf_counter()
    verdicts = [analyse(c, threshold=threshold) for c in test]
    latency_ms = (time.perf_counter() - t0) / len(test) * 1000
    scores = [v["score"] for v in verdicts]
    metrics = confusion(test_labels, scores, threshold)
    abl = ablation(validation, test)
    kinds = per_kind(test, scores, threshold)
    sweep = roc_sweep(test_labels, scores)
    auc_value = auc(test_labels, scores)

    missed = [{"clip_id": c.clip_id, "kind": c.kind, "score": v["score"]}
              for c, v in zip(test, verdicts)
              if c.label == 1 and v["verdict"] == "AUTHENTIC"]
    false_alarms = [{"clip_id": c.clip_id, "kind": c.kind,
                     "score": v["score"]}
                    for c, v in zip(test, verdicts)
                    if c.label == 0 and v["verdict"] == "MANIPULATED"]
    caught = metrics["tp"]
    fakes = sum(test_labels)
    authentic = len(test) - fakes

    report = {
        "project": "DeepfakeLens AI",
        "data": "SYNTHETIC seeded feature-level clips (no real video, "
                "person, or recording; landmark/audio/FFT extraction "
                "is upstream in a real deployment)",
        "seed": seed,
        "dataset": {"validation_clips": len(validation),
                    "test_clips": len(test),
                    "test_manipulated": fakes, "test_authentic": authentic,
                    "kinds": sorted({c.kind for c in test})},
        "weights": WEIGHTS,
        "threshold_from_validation": threshold,
        "validation": val_metrics,
        "test": metrics,
        "auc": auc_value,
        "manipulated_caught": f"{caught}/{fakes}",
        "authentic_cleared": f"{metrics['tn']}/{authentic}",
        "ablation": abl,
        "per_kind": kinds,
        "roc_sweep": sweep,
        "missed_manipulated": missed,
        "false_alarms": false_alarms,
        "latency_ms_per_clip": round(latency_ms, 3),
        "sample_verdicts": [
            {k: v[k] for k in ("clip_id", "kind", "score", "verdict",
                                "summary")}
            for v in sorted(verdicts, key=lambda v: -v["score"])[:3]
            + sorted(verdicts, key=lambda v: v["score"])[:3]],
    }
    (out_dir / "measured.json").write_text(json.dumps(report, indent=2))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    lines = [
        "$ python scripts/run_demo.py",
        f"DeepfakeLens AI - {len(test)} synthetic test clips "
        f"({fakes} manipulated / {authentic} authentic)",
        f"  fusion threshold {threshold:.2f} (tuned on validation)",
        f"  manipulated caught {caught}/{fakes}  "
        f"authentic cleared {metrics['tn']}/{authentic}",
        f"  precision {metrics['precision']:.3f}  recall "
        f"{metrics['recall']:.3f}  F1 {metrics['f1']:.3f}  AUC {auc_value:.3f}",
        f"  false-alarm rate {metrics['false_alarm_rate']:.3f}  "
        f"({metrics['fp']} false alarms, {metrics['fn']} missed)",
        f"  best single signal F1 "
        f"{max(v['f1'] for k, v in abl.items() if k.startswith('only_')):.3f}"
        f"  ->  fusion F1 {abl['full_fusion']['f1']:.3f}",
        f"  latency {latency_ms:.2f} ms/clip  (pure Python stdlib)",
        "  Completed successfully - outputs/measured.json + charts",
    ]
    ablation_chart(abl).save(out_dir / "ablation_chart.png")
    roc_chart(sweep, auc_value, metrics).save(out_dir / "roc_chart.png")
    per_kind_chart(kinds).save(out_dir / "per_kind_chart.png")
    cli_capture(lines).save(out_dir / "cli_output.png")

    md = [
        "# DeepfakeLens AI — measured report (SYNTHETIC data)",
        "",
        f"Seed {seed}. Validation {len(validation)} clips (threshold "
        f"{threshold:.2f} tuned there), test {len(test)} clips measured "
        f"once: {fakes} manipulated, {authentic} authentic. Feature-level "
        "synthetic clips only — not real-world deepfake accuracy.",
        "",
        "| Metric (test) | Value |", "|---|---|",
        f"| Precision | {metrics['precision']:.3f} |",
        f"| Recall (manipulated caught) | {metrics['recall']:.3f} "
        f"({caught}/{fakes}) |",
        f"| F1 | {metrics['f1']:.3f} |",
        f"| AUC | {auc_value:.3f} |",
        f"| False-alarm rate | {metrics['false_alarm_rate']:.3f} "
        f"({metrics['fp']}/{authentic} authentic flagged) |",
        f"| Accuracy | {metrics['accuracy']:.3f} |",
        f"| Latency | {latency_ms:.2f} ms/clip |",
        "",
        "## Ablation (F1, thresholds tuned on validation)",
        "",
        "| Variant | Precision | Recall | F1 |", "|---|---|---|---|",
    ]
    for name, row in abl.items():
        md.append(f"| {name} | {row['precision']:.3f} | "
                  f"{row['recall']:.3f} | {row['f1']:.3f} |")
    md += ["", "## Per-kind correct rate", "",
           "| Kind | n | Correct | Rate |", "|---|---|---|---|"]
    for kind, row in sorted(kinds.items()):
        md.append(f"| {kind} | {row['n']} | {row['correct']} | "
                  f"{row['rate']:.3f} |")
    md += ["", f"## Missed manipulated ({len(missed)})", ""]
    md += [f"- {m['clip_id']} ({m['kind']}) score {m['score']:.3f}"
           for m in missed] or ["- none"]
    md += ["", f"## False alarms ({len(false_alarms)})", ""]
    md += [f"- {m['clip_id']} ({m['kind']}) score {m['score']:.3f}"
           for m in false_alarms] or ["- none"]
    (out_dir / "report.md").write_text("\n".join(md) + "\n")

    html_rows = "".join(
        f"<tr><td>{v['clip_id']}</td><td>{v['kind']}</td>"
        f"<td>{v['score']:.2f}</td><td>{v['verdict']}</td></tr>"
        for v in sorted(verdicts, key=lambda v: -v["score"])[:8])
    (out_dir / "report.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>DeepfakeLens AI report</title></head>"
        "<body style='font-family:sans-serif;background:#111827;color:#e5e7eb'>"
        "<h1>DeepfakeLens AI — Input / Output Test</h1>"
        f"<p>Input: {len(test)} synthetic clips &rarr; Output: authenticity "
        f"score + verdict. Precision {metrics['precision']:.3f}, recall "
        f"{metrics['recall']:.3f}, F1 {metrics['f1']:.3f}, AUC "
        f"{auc_value:.3f} (synthetic).</p>"
        f"<table border='1' cellspacing='0' cellpadding='6'>{html_rows}"
        "</table></body></html>\n")

    for line in lines:
        print(line)
    return report


def analyse_file(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    verdict = analyse(clip_from_dict(data))
    print(json.dumps(verdict, indent=2))
    return verdict


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="deepfakelens")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run the full synthetic evaluation")
    p = sub.add_parser("analyse", help="analyse one feature-level clip JSON")
    p.add_argument("clip_json")
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        run_demo()
    else:
        analyse_file(args.clip_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
