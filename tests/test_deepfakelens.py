"""DeepfakeLens tests: signals, fusion, metrics/ablation, dataset
determinism/labels, CLI demo + user-clip analysis."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepfakelens.cli import analyse_file, run_demo
from deepfakelens.dataset import (SCENARIOS, clip_from_dict, clip_to_dict,
                                  generate_dataset)
from deepfakelens.detector import WEIGHTS, analyse, fuse
from deepfakelens.metrics import (ablation, auc, best_threshold, confusion,
                                  prf, roc_sweep)
from deepfakelens.signals import (all_signals, blink_signal,
                                  cross_correlation_lag, detect_blinks,
                                  lip_audio_signal, metadata_signal,
                                  pearson, spectral_signal, sync_signal)


def envelope(n=250, seed=1):
    rng = random.Random(seed)
    return [abs(rng.gauss(0.5, 0.25)) for _ in range(n)]


# --- correlation / sync -------------------------------------------------------
def test_pearson_identical():
    x = envelope()
    assert abs(pearson(x, x) - 1.0) < 1e-9


def test_pearson_constant_series_is_zero():
    assert pearson([1.0] * 50, envelope(50)) == 0.0


def test_lag_detects_delayed_audio():
    lip = envelope(300, seed=2)
    audio = [0.1] * 5 + lip[:-5]
    lag, corr = cross_correlation_lag(lip, audio)
    assert lag == 5 and corr > 0.95


def test_lag_detects_advanced_audio():
    lip = envelope(300, seed=3)
    audio = lip[4:] + [0.1] * 4
    lag, _ = cross_correlation_lag(lip, audio)
    assert lag == -4


def test_sync_signal_authentic_low_suspicion():
    lip = envelope(300, seed=4)
    assert sync_signal(lip, lip)["suspicion"] == 0.0


def test_sync_signal_dub_high_suspicion():
    lip = envelope(300, seed=5)
    audio = [0.1] * 6 + lip[:-6]  # 240 ms offset
    sig = sync_signal(lip, audio)
    assert sig["offset_ms"] == 240.0 and sig["suspicion"] == 1.0


def test_lip_audio_decorrelated_suspicious():
    lip, other = envelope(300, seed=6), envelope(300, seed=7)
    assert lip_audio_signal(lip, other)["suspicion"] > 0.5


def test_lip_audio_matched_clean():
    lip = envelope(300, seed=8)
    assert lip_audio_signal(lip, lip)["suspicion"] == 0.0


# --- blink ---------------------------------------------------------------------
def ear_with_blinks(n=250, every=50):
    ear = [0.30] * n
    for centre in range(25, n - 4, every):
        ear[centre:centre + 4] = [0.16, 0.07, 0.09, 0.19]
    return ear


def test_detect_blinks_counts_dips():
    assert len(detect_blinks(ear_with_blinks())) == 5


def test_blink_normal_rate_low_suspicion():
    sig = blink_signal(ear_with_blinks(every=60), duration_s=10.0)
    assert sig["suspicion"] < 0.5


def test_blink_no_blinks_suspicious():
    sig = blink_signal([0.30] * 250, duration_s=10.0)
    assert sig["blink_rate_per_min"] == 0.0 and sig["suspicion"] > 0.4


def test_blink_flat_eyes_suspicious():
    sig = blink_signal([0.300] * 250, duration_s=10.0)
    assert sig["ear_std"] == 0.0 and sig["suspicion"] > 0.4


def test_blink_metronome_regular_suspicious():
    # Exactly every 2 s: rate is fine, regularity is the tell.
    sig = blink_signal(ear_with_blinks(n=500, every=50), duration_s=20.0)
    assert sig["interval_cv"] < 0.1 and sig["suspicion"] > 0.25


# --- spectral / metadata ---------------------------------------------------------
def test_spectral_clean_low():
    assert spectral_signal(0.12, 0.18, 0.08)["suspicion"] == 0.0


def test_spectral_artefacts_high():
    assert spectral_signal(0.50, 0.65, 0.50)["suspicion"] > 0.9


def test_metadata_full_provenance_clean():
    meta = {"provenance_manifest": True, "metadata_stripped": False,
            "encoder_known": True, "timestamp_inconsistent": False,
            "fps_resolution_mismatch": False}
    assert metadata_signal(meta)["suspicion"] == 0.0


def test_metadata_contradictions_flagged():
    meta = {"provenance_manifest": False, "metadata_stripped": True,
            "encoder_known": False, "timestamp_inconsistent": True,
            "fps_resolution_mismatch": True}
    sig = metadata_signal(meta)
    assert sig["suspicion"] == 1.0 and len(sig["flags"]) == 5


def test_metadata_alone_cannot_convict():
    # Weakest signal: even maximal metadata suspicion stays below the
    # default verdict threshold (messaging apps strip authentic clips).
    signals = [{"name": name, "suspicion": 0.0, "explanation": ""}
               for name in WEIGHTS]
    for s in signals:
        if s["name"] == "metadata_provenance":
            s["suspicion"] = 1.0
    assert fuse(signals) < 0.35


# --- fusion ----------------------------------------------------------------------
def test_fuse_all_zero_and_all_one():
    zero = [{"name": n, "suspicion": 0.0, "explanation": ""} for n in WEIGHTS]
    one = [{"name": n, "suspicion": 1.0, "explanation": ""} for n in WEIGHTS]
    assert fuse(zero) == 0.0 and fuse(one) > 0.90


def test_fuse_two_strong_signals_cross_threshold():
    signals = [{"name": n, "suspicion": 0.0, "explanation": ""} for n in WEIGHTS]
    for s in signals:
        if s["name"] in ("blink_pattern", "spectral_artefacts"):
            s["suspicion"] = 0.85
    assert fuse(signals) >= 0.35


def test_analyse_explainer_ranked():
    _, test = generate_dataset()
    verdict = analyse(test[0])
    contribs = [c["contribution"] for c in verdict["contributions_ranked"]]
    assert contribs == sorted(contribs, reverse=True)
    assert verdict["verdict"] in ("AUTHENTIC", "MANIPULATED")
    assert "human review" in verdict["note"]


def test_all_signals_five_named():
    _, test = generate_dataset()
    names = [s["name"] for s in all_signals(test[0])]
    assert names == ["av_sync", "lip_audio_correlation", "blink_pattern",
                     "spectral_artefacts", "metadata_provenance"]


# --- dataset ---------------------------------------------------------------------
def test_dataset_sizes_and_balance():
    val, test = generate_dataset()
    assert len(val) == 80 and len(test) == 160
    assert sum(c.label for c in test) == 80


def test_dataset_deterministic():
    a, _ = generate_dataset(seed=42)
    b, _ = generate_dataset(seed=42)
    assert [c.clip_id for c in a] == [c.clip_id for c in b]
    assert a[0].lip_aperture == b[0].lip_aperture


def test_dataset_all_kinds_present():
    _, test = generate_dataset()
    assert {c.kind for c in test} == set(SCENARIOS)


def test_clip_dict_roundtrip():
    _, test = generate_dataset()
    clip = clip_from_dict(clip_to_dict(test[0]))
    assert clip.clip_id == test[0].clip_id
    assert len(clip.lip_aperture) == len(test[0].lip_aperture)


# --- metrics ---------------------------------------------------------------------
def test_prf_values():
    m = prf(tp=8, fp=2, fn=2)
    assert m["precision"] == 0.8 and m["recall"] == 0.8 and m["f1"] == 0.8


def test_confusion_counts():
    c = confusion([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["false_alarm_rate"] == 0.5


def test_best_threshold_separates():
    t = best_threshold([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
    assert 0.2 < t <= 0.8


def test_auc_perfect_and_chance():
    assert auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auc([1, 0], [0.5, 0.5]) == 0.5


def test_roc_sweep_shape():
    rows = roc_sweep([1, 0, 1, 0], [0.9, 0.4, 0.6, 0.1])
    assert len(rows) == 21
    assert rows[0]["tpr"] == 1.0 and rows[-1]["fpr"] == 0.0


def test_fusion_beats_best_single_signal():
    val, test = generate_dataset()
    abl = ablation(val, test)
    best_single = max(v["f1"] for k, v in abl.items()
                      if k.startswith("only_"))
    assert abl["full_fusion"]["f1"] > best_single


def test_fusion_beats_leave_one_out():
    val, test = generate_dataset()
    abl = ablation(val, test)
    for k, v in abl.items():
        if k.startswith("fusion_without_"):
            assert abl["full_fusion"]["f1"] >= v["f1"], k


# --- CLI ---------------------------------------------------------------------------
def test_demo_writes_outputs(tmp_path):
    report = run_demo(out_dir=tmp_path)
    for name in ("measured.json", "report.json", "report.md",
                 "report.html", "ablation_chart.png", "roc_chart.png",
                 "per_kind_chart.png", "cli_output.png"):
        assert (tmp_path / name).exists(), name
    saved = json.loads((tmp_path / "measured.json").read_text())
    assert saved["test"] == report["test"]
    assert "SYNTHETIC" in saved["data"]


def test_demo_headline_quality(tmp_path):
    report = run_demo(out_dir=tmp_path)
    assert report["test"]["f1"] >= 0.85
    assert report["test"]["false_alarm_rate"] <= 0.10
    assert report["auc"] >= 0.90


def test_analyse_user_clip(tmp_path):
    _, test = generate_dataset()
    fake = next(c for c in test if c.kind == "fake_face_swap")
    path = tmp_path / "clip.json"
    path.write_text(json.dumps(clip_to_dict(fake)))
    verdict = analyse_file(str(path))
    assert verdict["verdict"] == "MANIPULATED"
    assert verdict["contributions_ranked"][0]["contribution"] > 0
