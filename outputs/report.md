# DeepfakeLens AI — measured report (SYNTHETIC data)

Seed 20261224. Validation 80 clips (threshold 0.35 tuned there), test 160 clips measured once: 80 manipulated, 80 authentic. Feature-level synthetic clips only — not real-world deepfake accuracy.

| Metric (test) | Value |
|---|---|
| Precision | 0.961 |
| Recall (manipulated caught) | 0.925 (74/80) |
| F1 | 0.943 |
| AUC | 0.980 |
| False-alarm rate | 0.037 (3/80 authentic flagged) |
| Accuracy | 0.944 |
| Latency | 3.64 ms/clip |

## Ablation (F1, thresholds tuned on validation)

| Variant | Precision | Recall | F1 |
|---|---|---|---|
| only_av_sync | 0.941 | 0.600 | 0.733 |
| only_lip_audio_correlation | 1.000 | 0.562 | 0.720 |
| only_blink_pattern | 0.629 | 0.487 | 0.549 |
| only_spectral_artefacts | 0.725 | 0.725 | 0.725 |
| only_metadata_provenance | 0.645 | 0.863 | 0.738 |
| fusion_without_av_sync | 0.747 | 0.700 | 0.723 |
| fusion_without_lip_audio_correlation | 0.960 | 0.900 | 0.929 |
| fusion_without_blink_pattern | 0.960 | 0.900 | 0.929 |
| fusion_without_spectral_artefacts | 0.876 | 0.887 | 0.882 |
| fusion_without_metadata_provenance | 0.960 | 0.900 | 0.929 |
| full_fusion | 0.961 | 0.925 | 0.943 |

## Per-kind correct rate

| Kind | n | Correct | Rate |
|---|---|---|---|
| authentic_clean | 34 | 34 | 1.000 |
| authentic_noisy_room | 14 | 14 | 1.000 |
| authentic_rare_blinker | 10 | 9 | 0.900 |
| authentic_recompressed | 22 | 20 | 0.909 |
| fake_face_swap | 24 | 24 | 1.000 |
| fake_fully_synthetic | 16 | 16 | 1.000 |
| fake_hard_polished | 18 | 12 | 0.667 |
| fake_lipsync_dub | 22 | 22 | 1.000 |

## Missed manipulated (6)

- TEST-fake_hard_polished-008 (fake_hard_polished) score 0.179
- TEST-fake_hard_polished-006 (fake_hard_polished) score 0.309
- TEST-fake_hard_polished-013 (fake_hard_polished) score 0.212
- TEST-fake_hard_polished-005 (fake_hard_polished) score 0.205
- TEST-fake_hard_polished-016 (fake_hard_polished) score 0.231
- TEST-fake_hard_polished-017 (fake_hard_polished) score 0.316

## False alarms (3)

- TEST-authentic_recompressed-005 (authentic_recompressed) score 0.416
- TEST-authentic_recompressed-018 (authentic_recompressed) score 0.430
- TEST-authentic_rare_blinker-001 (authentic_rare_blinker) score 0.356
