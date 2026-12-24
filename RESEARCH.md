# DeepfakeLens AI — research & uniqueness note

Protocol: `RESEARCH-UNIQUENESS-PROTOCOL.md` (evidence first, no
"nobody can build this" claims). Caveat: competitor rows below are the
well-known prior-art categories for media-authenticity detection,
described generically from established knowledge of the field; no live
market search was run for this build, so treat demand/gap scores as
reasoned estimates, not audited market data.

## Demand

Manipulated talking-head video is now a routine fraud and disinformation
vector: executive-impersonation payment scams, fake endorsements,
election clips. Buyers (platforms, newsrooms, banks, KYC vendors) need
triage that is explainable to a human reviewer and honest about false
alarms — a wrong "fake" verdict on authentic evidence is itself harmful.
The hireable skill shown is the full evaluation chain: independent
signals, transparent fusion, validation-tuned threshold, ROC sweep,
ablation proving each signal earns its place, per-kind failure
publishing — not a single opaque model score.

## Competitors / prior art
| Tool / category | What it does well | Where it stops for this use |
|---|---|---|
| Learned deepfake classifiers (CNN/transformer on face crops) | Strong spatial-artefact accuracy on benchmark corpora | Opaque score, dataset bias, degrades on unseen generators; no per-evidence explanation for a reviewer |
| Provenance standards (C2PA-style manifests) | Cryptographic authenticity when present | Absent on most forwarded/recompressed media; absence proves nothing — needs behavioural signals beside it |
| Single-signal checkers (sync-only, blink-only demos) | Simple, interpretable | Each misses whole manipulation families (sync misses face swaps; blink flags screen-readers) — measured here: best single F1 0.738 |
| Commercial authenticity APIs | Scale, support, continuous updates | Closed scoring, per-call pricing, errors not inspectable; hard to audit false-alarm behaviour on your own content |
| **DeepfakeLens AI** | Five independent transparent signals (sync cross-correlation, lip-audio correlation, blink temporal pattern, spectral artefacts, provenance), noisy-OR fusion with leave-one-out explainer, validation-tuned threshold, ROC/AUC, full ablation, per-kind rates, published misses, 36 tests, ~3.7 ms/clip | Synthetic feature-level data only; hard polished fakes caught 12/18; no real landmark/FFT extraction or learned spatial model yet |

Gap statement: no small, dependency-light, fully measured triage
baseline was identified that fuses sync + lip-audio + blink + spectral +
provenance with a per-signal explainer and published ablation/false-alarm
rates; learned classifiers are opaque and provenance is usually absent.

## Scorecard (/100)
| Criterion | Score | Justification |
|---|---|---|
| Demand evidence /25 | 21 | Standing fraud/disinformation pain; explainable triage + false-alarm honesty map to newsroom/platform/banking review workflows |
| Gap vs existing tools /25 | 17 | Named prior art above; gap is the measured transparent-fusion package, not a new detection theory |
| Real integration depth /20 | 14 | Real cross-correlation/blink/spectral/metadata algorithms + CLI on user feature JSON + charts/report; landmark/FFT extraction stated upstream, not integrated |
| Measured proof /20 | 17 | Precision 0.961, recall 0.925, F1 0.943, AUC 0.980, FAR 0.038, fusion beats every single signal and leave-one-out variant, misses published; synthetic data caps this |
| Ahmad-edge fit /10 | 9 | Computer-vision flagship + CEH security angle + AI-video pipeline knowledge (knows how the fakes are made) |
| **Total** | **78** | Ships (>=70); honestly below the 85 flagship bar because data is synthetic — real corpus + real extraction are what would earn the remaining points |

## Reviewer attacks, answered
- "Synthetic data, so numbers are meaningless." -> Labelled synthetic
  everywhere; the harness (splits, validation-tuned threshold, ROC,
  ablation, per-kind rates, published misses) is the deliverable and
  transfers unchanged to real feature extraction. Numbers are never
  presented as real-world accuracy.
- "Distributions and detector were designed together." -> True, and
  stated. That is why hard cases are injected both ways: recompressed/
  stripped authentic clips produce 2 of the 3 false alarms, and hard
  polished fakes are caught only 12/18 (F1 0.943, not 1.000). The gap
  is measured, not hidden.
- "Just use a learned classifier." -> Good upgrade path (README
  roadmap), ideally as a sixth signal; it still needs this harness to
  prove false-alarm behaviour, and it cannot explain itself to a
  reviewer the way leave-one-out contributions do.
- "Metadata absence will flag everything forwarded on WhatsApp." ->
  Tested: metadata is the weakest fusion strength (0.12) and maximal
  metadata suspicion alone scores 0.12, below the 0.35 threshold.
  Recompressed authentic clips clear 20/22.
- "Where does it fail?" -> `outputs/report.md` lists every missed
  manipulated clip (6, all hard polished) and false alarm (3) by ID.
