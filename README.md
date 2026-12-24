# DeepfakeLens AI — multimodal media-authenticity triage

DeepfakeLens AI answers "does this talking-head clip look manipulated?"
the way a careful human reviewer would: it checks **five independent
kinds of evidence** — audio-visual sync offset, lip-motion vs
audio-energy correlation, blink / eye-aspect temporal pattern, spectral
blending artefacts, and metadata/provenance — and fuses them into one
transparent score where every point is explained. No single signal can
convict a clip on its own, and the output is a **triage score for human
review**, never a sole basis for accusing a person.

> **Honest data statement.** All clips here are **synthetic and seeded**,
> generated in code at feature level — no real video, person, or
> recording is used. In a real deployment, face-landmark tracking (lip
> aperture + eye-aspect series), audio-envelope extraction, FFT of
> face-crop residuals, and container-metadata reading run **upstream**;
> DeepfakeLens consumes that evidence. Every number below is measured on
> the synthetic test set and is **not** claimed as real-world deepfake
> accuracy. Hard cases are included on both sides: authentic clips that
> were heavily recompressed, stripped of metadata, recorded in a noisy
> room, or feature a rare blinker; manipulated clips that were
> sync-corrected and blink-corrected ("hard polished").

## Problem

A dubbed voice, a face swap, and a fully synthetic presenter each break
different things. Single-signal detectors therefore fail in predictable
ways: a sync checker misses face swaps, a blink checker flags people
reading from a screen, a metadata checker flags every clip forwarded
through a messaging app, and a spectral checker flags recompressed
authentic video. Newsrooms, platforms, and fraud teams need the
opposite: independent signals fused transparently, false-alarm rate
measured (not assumed), and per-clip evidence a human can audit before
acting.

## Method

1. **Audio-visual sync** — cross-correlation of lip-aperture vs
   audio-energy series over ±8 frames at 25 fps; best-alignment lag is
   the sync offset in ms (authentic: within ~±40 ms).
2. **Lip-audio correlation** — Pearson correlation at best alignment;
   a re-timed dub still cannot match the *shape* of another voice track.
3. **Blink pattern** — blink detection from eye-aspect-ratio dips;
   rate (authentic 8–35/min), interval regularity (CV), and EAR
   liveliness. Catches no-blink, metronome-blink, and frozen-eye swaps.
4. **Spectral artefacts** — high-frequency energy ratio, spectral
   flatness, and blend-boundary noise from the face-crop residual.
5. **Metadata/provenance** — provenance manifest, stripped metadata,
   unknown encoder, timestamp inconsistency, fps/resolution mismatch.
   Deliberately the weakest signal: missing provenance alone can never
   cross the verdict threshold (tested).

**Fusion** is a stated noisy-OR, `score = 1 − Π(1 − strengthᵢ·suspicionᵢ)`
with strengths sync 0.55, lip-audio 0.50, blink 0.42, spectral 0.45,
metadata 0.12. A weighted mean was rejected: manipulations usually show
in only one or two channels, and a mean dilutes that single strong tell
below any threshold that also clears recompressed authentic clips.
Per-signal contribution in the explainer is the exact leave-one-out
score drop. Threshold 0.35 was tuned on the validation split only.

## Architecture

```mermaid
flowchart LR
    A[Talking-head clip] -->|landmarks, audio envelope, FFT, metadata: upstream| B[Feature evidence]
    B --> C[5 transparent signals]
    C --> D[Noisy-OR fusion + explainer]
    D --> E[Score, verdict, ranked evidence]
    F[Synthetic labelled clips<br/>80 validation + 160 test] --> C
    C --> G[Precision/recall, ROC sweep, ablation]
    D --> H[measured.json + charts + report]
```

## Screenshots (real run output)

![Ablation: single signals vs fusion](outputs/ablation_chart.png)

![ROC sweep](outputs/roc_chart.png)

![Correct rate by clip kind](outputs/per_kind_chart.png)

![CLI demo output](outputs/cli_output.png)

## Measured results (synthetic test set, seed 20261224)

Validation: 80 clips, threshold 0.35 tuned there (precision 0.975,
recall 0.975, F1 0.975). Test: 160 clips (80 manipulated / 80
authentic, 8 kinds), measured once.

| Metric (test) | Value |
|---|---|
| Precision | **0.961** |
| Recall (manipulated caught) | **0.925** (74/80) |
| F1 | **0.943** |
| AUC | **0.980** |
| False-alarm rate | **0.038** (3/80 authentic flagged) |
| Accuracy | 0.944 |
| Latency | ~3.7 ms/clip (CPU, pure Python stdlib) |

Per kind: lip-sync dubs 22/22, face swaps 24/24, fully synthetic 16/16
caught; hard polished fakes 12/18 (the 6 misses are published by clip ID
in `outputs/report.md` — sync- and blink-corrected fakes are genuinely
the hard frontier, and this system says so instead of hiding it).
Authentic cleared: clean 34/34, noisy room 14/14, rare blinkers 9/10,
recompressed/stripped 20/22.

### Ablation — why fusion (F1, thresholds tuned on validation)

| Variant | Precision | Recall | F1 |
|---|---|---|---|
| only av_sync | 0.941 | 0.600 | 0.733 |
| only lip_audio_correlation | 1.000 | 0.563 | 0.720 |
| only blink_pattern | 0.629 | 0.488 | 0.549 |
| only spectral_artefacts | 0.725 | 0.725 | 0.725 |
| only metadata_provenance | 0.645 | 0.863 | 0.738 |
| fusion without av_sync | 0.747 | 0.700 | 0.723 |
| fusion without lip_audio | 0.960 | 0.900 | 0.929 |
| fusion without blink | 0.960 | 0.900 | 0.929 |
| fusion without spectral | 0.877 | 0.888 | 0.882 |
| fusion without metadata | 0.960 | 0.900 | 0.929 |
| **full fusion** | **0.961** | **0.925** | **0.943** |

Full fusion beats every single signal (best 0.738) and every
leave-one-out variant — each channel earns its place, and no channel
alone is trustworthy. That table is the product claim, measured.

## Run it

Windows (PowerShell):

```powershell
git clone https://github.com/AhmadFarazKha/deepfakelens-ai
cd deepfakelens-ai
py -m pip install -r requirements.txt
py scripts\run_demo.py
py -m deepfakelens analyse examples\sample_clip_manipulated.json
py tests\run_tests.py
```

Linux / macOS:

```bash
git clone https://github.com/AhmadFarazKha/deepfakelens-ai
cd deepfakelens-ai
python3 -m pip install -r requirements.txt
python3 scripts/run_demo.py
python3 -m deepfakelens analyse examples/sample_clip_manipulated.json
python3 tests/run_tests.py
```

`run_demo.py` regenerates everything in `outputs/` (`measured.json`,
`report.json`, `report.md`, `report.html`, three charts,
`cli_output.png`). Pure Python stdlib + Pillow for charts; no model
downloads, no API keys. 36 tests, also runnable under pytest.

## Limitations (stated, not hidden)

- Synthetic feature-level data: distributions are stated in
  `deepfakelens/dataset.py` and were designed alongside the detector, so
  test numbers validate the *harness and fusion logic*, not real-world
  accuracy. Real labelled corpora (e.g. FaceForensics-style data) with
  real landmark/FFT extraction are the next step.
- Hard polished fakes (sync + blink corrected, light artefacts) are
  caught only 12/18 here. Determined, well-edited manipulation needs
  learned spatial/temporal models alongside these signals.
- Recompressed authentic clips remain the main false-alarm source
  (2 of 3 false alarms). Borderline scores are banded
  "borderline — human review" instead of forced into a verdict.
- No identity, emotion, or demographic inference; the system judges
  manipulation evidence only.

## Roadmap

- Real feature extraction (MediaPipe-style landmarks + FFT residuals)
  feeding the same five signals, evaluated on a public labelled corpus.
- Learned per-signal calibration (isotonic/Platt) on real data, keeping
  the explainer.
- Temporal segment scoring (which seconds look manipulated) for
  reviewer triage.
- C2PA manifest verification when present, as a positive-authenticity
  signal rather than only absence-of-evidence.

## Author

**Ahmad Faraz Khan** — Senior Full-Stack AI Engineer, Islamabad,
Pakistan. Open to AI Engineer / Computer Vision / ML Engineer roles —
remote worldwide, and in Islamabad, Rawalpindi and across Pakistan.

## License

MIT. Synthetic data only; no real person or recording is included.
