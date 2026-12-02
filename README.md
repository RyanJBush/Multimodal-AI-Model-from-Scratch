# Project 18 · Multimodal AI Model from Scratch

A 14,180-parameter CPU model learned to answer “What color is the triangle?” from an RGB image and five question tokens. It answered **714/720 held-out questions correctly (99.2%)**, 49.3 percentage points ahead of the stronger unimodal baseline. Both prespecified learning targets passed on this fixture.

| Held-out measure | Fused | Image only | Question only |
|---|---:|---:|---:|
| Individual answers correct | 714/720 | 359/720 | 180/720 |
| Both questions correct on one image | 355/360 | 0/360 | 20/360 |
| Same question correct before and after a color swap | 356/360 | 93/360 | 0/360 |

![Successful and failed held-out families, with true and predicted colors](recorded/run/paired-examples.png)

In the first family the fused model follows both changes. In the second it answers with the square’s color even when asked about the circle. Each row in the figure shows the first family in manifest order with that outcome. See the [generated report](recorded/run/report.md) for all three confusion matrices, shape/color breakdowns, paired failures and training budgets. The [independent audit](recorded/audit.json) recomputes the counts from the [raw predictions](recorded/run/predictions.csv).

## Run the demo

From this directory, using the existing Python 3.13 environment on the recorded machine:

```powershell
python project18.py demo
```

The demo loads the saved fused checkpoint and the first training image. Its observed answers were **red** for the circle and **blue** for the triangle. To supply a 32 × 32 image and one question:

```powershell
python project18.py predict --checkpoint recorded/run/fused.pt --image recorded/data/sample.png --question "What color is the triangle?"
```

The three supported target words are circle, square and triangle. Use the question template shown above. The tokenizer accepts case and whitespace variation and an optional final question mark. The demo reads the sample’s two shape names to choose the questions. Only the image and token IDs reach the classifier.

## Environment

The verified host ran Windows, CPython 3.13.7, PyTorch 2.14.1+cpu and Pillow 12.3.0 on an Intel Core i7-14650HX with 16 cores and 24 logical processors. The training configuration uses two PyTorch threads. On this host an isolated interpreter that reuses the available packages was also exercised:

```powershell
py -3.13 -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -c "import torch, PIL; print(torch.__version__, PIL.__version__)"
.\.venv\Scripts\python.exe project18.py demo
```

For a separate Windows installation, the pinned setup commands are below. A clean internet download of the dependency wheels remains unverified. Run subsequent commands using the activated interpreter.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Reproduce the recorded experiment

Use a fresh directory name in place of `reproduction` for each new run. Generation and training require new destinations so an existing fixture or training record is preserved. Evaluation regenerates the CSV, metrics, figure and Markdown in the selected run directory.

```powershell
python project18.py generate --data reproduction/data --seed 1801 --blocks 36 6 10
python project18.py train --data reproduction/data --run reproduction/run --seed 1818 --epochs 32 --threads 2
python project18.py evaluate --data reproduction/data --run reproduction/run
python audit.py --data reproduction/data --run reproduction/run --output reproduction/audit.json
python project18.py demo --data reproduction/data --checkpoint reproduction/run/fused.pt
```

Generation writes a manifest, PNG archive, demo PNG and a frozen protocol with split fingerprints. Training binds the checkpoints to that protocol and writes its [configuration](recorded/run/config.json) and [epoch histories](recorded/run/history.json). The held-out command loads the three selected checkpoints. To audit the included results directly, run `python audit.py`. One fresh full local replay reproduced the manifest, PNG archive, protocol, raw prediction CSV and metrics JSON byte for byte. Timing fields vary, and results on other PyTorch builds or processors are unverified.

## Dataset and model card

**Provenance and split.** Pillow renders all images locally from seed 1801. Each 32 × 32 scene contains two upright shapes on a dark background, with bounding boxes 8–13 pixels wide and at least two blank pixel columns or rows between them. Both positions and sizes are sampled. Each block covers all three unordered shape pairs crossed with all six unordered color pairs. A family fixes the two shapes and their geometry. It supplies the original and color-swapped image, with one question per shape per image. The generator excludes reused shape/geometry combinations. The independent audit decoded the silhouettes and colors from all 1,872 PNGs, checked both swaps, verified the split fingerprints and found zero cross-split duplicate RGB arrays.

| Split | Families | Images | Questions | Examples per (question, target color) |
|---|---:|---:|---:|---:|
| Train | 648 | 1,296 | 2,592 | 216 |
| Validation | 108 | 216 | 432 | 36 |
| Test | 180 | 360 | 720 | 60 |

**Architecture.** All learned weights start from PyTorch’s random initialization. A small CNN maps per-pixel brightness to an 8 × 8 grid of 24-dimensional shape features. The four palette entries have equal peak channel brightness, so this branch sees the silhouettes. A trainable word embedding and linear projection encode the question. A dot product at each grid location and a spatial softmax choose how to weight the corresponding pooled RGB values. A two-layer classifier maps the weighted color to four logits. This design deliberately makes shape localization and color reading easy to separate. The data loader returns pixels, question tokens and a supervision target. Filenames, bounding boxes, IDs and target labels never enter the model’s forward pass.

**Comparisons.** Image-only uses the same CNN and color head, with a learned constant query. Question-only uses the same text encoder and a four-class head. Each model saw the same shuffled examples and 1,312 Adam updates over 32 epochs at learning rate 0.003. Each received one full training configuration, following a separate one-epoch integration smoke test. The earliest epoch achieving the best validation accuracy won. The selected epochs were 8, 19 and 1 for fused, image-only and question-only, respectively. Parameter counts were 14,180, 13,436 and 1,700. Every test prediction comes from a saved checkpoint.

**Evaluation and scope.** The [frozen protocol](recorded/data/protocol.json) specified 85% individual accuracy and a 15-percentage-point lead over the strongest trained unimodal baseline. With two distinct answers per image, fixed image-only predictions can get at most one answer per image right. With exact color balance for every normalized question, any fixed question-only prediction gets exactly a quarter right. The 180 held-out families use the same palette and rendering rules as training. The 720 questions are correlated within family. The experiment measures shape–color binding under controlled interventions. Photographic VQA, free-form language, unseen palettes and variability across training seeds remain unmeasured.

## Checks and effort

```powershell
python -m unittest -v
```

The eight local tests cover seed-controlled generation, family and pixel leakage injection, label balance, swaps, tensor shapes, unimodal input invariance, checkpoint round trips, known-answer metric fixtures, a one-epoch CLI smoke test with independent auditing, and the renderer-holdout manifest hash, pixel isolation and answer-pair balance. The [Fast CPU tests](.github/workflows/fast-tests.yml) workflow runs this suite and passes on main: [run 46566443686](https://github.com/RyanJBush/Multimodal-AI-Model-from-Scratch/actions/runs/46566443686) on merge commit `4ad0feb`. The independent auditor also replayed every checkpoint on the held-out pixels and text at a different batch size and matched all 2,160 saved model predictions.

**Estimated effort** was 10 hours across the five milestones (1 + 2 + 3 + 2 + 2 hours), within the requested 8–12 hour planning range and 30-hour cap. **Observed elapsed time** from preflight to final local verification was approximately 9 minutes on November 29, 2026, including overlapping computation and audit work. This is session wall time. The recorded three-model training loops took **12.7 wall seconds** and **25.4 process CPU seconds** combined. The report gives timings by model.

## Frozen renderer-shift evaluation

The same 72 new scene families were rendered under five matched conditions. Each family contributed two questions on each of two color-swapped images. The table gives ordinary correct answers out of 288, both questions correct out of 144 pairs, and both color-swap answers correct out of 144 pairs, in that order.

| Condition | Fused | Image only | Question only |
|---|---:|---:|---:|
| upright | 278 / 134 / 139 | 144 / 0 / 34 | 72 / 8 / 0 |
| dim | 227 / 83 / 99 | 119 / 0 / 11 | 72 / 8 / 0 |
| textured | 272 / 130 / 136 | 136 / 0 / 18 | 72 / 8 / 0 |
| rotated | 183 / 72 / 87 | 141 / 0 / 38 | 72 / 8 / 0 |
| combined | 144 / 30 / 44 | 90 / 0 / 4 | 72 / 8 / 0 |

The new renderer inscribes squares and triangles in their bounding boxes. Even upright geometry differs from the training renderer. Dim uses 60% foreground brightness. Textured uses a deterministic striped background. Rotated turns polygons by ±28 degrees, with circles invariant. Combined applies all three changes. The holdout excludes every original split’s shape/box geometry and RGB hashes. Conditions share layouts, so the 1,440 answers are correlated.

Run `python project18.py evaluate-renderer --out renderer-check` in the CPU environment above. The command requires a fresh output directory, checks all three checkpoint hashes and the ordered scene/pixel manifest, then writes per-question predictions and metrics. Seed 183011, the protocol and checkpoint identities were committed before scoring. [Frozen protocol](recorded/renderer-v2/protocol.json) · [All predictions](recorded/renderer-v2/results/predictions.csv) · [Exact counts](recorded/renderer-v2/results/metrics.json)
