# Project 18 · Reading color by shape

Each held-out family contributes two images and four answers. A paired success requires both answers to be correct.

| Model | Correct answers | Both questions on one image | Same question after color swap |
|---|---:|---:|---:|
| fused | 714/720 (99.2%) | 355/360 (98.6%) | 356/360 (98.9%) |
| image_only | 359/720 (49.9%) | 0/360 (0.0%) | 93/360 (25.8%) |
| question_only | 180/720 (25.0%) | 20/360 (5.6%) | 0/360 (0.0%) |

The fused accuracy target of 85% **passed**. The lead was **49.3 percentage points** over the stronger baseline. The 15-point lead target **passed**.

Two distinct answers for each image cap deterministic image-only accuracy at 50% and its same-image paired score at zero. Exact four-color balance within each question fixes deterministic question-only accuracy at 25%. Changing the target color with a fixed question forces its color-swap paired score to zero.

## Correct answers by target

| Group | Fused | Image only | Question only |
|---|---:|---:|---:|
| circle | 236/240 (98.3%) | 137/240 (57.1%) | 60/240 (25.0%) |
| square | 238/240 (99.2%) | 115/240 (47.9%) | 60/240 (25.0%) |
| triangle | 240/240 (100.0%) | 107/240 (44.6%) | 60/240 (25.0%) |
| red | 178/180 (98.9%) | 125/180 (69.4%) | 120/180 (66.7%) |
| green | 178/180 (98.9%) | 129/180 (71.7%) | 0/180 (0.0%) |
| blue | 179/180 (99.4%) | 75/180 (41.7%) | 0/180 (0.0%) |
| yellow | 179/180 (99.4%) | 30/180 (16.7%) | 60/180 (33.3%) |

## Confusion matrices

Rows give the true color. Columns give the predicted color.

### fused

| True color | red | green | blue | yellow |
|---|---:|---:|---:|---:|
| red | 178 | 1 | 0 | 1 |
| green | 1 | 178 | 1 | 0 |
| blue | 0 | 1 | 179 | 0 |
| yellow | 1 | 0 | 0 | 179 |

### image_only

| True color | red | green | blue | yellow |
|---|---:|---:|---:|---:|
| red | 125 | 29 | 22 | 4 |
| green | 31 | 129 | 18 | 2 |
| blue | 39 | 42 | 75 | 24 |
| yellow | 57 | 58 | 35 | 30 |

### question_only

| True color | red | green | blue | yellow |
|---|---:|---:|---:|---:|
| red | 120 | 0 | 0 | 60 |
| green | 120 | 0 | 0 | 60 |
| blue | 120 | 0 | 0 | 60 |
| yellow | 120 | 0 | 0 | 60 |

## Paired errors

Each entry gives image, queried shape and true→predicted color. Examples follow manifest order.

**fused, two questions**

- f00795-0.png circle blue→green / f00795-0.png square green→green
- f00795-1.png circle green→blue / f00795-1.png square blue→blue

**fused, swapped colors**

- f00795-0.png circle blue→green / f00795-1.png circle green→blue
- f00861-0.png circle red→green / f00861-1.png circle green→red

**image_only, two questions**

- f00756-0.png circle red→red / f00756-0.png triangle green→red
- f00756-1.png circle green→green / f00756-1.png triangle red→green

**image_only, swapped colors**

- f00756-0.png triangle green→red / f00756-1.png triangle red→green
- f00757-0.png square red→red / f00757-1.png square yellow→red

**question_only, two questions**

- f00756-0.png circle red→red / f00756-0.png triangle green→yellow
- f00756-1.png circle green→red / f00756-1.png triangle red→yellow

**question_only, swapped colors**

- f00756-0.png circle red→red / f00756-1.png circle green→red
- f00756-0.png triangle green→yellow / f00756-1.png triangle red→yellow

## Training record

CPU · Python 3.13.7 · PyTorch 2.14.1+cpu · 2 PyTorch threads. Each model used 32 epochs, batch size 64, Adam at 0.003, and seed 1818. The earliest epoch attaining the highest validation accuracy supplied each checkpoint. Each model received one full training configuration.

| Model | Parameters | Updates | Selected epoch | Validation correct | Wall seconds | Process CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| fused | 14,180 | 1312 | 8 | 432/432 | 5.9 | 11.9 |
| image_only | 13,436 | 1312 | 19 | 216/432 | 5.6 | 11.2 |
| question_only | 1,700 | 1312 | 1 | 108/432 | 1.2 | 2.3 |

Held-out loading and scoring took 1.40 wall seconds. Estimates and milestone timing appear in the README.

## Interpretation

The two paired scores measure whether the selected color follows the named shape across a question change or a color change. Counts describe this single seed and renderer. The four answers in each family share geometry and are correlated. The experiment covers three upright shapes, four flat colors, and one question template. Generalization to photographs, paraphrases and other renderers is unmeasured.

![Original and swapped held-out scenes with fused predictions](paired-examples.png)

[Raw predictions](predictions.csv) · [Metrics](metrics.json) · [Validation history](history.json) · [Frozen protocol](<../data/protocol.json>)
