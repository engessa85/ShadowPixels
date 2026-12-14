# CNN payload sensitivity

Checkpoint residual_bn090_best.keras. SHA-256: c0e71abdb0a2e72cc0e79624ae021493f78d74ff5e4959384da8b8369e9afb65.

## Original training and integration

The notebook used 140 training, 30 validation, and 30 test images with equal numbers of Cover and Stego. The preparation script center-cropped RGB images to 256 × 256 with Lanczos resampling. The notebook decoded those PNGs without resizing and passed the original 0–255 values as float32. The blue-channel residual filter is inside the model.

Training stego images carried 1,163–5,344 bytes because capacities differed. The header and message together occupied 49.9886%–50.0000% of slots. The generator used one target fraction of 50%, without a sweep of smaller fractions.

All 30/30 prior classifications match the archived CSV. The largest absolute score difference was 6.85e-07 on the 0–1 scale. The confusion matrix was [[10, 5], [1, 14]] (rows actual, columns predicted, Cover then Stego). The model uses Cover = 0, Stego = 1, and classifies scores at or above 0.5 as Stego.

## Payload experiment

Each condition used the same 15 original covers. Percentages use whole-byte text capacity after reserving the 96-bit header. Each message used the same repeated ASCII text. Original covers received no header. The CNN scored the saved and reopened PNGs.

135/135 generated PNGs passed the pixel round trip, exact recovery, CRC32, and channel checks. Those checks require unchanged red, green, and blue bits 8 to 3, and a maximum blue-value change of at most 3.

The cover false-positive rate was **5/15 (33.33%)**. Balanced accuracy averages Stego recall and the correct Cover rate using the same 15 covers for every condition.

| Condition | Detected | Missed | Stego recall | Mean Stego score | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| 8 B | 5/15 | 10 | 33.33% | 0.3237 | 50.00% |
| 100 B | 5/15 | 10 | 33.33% | 0.3269 | 50.00% |
| 1% | 5/15 | 10 | 33.33% | 0.3249 | 50.00% |
| 5% | 5/15 | 10 | 33.33% | 0.3764 | 50.00% |
| 10% | 7/15 | 8 | 46.67% | 0.4605 | 56.67% |
| 25% | 13/15 | 2 | 86.67% | 0.6724 | 76.67% |
| 50% | 14/15 | 1 | 93.33% | 0.7772 | 80.00% |
| 75% | 14/15 | 1 | 93.33% | 0.8086 | 80.00% |
| 100% | 14/15 | 1 | 93.33% | 0.8318 | 80.00% |

## 0818.png reference PNGs

| Example | Bytes | Stego score | Predicted class | CRC32 |
|---|---:|---:|---|---|
| Original cover | 0 | 8.8412% | Cover | Not applicable |
| Original test stego | 4,060 | 95.5997% | Stego | Passed |
| Saved local TX stego | 41 | 8.8781% | Cover | Passed |

## Interpretation

At 8 B, 5 of 15 stego images were detected, and 0 correctly classified covers crossed the threshold after embedding. At 50%, 14 of 15 stego images were detected. At 100%, 14 of 15 were detected. The measurements show the effect of testing near the training payload range and at much smaller sizes.

For the next approved training stage, evaluate a model trained on a mix of very small, medium, and large payloads. Keep each original cover and all its variants together in one split, and check false positives on a larger held-out set of covers.

## Scope

The sweep uses one text pattern, one checkpoint, and 15 covers from the reserved test split. The 135 generated images share these covers. The archived dataset used filename-seeded random text. Payload size, message content, and cover image can all affect the scores.
