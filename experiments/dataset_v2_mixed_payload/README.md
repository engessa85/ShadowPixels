# ShadowPixels CNN V2 dataset preparation

This stage prepares and validates data for the Mixed-Payload CNN. Model V1 is
`models/residual_bn090_best.keras`. Its original notebook, logs, test set, and
payload sensitivity results remain the comparison baseline.

The [V1 embedding report](../../evidence/dataset_100/embedding_report.csv) records
one stego per cover with 49.9886%–50.0000% of slots occupied, including the
header. Its filename-seeded text and the original center-crop preparation are
documented in the original dataset scripts. The selected V1 checkpoint scored
80% accuracy on 30 original test images, with 5 of 15 covers flagged incorrectly.
The [payload sensitivity investigation](../cnn_payload_evaluation/20261204T214317Z_4025a38f/experiment_summary.md)
reproduced the missed 41-byte example. Its results motivated the mixed payloads
and the separate 41-byte condition in V2.

## Source and reproduction

Use the high-resolution training PNGs from the
[official DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/), published for
academic research. This archive contains IDs 0001–0800. The V1 covers use the
separate DIV2K validation IDs 0801–0900. The builder takes either the ZIP or an
extracted `DIV2K_train_HR` directory.

Run these commands in PowerShell from the ShadowPixels project folder with
its Python environment active. Use a drive with at least 6 GiB free for the
ZIP and generated data. Allow more if you also extract the entire ZIP.

```powershell
$sourceDirectory = 'D:/ShadowPixelsSources'
New-Item -ItemType Directory -Force -Path $sourceDirectory | Out-Null
$archive = Join-Path $sourceDirectory 'DIV2K_train_HR.zip'
curl.exe --fail --location --continue-at - --output $archive https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
python -B prepare_mixed_payload_dataset.py pilot --source $archive
python -B prepare_mixed_payload_dataset.py full --source $archive
```

To reproduce a particular build from a different copy of the archive, pass
`--inventory experiments/dataset_v2_mixed_payload/pilot/source_inventory.txt`
to the pilot and
`--inventory experiments/dataset_v2_mixed_payload/full/source_inventory.txt`
to the full build. These files identify the exact candidate pools used. The
full build excludes all pilot sources. Rerun the same command after an
interruption. The builder checks the frozen source split and message recipe,
reuses verified PNGs by hash, and verifies any images written before the
last checkpoint was saved.

For this run, the pilot used official IDs 0001–0005. The full candidate pool
used the first 535 PNG members in the official ZIP's physical order. This
allowed the original images to be recovered with ranged downloads while the
whole-archive transfer was stalling. ZIP CRC checks passed on all 535 members.
The saved inventory preserves this pool even when reproducing from the full
ZIP later.

## Preparation and validation

The builder uses seed 42, selects unique source images, splits them before
embedding, and keeps every variant with its original cover. It excludes known
V1 and pilot source IDs and screens exact hashes and close prepared-image
difference hashes. Near-duplicate screening is a visual similarity check
with limited ability to detect arbitrary crops. Source grouping relies on the
official image IDs and the single canonical PNG provided per ID.

The original centered Lanczos preparation produces 256 × 256 RGB PNGs.
Percentages use whole-byte text capacity after reserving the 96-bit header.
Slot occupancy includes the header and is recorded separately. Each message
uses a seed derived from the split, source ID, and payload condition. The
three splits have separate natural-language templates and short-message
phrases. Each stego starts from its own original prepared cover.

The verified manifest includes only usable images. Skipped and failed
attempts appear in the embedding CSV with a reason. For each written stego
PNG, verification checks exact byte recovery, CRC32, unmodified red and green
channels, unchanged blue bits 8 through 3, and a maximum blue-value change
of 3. The reports retain PSNR, SSIM, MSE, and changed-pixel count.

## Proposed training sampler

Sample 50% Cover and 50% Stego in training. With 350 training sources, use
each unique cover once per epoch and choose one stego variant per source.
Assign 35 sources to each of the ten payload conditions per epoch. Shuffle
the assignment by source and rotate through the conditions across ten
epochs so all verified variants are used. Keep covers stored once.

For validation and testing, retain all verified samples. For each test
payload, compare the 75 stego images for that condition against the same 75
unique covers. Report Stego recall by payload and report the cover
false-positive rate once.

## Evidence

The `pilot/` and `full/` folders hold manifests, provenance, verification
and timing reports, counts, quality summaries, examples, and 320 dpi graphs.
The full dataset lives in `dataset_v2_mixed_payload/` at the project root.

The pilot verified five covers and 50 stego images. The
[full build summary](full/build_summary.json) records 500 covers and 5,000
verified stego images, with no skipped or failed samples. The
[independent validation](full/independent_validation.json) rechecked all
5,500 PNG hashes and compared all selected source hashes against the original
100 V1 source PNGs.

The full build resumed after a Windows checkpoint write error. The
[resume validation](full/resume_validation.json) records the preservation
check. The wall time in the full build summary measures the successful
resumed invocation. Per-image timings in the verification CSV include work
completed before the restart.
