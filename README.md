# ShadowPixels — Stage 3 core integration
This is the engineering core, not the final Streamlit application. No CNN retraining is required.

Original source and notebook are in original_implementation/. Original dataset, reports and results are in evidence/. Saved models are in models/. New tests are in experiments/.

From the project folder, install dependencies in a compatible Python virtual environment, then run:

    python -m pip install -r requirements.txt
    python -m tests.verify_original

The regression script compares all 100 original stego images with newly generated images, checks recovered bytes, capacity and changed-pixel counts. It writes new results only in experiments/. The included regression CSV and JSON were produced in the development runtime. The new capacity CSV uses a dataset image, not Peppers; the original Peppers image was not supplied. CNN loading and predictions still need TensorFlow runtime testing. The interface and full evidence export are future integration stages. Dependencies are not yet locked.

## Stage 4: Application preview

On Windows, install Python 3.13, extract the entire ZIP, and double-click `run_app.bat` (first setup needs internet). Alternatively open a terminal in this folder and run `python -m streamlit run app.py` after installing requirements in a virtual environment. The app binds to localhost. The saved CNN is used without retraining. Its input must be 256 x 256 RGB.

The sidebar has nine pages and three appearance palettes. Appearance is stored locally in appearance.json. Historical data is in evidence; new runs go into experiments. Use non-sensitive demonstration text: saved stego images contain recoverable text. The normal TX limit includes header and is 80% of available slots; capacity testing can reach the maximum.

Stage 4 was a development preview. The current validation results are recorded
below. The original Peppers image is still missing, and the original graphs
can be downloaded from Evidence Archive.

## Stage 5: Dashboard, CNN comparison, and image quality

The sidebar now has eight pages and keeps the Light, Dark, and Night appearances.
The original dataset, CNN test predictions, model artifacts, plots, and training
logs are still accessible through Evidence Archive or the project folders.

Complete System Demo compares the CNN scores on the cover and stego images
and reports the signed score change in percentage points. A dataset cover has a
known label. An uploaded image has an unknown label until the user confirms it
is a cover. A 256 × 256 RGB input goes straight to embedding. If cover
preparation is enabled for a differently sized input, the demo saves the
unprepared RGB input separately and compares the exact prepared cover with its
matching stego image. Stego images are kept at their embedded size.

CNN Detection shows complementary Cover and Stego scores, the checkpoint,
input dimensions, inference time, and evidence status. The scores express the
model's classification. The reserved test includes both classes, and the
dataset selector can load either. Image Quality shows the channel and PSNR
checks in a table, while saved quality runs include the measurement fields in
CSV and JSON.

To rerun model integration verification from the project directory:

```powershell
python -m tests.verify_cnn
```

Each run writes a new folder under `experiments/` with the checkpoint hash,
per-image predictions, metrics, and score drift. Test rows are matched by both
filename and dataset class because each cover and its stego variant share a
filename. The notebook and application use 256 × 256 RGB input as `float32`
at the original 0–255 scale. The saved checkpoint applies its blue-channel
residual filters internally and produces a single Stego sigmoid score. The
threshold remains `score >= 0.5`, with Cover as class 0 and Stego as class 1.

The [stage 5 regression](experiments/20261204T205348Z_1ca9432a) matched all 30
historical classifications. Both runs scored 80.00% accuracy, 73.68% precision,
93.33% recall, and 82.35% F1, with the confusion matrix `[[10, 5], [1, 14]]`
in Cover, Stego order. The largest absolute score difference was about
0.00000069. The known cover `0818.png` scored 8.84% Stego. The butterfly cover
`0829.png` again scored 68.63% Stego, reproducing the archived false positive.

The [app validation evidence](experiments/20261204T205348Z_1ca9432a/app-validation)
includes the 100-pair Adaptive LSB regression and sample CNN, demo, and quality
runs. It also contains [Firefox screenshots](experiments/20261204T205348Z_1ca9432a/app-validation/screenshots)
of the three updated pages. Validation ran in a temporary copy to preserve the
previous experiment outputs.
