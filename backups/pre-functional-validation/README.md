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

This version is a development preview: Python syntax checked, but Streamlit and TensorFlow are not installed in the authoring runtime, so browser rendering, theme coverage and model inference require local validation. No new browser screenshots or CNN scores are claimed. Original Peppers file is still missing. Original graphs can be downloaded from Evidence Archive. New graph image/PDF export and full UI regression are pending.
