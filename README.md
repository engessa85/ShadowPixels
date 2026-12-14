# ShadowPixels

ShadowPixels is a Streamlit application for Adaptive LSB image steganography and analysis. It embeds and recovers UTF-8 text with CRC32 verification, measures cover and stego image quality, and runs inference with a bundled CNN checkpoint.

## Run locally on Windows

1. Install 64-bit Python 3.13 with the Windows Python launcher. TensorFlow also requires the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) on Windows.
2. Clone the repository or extract the GitHub ZIP.
3. Double-click `run_app.bat` from the project folder. The first launch needs internet access to install the dependencies.

You can also run these commands in PowerShell from the project folder.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://127.0.0.1:8501`. The app uses the included CNN checkpoint for inference. CNN Detection expects a 256 × 256 RGB image.

## Use the app

- **Hide Message (TX)** and **Extract Message (RX)** embed text in a cover image and recover it from the resulting stego image.
- **Image Quality** reports PSNR, SSIM, MSE, and channel changes.
- **Capacity Testing** compares one or more covers using synthetic messages and exports report figures and CSVs.
- **CNN Detection** and **Complete System Demo** classify images and compare cover and stego scores.
- **Evidence Archive** opens included sample data and locally saved results.

The repository includes 15 cover and 15 stego PNGs for the built-in image selectors. The app saves new experiment files under `experiments/` and stores appearance preferences in `appearance.json`.
