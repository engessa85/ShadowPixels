from PIL import Image
import numpy as np

# Open both images.
with Image.open("peppers.png") as image:
    cover = np.array(image.convert("RGB"))

with Image.open("peppers_stego.png") as image:
    stego = np.array(image.convert("RGB"))

if cover.shape != stego.shape:
    raise ValueError("The two images must have the same dimensions.")

# Count pixels where at least one color value changed.
changed_pixels = np.count_nonzero(np.any(cover != stego, axis=2))

# Check that red and green stayed unchanged.
red_unchanged = np.array_equal(cover[:, :, 0], stego[:, :, 0])
green_unchanged = np.array_equal(cover[:, :, 1], stego[:, :, 1])

# The mask 11111100 keeps blue bits 8 through 3.
# These bits must stay unchanged because we only write bits 1 and 2.
blue_upper_bits_unchanged = np.array_equal(
    cover[:, :, 2] & 0b11111100,
    stego[:, :, 2] & 0b11111100,
)

# Convert before subtraction to avoid unsigned-number errors.
difference = cover.astype(np.float64) - stego.astype(np.float64)

# Calculate MSE and PSNR across all three color channels.
mse = np.mean(difference ** 2)

if mse == 0:
    psnr = float("inf")
else:
    psnr = 10 * np.log10((255 ** 2) / mse)

max_blue_change = int(np.max(np.abs(difference[:, :, 2])))

print("Changed pixels:", changed_pixels)
print("Red channel unchanged:", red_unchanged)
print("Green channel unchanged:", green_unchanged)
print("Blue bits 8 to 3 unchanged:", blue_upper_bits_unchanged)
print("Maximum blue-value change:", max_blue_change)
print(f"MSE: {mse:.8f}")
print(f"PSNR: {psnr:.2f} dB")

checks_passed = (
    red_unchanged
    and green_unchanged
    and blue_upper_bits_unchanged
    and max_blue_change <= 3
)

print("Basic change checks passed:", checks_passed)