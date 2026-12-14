from PIL import Image
import numpy as np

# Open the image as RGB.
with Image.open("peppers.png") as image:
    pixels = np.array(image.convert("RGB"))

# Read the blue channel: RGB indexes are 0, 1, and 2.
blue = pixels[:, :, 2]

# Arrange pixels row by row, starting at the top-left corner.
blue_values = blue.flatten()

rules = {
    "00": "Use bit 1",
    "01": "Use bit 2",
    "10": "Skip this pixel",
    "11": "Use bit 2, then bit 1",
}

print("Bit positions: 8 7 6 5 4 3 2 1")
print("Control bits: positions 4 and 3\n")

for index in range(10):
    value = int(blue_values[index])

    # Write the blue value as eight binary digits.
    bits = format(value, "08b")

    # In the binary string, positions 4 and 3 are indexes 4 and 5.
    control = bits[4:6]

    print(f"Pixel {index + 1}")
    print(f"  Blue value: {value}")
    print(f"  Bits:       {' '.join(bits)}")
    print(f"  Control:    {control}")
    print(f"  Action:     {rules[control]}")
    print()