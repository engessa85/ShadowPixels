from PIL import Image
import numpy as np

# Open the image and read its blue channel.
with Image.open("peppers.png") as image:
    pixels = np.array(image.convert("RGB"))

blue_values = pixels[:, :, 2].flatten()

# Count how many pixels use each control rule.
counts = {"00": 0, "01": 0, "10": 0, "11": 0}

for value in blue_values:
    bits = format(int(value), "08b")
    control = bits[4:6]
    counts[control] += 1

# Rules 00 and 01 hold one bit; rule 11 holds two bits.
# Rule 10 holds no bits.
total_capacity = (
    counts["00"]
    + counts["01"]
    + 2 * counts["11"]
)

header_bits = 96
message_bits = max(0, total_capacity - header_bits)
max_message_bytes = message_bits // 8

print("Total pixels:", blue_values.size)
print()
print("00 pixels (1 bit each):", counts["00"])
print("01 pixels (1 bit each):", counts["01"])
print("10 pixels (skip):      ", counts["10"])
print("11 pixels (2 bits each):", counts["11"])
print()
print("Total capacity:", total_capacity, "bits")
print("Header size:", header_bits, "bits")
print("Maximum message size:", max_message_bytes, "bytes")

if max_message_bytes >= 1:
    print("This image can hold the header and a message.")
else:
    print("This image cannot hold the header and a message.")