from PIL import Image
import numpy as np
import zlib

# Prepare the message.
message = "Hi"
message_bytes = message.encode("utf-8")

if not message_bytes:
    raise ValueError("The message must not be empty.")

# Create the 12-byte header.
signature = b"SHPX"
length_bytes = len(message_bytes).to_bytes(4, byteorder="big")
checksum = zlib.crc32(message_bytes)
checksum_bytes = checksum.to_bytes(4, byteorder="big")

header = signature + length_bytes + checksum_bytes
data = header + message_bytes
data_bits = "".join(format(byte, "08b") for byte in data)

# Open the cover image.
with Image.open("peppers.png") as image:
    pixels = np.array(image.convert("RGB"))

# Arrange pixels row by row.
pixel_rows = pixels.reshape(-1, 3)

# Select the hiding positions for each control rule.
positions = {
    "00": [1],
    "01": [2],
    "10": [],
    "11": [2, 1],
}

# Calculate the available capacity.
capacity = 0

for pixel in pixel_rows:
    blue = int(pixel[2])
    control = format(blue, "08b")[4:6]
    capacity += len(positions[control])

if len(data_bits) > capacity:
    raise ValueError("The message and header do not fit in this image.")

# Embed the header and message in one continuous sequence.
bit_index = 0

for pixel in pixel_rows:
    if bit_index == len(data_bits):
        break

    blue = int(pixel[2])
    control = format(blue, "08b")[4:6]

    for position in positions[control]:
        if bit_index == len(data_bits):
            break

        message_bit = int(data_bits[bit_index])
        mask = 1 << (position - 1)

        # Clear the selected bit, then write the message bit.
        blue = (blue & ~mask) | (message_bit << (position - 1))
        bit_index += 1

    pixel[2] = blue

# Save the modified image as a lossless PNG.
Image.fromarray(pixels).save("peppers_stego.png")

print("Message:", message)
print("Available capacity:", capacity, "bits")
print("Bits embedded:", bit_index)
print("Saved as peppers_stego.png")