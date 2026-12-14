from PIL import Image
import numpy as np
import zlib

# Open the saved stego image.
with Image.open("peppers_stego.png") as image:
    pixels = np.array(image.convert("RGB"))

pixel_rows = pixels.reshape(-1, 3)

# Use the same rules and bit order as the encoder.
positions = {
    "00": [1],
    "01": [2],
    "10": [],
    "11": [2, 1],
}

# Collect the hidden bits, starting at the top-left pixel.
recovered_bits = []

for pixel in pixel_rows:
    blue = int(pixel[2])
    control = format(blue, "08b")[4:6]

    for position in positions[control]:
        bit = (blue >> (position - 1)) & 1
        recovered_bits.append(str(bit))

bits = "".join(recovered_bits)

# Convert a sequence of bits into bytes.
def bits_to_bytes(bit_string):
    return bytes(
        int(bit_string[index:index + 8], 2)
        for index in range(0, len(bit_string), 8)
    )

# Read the 96-bit header.
if len(bits) < 96:
    raise ValueError("The image does not have enough capacity for a header.")

header = bits_to_bytes(bits[:96])

signature = header[:4]
message_length = int.from_bytes(header[4:8], byteorder="big")
saved_checksum = int.from_bytes(header[8:12], byteorder="big")

if signature != b"SHPX":
    raise ValueError("The SHPX header was not found.")

if message_length == 0:
    raise ValueError("The header contains an empty message length.")

# Check that the stated message length fits.
required_bits = 96 + message_length * 8

if required_bits > len(bits):
    raise ValueError("The stated message length exceeds image capacity.")

# Read only the message bits after the header.
message_bits = bits[96:required_bits]
message_bytes = bits_to_bytes(message_bits)

# Check the recovered bytes before decoding them.
recovered_checksum = zlib.crc32(message_bytes)

if recovered_checksum != saved_checksum:
    raise ValueError("CRC32 failed: the hidden data may be damaged.")

message = message_bytes.decode("utf-8")

print("Header signature:", signature.decode("ascii"))
print("Recovered message size:", message_length, "bytes")
print("CRC32 check: Passed")
print("Recovered message:", message)