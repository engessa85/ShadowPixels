import zlib

# Convert the text into UTF-8 bytes.
message = "Hi"
message_bytes = message.encode("utf-8")

# Prepare the three header parts.
signature = b"SHPX"
message_length = len(message_bytes)
checksum = zlib.crc32(message_bytes)

# Store each number using four bytes, most significant byte first.
length_bytes = message_length.to_bytes(4, byteorder="big")
checksum_bytes = checksum.to_bytes(4, byteorder="big")

# Join the header, then place the message after it.
header = signature + length_bytes + checksum_bytes
data = header + message_bytes

# Convert every byte into eight bits.
data_bits = "".join(format(byte, "08b") for byte in data)

print("Message:", message)
print("Message size:", message_length, "bytes")
print("Message bits:", len(message_bytes) * 8)
print("Header bits:", len(header) * 8)
print("Total bits to embed:", len(data_bits))
print()
print("Message in binary:")
print(" ".join(format(byte, "08b") for byte in message_bytes))