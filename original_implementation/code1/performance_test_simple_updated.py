# ShadowPixels - Text size and image quality test
import csv
import io
import math
import sys
import zlib
from pathlib import Path
from PIL import Image
import numpy as np
from skimage.metrics import structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

POSITIONS = {'00': [1], '01': [2], '10': [], '11': [2, 1]}
HEADER_BITS = 96
SIZES = [8, 100, 1024, 2048, 4096, 5120, 10240, 15360, 20480, 25600, 30720]


def capacity_bits(pixels):
    return sum(len(POSITIONS[format(int(p[2]), '08b')[4:6]])
               for p in pixels.reshape(-1, 3))


def embed(cover, message, capacity):
    if not message:
        raise ValueError('Empty message')
    if HEADER_BITS + 8 * len(message) > capacity:
        raise ValueError('The message and header do not fit in this image.')
    header = b'SHPX' + len(message).to_bytes(4, 'big') + zlib.crc32(message).to_bytes(4, 'big')
    data_bits = ''.join(format(byte, '08b') for byte in header + message)
    pixels = cover.copy()
    index = 0
    for pixel in pixels.reshape(-1, 3):
        if index == len(data_bits):
            break
        blue = int(pixel[2])
        control = format(blue, '08b')[4:6]
        for position in POSITIONS[control]:
            if index == len(data_bits):
                break
            mask = 1 << (position - 1)
            blue = (blue & ~mask) | (int(data_bits[index]) << (position - 1))
            index += 1
        pixel[2] = blue
    if index != len(data_bits):
        raise RuntimeError('Incomplete embedding')
    return pixels


def bits_to_bytes(bits):
    return bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))


def extract(stego):
    recovered = []
    for pixel in stego.reshape(-1, 3):
        blue = int(pixel[2])
        for position in POSITIONS[format(blue, '08b')[4:6]]:
            recovered.append(str((blue >> (position - 1)) & 1))
    bits = ''.join(recovered)
    if len(bits) < HEADER_BITS:
        raise ValueError('Missing header')
    header = bits_to_bytes(bits[:HEADER_BITS])
    length = int.from_bytes(header[4:8], 'big')
    end = HEADER_BITS + 8 * length
    if header[:4] != b'SHPX' or length == 0 or end > len(bits):
        raise ValueError('Invalid header')
    message = bits_to_bytes(bits[HEADER_BITS:end])
    crc_ok = zlib.crc32(message) == int.from_bytes(header[8:12], 'big')
    return message, crc_ok


# Use a readable English message and repeat it to the required size.
TEXT = ("Image steganography hides secret messages inside digital images. "
        "The adaptive method selects suitable blue channel bits to store text. "
        "This experiment measures image quality as the hidden text size increases. ")


def main():
    image_path = Path(sys.argv[1] if len(sys.argv) > 1 else 'peppers.png')
    with Image.open(image_path) as image:
        cover = np.array(image.convert('RGB'))
    capacity = capacity_bits(cover)
    maximum = (capacity - HEADER_BITS) // 8
    if maximum < 1 or min(cover.shape[:2]) < 7:
        raise ValueError('Image is too small for this test.')
    sizes = sorted(set([size for size in SIZES if size <= maximum] + [maximum]))
    out = Path('simple_results_' + image_path.stem)
    out.mkdir(exist_ok=True)
    rows = []
    print(f'Maximum text capacity: {maximum} bytes')
    print('Text bytes | PSNR (dB) | SSIM | MSE')
    for size in sizes:
        message = (TEXT * (size // len(TEXT) + 1))[:size].encode('utf-8')
        stego = embed(cover, message, capacity)
        # Verify recovery after lossless PNG encoding and reopening.
        buffer = io.BytesIO()
        Image.fromarray(stego).save(buffer, format='PNG')
        buffer.seek(0)
        with Image.open(buffer) as image:
            saved = np.array(image.convert('RGB'))
        recovered, crc_ok = extract(saved)
        if recovered != message or not crc_ok:
            raise RuntimeError(f'Extraction failed at {size} bytes')
        # Calculate image quality across all RGB channels.
        difference = cover.astype(float) - saved.astype(float)
        mse = float(np.mean(difference ** 2))
        psnr = 10 * math.log10(255 ** 2 / mse) if mse else math.inf
        ssim = float(structural_similarity(cover, saved, data_range=255, channel_axis=2))
        rows.append(dict(text_bytes=size, psnr_db=psnr, ssim=ssim, mse=mse))
        print(f'{size:10d} | {psnr:9.4f} | {ssim:.8f} | {mse:.8f}')
    # Save the three measured values for each text size.
    with (out / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Generate three graphs and one printable PDF.
    with PdfPages(out / 'Performance_Graphs.pdf') as pdf:
        for key, label in [('psnr_db', 'PSNR (dB)'), ('ssim', 'SSIM'), ('mse', 'MSE')]:
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            values = [row[key] for row in rows]
            # Use equally spaced positions to prevent overlapping text-size labels.
            positions = range(len(sizes))
            labels = [f'{s/1024:g} KB' if s % 1024 == 0 else f'{s:,} B' for s in sizes]
            ax.plot(positions, [v if math.isfinite(v) else np.nan for v in values], 'o-')
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_xlabel('Text size (test cases, equally spaced)')
            ax.set_ylabel(label)
            ax.set_title(f'Text Size vs. {label} - {image_path.stem}')
            ax.grid(alpha=0.3)
            if key == 'psnr_db':
                ax.axhline(40, linestyle='--', color='red', label='40 dB reference')
                ax.legend()
            if key == 'psnr_db' and any(not math.isfinite(v) for v in values):
                fig.text(.5,.02,'Infinite PSNR (zero MSE) is recorded in the CSV but omitted from the graph.',ha='center')
            fig.tight_layout(rect=(0,.05,1,1))
            fig.savefig(out / f'{key}.png', dpi=300)
            pdf.savefig(fig)
            plt.close(fig)
    print('All messages recovered correctly, including maximum capacity.')
    print('Results saved in:', out.resolve())


if __name__ == '__main__':
    main()
