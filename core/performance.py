import io,time
from .steganography import max_bytes,embed,extract,png_bytes,load_rgb
from .image_quality import measure
SIZES=[8,100,1024,2048,4096,5120,10240,15360,20480,25600,30720]
TEXT=b'Image steganography hides secret messages inside digital images. The adaptive method selects suitable blue channel bits to store text. This experiment measures image quality as the hidden text size increases. '

TIMING_METHOD = (
    "TX and RX are single elapsed wall-clock measurements using time.perf_counter(). "
    "TX times embed(cover, message). RX times extract() after an in-memory PNG "
    "encode/decode and includes CRC32 verification. Payload generation, the PNG "
    "round trip, quality metrics and evidence I/O are outside the timed intervals."
)


def measure_sample(cover, size, results):
    """Measure one synthetic payload and retain completed stages if a later stage fails."""
    message = (TEXT * (size // len(TEXT) + 1))[:size]
    start = time.perf_counter()
    try:
        stego = embed(cover, message)
    finally:
        results['tx_seconds'] = time.perf_counter() - start
    results['embedded_text_bytes'] = size
    encoded = png_bytes(stego)
    saved = load_rgb(io.BytesIO(encoded))
    start = time.perf_counter()
    try:
        recovered = extract(saved)
    except ValueError as error:
        if str(error) == 'CRC32 verification failed':
            results['crc32_pass'] = False
        raise
    finally:
        results['rx_seconds'] = time.perf_counter() - start
    results.update(bytes_match=recovered == message, crc32_pass=True)
    results.update(measure(cover, saved))
    return encoded


def run(cover,sizes=None):
    maximum=max_bytes(cover)
    if maximum<1: raise ValueError('Image too small')
    sizes=sorted(set([s for s in SIZES if s<=maximum]+[maximum])) if sizes is None else sorted(set(sizes))
    if not sizes or any(not isinstance(s,int) or s<1 or s>maximum for s in sizes): raise ValueError('Invalid test size')
    for size in sizes:
        results = {}
        measure_sample(cover, size, results)
        yield dict(text_bytes=size, **{
            key: value for key, value in results.items()
            if key not in {'embedded_text_bytes', 'bytes_match', 'crc32_pass', 'tx_seconds', 'rx_seconds'}
        }, bytes_match=results['bytes_match'], crc32_pass=results['crc32_pass'],
            tx_seconds=results['tx_seconds'], rx_seconds=results['rx_seconds'])
