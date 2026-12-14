import io,time
from .steganography import max_bytes,embed,extract,png_bytes,load_rgb
from .image_quality import measure
SIZES=[8,100,1024,2048,4096,5120,10240,15360,20480,25600,30720]
TEXT=b'Image steganography hides secret messages inside digital images. The adaptive method selects suitable blue channel bits to store text. This experiment measures image quality as the hidden text size increases. '

def run(cover,sizes=None):
    maximum=max_bytes(cover)
    if maximum<1: raise ValueError('Image too small')
    sizes=sorted(set([s for s in SIZES if s<=maximum]+[maximum])) if sizes is None else sorted(set(sizes))
    if not sizes or any(not isinstance(s,int) or s<1 or s>maximum for s in sizes): raise ValueError('Invalid test size')
    for size in sizes:
        message=(TEXT*(size//len(TEXT)+1))[:size]
        start=time.perf_counter(); stego=embed(cover,message); tx=time.perf_counter()-start
        saved=load_rgb(io.BytesIO(png_bytes(stego)))
        start=time.perf_counter(); recovered=extract(saved); rx=time.perf_counter()-start
        yield dict(text_bytes=size,**measure(cover,saved),bytes_match=recovered==message,crc32_pass=True,tx_seconds=tx,rx_seconds=rx)
