"""Shared adaptive LSB engine. Same bit order and header as original scripts."""
import zlib
import io
import numpy as np
from PIL import Image

POSITIONS = {0:(1,), 1:(2,), 2:(), 3:(2,1)}
HEADER_BITS = 96

def load_rgb(source):
    with Image.open(source) as image:
        return np.array(image.convert('RGB'))

def capacity_bits(pixels):
    controls = (pixels[:,:,2] >> 2) & 3
    return int(np.bincount(controls.ravel(), minlength=4) @ [1,1,0,2])

def max_bytes(pixels):
    return max(0,(capacity_bits(pixels)-HEADER_BITS)//8)

def embed(cover,message):
    if isinstance(message,str):
        message = message.encode('utf-8')
    if not message or len(message)>max_bytes(cover):
        raise ValueError('Empty message or message exceeds image capacity.')
    header = b'SHPX'+len(message).to_bytes(4,'big')+zlib.crc32(message).to_bytes(4,'big')
    bits = np.unpackbits(np.frombuffer(header+message,dtype=np.uint8))
    stego = cover.copy()
    index = 0
    for pixel in stego.reshape(-1,3):
        if index == len(bits): break
        blue = int(pixel[2])
        for position in POSITIONS[(blue>>2)&3]:
            if index == len(bits): break
            shift = position-1
            blue = (blue & ~(1<<shift)) | (int(bits[index])<<shift)
            index += 1
        pixel[2] = blue
    return stego

def extract(stego):
    bits = []
    for value in stego[:,:,2].ravel():
        blue = int(value)
        for position in POSITIONS[(blue>>2)&3]:
            bits.append((blue>>(position-1))&1)
    if len(bits)<96: raise ValueError('Missing header')
    header = np.packbits(bits[:96]).tobytes()
    length = int.from_bytes(header[4:8],'big')
    end = 96+8*length
    if header[:4]!=b'SHPX' or length==0 or end>len(bits):
        raise ValueError('Invalid SHPX header or message length')
    message = np.packbits(bits[96:end]).tobytes()
    if zlib.crc32(message)!=int.from_bytes(header[8:12],'big'):
        raise ValueError('CRC32 verification failed')
    return message

def png_bytes(pixels):
    buffer=io.BytesIO()
    Image.fromarray(pixels).save(buffer,format='PNG')
    return buffer.getvalue()
