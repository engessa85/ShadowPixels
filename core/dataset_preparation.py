import hashlib,random,string
from PIL import Image,ImageOps
import numpy as np
from .steganography import capacity_bits,embed,extract

def prepare_cover(source):
    with Image.open(source) as im:
        return np.array(ImageOps.fit(im.convert('RGB'),(256,256),method=Image.Resampling.LANCZOS,centering=(.5,.5)))

def make_message(filename,length):
    rng=random.Random(int.from_bytes(hashlib.sha256(filename.encode('utf-8')).digest(),'big'))
    return ''.join(rng.choice(string.ascii_letters+string.digits+' .,!?') for _ in range(length)).encode('utf-8')

def generate_pair(cover,filename,fraction=.5):
    if cover.shape!=(256,256,3) or not 0<fraction<=1: raise ValueError('Invalid cover or fraction')
    length=(int(capacity_bits(cover)*fraction)-96)//8
    if length<1: raise ValueError('Insufficient capacity')
    message=make_message(filename,length)
    stego=embed(cover,message)
    if extract(stego)!=message: raise RuntimeError('Recovery mismatch')
    return stego,message
