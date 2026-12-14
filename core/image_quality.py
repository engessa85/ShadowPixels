import numpy as np
from skimage.metrics import structural_similarity

def measure(cover,stego):
    if cover.shape != stego.shape: raise ValueError('Image dimensions must match')
    difference=cover.astype(float)-stego.astype(float)
    mse=float(np.mean(difference**2))
    win=min(7,*cover.shape[:2]); win-=1-win%2
    return dict(mse=mse,psnr_db=float(10*np.log10(255**2/mse)) if mse else float('inf'),ssim=float(structural_similarity(cover,stego,data_range=255,channel_axis=2,win_size=win)) if win>=3 else None,changed_pixels=int(np.count_nonzero(np.any(difference!=0,axis=2))),max_blue_change=int(np.abs(difference[:,:,2]).max()),red_unchanged=bool(np.array_equal(cover[:,:,0],stego[:,:,0])),green_unchanged=bool(np.array_equal(cover[:,:,1],stego[:,:,1])),blue_upper_bits_unchanged=bool(np.array_equal(cover[:,:,2]>>2,stego[:,:,2]>>2)))
