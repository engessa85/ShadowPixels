from pathlib import Path
import numpy as np
MODEL=Path(__file__).resolve().parents[1]/'models/residual_bn090_best.keras'

def load_model(path=MODEL):
    import tensorflow as tf
    return tf.keras.models.load_model(path,compile=False)

def predict(model,pixels):
    if pixels.shape!=(256,256,3): raise ValueError('CNN requires 256 x 256 RGB without resizing')
    score=float(model(pixels[None].astype(np.float32),training=False).numpy().reshape(-1)[0])
    return dict(stego_score=score,cover_score=1-score,predicted=int(score>=0.5),label='Stego' if score>=0.5 else 'Cover')
