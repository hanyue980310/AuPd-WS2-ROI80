"""Archived intensity-partition preprocessing, without TensorFlow imports."""
import numpy as np


def preprocess(data, batch_size=32):
    data = np.asarray(data)
    if data.ndim != 3 or min(data.shape[1:]) < 32:
        raise ValueError('Expected stored diffraction arrays with shape (N,H,W), H,W >= 32')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    n, h, w = data.shape
    sy, sx = (h-32)//2, (w-32)//2
    out = np.empty((n,32,32,2), np.float32)
    for start in range(0,n,batch_size):
        a = data[start:start+batch_size]
        if not np.isfinite(a).all():
            raise ValueError('Diffraction arrays contain non-finite values')
        threshold = np.percentile(a,93,axis=(1,2),keepdims=True)
        mask = (a >= threshold).astype(np.float32)
        for channel, full in enumerate((a*mask,a*(1.0-mask))):
            crop = full[:,sy:sy+32,sx:sx+32]
            mu = crop.mean(axis=(1,2),keepdims=True)
            sd = crop.std(axis=(1,2),keepdims=True)
            sd[sd < 1e-8] = 1.0
            out[start:start+len(a),:,:,channel] = (crop-mu)/sd
    return out
