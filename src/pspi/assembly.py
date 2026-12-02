"""Exact archived legacy placement; coordinates are assembly inputs only."""
import numpy as np
from scipy.ndimage import gaussian_filter


class Accumulator:
    def __init__(self, scan_shape, patch_size=16, stride=4):
        self.scan_shape = tuple(int(v) for v in scan_shape)
        self.patch_size, self.stride = int(patch_size), int(stride)
        if min(*self.scan_shape,self.patch_size,self.stride) < 1:
            raise ValueError('Scan, patch and stride dimensions must be positive')
        rows,cols = self.scan_shape
        # Preserve the original accumulation axes and operation order.
        self.canvas = np.zeros(((cols-1)*stride+patch_size,(rows-1)*stride+patch_size),np.float32)
        self.frames_added = 0

    def add(self, patches, start=0):
        a = np.asarray(patches,dtype=np.float32)
        if a.ndim==4 and a.shape[-1]==1:a=a[...,0]
        if a.ndim!=3 or a.shape[1:]!=(self.patch_size,self.patch_size):
            raise ValueError('Prediction patch shape differs from accumulator')
        if start!=self.frames_added:
            raise ValueError('Patches must be accumulated in original scan order')
        if start+len(a)>np.prod(self.scan_shape):
            raise ValueError('More predictions than scan positions')
        centered = a-a.mean(axis=(1,2),keepdims=True)
        for i,patch in enumerate(centered,start):
            row,col=divmod(i,self.scan_shape[1]);x,y=self.stride*col,self.stride*row
            self.canvas[x:x+self.patch_size,y:y+self.patch_size] += patch
        self.frames_added += len(a)

    def finish(self,sigma=1.5):
        oriented=np.rot90(np.fliplr(self.canvas))
        return gaussian_filter(oriented,sigma) if sigma else oriented.copy()


def assemble(patches,scan_shape,stride=4,sigma=1.5):
    patches=np.asarray(patches)
    a=Accumulator(scan_shape,patch_size=patches.shape[1],stride=stride)
    a.add(patches)
    return a.finish(sigma)
