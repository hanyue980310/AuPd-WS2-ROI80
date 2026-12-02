"""Portable HDF5 diffraction access. No reference or probe is read here."""
from pathlib import Path
import math
import h5py
import numpy as np


def read_selected(dataset,indices):
    indices=np.asarray(indices,dtype=np.int64)
    if indices.ndim!=1 or len(np.unique(indices))!=len(indices):
        raise ValueError('Selected scan IDs must be a unique one-dimensional list')
    if len(indices) and (indices.min()<0 or indices.max()>=len(dataset)):
        raise IndexError('Selected position is outside source scan')
    order=np.argsort(indices)
    values=dataset[indices[order]]
    return values[np.argsort(order)]


def iter_diffraction(path,batch_size=32,limit=None):
    if batch_size<1:raise ValueError('batch_size must be positive')
    with h5py.File(Path(path),'r') as source:
        frames=source['data_k']
        if frames.ndim!=3:raise ValueError('data_k must have three axes')
        count=len(frames) if limit is None else min(int(limit),len(frames))
        if count<1:raise ValueError('No frames requested')
        for start in range(0,count,batch_size):
            yield start,frames[start:min(start+batch_size,count)]


def scan_shape(path):
    with h5py.File(path,'r') as f:
        n=len(f['data_k'])
        if 'scan_rows' in f.attrs and 'scan_cols' in f.attrs:
            rows,cols=int(f.attrs['scan_rows']),int(f.attrs['scan_cols'])
        else:rows=cols=math.isqrt(n)
        if rows*cols!=n:raise ValueError('Stored scan shape does not match diffraction count')
        return rows,cols



PARENT_SCAN_SHAPE = (300, 300)
ROI_SCAN_SHAPE = (80, 80)
ROI_SCAN_BOUNDS = (0, 80, 220, 300)
ROI_CANVAS_ORIGIN = (0, 880)
SOURCE_BASENAME = 'Copy of PHYS_CL=165_C2=70_300x300_stp0p5A_t0p001s_DF0-5_fulldata_ProbeCenter.mat'


def validate_ws2_input(path):
    """Validate the pinned ROI or the full WS2 extension before loading TensorFlow."""
    with h5py.File(path, 'r') as f:
        frames = f.get('data_k')
        if (not isinstance(frames, h5py.Dataset)
                or frames.shape not in ((6400, 63, 63), (90000, 63, 63))
                or frames.dtype != np.dtype('float64')):
            raise ValueError('WS2 reproduction requires 6400 or 90000 native 63x63 float64 diffraction frames')

        roi = len(frames) == 6400
        shape = ROI_SCAN_SHAPE if roi else PARENT_SCAN_SHAPE
        role = 'frozen-model-test-input-roi80' if roi else 'frozen-model-test-input'
        if f.attrs.get('source_basename') != SOURCE_BASENAME or f.attrs.get('role') != role:
            raise ValueError('WS2 input provenance differs from the released hole acquisition; verify checksums first')
        attrs = dict(scan_rows=shape[0], scan_cols=shape[1])
        if roi:
            attrs.update(parent_scan_rows=300, parent_scan_cols=300, scan_row_start=0, scan_col_start=220)
        for key, expected in attrs.items():
            value = f.attrs.get(key)
            if not isinstance(value, (int, np.integer)) or value != expected:
                raise ValueError(f'WS2 scan metadata differs from the pinned value for {key}')

        coords = f.get('coor')
        if (not isinstance(coords, h5py.Dataset) or coords.shape != (2, len(frames))
                or coords.dtype.kind not in 'iuf' or not np.isfinite(coords[:]).all()):
            raise ValueError('WS2 reproduction requires matched source coordinates')
        if roi:
            local_rc = np.indices(shape).reshape(2, -1).T
            parent_rc = local_rc + [ROI_SCAN_BOUNDS[0], ROI_SCAN_BOUNDS[2]]
            parent_ids = parent_rc[:, 0] * PARENT_SCAN_SHAPE[1] + parent_rc[:, 1]
            # The archived integer object-grid coordinates advance by two except
            # at these measured one-pixel increments in the selected rows/columns.
            row, col = local_rc.T
            x = 509 + 2 * col - np.searchsorted([14, 31, 48, 66], col, side='right')
            y = 82 + 2 * row - np.searchsorted([8, 26, 43, 60, 78], row, side='right')
            expected_coords = np.stack((x, y))
            for name, expected in (
                ('scan_indices', parent_ids), ('scan_rc', parent_rc),
                ('scan_rc_local', local_rc), ('coor', expected_coords),
            ):
                values = f.get(name)
                dtype_kinds = 'iuf' if name == 'coor' else 'iu'
                if (not isinstance(values, h5py.Dataset) or values.shape != expected.shape
                        or values.dtype.kind not in dtype_kinds or not np.array_equal(values[:], expected)):
                    raise ValueError(f'WS2 ROI {name} differs from the pinned scan coordinates')
    return shape
