"""Losslessly extract the fixed 80x80 WS2 test scan from the full released input."""
from pathlib import Path
import os
import tempfile
import h5py
import numpy as np
from .integrity import file_sha256
from .data import validate_ws2_input

SOURCE='Copy of PHYS_CL=165_C2=70_300x300_stp0p5A_t0p001s_DF0-5_fulldata_ProbeCenter.mat'


def export_roi80(source,output):
    source,output=Path(source),Path(output)
    if output.exists():raise FileExistsError('ROI output already exists')
    if validate_ws2_input(source)!=(300,300):raise ValueError('ROI export requires the full parent 300x300 WS2 input')
    parent_hash=file_sha256(source)
    rr,cc=np.meshgrid(np.arange(80),np.arange(220,300),indexing='ij')
    ids=(rr*300+cc).ravel().astype(np.int64)
    output.parent.mkdir(parents=True,exist_ok=True)
    descriptor,name=tempfile.mkstemp(prefix=output.stem+'.',suffix='.partial.h5',dir=output.parent)
    os.close(descriptor)
    partial=Path(name)
    try:
        with h5py.File(source,'r') as src,h5py.File(partial,'w') as dst:
            a=dst.create_dataset('data_k',shape=(6400,63,63),dtype='f8',chunks=(80,63,63),compression='gzip',compression_opts=4,shuffle=True)
            for row in range(80):a[row*80:(row+1)*80]=src['data_k'][row*300+220:(row+1)*300]
            dst['coor']=src['coor'][:,ids]
            dst['scan_indices']=ids
            dst['scan_rc']=np.stack([rr.ravel(),cc.ravel()],axis=1).astype(np.int64)
            dst['scan_rc_local']=np.stack([rr.ravel(),(cc-220).ravel()],axis=1).astype(np.int64)
            dst.attrs.update(scan_rows=80,scan_cols=80,parent_scan_rows=300,parent_scan_cols=300,
                             scan_row_start=0,scan_col_start=220,source_basename=SOURCE,
                             role='frozen-model-test-input-roi80',scan_step_A=0.5,
                             parent_input_sha256=parent_hash,index_convention='zero-based parent row-major',
                             coordinate_convention='unchanged source object-grid coordinates; not Angstrom')
        with h5py.File(source,'r') as src,h5py.File(partial,'r') as dst:
            for row in range(80):
                a=src['data_k'][row*300+220:(row+1)*300];b=dst['data_k'][row*80:(row+1)*80]
                if a.dtype!=b.dtype or a.tobytes()!=b.tobytes():raise ValueError('Lossless ROI diffraction round-trip failed')
            if not np.array_equal(dst['coor'][:],src['coor'][:,ids]):raise ValueError('ROI coordinates round-trip failed')
        # Same-filesystem hard-link creation publishes atomically without replacing a concurrent output.
        os.link(partial,output)
    finally:
        # Remove only the temporary file created by this invocation.
        if partial.exists():partial.unlink()
    return dict(frames=6400,scan_shape=[80,80],scan_bounds_rc=[0,80,220,300],parent_scan_shape=[300,300],
                source_basename=SOURCE,parent_input_sha256=parent_hash,output_sha256=file_sha256(output),
                output_bytes=output.stat().st_size,lossless_roundtrip_verified=True)
