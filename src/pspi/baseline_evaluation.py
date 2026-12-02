"""Compare native baseline maps directly, without alignment, gain or sign fitting."""
from pathlib import Path
import numpy as np
METHODS=('iCoM','iDPC','OBF_CB','OBF_EP','SSB_CB','SSB_EP','WDD_CB','WDD_EP')


def compare_maps(paths,expected,atol=1e-6,rtol=1e-5):
    actual={}
    for path in paths:
        with np.load(path) as f:
            for name in f.files:
                if name in actual:raise ValueError(f'Duplicate reconstructed method {name}')
                actual[name]=f[name]
    results={}
    with np.load(expected) as archive:
        for name in METHODS:
            if name not in actual:
                results[name]=dict(passed=False,reason='missing native reconstruction');continue
            a,b=actual[name],archive[name]
            if a.shape!=b.shape or not np.isfinite(a).all():
                results[name]=dict(passed=False,reason='shape or finite-value mismatch');continue
            d=a.astype(np.float64)-b.astype(np.float64)
            results[name]=dict(passed=bool(np.allclose(a,b,atol=atol,rtol=rtol)),
                               bitwise_equal=bool(a.dtype==b.dtype and a.tobytes(order='C')==b.tobytes(order='C')),
                               max_abs=float(np.max(np.abs(d))),rmse=float(np.sqrt(np.mean(d*d))),
                               relative_l2=float(np.linalg.norm(d)/max(np.linalg.norm(b),1e-30)))
    return dict(passed=all(x['passed'] for x in results.values()),atol=atol,rtol=rtol,
                alignment_or_scale_fitted=False,native_maps=results)
