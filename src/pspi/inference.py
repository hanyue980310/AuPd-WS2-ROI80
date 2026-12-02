"""Frozen single-pattern inference; never trains or reads an ePIE reference."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .data import (
    PARENT_SCAN_SHAPE, ROI_SCAN_BOUNDS, ROI_CANVAS_ORIGIN,
    iter_diffraction, validate_ws2_input,
)
from .preprocessing import preprocess
from .assembly import Accumulator

CHECKPOINT_SHA256='9150a6425ea1a9a80ba3d007ca02ef4bb83d8653d14df2ca2b07ce901e8ac63f'


def validate_checkpoint(path,expected_sha256=CHECKPOINT_SHA256):
    p=Path(path)
    if not p.is_file():raise FileNotFoundError(f'Frozen checkpoint missing: {p}. Inference never starts training.')
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    if expected_sha256 and digest!=expected_sha256:
        raise ValueError('Checkpoint hash differs from the archived experimental transfer model')
    return digest


def write_metadata(path,info):
    def scalar(value):
        if isinstance(value,np.generic):return value.item()
        raise TypeError(f'Unsupported metadata value {type(value).__name__}')
    text=json.dumps(info,indent=2,default=scalar)
    Path(path).write_text(text)
    return json.loads(text)


def run_inference(data,checkpoint,output,batch_size=32,limit=None,threads=6):
    digest=validate_checkpoint(checkpoint)
    out=Path(output)
    if out.suffix.lower()!='.npz':raise ValueError('Output filename must end in .npz')
    shape=validate_ws2_input(data)
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], 'GPU')
    except RuntimeError:
        if tf.config.get_visible_devices('GPU'):
            raise RuntimeError('CPU reproduction must start before GPU initialization; use the CLI in a fresh process')
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass  # An already initialized CPU runtime keeps its recorded settings.
    from .model import build_model
    model=build_model(compile_for_training=False)
    model.load_weights(checkpoint)
    @tf.function(reduce_retracing=True)
    def predict(x):return model([x[...,:1],x[...,1:]],training=False)
    accumulator=Accumulator(shape)
    start_time=time.monotonic();last_print=-1
    for start,frames in iter_diffraction(data,batch_size=batch_size,limit=limit):
        x=preprocess(frames,batch_size=batch_size)
        accumulator.add(predict(tf.convert_to_tensor(x)).numpy(),start)
        progress=accumulator.frames_added
        if progress//4096!=last_print:
            print(f'inference {progress}/{np.prod(shape)}; {time.monotonic()-start_time:.1f} s',flush=True)
            last_print=progress//4096
    image=accumulator.finish(1.5)
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,ai=image)
    parent_input = shape == PARENT_SCAN_SHAPE
    input_complete = accumulator.frames_added == int(np.prod(shape))
    parent_complete = parent_input and input_complete
    bounds = (0, shape[0], 0, shape[1]) if parent_input else ROI_SCAN_BOUNDS
    origin = (0, 0) if parent_input else ROI_CANVAS_ORIGIN
    info=dict(checkpoint_sha256=digest,scan_shape=list(shape),frames_processed=accumulator.frames_added,
              input_scan_completed=input_complete, parent_full_scan_completed=parent_complete,
              full_scan_completed=parent_complete, parent_scan_shape=list(PARENT_SCAN_SHAPE),
              scan_bounds_rc=list(bounds), canvas_origin_yx=list(origin), batch_size=batch_size,
              output_shape=list(image.shape),elapsed_seconds=time.monotonic()-start_time,
              backend='TensorFlow CPU',requested_threads=threads,threads=tf.config.threading.get_intra_op_parallelism_threads(),reference_used_by_network=False,
              complex_test_probe_used_by_network=False,weight_updates=False,
              assembly=dict(stride=4,patch_size=16,patch_mean_removal=True,coverage_division=False,gaussian_sigma_canvas_pixels=1.5))
    return write_metadata(out.with_suffix('.json'),info)
