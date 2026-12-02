"""Fixed archived display ROI and reference-agreement checks; no registration fitting."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from skimage.metrics import structural_similarity
from skimage.transform import resize
from .data import PARENT_SCAN_SHAPE, ROI_SCAN_SHAPE, ROI_SCAN_BOUNDS, ROI_CANVAS_ORIGIN


ROI_GEOMETRY = dict(
    scan_shape=list(ROI_SCAN_SHAPE),
    parent_scan_shape=list(PARENT_SCAN_SHAPE),
    scan_bounds_rc=list(ROI_SCAN_BOUNDS),
    canvas_origin_yx=list(ROI_CANVAS_ORIGIN),
    canvas_shape=[332, 332],
    valid_bbox_yx=[0, 314, 18, 332],
    parent_canvas_shape=[1212, 1212],
    stride=4,
    patch_size=16,
    gaussian_sigma=1.5,
    gaussian_truncate=4.0,
)


def normalize(a):return (a-a.min())/max(float(np.ptp(a)),1e-12)


def fixed_crop(image,method,config):
    size=config['display_grid_size']
    a=np.asarray(image)
    if a.shape!=(size,size):
        a=resize(a,(size,size),order=1,mode='reflect',anti_aliasing=True,preserve_range=True)
    x,y,n=config['roi_xy_width']
    if method=='ePIE':return a[y:y+n,x:x+n]
    t=config['transforms'][method];yy,xx=np.mgrid[y:y+n,x:x+n].astype(float)
    return t['polarity']*map_coordinates(a,[yy-t['dy'],xx-t['dx']],order=1,mode='reflect')


def _roi_comparison(actual, gold, config, roi_config, metadata):
    for name, value in ROI_GEOMETRY.items():
        if roi_config.get(name) != value:
            raise ValueError(f'ROI geometry differs from the pinned value for {name}')
    if actual.shape != tuple(roi_config['canvas_shape']) or gold.shape != tuple(roi_config['parent_canvas_shape']):
        raise ValueError('Prediction or archived parent canvas does not match the pinned ROI geometry')
    if metadata is None or metadata.get('input_scan_completed') is not True:
        raise ValueError('ROI prediction requires completed inference metadata')
    if (metadata.get('frames_processed') != int(np.prod(ROI_SCAN_SHAPE))
            or metadata.get('parent_full_scan_completed') is not False
            or metadata.get('scan_bounds_rc') != roi_config['scan_bounds_rc']
            or metadata.get('canvas_origin_yx') != roi_config['canvas_origin_yx']):
        raise ValueError('ROI completion metadata differs from the pinned scan geometry')
    if (config['display_grid_size'],) * 2 != gold.shape:
        raise ValueError('ROI evaluation requires the archived native parent display grid')

    oy, ox = roi_config['canvas_origin_yx']
    y0, y1, x0, x1 = roi_config['valid_bbox_yx']
    x, y, width = config['roi_xy_width']
    transform = config['transforms']['AI']
    yy, xx = np.mgrid[y:y+width, x:x+width].astype(float)
    yy -= transform['dy'] + oy
    xx -= transform['dx'] + ox
    if not (
        yy.size and np.isfinite(yy).all() and np.isfinite(xx).all()
        and yy.min() >= y0 and yy.max() <= y1 - 1
        and xx.min() >= x0 and xx.max() <= x1 - 1
    ):
        raise ValueError('Archived display ROI extends outside the context-complete prediction')
    pred = transform['polarity'] * map_coordinates(actual, [yy, xx], order=1, mode='reflect')
    return actual[y0:y1, x0:x1], gold[oy+y0:oy+y1, ox+x0:ox+x1], pred


def evaluate(prediction,reference,expected,config_path,roi_config_path=None):
    metadata_path = Path(prediction).with_suffix('.json')
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else None
    if metadata is not None:
        complete = metadata.get('input_scan_completed', metadata.get('full_scan_completed'))
        if complete is not True:
            raise ValueError('Cannot evaluate a partial inference scan')
    config=json.loads(Path(config_path).read_text())
    with np.load(prediction) as p:actual=p['ai']
    with np.load(expected) as p:
        gold=p['AI'];expected_reference=p['ePIE']
    if actual.shape == gold.shape:
        if metadata is not None and metadata.get('parent_full_scan_completed') is False:
            raise ValueError('Full-field evaluation requires a completed parent scan')
        roi_config = None
        pred = fixed_crop(actual, 'AI', config)
    else:
        if roi_config_path is None:
            roi_config_path = Path(config_path).with_name('ws2_roi80.json')
        roi_config = json.loads(Path(roi_config_path).read_text())
        actual, gold, pred = _roi_comparison(actual, gold, config, roi_config, metadata)
    diff=actual.astype(np.float64)-gold.astype(np.float64)
    replay=dict(bitwise_equal=bool(actual.dtype==gold.dtype and actual.tobytes(order='C')==gold.tobytes(order='C')),max_abs_difference=float(np.max(np.abs(diff))),
                root_mean_square_difference=float(np.sqrt(np.mean(diff**2))),
                atol=config['replay_atol'],rtol=config['replay_rtol'],
                within_tolerance=bool(np.allclose(actual,gold,atol=config['replay_atol'],rtol=config['replay_rtol'])))
    if roi_config is not None:
        replay.update(comparison_scope='context-complete interior only',
                      valid_bbox_yx=roi_config['valid_bbox_yx'],
                      canvas_origin_yx=roi_config['canvas_origin_yx'])
    with np.load(reference) as r:epie=r['phase_eval']
    if epie.shape!=expected_reference.shape or not np.array_equal(epie,expected_reference):
        raise ValueError('Evaluation reference does not match the archived WS2 hole reference')
    ref=fixed_crop(epie,'ePIE',config)
    x,y=normalize(ref),normalize(pred)
    return dict(replay=replay,reference_agreement=dict(SSIM=float(structural_similarity(x,y,data_range=1)),
                Pearson=float(np.corrcoef(x.ravel(),y.ravel())[0,1])),
                evaluation_scope='Fixed archived display ROI; independently normalized copies for descriptive ePIE agreement, not independent GT or radian accuracy',
                registration_refitted=False,roi_xy_width=config['roi_xy_width'],AI_transform=config['transforms']['AI'])
