import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from pspi.assembly import assemble
from pspi.data import validate_ws2_input
from pspi.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
ROI_CONFIG = ROOT / 'configs/ws2_roi80.json'
EVAL_CONFIG = ROOT / 'configs/ws2_hole_evaluation.json'


class ROI80Tests(unittest.TestCase):
    def test_pinned_input_and_corrupted_scan_metadata(self):
        source = ROOT / 'data/ws2_hole_roi80.h5'
        self.assertEqual(validate_ws2_input(source), (80, 80))
        with tempfile.TemporaryDirectory() as td, h5py.File(source) as original:
            path = Path(td) / 'input.h5'
            with h5py.File(path, 'w') as f:
                f.create_dataset('data_k', shape=(6400, 63, 63), dtype='f8')
                f.attrs.update(original.attrs)
                for name in ('scan_indices', 'coor', 'scan_rc', 'scan_rc_local'):
                    f[name] = original[name][:]
            for name, index in [('scan_indices', 0), ('coor', (0, 0)),
                                ('scan_rc', (0, 0)), ('scan_rc_local', (0, 0))]:
                with self.subTest(name=name):
                    with h5py.File(path, 'r+') as f:
                        before = f[name][index]
                        f[name][index] = before + 1
                    with self.assertRaises(ValueError):
                        validate_ws2_input(path)
                    with h5py.File(path, 'r+') as f:
                        f[name][index] = before
            with h5py.File(path, 'r+') as f:
                f.attrs['scan_col_start'] = 219
            with self.assertRaises(ValueError):
                validate_ws2_input(path)

    def test_evaluates_only_context_complete_interior_and_fixed_parent_roi(self):
        patches = np.random.default_rng(42).standard_normal((300, 300, 16, 16), dtype=np.float32)
        full = assemble(patches.reshape(-1, 16, 16), (300, 300))
        roi = assemble(patches[:80, 220:].reshape(-1, 16, 16), (80, 80))
        np.testing.assert_array_equal(roi[:314, 18:], full[:314, 898:])
        self.assertFalse(np.array_equal(roi, full[:332, 880:]))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            prediction, reference, expected = (td / f'{name}.npz' for name in ('prediction', 'reference', 'expected'))
            np.savez(prediction, ai=roi)
            np.savez(expected, AI=full, ePIE=full)
            np.savez(reference, phase_eval=full)
            metadata = dict(input_scan_completed=True, parent_full_scan_completed=False,
                            frames_processed=6400, scan_bounds_rc=[0,80,220,300], canvas_origin_yx=[0,880])
            prediction.with_suffix('.json').write_text(json.dumps(metadata))
            result = evaluate(prediction, reference, expected, EVAL_CONFIG, ROI_CONFIG)
            self.assertTrue(result['replay']['bitwise_equal'])
            np.savez(prediction, ai=full)
            with self.assertRaisesRegex(ValueError, 'parent scan'):
                evaluate(prediction, reference, expected, EVAL_CONFIG)
            prediction.with_suffix('.json').unlink()
            full_result = evaluate(prediction, reference, expected, EVAL_CONFIG)
            self.assertEqual(result['reference_agreement'], full_result['reference_agreement'])

    def test_rejects_partial_even_if_output_matches_archive(self):
        with tempfile.TemporaryDirectory() as td:
            prediction = Path(td) / 'prediction.npz'
            expected = ROOT / 'expected/ws2_hole_outputs.npz'
            with np.load(expected) as gold:
                np.savez(prediction, ai=gold['AI'][:332, 880:])
            prediction.with_suffix('.json').write_text(json.dumps(dict(input_scan_completed=False)))
            with self.assertRaisesRegex(ValueError, 'partial'):
                evaluate(prediction, ROOT / 'references/ws2_reference.npz', expected, EVAL_CONFIG)
