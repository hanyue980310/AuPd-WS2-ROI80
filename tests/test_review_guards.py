import json,tempfile,unittest
from pathlib import Path
import h5py
import numpy as np
from pspi.data import validate_ws2_input
from pspi.evaluation import evaluate
ROOT=Path(__file__).resolve().parents[1]

class ReviewGuardTests(unittest.TestCase):
    def test_non_protocol_detector_or_precision_is_rejected(self):
        for shape,dtype in [((100,32,32),'f8'),((90000,63,63),'f4')]:
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'bad.h5'
                with h5py.File(p,'w') as f:f.create_dataset('data_k',shape=shape,dtype=dtype)
                with self.assertRaises(ValueError):validate_ws2_input(p)

    def test_release_input_has_exact_pinned_scan_contract(self):
        self.assertEqual(validate_ws2_input(ROOT/'data/ws2_hole_roi80.h5'),(80,80))

    def test_wrong_acquisition_reference_cannot_report_success(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'prediction.npz'
            wrong_reference=Path(td)/'wrong_reference.npz'
            with np.load(ROOT/'expected/ws2_hole_outputs.npz') as z:
                np.savez(p,ai=z['AI'])
                np.savez(wrong_reference,phase_eval=np.zeros_like(z['ePIE']))
            with self.assertRaisesRegex(ValueError,'reference'):
                evaluate(p,wrong_reference,ROOT/'expected/ws2_hole_outputs.npz',ROOT/'configs/ws2_hole_evaluation.json')

if __name__=='__main__':unittest.main()
