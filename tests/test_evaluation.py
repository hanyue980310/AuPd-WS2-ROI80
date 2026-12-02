import json
from pathlib import Path
import unittest
import numpy as np
from pspi.evaluation import fixed_crop,normalize
from skimage.metrics import structural_similarity
ROOT=Path(__file__).resolve().parents[1]


class FixedEvaluationTests(unittest.TestCase):
    def test_archived_fields_produce_archived_crops_without_search(self):
        config=json.loads((ROOT/'configs/ws2_hole_evaluation.json').read_text())
        with np.load(ROOT/'expected/ws2_hole_outputs.npz') as a,np.load(ROOT/'expected/ws2_hole_aligned_crops.npz') as b:
            for name in a.files:
                if name in b:
                    np.testing.assert_array_equal(fixed_crop(a[name],name,config),b[name],err_msg=name)

    def test_fixed_roi_reproduces_original_recorded_AI_SSIM(self):
        config=json.loads((ROOT/'configs/ws2_hole_evaluation.json').read_text())
        with np.load(ROOT/'expected/ws2_hole_aligned_crops.npz') as a:
            value=structural_similarity(normalize(a['ePIE']),normalize(a['AI']),data_range=1)
        self.assertAlmostEqual(value,config['transforms']['AI']['archived_SSIM'],places=12)


if __name__=='__main__':unittest.main()
