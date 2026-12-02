import tempfile,unittest
from pathlib import Path
import numpy as np
from pspi.baseline_evaluation import METHODS,compare_maps

class BaselineComparisonTests(unittest.TestCase):
    def test_constant_shift_is_not_silently_fit_away(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);gold={k:np.arange(9,dtype=float).reshape(3,3) for k in METHODS};actual={k:v.copy() for k,v in gold.items()}
            np.savez(p/'gold.npz',**gold);np.savez(p/'actual.npz',**actual)
            self.assertTrue(compare_maps([p/'actual.npz'],p/'gold.npz')['passed'])
            actual['SSB_CB']+=1;np.savez(p/'actual.npz',**actual)
            r=compare_maps([p/'actual.npz'],p/'gold.npz');self.assertFalse(r['passed']);self.assertEqual(r['native_maps']['SSB_CB']['max_abs'],1)

    def test_partial_methods_do_not_pass_as_complete_baseline_release(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);np.savez(p/'gold.npz',**{k:np.ones((3,3)) for k in METHODS});np.savez(p/'partial.npz',iCoM=np.ones((3,3)))
            self.assertFalse(compare_maps([p/'partial.npz'],p/'gold.npz')['passed'])

    def test_duplicate_method_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);np.savez(p/'x.npz',iCoM=np.ones((3,3)))
            with self.assertRaises(ValueError):compare_maps([p/'x.npz',p/'x.npz'],p/'x.npz')

if __name__=='__main__':unittest.main()
