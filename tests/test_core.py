import ast
import tempfile
import unittest
from pathlib import Path
import numpy as np
import h5py
from pspi.preprocessing import preprocess
from pspi.assembly import assemble
from pspi.data import read_selected, iter_diffraction
from pspi.inference import validate_checkpoint


class CoreTests(unittest.TestCase):
    def test_preprocessing_uses_full_detector_threshold_and_archived_formula(self):
        rng = np.random.RandomState(7)
        a = rng.randint(0, 30, (3, 63, 63)).astype(np.float64)
        a[:, :10, :] = 1000
        threshold = np.percentile(a, 93, axis=(1, 2), keepdims=True)
        mask = (a >= threshold).astype(np.float32)
        expected=[]
        for image in [a*mask, a*(1-mask)]:
            crop=image[:,15:47,15:47]
            sd=crop.std(axis=(1,2),keepdims=True);sd[sd<1e-8]=1
            expected.append((crop-crop.mean(axis=(1,2),keepdims=True))/sd)
        result=preprocess(a)
        np.testing.assert_array_equal(result,np.stack(expected,axis=-1).astype(np.float32))
        self.assertEqual(result.shape,(3,32,32,2))

    def test_assembly_matches_archived_axis_mean_and_overlap(self):
        patches=np.array([[[1.,2.],[4.,8.]],[[2.,9.],[5.,7.]]],dtype=np.float32)
        actual=assemble(patches,scan_shape=(1,2),stride=1,sigma=0)
        expected=np.zeros((2,3),np.float32)
        expected[:,0:2]+=(patches[0]-patches[0].mean()).T
        expected[:,1:3]+=(patches[1]-patches[1].mean()).T
        np.testing.assert_array_equal(actual,expected)

    def test_selected_hdf5_read_keeps_requested_original_order(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.h5';original=np.arange(7*9).reshape(7,3,3)
            with h5py.File(p,'w') as f:f['data_k']=original
            with h5py.File(p,'r') as f:actual=read_selected(f['data_k'],np.array([5,1,3]))
            np.testing.assert_array_equal(actual,original[[5,1,3]])

    def test_reader_reads_only_diffraction_even_if_reference_fields_present(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.h5'
            with h5py.File(p,'w') as f:
                f['data_k']=np.ones((3,63,63));f['probe']=np.zeros((2,63,63));f['Object']=np.zeros((10,10))
            batches=list(iter_diffraction(p,batch_size=2))
            self.assertEqual([len(x[1]) for x in batches],[2,1])
            self.assertEqual(batches[0][0],0)
            np.testing.assert_array_equal(batches[0][1],np.ones((2,63,63)))

    def test_missing_checkpoint_is_an_error_and_does_not_train(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'missing.weights.h5'
            with self.assertRaises(FileNotFoundError):validate_checkpoint(p)
            self.assertEqual(list(Path(td).iterdir()),[])


if __name__=='__main__':unittest.main()
