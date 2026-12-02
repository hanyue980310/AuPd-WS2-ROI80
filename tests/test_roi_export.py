import tempfile,unittest
from pathlib import Path
import h5py,numpy as np

class ROIExportTests(unittest.TestCase):
    def test_exports_exact_parent_ids_and_unchanged_diffraction_and_coordinates(self):
        from pspi.roi_export import export_roi80
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'full.h5';dst=Path(td)/'roi.h5'
            with h5py.File(src,'w') as f:
                a=f.create_dataset('data_k',shape=(90000,63,63),dtype='f8',chunks=(80,63,63),compression='gzip')
                a[220:300]=np.arange(80)[:,None,None]
                f['coor']=np.arange(180000,dtype=np.float64).reshape(2,90000)
                f.attrs.update(scan_rows=300,scan_cols=300,source_basename='Copy of PHYS_CL=165_C2=70_300x300_stp0p5A_t0p001s_DF0-5_fulldata_ProbeCenter.mat',role='frozen-model-test-input')
            r=export_roi80(src,dst)
            self.assertEqual(r['frames'],6400)
            ids=(np.arange(80)[:,None]*300+np.arange(220,300)).reshape(-1)
            with h5py.File(src) as f,h5py.File(dst) as g:
                np.testing.assert_array_equal(g['scan_indices'][:],ids)
                np.testing.assert_array_equal(g['data_k'][:80],f['data_k'][220:300])
                np.testing.assert_array_equal(g['coor'][:],f['coor'][:,ids])
                self.assertEqual(g['data_k'].dtype,np.dtype('f8'))
                self.assertEqual(g['data_k'].shape,(6400,63,63))
                self.assertNotIn('probe',g);self.assertNotIn('Object',g)
            with self.assertRaises(FileExistsError):export_roi80(src,dst)

    def test_rejects_another_acquisition_before_writing(self):
        from pspi.roi_export import export_roi80
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'bad.h5';dst=Path(td)/'roi.h5'
            with h5py.File(src,'w') as f:f.create_dataset('data_k',shape=(6400,63,63),dtype='f8')
            with self.assertRaises(ValueError):export_roi80(src,dst)
            self.assertFalse(dst.exists())

class ROIExportRecoveryTests(unittest.TestCase):
    def test_new_partial_file_is_removed_after_write_failure(self):
        from pspi.roi_export import export_roi80
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'full.h5';dst=Path(td)/'roi.h5'
            with h5py.File(src,'w') as f:
                f.create_dataset('data_k',shape=(90000,63,63),dtype='f8')
                f['coor']=np.zeros((2,90000))
                f.attrs.update(scan_rows=300,scan_cols=300,source_basename='Copy of PHYS_CL=165_C2=70_300x300_stp0p5A_t0p001s_DF0-5_fulldata_ProbeCenter.mat',role='frozen-model-test-input')
            with patch.object(h5py.Dataset,'__setitem__',side_effect=OSError('injected HDF5 write failure')):
                with self.assertRaises(OSError):export_roi80(src,dst)
            self.assertFalse(dst.exists())
            self.assertFalse(dst.with_suffix('.partial.h5').exists())

class ROIExportConcurrentPublicationTests(unittest.TestCase):
    def test_output_created_after_precheck_is_preserved(self):
        from pspi.roi_export import export_roi80
        from pspi.integrity import file_sha256
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'full.h5';dst=Path(td)/'roi.h5'
            with h5py.File(src,'w') as f:
                f.create_dataset('data_k',shape=(90000,63,63),dtype='f8')
                f['coor']=np.zeros((2,90000))
                f.attrs.update(scan_rows=300,scan_cols=300,source_basename='Copy of PHYS_CL=165_C2=70_300x300_stp0p5A_t0p001s_DF0-5_fulldata_ProbeCenter.mat',role='frozen-model-test-input')
            def publish_competing_output(path):
                if Path(path)==src:dst.write_bytes(b'concurrent completed output')
                return file_sha256(path)
            with patch('pspi.roi_export.file_sha256',side_effect=publish_competing_output):
                with self.assertRaises(FileExistsError):export_roi80(src,dst)
            self.assertEqual(dst.read_bytes(),b'concurrent completed output')
            self.assertEqual(list(Path(td).glob('*.partial.h5')),[])
