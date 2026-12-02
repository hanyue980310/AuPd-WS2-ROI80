import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pspi.inference import write_metadata

class ReportingTests(unittest.TestCase):
    def test_numpy_completion_flag_and_count_keep_json_types(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.json'
            result=write_metadata(p,{'full_scan_completed':np.bool_(True),'frames_processed':np.int64(90000),'elapsed_seconds':np.float64(1.25)})
            stored=json.loads(p.read_text())
            self.assertIs(stored['full_scan_completed'],True)
            self.assertEqual(stored['frames_processed'],90000)
            self.assertEqual(result,stored)

if __name__=='__main__':unittest.main()
