import hashlib,json,tempfile,unittest
from pathlib import Path
from pspi.integrity import verify_manifest

class IntegrityTests(unittest.TestCase):
    def test_same_size_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'data').mkdir();p=root/'data/example.bin';p.write_bytes(b'abc')
            m=root/'checksums.json';m.write_text(json.dumps({'files':[{'path':'data/example.bin','bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}]}))
            self.assertTrue(verify_manifest(root,m)['passed'])
            p.write_bytes(b'xyz');r=verify_manifest(root,m)
            self.assertFalse(r['passed']);self.assertIn('sha256',r['issues'][0]['reason'])

    def test_missing_files_are_reported_instead_of_silently_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m=root/'checksums.json';m.write_text(json.dumps({'files':[{'path':'missing','bytes':1,'sha256':'0'*64}]}))
            r=verify_manifest(root,m);self.assertFalse(r['passed']);self.assertEqual(r['issues'][0]['reason'],'missing')

if __name__=='__main__':unittest.main()
