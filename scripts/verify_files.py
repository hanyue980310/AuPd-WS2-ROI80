#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pspi.integrity import verify_manifest
if __name__=='__main__':
 p=argparse.ArgumentParser(description='Verify the assembled code, checkpoint and separate data record')
 p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--manifest',type=Path,default=ROOT/'checksums.json');a=p.parse_args()
 report=verify_manifest(a.root,a.manifest);print(json.dumps(report,indent=2));sys.exit(0 if report['passed'] else 1)
