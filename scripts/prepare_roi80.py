#!/usr/bin/env python3
"""Extract the fixed ROI from the optional full WS2 input, without reference data."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pspi.roi_export import export_roi80
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',required=True,type=Path,help='full 300x300 ws2_hole.h5 from the full-scan extension')
 p.add_argument('--output',type=Path,default=ROOT/'data/ws2_hole_roi80.h5')
 a=p.parse_args();print(json.dumps(export_roi80(a.source,a.output),indent=2))
