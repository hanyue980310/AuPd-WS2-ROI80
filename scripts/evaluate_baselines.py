#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pspi.baseline_evaluation import compare_maps
if __name__=='__main__':
 p=argparse.ArgumentParser(description='Compare all eight native analytical maps without registration or scaling')
 p.add_argument('--prediction',type=Path,action='append',required=True,help='Native maps.npz; may be repeated for separate fast/direct runs')
 p.add_argument('--expected',type=Path,default=ROOT/'expected/ws2_hole_outputs.npz')
 p.add_argument('--output',type=Path,default=ROOT/'results/baseline_comparison.json')
 a=p.parse_args();r=compare_maps(a.prediction,a.expected);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));sys.exit(0 if r['passed'] else 1)
