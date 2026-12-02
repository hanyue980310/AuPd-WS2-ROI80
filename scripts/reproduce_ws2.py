#!/usr/bin/env python3
"""Run the frozen experimental AuPd checkpoint on WS2, without training."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pspi.inference import run_inference


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/ws2_hole_roi80.h5')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/aupd_experimental.weights.h5')
    p.add_argument('--output',type=Path,default=ROOT/'results/ws2_roi80_prediction.npz')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--limit',type=int,help='Diagnostic partial scan only; never counts as full reproduction')
    a=p.parse_args()
    print(json.dumps(run_inference(a.data,a.checkpoint,a.output,a.batch_size,a.limit,a.threads),indent=2))


if __name__=='__main__':main()
