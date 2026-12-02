#!/usr/bin/env python3
"""Losslessly extract the minimal data record from the two supplied MAT files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import h5py
import numpy as np
from pspi.data import read_selected


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def complex_array(a):
    if np.iscomplexobj(a):return a
    return a['real']+1j*a['imag']


def reserve(path):
    if shutil.disk_usage(path).free < 1024**3:
        raise OSError('Less than 1 GiB free; extraction stopped before exhausting disk space')


def export_data(aupd_source,ws2_source,output,source_hashes=True):
    out=Path(output);(out/'data').mkdir(parents=True,exist_ok=True);(out/'references').mkdir(exist_ok=True)
    planned=[out/'data/aupd_training.h5',out/'data/ws2_hole.h5',out/'data/provenance.json',out/'references/aupd_reference.npz',out/'references/ws2_reference.npz']
    if any(p.exists() for p in planned):raise FileExistsError('Choose a fresh output directory; prepared data/reference files will not be overwritten')
    indices=np.random.RandomState(42).choice(160000,15000,replace=False)
    inventory=[];start_time=time.monotonic()
    for kind,path,n,side in [('aupd',Path(aupd_source),15000,400),('ws2',Path(ws2_source),90000,300)]:
        dest=out/'data'/('aupd_training.h5' if kind=='aupd' else 'ws2_hole.h5')
        if dest.exists():raise FileExistsError(f'Refusing to overwrite prepared data: {dest}')
        temporary=dest.with_suffix('.partial.h5');hashes={'data_k':hashlib.sha256()}
        if kind=='aupd':hashes['teacher_phase']=hashlib.sha256()
        try:
            with h5py.File(path,'r') as src,h5py.File(temporary,'w') as target:
                if src['data_k'].shape!=(side*side,63,63):raise ValueError('Source detector/scan shape differs from release protocol')
                target.attrs['source_basename']=path.name
                target.attrs['role']='training' if kind=='aupd' else 'frozen-model-test-input'
                target.attrs['scan_rows']=side;target.attrs['scan_cols']=side
                target.attrs['nominal_scan_step_angstrom']=0.5
                target.attrs['data_k_transform']='none: native archived values and float64 retained'
                target.attrs['source_coordinate_convention']='source coor values retained; not assumed to be angstrom'
                ds=target.create_dataset('data_k',shape=(n,63,63),dtype='f8',chunks=(32,63,63),compression='gzip',compression_opts=4,shuffle=True)
                if kind=='aupd':
                    phase=target.create_dataset('teacher_phase',shape=(n,63,63),dtype='f8',chunks=(32,63,63),compression='gzip',compression_opts=4,shuffle=True)
                    target['scan_indices']=indices
                    target['scan_rc']=np.stack(np.divmod(indices,side),axis=-1)
                    target['coor']=src['coor'][:][:,indices]
                    target.attrs['training_indices_provenance']='recipe-reconstructed, not a recovered historical index archive'
                    target.attrs['selection_recipe']='numpy.random.RandomState(42).choice(160000,15000,replace=False)'
                    target.attrs['teacher_phase_definition']='atan2(data_r.imag, data_r.real), before rotation and crop'
                else:
                    target['coor']=src['coor'][:]
                    target['scan_rc']=np.stack(np.divmod(np.arange(n),side),axis=-1)
                    target.attrs['network_input_contains_reference_or_probe']=False
                for start in range(0,n,128):
                    reserve(out);end=min(start+128,n)
                    if kind=='aupd':
                        ids=indices[start:end];a=read_selected(src['data_k'],ids);r=read_selected(src['data_r'],ids);ph=np.arctan2(r['imag'],r['real']);phase[start:end]=ph;hashes['teacher_phase'].update(np.ascontiguousarray(ph).tobytes())
                    else:a=src['data_k'][start:end]
                    ds[start:end]=a;hashes['data_k'].update(np.ascontiguousarray(a).tobytes())
                    if start%8192==0:print(f'export {kind} {end}/{n}; {time.monotonic()-start_time:.1f}s',flush=True)
                reference=complex_array(src['Object'][:]);probe=complex_array(src['probe'][:]);coor=src['coor'][:]
                np.savez_compressed(out/'references'/f'{kind}_reference.npz',Object=reference,probe=probe,coor=coor,phase_eval=np.arctan2(reference.imag,reference.real).T)
                target.flush()
            temporary.replace(dest)
        except BaseException:
            if temporary.exists():temporary.unlink()
            raise
        print(f'verifying {kind} extracted arrays',flush=True)
        with h5py.File(dest,'r') as f:
            for key,h in hashes.items():
                verify=hashlib.sha256()
                for i in range(0,n,128):verify.update(np.ascontiguousarray(f[key][i:i+128]).tobytes())
                if h.hexdigest()!=verify.hexdigest():raise RuntimeError(f'Roundtrip array checksum mismatch: {kind}/{key}')
        row=dict(dataset=kind,source_basename=path.name,source_bytes=path.stat().st_size,output=f'data/{dest.name}',output_bytes=dest.stat().st_size,output_sha256=sha256_file(dest),logical_array_sha256={k:v.hexdigest() for k,v in hashes.items()})
        if source_hashes:
            print(f'hashing source {kind}',flush=True);row['source_sha256']=sha256_file(path)
        inventory.append(row)
        (out/'data/provenance.json').write_text(json.dumps(dict(schema_version=1,datasets=inventory,indices_provenance='recipe-reconstructed',experimental_data_and_epie_references='provided by Prof. Chen and the collaborating experimental team; final licence/credit statement pending author confirmation'),indent=2))
    return inventory


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aupd-source',required=True,type=Path);p.add_argument('--ws2-source',required=True,type=Path);p.add_argument('--output',default=Path(__file__).resolve().parents[1],type=Path);p.add_argument('--skip-source-hashes',action='store_true')
    a=p.parse_args();print(json.dumps(export_data(a.aupd_source,a.ws2_source,a.output,not a.skip_source_hashes),indent=2))
