"""Streaming file fingerprints for the separate code and data records."""
import hashlib,json
from pathlib import Path


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def verify_manifest(root,manifest):
    root=Path(root).resolve();items=json.loads(Path(manifest).read_text())['files'];issues=[];checked=0;total=0
    for item in items:
        p=(root/item['path']).resolve()
        if not p.is_relative_to(root):issues.append(dict(path=item['path'],reason='outside package root'));continue
        if not p.is_file():issues.append(dict(path=item['path'],reason='missing'));continue
        if p.stat().st_size!=item['bytes']:issues.append(dict(path=item['path'],reason='size mismatch'));continue
        if file_sha256(p)!=item['sha256']:issues.append(dict(path=item['path'],reason='sha256 mismatch'));continue
        checked+=1;total+=p.stat().st_size
    return dict(passed=not issues,files_checked=checked,bytes_checked=total,issues=issues)
