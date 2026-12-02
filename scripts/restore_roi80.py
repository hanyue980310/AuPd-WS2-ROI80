"""Restore the byte-identical HDF5 input from its three distribution parts."""
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

target = Path(__file__).resolve().parents[1] / "data" / "ws2_hole_roi80.h5"
expected = "914507258b9216e61d0821d56248e5bf081c1bd596a477ad967ea8e009428234"
if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise SystemExit("Existing HDF5 checksum differs. Move that file aside before restoring.")
else:
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with tmp.open("wb") as output:
            for number in range(1, 4):
                with target.with_suffix(f".h5.part{number}").open("rb") as part:
                    shutil.copyfileobj(part, output)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
            raise SystemExit("Input checksum mismatch. Check all three parts.")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
print("80 x 80 HDF5 input verified.")
