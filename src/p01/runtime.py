"""Portable paths and read-only input verification."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
WORK=Path(os.environ.get('P01_WORK',str(ROOT/'work'))).resolve()
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp():return datetime.now(ZoneInfo('Europe/Helsinki')).isoformat()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n');tmp.replace(path)
def verify_inputs():
    for line in (ROOT/'data/SHA256SUMS').read_text().splitlines():
        digest,relative=line.split('  ',1)
        p=ROOT/relative
        if not p.is_file() or sha(p)!=digest:raise ValueError('Input hash mismatch: '+relative)

