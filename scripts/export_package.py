"""Export only the reviewed package file list, never the surrounding workspace."""
from pathlib import Path
import argparse,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination',type=Path);a=p.parse_args()
    if a.destination.exists():raise SystemExit('Choose a new export directory')
    names=(ROOT/'PACKAGE_FILES.txt').read_text().splitlines();expected={}
    for line in (ROOT/'PACKAGE_SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);expected[n]=h
    for n in names:
        src=ROOT/n
        if Path(n).is_absolute() or '..' in Path(n).parts or src.is_symlink():raise ValueError(n)
        if n in expected and sha(src)!=expected[n]:raise ValueError('Package hash mismatch: '+n)
    a.destination.mkdir(parents=True)
    for n in names:
        src=ROOT/n;dst=a.destination/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    print(f'Exported {len(names)} reviewed files.')
if __name__=='__main__':main()
