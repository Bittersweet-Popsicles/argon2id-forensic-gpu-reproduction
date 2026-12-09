"""Prepare the pinned Hashcat release and compile native CUDA variants."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from full_suite import verify_sources

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arch',help='Default: detected CUDA compute capability')
    p.add_argument('--hashcat-only',action='store_true')
    args=p.parse_args()
    verify_sources()
    archive=ROOT/'vendor/hashcat-7.1.2.7z'
    expected='80db0316387794ce9d14ed376da75b8a7742972485b45db790f5f8260307ff98'
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected: raise RuntimeError('Hashcat archive checksum mismatch')
    destination=ROOT/'vendor/hashcat-7.1.2'
    if not destination.exists(): subprocess.run(['tar','-xf',str(archive),'-C',str(ROOT/'vendor')],check=True)
    exe=destination/'hashcat.exe'
    release=subprocess.run([str(exe),'--version'],capture_output=True,text=True,check=True)
    if release.stdout.strip()!='v7.1.2': raise RuntimeError('Wrong Hashcat version')
    print('Pinned Hashcat 7.1.2 ready')
    if not args.hashcat_only:
        import cupy as cp
        arch=args.arch or cp.cuda.Device(0).compute_capability
        subprocess.run([sys.executable,str(ROOT/'build_native.py'),'--arch',arch],check=True)

if __name__=='__main__': main()
