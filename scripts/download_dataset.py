"""Resume the public TREnSET archive with bounded parallel HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/TREnSET_Simulations.zip'
URL = 'https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/79a89b95-d086-4ed4-a259-f353313c9dd2'
SIZE = 2383896153
SHA = 'cf453b7495f9239facc2a36a91e7f9799ce0af7da692a20bcdaae738457499d0'
CHUNK = 8 * 1024 * 1024
parts = ROOT / 'data/download_parts'
parts.mkdir(exist_ok=True)
prefix = DEST.stat().st_size if DEST.exists() else 0

def fetch(start):
    end = min(start + CHUNK, SIZE) - 1
    target = parts / f'{start:012d}.part'
    if not target.exists() or target.stat().st_size != end-start+1:
        subprocess.run(['curl', '--silent', '--show-error', '--fail', '--max-time', '180',
                        '--retry', '2', '--range', f'{start}-{end}', URL, '-o', str(target)], check=True)
    if target.stat().st_size != end-start+1:
        raise ValueError(f'Incorrect range size: {start}')
    return start, target

if prefix < SIZE:
    starts = list(range(prefix, SIZE, CHUNK))
    t0 = time.monotonic()
    done = prefix
    with ThreadPoolExecutor(max_workers=20) as pool:
        for i, task in enumerate(as_completed([pool.submit(fetch, s) for s in starts]), 1):
            start, target = task.result()
            done += target.stat().st_size
            if i % 8 == 0 or i == len(starts):
                print(f'{done / SIZE:.1%}; {(done-prefix)/1e6:.0f} MB fetched; elapsed {time.monotonic()-t0:.0f}s', flush=True)
    with DEST.open('ab') as output:
        for start in starts:
            with (parts / f'{start:012d}.part').open('rb') as source:
                while block := source.read(1024*1024):
                    output.write(block)
assert DEST.stat().st_size == SIZE
h = hashlib.sha256()
with DEST.open('rb') as source:
    while block := source.read(8*1024*1024):
        h.update(block)
assert h.hexdigest() == SHA, 'Archive SHA-256 mismatch'
print('SHA-256 verified:', h.hexdigest(), flush=True)
