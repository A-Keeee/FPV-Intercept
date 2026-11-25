#!/usr/bin/env python3
"""Build the pinned developer-only generator. Runtime uses checked-in code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
COMMIT='b8e586639fc714bf3263152637da3b0efce23a32'
URL=f'https://codeload.github.com/acado/acado/tar.gz/{COMMIT}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=2)
    args=parser.parse_args()
    if args.jobs<1:parser.error('--jobs must be positive')
    cache=ROOT/'.cache';cache.mkdir(exist_ok=True)
    source=cache/f'acado-{COMMIT}'
    if not (source/'CMakeLists.txt').exists():
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            archive=Path(temporary)/'acado.tar.gz'
            urllib.request.urlretrieve(URL,archive)
            digest=hashlib.sha256(archive.read_bytes()).hexdigest()
            with tarfile.open(archive) as package:
                for entry in package.getmembers():
                    path=Path(temporary)/entry.name
                    if not path.resolve().is_relative_to(Path(temporary).resolve()):
                        raise ValueError('Unsafe archive path')
                    if entry.issym() or entry.islnk():
                        raise ValueError('Unexpected archive link')
                package.extractall(temporary)
            (Path(temporary)/source.name).replace(source)
            (source/'download.json').write_text(json.dumps(dict(url=URL,commit=COMMIT,sha256=digest),indent=2)+'\n')
    build=cache/'acado-build'
    subprocess.run(['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
                    '-DACADO_BUILD_CGT_ONLY=ON','-DACADO_WITH_EXAMPLES=OFF','-DACADO_WITH_TESTING=OFF'],check=True)
    subprocess.run(['cmake','--build',str(build),'-j',str(args.jobs)],check=True)
    print('Developer generator:',build/'lib/libacado_toolkit_s.so')


if __name__=='__main__':main()
