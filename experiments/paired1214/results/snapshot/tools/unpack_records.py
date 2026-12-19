"""Verify and unpack the published experiment records; requires tar and zstd."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent.parent
    archives=json.loads((root/'archives.json').read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    for entry in archives:
        with tempfile.NamedTemporaryFile(suffix='.tar.zst') as merged:
            whole=hashlib.sha256()
            for part in entry['parts']:
                source=(root/part['path']).resolve()
                if not source.is_relative_to(root):raise ValueError('Archive path escapes publication')
                digest=hashlib.sha256();size=0
                with source.open('rb') as stream:
                    while chunk:=stream.read(1024*1024):
                        digest.update(chunk);whole.update(chunk);size+=len(chunk);merged.write(chunk)
                if size!=part['bytes'] or digest.hexdigest()!=part['sha256']:
                    raise ValueError('Archive checksum mismatch: '+part['path'])
            if whole.hexdigest()!=entry['archive_sha256']:raise ValueError('Combined archive mismatch')
            merged.flush()
            if not args.verify_only:
                subprocess.run(['tar','--use-compress-program=zstd -d','--no-same-owner','-xf',merged.name,'-C',str(args.output)],check=True)
        print(('Verified ' if args.verify_only else 'Unpacked ')+entry['name'],flush=True)
    if not args.verify_only:
        inventory=json.loads((root/'file_inventory.json').read_text())
        for entry in inventory:
            path=(args.output/entry['path']).resolve()
            if not path.is_relative_to(args.output.resolve()):raise ValueError('File path escapes output')
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            if path.stat().st_size!=entry['bytes'] or digest!=entry['sha256']:
                raise ValueError('Extracted file mismatch: '+entry['path'])
        print('Verified all extracted record files.',flush=True)

if __name__=='__main__':main()
