"""Verify and extract the published ReBench400 records using only the standard library."""
import argparse
import gzip
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parents[1]
SENSITIVE = re.compile(rb'(?:https?://[^\s/<>"\x27:@]+:[^\s/<>"\x27@]+@|\bsk-[A-Za-z0-9_-]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b)')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_target(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe archive member: {name}')
    target = root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f'Archive member escapes output: {name}')
    return target


def save(root, name, data):
    target = safe_target(root, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def local_metadata(output, inventory, member_hashes):
    """Keep archived bytes intact and adapt extracted report metadata to this machine."""
    run = output / 'run'
    marker = '/' + inventory['run_id'] + '/'

    def normalize(value):
        if isinstance(value, str) and marker in value:
            return str(run / value.split(marker, 1)[1])
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value

    for name, is_jsonl in [('terminal_exceptions.json', False), ('interrupted_samples.jsonl', True)]:
        path = run / name
        original = path.read_bytes()
        path.with_suffix(path.suffix + '.original').write_bytes(original)
        rows = [json.loads(line) for line in original.splitlines() if line] if is_jsonl else json.loads(original)
        rows = normalize(rows)
        for row in rows:
            folder = Path(row.get('archive') or row['records_dir'])
            prefix = 'run/' + str(folder.relative_to(run)) + '/'
            for relative in row['file_sha256']:
                if prefix + relative in member_hashes:
                    row['file_sha256'][relative] = member_hashes[prefix + relative]
        text = ''.join(json.dumps(row) + '\n' for row in rows) if is_jsonl else json.dumps(rows, indent=2) + '\n'
        path.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--case', help='Extract or verify one case plus shared metadata/exports')
    parser.add_argument('--output', type=Path, default=BASE / 'extracted')
    args = parser.parse_args()
    output = args.output.resolve()
    with gzip.open(BASE / 'inventory.json.gz', 'rt') as stream:
        inventory = json.load(stream)
    cases = {Path(row['path']).name.split('.tar.', 1)[0] for row in inventory['archives'] if row['path'].startswith('raw/cases/')}
    if args.case and args.case not in cases:
        parser.error('Case is not in the frozen 400-case cohort')
    files = archives = 0
    member_hashes = {}
    for row in inventory['archives']:
        if args.case and row['path'].startswith('raw/cases/') and Path(row['path']).name.split('.tar.', 1)[0] != args.case:
            continue
        path = BASE / row['path']
        data = path.read_bytes()
        if len(data) != row['bytes'] or digest(data) != row['sha256']:
            raise ValueError(f'Archive checksum differs: {path}')
        archives += 1
        if 'members' in row:
            expected = {member['path']: member for member in row['members']}
            seen = set()
            with tarfile.open(path, 'r:*') as tar:
                for member in tar:
                    if not member.isfile() or member.name in seen or member.name not in expected:
                        raise ValueError(f'Unexpected or non-regular archive member: {member.name}')
                    safe_target(output, member.name)
                    payload = tar.extractfile(member).read()
                    record = expected[member.name]
                    if len(payload) != record['bytes'] or digest(payload) != record['sha256'] or SENSITIVE.search(payload):
                        raise ValueError(f'Invalid or sensitive archive member: {member.name}')
                    member_hashes[member.name] = record['sha256']
                    seen.add(member.name)
                    files += 1
                    if not args.verify_only:
                        save(output, member.name, payload)
            if seen != set(expected):
                raise ValueError(f'Missing members in {path}')
        else:
            payload = gzip.decompress(data)
            if digest(payload) != row['decompressed_sha256'] or SENSITIVE.search(payload):
                raise ValueError(f'Invalid or sensitive JSONL: {path}')
            records = [json.loads(line) for line in payload.splitlines() if line.strip()]
            if len(records) != row['rows']:
                raise ValueError(f'Wrong JSONL row count: {path}')
            files += 1
            if not args.verify_only:
                save(output, row['decompressed_path'], payload)
    if not args.verify_only:
        local_metadata(output, inventory, member_hashes)
    print(json.dumps({'archives_verified': archives, 'files_verified': files, 'case_filter': args.case,
                      'sensitive_patterns_remaining': 0, 'output': None if args.verify_only else str(output)}))


if __name__ == '__main__':
    main()
