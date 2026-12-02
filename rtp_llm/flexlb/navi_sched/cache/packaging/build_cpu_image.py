"""Build a CPU cache overlay from a tested wheel and relocatable CPython."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
import zipfile


def run(command):
    return subprocess.check_output(command, text=True).strip()


def add_bytes(archive, name, data, mode=0o644):
    entry = tarfile.TarInfo(name)
    entry.size, entry.mode = len(data), mode
    archive.addfile(entry, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--python-home', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[\w./-]+@sha256:[0-9a-f]{64}', args.base):
        parser.error('base must be pinned by digest')
    if not re.fullmatch(r'[0-9a-f]{40}', args.source_commit):
        parser.error('source commit must be a full SHA')
    if not args.wheel.name.endswith('-cp312-cp312-linux_x86_64.whl'):
        parser.error('expected tested CPython 3.12 amd64 wheel')
    config = json.loads(run(['crane', 'config', '--platform=linux/amd64', args.base]))
    if config['architecture'] != 'amd64':
        parser.error('base architecture must be amd64')
    manifest = json.loads(run(['crane', 'manifest', '--platform=linux/amd64', args.base]))
    if any('dadi.image.layer.v1.digest' in layer.get('annotations', {}) for layer in manifest['layers']):
        parser.error('use the original OCI base; convert to DADI only after adding the overlay')
    provenance = {'source_commit': args.source_commit, 'source_branch': 'flexlb_adapt',
                  'base': args.base, 'wheel': args.wheel.name,
                  'wheel_sha256': hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
                  'python_version': run([str(args.python_home/'bin/python3.12'), '--version']),
                  'requires_dadi_conversion': any('dadi.image.layer.v1.digest' in layer.get('annotations', {})
                                                  for layer in manifest['layers'])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='navi-cache-image-', dir=args.output.parent) as temporary:
        layer = Path(temporary)/'cache.tar'
        with tarfile.open(layer, 'w') as archive:
            archive.add(args.python_home, arcname='opt/navi-cache-python',
                        filter=lambda entry: None if '__pycache__' in PurePosixPath(entry.name).parts else entry)
            with zipfile.ZipFile(args.wheel) as wheel:
                for entry in wheel.infolist():
                    path = PurePosixPath(entry.filename)
                    if path.is_absolute() or '..' in path.parts:
                        raise ValueError('invalid wheel path')
                    if not entry.is_dir():
                        add_bytes(archive, 'opt/navi-cache-python/lib/python3.12/site-packages/'+entry.filename,
                                  wheel.read(entry), (entry.external_attr >> 16) & 0o777 or 0o644)
            add_bytes(archive, 'opt/navi-cache/whale_start.sh',
                      Path(__file__).with_name('whale_start.sh').read_bytes(), 0o755)
            add_bytes(archive, 'opt/navi-cache/build-info.json', json.dumps(provenance).encode())
        # Verify relocation and the native import before publishing the layer.
        stage = Path(temporary)/'stage'
        with tarfile.open(layer) as archive:
            archive.extractall(stage, filter='data')
        python = stage/'opt/navi-cache-python/bin/python3.12'
        run([str(python), '-I', '-c',
             'from navi_sched.cache import NaviSchedCacheKey; k=NaviSchedCacheKey(); '
             'k.tenant_id="probe"; k.namespace_name="image"; k.key="import"; assert len(k.hash()) == 64'])
        if args.dry_run:
            provenance.update(relocated_native_import_verified=True, published=False)
            args.output.write_text(json.dumps(provenance, indent=2))
            print(json.dumps(provenance), flush=True)
            return
        run(['crane', 'mutate', '--platform=linux/amd64', args.base, '--append', str(layer),
             '--tag', args.tag, '--env', 'NAVI_SCHED_CACHE_SOURCE_COMMIT='+args.source_commit,
             '--label', 'com.alibaba.navi-sched.cache.source.commit='+args.source_commit])
    image = args.tag.split(':')[0]+'@'+run(['crane', 'digest', args.tag])
    published = json.loads(run(['crane', 'manifest', image]))
    if published['layers'][:-1] != manifest['layers']:
        raise RuntimeError('base layer provenance mismatch')
    provenance.update(image=image, tag=args.tag, relocated_native_import_verified=True)
    args.output.write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance), flush=True)


if __name__ == '__main__':
    main()
