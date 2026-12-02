"""Add the cache plugin to an existing CPython 3.12 inference worker image."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import zipfile

from build_cpu_image import add_bytes, run


def environment_settings(settings):
    additions = {}
    for item in settings:
        name, separator, value = item.partition('=')
        sdk_path = name == 'VIPCLIENT_SET_SERVERLIST_PATH'
        if (not separator or not (sdk_path or re.fullmatch(r'NAVI_SCHED_CACHE_[A-Z0-9_]+', name))
                or any(part in name for part in ('TOKEN', 'SECRET', 'PASSWORD'))):
            raise ValueError('only nonsecret cache settings and the VIP SDK serverlist path are allowed')
        if sdk_path and not re.fullmatch(r'/vipserver/serverlist(?:-[A-Za-z0-9_-]+)?(?:\?nofix=1)?', value):
            raise ValueError('expected a VIP SDK serverlist path with an optional nofix=1 query')
        if name in additions:
            raise ValueError('each setting may appear only once')
        additions[name] = value
    return additions


def write_layer(layer, wheel_path, site_packages, provenance):
    destinations = []
    for value in site_packages:
        path = PurePosixPath(value)
        if (not path.is_absolute() or '..' in path.parts
                or path.parts[-3:] != ('lib', 'python3.12', 'site-packages')):
            raise ValueError('expected an absolute CPython 3.12 site-packages directory')
        destination = str(path).lstrip('/')
        if destination in destinations:
            raise ValueError('duplicate site-packages directory')
        destinations.append(destination)
    if not destinations:
        raise ValueError('at least one interpreter site-packages directory is required')
    with tarfile.open(layer, 'w') as archive, zipfile.ZipFile(wheel_path) as wheel:
        for entry in wheel.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('invalid wheel path')
            if not entry.is_dir():
                data = wheel.read(entry)
                for destination in destinations:
                    add_bytes(archive, destination + '/' + entry.filename, data,
                              (entry.external_attr >> 16) & 0o777 or 0o644)
        add_bytes(archive, 'opt/navi-cache/worker-build-info.json', json.dumps(provenance).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--python-site-packages', action='append', required=True,
                        help='site-packages of each CPython 3.12 interpreter used by the worker')
    parser.add_argument('--env', action='append', default=[], metavar='NAME=VALUE')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[\w./-]+@sha256:[0-9a-f]{64}', args.base):
        parser.error('base must be pinned by digest')
    if not re.fullmatch(r'[0-9a-f]{40}', args.source_commit):
        parser.error('source commit must be a full SHA')
    if not args.wheel.name.endswith('-cp312-cp312-linux_x86_64.whl'):
        parser.error('expected tested CPython 3.12 amd64 wheel')
    try:
        additions = environment_settings(args.env)
    except ValueError as error:
        parser.error(str(error))
    config = json.loads(run(['crane', 'config', '--platform=linux/amd64', args.base]))
    if config['architecture'] != 'amd64':
        parser.error('base architecture must be amd64')
    env = dict(item.split('=', 1) for item in config['config'].get('Env', []))
    manifest = json.loads(run(['crane', 'manifest', '--platform=linux/amd64', args.base]))
    if any('dadi.image.layer.v1.digest' in layer.get('annotations', {}) for layer in manifest['layers']):
        parser.error('use the original OCI base; convert to DADI only after adding the overlay')
    provenance = {'base': args.base, 'source_commit': args.source_commit,
                  'wheel_sha256': hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
                  'python_abi_required': 'cp312', 'native_import_verified_in_worker': False,
                  'python_site_packages': args.python_site_packages,
                  'requires_dadi_conversion': any('dadi.image.layer.v1.digest' in layer.get('annotations', {})
                                                  for layer in manifest['layers'])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='navi-cache-worker-', dir=args.output.parent) as temporary:
        layer = Path(temporary) / 'cache.tar'
        write_layer(layer, args.wheel, args.python_site_packages, provenance)
        command = ['crane', 'mutate', '--platform=linux/amd64', args.base,
                   '--append', str(layer), '--tag', args.tag,
                   '--label', 'com.alibaba.navi-sched.cache.source.commit=' + args.source_commit]
        for name, value in sorted(additions.items()):
            command.extend(['--env', name + '=' + value])
        run(command)
    image = args.tag.split(':')[0] + '@' + run(['crane', 'digest', args.tag])
    published = json.loads(run(['crane', 'manifest', image]))
    if published['layers'][:-1] != manifest['layers']:
        raise RuntimeError('base layer provenance mismatch')
    after = json.loads(run(['crane', 'config', image]))['config']
    for name in ('Entrypoint', 'Cmd', 'WorkingDir', 'User'):
        if after.get(name) != config['config'].get(name):
            raise RuntimeError('worker process configuration changed: ' + name)
    expected_env = dict(env, **additions)
    if dict(item.split('=', 1) for item in after.get('Env', [])) != expected_env:
        raise RuntimeError('worker environment provenance mismatch')
    provenance.update(image=image, tag=args.tag, worker_configuration_preserved=True)
    args.output.write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance), flush=True)


if __name__ == '__main__':
    main()
