"""Replace approved Python modules while preserving a verified wheel's native payload."""
import argparse
import base64
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import stat
import zipfile


CLIENT = 'navi_sched/cache/client.py'
CHECKPOINT = 'navi_sched/cache/checkpoint.py'
NATIVE = 'navi_sched/cache/_navi_sched_cache_core.so'
NATIVE_INFO = 'navi_sched/cache/_native_build.json'
OVERLAY_INFO = 'navi_sched/cache/_python_overlay.json'
LIBRARIES = ('libelf.so', 'libev.so', 'liblz4.so', 'libpython3.12.so.1.0', 'libtbb.so', 'libzstd.so')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wheel_files(path):
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError('duplicate wheel entries')
        for info in infos:
            mode = info.external_attr >> 16
            if info.is_dir() or info.filename.startswith('/') or '..' in Path(info.filename).parts:
                raise ValueError('wheel must contain regular relative files')
            if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                raise ValueError('non-regular wheel entry')
        return {info.filename: archive.read(info) for info in infos}, infos


def verify_record(files):
    records = [name for name in files if name.endswith('.dist-info/RECORD')]
    if len(records) != 1:
        raise ValueError('exactly one wheel RECORD required')
    record = records[0]
    rows = list(csv.reader(io.StringIO(files[record].decode())))
    if len(rows) != len(files) or len({row[0] for row in rows}) != len(rows):
        raise ValueError('incomplete or duplicate RECORD')
    for name, digest, size in rows:
        if name not in files:
            raise ValueError('RECORD entry absent')
        if name == record:
            if digest or size:
                raise ValueError('RECORD self entry must be blank')
            continue
        encoded = base64.urlsafe_b64encode(hashlib.sha256(files[name]).digest()).decode().rstrip('=')
        if digest != 'sha256=' + encoded or size != str(len(files[name])):
            raise ValueError('wheel RECORD hash or size mismatch')
    return record


def make_record(files, record):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    for name in sorted(files):
        if name == record:
            writer.writerow((name, '', ''))
        else:
            encoded = base64.urlsafe_b64encode(hashlib.sha256(files[name]).digest()).decode().rstrip('=')
            writer.writerow((name, 'sha256=' + encoded, len(files[name])))
    return stream.getvalue().encode()


def build(args):
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError('wheel and manifest outputs must both be new files')
    baseline_bytes = args.baseline_wheel.read_bytes()
    if sha(baseline_bytes) != args.baseline_wheel_sha256:
        raise ValueError('baseline wheel identity mismatch')
    files, infos = wheel_files(args.baseline_wheel)
    record = verify_record(files)
    if OVERLAY_INFO in files:
        raise ValueError('baseline already has a Python overlay; select the original verified wheel')
    if sha(files[NATIVE]) != args.native_sha256:
        raise ValueError('baseline native identity mismatch')
    native_info = json.loads(files[NATIVE_INFO])
    if native_info.get('packaged_native_sha256') != args.native_sha256:
        raise ValueError('native build provenance mismatch')
    if native_info.get('cache_source_revision') != args.native_compile_revision:
        raise ValueError('native compilation revision mismatch')
    parity = json.loads(args.native_source_parity.read_text())
    if native_info.get('cache_native_sources') != parity['native_CPP_source_hashes']:
        raise ValueError('Python overlay changed native source inputs')
    if parity['python_overlay_revision'] != args.python_revision or not parity['all_native_sources_unchanged']:
        raise ValueError('native source parity is not bound to this Python revision')
    new_client = args.client_source.read_bytes()
    if sha(new_client) != args.client_sha256:
        raise ValueError('new Python source identity mismatch')
    modules = {CLIENT: new_client}
    if bool(args.checkpoint_source) != bool(args.checkpoint_sha256):
        raise ValueError('checkpoint source and expected hash must be supplied together')
    if args.checkpoint_source:
        checkpoint = args.checkpoint_source.read_bytes()
        if sha(checkpoint) != args.checkpoint_sha256:
            raise ValueError('new checkpoint source identity mismatch')
        modules[CHECKPOINT] = checkpoint
    libraries = {'navi_sched/cache/' + name: sha(files['navi_sched/cache/' + name]) for name in LIBRARIES}
    overlay = {
        'schema': 'navi-sched-cache-python-overlay/v1',
        'baseline_wheel_sha256': args.baseline_wheel_sha256,
        'native_compile_revision': args.native_compile_revision,
        'native_packaged_sha256': args.native_sha256,
        'native_build_info_sha256': sha(files[NATIVE_INFO]),
        'python_overlay_revision': args.python_revision,
        'python_overlay_files': {name: {'before_sha256': sha(files[name]), 'after_sha256': sha(data)} for name, data in modules.items()},
        'runtime_library_sha256': libraries,
        'native_compilation_executed': False,
        'native_source_parity_sha256': sha(args.native_source_parity.read_bytes()),
        'native_cpp_sources_unchanged': True,
        'native_build_info_preserved_byte_for_byte': True,
    }
    output = dict(files)
    output.update(modules)
    output[OVERLAY_INFO] = (json.dumps(overlay, sort_keys=True, indent=2) + '\n').encode()
    output[record] = make_record(output, record)
    verify_record(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'x') as archive:
        for info in infos:
            archive.writestr(copy.copy(info), output[info.filename])
        info = zipfile.ZipInfo(OVERLAY_INFO, date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, output[OVERLAY_INFO])
    actual, _ = wheel_files(args.output)
    verify_record(actual)
    changed = sorted(name for name in files if files[name] != actual[name])
    if changed != sorted((*modules, record)):
        raise ValueError('unexpected baseline entry changed')
    if sha(args.baseline_wheel.read_bytes()) != args.baseline_wheel_sha256:
        raise ValueError('baseline was modified')
    result = dict(overlay,
                  phase='PYTHON_OVERLAY_WHEEL_VERIFIED',
                  wheel_sha256=sha(args.output.read_bytes()),
                  wheel_path=str(args.output),
                  wheel_record_entries_verified=len(actual),
                  baseline_entries_changed=changed,
                  added_entries=[OVERLAY_INFO],
                  unchanged_entry_sha256={name: sha(data) for name, data in files.items() if name not in changed},
                  native_unchanged=True,
                  six_runtime_libraries_unchanged=True)
    args.manifest.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-wheel', type=Path, required=True)
    parser.add_argument('--client-source', type=Path, required=True)
    parser.add_argument('--checkpoint-source', type=Path)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--native-source-parity', type=Path, required=True)
    parser.add_argument('--baseline-wheel-sha256', required=True)
    parser.add_argument('--native-sha256', required=True)
    parser.add_argument('--client-sha256', required=True)
    parser.add_argument('--native-compile-revision', required=True)
    parser.add_argument('--python-revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    result = build(args)
    print(json.dumps({key: result[key] for key in ('phase', 'wheel_sha256', 'native_packaged_sha256', 'python_overlay_revision', 'wheel_record_entries_verified', 'native_unchanged', 'six_runtime_libraries_unchanged')}))


if __name__ == '__main__':
    main()
