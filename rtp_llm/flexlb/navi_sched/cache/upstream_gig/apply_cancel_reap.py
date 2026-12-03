"""Apply a pinned GIG patch only to an explicitly marked isolated build worktree."""
from pathlib import Path
import argparse,hashlib,json,subprocess

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def apply(root, check=False):
    root = root.resolve()
    home = Path(__file__).resolve().parent
    manifest = json.loads((home/'manifest.json').read_text())
    marker = json.loads((root/'.navisched-cache-isolated-build.json').read_text())
    assert marker['isolated_build'] is True and marker['allow_dependency_patch'] is True
    original = Path(marker['upstream_checkout']).resolve()
    assert root != original and original not in root.parents and root not in original.parents
    actual_root = subprocess.check_output(['git','-C',str(root),'rev-parse','--show-toplevel'],text=True).strip()
    assert Path(actual_root).resolve() == root
    assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==manifest['upstream_base_head']
    patch = home/manifest['patch_file']
    assert sha(patch)==manifest['patch_sha256']
    states=[]
    for item in manifest['files']:
        path=root/item['path']
        assert path.resolve().is_relative_to(root) and not path.is_symlink()
        actual=sha(path)
        states.append('base'if actual==item['before_sha256']else'applied'if actual==item['after_sha256']else'mismatch')
    assert 'mismatch'not in states,'Dependency checksum mismatch; discard isolated snapshot'
    if all(state=='applied'for state in states):return {'status':'ALREADY_APPLIED','patch_sha256':manifest['patch_sha256']}
    assert all(state=='base'for state in states),'Partial dependency patch; discard isolated snapshot'
    subprocess.run(['git','-C',str(root),'apply','--check',str(patch)],check=True,capture_output=True)
    if check:return {'status':'CHECKED','patch_sha256':manifest['patch_sha256']}
    subprocess.run(['git','-C',str(root),'apply',str(patch)],check=True,capture_output=True)
    assert all(sha(root/item['path'])==item['after_sha256']for item in manifest['files'])
    result={'status':'APPLIED','base_head':manifest['upstream_base_head'],'patch_sha256':manifest['patch_sha256'],'files':manifest['files']}
    (root/'.navisched-cache-dependency-patch.json').write_text(json.dumps(result,indent=2)+'\n')
    return {'status':'APPLIED','patch_sha256':manifest['patch_sha256']}
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',required=True);parser.add_argument('--check',action='store_true');args=parser.parse_args();print(json.dumps(apply(Path(args.source_root),args.check)))
