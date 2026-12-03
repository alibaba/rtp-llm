"""Guard tests using a disposable, partial checkout at the pinned upstream HEAD.

No primary working file is written. The caller supplies an isolated test directory
outside the primary checkout; only these five dependency sources are checked out.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import subprocess
import tempfile
import unittest


class ApplyGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(dir=ARGS.test_parent,prefix='apply-guard-')
        cls.root=Path(cls.temp.name)/'upstream'
        cls.manifest=json.loads((Path(ARGS.helper).parent/'manifest.json').read_text())
        cls.paths=[x['path']for x in cls.manifest['files']]
        cls.primary=Path(ARGS.primary).resolve()
        cls.primary_hashes={p:hashlib.sha256((cls.primary/p).read_bytes()).hexdigest()for p in cls.paths}
        subprocess.run(['git','-C',str(cls.primary),'worktree','add','--detach','--no-checkout',str(cls.root),cls.manifest['upstream_base_head']],check=True,capture_output=True)
        spec=importlib.util.spec_from_file_location('apply_guarded_patch',ARGS.helper)
        cls.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        assert cls.primary_hashes=={p:hashlib.sha256((cls.primary/p).read_bytes()).hexdigest()for p in cls.paths}
        subprocess.run(['git','-C',str(cls.primary),'worktree','remove','--force',str(cls.root)],check=True,capture_output=True)
        cls.temp.cleanup()

    def setUp(self):
        # Checkout only the five files under test; no baseline overlay is needed.
        for relative in self.paths:
            path=self.root/relative
            if path.is_symlink():path.unlink()
        subprocess.run(['git','-C',str(self.root),'checkout','HEAD','--',*self.paths],check=True,capture_output=True)
        marker=dict(isolated_build=True,allow_dependency_patch=True,upstream_checkout=str(self.primary))
        (self.root/'.navisched-cache-isolated-build.json').write_text(json.dumps(marker))

    def test_dry_run_writes_no_dependency_file(self):
        before={p:(self.root/p).read_bytes()for p in self.paths}
        self.assertEqual('CHECKED',self.module.apply(self.root,check=True)['status'])
        self.assertEqual(before,{p:(self.root/p).read_bytes()for p in self.paths})

    def test_identical_patch_is_idempotent(self):
        self.assertEqual('APPLIED',self.module.apply(self.root)['status'])
        self.assertEqual('ALREADY_APPLIED',self.module.apply(self.root)['status'])

    def test_missing_marker_and_primary_are_rejected(self):
        (self.root/'.navisched-cache-isolated-build.json').unlink()
        with self.assertRaises(FileNotFoundError):self.module.apply(self.root)
        marker=dict(isolated_build=True,allow_dependency_patch=True,upstream_checkout=str(self.root))
        (self.root/'.navisched-cache-isolated-build.json').write_text(json.dumps(marker))
        with self.assertRaises(AssertionError):self.module.apply(self.root)

    def test_partial_patch_and_changed_source_are_rejected(self):
        self.module.apply(self.root)
        first=self.paths[0]
        original=subprocess.check_output(['git','-C',str(self.root),'show','HEAD:'+first])
        (self.root/first).write_bytes(original)
        with self.assertRaisesRegex(AssertionError,'Partial'):self.module.apply(self.root)
        (self.root/first).write_bytes(b'different dependency source')
        with self.assertRaisesRegex(AssertionError,'checksum'):self.module.apply(self.root)

    def test_symlink_escape_is_rejected(self):
        first=self.root/self.paths[0];first.unlink();first.symlink_to(self.primary/self.paths[0])
        with self.assertRaises(AssertionError):self.module.apply(self.root)

    def test_nested_git_directory_is_rejected(self):
        nested=self.root/'not-the-worktree-root';nested.mkdir(exist_ok=True)
        (nested/'.navisched-cache-isolated-build.json').write_text((self.root/'.navisched-cache-isolated-build.json').read_text())
        with self.assertRaises(AssertionError):self.module.apply(nested)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--helper',required=True);parser.add_argument('--primary',required=True);parser.add_argument('--test-parent',required=True)
    ARGS,remaining=parser.parse_known_args();unittest.main(argv=['apply-guard',*remaining])
