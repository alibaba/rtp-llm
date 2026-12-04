import os
import tempfile
import unittest

from smoke.utils import resolve_smoke_args_str_ckpt_paths, resolve_smoke_ckpt_path


class NormalComparerRewriteImagesTest(unittest.TestCase):
    def test_resolve_smoke_ckpt_path_fuse_to_threefs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fuse_dir = os.path.join(tmp, "fuse", "hf")
            threefs_dir = os.path.join(tmp, "3fs", "models")
            existing_fuse = os.path.join(fuse_dir, "org--ModelA--deadbeef")
            mirror_b = os.path.join(threefs_dir, "ModelB")
            os.makedirs(existing_fuse, exist_ok=True)
            os.makedirs(mirror_b, exist_ok=True)

            fuse_prefix = fuse_dir + "/"
            missing_b = fuse_prefix + "org--ModelB--cafebabe"
            missing_c = fuse_prefix + "org--ModelC--12345678"

            self.assertEqual(
                resolve_smoke_ckpt_path(existing_fuse, fuse_prefix, threefs_dir),
                existing_fuse,
            )
            self.assertEqual(
                resolve_smoke_ckpt_path(missing_b, fuse_prefix, threefs_dir),
                mirror_b,
            )
            self.assertEqual(
                resolve_smoke_ckpt_path(missing_c, fuse_prefix, threefs_dir),
                missing_c,
            )

            args_in = (
                f"--tp_size 4 --sp_checkpoint_path {missing_b} "
                f"--tokenizer_path={existing_fuse} --checkpoint_path={missing_b}"
            )
            args_out = resolve_smoke_args_str_ckpt_paths(
                args_in, fuse_prefix, threefs_dir
            )
            self.assertIn(f"--sp_checkpoint_path {mirror_b}", args_out)
            self.assertIn(f"--tokenizer_path={existing_fuse}", args_out)
            self.assertIn(f"--checkpoint_path={mirror_b}", args_out)


if __name__ == "__main__":
    unittest.main()
