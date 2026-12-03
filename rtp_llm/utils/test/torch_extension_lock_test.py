import multiprocessing
import tempfile
import unittest
from pathlib import Path

from rtp_llm.utils.torch_extension_lock import locked_build_directory


def _hold_build_lock(root, ready, release):
    with locked_build_directory(root) as directory:
        (directory / "lock").write_text("active compiler")
        (directory / "artifact.so").write_bytes(b"preserved artifact")
        ready.send(str(directory))
        if not release.wait(timeout=30):
            raise TimeoutError("test did not release the build owner")


class TorchExtensionLockTest(unittest.TestCase):
    def test_reuses_artifacts_and_preserves_legacy_baton(self):
        with tempfile.TemporaryDirectory() as root:
            legacy = Path(root) / "lock"
            legacy.write_text("legacy builder")
            with locked_build_directory(root) as directory:
                (directory / "artifact.so").write_bytes(b"cached module")
                inode = (directory.parent / ".load.lock").stat().st_ino
            with locked_build_directory(root, timeout_seconds=0) as reused:
                self.assertEqual(reused, directory)
                self.assertEqual(
                    (reused / "artifact.so").read_bytes(), b"cached module"
                )
                self.assertEqual((reused.parent / ".load.lock").stat().st_ino, inode)
            self.assertEqual(legacy.read_text(), "legacy builder")

    def test_live_owner_is_protected_and_killed_owner_recovers(self):
        context = multiprocessing.get_context("spawn")
        reader, ready = context.Pipe(duplex=False)
        release = context.Event()
        with tempfile.TemporaryDirectory() as root:
            owner = context.Process(
                target=_hold_build_lock, args=(root, ready, release)
            )
            owner.start()
            try:
                self.assertTrue(
                    reader.poll(timeout=10), "build owner did not acquire lock"
                )
                directory = Path(reader.recv())
                with self.assertRaises(TimeoutError):
                    with locked_build_directory(root, timeout_seconds=0.15):
                        self.fail("entered while another process owns the build")
                self.assertEqual((directory / "lock").read_text(), "active compiler")
                owner.kill()
                owner.join(timeout=10)
                self.assertFalse(owner.is_alive())
                with locked_build_directory(root, timeout_seconds=1) as recovered:
                    self.assertNotEqual(recovered, directory)
                    self.assertFalse((recovered / "lock").exists())
                    self.assertEqual(
                        (directory / "artifact.so").read_bytes(), b"preserved artifact"
                    )
                    self.assertTrue((directory / "lock").exists())
            finally:
                if owner.is_alive():
                    owner.terminate()
                owner.join(timeout=10)
                reader.close()
                ready.close()

    def test_exception_releases_build_lock(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                with locked_build_directory(root):
                    raise RuntimeError("build failed")
            with locked_build_directory(root, timeout_seconds=0):
                pass


if __name__ == "__main__":
    unittest.main()
