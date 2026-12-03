import os
import unittest
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.vision_executor_isolation import (
    _RegisteredRGBInputs,
)


class RegisteredRGBInputTest(unittest.TestCase):
    def slot(self, size):
        slot = shared_memory.SharedMemory(create=True, size=size)
        self.addCleanup(slot.unlink)
        self.addCleanup(slot.close)
        return slot

    def uploader(self, flat):
        cuda = MagicMock()
        runtime = cuda.cudart.return_value
        runtime.cudaHostRegister.return_value = 0
        runtime.cudaHostUnregister.return_value = 0
        tensor_api = SimpleNamespace(
            cuda=cuda, frombuffer=torch.frombuffer, uint8=torch.uint8
        )
        with patch.dict(os.environ, {"V41_VISION_ZC_FLAT": flat}):
            uploader = _RegisteredRGBInputs(tensor_api, "cuda:0")
        self.addCleanup(uploader.close)
        return uploader, runtime

    def test_flat_and_per_image_upload_preserve_pixels(self):
        slot = self.slot(24)
        slot.buf[:] = bytes(range(24))
        layout = [
            ("rgb", 0, (1, 2, 3), (14, 28)),
            ("rgb", 6, (2, 3, 3), (28, 42)),
        ]
        for flat in ("0", "1", "2", "3"):
            for registered in (True, False):
                with self.subTest(flat=flat, registered=registered):
                    uploader, runtime = self.uploader(flat)
                    runtime.cudaHostRegister.return_value = 0 if registered else 1
                    copies = []

                    def copy_to_device(tensor, device, non_blocking):
                        copies.append((tensor.numel(), device, non_blocking))
                        return tensor.clone()

                    with patch.object(torch.Tensor, "to", copy_to_device):
                        images = uploader.upload(slot.name, layout)
                    counts = [6, 18] if flat == "0" else [24]
                    self.assertEqual(
                        copies, [(n, "cuda:0", registered) for n in counts]
                    )
                    uploader.stream.synchronize.assert_called_once()
                    self.assertEqual(
                        [tuple(image.shape) for image in images], [(1, 2, 3), (2, 3, 3)]
                    )
                    self.assertEqual(
                        torch.cat([image.flatten() for image in images]).tolist(),
                        list(range(24)),
                    )
                    uploader.close()
                    self.assertEqual(
                        runtime.cudaHostUnregister.call_count, int(registered)
                    )

    def test_reuse_evict_and_unregister_only_owned_mappings(self):
        first, second, third = [self.slot(16) for _ in range(3)]
        uploader, runtime = self.uploader("0")
        runtime.cudaHostRegister.side_effect = [0, 0, 1]
        first_map, first_addr, _ = uploader._lookup(first.name)
        second_map, second_addr, _ = uploader._lookup(second.name)
        self.assertIs(uploader._lookup(first.name)[0], first_map)
        third_map, _, registered = uploader._lookup(third.name)
        self.assertFalse(registered)
        self.assertEqual(list(uploader.maps), [first.name, third.name])
        self.assertIsNone(second_map.buf)
        runtime.cudaHostUnregister.assert_called_once_with(second_addr)
        uploader.close()
        uploader.close()
        self.assertIsNone(first_map.buf)
        self.assertIsNone(third_map.buf)
        self.assertFalse(uploader.maps)
        self.assertEqual(runtime.cudaHostRegister.call_count, 3)
        self.assertEqual(
            runtime.cudaHostUnregister.call_args_list,
            [call(second_addr), call(first_addr)],
        )


if __name__ == "__main__":
    unittest.main()
