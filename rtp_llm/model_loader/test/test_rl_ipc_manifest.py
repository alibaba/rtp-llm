import base64
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from rtp_llm.model_loader.rl_ipc_manifest import (
    FROZEN_MOE_SCHEMA,
    PLE_HOST_FILENAME,
    PLE_HOST_SCHEMA,
    build_frozen_moe_record,
    checkpoint_fingerprint,
    export_cuda_tensor,
    frozen_moe_executors,
    frozen_moe_filename,
    publish_ple_host_manifest,
    write_private_json,
)
from rtp_llm.utils.qwen4_ple import stage_qwen4_ple_for_server


class _FakeDriver:
    """One allocation per registered base, like cudaMalloc segments."""

    def __init__(self):
        self.allocations = {}

    def add(self, base, size):
        self.allocations[base] = size

    def allocation(self, pointer):
        for base, size in self.allocations.items():
            if base <= pointer < base + size:
                return base, size
        raise RuntimeError("cuMemGetAddressRange failed: CUDA_ERROR_INVALID_VALUE")

    def ipc_handle(self, base):
        return base.to_bytes(8, "little") * 8


class _FakeCudaTensor:
    def __init__(self, pointer, shape, stride, dtype, element_size):
        self.is_cuda = True
        self._pointer = pointer
        self.shape = torch.Size(shape)
        self._stride = tuple(stride)
        self.dtype = dtype
        self._element_size = element_size

    def data_ptr(self):
        return self._pointer

    def stride(self):
        return self._stride

    def numel(self):
        total = 1
        for extent in self.shape:
            total *= extent
        return total

    def element_size(self):
        return self._element_size


def _executor(driver, base, layer_offset=0):
    tensors = {}
    for index, (name, shape, stride, dtype, size) in enumerate(
        (
            ("_mega_l1_w", (24, 4096, 4096), (4096 * 4096, 4096, 1), torch.int8, 1),
            # MN-major scales: a non-contiguous view inside a larger allocation.
            ("_mega_l1_sf", (24, 4096, 64), (4096 * 64, 1, 4096), torch.int32, 4),
            ("_mega_l2_w", (24, 8192, 1024), (8192 * 1024, 1024, 1), torch.int8, 1),
            ("_mega_l2_sf", (24, 8192, 16), (8192 * 16, 1, 8192), torch.int32, 4),
        )
    ):
        alloc = base + (layer_offset * 16 + index) * (1 << 34)
        span = (sum((e - 1) * s for e, s in zip(shape, stride)) + 1) * size
        driver.add(alloc, span + 4096)
        tensors[name] = _FakeCudaTensor(alloc + 512, shape, stride, dtype, size)
    cfg = SimpleNamespace(
        ep_rank=7,
        ep_size=32,
        n_routed_experts=768,
        local_expert_start=168,
        local_expert_end=192,
        dim=8192,
        moe_inter_dim=2048,
        moe_w1_layout="gate_up",
    )
    return SimpleNamespace(mma_type="fp8xfp4", cfg=cfg, **tensors)


class RlIpcManifestTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "config.json").write_text(json.dumps({"text_config": {}}))

    def test_export_reports_offset_span_and_stride_of_strided_view(self):
        driver = _FakeDriver()
        driver.add(0x7000_0000, 1 << 20)
        tensor = _FakeCudaTensor(0x7000_0100, (3, 4), (1, 3), torch.int32, 4)
        record = export_cuda_tensor(tensor, driver)
        self.assertEqual(record["data_offset_bytes"], 0x100)
        self.assertEqual(record["alloc_size"], 1 << 20)
        self.assertEqual(record["shape"], [3, 4])
        self.assertEqual(record["stride"], [1, 3])
        self.assertEqual(record["dtype"], "int32")
        self.assertEqual(record["nbytes_span"], (2 * 1 + 3 * 3 + 1) * 4)
        self.assertEqual(len(base64.b64decode(record["ipc_handle_b64"])), 64)

        driver.allocations[0x7000_0000] = 0x100 + 16
        with self.assertRaisesRegex(RuntimeError, "exceeds its CUDA allocation"):
            export_cuda_tensor(tensor, driver)

    def test_frozen_moe_record_covers_every_mxfp4_layer(self):
        driver = _FakeDriver()
        executors = [(layer, _executor(driver, 1 << 40, layer)) for layer in range(3)]
        model = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    mlp=SimpleNamespace(
                        fused_moe=SimpleNamespace(fused_experts=executor)
                    )
                )
                for _, executor in executors
            ]
            # BF16 MegaMoE and dense layers are not frozen MXFP4 experts.
            + [
                SimpleNamespace(
                    mlp=SimpleNamespace(
                        fused_moe=SimpleNamespace(
                            fused_experts=SimpleNamespace(
                                mma_type="bf16xbf16",
                                _mega_l1_w=1,
                                _mega_l1_sf=None,
                                _mega_l2_w=1,
                                _mega_l2_sf=None,
                            )
                        )
                    )
                ),
                SimpleNamespace(mlp=SimpleNamespace()),
            ]
        )
        found = frozen_moe_executors(model)
        self.assertEqual([index for index, _ in found], [0, 1, 2])

        record = build_frozen_moe_record(
            found,
            incarnation="inc-1",
            world_rank=7,
            gpu_uuid="GPU-7",
            checkpoint=self.root,
            driver=driver,
        )
        self.assertEqual(record["schema"], FROZEN_MOE_SCHEMA)
        self.assertEqual(record["expert_range"], [168, 192])
        self.assertEqual((record["ep_rank"], record["ep_size"]), (7, 32))
        self.assertEqual((record["inter"], record["source_inter"]), (2048, 2048))
        self.assertEqual(record["checkpoint_fingerprint"], checkpoint_fingerprint(self.root))
        self.assertEqual([layer["layer_idx"] for layer in record["layers"]], [0, 1, 2])
        for layer in record["layers"]:
            self.assertEqual(set(layer), {"layer_idx", "l1_w", "l1_sf", "l2_w", "l2_sf"})
            self.assertEqual(layer["l1_sf"]["stride"], [4096 * 64, 1, 4096])
            self.assertEqual(layer["l1_w"]["data_offset_bytes"], 512)
        json.dumps(record)

        with self.assertRaisesRegex(RuntimeError, "RL VMM memory"):
            build_frozen_moe_record(
                found,
                incarnation="inc-1",
                world_rank=7,
                gpu_uuid="GPU-7",
                checkpoint=self.root,
                owns_sleepable=lambda tensor: tensor is found[1][1]._mega_l2_w,
                driver=driver,
            )

    def test_driver_binding_maps_calls_and_errors(self):
        from rtp_llm.model_loader.rl_ipc_manifest import CudaDriverIpc

        calls = []

        def address_range(base, size, pointer):
            calls.append(("range", pointer))
            if pointer == 0:
                return 1  # CUDA_ERROR_INVALID_VALUE
            base._obj.value, size._obj.value = pointer - 64, 4096
            return 0

        def ipc_handle(buffer, base):
            calls.append(("ipc", base))
            buffer[:] = bytes(range(64))
            return 0

        def error_name(code, name):
            name._obj.value = b"CUDA_ERROR_INVALID_VALUE"
            return 0

        library = SimpleNamespace(
            cuMemGetAddressRange_v2=address_range,
            cuIpcGetMemHandle=ipc_handle,
            cuGetErrorName=error_name,
        )
        driver = CudaDriverIpc(library)
        self.assertEqual(driver.allocation(1000), (936, 4096))
        self.assertEqual(driver.ipc_handle(936), bytes(range(64)))
        with self.assertRaisesRegex(RuntimeError, "CUDA_ERROR_INVALID_VALUE"):
            driver.allocation(0)
        self.assertEqual(calls, [("range", 1000), ("ipc", 936), ("range", 0)])

    def test_private_json_is_atomic_and_owner_only(self):
        path = write_private_json(self.root / "m" / frozen_moe_filename(3), {"a": 1})
        self.assertEqual(path.name, "frozen_moe.rank-00003.json")
        self.assertEqual(json.loads(path.read_text()), {"a": 1})
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])

    def test_ple_host_manifest_describes_the_staged_memfd(self):
        quant = {"quant_method": "mxfp4", "ple_quant_scheme": "fp8_pertensor"}
        (self.root / "config.json").write_text(
            json.dumps({"quantization_config": quant, "text_config": {"ple_layer_ids": [2]}})
        )
        weight_map = {}
        prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
        for part in range(2):
            tensors = {}
            filename = f"ple-{part}.safetensors"
            for shard in range(part * 64, (part + 1) * 64):
                name = f"{prefix}shard_{shard}.weight"
                tensors[name] = torch.full((2, 3), shard, dtype=torch.uint8).view(
                    torch.float8_e4m3fn
                )
                weight_map[name] = filename
            save_file(tensors, self.root / filename)
        weight_map[f"{prefix}weight_scale"] = "ple-0.safetensors"
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        model_args = SimpleNamespace(model_type="qwen4_exp", ckpt_path=str(self.root))
        manifests = self.root / "manifests"
        with (
            patch("rtp_llm.utils.qwen4_ple._check_staging_memory"),
            stage_qwen4_ple_for_server(model_args, shutdown_requested=lambda: False) as table,
        ):
            path = publish_ple_host_manifest(
                manifests, table, self.root, incarnation="inc-9"
            )
            record = json.loads(path.read_text())
            self.assertEqual(path.name, PLE_HOST_FILENAME)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            self.assertEqual(record["schema"], PLE_HOST_SCHEMA)
            self.assertEqual(record["proc_fd_path"], table)
            self.assertEqual(record["producer_pid"], os.getpid())
            self.assertTrue(record["memfd_name"].startswith("qwen4-ple-v1-"))
            self.assertEqual(record["inode"], os.stat(table).st_ino)
            self.assertEqual(record["table_size"], 128 * 6)
            self.assertEqual(record["dtype"], "float8_e4m3fn")
            self.assertEqual(record["hf_layer_ids"], [2])
            self.assertEqual(record["global_scale_tensor"], f"{prefix}weight_scale")
            self.assertEqual(record["checkpoint_fingerprint"], checkpoint_fingerprint(self.root))
            # A reader maps the same bytes through the published path.
            with open(record["proc_fd_path"], "rb") as reader:
                data = reader.read()
            for name, (offset, length, shape) in record["entries"].items():
                shard = int(name.rsplit("_", 1)[-1].split(".")[0])
                self.assertEqual(shape, [2, 3])
                self.assertEqual(data[offset : offset + length], bytes([shard]) * 6)
        self.assertIsNone(
            publish_ple_host_manifest(manifests, None, self.root, incarnation="inc-9")
        )


if __name__ == "__main__":
    unittest.main()
