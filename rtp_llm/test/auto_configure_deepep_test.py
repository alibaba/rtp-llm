import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from rtp_llm import start_backend_server as backend_server
from rtp_llm.config.py_config_modules import DeepEPConfig
from rtp_llm.config.server_config_setup import (
    auto_configure_deepep,
    finalize_rank_local_deepep_internode,
)
from rtp_llm.device.cuda_capability import (
    SM120_CAPABILITY,
    classify_capabilities,
    current_device_matches_capability,
    device_cuda_capability,
    participating_capability_state,
)
from rtp_llm.ops import CPRotateMethod, MoeConfig, ParallelismConfig, RoleType

_TORCH_CUDA = "rtp_llm.device.cuda_capability.torch.cuda"


class AutoConfigureDeepepTest(TestCase):
    """Test cases for auto_configure_deepep function"""

    def setUp(self):
        """Set up test environment before each test"""
        # Isolate legacy topology tests from host SM120 GPUs.
        capability_patch = patch(
            "rtp_llm.config.server_config_setup.participating_cuda_capabilities",
            return_value=[],
        )
        capability_patch.start()
        self.addCleanup(capability_patch.stop)
        # Create fresh config objects for each test
        self.moe_config = MoeConfig()
        self.deep_ep_config = DeepEPConfig()
        self.parallel_config = ParallelismConfig()

    def _setup_parallel_info(
        self,
        world_size: int,
        tp_size: int,
        ep_size: int,
        local_world_size: int,
    ):
        """Set self.parallel_config for auto_configure_deepep."""
        self.parallel_config.world_size = world_size
        self.parallel_config.tp_size = tp_size
        self.parallel_config.ep_size = ep_size
        self.parallel_config.local_world_size = local_world_size

    def _assert_deepep_config(self, moe: bool, low_latency: bool, internode: bool):
        """Helper to assert DeepEP configuration values in moe_config"""
        self.assertEqual(self.moe_config.use_deepep_moe, moe)
        self.assertEqual(self.moe_config.use_deepep_low_latency, low_latency)
        self.assertEqual(self.moe_config.use_deepep_internode, internode)

    def test_use_all_gather_disables_all_deepep(self):
        """Test: USE_ALL_GATHER enabled should disable all DeepEP settings"""
        # Setup: ep_size == tp_size and USE_ALL_GATHER is True

        self._setup_parallel_info(
            world_size=8, tp_size=8, ep_size=8, local_world_size=8
        )

        self.moe_config.use_all_gather = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Verify: All DeepEP settings should be 0
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)
        # test set use_all_gather = False cause use_deepep_moe = True
        self.moe_config.use_all_gather = False
        self.moe_config.use_deepep_moe = False
        self.moe_config.use_deepep_low_latency = False
        self.moe_config.use_deepep_internode = False

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Verify: use_deepep_moe should be True
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_inference_single_gpu(self):
        """Test: Non-PD separation + Inference node + Single GPU (1TP): 0, 0, 0"""
        self._setup_parallel_info(
            world_size=1, tp_size=1, ep_size=1, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_inference_multi_node_multi_gpu(self):
        """Test: Non-PD separation + Inference node + Multi-node multi-GPU: 1, 0, 1"""
        # world_size=16, local_world_size=8 => num_nodes = (16 + 8 - 1) // 8 = 2
        self._setup_parallel_info(
            world_size=16, tp_size=8, ep_size=16, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=False, internode=True)
        # test set use_all_gather = True not influence result (ep_size != tp_size)
        self.moe_config.use_all_gather = True
        self.moe_config.use_deepep_moe = False
        self.moe_config.use_deepep_low_latency = False
        self.moe_config.use_deepep_internode = False

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=False, internode=True)

    def test_prefill_single_gpu(self):
        """Test: PD separation + Prefill node + Single-node single-GPU (1TP): 0, 0, 0"""
        self._setup_parallel_info(
            world_size=1, tp_size=1, ep_size=1, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PREFILL

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=False, low_latency=False, internode=False)
        # test set use_all_gather = False (single GPU, should still be False)
        self.moe_config.use_all_gather = False
        self.moe_config.use_deepep_moe = False
        self.moe_config.use_deepep_low_latency = False
        self.moe_config.use_deepep_internode = False

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_decode_single_gpu(self):
        """Test: PD separation + Decode node + Single-node single-GPU (1TP): 0, 0, 0"""
        self._setup_parallel_info(
            world_size=1, tp_size=1, ep_size=1, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_prefill_single_node_multi_gpu(self):
        """Test: PD separation + Prefill node + Single-node multi-GPU (2-8 GPUs): 1, 0, 0"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PREFILL

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_decode_single_node_multi_gpu(self):
        """Test: PD separation + Decode node + Single-node multi-GPU (2-8 GPUs): 1, 1, 0"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_prefill_multi_node_multi_gpu(self):
        """Test: PD separation + Prefill node + Multi-node multi-GPU: 1, 0, 1"""
        # world_size=16, local_world_size=8 => num_nodes = (16 + 8 - 1) // 8 = 2
        self._setup_parallel_info(
            world_size=16, tp_size=8, ep_size=16, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PREFILL

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=False, internode=True)

    def test_decode_multi_node_multi_gpu(self):
        """Test: PD separation + Decode node + Multi-node multi-GPU: 1, 1, 1"""
        # world_size=16, local_world_size=8 => num_nodes = (16 + 8 - 1) // 8 = 2
        self._setup_parallel_info(
            world_size=16, tp_size=8, ep_size=16, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=True, internode=True)

    def test_world_size_exceeds_local_world_size(self):
        """Test: world_size > local_world_size triggers multi-node logic"""
        # world_size=16, local_world_size=8 => world_size > local_world_size => is_multi_node=True
        self._setup_parallel_info(
            world_size=16, tp_size=8, ep_size=16, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should treat as multi-node due to world_size > local_world_size
        self._assert_deepep_config(moe=True, low_latency=True, internode=True)

    def test_8_gpu_single_node(self):
        """Test: 8 GPU single node should not be treated as multi-node"""
        # world_size=8, local_world_size=8 => num_nodes = (8 + 8 - 1) // 8 = 1
        # world_size <= local_world_size => is_multi_node=False
        self._setup_parallel_info(
            world_size=8, tp_size=8, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should treat as single-node multi-GPU
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_16_gpu_single_node_with_16_local_devices(self):
        """Test: 16 GPU single node (world_size=16, local_world_size=16) should NOT be multi-node"""
        # world_size=16, local_world_size=16 => num_nodes = (16 + 16 - 1) // 16 = 1
        # world_size <= local_world_size => is_multi_node=False
        self._setup_parallel_info(
            world_size=16, tp_size=16, ep_size=16, local_world_size=16
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should treat as single-node multi-GPU (not multi-node)
        # Because: num_nodes=1 and world_size == local_world_size
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_use_all_gather_false_but_ep_not_equal_tp(self):
        """Test: USE_ALL_GATHER true but ep_size != tp_size, should not disable DeepEP"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = True  # Config is True
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Since ep_size != tp_size, use_all_gather should not be enabled
        # Should apply normal rules for DECODE + single-node multi-GPU
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_16_gpu_with_8_local_devices_is_multi_node(self):
        """Test: 16 GPUs with only 8 local devices should be treated as multi-node"""
        # world_size=16, local_world_size=8
        # num_nodes = (16 + 8 - 1) // 8 = 2
        # world_size > local_world_size => is_multi_node=True
        self._setup_parallel_info(
            world_size=16, tp_size=8, ep_size=16, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should treat as multi-node
        # Because: num_nodes=2 or world_size(16) > local_world_size(8)
        self._assert_deepep_config(moe=True, low_latency=True, internode=True)

    def test_32_gpu_with_16_local_devices_is_multi_node(self):
        """Test: 32 GPUs with 16 local devices should be treated as multi-node"""
        # world_size=32, local_world_size=16
        # num_nodes = (32 + 16 - 1) // 16 = 2
        # world_size > local_world_size => is_multi_node=True
        self._setup_parallel_info(
            world_size=32, tp_size=16, ep_size=32, local_world_size=16
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should treat as multi-node
        self._assert_deepep_config(moe=True, low_latency=True, internode=True)

    def test_prefill_16_gpu_single_node(self):
        """Test: Prefill with 16 GPU single node should not enable low_latency"""
        # world_size=16, local_world_size=16 => single node
        self._setup_parallel_info(
            world_size=16, tp_size=16, ep_size=16, local_world_size=16
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PREFILL

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Prefill should not enable low_latency even on single-node multi-GPU
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_inference_16_gpu_single_node(self):
        """Test: Inference with 16 GPU single node should not enable low_latency or internode"""
        # world_size=16, local_world_size=16 => single node
        self._setup_parallel_info(
            world_size=16, tp_size=16, ep_size=16, local_world_size=16
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Inference on single-node should not enable low_latency or internode
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_tp2_ep4_world8_single_node(self):
        """Test: Decode TP=2, EP=4, world_size=8 on single node with 8 local GPUs"""
        # world_size=8, tp_size=2, ep_size=4, local_world_size=8
        # num_nodes = (8 + 8 - 1) // 8 = 1
        self._setup_parallel_info(
            world_size=8, tp_size=2, ep_size=4, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Single-node multi-GPU with DECODE should enable moe and low_latency
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_tp4_ep16_world16_single_node(self):
        """Test: Decode TP=4, EP=16, world_size=16 on single node with 16 local GPUs"""
        # world_size=16, tp_size=4, ep_size=16, local_world_size=16
        # num_nodes = (16 + 16 - 1) // 16 = 1
        self._setup_parallel_info(
            world_size=16, tp_size=4, ep_size=16, local_world_size=16
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Single-node multi-GPU with DECODE should enable moe and low_latency
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_tp1_ep4_world4_single_node(self):
        """Test: Decode TP=1, EP=4, world_size=4 on single node with 4 local GPUs"""
        # world_size=4, tp_size=1, ep_size=4, local_world_size=4
        # num_nodes = (4 + 4 - 1) // 4 = 1
        self._setup_parallel_info(
            world_size=4, tp_size=1, ep_size=4, local_world_size=4
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Single-node multi-GPU with DECODE should enable moe and low_latency
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_user_specified_all_config_values(self):
        """Test: User explicitly sets all DeepEP configuration values"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        # User explicitly sets all values
        self.deep_ep_config.use_deepep_moe = True
        self.deep_ep_config.use_deepep_low_latency = True
        self.deep_ep_config.use_deepep_internode = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should use user-specified values, not auto-config
        self._assert_deepep_config(moe=True, low_latency=True, internode=True)

    def test_user_specified_partial_config_values(self):
        """Test: User explicitly sets only some DeepEP configuration values"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        # User only sets use_deepep_moe
        self.deep_ep_config.use_deepep_moe = False
        self.deep_ep_config.use_deepep_low_latency = None
        self.deep_ep_config.use_deepep_internode = None
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should use user-specified value for moe, and auto-config for others
        # But since user set at least one value, it should copy only the set values
        # Actually, looking at the code, if any value is set, it copies only the set ones
        # and leaves others as they were (or None)
        self.assertEqual(self.moe_config.use_deepep_moe, False)
        # The other values should remain as auto-configured or default

    def test_user_specified_moe_only(self):
        """Test: User explicitly sets only use_deepep_moe"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        self.deep_ep_config.use_deepep_moe = False
        self.deep_ep_config.use_deepep_low_latency = None
        self.deep_ep_config.use_deepep_internode = None
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should use user-specified value
        self.assertEqual(self.moe_config.use_deepep_moe, False)

    def test_user_specified_low_latency_only(self):
        """Test: User explicitly sets only use_deepep_low_latency"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        self.deep_ep_config.use_deepep_moe = None
        self.deep_ep_config.use_deepep_low_latency = True
        self.deep_ep_config.use_deepep_internode = None
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should use user-specified value
        self.assertEqual(self.moe_config.use_deepep_low_latency, True)

    def test_user_specified_internode_only(self):
        """Test: User explicitly sets only use_deepep_internode"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        self.deep_ep_config.use_deepep_moe = None
        self.deep_ep_config.use_deepep_low_latency = None
        self.deep_ep_config.use_deepep_internode = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Should use user-specified value
        self.assertEqual(self.moe_config.use_deepep_internode, True)

    def test_use_all_gather_disabled_by_low_latency(self):
        """Test: use_deepep_low_latency=True should disable use_all_gather"""
        self._setup_parallel_info(
            world_size=8, tp_size=8, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = True
        # User sets low_latency, which should disable use_all_gather
        self.deep_ep_config.use_deepep_low_latency = True
        self.deep_ep_config.use_deepep_moe = None
        self.deep_ep_config.use_deepep_internode = None
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # use_all_gather should be disabled because use_deepep_low_latency is True
        self.assertEqual(self.moe_config.use_all_gather, False)
        # And DeepEP settings should be applied
        self.assertEqual(self.moe_config.use_deepep_low_latency, True)

    def test_use_all_gather_with_ep_not_equal_tp(self):
        """Test: use_all_gather=True but ep_size != tp_size should not disable DeepEP"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = True
        self.deep_ep_config.use_deepep_moe = None
        self.deep_ep_config.use_deepep_low_latency = None
        self.deep_ep_config.use_deepep_internode = None
        role_type = RoleType.DECODE

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Since ep_size != tp_size, use_all_gather should be disabled
        # and normal auto-config should apply
        self.assertEqual(self.moe_config.use_all_gather, False)
        # Should apply auto-config for DECODE + single-node multi-GPU
        self._assert_deepep_config(moe=True, low_latency=True, internode=False)

    def test_inference_single_node_multi_gpu(self):
        """Test: Non-PD separation + Inference node + Single-node multi-GPU (>1TP): 1, 0, 0"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        self.moe_config.use_all_gather = False
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_deepep_ll_init(self):
        """Test: deepep ll max token init"""
        self._setup_parallel_info(
            world_size=8, tp_size=4, ep_size=8, local_world_size=8
        )
        role_type = RoleType.PDFUSION
        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
            ll_num_max_token=256,
        )
        self.assertEqual(self.moe_config.ll_num_max_token, 256)

    # --- CP+EP auto configuration tests ---
    # Topology: tp_size > 1, dp_size == 1, ep_size == tp_size with CP enabled.
    # Shape matches pure TP, but CP is on. Must NOT be classified as pure TP:
    # use_all_gather should be cleared and DeepEP auto-config should kick in.
    # Opting into PureCP allgather+RS still requires explicit --moe_strategy.

    def test_cp_plus_ep_inference_falls_back_to_deepep(self):
        """CP enabled with tp==ep==2 (PDFUSION) must NOT match is_pure_tp."""
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.parallel_config.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        self.moe_config.use_all_gather = True  # default-on flag from MoeConfig
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # CP enabled => pure TP path skipped => use_all_gather cleared
        self.assertFalse(self.moe_config.use_all_gather)
        # Inference + single-node multi-GPU => DeepEP on
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_cp_plus_ep_prefill_falls_back_to_deepep(self):
        """CP enabled with tp==ep==2 in PD-separation PREFILL also falls back."""
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.parallel_config.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        self.moe_config.use_all_gather = True
        role_type = RoleType.PREFILL

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertFalse(self.moe_config.use_all_gather)
        # PD prefill + single-node multi-GPU => DeepEP on, low_latency off
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_cp_plus_ep_alltoall_method_also_falls_back(self):
        """Any non-DISABLED/PREFILL_CP/UNKNOWN method counts as CP enabled."""
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.parallel_config.prefill_cp_config.method = CPRotateMethod.ALLTOALL
        self.moe_config.use_all_gather = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertFalse(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_pure_tp_without_cp_still_uses_allgather(self):
        """Regression guard: same shape (tp==ep==2, dp==1) but CP DISABLED is pure TP."""
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.parallel_config.prefill_cp_config.method = CPRotateMethod.DISABLED
        self.moe_config.use_all_gather = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # Pure TP path: use_all_gather stays on, DeepEP all disabled
        self.assertTrue(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_prefill_cp_method_is_not_treated_as_cp_enabled(self):
        """CPRotateMethod.PREFILL_CP must not flip is_pure_tp off (is_enabled() returns False)."""
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.parallel_config.prefill_cp_config.method = CPRotateMethod.PREFILL_CP
        self.moe_config.use_all_gather = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        # PREFILL_CP method is not "is_enabled()" per ConfigModules.h, so pure TP path holds
        self.assertTrue(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    # --- Explicit --moe_strategy opt-in tests ---
    # use_all_gather must survive auto_configure_deepep when the user explicitly
    # opts into the PureCP / PureDP allgather+RS routers, otherwise the matching
    # strategy's check_conditions (which requires use_all_gather) never holds.

    def test_explicit_pure_dp_preserves_allgather(self):
        """--moe_strategy=fp8_per_block_pure_dp on DP+EP topology keeps use_all_gather."""
        self._setup_parallel_info(
            world_size=2, tp_size=1, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 2
        self.moe_config.use_all_gather = True
        self.moe_config.moe_strategy = "fp8_per_block_pure_dp"
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertTrue(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_explicit_pure_cp_preserves_allgather(self):
        """--moe_strategy=fp8_per_block_pure_cp on CP+EP topology keeps use_all_gather."""
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.parallel_config.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        self.moe_config.use_all_gather = True
        self.moe_config.moe_strategy = "fp8_per_block_pure_cp"
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertTrue(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_explicit_pure_dp_wrong_topology_falls_back(self):
        """--moe_strategy=fp8_per_block_pure_dp on mixed tp+dp must NOT preserve use_all_gather."""
        # tp>1 fails explicit_pure_dp (requires tp==1); dp>1 fails is_pure_tp (requires dp==1).
        # Neither allow-list condition matches => use_all_gather cleared, DeepEP auto-selected.
        self._setup_parallel_info(
            world_size=4, tp_size=2, ep_size=4, local_world_size=8
        )
        self.parallel_config.dp_size = 2
        self.moe_config.use_all_gather = True
        self.moe_config.moe_strategy = "fp8_per_block_pure_dp"
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertFalse(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)

    def test_single_gpu_with_use_deepep_moe_keeps_allgather(self):
        """Single GPU + --use_deepep_moe 1 must keep use_all_gather (no DeepEP path on 1 GPU).

        Regression guard for moe_headwise smoke (world_size=1, tp_size=1, ep_size=1
        with --use_deepep_moe 1): use_deepep_moe must NOT silently disable
        use_all_gather on a single GPU, otherwise no MoE strategy matches.
        """
        self._setup_parallel_info(
            world_size=1, tp_size=1, ep_size=1, local_world_size=8
        )
        self.deep_ep_config.use_deepep_moe = True
        self.moe_config.use_all_gather = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertTrue(self.moe_config.use_all_gather)
        # use_all_gather wins => DeepEP forcibly cleared
        self._assert_deepep_config(moe=False, low_latency=False, internode=False)

    def test_multi_gpu_use_deepep_moe_disables_allgather(self):
        """Multi-GPU + --use_deepep_moe 1 --use_deepep_low_latency 0: use_all_gather cleared."""
        # Mirror the CLI shape: user sets both DeepEP flags explicitly so the
        # else-branch copies both onto moe_config; otherwise use_deepep_low_latency
        # keeps its MoeConfig default (True).
        self._setup_parallel_info(
            world_size=2, tp_size=2, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 1
        self.deep_ep_config.use_deepep_moe = True
        self.deep_ep_config.use_deepep_low_latency = False
        self.moe_config.use_all_gather = True
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertFalse(self.moe_config.use_all_gather)
        self.assertTrue(self.moe_config.use_deepep_moe)
        self.assertFalse(self.moe_config.use_deepep_low_latency)

    def test_auto_strategy_does_not_preserve_allgather_on_dp(self):
        """Regression: moe_strategy=auto on DP topology must clear use_all_gather."""
        self._setup_parallel_info(
            world_size=2, tp_size=1, ep_size=2, local_world_size=8
        )
        self.parallel_config.dp_size = 2
        self.moe_config.use_all_gather = True
        self.moe_config.moe_strategy = "auto"
        role_type = RoleType.PDFUSION

        auto_configure_deepep(
            moe_config=self.moe_config,
            deep_ep_config=self.deep_ep_config,
            parallelism_config=self.parallel_config,
            role_type=role_type,
        )

        self.assertFalse(self.moe_config.use_all_gather)
        self._assert_deepep_config(moe=True, low_latency=False, internode=False)


class AutoConfigurePPDeepepTest(TestCase):
    def _configs(self, pp_size, dp_size, tp_size, local_world_size, world_rank=0):
        parallel = ParallelismConfig()
        parallel.pp_size = pp_size
        parallel.dp_size = dp_size
        parallel.tp_size = tp_size
        parallel.ep_size = dp_size * tp_size
        parallel.world_size = pp_size * dp_size * tp_size
        parallel.local_world_size = local_world_size
        parallel.world_rank = world_rank
        moe = MoeConfig()
        moe.use_all_gather = False
        return moe, DeepEPConfig(), parallel

    def test_auto_modes_use_stage_size(self):
        # PP stages are either wholly inside a node or span whole nodes.
        cases = (
            (2, 2, 1, 4, False),
            (2, 8, 1, 8, False),
            (2, 16, 1, 8, True),
            (2, 1, 1, 1, False),
        )
        for role in (RoleType.PDFUSION, RoleType.PREFILL, RoleType.DECODE):
            for pp, dp, tp, local, internode in cases:
                with self.subTest(role=role, pp=pp, dp=dp, tp=tp, local=local):
                    moe, explicit, parallel = self._configs(pp, dp, tp, local)
                    auto_configure_deepep(moe, explicit, parallel, role, 321)
                    self.assertEqual(moe.use_deepep_moe, dp * tp > 1)
                    self.assertEqual(
                        moe.use_deepep_low_latency,
                        role == RoleType.DECODE and dp * tp > 1,
                    )
                    self.assertEqual(moe.use_deepep_internode, internode)
                    self.assertEqual(moe.ll_num_max_token, 321)

    def test_auto_modes_use_current_stage_node_span(self):
        # world=24/local=8/pp=4 gives stage groups [0..5], [6..11],
        # [12..17], and [18..23]. Only the middle two cross node boundaries.
        for world_rank, internode in (
            (0, False),
            (6, True),
            (8, True),
            (18, False),
        ):
            with self.subTest(world_rank=world_rank, internode=internode):
                moe, explicit, parallel = self._configs(
                    pp_size=4,
                    dp_size=3,
                    tp_size=2,
                    local_world_size=8,
                    world_rank=world_rank,
                )
                auto_configure_deepep(
                    moe, explicit, parallel, RoleType.PDFUSION, 321
                )
                self.assertTrue(moe.use_deepep_moe)
                self.assertEqual(moe.use_deepep_internode, internode)
                moe.use_deepep_internode = not internode
                finalize_rank_local_deepep_internode(moe, explicit, parallel)
                self.assertEqual(moe.use_deepep_internode, internode)

    def test_local_rank_reconfigures_deepep_after_world_rank_is_set(self):
        configs = SimpleNamespace(
            parallelism_config=SimpleNamespace(pp_size=4, world_rank=0),
            prefill_cp_config=None,
            moe_config=SimpleNamespace(ll_num_max_token=321),
            deep_ep_config=object(),
            role_config=SimpleNamespace(role_type=RoleType.PDFUSION),
        )

        with (
            patch.object(backend_server, "_install_hot_hook_runtime"),
            patch.object(backend_server, "copy_gemm_config"),
            patch.object(
                backend_server,
                "set_parallelism_config",
                side_effect=lambda config, rank, *_: setattr(
                    config, "world_rank", rank
                ),
            ),
            patch.object(
                backend_server,
                "finalize_rank_local_deepep_internode",
                side_effect=RuntimeError("stop after rank-local refresh"),
            ) as refresh,
            self.assertRaisesRegex(RuntimeError, "rank-local refresh"),
        ):
            backend_server.local_rank_start(None, configs, world_rank=6)

        refresh.assert_called_once()
        self.assertEqual(refresh.call_args.args[2].world_rank, 6)

    def test_pp_preserves_explicit_settings(self):
        for field in (
            "use_deepep_moe",
            "use_deepep_low_latency",
            "use_deepep_internode",
            "use_mori_ep",
        ):
            for value in (False, True):
                with self.subTest(field=field, value=value):
                    moe, explicit, parallel = self._configs(2, 8, 1, 8)
                    setattr(explicit, field, value)
                    auto_configure_deepep(moe, explicit, parallel, RoleType.DECODE, 321)
                    finalize_rank_local_deepep_internode(moe, explicit, parallel)
                    self.assertEqual(getattr(moe, field), value)
                    self.assertEqual(moe.ll_num_max_token, 321)

    def test_all_gather_stays_selected(self):
        moe, explicit, parallel = self._configs(2, 2, 1, 2)
        moe.use_all_gather = True
        moe.moe_strategy = "fp8_per_block_pure_dp"
        auto_configure_deepep(moe, explicit, parallel, RoleType.DECODE, 321)
        finalize_rank_local_deepep_internode(moe, explicit, parallel)
        self.assertTrue(moe.use_all_gather)
        self.assertFalse(moe.use_deepep_moe)
        self.assertFalse(moe.use_deepep_low_latency)
        self.assertFalse(moe.use_deepep_internode)
        self.assertEqual(moe.ll_num_max_token, 321)


def _cuda_env(
    test_case,
    capabilities,
    available=True,
    *,
    hip_version=None,
    ppu_home="",
    torch_version="2.11.0+cu130",
    current_device=0,
):
    stack = ExitStack()
    test_case.addCleanup(stack.close)
    env_updates = {}
    if ppu_home:
        env_updates["PPU_HOME"] = ppu_home
    stack.enter_context(patch.dict(os.environ, env_updates, clear=False))
    if not ppu_home and "PPU_HOME" in os.environ:
        stack.enter_context(patch.dict(os.environ, {"PPU_HOME": ""}, clear=False))
    stack.enter_context(
        patch(
            "rtp_llm.device.device_type.torch.cuda.is_available", return_value=available
        )
    )
    stack.enter_context(
        patch("rtp_llm.device.device_type.torch.__version__", torch_version)
    )
    stack.enter_context(
        patch("rtp_llm.device.device_type.torch.version.hip", hip_version)
    )
    stack.enter_context(patch(f"{_TORCH_CUDA}.is_available", return_value=available))
    stack.enter_context(
        patch(f"{_TORCH_CUDA}.device_count", return_value=len(capabilities))
    )
    stack.enter_context(
        patch(f"{_TORCH_CUDA}.current_device", return_value=current_device)
    )
    capability = stack.enter_context(
        patch(
            f"{_TORCH_CUDA}.get_device_capability",
            side_effect=capabilities.__getitem__,
        )
    )
    return stack, capability


class Sm120ParticipatingDeviceTest(TestCase):
    def test_only_sm120_is_rejected(self):
        for capabilities, expected in (
            ([(9, 0), (9, 0)], True),
            ([(10, 0), (10, 0)], True),
            ([(12, 1)], True),
            ([(12, 0), (12, 0)], False),
            ([(9, 0), (12, 0)], False),
        ):
            with self.subTest(capabilities=capabilities):
                stack, _ = _cuda_env(self, capabilities)
                with stack:
                    self.assertEqual(
                        participating_capability_state(
                            SM120_CAPABILITY, len(capabilities)
                        )
                        == "none",
                        expected,
                    )

    def test_devices_outside_local_world_do_not_participate(self):
        # A stray SM120 card excluded by CUDA_VISIBLE_DEVICES must not flip
        # the decision for the participating ranks.
        stack, capability = _cuda_env(self, [(9, 0), (12, 0)])
        with stack:
            self.assertEqual(participating_capability_state(SM120_CAPABILITY, 1), "none")
            self.assertEqual([call.args[0] for call in capability.call_args_list], [0])
        stack, _ = _cuda_env(self, [(9, 0), (12, 0)])
        with stack:
            self.assertEqual(participating_capability_state(SM120_CAPABILITY, 0), "mixed")

    def test_cpu_only_config_parsing_stays_supported(self):
        stack, capability = _cuda_env(self, [], available=False)
        with stack:
            self.assertEqual(participating_capability_state(SM120_CAPABILITY, 4), "none")
            capability.assert_not_called()

    def test_rocm_and_ppu_skip_sm120_capability_gate(self):
        for label, extra in (
            ("rocm_gfx1200", {"hip_version": "6.3.0"}),
            ("ppu", {"ppu_home": "/opt/ppu"}),
        ):
            with self.subTest(vendor=label):
                stack, capability = _cuda_env(self, [(12, 0)] * 4, **extra)
                with stack:
                    self.assertEqual(
                        participating_capability_state(SM120_CAPABILITY, 4), "none"
                    )
                    capability.assert_not_called()

    def test_mixed_host_current_device_is_sm120_isolated_from_participating_devices(
        self,
    ):
        stack, _ = _cuda_env(self, [(9, 0), (12, 0)], current_device=1)
        with stack:
            self.assertTrue(current_device_matches_capability(SM120_CAPABILITY))
            self.assertEqual(participating_capability_state(SM120_CAPABILITY, 1), "none")

        stack, _ = _cuda_env(self, [(9, 0), (12, 0)], current_device=0)
        with stack:
            self.assertFalse(current_device_matches_capability(SM120_CAPABILITY))
            self.assertEqual(
                participating_capability_state(SM120_CAPABILITY, 2), "mixed"
            )

        stack, capability = _cuda_env(
            self, [(12, 0)] * 2, hip_version="6.3.0", current_device=0
        )
        with stack:
            self.assertFalse(current_device_matches_capability(SM120_CAPABILITY))
            capability.assert_not_called()

    def test_participating_capability_state_classifies_none_all_and_mixed(self):
        self.assertEqual(classify_capabilities([(12, 0)], SM120_CAPABILITY), "all")
        for capabilities, local_world_size, expected in (
            ([(9, 0), (10, 0)], 2, "none"),
            ([(12, 0), (12, 0)], 2, "all"),
            ([(10, 0), (12, 0), (10, 0), (12, 0)], 4, "mixed"),
            ([(9, 0), (12, 0)], 1, "none"),
            ([(12, 0), (9, 0)], 1, "all"),
        ):
            with self.subTest(
                capabilities=capabilities, local_world_size=local_world_size
            ):
                stack, _ = _cuda_env(self, capabilities)
                with stack:
                    self.assertEqual(
                        participating_capability_state(
                            SM120_CAPABILITY, local_world_size
                        ),
                        expected,
                    )

        stack, _ = _cuda_env(self, [], available=False)
        with stack:
            self.assertEqual(
                participating_capability_state(SM120_CAPABILITY, 4), "none"
            )
        stack, _ = _cuda_env(self, [(12, 0)] * 2, hip_version="6.3.0")
        with stack:
            self.assertEqual(
                participating_capability_state(SM120_CAPABILITY, 2), "none"
            )
        stack, _ = _cuda_env(self, [(12, 0)] * 2, ppu_home="/opt/ppu")
        with stack:
            self.assertEqual(
                participating_capability_state(SM120_CAPABILITY, 2), "none"
            )

    def test_device_cuda_capability_handles_non_cuda_and_numeric_devices(self):
        import torch

        stack, capability = _cuda_env(self, [(9, 0), (12, 0)], current_device=0)
        with stack:
            self.assertIsNone(device_cuda_capability(torch.device("cpu")))
            self.assertIsNone(device_cuda_capability("cpu"))
            capability.assert_not_called()
            self.assertEqual(device_cuda_capability("1"), (12, 0))
            self.assertEqual(device_cuda_capability(torch.device("cuda", 0)), (9, 0))


class Sm120AutoConfigureGateTest(TestCase):
    @staticmethod
    def _parallel(world_size, tp_size, ep_size, local_world_size, dp_size=1):
        config = ParallelismConfig()
        config.world_size = world_size
        config.tp_size = tp_size
        config.ep_size = ep_size
        config.dp_size = dp_size
        config.local_world_size = local_world_size
        return config

    def _configure(
        self,
        capabilities,
        parallel,
        role_type,
        deep_ep_config=None,
    ):
        moe_config = MoeConfig()
        moe_config.use_all_gather = False
        stack, capability = _cuda_env(self, capabilities)
        with stack:
            auto_configure_deepep(
                moe_config,
                deep_ep_config or DeepEPConfig(),
                parallel,
                role_type,
            )
        return moe_config, capability

    def test_sm120_model_workers_disable_automatic_deepep(self):
        parallel = self._parallel(
            world_size=8, tp_size=2, ep_size=4, local_world_size=8, dp_size=4
        )
        for role in (RoleType.PREFILL, RoleType.DECODE, RoleType.PDFUSION):
            with self.subTest(role=role):
                moe_config, _ = self._configure([(12, 0)] * 8, parallel, role)
                self.assertFalse(moe_config.use_deepep_moe)
                self.assertFalse(moe_config.use_deepep_low_latency)
                self.assertFalse(moe_config.use_deepep_internode)

    def test_supported_architectures_keep_automatic_selection(self):
        parallel = self._parallel(
            world_size=8, tp_size=2, ep_size=4, local_world_size=8, dp_size=4
        )
        for capability in ((9, 0), (10, 0), (12, 1)):
            with self.subTest(capability=capability):
                moe_config, _ = self._configure(
                    [capability] * 8, parallel, RoleType.DECODE
                )
                self.assertTrue(moe_config.use_deepep_moe)
                self.assertTrue(moe_config.use_deepep_low_latency)
                self.assertFalse(moe_config.use_deepep_internode)

    def test_sm120_gate_disables_automatic_deepep_for_any_ep_worker(self):
        parallel = self._parallel(
            world_size=2, tp_size=2, ep_size=2, local_world_size=2, dp_size=2
        )
        moe_config, capability = self._configure(
            [(12, 0)] * 2, parallel, RoleType.DECODE
        )
        self.assertFalse(moe_config.use_deepep_moe)
        self.assertFalse(moe_config.use_deepep_low_latency)
        self.assertFalse(moe_config.use_deepep_internode)
        self.assertEqual(capability.call_count, 2)

    def test_pipeline_parallel_keeps_main_defaults(self):
        parallel = self._parallel(
            world_size=8, tp_size=2, ep_size=2, local_world_size=8, dp_size=2
        )
        parallel.pp_size = 2
        moe_config, capability = self._configure(
            [(12, 0)] * 2, parallel, RoleType.DECODE
        )
        self.assertTrue(moe_config.use_deepep_moe)
        self.assertTrue(moe_config.use_deepep_low_latency)
        self.assertFalse(moe_config.use_deepep_internode)
        capability.assert_not_called()

    def test_dense_topology_never_probes_architecture(self):
        # ep_size == 1 has no DeepEP path on any architecture; the gate must
        # not consume the device probe for dense/nonPP-shaped topologies.
        parallel = self._parallel(
            world_size=8, tp_size=2, ep_size=1, local_world_size=8, dp_size=8
        )
        moe_config, capability = self._configure(
            [(12, 0)] * 8, parallel, RoleType.DECODE
        )
        self.assertTrue(moe_config.use_deepep_moe)
        capability.assert_not_called()

    def test_unnormalized_ep_zero_keeps_main_behavior(self):
        # device_base.py invokes this before set_parallelism_config normalizes
        # ep_size; raw values must flow to the automatic path without probing.
        for capability in ((9, 0), (12, 0)):
            with self.subTest(capability=capability):
                parallel = self._parallel(
                    world_size=2, tp_size=2, ep_size=0, local_world_size=2
                )
                moe_config, probe = self._configure(
                    [capability], parallel, RoleType.DECODE
                )
                self.assertTrue(moe_config.use_deepep_moe)
                self.assertTrue(moe_config.use_deepep_low_latency)
                self.assertFalse(moe_config.use_deepep_internode)
                probe.assert_not_called()

    def test_control_roles_skip_the_gate(self):
        parallel = self._parallel(
            world_size=2, tp_size=1, ep_size=2, local_world_size=2, dp_size=2
        )
        moe_config, capability = self._configure(
            [(12, 0)] * 2, parallel, RoleType.FRONTEND
        )
        self.assertFalse(moe_config.use_deepep_moe)
        capability.assert_not_called()

    def test_explicit_user_selection_bypasses_the_gate(self):
        parallel = self._parallel(
            world_size=8, tp_size=2, ep_size=4, local_world_size=8, dp_size=4
        )
        deep_ep_config = DeepEPConfig()
        deep_ep_config.use_deepep_moe = True
        moe_config, capability = self._configure(
            [(12, 0)] * 8, parallel, RoleType.DECODE, deep_ep_config
        )
        self.assertTrue(moe_config.use_deepep_moe)
        capability.assert_not_called()

    def test_mixed_sm120_and_non_sm120_disables_auto_deepep_and_defers_to_moe_preflight(
        self,
    ):
        parallel = self._parallel(
            world_size=4, tp_size=1, ep_size=4, local_world_size=4, dp_size=4
        )
        moe_config, capability = self._configure(
            [(10, 0), (12, 0), (10, 0), (12, 0)], parallel, RoleType.DECODE
        )
        self.assertFalse(moe_config.use_deepep_moe)
        self.assertFalse(moe_config.use_deepep_low_latency)
        self.assertFalse(moe_config.use_deepep_internode)
        self.assertEqual(capability.call_count, 4)


if __name__ == "__main__":
    main()
