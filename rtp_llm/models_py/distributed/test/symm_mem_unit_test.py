import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rtp_llm.models_py.distributed import collective_torch as collective
from rtp_llm.models_py.distributed import symm_mem


class SymmMemConfigurationTest(unittest.TestCase):
    def tearDown(self) -> None:
        symm_mem._symm_mem_comm = None

    def test_custom_ar_is_pinned_disabled_communicator_never_constructed(self) -> None:
        sentinel = object()
        symm_mem._symm_mem_comm = sentinel
        with patch.object(
            symm_mem,
            "TorchSymmMemCommunicator",
            side_effect=AssertionError("communicator must not be constructed"),
        ):
            self.assertIsNone(symm_mem.init_symm_mem_communicator(object()))
            self.assertIsNone(symm_mem.get_symm_mem_communicator())

    def test_collective_init_calls_symm_mem_without_custom_ar_config(self) -> None:
        world_group = object()
        communicator_module = MagicMock()
        config = SimpleNamespace(
            world_rank=0, world_size=2, tp_size=2, dp_size=1, pp_size=1
        )

        group_namespace = SimpleNamespace(WORLD=world_group)
        with patch.object(
            collective.torch.distributed, "group", group_namespace
        ), patch.object(collective.torch.distributed, "new_group"), patch.object(
            collective.torch.distributed, "barrier"
        ), patch.dict(
            collective._group_map, {}, clear=True
        ), patch.object(
            collective, "_get_symm_mem", return_value=communicator_module
        ):
            collective._create_process_groups(
                config,
                "nccl",
                None,
            )

        communicator_module.init_symm_mem_communicator.assert_called_once_with(
            world_group,
        )

    def test_unlisted_architecture_votes_to_fall_back_before_allocation(self) -> None:
        group = object()
        for capability in (8, 12, 99):
            with self.subTest(capability=capability), patch.object(
                symm_mem, "torch_symm_mem_available", True
            ), patch.object(symm_mem.torch.cuda, "set_device"), patch.object(
                symm_mem.torch.cuda,
                "get_device_capability",
                return_value=(capability, 0),
            ), patch.object(
                symm_mem.dist, "get_rank", return_value=0
            ), patch.object(
                symm_mem.dist, "get_world_size", return_value=2
            ), patch.object(
                symm_mem, "_agree_across_group", return_value=False
            ) as agree, patch.object(
                symm_mem.torch_symm_mem, "empty"
            ) as allocate, patch.object(
                symm_mem.torch_symm_mem, "rendezvous"
            ) as rendezvous:
                comm = symm_mem.TorchSymmMemCommunicator(group, 0)
                self.assertTrue(comm.disabled)
                self.assertIsNone(comm.buffer)
                agree.assert_called_once_with(group, False, "alloc")
                allocate.assert_not_called()
                rendezvous.assert_not_called()

    def test_cc10_tp2_tp4_allows_two_shot_when_multicast_ptr_is_zero(self) -> None:
        import torch

        group = SimpleNamespace(group_name="tp_group")
        shard = torch.empty((4, 5120), dtype=torch.bfloat16)

        for world_size in (2, 4):
            with (
                self.subTest(world_size=world_size),
                patch.object(symm_mem, "torch_symm_mem_available", True),
                patch.object(symm_mem.torch.cuda, "set_device"),
                patch.object(
                    symm_mem.torch.cuda,
                    "get_device_capability",
                    return_value=(10, 0),
                ),
                patch.object(symm_mem.dist, "get_rank", return_value=0),
                patch.object(symm_mem.dist, "get_world_size", return_value=world_size),
                patch.object(
                    symm_mem, "_agree_across_group", return_value=True
                ) as agree,
                patch.object(
                    symm_mem.torch_symm_mem, "empty", return_value=torch.empty(16)
                ),
                patch.object(
                    symm_mem.torch_symm_mem,
                    "rendezvous",
                    return_value=SimpleNamespace(multicast_ptr=0),
                ),
            ):
                comm = symm_mem.TorchSymmMemCommunicator(group, 0)
                self.assertFalse(comm.disabled)
                self.assertFalse(comm._supports_multicast)
                self.assertFalse(comm.should_torch_symm_mem_allgather(shard))
                agree.assert_any_call(group, True, "rendezvous")

        # TP=8 on CC 10 still uses multimem, so multicast_ptr == 0 disables it.
        with (
            patch.object(symm_mem, "torch_symm_mem_available", True),
            patch.object(symm_mem.torch.cuda, "set_device"),
            patch.object(
                symm_mem.torch.cuda,
                "get_device_capability",
                return_value=(10, 0),
            ),
            patch.object(symm_mem.dist, "get_rank", return_value=0),
            patch.object(symm_mem.dist, "get_world_size", return_value=8),
            patch.object(
                symm_mem, "_agree_across_group", side_effect=[True, False]
            ) as agree,
            patch.object(
                symm_mem.torch_symm_mem, "empty", return_value=torch.empty(16)
            ),
            patch.object(
                symm_mem.torch_symm_mem,
                "rendezvous",
                return_value=SimpleNamespace(multicast_ptr=0),
            ),
        ):
            comm = symm_mem.TorchSymmMemCommunicator(group, 0)
            self.assertTrue(comm.disabled)
            agree.assert_any_call(group, False, "rendezvous")


if __name__ == "__main__":
    unittest.main()
