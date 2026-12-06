"""Exercise CudaGraphRunner agreed DP/EP decode bucket selection and tail zeroing."""

import unittest

import torch

from rtp_llm.cpp.cuda_graph.tests import cuda_graph_tagged_cache_test as fixtures
from rtp_llm.cpp.cuda_graph.tests.libtest_cuda_graph_runner import CudaGraphRunner
from rtp_llm.models_py.model_desc.block_map import get_primary_attention_inputs
from rtp_llm.ops.compute_ops import (
    DecodeExecution,
    DecodeExecutionMode,
    DecodeExecutionPhase,
    PyModelOutputs,
)

HIDDEN_SIZE = 4


class AgreedDecodeProbeModel:
    """Capture-safe model recording buffer views and returning live validity sums."""

    def __init__(self, expected_tokens_per_request: int | None = None) -> None:
        self.expected_tokens_per_request = expected_tokens_per_request
        self.shapes: set[tuple[int, int]] = set()
        self.captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
        return None

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return self.expected_tokens_per_request is not None

    def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
        rows = inputs.input_ids.numel()
        metadata = get_primary_attention_inputs(inputs)
        batch = metadata.input_lengths_device.numel()
        self.shapes.add((rows, batch))
        self.captured[rows] = (inputs.decode_row_validity, inputs.input_hiddens)
        validity_sum = inputs.decode_row_validity.to(torch.bfloat16).sum().reshape(1, 1)
        hidden_sum = inputs.input_hiddens.reshape(rows, -1).sum(dim=-1, keepdim=True)
        out = validity_sum.expand(rows, HIDDEN_SIZE) + (hidden_sum * 0.0)
        return PyModelOutputs(out)


class CudaGraphAgreedDecodeTest(unittest.TestCase):
    def test_agreed_target_decode_selection_and_validity_tail_zero_padding(self):
        torch.cuda.set_device(0)
        model = AgreedDecodeProbeModel()
        runner = CudaGraphRunner()
        runner.init_decode(
            model,
            HIDDEN_SIZE,
            64,
            1,
            [1, 2, 4],
            ["full"],
            agreed_decode_phase=DecodeExecutionPhase.TARGET,
        )

        # Prime bucket 4 with all-True validity so stale tail bits would leak if not zeroed.
        prime = fixtures._build_decode_inputs(["full"], {"full": 1}, batch_size=4)
        prime.attention_inputs = get_primary_attention_inputs(prime)
        prime.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, 4, 1
        )
        prime.decode_row_validity = torch.ones((4,), dtype=torch.bool, device="cuda")
        self.assertTrue(runner.canRun(prime))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4)
        prime_out = runner.forward(prime).hidden_states.clone()
        torch.cuda.synchronize()
        self.assertEqual(float(prime_out[0, 0]), 4.0)

        # Replay batch 1 using the agreed bucket 4; lanes [1:] must be cleared to False.
        replay = fixtures._build_decode_inputs(["full"], {"full": 1}, batch_size=1)
        replay.attention_inputs = get_primary_attention_inputs(replay)
        replay.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, 4, 1
        )
        replay.decode_row_validity = torch.ones((1,), dtype=torch.bool, device="cuda")
        self.assertTrue(runner.canRun(replay))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4)
        out = runner.forward(replay).hidden_states.clone()
        torch.cuda.synchronize()
        self.assertEqual(float(out[0, 0]), 1.0)
        captured_validity, _ = model.captured[4]
        self.assertEqual(captured_validity.tolist(), [True, False, False, False])

        # canRun must reject eager decisions, mismatched phase/width/bucket, and invalid masks.
        bad_decisions = (
            None,
            DecodeExecution(
                DecodeExecutionMode.EAGER, DecodeExecutionPhase.TARGET, 4, 1
            ),
            DecodeExecution(
                DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET_VERIFY, 4, 1
            ),
            DecodeExecution(
                DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, 4, 2
            ),
            DecodeExecution(
                DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, 3, 1
            ),
        )
        for decision in bad_decisions:
            replay.decode_execution = decision
            self.assertFalse(runner.canRun(replay))

        # bucket < batch (batch=2 with agreed bucket=1)
        batch2 = fixtures._build_decode_inputs(["full"], {"full": 1}, batch_size=2)
        batch2.attention_inputs = get_primary_attention_inputs(batch2)
        batch2.decode_row_validity = torch.ones((2,), dtype=torch.bool, device="cuda")
        batch2.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, 1, 1
        )
        self.assertFalse(runner.canRun(batch2))

        # empty or wrong-length decode_row_validity
        replay.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, 4, 1
        )
        replay.decode_row_validity = torch.ones((2,), dtype=torch.bool, device="cuda")
        self.assertFalse(runner.canRun(replay))
        replay.decode_row_validity = torch.empty((0,), dtype=torch.bool, device="cuda")
        self.assertFalse(runner.canRun(replay))

    def test_agreed_target_verify_checks_width_and_zeros_tail_validity(self):
        torch.cuda.set_device(0)
        width = 3
        model = AgreedDecodeProbeModel()
        runner = CudaGraphRunner()
        runner.init_decode(
            model,
            HIDDEN_SIZE,
            64,
            1,
            [1, 4],
            ["full"],
            is_target_verify=True,
            num_tokens_per_bs=width,
            agreed_decode_phase=DecodeExecutionPhase.TARGET_VERIFY,
        )

        prime = fixtures._build_target_verify_inputs(
            ["full"], {"full": 1}, batch_size=4, query_len=width, prefix_len=1
        )
        prime.attention_inputs = get_primary_attention_inputs(prime)
        prime.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET_VERIFY, 4, width
        )
        prime.decode_row_validity = torch.ones(
            (4 * width,), dtype=torch.bool, device="cuda"
        )
        self.assertTrue(runner.canRun(prime))
        runner.forward(prime)
        torch.cuda.synchronize()

        replay = fixtures._build_target_verify_inputs(
            ["full"], {"full": 1}, batch_size=1, query_len=width, prefix_len=1
        )
        replay.attention_inputs = get_primary_attention_inputs(replay)
        replay.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET_VERIFY, 4, width
        )
        replay.decode_row_validity = torch.ones(
            (width,), dtype=torch.bool, device="cuda"
        )
        self.assertTrue(runner.canRun(replay))
        out = runner.forward(replay).hidden_states.clone()
        torch.cuda.synchronize()
        self.assertEqual(float(out[0, 0]), float(width))
        captured_validity, _ = model.captured[4 * width]
        self.assertEqual(
            captured_validity.tolist(), [True] * width + [False] * (3 * width)
        )

        # Mismatched query length != num_tokens_per_bs must be rejected.
        bad_len = fixtures._build_target_verify_inputs(
            ["full"], {"full": 1}, batch_size=1, query_len=2, prefix_len=1
        )
        bad_len.attention_inputs = get_primary_attention_inputs(bad_len)
        bad_len.decode_execution = replay.decode_execution
        bad_len.decode_row_validity = torch.ones((2,), dtype=torch.bool, device="cuda")
        self.assertFalse(runner.canRun(bad_len))

        # Prefill/verify inputs with CUDA-resident input_lengths must fail closed
        # unless uniform_verify_lengths certifies equal per-request widths.
        for raw_lengths in ([3, 3], [1, 5]):
            gpu_len = fixtures._build_target_verify_inputs(
                ["full"], {"full": 1}, batch_size=2, query_len=width, prefix_len=1
            )
            gpu_len.attention_inputs = get_primary_attention_inputs(gpu_len)
            gpu_len.attention_inputs.input_lengths = torch.tensor(
                raw_lengths, dtype=torch.int32, device="cuda"
            )
            gpu_len.decode_execution = replay.decode_execution
            gpu_len.decode_row_validity = torch.ones(
                (2 * width,), dtype=torch.bool, device="cuda"
            )
            self.assertFalse(runner.canRun(gpu_len))

        gpu_uniform = fixtures._build_target_verify_inputs(
            ["full"], {"full": 1}, batch_size=2, query_len=width, prefix_len=1
        )
        gpu_uniform.attention_inputs = get_primary_attention_inputs(gpu_uniform)
        gpu_uniform.attention_inputs.input_lengths = torch.full(
            (2,), width, dtype=torch.int32, device="cuda"
        )
        gpu_uniform.attention_inputs.uniform_verify_lengths = True
        gpu_uniform.decode_execution = replay.decode_execution
        gpu_uniform.decode_row_validity = torch.ones(
            (2 * width,), dtype=torch.bool, device="cuda"
        )
        self.assertTrue(runner.canRun(gpu_uniform))
        out = runner.forward(gpu_uniform).hidden_states.clone()
        torch.cuda.synchronize()
        self.assertEqual(float(out[0, 0]), float(2 * width))

        bad_gpu_len = fixtures._build_target_verify_inputs(
            ["full"], {"full": 1}, batch_size=1, query_len=2, prefix_len=1
        )
        bad_gpu_len.attention_inputs = get_primary_attention_inputs(bad_gpu_len)
        bad_gpu_len.attention_inputs.input_lengths = torch.full(
            (1,), 2, dtype=torch.int32, device="cuda"
        )
        bad_gpu_len.attention_inputs.uniform_verify_lengths = True
        bad_gpu_len.decode_execution = replay.decode_execution
        bad_gpu_len.decode_row_validity = torch.ones(
            (2,), dtype=torch.bool, device="cuda"
        )
        self.assertFalse(runner.canRun(bad_gpu_len))

    def test_agreed_mtp_draft_scales_capture_range_and_zeros_hidden_tail(self):
        torch.cuda.set_device(0)
        lanes, hc_mult = 3, 2
        model = AgreedDecodeProbeModel(expected_tokens_per_request=lanes)
        runner = CudaGraphRunner()
        runner.init_mtp_draft_prefill(
            model,
            4,
            HIDDEN_SIZE,
            lanes,
            hc_mult,
            decode_capture_batch_sizes=[1, 4],
            agreed_decode_phase=DecodeExecutionPhase.MTP_DRAFT,
        )
        self.assertEqual(model.shapes, {(lanes, 1), (4 * lanes, 4)})

        # Prime bucket 4 with non-zero input_hiddens and all-True decode_row_validity.
        prime = fixtures._build_prefill_inputs(["full"], {"full": 1}, [lanes] * 4)
        prime.attention_inputs = get_primary_attention_inputs(prime)
        prime.combo_position_ids = torch.arange(
            4 * lanes, device="cuda", dtype=torch.int32
        )
        prime.input_hiddens = torch.full(
            (4 * lanes, hc_mult * HIDDEN_SIZE),
            5.0,
            dtype=torch.bfloat16,
            device="cuda",
        )
        prime.decode_row_validity = torch.ones(
            (4 * lanes,), dtype=torch.bool, device="cuda"
        )
        prime.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.MTP_DRAFT, 4, lanes
        )
        self.assertTrue(runner.canRun(prime))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4 * lanes)
        runner.forward(prime)
        torch.cuda.synchronize()

        # Replay batch 1 into bucket 4: both validity[3:] and input_hiddens[3:] must be zeroed.
        replay = fixtures._build_prefill_inputs(["full"], {"full": 1}, [lanes])
        replay.attention_inputs = get_primary_attention_inputs(replay)
        replay.combo_position_ids = torch.arange(
            lanes, device="cuda", dtype=torch.int32
        )
        replay.input_hiddens = torch.full(
            (lanes, hc_mult * HIDDEN_SIZE),
            2.0,
            dtype=torch.bfloat16,
            device="cuda",
        )
        replay.decode_row_validity = torch.ones(
            (lanes,), dtype=torch.bool, device="cuda"
        )
        replay.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.MTP_DRAFT, 4, lanes
        )
        self.assertTrue(runner.canRun(replay))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4 * lanes)
        out = runner.forward(replay).hidden_states.clone()
        torch.cuda.synchronize()
        self.assertEqual(float(out[0, 0]), float(lanes))
        captured_validity, captured_hiddens = model.captured[4 * lanes]
        self.assertEqual(
            captured_validity.tolist(), [True] * lanes + [False] * (3 * lanes)
        )
        self.assertTrue(torch.all(captured_hiddens[:lanes] == 2.0))
        self.assertTrue(torch.all(captured_hiddens[lanes:] == 0.0))

        # CUDA-resident input_lengths require uniform_verify_lengths on agreed MTP draft too.
        gpu_mtp = fixtures._build_prefill_inputs(["full"], {"full": 1}, [lanes])
        gpu_mtp.attention_inputs = get_primary_attention_inputs(gpu_mtp)
        gpu_mtp.attention_inputs.input_lengths = torch.full(
            (1,), lanes, dtype=torch.int32, device="cuda"
        )
        gpu_mtp.combo_position_ids = torch.arange(
            lanes, device="cuda", dtype=torch.int32
        )
        gpu_mtp.input_hiddens = torch.full(
            (lanes, hc_mult * HIDDEN_SIZE),
            2.0,
            dtype=torch.bfloat16,
            device="cuda",
        )
        gpu_mtp.decode_row_validity = torch.ones(
            (lanes,), dtype=torch.bool, device="cuda"
        )
        gpu_mtp.decode_execution = DecodeExecution(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.MTP_DRAFT, 4, lanes
        )
        gpu_mtp.attention_inputs.uniform_verify_lengths = False
        self.assertFalse(runner.canRun(gpu_mtp))
        gpu_mtp.attention_inputs.uniform_verify_lengths = True
        self.assertTrue(runner.canRun(gpu_mtp))

        # Agreed MTP_DRAFT requires non-empty input_hiddens once bucket 4 captured them.
        replay.input_hiddens = torch.empty((0,), dtype=torch.bfloat16, device="cuda")
        self.assertFalse(runner.canRun(replay))

    def test_agreed_mtp_rejects_malformed_input_hiddens_layouts(self):
        torch.cuda.set_device(0)
        lanes, hc_mult = 3, 2
        for phase in (DecodeExecutionPhase.MTP_DRAFT, DecodeExecutionPhase.MTP_COMMIT):
            with self.subTest(phase=phase):
                model = AgreedDecodeProbeModel(expected_tokens_per_request=lanes)
                runner = CudaGraphRunner()
                runner.init_mtp_draft_prefill(
                    model,
                    4,
                    HIDDEN_SIZE,
                    lanes,
                    hc_mult,
                    decode_capture_batch_sizes=[1, 4],
                    agreed_decode_phase=phase,
                )
                replay = fixtures._build_prefill_inputs(["full"], {"full": 1}, [lanes])
                replay.attention_inputs = get_primary_attention_inputs(replay)
                replay.combo_position_ids = torch.arange(
                    lanes, device="cuda", dtype=torch.int32
                )
                replay.decode_row_validity = torch.ones(
                    (lanes,), dtype=torch.bool, device="cuda"
                )
                replay.decode_execution = DecodeExecution(
                    DecodeExecutionMode.GRAPH, phase, 4, lanes
                )

                good = torch.full(
                    (lanes, hc_mult * HIDDEN_SIZE),
                    1.0,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                replay.input_hiddens = good
                self.assertTrue(runner.canRun(replay))

                bad_layouts = {
                    "wrong_rows": torch.empty(
                        (lanes + 1, hc_mult * HIDDEN_SIZE),
                        dtype=torch.bfloat16,
                        device="cuda",
                    ),
                    "wrong_width": torch.empty(
                        (lanes, hc_mult * HIDDEN_SIZE - 1),
                        dtype=torch.bfloat16,
                        device="cuda",
                    ),
                    "noncontiguous": torch.empty(
                        (lanes, hc_mult * HIDDEN_SIZE * 2),
                        dtype=torch.bfloat16,
                        device="cuda",
                    )[:, ::2],
                    "wrong_dtype": good.float(),
                    "wrong_device": good.cpu(),
                    "wrong_ndim": good.view(1, lanes, hc_mult * HIDDEN_SIZE),
                }
                for label, bad_hidden in bad_layouts.items():
                    with self.subTest(layout=label):
                        replay.input_hiddens = bad_hidden
                        self.assertFalse(runner.canRun(replay))

    def test_request_lanes_hook_supports_bool_attribute_and_method(self):
        torch.cuda.set_device(0)
        lanes, hc_mult = 3, 2

        class _BoolAttrModel(AgreedDecodeProbeModel):
            def __init__(self, flag: bool) -> None:
                super().__init__(expected_tokens_per_request=lanes if flag else None)
                self.cuda_graph_draft_prefill_uses_request_lanes = flag

        attr_true_runner = CudaGraphRunner()
        attr_true_model = _BoolAttrModel(True)
        attr_true_runner.init_mtp_draft_prefill(
            attr_true_model,
            4,
            HIDDEN_SIZE,
            lanes,
            hc_mult,
            decode_capture_batch_sizes=[1, 4],
            agreed_decode_phase=DecodeExecutionPhase.MTP_DRAFT,
        )
        self.assertEqual(attr_true_model.shapes, {(lanes, 1), (4 * lanes, 4)})

        for candidate in (
            _BoolAttrModel(False),
            AgreedDecodeProbeModel(expected_tokens_per_request=None),
        ):
            bad_runner = CudaGraphRunner()
            with self.assertRaisesRegex(RuntimeError, "fixed request-lane geometry"):
                bad_runner.init_mtp_draft_prefill(
                    candidate,
                    4,
                    HIDDEN_SIZE,
                    lanes,
                    hc_mult,
                    decode_capture_batch_sizes=[1, 4],
                    agreed_decode_phase=DecodeExecutionPhase.MTP_DRAFT,
                )


if __name__ == "__main__":
    unittest.main()
