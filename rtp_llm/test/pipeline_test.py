import asyncio
import unittest
from typing import List
from unittest.mock import AsyncMock, patch

import torch

from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.frontend.tokenizer_factory.tokenizer_utils import DecodingState
from rtp_llm.frontend.tokenizer_factory.tokenizers.base_tokenizer import BaseTokenizer
from rtp_llm.ops import PDSepConfig, SpecialTokens
from rtp_llm.pipeline.pipeline import Pipeline
from rtp_llm.utils.base_model_datatypes import (
    BatchedTerminalOutputs,
    GenerateOutput,
    GenerateOutputs,
    GenerateResponse,
)


class MockTokenizer(BaseTokenizer):
    """Mock tokenizer for testing purposes"""

    def __init__(self):
        # Don't call super().__init__ to avoid loading real tokenizer
        self._vocab_size = 1000
        self._eos_token_id = 0
        self._special_tokens = {}

    @property
    def vocab_size(self):
        return self._vocab_size

    @property
    def eos_token_id(self):
        return self._eos_token_id

    def batch_decode(self, token_ids, **kwargs):
        # Simple mock implementation
        results = []
        for seq in token_ids:
            # Convert token ids to simple string representation
            text = "".join([chr(ord("A") + (int(token_id) % 26)) for token_id in seq])
            results.append(text)
        return results

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        # Simple mock implementation
        if isinstance(ids, int):
            return str(ids)
        return [str(token_id) for token_id in ids]

    def convert_tokens_to_string(self, tokens):
        # Simple mock implementation
        return "".join(tokens)

    @property
    def is_fast(self):
        return True

    def get_added_vocab(self):
        return {}


class PipelineDecodeTest(unittest.TestCase):

    def test_batched_terminal_matches_legacy_without_materializing_rows(self):
        from unittest.mock import patch

        from rtp_llm.frontend.frontend_worker import FrontendWorker

        ids = torch.tensor([[[1, 2, 0]], [[3, 4, 5]], [[0, 0, 0]]], dtype=torch.int32)
        self.pipeline._special_tokens.eos_token_id = 0
        legacy = GenerateOutputs(
            [GenerateOutput(output_ids=row, finished=True) for row in ids]
        )
        batch = GenerateOutputs(BatchedTerminalOutputs(ids, torch.tensor([[9]])))
        for ignore_eos in [False, True]:
            for print_stop_words in [False, True]:
                config = GenerateConfig(
                    num_beams=3,
                    num_return_sequences=3,
                    aux_info=False,
                    ignore_eos=ignore_eos,
                    print_stop_words=print_stop_words,
                    out_prefix="prefix:",
                    stop_words_str=["E"],
                    stop_words_list=[[2]],
                )
                args = (config, legacy, ["E"], ["E"], [[2]], [[2]], [])
                expected = self.pipeline.decode_non_incremental_tokens(*args)
                with patch.object(
                    BatchedTerminalOutputs,
                    "__getitem__",
                    side_effect=AssertionError("materialized"),
                ):
                    actual = self.pipeline.decode_non_incremental_tokens(
                        config, batch, *args[2:]
                    )
                    response = FrontendWorker.__new__(
                        FrontendWorker
                    )._format_response_new(GenerateResponse(batch, actual[0]), config)
                self.assertEqual(expected, actual)
                self.assertTrue(response.finished)
                self.assertEqual(response.response, expected[0])

    def setUp(self):
        """Set up test fixtures"""
        # Create a mock model config
        # Create mock tokenizer
        self.tokenizer = MockTokenizer()

        # Create pipeline instance
        self.pipeline = Pipeline(
            special_tokens=SpecialTokens(),
            pd_sep_config=PDSepConfig(),
            addresses=[],
            max_seq_len=1000,
            seq_size_per_block=1,
            tokenizer=self.tokenizer,
            sp_config=None,
            mm_related_params=None,
        )

    def test_decode_non_incremental_tokens_basic(self):
        """Test basic functionality of decode_non_incremental_tokens"""
        # Create generate config
        generate_config = GenerateConfig(
            stop_words_str=[],
            stop_words_list=[],
            skip_special_tokens=True,
            ignore_eos=False,
        )

        # Create generate outputs with simple token IDs
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1, 2, 3]], dtype=torch.int32), finished=True
        )
        generate_outputs = GenerateOutputs([output1])

        # Call the method
        final_texts, output_lens, output_tokens_list = (
            self.pipeline.decode_non_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                ouput_tokens_list=[],
            )
        )

        # Assertions
        self.assertEqual(len(final_texts), 1)
        self.assertEqual(output_lens, [3])
        self.assertEqual(len(output_tokens_list), 1)

    def test_codebook_stream_ignores_stops_without_mutating_request(self):
        for codebook_mode, expected_text in [(False, "K"), (True, "KUE")]:
            with self.subTest(codebook_mode=codebook_mode):
                self.pipeline.codebook_mode = codebook_mode
                self.pipeline._special_tokens.eos_token_id = 0
                config = GenerateConfig(
                    max_new_tokens=3,
                    is_streaming=False,
                    aux_info=False,
                    stop_words_list=[[30]],
                    stop_words_str=["U"],
                )
                captured = []

                async def enqueue(request):
                    captured.append(request.generate_config)

                    async def outputs():
                        yield GenerateOutputs(
                            [
                                GenerateOutput(
                                    output_ids=torch.tensor(
                                        [[10, 20, 30]], dtype=torch.int32
                                    ),
                                    finished=True,
                                )
                            ]
                        )

                    return outputs()

                async def collect():
                    return [
                        response
                        async for response in self.pipeline.generate_stream(
                            1, [8, 9], [], config
                        )
                    ]

                with patch.object(
                    self.pipeline.backend_rpc_server_visitor,
                    "enqueue",
                    side_effect=enqueue,
                ):
                    responses = asyncio.run(collect())
                self.assertEqual(responses[-1].generate_texts, [expected_text])
                self.assertEqual(
                    captured[0].stop_words_list, [] if codebook_mode else [[30]]
                )
                self.assertEqual(
                    captured[0].stop_words_str, [] if codebook_mode else ["U"]
                )
                self.assertEqual(config.stop_words_list, [[30]])
                self.assertEqual(config.stop_words_str, ["U"])

    def test_codebook_batch_ignores_stop_words(self):
        self.pipeline.codebook_mode = True
        self.pipeline._special_tokens.eos_token_id = 0
        config = GenerateConfig(
            aux_info=False, stop_words_list=[[30]], stop_words_str=["U"]
        )
        outputs = GenerateOutputs(
            [
                GenerateOutput(
                    output_ids=torch.tensor([[10, 20, 30]], dtype=torch.int32),
                    finished=True,
                )
            ]
        )
        batch_enqueue = AsyncMock(return_value=[outputs])
        with (
            patch.object(self.pipeline, "create_generate_config", return_value=config),
            patch.object(type(self.tokenizer), "__len__", return_value=1000),
            patch.object(self.tokenizer, "encode", return_value=[8, 9]),
            patch.object(
                self.pipeline.backend_rpc_server_visitor, "batch_enqueue", batch_enqueue
            ),
        ):
            responses = asyncio.run(self.pipeline.batch_infer(["prompt"], 1, {}))
        self.assertEqual(responses[0].generate_texts, ["KUE"])
        request = batch_enqueue.call_args.args[0][0]
        self.assertEqual(request.generate_config.stop_words_list, [])
        self.assertEqual(request.generate_config.stop_words_str, [])
        self.assertEqual(config.stop_words_list, [[30]])

    def test_decode_non_incremental_tokens_with_stop_words(self):
        """Test decode_non_incremental_tokens with stop words"""
        # Create generate config with stop words
        generate_config = GenerateConfig(
            stop_words_str=["C"],
            stop_words_list=[],
            print_stop_words=False,
            skip_special_tokens=True,
            ignore_eos=False,
        )

        # Create generate outputs
        output1 = GenerateOutput(
            output_ids=torch.tensor(
                [[1, 2, 3, 4, 5]], dtype=torch.int32
            ),  # A, B, C, D, E
            finished=True,
        )
        generate_outputs = GenerateOutputs([output1])

        # Call the method
        final_texts, output_lens, output_tokens_list = (
            self.pipeline.decode_non_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=["C"],
                stop_word_str_slices=["C"],
                stop_word_ids=[],
                stop_word_id_slices=[],
                ouput_tokens_list=[],
            )
        )

        # Assertions
        self.assertEqual(len(final_texts), 1)
        # Should be truncated at "C" -> "AB"
        # Note: Actual result depends on mock tokenizer implementation
        self.assertEqual(output_lens, [5])  # Full length before truncation
        self.assertEqual(len(output_tokens_list), 1)

    def test_decode_non_incremental_tokens_with_beams(self):
        """Test decode_non_incremental_tokens with beam search"""
        # Create generate config with beams
        generate_config = GenerateConfig(
            num_beams=2,
            stop_words_str=[],
            stop_words_list=[],
            skip_special_tokens=True,
            ignore_eos=False,
        )

        # Create generate outputs with beam search results
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1, 2, 3]], dtype=torch.int32), finished=True
        )
        output2 = GenerateOutput(
            output_ids=torch.tensor([[4, 5, 6]], dtype=torch.int32), finished=True
        )

        generate_outputs = GenerateOutputs([output1, output2])
        # Call the method
        final_texts, output_lens, output_tokens_list = (
            self.pipeline.decode_non_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                ouput_tokens_list=[],
            )
        )

        # Assertions
        self.assertEqual(len(final_texts), 2)  # Single output despite beams
        self.assertEqual(len(output_lens), 2)

    def test_decode_incremental_tokens_basic(self):
        """Test basic functionality of decode_incremental_tokens"""
        # Create generate config
        generate_config = GenerateConfig(
            is_streaming=True,
            stop_words_str=[],
            stop_words_list=[],
            skip_special_tokens=True,
            ignore_eos=False,
            return_incremental=False,
        )

        # Create generate outputs
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1]], dtype=torch.int32), finished=False
        )
        generate_outputs = GenerateOutputs([output1])

        # Call the method with empty initial states
        final_texts, output_lens, decoding_states, token_buffers, output_tokens_list = (
            self.pipeline.decode_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                decoding_states=[],
                token_buffers=[],
                ouput_tokens_list=[],
            )
        )

        # Assertions
        self.assertEqual(len(final_texts), 1)
        self.assertEqual(output_lens, [1])
        self.assertEqual(len(decoding_states), 1)
        self.assertEqual(len(token_buffers), 1)
        self.assertEqual(len(output_tokens_list), 1)

    def test_decode_incremental_tokens_multiple_steps(self):
        """Test decode_incremental_tokens with multiple steps"""
        # Create generate config
        generate_config = GenerateConfig(
            is_streaming=True,
            stop_words_str=[],
            stop_words_list=[],
            skip_special_tokens=True,
            ignore_eos=False,
            return_incremental=True,
        )

        # First step
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1]], dtype=torch.int32), finished=False
        )
        generate_outputs1 = GenerateOutputs([output1])

        # Call the method for first step
        final_texts, output_lens, decoding_states, token_buffers, output_tokens_list = (
            self.pipeline.decode_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs1,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                decoding_states=[],
                token_buffers=[],
                ouput_tokens_list=[],
            )
        )

        # Second step
        output2 = GenerateOutput(
            output_ids=torch.tensor([[2]], dtype=torch.int32), finished=False
        )
        generate_outputs2 = GenerateOutputs([output2])

        # Call the method for second step with previous states
        final_texts, output_lens, decoding_states, token_buffers, output_tokens_list = (
            self.pipeline.decode_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs2,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                decoding_states=decoding_states,
                token_buffers=token_buffers,
                ouput_tokens_list=output_tokens_list,
            )
        )

        # Assertions
        self.assertEqual(len(final_texts), 1)
        self.assertEqual(output_lens, [2])
        self.assertEqual(len(decoding_states), 1)
        self.assertEqual(len(token_buffers), 1)
        self.assertEqual(len(output_tokens_list), 1)

    def test_decode_incremental_tokens_with_stop_words(self):
        """Test decode_incremental_tokens with stop words"""
        # Create generate config with stop words
        generate_config = GenerateConfig(
            is_streaming=True,
            stop_words_str=["B"],
            stop_words_list=[],
            print_stop_words=False,
            skip_special_tokens=True,
            ignore_eos=False,
            return_incremental=False,
        )

        # Create generate outputs
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1, 2, 3]], dtype=torch.int32),  # A, B, C
            finished=False,
        )
        generate_outputs = GenerateOutputs([output1])

        # Call the method
        final_texts, output_lens, decoding_states, token_buffers, output_tokens_list = (
            self.pipeline.decode_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=["B"],
                stop_word_str_slices=["B"],
                stop_word_ids=[],
                stop_word_id_slices=[],
                decoding_states=[],
                token_buffers=[],
                ouput_tokens_list=[],
            )
        )

        # Assertions
        self.assertEqual(len(final_texts), 1)
        self.assertEqual(output_lens, [3])
        self.assertEqual(len(decoding_states), 1)
        self.assertEqual(len(token_buffers), 1)
        self.assertEqual(len(output_tokens_list), 1)

    def test_process_stop_id_function(self):
        """Test the process_stop_id helper function"""
        # Create generate config
        generate_config = GenerateConfig(print_stop_words=False)

        # Create generate output
        generate_output = GenerateOutput(finished=False)

        # Test tokens
        tokens = [1, 2, 3, 4, 5]
        stop_word_ids = [[3, 4]]
        stop_word_id_slices = [[3]]

        # Call the method
        result = self.pipeline.process_stop_id(
            generate_config, generate_output, tokens, stop_word_ids, stop_word_id_slices
        )

        # Should be truncated at stop word
        # Note: Actual behavior depends on implementation details
        self.assertIsInstance(result, list)

    def test_process_stop_str_function(self):
        """Test the process_stop_str helper function"""
        # Create generate config
        generate_config = GenerateConfig(
            return_incremental=False, print_stop_words=False
        )

        # Create generate output
        generate_output = GenerateOutput(finished=False)

        # Test parameters
        text = "Hello World"
        all_text = "Hello World"
        stop_word_str_list = ["World"]
        stop_word_str_slices = ["Wor"]
        token_buffer = ""

        # Call the method
        result_text, result_buffer = self.pipeline.process_stop_str(
            generate_config,
            generate_output,
            text,
            all_text,
            stop_word_str_list,
            stop_word_str_slices,
            token_buffer,
        )

        # Assertions
        self.assertIsInstance(result_text, str)
        self.assertIsInstance(result_buffer, str)

    def test_decode_non_incremental_tokens_ignore_eos(self):
        """Test decode_non_incremental_tokens with ignore_eos=True"""
        # Create generate config
        generate_config = GenerateConfig(
            stop_words_str=[],
            stop_words_list=[],
            skip_special_tokens=True,
            ignore_eos=True,
        )

        # Create generate outputs with EOS tokens
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1, 2, 0, 3]], dtype=torch.int32),  # 0 is EOS
            finished=True,
        )
        generate_outputs = GenerateOutputs([output1])

        # Call the method
        final_texts, output_lens, output_tokens_list = (
            self.pipeline.decode_non_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                ouput_tokens_list=[],
            )
        )

        # With ignore_eos=True, EOS tokens should not be removed
        self.assertEqual(len(final_texts), 1)
        self.assertEqual(len(output_tokens_list), 1)

    def test_decode_incremental_tokens_ignore_eos(self):
        """Test decode_incremental_tokens with ignore_eos=True"""
        # Create generate config
        generate_config = GenerateConfig(
            is_streaming=True,
            stop_words_str=[],
            stop_words_list=[],
            skip_special_tokens=True,
            ignore_eos=True,
            return_incremental=False,
        )

        # Create generate outputs with EOS tokens
        output1 = GenerateOutput(
            output_ids=torch.tensor([[1, 2, 0, 3]], dtype=torch.int32),  # 0 is EOS
            finished=False,
        )
        generate_outputs = GenerateOutputs([output1])

        # Call the method
        final_texts, output_lens, decoding_states, token_buffers, output_tokens_list = (
            self.pipeline.decode_incremental_tokens(
                generate_config=generate_config,
                generate_outputs=generate_outputs,
                stop_word_str_list=[],
                stop_word_str_slices=[],
                stop_word_ids=[],
                stop_word_id_slices=[],
                decoding_states=[],
                token_buffers=[],
                ouput_tokens_list=[],
            )
        )

        # With ignore_eos=True, EOS tokens should not be removed
        self.assertEqual(len(final_texts), 1)
        self.assertEqual(output_lens, [4])  # All tokens including EOS
        self.assertEqual(len(decoding_states), 1)
        self.assertEqual(len(token_buffers), 1)
        self.assertEqual(len(output_tokens_list), 1)


class PipelineFrontendMetricsTest(unittest.IsolatedAsyncioTestCase):
    async def test_private_observer_and_consumer_close(self):
        import asyncio
        from types import SimpleNamespace

        closed = asyncio.Event()
        captured = []
        observed = []
        output = GenerateOutputs(
            generate_outputs=[
                GenerateOutput(output_ids=torch.tensor([9]), finished=False)
            ],
            frontend_sp_tpot_samples=[(1, 2500.0)],
        )

        class Visitor:
            async def enqueue(self, request):
                captured.append(request)

                async def stream():
                    try:
                        request.frontend_metric_observer(output, 1)
                        yield output
                        await asyncio.Event().wait()
                    finally:
                        closed.set()

                return stream()

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.tokenizer = MockTokenizer()
        pipeline.backend_rpc_server_visitor = Visitor()
        pipeline.decode_incremental_tokens = lambda *args, **kwargs: (
            ["J"],
            [1],
            [],
            [],
            [],
        )
        config = GenerateConfig(is_streaming=True, aux_info=False)
        stream = pipeline.generate_stream(
            1,
            [7, 8],
            [],
            config,
            frontend_metric_tags={"priority": "80"},
            frontend_metric_observer=observed.append,
            frontend_metric_unit_id=3,
            group_size=2,
            group_id=1,
        )
        response = await stream.__anext__()
        self.assertEqual(response.generate_texts, ["J"])
        self.assertEqual(response.generate_outputs.frontend_sp_tpot_samples, [])
        await stream.aclose()
        self.assertTrue(closed.is_set())
        self.assertFalse(config.frontend_metric_streaming)
        self.assertFalse(config.aux_info)
        self.assertTrue(captured[0].generate_config.frontend_metric_streaming)
        self.assertTrue(captured[0].generate_config.aux_info)
        self.assertEqual((captured[0].group_size, captured[0].group_id), (2, 1))
        self.assertEqual(observed[0].frontend_sp_tpot_samples, [(1, 2500.0)])
        self.assertEqual(observed[0]._frontend_metric_attempt, 1)
        self.assertEqual(observed[0]._frontend_metric_unit_id, 3)


if __name__ == "__main__":
    unittest.main()
